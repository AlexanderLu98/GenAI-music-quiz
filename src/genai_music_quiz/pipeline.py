from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Callable

from .adapters import (
    DeterministicTranslator,
    HeuristicLLMAdapter,
    LLMAdapter,
    LyricsProviderAdapter,
    NullLyricsProvider,
    TranslatorAdapter,
)
from .errors import PipelineError, TranslationError
from .logging_utils import JsonRunLogger
from .models import CostMonitoring, Facit, FetchedSongContext, PipelineState, SongInput, TranslationStep, utc_now_iso
from .policy import PolicyConfig, policy_gate_format, policy_gate_language, policy_gate_length, policy_gate_similarity
from .storage import StateStore
from .utils import (
    chunk_text,
    compute_input_hash,
    normalize_text,
    normalize_song_input,
    ordered_pairs,
    retry_with_backoff,
    validate_song_input,
)

NODE_ORDER = [
    "ingest_song",
    "translate_chain",
    "extract_style_features",
    "rewrite_lyrics",
    "build_quiz_fasit",
    "emit_output",
]


class RateLimiter:
    def __init__(self, calls_per_second: float) -> None:
        self.interval_s = 0 if calls_per_second <= 0 else 1 / calls_per_second
        self._last_called = 0.0

    def wait(self) -> None:
        if self.interval_s == 0:
            return
        elapsed = time.monotonic() - self._last_called
        if elapsed < self.interval_s:
            time.sleep(self.interval_s - elapsed)
        self._last_called = time.monotonic()


@dataclass
class CostConfig:
    currency: str = "USD"
    llm_input_per_1k_tokens: float = 0.0
    llm_output_per_1k_tokens: float = 0.0
    translator_per_million_chars: float = 0.0
    llm_input_kwh_per_1k_tokens: float = 0.0
    llm_output_kwh_per_1k_tokens: float = 0.0
    translator_kwh_per_million_chars: float = 0.0
    grid_kgco2e_per_kwh: float = 0.0
    biomass_kwh_per_tree: float = 2000.0
    log_credit_cost_per_run: float = 0.0
    suno_credit_cost_per_song: float = 0.0
    suno_song_count: int = 0
    additional_ai_costs: dict[str, float] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    translator_timeout_s: float = 8.0
    translator_retries: int = 3
    translator_chunk_max_chars: int = 1800
    lyrics_fetch_timeout_s: float = 8.0
    lyrics_fetch_retries: int = 2
    lyrics_fetch_source_name: str = "lyrics-provider"
    rate_limit_calls_per_second: float = 4.0
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    cost: CostConfig = field(default_factory=CostConfig)


class LyricsQuizPipeline:
    def __init__(
        self,
        store: StateStore,
        translator: TranslatorAdapter | None = None,
        llm: LLMAdapter | None = None,
        lyrics_provider: LyricsProviderAdapter | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.store = store
        self.translator = translator or DeterministicTranslator()
        self.llm = llm or HeuristicLLMAdapter()
        self.lyrics_provider = lyrics_provider or NullLyricsProvider()
        self.config = config or PipelineConfig()
        self.rate_limiter = RateLimiter(self.config.rate_limit_calls_per_second)

    def run(
        self,
        song_input: SongInput,
        run_id: str | None = None,
        resume_from_node: str | None = None,
    ) -> dict[str, Any]:
        if resume_from_node:
            if not run_id:
                raise PipelineError("run_id must be provided when resuming from a specific node")
            state = self.store.load_state(run_id)
            self._apply_cost_config(state)
            input_hash = compute_input_hash(state.input)
            node_start_idx = NODE_ORDER.index(resume_from_node)
        else:
            state = self.ingest_song(song_input=song_input, run_id=run_id)
            input_hash = compute_input_hash(state.input)
            existing = self.store.get_run(state.run_id, input_hash)
            if existing and existing.status == "success" and existing.output_path:
                return self.store.read_output(state.run_id)
            node_start_idx = 1

        logger = JsonRunLogger(run_id=state.run_id, file_path=self.store.log_file(state.run_id))
        self._checkpoint(state=state, input_hash=input_hash)

        for node_name in NODE_ORDER[node_start_idx:]:
            node: Callable[[PipelineState], dict[str, Any] | None] = getattr(self, node_name)
            try:
                with logger.time_block(node_name):
                    maybe_output = node(state)
            except Exception as exc:  # noqa: BLE001
                state.meta.status = "failed"
                state.meta.error_code = getattr(exc, "code", "unhandled_error")
                state.meta.finished_at = utc_now_iso()
                self._checkpoint(state=state, input_hash=input_hash)
                raise
            self._checkpoint(state=state, input_hash=input_hash)
            if maybe_output is not None:
                return maybe_output
        raise PipelineError("Pipeline terminated without output")

    def ingest_song(self, song_input: SongInput, run_id: str | None = None) -> PipelineState:
        normalized = normalize_song_input(song_input)
        validate_song_input(normalized, require_lyrics=False)
        state = PipelineState.create(song_input=normalized, run_id=run_id)
        if not state.input.original_lyrics:
            fetched_context = self._fetch_song_context(state.input)
            if fetched_context:
                fetched_lyrics = normalize_text(fetched_context.get("original_lyrics", ""))
                if fetched_lyrics:
                    state.input.original_lyrics = fetched_lyrics
                fetched_title = normalize_text(fetched_context.get("original_title", ""))
                if fetched_title:
                    state.input.original_title = fetched_title
                fetched_artist = normalize_text(fetched_context.get("original_artist", ""))
                if fetched_artist:
                    state.input.original_artist = fetched_artist
                fetched_genre = normalize_text(fetched_context.get("genre", ""))
                if fetched_genre:
                    state.input.genre = fetched_genre
                state.intermediate.fetched_song_context = FetchedSongContext(
                    source=normalize_text(
                        fetched_context.get("source", self.config.lyrics_fetch_source_name)
                    ),
                    original_title=state.input.original_title,
                    original_artist=state.input.original_artist,
                    original_lyrics=state.input.original_lyrics,
                    genre=state.input.genre,
                )
        validate_song_input(state.input)
        state.meta.model = self.llm.model_name
        self._apply_cost_config(state)
        self._refresh_costs(state)
        return state

    def translate_chain(self, state: PipelineState) -> None:
        current_text = state.input.original_lyrics
        for source_language, target_language in ordered_pairs(state.input.language_chain):
            state.meta.cost_monitoring.translation_characters += len(current_text)
            translated = self._translate_with_retries(
                text=current_text,
                source_language=source_language,
                target_language=target_language,
            )
            state.intermediate.translations.append(
                TranslationStep(
                    source_language=source_language,
                    target_language=target_language,
                    text=translated,
                )
            )
            current_text = translated
        state.intermediate.mutated_lyrics = current_text
        self._refresh_costs(state)

    def extract_style_features(self, state: PipelineState) -> None:
        features, usage = self.llm.extract_style_features(
            lyrics=state.intermediate.mutated_lyrics,
            genre=state.input.genre,
        )
        state.intermediate.style_features = features
        state.meta.token_usage.add(usage)
        self._refresh_costs(state)

    def rewrite_lyrics(self, state: PipelineState) -> None:
        if state.intermediate.style_features is None:
            raise PipelineError("style_features are missing")
        rewritten, usage = self.llm.rewrite_lyrics(
            original_lyrics=state.input.original_lyrics,
            mutated_lyrics=state.intermediate.mutated_lyrics,
            genre=state.input.genre,
            style=state.intermediate.style_features,
        )
        state.meta.token_usage.add(usage)
        self._refresh_costs(state)

        line_total = policy_gate_length(
            generated=rewritten,
            min_lines=self.config.policy.min_lines,
            max_lines=self.config.policy.max_lines,
        )
        policy_gate_format(generated=rewritten)
        similarity = policy_gate_similarity(
            original=state.input.original_lyrics,
            generated=rewritten,
            max_similarity=self.config.policy.max_similarity,
        )
        detected_language, detect_usage = self.llm.detect_language(rewritten)
        state.meta.token_usage.add(detect_usage)
        self._refresh_costs(state)
        policy_gate_language(expected_language=state.input.language_chain[-1], detected_language=detected_language)
        state.output.generated_lyrics = rewritten

        if state.output.facit:
            state.output.facit.style_shift_score = round(max(0.0, 1.0 - similarity), 3)
            state.output.facit.difficulty_score = round(
                min(1.0, len(state.input.language_chain) / 10 + line_total / 200), 3
            )

    def build_quiz_fasit(self, state: PipelineState) -> None:
        similarity = policy_gate_similarity(
            original=state.input.original_lyrics,
            generated=state.output.generated_lyrics,
            max_similarity=self.config.policy.max_similarity,
        )
        difficulty = round(
            min(1.0, len(state.input.language_chain) / 10 + len(state.output.generated_lyrics) / 2500),
            3,
        )
        style_shift = round(max(0.0, 1.0 - similarity), 3)
        state.output.quiz_title = f"Hvilken låt er dette? ({state.input.genre})"
        state.output.facit = Facit(
            original_song=state.input.original_title,
            original_artist=state.input.original_artist,
            genre=state.input.genre,
            language_chain=state.input.language_chain,
            difficulty_score=difficulty,
            style_shift_score=style_shift,
        )

    def emit_output(self, state: PipelineState) -> dict[str, Any]:
        state.meta.status = "success"
        state.meta.finished_at = utc_now_iso()
        self._refresh_costs(state)
        payload = state.to_dict()
        output_path = self.store.save_output(state.run_id, payload)
        self.store.upsert_run(state=state, input_hash=compute_input_hash(state.input), output_path=output_path)
        return {
            "run_id": state.run_id,
            "generated_lyrics": state.output.generated_lyrics,
            "facit": payload["output"]["facit"],
            "cost_monitoring": payload["meta"]["cost_monitoring"],
            "output_path": output_path,
        }

    def _checkpoint(self, state: PipelineState, input_hash: str) -> None:
        self.store.save_state(state)
        self.store.upsert_run(state=state, input_hash=input_hash)

    def _fetch_song_context(self, song_input: SongInput) -> dict[str, str] | None:
        last_error: Exception | None = None
        for attempt in range(1, self.config.lyrics_fetch_retries + 1):
            try:
                self.rate_limiter.wait()
                return self.lyrics_provider.fetch_song_context(
                    original_title=song_input.original_title,
                    original_artist=song_input.original_artist,
                    genre=song_input.genre,
                    target_language=song_input.language_chain[0],
                    timeout_s=self.config.lyrics_fetch_timeout_s,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == self.config.lyrics_fetch_retries:
                    break
                time.sleep(0.25 * (2 ** (attempt - 1)))
        if last_error:
            raise PipelineError(f"Lyrics fetch failed after retries: {last_error}") from last_error
        return None

    def _translate_with_retries(self, text: str, source_language: str, target_language: str) -> str:
        chunks = chunk_text(text, self.config.translator_chunk_max_chars)
        translated_chunks: list[str] = []
        for chunk in chunks:
            def operation() -> str:
                self.rate_limiter.wait()
                return self._translate_with_timeout(chunk, source_language, target_language)

            translated_chunks.append(
                retry_with_backoff(
                    operation=operation,
                    retries=self.config.translator_retries,
                )
            )
        return "\n".join(translated_chunks).strip()

    def _translate_with_timeout(self, chunk: str, source_language: str, target_language: str) -> str:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                self.translator.translate,
                chunk,
                source_language,
                target_language,
                self.config.translator_timeout_s,
            )
            try:
                return future.result(timeout=self.config.translator_timeout_s)
            except FuturesTimeoutError as exc:
                raise TranslationError(
                    f"Timeout translating {source_language}->{target_language} after "
                    f"{self.config.translator_timeout_s}s"
                ) from exc

    def _apply_cost_config(self, state: PipelineState) -> None:
        state.meta.cost_monitoring = CostMonitoring(
            currency=self.config.cost.currency,
            llm_input_per_1k_tokens=self.config.cost.llm_input_per_1k_tokens,
            llm_output_per_1k_tokens=self.config.cost.llm_output_per_1k_tokens,
            translator_per_million_chars=self.config.cost.translator_per_million_chars,
            llm_kwh_per_1k_tokens=self.config.cost.llm_input_kwh_per_1k_tokens,
            llm_output_kwh_per_1k_tokens=self.config.cost.llm_output_kwh_per_1k_tokens,
            translator_kwh_per_million_chars=self.config.cost.translator_kwh_per_million_chars,
            grid_kgco2e_per_kwh=self.config.cost.grid_kgco2e_per_kwh,
            biomass_kwh_per_tree=self.config.cost.biomass_kwh_per_tree,
            log_credit_cost_per_run=self.config.cost.log_credit_cost_per_run,
            suno_credit_cost_per_song=self.config.cost.suno_credit_cost_per_song,
            suno_song_count=self.config.cost.suno_song_count,
            additional_ai_costs=dict(self.config.cost.additional_ai_costs),
            llm_input_tokens=state.meta.cost_monitoring.llm_input_tokens,
            llm_output_tokens=state.meta.cost_monitoring.llm_output_tokens,
            translation_characters=state.meta.cost_monitoring.translation_characters,
            llm_cost=state.meta.cost_monitoring.llm_cost,
            translation_cost=state.meta.cost_monitoring.translation_cost,
            additional_ai_cost_total=state.meta.cost_monitoring.additional_ai_cost_total,
            credit_cost=state.meta.cost_monitoring.credit_cost,
            total_cost=state.meta.cost_monitoring.total_cost,
            total_cost_with_credits=state.meta.cost_monitoring.total_cost_with_credits,
            estimated_energy_kwh=state.meta.cost_monitoring.estimated_energy_kwh,
            estimated_emissions_kgco2e=state.meta.cost_monitoring.estimated_emissions_kgco2e,
            estimated_trees_cut=state.meta.cost_monitoring.estimated_trees_cut,
        )

    def _refresh_costs(self, state: PipelineState) -> None:
        state.meta.cost_monitoring.recalculate(state.meta.token_usage)
