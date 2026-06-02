from __future__ import annotations

from pathlib import Path

import pytest

from genai_music_quiz.adapters import HeuristicLLMAdapter
from genai_music_quiz.errors import TranslationError, ValidationError
from genai_music_quiz.models import SongInput
from genai_music_quiz.pipeline import CostConfig, LyricsQuizPipeline, PipelineConfig
from genai_music_quiz.storage import StateStore


def sample_input() -> SongInput:
    return SongInput(
        original_title="Natt i byen",
        original_artist="Eksempelband",
        original_lyrics=(
            "[Verse]\n"
            "Lys i gaten, tomme sko\n"
            "Vind mot veggen, ingen ro\n"
            "Vi går sakte gjennom regn\n"
            "Navn i tåke, samme tegn\n"
            "[Chorus]\n"
            "Hold meg nær når natten faller\n"
            "Vi er ekko mellom haller\n"
            "Hold meg nær, vi mister tid\n"
            "Sangen går i mørkets strid\n"
        ),
        genre="indie pop",
        language_chain=["no", "ja", "es", "de", "no"],
    )


def test_pipeline_happy_path(tmp_path: Path) -> None:
    store = StateStore(base_dir=tmp_path)
    pipeline = LyricsQuizPipeline(store=store)

    result = pipeline.run(sample_input())

    assert result["run_id"]
    assert result["generated_lyrics"]
    assert result["facit"]["original_song"] == "Natt i byen"
    assert result["cost_monitoring"]["total_cost"] >= 0
    assert Path(result["output_path"]).exists()

    output_payload = store.read_output(result["run_id"])
    assert output_payload["meta"]["status"] == "success"
    assert output_payload["intermediate"]["translations"][0]["from"] == "no"
    assert output_payload["meta"]["cost_monitoring"]["translation_characters"] > 0
    assert output_payload["meta"]["cost_monitoring"]["estimated_energy_kwh"] >= 0
    assert output_payload["meta"]["cost_monitoring"]["estimated_trees_cut"] >= 0


def test_pipeline_is_idempotent_for_same_run_id_and_input(tmp_path: Path) -> None:
    class CountingTranslator:
        def __init__(self) -> None:
            self.calls = 0

        def translate(
            self,
            text: str,
            source_language: str,  # noqa: ARG002
            target_language: str,  # noqa: ARG002
            timeout_s: float,  # noqa: ARG002
        ) -> str:
            self.calls += 1
            return text[::-1]

    translator = CountingTranslator()
    store = StateStore(base_dir=tmp_path)
    pipeline = LyricsQuizPipeline(store=store, translator=translator, llm=HeuristicLLMAdapter())

    run_id = "fixed-run-id"
    first = pipeline.run(sample_input(), run_id=run_id)
    first_calls = translator.calls
    second = pipeline.run(sample_input(), run_id=run_id)

    assert first["run_id"] == second["run_id"] == run_id
    assert translator.calls == first_calls


def test_pipeline_resume_from_node(tmp_path: Path) -> None:
    class FailingLLM(HeuristicLLMAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.failed_once = False

        def rewrite_lyrics(self, original_lyrics: str, mutated_lyrics: str, genre: str, style):
            if not self.failed_once:
                self.failed_once = True
                raise RuntimeError("temporary failure")
            return super().rewrite_lyrics(original_lyrics, mutated_lyrics, genre, style)

    llm = FailingLLM()
    store = StateStore(base_dir=tmp_path)
    pipeline = LyricsQuizPipeline(store=store, llm=llm)
    run_id = "resume-run"

    with pytest.raises(RuntimeError):
        pipeline.run(sample_input(), run_id=run_id)

    resumed = pipeline.run(sample_input(), run_id=run_id, resume_from_node="rewrite_lyrics")
    assert resumed["run_id"] == run_id
    assert resumed["generated_lyrics"]


def test_validation_rejects_short_language_chain(tmp_path: Path) -> None:
    store = StateStore(base_dir=tmp_path)
    pipeline = LyricsQuizPipeline(store=store)
    bad = sample_input()
    bad.language_chain = ["no"]
    with pytest.raises(ValidationError):
        pipeline.run(bad)


def test_fetch_step_populates_missing_lyrics(tmp_path: Path) -> None:
    class StubLyricsProvider:
        def fetch_song_context(
            self,
            original_title: str,
            original_artist: str,
            genre: str,  # noqa: ARG002
            target_language: str,  # noqa: ARG002
            timeout_s: float,  # noqa: ARG002
        ) -> dict[str, str]:
            return {
                "source": "stub-provider",
                "original_title": original_title,
                "original_artist": original_artist,
                "original_lyrics": "[Verse]\nHentet tekst\n[Chorus]\nHentet refreng",
            }

    store = StateStore(base_dir=tmp_path)
    pipeline = LyricsQuizPipeline(store=store, lyrics_provider=StubLyricsProvider())
    missing = sample_input()
    missing.original_lyrics = ""

    result = pipeline.run(missing)
    payload = store.read_output(result["run_id"])

    assert payload["input"]["original_lyrics"]
    assert payload["intermediate"]["fetched_song_context"]["source"] == "stub-provider"


def test_fetch_step_requires_lyrics_if_provider_has_no_hit(tmp_path: Path) -> None:
    class EmptyLyricsProvider:
        def fetch_song_context(
            self,
            original_title: str,  # noqa: ARG002
            original_artist: str,  # noqa: ARG002
            genre: str,  # noqa: ARG002
            target_language: str,  # noqa: ARG002
            timeout_s: float,  # noqa: ARG002
        ) -> None:
            return None

    store = StateStore(base_dir=tmp_path)
    pipeline = LyricsQuizPipeline(store=store, lyrics_provider=EmptyLyricsProvider())
    missing = sample_input()
    missing.original_lyrics = ""

    with pytest.raises(ValidationError):
        pipeline.run(missing)


def test_translation_timeout_raises_error(tmp_path: Path) -> None:
    class SlowTranslator:
        def translate(self, text: str, source_language: str, target_language: str, timeout_s: float) -> str:  # noqa: ARG002
            import time

            time.sleep(timeout_s + 0.2)
            return text

    store = StateStore(base_dir=tmp_path)
    config = PipelineConfig(translator_timeout_s=0.05, translator_retries=1)
    pipeline = LyricsQuizPipeline(store=store, translator=SlowTranslator(), config=config)
    with pytest.raises(TranslationError):
        pipeline.run(sample_input())


def test_cost_monitoring_uses_configured_rates(tmp_path: Path) -> None:
    store = StateStore(base_dir=tmp_path)
    config = PipelineConfig(
        cost=CostConfig(
            currency="USD",
            llm_input_per_1k_tokens=0.5,
            llm_output_per_1k_tokens=1.0,
            translator_per_million_chars=20.0,
            llm_input_kwh_per_1k_tokens=0.004,
            llm_output_kwh_per_1k_tokens=0.006,
            translator_kwh_per_million_chars=0.12,
            grid_kgco2e_per_kwh=0.2,
            biomass_kwh_per_tree=1000.0,
            log_credit_cost_per_run=0.07,
            suno_credit_cost_per_song=0.25,
            suno_song_count=1,
            additional_ai_costs={"anthropic": 0.14, "openai": 0.09},
        )
    )
    pipeline = LyricsQuizPipeline(store=store, config=config)
    result = pipeline.run(sample_input())
    cost = result["cost_monitoring"]

    expected_llm = round(
        (cost["llm_input_tokens"] / 1000) * config.cost.llm_input_per_1k_tokens
        + (cost["llm_output_tokens"] / 1000) * config.cost.llm_output_per_1k_tokens,
        6,
    )
    expected_translation = round(
        (cost["translation_characters"] / 1_000_000) * config.cost.translator_per_million_chars,
        6,
    )
    expected_energy = round(
        (cost["llm_input_tokens"] / 1000) * config.cost.llm_input_kwh_per_1k_tokens
        + (cost["llm_output_tokens"] / 1000) * config.cost.llm_output_kwh_per_1k_tokens
        + (cost["translation_characters"] / 1_000_000) * config.cost.translator_kwh_per_million_chars,
        6,
    )
    expected_additional_ai_cost = round(sum(config.cost.additional_ai_costs.values()), 6)
    expected_credit_cost = round(
        config.cost.log_credit_cost_per_run
        + (config.cost.suno_credit_cost_per_song * config.cost.suno_song_count),
        6,
    )

    assert cost["currency"] == "USD"
    assert cost["llm_cost"] == pytest.approx(expected_llm)
    assert cost["translation_cost"] == pytest.approx(expected_translation)
    assert cost["additional_ai_cost_total"] == pytest.approx(expected_additional_ai_cost)
    assert cost["total_cost"] == pytest.approx(expected_llm + expected_translation + expected_additional_ai_cost)
    assert cost["credit_cost"] == pytest.approx(expected_credit_cost)
    assert cost["total_cost_with_credits"] == pytest.approx(cost["total_cost"] + expected_credit_cost)
    assert cost["estimated_energy_kwh"] == pytest.approx(expected_energy)
    assert cost["estimated_emissions_kgco2e"] == pytest.approx(
        round(expected_energy * config.cost.grid_kgco2e_per_kwh, 6)
    )
    assert cost["estimated_trees_cut"] == pytest.approx(
        round(expected_energy / config.cost.biomass_kwh_per_tree, 6)
    )
