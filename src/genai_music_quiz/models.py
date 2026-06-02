from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SongInput:
    original_title: str
    original_artist: str
    original_lyrics: str
    genre: str
    language_chain: list[str]


@dataclass
class TranslationStep:
    source_language: str
    target_language: str
    text: str

    def to_contract_dict(self) -> dict[str, Any]:
        return {"from": self.source_language, "to": self.target_language, "text": self.text}

    @classmethod
    def from_contract_dict(cls, payload: dict[str, Any]) -> "TranslationStep":
        return cls(
            source_language=str(payload["from"]),
            target_language=str(payload["to"]),
            text=str(payload["text"]),
        )


@dataclass
class StyleFeatures:
    tempo_hint: str
    tone: list[str]
    rhyme_density: float
    structure: list[str]
    rhythmic_complexity: float


@dataclass
class FetchedSongContext:
    source: str
    original_title: str
    original_artist: str
    original_lyrics: str
    genre: str


@dataclass
class IntermediateState:
    translations: list[TranslationStep] = field(default_factory=list)
    mutated_lyrics: str = ""
    style_features: StyleFeatures | None = None
    fetched_song_context: FetchedSongContext | None = None


@dataclass
class Facit:
    original_song: str
    original_artist: str
    genre: str
    language_chain: list[str]
    difficulty_score: float | None = None
    style_shift_score: float | None = None


@dataclass
class OutputState:
    generated_lyrics: str = ""
    quiz_title: str = ""
    facit: Facit | None = None


@dataclass
class TokenUsage:
    input: int = 0
    output: int = 0

    def add(self, other: "TokenUsage") -> None:
        self.input += other.input
        self.output += other.output


@dataclass
class CostMonitoring:
    currency: str = "USD"
    llm_input_per_1k_tokens: float = 0.0
    llm_output_per_1k_tokens: float = 0.0
    translator_per_million_chars: float = 0.0
    llm_kwh_per_1k_tokens: float = 0.0
    llm_output_kwh_per_1k_tokens: float = 0.0
    translator_kwh_per_million_chars: float = 0.0
    grid_kgco2e_per_kwh: float = 0.0
    biomass_kwh_per_tree: float = 2000.0
    log_credit_cost_per_run: float = 0.0
    suno_credit_cost_per_song: float = 0.0
    suno_song_count: int = 0
    additional_ai_costs: dict[str, float] = field(default_factory=dict)
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    translation_characters: int = 0
    llm_cost: float = 0.0
    translation_cost: float = 0.0
    additional_ai_cost_total: float = 0.0
    credit_cost: float = 0.0
    total_cost: float = 0.0
    total_cost_with_credits: float = 0.0
    estimated_energy_kwh: float = 0.0
    estimated_emissions_kgco2e: float = 0.0
    estimated_trees_cut: float = 0.0

    def recalculate(self, token_usage: TokenUsage) -> None:
        self.llm_input_tokens = token_usage.input
        self.llm_output_tokens = token_usage.output
        self.llm_cost = round(
            (self.llm_input_tokens / 1000) * self.llm_input_per_1k_tokens
            + (self.llm_output_tokens / 1000) * self.llm_output_per_1k_tokens,
            6,
        )
        self.translation_cost = round(
            (self.translation_characters / 1_000_000) * self.translator_per_million_chars,
            6,
        )
        self.additional_ai_cost_total = round(sum(self.additional_ai_costs.values()), 6)
        self.total_cost = round(self.llm_cost + self.translation_cost + self.additional_ai_cost_total, 6)
        self.credit_cost = round(
            self.log_credit_cost_per_run + (self.suno_credit_cost_per_song * self.suno_song_count),
            6,
        )
        self.total_cost_with_credits = round(self.total_cost + self.credit_cost, 6)
        self.estimated_energy_kwh = round(
            (self.llm_input_tokens / 1000) * self.llm_kwh_per_1k_tokens
            + (self.llm_output_tokens / 1000) * self.llm_output_kwh_per_1k_tokens
            + (self.translation_characters / 1_000_000) * self.translator_kwh_per_million_chars,
            6,
        )
        self.estimated_emissions_kgco2e = round(
            self.estimated_energy_kwh * self.grid_kgco2e_per_kwh,
            6,
        )
        if self.biomass_kwh_per_tree > 0:
            self.estimated_trees_cut = round(self.estimated_energy_kwh / self.biomass_kwh_per_tree, 6)
        else:
            self.estimated_trees_cut = 0.0


@dataclass
class MetaState:
    started_at: str = field(default_factory=utc_now_iso)
    finished_at: str | None = None
    model: str = "heuristic-llm"
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    cost_monitoring: CostMonitoring = field(default_factory=CostMonitoring)
    status: str = "running"
    error_code: str | None = None


@dataclass
class PipelineState:
    run_id: str
    input: SongInput
    intermediate: IntermediateState = field(default_factory=IntermediateState)
    output: OutputState = field(default_factory=OutputState)
    meta: MetaState = field(default_factory=MetaState)

    @classmethod
    def create(cls, song_input: SongInput, run_id: str | None = None) -> "PipelineState":
        return cls(run_id=run_id or str(uuid4()), input=song_input)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["intermediate"]["translations"] = [
            step.to_contract_dict() for step in self.intermediate.translations
        ]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PipelineState":
        input_data = SongInput(**payload["input"])
        translations = [
            TranslationStep.from_contract_dict(item)
            for item in payload.get("intermediate", {}).get("translations", [])
        ]
        style_payload = payload.get("intermediate", {}).get("style_features")
        style_features = StyleFeatures(**style_payload) if style_payload else None
        fetched_payload = payload.get("intermediate", {}).get("fetched_song_context")
        fetched_song_context = FetchedSongContext(**fetched_payload) if fetched_payload else None
        intermediate = IntermediateState(
            translations=translations,
            mutated_lyrics=payload.get("intermediate", {}).get("mutated_lyrics", ""),
            style_features=style_features,
            fetched_song_context=fetched_song_context,
        )
        facit_payload = payload.get("output", {}).get("facit")
        facit = Facit(**facit_payload) if facit_payload else None
        output = OutputState(
            generated_lyrics=payload.get("output", {}).get("generated_lyrics", ""),
            quiz_title=payload.get("output", {}).get("quiz_title", ""),
            facit=facit,
        )
        token_payload = payload.get("meta", {}).get("token_usage", {})
        cost_payload = payload.get("meta", {}).get("cost_monitoring", {})
        additional_ai_costs = {
            str(key): float(value)
            for key, value in cost_payload.get("additional_ai_costs", {}).items()
        }
        meta = MetaState(
            started_at=payload.get("meta", {}).get("started_at", utc_now_iso()),
            finished_at=payload.get("meta", {}).get("finished_at"),
            model=payload.get("meta", {}).get("model", "heuristic-llm"),
            token_usage=TokenUsage(
                input=int(token_payload.get("input", 0)),
                output=int(token_payload.get("output", 0)),
            ),
            cost_monitoring=CostMonitoring(
                currency=str(cost_payload.get("currency", "USD")),
                llm_input_per_1k_tokens=float(cost_payload.get("llm_input_per_1k_tokens", 0.0)),
                llm_output_per_1k_tokens=float(cost_payload.get("llm_output_per_1k_tokens", 0.0)),
                translator_per_million_chars=float(
                    cost_payload.get("translator_per_million_chars", 0.0)
                ),
                llm_kwh_per_1k_tokens=float(cost_payload.get("llm_kwh_per_1k_tokens", 0.0)),
                llm_output_kwh_per_1k_tokens=float(
                    cost_payload.get("llm_output_kwh_per_1k_tokens", 0.0)
                ),
                translator_kwh_per_million_chars=float(
                    cost_payload.get("translator_kwh_per_million_chars", 0.0)
                ),
                grid_kgco2e_per_kwh=float(cost_payload.get("grid_kgco2e_per_kwh", 0.0)),
                biomass_kwh_per_tree=float(cost_payload.get("biomass_kwh_per_tree", 2000.0)),
                log_credit_cost_per_run=float(cost_payload.get("log_credit_cost_per_run", 0.0)),
                suno_credit_cost_per_song=float(cost_payload.get("suno_credit_cost_per_song", 0.0)),
                suno_song_count=int(cost_payload.get("suno_song_count", 0)),
                additional_ai_costs=additional_ai_costs,
                llm_input_tokens=int(cost_payload.get("llm_input_tokens", 0)),
                llm_output_tokens=int(cost_payload.get("llm_output_tokens", 0)),
                translation_characters=int(cost_payload.get("translation_characters", 0)),
                llm_cost=float(cost_payload.get("llm_cost", 0.0)),
                translation_cost=float(cost_payload.get("translation_cost", 0.0)),
                additional_ai_cost_total=float(cost_payload.get("additional_ai_cost_total", 0.0)),
                credit_cost=float(cost_payload.get("credit_cost", 0.0)),
                total_cost=float(cost_payload.get("total_cost", 0.0)),
                total_cost_with_credits=float(cost_payload.get("total_cost_with_credits", 0.0)),
                estimated_energy_kwh=float(cost_payload.get("estimated_energy_kwh", 0.0)),
                estimated_emissions_kgco2e=float(
                    cost_payload.get("estimated_emissions_kgco2e", 0.0)
                ),
                estimated_trees_cut=float(cost_payload.get("estimated_trees_cut", 0.0)),
            ),
            status=payload.get("meta", {}).get("status", "running"),
            error_code=payload.get("meta", {}).get("error_code"),
        )
        return cls(
            run_id=payload["run_id"],
            input=input_data,
            intermediate=intermediate,
            output=output,
            meta=meta,
        )
