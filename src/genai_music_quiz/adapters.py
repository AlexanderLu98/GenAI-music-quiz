from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Protocol

from .models import StyleFeatures, TokenUsage
from .utils import line_count


class TranslatorAdapter(Protocol):
    def translate(self, text: str, source_language: str, target_language: str, timeout_s: float) -> str:
        ...


class LLMAdapter(Protocol):
    model_name: str

    def extract_style_features(self, lyrics: str, genre: str) -> tuple[StyleFeatures, TokenUsage]:
        ...

    def rewrite_lyrics(
        self,
        original_lyrics: str,
        mutated_lyrics: str,
        genre: str,
        style: StyleFeatures,
    ) -> tuple[str, TokenUsage]:
        ...

    def detect_language(self, text: str) -> tuple[str, TokenUsage]:
        ...


class LyricsProviderAdapter(Protocol):
    def fetch_song_context(
        self,
        original_title: str,
        original_artist: str,
        genre: str,
        target_language: str,
        timeout_s: float,
    ) -> dict[str, str] | None:
        ...


@dataclass
class DeterministicTranslator:
    mutation_salt: int = 17

    def translate(self, text: str, source_language: str, target_language: str, timeout_s: float) -> str:  # noqa: ARG002
        seed = sum(ord(char) for char in f"{source_language}:{target_language}:{self.mutation_salt}")
        rng = random.Random(seed)
        lines = text.split("\n")
        transformed: list[str] = []
        for line in lines:
            words = line.split()
            if not words:
                transformed.append(line)
                continue
            if len(words) > 3:
                start = seed % len(words)
                words = words[start:] + words[:start]
            if rng.random() > 0.5:
                words = list(reversed(words))
            transformed.append(" ".join(words))
        return "\n".join(transformed)


@dataclass
class HeuristicLLMAdapter:
    model_name: str = "heuristic-llm-v1"

    def extract_style_features(self, lyrics: str, genre: str) -> tuple[StyleFeatures, TokenUsage]:
        lines = [line.strip() for line in lyrics.split("\n") if line.strip()]
        structure: list[str] = []
        for line in lines:
            lowered = line.lower()
            if "chorus" in lowered or "refreng" in lowered:
                structure.append("chorus")
            elif "bridge" in lowered:
                structure.append("bridge")
            else:
                structure.append("verse")
        if not structure:
            structure = ["verse", "chorus", "verse", "chorus"]
        tones = ["nostalgic"] if "love" in lyrics.lower() else ["melancholic"]
        tempo_hint = "fast" if line_count(lyrics) > 28 else "mid"
        density = min(1.0, max(0.1, sum(1 for c in lyrics if c in ",.;:!?") / max(1, len(lyrics) / 10)))
        rhythmic_complexity = min(1.0, max(0.1, sum(len(line.split()) for line in lines) / max(1, len(lines) * 12)))
        usage = TokenUsage(input=max(1, len(lyrics) // 4), output=96)
        return (
            StyleFeatures(
                tempo_hint=tempo_hint,
                tone=tones + [genre.lower()],
                rhyme_density=round(density, 3),
                structure=structure[:6],
                rhythmic_complexity=round(rhythmic_complexity, 3),
            ),
            usage,
        )

    def rewrite_lyrics(
        self,
        original_lyrics: str,
        mutated_lyrics: str,
        genre: str,
        style: StyleFeatures,
    ) -> tuple[str, TokenUsage]:
        source_lines = [line.strip() for line in mutated_lyrics.split("\n") if line.strip()]
        if len(source_lines) < 8:
            source_lines = source_lines + [f"Echoes in {genre} lights"] * (8 - len(source_lines))
        half = max(4, len(source_lines) // 2)
        verse_lines = source_lines[:half]
        chorus_lines = source_lines[half : half + 4]
        rewritten = ["[Verse]"]
        rewritten.extend(_remix_lines(verse_lines, style.tone[0]))
        rewritten.append("")
        rewritten.append("[Chorus]")
        rewritten.extend(_remix_lines(chorus_lines, f"{genre} glow"))
        rewritten.append("")
        rewritten.append("[Verse]")
        rewritten.extend(_remix_lines(verse_lines[:4], "midnight memory"))
        rewritten.append("")
        rewritten.append("[Bridge]")
        rewritten.extend(_remix_lines(chorus_lines[:3], "restless heart"))
        rewritten.append("")
        rewritten.append("[Chorus]")
        rewritten.extend(_remix_lines(chorus_lines, style.tempo_hint))

        result = "\n".join(rewritten).replace(original_lyrics[:16], "").strip()
        usage = TokenUsage(input=max(1, len(mutated_lyrics) // 4), output=max(1, len(result) // 4))
        return result, usage

    def detect_language(self, text: str) -> tuple[str, TokenUsage]:  # noqa: ARG002
        usage = TokenUsage(input=16, output=1)
        return "no", usage


def _remix_lines(lines: list[str], anchor: str) -> list[str]:
    remixed: list[str] = []
    for index, line in enumerate(lines, start=1):
        trimmed = line.strip("[]")
        remixed.append(f"{trimmed}, {anchor} #{index}")
    return remixed


@dataclass
class StaticLLMAdapter:
    style_json: str
    rewritten_lyrics: str
    detected_language: str = "no"
    model_name: str = "static-llm-test"

    def extract_style_features(self, lyrics: str, genre: str) -> tuple[StyleFeatures, TokenUsage]:  # noqa: ARG002
        payload = json.loads(self.style_json)
        return StyleFeatures(**payload), TokenUsage(input=10, output=10)

    def rewrite_lyrics(
        self,
        original_lyrics: str,  # noqa: ARG002
        mutated_lyrics: str,  # noqa: ARG002
        genre: str,  # noqa: ARG002
        style: StyleFeatures,  # noqa: ARG002
    ) -> tuple[str, TokenUsage]:
        return self.rewritten_lyrics, TokenUsage(input=12, output=12)

    def detect_language(self, text: str) -> tuple[str, TokenUsage]:  # noqa: ARG002
        return self.detected_language, TokenUsage(input=1, output=1)


@dataclass
class NullLyricsProvider:
    def fetch_song_context(
        self,
        original_title: str,  # noqa: ARG002
        original_artist: str,  # noqa: ARG002
        genre: str,  # noqa: ARG002
        target_language: str,  # noqa: ARG002
        timeout_s: float,  # noqa: ARG002
    ) -> dict[str, str] | None:
        return None
