from __future__ import annotations

from dataclasses import dataclass

from .errors import PolicyGateError
from .utils import contains_chorus, line_count, trigram_overlap_ratio


@dataclass
class PolicyConfig:
    max_similarity: float = 0.55
    min_lines: int = 8
    max_lines: int = 180


def policy_gate_similarity(original: str, generated: str, max_similarity: float) -> float:
    similarity = trigram_overlap_ratio(original, generated)
    if similarity > max_similarity:
        raise PolicyGateError(f"Similarity gate failed: {similarity:.3f} > {max_similarity:.3f}")
    return similarity


def policy_gate_format(generated: str) -> None:
    if not contains_chorus(generated):
        raise PolicyGateError("Format gate failed: output does not contain a chorus section")


def policy_gate_language(expected_language: str, detected_language: str) -> None:
    if expected_language.lower() != detected_language.lower():
        raise PolicyGateError(
            f"Language gate failed: expected {expected_language}, detected {detected_language}"
        )


def policy_gate_length(generated: str, min_lines: int, max_lines: int) -> int:
    count = line_count(generated)
    if count < min_lines or count > max_lines:
        raise PolicyGateError(
            f"Length gate failed: output has {count} lines, expected {min_lines}-{max_lines}"
        )
    return count
