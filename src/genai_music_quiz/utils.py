from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from typing import Callable, Iterable, TypeVar

from .errors import TranslationError, ValidationError
from .models import SongInput

T = TypeVar("T")
LANGUAGE_CODE_PATTERN = re.compile(r"^[a-z]{2}(?:-[A-Z]{2})?$")


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def validate_song_input(song_input: SongInput, require_lyrics: bool = True) -> None:
    required_fields = [
        song_input.original_title,
        song_input.original_artist,
        song_input.genre,
    ]
    if require_lyrics:
        required_fields.append(song_input.original_lyrics)
    if any(not field or not field.strip() for field in required_fields):
        raise ValidationError("Input contains empty required fields")
    if len(song_input.language_chain) < 2:
        raise ValidationError("language_chain must contain at least two language codes")
    if any(not LANGUAGE_CODE_PATTERN.match(code) for code in song_input.language_chain):
        raise ValidationError("language_chain contains invalid language codes")


def normalize_song_input(song_input: SongInput) -> SongInput:
    return SongInput(
        original_title=normalize_text(song_input.original_title),
        original_artist=normalize_text(song_input.original_artist),
        original_lyrics=normalize_text(song_input.original_lyrics),
        genre=normalize_text(song_input.genre),
        language_chain=[normalize_text(code).lower() for code in song_input.language_chain],
    )


def chunk_text(text: str, max_chars: int) -> list[str]:
    if max_chars < 64:
        raise ValueError("max_chars must be >= 64")
    lines = text.split("\n")
    chunks: list[str] = []
    current: list[str] = []
    current_size = 0
    for line in lines:
        line_size = len(line) + 1
        if line_size > max_chars:
            if current:
                chunks.append("\n".join(current))
                current, current_size = [], 0
            for i in range(0, len(line), max_chars):
                chunks.append(line[i : i + max_chars])
            continue
        if current_size + line_size > max_chars and current:
            chunks.append("\n".join(current))
            current, current_size = [], 0
        current.append(line)
        current_size += line_size
    if current:
        chunks.append("\n".join(current))
    return chunks or [text]


def retry_with_backoff(
    operation: Callable[[], T],
    retries: int,
    base_delay_s: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return operation()
        except Exception as exc:  # noqa: BLE001
            error = exc
            if attempt == retries:
                break
            sleep_fn(base_delay_s * (2 ** (attempt - 1)))
    raise TranslationError(f"Operation failed after {retries} retries: {error}") from error


def compute_input_hash(song_input: SongInput) -> str:
    payload = json.dumps(
        {
            "original_title": song_input.original_title,
            "original_artist": song_input.original_artist,
            "original_lyrics": song_input.original_lyrics,
            "genre": song_input.genre,
            "language_chain": song_input.language_chain,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def trigrams(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    if len(normalized) < 3:
        return [normalized] if normalized else []
    return [normalized[index : index + 3] for index in range(len(normalized) - 2)]


def trigram_overlap_ratio(text_a: str, text_b: str) -> float:
    grams_a = trigrams(text_a)
    grams_b = trigrams(text_b)
    if not grams_a or not grams_b:
        return 0.0
    counter_a = Counter(grams_a)
    counter_b = Counter(grams_b)
    shared = sum(min(counter_a[key], counter_b[key]) for key in counter_a.keys() & counter_b.keys())
    return shared / max(len(grams_a), len(grams_b))


def line_count(text: str) -> int:
    return len([line for line in text.split("\n") if line.strip()])


def contains_chorus(text: str) -> bool:
    return bool(re.search(r"(?im)^\s*\[?(chorus|refreng)\]?\s*$", text))


def ordered_pairs(values: Iterable[str]) -> list[tuple[str, str]]:
    seq = list(values)
    return [(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]
