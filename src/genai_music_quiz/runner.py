from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import SongInput
from .pipeline import LyricsQuizPipeline
from .storage import StateStore


def run_quiz_pipeline(
    payload: dict[str, Any],
    base_dir: str | Path = "./runtime",
    run_id: str | None = None,
    resume_from_node: str | None = None,
) -> dict[str, Any]:
    song_input = SongInput(
        original_title=payload["original_title"],
        original_artist=payload["original_artist"],
        original_lyrics=payload["original_lyrics"],
        genre=payload["genre"],
        language_chain=list(payload["language_chain"]),
    )
    store = StateStore(base_dir=base_dir)
    pipeline = LyricsQuizPipeline(store=store)
    return pipeline.run(song_input=song_input, run_id=run_id, resume_from_node=resume_from_node)
