from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import PersistenceError
from .models import PipelineState


@dataclass
class RunRecord:
    run_id: str
    input_hash: str
    status: str
    started_at: str
    finished_at: str | None
    output_path: str | None
    state_path: str | None
    error_code: str | None


class StateStore:
    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.outputs_dir = self.base_dir / "outputs"
        self.states_dir = self.base_dir / "states"
        self.logs_dir = self.base_dir / "logs"
        self.db_path = self.base_dir / "runs.sqlite"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.states_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    output_path TEXT,
                    state_path TEXT,
                    error_code TEXT,
                    PRIMARY KEY (run_id, input_hash)
                )
                """
            )
            connection.commit()

    def get_run(self, run_id: str, input_hash: str) -> RunRecord | None:
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                """
                SELECT run_id, input_hash, status, started_at, finished_at, output_path, state_path, error_code
                FROM runs
                WHERE run_id = ? AND input_hash = ?
                """,
                (run_id, input_hash),
            ).fetchone()
        if not row:
            return None
        return RunRecord(*row)

    def upsert_run(self, state: PipelineState, input_hash: str, output_path: str | None = None) -> None:
        state_path = str(self.state_file(state.run_id))
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO runs (run_id, input_hash, status, started_at, finished_at, output_path, state_path, error_code)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, input_hash)
                DO UPDATE SET
                    status = excluded.status,
                    finished_at = excluded.finished_at,
                    output_path = COALESCE(excluded.output_path, runs.output_path),
                    state_path = excluded.state_path,
                    error_code = excluded.error_code
                """,
                (
                    state.run_id,
                    input_hash,
                    state.meta.status,
                    state.meta.started_at,
                    state.meta.finished_at,
                    output_path,
                    state_path,
                    state.meta.error_code,
                ),
            )
            connection.commit()

    def state_file(self, run_id: str) -> Path:
        return self.states_dir / f"{run_id}.json"

    def output_file(self, run_id: str) -> Path:
        return self.outputs_dir / f"{run_id}.json"

    def log_file(self, run_id: str) -> Path:
        return self.logs_dir / f"{run_id}.jsonl"

    def save_state(self, state: PipelineState) -> None:
        try:
            self.state_file(state.run_id).write_text(
                json.dumps(state.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            raise PersistenceError(f"Could not save state for run {state.run_id}") from exc

    def load_state(self, run_id: str) -> PipelineState:
        try:
            content = self.state_file(run_id).read_text(encoding="utf-8")
        except OSError as exc:
            raise PersistenceError(f"Could not load state for run {run_id}") from exc
        return PipelineState.from_dict(json.loads(content))

    def save_output(self, run_id: str, payload: dict[str, Any]) -> str:
        target = self.output_file(run_id)
        try:
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            raise PersistenceError(f"Could not save output for run {run_id}") from exc
        return str(target)

    def read_output(self, run_id: str) -> dict[str, Any]:
        try:
            content = self.output_file(run_id).read_text(encoding="utf-8")
        except OSError as exc:
            raise PersistenceError(f"Could not read output for run {run_id}") from exc
        return json.loads(content)
