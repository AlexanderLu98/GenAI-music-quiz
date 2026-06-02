from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class JsonRunLogger:
    run_id: str
    file_path: Path

    def log(self, node: str, event: str, latency_ms: int | None = None, **fields: Any) -> None:
        payload = {
            "run_id": self.run_id,
            "node": node,
            "event": event,
            "latency_ms": latency_ms,
            **fields,
        }
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        with self.file_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def time_block(self, node: str):
        return _TimedLogger(self, node)


class _TimedLogger:
    def __init__(self, logger: JsonRunLogger, node: str) -> None:
        self.logger = logger
        self.node = node
        self.started = 0.0

    def __enter__(self) -> "_TimedLogger":
        self.started = time.perf_counter()
        self.logger.log(node=self.node, event="start")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:  # noqa: ANN001
        elapsed_ms = int((time.perf_counter() - self.started) * 1000)
        if exc_value is None:
            self.logger.log(node=self.node, event="success", latency_ms=elapsed_ms)
            return
        self.logger.log(
            node=self.node,
            event="error",
            latency_ms=elapsed_ms,
            error_class=exc_value.__class__.__name__,
            error_message=str(exc_value),
        )
