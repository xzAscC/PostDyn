"""Hold logged metrics until a resume checkpoint covers their step.

After a preemption the run resumes from its last checkpoint and repeats the steps after it.
W&B cannot rewrite a run's history (rewind is a private preview), so metrics of steps that
are not yet checkpointed are never written; the resumed job logs those steps instead.
Every step is also appended to a local store, so that a resumed job can re-send the
checkpointed steps that W&B lost when the old job was killed (W&B skips steps it has).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

TRACKER = "latest_checkpointed_iteration.txt"  # written by verl after each checkpoint


def latest_checkpoint_step(ckpt_dir: str | Path) -> int:
    path = Path(ckpt_dir) / TRACKER
    return int(path.read_text().strip()) if path.exists() else 0


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else str(value)


class CheckpointedLog:
    def __init__(
        self,
        emit: Callable[[Any, int, Any], None],
        latest_checkpoint: Callable[[], int],
        store: str | Path | None = None,
    ) -> None:
        self.emit = emit
        self.latest_checkpoint = latest_checkpoint
        self.store = Path(store) if store else None
        self.pending: list[tuple[int, Any, Any]] = []
        if self.store and self.store.exists():
            # Keep what the checkpoint covers; later steps are recomputed after the resume.
            saved = latest_checkpoint()
            entries = [json.loads(line) for line in self.store.read_text().splitlines() if line]
            entries = [e for e in entries if e["step"] <= saved]
            self.store.write_text("".join(json.dumps(e) + "\n" for e in entries))
            self.pending = [(e["step"], e["data"], e.get("backend")) for e in entries]

    def log(self, data: Any, step: int, backend: Any = None) -> None:
        if self.store:
            entry = {"step": step, "data": data, **({"backend": backend} if backend else {})}
            with open(self.store, "a") as f:
                f.write(json.dumps(entry, default=_plain) + "\n")
        self.pending.append((step, data, backend))
        self.flush()

    def flush(self) -> None:
        saved = self.latest_checkpoint()
        ready = [entry for entry in self.pending if entry[0] <= saved]
        self.pending = [entry for entry in self.pending if entry[0] > saved]
        for step, data, backend in ready:
            self.emit(data, step, backend)
