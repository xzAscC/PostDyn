"""Which optimizer steps get a full fp32 weight export for the weight analysis, and where.

Layout: <export dir>/step_<n>/huggingface/ holds the weights; <export dir>/step_<n>/DONE
marks an export that is completely written.
"""

from __future__ import annotations

import re
from pathlib import Path

EXPORT_DONE = "DONE"
STEP_DIR = re.compile(r"step_(\d+)$")


def should_export(step: int, dense_until: int, every: int) -> bool:
    """Every step up to ``dense_until``, then every ``every`` steps (0 turns a part off)."""
    return 1 <= step <= dense_until or (every > 0 and step > 0 and step % every == 0)


def finished_exports(export_dir: str | Path) -> list[tuple[int, Path]]:
    """(step, huggingface folder) of every completely written export, by step."""
    root = Path(export_dir)
    if not root.is_dir():
        return []
    found = []
    for path in root.iterdir():
        match = STEP_DIR.match(path.name)
        if match and (path / EXPORT_DONE).exists():
            found.append((int(match.group(1)), path / "huggingface"))
    return sorted(found)
