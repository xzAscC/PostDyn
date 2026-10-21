"""Which optimizer steps get a full fp32 weight export for the weight analysis, and where.

Layout: <export dir>/step_<n>/huggingface/ holds the weights; <export dir>/step_<n>/DONE
marks an export that is completely written.
"""

from __future__ import annotations

import re
import shutil
import sys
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


def drop_after_checkpoint(ckpt_dir: str | Path) -> list[int]:
    """Remove exports, upload records and eval results of steps after the resume checkpoint.

    A resumed job redoes those steps (on-policy runs with new samples), so the old files
    belong to an abandoned trajectory; the redone steps are exported and uploaded again.
    """
    from sft.deferred_log import latest_checkpoint_step

    root = Path(ckpt_dir)
    saved = latest_checkpoint_step(root)
    exports = root / "exports"
    dropped = sorted(s for s, _ in _step_dirs(exports) if s > saved)
    for step in dropped:
        shutil.rmtree(exports / f"step_{step}")
    uploaded = exports / "uploaded.txt"
    if uploaded.exists():
        lines = [line for line in uploaded.read_text().splitlines() if line.strip()]
        uploaded.write_text("".join(f"{line}\n" for line in lines if int(line.split()[0]) <= saved))
    evals = root / "eval"
    if evals.is_dir():
        for path in evals.iterdir():
            match = re.match(r"step_(\d+)\.", path.name)
            if match and int(match.group(1)) > saved:
                path.unlink()
    return dropped


def _step_dirs(export_dir: Path) -> list[tuple[int, Path]]:
    if not export_dir.is_dir():
        return []
    return [(int(m.group(1)), p) for p in export_dir.iterdir() if (m := STEP_DIR.match(p.name))]


if __name__ == "__main__":
    # Usage: python -m sft.schedule <ckpt dir>   (run by setup_run before a job starts)
    print(f"dropped steps after the resume checkpoint: {drop_after_checkpoint(sys.argv[1])}")
