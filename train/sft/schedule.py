"""Which optimizer steps get a full weight export for the weight analysis, in which dtype, and where.

Layout: <export dir>/step_<n>/huggingface/ holds the weights (fp32 master weights, or bf16 when
the run names extra fp32 steps); <export dir>/step_<n>/fp32/huggingface/ holds the fp32 master
weights at those steps; <export dir>/step_<n>/DONE marks an export that is completely written.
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


def parse_steps(text: str | None) -> frozenset[int] | None:
    """'50,100,200' -> {50, 100, 200}; None or '' -> None."""
    return frozenset(int(s) for s in text.split(",")) if text else None


def export_copies(
    step: int, dense_until: int, every: int, fp32_steps: frozenset[int] | None
) -> dict[str, str]:
    """Weight copies to save after optimizer step ``step``, as {folder under step_<n>: dtype}.

    Without ``fp32_steps`` (the 1.7B runs) each export step keeps the fp32 master weights in ".".
    With them, each export step keeps bf16 weights in ".", the rounded copy that the forward pass
    and vLLM compute with, and the steps in ``fp32_steps`` also keep the fp32 master weights in
    "fp32", which hold the updates still below bf16 resolution.
    """
    exported = should_export(step, dense_until, every)
    if fp32_steps is None:
        return {".": "fp32"} if exported else {}
    copies = {".": "bf16"} if exported or step in fp32_steps else {}
    if step in fp32_steps:
        copies["fp32"] = "fp32"
    return copies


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
    # every results folder: sft.evaluate names it after the sampling settings (eval_dir_name)
    for path in root.glob("eval*/step_*"):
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
