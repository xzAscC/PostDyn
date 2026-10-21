"""Upload a run's fp32 weight exports to the Hugging Face Hub, one branch per training step.

Usage: python -m sft.upload --export-dir <ckpt dir>/exports --repo xzAscC/<name> [--private]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from sft.schedule import EXPORT_DONE, finished_exports

# Exports already on the Hub, one "<step> <DONE mtime>" line each, in the export dir. The time
# tells a re-export of the same step (after a resume) from the one that was uploaded.
UPLOADED = "uploaded.txt"


def uploaded_steps(export_dir: str | Path) -> dict[int, int | None]:
    path = Path(export_dir) / UPLOADED
    if not path.exists():
        return {}
    entries = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return {int(e[0]): int(e[1]) if len(e) > 1 else None for e in entries}


def mark_uploaded(export_dir: str | Path, step: int, stamp: int | None = None) -> None:
    with open(Path(export_dir) / UPLOADED, "a") as f:
        f.write(f"{step} {stamp}\n" if stamp is not None else f"{step}\n")


def export_stamp(folder: Path) -> int:
    return (folder.parent / EXPORT_DONE).stat().st_mtime_ns


def upload_checkpoint(api: Any, folder: str | Path, repo_id: str, step: int, private: bool) -> str:
    """Upload one checkpoint folder to branch ``step{step}`` of ``repo_id``; return the branch."""
    branch = f"step{step}"
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.create_branch(repo_id, branch=branch, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(folder),
        revision=branch,
        commit_message=f"Checkpoint at step {step}",
    )
    return branch


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--steps", type=int, nargs="*", help="only these steps (default: all)")
    args = parser.parse_args()

    api = HfApi()
    done = uploaded_steps(args.export_dir)
    for step, folder in finished_exports(args.export_dir):
        stamp = export_stamp(folder)
        if done.get(step, -1) in (stamp, None) or (args.steps and step not in args.steps):
            continue
        branch = upload_checkpoint(api, folder, args.repo, step, args.private)
        mark_uploaded(args.export_dir, step, stamp)
        print(f"uploaded step {step} -> {args.repo}@{branch}", flush=True)


if __name__ == "__main__":
    main()
