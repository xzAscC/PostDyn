"""Upload a run's fp32 weight exports to the Hugging Face Hub, one branch per training step.

Usage: python -m sft.upload --export-dir <ckpt dir>/exports --repo xzAscC/<name> [--private]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from sft.schedule import finished_exports

UPLOADED = "uploaded.txt"  # steps already on the Hub, one per line, in the export dir


def uploaded_steps(export_dir: str | Path) -> set[int]:
    path = Path(export_dir) / UPLOADED
    return {int(line) for line in path.read_text().split()} if path.exists() else set()


def mark_uploaded(export_dir: str | Path, step: int) -> None:
    with open(Path(export_dir) / UPLOADED, "a") as f:
        f.write(f"{step}\n")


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
        if step in done or (args.steps and step not in args.steps):
            continue
        branch = upload_checkpoint(api, folder, args.repo, step, args.private)
        mark_uploaded(args.export_dir, step)
        print(f"uploaded step {step} -> {args.repo}@{branch}", flush=True)


if __name__ == "__main__":
    main()
