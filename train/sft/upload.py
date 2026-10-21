"""Upload a run's fp32 weight exports to the Hugging Face Hub, one branch per training step.

Usage: python -m sft.upload --export-dir <ckpt dir>/exports --repo xzAscC/<name> [--private]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from sft.schedule import finished_exports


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
    for step, folder in finished_exports(args.export_dir):
        if args.steps and step not in args.steps:
            continue
        branch = upload_checkpoint(api, folder, args.repo, step, args.private)
        print(f"uploaded step {step} -> {args.repo}@{branch}", flush=True)


if __name__ == "__main__":
    main()
