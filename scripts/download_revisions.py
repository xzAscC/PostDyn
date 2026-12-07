"""Download chosen revisions of Hugging Face model repos into the cache: weights and config only.

Each line of the list file is "<repo> <revision> [<file> ...]"; lines are taken in order, one file at a time,
with 3 s between revisions. The files named on a line are fetched too: a repo without safetensors weights gives
pytorch_model.bin, which convert_bin_checkpoints.py turns into safetensors. A line that ends in "=auto" takes one
copy of the weights, whichever the revision has first: model.safetensors, sharded safetensors, sharded
pytorch_model-*.bin, pytorch_model.bin (Pythia revisions hold several, some only pickles). "=shards" takes the
sharded safetensors first, then the pickles, model.safetensors last: in EleutherAI/pythia-2.8b, step0 to step65000
and some later revisions hold the same model.safetensors, the final model; up to about step26000 pytorch_model.bin
is that model too and the revision's own weights are only in model-*.safetensors, after it pytorch_model.bin.
Files already in the cache are not downloaded again, revisions an earlier job of the list fetched (<list>.fetched)
neither, since they may have been used and deleted; the run stops at the first HTTP 429/503 (submit again later).
Usage: download_revisions.py <list file>   (HF_USE_TOKEN=1 sends the stored token: higher rate limits)
"""

from __future__ import annotations

import os
import sys
import time
from fnmatch import fnmatch
from pathlib import Path

from huggingface_hub import list_repo_files, snapshot_download
from huggingface_hub.utils import HfHubHTTPError

UA = "weight-analysis checkpoint download (one file at a time)"
TOKEN = None if os.environ.get("HF_USE_TOKEN") else False      # None: the stored token; False: anonymous
FILES = ["*.safetensors", "config.json", "model.safetensors.index.json"]
WEIGHTS = ["model.safetensors", "model.safetensors.index.json", "model-*.safetensors",
           "pytorch_model.bin", "pytorch_model.bin.index.json", "pytorch_model-*.bin"]


def weights_of(files: list[str], shards_first: bool = False) -> list[str]:
    """One copy of the weights: the first of these that the revision holds."""
    choices = [["model.safetensors"], ["model.safetensors.index.json", "model-*.safetensors"],
               ["pytorch_model.bin"], ["pytorch_model.bin.index.json", "pytorch_model-*.bin"]]
    if shards_first:
        choices = [choices[1], choices[3], choices[2], choices[0]]
    for patterns in choices:
        if patterns[0] in files:
            return patterns
    raise SystemExit(f"no weights among {files}")


def drop_other_copies(snapshot: Path, chosen: list[str]) -> None:
    """Take out of a snapshot the downloaded weight files that are not the chosen copy, and their blobs when no
    other snapshot links to them. An earlier "=auto" job may have left a model.safetensors there that is not the
    revision's own weights (Pythia 2.8b), and the readers take model.safetensors whenever no index names shards."""
    for file in snapshot.iterdir():
        weight = any(fnmatch(file.name, pattern) for pattern in WEIGHTS)
        if not file.is_symlink() or not weight or any(fnmatch(file.name, pattern) for pattern in chosen):
            continue      # a file that is not a link was converted from the chosen pickle: it stays
        blob = file.resolve()
        file.unlink()
        if not any(link.is_symlink() and link.resolve() == blob for link in snapshot.parent.glob("*/*")):
            blob.unlink(missing_ok=True)


def main() -> None:
    lines = [line.split() for line in open(sys.argv[1], encoding="utf-8") if line.strip() and not line.startswith("#")]
    # revisions fetched by an earlier job of this list are not fetched again: they may have been used and deleted
    progress = sys.argv[1] + ".fetched"
    fetched = set(open(progress, encoding="utf-8").read().splitlines()) if os.path.exists(progress) else set()
    start = time.time()
    for count, (repo, revision, *more) in enumerate(lines, 1):
        if f"{repo} {revision}" in fetched:
            continue
        try:
            patterns = FILES + more
            if more in (["=auto"], ["=shards"]):
                files = list_repo_files(repo, revision=revision, token=TOKEN)
                patterns = ["config.json", *weights_of(files, shards_first=more == ["=shards"])]
            folder = snapshot_download(repo, revision=revision, allow_patterns=patterns, max_workers=1, token=TOKEN,
                                       user_agent=UA)
            if more in (["=auto"], ["=shards"]):
                drop_other_copies(Path(folder), patterns)
        except HfHubHTTPError as error:
            code = getattr(error.response, "status_code", None)
            print(f"{repo}@{revision}: HTTP {code}; stopping", flush=True)
            sys.exit(3 if code in (429, 503) else 1)
        with open(progress, "a", encoding="utf-8") as handle:
            handle.write(f"{repo} {revision}\n")
        print(f"{repo}@{revision} ok ({count}/{len(lines)}, {time.time() - start:.0f} s)", flush=True)
        time.sleep(3)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
