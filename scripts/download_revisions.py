"""Download chosen revisions of Hugging Face model repos into the cache: weights and config only.

Each line of the list file is "<repo> <revision> [<file> ...]"; lines are taken in order, one file at a time,
with 3 s between revisions. The files named on a line are fetched too: a repo without safetensors weights gives
pytorch_model.bin, which convert_bin_checkpoints.py turns into safetensors. Files already in the cache are not
downloaded again, and the run stops at the first HTTP 429/503 (submit again later).
Usage: download_revisions.py <list file>   (HF_USE_TOKEN=1 sends the stored token: higher rate limits)
"""

from __future__ import annotations

import os
import sys
import time

from huggingface_hub import snapshot_download
from huggingface_hub.utils import HfHubHTTPError

UA = "weight-analysis checkpoint download (one file at a time)"
TOKEN = None if os.environ.get("HF_USE_TOKEN") else False      # None: the stored token; False: anonymous
FILES = ["*.safetensors", "config.json", "model.safetensors.index.json"]

lines = [line.split() for line in open(sys.argv[1], encoding="utf-8") if line.strip() and not line.startswith("#")]
start = time.time()
for count, (repo, revision, *more) in enumerate(lines, 1):
    try:
        snapshot_download(repo, revision=revision, allow_patterns=FILES + more, max_workers=1, token=TOKEN, user_agent=UA)
    except HfHubHTTPError as error:
        code = getattr(error.response, "status_code", None)
        print(f"{repo}@{revision}: HTTP {code}; stopping", flush=True)
        sys.exit(3 if code in (429, 503) else 1)
    print(f"{repo}@{revision} ok ({count}/{len(lines)}, {time.time() - start:.0f} s)", flush=True)
    time.sleep(3)
print("all done", flush=True)
