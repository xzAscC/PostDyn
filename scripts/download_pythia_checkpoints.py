"""Download Pythia step checkpoints (model.safetensors + config.json) into the local Hugging Face cache.

One file at a time, 3 s between requests, early steps first, files already in the cache are skipped without a
request, and the run stops at the first HTTP 429/503 (try again later with a longer wait).
Usage: download_pythia_checkpoints.py <repo> [max_checkpoints]   (HF_USE_TOKEN=1 sends the stored token: higher rate limits)
"""
import os, re, sys, time
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

REPO = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
UA = 'weight-analysis checkpoint download (one file at a time)'
WAIT = 3
TOKEN = None if os.environ.get('HF_USE_TOKEN') else False      # None: the stored token; False: anonymous

api = HfApi(token=TOKEN, user_agent=UA)
steps = sorted(int(b.name[4:]) for b in api.list_repo_refs(REPO).branches if re.fullmatch(r'step\d+', b.name))
steps = steps[:LIMIT] if LIMIT else steps
print(f'{REPO}: {len(steps)} checkpoints', flush=True)
done = t0 = 0
start = time.time()
for step in steps:
    for name in ('config.json', 'model.safetensors'):
        kw = dict(repo_id=REPO, filename=name, revision=f'step{step}')
        try:
            hf_hub_download(**kw, local_files_only=True)        # in the cache already: no request
            continue
        except Exception:
            pass
        time.sleep(WAIT)
        try:
            hf_hub_download(**kw, token=TOKEN, user_agent=UA)
        except HfHubHTTPError as e:
            code = getattr(e.response, 'status_code', None)
            print(f'step{step} {name}: HTTP {code}; stopping', flush=True)
            sys.exit(3 if code in (429, 503) else 1)
    done += 1
    print(f'step{step} ok ({done}/{len(steps)}, {time.time() - start:.0f} s)', flush=True)
print('all done', flush=True)
