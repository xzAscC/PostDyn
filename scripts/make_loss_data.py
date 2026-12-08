"""Fixed token sets from a model's own training data, for the loss part of run_checkpoint_pass.py.

  pre   documents of a pretraining corpus, joined with the end-of-text token and cut into rows of --length
        tokens; every token after the first of a row is predicted. The corpus's source folders are sampled in
        proportion to their size (--sources folders at most, drawn with that weight), and only the beginning of
        one file per folder is read.
  sft   chat examples of an SFT set, put through the model's chat template; only the assistant's tokens are
        predicted. Rows are padded with -1.
Output: one safetensors file with tokens (int32, rows x length) and mask (uint8: 1 where the token is predicted),
and a JSON file beside it that says where the rows came from.

  python scripts/make_loss_data.py pre --dataset allenai/olmo-mix-1124 --tokenizer allenai/OLMo-2-0425-1B \
      --output data/olmo2-pre.safetensors
  python scripts/make_loss_data.py sft --dataset allenai/tulu-3-sft-olmo-2-mixture-0225 \
      --tokenizer allenai/OLMo-2-0425-1B-SFT --output data/olmo2-sft.safetensors
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from safetensors.numpy import save_file

UA = "weight-analysis loss sample (reads the start of a few files)"


def documents(fs: Any, path: str) -> Iterator[dict[str, Any]]:
    """Records of a .jsonl(.gz/.zst/.zstd) file, read from its beginning only as far as needed."""
    handle = fs.open(path, "rb", block_size=4 << 20)
    if path.endswith(".gz"):
        stream: Any = gzip.GzipFile(fileobj=handle)
    elif path.endswith((".zst", ".zstd")):
        import zstandard

        stream = zstandard.ZstdDecompressor().stream_reader(handle)
    else:
        stream = handle
    for line in io.TextIOWrapper(stream, encoding="utf-8", errors="replace"):
        if line.strip():
            yield json.loads(line)


def folder_of(path: str) -> str:
    parts = path.split("/")
    return "/".join(parts[:2]) if len(parts) > 2 else parts[0]


def pretraining(args: argparse.Namespace, tokenizer: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from huggingface_hub import HfApi, HfFileSystem

    files = [f for f in HfApi().list_repo_tree(args.dataset, repo_type="dataset", recursive=True, path_in_repo=args.subdir)
             if hasattr(f, "size") and re.search(r"\.(jsonl?|json\.gz|jsonl\.gz|jsonl\.zst|json\.zst|zstd|zst|gz)$", f.path)]
    by: dict[str, list[Any]] = defaultdict(list)
    for f in files:
        by[folder_of(f.path)].append(f)
    size = {folder: sum(f.size for f in fs) for folder, fs in by.items()}
    rng = random.Random(args.seed)
    folders = sorted(size)
    # draw folders with probability proportional to their size; each draw is worth an equal share of the rows
    draws = rng.choices(folders, weights=[size[f] for f in folders], k=args.sources)
    rows_of = defaultdict(int)
    for i, folder in enumerate(draws):
        rows_of[folder] += args.rows // args.sources + (1 if i < args.rows % args.sources else 0)
    fs = HfFileSystem()
    eos = tokenizer.eos_token_id
    rows: list[list[int]] = []
    origin: dict[str, Any] = {}
    for folder, want in sorted(rows_of.items()):
        path = sorted(by[folder], key=lambda f: f.path)[0].path
        buffer: list[int] = []
        got: list[list[int]] = []
        for doc in documents(fs, f"datasets/{args.dataset}/{path}"):
            text = doc.get(args.field) or ""
            if not text:
                continue
            buffer += tokenizer(text, add_special_tokens=False)["input_ids"] + [eos]
            while len(buffer) >= args.length and len(got) < want:
                got.append(buffer[: args.length])
                buffer = buffer[args.length:]
            if len(got) >= want:
                break
        rows += got
        origin[path] = len(got)
        print(f"{path}: {len(got)} rows", flush=True)
        time.sleep(1)
    rng.shuffle(rows)
    tokens = np.array(rows, dtype=np.int32)
    mask = np.ones_like(tokens, dtype=np.uint8)
    return tokens, mask, {"files": origin, "folders": len(by), "bytes_by_folder_sampled": {f: size[f] for f in rows_of}}


def chat(args: argparse.Namespace, tokenizer: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f.path for f in HfApi().list_repo_tree(args.dataset, repo_type="dataset", recursive=True)
                   if hasattr(f, "size") and f.path.endswith(".parquet"))
    rng = random.Random(args.seed)
    picked = sorted(rng.sample(files, min(args.files, len(files))))
    examples: list[Any] = []
    for path in picked:
        local = hf_hub_download(args.dataset, path, repo_type="dataset")
        examples += pq.read_table(local, columns=[args.field]).column(args.field).to_pylist()
        time.sleep(1)
    rng.shuffle(examples)
    tokens = np.full((args.rows, args.length), -1, dtype=np.int32)
    mask = np.zeros((args.rows, args.length), dtype=np.uint8)
    row = 0
    for messages in examples:
        if row == args.rows:
            break
        # the characters each assistant turn adds to the rendered chat; the text is tokenized once, and a token
        # is predicted when it starts inside such a span (a token across the boundary counts as prompt)
        text, spans = "", []
        for i, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            before = tokenizer.apply_chat_template(messages[:i], add_generation_prompt=True, tokenize=False)
            after = tokenizer.apply_chat_template(messages[: i + 1], tokenize=False)
            if not after.startswith(before) or len(before) < len(text):
                break      # the template does not extend the prefix: leave the example at what is known
            spans.append((len(before), len(after)))
            text = after
        if not spans:
            continue
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        keep = [int(any(a <= start < b for a, b in spans)) for start, _ in encoded["offset_mapping"]]
        if not any(keep[1 : args.length]):
            continue
        n = min(len(ids), args.length)
        tokens[row, :n] = ids[:n]
        mask[row, :n] = keep[:n]
        row += 1
    return tokens[:row], mask[:row], {"files": picked, "examples_seen": len(examples)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["pre", "sft"])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--subdir", help="pre: only files under this folder of the dataset")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--sources", type=int, default=32, help="pre: folders drawn by size")
    parser.add_argument("--files", type=int, default=1, help="sft: parquet files read")
    parser.add_argument("--field", help="text field (pre: text) or messages field (sft: messages)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.field = args.field or ("text" if args.kind == "pre" else "messages")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokens, mask, origin = (pretraining if args.kind == "pre" else chat)(args, tokenizer)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({"tokens": tokens, "mask": mask}, str(out))
    meta = {"kind": args.kind, "dataset": args.dataset, "subdir": args.subdir, "tokenizer": args.tokenizer,
            "rows": int(tokens.shape[0]), "length": args.length, "predicted": int(mask[:, 1:].sum()), "seed": args.seed,
            **origin}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{out}: {tokens.shape[0]} rows, {meta['predicted']} predicted tokens", flush=True)


if __name__ == "__main__":
    main()
