"""Build the four-class corpus on which the top singular components are run (run_svd_features.py).

Classes with the same number of windows, each window `width` tokens of the model's tokenizer:
  qa       the five benchmarks Pythia is evaluated on (LAMBADA, PIQA, WinoGrande, ARC-Easy, SciQ), one fifth
           each: items with their correct answer, packed whole into windows
  math     the Pile's DM Mathematics
  coding   the Pile's Github
  general  the Pile's Wikipedia (en), Pile-CC and OpenWebText2, one third each
The Pile texts come from its public 10,000-document sample (NeelNanda/pile-10k), the training data of Pythia;
each document gives its first full windows (at most --per-doc, all of them for math, which is the scarce class).
A document is one Pile text, or one window of benchmark items: the unit that is shuffled in the class test.

Output: corpus.safetensors (tokens [windows, width] padded with 0, length, class, doc) and corpus.json.

  uv run python scripts/make_svd_corpus.py --output data/svd_corpus
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoTokenizer

from postdyn.svd_features import TEXT_CLASSES, cut_windows, pack_windows, qa_text

QA = {      # name -> (repo, config, splits in the order they are used)
    "lambada": ("EleutherAI/lambada_openai", "default", ["test"]),
    "piqa": ("baber/piqa", "default", ["validation"]),
    "winogrande": ("allenai/winogrande", "winogrande_xl", ["validation", "train"]),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", ["test"]),
    "sciq": ("allenai/sciq", "default", ["test"]),
}
PILE = {"math": ["DM Mathematics"], "coding": ["Github"], "general": ["Wikipedia (en)", "Pile-CC", "OpenWebText2"]}
PILE_REPO = "NeelNanda/pile-10k"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", default="EleutherAI/pythia-160m")
    parser.add_argument("--windows", type=int, default=780, help="windows per class")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--per-doc", type=int, default=2, help="windows per Pile document (math: all)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    def encode(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    rows: list[tuple[list[int], str, str, int]] = []      # (window, class, source, document)
    documents = 0
    joiner = encode("\n\n")
    share = args.windows // len(QA)
    for name, (repo, config, splits) in QA.items():
        windows: list[list[int]] = []
        for split in splits:
            if len(windows) >= share:
                break
            items = list(load_dataset(repo, config, split=split))
            rng.shuffle(items)
            windows += pack_windows([encode(qa_text(name, item)) for item in items], args.width, joiner)
        if len(windows) < share:
            raise SystemExit(f"{name}: only {len(windows)} windows, {share} needed")
        for window in windows[:share]:
            rows.append((window, "qa", name, documents))
            documents += 1

    pile: dict[str, list[str]] = {}
    for item in load_dataset(PILE_REPO, split="train"):
        pile.setdefault(item["meta"]["pile_set_name"], []).append(item["text"])
    for label, sources in PILE.items():
        share = args.windows // len(sources)
        for source in sources:
            texts = pile[source][:]
            rng.shuffle(texts)
            taken = 0
            for text in texts:
                windows = cut_windows(encode(text), args.width, None if label == "math" else args.per_doc)
                windows = windows[: share - taken]
                rows += [(window, label, source, documents) for window in windows]
                documents += bool(windows)
                taken += len(windows)
                if taken == share:
                    break
            if taken < share:
                raise SystemExit(f"{source}: only {taken} windows, {share} needed")

    tokens = torch.zeros(len(rows), args.width, dtype=torch.int32)
    for index, (window, *_rest) in enumerate(rows):
        tokens[index, : len(window)] = torch.tensor(window, dtype=torch.int32)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    save_file({
        "tokens": tokens,
        "length": torch.tensor([len(r[0]) for r in rows], dtype=torch.int32),
        "class": torch.tensor([TEXT_CLASSES.index(r[1]) for r in rows], dtype=torch.int8),
        "doc": torch.tensor([r[3] for r in rows], dtype=torch.int32),
    }, str(out / "corpus.safetensors"))
    summary: dict[str, Any] = {"tokenizer": args.tokenizer, "width": args.width, "classes": list(TEXT_CLASSES),
                               "seed": args.seed, "sources": [r[2] for r in rows], "per_class": {}, "per_source": {}}
    for window, label, source, document in rows:
        for key, name in (("per_class", label), ("per_source", source)):
            entry = summary[key].setdefault(name, {"windows": 0, "tokens": 0, "documents": set()})
            entry["windows"] += 1
            entry["tokens"] += len(window)
            entry["documents"].add(document)
    for key in ("per_class", "per_source"):
        for entry in summary[key].values():
            entry["documents"] = len(entry["documents"])
    (out / "corpus.json").write_text(json.dumps(summary, ensure_ascii=False) + "\n")
    for key in ("per_class", "per_source"):
        for name, entry in summary[key].items():
            print(f"{key[4:]:7s} {name:16s} {entry}", flush=True)


if __name__ == "__main__":
    main()
