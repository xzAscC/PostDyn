"""How much of a small update survives storage in bfloat16: a check for the differences of run_svd_dynamics.py.

A checkpoint saved in bfloat16 holds bf16(W_0 + D) for an update D of the weights W_0, so a small D is partly
lost and the stored difference bf16(W_0 + D) - W_0 is D plus rounding noise. Here D is the first segment of a
chain of a Llama-style model (W_0 its first checkpoint, W_0 + D its second), shrunk by each scale s. For
W_down and for the OV matrix of each head, the stored difference of s D is compared with the exact one:
  changed   share of the stored weights that moved at all
  overlap   overlap of the two top write subspaces (the top k of run_svd_dynamics.py)
  matched   share of the top components of the stored difference with a partner among the top components
            of the exact one (kept or reordered at threshold 0.5)
Output: one JSON line per scale with the means over the matrices of each part and the root mean square of s D.

  python scripts/check_bf16_rounding.py --chain configs/olmo3_7b_chains.json sft --output OUT.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch

from postdyn.persistence import append_jsonl
from postdyn.svd_dynamics import (
    GRAM_FROM,
    Factors,
    decompose,
    difference,
    llama_matrices,
    llama_names,
    match_components,
    rank_of,
    subspace_overlap,
    top_count,
)
from scripts.run_svd_dynamics import chain_checkpoints, load_tensors


def stored(base: Factors, update: Factors, scale: float) -> Factors:
    """The factors a bfloat16 checkpoint holds after `scale` times the update."""
    return tuple((b + scale * u).to(torch.bfloat16).to(b.dtype) for b, u in zip(base, update))


def compare(base: Factors, update: Factors, scale: float, gram_from: int = GRAM_FROM) -> dict[str, float]:
    """changed, overlap and matched of one matrix at one scale; overlap and matched are 0 when nothing moved."""
    kept = stored(base, update, scale)
    changed = sum(float((k != b).sum()) for k, b in zip(kept, base)) / sum(b.numel() for b in base)
    if changed == 0:
        return {"changed": 0.0, "overlap": 0.0, "matched": 0.0}
    exact = tuple(b + scale * u for b, u in zip(base, update))
    a, b = decompose(difference(exact, base), gram_from), decompose(difference(kept, base), gram_from)
    k = top_count(rank_of(base))
    counts = match_components(a, b, k)["counts"]
    return {"changed": changed, "overlap": subspace_overlap(a.u[:, :k], b.u[:, :k]),
            "matched": (counts["kept"] + counts["reordered"]) / k}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chain", nargs=2, required=True, metavar=("CONFIG", "NAME"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--scales", nargs="+", type=float, default=[1, 0.3, 0.1, 0.03, 0.01, 0.003])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gram-from", type=int, default=GRAM_FROM)
    args = parser.parse_args(argv)

    first, second = list(chain_checkpoints(*args.chain).values())[:2]
    config = json.loads((first / "config.json").read_text())
    layers, heads = int(config["num_hidden_layers"]), int(config["num_attention_heads"])
    states = [load_tensors(folder, llama_names(layers), args.device, torch.float32) for folder in (first, second)]
    base, cur = (llama_matrices(state, layers, heads) for state in states)
    for scale in args.scales:
        record: dict[str, Any] = {"chain": args.chain[1], "scale": scale}
        for part in ("down", "ov"):
            names = [name for name in base if name.endswith(part)]
            updates = {name: tuple(c - b for c, b in zip(cur[name], base[name])) for name in names}
            found = [compare(base[name], updates[name], scale, args.gram_from) for name in names]
            square = sum(float((scale * u).double().square().sum()) for update in updates.values() for u in update)
            count = sum(u.numel() for update in updates.values() for u in update)
            record[part] = {key: sum(row[key] for row in found) / len(found) for key in ("changed", "overlap", "matched")}
            record[part]["rms"] = (square / count) ** 0.5
        append_jsonl(args.output, record)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
