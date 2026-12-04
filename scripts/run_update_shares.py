"""Where the update lands between neighbouring checkpoints, along chains of checkpoints of one model.

The first quantity of experiment a (postdyn.svd_dynamics.update_shares) for models too large to decompose at
every checkpoint: per segment of a chain, the squared change per weight of each layer's attention and MLP
projection matrices, and its share of the sum over all groups. `changed` is the fraction of a group's weights
whose stored value changed at all: checkpoints saved in bfloat16 lose every update smaller than half the
spacing between neighbouring values, which matters in the short segments of an RL stage.

The config lists chains; a chain is an ordered list of points {"step", "repo", "revision"} (read from the
Hugging Face cache, nothing is downloaded) or {"step", "path"}; a checkpoint is a folder with model.safetensors,
or with model.safetensors.index.json and the shards it names. Segments join neighbouring points; a segment
whose record exists is skipped, a record of a pair that is no longer a segment is dropped, and a point that
is not in the cache yet ends its chain for this run.
Output: <output>/<chain>.jsonl, one record per segment.

  python scripts/run_update_shares.py --config configs/olmo3_7b_chains.json --output OUT [--chains stage1 sft]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch
from safetensors import safe_open

from postdyn.persistence import append_jsonl, read_jsonl, write_jsonl
from postdyn.svd_dynamics import projection_groups


def folder_of(point: dict[str, Any]) -> Path | None:
    """The folder with the point's safetensors files, None while it is not there."""
    if "path" in point:
        folder = Path(point["path"])
    else:
        from huggingface_hub.constants import HF_HUB_CACHE

        cache = Path(HF_HUB_CACHE) / f"models--{point['repo'].replace('/', '--')}"
        ref = cache / "refs" / point["revision"]
        if not ref.is_file():
            return None
        folder = cache / "snapshots" / ref.read_text().strip()
    # complete: every shard that the index names, or the single file; a snapshot that is still being downloaded
    # holds only some of its shards
    index = folder / "model.safetensors.index.json"
    names = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    return folder if all((folder / name).exists() for name in names) else None


def load(folder: Path) -> dict[str, torch.Tensor]:
    """The projection matrices of a checkpoint, in their stored dtype, on the CPU."""
    state: dict[str, torch.Tensor] = {}
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(str(file), "pt") as handle:
            shapes = {name: handle.get_slice(name).get_shape() for name in handle.keys()}
            for names in projection_groups(shapes).values():
                for name in names:
                    state[name] = handle.get_tensor(name)
    return state


def segment(prev: dict[str, torch.Tensor], cur: dict[str, torch.Tensor], device: str) -> dict[str, Any]:
    if set(prev) != set(cur):
        raise KeyError(f"the two checkpoints hold different matrices: {sorted(set(prev) ^ set(cur))[:3]}")
    groups = projection_groups({name: tensor.shape for name, tensor in cur.items()})
    q: dict[str, float] = {}
    changed: dict[str, float] = {}
    for group, names in groups.items():
        total = moved = count = 0.0
        for name in names:
            difference = cur[name].to(device, torch.float32) - prev[name].to(device, torch.float32)
            total += float(difference.double().square().sum())
            moved += float(difference.count_nonzero())
            count += difference.numel()
        q[group], changed[group] = total / count, moved / count
    whole = sum(q.values())
    return {"shares": {"q": q, "share": {g: v / whole if whole else 0.0 for g, v in q.items()}}, "changed": changed}


def keep_neighbours(records: Path, steps: list[int]) -> set[tuple[int, int]]:
    """The segments of the chain already in the records file. Records of pairs that are no longer neighbours
    (a point was added to or removed from the chain) are dropped from the file, the rest kept in chain order."""
    pairs = list(zip(steps, steps[1:]))
    found = read_jsonl(records, repair=True)
    kept = sorted((r for r in found if (r["prev"], r["step"]) in pairs), key=lambda r: pairs.index((r["prev"], r["step"])))
    if kept != found:
        write_jsonl(records, kept)
    return {(r["prev"], r["step"]) for r in kept}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chains", nargs="*", help="only these chains (default: all)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        print(message, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as handle:
            _ = handle.write(message + "\n")

    for chain in json.loads(Path(args.config).read_text())["chains"]:
        if args.chains and chain["name"] not in args.chains:
            continue
        records = out / f"{chain['name']}.jsonl"
        done = keep_neighbours(records, [point["step"] for point in chain["points"]])
        held: tuple[int, dict[str, torch.Tensor]] | None = None      # the last checkpoint loaded, for the next segment
        for before, after in zip(chain["points"], chain["points"][1:]):
            if (before["step"], after["step"]) in done:
                continue
            folders = folder_of(before), folder_of(after)
            if folders[0] is None or folders[1] is None:
                missing = before if folders[0] is None else after
                log(f"{chain['name']}: step {missing['step']} is not in the cache yet; the chain stops here")
                break
            start = time.time()
            prev = held[1] if held and held[0] == before["step"] else load(folders[0])
            cur = load(folders[1])
            record = {"chain": chain["name"], "prev": before["step"], "step": after["step"], **segment(prev, cur, args.device)}
            append_jsonl(records, record)
            held = (after["step"], cur)
            share = record["shares"]["share"]
            attention = sum(value for group, value in share.items() if group.endswith(".attn"))
            log(f"{chain['name']}: {before['step']} -> {after['step']} attention share {attention:.3f} "
                f"({time.time() - start:.0f} s)")
    log("done")


if __name__ == "__main__":
    main()
