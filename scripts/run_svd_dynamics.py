"""Follow the singular components of a model's weights through all checkpoints of a training run.

For each checkpoint t and each matrix (per layer the MLP's W_down and W_up, per head the OV matrix), on the
weight W_t and on the difference dW_t = W_t - W_0 from the first checkpoint:
  the singular values; the overlap of the top-k write subspace with the previous and with the final checkpoint;
  the classes (kept, reordered, entered, mixed, new) of the top components relative to the previous checkpoint.
Per pair of neighbouring checkpoints also the share of the update that lands on each layer's attention and MLP.
Llama-style models (OLMo) have W_down and OV only, and their update shares come from run_update_shares.py: all
their projection matrices do not fit on a GPU beside the decompositions.

Output directory:
  steps.jsonl                one record per checkpoint (resume: finished steps are skipped; with records made
                             for another list of checkpoints, as after --limit, the run stops unless --redo)
  steps/step<N>.safetensors  singular values and, at threshold 0.5, the partner of each top component
  basis/step<N>.safetensors  top-k u, s, v of W_t per matrix (for the activations of experiment b)
  run.log

  uv run python scripts/run_svd_dynamics.py --model EleutherAI/pythia-160m --output logs/svd/pythia-160m
  uv run python scripts/run_svd_dynamics.py --root DIR --output OUT     # DIR/step<N>/{model.safetensors,config.json}
  uv run python scripts/run_svd_dynamics.py --chain configs/olmo3_7b_chains.json sft --output OUT --no-basis
Checkpoints of --model are read from the Hugging Face cache (revisions step<N>); nothing is downloaded. A chain
(see run_update_shares.py) lists its checkpoints itself; its first one is W_0.
--shard i/n takes the i-th of n blocks of neighbouring checkpoints, so n jobs can share a run: a block writes
steps.<i>of<n>.jsonl, and steps.jsonl is put together when all blocks are done.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from postdyn.persistence import append_jsonl, read_jsonl, write_jsonl
from postdyn.svd_dynamics import (
    CLASSES,
    GRAM_FROM,
    TAUS,
    Factors,
    Svd,
    decompose,
    difference,
    llama_matrices,
    llama_names,
    match_components,
    neox_groups,
    neox_matrices,
    rank_of,
    subspace_overlap,
    top_count,
    update_shares,
)

DETAIL_TAU = 0.5      # the threshold whose partners are saved per component


def find_checkpoints(root: str | None, model: str | None) -> dict[int, Path]:
    """Step -> folder with model.safetensors and config.json, from a directory or from the Hugging Face cache."""
    found: dict[int, Path] = {}
    if root:
        folders = {p.name: p for p in Path(root).iterdir() if p.is_dir()}
    else:
        from huggingface_hub.constants import HF_HUB_CACHE

        cache = Path(HF_HUB_CACHE) / f"models--{str(model).replace('/', '--')}"
        folders = {ref.name: cache / "snapshots" / ref.read_text().strip() for ref in (cache / "refs").iterdir()}
    for name, folder in folders.items():
        match = re.fullmatch(r"step_?(\d+)", name)
        if match and (folder / "model.safetensors").is_file() and (folder / "config.json").is_file():
            found[int(match.group(1))] = folder
    return dict(sorted(found.items()))


def chain_checkpoints(config: str, name: str) -> dict[int, Path]:
    """Step -> folder of the points of one chain of a chains file; all of them must be there."""
    from scripts.run_update_shares import folder_of

    points = next(chain for chain in json.loads(Path(config).read_text())["chains"] if chain["name"] == name)["points"]
    found = {int(point["step"]): folder_of(point) for point in points}
    missing = [step for step, folder in found.items() if folder is None]
    if missing:
        raise SystemExit(f"chain {name}: steps {missing} are not in the cache")
    return found      # type: ignore[return-value]


def read_records(file: Path, repair: bool = False) -> list[dict[str, Any]]:
    """The records of a file. Those of before 2026-12 do not name their first checkpoint: it is the step of the
    file's record without a previous step, and unknown (None) in a block file that does not hold that record."""
    found = read_jsonl(file, repair=repair)
    first = next((record["step"] for record in found if "prev" not in record), None)
    return [{"first": first, **record} for record in found]


def current(record: dict[str, Any], steps: list[int]) -> bool:
    """Whether a record was made for this list of checkpoints: its differences from the first checkpoint, its
    overlap with the final one and its classes relative to the previous one hold only for a list with the same
    first, final and previous step."""
    step = record["step"]
    if step not in steps or record["final"] != steps[-1] or record["first"] != steps[0]:
        return False
    index = steps.index(step)
    return record.get("prev") == (steps[index - 1] if index else None)


def merge_blocks(out: Path, steps: list[int]) -> bool:
    """Put steps.jsonl together from the block files, once they hold every step."""
    found = {record["step"]: record
             for file in out.glob("steps.*of*.jsonl") for record in read_records(file) if current(record, steps)}
    if set(found) != set(steps):
        return False
    write_jsonl(out / "steps.jsonl", [found[step] for step in steps])
    return True


def load_tensors(folder: Path, names: list[str], device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """The named tensors of a checkpoint, from its safetensors files (one, or several shards)."""
    wanted, state = set(names), {}
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(str(file), "pt", device=device) as handle:
            for name in wanted.intersection(handle.keys()):
                state[name] = handle.get_tensor(name).to(dtype)
    if len(state) != len(wanted):
        raise KeyError(f"{sorted(wanted - set(state))[:3]} not found in {folder}")
    return state


class Run:
    """The state that goes from one checkpoint to the next."""

    def __init__(self, checkpoints: dict[int, Path], device: str, dtype: torch.dtype, hold: str | None = None,
                 gram_from: int = GRAM_FROM) -> None:
        self.checkpoints, self.device, self.dtype = checkpoints, device, dtype
        self.hold, self.gram_from = hold or device, gram_from      # hold: where the last decompositions wait
        self.steps = list(checkpoints)
        first = checkpoints[self.steps[0]]
        config = json.loads((first / "config.json").read_text())
        self.layers, self.heads = int(config["num_hidden_layers"]), int(config["num_attention_heads"])
        with safe_open(str(sorted(first.glob("*.safetensors"))[0]), "pt") as handle:
            self.neox = any(name.startswith("gpt_neox.") for name in handle.keys())
        self.groups = neox_groups(self.layers) if self.neox else {}
        self.names = sorted({name for names in self.groups.values() for name in names}) if self.neox else llama_names(self.layers)
        self.base = self.matrices(self.load(self.steps[0]))
        # the top write directions of the last checkpoint, for the overlap with the final subspace
        last = self.matrices(self.load(self.steps[-1]))
        self.final: dict[tuple[str, str], torch.Tensor] = {}
        for name, factors in last.items():
            k = top_count(rank_of(factors))
            self.final["W", name] = self.decompose(factors).u[:, :k].clone()      # clone: let go of the rest of U
            if not all(torch.equal(now, start) for now, start in zip(factors, self.base[name])):
                self.final["dW", name] = self.decompose(difference(factors, self.base[name])).u[:, :k].clone()

    def load(self, step: int) -> dict[str, torch.Tensor]:
        return load_tensors(self.checkpoints[step], self.names, self.device, self.dtype)

    def matrices(self, state: dict[str, torch.Tensor]) -> dict[str, Factors]:
        return (neox_matrices if self.neox else llama_matrices)(state, self.layers, self.heads)

    def decompose(self, factors: Factors) -> Svd:
        return decompose(factors, self.gram_from)

    def analyse(
        self, step: int, prev: dict[str, Any] | None
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
        """(record, tensors of steps/, tensors of basis/, what the next step needs) for one checkpoint."""
        state = self.load(step)
        record: dict[str, Any] = {"step": step, "first": self.steps[0], "final": self.steps[-1], "matrices": {}}
        if prev:
            record["prev"] = prev["step"]
            if self.groups:
                record["shares"] = update_shares(prev["state"], state, self.groups)
        tensors: dict[str, torch.Tensor] = {}
        basis: dict[str, torch.Tensor] = {}
        svds: dict[tuple[str, str], Svd] = {}
        for name, factors in self.matrices(state).items():
            k = top_count(rank_of(factors))
            entry: dict[str, Any] = {"k": k}
            kinds = {"W": factors}
            # no difference at the first checkpoint, nor while the weights still equal it (a zero learning rate)
            if not all(torch.equal(now, start) for now, start in zip(factors, self.base[name])):
                kinds["dW"] = difference(factors, self.base[name])
            for kind, kind_factors in kinds.items():
                svd = self.decompose(kind_factors)
                if not bool(torch.isfinite(svd.s).all()):
                    raise FloatingPointError(f"non-finite singular values: step {step}, {kind} of {name}")
                tensors[f"sv/{kind}/{name}"] = svd.s.float().cpu()
                result: dict[str, Any] = {}
                if (kind, name) in self.final:
                    result["overlap_final"] = subspace_overlap(svd.u[:, :k], self.final[kind, name])
                before = prev["svds"].get((kind, name)) if prev else None
                if before is not None:
                    before = Svd(*(x.to(self.device) for x in (before.u, before.s, before.v)))
                    result["overlap_prev"] = subspace_overlap(before.u[:, :k], svd.u[:, :k])
                    result["match"] = {}
                    for tau in TAUS:
                        matched = match_components(before, svd, k, tau)
                        result["match"][str(tau)] = matched["counts"]
                        if tau == DETAIL_TAU:
                            key = f"match/{kind}/{name}"
                            tensors[f"{key}/partner"] = torch.tensor(matched["partner"], dtype=torch.int32)
                            tensors[f"{key}/similarity"] = torch.tensor(matched["similarity"])
                            tensors[f"{key}/inside"] = torch.tensor(matched["inside"])
                            tensors[f"{key}/flip"] = torch.tensor(matched["flip"], dtype=torch.int8)
                            tensors[f"{key}/class"] = torch.tensor(
                                [CLASSES.index(c) for c in matched["class"]], dtype=torch.int8)
                entry[kind] = result
                if kind == "W":
                    basis[f"{name}/u"] = svd.u[:, :k].float().cpu().contiguous()
                    basis[f"{name}/s"] = svd.s[:k].float().cpu().contiguous()
                    basis[f"{name}/v"] = svd.v[:, :k].float().cpu().contiguous()
                svds[kind, name] = Svd(*(x.to(self.hold) for x in (svd.u, svd.s, svd.v)))
            record["matrices"][name] = entry
        # the next step needs the weights only for the update shares
        return record, tensors, basis, {"step": step, "state": state if self.groups else None, "svds": svds}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Hugging Face repo whose step<N> revisions are in the cache")
    source.add_argument("--root", help="directory with one folder step<N> per checkpoint")
    source.add_argument("--chain", nargs=2, metavar=("CONFIG", "NAME"), help="one chain of a chains file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--basis-dir", help="where the top-k bases go (default: <output>/basis)")
    parser.add_argument("--no-basis", action="store_true", help="do not save the top-k bases")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--hold", help="device that keeps the previous checkpoint's decompositions (default: --device)")
    parser.add_argument("--gram-from", type=int, default=GRAM_FROM,
                        help="decompose dense matrices with a smaller side above this through the Gram matrix")
    parser.add_argument("--shard", default="0/1", help="i/n: the i-th of n blocks of neighbouring checkpoints")
    parser.add_argument("--limit", type=int, help="only the first N checkpoints (smoke test)")
    parser.add_argument("--redo", action="store_true",
                        help="make again the records that were made for another list of checkpoints (default: stop)")
    args = parser.parse_args(argv)

    out = Path(args.output)
    basis_dir = None if args.no_basis else Path(args.basis_dir) if args.basis_dir else out / "basis"
    for folder in (out / "steps", basis_dir):
        if folder:
            folder.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        print(message, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as handle:
            _ = handle.write(message + "\n")

    checkpoints = chain_checkpoints(*args.chain) if args.chain else find_checkpoints(args.root, args.model)
    if args.limit:
        checkpoints = dict(list(checkpoints.items())[: args.limit])
    if not checkpoints:
        raise SystemExit("no checkpoints found")
    steps = list(checkpoints)
    part, parts = (int(x) for x in args.shard.split("/"))
    size = -(-len(steps) // parts)      # blocks of neighbours: a block needs one step outside it, the one before
    mine = set(steps[part * size : (part + 1) * size])
    whole = out / "steps.jsonl"
    records = whole if parts == 1 else out / f"steps.{part}of{parts}.jsonl"
    done: set[int] = set()
    for file in {whole, records}:
        found = read_records(file, repair=file == records)      # only this job writes its records file
        kept = [record for record in found if current(record, steps)]
        if len(kept) < len(found) and not args.redo:      # a record may be hours of work: none is removed unasked
            raise SystemExit(f"{file}: {len(found) - len(kept)} of {len(found)} records were made for another list of "
                             f"checkpoints (now {len(steps)}, steps {steps[0]}..{steps[-1]}): use another --output, "
                             "or --redo to make them again")
        if len(kept) < len(found) and file == records:
            write_jsonl(file, kept)
        elif len(kept) < len(found):      # the blocks put it together again
            file.unlink(missing_ok=True)
            continue
        done |= {record["step"] for record in kept}
    source = args.model or args.root or " ".join(args.chain)
    log(f"{source}: {len(steps)} checkpoints, steps {steps[0]}..{steps[-1]}, block {args.shard}, "
        f"{len(mine & done)} of {len(mine)} done, {args.device} {args.dtype}")
    if mine <= done:
        if parts > 1 and not whole.is_file():      # two blocks that ended together may both have left it out
            _ = merge_blocks(out, steps)
        return
    run = Run(checkpoints, args.device, getattr(torch, args.dtype), args.hold, args.gram_from)
    prev: dict[str, Any] | None = None
    for index, step in enumerate(steps):
        if step in done or step not in mine:
            continue
        if index > 0 and (prev is None or prev["step"] != steps[index - 1]):
            *_, prev = run.analyse(steps[index - 1], None)      # the previous checkpoint is needed again, not written again
        start = time.time()
        record, tensors, basis, prev = run.analyse(step, prev)
        save_file(tensors, str(out / "steps" / f"step{step}.safetensors"))
        if basis_dir:
            save_file(basis, str(basis_dir / f"step{step}.safetensors"))
        append_jsonl(records, record)      # last: a record means the step's files are complete
        log(f"step {step} ({index + 1}/{len(steps)}) {time.time() - start:.1f} s")
    log("all steps done" if parts == 1 or merge_blocks(out, steps) else f"block {args.shard} done")


if __name__ == "__main__":
    main()
