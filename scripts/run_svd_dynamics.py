"""Follow the singular components of a model's weights through all checkpoints of a training run.

For each checkpoint t and each matrix (per layer the MLP's W_down and W_up, per head the OV matrix), on the
weight W_t and on the difference dW_t = W_t - W_0 from the first checkpoint:
  the singular values; the overlap of the top-k write subspace with the previous and with the final checkpoint;
  the classes (kept, reordered, entered, mixed, new) of the top components relative to the previous checkpoint.
Per pair of neighbouring checkpoints also the share of the update that lands on each layer's attention and MLP.

Output directory:
  steps.jsonl                one record per checkpoint (resume: finished steps are skipped)
  steps/step<N>.safetensors  singular values and, at threshold 0.5, the partner of each top component
  basis/step<N>.safetensors  top-k u, s, v of W_t per matrix (for the activations of experiment b)
  run.log

  uv run python scripts/run_svd_dynamics.py --model EleutherAI/pythia-160m --output logs/svd/pythia-160m
  uv run python scripts/run_svd_dynamics.py --root DIR --output OUT     # DIR/step<N>/{model.safetensors,config.json}
Checkpoints of --model are read from the Hugging Face cache (revisions step<N>); nothing is downloaded.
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
from safetensors.torch import load_file, save_file

from postdyn.persistence import append_jsonl
from postdyn.svd_dynamics import (
    CLASSES,
    TAUS,
    Factors,
    Svd,
    decompose,
    difference,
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


class Run:
    """The state that goes from one checkpoint to the next."""

    def __init__(self, checkpoints: dict[int, Path], device: str, dtype: torch.dtype) -> None:
        self.checkpoints, self.device, self.dtype = checkpoints, device, dtype
        self.steps = list(checkpoints)
        config = json.loads((checkpoints[self.steps[0]] / "config.json").read_text())
        self.layers, self.heads = int(config["num_hidden_layers"]), int(config["num_attention_heads"])
        self.groups = neox_groups(self.layers)
        self.names = sorted({name for names in self.groups.values() for name in names})
        self.base = self.matrices(self.load(self.steps[0]))
        # the top write directions of the last checkpoint, for the overlap with the final subspace
        last = self.matrices(self.load(self.steps[-1]))
        self.final: dict[tuple[str, str], torch.Tensor] = {}
        for name, factors in last.items():
            k = top_count(rank_of(factors))
            self.final["W", name] = decompose(factors).u[:, :k]
            if not all(torch.equal(now, start) for now, start in zip(factors, self.base[name])):
                self.final["dW", name] = decompose(difference(factors, self.base[name])).u[:, :k]

    def load(self, step: int) -> dict[str, torch.Tensor]:
        state = load_file(str(self.checkpoints[step] / "model.safetensors"), device=self.device)
        return {name: state[name].to(self.dtype) for name in self.names}

    def matrices(self, state: dict[str, torch.Tensor]) -> dict[str, Factors]:
        return neox_matrices(state, self.layers, self.heads)

    def analyse(
        self, step: int, prev: dict[str, Any] | None
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
        """(record, tensors of steps/, tensors of basis/, what the next step needs) for one checkpoint."""
        state = self.load(step)
        record: dict[str, Any] = {"step": step, "final": self.steps[-1], "matrices": {}}
        if prev:
            record["prev"] = prev["step"]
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
                svd = decompose(kind_factors)
                if not bool(torch.isfinite(svd.s).all()):
                    raise FloatingPointError(f"non-finite singular values: step {step}, {kind} of {name}")
                svds[kind, name] = svd
                tensors[f"sv/{kind}/{name}"] = svd.s.float().cpu()
                result: dict[str, Any] = {}
                if (kind, name) in self.final:
                    result["overlap_final"] = subspace_overlap(svd.u[:, :k], self.final[kind, name])
                before = prev["svds"].get((kind, name)) if prev else None
                if before is not None:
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
            top = svds["W", name]
            basis[f"{name}/u"] = top.u[:, :k].float().cpu().contiguous()
            basis[f"{name}/s"] = top.s[:k].float().cpu().contiguous()
            basis[f"{name}/v"] = top.v[:, :k].float().cpu().contiguous()
            record["matrices"][name] = entry
        return record, tensors, basis, {"step": step, "state": state, "svds": svds}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Hugging Face repo whose step<N> revisions are in the cache")
    source.add_argument("--root", help="directory with one folder step<N> per checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--basis-dir", help="where the top-k bases go (default: <output>/basis)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--limit", type=int, help="only the first N checkpoints (smoke test)")
    args = parser.parse_args(argv)

    out = Path(args.output)
    basis_dir = Path(args.basis_dir) if args.basis_dir else out / "basis"
    for folder in (out / "steps", basis_dir):
        folder.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        print(message, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as handle:
            _ = handle.write(message + "\n")

    checkpoints = find_checkpoints(args.root, args.model)
    if args.limit:
        checkpoints = dict(list(checkpoints.items())[: args.limit])
    if not checkpoints:
        raise SystemExit("no checkpoints found")
    records = out / "steps.jsonl"
    done = {json.loads(line)["step"] for line in records.read_text().splitlines()} if records.is_file() else set()
    steps = list(checkpoints)
    log(f"{args.model or args.root}: {len(steps)} checkpoints, steps {steps[0]}..{steps[-1]}, "
        f"{len(done)} done, {args.device} {args.dtype}")
    if all(step in done for step in steps):
        return
    run = Run(checkpoints, args.device, getattr(torch, args.dtype))
    prev: dict[str, Any] | None = None
    for index, step in enumerate(steps):
        if step in done:
            continue
        if prev is None and index > 0:      # resuming: the previous checkpoint is needed again, not written again
            *_, prev = run.analyse(steps[index - 1], None)
        start = time.time()
        record, tensors, basis, prev = run.analyse(step, prev)
        save_file(tensors, str(out / "steps" / f"step{step}.safetensors"))
        save_file(basis, str(basis_dir / f"step{step}.safetensors"))
        append_jsonl(records, record)      # last: a record means the step's files are complete
        log(f"step {step} ({index + 1}/{len(steps)}) {time.time() - start:.1f} s")
    log("all steps done")


if __name__ == "__main__":
    main()
