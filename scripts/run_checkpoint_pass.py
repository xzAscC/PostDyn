"""Everything experiment a measures at each checkpoint of one chain, one checkpoint at a time, so that a
checkpoint can leave the cache as soon as the chain has passed it.

A chain is one entry of a chains file (see run_update_shares.py): an ordered list of points {"step", "repo",
"revision"}; W_0 is its first point and W_T its last. Per point t, each part resumes on its own:
  svd      singular-component dynamics as in run_svd_dynamics.py (W_down, W_up for GPT-NeoX, the OV matrix of
           each head; W_t and dW_t = W_t - W_0), in the same files: steps.jsonl, steps/step<N>.safetensors.
           A GPT-NeoX record also carries the update shares, as before.
  shares   update shares of the segment from the previous point, as run_update_shares.py: shares.jsonl
  weights  per projection matrix (GPT-NeoX's query_key_value split into q, k, v): the effective rank of W_t
           (exp of the entropy of the normalised singular values) and inner products of W_t, the increment
           D_t = W_t - W_{t-1}, D_{t-1}, W_{t-1}, W_{t-2} and W_0, from which cosines with and without the
           weight-decay direction follow; for W_down also the share of D_t (and of D_t without its part along
           W_{t-1}) inside the top-k subspaces of W_{t-1} and dW_{t-1}: weights.jsonl
  loss     mean next-token loss on fixed token sets from the training data (make_loss_data.py): loss.jsonl
A long chain can be split over n jobs with --part i/n (each in its own output folder), and the parts of a run
over two jobs with --only (the same output folder), so that the loss can run on a GPU with more memory.
Matrices are read one layer at a time, so memory does not grow with the model beyond the previous step's
decompositions. A point that is not in the cache yet is waited for (--wait seconds), then the run stops; it
continues when started again. With --delete, a point the chain has passed is removed from the Hugging Face
cache unless it is the first or last point of any chain of the file, one of the two points before the current
one, or named in --keep (what was cached before the runs began).

  python scripts/run_checkpoint_pass.py --config configs/olmo3_7b_dense_chains.json --chain stage1 \
      --output results/olmo3-7b-dense-stage1 --loss-data pre=data/olmo3-pre.safetensors --dtype float32 --delete
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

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
    match_components,
    neox_matrices,
    projection_groups,
    rank_of,
    subspace_overlap,
    top_count,
)
from scripts.run_update_shares import folder_of

DETAIL_TAU = 0.5
FILES = {"svd": "steps.jsonl", "shares": "shares.jsonl", "weights": "weights.jsonl", "loss": "loss.jsonl"}
# what a record of each part depends on besides its own step (Pass.depends): the checkpoint at the step, the previous
# two points, and the first and last point of the chain
DEPENDS = {"svd": ("revision", "prev", "first", "first_revision", "final", "final_revision"),
           "shares": ("revision", "prev"),
           "weights": ("revision", "prev", "prev2", "first", "first_revision"),
           "loss": ("revision",)}


# ----------------------------------------------------------------------------------------------------------------
# checkpoints


def convert_bin(folder: Path) -> bool:
    """Write model.safetensors from pytorch_model.bin or its shards (weights_only: tensors, no code)."""
    target = folder / "model.safetensors"
    if target.exists():
        return True
    index = folder / "pytorch_model.bin.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else ["pytorch_model.bin"]
    if not all((folder / shard).exists() for shard in shards):
        return False
    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        state.update(torch.load(folder / shard, map_location="cpu", weights_only=True))
    temporary = folder / f"model.safetensors.tmp{os.getpid()}"      # two jobs may convert the same point
    save_file({name: tensor.contiguous() for name, tensor in state.items()}, str(temporary))
    _ = temporary.replace(target)
    return True


def ready(point: dict[str, Any]) -> Path | None:
    """The point's folder once its weights are complete as safetensors (a pickle is converted first)."""
    folder = folder_of(point)
    if folder is not None or "repo" not in point:
        return folder
    from huggingface_hub.constants import HF_HUB_CACHE

    cache = Path(HF_HUB_CACHE) / f"models--{point['repo'].replace('/', '--')}"
    ref = cache / "refs" / point["revision"]
    if not ref.is_file():
        return None
    snapshot = cache / "snapshots" / ref.read_text().strip()
    if any(snapshot.glob("pytorch_model*.bin")) and convert_bin(snapshot):
        return folder_of(point)
    return None


def weight_files(folder: Path) -> list[Path]:
    """The safetensors files of the checkpoint: the shards its index names, else model.safetensors. A snapshot may
    hold another copy beside the shards (Pythia 2.8b: a model.safetensors that is the final model)."""
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        return [folder / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    return [folder / "model.safetensors"]


class Checkpoint:
    """Lazy, per-tensor access to the safetensors files of one checkpoint."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.where: dict[str, Path] = {}
        self.shapes: dict[str, list[int]] = {}
        for file in weight_files(folder):
            with safe_open(str(file), "pt") as handle:
                for name in handle.keys():
                    self.where[name] = file
                    self.shapes[name] = list(handle.get_slice(name).get_shape())

    def get(self, name: str, device: str, dtype: torch.dtype) -> torch.Tensor:
        with safe_open(str(self.where[name]), "pt") as handle:
            return handle.get_tensor(name).to(device=device, dtype=dtype)


def delete_revision(repo: str, revision: str) -> int:
    """Remove one revision from the Hugging Face cache: its snapshot, the blobs no other snapshot uses, its ref.
    Nothing is removed while another ref points at the same commit. Returns the bytes freed."""
    from huggingface_hub.constants import HF_HUB_CACHE

    cache = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    ref = cache / "refs" / revision
    if not ref.is_file():
        return 0
    commit = ref.read_text().strip()
    if any(other != ref and other.read_text().strip() == commit for other in (cache / "refs").rglob("*") if other.is_file()):
        return 0
    snapshot = cache / "snapshots" / commit
    used = {os.path.realpath(f) for s in (cache / "snapshots").iterdir() if s.name != commit
            for f in s.rglob("*") if f.is_symlink()}
    freed = 0
    if snapshot.is_dir():
        for f in snapshot.rglob("*"):
            target = os.path.realpath(f)
            if f.is_symlink() and target not in used and os.path.isfile(target):
                freed += os.path.getsize(target)
                os.remove(target)
            elif f.is_file() and not f.is_symlink():      # a converted model.safetensors
                freed += f.stat().st_size
        shutil.rmtree(snapshot)
    ref.unlink()
    return freed


# ----------------------------------------------------------------------------------------------------------------
# model layout


class Layout:
    """Tensor names of one architecture (GPT-NeoX or Llama-style), read from a checkpoint."""

    def __init__(self, checkpoint: Checkpoint, config: dict[str, Any]) -> None:
        self.layers, self.heads = int(config["num_hidden_layers"]), int(config["num_attention_heads"])
        self.neox = any(name.startswith("gpt_neox.") for name in checkpoint.where)
        self.prefix = "gpt_neox.layers.{layer}." if self.neox else "model.layers.{layer}."
        parts = (("mlp.dense_4h_to_h", "mlp.dense_h_to_4h", "attention.query_key_value", "attention.dense")
                 if self.neox else ("mlp.down_proj", "self_attn.o_proj", "self_attn.v_proj"))
        self.svd_parts = [part + ".weight" for part in parts]
        self.groups = projection_groups(checkpoint.shapes)
        self.down = "mlp.dense_4h_to_h.weight" if self.neox else "mlp.down_proj.weight"

    def svd_names(self, layer: int) -> list[str]:
        return [self.prefix.format(layer=layer) + part for part in self.svd_parts]

    def matrices(self, layer: int, tensors: dict[str, torch.Tensor]) -> dict[str, Factors]:
        """The SVD matrices of one layer (L<layer>.down, .up, .H<h>.ov) from that layer's tensors."""
        own, zero = self.prefix.format(layer=layer), self.prefix.format(layer=0)
        renamed = {name.replace(own, zero, 1): tensor for name, tensor in tensors.items()}
        parts = (neox_matrices if self.neox else llama_matrices)(renamed, 1, self.heads)
        return {f"L{layer}." + name.split(".", 1)[1]: factors for name, factors in parts.items()}

    def projections(self, layer: int) -> list[str]:
        return self.groups.get(f"L{layer}.attn", []) + self.groups.get(f"L{layer}.mlp", [])

    def split(self, name: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        """GPT-NeoX's query_key_value as q, k, v (rows: [q, k, v] of head 0, then head 1, ...); others as is."""
        if not (self.neox and name.endswith("query_key_value.weight")):
            return {name: tensor}
        size = tensor.shape[0] // (3 * self.heads)
        blocks = tensor.reshape(self.heads, 3, size, tensor.shape[1])
        stem = name[: -len("query_key_value.weight")]
        return {stem + part: blocks[:, i].reshape(self.heads * size, -1) for i, part in enumerate(("q", "k", "v"))}


# ----------------------------------------------------------------------------------------------------------------
# measurements


def model_config(folder: Path) -> Any:
    """The transformers config of a checkpoint folder. The steps of OLMo 3 7B RL-Zero-Mix name the OLMo 3
    architecture after its training code ("olmo2-retrofit"); only the names differ from Olmo-3-7B-RL-Zero-Math."""
    from transformers import AutoConfig

    config = json.loads((Path(folder) / "config.json").read_text())
    if config.get("model_type") != "olmo2-retrofit":
        return AutoConfig.from_pretrained(str(folder))
    return AutoConfig.for_model("olmo3", **{k: v for k, v in config.items() if k not in ("model_type", "architectures")})


def effective_rank(w: torch.Tensor) -> tuple[float, float]:
    """(effective rank, largest singular value): exp of the entropy of s / sum(s) (Roy and Vetterli, 2007)."""
    w = w.double() if min(w.shape) <= 2048 else w.float()      # float32 above: the small values barely count
    gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
    try:
        s = torch.linalg.eigvalsh(gram).double().clamp_min(0).sqrt()
    except torch.linalg.LinAlgError:      # eigh in float32 can fail to converge (a 7B Pre 2 matrix did on a V100)
        try:
            s = torch.linalg.eigvalsh(gram.double()).clamp_min(0).sqrt()
        except torch.linalg.LinAlgError:
            s = torch.linalg.svdvals(w.double().cpu())
    total = float(s.sum())
    if total == 0:
        return 0.0, 0.0
    p = s / total
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum())), float(s.max())


def dot(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() * b.double()).sum())


def increment_stats(w: torch.Tensor, w1: torch.Tensor | None, w2: torch.Tensor | None, w0: torch.Tensor) -> dict[str, float]:
    """Inner products of W_t, D_t = W_t - W_{t-1}, D_{t-1} = W_{t-1} - W_{t-2}, W_{t-1}, W_{t-2}, W_0."""
    out = {"w": dot(w, w), "dw0": dot(w - w0, w - w0)}
    if w1 is None:
        return out
    d = w - w1
    out |= {"d": dot(d, d), "d_w1": dot(d, w1), "w1": dot(w1, w1)}
    if w2 is not None:
        dp = w1 - w2
        out |= {"dp": dot(dp, dp), "d_dp": dot(d, dp), "d_w2": dot(d, w2), "w1_dp": dot(w1, dp),
                "w1_w2": dot(w1, w2), "dp_w2": dot(dp, w2), "w2": dot(w2, w2)}
    return out


def inside_share(d: torch.Tensor, svd: Svd, k: int) -> float:
    """||U_k^T D V_k||_F^2 / ||D||_F^2: the share of D inside the top-k subspaces of a matrix with this SVD."""
    total = dot(d, d)
    if total == 0:
        return 0.0
    u, v = svd.u[:, :k].to(d.device, d.dtype), svd.v[:, :k].to(d.device, d.dtype)
    return float((u.T @ d @ v).double().square().sum()) / total


# ----------------------------------------------------------------------------------------------------------------
# the run


class Pass:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        chains = json.loads(Path(args.config).read_text())["chains"]
        self.chain = next(chain for chain in chains if chain["name"] == args.chain)
        self.points = self.chain["points"]
        self.ends = {(c["points"][i].get("repo"), c["points"][i].get("revision")) for c in chains for i in (0, -1)}
        self.keep = set()
        if args.keep and Path(args.keep).is_file():
            self.keep = {tuple(line.split()[:2]) for line in Path(args.keep).read_text().splitlines() if line.strip()}
        self.out = Path(args.output)
        (self.out / "steps").mkdir(parents=True, exist_ok=True)
        self.device, self.dtype = args.device, getattr(torch, args.dtype)
        self.loss_sets = {}
        for spec in args.loss_data or []:
            name, file = spec.split("=", 1)
            self.loss_sets[name] = {key: value[: args.loss_rows] for key, value in load_file(file).items()}
        # a job killed while writing leaves half a line: that point is done again. The half line is cut from the
        # files of this job's parts only (repair), which no other job writes; another job's (--only) is just read.
        self.done: dict[str, set[int]] = {}
        for part, file in FILES.items():
            records = read_jsonl(self.out / file, repair=part in self.parts())
            kept = self.current(part, records)
            if len(kept) < len(records) and part in self.parts():
                if not args.redo:      # a record may be hours of work: none is removed unasked
                    message = (f"{self.out / file}: {len(records) - len(kept)} of {len(records)} records were made for "
                               "another list of checkpoints: use another --output, or --redo to make them again")
                    self.log(message)
                    raise SystemExit(message)
                write_jsonl(self.out / file, kept)
            self.done[part] = {record["step"] for record in kept}
        self.done["shares"].add(self.points[0]["step"])      # the first point opens no segment
        self.prev_svds: dict[tuple[str, str], Svd] | None = None      # decompositions of the previous point
        self.prev_index: int | None = None

    def depends(self, index: int) -> dict[str, Any]:
        """What a record at this point of the chain was made from, under the keys of the records (DEPENDS)."""
        steps = [point["step"] for point in self.points]
        return {"revision": self.points[index].get("revision"),
                "prev": steps[index - 1] if index else None, "prev2": steps[index - 2] if index > 1 else None,
                "first": steps[0], "first_revision": self.points[0].get("revision"),
                "final": steps[-1], "final_revision": self.points[-1].get("revision")}

    def current(self, part: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The records of one part made for this chain (see DEPENDS). A record from before a key was written is
        not checked on it, except that the file tells some of them where it holds the records needed: the first
        step and its revision are those of the record without a previous step, and prev2 is the previous step of
        the previous record."""
        steps = [point["step"] for point in self.points]
        prevs = {record["step"]: record.get("prev") for record in records}
        opener = next((record for record in records if record.get("prev") is None), None)
        kept = []
        for record in records:
            if record["step"] not in steps:
                continue
            made = self.depends(steps.index(record["step"]))
            implied = {} if opener is None else {"first": opener["step"]} | (
                {"first_revision": opener["revision"]} if "revision" in opener else {})
            if record.get("prev") in prevs:
                implied["prev2"] = prevs[record["prev"]]
            seen = {**made, **implied, **record}      # the record's own keys first, then what the file tells
            if all(seen[key] == made[key] for key in DEPENDS[part]):
                kept.append(record)
        return kept

    def log(self, message: str) -> None:
        print(message, flush=True)
        with (self.out / "run.log").open("a", encoding="utf-8") as handle:
            _ = handle.write(f"{time.strftime('%m-%d %H:%M:%S')} {message}\n")

    def wait_for(self, index: int) -> Path | None:
        deadline = time.time() + self.args.wait
        while True:
            folder = ready(self.points[index])
            if folder is not None or time.time() > deadline:
                return folder
            time.sleep(30)

    def complete(self, step: int) -> bool:
        return all(step in done for part, done in self.done.items() if part in self.parts())

    def parts(self) -> list[str]:
        """The parts this job does: --only, or all of them (loss given token sets)."""
        if self.args.only:
            return self.args.only.split(",")
        return ["svd", "shares", "weights"] + (["loss"] if self.loss_sets else [])

    def everything_done(self, index: int) -> bool:
        """Whether every part of the run, this job's or another's (--only), is done for this point, read again
        from the files: a point may leave the cache only then."""
        parts = ["svd", "shares", "weights"] + (["loss"] if self.loss_sets or self.args.only else [])
        step = self.points[index]["step"]
        for part in parts:
            records = self.current(part, read_jsonl(self.out / FILES[part]))
            if not any(record["step"] == step for record in records) and not (
                    part == "shares" and index == 0):
                return False
        return True

    # -- svd ----------------------------------------------------------------------------------------------------

    def final_bases(self, last: Checkpoint, base: Checkpoint) -> dict[tuple[str, str], torch.Tensor]:
        cached = self.out / "final.safetensors"
        # the bases hold for this first and last point only (a file from before this key was written: not checked)
        ends = {key: str(value) for key, value in self.depends(0).items() if key.startswith(("first", "final"))}
        if cached.is_file():
            with safe_open(str(cached), "pt") as handle:
                made_for = handle.metadata() or {}
            if all(made_for.get(key, value) == value for key, value in ends.items()):
                loaded = load_file(str(cached))
                return {tuple(key.split("|")): value for key, value in loaded.items()}      # type: ignore[misc]
        final: dict[tuple[str, str], torch.Tensor] = {}
        for layer in range(self.layout.layers):
            mats = self.layer_matrices(last, layer)
            bases = self.layer_matrices(base, layer)
            for name, factors in mats.items():
                k = top_count(rank_of(factors))
                final["W", name] = decompose(factors, self.args.gram_from).u[:, :k].float().cpu().contiguous()
                if not all(torch.equal(a, b) for a, b in zip(factors, bases[name])):
                    dw = decompose(difference(factors, bases[name]), self.args.gram_from)
                    final["dW", name] = dw.u[:, :k].float().cpu().contiguous()
        temporary = cached.with_name(f"{cached.name}.tmp{os.getpid()}")      # a killed job leaves no half file
        save_file({"|".join(key): value for key, value in final.items()}, str(temporary), metadata=ends)
        _ = temporary.replace(cached)
        return final

    def layer_matrices(self, checkpoint: Checkpoint, layer: int) -> dict[str, Factors]:
        names = self.layout.svd_names(layer)
        return self.layout.matrices(layer, {name: checkpoint.get(name, self.device, self.dtype) for name in names})

    def svd_point(self, step: int, cur: Checkpoint, base: Checkpoint, prev_step: int | None, write: bool
                  ) -> dict[tuple[str, str], Svd]:
        """Decompose every matrix of one point; with write, also compare with the previous point and save."""
        ends = {key: value for key, value in self.depends(0).items() if key.startswith(("first", "final"))}
        revision = next(point.get("revision") for point in self.points if point["step"] == step)
        record: dict[str, Any] = {"step": step, "revision": revision, **ends, "matrices": {}}
        if prev_step is not None:
            record["prev"] = prev_step
        tensors: dict[str, torch.Tensor] = {}
        svds: dict[tuple[str, str], Svd] = {}
        for layer in range(self.layout.layers):
            mats, bases = self.layer_matrices(cur, layer), self.layer_matrices(base, layer)
            for name, factors in mats.items():
                k = top_count(rank_of(factors))
                entry: dict[str, Any] = {"k": k}
                kinds = {"W": factors}
                if not all(torch.equal(a, b) for a, b in zip(factors, bases[name])):
                    kinds["dW"] = difference(factors, bases[name])
                for kind, kind_factors in kinds.items():
                    svd = decompose(kind_factors, self.args.gram_from)
                    if not bool(torch.isfinite(svd.s).all()):
                        raise FloatingPointError(f"non-finite singular values: step {step}, {kind} of {name}")
                    svds[kind, name] = Svd(*(x.to(self.args.hold) for x in (svd.u, svd.s, svd.v)))
                    if not write:
                        continue
                    tensors[f"sv/{kind}/{name}"] = svd.s.float().cpu()
                    result: dict[str, Any] = {}
                    if (kind, name) in self.final:
                        result["overlap_final"] = subspace_overlap(svd.u[:, :k], self.final[kind, name].to(svd.u))
                    before = self.prev_svds.get((kind, name)) if self.prev_svds else None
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
                        # matched: of the previous decomposition only the top k of W_down is used again (the
                        # inside shares of the weights part), so the held memory does not double (OLMo 3 32B)
                        old = self.prev_svds.pop((kind, name))
                        if name.endswith(".down"):
                            self.prev_svds[kind, name] = Svd(old.u[:, :k].clone(), old.s[:k].clone(), old.v[:, :k].clone())
                        del old, before
                    entry[kind] = result
                record["matrices"][name] = entry
            del mats, bases
        if write:
            if self.layout.neox and self.pending_shares is not None:
                record["shares"] = self.pending_shares["shares"]
            save_file(tensors, str(self.out / "steps" / f"step{step}.safetensors"))
            append_jsonl(self.out / "steps.jsonl", record)
            self.done["svd"].add(step)
        return svds

    # -- shares and weights -------------------------------------------------------------------------------------

    def shares(self, cur: Checkpoint, prev: Checkpoint) -> dict[str, Any]:
        q: dict[str, float] = {}
        changed: dict[str, float] = {}
        for group, names in self.layout.groups.items():
            total = moved = count = 0.0
            for name in names:
                difference_ = cur.get(name, self.device, torch.float32) - prev.get(name, self.device, torch.float32)
                total += float(difference_.double().square().sum())
                moved += float(difference_.count_nonzero())
                count += difference_.numel()
            q[group], changed[group] = total / count, moved / count
        whole = sum(q.values())
        return {"shares": {"q": q, "share": {g: v / whole if whole else 0.0 for g, v in q.items()}}, "changed": changed}

    def weights(self, step: int, cks: list[Checkpoint | None], svds_prev: dict[tuple[str, str], Svd] | None) -> dict[str, Any]:
        """cks: W_t, W_{t-1}, W_{t-2}, W_0 (the middle two may be missing)."""
        cur, p1, p2, base = cks
        matrices: dict[str, Any] = {}
        for layer in range(self.layout.layers):
            for name in self.layout.projections(layer):
                load = lambda ck: None if ck is None else ck.get(name, self.device, torch.float32)  # noqa: E731
                parts = [self.layout.split(name, t) if t is not None else None for t in map(load, (cur, p1, p2, base))]
                for sub in parts[0]:
                    w, w1, w2, w0 = (None if part is None else part[sub] for part in parts)
                    assert w is not None and w0 is not None
                    rank, top = effective_rank(w)
                    entry: dict[str, Any] = {"shape": list(w.shape), "erank": rank, "smax": top,
                                             **increment_stats(w, w1, w2, w0)}
                    if name.endswith(self.layout.down) and w1 is not None and svds_prev:
                        d = w - w1
                        a = entry["d_w1"] / entry["w1"] if entry["w1"] else 0.0
                        dwd = d - a * w1
                        key = f"L{layer}.down"
                        k = top_count(min(w.shape))
                        entry["inside"] = {kind: {"d": inside_share(d, svds_prev[kind, key], k),
                                                  "d_wd": inside_share(dwd, svds_prev[kind, key], k)}
                                           for kind in ("W", "dW") if (kind, key) in svds_prev}
                    matrices[sub] = entry
                del parts
        return matrices

    # -- loss ---------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def loss(self, folder: Path) -> dict[str, Any]:
        from transformers import AutoModelForCausalLM

        config = json.loads((folder / "config.json").read_text())
        params = 12 * config["num_hidden_layers"] * config["hidden_size"] ** 2
        dtype = torch.float32 if params < 3e9 else torch.bfloat16
        # built on the device and filled from the safetensors files: no accelerate, no random init on the CPU
        with torch.device(self.device):
            model = AutoModelForCausalLM.from_config(model_config(folder), torch_dtype=dtype)
        weights = dict(model.named_parameters())
        expected = set(weights)
        loaded: set[str] = set()
        for file in weight_files(folder):
            # one tensor at a time: a whole file on the GPU beside the model does not fit (Pythia 12b, A100 40GB)
            with safe_open(str(file), "pt", device=self.device) as handle, torch.no_grad():
                for key in handle.keys():
                    if key in weights:
                        weights[key].copy_(handle.get_tensor(key).to(dtype))
                        loaded.add(key)
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        missing = {name for name in expected - loaded if "lm_head" not in name and "embed_out" not in name}
        if missing or not any(n in loaded for n in ("lm_head.weight", "embed_out.weight")) and not config.get("tie_word_embeddings"):
            raise KeyError(f"weights missing from {folder}: {sorted(missing)[:3]} or the output layer")
        model.eval()
        head = model.get_output_embeddings()
        batch = self.args.loss_batch or (8 if params < 2e9 else 4 if params < 8e9 else 2 if params < 15e9 else 1)
        result: dict[str, Any] = {}
        # float32 models multiply in TF32 here (10-bit mantissa, float32 sums): eight times as fast on an A100
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        for name, data in self.loss_sets.items():
            tokens, mask = data["tokens"].long(), data["mask"].bool()
            total, count = 0.0, 0
            for start in range(0, tokens.shape[0], batch):
                ids = tokens[start:start + batch]
                width = int((ids >= 0).any(0).nonzero().max()) + 1      # rows are padded at the end: cut it
                ids = ids[:, :width].to(self.device)
                keep = mask[start:start + batch, :width].to(self.device)
                attention = (ids >= 0).long()
                # the last hidden states of the batch, then the output layer one row at a time: the logits of a
                # whole batch (rows x 2048 x a vocabulary of 100k, in float32) do not fit on a 16 GB GPU
                hidden = model.base_model(input_ids=ids.clamp_min(0), attention_mask=attention).last_hidden_state
                for row in range(ids.shape[0]):
                    target = keep[row, 1:]
                    if not bool(target.any()):
                        continue
                    logits = head(hidden[row, :-1]).float()
                    nll = torch.nn.functional.cross_entropy(logits, ids[row, 1:].clamp_min(0), reduction="none")
                    total += float(nll[target].double().sum())
                    count += int(target.sum())
                    del logits
                del hidden
            result[name] = {"loss": total / count if count else math.nan, "tokens": count}
        torch.backends.cuda.matmul.allow_tf32 = tf32
        result["dtype"] = str(dtype).removeprefix("torch.")
        del model
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return result

    # -- driver -------------------------------------------------------------------------------------------------

    def run(self) -> None:
        args = self.args
        steps = [point["step"] for point in self.points]
        # --part i/n: the i-th of n consecutive blocks of the chain, so that n jobs can share a long chain
        part, parts = map(int, args.part.split("/"))
        self.lo, hi = part * len(steps) // parts, (part + 1) * len(steps) // parts
        todo = [i for i in range(self.lo, hi) if not self.complete(steps[i])]
        self.log(f"{args.config} {args.chain}: {len(steps)} points, {len(steps) - len(todo)} complete, {args.device} {args.dtype}")
        if not todo:
            self.log("all points done")
            return
        first, last = self.wait_for(0), self.wait_for(len(steps) - 1)
        if first is None or last is None:
            self.log("the first or last point is not in the cache yet; stopping")
            return
        base, final = Checkpoint(first), Checkpoint(last)
        self.layout = Layout(base, json.loads((first / "config.json").read_text()))
        self.pending_shares: dict[str, Any] | None = None
        start_all = time.time()
        heavy = bool({"svd", "weights"} & set(self.parts()))      # a job for the loss alone decomposes nothing
        self.final = self.final_bases(final, base) if heavy else {}
        for index in todo:
            if args.hours and time.time() - start_all > args.hours * 3600:
                self.log("time is up; stopping")
                return
            folder = self.wait_for(index)
            if folder is None:
                self.log(f"step {steps[index]} is not in the cache yet; stopping")
                return
            started = time.time()
            step = steps[index]
            cur = Checkpoint(folder)
            neighbours: list[Checkpoint | None] = []
            for back in (1, 2):
                j = index - back
                if j < 0:
                    neighbours.append(None)
                    continue
                f = self.wait_for(j)
                if f is None:
                    self.log(f"step {steps[j]}, needed for step {step}, is not in the cache; stopping")
                    return
                neighbours.append(Checkpoint(f))
            p1, p2 = neighbours
            # the decompositions of the previous point, for the matching and the inside shares
            if heavy and index > 0 and self.prev_index != index - 1:
                self.prev_svds = self.svd_point(steps[index - 1], p1, base, None, write=False)      # type: ignore[arg-type]
            self.pending_shares = None
            if p1 is not None and "shares" in self.parts() and (
                    step not in self.done["shares"] or (self.layout.neox and step not in self.done["svd"])):
                self.pending_shares = {"chain": args.chain, "prev": steps[index - 1], "step": step,
                                       "revision": self.points[index].get("revision"), **self.shares(cur, p1)}
                if step not in self.done["shares"]:
                    append_jsonl(self.out / "shares.jsonl", self.pending_shares)
                    self.done["shares"].add(step)
            write = "svd" in self.parts() and step not in self.done["svd"]
            svds = self.svd_point(step, cur, base, steps[index - 1] if index else None, write=write) if heavy else {}
            if "weights" in self.parts() and step not in self.done["weights"]:
                record = {"step": step, "revision": self.points[index].get("revision"),
                          "prev": steps[index - 1] if index else None, "prev2": steps[index - 2] if index > 1 else None,
                          "first": steps[0], "first_revision": self.points[0].get("revision"),
                          "matrices": self.weights(step, [cur, p1, p2, base], self.prev_svds)}
                append_jsonl(self.out / "weights.jsonl", record)
                self.done["weights"].add(step)
            self.prev_svds, self.prev_index = svds, index
            if "loss" in self.parts() and step not in self.done["loss"]:
                append_jsonl(self.out / "loss.jsonl", {"step": step, "revision": self.points[index].get("revision"),
                                                        **self.loss(folder)})
                self.done["loss"].add(step)
            self.log(f"step {step} ({index + 1}/{len(steps)}) {time.time() - started:.0f} s")
            if args.delete:
                self.drop(index - 2)      # the previous block still needs its own last two points
        self.log("all points done")

    def drop(self, index: int) -> None:
        if index <= 0 or index < self.lo or index >= len(self.points) - 1:
            return
        # the point and the two after it (which read it as W_{t-1}, W_{t-2}) must be done in every part
        if not all(self.everything_done(j) for j in range(index, min(index + 3, len(self.points)))):
            return
        point = self.points[index]
        key = (point.get("repo"), point.get("revision"))
        if "repo" not in point or key in self.ends or key in self.keep:
            return
        freed = delete_revision(point["repo"], point["revision"])
        if freed:
            self.log(f"deleted {point['repo']}@{point['revision']} ({freed / 1e9:.1f} GB)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--chain", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--loss-data", nargs="*", metavar="NAME=FILE", help="token sets from make_loss_data.py")
    parser.add_argument("--loss-batch", type=int, help="sequences per forward pass (default: by model size)")
    parser.add_argument("--loss-rows", type=int, help="only the first rows of each token set")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--hold", default="cpu", help="where the previous point's decompositions wait")
    parser.add_argument("--gram-from", type=int, default=GRAM_FROM)
    parser.add_argument("--wait", type=float, default=0, help="seconds to wait for a point that is not cached yet")
    parser.add_argument("--hours", type=float, help="stop starting new points after this many hours")
    parser.add_argument("--delete", action="store_true", help="remove passed points from the cache")
    parser.add_argument("--keep", help="file of '<repo> <revision>' lines that are never removed")
    parser.add_argument("--redo", action="store_true",
                        help="make again the records that were made for another list of checkpoints (default: stop)")
    parser.add_argument("--part", default="0/1", help="i/n: only the i-th of n consecutive blocks of points")
    parser.add_argument("--only", help="comma list of the parts this job does (svd, shares, weights, loss): "
                        "the rest is another job's, and a point leaves the cache once both are done")
    Pass(parser.parse_args(argv)).run()


if __name__ == "__main__":
    main()
