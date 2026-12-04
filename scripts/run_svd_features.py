"""Activations of the top singular components on the four-class corpus, checkpoint by checkpoint.

A feature is one side (positive or negative) of a top component of W_t: per layer of the MLP's W_down, per head
of the OV matrix; the components are those saved by run_svd_dynamics.py (basis/step<N>.safetensors). For each
checkpoint the corpus (make_svd_corpus.py) runs through the model once, and per feature we keep
  top_val, top_pos   its `keep` largest activations and their token positions (window * width + offset)
  class_top          how many of its `top` largest activations fall into each text class
  class_docs         in how many distinct documents of each class those tokens sit
  level              its largest class share when the documents' classes are shuffled (95% quantile)
  label              its class: at least half of the top tokens and above `level`, else -1 (not specific)
  class_mean         its mean activation (negative values as 0) over all tokens of each class
The first token of a window and padding are left out. Feature order: layer * k_down + i for W_down, then
k_down * layers + (layer * heads + head) * k_ov + i for OV; axis 1 is the side (0 positive, 1 negative).

Output: meta.json, steps/step<N>.safetensors, records/step<N>.json; a checkpoint with a file is skipped.
Checkpoints are independent, so --shard i/n lets n jobs share them.

  uv run python scripts/run_svd_features.py --model EleutherAI/pythia-160m --basis-dir BASIS \\
      --corpus corpus.safetensors --output logs/svd/pythia-160m-features [--shard 0/4]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch
from safetensors.torch import load_file
from transformers import GPTNeoXForCausalLM

from postdyn.persistence import atomic_safetensors, atomic_write_json
from postdyn.svd_dynamics import head_columns
from postdyn.svd_features import TEXT_CLASSES, TopTokens, class_counts, classify, distinct_docs, permutation_level
from scripts.run_svd_dynamics import find_checkpoints


def analyse(
    folder: Path, basis: dict[str, torch.Tensor], corpus: dict[str, torch.Tensor], device: str,
    top: int, keep: int, batch: int, permutations: int,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Per-feature tensors of one checkpoint, and its sizes (layers, heads, k_down, k_ov)."""
    # Pythia's config names float16 although the weights are saved in float32: ask for float32
    model = GPTNeoXForCausalLM.from_pretrained(str(folder), torch_dtype=torch.float32).to(device).eval()
    if model.dtype != torch.float32:
        raise TypeError(f"the model loaded as {model.dtype}, not float32")
    basis = {name: tensor.to(device) for name, tensor in basis.items()}
    blocks = model.gpt_neox.layers
    layers, heads = len(blocks), model.config.num_attention_heads
    size = model.config.hidden_size // heads
    k_down, k_ov = basis["L0.down/u"].shape[1], basis["L0.H0.ov/u"].shape[1]
    # the basis must belong to this checkpoint: W v_i = s_i u_i
    weight = blocks[0].mlp.dense_4h_to_h.weight.detach().double()
    expected = basis["L0.down/u"].double() * basis["L0.down/s"].double()
    if not torch.allclose(weight @ basis["L0.down/v"].double(), expected, atol=1e-4 * float(expected.abs().max())):
        raise ValueError(f"the basis does not belong to the checkpoint in {folder}")

    acts: dict[tuple[str, int], torch.Tensor] = {}
    for index, block in enumerate(blocks):
        # u_i . (W_down z) = s_i v_i . z, with z the input of dense_4h_to_h
        read = basis[f"L{index}.down/v"] * basis[f"L{index}.down/s"]
        # u_i . (W_O^(p) x_p), with x_p the block of head p in the input of attention.dense
        dense = block.attention.dense.weight.detach()
        write = torch.stack([dense[:, head_columns(head, size)].T @ basis[f"L{index}.H{head}.ov/u"]
                             for head in range(heads)])

        def mlp_hook(_module: torch.nn.Module, args: tuple[torch.Tensor, ...], index: int = index, read: torch.Tensor = read) -> None:
            acts["down", index] = args[0] @ read

        def ov_hook(_module: torch.nn.Module, args: tuple[torch.Tensor, ...], index: int = index, write: torch.Tensor = write) -> None:
            x = args[0]
            per_head = x.view(*x.shape[:2], heads, size)
            acts["ov", index] = torch.einsum("bthd,hdk->bthk", per_head, write).flatten(2)

        _ = block.mlp.dense_4h_to_h.register_forward_pre_hook(mlp_hook)
        _ = block.attention.dense.register_forward_pre_hook(ov_hook)

    tokens, length = corpus["tokens"].long(), corpus["length"].long()
    window_class, window_doc = corpus["class"].long().to(device), corpus["doc"].long().to(device)
    windows, width = tokens.shape
    classes = len(TEXT_CLASSES)
    features = layers * k_down + layers * heads * k_ov
    tops = TopTokens(2 * features, top, device)
    sums = torch.zeros(classes, 2 * features, dtype=torch.float64, device=device)
    seen = torch.zeros(classes, dtype=torch.float64, device=device)
    offsets = torch.arange(width, device=device)
    with torch.no_grad():
        for start in range(0, windows, batch):
            ids = tokens[start : start + batch].to(device)
            lengths = length[start : start + batch].to(device)
            mask = offsets[None] < lengths[:, None]
            _ = model.gpt_neox(input_ids=ids, attention_mask=mask.long())
            both = torch.cat([acts["down", i] for i in range(layers)] + [acts["ov", i] for i in range(layers)], dim=2)
            valid = mask & (offsets[None] > 0)      # the first token has no context
            index = torch.arange(start, start + ids.shape[0], device=device)
            positions = (index[:, None] * width + offsets[None])[valid]
            signed = torch.cat([both[valid], -both[valid]], dim=1)
            tops.update(signed, positions)
            token_class = window_class[index][:, None].expand(-1, width)[valid]
            _ = sums.index_add_(0, token_class, signed.clamp(min=0).double())
            _ = seen.index_add_(0, token_class, torch.ones_like(token_class, dtype=torch.float64))

    doc_class = torch.full((int(window_doc.max()) + 1,), -1, dtype=torch.long, device=device)
    doc_class[window_doc] = window_class
    found = tops.positions >= 0
    window_of = tops.positions.clamp(min=0) // width
    minus = torch.full_like(window_of, -1)
    counts = class_counts(torch.where(found, window_class[window_of], minus), classes)
    docs = torch.where(found, window_doc[window_of], minus)
    level = permutation_level(docs, doc_class, classes, permutations, generator=torch.Generator(device).manual_seed(0))

    def sides(x: torch.Tensor) -> torch.Tensor:
        """(2 * features, ...) -> (features, 2, ...): positive side, negative side."""
        return torch.stack([x[:features], x[features:]], dim=1).cpu().contiguous()

    tensors = {
        "top_val": sides(tops.values[:, :keep]).float(),
        "top_pos": sides(tops.positions[:, :keep]).to(torch.int32),
        "class_top": sides(counts).to(torch.int16),
        "class_docs": sides(distinct_docs(docs, doc_class, classes)).to(torch.int16),
        "level": sides(level).float(),
        "label": sides(classify(counts, level)).to(torch.int8),
        "class_mean": sides((sums / seen[:, None]).T).float(),
    }
    return tensors, {"layers": layers, "heads": heads, "k_down": k_down, "k_ov": k_ov}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Hugging Face repo whose step<N> revisions are in the cache")
    source.add_argument("--root", help="directory with one folder step<N> per checkpoint")
    parser.add_argument("--basis-dir", required=True, help="basis/ of run_svd_dynamics.py")
    parser.add_argument("--corpus", required=True, help="corpus.safetensors of make_svd_corpus.py")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--top", type=int, default=256, help="top tokens that decide a feature's class")
    parser.add_argument("--keep", type=int, default=32, help="top tokens saved as examples")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th checkpoint, starting at the i-th")
    args = parser.parse_args(argv)

    out = Path(args.output)
    for folder in (out / "steps", out / "records"):
        folder.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        print(message, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as handle:
            _ = handle.write(message + "\n")

    corpus = load_file(args.corpus)
    checkpoints = find_checkpoints(args.root, args.model)
    part, parts = (int(x) for x in args.shard.split("/"))
    steps = list(checkpoints)[part::parts]
    log(f"{args.model or args.root}: shard {args.shard}, {len(steps)} checkpoints, corpus {tuple(corpus['tokens'].shape)}, {args.device}")
    missing = 0
    for step in steps:
        target = out / "steps" / f"step{step}.safetensors"
        basis_file = Path(args.basis_dir) / f"step{step}.safetensors"
        if target.is_file():
            continue
        if not basis_file.is_file():      # run_svd_dynamics.py has not reached this checkpoint yet
            missing += 1
            log(f"step {step}: no basis yet, skipped")
            continue
        start = time.time()
        tensors, sizes = analyse(checkpoints[step], load_file(str(basis_file)), corpus, args.device,
                                 args.top, args.keep, args.batch, args.permutations)
        meta = {**sizes, "top": args.top, "keep": args.keep, "classes": list(TEXT_CLASSES),
                "width": int(corpus["tokens"].shape[1]), "windows": int(corpus["tokens"].shape[0])}
        atomic_write_json(out / "meta.json", meta)
        labels = tensors["label"]
        down = sizes["layers"] * sizes["k_down"]
        record = {"step": step, "labels": {
            name: {str(c): int((block == c).sum()) for c in range(-1, len(TEXT_CLASSES))}
            for name, block in (("down", labels[:down]), ("ov", labels[down:]))}}
        atomic_safetensors(target, tensors)      # a file that exists is complete: a preempted job leaves none
        atomic_write_json(out / "records" / f"step{step}.json", record)
        log(f"step {step} {time.time() - start:.1f} s {record['labels']}")
    log(f"shard {args.shard} done" + (f", {missing} checkpoints without a basis" if missing else ""))


if __name__ == "__main__":
    main()
