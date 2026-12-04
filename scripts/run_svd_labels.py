"""Write a text label for features and score it by detection, with a language model (postdyn.svd_labels).

For each chosen checkpoint, a sample of the features of run_svd_features.py (every feature with --per-part 0):
  explain   10 of its top tokens (ranks 1, 3, ..., 19) in context, plus the 10 tokens its write direction u_i
            promotes (largest entries of W_U u_i, without the final layer norm) -> label, category
  detect    5 held-out top tokens (ranks 2, 4, ..., 10) and 5 random tokens of the corpus, shuffled; the model
            sees only the label -> share classified correctly
  control   the same detection with the label of another sampled feature of the same part
Output: labels/step<N>.jsonl, one row per feature; a checkpoint with a file is skipped.

  python scripts/run_svd_labels.py --model EleutherAI/pythia-160m --features RUN-features --basis-dir BASIS \\
      --corpus corpus.safetensors --labeler /path/to/Qwen3-14B --steps 143000 --per-part 200 --output RUN-labels
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from postdyn.svd_features import TEXT_CLASSES
from postdyn.svd_labels import detect_prompt, detection_score, explain_prompt, parse_active, parse_label, show
from scripts.run_svd_dynamics import find_checkpoints

EXPLAIN_RANKS = range(0, 20, 2)
HELD_OUT_RANKS = range(1, 10, 2)
PROMOTED = 10


def make_llm(path: str) -> Callable[[list[str]], list[str]]:
    """A function from prompts to replies, on vLLM with greedy decoding and no thinking."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=path, dtype="bfloat16", seed=0, gpu_memory_utilization=0.9, max_model_len=4096)
    params = SamplingParams(temperature=0.0, max_tokens=160)

    def reply(prompts: list[str]) -> list[str]:
        chats = [[{"role": "user", "content": prompt}] for prompt in prompts]
        outputs = llm.chat(chats, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [output.outputs[0].text for output in outputs]

    return reply


def name_of(meta: dict[str, Any], feature: int) -> dict[str, Any]:
    """Part, layer, head and component of a feature index (the order of run_svd_features.py)."""
    down = meta["layers"] * meta["k_down"]
    if feature < down:
        layer, component = divmod(feature, meta["k_down"])
        return {"part": "down", "layer": layer, "head": None, "component": component, "matrix": f"L{layer}.down"}
    rest, component = divmod(feature - down, meta["k_ov"])
    layer, head = divmod(rest, meta["heads"])
    return {"part": "ov", "layer": layer, "head": head, "component": component, "matrix": f"L{layer}.H{head}.ov"}


def label_step(
    step: int, folder: Path, features: dict[str, torch.Tensor], basis: dict[str, torch.Tensor], meta: dict[str, Any],
    corpus: dict[str, torch.Tensor], piece: Callable[[int], str], llm: Callable[[list[str]], list[str]],
    per_part: int, rng: random.Random,
) -> list[dict[str, Any]]:
    width = meta["width"]
    tokens, lengths = corpus["tokens"], corpus["length"]
    with safe_open(str(folder / "model.safetensors"), "pt") as handle:
        unembed = handle.get_tensor("embed_out.weight").float()

    def context(position: int) -> str:
        window, offset = divmod(position, width)
        ids = tokens[window, : int(lengths[window])].tolist()
        return show([piece(i) for i in ids], offset)

    down = meta["layers"] * meta["k_down"]
    total = features["label"].shape[0]
    chosen: list[tuple[int, int]] = []
    for part in (range(down), range(down, total)):
        pool = [(feature, side) for feature in part for side in (0, 1)]
        chosen += sorted(rng.sample(pool, per_part)) if 0 < per_part < len(pool) else pool
    valid = [(w, o) for w in range(tokens.shape[0]) for o in range(1, int(lengths[w]))]
    rows: list[dict[str, Any]] = []
    for feature, side in chosen:
        row = {"step": step, "feature": feature, "side": "+-"[side], **name_of(meta, feature)}
        positions = features["top_pos"][feature, side].tolist()
        direction = basis[f"{row['matrix']}/u"][:, row["component"]].float() * (1 if side == 0 else -1)
        row["promoted"] = [piece(i) for i in (unembed @ direction).topk(PROMOTED).indices.tolist()]
        row["auto_class"] = (TEXT_CLASSES[int(features["label"][feature, side])] if int(features["label"][feature, side]) >= 0
                             else "not specific")
        row["top_activation"] = float(features["top_val"][feature, side, 0])
        row["examples"] = [context(positions[r]) for r in EXPLAIN_RANKS]
        held_out = [context(positions[r]) for r in HELD_OUT_RANKS]
        randoms = [context(w * width + o) for w, o in rng.sample(valid, len(held_out))]
        mixed = [(text, True) for text in held_out] + [(text, False) for text in randoms]
        rng.shuffle(mixed)
        row["detect_examples"] = [text for text, _ in mixed]
        row["detect_active"] = [i for i, (_, active) in enumerate(mixed) if active]
        rows.append(row)

    for row, reply in zip(rows, llm([explain_prompt(row["examples"], row["promoted"]) for row in rows])):
        row["label"], row["category"] = parse_label(reply)
    # the control label: that of the next sampled feature of the same part
    for part in ("down", "ov"):
        same = [row for row in rows if row["part"] == part]
        for row, other in zip(same, same[1:] + same[:1]):
            row["control_label"] = other["label"]
    count = len(rows[0]["detect_examples"]) if rows else 0
    for key, source in (("detection", "label"), ("detection_control", "control_label")):
        replies = llm([detect_prompt(row[source], row["detect_examples"]) for row in rows])
        for row, reply in zip(rows, replies):
            row[key] = detection_score(parse_active(reply, count), set(row["detect_active"]), count)
    for row in rows:
        row["examples"] = row["examples"][:5]
        del row["detect_examples"], row["detect_active"]
    return rows


def main(argv: list[str] | None = None, llm: Callable[[list[str]], list[str]] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Hugging Face repo of the analysed model (step<N> revisions in the cache)")
    source.add_argument("--root", help="directory with one folder step<N> per checkpoint")
    parser.add_argument("--features", required=True, help="output directory of run_svd_features.py")
    parser.add_argument("--basis-dir", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--labeler", help="path or id of the model that writes and scores the labels")
    parser.add_argument("--steps", required=True, help="comma-separated checkpoints")
    parser.add_argument("--per-part", type=int, default=200, help="features sampled per part and checkpoint (0: all)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    out = Path(args.output) / "labels"
    out.mkdir(parents=True, exist_ok=True)
    features_run = Path(args.features)
    meta = json.loads((features_run / "meta.json").read_text())
    corpus = load_file(args.corpus)
    summary = json.loads((Path(args.corpus).parent / "corpus.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(summary["tokenizer"])
    pieces: dict[int, str] = {}

    def piece(token: int) -> str:
        if token not in pieces:
            pieces[token] = tokenizer.decode([token])
        return pieces[token]

    checkpoints = find_checkpoints(args.root, args.model)
    for step in (int(s) for s in args.steps.split(",")):
        target = out / f"step{step}.jsonl"
        if target.is_file():
            continue
        if llm is None:
            llm = make_llm(args.labeler)
        start = time.time()
        rows = label_step(step, checkpoints[step], load_file(str(features_run / "steps" / f"step{step}.safetensors")),
                          load_file(str(Path(args.basis_dir) / f"step{step}.safetensors")), meta, corpus, piece, llm,
                          args.per_part, random.Random(f"{args.seed}-{step}"))
        temporary = target.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        temporary.replace(target)
        scores = [row["detection"] for row in rows if row["detection"] is not None]
        controls = [row["detection_control"] for row in rows if row["detection_control"] is not None]
        print(f"step {step}: {len(rows)} features, detection {sum(scores) / max(len(scores), 1):.3f} "
              f"(control {sum(controls) / max(len(controls), 1):.3f}), {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
