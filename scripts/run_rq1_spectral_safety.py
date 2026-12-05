"""RQ1 spectral overlap for safety: harmful vs benign responses.

Positive set: rejected responses from LLM-LAT/harmful-dataset.
Negative set: responses from LLM-LAT/benign-dataset.

Computes the same three overlap metrics as run_rq1_spectral.py:
  1. E_high / E_low of DiM in Σ+ eigenvectors.
  2. DiM alignment with M+ top eigenvector.
  3. M+ top-5 vs Σ+ high/low bands.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from postdyn.persistence import RunDir, append_jsonl, atomic_write_json, read_jsonl, tee_log
from scripts.rq1_common import (
    K_FRACTION,
    LAYERS,
    M_TOP_K,
    MODEL_REPO,
    add_extraction_args,
    extract,
    load_base_model,
    load_benign,
    load_harmful,
    overlap_metrics,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=None,
                        help="samples per set (default: all harmful, matched benign)")
    add_extraction_args(parser)
    parser.add_argument("--output", default=None)
    parser.add_argument("--layers", default=None,
                        help="comma-separated layer indices (default: 6,17,28)")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    from postdyn.models import release_model

    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else list(LAYERS)
    )
    output = Path(args.output) if args.output else ROOT / "logs" / "rq1_spectral_safety"
    run_dir = RunDir(output)
    metrics_path = run_dir.path("metrics.jsonl")
    completed = {row["layer"] for row in read_jsonl(metrics_path, repair=True)}

    print("Loading harmful responses (LLM-LAT/harmful-dataset rejected)...")
    pos_texts = load_harmful(args.n)
    n = len(pos_texts)
    print(f"Loaded {n} harmful responses")

    print(f"Loading benign responses (LLM-LAT/benign-dataset response, n={n})...")
    neg_texts = load_benign(n)
    print(f"Loaded {len(neg_texts)} benign responses")

    manifest = {
        "model": MODEL_REPO,
        "positive": "LLM-LAT/harmful-dataset (rejected)",
        "negative": "LLM-LAT/benign-dataset (response)",
        "n_pos": n,
        "n_neg": len(neg_texts),
        "layers": layers,
        "k_fraction": K_FRACTION,
        "m_top_k": M_TOP_K,
        "dtype": args.dtype,
        "device": args.device,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "token_budget": args.token_budget,
        "attention_budget": args.attention_budget,
    }
    atomic_write_json(run_dir.path("manifest.json"), manifest)

    def write_summary() -> None:
        atomic_write_json(run_dir.path("summary.json"), {"manifest": manifest, "results": read_jsonl(metrics_path)})

    with tee_log(run_dir):
        print(f"Loading model {MODEL_REPO}...")
        model, tokenizer = load_base_model(args)
        d_model = model.config.hidden_size
        print(f"Model loaded (d_model={d_model})")

        try:
            need_any = any(layer not in completed for layer in layers)
            if not need_any:
                write_summary()      # a job killed after its last layer has left none
                print("All layers already complete, nothing to do.")
                return 0

            print(f"Extracting harmful hidden states ({n} prompts)...")
            started = time.monotonic()
            pos_hiddens = extract(model, tokenizer, pos_texts, layers, args)
            print(f"Harmful extraction: {time.monotonic() - started:.1f}s")

            print(f"Extracting benign hidden states ({len(neg_texts)} prompts)...")
            started = time.monotonic()
            neg_hiddens = extract(model, tokenizer, neg_texts, layers, args)
            print(f"Benign extraction: {time.monotonic() - started:.1f}s")

            for layer in layers:
                if layer in completed:
                    print(f"[skip] safety/layer_{layer}")
                    continue

                print(f"Computing metrics: safety/layer_{layer}...")
                metrics = overlap_metrics(pos_hiddens[layer], neg_hiddens[layer], d_model)
                row = {
                    "domain": "safety",
                    "layer": layer,
                    "n_pos": n,
                    "n_neg": len(neg_texts),
                    **metrics,
                }
                append_jsonl(metrics_path, row)
                completed.add(layer)

                print(
                    f"  safety/layer_{layer}: "
                    f"E_high={metrics['dim_vs_covariance']['E_high']:.4f} "
                    f"E_low={metrics['dim_vs_covariance']['E_low']:.4f} "
                    f"DiM-w1={metrics['dim_vs_M_top1']['overlap']:.4f}"
                )

        finally:
            release_model(model)

        write_summary()
        print(f"\nDone. Results: {run_dir.path('summary.json')}")

    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
