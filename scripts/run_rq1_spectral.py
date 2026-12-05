"""RQ1 spectral overlap: DiM vs covariance, DiM vs M+, and M+ vs covariance.

For each domain (math, code, instruction_following) with WikiText as the
negative reference, this script computes three families of overlap metrics
at selected layers of allenai/Olmo-3-1025-7B:

  1. E_high / E_low: energy of the DiM direction in the top-k and bottom-k
     eigenvectors of the within-domain covariance Σ+.
  2. Alignment of the DiM direction with the top eigenvector of the uncentered
     second moment M+ = E[hh^T].
  3. Alignment of the top-5 eigenvectors of M+ with the high/low-variance
     bands of Σ+.

Results are persisted incrementally as JSON after each (domain, layer) unit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch

from postdyn.persistence import RunDir, append_jsonl, atomic_write_json, read_jsonl, tee_log
from scripts.rq1_common import (
    K_FRACTION,
    LAYERS,
    M_TOP_K,
    MODEL_REPO,
    add_extraction_args,
    extract,
    load_base_model,
    load_domain_prompts,
    load_wikitext,
    overlap_metrics,
)

POSITIVE_DOMAINS = ("math", "code", "instruction_following")
DEFAULT_N = 5000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    add_extraction_args(parser)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--domains", default=None,
        help="comma-separated subset of math,code,instruction_following",
    )
    parser.add_argument(
        "--layers", default=None,
        help="comma-separated layer indices (default: 6,17,28)",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    from postdyn.models import release_model

    domains = (
        [d.strip() for d in args.domains.split(",")]
        if args.domains
        else list(POSITIVE_DOMAINS)
    )
    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else list(LAYERS)
    )
    output = Path(args.output) if args.output else ROOT / "logs" / "rq1_spectral"
    run_dir = RunDir(output)
    metrics_path = run_dir.path("metrics.jsonl")
    completed = {(row["domain"], row["layer"]) for row in read_jsonl(metrics_path, repair=True)}

    manifest = {
        "model": MODEL_REPO,
        "n": args.n,
        "domains": domains,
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

    with tee_log(run_dir):
        print(f"Loading WikiText negative set (n={args.n})...")
        neg_prompts = load_wikitext(args.n)
        print(f"Loaded {len(neg_prompts)} WikiText prompts")

        pos_prompts: dict[str, list[str]] = {}
        for domain in domains:
            prompts = load_domain_prompts(domain, args.n)
            pos_prompts[domain] = prompts
            print(f"Loaded {len(prompts)} {domain} prompts")

        print(f"Loading model {MODEL_REPO}...")
        model, tokenizer = load_base_model(args)
        d_model = model.config.hidden_size
        print(f"Model loaded (d_model={d_model})")

        neg_hiddens: dict[int, torch.Tensor] = {}
        try:
            need_neg = any(
                (domain, layer) not in completed
                for domain in domains
                for layer in layers
            )
            if need_neg:
                print(f"Extracting WikiText hidden states ({len(neg_prompts)} prompts)...")
                started = time.monotonic()
                neg_hiddens = extract(model, tokenizer, neg_prompts, layers, args)
                print(f"WikiText extraction: {time.monotonic() - started:.1f}s")

            for domain in domains:
                need_domain = any(
                    (domain, layer) not in completed for layer in layers
                )
                if not need_domain:
                    print(f"[skip] {domain}: all layers complete")
                    continue

                print(f"Extracting {domain} hidden states ({len(pos_prompts[domain])} prompts)...")
                started = time.monotonic()
                pos_hiddens = extract(model, tokenizer, pos_prompts[domain], layers, args)
                print(f"{domain} extraction: {time.monotonic() - started:.1f}s")

                for layer in layers:
                    if (domain, layer) in completed:
                        print(f"[skip] {domain}/layer_{layer}")
                        continue

                    print(f"Computing metrics: {domain}/layer_{layer}...")
                    metrics = overlap_metrics(pos_hiddens[layer], neg_hiddens[layer], d_model)
                    row = {
                        "domain": domain,
                        "layer": layer,
                        "n_pos": len(pos_prompts[domain]),
                        "n_neg": len(neg_prompts),
                        **metrics,
                    }
                    append_jsonl(metrics_path, row)
                    completed.add((domain, layer))

                    print(
                        f"  {domain}/layer_{layer}: "
                        f"E_high={metrics['dim_vs_covariance']['E_high']:.4f} "
                        f"E_low={metrics['dim_vs_covariance']['E_low']:.4f} "
                        f"DiM-w1={metrics['dim_vs_M_top1']['overlap']:.4f}"
                    )

                del pos_hiddens
                torch.cuda.empty_cache()

        finally:
            release_model(model)

        # Write summary
        atomic_write_json(run_dir.path("summary.json"), {
            "manifest": manifest,
            "results": read_jsonl(metrics_path),
        })
        print(f"\nDone. Results: {run_dir.path('summary.json')}")

    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
