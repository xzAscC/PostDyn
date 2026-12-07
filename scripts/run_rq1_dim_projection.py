"""RQ1 per-example DiM projection statistics.

For each domain (math, code, IF with WikiText as neg; safety with benign as neg),
compute the cosine similarity and raw projection of every positive-set hidden
state onto the DiM direction, then report mean and std.

If DiM sits in a high-variance band of Σ+, the projection std should be large.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch

from postdyn.persistence import RunDir, append_jsonl, atomic_write_json, read_jsonl, tee_log
from scripts.rq1_common import (
    LAYERS,
    MODEL_REPO,
    add_extraction_args,
    extract,
    load_base_model,
    load_benign,
    load_domain_prompts,
    load_harmful,
    load_wikitext,
)

DEFAULT_N = 5000


def _dim_projection_stats(
    hiddens: torch.Tensor, dim_vec: torch.Tensor
) -> dict[str, float]:
    h = hiddens.to(dtype=torch.float64)
    d = dim_vec.to(dtype=torch.float64)
    projections = h @ d
    h_norms = h.norm(dim=1)
    d_norm = d.norm()
    cos_sims = projections / (h_norms * d_norm + 1e-30)
    return {
        "proj_mean": float(projections.mean().item()),
        "proj_std": float(projections.std().item()),
        "cos_mean": float(cos_sims.mean().item()),
        "cos_std": float(cos_sims.std().item()),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    add_extraction_args(parser)
    parser.add_argument("--output", default=None)
    parser.add_argument("--layers", default=None)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    from postdyn.models import release_model

    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else list(LAYERS)
    )
    output = Path(args.output) if args.output else ROOT / "logs" / "rq1_dim_projection"
    run_dir = RunDir(output)
    metrics_path = run_dir.path("metrics.jsonl")
    completed = {(row["domain"], row["layer"]) for row in read_jsonl(metrics_path, repair=True)}

    domain_configs: list[dict[str, Any]] = [
        {"name": "math", "neg_type": "wikitext"},
        {"name": "code", "neg_type": "wikitext"},
        {"name": "instruction_following", "neg_type": "wikitext"},
        {"name": "safety", "neg_type": "benign"},
    ]

    manifest = {
        "model": MODEL_REPO,
        "n": args.n,
        "domains": [c["name"] for c in domain_configs],
        "layers": layers,
        "dtype": args.dtype,
    }
    atomic_write_json(run_dir.path("manifest.json"), manifest)

    with tee_log(run_dir):
        print(f"Loading model {MODEL_REPO}...")
        model, tokenizer = load_base_model(args)
        d_model = model.config.hidden_size
        print(f"Model loaded (d_model={d_model})")

        try:
            # --- Load all text sets ---
            print(f"Loading WikiText (n={args.n})...")
            wikitext = load_wikitext(args.n)
            print(f"Loaded {len(wikitext)} WikiText prompts")

            print("Loading harmful responses...")
            harmful = load_harmful()
            n_safety = len(harmful)
            print(f"Loaded {n_safety} harmful responses")

            print(f"Loading benign responses (n={n_safety})...")
            benign = load_benign(n_safety)
            print(f"Loaded {len(benign)} benign responses")

            pos_texts = {
                "math": load_domain_prompts("math", args.n),
                "code": load_domain_prompts("code", args.n),
                "instruction_following": load_domain_prompts("instruction_following", args.n),
                "safety": harmful,
            }
            for name, texts in pos_texts.items():
                print(f"  {name}: {len(texts)} positive prompts")

            # --- Extract neg hidden states ---
            neg_hiddens: dict[str, dict[int, torch.Tensor]] = {}
            need_wiki = any(
                (cfg["name"], l) not in completed
                for cfg in domain_configs if cfg["neg_type"] == "wikitext"
                for l in layers
            )
            if need_wiki:
                print(f"Extracting WikiText hidden states ({len(wikitext)} prompts)...")
                t0 = time.monotonic()
                neg_hiddens["wikitext"] = extract(model, tokenizer, wikitext, layers, args)
                print(f"WikiText extraction: {time.monotonic() - t0:.1f}s")

            need_benign = any(
                (cfg["name"], l) not in completed
                for cfg in domain_configs if cfg["neg_type"] == "benign"
                for l in layers
            )
            if need_benign:
                print(f"Extracting benign hidden states ({len(benign)} prompts)...")
                t0 = time.monotonic()
                neg_hiddens["benign"] = extract(model, tokenizer, benign, layers, args)
                print(f"Benign extraction: {time.monotonic() - t0:.1f}s")

            # --- Per-domain extraction and metrics ---
            for cfg in domain_configs:
                domain = cfg["name"]
                need = any((domain, l) not in completed for l in layers)
                if not need:
                    print(f"[skip] {domain}: all layers complete")
                    continue

                print(f"Extracting {domain} hidden states ({len(pos_texts[domain])} prompts)...")
                t0 = time.monotonic()
                pos_h = extract(model, tokenizer, pos_texts[domain], layers, args)
                print(f"{domain} extraction: {time.monotonic() - t0:.1f}s")

                neg_h = neg_hiddens[cfg["neg_type"]]

                for layer in layers:
                    if (domain, layer) in completed:
                        print(f"[skip] {domain}/layer_{layer}")
                        continue

                    ph = pos_h[layer].to(dtype=torch.float64)
                    nh = neg_h[layer].to(dtype=torch.float64)
                    mu_pos = ph.mean(dim=0)
                    mu_neg = nh.mean(dim=0)
                    dim_vec = mu_pos - mu_neg

                    stats = _dim_projection_stats(ph, dim_vec)

                    row = {
                        "domain": domain,
                        "layer": layer,
                        "n_pos": int(ph.shape[0]),
                        "n_neg": int(nh.shape[0]),
                        "dim_norm": float(dim_vec.norm().item()),
                        **stats,
                    }
                    append_jsonl(metrics_path, row)
                    completed.add((domain, layer))

                    print(
                        f"  {domain}/layer_{layer}: "
                        f"cos={stats['cos_mean']:.4f}±{stats['cos_std']:.4f}  "
                        f"proj={stats['proj_mean']:.2f}±{stats['proj_std']:.2f}"
                    )

                del pos_h
                torch.cuda.empty_cache()

        finally:
            release_model(model)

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
