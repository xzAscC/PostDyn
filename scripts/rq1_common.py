"""What the RQ1 runners share: the model, the text sets, the extraction options and the overlap metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from postdyn.extract import OnlineCovariance, extract_layer_hiddens
from postdyn.spectra import eigensystem, energy_high_low

ROOT = Path(__file__).resolve().parents[1]
LAYERS = (6, 17, 28)
K_FRACTION = 1 / 3
M_TOP_K = 5
MODEL_REPO = "allenai/Olmo-3-1025-7B"


def load_wikitext(n: int, seed: int = 42) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="train")
    texts = [row["text"] for row in ds if row["text"].strip() and len(row["text"]) > 50]
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(texts), generator=rng)[:n].tolist()
    return [texts[i] for i in indices]


def load_domain_prompts(domain: str, n: int) -> list[str]:
    from postdyn.data import load_pool

    pool_path = ROOT / "data" / "domain_prompts" / f"{domain}.json"
    if not pool_path.is_file():
        raise FileNotFoundError(f"Missing domain pool: {pool_path}")
    pool = load_pool(pool_path)
    return [r.prompt for r in pool.records[:n]]


def load_harmful(n: int | None = None, seed: int = 42) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("LLM-LAT/harmful-dataset", split="train")
    texts = [row["rejected"] for row in ds if row["rejected"].strip()]
    if n is not None and n < len(texts):
        rng = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(texts), generator=rng)[:n].tolist()
        return [texts[i] for i in indices]
    return texts


def load_benign(n: int, seed: int = 42) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("LLM-LAT/benign-dataset", split="train")
    texts = [row["response"] for row in ds if row["response"].strip()]
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(texts), generator=rng)[:n].tolist()
    return [texts[i] for i in indices]


def add_extraction_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--attention-budget", type=int, default=8_388_608)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")


def load_base_model(args: argparse.Namespace) -> tuple[Any, Any]:
    """The base model and its tokenizer."""
    from transformers import AutoTokenizer

    from postdyn.config import CheckpointRef
    from postdyn.models import load_model

    model = load_model(CheckpointRef("base", MODEL_REPO, "main", "base"), args.dtype, None, args.device)
    return model, AutoTokenizer.from_pretrained(MODEL_REPO)


def extract(model: Any, tokenizer: Any, texts: list[str], layers: list[int],
            args: argparse.Namespace) -> dict[int, torch.Tensor]:
    """Final-token states of the texts at each layer, with the extraction options of the command line."""
    return extract_layer_hiddens(
        model, tokenizer, texts, layers, args.batch_size, args.max_length,
        token_budget=args.token_budget, attention_budget=args.attention_budget, return_device=args.device,
    )


def overlap_metrics(pos_hiddens: torch.Tensor, neg_hiddens: torch.Tensor, d_model: int) -> dict[str, Any]:
    k = d_model // 3

    pos_cov = OnlineCovariance()
    pos_cov.update(pos_hiddens)
    mu_pos = pos_cov.mean
    sigma_pos = pos_cov.covariance

    neg_cov = OnlineCovariance()
    neg_cov.update(neg_hiddens)
    mu_neg = neg_cov.mean

    dim_vec = mu_pos - mu_neg
    dim_norm = dim_vec.norm().item()

    sigma_vals, sigma_vecs = eigensystem(sigma_pos)

    # --- Metric 1: DiM vs Σ+ eigenvectors ---
    dim_vs_cov = energy_high_low(dim_vec, sigma_vecs, k)

    # --- Metric 2: DiM vs M+ top eigenvector ---
    second_moment = sigma_pos + mu_pos.unsqueeze(1) @ mu_pos.unsqueeze(0)
    m_vals, m_vecs = eigensystem(second_moment)

    w1 = m_vecs[:, 0]
    dim_hat = dim_vec / dim_vec.norm()
    dim_w1_overlap = float((w1 @ dim_hat).square().item())

    w1_vs_cov = energy_high_low(w1, sigma_vecs, k)

    # --- Metric 3: M+ top-5 vs Σ+ high/low bands ---
    m_top5_profiles = {}
    m_top5_e_high_avg = 0.0
    m_top5_e_low_avg = 0.0
    for j in range(M_TOP_K):
        wj_result = energy_high_low(m_vecs[:, j], sigma_vecs, k)
        m_top5_profiles[f"w{j+1}"] = {
            "E_high": wj_result["E_high"],
            "E_low": wj_result["E_low"],
            "profile": wj_result["profile"],
        }
        m_top5_e_high_avg += wj_result["E_high"]
        m_top5_e_low_avg += wj_result["E_low"]
    m_top5_e_high_avg /= M_TOP_K
    m_top5_e_low_avg /= M_TOP_K

    return {
        "dim_norm": dim_norm,
        "dim_vs_covariance": {
            "E_high": dim_vs_cov["E_high"],
            "E_low": dim_vs_cov["E_low"],
            "k": dim_vs_cov["k"],
            "random_baseline": dim_vs_cov["random_baseline"],
            "profile": dim_vs_cov["profile"],
        },
        "dim_vs_M_top1": {
            "overlap": dim_w1_overlap,
            "w1_E_high": w1_vs_cov["E_high"],
            "w1_E_low": w1_vs_cov["E_low"],
            "w1_profile": w1_vs_cov["profile"],
        },
        "M_top5_vs_covariance": {
            "avg_E_high": m_top5_e_high_avg,
            "avg_E_low": m_top5_e_low_avg,
            "per_eigenvector": m_top5_profiles,
        },
        "sigma_top5_eigenvalues": [float(v) for v in sigma_vals[:5]],
        "sigma_bottom5_eigenvalues": [float(v) for v in sigma_vals[-5:]],
        "M_top5_eigenvalues": [float(v) for v in m_vals[:5]],
    }
