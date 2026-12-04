"""Tests of the RQ1 spectral overlap runner."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from postdyn.extract import OnlineCovariance
from scripts import rq1_common
from scripts import run_rq1_spectral as runner


def test_overlap_metrics_on_a_stable_concept():
    """Dimension 0 holds the concept (large mean, small variance) and dimension 1 the variance: the difference
    in means stays out of the top of Sigma+, and the first eigenvector of M+ follows the mean."""
    d, n = 32, 200
    torch.manual_seed(42)
    pos = torch.randn(n, d, dtype=torch.float64) * 0.1
    pos[:, 0] += 5.0
    pos[:, 1] += torch.randn(n, dtype=torch.float64) * 3.0
    neg = torch.randn(n, d, dtype=torch.float64) * 0.1

    metrics = runner.overlap_metrics(pos, neg, d)
    assert metrics["dim_norm"] == pytest.approx(float((pos.mean(0) - neg.mean(0)).norm()))
    assert metrics["dim_vs_covariance"]["E_high"] < 0.9
    assert metrics["dim_vs_covariance"]["k"] == d // 3
    assert len(metrics["dim_vs_covariance"]["profile"]) == d
    assert metrics["dim_vs_M_top1"]["overlap"] > 0.5
    per = metrics["M_top5_vs_covariance"]["per_eigenvector"]
    assert list(per) == ["w1", "w2", "w3", "w4", "w5"]
    assert all(0.0 <= w[key] <= 1.0 for w in per.values() for key in ("E_high", "E_low"))
    for key in ("E_high", "E_low"):
        assert metrics["M_top5_vs_covariance"][f"avg_{key}"] == pytest.approx(sum(w[key] for w in per.values()) / 5)
    assert [len(metrics[key]) for key in ("sigma_top5_eigenvalues", "sigma_bottom5_eigenvalues", "M_top5_eigenvalues")
            ] == [5, 5, 5]


def test_second_moment_from_online_covariance():
    """M+ = Sigma+ + mu+ mu+^T, as the runner builds it, is the second moment of the data."""
    torch.manual_seed(7)
    x = torch.randn(100, 16, dtype=torch.float64) + 2.0
    cov = OnlineCovariance()
    cov.update(x)
    assert torch.allclose(cov.covariance + torch.outer(cov.mean, cov.mean), (x.T @ x) / 100, atol=1e-10)


@pytest.fixture
def extracted(monkeypatch):
    """The runner with a fake model, text sets and hidden states; the first text of each extraction."""
    import transformers

    from postdyn import models

    monkeypatch.setattr(models, "load_model", lambda *args: SimpleNamespace(config=SimpleNamespace(hidden_size=8)))
    monkeypatch.setattr(models, "release_model", lambda model: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args: object())
    monkeypatch.setattr(runner, "load_wikitext", lambda n: ["wikitext"] * n)
    monkeypatch.setattr(runner, "load_domain_prompts", lambda domain, n: [domain] * n)
    first: list[str] = []

    def hiddens(model, tokenizer, texts, layers, *args, **kwargs):
        first.append(texts[0])
        states = torch.randn(len(texts), 8, generator=torch.Generator().manual_seed(len(first)))
        return {layer: states + layer for layer in layers}

    monkeypatch.setattr(rq1_common, "extract_layer_hiddens", hiddens)
    return first


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_runner_writes_a_row_per_domain_and_layer_and_resumes(tmp_path, extracted):
    argv = ["--output", str(tmp_path), "--n", "20", "--domains", "math,code", "--layers", "1,3", "--device", "cpu"]
    assert runner.main(argv) == 0
    rows = _rows(tmp_path / "metrics.jsonl")
    assert [(row["domain"], row["layer"], row["n_pos"], row["n_neg"]) for row in rows] == [
        ("math", 1, 20, 20), ("math", 3, 20, 20), ("code", 1, 20, 20), ("code", 3, 20, 20)]
    assert {"dim_norm", "dim_vs_covariance", "dim_vs_M_top1", "M_top5_vs_covariance"} <= set(rows[0])
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert (manifest["domains"], manifest["layers"], manifest["n"]) == (["math", "code"], [1, 3], 20)
    assert json.loads((tmp_path / "summary.json").read_text()) == {"manifest": manifest, "results": rows}
    assert extracted == ["wikitext", "math", "code"]

    # a finished domain is not extracted again; a row that is not there is made again
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows[:3]))
    extracted.clear()
    assert runner.main(argv) == 0
    assert extracted == ["wikitext", "code"]
    assert [(row["domain"], row["layer"]) for row in _rows(tmp_path / "metrics.jsonl")] == [
        ("math", 1), ("math", 3), ("code", 1), ("code", 3)]
