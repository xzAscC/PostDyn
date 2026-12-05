"""Tests for per-example DiM projection statistics."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch

from scripts import rq1_common
from scripts import run_rq1_dim_projection as runner
from scripts.run_rq1_dim_projection import _dim_projection_stats


class TestDimProjectionStats:

    def test_aligned_examples_high_cos(self):
        """When all examples point in the same direction as DiM, cos is high."""
        d = 32
        n = 100
        torch.manual_seed(0)
        dim_vec = torch.zeros(d, dtype=torch.float64)
        dim_vec[0] = 5.0
        hiddens = torch.randn(n, d, dtype=torch.float64) * 0.01
        hiddens[:, 0] = 3.0
        stats = _dim_projection_stats(hiddens, dim_vec)
        assert stats["cos_mean"] > 0.9

    def test_high_variance_direction_large_std(self):
        """When DiM is along a high-variance direction, proj_std is large."""
        d = 32
        n = 500
        torch.manual_seed(1)
        dim_vec = torch.zeros(d, dtype=torch.float64)
        dim_vec[0] = 1.0
        hiddens = torch.randn(n, d, dtype=torch.float64) * 0.1
        hiddens[:, 0] = torch.randn(n, dtype=torch.float64) * 10.0
        stats = _dim_projection_stats(hiddens, dim_vec)
        assert stats["proj_std"] > 5.0

    def test_stable_direction_small_std(self):
        """When DiM is along a low-variance direction, proj_std is small."""
        d = 32
        n = 500
        torch.manual_seed(2)
        dim_vec = torch.zeros(d, dtype=torch.float64)
        dim_vec[0] = 1.0
        hiddens = torch.randn(n, d, dtype=torch.float64) * 5.0
        hiddens[:, 0] = 3.0 + torch.randn(n, dtype=torch.float64) * 0.01
        stats = _dim_projection_stats(hiddens, dim_vec)
        assert stats["proj_std"] < 0.1

    def test_output_keys(self):
        d = 8
        n = 10
        stats = _dim_projection_stats(
            torch.randn(n, d, dtype=torch.float64),
            torch.randn(d, dtype=torch.float64),
        )
        assert set(stats.keys()) == {"proj_mean", "proj_std", "cos_mean", "cos_std"}

    def test_cos_bounded(self):
        d = 16
        n = 50
        torch.manual_seed(3)
        stats = _dim_projection_stats(
            torch.randn(n, d, dtype=torch.float64),
            torch.randn(d, dtype=torch.float64),
        )
        assert -1.0 <= stats["cos_mean"] <= 1.0


def test_runner_writes_a_row_per_domain_and_layer_and_resumes(tmp_path, monkeypatch):
    import transformers

    from postdyn import models

    monkeypatch.setattr(models, "load_model", lambda *args: SimpleNamespace(config=SimpleNamespace(hidden_size=8)))
    monkeypatch.setattr(models, "release_model", lambda model: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args: object())
    monkeypatch.setattr(runner, "load_wikitext", lambda n: ["wikitext"] * n)
    monkeypatch.setattr(runner, "load_domain_prompts", lambda domain, n: [domain] * n)
    monkeypatch.setattr(runner, "load_harmful", lambda: ["safety"] * 7)
    monkeypatch.setattr(runner, "load_benign", lambda n: ["benign"] * n)
    extracted: list[str] = []

    def hiddens(model, tokenizer, texts, layers, *args, **kwargs):
        extracted.append(texts[0])
        states = torch.randn(len(texts), 8, generator=torch.Generator().manual_seed(len(texts[0])))
        return {layer: states + layer for layer in layers}

    monkeypatch.setattr(rq1_common, "extract_layer_hiddens", hiddens)
    argv = ["--output", str(tmp_path), "--n", "12", "--layers", "1,3", "--device", "cpu"]
    assert runner.main(argv) == 0
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    domains = ["math", "code", "instruction_following", "safety"]
    assert [(row["domain"], row["layer"]) for row in rows] == [(domain, layer) for domain in domains for layer in (1, 3)]
    assert [(row["n_pos"], row["n_neg"]) for row in rows[::2]] == [(12, 12), (12, 12), (12, 12), (7, 7)]
    assert extracted == ["wikitext", "benign", *domains]
    # the row of math, layer 3: the statistics of the positive states along the difference in means
    pos = hiddens(None, None, ["math"] * 12, [3])[3].double()
    neg = hiddens(None, None, ["wikitext"] * 12, [3])[3].double()
    expected = _dim_projection_stats(pos, pos.mean(0) - neg.mean(0))
    assert {key: rows[1][key] for key in expected} == expected
    assert rows[1]["dim_norm"] == float((pos.mean(0) - neg.mean(0)).norm())
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert json.loads((tmp_path / "summary.json").read_text()) == {"manifest": manifest, "results": rows}

    # only the domains with a row that is not there are extracted again, with their reference set
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows[:7]))
    extracted.clear()
    assert runner.main(argv) == 0
    assert extracted == ["benign", "safety"]
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 8
