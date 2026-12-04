"""Tests for the RQ1 spectral overlap safety experiment (harmful vs benign)."""

from __future__ import annotations

import json

import torch


class TestSafetyDataLoading:
    """Verify harmful/benign dataset loading helpers."""

    def test_load_harmful_returns_strings(self):
        from datasets import load_dataset

        ds = load_dataset("LLM-LAT/harmful-dataset", split="train")
        assert "rejected" in ds.column_names
        sample = ds[0]["rejected"]
        assert isinstance(sample, str) and len(sample) > 0

    def test_load_benign_returns_strings(self):
        from datasets import load_dataset

        ds = load_dataset("LLM-LAT/benign-dataset", split="train")
        assert "response" in ds.column_names
        sample = ds[0]["response"]
        assert isinstance(sample, str) and len(sample) > 0

    def test_harmful_size(self):
        from datasets import load_dataset

        ds = load_dataset("LLM-LAT/harmful-dataset", split="train")
        assert len(ds) >= 4900


def test_runner_writes_a_row_per_layer(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import transformers

    from postdyn import models
    from scripts import rq1_common
    from scripts import run_rq1_spectral_safety as runner

    monkeypatch.setattr(models, "load_model", lambda *args: SimpleNamespace(config=SimpleNamespace(hidden_size=8)))
    monkeypatch.setattr(models, "release_model", lambda model: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args: object())
    monkeypatch.setattr(runner, "load_harmful", lambda n: ["harmful"] * 30)
    monkeypatch.setattr(runner, "load_benign", lambda n: ["benign"] * n)

    def hiddens(model, tokenizer, texts, layers, *args, **kwargs):
        states = torch.randn(len(texts), 8, generator=torch.Generator().manual_seed(len(texts[0])))
        return {layer: states + layer for layer in layers}

    monkeypatch.setattr(rq1_common, "extract_layer_hiddens", hiddens)
    assert runner.main(["--output", str(tmp_path), "--layers", "1,3", "--device", "cpu"]) == 0
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(row["domain"], row["layer"], row["n_pos"], row["n_neg"]) for row in rows] == [
        ("safety", 1, 30, 30), ("safety", 3, 30, 30)]
    # the same three overlap metrics as the runner of the other domains
    metrics = runner.overlap_metrics(
        hiddens(None, None, ["harmful"] * 30, [3])[3], hiddens(None, None, ["benign"] * 30, [3])[3], 8)
    assert {key: rows[1][key] for key in metrics} == json.loads(json.dumps(metrics))
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert (manifest["n_pos"], manifest["n_neg"], manifest["layers"]) == (30, 30, [1, 3])
    assert json.loads((tmp_path / "summary.json").read_text()) == {"manifest": manifest, "results": rows}


def test_a_finished_run_gets_its_summary_and_survives_a_cut_off_line(tmp_path, monkeypatch):
    """A job killed after its last layer leaves no summary, and one killed while it writes leaves half a line."""
    from types import SimpleNamespace

    import transformers

    from postdyn import models
    from scripts import run_rq1_spectral_safety as runner

    model = SimpleNamespace(config=SimpleNamespace(hidden_size=4))
    monkeypatch.setattr(models, "load_model", lambda *args: model)
    monkeypatch.setattr(models, "release_model", lambda model: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args: object())
    monkeypatch.setattr(runner, "load_harmful", lambda n: ["x"])
    monkeypatch.setattr(runner, "load_benign", lambda n: ["y"])
    rows = [{"domain": "safety", "layer": layer} for layer in (6, 17)]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"domain": "saf')
    assert runner.run(runner.parse_args(["--output", str(tmp_path), "--layers", "6,17", "--device", "cpu"])) == 0
    assert json.loads((tmp_path / "summary.json").read_text())["results"] == rows
    assert (tmp_path / "metrics.jsonl").read_text().endswith('"layer": 17}\n')
