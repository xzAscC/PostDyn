from __future__ import annotations

import json
import sys
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from postdyn import spectrum
from postdyn.bench import BenchItem
from scripts import run_spectrum
from scripts.run_passk import read_chunks, write_chunk


def test_complete_texts_drop_truncated_answers():
    row = {
        "samples": [
            {"text": "a", "finish_reason": "stop"},
            {"text": "b", "finish_reason": "length"},
            {"text": "c", "finish_reason": "stop"},
            {"text": "d", "finish_reason": "stop"},
        ]
    }
    assert run_spectrum.complete_texts(row, 2) == ["a", "c"]


def test_common_ids_keep_the_fixed_order_and_need_every_run():
    rows = {"base": {"a": {}, "b": {}, "c": {}}, "post": {"c": {}, "a": {}}}
    assert run_spectrum.common_ids(["c", "b", "a"], rows, 5) == ["c", "a"]
    assert run_spectrum.common_ids(["c", "b", "a"], rows, 1) == ["c"]


def test_prefix_batches_weigh_the_rows_that_pick_each_prefix_token():
    # The second answer is shorter than the prefix, so all of it is used.
    answers = [list(range(10, 30)), [40, 41]]
    (ids, mask, weights), = run_spectrum.prefix_batches([1, 2], answers, 4, 8, 0)
    assert ids.shape == (2, 6)
    assert ids[0].tolist() == [1, 2, 10, 11, 12, 13]
    assert ids[1].tolist() == [1, 2, 40, 41, 0, 0]
    assert mask[1].tolist() == [1, 1, 1, 1, 0, 0]
    # Rows 1..4 pick tokens 10..13: the last prompt row is in, the last prefix row is out.
    assert (weights[0] > 0).tolist() == [False, True, True, True, True, False]
    assert (weights[1] > 0).tolist() == [False, True, True, False, False, False]
    assert weights.sum(1).tolist() == [1.0, 1.0]


def test_prefix_batches_split_and_skip_empty_answers():
    batches = list(run_spectrum.prefix_batches([1], [[5], [], [6], [7]], 100, 2, 0))
    assert [len(ids) for ids, _, _ in batches] == [1, 2]


def test_select_ids_use_the_rate_over_all_samples():
    base = {"a": ["wrong"] * 3 + ["correct"], "b": ["correct"] * 4, "c": ["wrong"] * 4}
    post = {"a": ["correct"] * 4, "b": ["correct"] * 4, "c": ["wrong"] * 4, "d": ["correct"] * 4}
    assert run_spectrum.select_ids(base, post, 0.25, 0.75, {"a", "b", "c", "d"}) == ["a"]
    # A problem without moments cannot be ablated, so it is never selected.
    assert run_spectrum.select_ids(base, post, 0.25, 0.75, {"b", "c"}) == []


def test_keep_knobs_refuses_to_resume_under_other_knobs(tmp_path):
    run_spectrum.keep_knobs(tmp_path, {"k": {0: 32}, "prefix_tokens": 100})
    run_spectrum.keep_knobs(tmp_path, {"k": {0: 32}, "prefix_tokens": 100})
    with pytest.raises(ValueError, match="other knobs"):
        run_spectrum.keep_knobs(tmp_path, {"k": {0: 128}, "prefix_tokens": 100})


def test_one_k_goes_to_every_layer_in_the_range():
    rows = [{"layer": layer, "k": k} for layer, k in enumerate((64, 0, 32, 16, 32))]
    assert run_spectrum.steered_layers(rows, None, None) == {0: 64, 1: 0, 2: 32, 3: 16, 4: 32}
    assert run_spectrum.steered_layers(rows, 128, None) == {layer: 128 for layer in range(5)}
    assert run_spectrum.steered_layers(rows, 128, run_spectrum.layer_range("1-3")) == {1: 128, 2: 128, 3: 128}


def test_a_map_is_fit_without_the_fold_it_is_used_on():
    folds = [spectrum.FoldMoments({0: 1}, 2), spectrum.FoldMoments({0: 1}, 2)]
    for held in folds:
        for problem, fold, gap in (("a", 0, 1.0), ("b", 1, 3.0)):
            running = spectrum.ProblemMoments({0: 1}, torch.device("cpu"))
            running.update({0: torch.tensor([[-gap], [gap]])}, torch.ones(2))
            held.add(problem, fold, *running.finish())
    maps = run_spectrum.maps_for("mean", (folds[0], folds[1]), 1, {0: 1}, 0)
    assert maps[0].shift.item() == 0.0
    assert folds[0].stats(0, leave_out=1).sigma.item() == 1.0
    assert folds[0].stats(0, only=(1,)).sigma.item() == 9.0


class _Tokenizer:
    """One token per character."""

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))

    def convert_tokens_to_ids(self, token):
        return 7


class _LLM:
    calls: list = []

    def __init__(self, **kwargs):
        pass

    def generate(self, prompts, params):
        _LLM.calls.append((prompts, params))
        output = SimpleNamespace(text="!", finish_reason="stop", token_ids=[33])
        each = params if isinstance(params, list) else [params] * len(prompts)
        return [SimpleNamespace(outputs=[output] * p.n) for p in each]


def _continue_run(tmp_path, monkeypatch, donor_samples, outcomes, max_new_tokens=10):
    """An ablate --kind continue run on one problem, with fakes for vLLM and the tokenizer."""
    monkeypatch.setattr(run_spectrum, "check_transformers", lambda version: None)
    tokenizers = SimpleNamespace(from_pretrained=lambda path: _Tokenizer())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="4.57.1", AutoTokenizer=tokenizers))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_LLM, SamplingParams=lambda **kw: Namespace(**kw)))
    monkeypatch.setattr(run_spectrum, "load_items", lambda task, limit, source: [BenchItem("p0", "q", {"answer": "5"})])
    _LLM.calls = []
    root, out = tmp_path / "pass", tmp_path / "out"
    (root / "sft-chat" / "math500").mkdir(parents=True)
    (root / "sft-chat" / "scores").mkdir()
    write_chunk(root / "sft-chat" / "math500" / "chunk_000000.jsonl.gz", [{"id": "p0", "samples": donor_samples}])
    (root / "sft-chat" / "scores" / "math500.jsonl").write_text(json.dumps({"id": "p0", "outcomes": outcomes}) + "\n")
    for fold in range(run_spectrum.FOLDS):
        path = run_spectrum.moment_path(out, "base", "base", fold)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"scatter": {}, "weight": 0.0, "problem_means": {}, "problem_fold": {}}, path)
    (out / "report.json").write_text(json.dumps([{"layer": 0, "k": 1}]))
    (out / "knobs.json").write_text(json.dumps({"samples": 2, "prefix_tokens": 4}))
    (out / "selected.json").write_text(json.dumps(["p0"]))
    args = Namespace(
        pass_root=str(root), base_model="b", post_model="p", kind="continue", reverse=False, samples=2,
        prefix_tokens=4, site="residual", k=None, layers=None, max_num_seqs=1, gpu_memory_utilization=0.5,
        temperature=1.0, top_p=1.0, max_new_tokens=max_new_tokens, seed=0, out=str(out),
    )
    run_spectrum.ablate(args)
    return out / "ablate" / "continue" / "math500"


def test_a_continued_sample_has_the_token_budget_of_the_runs_it_is_compared_with(tmp_path, monkeypatch):
    donors = [{"text": "abcdef", "finish_reason": "stop"}, {"text": "xy", "finish_reason": "stop"}]
    chunks = _continue_run(tmp_path, monkeypatch, donors, ["correct", "correct"])
    ((_, params),) = _LLM.calls
    # The leads are "abcd" and "xy": prefix and generated tokens together stay within the 10 of the other runs.
    assert [p.max_tokens for p in params] == [6, 8]
    assert [s["tokens"] for s in read_chunks(chunks)[0]["samples"]] == [5, 3]


def test_a_prefix_that_uses_up_the_token_budget_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="--prefix-tokens"):
        _continue_run(tmp_path, monkeypatch, [{"text": "abcdef", "finish_reason": "stop"}], ["correct"], max_new_tokens=4)
    assert _LLM.calls == [] and not list(tmp_path.rglob("settings.json"))      # the next try is not held to this one


def test_a_problem_without_a_donor_answer_stops_the_run_before_a_chunk_is_written(tmp_path, monkeypatch):
    donors = [{"text": "abcdef", "finish_reason": "length"}]
    with pytest.raises(SystemExit, match="p0"):
        _continue_run(tmp_path, monkeypatch, donors, ["wrong"])
    assert list((tmp_path / "out" / "ablate" / "continue" / "math500").iterdir()) == [] and _LLM.calls == []
