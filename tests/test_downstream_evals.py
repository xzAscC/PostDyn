"""scripts/run_downstream_evals.py without lm-eval: step lists and their order, the numbers kept from lm-eval's
samples, the record of a step, and a run that resumes where it stopped."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import pytest

from scripts import run_downstream_evals as de


def test_parse_steps_takes_ranges_and_lists():
    assert de.parse_steps("1000:5000:1000") == [1000, 2000, 3000, 4000, 5000]
    assert de.parse_steps("143000,1000,2000:3000:1000") == [143000, 1000, 2000, 3000]


def test_spread_order_puts_even_coarse_grids_first():
    assert de.spread_order(list(range(8))) == [0, 4, 2, 6, 1, 5, 3, 7]
    order = de.spread_order(list(range(5)))
    assert sorted(order) == list(range(5)) and order[:2] == [0, 4]


def test_parts_split_the_spread_order_and_cover_every_step_once():
    steps = list(range(1000, 143001, 1000))
    parts = [de.part_of(steps, f"{i}/4") for i in range(4)]
    assert sorted(s for part in parts for s in part) == steps
    assert [part[0] for part in parts] == de.spread_order(steps)[:4]


def choice_sample(lls, target, acc):
    return {"doc_id": 3, "target": target, "filtered_resps": [[ll, False] for ll in lls], "acc": acc,
            "acc_norm": acc, "metrics": ["acc", "acc_norm"]}


def test_sample_numbers_for_choices_continuations_and_rolling_documents():
    kind, ll, gold = de.sample_numbers(choice_sample([-3.0, -1.5, -2.0], 1, 1.0))
    assert (kind, ll, gold) == ("choice", [-3.0, -1.5, -2.0], 1)
    assert de.correct_logp(kind, ll, gold) == -1.5
    winogrande = {"target": "always got the easier cases.", "gold": 1, "filtered_resps": [[-9.0, False], [-8.0, True]]}
    assert de.sample_numbers(winogrande) == ("choice", [-9.0, -8.0], 1)
    with pytest.raises(ValueError, match="not a choice index"):
        de.sample_numbers({**winogrande, "gold": "1"})
    kind, ll, gold = de.sample_numbers({"target": " signs", "filtered_resps": [[-6.5, False]]})
    assert (kind, ll, gold, de.correct_logp(kind, ll, gold)) == ("continuation", [-6.5], None, -6.5)
    kind, ll, gold = de.sample_numbers({"target": "", "filtered_resps": [-1234.5]})
    assert (kind, ll, gold, de.correct_logp(kind, ll, gold)) == ("rolling", [-1234.5], None, None)


def fake_results(step: int) -> dict:
    """The parts of lm-eval's evaluate() output that the run reads: one choice task, LAMBADA, a group."""
    good = -1.0 - step / 1e5
    return {
        "results": {
            "piqa": {"alias": "piqa", "acc,none": 0.75, "acc_stderr,none": 0.01, "acc_norm,none": 0.5},
            "lambada_openai": {"alias": "lambada_openai", "acc,none": 0.5, "perplexity,none": 20.0,
                               "perplexity_stderr,none": 1.0},
            "wikitext": {"alias": "wikitext", "word_perplexity,none": 30.0, "bits_per_byte,none": 0.9,
                         "bits_per_byte_stderr,none": "N/A"},
        },
        "groups": {"blimp": {"alias": "blimp", "acc,none": 0.7, "acc_stderr,none": 0.001}},
        "n-shot": {"piqa": 0, "lambada_openai": 0, "wikitext": 0},
        "samples": {
            "piqa": [choice_sample([good, -2.0], 0, 1.0), choice_sample([-2.0, good], 0, 0.0)],
            "lambada_openai": [{"doc_id": 0, "target": " x", "filtered_resps": [[good, True]], "acc": 1,
                                "perplexity": good, "metrics": ["perplexity", "acc"]}],
            "wikitext": [{"doc_id": 0, "target": "", "filtered_resps": [-500.0],
                          "word_perplexity": [-500.0, 100], "metrics": ["word_perplexity"]}],
        },
    }


def test_summarize_keeps_numeric_metrics_correct_answer_logp_and_items():
    record, items = de.summarize(fake_results(1000))
    tasks = record["tasks"]
    assert tasks["piqa"] == {"acc": 0.75, "acc_stderr": 0.01, "acc_norm": 0.5, "n": 2,
                             "logp_correct": pytest.approx((-1.01 - 2.0) / 2)}
    assert tasks["blimp"] == {"acc": 0.7, "acc_stderr": 0.001}
    assert tasks["wikitext"] == {"word_perplexity": 30.0, "bits_per_byte": 0.9, "n": 1}
    assert tasks["lambada_openai"]["logp_correct"] == pytest.approx(-1.01)
    assert record["n_shot"] == {"piqa": 0, "lambada_openai": 0, "wikitext": 0}
    assert items["piqa"] == {"kind": "choice", "doc_id": [3, 3], "gold": [0, 0], "ll": [[-1.01, -2.0], [-2.0, -1.01]],
                             "metrics": {"acc": [1.0, 0.0], "acc_norm": [1.0, 0.0]}}
    assert items["wikitext"]["metrics"] == {"word_perplexity": [[-500.0, 100]]}


def test_summarize_stops_on_values_that_are_not_finite():
    results = fake_results(1000)
    results["results"]["piqa"]["acc,none"] = math.nan
    with pytest.raises(ValueError, match="piqa"):
        de.summarize(results)
    results = fake_results(1000)
    results["samples"]["piqa"][0]["filtered_resps"][0][0] = -math.inf
    with pytest.raises(ValueError, match="piqa"):
        de.summarize(results)


def test_run_writes_one_record_per_step_and_resumes(tmp_path: Path):
    seen: list[int] = []

    def evaluate(step: int) -> dict:
        seen.append(step)
        return fake_results(step)

    steps = [1000, 2000, 3000, 4000]
    de.run(steps, tmp_path, "0/2", evaluate, meta={"model": "m"})
    first = de.part_of(steps, "0/2")
    assert seen == first
    records = [json.loads(line) for line in (tmp_path / "records-p0.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == first and records[0]["model"] == "m"
    with gzip.open(tmp_path / "items" / f"step{first[0]}.json.gz", "rt") as handle:
        assert json.load(handle)["piqa"]["gold"] == [0, 0]
    # another part, and then everything again: only the steps without a record are evaluated
    de.run(steps, tmp_path, "1/2", evaluate, meta={"model": "m"})
    seen.clear()
    de.run(steps, tmp_path, "0/1", evaluate, meta={"model": "m"})
    assert seen == [] and de.done_steps(tmp_path) == set(steps)


def test_run_stops_before_a_step_that_would_not_fit_in_the_time_left(tmp_path: Path):
    # start, then each step: its start and end. The first step takes 100 s; at 100 s, 1.5 × 100 s more would
    # pass the 240 s budget
    clock = iter([0.0, 0.0, 100.0, 100.0])

    def evaluate(step: int) -> dict:
        return fake_results(step)

    de.run([1000, 2000, 3000], tmp_path, "0/1", evaluate, meta={}, stop_after=240.0, clock=lambda: next(clock))
    assert len(de.done_steps(tmp_path)) == 1


def test_run_refuses_a_folder_with_records_of_another_configuration(tmp_path: Path):
    de.run([1000, 2000], tmp_path, "0/1", lambda step: fake_results(step), meta={"model": "m", "limit": 20})
    with pytest.raises(ValueError, match="another configuration"):
        de.run([1000, 2000, 3000], tmp_path, "0/1", lambda step: fake_results(step), meta={"model": "m", "limit": None})
    # a key outside CONFIG (the GPU's name) may differ
    de.run([1000, 2000, 3000], tmp_path, "0/1", lambda step: fake_results(step),
           meta={"model": "m", "limit": 20, "gpu": "other"})
    assert de.done_steps(tmp_path) == {1000, 2000, 3000}
