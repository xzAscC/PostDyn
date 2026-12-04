"""Tests for SFT data preparation (src/postdyn/sft_data.py, scripts/prepare_sft_data.py)."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from postdyn import sft_data
from postdyn.sft_data import (
    length_stats,
    normalize_problem,
    prepare,
    r1_candidates,
    r1_wrong,
    select_problems,
    split_records,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _row(uuid: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "uuid": uuid,
        "problem": f"Problem {uuid}: find x.",
        "answer": "42",
        "source": "olympiads",
        "question_type": "math-word-problem",
        "generations": [f"<think>a {uuid}</think> 42", f"<think>b {uuid}</think> 42"],
        "correctness_math_verify": [True, True],
        "is_reasoning_complete": [True, True],
        "finish_reasons": None,
    }
    row.update(overrides)
    return row


def _count_words(texts: list[str]) -> list[int]:
    return [len(text.split()) for text in texts]


def test_normalize_problem_lowercases_and_collapses_whitespace() -> None:
    assert normalize_problem("  Find  X\n\tif $x=1$ ") == "find x if $x=1$"


def test_r1_candidates_need_verified_complete_and_stopped() -> None:
    row = _row(
        "u",
        generations=["ok", "wrong", "incomplete", "cut", "ok-no-reason"],
        correctness_math_verify=[True, False, True, True, True],
        is_reasoning_complete=[True, True, False, True, True],
        finish_reasons=["stop", "stop", "stop", "length", None],
    )
    assert r1_candidates(row) == ["ok", "ok-no-reason"]


def test_r1_candidates_skip_finish_check_when_field_missing() -> None:
    assert r1_candidates(_row("u", finish_reasons=None)) == [
        "<think>a u</think> 42",
        "<think>b u</think> 42",
    ]


def test_r1_candidates_treat_short_flag_lists_as_false() -> None:
    row = _row("u", correctness_math_verify=[True], is_reasoning_complete=[True, True])
    assert r1_candidates(row) == ["<think>a u</think> 42"]


def test_r1_wrong_needs_a_verified_wrong_answer() -> None:
    row = _row(
        "u",
        generations=["ok", "wrong", "unchecked", "wrong-cut"],
        correctness_math_verify=[True, False, None, False],
        is_reasoning_complete=[True, True, True, False],
        finish_reasons=["stop", "stop", "stop", "length"],
    )
    assert r1_wrong(row) == ["wrong", "wrong-cut"]


def test_select_problems_pick_a_seeded_wrong_answer_when_there_is_one() -> None:
    mixed = [
        _row(
            f"m{index}",
            generations=["right", f"wrong-a {index}", f"wrong-b {index}"],
            correctness_math_verify=[True, False, False],
            is_reasoning_complete=[True, True, True],
        )
        for index in range(40)
    ]
    first, counts = select_problems(mixed + [_row("all-right")], set(), seed=3)
    alone, _ = select_problems([mixed[17]], set(), seed=3)

    assert first[17]["r1_answer"] == "right"
    assert alone[0]["r1_wrong_answer"] == first[17]["r1_wrong_answer"]
    assert {record["r1_wrong_answer"].split()[0] for record in first[:40]} == {"wrong-a", "wrong-b"}
    assert first[40]["r1_wrong_answer"] == ""
    assert counts["with_r1_wrong"] == 40


def test_select_problems_filters_and_counts_each_reason() -> None:
    rows = [
        _row("keep"),
        _row("mcq", question_type="MCQ"),
        _row("blank", answer="  "),
        _row("math500", problem="Convert  the POINT (0,3)."),
        _row("none", correctness_math_verify=[False, False]),
    ]
    kept, counts = select_problems(rows, {"convert the point (0,3)."}, seed=0)

    assert [record["uuid"] for record in kept] == ["keep"]
    assert counts == {
        "rows": 5,
        "dropped_question_type": 1,
        "dropped_empty_answer": 1,
        "dropped_math500_overlap": 1,
        "dropped_no_r1_candidate": 1,
        "with_r1_wrong": 0,
        "kept": 1,
    }
    assert set(kept[0]) == {"uuid", "problem", "answer", "source", "r1_answer", "r1_wrong_answer"}


def test_select_problems_strips_answer() -> None:
    kept, _ = select_problems([_row("u", answer=" 8 ")], set(), seed=0)
    assert kept[0]["answer"] == "8"


def test_select_problems_derives_missing_uuid_from_problem() -> None:
    rows = [{**_row("a"), "uuid": None}, {**_row("b"), "uuid": None}]
    kept, _ = select_problems(rows, set(), seed=0)
    ids = [record["uuid"] for record in kept]
    assert all(isinstance(i, str) and i.startswith("sha1-") for i in ids)
    assert len(set(ids)) == 2


def test_r1_choice_is_seeded_and_independent_of_other_rows() -> None:
    rows = [_row(f"u{index}") for index in range(40)]
    first, _ = select_problems(rows, set(), seed=3)
    again, _ = select_problems(rows, set(), seed=3)
    alone, _ = select_problems([rows[17]], set(), seed=3)

    assert first == again
    assert alone[0]["r1_answer"] == first[17]["r1_answer"]
    # Random, not always the first candidate.
    assert {record["r1_answer"].split()[0] for record in first} == {"<think>a", "<think>b"}


def test_length_stats_reports_percentiles_and_threshold_counts() -> None:
    stats = length_stats(list(range(1, 101)) + [40_000])

    assert stats["n"] == 101
    assert stats["max"] == 40_000
    assert set(stats) >= {"mean", "p50", "p75", "p90", "p95", "p99", "max", "above"}
    assert stats["above"] == {"4096": 1, "8192": 1, "16384": 1, "32768": 1}


def test_split_records_holds_out_eval_with_fixed_seed() -> None:
    records = [{"uuid": f"u{index:02d}"} for index in range(30)]
    eval_set, train = split_records(records, n_eval=5, seed=1)
    eval_again, train_again = split_records(list(reversed(records)), n_eval=5, seed=1)

    assert len(eval_set) == 5 and len(train) == 25
    assert {r["uuid"] for r in eval_set}.isdisjoint(r["uuid"] for r in train)
    # Independent of input order: records are sorted by uuid before shuffling.
    assert eval_set == eval_again and train == train_again
    assert [r["uuid"] for r in train] != sorted(r["uuid"] for r in train)


def test_prepare_writes_jsonl_and_stats(tmp_path: Path) -> None:
    rows = [_row(f"u{index:02d}") for index in range(12)] + [_row("mcq", question_type="MCQ")]
    rows[0] = _row("u00", correctness_math_verify=[True, False])  # its second answer is wrong
    stats = prepare(rows, set(), _count_words, tmp_path, n_eval=4, seed=0)

    eval_rows = [json.loads(line) for line in (tmp_path / "eval.jsonl").read_text().splitlines()]
    train_rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert len(eval_rows) == 4 and len(train_rows) == 8
    assert set(train_rows[0]) == {
        "uuid", "problem", "answer", "source", "r1_answer", "problem_tokens", "r1_tokens",
        "r1_wrong_answer", "r1_wrong_tokens",
    }
    assert train_rows[0]["r1_tokens"] == 3  # "<think>a uXX</think> 42" has three words
    by_id = {r["uuid"]: r for r in eval_rows + train_rows}
    assert by_id["u00"]["r1_wrong_answer"] == "<think>b u00</think> 42"
    assert by_id["u00"]["r1_wrong_tokens"] == 3
    assert by_id["u01"]["r1_wrong_answer"] == "" and by_id["u01"]["r1_wrong_tokens"] == 0

    saved = json.loads((tmp_path / "stats.json").read_text())
    assert saved == stats
    assert saved["counts"]["dropped_question_type"] == 1
    assert saved["split"] == {"eval": 4, "train": 8}
    assert set(saved["tokens"]) == {"problem", "r1_answer", "total"}
    assert saved["tokens"]["total"]["n"] == 12


def test_prepare_refuses_to_overwrite_existing_outputs(tmp_path: Path) -> None:
    (tmp_path / "train.jsonl").write_text("old\n")
    try:
        prepare([_row("u")], set(), _count_words, tmp_path, n_eval=0, seed=0)
    except FileExistsError:
        pass
    else:
        raise AssertionError("prepare overwrote an existing run")


def test_script_main_runs_with_injected_loaders(tmp_path: Path) -> None:
    script = importlib.import_module("scripts.prepare_sft_data")
    rows = [_row(f"u{index:02d}") for index in range(6)]
    code = script.main(
        ["--out-dir", str(tmp_path), "--run-name", "smoke", "--n-eval", "2", "--revision", "abc"],
        load_rows=lambda revision: rows,
        load_math500=lambda: {normalize_problem(rows[0]["problem"])},  # pyright: ignore[reportArgumentType]
        count_tokens=_count_words,
    )

    run_dir = tmp_path / "smoke"
    assert code == 0
    stats = json.loads((run_dir / "stats.json").read_text())
    assert stats["counts"]["dropped_math500_overlap"] == 1
    assert stats["dataset"] == {
        "id": sft_data.DATASET_ID,
        "config": sft_data.DATASET_CONFIG,
        "revision": "abc",
    }
    assert stats["tokenizer"] == sft_data.TOKENIZER_ID
    assert "kept" in (run_dir / "run.log").read_text()
