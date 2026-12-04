from __future__ import annotations

import json
from pathlib import Path

import pytest

from postdyn import bench
from postdyn.persistence import close_all_jsonl_handles

import scripts.q2_common as q2_common


def test_load_items_returns_cached_list_objects(monkeypatch) -> None:
    val = [bench.BenchItem("v", "validation", {})]
    test = [bench.BenchItem("t", "test", {})]
    calls = 0

    def load_benchmark(_spec, source=None):
        nonlocal calls
        calls += 1
        return val, test

    monkeypatch.setattr(bench, "load_benchmark", load_benchmark)
    domain = "math"
    q2_common._ITEMS_CACHE.pop((domain, 1, False), None)

    first_val, first_test = q2_common.load_items(domain, 1, tiny=False)
    second_val, second_test = q2_common.load_items(domain, 1, tiny=False)

    assert first_val is second_val
    assert first_test is second_test
    assert calls == 1


def test_load_items_threads_livecodebench_jsonl_env(monkeypatch, tmp_path) -> None:
    import importlib.util as _util
    import json as _json
    import sys as _sys

    spec = _util.spec_from_file_location("q2_common_envtest", "scripts/q2_common.py")
    mod = _util.module_from_spec(spec)
    _sys.modules["q2_common_envtest"] = mod
    spec.loader.exec_module(mod)
    rows = [
        {
            "question_id": f"question-{i}",
            "question_content": f"Solve question {i}",
            "starter_code": "",
            "public_test_cases": _json.dumps(
                [{"input": "1", "output": "1", "testtype": "stdin"}]
            ),
        }
        for i in range(40)
    ]
    src = tmp_path / "release_v6_test.jsonl"
    src.write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
    monkeypatch.setenv("POSTDYN_LIVECODEBENCH_JSONL", str(src))
    val, test = mod.load_items("code", None, tiny=False)
    assert len(val) == 30 and len(test) == 10
    assert "Solve question" in val[0].prompt


def test_jsonl_readers_skip_blank_lines_and_raise_on_a_cut_off_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "validation.jsonl"
    row = {"domain": "math", "layer": 0, "alpha": 1.0, "condition": "high"}
    row |= {"item_id": "a", "correct": True}
    path.write_text(json.dumps(row) + "\n\n" + json.dumps(row | {"item_id": "b"}))
    assert q2_common.completed_item_keys(path) == {
        ("math", 0, 1.0, "high", "a"),
        ("math", 0, 1.0, "high", "b"),
    }
    assert q2_common.completed_keys(path) == {("math", 0, 1.0, "high")}
    assert q2_common.validation_scores(path, "math") == [
        {"layer": 0, "alpha": 1.0, "condition": "high", "accuracy": 1.0}
    ]
    assert q2_common.validation_scores(path, "math", {"low"}) == []
    path.write_text(json.dumps(row) + "\n" + json.dumps(row)[:20])
    for read in (q2_common.completed_keys, q2_common.completed_item_keys):
        with pytest.raises(json.JSONDecodeError):
            read(path)
    with pytest.raises(json.JSONDecodeError):
        q2_common.validation_scores(path, "math")
    missing = tmp_path / "missing.jsonl"
    assert q2_common.completed_keys(missing) == set()
    assert q2_common.completed_item_keys(missing) == set()
    assert q2_common.validation_scores(missing, "math") == []


def test_rows_with_unicode_line_separators_survive_a_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "gen_math.jsonl"
    row = {"item_id": "a", "text": "one\u2028two\u0085three\u2029four"}
    q2_common.append(path, row)
    close_all_jsonl_handles()
    assert list(q2_common.read_rows(path, "utf-8")) == [row]
