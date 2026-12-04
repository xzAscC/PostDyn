from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import postdyn.persistence as persistence
from postdyn.persistence import (
    RunDir,
    append_jsonl,
    atomic_write_json,
    load_eigensystem,
    read_jsonl,
    save_eigensystem,
    tee_log,
    write_jsonl,
)


def test_atomic_write_json_writes_valid_json_and_leaves_no_tmp(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    atomic_write_json(path, {"ok": [1, 2]})
    assert json.loads(path.read_text()) == {"ok": [1, 2]}
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_json_preserves_original_on_serialize_failure(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metrics.json"
    path.write_text('{"original": true}')
    with pytest.raises((TypeError, ValueError)):
        atomic_write_json(path, {"bad": object()})
    assert path.read_text() == '{"original": true}'


def test_append_jsonl_appends_records(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    for i in range(3):
        append_jsonl(path, {"i": i})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [{"i": 0}, {"i": 1}, {"i": 2}]


def test_append_jsonl_reuses_handle_and_fsyncs(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "nested" / "metrics.jsonl"
    fsync_calls = 0
    real_fsync = persistence.os.fsync

    def counting_fsync(fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        real_fsync(fd)

    monkeypatch.setattr(persistence.os, "fsync", counting_fsync)
    persistence.close_all_jsonl_handles()

    append_jsonl(path, {"i": 1})
    handle = persistence._JSONL_HANDLES[path.absolute()]
    append_jsonl(path, {"i": 2})

    assert persistence._JSONL_HANDLES[path.absolute()] is handle
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        {"i": 1},
        {"i": 2},
    ]
    assert fsync_calls == 2

    persistence.close_all_jsonl_handles()
    assert persistence._JSONL_HANDLES == {}
    assert handle.closed
    append_jsonl(path, {"i": 3})
    assert len(persistence._JSONL_HANDLES) == 1


def test_atomic_write_json_evicts_cached_jsonl_handle(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"

    append_jsonl(path, {"a": 1})
    atomic_write_json(path, {"b": 2})
    append_jsonl(path, {"c": 3})

    text = path.read_text()
    atomic_value, _ = json.JSONDecoder().raw_decode(text)
    assert atomic_value == {"b": 2}
    lines = text.splitlines()
    assert json.loads(lines[-1]) == {"c": 3}


def test_read_jsonl_leaves_out_a_line_cut_off_by_a_killed_job(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    assert read_jsonl(path) == []
    path.write_text('{"a": 1}\n{"b": 2}\n{"c": ')
    assert read_jsonl(path) == [{"a": 1}, {"b": 2}]
    assert path.read_text().endswith('{"c": ')      # a file that another job may still write is left alone
    assert read_jsonl(path, repair=True) == [{"a": 1}, {"b": 2}]
    append_jsonl(path, {"c": 3})      # the next record starts a new line
    assert read_jsonl(path) == [{"a": 1}, {"b": 2}, {"c": 3}]


def test_read_jsonl_splits_records_at_newlines_only(tmp_path: Path) -> None:
    """Text may hold other line separators, which are written as they are (ensure_ascii=False)."""
    path = tmp_path / "rows.jsonl"
    rows = [{"text": "a\u2028b\u2029c\x85d"}, {"text": "e"}]
    for row in rows:
        append_jsonl(path, row)
    assert read_jsonl(path) == rows


def test_write_jsonl_replaces_the_file_under_an_open_append_handle(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    for value in range(3):
        append_jsonl(path, {"a": value})
    write_jsonl(path, [{"a": 0}])
    append_jsonl(path, {"a": 5})      # goes to the new file, not to the replaced one
    assert read_jsonl(path) == [{"a": 0}, {"a": 5}]
    assert [p.name for p in tmp_path.iterdir()] == ["records.jsonl"]


def test_rundir_paths_completed_units_and_manifest(tmp_path: Path) -> None:
    run = RunDir(tmp_path)
    assert run.path("logs", "run.log") == tmp_path / "logs" / "run.log"
    run.path("metrics.jsonl").write_text(
        '{"checkpoint": "c1", "layer": 2, "domain": "math"}\n'
        '{"checkpoint": "c2", "layer": 3, "domain": "code"}\n'
    )
    assert run.completed_units() == {("c1", 2, "math"), ("c2", 3, "code")}
    manifest = run.manifest()
    values = vars(manifest) if hasattr(manifest, "__dict__") else manifest
    text = repr(values)
    for expected in ("repo", "revision", "dataset", "seed", "params"):
        assert expected in text


def test_eigensystem_roundtrip_uses_fp32_safetensors(tmp_path: Path) -> None:
    base = tmp_path / "eig" / "math"
    vals = torch.tensor([3.0, 1.0], dtype=torch.float64)
    vecs = torch.eye(2, dtype=torch.float64)
    save_eigensystem(base, vals, vecs)
    loaded_vals, loaded_vecs = load_eigensystem(base)
    assert loaded_vecs.shape == (2, 2)
    assert loaded_vecs.dtype == torch.float32
    torch.testing.assert_close(loaded_vals, vals)
    torch.testing.assert_close(loaded_vecs, vecs.float())


def test_tee_log_duplicates_stdout(tmp_path: Path, capsys) -> None:
    run = RunDir(tmp_path / "logs" / "run")
    with tee_log(run) as _:
        print("tee-marker")
    assert "tee-marker" in capsys.readouterr().out
    assert "tee-marker" in run.path("run.log").read_text()
