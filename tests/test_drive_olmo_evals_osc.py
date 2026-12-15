import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import drive_olmo_evals_osc as drive  # noqa: E402


def _plan(count: int = 5) -> dict:
    points = [{"step": 1000 * (i + 1), "repo": "allenai/X", "revision": f"stage1-step{1000 * (i + 1)}"}
              for i in range(count)]
    return {"models": {"olmo2-7b": {"suite": "olmo2", "final": {"repo": "allenai/X", "revision": "main"},
                                    "points": points},
                       "olmo3-7b": {"suite": "olmo3", "final": {"repo": "allenai/Y", "revision": "main"},
                                    "points": points}}}


def test_units_put_the_final_models_first_then_group_a_and_let_the_models_take_turns_coarse_to_fine() -> None:
    work = drive.units(_plan(), ["A", "B"])
    assert [(u["model"], u["label"], u["group"]) for u in work[:4]] == [
        ("olmo2-7b", "final", "A"), ("olmo3-7b", "final", "A"), ("olmo2-7b", "final", "B"), ("olmo3-7b", "final", "B")]
    assert [u["group"] for u in work[4:]] == ["A"] * 10 + ["B"] * 10
    assert [(u["model"], u["label"]) for u in work[4:8]] == [
        ("olmo2-7b", "s1000"), ("olmo3-7b", "s1000"), ("olmo2-7b", "s5000"), ("olmo3-7b", "s5000")]
    assert [u["label"] for u in work[4:14] if u["model"] == "olmo2-7b"] == ["s1000", "s5000", "s3000", "s2000", "s4000"]
    assert work[0]["job"] == "olmoev-olmo2-7b-final-A"
    assert work[0]["out"] == drive.OUT / "olmo2-7b" / "main" / "A"
    assert len({u["job"] for u in work}) == 24
    assert {u["out"] for u in work if u["model"] == "olmo3-7b"}.isdisjoint({u["out"] for u in work if u["model"] == "olmo2-7b"})


def test_units_put_the_points_of_a_last_model_after_all_other_units_group_b_first(monkeypatch) -> None:
    monkeypatch.setattr(drive, "LAST", {"olmo3-7b"})
    work = drive.units(_plan(), ["A", "B"])
    assert [(u["model"], u["label"]) for u in work[:4]] == [("olmo2-7b", "final"), ("olmo3-7b", "final")] * 2
    assert [(u["model"], u["group"]) for u in work[4:]] == (
        [("olmo2-7b", "A")] * 5 + [("olmo2-7b", "B")] * 5 + [("olmo3-7b", "B")] * 5 + [("olmo3-7b", "A")] * 5)
    assert [u["label"] for u in work[14:19]] == ["s1000", "s5000", "s3000", "s2000", "s4000"]
    assert [u["label"] for u in work[19:24]] == ["s1000", "s5000", "s3000", "s2000", "s4000"]


def test_olmo3_math_runs_one_answer_per_problem_in_the_suite_order() -> None:
    import json
    specs = drive.tasks({"suite": "olmo3", "group": "B"})
    assert specs[0] == "olmo3:base:gen" and specs[-1] == "bbh:cot::olmo3:heldout"
    math = [json.loads(s) for s in specs[1:-1]]
    assert [m["task_name"] for m in math[:4]] == ["gsm8k::olmo3:n8:v2", "gsm_symbolic::olmo3:n8:v2",
                                                 "gsm_symbolic:p1::olmo3:n8:v2", "gsm_symbolic:p2::olmo3:n8:v2"]
    kinds = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
             "precalculus"]
    assert [m["task_name"] for m in math[4:]] == [f"minerva_math_{k}::olmes:n4:v2" for k in kinds]
    assert drive.GROUPS["olmo3"]["B"][1] == "olmo3:base:math" and len(specs) == len(drive.GROUPS["olmo3"]["B"]) + 10
    assert all(m["metric_kwargs"] == {"pass_at_ks": [1], "maj_at_ks": [1]} for m in math)
    assert {m["generation_kwargs"]["repeats"] for m in math} == {1}
    assert math[0]["metadata"]["alias"] == "gsm8k::olmo3:n1:v2" and math[4]["metadata"]["alias"].endswith(":n1:v2")
    assert drive.tasks({"suite": "olmo2", "group": "B"}) == drive.GROUPS["olmo2"]["B"]


def test_a_final_models_job_goes_before_the_points_of_mine() -> None:
    assert drive.nice("final") == 100 and drive.nice("s1000") - 100 > 30 * 1390      # more than a day of age


def test_partition_keeps_the_quiet_window_cap() -> None:
    pre, nextgen = "ascend:preemptible-nextgen", "ascend:nextgen"
    night = datetime(2026, 12, 14, 1, 0)
    assert drive.partition_for("ascend", 4, {pre: 40}, night, 2)[0] == pre
    assert drive.partition_for("ascend", 4, {pre: 46}, night, 2) == (nextgen, [])
    assert drive.partition_for("ascend", 1, {pre: 6}, night, 2, shared=True) == (nextgen, [])
    quiet = datetime(2026, 12, 14, 13, 0)
    assert drive.partition_for("ascend", 1, {pre: 5}, quiet, 2) == (pre, [])
    assert drive.partition_for("ascend", 2, {pre: 5}, quiet, 2) == (nextgen, [])
    assert drive.partition_for("ascend", 2, {pre: 5, nextgen: 63}, quiet, 2) is None
    assert drive.partition_for("ascend", 2, {pre: 5, nextgen: 62}, quiet, 2) == (nextgen, [])
    assert drive.partition_for("ascend", 1, {pre: 45, nextgen: 45}, night, 2) is None      # ASCEND_CAP
    assert drive.partition_for("ascend", 1, {pre: 45, nextgen: 44}, night, 2)[0] == pre
    assert drive.partition_for("ascend", 1, {pre: 0}, quiet, 2, final=True) == (nextgen, [])
    assert drive.partition_for("ascend", 1, {}, night, 2, final=True) == (nextgen, [])
    after = datetime(2026, 12, 15, 15, 30)
    assert drive.partition_for("ascend", 4, {pre: 40}, after, 2) == (pre, [])


def test_the_13b_model_runs_on_one_gpu_with_its_memory_settings() -> None:
    assert drive.placements("olmo2-13b", "A") == [("ascend", 1, 4)]
    assert drive.job_env({"PATH": "/bin"}, "olmo2-13b") == {"PATH": "/bin", "OLMOEV_MEMORY": "0.86:4096"}
    assert drive.job_env({"PATH": "/bin"}, "olmo2-7b") == {"PATH": "/bin"}
    assert drive.job_env({"PATH": "/bin"}, "olmo2-7b", "B") == {"PATH": "/bin", "OLMOEV_BATCH": "auto"}
    assert drive.CPUS["B"] * 4027 / 1024 > 60 and drive.CPUS["A"] == 8      # GB of host memory a GPU on nextgen
    assert drive.job_env({"PATH": "/bin"}, "olmo2-13b", "B") == {"PATH": "/bin", "OLMOEV_MEMORY": "0.86:4096",
                                                                 "OLMOEV_BATCH": "auto"}


def test_the_32b_models_overflow_to_preemptible_quad_within_its_cap() -> None:
    now, quad = datetime(2026, 12, 14, 13, 0), "ascend:preemptible-quad"
    assert drive.placements("olmo2-32b", "B") == [("cardinal", 1, 1), ("quad", 2, 4)]
    assert drive.placements("olmo3-32b", "A", "final") == [("quad", 2, 4)]
    assert drive.placements("olmo3-32b", "B", "s1000") == [("quad", 2, 4)]
    assert drive.placements("olmo3-32b", "A", "s1000") == [("cardinal", 1, 1), ("quad", 2, 4)]
    assert drive.placements("olmo2-7b", "A") == [("ascend", 1, 2)]
    assert drive.partition_for("quad", 2, {quad: 14}, now, 4) == (quad, [])
    assert drive.partition_for("quad", 2, {quad: 15}, now, 4) is None
    assert drive.partition_for("quad", 2, {"ascend:nextgen": 89}, now, 4) is None      # ASCEND_CAP


def test_the_final_models_and_group_b_of_ascend_models_run_on_cardinal_debug_alone() -> None:
    assert drive.placements("olmo3-7b", "B", "final") == [("cardinal", 1, 1)]
    assert drive.placements("olmo2-13b", "B", "final") == [("cardinal", 1, 1)]
    assert drive.placements("olmo2-7b", "A", "final") == [("cardinal", 1, 1)]
    assert drive.placements("olmo3-7b", "B", "s1000") == [("cardinal", 1, 1)]
    assert drive.placements("olmo2-1b", "B", "s1000") == [("cardinal", 1, 1)]
    assert drive.placements("olmo3-7b", "A", "s1000") == [("ascend", 1, 3)]
    assert drive.placements("olmo2-32b", "B", "s1000") == [("cardinal", 1, 1), ("quad", 2, 4)]


def test_the_32b_models_go_to_cardinal_debug_within_its_cap() -> None:
    now = datetime(2026, 12, 14, 13, 0)
    assert drive.partition_for("cardinal", 1, {"ascend:preemptible-nextgen": 6}, now, 1) == ("cardinal:debug", [])
    assert drive.partition_for("cardinal", 1, {"cardinal:debug": 4}, now, 1) == ("cardinal:debug", [])
    assert drive.partition_for("cardinal", 1, {"cardinal:debug": 5}, now, 1) is None


def test_every_preemptible_job_before_the_quiet_window_gets_its_deadline() -> None:
    for hours in (1, 3):
        partition, extra = drive.partition_for("ascend", 1, {}, datetime(2026, 12, 14, 1, 0), hours)
        assert partition == "ascend:preemptible-nextgen"
        assert "--deadline=2026-12-14T12:00:00" in extra and "--time-min=0:30:00" in extra
    assert drive.partition_for("ascend", 1, {}, datetime(2026, 12, 14, 11, 30), 3) == ("ascend:nextgen", [])
    assert drive.partition_for("ascend", 1, {}, datetime(2026, 12, 15, 16, 0), 3) == ("ascend:preemptible-nextgen", [])


def test_my_jobs_reads_both_clusters_and_only_olmoev_jobs_with_gpus() -> None:
    listing = {"ascend": ["olmoev-olmo2-7b-s1000-A|preemptible-nextgen|RUNNING|gres/gpu:1",
                          "olmoev-olmo2-13b-final-A|nextgen|PENDING|gres:gpu:a100:2",
                          "robust-qwen|preemptible-nextgen|RUNNING|gres/gpu:2", ""],
               "cardinal": ["olmoev-dlA|cpu|RUNNING|N/A", "olmoev-olmo2-32b-final-A|debug|RUNNING|gres/gpu:1"]}
    jobs, others = drive.my_jobs(listing)
    assert jobs == {
        "olmoev-olmo2-7b-s1000-A": ("ascend:preemptible-nextgen", "RUNNING", 1),
        "olmoev-olmo2-13b-final-A": ("ascend:nextgen", "PENDING", 2),
        "olmoev-olmo2-32b-final-A": ("cardinal:debug", "RUNNING", 1)}
    assert others == {"ascend:preemptible-nextgen"}
    _, others = drive.my_jobs({"ascend": ["rd-x|nextgen,preemptible-nextgen|PENDING|gres/gpu:1"]})
    assert others == {"ascend:nextgen", "ascend:preemptible-nextgen"}
def _job(folder: Path, unit: dict, i: int, out: str, err: str) -> None:
    import os
    (folder / f"{unit['job']}-{i}.out").write_text(out)
    (folder / f"{unit['job']}-{i}.err").write_text(err)
    os.utime(folder / f"{unit['job']}-{i}.out", (i, i))


def test_failures_count_failed_jobs_in_a_row_but_not_cancelled_ones(tmp_path: Path) -> None:
    unit = {"job": "olmoev-olmo2-7b-s1000-A", "out": tmp_path / "out"}
    for i, (out, err) in enumerate([("=== done", ""), ("x", "Traceback"),
                                    ("x", "*** JOB 3 ON a1 CANCELLED AT 2026-12-14T01:00:00 DUE TO PREEMPTION ***"),
                                    ("x", "*** JOB 4 ON a1 CANCELLED AT 2026-12-14T01:00:00 DUE to SIGNAL Terminated ***"),
                                    ("x", "slurmstepd: error: *** JOB 5 ON a1 CANCELLED AT 2026-12-14T01:00:00 ***"),
                                    ("x", "Traceback")]):
        _job(tmp_path, unit, i, out, err)
    (tmp_path / "olmoev-olmo2-7b-s10000-A-9.out").write_text("x")      # another unit
    assert drive.failures(unit, tmp_path) == 2


def test_a_time_limit_counts_as_failed_only_without_a_new_result(tmp_path: Path) -> None:
    unit = {"job": "olmoev-olmo3-32b-final-A", "out": tmp_path / "out"}
    (tmp_path / "out").mkdir()
    for i in range(5):
        (tmp_path / "out" / f"task-{i:03d}-x-metrics.json").write_text("{}")
    limit = "*** JOB 1 ON c1 CANCELLED AT 2026-12-14T01:00:00 DUE TO TIME LIMIT ***"
    _job(tmp_path, unit, 0, "=== a metrics=0 ===", limit)      # 0 -> 3: progress
    _job(tmp_path, unit, 1, "=== a metrics=3 ===", limit)      # 3 -> 5: progress
    assert drive.failures(unit, tmp_path) == 0
    _job(tmp_path, unit, 2, "=== a metrics=5 ===", limit)      # 5 -> 5: none
    _job(tmp_path, unit, 3, "=== a metrics=5 ===", limit)
    assert drive.failures(unit, tmp_path) == 2


def test_a_job_with_progress_ends_the_row_and_an_old_log_without_its_count_is_no_failure(tmp_path: Path) -> None:
    unit = {"job": "olmoev-olmo3-32b-final-A", "out": tmp_path / "out"}
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "task-000-x-metrics.json").write_text("{}")
    limit = "*** JOB 1 ON c1 CANCELLED AT 2026-12-14T01:00:00 DUE TO TIME LIMIT ***"
    _job(tmp_path, unit, 0, "x", "Traceback")                      # before the progress: not in the row
    _job(tmp_path, unit, 1, "=== a metrics=0 ===", limit)          # 0 -> 1
    _job(tmp_path, unit, 2, "=== a ===", limit)                    # no count: says nothing
    assert drive.failures(unit, tmp_path) == 0


def test_olmo3_base_easy_samples_the_long_tasks_and_keeps_the_suites_order() -> None:
    import json
    assert drive.GROUPS["olmo3"]["A"][:2] == ["olmo3:base_easy:qa_rc", "olmo3:base_easy:qa_bpb"]
    for label in ("final", "s1000"):
        found = drive.tasks({"label": label, "suite": "olmo3", "group": "A"})
        assert len(found) == 21 + 21 + 5 and found[42:] == drive.GROUPS["olmo3"]["A"][2:]
        specs = [json.loads(t) for t in found if t.startswith("{")]
        assert len(specs) == 12 and all(s["limit"] == 1000 and s["metadata"]["alias"] == s["task_name"] for s in specs)
        assert {s["task_name"] for s in specs} >= {"hellaswag:rc::olmes:full", "hellaswag:rc:bpb::olmes:full"}
        assert found[3] == json.dumps({"task_name": "jeopardy:rc::gen2mc:xlarge", "limit": 1000,
                                       "metadata": {"alias": "jeopardy:rc::gen2mc:xlarge"}})
    assert drive.tasks({"label": "s1000", "suite": "olmo2", "group": "A"}) == drive.GROUPS["olmo2"]["A"]


def test_arguments_stop_defaults_to_stop_and_reads_an_eastern_time() -> None:
    assert drive.arguments([]).stop == drive.STOP
    assert drive.arguments(["--stop", "2026-12-18T18:00"]).stop == drive.datetime(2026, 12, 18, 18, 0)
    with pytest.raises(SystemExit):
        drive.arguments(["--stop", "2026-12-18T18:00-05:00"])
