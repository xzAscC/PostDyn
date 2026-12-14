import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import drive_olmo_evals_osc as drive  # noqa: E402


def _plan(count: int = 5) -> dict:
    points = [{"step": 1000 * (i + 1), "repo": "allenai/X", "revision": f"stage1-step{1000 * (i + 1)}"}
              for i in range(count)]
    return {"models": {"olmo2-7b": {"suite": "olmo2", "final": {"repo": "allenai/X", "revision": "main"},
                                    "points": points},
                       "olmo3-7b": {"suite": "olmo3", "final": {"repo": "allenai/Y", "revision": "main"},
                                    "points": points}}}


def test_units_put_group_a_first_and_let_the_models_take_turns_coarse_to_fine() -> None:
    work = drive.units(_plan(), ["A", "B"])
    assert [u["group"] for u in work] == ["A"] * 12 + ["B"] * 12
    assert [(u["model"], u["label"]) for u in work[:6]] == [
        ("olmo2-7b", "final"), ("olmo3-7b", "final"), ("olmo2-7b", "s1000"), ("olmo3-7b", "s1000"),
        ("olmo2-7b", "s5000"), ("olmo3-7b", "s5000")]
    assert [u["label"] for u in work[:12] if u["model"] == "olmo2-7b"] == ["final", "s1000", "s5000", "s3000", "s2000", "s4000"]
    assert work[0]["job"] == "olmoev-olmo2-7b-final-A"
    assert work[0]["out"] == drive.OUT / "olmo2-7b" / "main" / "A"
    assert len({u["job"] for u in work}) == 24
    assert {u["out"] for u in work if u["model"] == "olmo3-7b"}.isdisjoint({u["out"] for u in work if u["model"] == "olmo2-7b"})


def test_partition_keeps_the_quiet_window_cap() -> None:
    pre, nextgen = "ascend:preemptible-nextgen", "ascend:nextgen"
    night = datetime(2026, 12, 14, 1, 0)
    assert drive.partition_for("ascend", 4, {pre: 40}, night, 2) == (pre, [])
    assert drive.partition_for("ascend", 4, {pre: 46}, night, 2) == (nextgen, [])
    quiet = datetime(2026, 12, 14, 13, 0)
    assert drive.partition_for("ascend", 1, {pre: 5}, quiet, 2) == (pre, [])
    assert drive.partition_for("ascend", 2, {pre: 5}, quiet, 2) == (nextgen, [])
    assert drive.partition_for("ascend", 2, {pre: 5, nextgen: 23}, quiet, 2) is None
    after = datetime(2026, 12, 15, 15, 30)
    assert drive.partition_for("ascend", 4, {pre: 40}, after, 2) == (pre, [])


def test_the_32b_models_go_to_cardinal_debug_within_its_cap() -> None:
    now = datetime(2026, 12, 14, 13, 0)
    assert drive.partition_for("cardinal", 1, {"ascend:preemptible-nextgen": 6}, now, 1) == ("cardinal:debug", [])
    assert drive.partition_for("cardinal", 1, {"cardinal:debug": 4}, now, 1) is None


def test_a_job_that_would_run_into_the_quiet_window_gets_a_deadline() -> None:
    morning = datetime(2026, 12, 14, 10, 30)
    partition, extra = drive.partition_for("ascend", 1, {}, morning, 3)
    assert partition == "ascend:preemptible-nextgen"
    assert "--deadline=2026-12-14T12:00:00" in extra
    assert drive.partition_for("ascend", 1, {}, datetime(2026, 12, 14, 11, 30), 3) == ("ascend:nextgen", [])


def test_my_jobs_reads_both_clusters_and_only_olmoev_jobs_with_gpus() -> None:
    listing = {"ascend": ["olmoev-olmo2-7b-s1000-A|preemptible-nextgen|RUNNING|gres/gpu:1",
                          "olmoev-olmo2-13b-final-A|nextgen|PENDING|gres:gpu:a100:2",
                          "robust-qwen|preemptible-nextgen|RUNNING|gres/gpu:2", ""],
               "cardinal": ["olmoev-dlA|cpu|RUNNING|N/A", "olmoev-olmo2-32b-final-A|debug|RUNNING|gres/gpu:1"]}
    assert drive.my_jobs(listing) == {
        "olmoev-olmo2-7b-s1000-A": ("ascend:preemptible-nextgen", "RUNNING", 1),
        "olmoev-olmo2-13b-final-A": ("ascend:nextgen", "PENDING", 2),
        "olmoev-olmo2-32b-final-A": ("cardinal:debug", "RUNNING", 1)}


def test_failures_count_failed_jobs_in_a_row_but_not_cancelled_ones(tmp_path: Path) -> None:
    unit = {"job": "olmoev-olmo2-7b-s1000-A"}
    import os
    for i, (out, err) in enumerate([("=== done", ""), ("x", "Traceback"), ("x", "*** JOB 3 CANCELLED AT now DUE TO PREEMPTION ***"),
                                    ("x", "Traceback")]):
        (tmp_path / f"{unit['job']}-{i}.out").write_text(out)
        (tmp_path / f"{unit['job']}-{i}.err").write_text(err)
        os.utime(tmp_path / f"{unit['job']}-{i}.out", (i, i))
    (tmp_path / "olmoev-olmo2-7b-s10000-A-9.out").write_text("x")      # another unit
    assert drive.failures(unit, tmp_path) == 2
