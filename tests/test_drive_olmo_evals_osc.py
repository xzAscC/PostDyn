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


def test_units_put_group_a_of_every_model_first_then_final_then_coarse_to_fine() -> None:
    work = drive.units(_plan(), ["A", "B"])
    assert [u["group"] for u in work] == ["A"] * 12 + ["B"] * 12
    first = [u["label"] for u in work[:6]]
    assert first == ["final", "s1000", "s5000", "s3000", "s2000", "s4000"]
    assert work[0]["job"] == "olmoev-olmo2-7b-final-A"
    assert work[0]["out"] == drive.OUT / "olmo2-7b" / "main" / "A"
    assert {u["out"] for u in work if u["model"] == "olmo3-7b"}.isdisjoint({u["out"] for u in work if u["model"] == "olmo2-7b"})


def test_partition_keeps_the_quiet_window_cap() -> None:
    night = datetime(2026, 12, 14, 1, 0)
    assert drive.partition_for(4, {"preemptible-nextgen": 40}, night, 2) == ("preemptible-nextgen", [])
    assert drive.partition_for(4, {"preemptible-nextgen": 46}, night, 2) == ("nextgen", [])
    quiet = datetime(2026, 12, 14, 13, 0)
    assert drive.partition_for(1, {"preemptible-nextgen": 5}, quiet, 2) == ("preemptible-nextgen", [])
    assert drive.partition_for(2, {"preemptible-nextgen": 5}, quiet, 2) == ("nextgen", [])
    assert drive.partition_for(2, {"preemptible-nextgen": 5, "nextgen": 23}, quiet, 2) is None
    after = datetime(2026, 12, 15, 15, 30)
    assert drive.partition_for(4, {"preemptible-nextgen": 40}, after, 2) == ("preemptible-nextgen", [])


def test_a_job_that_would_run_into_the_quiet_window_gets_a_deadline() -> None:
    morning = datetime(2026, 12, 14, 10, 30)
    partition, extra = drive.partition_for(1, {}, morning, 3)
    assert partition == "preemptible-nextgen"
    assert "--deadline=2026-12-14T12:00:00" in extra
    assert drive.partition_for(1, {}, datetime(2026, 12, 14, 11, 30), 3) == ("nextgen", [])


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
