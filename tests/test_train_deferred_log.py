import json

import numpy as np

from sft.deferred_log import CheckpointedLog, latest_checkpoint_step


def _log(saved, store=None):
    emitted = []
    log = CheckpointedLog(lambda data, step, backend: emitted.append((step, data)), lambda: saved["step"], store)
    return log, emitted


def test_metrics_wait_for_a_checkpoint_that_covers_their_step():
    saved = {"step": 0}
    log, emitted = _log(saved)
    for step in (1, 2, 3):
        log.log({"loss": step}, step)
    assert emitted == []
    saved["step"] = 2  # checkpoint at step 2 saved
    log.log({"loss": 4}, 4)
    assert [s for s, _ in emitted] == [1, 2]
    saved["step"] = 4
    log.flush()
    assert [s for s, _ in emitted] == [1, 2, 3, 4]


def test_unsaved_steps_are_dropped_so_a_resume_can_relog_them():
    log, emitted = _log({"step": 2})
    for step in (1, 2, 3):
        log.log({"loss": step}, step)
    log.flush()  # e.g. at exit after a preemption: step 3 is never written
    assert emitted == [(1, {"loss": 1}), (2, {"loss": 2})]


def test_resume_resends_checkpointed_steps_from_the_store(tmp_path):
    store = tmp_path / "metrics.jsonl"
    saved = {"step": 0}
    first, _ = _log(saved, store)
    for step in (1, 2, 3, 4, 5):
        first.log({"loss": np.float32(step)}, step)
        saved["step"] = 3 if step >= 3 else 0  # checkpoint at 3, then the job is killed
    # The resumed job (checkpoint 3) re-sends steps 1-3, which W&B may have lost, and
    # forgets steps 4-5, which it recomputes.
    resumed, emitted = _log(saved, store)
    resumed.flush()
    assert [s for s, _ in emitted] == [1, 2, 3]
    assert [json.loads(line)["step"] for line in store.read_text().splitlines()] == [1, 2, 3]
    resumed.log({"loss": 4.5}, 4)
    assert json.loads(store.read_text().splitlines()[-1]) == {"step": 4, "data": {"loss": 4.5}}


def test_latest_checkpoint_step(tmp_path):
    assert latest_checkpoint_step(tmp_path) == 0
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("12\n")
    assert latest_checkpoint_step(tmp_path) == 12
