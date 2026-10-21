from sft.schedule import EXPORT_DONE, finished_exports, should_export


def test_finished_exports_skip_unfinished_and_sort_by_step(tmp_path):
    for step, done in ((10, True), (2, True), (3, False)):
        (tmp_path / f"step_{step}" / "huggingface").mkdir(parents=True)
        if done:
            (tmp_path / f"step_{step}" / EXPORT_DONE).touch()
    (tmp_path / "notes").mkdir()
    assert finished_exports(tmp_path) == [
        (2, tmp_path / "step_2" / "huggingface"),
        (10, tmp_path / "step_10" / "huggingface"),
    ]
    assert finished_exports(tmp_path / "missing") == []


def test_should_export_dense_then_every():
    steps = [s for s in range(1, 121) if should_export(s, dense_until=50, every=10)]
    assert steps == list(range(1, 51)) + [60, 70, 80, 90, 100, 110, 120]


def test_should_export_disabled():
    assert not any(should_export(s, dense_until=0, every=0) for s in range(1, 100))
