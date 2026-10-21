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


def test_drop_after_checkpoint_removes_redone_steps(tmp_path):
    from sft.schedule import drop_after_checkpoint

    ckpt = tmp_path
    (ckpt / "latest_checkpointed_iteration.txt").write_text("25")
    exports, evals = ckpt / "exports", ckpt / "eval"
    for step in (24, 25, 26, 29):
        (exports / f"step_{step}" / "huggingface").mkdir(parents=True)
        (exports / f"step_{step}" / EXPORT_DONE).touch()
    (exports / "uploaded.txt").write_text("24 111\n25 112\n26 113\n29\n")
    evals.mkdir()
    for name in ("step_25.json", "step_26.json", "step_26.id.jsonl", "wandb_id"):
        (evals / name).write_text("x")
    assert drop_after_checkpoint(ckpt) == [26, 29]
    assert [s for s, _ in finished_exports(exports)] == [24, 25]
    assert (exports / "uploaded.txt").read_text() == "24 111\n25 112\n"
    assert sorted(p.name for p in evals.iterdir()) == ["step_25.json", "wandb_id"]
