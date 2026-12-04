import torch

from sft.schedule import EXPORT_DONE, export_copies, finished_exports, parse_steps, should_export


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


def test_parse_steps():
    assert parse_steps("50,100, 200,300") == frozenset({50, 100, 200, 300})
    assert parse_steps(None) is None
    assert parse_steps("") is None


def test_export_copies_without_fp32_steps_keep_fp32_at_every_export():
    # The 1.7B runs: the fp32 master weights in step_<n>/huggingface.
    for step in range(1, 121):
        expected = {".": "fp32"} if should_export(step, 50, 10) else {}
        assert export_copies(step, 50, 10, None) == expected


def test_export_copies_bf16_everywhere_plus_fp32_at_chosen_steps():
    fp32 = frozenset({50, 100, 200, 300})
    assert export_copies(7, 50, 10, fp32) == {".": "bf16"}
    assert export_copies(55, 50, 10, fp32) == {}
    assert export_copies(100, 50, 10, fp32) == {".": "bf16", "fp32": "fp32"}
    # A chosen fp32 step is exported even off the schedule.
    assert export_copies(105, 50, 10, frozenset({105})) == {".": "bf16", "fp32": "fp32"}


def test_bf16_export_cast_rounds_to_nearest():
    # verl narrows fp32 weights with tensor.to(torch.bfloat16); this must round, not truncate,
    # so that the bf16 export equals the copy the forward pass and vLLM use. Spacing near 1 is 2^-7.
    x = torch.tensor([1 + 0.75 * 2**-7, 1 + 0.25 * 2**-7, -(1 + 0.75 * 2**-7)])
    assert x.to(torch.bfloat16).tolist() == [1 + 2**-7, 1.0, -(1 + 2**-7)]


def test_drop_after_checkpoint_removes_redone_steps(tmp_path):
    from sft.schedule import drop_after_checkpoint

    ckpt = tmp_path
    (ckpt / "latest_checkpointed_iteration.txt").write_text("25")
    exports = ckpt / "exports"
    for step in (24, 25, 26, 29):
        (exports / f"step_{step}" / "huggingface").mkdir(parents=True)
        (exports / f"step_{step}" / EXPORT_DONE).touch()
    (exports / "uploaded.txt").write_text("24 111\n25 112\n26 113\n29\n")
    folders = [ckpt / "eval", ckpt / "eval-t0.6-p0.95"]      # greedy, and the default sampling of sft.evaluate
    for evals in folders:
        evals.mkdir()
        for name in ("step_25.json", "step_26.json", "step_26.id.jsonl", "wandb_id"):
            (evals / name).write_text("x")
    assert drop_after_checkpoint(ckpt) == [26, 29]
    assert [s for s, _ in finished_exports(exports)] == [24, 25]
    assert (exports / "uploaded.txt").read_text() == "24 111\n25 112\n"
    for evals in folders:
        assert sorted(p.name for p in evals.iterdir()) == ["step_25.json", "wandb_id"]
