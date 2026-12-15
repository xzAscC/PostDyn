import json
from pathlib import Path

from scripts import collect_olmo_evals as collect


def _metrics(folder: Path, index: int, task: str, score: float) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"task-{index:03d}-{task}-metrics.json").write_text(json.dumps(
        {"task_name": task, "num_instances": 10, "task_config": {"metadata": {"alias": task + "::olmes"}},
         "compute_config": {"batch_size": "auto" if task == "gsm8k" else 1},
         "metrics": {"primary_score": score, "acc_raw": score, "bits_per_byte_corr": 1.5}}))


def test_each_model_gets_its_own_file_sorted_by_step_with_the_final_model_last(tmp_path: Path) -> None:
    plan = {"models": {
        "olmo2-7b": {"points": [{"step": 1000, "tokens": 4e9, "revision": "stage1-step1000-tokens5B"},
                                {"step": 2000, "tokens": 8e9, "revision": "stage1-step2000-tokens9B"}]},
        "olmo3-7b": {"points": [{"step": 1000, "tokens": 4e9, "revision": "stage1-step1000"}]}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    out = tmp_path / "out"
    _metrics(out / "olmo2-7b" / "main" / "A", 0, "arc_easy:mc", 0.9)
    _metrics(out / "olmo2-7b" / "stage1-step2000-tokens9B" / "A", 0, "arc_easy:mc", 0.3)
    _metrics(out / "olmo2-7b" / "stage1-step1000-tokens5B" / "B", 0, "gsm8k", 0.0)
    _metrics(out / "olmo2-7b" / "stage1-step1000-tokens5B" / "A", 0, "arc_easy:mc", 0.25)
    _metrics(out / "olmo3-7b" / "stage1-step1000" / "A", 0, "sciq:rc", 0.5)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "olmo3-7b.jsonl").write_text("kept\n")
    collect.main([str(out), str(tmp_path / "results"), "--models", "olmo2-7b", "--plan", str(tmp_path / "plan.json")])
    found = [json.loads(line) for line in (tmp_path / "results" / "olmo2-7b.jsonl").read_text().splitlines()]
    assert [(r["step"], r["group"], r["task"]) for r in found] == [
        (1000, "A", "arc_easy:mc"), (1000, "B", "gsm8k"), (2000, "A", "arc_easy:mc"), (None, "A", "arc_easy:mc")]
    assert found[0]["tokens"] == 4e9 and found[0]["primary_score"] == 0.25 and found[0]["alias"] == "arc_easy:mc::olmes"
    assert [r["batch_size"] for r in found] == ["1", "auto", "1", "1"]
    assert (tmp_path / "results" / "olmo3-7b.jsonl").read_text() == "kept\n"


def test_letter_multiple_choice_rows_leave_out_the_log_likelihood_columns(tmp_path: Path) -> None:
    plan = {"models": {"olmo2-7b": {"points": []}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    _metrics(tmp_path / "out" / "olmo2-7b" / "main" / "A", 0, "arc_easy:mc", 0.9)
    _metrics(tmp_path / "out" / "olmo2-7b" / "main" / "A", 1, "arc_easy", 0.8)
    collect.main([str(tmp_path / "out"), str(tmp_path / "results"), "--plan", str(tmp_path / "plan.json")])
    found = {r["task"]: r for r in map(json.loads, (tmp_path / "results" / "olmo2-7b.jsonl").read_text().splitlines())}
    assert "bits_per_byte_corr" not in found["arc_easy:mc"] and found["arc_easy:mc"]["acc_raw"] == 0.9
    assert found["arc_easy"]["bits_per_byte_corr"] == 1.5
