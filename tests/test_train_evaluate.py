from sft.data import INSTRUCTION
from sft.evaluate import CHOICE_INSTRUCTION, boxed_letter, mmlu_pro_prompt, sample_rows


def test_mmlu_pro_prompt_lists_lettered_options():
    prompt = mmlu_pro_prompt("Which is prime?", ["4", "6", "7"])
    assert prompt.startswith("Which is prime?\n\nOptions:\nA. 4\nB. 6\nC. 7")
    assert prompt.endswith(CHOICE_INSTRUCTION)
    assert INSTRUCTION not in prompt


def test_boxed_letter_takes_the_last_box():
    assert boxed_letter("first \\boxed{A} then \\boxed{ C }.") == "C"
    assert boxed_letter("\\boxed{\\text{B}}") == "B"
    assert boxed_letter("no box") is None
    assert boxed_letter("\\boxed{42}") is None


def test_boxed_letter_accepts_the_option_text_after_the_letter():
    # Seen in Qwen3-1.7B-Base outputs on MMLU-Pro.
    assert boxed_letter("The correct answer is:\n\n\\boxed{E. 6,225 years old}") == "E"
    assert boxed_letter("\\boxed{(B)}") == "B"
    assert boxed_letter("\\boxed{\\textbf{D}}") == "D"
    assert boxed_letter("\\boxed{Answer}") is None


def test_sample_rows_is_fixed_and_bounded():
    rows = list(range(100))
    first = sample_rows(rows, 10, seed=0)
    assert first == sample_rows(rows, 10, seed=0)
    assert len(first) == 10 and len(set(first)) == 10
    assert sample_rows(rows, 1000, seed=0) == rows


def test_select_models_keeps_requested_steps():
    from sft.evaluate import select_models

    models = [(0, "base"), (1, "a"), (10, "b"), (20, "c")]
    assert select_models(models, None) == models
    assert select_models(models, [0, 10, 300]) == [(0, "base"), (10, "b")]


def test_load_done_rows_drops_a_cut_off_last_line(tmp_path):
    from sft.evaluate import load_done_rows

    path = tmp_path / "step_5.id.jsonl"
    assert load_done_rows(path) == []
    path.write_text('{"score": 1.0}\n{"score": 0.0}\n{"sco')
    assert load_done_rows(path) == [{"score": 1.0}, {"score": 0.0}]
    assert path.read_text() == '{"score": 1.0}\n{"score": 0.0}\n'  # file repaired for appending


def test_eval_dir_name_keeps_greedy_and_sampled_results_apart():
    from sft.evaluate import eval_dir_name

    assert eval_dir_name(0.0, 1.0) == "eval"
    assert eval_dir_name(0.6, 0.95) == "eval-t0.6-p0.95"
    assert eval_dir_name(1.0, 1.0) == "eval-t1-p1"
