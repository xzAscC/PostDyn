import pandas as pd
import pytest

from sft.data import INSTRUCTION, build_rloff_rows, build_rows, write_parquets


WRONG = "<think>\nslip\n</think>\n\nSo \\boxed{41}."


def _record(uuid, problem_tokens=10, r1_tokens=100, wrong=WRONG, wrong_tokens=90):
    return {
        "uuid": uuid,
        "problem": f"Problem {uuid}?",
        "answer": "42",
        "source": "olympiads",
        "r1_answer": "<think>\nwork\n</think>\n\nSo \\boxed{42}.",
        "problem_tokens": problem_tokens,
        "r1_tokens": r1_tokens,
        "r1_wrong_answer": wrong,
        "r1_wrong_tokens": wrong_tokens,
    }


def test_build_rows_share_prompts_and_order():
    records = [_record("u1"), _record("u2"), _record("u3")]
    rl, sft, counts = build_rows(records, max_prompt_tokens=512, max_total_tokens=1024, n=2)
    assert [r["extra_info"]["uuid"] for r in rl] == ["u1", "u2"]
    assert [r["uuid"] for r in sft] == ["u1", "u2"]
    for rl_row, sft_row in zip(rl, sft):
        user = rl_row["prompt"][0]
        assert user == sft_row["messages"][0]
        assert user["role"] == "user" and user["content"].endswith(INSTRUCTION)
        assert sft_row["messages"][1]["role"] == "assistant"
        assert rl_row["reward_model"] == {"style": "rule", "ground_truth": "42"}
    assert counts == {"kept": 2, "dropped_long_prompt": 0, "dropped_long_total": 0}


def test_build_rows_drop_long_problems_from_both_runs():
    records = [_record("long_prompt", problem_tokens=600), _record("long_r1", r1_tokens=2000), _record("short")]
    rl, sft, counts = build_rows(records, max_prompt_tokens=512, max_total_tokens=1024, n=1)
    assert [r["uuid"] for r in sft] == ["short"]
    assert len(rl) == 1
    assert counts == {"kept": 1, "dropped_long_prompt": 1, "dropped_long_total": 1}


def test_build_rows_errors_when_too_few_problems():
    with pytest.raises(ValueError):
        build_rows([_record("u1")], max_prompt_tokens=512, max_total_tokens=1024, n=2)


def test_write_parquets_roundtrip(tmp_path):
    rl, sft, _ = build_rows([_record("u1")], max_prompt_tokens=512, max_total_tokens=1024, n=1)
    write_parquets(rl, sft, tmp_path)
    assert pd.read_parquet(tmp_path / "son.parquet").iloc[0]["extra_info"]["uuid"] == "u1"
    assert pd.read_parquet(tmp_path / "soff.parquet").iloc[0]["messages"][1]["role"] == "assistant"


def test_build_rloff_rows_pair_the_sft_answer_with_a_wrong_one():
    records = [_record("u1"), _record("no_wrong", wrong="", wrong_tokens=0), _record("u2"), _record("u3")]
    rows, counts = build_rloff_rows(records, max_prompt_tokens=512, max_total_tokens=1024, n=2)
    assert [(r["uuid"], r["advantage"], r["reward"]) for r in rows] == [
        ("u1", 0.5, 1.0), ("u1", -0.5, 0.0), ("u2", 0.5, 1.0), ("u2", -0.5, 0.0),
    ]
    # The right answer is the off-policy SFT example of the problem; the wrong one shares its prompt.
    _, sft, _ = build_rows(records, max_prompt_tokens=512, max_total_tokens=1024, n=1)
    assert rows[0]["messages"] == sft[0]["messages"]
    assert rows[1]["messages"] == [sft[0]["messages"][0], {"role": "assistant", "content": WRONG}]
    assert counts == {"kept": 2, "dropped_no_wrong": 1, "dropped_long_prompt": 0, "dropped_long_total": 0}


def test_build_rloff_rows_drop_a_problem_when_either_answer_is_too_long():
    records = [_record("long_wrong", wrong_tokens=2000), _record("long_right", r1_tokens=2000), _record("ok")]
    rows, counts = build_rloff_rows(records, max_prompt_tokens=512, max_total_tokens=1024, n=1)
    assert [r["uuid"] for r in rows] == ["ok", "ok"]
    assert counts["dropped_long_total"] == 2


def test_build_rloff_rows_errors_when_too_few_problems():
    # Records prepared before r1_wrong_answer existed have no wrong answers.
    old = {k: v for k, v in _record("u1").items() if not k.startswith("r1_wrong")}
    with pytest.raises(ValueError, match="r1_wrong_answer"):
        build_rloff_rows([old], max_prompt_tokens=512, max_total_tokens=1024, n=1)
