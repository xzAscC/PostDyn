import pandas as pd
import pytest

from sft.data import INSTRUCTION, build_rows, write_parquets


def _record(uuid, problem_tokens=10, r1_tokens=100):
    return {
        "uuid": uuid,
        "problem": f"Problem {uuid}?",
        "answer": "42",
        "source": "olympiads",
        "r1_answer": "<think>\nwork\n</think>\n\nSo \\boxed{42}.",
        "problem_tokens": problem_tokens,
        "r1_tokens": r1_tokens,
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
