import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from sft.rloff import advantage_nll

ROOT = Path(__file__).resolve().parents[1]
# A local copy of the Qwen3 tokenizer on OSC, for the dataset test.
TOKENIZER = Path(os.environ.get("POSTDYN_TOKENIZER", "/fs/ess/PAS2324/zhu.3944/models/Qwen3-1.7B-Base"))


def _nested(rows, dtype=torch.float32):
    return torch.nested.as_nested_tensor([torch.tensor(r, dtype=dtype) for r in rows], layout=torch.jagged)


def test_advantage_nll_weights_each_answer_token_by_its_advantage():
    # verl's layout: log_prob[k] scores token k+1, so the loss mask is shifted left by one.
    log_prob = _nested([[-1.0, -2.0, -3.0, -4.0], [-5.0, -6.0, -7.0]])
    loss_mask = _nested([[0, 1, 1, 1], [0, 0, 1]], dtype=torch.int64)
    advantage = _nested([[0.5] * 4, [-0.5] * 3])
    loss = advantage_nll(log_prob, loss_mask, advantage, batch_num_tokens=4, dp_size=1)
    # Answer tokens: 1-3 of the first sequence (scored at 0-2), token 2 of the second (scored at 5).
    expected = -(0.5 * (-1 - 2 - 3) + -0.5 * -6) / 4
    assert torch.isclose(loss, torch.tensor(expected))


def test_advantage_nll_with_unit_advantages_is_verls_sft_loss():
    log_prob = _nested([[-0.1, -0.2, -0.3], [-0.4, -0.5]])
    loss_mask = _nested([[0, 1, 1], [1, 1]], dtype=torch.int64)
    ones = _nested([[1.0] * 3, [1.0] * 2])
    flat_mask = torch.roll(loss_mask.values(), shifts=-1, dims=0)
    sft = -(log_prob.values() * flat_mask).sum() / 4 * 2  # verl's sft_loss with dp_size 2
    assert torch.isclose(advantage_nll(log_prob, loss_mask, ones, batch_num_tokens=4, dp_size=2), sft)


def test_advantage_nll_gradient_raises_right_and_lowers_wrong_answers():
    logits = torch.zeros(4, requires_grad=True)
    log_prob = torch.nested.as_nested_tensor([logits[:2], logits[2:]], layout=torch.jagged)
    loss_mask = _nested([[0, 1], [0, 1]], dtype=torch.int64)  # token 1 of each, scored at position 0
    advantage = _nested([[0.5, 0.5], [-0.5, -0.5]])
    advantage_nll(log_prob, loss_mask, advantage, batch_num_tokens=2, dp_size=1).backward()
    # Gradient descent raises log p of the right answer's token and lowers the wrong one's.
    assert logits.grad[0] < 0 < logits.grad[2]


def test_advantage_dataset_gives_each_token_its_row_advantage(tmp_path):
    pytest.importorskip("verl")  # runs in verl's environment on OSC
    if not TOKENIZER.exists():
        pytest.skip(f"no tokenizer at {TOKENIZER}")
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from verl.utils.dataset.dataset_utils import SFTTensorCollator

    from sft.data import build_rloff_rows
    from sft.plugin import AdvantageSFTDataset

    record = {
        "uuid": "u", "problem": "What is 6 * 7?", "answer": "42", "problem_tokens": 10,
        "r1_answer": "<think>\n6 * 7 = 42\n</think>\n\n\\boxed{42}", "r1_tokens": 20,
        "r1_wrong_answer": "<think>\n6 * 7 = 41\n</think>\n\n\\boxed{41}", "r1_wrong_tokens": 20,
    }
    rows, _ = build_rloff_rows([record], max_prompt_tokens=512, max_total_tokens=1024, n=1)
    pd.DataFrame(rows).to_parquet(tmp_path / "rloff.parquet")
    config = OmegaConf.create({"pad_mode": "no_padding", "max_length": 1024, "truncation": "error",
                               "messages_key": "messages"})
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    dataset = AdvantageSFTDataset(parquet_files=str(tmp_path / "rloff.parquet"), tokenizer=tokenizer, config=config)
    right, wrong = dataset[0], dataset[1]
    assert right["advantage"].shape == right["loss_mask"].shape
    assert set(right["advantage"].tolist()) == {0.5} and set(wrong["advantage"].tolist()) == {-0.5}
    batch = SFTTensorCollator("no_padding")([right, wrong])
    assert batch["advantage"].is_nested
    assert batch["advantage"].offsets().tolist() == batch["loss_mask"].offsets().tolist()


def test_plugin_loss_reads_the_advantages_from_the_batch():
    pytest.importorskip("verl")
    from verl.utils import tensordict_utils as tu

    from sft.plugin import advantage_sft_loss

    def nested(rows, dtype=torch.float32):
        return torch.nested.as_nested_tensor([torch.tensor(r, dtype=dtype) for r in rows], layout=torch.jagged)

    log_prob = nested([[-1.0, -2.0, -3.0], [-4.0, -5.0]])
    loss_mask = nested([[0, 1, 1], [0, 1]], dtype=torch.int64)
    advantage = nested([[0.5] * 3, [-0.5] * 2])
    data = tu.get_tensordict({"loss_mask": loss_mask, "advantage": advantage}, {"batch_num_tokens": 3, "dp_size": 1})
    loss, _ = advantage_sft_loss(None, {"log_probs": log_prob}, data)
    assert torch.isclose(loss, torch.tensor(-(0.5 * (-1 - 2) + -0.5 * -4) / 3))


def test_plugin_replaces_verls_sft_loss_only_when_asked():
    pytest.importorskip("verl")
    check = (
        "import sft.plugin as p; from verl.workers.utils import losses; "
        "print(losses.sft_loss is p.advantage_sft_loss)"
    )
    for value, expected in (("advantage", "True"), ("", "False")):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "train"), "POSTDYN_LOSS": value}
        out = subprocess.run([sys.executable, "-c", check], env=env, capture_output=True, text=True, check=True)
        assert out.stdout.strip().splitlines()[-1] == expected
