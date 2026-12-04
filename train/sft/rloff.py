"""Off-policy RL: policy gradient on fixed R1 answers, with advantages computed offline.

Each problem brings the off-policy SFT answer (reward 1) and a wrong R1 answer (reward 0); the
advantages r - mean(r) = +1/2 and -1/2 come with the data (sft.data.build_rloff_rows). The loss is
the on-policy RL loss with the PPO ratio at 1 (one optimizer step per batch) and no importance
weight, since R1's token probabilities are unknown:

    L(theta) = -(1/N) sum_i A_i sum_t log pi_theta(y_it | x_i, y_i<t),   N = answer tokens of the batch

Pure tensor logic; the verl wiring is in ``plugin.py``.
"""

from __future__ import annotations

import torch


def advantage_nll(
    log_prob: torch.Tensor,
    loss_mask: torch.Tensor,
    advantage: torch.Tensor,
    batch_num_tokens: int,
    dp_size: int,
) -> torch.Tensor:
    """verl's SFT loss with each answer token weighted by its sequence's advantage.

    All three are jagged nested tensors over the micro-batch, one value per token. log_prob[k]
    scores token k+1, so the mask and the advantages are shifted left by one, as in verl's
    sft_loss. Like there, the sum is divided by the answer tokens of the global batch and
    multiplied by the data-parallel size, which FSDP's gradient average divides out.
    """
    mask = torch.roll(loss_mask.values(), shifts=-1, dims=0)
    weight = torch.roll(advantage.values(), shifts=-1, dims=0)
    return -(log_prob.values() * mask * weight).sum() / batch_num_tokens * dp_size
