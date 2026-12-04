"""On-policy SFT (RAFT): keep one correct sampled response per prompt and train it with the SFT loss.

Pure tensor logic; the verl wiring is in ``plugin.py``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence

import numpy as np
import torch


def choose_one_correct(
    scores: torch.Tensor, index: Sequence[Hashable], rng: np.random.Generator
) -> torch.Tensor:
    """Mask with one random correct (score > 0) response per prompt; prompts with none are skipped."""
    correct: dict[Hashable, list[int]] = defaultdict(list)
    for i, uid in enumerate(index):
        if scores[i] > 0:
            correct[uid].append(i)
    chosen = torch.zeros(len(index), dtype=torch.bool)
    for members in correct.values():
        chosen[members[rng.integers(len(members))]] = True
    return chosen


def raft_advantages(
    scores: torch.Tensor,
    index: Sequence[Hashable],
    response_mask: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token weights for the chosen responses, and the chosen mask.

    verl's token-mean divides by the response tokens of the whole batch. Scaling the chosen
    tokens by (all tokens / chosen tokens) turns that into the SFT loss: the mean of
    -log p over the chosen responses' tokens.
    """
    chosen = choose_one_correct(scores, index, rng).to(response_mask.device)
    mask = response_mask.to(torch.float32)
    n_chosen = mask[chosen].sum()
    scale = mask.sum() / n_chosen if n_chosen > 0 else torch.zeros((), device=mask.device)
    return chosen[:, None].to(mask.dtype) * mask * scale, chosen
