import numpy as np
import torch

from sft.raft import choose_one_correct, raft_advantages


def test_choose_one_correct_picks_one_correct_per_prompt():
    scores = torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    index = ["a", "a", "a", "a", "b", "b", "c", "c"]
    chosen = choose_one_correct(scores, index, np.random.default_rng(0))
    assert chosen.dtype == torch.bool
    assert chosen[:4].sum() == 1 and chosen[[1, 2]].any()
    assert not chosen[4:6].any()  # prompt "b" has no correct response and is skipped
    assert chosen[6] and not chosen[7]


def test_choose_one_correct_covers_every_correct_response():
    scores = torch.tensor([1.0, 1.0, 1.0])
    seen = {int(choose_one_correct(scores, ["a"] * 3, np.random.default_rng(s)).nonzero()) for s in range(50)}
    assert seen == {0, 1, 2}


def test_raft_advantages_give_sft_token_mean():
    # Two prompts, two responses each; the second prompt has no correct response.
    scores = torch.tensor([1.0, 0.0, 0.0, 0.0])
    index = ["a", "a", "b", "b"]
    response_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]])
    advantages, chosen = raft_advantages(scores, index, response_mask, np.random.default_rng(0))
    assert chosen.tolist() == [True, False, False, False]
    # verl's token-mean divides by all 10 response tokens; the weights must turn that into
    # the SFT mean over the 3 tokens of the chosen response.
    log_prob = torch.randn(4, 4)
    verl_token_mean = (advantages * log_prob * response_mask).sum() / response_mask.sum()
    sft_mean = (log_prob[0] * response_mask[0]).sum() / response_mask[0].sum()
    assert torch.allclose(verl_token_mean, sft_mean)
    assert (advantages[1:] == 0).all()
    assert (advantages[0, 3] == 0)  # padding stays zero


def test_raft_advantages_all_wrong_batch_is_zero():
    advantages, chosen = raft_advantages(
        torch.zeros(2), ["a", "a"], torch.ones(2, 3), np.random.default_rng(0)
    )
    assert not chosen.any()
    assert (advantages == 0).all()
