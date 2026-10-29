"""verl hooks for the PostDyn SFT runs.

Imported in every verl process through ``VERL_USE_EXTERNAL_MODULES=sft.plugin``:

- ``raft`` advantage estimator and ``sft`` policy loss: on-policy SFT inside verl's PPO loop.
  Requires one optimizer step per rollout batch (ppo_mini_batch_size = train_batch_size),
  so that verl's token-mean runs over the whole batch.
- Off-policy RL in verl's SFT trainer: ``AdvantageSFTDataset`` (data.custom_cls) carries each
  row's advantage, and with POSTDYN_LOSS=advantage the SFT loss weights each answer token by it
  (sft.rloff).
- hf_model checkpoints keep the fp32 master weights instead of the bf16 compute dtype.
- Weight exports for the analysis: after the optimizer steps chosen by sft.schedule, the
  weights are saved in HF format to $POSTDYN_EXPORT_DIR/step_<n>, apart from the trainer's
  resume checkpoints (model shards + optimizer, saved every trainer.save_freq). They are fp32,
  unless $POSTDYN_EXPORT_FP32_STEPS names steps: then bf16 at every export step, plus fp32 in
  step_<n>/fp32 at the named steps (see sft.schedule.export_copies).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from verl.trainer.ppo import core_algos
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint import fsdp_checkpoint_manager
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
from verl.workers.utils import losses

from sft.raft import raft_advantages
from sft.rloff import advantage_nll
from sft.schedule import EXPORT_DONE, export_copies, parse_steps

_rng = np.random.default_rng(int(os.environ.get("POSTDYN_RAFT_SEED", "0")))
EXPORT_DIR = os.environ.get("POSTDYN_EXPORT_DIR")
EXPORT_DENSE_UNTIL = int(os.environ.get("POSTDYN_EXPORT_DENSE_UNTIL", "0"))
EXPORT_EVERY = int(os.environ.get("POSTDYN_EXPORT_EVERY", "0"))
EXPORT_FP32_STEPS = parse_steps(os.environ.get("POSTDYN_EXPORT_FP32_STEPS"))
# The checkpoint manager narrows fp32 weights with tensor.to(dtype), which rounds to nearest:
# the bf16 export is bit-identical to the copy the forward pass and vLLM compute with.
EXPORT_DTYPES = {"bf16": torch.bfloat16, "fp32": None}


@core_algos.register_adv_est("raft")
def compute_raft_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    config: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages, _ = raft_advantages(token_level_rewards.sum(dim=-1), index, response_mask, _rng)
    return advantages, advantages


@core_algos.register_policy_loss("sft")
def compute_sft_policy_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Any = None,
    rollout_is_weights: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """-advantage * log p with no importance ratio or clipping: the SFT gradient."""
    pg_losses = -advantages * log_prob
    pg_loss = core_algos.agg_loss(
        loss_mat=pg_losses,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        **config.global_batch_info,
    )
    return pg_loss, {}


class AdvantageSFTDataset(MultiTurnSFTDataset):
    """SFT rows with an ``advantage`` column (rloff.parquet). Each item also holds its row's
    advantage once per token, so that it is batched and split into micro-batches like the loss mask."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.advantages = self.dataframe["advantage"].astype(float).tolist()

    def __getitem__(self, item: int) -> dict[str, Any]:
        res = super().__getitem__(item)
        res["advantage"] = torch.full(res["loss_mask"].shape, self.advantages[item], dtype=torch.float32)
        return res


def advantage_sft_loss(config: Any, model_output: Any, data: Any, dp_group: Any = None) -> tuple[torch.Tensor, dict]:
    """The off-policy RL loss, in the place and with the signature of verl's sft_loss."""
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    assert pad_mode == DatasetPadMode.NO_PADDING, f"off-policy RL needs pad_mode no_padding, not {pad_mode}"
    loss = advantage_nll(
        model_output["log_probs"], data["loss_mask"], data["advantage"], data["batch_num_tokens"], data["dp_size"]
    )
    return loss, {}


# The SFT trainer takes verl.workers.utils.losses.sft_loss when it builds its engine.
if os.environ.get("POSTDYN_LOSS") == "advantage":
    losses.sft_loss = advantage_sft_loss


_manager_init = fsdp_checkpoint_manager.FSDPCheckpointManager.__init__


def _init_fp32_export(self: Any, *args: Any, **kwargs: Any) -> None:
    kwargs["hf_export_dtype"] = None
    _manager_init(self, *args, **kwargs)


if getattr(_manager_init, "__name__", "") != "_init_fp32_export":
    fsdp_checkpoint_manager.FSDPCheckpointManager.__init__ = _init_fp32_export


def export_hf_model(engine: Any, path: Path, step: int, copies: dict[str, str]) -> None:
    """Save only the HF-format weights through the engine's checkpoint manager, one folder per copy."""
    manager = engine.checkpoint_manager
    contents, saved_paths = manager.checkpoint_save_contents, list(manager.previous_saved_paths)
    manager.checkpoint_save_contents = ["hf_model"]
    try:
        for folder, dtype in copies.items():
            manager.hf_export_dtype = EXPORT_DTYPES[dtype]
            engine.save_checkpoint(local_path=str(path / folder), global_step=step)
    finally:
        # Keep exports out of the list that trainer.max_ckpt_to_keep prunes.
        manager.checkpoint_save_contents, manager.previous_saved_paths = contents, saved_paths
        manager.hf_export_dtype = None
    if torch.distributed.get_rank() == 0:  # save_checkpoint ends with a barrier
        (path / EXPORT_DONE).touch()


_lr_scheduler_step = FSDPEngine.lr_scheduler_step


def _lr_scheduler_step_and_export(self: Any) -> Any:
    lr = _lr_scheduler_step(self)
    # The scheduler's step count is the optimizer step count and is restored on resume.
    step = self.lr_scheduler.last_epoch
    copies = export_copies(step, EXPORT_DENSE_UNTIL, EXPORT_EVERY, EXPORT_FP32_STEPS)
    if EXPORT_DIR and copies:
        export_hf_model(self, Path(EXPORT_DIR) / f"step_{step}", step, copies)
    return lr


if getattr(_lr_scheduler_step, "__name__", "") != "_lr_scheduler_step_and_export":
    FSDPEngine.lr_scheduler_step = _lr_scheduler_step_and_export


# Metrics reach the trackers (W&B) only once a resume checkpoint covers their step, so the
# curves stay correct across preemptions; $POSTDYN_LOG_AFTER_CHECKPOINT is the checkpoint dir.
LOG_AFTER_CHECKPOINT = os.environ.get("POSTDYN_LOG_AFTER_CHECKPOINT")
if LOG_AFTER_CHECKPOINT:
    import weakref

    from verl.utils import tracking

    from sft.deferred_log import CheckpointedLog, latest_checkpoint_step

    _tracking_log = tracking.Tracking.log
    _tracking_finish = tracking.Tracking.finish

    def _log_after_checkpoint(self: Any, data: Any, step: int, backend: Any = None) -> None:
        names = list(self.logger) if backend is None else list(backend)
        if "console" in names:  # the job log stays live
            _tracking_log(self, data, step, ["console"])
        backend = [name for name in names if name != "console"]
        if not backend:
            return
        if not hasattr(self, "_postdyn_log"):
            # A weak reference: holding the Tracking object kept it alive until after W&B shut
            # down at exit, and its __del__ -> finish() then waited on W&B forever.
            tracker = weakref.ref(self)
            self._postdyn_log = CheckpointedLog(
                lambda d, s, b: _tracking_log(tracker(), d, s, b),
                lambda: latest_checkpoint_step(LOG_AFTER_CHECKPOINT),
                Path(LOG_AFTER_CHECKPOINT) / "metrics.jsonl",
            )
        self._postdyn_log.log(data, step, backend)

    def _finish_after_flush(self: Any, exit_code: int = 0) -> None:
        # The SFT trainer logs its last step before the final checkpoint; send it now.
        if hasattr(self, "_postdyn_log") and not getattr(self, "_finished", False):
            self._postdyn_log.flush()
        _tracking_finish(self, exit_code)

    if getattr(_tracking_log, "__name__", "") != "_log_after_checkpoint":
        tracking.Tracking.log = _log_after_checkpoint
        tracking.Tracking.finish = _finish_after_flush
