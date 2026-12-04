"""The RL launchers: on-policy RL with the OlmoRL recipe (Olmo 3 RL-Zero, arXiv 2512.13961) next
to on-policy SFT, and off-policy RL on R1's answers next to off-policy SFT."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RLON_SCRIPT = ROOT / "train/sft/rlon_osc.sh"
RLOFF_SCRIPT = ROOT / "train/sft/rloff_osc.sh"
SON_SCRIPT = ROOT / "train/sft/son_osc.sh"
SOFF_SCRIPT = ROOT / "train/sft/soff_osc.sh"

# Stand-in for common_osc.sh (which needs OSC storage and GPUs): the shared variables, set to the
# values of the Qwen3-1.7B full runs.
COMMON_STUB = """
REPO=/repo
MODEL=/models/Qwen3-1.7B-Base
DATA=/data/full16k
BATCH=128 STEPS=300 SAVE_FREQ=10 KEEP_CKPT=2
MAX_PROMPT=1024 MAX_TOTAL=16384 TOKENS_PER_GPU=32768
OFFLOAD=true NGPU=1 TAG=qwen3-1.7b-base-full16k
OPTIM_COMMON=(lr=1e-6 weight_decay=0 lr_scheduler_type=constant lr_warmup_steps_ratio=0 clip_grad=1.0)
SAVE_CONTENTS='["model","optimizer","extra"]'
setup_run() { RUN=$1; CKPT=/ckpt/$1; }
"""
# Stands in for python3 and torchrun: prints its arguments, one per line, and the plugin's settings.
FAKE_LAUNCHER = (
    '#!/bin/sh\nfor a in "$@"; do printf "ARG %s\\n" "$a"; done\n'
    'printf "FP32_STEPS %s\\n" "${POSTDYN_EXPORT_FP32_STEPS-unset}"\n'
    'printf "LOSS %s\\n" "${POSTDYN_LOSS-unset}"\n'
)

# Table 49 (7B RL-Zero) and Section 4.4.1 of the Olmo 3 report.
OLMO_RL = {
    "algorithm.adv_estimator": "grpo",
    "algorithm.norm_adv_by_std_in_grpo": "False",  # A = r - mean(r), no std (Dr GRPO)
    "algorithm.use_kl_in_reward": "False",
    "actor_rollout_ref.actor.use_kl_loss": "False",
    "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
    "actor_rollout_ref.actor.clip_ratio_low": "0.2",
    "actor_rollout_ref.actor.clip_ratio_high": "0.272",
    # Truncated importance sampling against vLLM's token probabilities, cap rho = 2.
    "algorithm.rollout_correction.rollout_is": "token",
    "algorithm.rollout_correction.rollout_is_threshold": "2.0",
    # Zero-variance groups are dropped and replaced by new prompts (active sampling).
    "algorithm.filter_groups.enable": "True",
    "algorithm.filter_groups.metric": "reward",
    "actor_rollout_ref.rollout.n": "8",
    "actor_rollout_ref.rollout.temperature": "1.0",
    "actor_rollout_ref.actor.ppo_epochs": "1",
    "actor_rollout_ref.actor.entropy_coeff": "0",
    "actor_rollout_ref.actor.optim.lr": "1e-6",
    "actor_rollout_ref.actor.optim.lr_scheduler_type": "constant",
    "trainer.v1.trainer_mode": "sync",
}
# Overrides that each RL run replaces in its SFT counterpart, or that name the run's own directories.
SON_ONLY = {
    "algorithm.adv_estimator",
    "actor_rollout_ref.actor.policy_loss.loss_mode",
    "trainer.experiment_name",
    "trainer.default_local_dir",
    "trainer.rollout_data_dir",
}
SOFF_ONLY = {"data.train_files", "data.train_batch_size", "trainer.experiment_name", "trainer.default_local_dir"}


def launch(script: Path, tmp_path: Path) -> tuple[str, dict[str, str], dict[str, str]]:
    """(module, hydra overrides, plugin settings) of the command the launcher runs."""
    home = tmp_path / "home"
    common = home / "Documents/PostDyn/train/sft/common_osc.sh"
    common.parent.mkdir(parents=True)
    common.write_text(COMMON_STUB)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("python3", "torchrun"):
        (bin_dir / name).write_text(FAKE_LAUNCHER)
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "HOME": str(home), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    for name in ("POSTDYN_EXPORT_FP32_STEPS", "POSTDYN_LOSS"):
        env.pop(name, None)
    lines = subprocess.run(["bash", script], env=env, capture_output=True, text=True, check=True).stdout.splitlines()
    args = [line[4:] for line in lines if line.startswith("ARG ")]
    module = args.index("-m") + 1
    settings = dict(line.split(" ", 1) for line in lines if line.startswith(("FP32_STEPS ", "LOSS ")))
    return args[module], dict(arg.split("=", 1) for arg in args[module + 1 :]), settings


@pytest.mark.parametrize("script", [RLON_SCRIPT, RLOFF_SCRIPT])
def test_rl_scripts_pass_bash_n(script):
    result = subprocess.run(["bash", "-n", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_rlon_script_sets_olmo_rl_recipe(tmp_path):
    module, rl, _ = launch(RLON_SCRIPT, tmp_path)
    assert module == "verl.trainer.main_ppo"
    assert {k: rl.get(k) for k in OLMO_RL} == OLMO_RL
    # One optimizer step per batch (Table 49: 1 minibatch), with verl's PPO-clip loss.
    assert rl["actor_rollout_ref.actor.ppo_mini_batch_size"] == rl["data.train_batch_size"]
    assert "actor_rollout_ref.actor.policy_loss.loss_mode" not in rl
    assert rl["trainer.experiment_name"] == "rlon-qwen3-1.7b-base-full16k"


def test_rlon_script_keeps_the_on_policy_sft_setup(tmp_path):
    # Same data, prompts, reward, lengths, rollout engine and trainer settings as son_osc.sh.
    _, son, _ = launch(SON_SCRIPT, tmp_path / "son")
    _, rl, _ = launch(RLON_SCRIPT, tmp_path / "rl")
    shared = {k: v for k, v in son.items() if k not in SON_ONLY}
    assert {k: rl.get(k) for k in shared} == shared


def test_rloff_script_trains_rloff_pairs_with_the_advantage_loss(tmp_path):
    module, rl, settings = launch(RLOFF_SCRIPT, tmp_path)
    assert module == "sft.sft_main"
    assert rl["data.train_files"] == "/data/full16k/rloff.parquet"
    assert rl["data.train_batch_size"] == "256"  # 128 problems, two answers each
    assert rl["data.custom_cls.path"] == "pkg://sft.plugin"
    assert rl["data.custom_cls.name"] == "AdvantageSFTDataset"
    assert rl["trainer.experiment_name"] == "rloff-qwen3-1.7b-base-full16k"
    assert settings["LOSS"] == "advantage"


def test_rloff_script_keeps_the_off_policy_sft_setup(tmp_path):
    # Same model, lengths, optimizer and trainer settings as soff_osc.sh.
    _, soff, settings = launch(SOFF_SCRIPT, tmp_path / "soff")
    _, rl, _ = launch(RLOFF_SCRIPT, tmp_path / "rl")
    shared = {k: v for k, v in soff.items() if k not in SOFF_ONLY}
    assert {k: rl.get(k) for k in shared} == shared
    assert settings["LOSS"] == "unset"  # off-policy SFT keeps verl's SFT loss


@pytest.mark.parametrize("script", [RLON_SCRIPT, RLOFF_SCRIPT])
def test_rl_scripts_export_bf16_with_fp32_at_four_steps(script, tmp_path):
    # Decided 2026-10-28: bf16 at every export step, fp32 master weights also at 50/100/200/300.
    assert launch(script, tmp_path)[2]["FP32_STEPS"] == "50,100,200,300"


@pytest.mark.parametrize("script", [SON_SCRIPT, SOFF_SCRIPT])
def test_sft_scripts_keep_fp32_exports(script, tmp_path):
    assert launch(script, tmp_path)[2]["FP32_STEPS"] == "unset"


def _compose(config_name: str, overrides: dict[str, str]):
    import verl.trainer
    from hydra import compose, initialize_config_dir

    config_dir = Path(verl.trainer.__file__).parent / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        # Raises on any key verl's config does not have.
        return compose(config_name, overrides=[f"{k}={v}" for k, v in overrides.items()])


def test_rlon_overrides_compose_in_verl(tmp_path):
    pytest.importorskip("verl")  # runs in verl's environment on OSC
    cfg = _compose("ppo_trainer", launch(RLON_SCRIPT, tmp_path)[1])
    assert cfg.trainer.use_v1
    assert cfg.algorithm.filter_groups.enable and cfg.algorithm.filter_groups.metric == "reward"
    assert cfg.algorithm.rollout_correction.rollout_is == "token"
    assert cfg.algorithm.rollout_correction.rollout_is_threshold == 2.0
    assert not cfg.algorithm.rollout_correction.bypass_mode  # decoupled: pi_old next to pi_vllm
    assert cfg.actor_rollout_ref.actor.clip_ratio_high == 0.272
    assert cfg.actor_rollout_ref.actor.policy_loss.loss_mode == "vanilla"


def test_rloff_overrides_compose_in_verl(tmp_path):
    pytest.importorskip("verl")
    cfg = _compose("sft_trainer_engine", launch(RLOFF_SCRIPT, tmp_path)[1])
    assert cfg.data.custom_cls.path == "pkg://sft.plugin"
    assert cfg.data.custom_cls.name == "AdvantageSFTDataset"
    assert cfg.data.pad_mode == "no_padding"  # the only mode the advantage loss handles
