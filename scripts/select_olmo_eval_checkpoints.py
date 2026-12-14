"""Pick the checkpoints of each OLMo model whose downstream tasks run_olmo_evals.py evaluates.

COUNT checkpoints of the first pretraining stage per model, log-spaced in training tokens. Only steps that are
multiples of 1000 count, and the last step (the Hub's other early steps, such as 150 or 5471, are irregular), and
not step 0, an untrained model. Of them: EARLY of them from the first checkpoint to EARLY_TOKENS, where the update changes most, the rest
from there to the last checkpoint, which is always among them. Each target takes the checkpoint the Hub has
nearest to it on a log axis, and no checkpoint is taken twice. OLMo 2 1B also draws on its early-training
repository (a checkpoint every 1000 steps up to step 36000).

Writes configs/olmo_evals.json (per model: suite, tokens per step, the final model "main" of its first repository,
which the papers report, and the points with step, tokens, repo and revision) and, per model,
configs/dl_olmo_evals_<model>.txt for download_revisions_osc.sh: "main" first, then the points coarse to fine (every
16th, then every 8th, ...), so that a list cut short still spans the whole run. Each line also asks for the
tokenizer and generation files, which vLLM needs. For the models without a dense weight pass (PASS), also
configs/<model>_evals_chains.json: a chain "stage1" of step 0 (where the Hub has it) and the same points, for
run_checkpoint_pass.py; step 0 then ends that model's download list.

  uv run python scripts/select_olmo_eval_checkpoints.py
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNT = 30
EARLY = 20
EARLY_TOKENS = 300e9
# name -> repositories, tokens per step (the revisions' token counts are these, rounded up), task suite
MODELS = {
    "olmo2-1b": (["allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-early-training"], 2097152, "olmo2"),
    "olmo2-7b": (["allenai/OLMo-2-1124-7B"], 4194304, "olmo2"),
    "olmo2-13b": (["allenai/OLMo-2-1124-13B"], 8388608, "olmo2"),
    "olmo2-32b": (["allenai/OLMo-2-0325-32B"], 8388608, "olmo2"),
    "olmo3-7b": (["allenai/Olmo-3-1025-7B"], 4194304, "olmo3"),
    "olmo3-32b": (["allenai/Olmo-3-1125-32B"], 8388608, "olmo3"),
}
PASS = {"olmo2-7b", "olmo2-13b", "olmo2-32b"}
STAGE1 = re.compile(r"^stage1-step(\d+)(?:-tokens\d+B)?$")


def stage1(branches: list[str]) -> dict[int, str]:
    """step -> revision of the first pretraining stage."""
    return {int(m.group(1)): name for name in branches if (m := STAGE1.match(name))}


def pick(steps: list[int], tokens_per_step: int, count: int = COUNT, early: int = EARLY,
         early_tokens: float = EARLY_TOKENS) -> list[int]:
    """The steps nearest (on a log axis of tokens) to `early` log-spaced targets from the first step to
    early_tokens and count - early from there to the last step; each step once, the last one always."""
    last_step = max(steps)
    steps = sorted(s for s in steps if s > 0 and (s % 1000 == 0 or s == last_step))
    tokens = np.log10(np.array(steps, dtype=float) * tokens_per_step)
    first, last = tokens[0], tokens[-1]
    middle = min(np.log10(early_tokens), last)
    targets = list(np.linspace(first, middle, early)) + list(np.linspace(middle, last, count - early + 1)[1:])
    chosen: list[int] = []
    for target in targets:
        order = np.argsort(np.abs(tokens - target))
        index = next((i for i in order if steps[i] not in chosen), None)
        if index is not None:
            chosen.append(steps[index])
    if steps[-1] not in chosen:      # the targets end at the last step, so this only guards against ties
        chosen[-1] = steps[-1]
    return sorted(chosen)


def coarse_first(count: int) -> list[int]:
    """0 .. count-1 in the order: the ends, then every 16th, 8th, 4th, 2nd point, then the rest."""
    order = [0, count - 1]
    for stride in (16, 8, 4, 2, 1):
        order += [i for i in range(0, count, stride) if i not in order]
    return order


def main(argv: list[str] | None = None) -> None:
    from huggingface_hub import list_repo_refs

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--configs", type=Path, default=ROOT / "configs")
    args = parser.parse_args(argv)
    found = {}
    for name, (repos, per_step, suite) in MODELS.items():
        where: dict[int, tuple[str, str]] = {}
        for repo in reversed(repos):      # the main repository wins a step both have
            where.update({step: (repo, revision) for step, revision in
                          stage1([b.name for b in list_repo_refs(repo).branches]).items()})
            time.sleep(3)      # one request at a time, politely
        steps = pick(list(where), per_step, args.count)
        found[name] = {"suite": suite, "tokens_per_step": per_step, "final": {"repo": repos[0], "revision": "main"},
                       "points": [{"step": s, "tokens": s * per_step, "repo": where[s][0], "revision": where[s][1]}
                                  for s in steps]}
        lines = [(repos[0], "main")] + [where[steps[i]] for i in coarse_first(len(steps))]
        if name in PASS:
            chain = ([0] if 0 in where else []) + steps
            points = [{"step": s, "repo": where[s][0], "revision": where[s][1]} for s in chain]
            (args.configs / f"{name.replace('-', '_')}_evals_chains.json").write_text(json.dumps({"chains": [
                {"name": "stage1", "short": "Pre 1", "tokens_per_step": per_step, "title": "Pretraining, Stage 1",
                 "points": points}]}, indent=1) + "\n")
            lines += [where[0]] if 0 in where else []
        (args.configs / f"dl_olmo_evals_{name}.txt").write_text(
            "".join(f"{repo} {revision} *.json *.txt\n" for repo, revision in lines))
        print(f"{name}: {len(steps)} checkpoints, steps {steps[0]}..{steps[-1]}")
    (args.configs / "olmo_evals.json").write_text(json.dumps({"models": found}, indent=1) + "\n")


if __name__ == "__main__":
    main()
