"""Figures of the downstream evaluations of run_downstream_evals.py, one per Pythia size: the loss on the
pretraining data (run_checkpoint_pass.py, loss.jsonl) and one metric of each task at every checkpoint from
step1000 on, a panel each. The dashed line marks the step of the lowest loss.

  pythia-<size>-downstream       every checkpoint from step1000
  pythia-<size>-downstream-late  from step LATE on, where the loss of 70m and 160m rises and that of all sizes jitters

  python scripts/plot_downstream_evals.py --results results/downstream --loss logs/pass \\
      --sizes 14m 31m 70m 160m 410m --figs figs/downstream
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from postdyn.persistence import read_jsonl  # noqa: E402
from scripts.plot_pass_metrics import _log_y  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, _style  # noqa: E402

DOWN, UP = " $\\downarrow$", " $\\uparrow$"      # lower or higher is better
COLUMNS = 4
# (task, metric, title), row by row on a 3 x COLUMNS grid: the first column holds the loss on the pretraining data
# (task "loss") and the two perplexities, the other columns the nine accuracies
PANELS = [
    ("loss", "loss", "Pile Loss" + DOWN),
    ("lambada_openai", "acc", "LAMBADA Acc" + UP),
    ("piqa", "acc", "PIQA Acc" + UP),
    ("winogrande", "acc", "WinoGrande Acc" + UP),
    ("lambada_openai", "perplexity", "LAMBADA PPL" + DOWN),
    ("wsc", "acc", "WSC Acc" + UP),
    ("arc_easy", "acc", "ARC-Easy Acc" + UP),
    ("arc_challenge", "acc", "ARC-Challenge Acc" + UP),
    ("wikitext", "word_perplexity", "WikiText Word PPL" + DOWN),
    ("sciq", "acc", "SciQ Acc" + UP),
    ("logiqa", "acc", "LogiQA Acc" + UP),
    ("blimp", "acc", "BLiMP Acc" + UP),
]
FIRST = 1000      # from this step on Pythia has a checkpoint every 1000 steps
LATE = 40000      # the late view: every model's lowest loss (70m: step 51k) falls inside it
LOSS_COLOR, TASK_COLOR = "#B77544", "#4C78A8"


def series(results: Path, loss: Path, size: str, first: int = FIRST) -> dict[tuple[str, str], tuple[list[int], list[float]]]:
    """(task, metric) -> (steps, values) from step `first` on, in step order."""
    records = {r["step"]: r for f in sorted((results / f"pythia-{size}").glob("records-*.jsonl")) for r in read_jsonl(f)}
    losses = {r["step"]: r["pre"]["loss"] for r in read_jsonl(loss / f"pythia-{size}-pass" / "loss.jsonl")}
    found = {}
    for task, metric, _ in PANELS:
        values = losses if task == "loss" else {s: r["tasks"][task][metric] for s, r in records.items()}
        steps = sorted(s for s in values if s >= first)
        found[task, metric] = (steps, [values[s] for s in steps])
    return found


def lowest_loss_step(found: dict[tuple[str, str], tuple[list[int], list[float]]]) -> int:
    steps, values = found["loss", "loss"]
    return steps[min(range(len(steps)), key=values.__getitem__)]


def figure(found: dict[tuple[str, str], tuple[list[int], list[float]]], size: str, start: int) -> plt.Figure:
    fig, axes = plt.subplots(len(PANELS) // COLUMNS, COLUMNS, figsize=(FULL * 1.45, FULL * 0.82), sharex=True, layout="constrained")
    lowest = lowest_loss_step(found)
    for ax, (task, metric, title) in zip(axes.flat, PANELS):
        steps, values = found[task, metric]
        keep = [i for i, s in enumerate(steps) if s >= start]
        ax.plot([steps[i] for i in keep], [values[i] for i in keep], color=LOSS_COLOR if task == "loss" else TASK_COLOR,
                lw=0.7, marker="o", ms=1.0)
        ax.axvline(lowest, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        ax.set_title(title)
        if metric.endswith("perplexity") and start == FIRST:
            _log_y(ax)      # the first checkpoints' perplexity is hundreds of times the later one
            low, high = ax.get_ylim()
            if high / low > 100:      # over two decades the labels at 2 and 3 run into each other: decades alone
                ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y")
    for ax in axes[-1]:
        ax.set_xlabel("Step")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.suptitle(f"Pythia-{size}   (dashed: lowest loss, step {lowest // 1000}k)", x=0.01, ha="left", fontweight="bold")
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "downstream")
    parser.add_argument("--loss", type=Path, default=ROOT / "logs" / "pass")
    parser.add_argument("--sizes", nargs="+", default=["14m", "31m", "70m", "160m", "410m"])
    parser.add_argument("--figs", type=Path, default=ROOT / "figs" / "downstream")
    args = parser.parse_args(argv)
    _style()
    args.figs.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        if not any((args.results / f"pythia-{size}").glob("records-*.jsonl")):
            parser.error(f"no records of pythia-{size} in {args.results}")
        if not (args.loss / f"pythia-{size}-pass" / "loss.jsonl").is_file():
            parser.error(f"no loss of pythia-{size} in {args.loss}")
        found = series(args.results, args.loss, size)
        uneven = [f"{task}/{metric}" for task, metric, _ in PANELS if found[task, metric][0] != found["loss", "loss"][0]]
        if uneven:      # a panel would draw straight lines over the steps it lacks
            parser.error(f"pythia-{size}: {', '.join(uneven)} not at the steps of the loss")
        print(f"pythia-{size}: " + ", ".join(f"{task}/{metric} {len(found[task, metric][0])}"
                                             for task, metric, _ in PANELS[:2]) + f", lowest loss at {lowest_loss_step(found)}")
        for start, suffix in ((FIRST, ""), (LATE, "-late")):
            fig = figure(found, size, start)
            fig.savefig(args.figs / f"pythia-{size}-downstream{suffix}.svg", transparent=True)
            plt.close(fig)


if __name__ == "__main__":
    main()
