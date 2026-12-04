"""Figure that compares the runs of several model sizes (run_svd_dynamics.py, run_svd_features.py), one PDF.

  svd_sizes.pdf  one line per model, over training: (a) the attention's part of the update per weight; (b), (c)
                 the share of the top components of W_down and of OV that have a partner among the top components
                 of the previous checkpoint (kept or reordered); (d), (e) the share of the top features of W_down
                 and of OV with a text class; (f) per layer, at its relative depth, the first step from which the
                 top write subspace of W_down overlaps the final one by at least one half.

  svd_families.pdf  (with --pretrain) the attention's part of the update side by side: (a) the sizes given as
                    runs, (b) other models in a stage of pretraining (a chain of run_update_shares.py).

  uv run python scripts/plot_svd_sizes.py logs/svd/pythia-70m logs/svd/pythia-160m --figs figs/svd/sizes \\
      --pretrain "OLMo 2 1B=logs/svd/olmo2-1b-shares/stage1.jsonl"
A run's features are read from <run>-features when that folder exists; the models are drawn in the order given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import plot_svd_dynamics as dynamics  # noqa: E402
from scripts import plot_svd_features as features  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, _log_steps_y, _step_axis, _style, _x  # noqa: E402

Series = tuple[list[int], list[float]]


def attention_part(records: list[dict[str, Any]]) -> Series:
    """Per segment (at its later step) the attention groups' part of the summed per-weight update."""
    segments = [r for r in records if "shares" in r and sum(r["shares"]["q"].values()) > 0]
    return ([r["step"] for r in segments],
            [sum(v for g, v in r["shares"]["share"].items() if g.endswith(".attn")) for r in segments])


def with_partner(records: list[dict[str, Any]], part: str) -> Series:
    """Per checkpoint the share of the top components of W_t that are kept or reordered."""
    steps, shares = dynamics.class_shares(records, part, "W")
    return steps, list(shares[:, 0] + shares[:, 1])


def with_class(run: str | Path, part: str) -> Series:
    """Per checkpoint the share of the top features of `part` that have a text class."""
    meta, labels = features.load(run)
    return list(labels), list(1 - features.class_shares(meta, labels, part)[:, -1])


def half_steps(records: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    """(relative depth of each layer, its half step for W_down)."""
    layers = dynamics.layers_of(records)
    steps = [r["step"] for r in records]
    overlaps = np.array([dynamics.per_layer(r, "down", "W", "overlap_final", layers) for r in records])
    return ([layer / max(layers - 1, 1) for layer in range(layers)],
            [dynamics.half_step(steps, list(overlaps[:, layer])) for layer in range(layers)])


def fig_sizes(runs: dict[str, Path]) -> Figure:
    """runs: model name -> output directory of run_svd_dynamics.py."""
    colors = plt.get_cmap("plasma")(np.linspace(0, 0.82, len(runs)))      # from small to large; no pale end
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.7), layout="constrained")
    (share, down, ov), (class_down, class_ov, half) = axes
    for (name, run), color in zip(runs.items(), colors):
        records = dynamics.load(run)
        line = {"color": color, "linewidth": 0.8, "label": name}
        panels = [(share, attention_part(records)), (down, with_partner(records, "down")), (ov, with_partner(records, "ov"))]
        if Path(f"{run}-features").is_dir():
            panels += [(class_down, with_class(f"{run}-features", "down")), (class_ov, with_class(f"{run}-features", "ov"))]
        for ax, (steps, values) in panels:
            ax.plot(_x(steps), 100 * np.array(values), **line)
        depth, reached = half_steps(records)
        half.plot(depth, reached, marker="o", markersize=2, **line)
    titles = {share: ("(a) Update", "Attention's Part (%)"), down: ("(b) $W_{down}$ Components", "Kept or Reordered (%)"),
              ov: ("(c) OV Components", "Kept or Reordered (%)"), class_down: ("(d) $W_{down}$ Features", "With a Text Class (%)"),
              class_ov: ("(e) OV Features", "With a Text Class (%)")}
    for ax, (title, label) in titles.items():
        ax.set_title(title)
        ax.set_ylabel(label)
        ax.grid(axis="y")
        if ax.lines:
            _step_axis(ax, [1, int(max(line.get_xdata().max() for line in ax.lines))])
    share.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")      # an even split
    for ax in (down, ov):
        ax.set_ylim(0, 102)
    for ax in (share, down, ov):
        ax.set_xlabel("")
    half.set_title("(f) $W_{down}$ Subspace")
    half.set_ylabel("First Step with Overlap\n≥ 0.5 with Final", linespacing=0.9)
    half.set_xlabel("Relative Depth of the Layer")
    _log_steps_y(half)
    half.grid(axis="y")
    handles, labels = share.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(runs))
    return fig


def fig_families(runs: dict[str, Path], chains: dict[str, Path]) -> Figure:
    """The attention's part of the update per weight over training, one line per model: (a) runs of
    run_svd_dynamics.py (the Pythia sizes), (b) chains of run_update_shares.py (<chain>.jsonl, one stage of
    pretraining each). The two panels share the y axis; each point is a segment, drawn at its later step."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), layout="constrained", sharey=True)
    olmo = {name: [json.loads(line) for line in Path(file).read_text().splitlines()] for name, file in chains.items()}
    panels = [(axes[0], "(a) Pythia", {name: dynamics.load(run) for name, run in runs.items()},
               plt.get_cmap("plasma")(np.linspace(0, 0.82, len(runs))), None),
              (axes[1], "(b) OLMo, First Stage of Pretraining", olmo, ["#007E80", "#B77544", "#7A5CA3"], "o")]
    for ax, title, models, colors, marker in panels:
        for (name, records), color in zip(models.items(), colors):
            steps, part = attention_part(sorted(records, key=lambda r: r["step"]))
            ax.plot(_x(steps), 100 * np.array(part), color=color, linewidth=0.9, marker=marker, markersize=2, label=name)
        drawn = np.concatenate([line.get_xdata() for line in ax.lines])
        _step_axis(ax, [int(drawn.min()), int(drawn.max())], spacing=ax is axes[0])
        ax.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")      # an even split
        ax.grid(axis="y")
        ax.legend(title=title, ncols=len(models), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                  handlelength=1.2, columnspacing=0.9)
    axes[0].set_ylabel("Attention's Part\nof the Update (%)", linespacing=0.9)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="output directories of run_svd_dynamics.py, from small to large")
    parser.add_argument("--figs", default="figs/svd/sizes")
    parser.add_argument("--pretrain", action="append", default=[], metavar="NAME=CHAIN",
                        help="a model's chain of run_update_shares.py (<chain>.jsonl) for svd_families.pdf")
    args = parser.parse_args(argv)
    _style()
    runs = {Path(run).name.removeprefix("pythia-"): Path(run) for run in args.runs}
    figures = {"svd_sizes": fig_sizes(runs)}
    if args.pretrain:
        figures["svd_families"] = fig_families(runs, dict(item.split("=", 1) for item in args.pretrain))
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(out / f"{name}.pdf", flush=True)


if __name__ == "__main__":
    main()
