"""Figure that compares the runs of several model sizes (run_svd_dynamics.py, run_svd_features.py), one PDF.

  svd_sizes.pdf  one line per model, over training: (a) the attention's part of the update per weight; (b), (c)
                 the share of the top components of W_down and of OV that have a partner among the top components
                 of the previous checkpoint (kept or reordered); (d), (e) the share of the top features of W_down
                 and of OV with a text class; (f) per layer, at its relative depth, the first step from which the
                 top write subspace of W_down overlaps the final one by at least one half.

  uv run python scripts/plot_svd_sizes.py logs/svd/pythia-70m logs/svd/pythia-160m --figs figs/svd/sizes
A run's features are read from <run>-features when that folder exists; the models are drawn in the order given.
"""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="output directories of run_svd_dynamics.py, from small to large")
    parser.add_argument("--figs", default="figs/svd/sizes")
    args = parser.parse_args(argv)
    _style()
    fig = fig_sizes({Path(run).name.removeprefix("pythia-"): Path(run) for run in args.runs})
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "svd_sizes.pdf")
    plt.close(fig)
    print(out / "svd_sizes.pdf", flush=True)


if __name__ == "__main__":
    main()
