"""Figures along chains of checkpoints, one PDF each. A figure has one column per chain that has a "short" title
in the config and one cell per segment; all cells are equally wide and labelled with the step at the segment's end.

  update_shares.pdf  (run_update_shares.py) top row: the attention's part of the update per weight (an even split
                     is 50%). Below: the share of each layer's attention and MLP, as multiples of an even split
                     over all groups.
  chain_classes.pdf  (run_svd_dynamics.py --chain, with --dynamics) the five classes of the top components
                     relative to the previous checkpoint of the chain, for W_t and for dW_t = W_t - W_0, where
                     W_0 is the first checkpoint of the chain.
  chain_overlap.pdf  (the same runs) overlap of the top write subspace of dW_t with that of the chain's last
                     checkpoint: mean over the layers, and the range between the layers.

  uv run python scripts/plot_update_shares.py logs/svd/olmo3-7b-shares --config configs/olmo3_7b_chains.json \\
      --dynamics logs/svd/olmo3-7b- --figs figs/svd/olmo3-7b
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
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from postdyn.svd_dynamics import CLASSES  # noqa: E402
from scripts import plot_svd_dynamics as dynamics  # noqa: E402
from scripts.plot_svd_dynamics import CLASS_COLORS, FULL, KINDS, MUTED, PARTS, _style  # noqa: E402

Chains = list[tuple[str, list[dict[str, Any]]]]


def load(run: str | Path, config: dict[str, Any]) -> Chains:
    """(short title, records in order) of every chain that has a short title and at least one record."""
    chains: Chains = []
    for chain in config["chains"]:
        file = Path(run) / f"{chain['name']}.jsonl"
        if "short" in chain and file.is_file():
            records = [json.loads(line) for line in file.read_text().splitlines()]
            chains.append((chain["short"], sorted(records, key=lambda r: r["step"])))
    return chains


def load_dynamics(prefix: str, config: dict[str, Any]) -> Chains:
    """(short title, records of run_svd_dynamics.py) of every drawn chain whose run <prefix><name> exists."""
    chains: Chains = []
    for chain in config["chains"]:
        run = Path(prefix + chain["name"])
        if "short" in chain and (run / "steps.jsonl").is_file():
            chains.append((chain["short"], dynamics.load(run)))
    return chains


def attention_share(record: dict[str, Any]) -> float:
    """The attention groups' part of the summed per-weight update of a segment."""
    return sum(value for group, value in record["shares"]["share"].items() if group.endswith(".attn"))


def step_label(step: int) -> str:
    if step >= 1_000_000:
        return f"{step / 1e6:.1f}M"
    if step >= 10_000:
        return f"{round(step / 1000)}k"
    return f"{step / 1000:.1f}k".replace(".0k", "k") if step >= 1000 else str(step)


MIN_WIDTH = 4.5      # a column is at least this many cells wide, so that its title fits


def _widths(counts: list[int]) -> dict[str, list[float]]:
    return {"width_ratios": [max(count, MIN_WIDTH) for count in counts]}


def _cells(axes: Any, steps: list[int]) -> None:
    """One cell per segment on the x axis of a column; the bottom axis names every fourth step, counted from
    the last one (none in a column of one segment)."""
    count = len(steps)
    marks = list(range(count - 1, -1, -4))[::-1] if count > 1 else []
    for ax in axes:
        ax.set_xlim(0, count)
        ax.set_xticks([m + 0.5 for m in marks], [step_label(steps[m]) for m in marks] if ax is axes[-1] else [])


def fig_shares(chains: Chains) -> Figure:
    layers = len(chains[0][1][0]["shares"]["share"]) // 2
    fig, axes = plt.subplots(3, len(chains), figsize=(FULL, 3.7), layout="constrained", sharey="row", squeeze=False,
                             gridspec_kw=_widths([len(records) for _, records in chains]) | {"height_ratios": [0.7, 1, 1]})
    image = None
    for column, (title, records) in enumerate(chains):
        count = len(records)
        top, *grids = axes[:, column]
        top.plot(np.arange(count) + 0.5, [100 * attention_share(r) for r in records], color="#007E80", linewidth=0.9,
                 marker="o", markersize=2)
        top.axhline(50, color=MUTED, linewidth=0.5, linestyle=":")
        top.set_title(title, fontsize=7)
        top.grid(axis="y")
        for ax, part in zip(grids, ("attn", "mlp")):
            grid = np.array([[r["shares"]["share"][f"L{layer}.{part}"] * 2 * layers for r in records]
                             for layer in range(layers)])
            image = ax.pcolormesh(np.arange(count + 1), np.arange(layers + 1) - 0.5, grid, cmap="RdBu_r",
                                  norm=LogNorm(0.25, 4), rasterized=True)
            ax.set_yticks(range(0, layers, 8 if layers > 16 else 2))
        _cells(axes[:, column], [r["step"] for r in records])
    axes[0, 0].set_ylabel("Attention's Part\nof the Update (%)", linespacing=0.9)
    axes[1, 0].set_ylabel("Attention Layer")
    axes[2, 0].set_ylabel("MLP Layer")
    fig.supxlabel("Step at the End of the Segment, within Its Stage", fontsize=8)
    bar = fig.colorbar(image, ax=axes[1:, :], shrink=0.9, pad=0.015, ticks=[0.25, 0.5, 1, 2, 4], format="%g")
    bar.set_label("Update Share (× Even Split)")
    bar.outline.set_visible(False)
    return fig


def fig_classes(chains: Chains, tau: str = "0.5") -> Figure:
    """Stacked shares of the five classes per segment; a cell stays empty where there is nothing to compare
    (the first difference of a chain has no earlier difference)."""
    rows = [(part, kind) for kind in KINDS for part in PARTS]
    fig, axes = plt.subplots(len(rows), len(chains), figsize=(FULL, 4.4), layout="constrained", sharey=True, squeeze=False,
                             gridspec_kw=_widths([len(records) - 1 for _, records in chains]))
    for column, (title, records) in enumerate(chains):
        ends = [r["step"] for r in records[1:]]
        for ax, (part, kind) in zip(axes[:, column], rows):
            steps, shares = dynamics.class_shares(records, part, kind, tau)
            at = np.array([ends.index(step) + 0.5 for step in steps])
            bottom = np.zeros(len(steps))
            for index, name in enumerate(CLASSES):
                ax.bar(at, 100 * shares[:, index], bottom=bottom, width=1.0, color=CLASS_COLORS[name], linewidth=0,
                       label=name.capitalize())
                bottom = bottom + 100 * shares[:, index]
            ax.set_ylim(0, 100)
        axes[0, column].set_title(title, fontsize=7)
        _cells(axes[:, column], ends)
    for ax, (part, kind) in zip(axes[:, 0], rows):
        ax.set_ylabel(f"{PARTS[part]}, {KINDS[kind]}\nTop Components (%)", linespacing=0.9, fontsize=7)
    fig.supxlabel("Step at the End of the Segment, within Its Stage", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(CLASSES))
    return fig


def fig_overlap(chains: Chains) -> Figure:
    """Overlap of the top write subspace of dW_t with that of the chain's last checkpoint."""
    colors = {"down": "#007E80", "ov": "#B77544"}
    fig, axes = plt.subplots(1, len(chains), figsize=(FULL, 1.9), layout="constrained", sharey=True, squeeze=False,
                             gridspec_kw=_widths([len(records) - 1 for _, records in chains]))
    for ax, (title, records) in zip(axes[0], chains):
        layers = dynamics.layers_of(records)
        ends = [r["step"] for r in records[1:]]
        at = np.arange(len(ends)) + 0.5
        for part, color in colors.items():
            values = np.array([dynamics.per_layer(r, part, "dW", "overlap_final", layers) for r in records[1:]])
            ax.fill_between(at, values.min(1), values.max(1), color=color, alpha=0.12, linewidth=0)
            ax.plot(at, values.mean(1), color=color, linewidth=0.9, marker="o", markersize=2, label=PARTS[part])
        ax.set_title(title, fontsize=7)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y")
        _cells([ax], ends)
    axes[0, 0].set_ylabel("Overlap of $\\Delta W_t$ with\nthe Stage's Last $\\Delta W$", linespacing=0.9)
    fig.supxlabel("Step within Its Stage", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="output directory of run_update_shares.py")
    parser.add_argument("--config", required=True, help="the chains file the run was made with")
    parser.add_argument("--dynamics", help="prefix of the chains' run_svd_dynamics.py outputs: <prefix><chain name>")
    parser.add_argument("--figs", default="figs/svd")
    args = parser.parse_args(argv)
    _style()
    config = json.loads(Path(args.config).read_text())
    figures = {"update_shares": fig_shares(load(args.run, config))}
    if args.dynamics:
        chains = [(title, records) for title, records in load_dynamics(args.dynamics, config) if len(records) > 1]
        figures |= {"chain_classes": fig_classes(chains), "chain_overlap": fig_overlap(chains)}
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(out / f"{name}.pdf", flush=True)


if __name__ == "__main__":
    main()
