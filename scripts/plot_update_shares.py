"""Figures along chains of checkpoints, one PDF each. A figure has one column per chain that has a "short" title
in the config and one cell per segment; all cells are equally wide and labelled with the step at the segment's end.
plot_svd_dynamics.py draws a single training run (Pythia) with the same functions: one column, on a log axis of
steps (log=True). dW_t = W_t - W_0, where W_0 is the first checkpoint of the column.

  update_shares.pdf       (run_update_shares.py) top row: the attention's part of the update per weight (an even
                          split is 50%). Below: the share s of each layer's attention and MLP; white is an even
                          split over all groups.
  chain_classes.pdf       (run_svd_dynamics.py --chain, with --dynamics) the five classes of the top components
                          relative to the previous checkpoint, for W_t and dW_t of W_down and OV;
                          chain_classes-t0.3-p0.25.pdf and the like: other thresholds (class_variant).
  chain_overlap_prev.pdf  (the same runs) overlap of the top subspace with the previous checkpoint, per layer.
  chain_halfstep.pdf      (the same runs) per layer, the first checkpoint from which the overlap with the column's
                          last checkpoint stays at or above one half.
  chain_spectrum.pdf      (the same runs) singular values of W_down at fixed ranks, in three layers.
  chain_overlap.pdf       (the same runs) overlap of the top write subspace of dW_t with that of the column's last
                          checkpoint: mean over the layers, and the range between the layers.

  uv run python scripts/plot_update_shares.py logs/svd/olmo3-7b-shares --config configs/olmo3_7b_chains.json \\
      --dynamics logs/svd/olmo3-7b- --figs figs/svd/olmo3-7b
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import plot_svd_dynamics as dynamics  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, PARTS, _style, share_colorbar, share_norm  # noqa: E402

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


def dynamics_runs(prefix: str, config: dict[str, Any]) -> list[tuple[str, Path]]:
    """(short title, run folder) of every drawn chain whose run <prefix><name> of run_svd_dynamics.py exists."""
    runs = [(chain["short"], Path(prefix + chain["name"])) for chain in config["chains"] if "short" in chain]
    return [(title, run) for title, run in runs if (run / "steps.jsonl").is_file()]


def load_dynamics(prefix: str, config: dict[str, Any]) -> Chains:
    """(short title, records of run_svd_dynamics.py) of every drawn chain whose run <prefix><name> exists."""
    return [(title, dynamics.load(run)) for title, run in dynamics_runs(prefix, config)]


def attention_share(record: dict[str, Any]) -> float:
    """The attention groups' part of the summed per-weight update of a segment."""
    return sum(value for group, value in record["shares"]["share"].items() if group.endswith(".attn"))


def step_label(step: int) -> str:
    if step >= 1_000_000:
        return f"{step / 1e6:.1f}M"
    if step >= 10_000:
        return f"{round(step / 1000)}k"
    return f"{step / 1000:.1f}k".replace(".0k", "k") if step >= 1000 else str(step)


def _label(step: int, tokens: int | None = None) -> str:
    """A step, or the tokens seen by then given `tokens` per step."""
    return dynamics.token_label(step * tokens) if tokens else step_label(step)


MIN_WIDTH = 4.5      # a column is at least this many cells wide, so that its title fits
SPACED = 65          # cells across a figure in which the default step labels fit (OLMo 3 7B's chains)


def _widths(counts: list[int]) -> dict[str, list[float]]:
    return {"width_ratios": [max(count, MIN_WIDTH) for count in counts]}


def _every(chains: list[Any], tokens: int | None = None) -> int:
    """How often the bottom axis of a column names a checkpoint: every fourth step, or every fifth count of tokens
    (wider labels); in a figure wider than SPACED cells (the chains as given to _grid; OLMo 3 32B's dense ones)
    proportionally more seldom, so that the labels stay as far apart as in a figure of SPACED cells."""
    base = 5 if tokens else 4
    cells = sum(max(len(chain[1]) - 1, MIN_WIDTH) for chain in chains)
    return max(base, math.ceil(base * cells / SPACED))


def _cells(axes: Any, steps: list[int], tokens: int | None = None, every: int | None = None) -> None:
    """One cell per segment on the x axis of a column; the bottom axis names every `every`-th step (by default
    every fourth, or every fifth count of tokens seen by then, given `tokens` per step), counted from the last
    one (none in a column of one segment)."""
    count = len(steps)
    every = every or (5 if tokens else 4)
    marks = list(range(count - 1, -1, -every))[::-1] if count > 1 else []
    labels = [_label(steps[m], tokens) for m in marks]
    for ax in axes:
        ax.set_xlim(0, count)
        ax.set_xticks([m + 0.5 for m in marks], labels if ax is axes[-1] else [])


def _edges(steps: list[int], log: bool) -> np.ndarray:
    """x of the checkpoints of a column: the step on a log axis, or the checkpoint's index (equal cells)."""
    return dynamics._x(steps) if log else np.arange(len(steps), dtype=float)


def _ends(steps: list[int], log: bool) -> np.ndarray:
    """x at which a value of each segment between neighbouring checkpoints is drawn: its end on a log axis,
    the middle of its cell otherwise."""
    return dynamics._x(steps[1:]) if log else np.arange(len(steps) - 1) + 0.5


def _segment_axis(axes: Any, steps: list[int], log: bool, linear: bool = False, tokens: int | None = None,
                  every: int | None = None) -> None:
    """The x axis of a column whose segments join the checkpoints `steps`, linear in the steps with `linear`,
    labelled with the tokens seen given `tokens` per step (on equal cells: every `every`-th, see _cells); tick
    labels on the bottom axis only."""
    if not log:
        return _cells(axes, steps[1:], tokens, every)
    for ax in axes:
        if linear:
            dynamics._linear_step_axis(ax, steps, tokens)
        else:
            dynamics._step_axis(ax, steps, tokens=tokens)
        ax.set_xlabel("")
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)


def _grid(rows: int, chains: list[Any], height: float, log: bool, sharey: Any = "row", **kwargs: Any) -> tuple[Figure, Any]:
    """A figure of `rows` rows and one column per chain, its columns as wide as their segments are many."""
    widths = {} if log else _widths([len(chain[1]) - 1 for chain in chains])
    return plt.subplots(rows, len(chains), figsize=(FULL, height), layout="constrained", squeeze=False,
                        sharey=sharey, gridspec_kw=widths | kwargs)


def _xlabel(fig: Figure, log: bool, tokens: dict[str, int] | None = None, titles: list[str] | None = None,
            segment: bool = True) -> None:
    """Steps, or tokens where `tokens` gives the tokens per step of a column (by title); in a figure of stages
    whose post-training columns have none, both. `segment`: the values belong to the segments' ends."""
    if log:
        text = "Training Tokens" if tokens else "Training Step"
    elif not tokens:
        text = "Step at the End of the Segment, within Its Stage" if segment else "Step within Its Stage"
    elif all(title in tokens for title in titles or []):
        text = "Tokens at the End of the Segment, within Its Stage" if segment else "Tokens within Its Stage"
    else:
        text = "Tokens (Pretraining) or Steps (Post-Training) within the Stage"
    fig.supxlabel(text, fontsize=8)


def segments_of(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The segments of one run of run_svd_dynamics.py as records of run_update_shares.py: one per pair of
    neighbouring checkpoints, with "shares" None where the later one has none or nothing changed."""
    out = []
    for prev, record in pairwise(records):
        shares = record.get("shares")
        changed = shares is not None and sum(shares["q"].values()) > 0
        out.append({"prev": prev["step"], "step": record["step"], "shares": shares if changed else None})
    return out


def fig_shares(chains: Chains, log: bool = False, tokens: dict[str, int] | None = None) -> Figure:
    """`chains` hold records of run_update_shares.py (segments, in order, each starting where the last ended);
    `tokens`: tokens per step of the columns, by title (as in fig_classes)."""
    tokens = tokens or {}
    layers = next(len(r["shares"]["share"]) for _, records in chains for r in records if r["shares"]) // 2
    checkpoints = [(title, [records[0]["prev"], *[r["step"] for r in records]]) for title, records in chains]
    fig, axes = _grid(3, checkpoints, 3.7, log, height_ratios=[0.7, 1, 1])
    image = None
    for column, ((title, records), (_, steps)) in enumerate(zip(chains, checkpoints)):
        top, *grids = axes[:, column]
        part = [100 * attention_share(r) if r["shares"] else np.nan for r in records]
        top.plot(_ends(steps, log), part, color="#007E80", linewidth=0.9, marker=None if log else "o", markersize=2)
        top.axhline(50, color=MUTED, linewidth=0.5, linestyle=":")
        top.set_title(title, fontsize=7)
        top.grid(axis="y")
        for ax, kind in zip(grids, ("attn", "mlp")):
            grid = np.array([[r["shares"]["share"][f"L{layer}.{kind}"] if r["shares"] else np.nan for r in records]
                             for layer in range(layers)])
            image = ax.pcolormesh(_edges(steps, log), np.arange(layers + 1) - 0.5, grid, cmap="RdBu_r",
                                  norm=share_norm(2 * layers), rasterized=True)
            ax.set_yticks(range(0, layers, 8 if layers > 16 else 2))
        _segment_axis(axes[:, column], steps, log, tokens=tokens.get(title),
                      every=_every(checkpoints, tokens.get(title)))
    axes[0, 0].set_ylabel("Attention's Part\nof the Update (%)", linespacing=0.9)
    axes[1, 0].set_ylabel("Attention Layer")
    axes[2, 0].set_ylabel("MLP Layer")
    _xlabel(fig, log, tokens, [title for title, _ in chains])
    drawn = np.array([value for _, records in chains for r in records if r["shares"] for value in r["shares"]["share"].values()])
    share_colorbar(fig, image, axes[1:, :], 2 * layers, drawn, shrink=0.9, pad=0.015)
    return fig


def fig_classes(chains: Chains, tau: str = "0.5", log: bool = False, linear: bool = False,
                tokens: dict[str, int] | None = None, rows: list[tuple[str, str]] | None = None) -> Figure:
    """Stacked shares of the five classes, one block per segment, one row per matrix and W_t or dW_t; a cell
    stays empty where there is nothing to compare (the first difference of a chain has no earlier one). With
    `log` and `linear`, the steps are on a linear axis. `tokens`: tokens per step of the columns, by title,
    for an axis of tokens; the other columns keep steps (post-training, whose steps have no fixed size).
    `rows`: the (matrix, W or dW) pairs drawn, all four of dynamics.CLASS_ROWS by default."""
    tokens = tokens or {}
    rows = rows or dynamics.CLASS_ROWS
    fig, axes = _grid(len(rows), chains, 0.9 + 0.875 * len(rows), log)      # 4.4 inches for four rows
    for column, (title, records) in enumerate(chains):
        steps = [r["step"] for r in records]
        for ax, (part, kind) in zip(axes[:, column], rows):
            dynamics.class_blocks(ax, _edges(steps, log), dynamics.class_segments(records, part, kind, tau))
        axes[0, column].set_title(title, fontsize=7)
        _segment_axis(axes[:, column], steps, log, linear, tokens.get(title), _every(chains, tokens.get(title)))
    dynamics.class_labels(fig, axes[:, 0], rows)
    _xlabel(fig, log, tokens, [title for title, _ in chains])
    return fig


def fig_overlap_prev(chains: Chains, log: bool = False, tokens: dict[str, int] | None = None) -> Figure:
    """Overlap of the top subspace with the previous checkpoint, one line per layer (dark: first layer);
    `tokens` as in fig_classes."""
    tokens = tokens or {}
    layers = dynamics.layers_of(chains[0][1])
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.92, layers))
    fig, axes = _grid(len(dynamics.CLASS_ROWS), chains, 4.4, log)
    for column, (title, records) in enumerate(chains):
        steps = [r["step"] for r in records]
        for ax, (part, kind) in zip(axes[:, column], dynamics.CLASS_ROWS):
            values = np.array([dynamics.per_layer(r, part, kind, "overlap_prev", layers) for r in records[1:]])
            for layer in range(layers):
                ax.plot(_ends(steps, log), values[:, layer], color=colors[layer], linewidth=0.7, rasterized=True,
                        marker=None if log else "o", markersize=1.2)      # a stage of one segment is one point
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y")
        axes[0, column].set_title(title, fontsize=7)
        _segment_axis(axes[:, column], steps, log, tokens=tokens.get(title), every=_every(chains, tokens.get(title)))
    dynamics.row_labels(axes[:, 0], "Overlap with Previous")
    _xlabel(fig, log, tokens, [title for title, _ in chains])
    scalar = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, (layers - 1) / 0.92))
    bar = fig.colorbar(scalar, ax=axes, shrink=0.6, pad=0.015, ticks=range(0, layers, 2 if layers <= 16 else 8),
                       boundaries=np.arange(-0.5, layers))
    bar.set_label("Layer")
    bar.outline.set_visible(False)
    return fig


def fig_halfstep(chains: Chains, log: bool = False, tokens: dict[str, int] | None = None) -> Figure:
    """Per layer, the first checkpoint from which the overlap with the column's last checkpoint stays at or above
    one half; rows W_t and dW_t, a line for W_down and one for OV; `tokens` as in fig_classes."""
    tokens = tokens or {}
    styles = {"down": ("#007E80", "o"), "ov": ("#B77544", "s")}
    layers = dynamics.layers_of(chains[0][1])
    fig, axes = plt.subplots(len(dynamics.KINDS), len(chains), figsize=(FULL, 2.9), layout="constrained", squeeze=False)
    for column, (title, records) in enumerate(chains):
        steps = [r["step"] for r in records]
        for ax, kind in zip(axes[:, column], dynamics.KINDS):
            for part, (color, marker) in styles.items():
                overlaps = np.array([dynamics.per_layer(r, part, kind, "overlap_final", layers) for r in records])
                reached = []
                for layer in range(layers):
                    seen = [(s, v) for s, v in zip(steps, overlaps[:, layer]) if not np.isnan(v)]
                    step = dynamics.half_step([s for s, _ in seen], [v for _, v in seen])
                    reached.append(step if log or np.isnan(step) else steps.index(int(step)))
                ax.plot(range(layers), reached, color=color, marker=marker, markersize=2.5, linewidth=0.8,
                        label=dynamics.PARTS[part])
            ax.set_xticks(range(0, layers, 2 if log else 16 if layers > 16 else 8))
            ax.grid(axis="y")
            if log:
                ax.set_yscale("log")
                dynamics._log_steps_y(ax, tokens.get(title))
            else:
                marks = list(range(len(steps) - 1, -1, -4))[::-1]
                ax.set_ylim(-0.5, len(steps) - 0.5)
                ax.set_yticks(marks, [_label(steps[m], tokens.get(title)) for m in marks])
            if ax is not axes[-1, column]:
                ax.tick_params(labelbottom=False)
        axes[0, column].set_title(title, fontsize=7)
    for ax, kind in zip(axes[:, 0], dynamics.KINDS):
        ax.set_ylabel(dynamics.KINDS[kind])
    fig.supylabel(f"{'Tokens' if tokens else 'Steps'} until Overlap ≥ 0.5 with the Last Checkpoint", fontsize=8)
    fig.supxlabel("Layer", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    return fig


def fig_spectrum(columns: list[tuple[str, list[dict[str, Any]], Path]], log: bool = False,
                 tokens: dict[str, int] | None = None) -> Figure:
    """Singular values of W_down at fixed ranks at each checkpoint, in the first, a middle and the last layer;
    `columns` hold (title, records, run folder with steps/step<N>.safetensors); `tokens` as in fig_classes."""
    tokens = tokens or {}
    from safetensors import safe_open

    layers = dynamics.layers_of(columns[0][1])
    picks = sorted({0, layers // 2, layers - 1})
    fig, axes = _grid(len(picks), columns, 3.4, log)
    ranks: list[int] = []
    for column, (title, records, run) in enumerate(columns):
        steps = [r["step"] for r in records]
        curves = {layer: [] for layer in picks}
        for step in steps:
            with safe_open(str(Path(run) / "steps" / f"step{step}.safetensors"), "np") as saved:
                for layer in picks:
                    curves[layer].append(saved.get_tensor(f"sv/W/L{layer}.down"))
        rank = len(curves[picks[0]][0])
        ranks = [r for r in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if r <= rank]
        colors = plt.get_cmap("viridis")(np.linspace(0, 0.92, len(ranks)))
        for ax, layer in zip(axes[:, column], picks):
            curve = np.stack(curves[layer])
            for r, color in zip(ranks, colors):
                ax.plot(_edges(steps, log), curve[:, r - 1], color=color, linewidth=0.8, label=str(r))
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="y")
        axes[0, column].set_title(title, fontsize=7)
        if log:
            _segment_axis(axes[:, column], steps, log, tokens=tokens.get(title))
        else:      # values at the checkpoints, the edges of the cells
            # every fourth checkpoint (also in token columns), or fewer in a wide figure
            marks = list(range(len(steps) - 1, -1, -_every([(t, r) for t, r, _ in columns])))[::-1]
            for ax in axes[:, column]:
                ax.set_xlim(0, len(steps) - 1)
                ax.set_xticks(marks, [_label(steps[m], tokens.get(title)) for m in marks] if ax is axes[-1, column] else [])
    for ax, layer in zip(axes[:, 0], picks):
        ax.set_ylabel(f"Layer {layer}")
    fig.supylabel("Singular Value of $W_{down}$", fontsize=8)
    _xlabel(fig, log, tokens, [title for title, _, _ in columns], segment=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(ranks), title="Rank of the Singular Value",
               columnspacing=1.0, handlelength=1.2)
    return fig


def fig_overlap(chains: Chains, log: bool = False, tokens: dict[str, int] | None = None) -> Figure:
    """Overlap of the top write subspace of dW_t with that of the column's last checkpoint: mean over the
    layers (line) and the range between them (band); `tokens` as in fig_classes."""
    tokens = tokens or {}
    colors = {"down": "#007E80", "ov": "#B77544"}
    fig, axes = _grid(1, chains, 1.9, log)
    for column, (title, records) in enumerate(chains):
        ax = axes[0, column]
        layers = dynamics.layers_of(records)
        steps = [r["step"] for r in records]
        at = _ends(steps, log)
        for part, color in colors.items():
            values = np.array([dynamics.per_layer(r, part, "dW", "overlap_final", layers) for r in records[1:]])
            seen = ~np.isnan(values).all(1)
            low, high = np.full(len(at), np.nan), np.full(len(at), np.nan)
            mean = np.full(len(at), np.nan)
            low[seen], high[seen], mean[seen] = (np.nanmin(values[seen], 1), np.nanmax(values[seen], 1),
                                                 np.nanmean(values[seen], 1))
            ax.fill_between(at, low, high, color=color, alpha=0.12, linewidth=0)
            ax.plot(at, mean, color=color, linewidth=0.9, marker="o" if not log else None, markersize=2,
                    label=PARTS[part])
        ax.set_title(title, fontsize=7)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y")
        _segment_axis([ax], steps, log, tokens=tokens.get(title), every=_every(chains, tokens.get(title)))
    axes[0, 0].set_ylabel("Overlap of $\\Delta W_t$ with\nthe Last $\\Delta W$", linespacing=0.9)
    _xlabel(fig, log, tokens, [title for title, _ in chains])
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
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    tokens = {chain["short"]: chain["tokens_per_step"] for chain in config["chains"] if "tokens_per_step" in chain}
    figures = {"update_shares": fig_shares(load(args.run, config), tokens=tokens)}
    if args.dynamics:
        runs = [(title, dynamics.load(run), run) for title, run in dynamics_runs(args.dynamics, config)]
        runs = [column for column in runs if len(column[1]) > 1]
        chains = [(title, records) for title, records, _ in runs]
        figures |= {"chain_classes": fig_classes(chains, tokens=tokens),
                    "chain_classes-wt": fig_classes(chains, tokens=tokens, rows=dynamics.W_ROWS),
                    "chain_overlap_prev": fig_overlap_prev(chains, tokens=tokens),
                    "chain_halfstep": fig_halfstep(chains, tokens=tokens), "chain_spectrum": fig_spectrum(runs, tokens=tokens),
                    "chain_overlap": fig_overlap(chains, tokens=tokens)}
        for inside in dynamics.INSIDES:      # the five classes with other thresholds
            redone = [(title, dynamics.rethreshold(records, run, inside)) for title, records, run in runs]
            for tau in dynamics.TAUS:
                if variant := dynamics.class_variant(str(tau), inside):
                    for name, rows in (("chain_classes", dynamics.CLASS_ROWS), ("chain_classes-wt", dynamics.W_ROWS)):
                        dynamics.save(fig_classes(redone, str(tau), tokens=tokens, rows=rows), out, name + variant)
    for name, fig in figures.items():
        dynamics.save(fig, out, name)


if __name__ == "__main__":
    main()
