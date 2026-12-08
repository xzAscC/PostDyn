"""Figure that compares the runs of several model sizes (run_svd_dynamics.py, run_svd_features.py), one PDF.

  svd_sizes.pdf  one line per model, over training: (a) the attention's part of the update per weight; (b), (c)
                 the share of the top components of W_down and of OV that have a partner among the top components
                 of the previous checkpoint (kept or reordered); (d), (e) the share of the top features of W_down
                 and of OV with a text class; (f) per layer, at its relative depth, the first step from which the
                 top write subspace of W_down overlaps the final one by at least one half.

  svd_families.pdf  (with --chains) the attention's part of the update side by side: the sizes given as runs,
                    and models trained in stages (run_update_shares.py), on log and on linear step axes.

  uv run python scripts/plot_svd_sizes.py logs/svd/pythia-70m logs/svd/pythia-160m --figs figs/svd/sizes \\
      --chains "OLMo 2 1B=logs/svd/olmo2-1b-shares:configs/olmo2_1b_chains.json"
A run's features are read from <run>-features when that folder exists; the models are drawn in the order given.
"""

from __future__ import annotations

import argparse
import itertools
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
from scripts import plot_update_shares as chains_plot  # noqa: E402
from scripts.plot_svd_dynamics import (  # noqa: E402
    FULL,
    MUTED,
    PYTHIA_TOKENS,
    _linear_step_axis,
    _log_steps_y,
    _step_axis,
    _style,
    _x,
)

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
            _step_axis(ax, [1, int(max(line.get_xdata().max() for line in ax.lines))], tokens=PYTHIA_TOKENS)
    share.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")      # an even split
    for ax in (down, ov):
        ax.set_ylim(0, 102)
    for ax in (share, down, ov):
        ax.set_xlabel("")
    half.set_title("(f) $W_{down}$ Subspace")
    half.set_ylabel("Tokens until Overlap\n≥ 0.5 with Final", linespacing=0.9)
    half.set_xlabel("Relative Depth of the Layer")
    _log_steps_y(half, PYTHIA_TOKENS)
    half.grid(axis="y")
    handles, labels = share.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(runs))
    return fig


# Pythia's attention's part rises and falls before this step and drifts after it; the figure marks the two phases
PHASE_SPLIT = 10000


def pair_r(series: list[Series], steps: list[int]) -> float:
    """Mean Pearson r over all pairs of models, of the attention's part at the segments ending at `steps`."""
    values = [dict(zip(*one)) for one in series]
    pairs = itertools.combinations(values, 2)
    return float(np.mean([np.corrcoef([a[s] for s in steps], [b[s] for s in steps])[0, 1] for a, b in pairs]))


def common_steps(series: list[Series]) -> list[int]:
    """The segments (by their later step) that every model has."""
    return sorted(set.intersection(*(set(steps) for steps, _ in series)))


def size_similarity(series: list[Series], split: int) -> tuple[float, float]:
    """pair_r at the segments every model has, for the segments ending at or before `split` and for those after it."""
    common = common_steps(series)
    return pair_r(series, [s for s in common if s <= split]), pair_r(series, [s for s in common if s > split])


def aligned_r(a: Series, b: Series) -> float:
    """Pearson r of two curves whose points sit at different x (progress through a stage): both are interpolated,
    in log x, at every x of either curve inside the range the two share."""
    xa, xb = np.asarray(a[0], float), np.asarray(b[0], float)
    grid = np.unique(np.concatenate([xa, xb]))
    grid = grid[(grid >= max(xa.min(), xb.min())) & (grid <= min(xa.max(), xb.max()))]
    ya, yb = (np.interp(np.log(grid), np.log(x), y) for x, y in ((xa, a[1]), (xb, b[1])))
    return float(np.corrcoef(ya, yb)[0, 1])


def mean_aligned_r(curves: list[Series]) -> float:
    """aligned_r averaged over all pairs of `curves` (one pair: its r)."""
    return float(np.mean([aligned_r(a, b) for a, b in itertools.combinations(curves, 2)]))


# The columns of the OLMo panel, in training order; a stage title of a chains file goes to the column of its name,
# or to the one SAME_COLUMN gives (OLMo 2's first round of RL sits under the RL of OLMo 3).
STAGES = ["Pre 1", "Pre 2", "Pre 3", "SFT", "DPO", "RL", "RL 2", "RL-Zero"]
SAME_COLUMN = {"RL 1": "RL"}


def _progress_ticks(ax: Any, log: bool) -> None:
    """Few ticks on a narrow axis of progress through a stage, labelled 1%, 10%, 100%; call after set_xlim."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ticks = [0, 0.5, 1]
    if log:      # the decades in view, at most three, always with 100%
        low, high = np.log10(ax.get_xlim())
        decades = [10.0 ** k for k in range(int(np.ceil(low)), int(np.floor(high)) + 1)][::-1]
        ticks = decades[:: int(np.ceil(len(decades) / 3))]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:g}%" if x else "0"))


def fig_families(runs: dict[str, Path], models: dict[str, list[tuple[str, list[dict[str, Any]]]]],
                 rows: tuple[str, ...] = ("log", "linear"), split: int | None = PHASE_SPLIT) -> Figure:
    """The attention's part of the update per weight over training, one line per model and one point per segment
    (at its later step). Left: runs of run_svd_dynamics.py (the Pythia sizes); right: models whose training is a
    list of stages (title, records of run_update_shares.py), one column per stage, by progress through the stage
    (step / last step of the stage), so that models with different stage lengths line up; where two models or more
    have three segments or more in a stage, their aligned_r (mean_aligned_r for more than two) is written in it.
    `rows`: one row per kind of x axis, "log" or "linear"; all panels share the y axis. Pythia's sizes are compared
    (size_similarity) before and after `split`, the first phase shaded, or with split None over the whole run. A
    stage of one segment without a step count (checkpoints 0 and 1 only) is a line across its column."""
    # one grid, so that the rows line up: the Pythia column, an empty gap, one column per stage
    fig, axes = plt.subplots(len(rows), 2 + len(STAGES), figsize=(FULL, 0.9 + 1.5 * len(rows)), layout="constrained",
                             sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": [5, 0.2, 2.5] + [1] * (len(STAGES) - 2) + [1.2]})
    row = {kind: axes[index] for index, kind in enumerate(rows)}
    pythia, olmo = axes[:, 0], axes[:, 2:]
    for ax in axes[:, 1]:
        ax.set_axis_off()
    pythia[0].set_title("Pythia", fontsize=7, loc="left")
    pale = plt.get_cmap("plasma")(np.linspace(0, 0.82, len(runs)))
    drawn: list[float] = []      # every value drawn, for the common y axis
    series = []
    for (name, run), color in zip(runs.items(), pale):
        steps, part = attention_part(dynamics.load(run))
        drawn += part
        series.append((steps, part))
        for ax in pythia:
            ax.plot(_x(steps), 100 * np.array(part), color=color, linewidth=0.9, label=name)
    first, last = (int(f(pythia[0].lines[0].get_xdata())) for f in (min, max))
    if "log" in row:
        _step_axis(row["log"][0], [first, last], spacing=False, tokens=PYTHIA_TOKENS)
        if len(rows) > 1:      # the token label once, under the lowest row
            row["log"][0].set_xlabel("")
        row["log"][0].set_ylabel("Log Token Axis\nAttention's Part (%)", linespacing=0.9)
    if "linear" in row:
        _linear_step_axis(row["linear"][0], [0, last], tokens=PYTHIA_TOKENS, bins=4)
        row["linear"][0].set_ylabel("Linear Token Axis\nAttention's Part (%)", linespacing=0.9)
    top = pythia[0]
    if len(series) > 1 and split is None:      # one mean correlation between the sizes, over the whole run
        top.text(0.98, 1.02, rf"$\bar{{r}}$ = {pair_r(series, common_steps(series)):.2f}", transform=top.transAxes,
                 ha="right", va="bottom", fontsize=6.5, color=MUTED)
    elif len(series) > 1:      # the two phases, the first shaded, each with the mean correlation between the sizes
        early, late = size_similarity(series, split)
        for ax in pythia:
            ax.axvspan(0, split, color=MUTED, alpha=0.12, linewidth=0, zorder=0)
        if rows[0] == "log":      # each r over its phase
            low, high = top.get_xlim()
            for (start, end), r in (((low, split), early), ((split, high), late)):
                top.text(np.sqrt(start * end), 1.02, rf"$\bar{{r}}$ = {r:.2f}", transform=top.get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=6.5, color=MUTED)
        else:      # the shaded phase is too narrow on a linear axis to write in: both in the empty lower right
            top.text(0.98, 0.04, rf"$\bar{{r}}$: shaded {early:.2f}, after {late:.2f}", transform=top.transAxes,
                     ha="right", va="bottom", fontsize=6.5, color=MUTED)
    colors = ["#007E80", "#B77544", "#7A5CA3"]
    for column, stage in enumerate(STAGES):
        stage_axes = olmo[:, column]
        ends: list[float] = []
        curves = []      # (progress, part) of each model with three segments or more
        for (name, chains), color in zip(models.items(), colors):
            for title, records in chains:
                if SAME_COLUMN.get(title, title) != stage:
                    continue
                steps, part = attention_part(sorted(records, key=lambda r: r["step"]))
                drawn += part
                for ax in stage_axes:
                    if steps == [1]:      # the whole stage is one segment: no steps to place it at
                        ax.plot([0, 1], [100 * part[0]] * 2, color=color, linewidth=0.9, transform=ax.get_yaxis_transform())
                        ax.plot([0.5], [100 * part[0]], color=color, marker="o", markersize=2, transform=ax.get_yaxis_transform())
                    else:
                        progress = np.array(steps) / max(steps)
                        ax.plot(progress, 100 * np.array(part), color=color, linewidth=0.9, marker="o", markersize=1.8, label=name)
                if steps != [1]:
                    ends += list(np.array(steps) / max(steps))
                if len(steps) >= 3:
                    curves.append((np.array(steps) / max(steps), part))
        stage_axes[0].set_title(stage, fontsize=6.5)
        for ax, kind in zip(stage_axes, rows):
            if not ends:
                ax.set_xticks([])
            elif kind == "log":
                ax.set_xscale("log")
                ax.set_xlim(min(ends) / 1.4, 1.4)
                _progress_ticks(ax, log=True)
            else:
                ax.set_xlim(0, 1.05)
                _progress_ticks(ax, log=False)
            ax.tick_params(axis="x", labelsize=6, labelrotation=90)
        if len(curves) >= 2:      # r of two models; with more, r̄ over their pairs
            label = "r" if len(curves) == 2 else r"$\bar{r}$"
            stage_axes[0].text(0.5, 0.97, f"{label} = {mean_aligned_r(curves):.2f}", transform=stage_axes[0].transAxes,
                               ha="center", va="top", fontsize=5.5, color=MUTED)      # at the top: the curves stay low
    olmo[-1, 0].set_xlabel("OLMo: Progress within Stage", loc="left")      # step / last step of the stage
    every = [*pythia, *olmo.ravel()]
    values = 100 * np.array(drawn)
    for ax in every:
        ax.set_ylim(np.floor(values.min() / 5) * 5 - 2, np.ceil(values.max() / 5) * 5 + 2)
        ax.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")      # an even split
        ax.grid(axis="y")
        if ax not in pythia:
            ax.tick_params(labelleft=False)
    seen = {label: handle for ax in every for handle, label in zip(*ax.get_legend_handles_labels())}
    rows = -(-len(seen) // 10)      # at most ten entries a row
    fig.legend(seen.values(), seen.keys(), loc="outside upper center", ncols=-(-len(seen) // rows), handlelength=1.2,
               columnspacing=0.9)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="output directories of run_svd_dynamics.py, from small to large")
    parser.add_argument("--figs", default="figs/svd/sizes")
    parser.add_argument("--chains", action="append", default=[], metavar="NAME=RUN:CONFIG",
                        help="a model trained in stages: the output of run_update_shares.py and its chains file")
    parser.add_argument("--whole", action="store_true",
                        help="svd_families compares the sizes over the whole run, not in two phases")
    args = parser.parse_args(argv)
    _style()
    # a size is named by its folder: logs/svd/pythia-1b and logs/pass/pythia-12b-pass give 1b and 12b
    runs = {Path(run).name.removeprefix("pythia-").removesuffix("-pass"): Path(run) for run in args.runs}
    figures = {"svd_sizes": fig_sizes(runs)}
    if args.chains:
        models = {}
        for item in args.chains:
            name, run_config = item.split("=", 1)
            run, config = run_config.rsplit(":", 1)
            models[name] = chains_plot.load(run, json.loads(Path(config).read_text()))
        split = None if args.whole else PHASE_SPLIT
        figures["svd_families"] = fig_families(runs, models, split=split)
        for kind, suffix in (("log", "log"), ("linear", "lin")):      # one row each, for a page with axis buttons
            figures[f"svd_families-{suffix}"] = fig_families(runs, models, rows=(kind,), split=split)
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(out / f"{name}.pdf", flush=True)


if __name__ == "__main__":
    main()
