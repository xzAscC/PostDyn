"""Figures of the singular-component dynamics (run_svd_dynamics.py), one PDF each.

  svd_shares.pdf     where the update lands: layer x segment, attention and MLP, the share s (white: even split)
  svd_overlap.pdf    overlap of the top write subspace with the previous checkpoint, per layer
  svd_halfstep.pdf   first step at which the overlap with the final subspace reaches one half, per layer
  svd_classes.pdf    the five classes of the top components relative to the previous checkpoint, one block per
                     segment
  svd_spectrum.pdf   singular values of W_down at fixed ranks over training, in three layers
Each matrix kind (W_down, OV) is drawn for the weight W_t and for the difference dW_t = W_t - W_0.
A segment is the stretch between two neighbouring checkpoints, drawn at its later step on a log axis. The gaps
double up to step 512 and are 1000 steps from step 1000 on (dotted line), so a quantity "per segment" is per
doubling of the training time on the left of the line and per 1000 steps on the right.

  uv run python scripts/plot_svd_dynamics.py logs/svd/pythia-160m --figs figs/svd/pythia-160m
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from postdyn.svd_dynamics import CLASSES  # noqa: E402

INK, MUTED, RULE = "#203342", "#74818A", "#DCE3E6"
CLASS_COLORS = {"kept": "#B9C1C7", "reordered": "#4C78A8", "entered": "#3C8966", "mixed": "#B77544", "new": "#BD596B"}
PARTS = {"down": "MLP $W_{down}$", "ov": "Attention OV"}
KINDS = {"W": "$W_t$", "dW": "$\\Delta W_t$"}
FULL = 5.5      # inches: the text width the figures are drawn for
LINEAR_FROM = 1000      # from this step on the checkpoints are 1000 steps apart
SHARE_SPAN = 4      # the colours of an update-share heat map run from 1/4 to 4 times an even split


def share_norm(groups: int) -> LogNorm:
    """Colours of the update share s on a log scale, white at an even split 1/groups; a share more than
    SHARE_SPAN times off takes the end colour."""
    even = 1 / groups
    return LogNorm(even / SHARE_SPAN, even * SHARE_SPAN)


def share_colorbar(fig: Figure, image: Any, axes: Any, groups: int, shares: np.ndarray, **kwargs: Any) -> None:
    """Colour bar of the share s itself, in percent, ticked at 1/4, 1/2, 1, 2 and 4 times an even split. An end
    gets an arrow when some of the drawn `shares` lie beyond it (they take the end colour)."""
    factors = [1 / 4, 1 / 2, 1, 2, 4]
    ticks = [factor / groups for factor in factors]
    percent = [100 * tick for tick in ticks]
    labels = [(f"{x:.0f}" if x >= 10 else f"{x:.2g}") + (f" = 1/{groups}" if factor == 1 else "") for x, factor in zip(percent, factors)]
    low, high = bool((shares < ticks[0]).any()), bool((shares > ticks[-1]).any())
    extend = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[low, high]
    bar = fig.colorbar(image, ax=axes, ticks=ticks, extend=extend, **kwargs)
    bar.minorticks_off()
    bar.set_ticklabels(labels)
    bar.set_label("Update Share s (%)")
    bar.outline.set_visible(False)


def _style() -> None:
    for font in Path("/usr/share/texmf-dist/fonts/opentype/adobe/sourcesanspro").glob("SourceSansPro-*.otf"):
        font_manager.fontManager.addfont(str(font))
    family = "Source Sans Pro" if any(f.name == "Source Sans Pro" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold", "mathtext.cal": "cmsy10", "mathtext.fallback": "stixsans", "pdf.fonttype": 42,
        "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.5, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.4,
        "ytick.major.width": 0.4, "xtick.direction": "out", "ytick.direction": "out", "axes.axisbelow": True,
        "grid.color": RULE, "grid.linewidth": 0.4,
    })


def excluded_steps(run: str | Path) -> set[int]:
    """Steps listed in <run>/excluded.json: checkpoints that do not belong to the training run."""
    file = Path(run) / "excluded.json"
    return set(json.loads(file.read_text())) if file.is_file() else set()


def load(run: str | Path) -> list[dict[str, Any]]:
    """The records of steps.jsonl in step order, those of the latest final checkpoint only. An excluded step
    (excluded_steps) is left out, and the step after it loses what compares it with the excluded one."""
    records = [json.loads(line) for line in (Path(run) / "steps.jsonl").read_text().splitlines()]
    final, excluded = max(r["final"] for r in records), excluded_steps(run)
    found = []
    for record in sorted((r for r in records if r["final"] == final), key=lambda r: r["step"]):
        if record["step"] in excluded:
            continue
        if record.get("prev") in excluded:
            record = {key: value for key, value in record.items() if key != "shares"}
            record["matrices"] = {
                name: {kind: {k: v for k, v in result.items() if k not in ("overlap_prev", "match")} if isinstance(result, dict) else result
                       for kind, result in entry.items()} for name, entry in record["matrices"].items()}
        found.append(record)
    return found


def layers_of(records: list[dict[str, Any]]) -> int:
    return 1 + max(int(re.match(r"L(\d+)\.", name).group(1)) for name in records[0]["matrices"])  # type: ignore[union-attr]


def per_layer(record: dict[str, Any], part: str, kind: str, key: str, layers: int) -> list[float]:
    """One value per layer: the matrix's own value, or the mean over the heads of the layer; nan if absent."""
    out: list[float] = []
    for layer in range(layers):
        values = [entry[kind][key] for name, entry in record["matrices"].items()
                  if name.startswith(f"L{layer}.") and name.endswith(f".{part}") and key in entry.get(kind, {})]
        out.append(float(np.mean(values)) if values else float("nan"))
    return out


def half_step(steps: list[int], overlaps: list[float], level: float = 0.5) -> float:
    """The first step from which the overlap with the final subspace stays at or above `level`; nan if never."""
    reached = float("nan")
    for step, value in zip(reversed(steps), reversed(overlaps)):
        if not value >= level:
            break
        reached = float(step)
    return reached


def class_shares(records: list[dict[str, Any]], part: str, kind: str, tau: str = "0.5") -> tuple[list[int], np.ndarray]:
    """(steps, array [step, class]) of the share of all top components of `part` in each class."""
    steps, rows = [], []
    for record in records:
        counts = [entry[kind]["match"][tau] for name, entry in record["matrices"].items()
                  if name.endswith(f".{part}") and "match" in entry.get(kind, {})]
        if counts:
            total = np.array([[c[name] for name in CLASSES] for c in counts], dtype=float).sum(0)
            steps.append(record["step"])
            rows.append(total / total.sum())
    return steps, np.array(rows).reshape(len(rows), len(CLASSES))


# The rows of a five-class figure, the same for Pythia (one column) and for chains (one column per stage)
CLASS_ROWS = [(part, kind) for part in PARTS for kind in KINDS]


def class_segments(records: list[dict[str, Any]], part: str, kind: str, tau: str = "0.5") -> np.ndarray:
    """Array [segment, class] for the segments between neighbouring records: the class shares of the later
    record, or nan where it has nothing to compare (no match for this part and kind)."""
    steps, shares = class_shares(records, part, kind, tau)
    segment = {record["step"]: index for index, record in enumerate(records[1:])}
    out = np.full((len(records) - 1, len(CLASSES)), np.nan)
    for step, row in zip(steps, shares):
        out[segment[step]] = row
    return out


def class_blocks(ax: Any, edges: np.ndarray, shares: np.ndarray) -> None:
    """Stacked class shares, one block per segment between neighbouring `edges`; a nan row leaves its segment
    empty. Each class is one filled shape, so no seams show between the blocks."""
    x = np.repeat(edges, 2)[1:-1]      # left and right edge of every segment
    top = np.zeros(len(shares))
    for index, name in enumerate(CLASSES):
        bottom, top = top, top + 100 * shares[:, index]
        ax.fill_between(x, np.repeat(bottom, 2), np.repeat(top, 2), color=CLASS_COLORS[name], linewidth=0)
    ax.set_ylim(0, 100)


def class_labels(fig: Figure, axes: Any) -> None:
    """The y label of each row (which matrix, W_t or dW_t) and the legend of the five classes on top."""
    for ax, (part, kind) in zip(axes, CLASS_ROWS):
        ax.set_ylabel(f"{PARTS[part]}, {KINDS[kind]}\nTop Components (%)", linespacing=0.9, fontsize=7)
    handles = [Patch(color=CLASS_COLORS[name], label=name.capitalize()) for name in CLASSES]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(CLASSES))


def _x(steps: list[int]) -> np.ndarray:
    """Steps on a log axis; step 0 sits at one half."""
    return np.array([max(step, 0.5) for step in steps], dtype=float)


def _step_axis(ax: Any, steps: list[int]) -> None:
    """A log axis of training steps, so the early checkpoints (1, 2, 4, ..., 512) get half of the width."""
    ax.set_xscale("log")
    ticks = {0.5: "0", 1: "1", 10: "10", 100: "100", 1000: "1k", 10000: "10k", 100000: "100k"}
    low, high = max(min(steps), 0.5), max(max(steps), 1)
    shown = [t for t in ticks if low <= t <= high and not (t == 1 and low < 1)]      # "0" and "1" would touch
    ax.set_xticks(shown, [ticks[t] for t in shown])
    ax.minorticks_off()
    ax.set_xlim(low, high)
    if low < LINEAR_FROM < high:
        ax.axvline(LINEAR_FROM, color=MUTED, linewidth=0.5, linestyle=":")
    ax.set_xlabel("Training Step")


def fig_shares(records: list[dict[str, Any]]) -> Figure:
    layers = layers_of(records)
    segments = [r for r in records if "shares" in r and sum(r["shares"]["q"].values()) > 0]
    steps = [r["step"] for r in segments]
    groups = 2 * layers
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.2), layout="constrained", sharey=True)
    image = None
    for ax, (part, title) in zip(axes, {"attn": "(a) Attention", "mlp": "(b) MLP"}.items()):
        grid = np.array([[r["shares"]["share"][f"L{layer}.{part}"] for r in segments] for layer in range(layers)])
        edges = _x([segments[0]["prev"], *steps])
        image = ax.pcolormesh(edges, np.arange(layers + 1) - 0.5, grid, cmap="RdBu_r", norm=share_norm(groups), rasterized=True)
        ax.set_title(title)
        _step_axis(ax, [segments[0]["prev"], *steps])
        ax.set_yticks(range(0, layers, 2 if layers <= 16 else 4))
    axes[0].set_ylabel("Layer")
    drawn = np.array([value for r in segments for value in r["shares"]["share"].values()])
    share_colorbar(fig, image, axes, groups, drawn, shrink=0.9, pad=0.02)
    return fig


def _layer_lines(ax: Any, steps: list[int], values: np.ndarray) -> None:
    layers = values.shape[1]
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.92, layers))
    for layer in range(layers):
        ax.plot(_x(steps), values[:, layer], color=colors[layer], linewidth=0.8)
    ax.grid(axis="y")
    _step_axis(ax, steps)


def fig_overlap(records: list[dict[str, Any]]) -> Figure:
    layers = layers_of(records)
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 3.6), layout="constrained", sharey=True)
    panel = iter("abcd")
    for row, part in zip(axes, PARTS):
        for ax, kind in zip(row, KINDS):
            kept = [r for r in records if not np.isnan(per_layer(r, part, kind, "overlap_prev", layers)).all()]
            values = np.array([per_layer(r, part, kind, "overlap_prev", layers) for r in kept]).reshape(len(kept), layers)
            _layer_lines(ax, [r["step"] for r in kept], values)
            ax.set_title(f"({next(panel)}) {PARTS[part]}, {KINDS[kind]}")
            ax.set_ylim(0, 1.02)
    for ax in axes[0]:
        ax.set_xlabel("")
    for ax in axes[:, 0]:
        ax.set_ylabel("Overlap with Previous\nCheckpoint", linespacing=0.9)
    scalar = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, (layers - 1) / 0.92))
    bar = fig.colorbar(scalar, ax=axes, shrink=0.6, pad=0.02, ticks=range(0, layers, 2), boundaries=np.arange(-0.5, layers))
    bar.set_label("Layer")
    bar.outline.set_visible(False)
    return fig


def _log_steps_y(ax: Any) -> None:
    """A log y axis of training steps, labelled in thousands."""
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    marks = [m for m in (1000, 2000, 5000, 10000, 20000, 50000, 100000) if low <= m <= high]
    ax.set_yticks(marks, [f"{m // 1000}k" for m in marks])
    ax.minorticks_off()


def fig_halfstep(records: list[dict[str, Any]]) -> Figure:
    layers = layers_of(records)
    steps = [r["step"] for r in records]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.0), layout="constrained", sharey=True)
    styles = {"down": ("#007E80", "o"), "ov": ("#B77544", "s")}
    for ax, (kind, label), letter in zip(axes, KINDS.items(), "ab"):
        for part, (color, marker) in styles.items():
            overlaps = np.array([per_layer(r, part, kind, "overlap_final", layers) for r in records])
            reached = [half_step([s for s, v in zip(steps, overlaps[:, layer]) if not np.isnan(v)],
                                 [v for v in overlaps[:, layer] if not np.isnan(v)]) for layer in range(layers)]
            ax.plot(range(layers), reached, color=color, marker=marker, markersize=3, linewidth=0.8, label=PARTS[part])
        _log_steps_y(ax)
        ax.set_title(f"({letter}) {label}")
        ax.set_xlabel("Layer")
        ax.set_xticks(range(0, layers, 2))
        ax.grid(axis="y")
    axes[0].set_ylabel("First Step with Overlap\n≥ 0.5 with Final", linespacing=0.9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    return fig


def fig_classes(records: list[dict[str, Any]], tau: str = "0.5") -> Figure:
    """The five classes per segment, one row per matrix and W_t or dW_t, as plot_update_shares.fig_classes
    draws the stages of a chain; here one column on a log axis of steps."""
    steps = [r["step"] for r in records]
    fig, axes = plt.subplots(len(CLASS_ROWS), 1, figsize=(FULL, 4.4), layout="constrained")
    for ax, (part, kind) in zip(axes, CLASS_ROWS):
        class_blocks(ax, _x(steps), class_segments(records, part, kind, tau))
        _step_axis(ax, steps)
    for ax in axes[:-1]:
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    class_labels(fig, axes)
    return fig


def fig_spectrum(run: str | Path, records: list[dict[str, Any]]) -> Figure:
    """Singular values of W_down at fixed ranks over training, for the first, a middle and the last layer."""
    from safetensors.torch import load_file

    steps = [r["step"] for r in records]
    layers = layers_of(records)
    picks = sorted({0, layers // 2, layers - 1})
    values = {layer: [] for layer in picks}
    for step in steps:
        saved = load_file(str(Path(run) / "steps" / f"step{step}.safetensors"))
        for layer in picks:
            values[layer].append(saved[f"sv/W/L{layer}.down"].numpy())
    rank = values[picks[0]][0].shape[0]
    ranks = [r for r in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if r <= rank]
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.92, len(ranks)))
    fig, axes = plt.subplots(1, len(picks), figsize=(FULL, 2.1), layout="constrained", sharey=True, squeeze=False)
    for ax, layer, letter in zip(axes[0], picks, "abc"):
        curve = np.stack(values[layer])
        for r, color in zip(ranks, colors):
            ax.plot(_x(steps), curve[:, r - 1], color=color, linewidth=0.8, label=str(r))
        ax.set_yscale("log")
        ax.set_title(f"({letter}) Layer {layer}")
        ax.grid(axis="y")
        _step_axis(ax, steps)
    axes[0, 0].set_ylabel("Singular Value of $W_{down}$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(ranks), title="Rank of the Singular Value",
               columnspacing=1.0, handlelength=1.2)
    return fig


FIGURES = {"svd_shares": fig_shares, "svd_overlap": fig_overlap, "svd_halfstep": fig_halfstep, "svd_classes": fig_classes}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="output directory of run_svd_dynamics.py")
    parser.add_argument("--figs", default="figs/svd")
    args = parser.parse_args(argv)
    _style()
    records = load(args.run)
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in {**FIGURES, "svd_spectrum": lambda found: fig_spectrum(args.run, found)}.items():
        fig = draw(records)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(out / f"{name}.pdf", flush=True)


if __name__ == "__main__":
    main()
