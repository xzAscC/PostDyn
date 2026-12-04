"""Figures of the singular-component dynamics (run_svd_dynamics.py), one PDF each.

  svd_shares.pdf         where the update lands: layer x segment, attention and MLP, the share s (white: even split)
  svd_classes.pdf        the five classes of the top components relative to the previous checkpoint
  svd_overlap.pdf        overlap of the top subspace with the previous checkpoint, per layer
  svd_halfstep.pdf       first step from which the overlap with the final subspace stays at or above one half
  svd_spectrum.pdf       singular values of W_down at fixed ranks over training, in three layers
  svd_overlap_final.pdf  overlap of the top write subspace of dW_t with that of the final dW
The figures are those of plot_update_shares.py for chains of checkpoints, drawn as one column on a log axis.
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
sys.path.insert(0, str(ROOT))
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


def row_labels(axes: Any, what: str) -> None:
    """The y label of each row of CLASS_ROWS: which matrix, W_t or dW_t, and what is drawn."""
    for ax, (part, kind) in zip(axes, CLASS_ROWS):
        ax.set_ylabel(f"{PARTS[part]}, {KINDS[kind]}\n{what}", linespacing=0.9, fontsize=7)


def class_labels(fig: Figure, axes: Any) -> None:
    """The y label of each row and the legend of the five classes on top."""
    row_labels(axes, "Top Components (%)")
    handles = [Patch(color=CLASS_COLORS[name], label=name.capitalize()) for name in CLASSES]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(CLASSES))


def _x(steps: list[int]) -> np.ndarray:
    """Steps on a log axis; step 0 sits at one half."""
    return np.array([max(step, 0.5) for step in steps], dtype=float)


def _step_axis(ax: Any, steps: list[int], spacing: bool = True) -> None:
    """A log axis of training steps, so the early checkpoints (1, 2, 4, ..., 512) get half of the width; with
    `spacing`, a dotted line where Pythia's checkpoints change from doubling to every 1000 steps."""
    ax.set_xscale("log")
    ticks = {0.5: "0", 1: "1", 10: "10", 100: "100", 1000: "1k", 10000: "10k", 100000: "100k", 1000000: "1M"}
    low, high = max(min(steps), 0.5), max(max(steps), 1)
    shown = [t for t in ticks if low <= t <= high and not (t == 1 and low < 1)]      # "0" and "1" would touch
    ax.set_xticks(shown, [ticks[t] for t in shown])
    ax.minorticks_off()
    ax.set_xlim(low, high)
    if spacing and low < LINEAR_FROM < high:
        ax.axvline(LINEAR_FROM, color=MUTED, linewidth=0.5, linestyle=":")
    ax.set_xlabel("Training Step")


def _log_steps_y(ax: Any) -> None:
    """A log y axis of training steps, labelled in thousands."""
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    marks = [m for m in (1000, 2000, 5000, 10000, 20000, 50000, 100000) if low <= m <= high]
    ax.set_yticks(marks, [f"{m // 1000}k" for m in marks])
    ax.minorticks_off()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="output directory of run_svd_dynamics.py")
    parser.add_argument("--figs", default="figs/svd")
    args = parser.parse_args(argv)
    # plot_update_shares imports this module, so it is imported here and not at the top
    from scripts import plot_update_shares as chains

    _style()
    records = load(args.run)
    column = [("", records)]
    figures = {"svd_shares": chains.fig_shares([("", chains.segments_of(records))], log=True),
               "svd_classes": chains.fig_classes(column, log=True),
               "svd_overlap": chains.fig_overlap_prev(column, log=True),
               "svd_halfstep": chains.fig_halfstep(column, log=True),
               "svd_spectrum": chains.fig_spectrum([("", records, Path(args.run))], log=True),
               "svd_overlap_final": chains.fig_overlap(column, log=True)}
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(out / f"{name}.pdf", flush=True)


if __name__ == "__main__":
    main()
