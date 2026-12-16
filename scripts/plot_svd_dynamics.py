"""Figures of the singular-component dynamics (run_svd_dynamics.py), one PDF each.

  svd_shares.pdf         where the update lands: layer x segment, attention and MLP, the share s (white: even split)
  svd_classes.pdf        the five classes of the top components relative to the previous checkpoint;
                         svd_classes-lin-t0.3-p0.25.pdf and the like: the same on a linear step axis (-lin) or
                         with other thresholds tau on c_ij and p on p_j (class_variant)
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
import copy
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
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from postdyn.svd_dynamics import CLASSES, TAUS  # noqa: E402

INK, MUTED, RULE = "#203342", "#74818A", "#DCE3E6"
CLASS_COLORS = {"kept": "#B9C1C7", "reordered": "#4C78A8", "entered": "#3C8966", "mixed": "#B77544", "new": "#BD596B"}
PARTS = {"down": "MLP $W_{down}$", "ov": "Attention OV"}
KINDS = {"W": "$W_t$", "dW": "$\\Delta W_t$"}
FULL = 5.5      # inches: the text width the figures are drawn for
LINEAR_FROM = 1000      # from this step on the checkpoints are 1000 steps apart
PYTHIA_TOKENS = 1024 * 2048      # tokens per step: Pythia's batch of 1024 sequences of 2048 tokens
SHARE_SPAN = 4      # the colours of an update-share heat map run from 1/4 to 4 times an even split
RUN_INSIDE = 0.5      # the threshold on p_j of the class counts a run writes (match_components)
INSIDES = (0.25, 0.5, 0.7)      # thresholds on p_j the five classes are drawn with (0.25: |proj| of 1/2)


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
    """Steps listed in <run>/excluded.json: checkpoints that do not belong to the training run, or whose loss is far
    off that of the checkpoints around them (OLMo 2 13B)."""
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


def rethreshold(records: list[dict[str, Any]], run: str | Path, inside: float) -> list[dict[str, Any]]:
    """The records with the mixed and new counts of every match redone for the threshold `inside` on p_j, from
    the best c_ij ("similarity") and p_j of each component in <run>/steps/step<N>.safetensors. A component has
    no partner at tau when its best c_ij is at most tau: exact for tau >= 0.5, where matches are one to one.
    Below that, the assignment leaves a few more without one (under 1% of the components in our runs); those
    keep their class of the run's own threshold."""
    from safetensors import safe_open

    out = []
    for record in records:
        record = copy.deepcopy(record)
        found = [(f"match/{kind}/{name}", entry[kind]["match"]) for name, entry in record["matrices"].items()
                 for kind in KINDS if "match" in entry.get(kind, {})]
        if found:
            with safe_open(str(Path(run) / "steps" / f"step{record['step']}.safetensors"), "np") as saved:
                for key, match in found:
                    best, p = saved.get_tensor(f"{key}/similarity"), saved.get_tensor(f"{key}/inside")
                    for tau, counts in match.items():
                        free = best <= float(tau)
                        unmatched = counts["mixed"] + counts["new"]
                        lost = counts["mixed"] - int((free & (p >= RUN_INSIDE)).sum())      # 0 for tau >= 0.5
                        counts["mixed"] = int((free & (p >= inside)).sum()) + lost
                        counts["new"] = unmatched - counts["mixed"]
        out.append(record)
    return out


def class_variant(tau: str, inside: float, linear: bool = False) -> str:
    """Suffix of a five-class figure's file name: -lin for a linear step axis, -t<tau>-p<inside> for thresholds
    other than the run's own (0.5 and 0.5)."""
    thresholds = "" if float(tau) == 0.5 and inside == RUN_INSIDE else f"-t{tau}-p{inside:g}"
    return ("-lin" if linear else "") + thresholds


# The rows of a five-class figure, the same for Pythia (one column) and for chains (one column per stage); the
# W_t rows alone make the "-wt" figures (what the classes of dW_t mean is not settled yet)
CLASS_ROWS = [(part, kind) for part in PARTS for kind in KINDS]
W_ROWS = [(part, kind) for part, kind in CLASS_ROWS if kind == "W"]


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


def row_labels(axes: Any, what: str, rows: list[tuple[str, str]] = CLASS_ROWS) -> None:
    """The y label of each row of `rows`: which matrix, W_t or dW_t, and what is drawn."""
    for ax, (part, kind) in zip(axes, rows):
        ax.set_ylabel(f"{PARTS[part]}, {KINDS[kind]}\n{what}", linespacing=0.9, fontsize=7)


def class_labels(fig: Figure, axes: Any, rows: list[tuple[str, str]] = CLASS_ROWS) -> None:
    """The y label of each row and the legend of the five classes on top."""
    row_labels(axes, "Top Components (%)", rows)
    handles = [Patch(color=CLASS_COLORS[name], label=name.capitalize()) for name in CLASSES]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(CLASSES))


def _x(steps: list[int]) -> np.ndarray:
    """Steps on a log axis; step 0 sits at one half."""
    return np.array([max(step, 0.5) for step in steps], dtype=float)


def token_label(tokens: float) -> str:
    """2.1M, 1B, 42B, 1.3T."""
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if tokens >= size:
            value = tokens / size
            return f"{value:.2g}{unit}" if value < 10 else f"{value:.0f}{unit}"
    return f"{tokens:.0f}"


def _step_axis(ax: Any, steps: list[int], spacing: bool = True, tokens: int | None = None) -> None:
    """A log axis of training steps, so the early checkpoints (1, 2, 4, ..., 512) get half of the width; with
    `spacing`, a dotted line where Pythia's checkpoints change from doubling to every 1000 steps. With `tokens`
    (per step), the ticks name the tokens seen, at powers of ten."""
    ax.set_xscale("log")
    ticks = {0.5: "0", 1: "1", 10: "10", 100: "100", 1000: "1k", 10000: "10k", 100000: "100k", 1000000: "1M"}
    if tokens:
        ticks = {0.5: "0"} | {10**power / tokens: token_label(10**power) for power in range(7, 14)}
    low, high = max(min(steps), 0.5), max(max(steps), 1)
    shown = [t for t in ticks if low <= t <= high and not (t == 1 and low < 1)]      # "0" and "1" would touch
    ax.set_xticks(shown, [ticks[t] for t in shown])
    ax.minorticks_off()
    ax.set_xlim(low, high)
    if spacing and low < LINEAR_FROM < high:
        ax.axvline(LINEAR_FROM, color=MUTED, linewidth=0.5, linestyle=":")
    ax.set_xlabel("Training Tokens" if tokens else "Training Step")


def _linear_step_axis(ax: Any, steps: list[int], tokens: int | None = None, bins: int = 8) -> None:
    """A linear axis of training steps: Pythia's checkpoints every 1000 steps take nearly all of the width.
    With `tokens` (per step), the ticks name the tokens seen; at most `bins` intervals between ticks."""
    ax.set_xscale("linear")
    ax.set_xlim(0, max(steps))
    if tokens:
        marks = [m for m in MaxNLocator(nbins=bins, steps=[1, 2, 5, 10]).tick_values(0, max(steps) * tokens)
                 if m <= max(steps) * tokens]
        ax.set_xticks([m / tokens for m in marks], [token_label(m) if m else "0" for m in marks])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=bins, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
    ax.set_xlabel("Training Tokens" if tokens else "Training Step")


def _log_steps_y(ax: Any, tokens: int | None = None) -> None:
    """A log y axis of training steps, labelled in thousands, or in the tokens seen given `tokens` per step."""
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    if tokens:
        seen = [m for m in (1e9, 2e9, 5e9, 1e10, 2e10, 5e10, 1e11, 2e11, 5e11) if low <= m / tokens <= high]
        ax.set_yticks([m / tokens for m in seen], [token_label(m) for m in seen])
    else:
        marks = [m for m in (1000, 2000, 5000, 10000, 20000, 50000, 100000) if low <= m <= high]
        ax.set_yticks(marks, [f"{m // 1000}k" for m in marks])
    ax.minorticks_off()


def save(fig: Figure, out: Path, name: str) -> None:
    """Write `fig` to <out>/<name>.pdf and close it."""
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(out / f"{name}.pdf", flush=True)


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
    tokens = {"": PYTHIA_TOKENS}
    figures = {"svd_shares": chains.fig_shares([("", chains.segments_of(records))], log=True, tokens=tokens),
               "svd_classes": chains.fig_classes(column, log=True, tokens=tokens),
               "svd_classes-wt": chains.fig_classes(column, log=True, tokens=tokens, rows=W_ROWS),
               "svd_overlap": chains.fig_overlap_prev(column, log=True, tokens=tokens),
               "svd_halfstep": chains.fig_halfstep(column, log=True, tokens=tokens),
               "svd_spectrum": chains.fig_spectrum([("", records, Path(args.run))], log=True, tokens=tokens),
               "svd_overlap_final": chains.fig_overlap(column, log=True, tokens=tokens)}
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        save(fig, out, name)
    for inside in INSIDES:      # the five classes with other thresholds, and on a linear step axis
        redone = [("", rethreshold(records, args.run, inside))]
        for tau in TAUS:
            for linear in (False, True):
                if variant := class_variant(str(tau), inside, linear):
                    for name, rows in (("svd_classes", CLASS_ROWS), ("svd_classes-wt", W_ROWS)):
                        save(chains.fig_classes(redone, str(tau), log=True, linear=linear, tokens=tokens, rows=rows),
                             out, name + variant)


if __name__ == "__main__":
    main()
