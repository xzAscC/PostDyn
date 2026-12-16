"""The attention's part of the update of the Pythia sizes (as in svd_families of plot_svd_sizes.py) on two x axes:
the training tokens, and the training tokens per parameter. Each panel gives the mean Pearson r between the sizes
aligned on its axis (mean_aligned_r, as for the OLMo stages): if the sizes changed alike per parameter, the curves
would line up better on the second axis than on the first.

  pythia-tokens_per_param.svg     every size given
  pythia-tokens_per_param-1b.svg  the sizes from 1b on

With --downstream, the attention's part on top of the loss and the downstream tasks of plot_downstream_evals.py
(in the rows of LAYOUT), one line per size that has records, from step 1, on one x axis per figure; each panel
gives r-bar over the pairs of sizes that share enough of the per-parameter axis, on either axis (panel_rs), and the
first row marks each size's loss knee (loss_knee):

  pythia-sizes-attention-downstream.svg            by training tokens
  pythia-sizes-attention-downstream-per_param.svg  by training tokens per parameter

With --olmo, per family of OLMO (OLMo 2, OLMo 3; families are drawn apart):

  <family>-tokens_per_param.svg  the attention's part by tokens, tokens per parameter and step (a family of two
                                 models or more)
  <family>-circuits.svg          one row per model: each circuit's part of the update per weight, without what
                                 only rescales a matrix (circuit_shares, scale_free), and how far its top subspaces
                                 turn per segment (subspace_turn)

With --circuits, the update split into the four circuits of CIRCUITS, one panel per size by training tokens, the
loss knee dotted (loss_knee, from --loss):

  pythia-sizes-circuits.svg       each circuit's part of the update per weight (circuit_shares)
  pythia-sizes-circuits-turn.svg  how far each circuit's top subspace turns in 1000 steps (subspace_turn)

  uv run python scripts/plot_tokens_per_param.py logs/pass/pythia-14m-pass ... logs/pass/pythia-12b-pass \\
      --figs figs/svd/sizes [--downstream results/downstream --loss logs/pass] [--olmo logs/pass] [--circuits]
The runs are named by their folder (logs/pass/pythia-1b-pass is 1b).
"""

from __future__ import annotations

import argparse
import json
import itertools
import math
import sys
from collections import Counter
from collections.abc import Callable
from typing import Any, Literal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import plot_svd_dynamics as dynamics  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, PYTHIA_TOKENS, _style, token_label  # noqa: E402
from scripts.plot_downstream_evals import PANELS  # noqa: E402
from scripts.plot_downstream_evals import series as downstream_series  # noqa: E402
from scripts.plot_pass_metrics import COLORS as KIND_COLORS, _log_y, kind_of  # noqa: E402
from postdyn.persistence import read_jsonl  # noqa: E402
from scripts.plot_svd_sizes import Series, aligned_r, attention_part, mean_aligned_r  # noqa: E402

# (all parameters, parameters outside the input and output embeddings) of each size, from its config.json: per
# layer 12 d^2 + 13 d (QKV, attention output, MLP in and out, two layer norms, with biases), a final layer norm of
# 2 d, and two untied embeddings of vocab x d
PARAMS = {
    "14m": (14_067_712, 1_189_888),
    "31m": (30_494_720, 4_739_072),
    "70m": (70_426_624, 18_915_328),
    "160m": (162_322_944, 85_056_000),
    "410m": (405_334_016, 302_311_424),
    "1b": (1_011_781_632, 805_736_448),
    "1.4b": (1_414_647_808, 1_208_602_624),
    "2.8b": (2_775_208_960, 2_517_652_480),
    "6.9b": (6_857_302_016, 6_444_163_072),
    "12b": (11_846_072_320, 11_327_027_200),
}
# OLMo's first pretraining stage: run folder of run_checkpoint_pass.py, training tokens per step (the chains files),
# all parameters (safetensors metadata on the Hub). OLMo 2 7B, 13B and 32B have a run only at the 30 checkpoints of
# their downstream evaluations (configs/olmo_evals.json), so one segment spans 1000 steps early and up to 210000 late.
OLMO = {
    "OLMo 2 1B": ("olmo2-1b-dense-stage1", 2_097_152, 1_484_916_736),
    "OLMo 2 7B": ("olmo2-7b-evals-stage1", 4_194_304, 7_298_617_344),
    "OLMo 2 13B": ("olmo2-13b-evals-stage1", 8_388_608, 13_716_198_400),
    "OLMo 2 32B": ("olmo2-32b-evals-stage1", 8_388_608, 32_234_279_936),
    "OLMo 3 7B": ("olmo3-7b-dense-stage1", 4_194_304, 7_298_011_136),
    "OLMo 3 32B": ("olmo3-32b-dense-stage1", 8_388_608, 32_233_522_176),
}
# one colour per size, the same in both families (7B and 32B), from the ramp the Pythia sizes use
SIZE_COLOR = dict(zip(("1B", "7B", "13B", "32B"), plt.get_cmap("plasma")(np.linspace(0, 0.82, 4))))
OLMO_COLOR = {name: SIZE_COLOR[name.rsplit(" ", 1)[1]] for name in OLMO}
# the panels of plot_downstream_evals.py, row by row: the loss and the five tasks that rise without oscillating; then
# the two perplexities and the four tasks that oscillate or stay near chance. MARKED panels show the loss knee.
LAYOUT = [
    [("loss", "loss"), ("lambada_openai", "acc"), ("piqa", "acc"), ("arc_easy", "acc"), ("sciq", "acc"), ("blimp", "acc")],
    [("lambada_openai", "perplexity"), ("wikitext", "word_perplexity"), ("winogrande", "acc"), ("wsc", "acc"),
     ("arc_challenge", "acc"), ("logiqa", "acc")],
]
TITLES = {(task, metric): title for task, metric, title in PANELS}
MARKED = {*LAYOUT[0], ("lambada_openai", "perplexity"), ("wikitext", "word_perplexity")}
KNEE_GRID = 400      # points of the uniform log-step grid on which loss_knee looks for the knee
FROM = "1b"      # the second figure starts at this size
CHINCHILLA = 20     # compute-optimal training tokens per parameter (all parameters), Hoffmann et al. 2203.15556
# the circuits of Elhage et al. (2021): where a head reads (QK) and what it moves (OV), what an MLP reads and writes
CIRCUITS = {"Q": "QK", "K": "QK", "V": "OV", "O": "OV", "Gate": "MLP read", "Up": "MLP read", "Down": "MLP write"}
# OLMo 2 and 3 normalize q and k (RMSNorm over the whole projection) and the output of each sublayer, so scaling one
# of these matrices as a whole leaves the model's output unchanged (not W_gate: SiLU follows it)
SCALE_FREE = {"Q", "K", "V", "O", "Up", "Down"}
CIRCUIT_COLOR = {"QK": KIND_COLORS["K"], "OV": KIND_COLORS["O"], "MLP read": KIND_COLORS["Up"],
                 "MLP write": KIND_COLORS["Down"]}
# weights of each circuit in a Pythia layer, in d^2: W_Q, W_K, W_V, W_O are d x d, W_up and W_down d x 4d (for the
# runs whose records give no shapes: circuit_weights)
PYTHIA_WEIGHTS = {"QK": 2, "OV": 2, "MLP read": 4, "MLP write": 4}
SUBSPACES = {"OV": "ov", "MLP read": "up", "MLP write": "down"}      # the circuits run_svd_dynamics can measure
MIN_SHARED = 5      # points of each of two curves inside the x range they share, for their r to count
# the colors of svd_families given all ten sizes
COLOR = dict(zip(PARAMS, plt.get_cmap("plasma")(np.linspace(0, 0.82, len(PARAMS)))))
AXIS = {False: ("Training Tokens", token_label), True: ("Training Tokens per Parameter", lambda x: f"{x:g}")}


def on_axis(curves: dict[str, Series], per_param: bool, embeddings: bool = True) -> list[Series]:
    """The curves (steps, attention's part) with x in training tokens, or in training tokens per parameter (all
    parameters, or with `embeddings` False those outside the embeddings)."""
    found = []
    for size, (steps, part) in curves.items():
        tokens = np.asarray(steps, dtype=float) * PYTHIA_TOKENS
        found.append((list(tokens / PARAMS[size][0 if embeddings else 1] if per_param else tokens), part))
    return found


def signed(r: float) -> str:
    """r to two places, with a minus sign rather than a hyphen."""
    return f"{r:.2f}".replace("-", "\N{MINUS SIGN}")


def _decade_ticks(ax: plt.Axes, label: Callable[[float], str], axis: Literal["x", "y"] = "x",
                  most: int | None = None) -> None:
    """Ticks at the powers of ten in view, all labelled, or every second (third, ...) one if more than `most` would
    be; call after the limits are set."""
    low, high = np.log10(getattr(ax, f"get_{axis}lim")())
    decades = range(int(np.ceil(low)), int(np.floor(high)) + 1)
    stride = -(-len(decades) // most) if most else 1
    which = getattr(ax, f"{axis}axis")
    which.set_major_locator(FixedLocator([10.0**k for k in decades]))
    which.set_minor_locator(NullLocator())
    which.set_major_formatter(FuncFormatter(lambda v, _: label(v) if round(np.log10(v)) % stride == 0 else ""))


def figure(curves: dict[str, Series]) -> Figure:
    """Two panels, one line per size: by training tokens and by training tokens per parameter (all parameters)."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), layout="constrained", sharey=True)
    for ax, per_param in zip(axes, (False, True)):
        series = on_axis(curves, per_param)
        for size, (x, part) in zip(curves, series):
            ax.plot(x, 100 * np.array(part), color=COLOR[size], linewidth=0.9, label=size)
        ax.set_xscale("log")
        ax.set_xlim(min(min(x) for x, _ in series), max(max(x) for x, _ in series))
        title, label = AXIS[per_param]
        _decade_ticks(ax, label)
        ax.set_xlabel(title)
        ax.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")      # an even split
        ax.grid(axis="y")
        ax.text(0.98, 1.02, rf"$\bar{{r}}$ = {signed(mean_aligned_r(series))}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6.5, color=MUTED)
    axes[0].set_ylabel("Attention's Part (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=len(names), handlelength=1.2, columnspacing=0.9)
    return fig


def shared_pairs(curves: list[Series]) -> list[tuple[int, int]]:
    """The pairs (i, j) of curves with MIN_SHARED points each inside the x range they share: on the per-parameter
    axis the sizes far apart share none."""
    pairs = []
    for (i, a), (j, b) in itertools.combinations(enumerate(curves), 2):
        low, high = max(min(a[0]), min(b[0])), min(max(a[0]), max(b[0]))
        if min(sum(low <= x <= high for x in c[0]) for c in (a, b)) >= MIN_SHARED:
            pairs.append((i, j))
    return pairs


def pair_rs(curves: list[Series], pairs: list[tuple[int, int]]) -> list[float]:
    """aligned_r of the given pairs, NaN where a curve is flat there (WSC)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return [aligned_r(curves[i], curves[j]) for i, j in pairs]


def panel_rs(found: dict[str, dict[tuple[str, str], Series]], task: str, metric: str, per_param: bool) -> list[float]:
    """aligned_r between the sizes in one panel on one axis, over the same pairs on both axes: those that share
    enough of the per-parameter axis (shared_pairs) and have an r on both, so that the two figures compare like
    with like. Perplexities are compared in log, as drawn: they span up to six decades."""
    curves = {size: panels[task, metric] for size, panels in found.items()}
    if metric.endswith("perplexity"):
        curves = {size: (steps, list(np.log10(values))) for size, (steps, values) in curves.items()}
    pairs = shared_pairs(on_axis(curves, True))
    rs = {axis: pair_rs(on_axis(curves, axis), pairs) for axis in (False, True)}
    return [r for r, other in zip(rs[per_param], rs[not per_param]) if np.isfinite(r) and np.isfinite(other)]


def same_steps(panels: dict[tuple[str, str], Series]) -> dict[tuple[str, str], Series]:
    """Every panel of one size at the steps all its panels have: the loss has steps the tasks were not run at."""
    common = set.intersection(*(set(steps) for steps, _ in panels.values()))
    return {key: ([s for s in steps if s in common], [v for s, v in zip(steps, values) if s in common])
            for key, (steps, values) in panels.items()}


def loss_knee(steps: list[int], losses: list[float]) -> int:
    """The checkpoint where the fast drop of the loss ends (the knee of Kneedle, Satopaa et al. 2011): on a uniform
    grid of log step, from the steepest point to the last one, the point farthest below the chord between the two,
    taken to the nearest checkpoint. On the grid the dense late checkpoints cannot pose as the steepest drop. A loss
    that does not drop after its steepest point (flat, or rising) has no knee to find: the last checkpoint."""
    x, y = np.log10(np.asarray(steps, dtype=float)), np.asarray(losses, dtype=float)
    grid = np.linspace(x[0], x[-1], KNEE_GRID)
    on_grid = np.interp(grid, x, y)
    start = int(np.argmax(-np.gradient(on_grid, grid)[:-1]))      # the chord needs a point after the start
    if on_grid[start] <= on_grid[-1]:
        return steps[-1]
    across = (grid[start:] - grid[start]) / (grid[-1] - grid[start])
    down = (on_grid[start:] - on_grid[-1]) / (on_grid[start] - on_grid[-1])
    knee = grid[start + int(np.argmax((1 - across) - down))]
    return steps[int(np.argmin(np.abs(x - knee)))]


def pass_loss(loss: Path, size: str) -> Series:
    """(steps, losses) on the pretraining data from <loss>/pythia-<size>-pass/loss.jsonl, from step 1 on, without
    the records marked excluded."""
    records = read_jsonl(loss / f"pythia-{size}-pass" / "loss.jsonl")      # none if the size has no loss
    kept = sorted((r["step"], r["pre"]["loss"]) for r in records if r["step"] >= 1 and not r.get("excluded"))
    return [step for step, _ in kept], [value for _, value in kept]


def loss_knees(loss: Path, sizes: list[str]) -> dict[str, int]:
    """loss_knee of each size that has a loss in <loss> (pass_loss), from its whole loss."""
    found = {size: pass_loss(loss, size) for size in sizes}
    return {size: loss_knee(*series) for size, series in found.items() if len(series[0]) > 1}


def nearest(steps: list[int], step: int) -> int:
    """The index of the step closest to `step` on a log axis."""
    return int(np.argmin(np.abs(np.log10(steps) - np.log10(step))))


def knee_label(x: float) -> str:
    """Tokens per parameter at the knee, to two or three figures."""
    return f"{x:,.0f}" if x >= 10 else f"{x:.1f}"


def figure_downstream(found: dict[str, dict[tuple[str, str], Series]], per_param: bool,
                      attention: dict[str, Series], knees: dict[str, int]) -> Figure:
    """A full-width panel of the attention's part (attention: size -> attention_part) over the panels of LAYOUT,
    one line per size (found: size -> its series()), by training tokens or by training tokens per parameter. The
    attention's part and the MARKED panels show a dot at each size's loss knee (knees: size -> step, at the
    nearest checkpoint a curve has); the loss panel lists where the knees fall. Each panel gives r-bar and, in
    brackets, its number of pairs (panel_rs; all pairs on top)."""
    rows, columns = len(LAYOUT), len(LAYOUT[0])
    fig = plt.figure(figsize=(FULL * 1.6, FULL * 1.0), layout="constrained")
    grid = fig.add_gridspec(rows + 1, columns, height_ratios=[1.2] + [1] * rows)
    top = fig.add_subplot(grid[0, :])
    axes = np.array([[fig.add_subplot(grid[1 + i, j], sharex=top) for j in range(columns)] for i in range(rows)])
    for ax in axes[:-1].flat:
        ax.tick_params(labelbottom=False)
    series = on_axis(attention, per_param)
    for size, (x, part) in zip(attention, series):
        top.plot(x, 100 * np.array(part), color=COLOR[size], linewidth=0.9, label=size)
        if size in knees:
            i = nearest(attention[size][0], knees[size])
            top.plot(x[i], 100 * part[i], "o", ms=2.6, color=COLOR[size], zorder=3)
    top.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")      # an even split
    top.set_title("Attention's Part of the Update (%)")
    top.text(1.0, 1.0, rf"$\bar{{r}}$ = {signed(mean_aligned_r(series))} ({len(series) * (len(series) - 1) // 2})",
             transform=top.transAxes, ha="right", va="bottom", fontsize=6.5, color=MUTED)
    top.grid(axis="y")
    xs = [v for x, _ in series for v in x]
    title_x, label = AXIS[per_param]
    for row, ax_row in zip(LAYOUT, axes):
        for (task, metric), ax in zip(row, ax_row):
            series = on_axis({size: panels[task, metric] for size, panels in found.items()}, per_param)
            for size, (x, y) in zip(found, series):
                ax.plot(x, y, color=COLOR[size], linewidth=0.7, label=size)
                xs += x
                if (task, metric) in MARKED and size in knees:      # the knee of this size's loss
                    i = nearest(found[size][task, metric][0], knees[size])
                    ax.plot(x[i], y[i], "o", ms=2.2, color=COLOR[size], zorder=3)
            if metric.endswith("perplexity"):
                _log_y(ax)      # the small sizes' perplexity is many times the large ones'
                low, high = ax.get_ylim()
                if high / low > 1e3:      # from step 1 the perplexities span six decades: label the decades alone
                    _decade_ticks(ax, lambda y: rf"$10^{{{round(np.log10(y))}}}$", axis="y")
            else:
                ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_title(TITLES[task, metric], pad=9)      # r-bar goes under it: a sixth of the width is narrow
            rs = panel_rs(found, task, metric, per_param)
            ax.text(0.0, 1.01, rf"$\bar{{r}}$ = {signed(np.mean(rs))} ({len(rs)})" if rs else "no pair",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color=MUTED)
            ax.grid(axis="y")
    loss_ax = axes[0, 0]
    # the knees, listed at the lower left, which the curves leave empty on either axis
    listed = [size for size in found if size in knees]
    for k, size in enumerate(listed):
        tokens = knees[size] * PYTHIA_TOKENS
        at = knee_label(tokens / PARAMS[size][0]) if per_param else token_label(tokens)
        loss_ax.text(0.03, 0.03 + 0.075 * k, f"{size} {at}", transform=loss_ax.transAxes, ha="left", va="bottom",
                     fontsize=5.5, color=COLOR[size])
    loss_ax.text(0.03, 0.03 + 0.075 * len(listed), "knee at", transform=loss_ax.transAxes, ha="left", va="bottom",
                 fontsize=5.5, color=MUTED)
    if per_param:      # where a compute-optimal run of each size would stop
        for ax in [top, *axes.flat]:
            ax.axvline(CHINCHILLA, color=MUTED, linewidth=0.6, linestyle=":")
        top.text(CHINCHILLA * 1.15, 0.97, f"{CHINCHILLA} (Chinchilla)", transform=top.get_xaxis_transform(),
                 ha="left", va="top", fontsize=6, color=MUTED)
    top.set_xscale("log")      # shared by every panel
    top.set_xlim(min(xs), max(xs))
    _decade_ticks(top, label, most=3)      # a sixth of the width: the eight decades per parameter crowd
    fig.supxlabel(title_x, fontsize=plt.rcParams["axes.labelsize"])
    handles, names = top.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=len(names), handlelength=1.2, columnspacing=0.9)
    return fig


def circuit_weights(records: list[dict[str, Any]]) -> dict[str, float]:
    """The weights of each circuit, from the shapes of its matrices (some records give them); PYTHIA_WEIGHTS, Pythia's
    ratio, if a matrix has no shape in any record."""
    shapes = {name: entry["shape"] for record in records for name, entry in record["matrices"].items()
              if "shape" in entry}
    names = {name for record in records for name in record["matrices"] if CIRCUITS.get(kind_of(name))}
    if not names or not names <= shapes.keys():
        return PYTHIA_WEIGHTS
    counts = dict.fromkeys(PYTHIA_WEIGHTS, 0.0)
    for name in names:
        counts[CIRCUITS[kind_of(name)]] += math.prod(shapes[name])
    return counts


def kept_records(run: Path) -> list[dict[str, Any]]:
    """The records of <run>/weights.jsonl in step order, without an excluded step (excluded.json, or a record marked
    "excluded") nor the record after it, whose segment starts there (dynamics.load keeps that record and drops only
    what compares it with the excluded step)."""
    found = read_jsonl(run / "weights.jsonl")
    excluded = dynamics.excluded_steps(run) | {r["step"] for r in found if r.get("excluded")}
    return sorted((r for r in found if r["step"] not in excluded and r.get("prev") not in excluded),
                  key=lambda r: r["step"])


def circuit_shares(run: Path, scale_free: bool = False) -> tuple[list[int], dict[str, np.ndarray]]:
    """Each circuit's part (%) of the update D_t = W_t - W_{t-1}, as the attention's part: per weight,
    q_c = sum of ||D_t||^2 over its matrices / its weights (circuit_weights), divided by sum_c q_c; an even split
    is 25%. With scale_free, the matrices of SCALE_FREE count only the part of D_t orthogonal to W_{t-1},
    ||D_t||^2 - <D_t, W_{t-1}>^2 / ||W_{t-1}||^2: the rest only rescales them (OLMo). From weights.jsonl; a record
    without D_t (step 0), an excluded step (excluded.json, or marked "excluded") and the segment after it are left
    out."""
    records = kept_records(run)
    weights = circuit_weights(records)
    steps, parts = [], {circuit: [] for circuit in PYTHIA_WEIGHTS}
    for record in records:
        found = dict.fromkeys(PYTHIA_WEIGHTS, 0.0)
        for name, entry in record["matrices"].items():
            kind = kind_of(name)
            if "d" in entry and (circuit := CIRCUITS.get(kind)):
                rescale = entry["d_w1"] ** 2 / entry["w1"] if scale_free and kind in SCALE_FREE else 0.0
                found[circuit] += entry["d"] - rescale
        q = {circuit: found[circuit] / weights[circuit] for circuit in found}
        if (total := sum(q.values())) > 0:
            steps.append(record["step"])
            for circuit, value in q.items():
                parts[circuit].append(100 * value / total)
    return steps, {circuit: np.array(values) for circuit, values in parts.items()}


def segment_span(records: list[dict[str, Any]]) -> int:
    """The most common number of steps between a checkpoint and the one before it (0 if none says)."""
    spans = Counter(record["step"] - record["prev"] for record in records if "prev" in record)
    return spans.most_common(1)[0][0] if spans else 0


def subspace_turn(run: Path) -> tuple[list[int], dict[str, np.ndarray]]:
    """1 - the overlap of each circuit's top subspace with that of the checkpoint before (overlap_prev of
    run_svd_dynamics, mean over the layers, and over the heads for OV); only for the segments of the run's most
    common length (segment_span: 1000 steps in Pythia), so that every value spans the same number of steps. The
    circuits steps.jsonl measures: never QK; OLMo has no MLP read."""
    records = dynamics.load(run)
    span = segment_span(records)
    steps, turns = [], {circuit: [] for circuit in SUBSPACES}
    for record in records:
        found = {circuit: [entry["W"]["overlap_prev"] for name, entry in record["matrices"].items()
                           if name.endswith(f".{kind}") and "overlap_prev" in entry.get("W", {})]
                 for circuit, kind in SUBSPACES.items()}
        if record["step"] - record.get("prev", record["step"]) == span and any(found.values()):
            steps.append(record["step"])
            for circuit, values in found.items():
                turns[circuit].append(1 - float(np.mean(values)) if values else math.nan)
    return steps, {circuit: np.array(values) for circuit, values in turns.items()
                   if values and not np.all(np.isnan(values))}


def _circuit_lines(ax: plt.Axes, x: np.ndarray, values: dict[str, np.ndarray], even: float | None) -> None:
    for circuit, y in values.items():
        ax.plot(x, y, color=CIRCUIT_COLOR[circuit], linewidth=0.8, label=circuit)
    if even is not None:
        ax.axhline(even, color=MUTED, linewidth=0.5, linestyle="--")
    ax.grid(axis="y")


def figure_circuits(curves: dict[str, tuple[list[int], dict[str, np.ndarray]]], knees: dict[str, int],
                    ylabel: str, even: float | None = None) -> Figure:
    """One panel per size (curves: size -> circuit_shares or subspace_turn), one line per circuit, by training
    tokens, the size's loss knee dotted; `even` dashed if given, the y axis in log if not."""
    sizes = list(curves)
    columns = -(-len(sizes) // 2)
    fig, axes = plt.subplots(2, columns, figsize=(FULL * 1.6, FULL * 0.62), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    xs = []
    for ax, size in zip(axes.flat, sizes):
        steps, values = curves[size]
        x = np.array(steps) * PYTHIA_TOKENS
        xs += list(x)
        _circuit_lines(ax, x, values, even)
        if size in knees:
            ax.axvline(knees[size] * PYTHIA_TOKENS, color=MUTED, linewidth=0.6, linestyle=":")
            xs.append(knees[size] * PYTHIA_TOKENS)      # in view even where the curves start later (the turn)
        ax.set_title(size)
    for ax in axes.flat[len(sizes):]:
        ax.set_visible(False)
    first = axes[0, 0]
    if even is None:
        _log_y(first)
    first.set_xscale("log")      # shared by every panel
    first.set_xlim(min(xs) / 1.3, max(xs))      # a margin: a knee at the first point would hide under the spine
    _decade_ticks(first, token_label, most=3)
    fig.supxlabel("Training Tokens", fontsize=plt.rcParams["axes.labelsize"])
    fig.supylabel(ylabel, fontsize=plt.rcParams["axes.labelsize"])
    handles, names = first.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=len(names), handlelength=1.2)
    return fig


def olmo_curves(logs: Path) -> dict[str, Series]:
    """The attention's part of each OLMo model in OLMO, read from <logs>/<run>/shares.jsonl, by step; as
    circuit_shares, without an excluded step (excluded.json, or a record marked "excluded") or the segment from one."""
    found = {}
    for name, (run, _, _) in OLMO.items():
        records = [json.loads(line) for line in (logs / run / "shares.jsonl").read_text().splitlines()]
        excluded = dynamics.excluded_steps(logs / run) | {r["step"] for r in records if r.get("excluded")}
        kept = [r for r in records if r["step"] not in excluded and r.get("prev") not in excluded]
        found[name] = attention_part(sorted(kept, key=lambda r: r["step"]))
    return found


def figure_olmo(curves: dict[str, Series]) -> Figure:
    """Three panels, one line per OLMo model: by training tokens, by training tokens per parameter, by step. The
    models differ in tokens per step, so unlike Pythia the three axes tell tokens and steps apart."""
    fig, axes = plt.subplots(1, 3, figsize=(FULL * 1.45, 2.3), layout="constrained", sharey=True)
    axis_of = {"Training Tokens": lambda s, t, n: s * t, "Training Tokens per Parameter": lambda s, t, n: s * t / n,
               "Step": lambda s, t, n: s}
    for ax, (title, to_x) in zip(axes, axis_of.items()):
        series = []
        for name, (steps, part) in curves.items():
            _, per_step, params = OLMO[name]
            series.append(([to_x(s, per_step, params) for s in steps], part))
            ax.plot(series[-1][0], 100 * np.array(part), color=OLMO_COLOR[name], linewidth=0.8, marker="o", ms=1.2,
                    label=name)
        ax.set_xscale("log")
        ax.set_xlabel(title)
        ax.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")
        ax.grid(axis="y")
        ax.text(0.98, 1.02, rf"$\bar{{r}}$ = {signed(mean_aligned_r(series))}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6.5, color=MUTED)
    axes[0].set_ylabel("Attention's Part (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=len(names), handlelength=1.2, columnspacing=0.9)
    return fig


def families() -> dict[str, list[str]]:
    """The models of OLMO by family ("OLMo 2": [...]), in OLMO's order."""
    found: dict[str, list[str]] = {}
    for name in OLMO:
        found.setdefault(name.rsplit(" ", 1)[0], []).append(name)
    return found


def figure_olmo_circuits(models: dict[str, tuple[tuple[list[int], dict[str, np.ndarray]],
                                                  tuple[list[int], dict[str, np.ndarray]], int]]) -> Figure:
    """One row per OLMo model (models: name -> (circuit_shares, subspace_turn, segment_span)), by training tokens:
    left, each circuit's part of the update per weight; right, how far each measured top subspace turns in a
    segment of the given number of steps."""
    fig, axes = plt.subplots(len(models), 2, figsize=(FULL, 0.5 + 1.55 * len(models)), layout="constrained",
                             squeeze=False)
    for row, (name, (shares, turns, span)) in zip(axes, models.items()):
        per_step = OLMO[name][1]
        for ax, (steps, values), even in zip(row, (shares, turns), (25, None)):
            _circuit_lines(ax, np.array(steps) * per_step, values, even)
            ax.set_xscale("log")
        _log_y(row[1])
        for ax in row:
            _decade_ticks(ax, token_label, most=4)
        row[0].set_title(f"{name}: Part per Weight (%)")
        row[1].set_title(f"Top Subspace Turned in {span:,} Steps")
    fig.supxlabel("Training Tokens", fontsize=plt.rcParams["axes.labelsize"])
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=len(names), handlelength=1.2)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="output directories of run_checkpoint_pass.py")
    parser.add_argument("--figs", default="figs/svd/sizes")
    parser.add_argument("--downstream", type=Path, help="records of run_downstream_evals.py, one folder per size")
    parser.add_argument("--loss", type=Path, default=Path("logs/pass"), help="with --downstream: pythia-<size>-pass/loss.jsonl")
    parser.add_argument("--olmo", type=Path, help="folder of the OLMo runs in OLMO: also draw the OLMo figures")
    parser.add_argument("--circuits", action="store_true", help="also draw pythia-sizes-circuits{,-turn}.svg")
    args = parser.parse_args(argv)
    _style()
    named = {Path(run).name.removeprefix("pythia-").removesuffix("-pass"): run for run in args.runs}
    if unknown := [name for name in named if name not in PARAMS]:
        parser.error(f"no parameter count for {', '.join(unknown)}; known: {', '.join(PARAMS)}")
    # from small to large, whatever the order given
    curves = {size: attention_part(dynamics.load(named[size])) for size in PARAMS if size in named}
    sizes = list(curves)
    large = {size: curves[size] for size in sizes[sizes.index(FROM):]} if FROM in curves else {}
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    for chosen, suffix in ((curves, ""), (large, "-1b")):
        if len(chosen) < 2:
            continue
        rs = {name: mean_aligned_r(on_axis(chosen, *how))
              for name, how in (("tokens", (False,)), ("per parameter", (True,)),
                                ("per parameter outside the embeddings", (True, False)))}
        print(f"{len(chosen)} sizes from {next(iter(chosen))}: mean r " + ", ".join(f"{k} {v:.3f}" for k, v in rs.items()))
        fig = figure(chosen)
        fig.savefig(out / f"pythia-tokens_per_param{suffix}.svg", transparent=True)
        plt.close(fig)
    if args.olmo:
        parts = olmo_curves(args.olmo)      # not `curves`: --downstream draws the Pythia ones below
        for family, names in families().items():
            slug = family.lower().replace(" ", "")
            drawn = {}
            if len(names) > 1:      # aligning takes two models
                drawn["tokens_per_param"] = figure_olmo({name: parts[name] for name in names})
            runs = {name: args.olmo / OLMO[name][0] for name in names}
            drawn["circuits"] = figure_olmo_circuits({name: (
                circuit_shares(run, scale_free=True), subspace_turn(run), segment_span(dynamics.load(run)))
                for name, run in runs.items()})
            for what, fig in drawn.items():
                fig.savefig(out / f"{slug}-{what}.svg", transparent=True)
                plt.close(fig)
    if args.circuits:
        if missing := [size for size in sizes if not (Path(named[size]) / "weights.jsonl").is_file()]:
            parser.error(f"--circuits: no weights.jsonl in the runs of {', '.join(missing)}")
        knees = loss_knees(args.loss, sizes)
        for drawn, suffix, ylabel, even in ((circuit_shares, "", "Part of the Update per Weight (%)", 25),
                                            (subspace_turn, "-turn", "Top Subspace Turned in 1000 Steps", None)):
            fig = figure_circuits({size: drawn(Path(named[size])) for size in sizes}, knees, ylabel, even)
            fig.savefig(out / f"pythia-sizes-circuits{suffix}.svg", transparent=True)
            plt.close(fig)
    if args.downstream:
        # every checkpoint from step 1 (step 0 has no place on a log axis), the early log-spaced ones included
        found = {size: same_steps(downstream_series(args.downstream, args.loss, size, first=1)) for size in sizes
                 if (args.downstream / f"pythia-{size}").is_dir()}
        if len(found) < 2:
            parser.error(f"--downstream {args.downstream}: records of fewer than two of the sizes given")
        # from each size's whole loss, so that the sizes without downstream records have a knee too
        knees = loss_knees(args.loss, sizes)
        print("loss knee: " + ", ".join(f"{size} step {step}" for size, step in knees.items()))
        for per_param, suffix in ((False, ""), (True, "-per_param")):
            for task, metric, _ in PANELS:
                rs = panel_rs(found, task, metric, per_param)
                print(f"downstream{suffix or '-tokens'} {task}/{metric}: mean r "
                      + (f"{np.mean(rs):.3f} over {len(rs)} pairs" if rs else "none"))
            fig = figure_downstream(found, per_param, curves, knees)
            fig.savefig(out / f"pythia-sizes-attention-downstream{suffix}.svg", transparent=True)
            plt.close(fig)


if __name__ == "__main__":
    main()
