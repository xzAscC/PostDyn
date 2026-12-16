"""How far each kind of matrix moves relative to its own size, ||D_t|| / ||W_{t-1}|| with D_t = W_t - W_{t-1}, for
the Pythia sizes and the OLMo models of OLMO, by training tokens (weights.jsonl of run_checkpoint_pass.py; an excluded
step and the segment from it are left out, as circuit_shares):

  relative-update.svg            the attention's ||D_t|| / ||W_{t-1}|| over the MLP's, all layers pooled; one panel
                                 per family, one line per model
  <family>-relative-update.svg   one row per model (pythia, olmo2, olmo3):
                                 left, the attention's part of the update per weight (attention_part), and the part
                                 ||W_{t-1}||^2 alone gives, in place of ||D_t||^2: the part if every matrix moved by
                                 the same relative amount (||D||^2 / weights = (||D|| / ||W||)^2 ||W||^2 / weights);
                                 middle, each kind's ||D_t|| / ||W_{t-1}|| over the geometric mean of the kinds;
                                 right, each kind's size, the root mean square of its weights at the later step

An OLMo segment spans from 300 steps to over 500000 (the points of its line are marked); a segment twice as long
typically moves the attention's relative update over the MLP's by about 1% and the attention's part by under a point.

  uv run python scripts/plot_relative_update.py [--logs logs/pass] [--figs figs/svd/sizes]
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.plot_pass_metrics import COLORS as KIND_COLORS, _log_y, kind_of  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, PYTHIA_TOKENS, _style, token_label  # noqa: E402
from scripts.plot_tokens_per_param import (COLOR, OLMO, OLMO_COLOR, PARAMS, _decade_ticks,  # noqa: E402
                                           families, kept_records)

ATTENTION = ("Q", "K", "V", "O")
KINDS = ("Q", "K", "V", "O", "Gate", "Up", "Down")      # Pythia has no Gate
DASHED = {"K", "O", "Gate"}      # the second kind of a circuit (QK, OV, MLP read) dashed, in the colour family
PREDICTED = "#8A8A8A"
NARROW = (0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.4, 1.6, 2, 2.5, 3)      # y ticks of a log axis spanning under 4x
LAYER = re.compile(r"layers\.(\d+)\.")
# hidden size (config.json) of the Pythia runs whose records give no shapes: Q, K, V and O are d x d, Up 4d x d and
# Down d x 4d
WIDTH = {"14m": 128, "31m": 256, "70m": 512}


def measures(records: list[dict[str, Any]], width: int | None = None) -> tuple[list[int], dict[str, Any]]:
    """Per segment (at its later step): "ratio", the attention's ||D|| / ||W_{t-1}|| over the MLP's, each the sum
    over its matrices of all layers; "part" and "part_w", the attention's part (%) of the update per weight, summed
    over the layers' attention groups as attention_part, from ||D||^2 and from ||W_{t-1}||^2; "relative", kind ->
    ||D|| / ||W_{t-1}|| of the kind over the geometric mean of the kinds that moved (nan for a kind that did not, or
    that the record lacks); "size", kind -> root mean square of its weights at the later step. A record without any
    D (step 0) or in which nothing moved is left out, as attention_part does; in the others every matrix counts. A
    matrix whose shape no record gives has Pythia's, from the hidden size `width`."""
    weights = {name: math.prod(entry["shape"]) for record in records
               for name, entry in record["matrices"].items() if "shape" in entry}
    if width:
        weights = {name: width * width * (4 if kind_of(name) in ("Up", "Down") else 1)
                   for record in records for name in record["matrices"]} | weights
    steps: list[int] = []
    rows: dict[str, list[float | dict[str, float]]] = {"ratio": [], "part": [], "part_w": [], "relative": [], "size": []}
    for record in records:
        entries = [(name, kind, entry) for name, entry in record["matrices"].items() if (kind := kind_of(name))]
        if not any(entry.get("d") for _, _, entry in entries):
            continue
        d, w1, w, n = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
        group_d, group_w1, group_n = defaultdict(float), defaultdict(float), defaultdict(float)
        for name, kind, entry in entries:
            if name not in weights:
                raise KeyError(f"{name}: no record gives its shape; Pythia runs need their WIDTH")
            group = (LAYER.search(name).group(1), "attn" if kind in ATTENTION else "mlp")
            for sums, key, value in ((d, kind, entry.get("d", 0.0)), (w1, kind, entry["w1"]), (w, kind, entry["w"]),
                                     (n, kind, weights[name]), (group_d, group, entry.get("d", 0.0)),
                                     (group_w1, group, entry["w1"]), (group_n, group, weights[name])):
                sums[key] += value
        steps.append(record["step"])
        pooled = {attn: math.sqrt(sum(d[k] for k in d if (k in ATTENTION) == attn)
                                  / sum(w1[k] for k in d if (k in ATTENTION) == attn)) for attn in (True, False)}
        rows["ratio"].append(pooled[True] / pooled[False] if pooled[False] else math.nan)
        for key, by_group in (("part", group_d), ("part_w", group_w1)):
            q = {group: by_group[group] / group_n[group] for group in by_group}
            rows[key].append(100 * sum(v for (_, part), v in q.items() if part == "attn") / sum(q.values()))
        rel = {kind: math.sqrt(d[kind] / w1[kind]) for kind in d}
        mean = math.exp(np.mean([math.log(v) for v in rel.values() if v > 0]))
        rows["relative"].append({kind: v / mean if v > 0 else math.nan for kind, v in rel.items()})
        rows["size"].append({kind: math.sqrt(w[kind] / n[kind]) for kind in d})
    found: dict[str, Any] = {key: np.array(rows[key], dtype=float) for key in ("ratio", "part", "part_w")}
    for key in ("relative", "size"):      # one value per step for every kind of the run
        found[key] = {kind: np.array([row.get(kind, math.nan) for row in rows[key]]) for kind in KINDS
                      if any(kind in row for row in rows[key])}
    return steps, found


def runs(logs: Path) -> dict[str, dict[str, tuple[Path, int, Any, int | None]]]:
    """family -> model -> (run folder, training tokens per step, colour, WIDTH or None), for the runs found under
    logs: the Pythia sizes (pythia-<size>-pass) and OLMO, small to large."""
    found: dict[str, dict[str, tuple[Path, int, Any, int | None]]] = {}
    pythia = {f"Pythia {size}": (logs / f"pythia-{size}-pass", PYTHIA_TOKENS, COLOR[size], WIDTH.get(size))
              for size in PARAMS}
    found["Pythia"] = {name: run for name, run in pythia.items() if (run[0] / "weights.jsonl").is_file()}
    for family, names in families().items():
        found[family] = {name: (logs / OLMO[name][0], OLMO[name][1], OLMO_COLOR[name], None) for name in names
                         if (logs / OLMO[name][0] / "weights.jsonl").is_file()}
    return {family: models for family, models in found.items() if models}


def _log_ratio_y(ax: plt.Axes) -> None:
    """A log y axis for values around 1; one spanning under 4x has fixed ticks (NARROW), as a log axis has no minor
    tick between 1 and 2; one ending between 1.1 and 1.2 also has 1.1 (not in NARROW: between 1 and 1.2 it would crowd
    the axes that reach higher)."""
    _log_y(ax)
    low, high = ax.get_ylim()
    if high / low < 4:
        ticks = [t for t in NARROW if low <= t <= high]
        if max(ticks, default=0) <= 1 <= 1.1 <= high:
            ticks.append(1.1)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))


def figure_ratio(curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray, Any]]]) -> Figure:
    """One panel per family (curves: family -> model -> (tokens, ratio, colour)), one line per model, log axes,
    1 (as far as the MLP) dashed; the OLMo points marked (their segments differ in length)."""
    fig, axes = plt.subplots(1, len(curves), figsize=(FULL * 1.45, 2.5), layout="constrained", sharey=True,
                             squeeze=False)
    for ax, (family, models) in zip(axes[0], curves.items()):
        for name, (tokens, ratio, color) in models.items():
            ax.plot(tokens, ratio, color=color, linewidth=0.8, label=name.rsplit(" ", 1)[1],
                    marker=None if family == "Pythia" else "o", ms=2, mew=0)
        ax.set_xscale("log")
        ax.axhline(1, color=MUTED, linewidth=0.5, linestyle="--")
        ax.grid(axis="y")
        _decade_ticks(ax, token_label, most=4)
        # above the panel, the family as its title: inside, the Pythia sizes would cover their own lines
        ax.legend(title=family, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=min(len(models), 5),
                  handlelength=1.2, columnspacing=0.8, frameon=False, title_fontproperties={"weight": "bold"})
    _log_ratio_y(axes[0, 0])
    axes[0, 0].set_ylabel("Attention ÷ MLP\n" + r"$\|\Delta W\|\,/\,\|W\|$")
    fig.supxlabel("Training Tokens", fontsize=plt.rcParams["axes.labelsize"])
    return fig


def figure_family(models: dict[str, tuple[np.ndarray, dict[str, Any]]], marked: bool = False) -> Figure:
    """One row per model (models: name -> (tokens, measures)), by training tokens: the attention's part measured and
    from the weights' size; each kind's relative update over the mean of the kinds; each kind's size. With marked,
    each point is marked (segments of differing length)."""
    mark = {"marker": "o", "ms": 1.8, "mew": 0} if marked else {}
    fig, axes = plt.subplots(len(models), 3, figsize=(FULL * 1.25, 0.55 + 1.45 * len(models)), layout="constrained",
                             squeeze=False)
    for row, (name, (tokens, found)) in zip(axes, models.items()):
        left, middle, right = row
        # black and grey: the colours of the kinds stay theirs
        left.plot(tokens, found["part"], color="black", linewidth=0.9, label="Measured", **mark)
        left.plot(tokens, found["part_w"], color=PREDICTED, linewidth=0.9, linestyle="--",
                  label=r"From $\|W\|^2$ Alone", **mark)
        left.axhline(50, color=MUTED, linewidth=0.5, linestyle=":")
        for kind, values in found["relative"].items():
            middle.plot(tokens, values, color=KIND_COLORS[kind], linewidth=0.8,
                        linestyle="--" if kind in DASHED else "-", label=kind, **mark)
        middle.axhline(1, color=MUTED, linewidth=0.5, linestyle=":")
        _log_ratio_y(middle)
        for kind, values in found["size"].items():
            right.plot(tokens, values, color=KIND_COLORS[kind], linewidth=0.8,
                       linestyle="--" if kind in DASHED else "-", **mark)
        for ax in row:
            ax.set_xscale("log")
            ax.grid(axis="y")
            _decade_ticks(ax, token_label, most=4)
        left.set_title(f"{name}: Attention's Part (%)")
        middle.set_title(r"Each Kind's $\|\Delta W\|/\|W\|$ ÷ Mean")
        right.set_title("Size: RMS of the Weights")
    fig.supxlabel("Training Tokens", fontsize=plt.rcParams["axes.labelsize"])
    handles, names = [], []
    for ax in axes[0, :2]:      # the two kinds of line: the parts, then the kinds (the size panel repeats them)
        h, n = ax.get_legend_handles_labels()
        handles, names = handles + h, names + n
    fig.legend(handles, names, loc="outside upper center", ncols=len(names), handlelength=1.6, columnspacing=0.9)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, default=Path("logs/pass"), help="the folders of run_checkpoint_pass.py")
    parser.add_argument("--figs", type=Path, default=Path("figs/svd/sizes"))
    args = parser.parse_args(argv)
    _style()
    args.figs.mkdir(parents=True, exist_ok=True)
    ratios: dict[str, dict[str, tuple[np.ndarray, np.ndarray, Any]]] = {}
    for family, models in runs(args.logs).items():
        drawn = {}
        for name, (run, per_step, color, width) in models.items():
            steps, found = measures(kept_records(run), width)
            if steps:      # a run with step 0 only has no segment
                drawn[name] = (np.array(steps) * per_step, found)
                ratios.setdefault(family, {})[name] = (drawn[name][0], found["ratio"], color)
        if drawn:
            fig = figure_family(drawn, marked=family != "Pythia")
            fig.savefig(args.figs / f"{family.lower().replace(' ', '')}-relative-update.svg", transparent=True)
            plt.close(fig)
    if not ratios:
        parser.error(f"no run under {args.logs} has a segment")
    fig = figure_ratio(ratios)
    fig.savefig(args.figs / "relative-update.svg", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
