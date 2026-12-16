"""Figures of the per-checkpoint measurements of run_checkpoint_pass.py: loss.jsonl and weights.jsonl.

A family of chains (OLMo; --config with "short" titles, run folders <prefix><chain>, merged by
merge_pass_parts.py) gets one column per chain, its checkpoints equally spaced; a family of sizes (Pythia;
--sizes) gets one line per model on a log axis of tokens.

  pass_loss        mean next-token loss on fixed token sets of the training data: pre, documents of the
                   pretraining mix; sft, chats of the SFT data, assistant tokens only (make_loss_data.py)
  pass_erank       effective rank of W_t, exp of the entropy of s_i / sum s, mean over the layers, relative to the
                   first pretraining checkpoint; one line per kind of matrix
  pass_increments  for the increments D_t = W_t - W_{t-1} between neighbouring checkpoints: cos(D_t, D_{t-1}),
                   mean over the layers; the same after removing from D_t its part along W_{t-1} (and from D_{t-1}
                   its part along W_{t-2}), where weight decay points; and for W_down the share of D_t inside the
                   top-k subspaces of dW_{t-1} = W_{t-1} - W_0, ||U_k^T D V_k||^2 / ||D||^2, with the share of a
                   random direction, (k/m)(k/n), dotted
  pass_sizes       (--sizes) loss, effective rank of W_down, cos(D_t, D_{t-1}) without weight decay and the share
                   inside dW_{t-1} for W_down, one line per size
  <size>-pass_erank, <size>-pass_loss
                   (--sizes) per size, as pass_erank and pass_loss of a chain family: every kind of matrix, relative
                   to step 0; the loss on the pretraining data
  pass_families_loss, pass_families_erank
                   (--sizes with --olmo) the first two of these on one axis of tokens for the Pythia sizes and the
                   first stage of each OLMo family (its own pretraining data; effective rank relative to step 0);
                   pass_families_loss_split, pass_families_erank_split: the same, Pythia and OLMo in panels apart

  python scripts/plot_pass_metrics.py logs/pass olmo3-32b- --config configs/olmo3_32b_chains.json \\
      --figs figs/pass/olmo3-32b
  python scripts/plot_pass_metrics.py logs/pass pythia- --sizes 14m 31m 70m 160m 410m 1b 1.4b 2.8b 6.9b 12b \\
      --suffix=-pass --figs figs/pass/pythia \\
      --olmo "OLMo 2 1B=olmo2-1b-dense-=configs/olmo2_1b_dense_chains.json" ...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import plot_svd_dynamics as dynamics  # noqa: E402
from postdyn.persistence import read_jsonl  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, PYTHIA_TOKENS, _style  # noqa: E402

KINDS = {"q_proj": "Q", "q": "Q", "k_proj": "K", "k": "K", "v_proj": "V", "v": "V", "o_proj": "O", "dense": "O",
         "gate_proj": "Gate", "up_proj": "Up", "dense_h_to_4h": "Up", "down_proj": "Down", "dense_4h_to_h": "Down"}
COLORS = {"Q": "#9CC3E6", "K": "#5B9BD5", "V": "#2E6DA4", "O": "#1B3F66", "Gate": "#F2B880", "Up": "#D9822B",
          "Down": "#8C4A12"}
SETS = {"pre": "Pretraining Data", "sft": "SFT Data (Assistant Tokens)"}
OLMO_COLORS = ["#E8A15A", "#B8621B", "#6E3510"]      # the OLMo families in the figures with Pythia, small to large
FAMILY_PANELS = {"loss": "Loss, Pretraining Data", "erank": "Effective Rank of $W_{down}$\n/ Step 0"}


def _log_y(ax: object) -> None:
    """A log y axis, if the axis holds a positive value (a family with one checkpoint per chain has none)."""
    values = np.concatenate([np.asarray(line.get_ydata(), float) for line in ax.get_lines()] or [np.array([])])
    if np.any(np.isfinite(values) & (values > 0)):
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        # the minor ticks 2, 3 and 5 times a power of ten, by the first significant digit (0.2 too, not only 20)
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: f"{y:g}" if f"{y:.0e}"[0] in "1235" else ""))


def kind_of(name: str) -> str | None:
    return KINDS.get(name.removesuffix(".weight").rsplit(".", 1)[-1])


def cos_prev(e: dict[str, Any]) -> float:
    return e["d_dp"] / math.sqrt(e["d"] * e["dp"]) if e.get("d") and e.get("dp") else math.nan


def cos_prev_no_decay(e: dict[str, Any]) -> float:
    """cos(D', D'_prev) with D' = D_t - a W_{t-1}, a = <D_t, W_{t-1}> / ||W_{t-1}||^2, and D'_prev likewise."""
    if not (e.get("d") and e.get("dp")):
        return math.nan
    a, b = e["d_w1"] / e["w1"], e["dp_w2"] / e["w2"]
    inner = e["d_dp"] - b * e["d_w2"] - a * e["w1_dp"] + a * b * e["w1_w2"]
    norms = (e["d"] - e["d_w1"] ** 2 / e["w1"]) * (e["dp"] - e["dp_w2"] ** 2 / e["w2"])
    return inner / math.sqrt(norms) if norms > 0 else math.nan


def inside(e: dict[str, Any]) -> float:
    return e.get("inside", {}).get("dW", {}).get("d", math.nan)


def by_kind(record: dict[str, Any], value: Any) -> dict[str, float]:
    """Mean over the layers of value(entry), per kind of matrix."""
    found: dict[str, list[float]] = {}
    for name, entry in record["matrices"].items():
        if (kind := kind_of(name)) is not None:
            found.setdefault(kind, []).append(value(entry))
    return {kind: float(np.nanmean(v)) if not all(math.isnan(x) for x in v) else math.nan for kind, v in found.items()}


def random_share(weights: list[dict[str, Any]]) -> float:
    """(k/m)(k/n) for W_down, k a tenth of the rank (top_count): the share of a random direction."""
    for record in weights:
        for name, entry in record["matrices"].items():
            if kind_of(name) == "Down" and "shape" in entry:
                m, n = entry["shape"]
                k = max(1, round(0.1 * min(m, n)))
                return (k / m) * (k / n)
    return math.nan


def losses(run: Path) -> dict[int, dict[str, Any]]:
    """The loss records of a run by step, without those marked "excluded" (a checkpoint whose files are faulty)."""
    return {r["step"]: r for r in read_jsonl(run / "loss.jsonl") if "excluded" not in r}


def loss_sets(loss: list[dict[str, Any]]) -> list[str]:
    return [name for name in SETS if any(name in record for record in loss)]


def _index_axis(axes: Any, steps: list[int], tokens: int | None, every: int = 5) -> None:
    """Checkpoints equally spaced; every `every`-th one named from the last, by the tokens (or steps) within the stage."""
    marks = list(range(len(steps) - 1, -1, -every))[::-1]
    for ax in axes:
        ax.set_xlim(-0.5, len(steps) - 0.5)
        ax.set_xticks(marks, [dynamics.token_label(steps[m] * tokens) if tokens and steps[m] else
                              (str(steps[m]) if not tokens else "0") for m in marks] if ax is axes[-1] else [])


def family(results: Path, prefix: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    """The drawn chains: title, tokens per step, and the records of weights and loss by step."""
    columns = []
    for chain in config["chains"]:
        run = results / f"{prefix}{chain['name']}"
        if "short" not in chain or not (run / "weights.jsonl").is_file():
            continue
        weights = sorted(read_jsonl(run / "weights.jsonl"), key=lambda r: r["step"])
        loss = losses(run)
        if len(weights) > 1:
            columns.append({"title": chain["short"], "tokens": chain.get("tokens_per_step"), "weights": weights,
                            "loss": loss})
    return columns


def _ratios(columns: list[Any]) -> list[float]:
    """Column widths in checkpoints: as many as a column has, but enough for its title, which takes about 1.6% of
    the whole width per letter (7 pt bold over the figure), so short stages (DPO, RL-Zero) are not cut off."""
    total = sum(len(c["weights"]) for c in columns)
    return [max(len(c["weights"]), 4.5, 0.016 * total * len(c["title"])) for c in columns]


def _grid(rows: int, columns: list[Any], height: float) -> tuple[Any, Any]:
    ratios = _ratios(columns)
    return plt.subplots(rows, len(columns), figsize=(FULL, height), layout="constrained", squeeze=False,
                        sharey="row", gridspec_kw={"width_ratios": ratios})


def _finish(fig: Any, axes: Any, columns: list[Any], rows: list[str], kinds: list[str] | None) -> None:
    # about a dozen names across the figure: columns are as wide as their number of checkpoints
    every = max(5, math.ceil(sum(_ratios(columns)) / 12))
    for column, c in enumerate(columns):
        axes[0, column].set_title(c["title"], fontsize=7)
        _index_axis(axes[:, column], [r["step"] for r in c["weights"]], c["tokens"], every)
    for ax, label in zip(axes[:, 0], rows):
        ax.set_ylabel(label, fontsize=7)
    for ax in axes.flat:
        ax.grid(axis="y")
    fig.supxlabel("Tokens (Pretraining) or Steps (Post-Training) within the Stage", fontsize=8)
    if kinds:
        handles = [plt.Line2D([], [], color=COLORS[k], linewidth=1.2) for k in kinds]
        fig.legend(handles, kinds, loc="outside upper center", ncol=len(kinds), frameon=False, fontsize=7)


def fig_loss(columns: list[dict[str, Any]]) -> Any:
    names = sorted({n for c in columns for n in loss_sets(list(c["loss"].values()))}, key=list(SETS).index)
    fig, axes = _grid(len(names), columns, 1.2 + 1.3 * len(names))
    for column, c in enumerate(columns):
        steps = [r["step"] for r in c["weights"]]
        for ax, name in zip(axes[:, column], names):
            y = [c["loss"].get(s, {}).get(name, {}).get("loss", math.nan) for s in steps]
            ax.plot(range(len(steps)), y, color="#203342", linewidth=1, marker="o", markersize=1.5)
    for ax in axes[0]:
        _log_y(ax)
    _finish(fig, axes, columns, [f"Loss, {SETS[n]}" for n in names], None)
    return fig


def fig_erank(columns: list[dict[str, Any]]) -> Any:
    base = by_kind(columns[0]["weights"][0], lambda e: e["erank"])
    kinds = [k for k in COLORS if k in base]
    fig, axes = _grid(1, columns, 2.4)
    for column, c in enumerate(columns):
        values = [by_kind(r, lambda e: e["erank"]) for r in c["weights"]]
        for kind in kinds:
            axes[0, column].plot(range(len(values)), [v[kind] / base[kind] for v in values], color=COLORS[kind],
                                 linewidth=1, marker="o", markersize=1.2)
    _finish(fig, axes, columns, ["Effective Rank of $W_t$\n/ First Checkpoint"], kinds)
    return fig


def fig_increments(columns: list[dict[str, Any]]) -> Any:
    kinds = [k for k in COLORS if k in by_kind(columns[0]["weights"][0], lambda e: e["erank"])]
    rows = ["cos($D_t$, $D_{t-1}$)", "cos, without the\nweight-decay part", "$D_t$ inside top-$k$\nof $\\Delta W_{t-1}$ ($W_{down}$)"]
    fig, axes = _grid(3, columns, 5.0)
    for column, c in enumerate(columns):
        x = range(len(c["weights"]))
        for row, value in enumerate((cos_prev, cos_prev_no_decay)):
            values = [by_kind(r, value) for r in c["weights"]]
            for kind in kinds:
                axes[row, column].plot(x, [v[kind] for v in values], color=COLORS[kind], linewidth=0.9,
                                       marker="o", markersize=1.2)
        shares = [by_kind(r, inside).get("Down", math.nan) for r in c["weights"]]
        axes[2, column].plot(x, shares, color=COLORS["Down"], linewidth=1, marker="o", markersize=1.2)
        axes[2, column].axhline(random_share(c["weights"]), color=MUTED, linewidth=0.7, linestyle=":")
        _log_y(axes[2, column])
    for ax in axes[:2].flat:
        ax.axhline(0, color=MUTED, linewidth=0.5)
    _finish(fig, axes, columns, rows, kinds)
    return fig


def fig_size(run: Path, what: str) -> Any:
    """One Pythia size on a log axis of tokens, as the chain figures draw an OLMo family: `what` erank, the effective
    rank of each kind of matrix (mean over the layers) relative to step 0; or loss, on the pretraining data."""
    weights = sorted(read_jsonl(run / "weights.jsonl"), key=lambda r: r["step"])
    steps = [r["step"] for r in weights]
    fig, ax = plt.subplots(figsize=(FULL, 2.4 if what == "erank" else 2.0), layout="constrained")
    if what == "erank":
        values = [by_kind(r, lambda e: e["erank"]) for r in weights]
        kinds = [k for k in COLORS if k in values[0]]
        for kind in kinds:
            ax.plot(dynamics._x(steps), [v[kind] / values[0][kind] for v in values], color=COLORS[kind], linewidth=1,
                    label=kind)
        ax.set_ylabel("Effective Rank of $W_t$\n/ Step 0", fontsize=7)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=len(kinds), frameon=False,
                   fontsize=7)
    else:
        loss = losses(run)
        ax.plot(dynamics._x(steps), [loss.get(s, {}).get("pre", {}).get("loss", math.nan) for s in steps],
                color="#203342", linewidth=1)
        ax.set_ylabel(f"Loss, {SETS['pre']}", fontsize=7)
    dynamics._step_axis(ax, steps, tokens=PYTHIA_TOKENS)      # before the log y axis: it turns minor ticks off
    if what == "loss":
        _log_y(ax)
    ax.grid(axis="y")
    return fig


def fig_sizes(results: Path, prefix: str, sizes: list[str], suffix: str) -> Any:
    runs = [(size, results / f"{prefix}{size}{suffix}") for size in sizes]
    runs = [(size, run) for size, run in runs if read_jsonl(run / "weights.jsonl")]      # sizes not yet measured are left out
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(runs)))
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 4.2), layout="constrained")
    panels = ["Loss, Pretraining Data", "Effective Rank of $W_{down}$\n/ Step 0",
              "cos($D_t$, $D_{t-1}$), $W_{down}$,\nwithout the Weight-Decay Part", "$D_t$ inside Top-$k$ of $\\Delta W_{t-1}$, $W_{down}$"]
    steps_all: list[int] = []
    for (size, run), color in zip(runs, colors):
        weights = sorted(read_jsonl(run / "weights.jsonl"), key=lambda r: r["step"])
        loss = losses(run)
        steps = [r["step"] for r in weights]
        steps_all += steps
        x = dynamics._x(steps)
        base = by_kind(weights[0], lambda e: e["erank"])["Down"]
        series = [[loss.get(s, {}).get("pre", {}).get("loss", math.nan) for s in steps],
                  [by_kind(r, lambda e: e["erank"])["Down"] / base for r in weights],
                  [by_kind(r, cos_prev_no_decay)["Down"] for r in weights],
                  [by_kind(r, inside).get("Down", math.nan) for r in weights]]
        for ax, y in zip(axes.flat, series):
            ax.plot(x, y, color=color, linewidth=0.9, label=size)
        axes.flat[3].axhline(random_share(weights), color=color, linewidth=0.6, linestyle=":")
    for ax, label in zip(axes.flat, panels):
        dynamics._step_axis(ax, sorted(set(steps_all)), tokens=PYTHIA_TOKENS)
        ax.set_title(label, fontsize=7)
        ax.set_xlabel("")
        ax.grid(axis="y")
    _log_y(axes[0, 0])
    _log_y(axes[1, 1])
    fig.supxlabel("Training Tokens", fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside right center", frameon=False, fontsize=7)
    return fig


def fig_families(results: Path, prefix: str, sizes: list[str], suffix: str,
                 olmo: list[tuple[str, list[dict[str, Any]]]], what: str, split: bool = False) -> Any:
    """One panel of pass_sizes (`what`: loss or erank) for the Pythia sizes and, on the same axis of tokens, the
    first stage of each OLMo family in `olmo` (title, family columns): one line per model. With `split`, Pythia
    and OLMo get a panel each, side by side, each with its own axes."""
    runs = [(size, results / f"{prefix}{size}{suffix}") for size in sizes]
    lines = [(f"Pythia-{size}", PYTHIA_TOKENS, sorted(read_jsonl(run / "weights.jsonl"), key=lambda r: r["step"]),
              losses(run)) for size, run in runs if read_jsonl(run / "weights.jsonl")]
    colors = list(plt.get_cmap("viridis")(np.linspace(0, 0.9, len(lines))))
    lines += [(title, columns[0]["tokens"], columns[0]["weights"], columns[0]["loss"]) for title, columns in olmo]
    colors += OLMO_COLORS[:len(olmo)]
    if split:
        fig, panels = plt.subplots(1, 2, figsize=(FULL, 2.6), layout="constrained")
        where = [panels[0]] * (len(lines) - len(olmo)) + [panels[1]] * len(olmo)
    else:
        fig, ax = plt.subplots(figsize=(FULL, 2.6), layout="constrained")
        panels, where = [ax], [ax] * len(lines)
    xs: dict[Any, list[float]] = {panel: [] for panel in panels}
    for (label, tokens, weights, loss), color, ax in zip(lines, colors, where):
        steps = [r["step"] for r in weights]
        x = [max(s * tokens / PYTHIA_TOKENS, 0.5) for s in steps]      # in Pythia steps: the axis names tokens
        if what == "loss":
            y = [loss.get(s, {}).get("pre", {}).get("loss", math.nan) for s in steps]
        else:
            base = by_kind(weights[0], lambda e: e["erank"])["Down"]
            y = [by_kind(r, lambda e: e["erank"])["Down"] / base for r in weights]
        if len(x) > 1 and x[0] == 0.5 and x[1] > 2:      # OLMo: no checkpoint for billions of tokens after step 0,
            if not split:                                   # so no line to it; on OLMo's own panel no point either
                ax.plot(x[:1], y[:1], color=color, marker="o", markersize=2.5, linestyle="none")
                xs[ax] += x[:1]
            x, y = x[1:], y[1:]
        xs[ax] += x
        olmo_line = tokens != PYTHIA_TOKENS      # sparser checkpoints: each one marked
        ax.plot(x, y, color=color, linewidth=1.2 if olmo_line else 0.9, marker="o" if olmo_line else None, markersize=1.3,
                label=label)
    for ax in panels:      # the dotted line marks Pythia's change of checkpoint spacing: not on OLMo's own panel
        dynamics._step_axis(ax, sorted(xs[ax]), spacing=not split or ax is panels[0], tokens=PYTHIA_TOKENS)
        ax.grid(axis="y")
        if what == "loss":
            _log_y(ax)
    if split:
        panels[0].set_title("Pythia", fontsize=7)
        panels[1].set_title("OLMo, Pre 1", fontsize=7)
        panels[0].set_ylabel(FAMILY_PANELS[what].replace("\n", " "), fontsize=7)
    else:
        panels[0].set_title(FAMILY_PANELS[what], fontsize=7)
    handles = [h for ax in panels for h in zip(*ax.get_legend_handles_labels())]
    fig.legend(*zip(*handles), loc="outside right center", frameon=False, fontsize=7)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results")
    parser.add_argument("prefix")
    parser.add_argument("--config", help="chains file of a family of chains")
    parser.add_argument("--sizes", nargs="*", help="model sizes of a family of sizes: runs <prefix><size><suffix>")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--olmo", nargs="*", default=[], help="with --sizes: title=prefix=chains file of each OLMo "
                        "family, whose first stage joins the Pythia sizes in pass_families_loss and _erank")
    parser.add_argument("--figs", required=True)
    args = parser.parse_args(argv)
    _style()
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    if args.sizes:
        dynamics.save(fig_sizes(Path(args.results), args.prefix, args.sizes, args.suffix), out, "pass_sizes")
        for size in args.sizes:
            run = Path(args.results) / f"{args.prefix}{size}{args.suffix}"
            for what in ("erank", "loss") if read_jsonl(run / "weights.jsonl") else ():
                dynamics.save(fig_size(run, what), out, f"{size}-pass_{what}")
        olmo = [(title, family(Path(args.results), prefix, json.loads(Path(config).read_text())))
                for title, prefix, config in (spec.split("=") for spec in args.olmo)]
        for what in FAMILY_PANELS if olmo else []:
            dynamics.save(fig_families(Path(args.results), args.prefix, args.sizes, args.suffix, olmo, what), out,
                          f"pass_families_{what}")
            dynamics.save(fig_families(Path(args.results), args.prefix, args.sizes, args.suffix, olmo, what, split=True),
                          out, f"pass_families_{what}_split")
        return
    columns = family(Path(args.results), args.prefix, json.loads(Path(args.config).read_text()))
    for name, draw in (("pass_loss", fig_loss), ("pass_erank", fig_erank), ("pass_increments", fig_increments)):
        dynamics.save(draw(columns), out, name)


if __name__ == "__main__":
    main()
