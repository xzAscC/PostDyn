"""The attention's part of the update of the Pythia sizes (as in svd_families of plot_svd_sizes.py) on two x axes:
the training tokens, and the training tokens per parameter. Each panel gives the mean Pearson r between the sizes
aligned on its axis (mean_aligned_r, as for the OLMo stages): if the sizes changed alike per parameter, the curves
would line up better on the second axis than on the first.

  pythia-tokens_per_param.svg     every size given
  pythia-tokens_per_param-1b.svg  the sizes from 1b on

  uv run python scripts/plot_tokens_per_param.py logs/pass/pythia-14m-pass ... logs/pass/pythia-12b-pass \\
      --figs figs/svd/sizes
The runs are named by their folder (logs/pass/pythia-1b-pass is 1b).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import plot_svd_dynamics as dynamics  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, PYTHIA_TOKENS, _style, token_label  # noqa: E402
from scripts.plot_svd_sizes import Series, attention_part, mean_aligned_r  # noqa: E402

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
FROM = "1b"      # the second figure starts at this size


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


def _decade_ticks(ax: plt.Axes, label: Callable[[float], str]) -> None:
    """Ticks at the powers of ten in view; call after set_xlim."""
    low, high = np.log10(ax.get_xlim())
    ax.xaxis.set_major_locator(FixedLocator([10.0**k for k in range(int(np.ceil(low)), int(np.floor(high)) + 1)]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: label(x)))


def figure(curves: dict[str, Series]) -> Figure:
    """Two panels, one line per size: by training tokens and by training tokens per parameter (all parameters)."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), layout="constrained", sharey=True)
    colors = plt.get_cmap("plasma")(np.linspace(0, 0.82, len(PARAMS)))      # those of svd_families given all ten sizes
    color = dict(zip(PARAMS, colors))
    labels = {False: ("Training Tokens", token_label), True: ("Training Tokens per Parameter", lambda x: f"{x:g}")}
    for ax, per_param in zip(axes, (False, True)):
        series = on_axis(curves, per_param)
        for size, (x, part) in zip(curves, series):
            ax.plot(x, 100 * np.array(part), color=color[size], linewidth=0.9, label=size)
        ax.set_xscale("log")
        ax.set_xlim(min(min(x) for x, _ in series), max(max(x) for x, _ in series))
        title, label = labels[per_param]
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="output directories of run_checkpoint_pass.py")
    parser.add_argument("--figs", default="figs/svd/sizes")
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


if __name__ == "__main__":
    main()
