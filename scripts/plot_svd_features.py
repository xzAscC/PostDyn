"""Figures of the classes of the top features over training (run_svd_features.py), one PDF each.

  feat_classes.pdf      share of the top features in each text class (qa, math, coding, general, not specific)
  feat_classes-s0.7.pdf the same with another threshold on a feature's largest class share (SHARES; relabel)
  feat_transitions.pdf  what happens to a feature's class from one checkpoint to the next, for features whose
                        component has a partner among the previous checkpoint's top components (the matching
                        of run_svd_dynamics.py at threshold 0.5; a flipped partner swaps the two sides)
With --labels (the output of run_svd_labels.py), for the checkpoints that have text labels:
  feat_label_scores.pdf      detection accuracy of the labels, against the label of another feature (control)
  feat_label_categories.pdf  share of the sampled features in each category the labelling model chose
`examples` prints the top tokens of one feature in their context.

  uv run python scripts/plot_svd_features.py logs/svd/pythia-160m-features --svd logs/svd/pythia-160m --figs figs/svd/pythia-160m
  uv run python scripts/plot_svd_features.py RUN --examples 143000 down 11 0 + --corpus data/svd_corpus/corpus.safetensors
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
import torch
from matplotlib.figure import Figure
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from postdyn.svd_features import NOT_SPECIFIC, TEXT_CLASSES, classify  # noqa: E402
from postdyn.svd_labels import CATEGORIES  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, PYTHIA_TOKENS, _step_axis, _style, _x, excluded_steps  # noqa: E402

LABELS = {"qa": "QA", "math": "Math", "coding": "Coding", "general": "General", "none": "Not Specific"}
COLORS = {"qa": "#4C78A8", "math": "#B77544", "coding": "#3C8966", "general": "#8471AA", "none": "#C9D1D6"}
PARTS = {"down": "MLP $W_{down}$", "ov": "Attention OV"}
SHARES = (0.5, 0.7, 0.9)      # thresholds on the largest class share the five classes are drawn with (0.5: the run's own)
CHANGES = ("same class", "other class", "gained a class", "lost its class", "stays not specific", "no partner")
CHANGE_COLORS = {"same class": "#007E80", "other class": "#BD596B", "gained a class": "#3C8966",
                 "lost its class": "#B77544", "stays not specific": "#C9D1D6", "no partner": "#74818A"}


def load(run: str | Path, key: str = "label") -> tuple[dict[str, Any], dict[int, torch.Tensor]]:
    """(meta, step -> tensor `key`) of every finished checkpoint, in step order; the steps of <run>/excluded.json
    (checkpoints that do not belong to the training run) are left out."""
    run = Path(run)
    meta = json.loads((run / "meta.json").read_text())
    steps = sorted({int(p.stem[4:]) for p in (run / "steps").glob("step*.safetensors")} - excluded_steps(run))
    return meta, {step: load_file(str(run / "steps" / f"step{step}.safetensors"))[key] for step in steps}


def relabel(run: str | Path, share: float) -> dict[int, torch.Tensor]:
    """step -> class of every feature (features, 2) with the threshold `share` on its largest class share instead of
    0.5, redone from the saved counts of its top tokens and its shuffled level (classify), so no model runs again."""
    _, counts = load(run, "class_top")
    _, level = load(run, "level")
    return {step: classify(count.reshape(-1, count.shape[-1]).float(), level[step].reshape(-1), share).reshape(level[step].shape)
            for step, count in counts.items()}


def part_slice(meta: dict[str, Any], part: str) -> slice:
    down = meta["layers"] * meta["k_down"]
    return slice(0, down) if part == "down" else slice(down, None)


def feature_index(meta: dict[str, Any], name: str) -> int:
    """First feature of a matrix named as in run_svd_dynamics.py (L3.down, L3.H5.ov)."""
    pieces = name.split(".")
    layer = int(pieces[0][1:])
    if pieces[-1] == "down":
        return layer * meta["k_down"]
    return meta["layers"] * meta["k_down"] + (layer * meta["heads"] + int(pieces[1][1:])) * meta["k_ov"]


def class_shares(meta: dict[str, Any], labels: dict[int, torch.Tensor], part: str) -> np.ndarray:
    """[step, class] share of the features of `part` in each class; the last column is not specific."""
    rows = []
    for label in labels.values():
        block = label[part_slice(meta, part)].flatten()
        counts = [int((block == c).sum()) for c in range(len(TEXT_CLASSES))] + [int((block == NOT_SPECIFIC).sum())]
        rows.append(np.array(counts) / block.numel())
    return np.array(rows)


def transitions(meta: dict[str, Any], labels: dict[int, torch.Tensor], svd_run: str | Path) -> dict[int, dict[str, np.ndarray]]:
    """step -> part -> counts over CHANGES of the top features, relative to the previous checkpoint."""
    out: dict[int, dict[str, np.ndarray]] = {}
    for line in (Path(svd_run) / "steps.jsonl").read_text().splitlines():
        record = json.loads(line)
        step, prev = record["step"], record.get("prev")
        if prev is None or step not in labels or prev not in labels:
            continue
        match = load_file(str(Path(svd_run) / "steps" / f"step{step}.safetensors"))
        counts = {part: np.zeros(len(CHANGES), dtype=np.int64) for part in PARTS}
        for name, entry in record["matrices"].items():
            part = name.rsplit(".", 1)[1]
            if part not in PARTS or f"match/W/{name}/partner" not in match:
                continue
            k, first = entry["k"], feature_index(meta, name)
            partner = match[f"match/W/{name}/partner"].long()
            flip = match[f"match/W/{name}/flip"].long()
            for j in range(k):
                for side in (0, 1):
                    now = int(labels[step][first + j, side])
                    if not 0 <= int(partner[j]) < k:
                        counts[part][CHANGES.index("no partner")] += 1
                        continue
                    before = int(labels[prev][first + int(partner[j]), side ^ int(flip[j])])
                    if before == now:
                        change = "stays not specific" if now == NOT_SPECIFIC else "same class"
                    elif before == NOT_SPECIFIC:
                        change = "gained a class"
                    else:
                        change = "lost its class" if now == NOT_SPECIFIC else "other class"
                    counts[part][CHANGES.index(change)] += 1
        out[step] = counts
    return out


def fig_classes(meta: dict[str, Any], labels: dict[int, torch.Tensor]) -> Figure:
    steps = list(labels)
    names = [*TEXT_CLASSES, "none"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.2), layout="constrained", sharey=True)
    for ax, (part, title), letter in zip(axes, PARTS.items(), "ab"):
        shares = class_shares(meta, labels, part)
        ax.stackplot(_x(steps), 100 * shares.T, colors=[COLORS[n] for n in names],
                     labels=[LABELS[n] for n in names], linewidth=0)
        ax.set_title(f"({letter}) {title}")
        ax.set_ylim(0, 100)
        _step_axis(ax, steps, tokens=PYTHIA_TOKENS)
    axes[0].set_ylabel("Top Features (%)")
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncols=len(names))
    return fig


def fig_transitions(changes: dict[int, dict[str, np.ndarray]]) -> Figure:
    steps = list(changes)
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.2), layout="constrained", sharey=True)
    for ax, (part, title), letter in zip(axes, PARTS.items(), "ab"):
        counts = np.array([changes[step][part] for step in steps], dtype=float).reshape(len(steps), len(CHANGES))
        shares = counts / counts.sum(1, keepdims=True).clip(min=1)
        ax.stackplot(_x(steps), 100 * shares.T, colors=[CHANGE_COLORS[c] for c in CHANGES],
                     labels=[c.capitalize() for c in CHANGES], linewidth=0)
        ax.set_title(f"({letter}) {title}")
        ax.set_ylim(0, 100)
        _step_axis(ax, steps, tokens=PYTHIA_TOKENS)
    axes[0].set_ylabel("Top Features (%)")
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncols=3)
    return fig


Labels = dict[int, list[dict[str, Any]]]


def load_labels(run: str | Path) -> Labels:
    """step -> rows of labels/step<N>.jsonl (one row per labelled feature), in step order."""
    files = sorted((Path(run) / "labels").glob("step*.jsonl"), key=lambda p: int(p.stem[4:]))
    # split at "\n" only: the texts hold other line separators (U+2028, form feed), which splitlines() would cut at
    return {int(p.stem[4:]): [json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line] for p in files}


def label_scores(labels: Labels, part: str, key: str) -> tuple[list[float], list[float]]:
    """Per checkpoint the mean of `key` (detection, detection_control) over the features of `part`, and its
    standard error; features whose reply could not be read are left out."""
    means, errors = [], []
    for rows in labels.values():
        values = np.array([row[key] for row in rows if row["part"] == part and row[key] is not None], dtype=float)
        means.append(float(values.mean()))
        errors.append(float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0)
    return means, errors


def category_shares(labels: Labels, part: str) -> np.ndarray:
    """[step, category] share of the labelled features of `part` in each category of the labelling model."""
    rows = [[sum(row["category"] == c for row in found if row["part"] == part) for c in CATEGORIES] for found in labels.values()]
    counts = np.array(rows, dtype=float)
    return counts / counts.sum(1, keepdims=True).clip(min=1)


def fig_label_scores(labels: Labels) -> Figure:
    steps = list(labels)
    styles = {"detection": ("#007E80", "o", "Own Label"), "detection_control": ("#505963", "s", "Label of Another Feature")}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.1), layout="constrained", sharey=True)
    for ax, (part, title), letter in zip(axes, PARTS.items(), "ab"):
        for key, (color, marker, name) in styles.items():
            mean, error = (100 * np.array(x) for x in label_scores(labels, part, key))
            ax.fill_between(_x(steps), mean - error, mean + error, color=color, alpha=0.12, linewidth=0)
            ax.plot(_x(steps), mean, color=color, marker=marker, markersize=2, linewidth=0.8, label=name)
        ax.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")      # chance: half of the examples are active
        ax.set_title(f"({letter}) {title}")
        ax.grid(axis="y")
        _step_axis(ax, steps, tokens=PYTHIA_TOKENS)
    axes[0].set_ylabel("Detection Accuracy (%)")
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncols=2)
    return fig


def fig_label_categories(labels: Labels) -> Figure:
    steps = list(labels)
    names = {"qa": "QA", "math": "Math", "coding": "Coding", "general": "General", "other": "Other"}
    colors = [COLORS[c] if c in COLORS else COLORS["none"] for c in CATEGORIES]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.2), layout="constrained", sharey=True)
    for ax, (part, title), letter in zip(axes, PARTS.items(), "ab"):
        ax.stackplot(_x(steps), 100 * category_shares(labels, part).T, colors=colors,
                     labels=[names[c] for c in CATEGORIES], linewidth=0)
        ax.set_title(f"({letter}) {title}")
        ax.set_ylim(0, 100)
        _step_axis(ax, steps, tokens=PYTHIA_TOKENS)
    axes[0].set_ylabel("Labelled Features (%)")
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncols=len(CATEGORIES))
    return fig


def examples(run: str | Path, corpus_file: str | Path, step: int, part: str, layer: int, component: int, side: int,
             head: int = 0, count: int = 10, context: int = 12) -> list[dict[str, Any]]:
    """The top tokens of one feature: activation, class, and the text before and at the token."""
    from transformers import AutoTokenizer

    run = Path(run)
    meta = json.loads((run / "meta.json").read_text())
    corpus = load_file(str(corpus_file))
    summary = json.loads((Path(corpus_file).parent / "corpus.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(summary["tokenizer"])
    name = f"L{layer}.down" if part == "down" else f"L{layer}.H{head}.ov"
    index = feature_index(meta, name) + component
    saved = load_file(str(run / "steps" / f"step{step}.safetensors"))
    rows = []
    for value, position in zip(saved["top_val"][index, side, :count].tolist(), saved["top_pos"][index, side, :count].tolist()):
        window, offset = divmod(position, meta["width"])
        tokens = corpus["tokens"][window].tolist()
        rows.append({"activation": round(value, 3), "class": TEXT_CLASSES[int(corpus["class"][window])],
                     "source": summary["sources"][window],
                     "before": tokenizer.decode(tokens[max(0, offset - context) : offset]),
                     "token": tokenizer.decode(tokens[offset : offset + 1]),
                     "after": tokenizer.decode(tokens[offset + 1 : min(int(corpus["length"][window]), offset + 4)])})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="output directory of run_svd_features.py")
    parser.add_argument("--svd", help="output directory of run_svd_dynamics.py (for the transitions)")
    parser.add_argument("--labels", help="output directory of run_svd_labels.py (for the label figures)")
    parser.add_argument("--figs", default="figs/svd")
    parser.add_argument("--examples", nargs=5, metavar=("STEP", "PART", "LAYER", "COMPONENT", "SIDE"),
                        help="print the top tokens of one feature; SIDE is + or -; PART down, or ov:<head>")
    parser.add_argument("--corpus", default="data/svd_corpus/corpus.safetensors")
    args = parser.parse_args(argv)
    if args.examples:
        step, part, layer, component, side = args.examples
        kind, _, head = part.partition(":")
        for row in examples(args.run, args.corpus, int(step), kind, int(layer), int(component), "+-".index(side), int(head or 0)):
            print(json.dumps(row, ensure_ascii=False))
        return
    _style()
    meta, labels = load(args.run)
    out = Path(args.figs)
    out.mkdir(parents=True, exist_ok=True)
    figures = {"feat_classes": fig_classes(meta, labels)}
    figures |= {f"feat_classes-s{share:g}": fig_classes(meta, relabel(args.run, share)) for share in SHARES if share != 0.5}
    if args.svd:
        figures["feat_transitions"] = fig_transitions(transitions(meta, labels, args.svd))
    if args.labels:
        texts = load_labels(args.labels)
        figures |= {"feat_label_scores": fig_label_scores(texts), "feat_label_categories": fig_label_categories(texts)}
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(out / f"{name}.pdf", flush=True)


if __name__ == "__main__":
    main()
