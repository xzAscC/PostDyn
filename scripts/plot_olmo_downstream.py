"""The OLMo models as figure d2 shows Pythia (figure_downstream of plot_tokens_per_param.py): the attention's part of
the update on top, the loss on the pretraining data and the downstream tasks below, one line per model, one figure
per family (OLMo 2, OLMo 3) and x axis:

  <family>-attention-downstream.svg            by training tokens
  <family>-attention-downstream-per_param.svg  by training tokens per parameter
  <family>-attention-downstream-step.svg       by step

The attention's part comes from <runs>/<run>/shares.jsonl and the loss from <runs>/<run>/loss.jsonl, for the runs of
OLMO (run_checkpoint_pass.py); the tasks from <results>/<model>.jsonl (collect_olmo_evals.py), the 30 checkpoints of
the first pretraining stage (the final model is left out: it comes after the later stages). A checkpoint listed in the run's excluded.json is
left out of every panel, and the segment from it out of the attention's part: OLMo 2 13B steps 4000, 6000 and 11000
(a loss of 8.4-9.5 where the checkpoints around them have 2.5-2.8) and 25000 (2.60 against 2.40 and 2.37): a loss
more than 0.04 above the mean of its two neighbours, and the tasks drop with it. OLMo 2 32B step 535000 is 0.06 above
too but is kept: 2.049, 1.975, 1.782 falls all the way, at uneven spacing into the anneal. Each family is scored
by its own paper's groups of tasks (PANELS), as OLMES defines them (oe_eval/configs/task_suites.py): for OLMo 2,
core_9mcqa, MMLU, olmo_2_generative and olmo_2_heldout; for OLMo 3, OlmoBaseEval's Base Easy (bits per byte), Base
Main and Held-out, without the tasks that execute code and without Deepmind Math (not run). A panel's value at a
checkpoint is the mean over its members, a member's the mean over its tasks (or weighted by the tasks' instances,
"micro", where OLMES says so); a checkpoint without every task of a panel has no value there. Each panel gives r-bar
over the pairs of models that share enough of the per-parameter axis, on every axis the same pairs (panel_rs).

  uv run python scripts/plot_olmo_downstream.py --results results/olmo-evals --runs logs/pass --figs figs/olmo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from postdyn.persistence import read_jsonl  # noqa: E402
from scripts.plot_svd_dynamics import FULL, MUTED, _style, excluded_steps, token_label  # noqa: E402
from scripts.plot_svd_sizes import Series, mean_aligned_r  # noqa: E402
from scripts.plot_tokens_per_param import (CHINCHILLA, OLMO, OLMO_COLOR, _decade_ticks, families,  # noqa: E402
                                           olmo_curves, pair_rs, shared_pairs, signed)

DOWN, UP = " $\\downarrow$", " $\\uparrow$"      # lower or higher is better

# the MMLU subjects by category (oe_eval/data/mmlu_tasks.py)
MMLU_STEM = ("abstract_algebra astronomy college_biology college_chemistry college_computer_science "
             "college_mathematics college_physics computer_security conceptual_physics electrical_engineering "
             "elementary_mathematics high_school_biology high_school_chemistry high_school_computer_science "
             "high_school_mathematics high_school_physics high_school_statistics machine_learning").split()
MMLU_HUMANITIES = ("formal_logic high_school_european_history high_school_us_history high_school_world_history "
                   "international_law jurisprudence logical_fallacies moral_disputes moral_scenarios philosophy "
                   "prehistory professional_law world_religions").split()
MMLU_SOCIAL = ("econometrics high_school_geography high_school_government_and_politics high_school_macroeconomics "
               "high_school_microeconomics high_school_psychology human_sexuality professional_psychology "
               "public_relations security_studies sociology us_foreign_policy").split()
MMLU_OTHER = ("anatomy business_ethics clinical_knowledge college_medicine global_facts human_aging management "
              "marketing medical_genetics miscellaneous nutrition professional_accounting professional_medicine "
              "virology").split()
MMLU = MMLU_STEM + MMLU_HUMANITIES + MMLU_SOCIAL + MMLU_OTHER
CORE_9 = "arc_challenge arc_easy boolq csqa hellaswag openbookqa piqa socialiqa winogrande".split()
AGI_EVAL = "aqua-rat gaokao-english logiqa-en lsat-ar lsat-lr lsat-rc sat-en sat-math".split()      # English
BBH = ("boolean_expressions causal_judgement date_understanding disambiguation_qa dyck_languages formal_fallacies "
       "geometric_shapes hyperbaton logical_deduction_five_objects logical_deduction_seven_objects "
       "logical_deduction_three_objects movie_recommendation multistep_arithmetic_two navigate object_counting "
       "penguins_in_a_table reasoning_about_colored_objects ruin_names salient_translation_error_detection snarks "
       "sports_understanding temporal_sequences tracking_shuffled_objects_five_objects "
       "tracking_shuffled_objects_seven_objects tracking_shuffled_objects_three_objects web_of_lies word_sorting").split()
MMLU_PRO = ["biology", "business", "chemistry", "computer science", "economics", "engineering", "health", "history",
            "law", "math", "other", "philosophy", "physics", "psychology"]      # one name with a space, as in OLMES
MATH = ("algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra "
        "precalculus").split()
BASIC_SKILLS = "arithmetic coding common_knowledge logical_reasoning pattern string_operations".split()
MT_MBPP = "bash c cpp csharp go haskell java javascript matlab php python r ruby rust scala swift typescript".split()
GEN2MC = "coqa drop jeopardy naturalqs squad".split()


class Member(NamedTuple):
    """Tasks (by OLMES alias) scored as one: their mean, or with micro their mean weighted by instances."""
    aliases: tuple[str, ...]
    micro: bool = False


class Panel(NamedTuple):
    title: str
    members: tuple[Member, ...]
    metric: str = "primary_score"


def one(*aliases: str) -> tuple[Member, ...]:
    """Each alias a member of its own."""
    return tuple(Member((alias,)) for alias in aliases)


def group(template: str, names: list[str], micro: bool = False) -> Member:
    return Member(tuple(template.format(name) for name in names), micro)


# OLMo 2 (Table 6 of the paper): the development tasks in both formats, the generative ones and the held-out ones
OLMO2 = (
    Panel("Core 9 MCQA RC" + UP, one(*(f"{t}:rc::olmes" for t in CORE_9))),
    Panel("Core 9 MCQA MC" + UP, one(*(f"{t}:mc::olmes" for t in CORE_9))),
    Panel("MMLU RC" + UP, (group("mmlu_{}:rc::olmes", MMLU),)),
    Panel("MMLU MC" + UP, (group("mmlu_{}:mc::olmes", MMLU),)),
    Panel("CoQA" + UP, one("coqa::olmes")),
    Panel("SQuAD" + UP, one("squad::olmes")),
    Panel("Jeopardy" + UP, one("jeopardy::olmes")),
    Panel("NaturalQs" + UP, one("naturalqs::olmes")),
    Panel("DROP" + UP, one("drop::olmes")),
    Panel("AGIEval" + UP, (group("agi_eval_{}:1shot::olmes", AGI_EVAL),)),
    Panel("BBH" + UP, (group("bbh_{}:cot-v1::olmes", BBH),)),
    Panel("GSM8K" + UP, one("gsm8k::olmes")),
    Panel("MMLU Pro" + UP, (group("mmlu_pro_{}:mc::none", MMLU_PRO, micro=True),)),
    Panel("TriviaQA" + UP, one("triviaqa::olmes")),
)
# the QA tasks of OLMo 3's Base Easy, in bits per byte (bpb) or by accuracy (rc)
_QA = {
    "rc": (Member(("arc_easy:rc::olmes:full", "arc_challenge:rc::olmes:full")), group("mmlu_{}:rc::olmes", MMLU),
           *one(*(f"{t}:rc::olmes:full" for t in "csqa hellaswag winogrande socialiqa piqa".split()),
                *(f"{t}:rc::gen2mc:xlarge" for t in GEN2MC), "sciq:rc::olmo3", "qasper_yesno:rc::olmes"),
           group("basic_skills_{}:rc::olmes", BASIC_SKILLS),
           *one("lab_bench_dbqa", "lab_bench_protocolqa", "lambada", "medmcqa:rc::none", "medqa_en:rc::none",
                "sciriff_yesno:rc::olmes")),
    "bpb": (Member(("arc_easy:rc:bpb::olmes:full", "arc_challenge:rc:bpb::olmes:full")),
            group("mmlu_{}:rc:bpb::olmes", MMLU),
            *one(*(f"{t}:rc:bpb::olmes:full" for t in "csqa hellaswag winogrande socialiqa piqa".split()),
                 *(f"{t}:rc:bpb::gen2mc:xlarge" for t in GEN2MC), "sciq:rc:bpb::olmo3", "qasper_yesno:rc:bpb::olmes"),
            group("basic_skills_{}:rc:bpb::olmes", BASIC_SKILLS),
            *one("lab_bench_dbqa:bpb", "lab_bench_protocolqa:bpb", "lambada:bpb", "medmcqa:rc:bpb::none",
                 "medqa_en:rc:bpb::none", "sciriff_yesno:rc:bpb::olmes")),
}
# OLMo 3 (OlmoBaseEval, the suites olmo3:base_easy:*, olmo3:base:* and olmo3:heldout of OLMES); Math with one sample
# per problem, as run (OLMES: 8 and 4)
OLMO3 = (
    Panel("QA BPB" + DOWN, _QA["bpb"], "bits_per_byte_corr"),
    Panel("Math BPB" + DOWN, (group("minerva_math_{}:bpb::olmes", MATH),), "bits_per_byte_corr"),
    Panel("Code BPB" + DOWN, (*one("codex_humaneval:3shot:bpb::none", "mbpp:3shot:bpb::none"),
                              group("mt_mbpp_v2fix:{}", MT_MBPP)), "bits_per_byte_corr"),
    Panel("QA RC" + UP, _QA["rc"]),
    Panel("MC STEM" + UP, (Member(("arc_easy:mc::xlarge", "arc_challenge:mc::xlarge")),
                           group("mmlu_{}:mc::olmes", MMLU_STEM),
                           *one("medmcqa:mc::none", "medqa_en:mc::none", "sciq:mc::xlarge"))),
    Panel("MC Non-STEM" + UP, (group("mmlu_{}:mc::olmes", MMLU_HUMANITIES), group("mmlu_{}:mc::olmes", MMLU_SOCIAL),
                               group("mmlu_{}:mc::olmes", MMLU_OTHER),
                               *one(*(f"{t}:mc::xlarge" for t in "csqa piqa socialiqa".split()),
                                    *(f"{t}:mc::gen2mc:xlarge" for t in GEN2MC)))),
    Panel("GenQA" + UP, (*one("hellaswag:rc::xlarge", "winogrande:rc::xlarge", "lambada"),
                         group("basic_skills_{}:rc::olmes", BASIC_SKILLS),
                         *one(*(f"{t}::xlarge" for t in "drop jeopardy naturalqs squad coqa".split())))),
    Panel("Math" + UP, (*one("gsm8k::olmo3:n1:v2"),
                        Member(("gsm_symbolic::olmo3:n1:v2", "gsm_symbolic:p1::olmo3:n1:v2",
                                "gsm_symbolic:p2::olmo3:n1:v2")),
                        group("minerva_math_{}::olmes:n1:v2", MATH))),
    # not an OlmoBaseEval group (its subjects sit in MC STEM and MC Non-STEM): MMLU as OLMo 2's panel has it
    Panel("MMLU MC" + UP, (group("mmlu_{}:mc::olmes", MMLU),)),
    Panel("BBH" + UP, (group("bbh_{}:cot::olmo3:heldout", BBH, micro=True),)),
    Panel("MMLU Pro" + UP, (group("mmlu_pro_{}:mc::none", MMLU_PRO, micro=True),)),
)
PANELS = {"OLMo 2": OLMO2, "OLMo 3": OLMO3}
COLUMNS = {"OLMo 2": 5, "OLMo 3": 6}      # with the loss first: 3 x 5 and 2 x 6
LOSS = "Pretraining Loss" + DOWN
AXES = {"tokens": "Training Tokens", "per_param": "Training Tokens per Parameter", "step": "Step"}
SUFFIX = {"tokens": "", "per_param": "-per_param", "step": "-step"}


def slug(name: str) -> str:
    """"OLMo 2 7B" -> "olmo2-7b", the name of its results file."""
    family, size = name.rsplit(" ", 1)
    return f"{family.lower().replace(' ', '')}-{size.lower()}"


def score(rows: dict[str, dict], panel: Panel) -> float | None:
    """The panel's value from one checkpoint's rows (alias -> row), None if a task is missing."""
    values = []
    for member in panel.members:
        found = [rows.get(alias) for alias in member.aliases]
        if any(row is None or row.get(panel.metric) is None for row in found):
            return None
        scores = np.array([row[panel.metric] for row in found], dtype=float)
        weights = np.array([row["instances"] for row in found], dtype=float) if member.micro else None
        values.append(float(np.average(scores, weights=weights)))
    return float(np.mean(values))


def panel_series(results: Path, name: str, panels: tuple[Panel, ...], excluded: set[int]) -> dict[str, Series]:
    """title -> (steps, values) of one model from <results>/<model>.jsonl, the stage-1 checkpoints but the
    excluded ones in step order, a value in percent (bits per byte as they are). A task run in both groups (OLMo 3's
    basic_skills and lambada) keeps the row of group B, whatever the order of the file; the two differ by under a
    point."""
    by_step: dict[int, dict[str, dict]] = {}
    for row in read_jsonl(results / f"{slug(name)}.jsonl"):
        if row["step"] is not None and row["step"] not in excluded:      # the final model: after the later stages
            kept = by_step.setdefault(row["step"], {})
            if row["alias"] not in kept or row.get("group", "") >= kept[row["alias"]].get("group", ""):
                kept[row["alias"]] = row      # of a task run in both groups, the row of group B
    found = {}
    for panel in panels:
        points = [(step, score(by_step[step], panel)) for step in sorted(by_step)]
        scale = 1 if panel.metric == "bits_per_byte_corr" else 100
        found[panel.title] = ([s for s, v in points if v is not None], [scale * v for _, v in points if v is not None])
    return found


def run_loss(runs: Path, name: str) -> Series:
    """(steps, loss on the pretraining data) of the model's run, from step 1 on (step 0 has no place on a log
    axis), without the excluded steps (excluded.json, or a record marked "excluded")."""
    run = runs / OLMO[name][0]
    records = sorted((r["step"], r["pre"]["loss"]) for r in read_jsonl(run / "loss.jsonl")
                     if r["step"] >= 1 and not r.get("excluded") and r["step"] not in excluded_steps(run))
    return [s for s, _ in records], [v for _, v in records]


def on_axis(curves: dict[str, Series], axis: str) -> list[Series]:
    """The curves (name -> (steps, values)) with x in training tokens, tokens per parameter or steps."""
    found = []
    for name, (steps, values) in curves.items():
        _, per_step, params = OLMO[name]
        x = np.asarray(steps, dtype=float) * {"tokens": per_step, "per_param": per_step / params, "step": 1}[axis]
        found.append((list(x), list(values)))
    return found


def panel_rs(curves: dict[str, Series], axis: str) -> list[float]:
    """aligned_r between the models of one panel on one axis, over the pairs that share enough of the
    per-parameter axis (shared_pairs) and have an r on every axis, so that the axes compare like with like."""
    curves = {name: c for name, c in curves.items() if len(c[0]) >= 2}
    pairs = shared_pairs(on_axis(curves, "per_param"))
    rs = {a: pair_rs(on_axis(curves, a), pairs) for a in AXES}
    return [r for r, *others in zip(rs[axis], *(rs[a] for a in AXES if a != axis))
            if np.isfinite(r) and all(np.isfinite(o) for o in others)]


def axis_label(axis: str):
    if axis == "tokens":
        return token_label
    if axis == "step":
        return lambda x: rf"$10^{{{round(np.log10(x))}}}$"
    return lambda x: f"{x:g}"


def figure(family: str, attention: dict[str, Series], loss: dict[str, Series],
           tasks: dict[str, dict[str, Series]], axis: str) -> Figure:
    """The attention's part (name -> attention_part) across the top, then the loss (name -> run_loss) and the
    panels of the family (tasks: name -> panel_series), one line per model, on one x axis."""
    titles = [LOSS] + [panel.title for panel in PANELS[family]]
    columns = COLUMNS[family]
    rows = -(-len(titles) // columns)
    fig = plt.figure(figsize=(FULL * 1.6, FULL * (0.42 + 0.29 * rows)), layout="constrained")
    grid = fig.add_gridspec(rows + 1, columns, height_ratios=[1.2] + [1] * rows)
    top = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[1 + k // columns, k % columns], sharex=top) for k in range(len(titles))]
    series = on_axis(attention, axis)
    for name, (x, part) in zip(attention, series):
        top.plot(x, 100 * np.array(part), color=OLMO_COLOR[name], linewidth=0.9, marker="o", ms=1.2, label=name)
    top.axhline(50, color=MUTED, linewidth=0.5, linestyle="--")      # an even split
    top.set_title("Attention's Part of the Update (%)")
    pairs = len(series) * (len(series) - 1) // 2
    top.text(1.0, 1.0, rf"$\bar{{r}}$ = {signed(mean_aligned_r(series))} ({pairs})", transform=top.transAxes,
             ha="right", va="bottom", fontsize=6.5, color=MUTED)
    top.grid(axis="y")
    xs = [v for x, _ in series for v in x]
    for k, (ax, title) in enumerate(zip(axes, titles)):
        curves = loss if title == LOSS else {name: found[title] for name, found in tasks.items()}
        for name, (x, y) in zip(curves, on_axis(curves, axis)):
            ax.plot(x, y, color=OLMO_COLOR[name], linewidth=0.7, marker="o", ms=1.0)
            xs += x
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(title, pad=9)
        rs = panel_rs(curves, axis)
        ax.text(0.0, 1.01, rf"$\bar{{r}}$ = {signed(np.mean(rs))} ({len(rs)})" if rs else "no pair",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color=MUTED)
        ax.grid(axis="y")
        if k + columns < len(titles):      # a panel below it carries the x labels
            ax.tick_params(labelbottom=False)
    if axis == "per_param":      # where a compute-optimal run of each size would stop
        for ax in [top, *axes]:
            ax.axvline(CHINCHILLA, color=MUTED, linewidth=0.6, linestyle=":")
        top.text(CHINCHILLA * 1.15, 0.97, f"{CHINCHILLA} (Chinchilla)", transform=top.get_xaxis_transform(),
                 ha="left", va="top", fontsize=6, color=MUTED)
    top.set_xscale("log")      # shared by every panel
    top.set_xlim(min(xs), max(xs))
    _decade_ticks(top, axis_label(axis), most=3)
    fig.supxlabel(AXES[axis], fontsize=plt.rcParams["axes.labelsize"])
    handles, names = top.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=len(names), handlelength=1.2, columnspacing=0.9)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/olmo-evals"))
    parser.add_argument("--runs", type=Path, default=Path("logs/pass"))
    parser.add_argument("--figs", type=Path, default=Path("figs/olmo"))
    args = parser.parse_args(argv)
    _style()
    args.figs.mkdir(parents=True, exist_ok=True)
    attention = olmo_curves(args.runs)
    for family, names in families().items():
        tasks = {name: panel_series(args.results, name, PANELS[family], excluded_steps(args.runs / OLMO[name][0]))
                 for name in names}
        loss = {name: run_loss(args.runs, name) for name in names}
        for name in names:
            counts = ", ".join(f"{len(steps)}" for steps, _ in tasks[name].values())
            print(f"{name}: checkpoints per panel {counts}")
        for axis, suffix in SUFFIX.items():
            for title in [LOSS] + [panel.title for panel in PANELS[family]]:
                curves = loss if title == LOSS else {name: tasks[name][title] for name in names}
                rs = panel_rs(curves, axis)
                print(f"{family} {axis} {title}: r-bar " + (f"{np.mean(rs):.3f} over {len(rs)}" if rs else "none"))
            fig = figure(family, {name: attention[name] for name in names}, loss, tasks, axis)
            fig.savefig(args.figs / f"{family.lower().replace(' ', '')}-attention-downstream{suffix}.svg",
                        transparent=True)
            plt.close(fig)


if __name__ == "__main__":
    main()
