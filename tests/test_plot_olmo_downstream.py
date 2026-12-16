import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts import plot_olmo_downstream as pod
from scripts import plot_tokens_per_param as ptp
from scripts.plot_pass_metrics import _log_y


def _write(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_the_task_groups_have_their_olmes_sizes() -> None:
    assert (len(pod.MMLU), len(pod.MMLU_STEM), len(pod.BBH), len(pod.MMLU_PRO), len(pod.AGI_EVAL)) == (57, 18, 27, 14, 8)
    assert len(set(pod.MMLU)) == 57
    qa = {panel.title: panel for panel in pod.OLMO3}
    # Base Easy's QA suite has 21 members in both forms (olmo3:base_easy:qa_rc, qa_bpb)
    assert len(qa["QA BPB" + pod.DOWN].members) == len(qa["QA RC" + pod.UP].members) == 21
    assert all(":bpb" in alias or alias.endswith("bpb") for m in qa["QA BPB" + pod.DOWN].members for alias in m.aliases)


def test_score_averages_members_and_micro_weights_by_instances() -> None:
    panel = pod.Panel("t", (pod.Member(("a", "b")), pod.Member(("c", "d"), micro=True)))
    rows = {"a": {"primary_score": 0.2, "instances": 1}, "b": {"primary_score": 0.4, "instances": 1},
            "c": {"primary_score": 1.0, "instances": 3}, "d": {"primary_score": 0.0, "instances": 1}}
    assert pod.score(rows, panel) == pytest.approx((0.3 + 0.75) / 2)
    del rows["d"]
    assert pod.score(rows, panel) is None      # a task missing: no value


def test_panel_series_leaves_out_the_final_model_and_excluded_steps(tmp_path: Path) -> None:
    panels = (pod.Panel("Acc", pod.one("x")), pod.Panel("Bpb", pod.one("x:bpb"), "bits_per_byte_corr"))
    rows = [{"step": step, "alias": alias, "primary_score": 0.5, "bits_per_byte_corr": 0.8, "instances": 1}
            for step in (1000, 2000, 3000, None) for alias in ("x", "x:bpb")]
    _write(tmp_path / "olmo2-7b.jsonl", [r for r in rows if not (r["step"] == 3000 and r["alias"] == "x:bpb")])
    found = pod.panel_series(tmp_path, "OLMo 2 7B", panels, excluded={2000})
    assert found["Acc"] == ([1000, 3000], [50.0, 50.0])      # in percent
    assert found["Bpb"] == ([1000], [0.8])      # as it is; step 3000 has no bpb


def test_run_loss_drops_step_0_and_the_excluded_steps(tmp_path: Path) -> None:
    run = tmp_path / ptp.OLMO["OLMo 2 13B"][0]
    _write(run / "loss.jsonl", [{"step": s, "pre": {"loss": l}} for s, l in ((0, 12.0), (1000, 3.0), (2000, 9.0), (3000, 2.5))])
    (run / "excluded.json").write_text("[2000]")
    assert pod.run_loss(tmp_path, "OLMo 2 13B") == ([1000, 3000], [3.0, 2.5])


def test_olmo_curves_leave_out_an_excluded_step_and_the_segment_from_it(tmp_path: Path) -> None:
    for name, (run, _, _) in ptp.OLMO.items():
        _write(tmp_path / run / "shares.jsonl", [
            {"step": s, "prev": s - 1000, "shares": {"q": {"L0.attn": 1.0}, "share": {"L0.attn": 0.4, "L0.mlp": 0.6}},
             **({"excluded": "bad shards"} if name == "OLMo 2 7B" and s == 3000 else {})}
            for s in (1000, 2000, 3000, 4000)])
    (tmp_path / ptp.OLMO["OLMo 2 13B"][0] / "excluded.json").write_text("[2000]")
    curves = ptp.olmo_curves(tmp_path)
    assert curves["OLMo 2 13B"][0] == [1000, 4000]
    assert curves["OLMo 2 7B"][0] == [1000, 2000]      # a record marked excluded, as circuit_shares
    assert curves["OLMo 2 32B"][0] == [1000, 2000, 3000, 4000]


def test_on_axis_gives_tokens_tokens_per_parameter_and_steps() -> None:
    _, per_step, params = ptp.OLMO["OLMo 2 32B"]
    curves = {"OLMo 2 32B": ([1000, 2000], [1.0, 2.0])}
    assert pod.on_axis(curves, "tokens")[0][0] == [1000 * per_step, 2000 * per_step]
    assert pod.on_axis(curves, "per_param")[0][0] == pytest.approx([1000 * per_step / params, 2000 * per_step / params])
    assert pod.on_axis(curves, "step")[0][0] == [1000, 2000]


def _family(tmp_path: Path, family: str) -> tuple[dict, dict, dict]:
    names = ptp.families()[family]
    steps = [1000 * 2**k for k in range(8)]
    attention = {name: (steps, list(np.linspace(0.5, 0.4, len(steps)))) for name in names}
    loss = {name: (steps, list(np.linspace(4, 2, len(steps)) + 0.1 * i)) for i, name in enumerate(names)}
    tasks = {name: {panel.title: (steps, list(np.linspace(10, 60, len(steps)) + i)) for panel in pod.PANELS[family]}
             for i, name in enumerate(names)}
    return attention, loss, tasks


@pytest.mark.parametrize("family", ["OLMo 2", "OLMo 3"])
@pytest.mark.parametrize("axis", ["tokens", "per_param", "step"])
def test_the_figure_has_the_attention_on_top_and_a_panel_per_group(tmp_path: Path, family: str, axis: str) -> None:
    fig = pod.figure(family, *_family(tmp_path, family), axis)
    titles = [next((t for loc in ("left", "center") if (t := ax.get_title(loc))), "") for ax in fig.axes]
    assert titles[0].startswith("Attention")
    assert titles[1:] == [pod.LOSS] + [panel.title for panel in pod.PANELS[family]]
    assert all(ax.get_xlim() == fig.axes[0].get_xlim() for ax in fig.axes)
    chinchilla = [any(list(line.get_xdata()) == [ptp.CHINCHILLA] * 2 for line in ax.get_lines()) for ax in fig.axes]
    assert chinchilla == [axis == "per_param"] * len(fig.axes)
    plt.close(fig)


def test_panel_rs_compare_the_same_pairs_on_every_axis() -> None:
    steps = [1000 * 2**k for k in range(8)]
    curves = {name: (steps, list(np.linspace(10, 60, 8) ** (1 + i / 4))) for i, name in enumerate(ptp.families()["OLMo 2"])}
    counts = {axis: len(pod.panel_rs(curves, axis)) for axis in pod.AXES}
    assert len(set(counts.values())) == 1 and counts["tokens"] > 0
    curves["OLMo 2 1B"] = ([1000], [5.0])      # one point: in no pair
    assert len(pod.panel_rs(curves, "tokens")) < counts["tokens"]


def test_main_draws_three_axes_per_family(tmp_path: Path) -> None:
    runs, results = tmp_path / "runs", tmp_path / "results"
    steps = [1000 * 2**k for k in range(8)]
    for name, (run, _, _) in ptp.OLMO.items():
        _write(runs / run / "shares.jsonl", [{"step": s, "shares": {"q": {"L0.attn": 1.0},
                                                                     "share": {"L0.attn": 0.4, "L0.mlp": 0.6}}} for s in steps])
        _write(runs / run / "loss.jsonl", [{"step": s, "pre": {"loss": 3.0 - 0.1 * k}} for k, s in enumerate(steps)])
        family = name.rsplit(" ", 1)[0]
        aliases = {alias for panel in pod.PANELS[family] for m in panel.members for alias in m.aliases}
        _write(results / f"{pod.slug(name)}.jsonl", [
            {"step": s, "alias": alias, "primary_score": 0.1 * k, "bits_per_byte_corr": 1.0 - 0.1 * k, "instances": 1}
            for k, s in enumerate(steps) for alias in aliases])
    pod.main(["--results", str(results), "--runs", str(runs), "--figs", str(tmp_path / "figs")])
    assert {f.name for f in (tmp_path / "figs").iterdir()} == {
        f"{family}-attention-downstream{suffix}.svg" for family in ("olmo2", "olmo3")
        for suffix in ("", "-per_param", "-step")}


def test_log_y_labels_minor_ticks_below_one() -> None:
    fig, ax = plt.subplots()
    ax.plot([1, 2], [0.12, 0.45])
    _log_y(ax)
    labels = [ax.yaxis.get_minor_formatter()(y, 0) for y in (0.2, 0.3, 0.4, 0.5)]
    assert labels == ["0.2", "0.3", "", "0.5"]
    plt.close(fig)


def test_a_task_run_in_both_groups_keeps_the_row_of_group_b(tmp_path: Path) -> None:
    rows = [{"step": 1000, "alias": "x", "group": group, "primary_score": score, "instances": 1}
            for group, score in (("B", 0.6), ("A", 0.2))]      # B first: the order of the file does not decide
    _write(tmp_path / "olmo3-7b.jsonl", rows)
    assert pod.panel_series(tmp_path, "OLMo 3 7B", (pod.Panel("Acc", pod.one("x")),), set())["Acc"] == ([1000], [60.0])
