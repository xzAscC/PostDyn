from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts.plot_svd_dynamics import PYTHIA_TOKENS
from scripts import plot_tokens_per_param as ptp
from scripts.plot_tokens_per_param import PARAMS, main, on_axis

# hidden size and layers of each size, from its config.json (the MLP is 4 d wide)
SHAPES = {"14m": (128, 6), "31m": (256, 6), "70m": (512, 6), "160m": (768, 12), "410m": (1024, 24),
          "1b": (2048, 16), "1.4b": (2048, 24), "2.8b": (2560, 32), "6.9b": (4096, 32), "12b": (5120, 36)}
VOCAB = {"6.9b": 50432, "12b": 50688}      # the others 50304


@pytest.mark.parametrize("size", list(SHAPES))
def test_params_follow_the_config(size: str) -> None:
    d, layers = SHAPES[size]
    ff = 4 * d
    inner = layers * (4 * d * d + 2 * d * ff + 9 * d + ff) + 2 * d
    assert PARAMS[size] == (inner + 2 * VOCAB.get(size, 50304) * d, inner)


def test_on_axis_divides_the_tokens_by_the_parameters() -> None:
    curves = {"70m": ([1000, 2000], [0.6, 0.5])}
    assert on_axis(curves, per_param=False) == [([1000 * PYTHIA_TOKENS, 2000 * PYTHIA_TOKENS], [0.6, 0.5])]
    (x, _), = on_axis(curves, per_param=True)      # all parameters by default
    assert x == pytest.approx([1000 * PYTHIA_TOKENS / 70_426_624, 2000 * PYTHIA_TOKENS / 70_426_624])
    (x, _), = on_axis(curves, per_param=True, embeddings=False)
    assert x == pytest.approx([1000 * PYTHIA_TOKENS / 18_915_328, 2000 * PYTHIA_TOKENS / 18_915_328])


STEPS = [2**k for k in range(10)] + list(range(1000, 6000, 1000))


def _run(root: Path, size: str, shift: float) -> Path:
    """A run whose attention's part is the same bump at step 64 for every size, shifted up by `shift`."""
    run = root / f"pythia-{size}-pass"
    run.mkdir()
    records = []
    for prev, step in zip([0, *STEPS], STEPS):
        attn = 0.4 + shift + 0.2 * math.exp(-((math.log(step) - math.log(64)) ** 2))
        records.append({"final": 143000, "step": step, "prev": prev,
                        "shares": {"q": {"L0.attn": 1.0, "L0.mlp": 1.0}, "share": {"L0.attn": attn, "L0.mlp": 1 - attn}}})
    (run / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return run


def test_main_aligns_by_tokens_and_by_tokens_per_parameter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # given out of order; the curves are the same in tokens, so they agree fully there and less per parameter
    runs = [str(_run(tmp_path, size, shift)) for size, shift in (("1.4b", 0.1), ("410m", 0.0), ("1b", 0.05))]
    main([*runs, "--figs", str(tmp_path / "figs")])
    assert sorted(f.name for f in (tmp_path / "figs").iterdir()) == ["pythia-tokens_per_param-1b.svg",
                                                                    "pythia-tokens_per_param.svg"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("3 sizes from 410m") and lines[1].startswith("2 sizes from 1b")
    for line in lines:
        rs = dict(re.findall(r"(tokens|per parameter|outside the embeddings) (-?[\d.]+)", line))
        assert float(rs["tokens"]) == pytest.approx(1.0)
        assert float(rs["per parameter"]) < 0.95 and float(rs["outside the embeddings"]) < 0.95


def test_main_refuses_a_size_without_a_parameter_count(tmp_path: Path) -> None:
    runs = [str(_run(tmp_path, size, 0.0)) for size in ("70m", "70m-deduped")]
    with pytest.raises(SystemExit):
        main([*runs, "--figs", str(tmp_path / "figs")])


ALL = ["0.001", "0.01", "0.1", "1", "10", "100", "1000", "10000"]


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize(("most", "labels"), [(None, ALL), (8, ALL),
                                              (5, ["", "0.01", "", "1", "", "100", "", "10000"]),
                                              (4, ["", "0.01", "", "1", "", "100", "", "10000"]),
                                              (3, ["0.001", "", "", "1", "", "", "1000", ""])])
def test_decade_ticks_label_every_decade_or_every_second(axis: str, most: int | None, labels: list[str]) -> None:
    import matplotlib.pyplot as plt

    from scripts.plot_tokens_per_param import _decade_ticks

    fig, ax = plt.subplots()
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(7e-4, 2e4)      # eight decades, as tokens per parameter from step 1
    ax.set_ylim(7e-4, 2e4)
    getattr(ax, f"set_{'y' if axis == 'x' else 'x'}lim")(1, 2)      # the other axis has no decade to label
    _decade_ticks(ax, lambda v: f"{v:g}", axis=axis, most=most)
    which = getattr(ax, f"{axis}axis")
    texts = [t.get_text() for t in which.get_ticklabels()]
    minor = which.get_minorticklocs()
    plt.close(fig)
    assert texts == labels and len(minor) == 0


def test_pairs_need_min_shared_points_of_each_curve_in_their_shared_range() -> None:
    from scripts.plot_tokens_per_param import MIN_SHARED, shared_pairs
    x = [float(v) for v in range(1, 11)]
    for shift, counts in ((10 - MIN_SHARED, True), (11 - MIN_SHARED, False)):
        # shifted by `shift`, the two curves share 10 - shift points each
        assert bool(shared_pairs([(x, x), ([v + shift for v in x], x)])) is counts
    far = ([v * 100 for v in x], x)      # from 100 on: shares nothing with the others
    assert shared_pairs([(x, x), (x, x[::-1]), far]) == [(0, 1)]


def test_both_axes_compare_the_same_pairs_and_differ_in_their_r() -> None:
    from scripts.plot_tokens_per_param import panel_rs
    steps = [1000.0 * k for k in range(1, 16)]
    bump = [float(-(k - 8) ** 2) for k in range(1, 16)]
    # 14m and 31m share their tokens but, at about 2x the parameters, half of the per-parameter axis; 2.8b shares
    # none of it with either, so of the three pairs only one counts on either axis. The same bump in steps lines
    # up fully by tokens and not per parameter.
    found = {size: {("t", "m"): (steps, bump)} for size in ("14m", "31m", "2.8b")}
    (by_tokens,), (per_param,) = panel_rs(found, "t", "m", per_param=False), panel_rs(found, "t", "m", per_param=True)
    assert by_tokens == pytest.approx(1.0) and per_param < 0.5


def test_a_pair_flat_on_one_axis_is_left_out_on_both() -> None:
    from scripts.plot_tokens_per_param import panel_rs
    steps = [1000.0 * k for k in range(1, 31)]
    # 14m is flat over its first 15 checkpoints, beyond the per-parameter range 31m shares with it, but not overall
    flat_start = [0.5] * 15 + [0.5 + k for k in range(1, 16)]
    found = {"14m": {("t", "m"): (steps, flat_start)}, "31m": {("t", "m"): (steps, [float(k) for k in range(30)])}}
    assert panel_rs(found, "t", "m", per_param=False) == panel_rs(found, "t", "m", per_param=True) == []


def test_perplexities_are_compared_in_log() -> None:
    from scripts.plot_tokens_per_param import panel_rs
    steps = [1000.0 * k for k in range(1, 16)]
    # lines in log, so r = 1 there; in raw values one is a hockey stick and the other a sharper one
    found = {"14m": {("t", "perplexity"): (steps, [10.0 ** k for k in range(15)])},
             "31m": {("t", "perplexity"): (steps, [10.0 ** (2 * k) for k in range(15)])}}
    assert panel_rs(found, "t", "perplexity", per_param=False) == pytest.approx([1.0])
    found = {size: {("t", "acc"): panels[("t", "perplexity")]} for size, panels in found.items()}
    assert panel_rs(found, "t", "acc", per_param=False)[0] < 0.999      # the same values, not taken as perplexities


def test_same_steps_keeps_the_steps_of_every_panel() -> None:
    from scripts.plot_tokens_per_param import same_steps
    panels = {("loss", "loss"): ([1, 2, 1000, 2000], [9.0, 8.0, 3.0, 2.0]), ("sciq", "acc"): ([1000, 2000], [0.4, 0.5])}
    assert same_steps(panels) == {("loss", "loss"): ([1000, 2000], [3.0, 2.0]), ("sciq", "acc"): ([1000, 2000], [0.4, 0.5])}


STEPS_D = [2**k for k in range(10)] + list(range(1000, 21000, 1000))


def _downstream(root: Path, size: str) -> None:
    """Records whose every task is the same bump in steps, and a loss with more steps than the records."""
    from scripts.plot_downstream_evals import PANELS
    folder = root / "results" / f"pythia-{size}"
    folder.mkdir(parents=True)
    with open(folder / "records-p0.jsonl", "w") as f:
        for step in STEPS_D:
            value = 0.3 + 0.2 * math.exp(-((math.log(step) - math.log(64)) ** 2))
            tasks: dict = {}
            for task, metric, _ in PANELS[1:]:      # the perplexities over six decades, as from step 1
                tasks.setdefault(task, {})[metric] = 10 ** (30 * (value - 0.3)) if metric.endswith("perplexity") else value
            f.write(json.dumps({"step": step, "tasks": tasks}) + "\n")
    (root / f"pythia-{size}-pass" / "loss.jsonl").write_text("".join(
        json.dumps({"step": s, "pre": {"loss": 4 + math.exp(-((math.log(s + 1) - math.log(64)) ** 2))}}) + "\n"
        for s in [0, 3, *STEPS_D]))


def test_main_draws_the_downstream_tasks_of_the_sizes_with_records(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs = [str(_run(tmp_path, size, shift)) for size, shift in (("410m", 0.0), ("1b", 0.05), ("1.4b", 0.1))]
    for size in ("410m", "1b", "1.4b"):
        _downstream(tmp_path, size)
    main([*runs, "--figs", str(tmp_path / "figs"), "--downstream", str(tmp_path / "results"), "--loss", str(tmp_path)])
    assert {f.name for f in (tmp_path / "figs").iterdir()} >= {"pythia-sizes-attention-downstream.svg",
                                                              "pythia-sizes-attention-downstream-per_param.svg"}
    out = capsys.readouterr().out
    printed = dict(re.findall(r"downstream-(tokens|per_param) sciq/acc: mean r (-?[\d.]+) over 3 pairs", out))
    assert float(printed["tokens"]) == pytest.approx(1.0) and float(printed["per_param"]) < 0.95
    assert re.search(r"loss knee: 410m step \d+, 1b step \d+, 1.4b step \d+", out)


def test_main_refuses_downstream_records_of_fewer_than_two_sizes(tmp_path: Path) -> None:
    runs = [str(_run(tmp_path, size, 0.0)) for size in ("410m", "1b")]
    _downstream(tmp_path, "410m")
    with pytest.raises(SystemExit):
        main([*runs, "--figs", str(tmp_path / "figs"), "--downstream", str(tmp_path / "results"), "--loss", str(tmp_path)])


def test_olmo_axes_divide_tokens_by_parameters_and_keep_steps(tmp_path: Path) -> None:
    for name, (run, _, _) in ptp.OLMO.items():
        (tmp_path / run).mkdir()
        (tmp_path / run / "shares.jsonl").write_text("".join(
            json.dumps({"step": s, "shares": {"q": {"L0.attn": 1.0, "L0.mlp": 1.0},
                                              "share": {"L0.attn": a, "L0.mlp": 1 - a}}}) + "\n"
            for s, a in ((2000, 0.4), (1000, 0.5), (3000, 0.45))))
    curves = ptp.olmo_curves(tmp_path)
    assert curves["OLMo 3 7B"] == ([1000, 2000, 3000], [0.5, 0.4, 0.45])
    fig = ptp.figure_olmo(curves)
    _, per_step, params = ptp.OLMO["OLMo 3 32B"]
    lines = [{l.get_label(): list(l.get_xdata()) for l in ax.get_lines() if l.get_label() in ptp.OLMO} for ax in fig.axes]
    assert lines[0]["OLMo 3 32B"] == [1000 * per_step, 2000 * per_step, 3000 * per_step]
    assert lines[1]["OLMo 3 32B"] == pytest.approx([s * per_step / params for s in (1000, 2000, 3000)])
    assert lines[2]["OLMo 3 32B"] == [1000, 2000, 3000]
    plt.close(fig)


def _drawn(tmp_path: Path, per_param: bool):
    """The downstream figure of two sizes, with what it was drawn from."""
    runs = {size: _run(tmp_path, size, 0.0) for size in ("410m", "1b")}
    for size in runs:
        _downstream(tmp_path, size)
    found = {size: ptp.same_steps(ptp.downstream_series(tmp_path / "results", tmp_path, size, first=1)) for size in runs}
    attention = {size: ptp.attention_part(ptp.dynamics.load(run)) for size, run in runs.items()}
    knees = {"410m": 64, "1b": 2000}
    return ptp.figure_downstream(found, per_param, attention, knees), found, attention, knees


def test_the_layout_holds_every_panel_once() -> None:
    assert sorted(key for row in ptp.LAYOUT for key in row) == sorted((task, metric) for task, metric, _ in ptp.PANELS)


def test_the_attention_panel_tops_the_downstream_panels_on_one_x_axis(tmp_path: Path) -> None:
    fig, *_ = _drawn(tmp_path, True)
    assert len(fig.axes) == len(ptp.PANELS) + 1
    assert any(fig.axes[0].get_title(loc).startswith("Attention") for loc in ("left", "center"))
    assert all(ax.get_xlim() == fig.axes[0].get_xlim() for ax in fig.axes)
    plt.close(fig)


@pytest.mark.parametrize("per_param", [False, True])
def test_only_the_per_parameter_axis_marks_chinchilla_in_every_panel(tmp_path: Path, per_param: bool) -> None:
    fig, *_ = _drawn(tmp_path, per_param)
    marked = [any(list(line.get_xdata()) == [ptp.CHINCHILLA] * 2 for line in ax.get_lines()) for ax in fig.axes]
    assert marked == [per_param] * (len(ptp.PANELS) + 1)
    plt.close(fig)


def test_loss_knee_is_where_the_fast_drop_ends() -> None:
    steps = [2**k for k in range(10)] + list(range(1000, 144000, 1000))
    # flat to step 10, a straight drop on the log axis to step 1000, then flat with a little noise
    losses = [11.0 if s <= 10 else 11 - 4 * (np.log10(s) - 1) if s <= 1000 else 3 + 0.01 * np.sin(s) for s in steps]
    assert ptp.loss_knee(steps, losses) == 1000


def test_the_attention_and_the_marked_panels_show_each_sizes_loss_knee(tmp_path: Path) -> None:
    fig, found, attention, knees = _drawn(tmp_path, True)
    top_dots = [float(line.get_ydata()[0]) for line in fig.axes[0].get_lines() if line.get_marker() == "o"]
    assert top_dots == pytest.approx([100 * part[steps.index(knees[size])] for size, (steps, part) in attention.items()])
    for (task, metric), ax in zip([key for row in ptp.LAYOUT for key in row], fig.axes[1:]):
        dots = [float(line.get_ydata()[0]) for line in ax.get_lines() if line.get_marker() == "o"]
        if (task, metric) in ptp.MARKED:
            assert dots == [values[steps.index(knees[size])] for size, (steps, values) in
                            ((size, panels[task, metric]) for size, panels in found.items())]
        else:
            assert not dots
    plt.close(fig)


def test_pass_loss_leaves_out_step_0_and_excluded_records(tmp_path: Path) -> None:
    run = tmp_path / "pythia-12b-pass"
    run.mkdir()
    (run / "loss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        {"step": 2, "pre": {"loss": 9.0}}, {"step": 0, "pre": {"loss": 11.0}}, {"step": 1, "pre": {"loss": 10.0}},
        {"step": 4, "pre": {"loss": 30.0}, "excluded": "bad shards"})))
    assert ptp.pass_loss(tmp_path, "12b") == ([1, 2], [10.0, 9.0])


def test_nearest_is_on_a_log_axis() -> None:
    assert ptp.nearest([1000, 2000, 3000], 1400) == 0 and ptp.nearest([1000, 2000, 3000], 2600) == 2


PYTHIA_NAMES = {"attention.q": "QK", "attention.k": "QK", "attention.v": "OV", "attention.dense.weight": "OV",
                "mlp.dense_h_to_4h.weight": "MLP read", "mlp.dense_4h_to_h.weight": "MLP write"}


def _write(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_circuit_shares_sum_the_layers_per_weight_and_skip_step_0(tmp_path: Path) -> None:
    # QK: (1 + 1) / 2 weights, OV: (2 + 2) / 2, MLP read: 4 / 4, MLP write: 0 -> 1 : 2 : 1 : 0
    d = {0: {"attention.q": 1, "attention.v": 2, "mlp.dense_h_to_4h.weight": 4, "mlp.dense_4h_to_h.weight": 0},
         1: {"attention.k": 1, "attention.dense.weight": 2}}
    matrices = {f"gpt_neox.layers.{layer}.{name}": {"d": value, "w1": 1.0}
                for layer, found in d.items() for name, value in found.items()}
    _write(tmp_path / "weights.jsonl", [{"step": 2, "prev": 1, "matrices": matrices},
                                        {"step": 0, "matrices": {name: {"w": 1.0} for name in matrices}}])
    steps, parts = ptp.circuit_shares(tmp_path)
    assert steps == [2]
    assert {circuit: list(v) for circuit, v in parts.items()} == {"QK": [25.0], "OV": [50.0], "MLP read": [25.0],
                                                                 "MLP write": [0.0]}


def _turn(step: int, prev: int | None, ov: tuple[float, float], up: float, down: float) -> dict:
    if prev is None:      # the first checkpoint has nothing to turn from
        return {"step": step, "final": 143000, "matrices": {"L0.down": {"W": {"overlap_final": 0.1}}}}
    return {"step": step, "prev": prev, "final": 143000, "matrices": {
        "L0.H0.ov": {"W": {"overlap_prev": ov[0]}}, "L0.H1.ov": {"W": {"overlap_prev": ov[1]}},
        "L0.up": {"W": {"overlap_prev": up}}, "L0.down": {"W": {"overlap_prev": down}}}}


def test_subspace_turn_keeps_the_most_common_segments_and_averages_the_heads(tmp_path: Path) -> None:
    # segments of 488, 1000, 1000 and 2000 steps: the two of 1000 count
    _write(tmp_path / "steps.jsonl", [_turn(5000, 3000, (0.5, 0.5), 0.5, 0.5), _turn(0, None, (0, 0), 0, 0),
                                      _turn(1000, 512, (0.5, 0.5), 0.5, 0.5), _turn(2000, 1000, (0.8, 0.6), 0.9, 0.8),
                                      _turn(3000, 2000, (0.9, 0.9), 0.9, 0.9)])
    steps, turns = ptp.subspace_turn(tmp_path)
    assert steps == [2000, 3000]
    assert {circuit: v[0] for circuit, v in turns.items()} == pytest.approx({"OV": 0.3, "MLP read": 0.1, "MLP write": 0.2})


def test_subspace_turn_leaves_out_a_circuit_never_measured(tmp_path: Path) -> None:
    records = [_turn(step, step - 1000, (0.8, 0.6), 0.9, 0.8) for step in (1000, 2000)]
    for record in records:
        del record["matrices"]["L0.up"]      # OLMo: OV and W_down only
    _write(tmp_path / "steps.jsonl", records)
    assert list(ptp.subspace_turn(tmp_path)[1]) == ["OV", "MLP write"]


def test_segment_span_is_the_most_common_one() -> None:
    assert ptp.segment_span([{"step": 0}, {"step": 300, "prev": 0}, {"step": 10000, "prev": 300},
                             {"step": 20000, "prev": 10000}, {"step": 30000, "prev": 20000}]) == 10000
    assert ptp.segment_span([{"step": 0}]) == 0


OLMO_NAMES = {"self_attn.q_proj.weight": [8, 4], "self_attn.k_proj.weight": [2, 4], "self_attn.v_proj.weight": [2, 4],
              "self_attn.o_proj.weight": [4, 8], "mlp.gate_proj.weight": [16, 4], "mlp.up_proj.weight": [16, 4],
              "mlp.down_proj.weight": [4, 16]}


def test_circuit_weights_come_from_the_shapes_else_from_pythia() -> None:
    # grouped queries: W_K and W_V are smaller; the shapes are in one record only
    records = [{"matrices": {f"model.layers.0.{name}": {"d": 1.0} for name in OLMO_NAMES}},
               {"matrices": {f"model.layers.0.{name}": {"shape": shape} for name, shape in OLMO_NAMES.items()}}]
    assert ptp.circuit_weights(records) == {"QK": 40, "OV": 40, "MLP read": 128, "MLP write": 64}
    assert ptp.circuit_weights(records[:1]) == ptp.PYTHIA_WEIGHTS


def test_scale_free_shares_drop_the_rescaling_of_all_but_the_gate(tmp_path: Path) -> None:
    # every matrix: ||D||^2 = 2, of which <D, W>^2 / ||W||^2 = 1 along W; the gate keeps its 2
    matrices = {f"model.layers.0.{name}": {"d": 2.0, "d_w1": 1.0, "w1": 1.0, "shape": [1, 1]} for name in OLMO_NAMES}
    _write(tmp_path / "weights.jsonl", [{"step": 1000, "prev": 0, "matrices": matrices}])
    _, plain = ptp.circuit_shares(tmp_path)
    _, free = ptp.circuit_shares(tmp_path, scale_free=True)
    assert {c: v[0] for c, v in plain.items()} == pytest.approx({c: 25.0 for c in plain})
    # q per weight: QK 1, OV 1, MLP read (1 + 2) / 2, MLP write 1 -> 4.5 in all
    assert {c: v[0] for c, v in free.items()} == pytest.approx(
        {"QK": 100 / 4.5, "OV": 100 / 4.5, "MLP read": 150 / 4.5, "MLP write": 100 / 4.5})


def _title(ax: plt.Axes) -> str:
    return ax.get_title("left") or ax.get_title()


def test_figure_circuits_draws_a_panel_per_size_with_its_knee() -> None:
    sizes = ["410m", "1b", "1.4b"]
    curves = {size: ([1000, 2000, 3000], {circuit: np.array([10.0, 20.0, 30.0]) for circuit in ptp.PYTHIA_WEIGHTS})
              for size in sizes}
    knees = {"410m": 2000, "1b": 3000, "1.4b": 1000}
    fig = ptp.figure_circuits(curves, knees, "Part (%)", even=25)
    shown = [ax for ax in fig.axes if ax.get_visible()]
    assert [_title(ax) for ax in shown] == sizes and len(fig.axes) == 4      # 2 x 2, the fourth hidden
    for ax, size in zip(shown, sizes):
        upright = {float(line.get_xdata()[0]) for line in ax.get_lines() if len(set(line.get_xdata())) == 1}
        assert upright == {knees[size] * PYTHIA_TOKENS}
        assert sum(len(line.get_xdata()) == 3 for line in ax.get_lines()) == 4      # a line per circuit
    assert [t.get_text() for t in fig.legends[0].get_texts()] == list(ptp.PYTHIA_WEIGHTS)
    plt.close(fig)


def test_main_draws_the_circuits_of_every_size(tmp_path: Path) -> None:
    runs = [_run(tmp_path, size, 0.0) for size in ("410m", "1b")]
    for run in runs:
        steps = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
        for record in steps:
            record.update(_turn(record["step"], record["prev"], (0.8, 0.6), 0.9, 0.8))
        _write(run / "steps.jsonl", steps)
        _write(run / "weights.jsonl", [{"step": r["step"], "prev": r["prev"], "matrices": {
            f"gpt_neox.layers.0.{name}": {"d": 1.0, "w1": 1.0} for name in PYTHIA_NAMES}} for r in steps])
        _write(run / "loss.jsonl", [{"step": s, "pre": {"loss": 4 + math.exp(-((math.log(s) - math.log(64)) ** 2))}}
                                    for s in STEPS])
    main([*map(str, runs), "--figs", str(tmp_path / "figs"), "--loss", str(tmp_path), "--circuits"])
    assert {f.name for f in (tmp_path / "figs").iterdir()} >= {"pythia-sizes-circuits.svg",
                                                              "pythia-sizes-circuits-turn.svg"}


def test_families_keep_olmo_2_and_olmo_3_apart() -> None:
    assert ptp.families() == {"OLMo 2": ["OLMo 2 1B", "OLMo 2 7B", "OLMo 2 13B", "OLMo 2 32B"],
                              "OLMo 3": ["OLMo 3 7B", "OLMo 3 32B"]}


def test_a_size_has_one_colour_in_both_families() -> None:
    assert list(ptp.OLMO_COLOR["OLMo 2 7B"]) == list(ptp.OLMO_COLOR["OLMo 3 7B"])
    assert list(ptp.OLMO_COLOR["OLMo 2 32B"]) == list(ptp.OLMO_COLOR["OLMo 3 32B"])
    assert len({tuple(ptp.OLMO_COLOR[name]) for name in ptp.families()["OLMo 2"]}) == 4


def _olmo_runs(root: Path) -> None:
    """Every OLMo run of OLMO with shares, weights and subspaces at steps 0, 1000 and 2000."""
    for name, (run, _, _) in ptp.OLMO.items():
        (root / run).mkdir(parents=True)
        steps = [(1000, 0), (2000, 1000)]
        _write(root / run / "shares.jsonl", [{"step": s, "shares": {"q": {"L0.attn": 1.0, "L0.mlp": 1.0},
                                                                    "share": {"L0.attn": 0.4, "L0.mlp": 0.6}}}
                                             for s, _ in steps])
        _write(root / run / "weights.jsonl", [{"step": s, "prev": p, "matrices": {
            f"model.layers.0.{n}": {"d": 2.0, "d_w1": 1.0, "w1": 1.0, "shape": shape} for n, shape in OLMO_NAMES.items()}}
            for s, p in steps])
        records = [_turn(s, p, (0.8, 0.6), 0.9, 0.8) for s, p in steps]
        for record in records:
            del record["matrices"]["L0.up"]
        _write(root / run / "steps.jsonl", records)


def test_figure_olmo_circuits_has_a_row_per_model(tmp_path: Path) -> None:
    _olmo_runs(tmp_path)
    runs = {name: tmp_path / ptp.OLMO[name][0] for name in ("OLMo 3 7B", "OLMo 3 32B")}
    fig = ptp.figure_olmo_circuits({name: (ptp.circuit_shares(run, scale_free=True), ptp.subspace_turn(run), 1000)
                                    for name, run in runs.items()})
    assert [_title(ax) for ax in fig.axes] == ["OLMo 3 7B: Part per Weight (%)", "Top Subspace Turned in 1,000 Steps",
                                               "OLMo 3 32B: Part per Weight (%)", "Top Subspace Turned in 1,000 Steps"]
    _, per_step, _ = ptp.OLMO["OLMo 3 32B"]
    assert list(fig.axes[2].get_lines()[0].get_xdata()) == [1000 * per_step, 2000 * per_step]
    assert [t.get_text() for t in fig.legends[0].get_texts()] == list(ptp.PYTHIA_WEIGHTS)
    plt.close(fig)


def test_main_draws_each_olmo_family_apart(tmp_path: Path) -> None:
    _olmo_runs(tmp_path / "olmo")
    runs = [str(_run(tmp_path, size, shift)) for size, shift in (("410m", 0.0), ("1b", 0.05))]
    main([*runs, "--figs", str(tmp_path / "figs"), "--olmo", str(tmp_path / "olmo")])
    names = {f.name for f in (tmp_path / "figs").iterdir()}
    assert names >= {"olmo2-circuits.svg", "olmo3-circuits.svg", "olmo2-tokens_per_param.svg",
                     "olmo3-tokens_per_param.svg"}
    assert "olmo-tokens_per_param.svg" not in names


def test_loss_knee_of_a_loss_that_never_drops_is_the_last_step() -> None:
    steps = [1, 10, 100, 1000]
    with np.errstate(all="raise"):      # no division by zero on the way
        assert ptp.loss_knee(steps, [5.0, 5.0, 5.0, 5.0]) == 1000
        assert ptp.loss_knee(steps, [5.0, 6.0, 7.0, 8.0]) == 1000


def test_loss_knees_skip_a_size_without_a_loss(tmp_path: Path) -> None:
    for size, run in (("410m", True), ("1b", False)):
        (tmp_path / f"pythia-{size}-pass").mkdir()
    _write(tmp_path / "pythia-410m-pass" / "loss.jsonl", [{"step": s, "pre": {"loss": 10 / s}} for s in (1, 10, 100)])
    assert set(ptp.loss_knees(tmp_path, ["410m", "1b"])) == {"410m"}


def test_circuit_shares_leave_out_an_excluded_step_and_the_segment_after_it(tmp_path: Path) -> None:
    matrices = {f"gpt_neox.layers.0.{name}": {"d": 1.0} for name in PYTHIA_NAMES}
    _write(tmp_path / "weights.jsonl", [{"step": s, "prev": p, "matrices": matrices}
                                        for s, p in ((1000, 0), (2000, 1000), (3000, 2000), (4000, 3000))]
           + [{"step": 5000, "prev": 4000, "excluded": "bad shards", "matrices": matrices}])
    (tmp_path / "excluded.json").write_text("[2000]")
    assert ptp.circuit_shares(tmp_path)[0] == [1000, 4000]


def test_main_draws_downstream_circuits_and_olmo_together_with_a_size_without_loss(tmp_path: Path) -> None:
    runs = [_run(tmp_path, size, shift) for size, shift in (("410m", 0.0), ("1b", 0.05), ("1.4b", 0.1))]
    for size in ("410m", "1b"):
        _downstream(tmp_path, size)      # 1.4b: no downstream records and no loss
    for run in runs:
        steps = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
        for record in steps:
            record.update(_turn(record["step"], record["prev"], (0.8, 0.6), 0.9, 0.8))
        _write(run / "steps.jsonl", steps)
        _write(run / "weights.jsonl", [{"step": r["step"], "prev": r["prev"], "matrices": {
            f"gpt_neox.layers.0.{name}": {"d": 1.0, "w1": 1.0} for name in PYTHIA_NAMES}} for r in steps])
    _olmo_runs(tmp_path / "olmo")
    main([*map(str, runs), "--figs", str(tmp_path / "figs"), "--downstream", str(tmp_path / "results"),
          "--loss", str(tmp_path), "--circuits", "--olmo", str(tmp_path / "olmo")])
    assert {f.name for f in (tmp_path / "figs").iterdir()} >= {
        "pythia-sizes-attention-downstream.svg", "pythia-sizes-circuits.svg", "olmo3-circuits.svg"}


def test_figure_circuits_keeps_a_knee_before_the_first_point_in_view() -> None:
    curves = {size: ([2000, 3000, 4000], {"OV": np.array([0.3, 0.2, 0.1])}) for size in ("70m", "160m")}
    fig = ptp.figure_circuits(curves, {"70m": 1000, "160m": 2000}, "Turned")
    low, _ = fig.axes[0].get_xlim()
    assert low < 1000 * PYTHIA_TOKENS      # inside, not on the spine
    plt.close(fig)


def test_circuit_shares_leave_out_the_segment_after_a_record_marked_excluded(tmp_path: Path) -> None:
    matrices = {f"gpt_neox.layers.0.{name}": {"d": 1.0} for name in PYTHIA_NAMES}
    _write(tmp_path / "weights.jsonl", [{"step": 5000, "prev": 4000, "excluded": "bad shards", "matrices": matrices},
                                        {"step": 6000, "prev": 5000, "matrices": matrices},
                                        {"step": 7000, "prev": 6000, "matrices": matrices}])
    assert ptp.circuit_shares(tmp_path)[0] == [7000]


def test_main_refuses_circuits_of_a_run_without_weights(tmp_path: Path) -> None:
    runs = [str(_run(tmp_path, size, 0.0)) for size in ("410m", "1b")]
    with pytest.raises(SystemExit):
        main([*runs, "--figs", str(tmp_path / "figs"), "--loss", str(tmp_path), "--circuits"])
