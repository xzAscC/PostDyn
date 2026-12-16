import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from postdyn.svd_dynamics import update_shares
from scripts import plot_relative_update as pru
from scripts import plot_tokens_per_param as ptp
from scripts.plot_svd_dynamics import PYTHIA_TOKENS

SHAPES = {"q_proj": [4, 4], "k_proj": [4, 4], "v_proj": [4, 4], "o_proj": [4, 4], "gate_proj": [8, 4],
          "up_proj": [8, 4], "down_proj": [4, 8]}
KIND = {"q_proj": "Q", "k_proj": "K", "v_proj": "V", "o_proj": "O", "gate_proj": "Gate", "up_proj": "Up",
        "down_proj": "Down"}


def _write(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def _name(layer: int, proj: str) -> str:
    return f"model.layers.{layer}.{'self_attn' if KIND[proj] in pru.ATTENTION else 'mlp'}.{proj}.weight"


def _record(step: int, rel: dict[str, float], w1: dict[str, float] | None = None, layers: int = 2,
            shapes: bool = True) -> dict:
    """A record whose matrix of kind k has ||W_{t-1}||^2 = w1[k] (1 if not given), ||D||^2 = rel[k]^2 w1[k], and
    ||W_t||^2 = 2 w1[k]."""
    matrices = {}
    for layer in range(layers):
        for proj, shape in SHAPES.items():
            kind, prev = KIND[proj], (w1 or {}).get(KIND[proj], 1.0)
            entry = {"d": rel.get(kind, 0.1) ** 2 * prev, "d_w1": 0.0, "w1": prev, "w": 2 * prev}
            matrices[_name(layer, proj)] = entry | ({"shape": shape} if shapes else {})
    return {"step": step, "prev": step - 1000, "matrices": matrices}


def _tensors(seed: int, unchanged: set[str] = frozenset()) -> tuple[dict, dict, dict]:
    """W_{t-1} and W_t of three layers, every matrix of its own scale and its own change (none for a name in
    unchanged), and the record of run_checkpoint_pass.py for them."""
    gen = torch.Generator().manual_seed(seed)
    prev, cur, matrices = {}, {}, {}
    for layer in range(3):
        for proj, shape in SHAPES.items():
            name = _name(layer, proj)
            prev[name] = torch.randn(shape, generator=gen, dtype=torch.float64) * float(torch.rand(1, generator=gen)) * 3
            change = torch.randn(shape, generator=gen, dtype=torch.float64) * float(torch.rand(1, generator=gen))
            cur[name] = prev[name] + (0 if name in unchanged else change)
            delta = cur[name] - prev[name]
            matrices[name] = {"shape": shape, "d": float(delta.square().sum()), "w1": float(prev[name].square().sum()),
                              "w": float(cur[name].square().sum()), "d_w1": float((delta * prev[name]).sum())}
    return prev, cur, {"step": 2000, "prev": 1000, "matrices": matrices}


def _groups(names: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name in names:
        part = "attn" if KIND[name.split(".")[-2]] in pru.ATTENTION else "mlp"
        groups.setdefault(f"L{name.split('.')[2]}.{part}", []).append(name)
    return groups


def _attention_part(shares: dict) -> float:
    return 100 * sum(v for g, v in shares["share"].items() if g.endswith(".attn"))


@pytest.mark.parametrize("unchanged", [set(), {_name(1, "q_proj")}])
def test_the_parts_are_update_shares_per_layer_of_d_and_of_w_prev(unchanged: set[str]) -> None:
    prev, cur, record = _tensors(0, unchanged)
    groups = _groups(list(prev))
    _, found = pru.measures([record])
    assert found["part"][0] == pytest.approx(_attention_part(update_shares(prev, cur, groups)))
    # ||W_{t-1}||^2 in place of ||D||^2: the shares of W_{t-1} against zero
    assert found["part_w"][0] == pytest.approx(_attention_part(update_shares({n: 0 * w for n, w in prev.items()}, prev, groups)))
    sums = {k: [sum(float(t.square().sum()) for n, t in ts.items() if KIND[n.split(".")[-2]] == k) for ts in
                (prev, cur, {n: cur[n] - prev[n] for n in prev})] for k in pru.KINDS}
    rel = {k: math.sqrt(d / w1) for k, (w1, _, d) in sums.items()}
    pooled = {attn: math.sqrt(sum(d for k, (_, _, d) in sums.items() if (k in pru.ATTENTION) == attn)
                              / sum(w1 for k, (w1, _, _) in sums.items() if (k in pru.ATTENTION) == attn))
              for attn in (True, False)}
    assert found["ratio"][0] == pytest.approx(pooled[True] / pooled[False])      # over ||W_{t-1}||, not ||W_t||
    mean = math.exp(np.mean(np.log(list(rel.values()))))
    assert {k: v[0] for k, v in found["relative"].items()} == pytest.approx({k: v / mean for k, v in rel.items()})
    assert found["size"]["Down"][0] == pytest.approx(math.sqrt(sums["Down"][1] / (3 * 32)))      # W_t, not W_{t-1}


def test_the_same_relative_update_everywhere_gives_the_part_of_the_sizes() -> None:
    sizes = {"Q": 1.0, "K": 1.0, "V": 4.0, "O": 4.0, "Gate": 2.0, "Up": 2.0, "Down": 2.0}
    steps, found = pru.measures([_record(1000, {k: 0.3 for k in sizes}, sizes)])
    assert steps == [1000]
    assert found["ratio"][0] == pytest.approx(1.0)
    # per weight: attention (1 + 1 + 4 + 4) / 64, the MLP 6 / 96
    assert found["part"][0] == pytest.approx(found["part_w"][0]) == pytest.approx(100 * (10 / 64) / (10 / 64 + 6 / 96))
    assert all(values[0] == pytest.approx(1.0) for values in found["relative"].values())


def test_a_faster_attention_shows_in_the_ratio_the_relative_updates_and_the_measured_part() -> None:
    rel = {"Q": 0.4, "K": 0.4, "V": 0.4, "O": 0.4, "Gate": 0.1, "Up": 0.1, "Down": 0.1}
    _, found = pru.measures([_record(1000, rel)])
    assert found["ratio"][0] == pytest.approx(4.0)
    assert found["part_w"][0] == pytest.approx(100 * (1 / 16) / (1 / 16 + 1 / 32))      # sizes alone
    assert found["part"][0] > found["part_w"][0]
    mean = math.exp((4 * math.log(0.4) + 3 * math.log(0.1)) / 7)
    assert found["relative"]["Q"][0] == pytest.approx(0.4 / mean)
    assert list(found["relative"]) == list(pru.KINDS)


def test_a_kind_that_did_not_move_is_nan_and_every_series_keeps_one_value_per_step() -> None:
    still = _record(2000, {"V": 0.0})
    mlp_still = _record(3000, {"Gate": 0.0, "Up": 0.0, "Down": 0.0})
    steps, found = pru.measures([_record(1000, {}), still, mlp_still])
    assert steps == [1000, 2000, 3000]
    assert all(len(v) == 3 for v in [found["ratio"], found["part"], *found["relative"].values(), *found["size"].values()])
    assert math.isnan(found["relative"]["V"][1]) and found["relative"]["Q"][1] == pytest.approx(1.0)
    assert math.isnan(found["ratio"][2]) and found["part"][2] == pytest.approx(100.0)


def test_step_0_and_a_record_without_any_change_are_left_out() -> None:
    first = {"step": 0, "matrices": {_name(0, p): {"shape": s, "w": 1.0} for p, s in SHAPES.items()}}
    nothing = _record(2000, {kind: 0.0 for kind in pru.KINDS})
    steps, found = pru.measures([first, _record(1000, {}), nothing])
    assert steps == [1000] and len(found["ratio"]) == 1


def test_pythia_records_without_shapes_take_them_from_the_width() -> None:
    names = {"attention.q": 1.0, "attention.k": 1.0, "attention.v": 1.0, "attention.dense.weight": 1.0,
             "mlp.dense_h_to_4h.weight": 4.0, "mlp.dense_4h_to_h.weight": 4.0}
    record = {"step": 1000, "prev": 0, "matrices": {f"gpt_neox.layers.0.{n}": {"d": 0.01, "w1": 1.0, "w": 2.0}
                                                    for n in names}}
    with pytest.raises(KeyError, match="WIDTH"):
        pru.measures([record])
    _, found = pru.measures([record], width=4)
    assert list(found["size"]) == ["Q", "K", "V", "O", "Up", "Down"]
    assert found["size"]["Q"][0] == pytest.approx(math.sqrt(2 / 16))
    assert found["size"]["Down"][0] == pytest.approx(math.sqrt(2 / 64))      # d x 4d
    assert pru.WIDTH == {"14m": 128, "31m": 256, "70m": 512}


def test_kept_records_sort_and_drop_an_excluded_step_and_the_segment_from_it(tmp_path: Path) -> None:
    _write(tmp_path / "weights.jsonl", [_record(s, {}) for s in (4000, 1000, 3000, 2000, 5000)])
    (tmp_path / "excluded.json").write_text("[2000]")
    assert [r["step"] for r in ptp.kept_records(tmp_path)] == [1000, 4000, 5000]


def test_runs_find_the_pythia_and_olmo_runs_present(tmp_path: Path) -> None:
    _write(tmp_path / "pythia-70m-pass" / "weights.jsonl", [_record(1000, {})])
    _write(tmp_path / ptp.OLMO["OLMo 3 7B"][0] / "weights.jsonl", [_record(1000, {})])
    found = pru.runs(tmp_path)
    assert list(found) == ["Pythia", "OLMo 3"]
    assert found["Pythia"]["Pythia 70m"][3] == 512 and found["OLMo 3"]["OLMo 3 7B"][1] == 4_194_304


def test_main_draws_each_family_by_tokens_with_the_pythia_widths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pythia = [_record(s, {"Q": 0.2}, shapes=False) for s in (1000, 2000)]
    for r in pythia:      # Pythia's names, and no shapes: drawn only with WIDTH
        r["matrices"] = {k.replace("model.layers", "gpt_neox.layers").replace("self_attn.q_proj.weight", "attention.q"): v
                         for k, v in r["matrices"].items() if "gate" not in k}
    _write(tmp_path / "logs" / "pythia-70m-pass" / "weights.jsonl", pythia)
    for run in (ptp.OLMO["OLMo 2 7B"][0], ptp.OLMO["OLMo 2 13B"][0]):
        _write(tmp_path / "logs" / run / "weights.jsonl", [_record(s, {"Q": 0.2 + s / 1e5}) for s in (1000, 2000, 3000)])
    _write(tmp_path / "logs" / ptp.OLMO["OLMo 3 7B"][0] / "weights.jsonl", [{"step": 0, "matrices": {}}])      # no segment
    drawn, real = {}, pru.figure_family
    monkeypatch.setattr(pru, "figure_family", lambda models, marked=False: drawn.update(models) or real(models, marked))
    pru.main(["--logs", str(tmp_path / "logs"), "--figs", str(tmp_path / "figs")])
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == [
        "olmo2-relative-update.svg", "pythia-relative-update.svg", "relative-update.svg"]
    assert list(drawn["Pythia 70m"][0]) == [1000 * PYTHIA_TOKENS, 2000 * PYTHIA_TOKENS]
    assert list(drawn["OLMo 2 13B"][0]) == [s * 8_388_608 for s in (1000, 2000, 3000)]
    assert drawn["Pythia 70m"][1]["size"]["Q"][0] == pytest.approx(math.sqrt(2 * 2 / (2 * 512 ** 2)))
    assert "OLMo 3 7B" not in drawn


def test_main_refuses_logs_without_a_segment(tmp_path: Path) -> None:
    _write(tmp_path / "pythia-1b-pass" / "weights.jsonl", [{"step": 0, "matrices": {}}])
    with pytest.raises(SystemExit):
        pru.main(["--logs", str(tmp_path), "--figs", str(tmp_path / "figs")])


def test_the_family_figure_has_three_panels_per_model_and_labels_a_narrow_log_axis() -> None:
    rel = {"Q": 1.5, "K": 1.3, "V": 0.7, "O": 0.8, "Gate": 1.0, "Up": 1.0, "Down": 1.0}
    _, found = pru.measures([_record(s, rel) for s in (1000, 2000)])
    tokens = np.array([1000, 2000]) * 4_194_304
    fig = pru.figure_family({"OLMo 2 7B": (tokens, found), "OLMo 2 13B": (tokens, found)}, marked=True)
    assert len(fig.axes) == 6
    # left with the house style (_style), centred without it
    assert next(t for loc in ("left", "center") if (t := fig.axes[3].get_title(loc))) == "OLMo 2 13B: Attention's Part (%)"
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels[:2] == ["Measured", r"From $\|W\|^2$ Alone"] and labels[2:] == list(pru.KINDS)
    fig.canvas.draw()
    ticks = [t.get_text() for t in fig.axes[1].get_yticklabels()]
    assert {"0.8", "1", "1.2", "1.4"} <= set(ticks)
    assert fig.axes[0].get_lines()[0].get_marker() == "o"
    plt.close(fig)


def test_a_narrow_axis_ending_under_1_2_also_labels_1_1() -> None:
    fig, ax = plt.subplots()
    ax.plot([1, 2], [0.85, 1.15])
    pru._log_ratio_y(ax)
    fig.canvas.draw()
    assert {"0.9", "1", "1.1"} <= {t.get_text() for t in ax.get_yticklabels()}
    plt.close(fig)
