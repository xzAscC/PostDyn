import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts import plot_relative_update as pru
from scripts import plot_tokens_per_param as ptp

SHAPES = {"q_proj": [4, 4], "k_proj": [4, 4], "v_proj": [4, 4], "o_proj": [4, 4], "gate_proj": [8, 4],
          "up_proj": [8, 4], "down_proj": [4, 8]}
KIND = {"q_proj": "Q", "k_proj": "K", "v_proj": "V", "o_proj": "O", "gate_proj": "Gate", "up_proj": "Up",
        "down_proj": "Down"}


def _write(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def _record(step: int, rel: dict[str, float], w1: dict[str, float] | None = None, layers: int = 2,
            shapes: bool = True) -> dict:
    """A record whose matrix of kind k has ||W_{t-1}||^2 = w1[k] (1 if not given), ||D||^2 = rel[k]^2 w1[k], and
    ||W_t||^2 = 2 w1[k]."""
    matrices = {}
    for layer in range(layers):
        for proj, shape in SHAPES.items():
            part = "self_attn" if KIND[proj] in pru.ATTENTION else "mlp"
            kind, prev = KIND[proj], (w1 or {}).get(KIND[proj], 1.0)
            entry = {"d": rel.get(kind, 0.1) ** 2 * prev, "d_w1": 0.0, "w1": prev, "w": 2 * prev}
            matrices[f"model.layers.{layer}.{part}.{proj}.weight"] = entry | ({"shape": shape} if shapes else {})
    return {"step": step, "prev": step - 1000, "matrices": matrices}


def test_the_same_relative_update_everywhere_gives_the_part_of_the_sizes() -> None:
    sizes = {"Q": 1.0, "K": 1.0, "V": 4.0, "O": 4.0, "Gate": 2.0, "Up": 2.0, "Down": 2.0}
    steps, found = pru.measures([_record(1000, {k: 0.3 for k in sizes}, sizes)])
    assert steps == [1000]
    assert found["ratio"][0] == pytest.approx(1.0)
    # per weight: attention (1 + 1 + 4 + 4) / 64, the MLP 6 / 96
    assert found["part"][0] == pytest.approx(found["part_w"][0]) == pytest.approx(100 * (10 / 64) / (10 / 64 + 6 / 96))
    assert all(values[0] == pytest.approx(1.0) for values in found["turn"].values())
    assert found["size"]["V"][0] == pytest.approx(math.sqrt(2 * 4.0 * 2 / 32))      # two layers of 16 weights


def test_a_faster_attention_shows_in_the_ratio_the_turn_and_the_measured_part() -> None:
    rel = {"Q": 0.4, "K": 0.4, "V": 0.4, "O": 0.4, "Gate": 0.1, "Up": 0.1, "Down": 0.1}
    _, found = pru.measures([_record(1000, rel)])
    assert found["ratio"][0] == pytest.approx(4.0)
    assert found["part_w"][0] == pytest.approx(100 * (1 / 16) / (1 / 16 + 1 / 32))      # sizes alone
    assert found["part"][0] > found["part_w"][0]
    mean = math.exp((4 * math.log(0.4) + 3 * math.log(0.1)) / 7)
    assert found["turn"]["Q"][0] == pytest.approx(0.4 / mean)
    assert list(found["turn"]) == list(pru.KINDS)


def test_a_record_without_d_is_left_out() -> None:
    first = _record(0, {}) | {"prev": None}
    for entry in first["matrices"].values():
        entry["d"] = 0.0
    steps, found = pru.measures([first, _record(1000, {})])
    assert steps == [1000] and len(found["ratio"]) == 1


def test_records_without_shapes_take_the_pythia_ones_from_the_width() -> None:
    records = [_record(1000, {"Q": 0.2}, shapes=False)]
    records[0]["matrices"] = {name: entry for name, entry in records[0]["matrices"].items() if "gate" not in name}
    with pytest.raises(KeyError):
        pru.measures(records)
    _, found = pru.measures(records, width=4)
    assert found["size"]["Q"][0] == pytest.approx(math.sqrt(2 / 16))
    assert found["size"]["Up"][0] == pytest.approx(math.sqrt(2 / 64))      # 4d x d


def test_kept_records_drop_an_excluded_step_and_the_segment_from_it(tmp_path: Path) -> None:
    _write(tmp_path / "weights.jsonl", [_record(s, {}) | {"prev": s - 1000} for s in (3000, 1000, 2000, 4000)])
    (tmp_path / "excluded.json").write_text("[2000]")
    assert [r["step"] for r in ptp.kept_records(tmp_path)] == [1000, 4000]


def test_runs_find_the_pythia_and_olmo_runs_present(tmp_path: Path) -> None:
    _write(tmp_path / "pythia-70m-pass" / "weights.jsonl", [_record(1000, {})])
    _write(tmp_path / ptp.OLMO["OLMo 3 7B"][0] / "weights.jsonl", [_record(1000, {})])
    found = pru.runs(tmp_path)
    assert list(found) == ["Pythia", "OLMo 3"]
    assert found["Pythia"]["Pythia 70m"][3] == 512 and found["OLMo 3"]["OLMo 3 7B"][1] == 4_194_304


def test_main_draws_the_ratio_and_one_figure_per_family(tmp_path: Path) -> None:
    for run in ("pythia-1b-pass", ptp.OLMO["OLMo 2 7B"][0], ptp.OLMO["OLMo 2 13B"][0]):
        _write(tmp_path / "logs" / run / "weights.jsonl", [_record(s, {"Q": 0.2 + s / 1e5}) for s in (1000, 2000, 3000)])
    pru.main(["--logs", str(tmp_path / "logs"), "--figs", str(tmp_path / "figs")])
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == [
        "olmo2-relative-update.svg", "pythia-relative-update.svg", "relative-update.svg"]


def test_the_family_figure_has_three_panels_per_model() -> None:
    _, found = pru.measures([_record(s, {"Q": 0.2}) for s in (1000, 2000)])
    tokens = np.array([1000, 2000]) * 4_194_304
    fig = pru.figure_family({"OLMo 2 7B": (tokens, found), "OLMo 2 13B": (tokens, found)})
    assert len(fig.axes) == 6
    # left with the house style (_style), centred without it
    assert next(t for loc in ("left", "center") if (t := fig.axes[3].get_title(loc))) == "OLMo 2 13B: Attention's Part (%)"
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels[:2] == ["Measured", r"From $\|W\|^2$ Alone"] and labels[2:] == list(pru.KINDS)
    plt.close(fig)
