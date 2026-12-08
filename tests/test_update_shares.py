"""Contract tests for the update shares along chains of checkpoints of a large model."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postdyn.svd_dynamics import projection_groups


def test_projection_groups_find_attention_and_mlp_matrices_of_both_layouts() -> None:
    olmo = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_norm.weight", "model.layers.0.mlp.gate_proj.weight",
            "model.layers.11.mlp.down_proj.weight", "model.layers.0.post_attention_layernorm.weight",
            "model.embed_tokens.weight", "lm_head.weight"]
    shapes = {name: (4,) if "norm" in name else (4, 4) for name in olmo}
    assert projection_groups(shapes) == {
        "L0.attn": ["model.layers.0.self_attn.o_proj.weight", "model.layers.0.self_attn.q_proj.weight"],
        "L0.mlp": ["model.layers.0.mlp.gate_proj.weight"], "L11.mlp": ["model.layers.11.mlp.down_proj.weight"]}
    neox = {"gpt_neox.layers.3.attention.query_key_value.weight": (12, 4), "gpt_neox.layers.3.attention.dense.weight": (4, 4),
            "gpt_neox.layers.3.attention.dense.bias": (4,), "gpt_neox.layers.3.mlp.dense_h_to_4h.weight": (16, 4)}
    assert set(projection_groups(neox)) == {"L3.attn", "L3.mlp"}


def _checkpoint(folder: Path, scale: dict[str, float], seed: int = 0) -> None:
    """Two layers of 4 x 4 matrices in two shards; scale[name part] times a fixed random matrix is added."""
    generator = torch.Generator().manual_seed(seed)
    base = {f"model.layers.{layer}.{part}.weight": torch.randn(4, 4, generator=generator)
            for layer in range(2) for part in ("self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj")}
    step = {name: torch.ones(4, 4) for name in base}
    state = {name: (base[name] + sum(v for k, v in scale.items() if k in name) * step[name]).to(torch.bfloat16)
             for name in base}
    folder.mkdir(parents=True)
    names = sorted(state)
    save_file({n: state[n] for n in names[:4]}, str(folder / "model-00001-of-00002.safetensors"))
    save_file({n: state[n] for n in names[4:]} | {"model.norm.weight": torch.ones(4, dtype=torch.bfloat16)},
              str(folder / "model-00002-of-00002.safetensors"))
    shard = {n: f"model-0000{1 + (i >= 4)}-of-00002.safetensors" for i, n in enumerate(names)}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shard}))


def test_runner_writes_the_share_of_every_segment_of_a_chain(tmp_path: Path) -> None:
    main = importlib.import_module("scripts.run_update_shares").main
    _checkpoint(tmp_path / "a", {})
    _checkpoint(tmp_path / "b", {"layers.0.self_attn": 1.0})      # only the attention of layer 0 moves
    _checkpoint(tmp_path / "c", {"layers.0.self_attn": 1.0, "mlp": 2.0})      # then both MLPs move, twice as far
    _checkpoint(tmp_path / "d", {"mlp": 3.0})
    (tmp_path / "d" / "model-00002-of-00002.safetensors").unlink()      # a download that has not finished
    config = {"chains": [{"name": "toy", "points": [{"step": 0, "path": str(tmp_path / "a")},
                                                      {"step": 10, "path": str(tmp_path / "b")},
                                                      {"step": 20, "path": str(tmp_path / "c")},
                                                      {"step": 30, "path": str(tmp_path / "d")}]}]}
    (tmp_path / "chains.json").write_text(json.dumps(config))
    argv = ["--config", str(tmp_path / "chains.json"), "--output", str(tmp_path / "out"), "--device", "cpu"]
    main(argv)
    main(argv)      # nothing is computed twice
    records = [json.loads(line) for line in (tmp_path / "out" / "toy.jsonl").read_text().splitlines()]
    assert [(r["prev"], r["step"]) for r in records] == [(0, 10), (10, 20)]      # the incomplete checkpoint ends the chain
    first, second = records
    assert first["shares"]["share"]["L0.attn"] == pytest.approx(1.0)
    assert first["shares"]["q"]["L0.attn"] == pytest.approx(1.0, rel=0.05)      # bf16 rounds the weights
    assert first["changed"]["L0.attn"] == pytest.approx(1.0) and first["changed"]["L1.mlp"] == 0.0
    assert second["shares"]["share"]["L0.mlp"] == pytest.approx(0.5, rel=1e-3) and second["shares"]["share"]["L0.attn"] == 0.0
    assert second["shares"]["q"]["L1.mlp"] == pytest.approx(4.0, rel=0.05)


def test_records_of_pairs_that_are_no_longer_neighbours_are_dropped(tmp_path: Path) -> None:
    main = importlib.import_module("scripts.run_update_shares").main
    for name, scale in (("a", 0.0), ("b", 1.0), ("c", 2.0)):
        _checkpoint(tmp_path / name, {"mlp": scale})
    points = [{"step": 0, "path": str(tmp_path / "a")}, {"step": 10, "path": str(tmp_path / "b")},
              {"step": 20, "path": str(tmp_path / "c")}]
    argv = ["--config", str(tmp_path / "chains.json"), "--output", str(tmp_path / "out"), "--device", "cpu"]
    (tmp_path / "chains.json").write_text(json.dumps({"chains": [{"name": "toy", "points": points}]}))
    main(argv)
    (tmp_path / "chains.json").write_text(json.dumps({"chains": [{"name": "toy", "points": points[::2]}]}))
    main(argv)
    records = [json.loads(line) for line in (tmp_path / "out" / "toy.jsonl").read_text().splitlines()]
    assert [(r["prev"], r["step"]) for r in records] == [(0, 20)]


def test_figure_has_one_column_per_drawn_chain_and_one_cell_per_segment(tmp_path: Path) -> None:
    plot = importlib.import_module("scripts.plot_update_shares")
    assert [plot.step_label(s) for s in (25, 1000, 1375, 47684, 1413814)] == ["25", "1k", "1.4k", "48k", "1.4M"]

    def record(prev: int, step: int, attention: float) -> dict[str, object]:
        share = {"L0.attn": attention / 2, "L1.attn": attention / 2, "L0.mlp": (1 - attention) / 2, "L1.mlp": (1 - attention) / 2}
        return {"prev": prev, "step": step, "shares": {"q": share, "share": share}, "changed": dict.fromkeys(share, 1.0)}

    out = tmp_path / "run"
    out.mkdir()
    (out / "a.jsonl").write_text("".join(json.dumps(record(p, s, 0.75)) + "\n" for p, s in ((0, 10), (10, 20), (20, 40))))
    (out / "b.jsonl").write_text(json.dumps(record(0, 5, 0.25)) + "\n")
    (out / "hidden.jsonl").write_text(json.dumps(record(0, 5, 0.5)) + "\n")
    config = {"chains": [{"name": "a", "short": "First", "points": []}, {"name": "b", "short": "Second", "points": []},
                         {"name": "hidden", "points": []}, {"name": "absent", "short": "Not Run Yet", "points": []}]}
    chains = plot.load(out, config)
    assert [(title, len(records)) for title, records in chains] == [("First", 3), ("Second", 1)]
    assert plot.attention_share(chains[0][1][0]) == pytest.approx(0.75)
    fig = plot.fig_shares(chains)
    assert len(fig.axes) == 3 * 2 + 1      # per chain the attention's part and two heat maps; the colour bar
    assert [ax.get_xlim() for ax in fig.axes[4:6]] == [(0.0, 3.0), (0.0, 1.0)]      # one cell per segment
    # the heat maps hold the share s itself (sums to 1 over the four groups), not a multiple of an even split
    cells = fig.axes[2].collections[0].get_array()
    assert (float(cells.min()), float(cells.max())) == pytest.approx((0.375, 0.375))
    bar = fig.axes[-1]
    assert bar.get_ylabel() == "Update Share s (%)"
    assert [t.get_text() for t in bar.get_yticklabels()] == ["6.2", "12", "25 = 1/4", "50", "100"]


def test_long_chains_name_fewer_checkpoints_so_labels_do_not_overlap(tmp_path: Path) -> None:
    plot = importlib.import_module("scripts.plot_update_shares")
    share = {"L0.attn": 0.25, "L1.attn": 0.25, "L0.mlp": 0.25, "L1.mlp": 0.25}

    def chain(count: int) -> list[dict[str, object]]:
        return [{"prev": 10 * i, "step": 10 * (i + 1), "shares": {"q": share, "share": share}} for i in range(count)]

    short = plot.fig_shares([("A", chain(9))])
    assert len([t for t in short.axes[2].get_xticklabels() if t.get_text()]) == 3      # every fourth of nine
    long = plot.fig_shares([("A", chain(190)), ("B", chain(30))])
    named = [t.get_text() for t in long.axes[4].get_xticklabels() if t.get_text()]
    every = plot._every([("A", [0] * 191), ("B", [0] * 31)])
    assert every == 14 and len(named) == len(range(189, -1, -every)) == 14      # spaced as in SPACED cells
    assert named[-1] == "1.9k"      # still counted from the last checkpoint


def test_a_pickled_checkpoint_gets_a_safetensors_copy(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    convert = importlib.import_module("scripts.convert_bin_checkpoints").convert
    state = {"model.layers.0.mlp.down_proj.weight": torch.randn(4, 6).to(torch.bfloat16), "model.norm.weight": torch.ones(4)}
    torch.save(state, tmp_path / "pytorch_model.bin")
    assert convert(tmp_path) and not convert(tmp_path)      # the second call finds the copy
    copy = load_file(str(tmp_path / "model.safetensors"))
    assert set(copy) == set(state) and all(torch.equal(copy[name], state[name]) and copy[name].dtype == state[name].dtype for name in state)
    assert importlib.import_module("scripts.run_update_shares").folder_of({"path": str(tmp_path)}) == tmp_path
