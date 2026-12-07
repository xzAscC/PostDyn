"""Contract tests for the singular-component dynamics of a model's weights."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import GPTNeoXConfig, GPTNeoXModel, LlamaConfig, LlamaModel

from postdyn.svd_dynamics import (
    CLASSES,
    Svd,
    decompose,
    difference,
    head_columns,
    llama_matrices,
    match_components,
    neox_matrices,
    neox_groups,
    subspace_overlap,
    svd_product,
    top_count,
    update_shares,
    value_rows,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DTYPE = torch.float64


def _orthonormal(m: int, k: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    basis, _ = torch.linalg.qr(torch.randn(m, k, dtype=DTYPE, generator=generator), mode="reduced")
    return basis


def _svd(m: int = 12, n: int = 20, r: int = 10) -> Svd:
    """Ten components with well separated singular values 10, 9, ..., 1."""
    return Svd(_orthonormal(m, r, 0), torch.arange(r, 0, -1, dtype=DTYPE), _orthonormal(n, r, 1))


def _with(svd: Svd, *, u: torch.Tensor | None = None, v: torch.Tensor | None = None) -> Svd:
    return Svd(svd.u if u is None else u, svd.s, svd.v if v is None else v)


def test_top_count_is_a_tenth_of_the_rank_and_at_least_one() -> None:
    assert top_count(768) == 77
    assert top_count(64) == 6
    assert top_count(4) == 1


def test_svd_product_equals_the_svd_of_the_dense_product() -> None:
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(30, 4, dtype=DTYPE, generator=generator)
    b = torch.randn(4, 50, dtype=DTYPE, generator=generator)
    svd = svd_product(a, b)
    assert svd.u.shape == (30, 4) and svd.v.shape == (50, 4)
    assert torch.allclose(svd.u @ torch.diag(svd.s) @ svd.v.T, a @ b, atol=1e-10)
    assert torch.allclose(svd.s, torch.linalg.svdvals(a @ b)[:4], atol=1e-10)
    assert torch.allclose(svd.u.T @ svd.u, torch.eye(4, dtype=DTYPE), atol=1e-10)


def test_decompose_of_a_difference_of_products_matches_the_dense_difference() -> None:
    generator = torch.Generator().manual_seed(1)
    cur = (torch.randn(30, 4, dtype=DTYPE, generator=generator), torch.randn(4, 50, dtype=DTYPE, generator=generator))
    base = (torch.randn(30, 4, dtype=DTYPE, generator=generator), torch.randn(4, 50, dtype=DTYPE, generator=generator))
    svd = decompose(difference(cur, base))
    dense = cur[0] @ cur[1] - base[0] @ base[1]
    assert svd.s.numel() == 8
    assert torch.allclose(svd.u @ torch.diag(svd.s) @ svd.v.T, dense, atol=1e-9)
    # a dense matrix is its own single factor
    w0, w1 = torch.randn(6, 9, dtype=DTYPE, generator=generator), torch.randn(6, 9, dtype=DTYPE, generator=generator)
    assert torch.allclose(decompose(difference((w1,), (w0,))).s, torch.linalg.svdvals(w1 - w0), atol=1e-10)


def test_decompose_through_the_gram_matrix_matches_the_direct_svd() -> None:
    generator = torch.Generator().manual_seed(2)
    for shape in ((40, 90), (90, 40)):
        w = torch.randn(*shape, dtype=DTYPE, generator=generator)
        direct, gram = decompose((w,)), decompose((w,), gram_from=0)
        assert gram.u.shape == direct.u.shape and gram.v.shape == direct.v.shape
        assert torch.allclose(gram.s, direct.s, rtol=1e-9)
        assert torch.allclose((gram.u * direct.u).sum(0).abs(), torch.ones(40, dtype=DTYPE), atol=1e-6)
        assert torch.allclose(gram.u @ torch.diag(gram.s) @ gram.v.T, w, atol=1e-8)
    # rank 5: beyond the rank the singular values are 0 and the read vectors are empty, not noise
    low = torch.randn(40, 5, dtype=DTYPE, generator=generator) @ torch.randn(5, 90, dtype=DTYPE, generator=generator)
    gram = decompose((low,), gram_from=0)
    assert torch.allclose(gram.s[:5], torch.linalg.svdvals(low)[:5], rtol=1e-9)
    assert float(gram.s[5:].max()) == 0.0 and float(gram.v[:, 5:].abs().max()) == 0.0
    assert bool(torch.isfinite(gram.u).all()) and bool(torch.isfinite(gram.v).all())
    # the result has the dtype of the matrix; small matrices keep the direct driver
    assert decompose((low.float(),), gram_from=0).u.dtype == torch.float32
    assert torch.equal(decompose((low,)).s, decompose((low,), gram_from=41).s)


def test_subspace_overlap_sees_the_span_only() -> None:
    basis = _orthonormal(20, 6, 0)
    assert subspace_overlap(basis[:, :3], basis[:, :3]) == pytest.approx(1.0)
    assert subspace_overlap(basis[:, :3], basis[:, 3:]) == pytest.approx(0.0, abs=1e-12)
    rotation = _orthonormal(3, 3, 5)      # a reorder or rotation inside the subspace changes nothing
    assert subspace_overlap(basis[:, :3], basis[:, :3] @ rotation) == pytest.approx(1.0)
    assert subspace_overlap(basis[:, :3], basis[:, [0, 1, 4]]) == pytest.approx(2 / 3)


def test_update_shares_are_per_weight_and_sum_to_one() -> None:
    prev = {"a": torch.zeros(2, 2), "b": torch.zeros(4, 2), "c": torch.zeros(2, 2)}
    cur = {"a": torch.full((2, 2), 1.0), "b": torch.full((4, 2), 1.0), "c": torch.full((2, 2), 3.0)}
    out = update_shares(prev, cur, {"small": ["a"], "large": ["a", "b"], "fast": ["c"]})
    # the same change per weight gives the same q, however many weights the group has
    assert out["q"]["small"] == pytest.approx(1.0)
    assert out["q"]["large"] == pytest.approx(1.0)
    assert out["q"]["fast"] == pytest.approx(9.0)
    assert sum(out["share"].values()) == pytest.approx(1.0)
    assert out["share"]["fast"] == pytest.approx(9 / 11)


def test_match_keeps_identical_components_whatever_their_signs() -> None:
    a = _svd()
    flipped = _with(a, u=-a.u, v=-a.v)      # an SVD is free to flip u and v together
    out = match_components(a, flipped, k=4)
    assert out["counts"] == {"kept": 4, "reordered": 0, "entered": 0, "mixed": 0, "new": 0}
    assert out["partner"] == [0, 1, 2, 3]
    assert out["flip"] == [True] * 4 and match_components(a, a, k=4)["flip"] == [False] * 4


def test_match_counts_a_reorder_and_an_entry_from_below() -> None:
    a = _svd()
    order = [1, 0, 2, 6, 3, 4, 5, 7, 8, 9]      # ranks 0 and 1 swap, old rank 6 rises to rank 3
    b = _with(a, u=a.u[:, order], v=a.v[:, order])
    out = match_components(a, b, k=4)
    assert out["class"] == ["reordered", "reordered", "kept", "entered"]
    assert out["partner"] == [1, 0, 2, 6]
    assert sum(out["counts"].values()) == 4


def _mixed(a: Svd) -> tuple[torch.Tensor, torch.Tensor]:
    """Components 0, 1 and 2 turn into three mixtures of themselves, on the read and the write side.

    The rotation I - (2/3) 11^T has entries 1/3 and -2/3, so each mixture has similarity 1/9 or 4/9 with each
    old component: no single partner above one half, yet it lies fully inside the old top subspace.
    """
    rotation = torch.eye(3, dtype=DTYPE) - 2 / 3 * torch.ones(3, 3, dtype=DTYPE)
    u, v = a.u.clone(), a.v.clone()
    u[:, :3], v[:, :3] = a.u[:, :3] @ rotation, a.v[:, :3] @ rotation
    return u, v


def test_match_separates_a_mixture_of_old_top_components_from_a_new_direction() -> None:
    a = _svd()
    u, v = _mixed(a)
    # component 3 becomes a direction that a did not have at all
    fresh_u, fresh_v = _orthonormal(12, 12, 7), _orthonormal(20, 20, 8)
    new_u = fresh_u[:, 0] - a.u @ (a.u.T @ fresh_u[:, 0])
    new_v = fresh_v[:, 0] - a.v @ (a.v.T @ fresh_v[:, 0])
    u[:, 3], v[:, 3] = new_u / new_u.norm(), new_v / new_v.norm()
    out = match_components(a, Svd(u, a.s, v), k=5)
    assert out["class"] == ["mixed", "mixed", "mixed", "new", "kept"]
    assert out["inside"][0] == pytest.approx(1.0) and out["inside"][3] == pytest.approx(0.0, abs=1e-12)
    assert out["similarity"][0] == pytest.approx(4 / 9)      # the best single partner stays below one half
    assert out["partner"] == [-1, -1, -1, -1, 4]
    assert set(out["counts"]) == set(CLASSES) and sum(out["counts"].values()) == 5


def test_match_needs_the_read_and_the_write_direction() -> None:
    a = _svd()
    v = a.v.clone()
    v[:, 0] = a.v[:, 9]      # the same write direction now reads another input direction
    out = match_components(a, _with(a, v=v), k=4)
    assert out["class"][0] == "new"      # half inside the old top block is not enough: read side is outside
    assert out["partner"][0] == -1


def test_match_is_one_to_one_below_the_threshold_of_a_half() -> None:
    a = _svd()
    u, v = _mixed(a)
    out = match_components(a, Svd(u, a.s, v), k=5, tau=0.3)
    # with the threshold at 0.3 each mixture has two candidates; all three still get different partners
    assert sorted(out["partner"][:3]) == [0, 1, 2]
    assert all(out["partner"][j] != j for j in range(3))
    assert out["class"][:3] == ["reordered"] * 3 and out["class"][3:] == ["kept", "kept"]


def _tiny_config() -> GPTNeoXConfig:
    return GPTNeoXConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                         vocab_size=50, max_position_embeddings=32)


def test_value_rows_and_head_columns_follow_the_gpt_neox_layout() -> None:
    """Zero one head's value rows: only that head's block of the input of attention.dense goes to zero."""
    _ = torch.manual_seed(0)
    config = _tiny_config()
    model = GPTNeoXModel(config).eval()
    attention = model.layers[0].attention
    seen: dict[str, torch.Tensor] = {}
    _ = attention.dense.register_forward_pre_hook(lambda _m, args: seen.__setitem__("x", args[0].detach().clone()))
    tokens = torch.randint(0, 50, (2, 9))
    head, size = 2, 8
    with torch.no_grad():
        _ = model(tokens)
        before = seen["x"]
        attention.query_key_value.weight[value_rows(head, size)] = 0
        attention.query_key_value.bias[value_rows(head, size)] = 0
        _ = model(tokens)
    after = seen["x"]
    block = head_columns(head, size)
    others = [i for i in range(32) if not block.start <= i < block.stop]
    assert before[..., block].abs().max() > 0
    assert after[..., block].abs().max() == 0
    assert torch.allclose(after[..., others], before[..., others], atol=1e-6)


def test_neox_matrices_name_the_parts_of_every_layer() -> None:
    _ = torch.manual_seed(0)
    config = _tiny_config()
    state = {f"gpt_neox.{k}": v for k, v in GPTNeoXModel(config).state_dict().items()}
    parts = neox_matrices(state, layers=2, heads=4)
    assert len(parts) == 2 * (2 + 4)
    assert parts["L1.down"][0].shape == (32, 64) and parts["L1.up"][0].shape == (64, 32)
    w_o, w_v = parts["L0.H3.ov"]
    assert w_o.shape == (32, 8) and w_v.shape == (8, 32)
    dense = state["gpt_neox.layers.0.attention.dense.weight"]
    qkv = state["gpt_neox.layers.0.attention.query_key_value.weight"]
    assert torch.equal(w_o, dense[:, head_columns(3, 8)]) and torch.equal(w_v, qkv[value_rows(3, 8)])
    groups = neox_groups(layers=2)
    assert set(groups) == {"L0.attn", "L0.mlp", "L1.attn", "L1.mlp"}
    assert all(name in state for names in groups.values() for name in names)


def _tiny_llama() -> LlamaConfig:
    return LlamaConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=24, vocab_size=50,
                       max_position_embeddings=32)


def test_llama_matrices_take_the_down_projection_and_the_ov_factors_of_each_head() -> None:
    """Zero one head's rows of v_proj: only that head's block of the input of o_proj goes to zero."""
    _ = torch.manual_seed(0)
    model = LlamaModel(_tiny_llama()).eval()
    state = {f"model.{k}": v for k, v in model.state_dict().items()}
    parts = llama_matrices(state, layers=2, heads=2)
    assert set(parts) == {f"L{i}.{p}" for i in range(2) for p in ("down", "H0.ov", "H1.ov")}
    assert parts["L1.down"][0].shape == (16, 24)
    w_o, w_v = parts["L0.H1.ov"]
    assert w_o.shape == (16, 8) and w_v.shape == (8, 16)
    attention = model.layers[0].self_attn
    seen: dict[str, torch.Tensor] = {}
    _ = attention.o_proj.register_forward_pre_hook(lambda _m, args: seen.__setitem__("x", args[0].detach().clone()))
    tokens = torch.randint(0, 50, (2, 9))
    with torch.no_grad():
        _ = model(tokens)
        before = seen["x"]
        w_v.zero_()      # a view of v_proj.weight: the rows of head 1
        _ = model(tokens)
    after = seen["x"]
    assert before[..., 8:].abs().max() > 0 and after[..., 8:].abs().max() == 0
    assert torch.allclose(after[..., :8], before[..., :8], atol=1e-6)
    assert torch.equal(w_o, attention.o_proj.weight[:, 8:])


def _write_checkpoints(root: Path, steps: list[int], still: tuple[int, ...] = ()) -> None:
    """Tiny GPT-NeoX checkpoints that drift a little further from step to step; a `still` step has not moved."""
    _ = torch.manual_seed(0)
    config = _tiny_config()
    state = {f"gpt_neox.{k}": v.clone() for k, v in GPTNeoXModel(config).state_dict().items()}
    for step in steps:
        if step != steps[0] and step not in still:
            state = {k: v + 0.05 * torch.randn_like(v) if v.is_floating_point() and v.ndim == 2 else v
                     for k, v in state.items()}
        folder = root / f"step{step}"
        folder.mkdir(parents=True)
        config.to_json_file(str(folder / "config.json"))
        save_file({k: v.contiguous() for k, v in state.items()}, str(folder / "model.safetensors"))


def test_runner_writes_one_record_per_step_and_resumes(tmp_path: Path) -> None:
    main = importlib.import_module("scripts.run_svd_dynamics").main
    root, out = tmp_path / "ckpt", tmp_path / "out"
    _write_checkpoints(root, [0, 1, 2, 4])
    argv = ["--root", str(root), "--output", str(out), "--device", "cpu"]
    main(argv)
    lines = (out / "steps.jsonl").read_text().splitlines(keepends=True)
    # a job killed while it wrote step 4; the first record is one of before records named their first checkpoint
    old = json.dumps({key: value for key, value in json.loads(lines[0]).items() if key != "first"}) + "\n"
    (out / "steps.jsonl").write_text(old + "".join(lines[1:3]) + lines[3][:40])
    main(argv)      # the fourth step only: the first three are not computed again
    records = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [0, 1, 2, 4]
    assert "shares" not in records[0] and sum(records[1]["shares"]["share"].values()) == pytest.approx(1.0)
    last = records[-1]["matrices"]
    assert set(last) == {f"L{i}.{p}" for i in range(2) for p in ["down", "up", "H0.ov", "H1.ov", "H2.ov", "H3.ov"]}
    for name, entry in last.items():
        k = entry["k"]
        assert k == (3 if name.endswith(("down", "up")) else 1)
        for kind in ("W", "dW"):
            assert 0.0 <= entry[kind]["overlap_prev"] <= 1.0 + 1e-9
            assert set(entry[kind]["match"]) == {"0.3", "0.5", "0.7"}
            assert all(sum(counts.values()) == k for counts in entry[kind]["match"].values())
    assert records[-1]["matrices"]["L0.down"]["W"]["overlap_final"] == pytest.approx(1.0)
    assert "dW" not in records[0]["matrices"]["L0.down"]      # no difference at the first checkpoint
    saved = load_file(str(out / "steps" / "step4.safetensors"))
    assert saved["sv/W/L0.down"].shape == (32,) and saved["sv/dW/L0.H0.ov"].shape == (16,)
    assert saved["match/W/L0.down/partner"].shape == (3,) and saved["match/W/L0.down/flip"].shape == (3,)
    basis = load_file(str(out / "basis" / "step4.safetensors"))
    assert basis["L0.down/u"].shape == (32, 3) and basis["L0.down/v"].shape == (64, 3)
    assert basis["L0.H0.ov/u"].shape == (32, 1)
    log = (out / "run.log").read_text()
    assert log.count("step 2 (") == 1 and log.count("step 4 (") == 2


def test_runner_makes_again_the_records_of_another_list_of_checkpoints(tmp_path: Path) -> None:
    """A record holds the overlap with the final checkpoint and the classes relative to the previous one, so
    it is of use only for the list of checkpoints it was made for: the run stops, and --redo makes it again."""
    main = importlib.import_module("scripts.run_svd_dynamics").main
    root, out, fresh = tmp_path / "ckpt", tmp_path / "out", tmp_path / "fresh"
    _write_checkpoints(root, [0, 1, 2, 3, 4, 5, 6])
    for late in (1, 5):      # checkpoints that are not in the cache yet
        _ = (root / f"step{late}").rename(root / f"late{late}")
    argv = ["--root", str(root), "--output", str(out), "--device", "cpu"]
    main([*argv, "--limit", "3"])      # a smoke test: its final checkpoint is step 3
    before = (out / "steps.jsonl").read_text()
    with pytest.raises(SystemExit, match="--redo"):      # nothing is removed unasked: a record may be hours of work
        main(argv)
    assert (out / "steps.jsonl").read_text() == before
    main([*argv, "--redo"])
    assert [(r["step"], r["final"], r.get("prev")) for r in _records(out)] == [
        (0, 6, None), (2, 6, 0), (3, 6, 2), (4, 6, 3), (6, 6, 4)]
    for late in (1, 5):
        _ = (root / f"late{late}").rename(root / f"step{late}")
    main([*argv, "--redo"])      # steps 1 and 5 are new, steps 2 and 6 have another previous step; steps 0, 3 and 4 stay
    main(["--root", str(root), "--output", str(fresh), "--device", "cpu"])
    assert sorted(_records(out), key=lambda r: r["step"]) == _records(fresh)
    log = (out / "run.log").read_text()
    assert [log.count(f"step {step} (") for step in range(7)] == [2, 1, 3, 2, 1, 1, 2]
    # blocks cut from another list: both make their records again, and steps.jsonl is put together again
    blocks = tmp_path / "blocks"
    for limit in (["--limit", "4"], []):
        for shard in ("0/2", "1/2"):
            main(["--root", str(root), "--output", str(blocks), "--device", "cpu", "--shard", shard, "--redo", *limit])
    assert _records(blocks) == _records(fresh)


@pytest.mark.parametrize("named", [True, False])
def test_runner_does_not_keep_records_made_from_another_first_checkpoint(tmp_path: Path, named: bool) -> None:
    """dW is the difference from the first checkpoint, so a record belongs to that first checkpoint. Records of
    before 2026-12 do not name it: it is the step of their file's record without a previous step."""
    main = importlib.import_module("scripts.run_svd_dynamics").main
    root, out = tmp_path / "ckpt", tmp_path / "out"
    _write_checkpoints(root, [0, 1, 2, 4])
    _ = (root / "step0").rename(root / "late0")
    argv = ["--root", str(root), "--output", str(out), "--device", "cpu"]
    main(argv)
    if not named:
        old = [{key: value for key, value in record.items() if key != "first"} for record in _records(out)]
        _ = (out / "steps.jsonl").write_text("".join(json.dumps(record) + "\n" for record in old))
    _ = (root / "late0").rename(root / "step0")
    main([*argv, "--redo"])
    assert [(r["step"], r["first"]) for r in _records(out)] == [(0, 0), (1, 0), (2, 0), (4, 0)]
    assert (out / "run.log").read_text().count("step 4 (") == 2


def test_runner_has_no_difference_while_the_weights_have_not_moved(tmp_path: Path) -> None:
    """Pythia's step 1 equals step 0 (the warm-up starts at a learning rate of 0): dW is zero, not a matrix."""
    main = importlib.import_module("scripts.run_svd_dynamics").main
    root, out = tmp_path / "ckpt", tmp_path / "out"
    _write_checkpoints(root, [0, 1, 2, 4], still=(1,))
    main(["--root", str(root), "--output", str(out), "--device", "cpu"])
    records = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    still, first, second = records[1], records[2], records[3]
    assert all(value == 0 for value in still["shares"]["q"].values())
    assert all("dW" not in entry for entry in still["matrices"].values())
    assert still["matrices"]["L0.down"]["W"]["match"]["0.5"]["kept"] == 3
    # the first real difference has no earlier difference to compare with; the next one has
    assert "overlap_prev" not in first["matrices"]["L0.down"]["dW"]
    assert "match" in second["matrices"]["L0.down"]["dW"]


def _records(run: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]


def test_runner_in_blocks_gives_the_records_of_one_run(tmp_path: Path) -> None:
    main = importlib.import_module("scripts.run_svd_dynamics").main
    root, whole, blocks = tmp_path / "ckpt", tmp_path / "whole", tmp_path / "blocks"
    _write_checkpoints(root, [0, 1, 2, 4, 8])
    main(["--root", str(root), "--output", str(whole), "--device", "cpu"])
    argv = ["--root", str(root), "--output", str(blocks), "--device", "cpu", "--shard"]
    main([*argv, "1/2"])      # steps 4 and 8; step 2 is decomposed again for them, not written
    assert not (blocks / "steps.jsonl").exists()      # written once every block is done
    main([*argv, "0/2"])
    (blocks / "steps.jsonl").unlink()      # as if both blocks had ended together, each before the other's last record
    main([*argv, "0/2"])      # nothing is computed twice; the records are put together
    assert [r["step"] for r in _records(blocks)] == [0, 1, 2, 4, 8]
    assert (blocks / "run.log").read_text().count("step 2 ") == 1
    for one, other in zip(_records(whole), _records(blocks)):
        assert one.get("prev") == other.get("prev")
        for name, entry in one["matrices"].items():      # type: ignore[union-attr]
            for kind in ("W", "dW"):
                if kind in entry:
                    theirs = other["matrices"][name][kind]      # type: ignore[index]
                    assert entry[kind].get("match") == theirs.get("match")
                    assert entry[kind].get("overlap_prev") == pytest.approx(theirs.get("overlap_prev"))
    saved = load_file(str(blocks / "steps" / "step4.safetensors"))
    assert torch.equal(saved["match/W/L0.down/partner"], load_file(str(whole / "steps" / "step4.safetensors"))["match/W/L0.down/partner"])


def test_runner_follows_a_chain_of_llama_style_checkpoints(tmp_path: Path) -> None:
    """Checkpoints of a chain: any folders, weights in bfloat16 over several files, decomposed through the Gram matrix."""
    main = importlib.import_module("scripts.run_svd_dynamics").main
    _ = torch.manual_seed(0)
    config = _tiny_llama()
    state = {f"model.{k}": v.clone() for k, v in LlamaModel(config).state_dict().items()}
    points = []
    for step, folder in ((0, "base"), (5, "early"), (9, "late")):
        if step:
            state = {k: v + 0.05 * torch.randn_like(v) if v.ndim == 2 else v for k, v in state.items()}
        (tmp_path / folder).mkdir()
        config.to_json_file(str(tmp_path / folder / "config.json"))
        names = sorted(state)
        for index, part in enumerate((names[::2], names[1::2])):
            save_file({k: state[k].to(torch.bfloat16).contiguous() for k in part},
                      str(tmp_path / folder / f"model-0000{index + 1}-of-00002.safetensors"))
        shards = {k: f"model-0000{1 + i % 2}-of-00002.safetensors" for i, k in enumerate(names)}
        (tmp_path / folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shards}))
        points.append({"step": step, "path": str(tmp_path / folder)})
    chains = tmp_path / "chains.json"
    chains.write_text(json.dumps({"chains": [{"name": "toy", "points": points}]}))
    out = tmp_path / "out"
    main(["--chain", str(chains), "toy", "--output", str(out), "--device", "cpu", "--dtype", "float32", "--hold", "cpu",
          "--gram-from", "0", "--no-basis"])
    records = _records(out)
    assert [r["step"] for r in records] == [0, 5, 9] and [r.get("prev") for r in records] == [None, 0, 5]
    assert all("shares" not in r for r in records)      # the shares of such models: run_update_shares.py
    last = records[-1]["matrices"]
    assert set(last) == {f"L{i}.{p}" for i in range(2) for p in ("down", "H0.ov", "H1.ov")}      # type: ignore[arg-type]
    for name, entry in last.items():      # type: ignore[union-attr]
        assert entry["k"] == (2 if name.endswith("down") else 1)
        for kind in ("W", "dW"):
            assert all(sum(counts.values()) == entry["k"] for counts in entry[kind]["match"].values())
    assert last["L0.down"]["W"]["overlap_final"] == pytest.approx(1.0, abs=1e-5)      # type: ignore[index]
    assert not (out / "basis").exists()
    # the figures of chains: one column per drawn chain, one cell per segment
    plot = importlib.import_module("scripts.plot_update_shares")
    drawn = {"chains": [{"name": "out", "short": "Toy"}, {"name": "absent", "short": "Not Run"}, {"name": "hidden"}]}
    found = plot.load_dynamics(str(tmp_path) + "/", drawn)
    assert [(title, len(run)) for title, run in found] == [("Toy", 3)]
    classes, overlap = plot.fig_classes(found), plot.fig_overlap(found)
    assert len(classes.axes) == 4 and all(ax.get_xlim() == (0.0, 2.0) for ax in classes.axes)      # W, dW of down, OV
    assert all(len(ax.collections) == 5 for ax in classes.axes)      # one shape per class in every row
    rows = importlib.import_module("scripts.plot_svd_dynamics").W_ROWS
    only_w = plot.fig_classes(found, rows=rows)      # the "-wt" figures: the rows of W_t alone
    assert [ax.get_ylabel().split("\n")[0] for ax in only_w.axes] == ["MLP $W_{down}$, $W_t$", "Attention OV, $W_t$"]
    assert only_w.get_figheight() < classes.get_figheight() == pytest.approx(4.4)
    dynamics = importlib.import_module("scripts.plot_svd_dynamics")
    blocks = {kind: dynamics.class_segments(found[0][1], "down", kind) for kind in ("W", "dW")}
    assert np.isnan(blocks["W"]).any(1).tolist() == [False, False]
    assert np.isnan(blocks["dW"]).any(1).tolist() == [True, False]      # dW: the first segment stays empty
    assert blocks["W"].sum(1) == pytest.approx([1.0, 1.0])
    redone = dynamics.rethreshold(found[0][1], tmp_path / "out", 0.5)      # a chain's run: the same counts
    in_tokens = plot.fig_classes(found, tokens={"Toy": 1000})      # the step of each segment's end, in tokens
    assert [t.get_text() for t in in_tokens.axes[-1].get_xticklabels()] == ["9000"]
    assert [r["matrices"] for r in redone] == [r["matrices"] for r in found[0][1]]
    assert len(overlap.axes) == 1 and len(overlap.axes[0].lines) == 2
    # the rest of experiment a for chains: overlap with the previous checkpoint, half step, spectrum
    prev = plot.fig_overlap_prev(found)
    assert len(prev.axes) == 4 + 1 and all(len(ax.lines) == 2 for ax in prev.axes[:4])      # a line per layer; bar
    half = plot.fig_halfstep(found)
    assert len(half.axes) == 2 and all(len(ax.lines) == 2 for ax in half.axes)      # W_t, dW_t; W_down and OV
    assert set(half.axes[0].lines[0].get_ydata()) <= {0, 1, 2}      # in a chain: the index of the checkpoint
    spectrum = plot.fig_spectrum([(title, records, tmp_path / "out") for title, records in found])
    assert len(spectrum.axes) == 2 and len({len(ax.lines) for ax in spectrum.axes} - {0}) == 1      # layers 0, 1
    # the rounding check reads the first segment of the same chain
    check = importlib.import_module("scripts.check_bf16_rounding")
    check.main(["--chain", str(chains), "toy", "--output", str(tmp_path / "bf16.jsonl"), "--scales", "1", "0.01",
                "--device", "cpu", "--gram-from", "0"])
    rows = [json.loads(line) for line in (tmp_path / "bf16.jsonl").read_text().splitlines()]
    assert [row["scale"] for row in rows] == [1, 0.01] and set(rows[0]["ov"]) == {"changed", "overlap", "matched", "rms"}
    assert rows[1]["down"]["rms"] == pytest.approx(0.01 * rows[0]["down"]["rms"])
    with pytest.raises(SystemExit, match="not in the cache"):
        chains.write_text(json.dumps({"chains": [{"name": "toy", "points": [*points, {"step": 12, "path": str(tmp_path / "x")}]}]}))
        main(["--chain", str(chains), "toy", "--output", str(tmp_path / "out2"), "--device", "cpu"])


def test_plots_are_written_from_a_run_and_the_helpers_read_it(tmp_path: Path) -> None:
    plots = importlib.import_module("scripts.plot_svd_dynamics")
    assert plots.half_step([0, 1, 2, 4, 8], [0.1, 0.6, 0.4, 0.7, 1.0]) == 4      # it must stay above the level
    assert plots.half_step([0, 1], [0.1, 0.2]) != plots.half_step([0, 1], [0.1, 0.2])      # nan: never reached
    root, out, figs = tmp_path / "ckpt", tmp_path / "out", tmp_path / "figs"
    _write_checkpoints(root, [0, 1, 2, 4, 8], still=(1,))
    importlib.import_module("scripts.run_svd_dynamics").main(["--root", str(root), "--output", str(out), "--device", "cpu"])
    records = plots.load(out)
    steps, shares = plots.class_shares(records, "down", "W")
    assert steps == [1, 2, 4, 8] and shares.shape == (4, 5)
    assert shares.sum(1) == pytest.approx(1.0)
    assert plots.per_layer(records[-1], "ov", "W", "overlap_final", 2) == pytest.approx([1.0, 1.0])
    # other thresholds on p_j: redone from the saved tensors; the run's own one gives the run's counts
    assert [r["matrices"] for r in plots.rethreshold(records, out, 0.5)] == [r["matrices"] for r in records]
    strict = plots.rethreshold(records, out, 1.01)      # no p_j reaches it: every unmatched component is new
    matches = [m for r in strict for e in r["matrices"].values() for kind in ("W", "dW")
               for tau, m in e.get(kind, {}).get("match", {}).items() if float(tau) >= 0.5]
    assert matches and all(m["mixed"] == 0 for m in matches)
    assert plots.class_variant("0.5", 0.5) == "" and plots.class_variant("0.3", 0.25, linear=True) == "-lin-t0.3-p0.25"
    chains = importlib.import_module("scripts.plot_update_shares")
    assert chains.fig_classes([("", records)], log=True, linear=True).axes[0].get_xscale() == "linear"
    assert [plots.token_label(t) for t in (2.1e6, 1e9, 4.19e9, 42e9, 1.3e12)] == ["2.1M", "1B", "4.2B", "42B", "1.3T"]
    in_tokens = chains.fig_classes([("", records)], log=True, tokens={"": 3e8})      # ticks at powers of ten
    assert [t.get_text() for t in in_tokens.axes[3].get_xticklabels()] == ["0", "1B"]
    plots.main([str(out), "--figs", str(figs)])
    variants = {f"svd_classes{plots.class_variant(str(tau), inside, linear)}.pdf"
                for tau in plots.TAUS for inside in plots.INSIDES for linear in (False, True)}
    assert len(variants) == 18 and "svd_classes.pdf" in variants
    only_w = {name.replace("svd_classes", "svd_classes-wt") for name in variants}      # e.g. svd_classes-wt-lin.pdf
    assert sorted(p.name for p in figs.iterdir()) == sorted(variants | only_w | {
        "svd_halfstep.pdf", "svd_overlap.pdf", "svd_overlap_final.pdf", "svd_shares.pdf", "svd_spectrum.pdf"})


def test_the_shares_map_leaves_a_gap_between_segments_empty() -> None:
    import numpy as np

    chains = importlib.import_module("scripts.plot_update_shares")
    share = {f"L{layer}.{part}": 0.25 for layer in range(2) for part in ("attn", "mlp")}

    def record(prev: int, step: int) -> dict[str, object]:
        return {"step": step, "prev": prev, "shares": {"q": share, "share": share}, "matrices": {"L0.down": {}, "L1.down": {}}}

    # step 4 was excluded: the record of step 8 has no shares, and the segment 8 -> 16 starts after a gap
    records = [{"step": 0, "matrices": {}}, record(0, 1), record(1, 2),
               {"step": 8, "prev": 4, "matrices": {"L0.down": {}, "L1.down": {}}}, record(8, 16)]
    fig = chains.fig_shares([("", chains.segments_of(records))], log=True)
    mesh = fig.axes[1].collections[0]      # fig.axes[0] holds the attention's part of the update
    assert mesh.get_coordinates()[0, :, 0].tolist() == [0.5, 1, 2, 8, 16]
    assert np.ma.getmaskarray(mesh.get_array()).reshape(2, 4)[:, 2].all()      # the column 2 -> 8 is not drawn
    assert not np.ma.getmaskarray(mesh.get_array()).reshape(2, 4)[:, [0, 1, 3]].any()


def test_a_small_update_is_lost_in_bfloat16_and_a_large_one_is_kept() -> None:
    check = importlib.import_module("scripts.check_bf16_rounding")
    generator = torch.Generator().manual_seed(0)
    base = (torch.randn(24, 40, generator=generator).to(torch.bfloat16).float(),)
    update = (0.1 * torch.randn(24, 40, generator=generator),)
    large = check.compare(base, update, 1.0)
    assert large["changed"] > 0.9 and large["overlap"] > 0.95 and large["matched"] == pytest.approx(1.0)
    small = check.compare(base, update, 0.01)      # near the spacing of bfloat16 values of size one
    assert 0.0 < small["changed"] < large["changed"] and small["overlap"] < large["overlap"]
    assert check.compare(base, update, 1e-7) == {"changed": 0.0, "overlap": 0.0, "matched": 0.0}
    # a product of two stored factors, as the OV matrix of a head
    factors = (torch.randn(24, 4, generator=generator).to(torch.bfloat16).float(),
               torch.randn(4, 40, generator=generator).to(torch.bfloat16).float())
    moved = (0.1 * torch.randn(24, 4, generator=generator), 0.1 * torch.randn(4, 40, generator=generator))
    assert check.compare(factors, moved, 1.0)["overlap"] > 0.9
