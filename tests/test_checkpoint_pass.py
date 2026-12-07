"""scripts/run_checkpoint_pass.py on tiny GPT-NeoX and Llama-style (GQA) models: its svd and shares parts give
what run_svd_dynamics.py and run_update_shares.py give, its weights and loss parts what a direct computation
gives, and a deleted revision leaves the blobs of other revisions alone."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from scripts import run_checkpoint_pass as cp
from scripts import run_svd_dynamics, run_update_shares
from postdyn.svd_dynamics import llama_matrices


def tiny(kind: str):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    if kind == "neox":
        config = GPTNeoXConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                               intermediate_size=128, max_position_embeddings=64)
        return GPTNeoXForCausalLM(config)
    config = LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=96, max_position_embeddings=64)
    return LlamaForCausalLM(config)


def make_chain(tmp: Path, kind: str, points: int = 5) -> Path:
    """Checkpoints whose 2-D weights move by a fixed direction plus noise; returns the chains file."""
    model = tiny(kind)
    direction = {n: torch.randn_like(p) for n, p in model.named_parameters() if p.dim() == 2}
    chain = []
    for i in range(points):
        folder = tmp / kind / f"step{i * 10}"
        model.save_pretrained(folder, safe_serialization=True)
        chain.append({"step": i * 10, "path": str(folder)})
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in direction:
                    param.add_(0.05 * direction[name] + 0.02 * torch.randn_like(param))
    config = tmp / f"{kind}.json"
    config.write_text(json.dumps({"chains": [{"name": "c", "points": chain}]}))
    return config


def loss_set(tmp: Path) -> Path:
    torch.manual_seed(1)
    tokens = torch.randint(0, 64, (3, 12), dtype=torch.int32)
    tokens[2, 9:] = -1      # padding
    mask = (tokens >= 0).to(torch.uint8)
    mask[1, :5] = 0         # a prompt: not counted
    path = tmp / "loss.safetensors"
    save_file({"tokens": tokens, "mask": mask}, str(path))
    return path


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("kind", ["neox", "llama"])
def test_pass_matches_the_separate_scripts(tmp_path: Path, kind: str) -> None:
    config = make_chain(tmp_path, kind)
    data = loss_set(tmp_path)
    out = tmp_path / "pass"
    cp.main(["--config", str(config), "--chain", "c", "--output", str(out), "--device", "cpu",
             "--dtype", "float64", "--loss-data", f"pre={data}"])
    ref = tmp_path / "ref"
    run_svd_dynamics.main(["--chain", str(config), "c", "--output", str(ref), "--device", "cpu", "--no-basis"])
    mine, theirs = records(out / "steps.jsonl"), records(ref / "steps.jsonl")
    assert [r["step"] for r in mine] == [r["step"] for r in theirs] == [0, 10, 20, 30, 40]
    for a, b in zip(mine, theirs):
        assert a.keys() - {"revision", "first_revision", "final_revision"} == b.keys()      # the pass names revisions
        assert a["matrices"].keys() == b["matrices"].keys()
        for name in a["matrices"]:
            for kind_ in ("W", "dW"):
                x, y = a["matrices"][name].get(kind_, {}), b["matrices"][name].get(kind_, {})
                assert x.get("match") == y.get("match")
                for key in ("overlap_prev", "overlap_final"):
                    assert (key in x) == (key in y)
                    if key in x:
                        assert x[key] == pytest.approx(y[key], abs=1e-6)      # final bases kept in float32
        if "shares" in b:
            for g, v in b["shares"]["share"].items():
                assert a["shares"]["share"][g] == pytest.approx(v, rel=1e-6)      # float32 differences
    # the shares part against run_update_shares.py
    run_update_shares.main(["--config", str(config), "--output", str(tmp_path / "shares"), "--device", "cpu"])
    theirs = records(tmp_path / "shares" / "c.jsonl")
    mine = records(out / "shares.jsonl")
    assert [(r["prev"], r["step"]) for r in mine] == [(r["prev"], r["step"]) for r in theirs]
    for a, b in zip(mine, theirs):
        for g, v in b["shares"]["share"].items():
            assert a["shares"]["share"][g] == pytest.approx(v, rel=1e-6)
    # resuming does nothing more
    cp.main(["--config", str(config), "--chain", "c", "--output", str(out), "--device", "cpu",
             "--dtype", "float64", "--loss-data", f"pre={data}"])
    assert len(records(out / "steps.jsonl")) == 5 and len(records(out / "weights.jsonl")) == 5


def test_weights_and_loss_parts(tmp_path: Path) -> None:
    config = make_chain(tmp_path, "llama")
    data = loss_set(tmp_path)
    out = tmp_path / "pass"
    cp.main(["--config", str(config), "--chain", "c", "--output", str(out), "--device", "cpu",
             "--dtype", "float64", "--loss-data", f"pre={data}"])
    points = json.loads(config.read_text())["chains"][0]["points"]
    weights = {r["step"]: r for r in records(out / "weights.jsonl")}
    name = "model.layers.1.mlp.down_proj.weight"
    ws = [cp.Checkpoint(Path(p["path"])).get(name, "cpu", torch.float64) for p in points]
    entry = weights[30]["matrices"][name]
    w, w1, w2, w0 = ws[3], ws[2], ws[1], ws[0]
    s = torch.linalg.svdvals(w)
    p = s / s.sum()
    assert entry["erank"] == pytest.approx(float(torch.exp(-(p * p.log()).sum())), rel=1e-9)
    d, dp = w - w1, w1 - w2
    assert entry["d_dp"] == pytest.approx(float((d * dp).sum()), rel=1e-6)      # read in float32
    cos = entry["d_dp"] / math.sqrt(entry["d"] * entry["dp"])
    assert 0.5 < cos < 1      # the fixed direction dominates the noise
    # the share of D_t inside the top-k subspaces of dW_{t-1}
    u, _, vh = torch.linalg.svd(w1 - w0)
    k = max(1, round(0.1 * min(w.shape)))
    inside = float((u[:, :k].T @ d @ vh[:k].T).square().sum() / d.square().sum())
    assert entry["inside"]["dW"]["d"] == pytest.approx(inside, rel=1e-6)
    assert weights[0]["prev"] is None and "d" not in weights[0]["matrices"][name]
    assert "dp" not in weights[10]["matrices"][name] and "dp" in weights[20]["matrices"][name]
    # loss at the first point against a direct forward pass
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(points[0]["path"], torch_dtype=torch.float32)
    from safetensors.torch import load_file

    tokens, mask = (load_file(str(data))[key] for key in ("tokens", "mask"))
    total, count = 0.0, 0
    with torch.no_grad():
        for row in range(tokens.shape[0]):
            ids = tokens[row][tokens[row] >= 0].long()[None]
            logp = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
            nll = -logp.gather(1, ids[0, 1:, None])[:, 0]
            keep = mask[row, 1:ids.shape[1]].bool()
            total += float(nll[keep].sum())
            count += int(keep.sum())
    loss = records(out / "loss.jsonl")[0]
    assert loss["pre"]["tokens"] == count
    assert loss["pre"]["loss"] == pytest.approx(total / count, rel=1e-4)


def test_a_cut_off_record_is_made_again_on_a_line_of_its_own(tmp_path: Path) -> None:
    config = make_chain(tmp_path, "llama", points=3)
    data = loss_set(tmp_path)
    common = ["--config", str(config), "--chain", "c", "--device", "cpu", "--dtype", "float64",
              "--loss-data", f"pre={data}"]
    out = tmp_path / "pass"
    cp.main([*common, "--output", str(out)])
    whole = (out / "weights.jsonl").read_text()
    last = whole.rstrip("\n").rfind("\n") + 1
    (out / "weights.jsonl").write_text(whole[: last + 40])      # a job killed while it wrote the last record
    cp.main([*common, "--output", str(out)])
    assert (out / "weights.jsonl").read_text() == whole


def test_parts_give_the_whole_chain(tmp_path: Path) -> None:
    config = make_chain(tmp_path, "neox", points=7)
    whole, parts = tmp_path / "whole", [tmp_path / "p0", tmp_path / "p1"]
    common = ["--config", str(config), "--chain", "c", "--device", "cpu", "--dtype", "float64"]
    cp.main([*common, "--output", str(whole)])
    for i, out in enumerate(parts):
        cp.main([*common, "--output", str(out), "--part", f"{i}/2"])
    for name in ("steps.jsonl", "weights.jsonl", "shares.jsonl"):
        joined = records(parts[0] / name) + records(parts[1] / name)
        assert json.dumps(joined, sort_keys=True) == json.dumps(records(whole / name), sort_keys=True), name


def test_only_splits_the_parts(tmp_path: Path) -> None:
    config = make_chain(tmp_path, "llama", points=4)
    data = loss_set(tmp_path)
    common = ["--config", str(config), "--chain", "c", "--device", "cpu", "--dtype", "float64",
              "--loss-data", f"pre={data}"]
    whole, split = tmp_path / "whole", tmp_path / "split"
    cp.main([*common, "--output", str(whole)])
    cp.main([*common, "--output", str(split), "--only", "loss"])
    assert not (split / "steps.jsonl").exists() and not (split / "final.safetensors").exists()
    cp.main([*common, "--output", str(split), "--only", "svd,shares,weights"])
    for name in ("steps.jsonl", "weights.jsonl", "shares.jsonl", "loss.jsonl"):
        assert json.dumps(records(split / name), sort_keys=True) == json.dumps(records(whole / name), sort_keys=True)
    run = cp.Pass(cp.argparse.Namespace(**{**vars(cp_args(common, split)), "only": "loss"}))
    assert all(run.everything_done(i) for i in range(4))
    (split / "loss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records(split / "loss.jsonl")[:2]))
    run = cp.Pass(cp.argparse.Namespace(**{**vars(cp_args(common, split)), "only": "loss"}))
    assert run.everything_done(1) and not run.everything_done(2)


def cp_args(common: list[str], out: Path):
    import argparse

    parser = argparse.ArgumentParser()
    for flag in ("--config", "--chain", "--device", "--dtype", "--output", "--only", "--keep", "--loss-batch", "--loss-rows"):
        parser.add_argument(flag)
    parser.add_argument("--loss-data", nargs="*")
    args = parser.parse_args([*common, "--output", str(out)])
    args.gram_from, args.hold, args.wait, args.hours, args.delete, args.part = 1500, "cpu", 0, None, False, "0/1"
    args.redo = False
    args.loss_rows = None
    return args


def test_gqa_heads_read_their_value_head() -> None:
    torch.manual_seed(0)
    size, heads, kv = 4, 6, 2
    state = {"model.layers.0.mlp.down_proj.weight": torch.randn(8, 16),
             "model.layers.0.self_attn.o_proj.weight": torch.randn(8, heads * size),
             "model.layers.0.self_attn.v_proj.weight": torch.randn(kv * size, 8)}
    parts = llama_matrices(state, 1, heads)
    for head in range(heads):
        w_o, w_v = parts[f"L0.H{head}.ov"]
        assert torch.equal(w_o, state["model.layers.0.self_attn.o_proj.weight"][:, head * size:(head + 1) * size])
        group = head // (heads // kv)
        assert torch.equal(w_v, state["model.layers.0.self_attn.v_proj.weight"][group * size:(group + 1) * size])


def test_records_of_another_checkpoint_list_stop_the_run(tmp_path: Path) -> None:
    config = make_chain(tmp_path, "llama", points=5)
    data = loss_set(tmp_path)
    common = ["--chain", "c", "--device", "cpu", "--dtype", "float64", "--loss-data", f"pre={data}"]
    out = tmp_path / "pass"
    cp.main(["--config", str(config), "--output", str(out), *common])
    # steps 20 and 40 leave the chain: 30 has another previous point, and every record another final point
    chains = json.loads(config.read_text())
    chains["chains"][0]["points"] = [p for p in chains["chains"][0]["points"] if p["step"] not in (20, 40)]
    shorter = tmp_path / "shorter.json"
    shorter.write_text(json.dumps(chains))
    with pytest.raises(SystemExit, match="another list of checkpoints"):
        cp.main(["--config", str(shorter), "--output", str(out), *common])
    cp.main(["--config", str(shorter), "--output", str(out), *common, "--redo"])
    fresh = tmp_path / "fresh"
    cp.main(["--config", str(shorter), "--output", str(fresh), *common])
    for name in ("steps.jsonl", "weights.jsonl", "shares.jsonl", "loss.jsonl"):
        ordered = lambda folder: sorted(records(folder / name), key=lambda r: r["step"])  # noqa: E731
        assert json.dumps(ordered(out), sort_keys=True) == json.dumps(ordered(fresh), sort_keys=True), name
    assert [r["prev2"] for r in records(fresh / "weights.jsonl")] == [None, None, 0]


def test_records_name_what_they_were_made_from(tmp_path: Path) -> None:
    config = make_chain(tmp_path, "llama", points=4)
    common = ["--chain", "c", "--device", "cpu", "--dtype", "float64"]
    out = tmp_path / "pass"
    cp.main(["--config", str(config), "--output", str(out), *common])
    points = json.loads(config.read_text())["chains"][0]["points"]

    def run(points: list[dict]) -> cp.Pass:      # a job of the loss alone reads the other files without stopping
        changed = tmp_path / "changed.json"
        changed.write_text(json.dumps({"chains": [{"name": "c", "points": points}]}))
        return cp.Pass(cp.argparse.Namespace(**{**vars(cp_args(common, out)), "config": str(changed), "only": "loss"}))

    # the first point is another revision: every svd and weights record was made with the old one
    other = [{**points[0], "revision": "other"}, *points[1:]]
    assert run(other).current("svd", records(out / "steps.jsonl")) == []
    assert run(other).current("weights", records(out / "weights.jsonl")) == []
    assert len(run(points).current("svd", records(out / "steps.jsonl"))) == 4
    # records written before these keys: the file tells their first point, its revision and W_{t-2}
    newer = {"steps.jsonl": {"revision", "first", "first_revision", "final_revision"},
             "weights.jsonl": {"prev2", "first", "first_revision"}, "shares.jsonl": {"revision"}}
    for name, keys in newer.items():
        (out / name).write_text("".join(json.dumps({k: v for k, v in r.items() if k not in keys}) + "\n"
                                        for r in records(out / name)))
    assert run(other).current("weights", records(out / "weights.jsonl")) == []
    # step 10 leaves: step 30 keeps its previous step 20, but its W_{t-2} was step 10 and is now step 0
    weights = run([p for p in points if p["step"] != 10]).current("weights", records(out / "weights.jsonl"))
    assert [r["step"] for r in weights] == [0]
    # step 0 leaves: no record was made with the new first point as W_0
    assert run(points[1:]).current("weights", records(out / "weights.jsonl")) == []
    assert run(points[1:]).current("svd", records(out / "steps.jsonl")) == []


def test_a_stray_single_file_beside_the_shards_is_not_read(tmp_path: Path) -> None:
    model, other = tiny("llama"), tiny("llama")
    with torch.no_grad():
        for param in other.parameters():
            param.add_(1.0)
    folder = tmp_path / "snapshot"
    model.save_pretrained(folder, safe_serialization=True, max_shard_size="20KB")
    assert (folder / "model.safetensors.index.json").is_file()
    save_file({k: v.contiguous() for k, v in other.state_dict().items()}, str(folder / "model.safetensors"))
    name = "model.layers.1.mlp.down_proj.weight"
    assert torch.equal(cp.Checkpoint(folder).get(name, "cpu", torch.float32), model.state_dict()[name])
    assert (folder / "model.safetensors") not in cp.weight_files(folder)


def test_a_download_keeps_one_copy_of_the_weights(tmp_path: Path) -> None:
    from scripts import download_revisions

    cache = tmp_path / "models--org--m"
    (cache / "blobs").mkdir(parents=True)
    links = {"c1": {"model.safetensors": "single", "pytorch_model.bin": "pickle", "model.safetensors.index.json": "index",
                    "model-00001-of-00001.safetensors": "shard", "config.json": "config"},
             "c2": {"model.safetensors": "single"}}
    for commit, files in links.items():
        (cache / "snapshots" / commit).mkdir(parents=True)
        for file, blob in files.items():
            (cache / "blobs" / blob).write_text(blob)
            (cache / "snapshots" / commit / file).symlink_to(cache / "blobs" / blob)
    download_revisions.drop_other_copies(cache / "snapshots" / "c1",
                                         ["config.json", "model.safetensors.index.json", "model-*.safetensors"])
    assert sorted(p.name for p in (cache / "snapshots" / "c1").iterdir()) == [
        "config.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json"]
    assert (cache / "blobs" / "single").exists()      # c2 still links to it
    assert not (cache / "blobs" / "pickle").exists()


def test_a_download_stream_stops_after_three_jobs_that_fetched_nothing() -> None:
    from scripts import drive_pass_osc

    tries: dict[str, int] = {}
    seen: dict[str, int] = {}
    fetched_at_each_job = [0, 5, 9, 9, 9, 9]      # three jobs fetched something, then three fetched nothing
    counts = [drive_pass_osc.failed_in_a_row(tries, seen, "list", done) for done in fetched_at_each_job]
    assert counts == [0, 0, 0, 1, 2, 3]


def test_delete_revision_keeps_shared_blobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub.constants

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    cache = tmp_path / "models--org--m"
    (cache / "blobs").mkdir(parents=True)
    for blob in ("weights-a", "weights-b", "config"):
        (cache / "blobs" / blob).write_text(blob)
    for rev, commit, weights in (("step1", "c1", "weights-a"), ("step2", "c2", "weights-b"), ("alias", "c2", "weights-b")):
        snap = cache / "snapshots" / commit
        snap.mkdir(parents=True, exist_ok=True)
        for file, blob in (("model.safetensors", weights), ("config.json", "config")):
            if not (snap / file).exists():
                (snap / file).symlink_to(cache / "blobs" / blob)
        (cache / "refs").mkdir(exist_ok=True)
        (cache / "refs" / rev).write_text(commit)
    assert cp.delete_revision("org/m", "step1") == len("weights-a")
    assert not (cache / "blobs" / "weights-a").exists() and (cache / "blobs" / "config").exists()
    assert not (cache / "refs" / "step1").exists() and not (cache / "snapshots" / "c1").exists()
    assert cp.delete_revision("org/m", "step2") == 0      # "alias" points at the same commit
    assert (cache / "blobs" / "weights-b").exists()


def test_effective_rank_survives_a_failing_eigh(monkeypatch: pytest.MonkeyPatch) -> None:
    w = torch.randn(3000, 2100)
    expected = cp.effective_rank(w)
    eigvalsh = torch.linalg.eigvalsh

    def fails_in_float32(a: torch.Tensor) -> torch.Tensor:
        if a.dtype == torch.float32:
            raise torch.linalg.LinAlgError("did not converge")
        return eigvalsh(a)

    monkeypatch.setattr(torch.linalg, "eigvalsh", fails_in_float32)
    got = cp.effective_rank(w)
    assert got == pytest.approx(expected, rel=1e-5)

    def always_fails(a: torch.Tensor) -> torch.Tensor:
        raise torch.linalg.LinAlgError("did not converge")

    monkeypatch.setattr(torch.linalg, "eigvalsh", always_fails)
    assert cp.effective_rank(w) == pytest.approx(expected, rel=1e-5)


def test_retrofit_config_is_olmo3(tmp_path: Path) -> None:
    from transformers import Olmo3Config

    fields = Olmo3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=4, sliding_window=16).to_dict()
    for name, kind, arch in (("plain", "olmo3", "Olmo3ForCausalLM"), ("retrofit", "olmo2-retrofit", "Olmo2RetrofitForCausalLM")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps({**fields, "model_type": kind, "architectures": [arch]}))
    plain, retrofit = cp.model_config(tmp_path / "plain"), cp.model_config(tmp_path / "retrofit")
    assert type(retrofit) is type(plain)
    keep = lambda c: {k: v for k, v in c.to_dict().items() if k not in ("architectures", "transformers_version", "_name_or_path")}
    assert keep(retrofit) == keep(plain)


def test_merge_joins_the_parts_of_a_chain(tmp_path: Path) -> None:
    from scripts import merge_pass_parts

    config = tmp_path / "chains.json"
    config.write_text(json.dumps({"chains": [{"name": "c", "points": [{"step": s} for s in (0, 10, 20, 30)]}]}))
    for i, steps in enumerate(([0, 10], [20, 30])):
        part = tmp_path / f"x-c-p{i}"
        (part / "steps").mkdir(parents=True)
        for name in merge_pass_parts.FILES:
            rows = [{"step": s, "prev": s - 10, "shares": {"q": {}}} for s in steps if s or name != "shares.jsonl"]
            (part / name).write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
        (part / "steps" / f"step{steps[0]}.safetensors").write_bytes(b"x")
    with (tmp_path / "x-c-p1" / "loss.jsonl").open("a") as handle:
        handle.write('{"step": 40, "pr')      # a job stopped while it wrote this record
    merge_pass_parts.main([str(tmp_path), "x-", "--config", str(config)])
    whole = tmp_path / "x-c"
    for name in merge_pass_parts.FILES:
        expected = [s for s in (0, 10, 20, 30) if s or name != "shares.jsonl"]
        assert [r["step"] for r in records(whole / name)] == expected, name
    assert sorted(p.name for p in (whole / "steps").iterdir()) == ["step0.safetensors", "step20.safetensors"]
    assert [r["step"] for r in records(tmp_path / "x-shares" / "c.jsonl")] == [10, 20, 30]


def test_figures_leave_out_excluded_losses(tmp_path: Path) -> None:
    from scripts.plot_pass_metrics import losses

    rows = [{"step": 0, "pre": {"loss": 11.0}}, {"step": 1000, "pre": {"loss": 2.3}, "excluded": "faulty files"},
            {"step": 2000, "pre": {"loss": 2.1}}]
    (tmp_path / "loss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert sorted(losses(tmp_path)) == [0, 2000]


def test_family_figures_put_pythia_and_olmo_on_one_axis_of_tokens(tmp_path: Path) -> None:
    from scripts import plot_pass_metrics as pm

    def run(folder: Path, steps: list[int], eranks: list[float], loss: list[float]) -> None:
        folder.mkdir(parents=True)
        (folder / "weights.jsonl").write_text("".join(json.dumps(
            {"step": s, "matrices": {"layers.0.mlp.dense_4h_to_h.weight": {"erank": e}}}) + "\n" for s, e in zip(steps, eranks)))
        (folder / "loss.jsonl").write_text("".join(json.dumps({"step": s, "pre": {"loss": v}}) + "\n" for s, v in zip(steps, loss)))

    run(tmp_path / "pythia-small", [0, 1, 1000], [10.0, 10.0, 9.0], [11.0, 10.9, 3.0])
    run(tmp_path / "olmo-stage1", [0, 1000, 2000], [20.0, 19.0, 18.0], [12.0, 3.5, 3.0])
    config = {"chains": [{"name": "stage1", "short": "Pre 1", "tokens_per_step": 4 * pm.PYTHIA_TOKENS, "points": []}]}
    olmo = [("OLMo", pm.family(tmp_path, "olmo-", config))]
    fig = pm.fig_families(tmp_path, "pythia-", ["small"], "", olmo, "erank")
    ax = fig.axes[0]
    lines = {line.get_label(): line for line in ax.get_lines() if not line.get_label().startswith("_")}
    assert list(lines) == ["Pythia-small", "OLMo"]
    assert list(lines["OLMo"].get_xdata()) == [4000, 8000]      # in Pythia steps (4 times the tokens per step)
    assert list(lines["OLMo"].get_ydata()) == [0.95, 0.9]      # relative to step 0, which is a lone point
    assert list(lines["Pythia-small"].get_xdata()) == [0.5, 1, 1000]      # Pythia keeps its line from step 0
    assert pm.fig_families(tmp_path, "pythia-", ["small"], "", olmo, "loss").axes[0].get_yscale() == "log"
    # split: Pythia on the left panel, OLMo on the right, each with its own axes and no Pythia spacing line on OLMo's
    fig = pm.fig_families(tmp_path, "pythia-", ["small"], "", olmo, "erank", split=True)
    left, right = fig.axes[:2]
    named = lambda ax: [line.get_label() for line in ax.get_lines() if not line.get_label().startswith("_")]
    assert named(left) == ["Pythia-small"] and named(right) == ["OLMo"]
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Pythia-small", "OLMo"]
    assert right.get_xlim() == (4000, 8000) and left.get_xlim() == (0.5, 1000)      # OLMo's lone step 0 left out
    assert pm.fig_families(tmp_path, "pythia-", ["small"], "", olmo, "loss", split=True).axes[1].get_yscale() == "log"


def test_size_figures_draw_every_kind_and_the_loss_of_one_pythia_size(tmp_path: Path) -> None:
    from scripts import plot_pass_metrics as pm
    run = tmp_path / "pythia-small"
    run.mkdir()
    matrices = lambda e: {"layers.0.attention.q": {"erank": 4 * e}, "layers.0.mlp.dense_4h_to_h.weight": {"erank": e}}
    (run / "weights.jsonl").write_text("".join(json.dumps({"step": s, "matrices": matrices(e)}) + "\n"
                                               for s, e in [(0, 10.0), (1000, 9.0)]))
    (run / "loss.jsonl").write_text("".join(json.dumps({"step": s, "pre": {"loss": v}}) + "\n"
                                            for s, v in [(0, 11.0), (1000, 3.0)]))
    ax = pm.fig_size(run, "erank").axes[0]
    assert {line.get_label(): list(line.get_ydata()) for line in ax.get_lines() if not line.get_label().startswith("_")} \
        == {"Q": [1.0, 0.9], "Down": [1.0, 0.9]}      # every kind, relative to step 0
    ax = pm.fig_size(run, "loss").axes[0]
    assert list(ax.get_lines()[0].get_ydata()) == [11.0, 3.0] and ax.get_yscale() == "log"
    pm.main([str(tmp_path), "pythia-", "--sizes", "small", "--figs", str(tmp_path / "figs")])
    assert {p.name for p in (tmp_path / "figs").iterdir()} >= {"small-pass_erank.pdf", "small-pass_loss.pdf"}
