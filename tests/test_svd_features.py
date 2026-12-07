"""Contract tests for the activations of the top singular components on the four-class corpus."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from postdyn.svd_dynamics import head_columns
from postdyn.svd_features import (
    NOT_SPECIFIC,
    TopTokens,
    class_counts,
    classify,
    cut_windows,
    distinct_docs,
    pack_windows,
    permutation_level,
    qa_text,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_qa_text_gives_each_benchmark_item_with_its_correct_answer() -> None:
    assert qa_text("lambada", {"text": "a b c"}) == "a b c"
    assert qa_text("piqa", {"goal": "Open a jar?", "sol1": "Twist.", "sol2": "Smash.", "label": "0"}) == \
        "Question: Open a jar?\nAnswer: Twist."
    assert qa_text("winogrande", {"sentence": "Ann beat Bo so _ won.", "option1": "Ann", "option2": "Bo", "answer": "1"}) == \
        "Ann beat Bo so Ann won."
    arc = {"question": "Sky?", "choices": {"text": ["Red", "Blue"], "label": ["A", "B"]}, "answerKey": "B"}
    assert qa_text("arc_easy", arc) == "Question: Sky?\nAnswer: Blue"
    sciq = {"question": "H2O?", "correct_answer": "water", "support": "Water is H2O."}
    assert qa_text("sciq", sciq) == "Water is H2O.\nQuestion: H2O?\nAnswer: water"
    assert qa_text("sciq", {**sciq, "support": ""}) == "Question: H2O?\nAnswer: water"


def test_windows_pack_short_texts_whole_and_cut_long_ones() -> None:
    assert pack_windows([[1, 2], [3, 4], [5, 6, 7]], width=5, joiner=[0]) == [[1, 2, 0, 3, 4], [5, 6, 7]]
    assert pack_windows([[1, 2, 3, 4, 5, 6, 7]], width=5) == [[1, 2, 3, 4, 5]]
    assert cut_windows(list(range(11)), width=4) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert cut_windows(list(range(11)), width=4, limit=1) == [[0, 1, 2, 3]]


def test_top_tokens_keeps_the_largest_activations_over_all_batches() -> None:
    top = TopTokens(features=2, n=3)
    top.update(torch.tensor([[1.0, -1.0], [5.0, 0.0], [3.0, 2.0]]), torch.tensor([10, 11, 12]))
    top.update(torch.tensor([[4.0, 9.0], [0.5, 1.0]]), torch.tensor([20, 21]))
    assert top.values.tolist() == [[5.0, 4.0, 3.0], [9.0, 2.0, 1.0]]
    assert top.positions.tolist() == [[11, 20, 12], [20, 12, 21]]


def test_a_class_needs_many_documents_not_one_long_document() -> None:
    generator = torch.Generator().manual_seed(0)
    doc_class = torch.arange(40) % 4      # 40 documents, 10 of each class
    spread = torch.arange(0, 40, 4).repeat(2)[None]      # top tokens in the 10 documents of class 0, twice each
    single = torch.full((1, 20), 5)      # all top tokens in one document
    mixed = torch.arange(20)[None]      # five documents of every class
    docs = torch.cat([spread, single, mixed])
    counts = class_counts(doc_class[docs], 4)
    assert counts.tolist() == [[20, 0, 0, 0], [0, 20, 0, 0], [5, 5, 5, 5]]
    assert distinct_docs(docs, doc_class, 4).tolist() == [[10, 0, 0, 0], [0, 1, 0, 0], [5, 5, 5, 5]]
    level = permutation_level(docs, doc_class, 4, permutations=200, generator=generator)
    assert level[1] == pytest.approx(1.0)      # one document always falls into one class
    assert level[0] < 0.7
    assert classify(counts, level).tolist() == [0, NOT_SPECIFIC, NOT_SPECIFIC]


def test_class_counts_ignore_empty_slots() -> None:
    assert class_counts(torch.tensor([[0, 2, 2, -1]]), 3).tolist() == [[1, 0, 2]]
    assert distinct_docs(torch.tensor([[3, 3, -1, 1]]), torch.tensor([0, 1, 0, 1]), 2).tolist() == [[0, 2]]


def _checkpoints(root: Path, steps: list[int]) -> GPTNeoXConfig:
    _ = torch.manual_seed(0)
    config = GPTNeoXConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                           vocab_size=50, max_position_embeddings=32)
    model = GPTNeoXForCausalLM(config)
    for step in steps:
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim == 2:
                    _ = parameter.add_(0.05 * torch.randn_like(parameter))
        folder = root / f"step{step}"
        model.save_pretrained(str(folder))
    return config


def test_runner_saves_the_activation_of_each_feature_on_its_top_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, out, feats = tmp_path / "ckpt", tmp_path / "svd", tmp_path / "features"
    _checkpoints(root, [0, 1, 2])
    importlib.import_module("scripts.run_svd_dynamics").main(["--root", str(root), "--output", str(out), "--device", "cpu"])
    _ = torch.manual_seed(1)
    windows, width = 16, 12
    tokens = torch.randint(0, 50, (windows, width), dtype=torch.int32)
    lengths = torch.full((windows,), width, dtype=torch.int32)
    lengths[3] = 7      # one padded window
    save_file({"tokens": tokens, "length": lengths, "class": (torch.arange(windows) % 4).to(torch.int8),
               "doc": torch.arange(windows, dtype=torch.int32)}, str(tmp_path / "corpus.safetensors"))
    argv = ["--root", str(root), "--basis-dir", str(out / "basis"), "--corpus", str(tmp_path / "corpus.safetensors"),
            "--output", str(feats), "--device", "cpu", "--top", "8", "--keep", "4", "--batch", "5"]
    main = importlib.import_module("scripts.run_svd_features").main

    def killed(_tensors: object, name: str) -> None:
        _ = Path(name).write_bytes(b"half a file")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:      # a job killed while it writes: no file that would count as done
        patch.setattr("postdyn.persistence.save_file", killed)
        with pytest.raises(KeyboardInterrupt):
            main([*argv, "--shard", "0/2"])
    assert list((feats / "steps").iterdir()) == []
    main([*argv, "--shard", "0/2"])
    assert sorted(p.name for p in (feats / "steps").iterdir()) == ["step0.safetensors", "step2.safetensors"]
    main(argv)
    assert len(list((feats / "steps").iterdir())) == 3
    meta = json.loads((feats / "meta.json").read_text())
    assert (meta["k_down"], meta["k_ov"], meta["layers"], meta["heads"]) == (3, 1, 2, 4)
    saved = load_file(str(feats / "steps" / "step2.safetensors"))
    features = 2 * 3 + 2 * 4 * 1
    assert saved["top_val"].shape == (features, 2, 4) and saved["top_pos"].shape == (features, 2, 4)
    assert saved["class_top"].shape == (features, 2, 4) and saved["class_mean"].shape == (features, 2, 4)
    assert (saved["class_top"].sum(-1) == 8).all()
    assert (saved["top_val"][:, :, 0] >= saved["top_val"][:, :, 1]).all()
    position = saved["top_pos"]
    assert ((position % width) != 0).all()      # the first token of a window has no context and is left out
    assert not ((position // width == 3) & (position % width >= 7)).any()      # padding is left out

    # the saved activation equals u_i . (W z) computed directly from the model, for an MLP and an OV feature
    model = GPTNeoXForCausalLM.from_pretrained(str(root / "step2")).eval()
    basis = load_file(str(out / "basis" / "step2.safetensors"))
    seen: dict[str, torch.Tensor] = {}
    layer = model.gpt_neox.layers[1]
    _ = layer.mlp.dense_4h_to_h.register_forward_pre_hook(lambda _m, a: seen.__setitem__("z", a[0]))
    _ = layer.attention.dense.register_forward_pre_hook(lambda _m, a: seen.__setitem__("x", a[0]))
    with torch.no_grad():
        _ = model(tokens.long())
        written = seen["z"] @ layer.mlp.dense_4h_to_h.weight.T      # W z, without the bias
        down = (written @ basis["L1.down/u"][:, 0]).flatten()
        head = 2
        block = head_columns(head, 8)
        ov = ((seen["x"][..., block] @ layer.attention.dense.weight[:, block].T) @ basis["L1.H2.ov/u"][:, 0]).flatten()
    down_index = 1 * 3 + 0
    ov_index = 2 * 3 + (1 * 4 + head) * 1 + 0
    for index, direct in ((down_index, down), (ov_index, ov)):
        for sign, side in ((1.0, 0), (-1.0, 1)):
            where = int(saved["top_pos"][index, side, 0])
            assert float(saved["top_val"][index, side, 0]) == pytest.approx(sign * float(direct[where]), rel=1e-4, abs=1e-5)


def test_plots_follow_the_classes_and_their_changes(tmp_path: Path) -> None:
    plots = importlib.import_module("scripts.plot_svd_features")
    root, out, feats, figs = tmp_path / "ckpt", tmp_path / "svd", tmp_path / "features", tmp_path / "figs"
    _checkpoints(root, [0, 1, 2])
    importlib.import_module("scripts.run_svd_dynamics").main(["--root", str(root), "--output", str(out), "--device", "cpu"])
    _ = torch.manual_seed(1)
    windows, width = 16, 12
    save_file({"tokens": torch.randint(0, 50, (windows, width), dtype=torch.int32),
               "length": torch.full((windows,), width, dtype=torch.int32),
               "class": (torch.arange(windows) % 4).to(torch.int8), "doc": torch.arange(windows, dtype=torch.int32)},
              str(tmp_path / "corpus.safetensors"))
    importlib.import_module("scripts.run_svd_features").main(
        ["--root", str(root), "--basis-dir", str(out / "basis"), "--corpus", str(tmp_path / "corpus.safetensors"),
         "--output", str(feats), "--device", "cpu", "--top", "8", "--keep", "4"])
    meta, labels = plots.load(feats)
    assert list(labels) == [0, 1, 2]
    assert plots.feature_index(meta, "L1.down") == 3 and plots.feature_index(meta, "L1.H2.ov") == 6 + 6
    shares = plots.class_shares(meta, labels, "down")
    assert shares.shape == (3, 5) and shares.sum(1) == pytest.approx(1.0)
    changes = plots.transitions(meta, labels, out)
    assert list(changes) == [1, 2]
    assert changes[2]["down"].sum() == 2 * 3 * 2 and changes[2]["ov"].sum() == 2 * 4 * 1 * 2      # both sides of every top component
    # another threshold on the class share: 0.5 gives the saved labels back; a higher one keeps a subset of them
    assert all(torch.equal(plots.relabel(feats, 0.5)[step], labels[step].long()) for step in labels)
    for step, high in plots.relabel(feats, 0.9).items():
        kept = high != NOT_SPECIFIC
        assert torch.equal(high[kept], labels[step].long()[kept])
    plots.main([str(feats), "--svd", str(out), "--figs", str(figs)])
    assert sorted(p.name for p in figs.iterdir()) == ["feat_classes-s0.7.pdf", "feat_classes-s0.9.pdf", "feat_classes.pdf",
                                                      "feat_transitions.pdf"]
    # several models side by side: this run twice, once with its features (the folder <run>-features) and once without
    sizes = importlib.import_module("scripts.plot_svd_sizes")
    _ = feats.rename(tmp_path / "svd-features")
    steps, part = sizes.attention_part(sizes.dynamics.load(out))
    assert steps == [1, 2] and all(0 <= value <= 1 for value in part)
    assert sizes.with_partner(sizes.dynamics.load(out), "down")[0] == [1, 2]
    assert sizes.with_class(tmp_path / "svd-features", "ov")[0] == [0, 1, 2]
    _ = (tmp_path / "other").symlink_to(out)
    fig = sizes.fig_sizes({"small": out, "large": tmp_path / "other"})
    assert [len(ax.lines) for ax in fig.axes] == [3, 2, 2, 1, 1, 2]      # the even split; features of one model only
    sizes.main([str(out), str(tmp_path / "other"), "--figs", str(figs)])
    assert (figs / "svd_sizes.pdf").is_file()
    # the Pythia sizes next to models trained in stages (records of run_update_shares.py)
    share = {"L0.attn": 0.3, "L0.mlp": 0.7}
    record = lambda p, s: {"prev": p, "step": s, "shares": {"q": share, "share": share}}      # noqa: E731
    (tmp_path / "staged").mkdir()
    (tmp_path / "staged" / "pre.jsonl").write_text("".join(json.dumps(record(p, s)) + "\n" for p, s in ((1000, 2000), (0, 1000))))
    (tmp_path / "staged" / "dpo.jsonl").write_text(json.dumps(record(0, 1)) + "\n")
    config = {"chains": [{"name": "pre", "short": "Pre 1", "points": []}, {"name": "dpo", "short": "DPO", "points": []}]}
    (tmp_path / "staged.json").write_text(json.dumps(config))
    fig = sizes.fig_families({"small": out}, {"Other 1B": sizes.chains_plot.load(tmp_path / "staged", config)})
    pre, dpo = fig.axes[2], fig.axes[2 + sizes.STAGES.index("DPO")]
    assert len(fig.axes) == 2 * (2 + len(sizes.STAGES))      # rows log and linear: Pythia, a gap, one per stage
    assert list(pre.lines[0].get_xdata()) == [0.5, 1] and list(pre.lines[0].get_ydata()) == pytest.approx([30, 30])      # by progress
    assert list(dpo.lines[0].get_xdata()) == [0, 1]      # one segment without steps: across the column
    staged = sizes.chains_plot.load(tmp_path / "staged", config)
    one = sizes.fig_families({"small": out, "large": out}, {"Other 1B": staged}, rows=("linear",), split=None)
    assert len(one.axes) == 2 + len(sizes.STAGES)      # one row: the linear axis only
    assert one.axes[2].get_xscale() == "linear" and list(one.axes[2].lines[0].get_xdata()) == [0.5, 1]
    assert any("r}$ = 1.00" in t.get_text() for t in one.axes[0].texts)      # one r over the whole run
    same, mirrored = ([1, 2, 3, 4], [0.1, 0.3, 0.2, 0.4]), ([1, 2, 3, 4], [0.4, 0.2, 0.3, 0.1])
    assert sizes.size_similarity([same, same], 2) == pytest.approx((1, 1))      # r of the phases before and after
    assert sizes.size_similarity([same, mirrored], 2)[1] == pytest.approx(-1)
    assert sizes.pair_r([same, mirrored], sizes.common_steps([same, mirrored])) == pytest.approx(-1)
    shifted = ([2, 3, 4, 5], [0.3, 0.2, 0.4, 0.5])      # x of one curve at other places: compared where both are
    assert sizes.aligned_r(same, same) == pytest.approx(1)
    assert sizes.aligned_r(same, mirrored) == pytest.approx(-1)
    assert sizes.aligned_r(same, shifted) == pytest.approx(1)      # both read 0.3, 0.2, 0.4 at x = 2, 3, 4
    assert sizes.mean_aligned_r([same, mirrored]) == pytest.approx(-1)      # one pair: its r
    assert sizes.mean_aligned_r([same, same, mirrored]) == pytest.approx(-1 / 3)      # pairs: 1, -1, -1
    sizes.main([str(out), "--figs", str(figs), "--chains", f"Other 1B={tmp_path / 'staged'}:{tmp_path / 'staged.json'}"])
    assert all((figs / f"svd_families{suffix}.pdf").is_file() for suffix in ("", "-log", "-lin"))
    sizes.main([str(out), "--figs", str(tmp_path / "whole"), "--whole", "--chains",
                f"Other 1B={tmp_path / 'staged'}:{tmp_path / 'staged.json'}"])
    assert (tmp_path / "whole" / "svd_families-lin.pdf").is_file()
    # a checkpoint that does not belong to the run: left out, and the next step is not compared with it
    for run in (out, tmp_path / "svd-features"):
        (run / "excluded.json").write_text("[1]")
    records = sizes.dynamics.load(out)
    assert [r["step"] for r in records] == [0, 2] and "shares" not in records[1]
    assert "match" not in records[1]["matrices"]["L0.down"]["W"] and "overlap_final" in records[1]["matrices"]["L0.down"]["W"]
    assert list(plots.load(tmp_path / "svd-features")[1]) == [0, 2]
    assert plots.transitions(*plots.load(tmp_path / "svd-features"), out) == {}
