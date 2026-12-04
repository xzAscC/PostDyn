"""Contract tests for the prompts and the parsing of the feature labels."""

from __future__ import annotations

import pytest

from postdyn.svd_labels import detect_prompt, detection_score, explain_prompt, parse_active, parse_label, show


def test_show_marks_one_token_in_its_context_on_one_line() -> None:
    tokens = ["What", " is", " 2", "+", "2", "?", "\n", "4", "\n"]
    assert show(tokens, 6, before=3, after=1) == "+2?<<\\n>>4"
    assert show(tokens, 0) == "<<What>> is 2+"


def test_prompts_list_the_examples_and_the_promoted_tokens() -> None:
    prompt = explain_prompt(["a <<b>> c", "d <<e>>"], [" the", "\n"])
    assert "1. a <<b>> c\n2. d <<e>>" in prompt
    assert '" the", "\\n"' in prompt
    assert '{"label": "<at most 12 words>"' in prompt
    detect = detect_prompt("line breaks after a question", ["x <<y>>", "z <<w>>", "q <<r>>"])
    assert 'described as: "line breaks after a question"' in detect and "Below are 3 numbered examples" in detect
    assert '{"active": [<numbers>]}' in detect


def test_replies_are_read_from_their_last_json_object() -> None:
    assert parse_label('Sure.\n```json\n{"label": "newline after a question", "category": "Math"}\n```') == \
        ("newline after a question", "math")
    assert parse_label('{"label": "x", "category": "poetry"}') == ("x", "other")
    assert parse_label("no json here") == ("", "other")
    assert parse_active('thinking {"a": 1} ... {"active": [1, 3, 9]}', count=4) == {0, 2}
    assert parse_active('{"active": []}', count=4) == set()
    assert parse_active("I cannot tell", count=4) is None


def test_detection_score_is_the_share_of_examples_classified_correctly() -> None:
    assert detection_score({0, 1}, {0, 1}, 4) == pytest.approx(1.0)
    assert detection_score({0, 2}, {0, 1}, 4) == pytest.approx(0.5)
    assert detection_score(set(), {0, 1}, 4) == pytest.approx(0.5)
    assert detection_score(None, {0, 1}, 4) is None


def test_runner_labels_sampled_features_with_any_language_model(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import importlib
    import json
    import sys
    from pathlib import Path

    import torch
    from safetensors.torch import save_file

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    _ = torch.manual_seed(0)
    root, out, feats = tmp_path / "ckpt", tmp_path / "svd", tmp_path / "features"
    config = GPTNeoXConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                           vocab_size=50, max_position_embeddings=32)
    GPTNeoXForCausalLM(config).save_pretrained(str(root / "step0"))
    importlib.import_module("scripts.run_svd_dynamics").main(["--root", str(root), "--output", str(out), "--device", "cpu"])
    windows, width = 16, 12
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    save_file({"tokens": torch.randint(0, 50, (windows, width), dtype=torch.int32),
               "length": torch.full((windows,), width, dtype=torch.int32),
               "class": (torch.arange(windows) % 4).to(torch.int8), "doc": torch.arange(windows, dtype=torch.int32)},
              str(corpus_dir / "corpus.safetensors"))
    (corpus_dir / "corpus.json").write_text(json.dumps({"tokenizer": "unused"}))
    importlib.import_module("scripts.run_svd_features").main(
        ["--root", str(root), "--basis-dir", str(out / "basis"), "--corpus", str(corpus_dir / "corpus.safetensors"),
         "--output", str(feats), "--device", "cpu", "--top", "24", "--keep", "20"])

    class Pieces:
        @staticmethod
        def decode(ids: list[int]) -> str:
            return f" t{ids[0]}"

    import transformers

    original = transformers.AutoTokenizer.from_pretrained
    transformers.AutoTokenizer.from_pretrained = staticmethod(lambda *_a, **_k: Pieces())  # type: ignore[method-assign]
    prompts: list[str] = []

    def fake(batch: list[str]) -> list[str]:
        prompts.extend(batch)
        return ['{"label": "tokens t7", "category": "math"}' if "Say what" in p else '{"active": [1, 2, 3, 4, 5]}' for p in batch]

    try:
        importlib.import_module("scripts.run_svd_labels").main(
            ["--root", str(root), "--features", str(feats), "--basis-dir", str(out / "basis"),
             "--corpus", str(corpus_dir / "corpus.safetensors"), "--steps", "0", "--per-part", "3",
             "--output", str(tmp_path / "labels")], llm=fake)
    finally:
        transformers.AutoTokenizer.from_pretrained = original  # type: ignore[method-assign]
    rows = [json.loads(line) for line in (tmp_path / "labels" / "labels" / "step0.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and {row["part"] for row in rows} == {"down", "ov"}
    assert all(row["label"] == "tokens t7" and row["category"] == "math" and len(row["promoted"]) == 10 for row in rows)
    assert all(0.0 <= row["detection"] <= 1.0 and row["control_label"] == "tokens t7" for row in rows)
    assert len(prompts) == 3 * 6 and "<<" in prompts[0] and 'described as: "tokens t7"' in prompts[-1]


def test_label_figures_follow_the_scores_and_the_categories_over_training(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import importlib
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    plot = importlib.import_module("scripts.plot_svd_features")
    folder = tmp_path / "run" / "labels"
    folder.mkdir(parents=True)

    def row(part: str, category: str, detection: float | None, control: float) -> dict[str, object]:
        return {"part": part, "category": category, "detection": detection, "detection_control": control,
                "label": "a line separator\u2028inside a text"}

    (folder / "step16.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [
        row("down", "math", 0.6, 0.5), row("down", "other", 0.8, 0.5), row("down", "qa", None, 0.4), row("ov", "general", 1.0, 0.6)]))
    (folder / "step0.jsonl").write_text(json.dumps(row("down", "other", 0.5, 0.5)) + "\n" + json.dumps(row("ov", "other", 0.5, 0.7)) + "\n")
    labels = plot.load_labels(tmp_path / "run")
    assert list(labels) == [0, 16]      # in step order
    mean, error = plot.label_scores(labels, "down", "detection")
    assert mean == pytest.approx([0.5, 0.7]) and error[1] == pytest.approx(0.1)      # an unreadable reply is left out
    assert plot.label_scores(labels, "ov", "detection_control")[0] == pytest.approx([0.7, 0.6])
    shares = plot.category_shares(labels, "down")      # columns: qa, math, coding, general, other
    assert shares[1] == pytest.approx([1 / 3, 1 / 3, 0, 0, 1 / 3])
    scores, categories = plot.fig_label_scores(labels), plot.fig_label_categories(labels)
    assert [len(ax.lines) for ax in scores.axes] == [3, 3]      # own label, another feature's label, chance
    assert len(categories.axes) == 2
