from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.plot_svd_dynamics import PYTHIA_TOKENS
from scripts.plot_tokens_per_param import PARAMS, main, on_axis


@pytest.mark.parametrize("size, d, layers, ff, vocab", [("70m", 512, 6, 2048, 50304), ("12b", 5120, 36, 20480, 50688)])
def test_params_follow_the_config(size: str, d: int, layers: int, ff: int, vocab: int) -> None:
    inner = layers * (4 * d * d + 2 * d * ff + 9 * d + ff) + 2 * d
    assert PARAMS[size] == (inner + 2 * vocab * d, inner)


def test_on_axis_divides_the_tokens_by_the_parameters() -> None:
    curves = {"70m": ([1000, 2000], [0.6, 0.5])}
    assert on_axis(curves, per_param=False) == [([1000 * PYTHIA_TOKENS, 2000 * PYTHIA_TOKENS], [0.6, 0.5])]
    (x, _), = on_axis(curves, per_param=True, embeddings=False)
    assert x == pytest.approx([1000 * PYTHIA_TOKENS / 18_915_328, 2000 * PYTHIA_TOKENS / 18_915_328])


def _run(root: Path, size: str, shift: float) -> Path:
    run = root / f"pythia-{size}-pass"
    run.mkdir()
    records = []
    for prev, step in zip([0, 1, 2, 4, 8, 1000], [1, 2, 4, 8, 1000, 2000]):
        attn = 0.4 + shift + 0.01 * step ** 0.5
        records.append({"final": 143000, "step": step, "prev": prev,
                        "shares": {"q": {"L0.attn": 1.0, "L0.mlp": 1.0}, "share": {"L0.attn": attn, "L0.mlp": 1 - attn}}})
    (run / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return run


def test_main_draws_every_size_and_those_from_1b(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs = [str(_run(tmp_path, size, shift)) for size, shift in (("410m", 0.0), ("1b", 0.05), ("1.4b", 0.1))]
    main([*runs, "--figs", str(tmp_path / "figs")])
    assert sorted(f.name for f in (tmp_path / "figs").iterdir()) == ["pythia-tokens_per_param-1b.svg",
                                                                    "pythia-tokens_per_param.svg"]
    printed = capsys.readouterr().out
    assert "3 sizes from 410m" in printed and "2 sizes from 1b" in printed
