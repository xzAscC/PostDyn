from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from scripts.plot_svd_dynamics import PYTHIA_TOKENS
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
