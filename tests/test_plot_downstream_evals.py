from __future__ import annotations

import json
from pathlib import Path

from scripts.plot_downstream_evals import PANELS, lowest_loss_step, main, series


def _write(root: Path, size: str = "14m") -> None:
    folder = root / "results" / f"pythia-{size}"
    folder.mkdir(parents=True)
    tasks = {}
    for task, metric, _ in PANELS[1:]:
        tasks.setdefault(task, {})[metric] = 0.5
    with open(folder / "records-p0.jsonl", "w") as f:
        for step in (3000, 1000, 2000):      # out of order, as parts write them
            f.write(json.dumps({"step": step, "tasks": tasks}) + "\n")
    run = root / "pass" / f"pythia-{size}-pass"
    run.mkdir(parents=True)
    losses = {0: 11.0, 512: 6.0, 1000: 3.0, 2000: 2.5, 3000: 2.7}
    (run / "loss.jsonl").write_text("".join(json.dumps({"step": s, "pre": {"loss": v}}) + "\n" for s, v in losses.items()))


def test_series_starts_at_step_1000_in_step_order(tmp_path: Path) -> None:
    _write(tmp_path)
    found = series(tmp_path / "results", tmp_path / "pass", "14m")
    assert found["loss", "loss"] == ([1000, 2000, 3000], [3.0, 2.5, 2.7])
    assert found["wikitext", "word_perplexity"] == ([1000, 2000, 3000], [0.5, 0.5, 0.5])
    assert lowest_loss_step(found) == 2000
    early = series(tmp_path / "results", tmp_path / "pass", "14m", first=1)
    assert early["loss", "loss"] == ([512, 1000, 2000, 3000], [6.0, 3.0, 2.5, 2.7])


def test_main_writes_both_views(tmp_path: Path) -> None:
    _write(tmp_path)
    main(["--results", str(tmp_path / "results"), "--loss", str(tmp_path / "pass"), "--sizes", "14m",
          "--figs", str(tmp_path / "figs")])
    assert sorted(f.name for f in (tmp_path / "figs").iterdir()) == ["pythia-14m-downstream-late.svg",
                                                                    "pythia-14m-downstream.svg"]


def test_the_first_column_holds_the_loss_and_the_perplexities() -> None:
    from scripts.plot_downstream_evals import COLUMNS
    first = [metric for i, (_, metric, _) in enumerate(PANELS) if i % COLUMNS == 0]
    rest = {metric for i, (_, metric, _) in enumerate(PANELS) if i % COLUMNS}
    assert first == ["loss", "perplexity", "word_perplexity"] and rest == {"acc"}
