from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import scripts.plot_downstream_evals as plot
from scripts.plot_downstream_evals import FIRST, LATE, PANELS, figure, lowest_loss_step, main, series

STEPS = [1000, 2000, 3000, LATE + 1000, LATE + 2000]
LOSS = {0: 11.0, 512: 6.0, 1000: 3.0, 2000: 2.5, 3000: 2.7, LATE + 1000: 2.4, LATE + 2000: 2.6}      # lowest at LATE + 1000


def value(panel: int, step: int, shift: float = 0.0) -> float:
    """A different value for every panel and step (and size, by shift)."""
    return panel + 1 + step / 1e5 + shift


def _write(root: Path, size: str = "14m", shift: float = 0.0) -> None:
    folder = root / "results" / f"pythia-{size}"
    folder.mkdir(parents=True)
    for part, steps in enumerate(([3000, 1000, LATE + 2000], [2000, LATE + 1000])):      # out of order, two parts
        with open(folder / f"records-p{part}.jsonl", "w") as f:
            for step in steps:
                tasks: dict = {}
                for i, (task, metric, _) in enumerate(PANELS):
                    if task != "loss":
                        tasks.setdefault(task, {})[metric] = value(i, step, shift)
                f.write(json.dumps({"step": step, "tasks": tasks}) + "\n")
    run = root / "pass" / f"pythia-{size}-pass"
    run.mkdir(parents=True)
    (run / "loss.jsonl").write_text("".join(json.dumps({"step": s, "pre": {"loss": v + shift}}) + "\n"
                                            for s, v in LOSS.items()))


def test_series_reads_every_part_from_step_1000_in_step_order(tmp_path: Path) -> None:
    _write(tmp_path)
    found = series(tmp_path / "results", tmp_path / "pass", "14m")
    assert found["loss", "loss"] == (STEPS, [LOSS[s] for s in STEPS])
    for i, (task, metric, _) in enumerate(PANELS[1:], start=1):
        assert found[task, metric] == (STEPS, [value(i, s) for s in STEPS]), (task, metric)
    assert lowest_loss_step(found) == LATE + 1000
    early = series(tmp_path / "results", tmp_path / "pass", "14m", first=1)      # the loss has steps 0 and 512 too
    assert early["loss", "loss"] == ([512, *STEPS], [6.0] + [LOSS[s] for s in STEPS])


@pytest.mark.parametrize("start", [FIRST, LATE])
def test_figure_draws_each_panel_under_its_title(tmp_path: Path, start: int) -> None:
    _write(tmp_path)
    found = series(tmp_path / "results", tmp_path / "pass", "14m")
    fig = figure(found, "14m", start)
    try:
        assert f"step {(LATE + 1000) // 1000}k" in fig.texts[0].get_text()      # the suptitle
        for ax, (task, metric, title) in zip(fig.axes, PANELS):
            line, dashed = ax.get_lines()
            steps = [s for s in STEPS if s >= start]
            assert "".join(ax.get_title(loc) for loc in ("left", "center", "right")) == title      # _style puts it left
            assert list(line.get_xdata()) == steps
            assert list(line.get_ydata()) == [found[task, metric][1][STEPS.index(s)] for s in steps]
            assert list(dashed.get_xdata()) == [LATE + 1000] * 2
            assert ax.get_yscale() == ("log" if metric.endswith("perplexity") and start == FIRST else "linear")
    finally:
        plt.close(fig)


def test_a_perplexity_over_two_decades_has_its_decades_labelled_alone(tmp_path: Path) -> None:
    _write(tmp_path)
    found = series(tmp_path / "results", tmp_path / "pass", "14m")
    found["lambada_openai", "perplexity"] = (STEPS, [3000.0, 300.0, 30.0, 6.0, 5.0])
    found["wikitext", "word_perplexity"] = (STEPS, [100.0, 60.0, 30.0, 20.0, 15.0])
    fig = figure(found, "14m", FIRST)
    try:
        fig.canvas.draw()
        minor = {title: [t.get_text() for t in ax.yaxis.get_minorticklabels() if t.get_text()]
                 for ax, (_, _, title) in zip(fig.axes, PANELS)}
        assert minor[PANELS[4][2]] == [] and {"20", "30", "50"} <= set(minor[PANELS[8][2]])      # under a decade: as before
    finally:
        plt.close(fig)


def test_main_draws_both_views_of_each_size_from_its_own_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, "14m")
    _write(tmp_path, "70m", shift=100.0)
    drawn = []

    def spy(found, size, start):
        drawn.append((size, start, found["loss", "loss"][1][0]))
        return plt.figure()
    monkeypatch.setattr(plot, "figure", spy)
    main(["--results", str(tmp_path / "results"), "--loss", str(tmp_path / "pass"), "--sizes", "14m", "70m",
          "--figs", str(tmp_path / "figs")])
    assert drawn == [("14m", FIRST, 3.0), ("14m", LATE, 3.0), ("70m", FIRST, 103.0), ("70m", LATE, 103.0)]
    assert sorted(f.name for f in (tmp_path / "figs").iterdir()) == [
        f"pythia-{size}-downstream{view}.svg" for size in ("14m", "70m") for view in ("-late", "")]


def test_main_refuses_missing_or_uneven_data(tmp_path: Path) -> None:
    _write(tmp_path)
    args = ["--results", str(tmp_path / "results"), "--loss", str(tmp_path / "pass"), "--figs", str(tmp_path / "figs")]
    for sizes in (["6.9b"], ["14m", "31m"]):      # no records of either
        with pytest.raises(SystemExit):
            main([*args, "--sizes", *sizes])
    (tmp_path / "results" / "pythia-14m" / "records-p1.jsonl").unlink()      # tasks lack two steps of the loss
    with pytest.raises(SystemExit):
        main([*args, "--sizes", "14m"])


def test_the_first_column_holds_the_loss_and_the_perplexities() -> None:
    from scripts.plot_downstream_evals import COLUMNS
    first = [metric for i, (_, metric, _) in enumerate(PANELS) if i % COLUMNS == 0]
    rest = {metric for i, (_, metric, _) in enumerate(PANELS) if i % COLUMNS}
    assert first == ["loss", "perplexity", "word_perplexity"] and rest == {"acc"}
