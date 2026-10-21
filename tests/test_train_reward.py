import pytest

pytest.importorskip("math_verify")
pytest.importorskip("verl")  # runs in verl's environment on OSC

from sft.reward import compute_score  # noqa: E402


@pytest.mark.parametrize(
    ("solution", "truth", "score"),
    [
        ("<think>\n2+2\n</think>\n\nThe answer is \\boxed{4}.", "4", 1.0),
        ("So we get \\boxed{\\frac{1}{2}}", "0.5", 1.0),
        ("So we get \\boxed{3}", "4", 0.0),
        ("no final answer here", "4", 0.0),
    ],
)
def test_compute_score(solution, truth, score):
    assert compute_score("openr1_math", solution, truth) == score
