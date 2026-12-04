"""Text labels for features, written and scored by a language model (after SAEBench's AutoInterp).

Explain: the model reads some of a feature's top tokens, each marked in its context, together with the tokens
that the feature's write direction promotes, and writes a short label and a coarse category.
Detect: another call sees only the label and a shuffled list of contexts, half of them held-out top tokens of
the feature and half random tokens, and names the ones the feature is active on. The detection score is the
share of contexts it gets right; 0.5 is chance. The same test with the label of another feature shows how
far a generic label already gets.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

CATEGORIES = ("qa", "math", "coding", "general", "other")
OPEN, CLOSE = "<<", ">>"

EXPLAIN = """We study one feature of a neural language model. The feature is active on a single token; in each \
example below that token is marked like {open}this{close} and the text before it is its context.

Examples where the feature is most active:
{examples}

Tokens that the feature makes more likely as the next token: {promoted}

Say what the marked tokens have in common, considering the tokens and their context. Reply with one JSON object \
and nothing else:
{{"label": "<at most 12 words>", "category": "<one of: qa, math, coding, general, other>"}}
Categories: qa = question answering text (questions, answers, cloze passages), math = arithmetic or mathematics, \
coding = source code or software, general = ordinary prose, other = none of these or several of them."""

DETECT = """A feature of a neural language model is described as: "{label}"

Below are {count} numbered examples. In each, one token is marked like {open}this{close}. The feature is active \
on the marked token in some of the examples and not in the others.

{examples}

Which examples is the feature active on? Reply with one JSON object and nothing else: {{"active": [<numbers>]}}"""


def show(tokens: Sequence[str], offset: int, before: int = 24, after: int = 3) -> str:
    """The token at `offset` marked in its context, on one line."""
    start = max(0, offset - before)
    text = "".join(tokens[start:offset]) + OPEN + tokens[offset] + CLOSE + "".join(tokens[offset + 1 : offset + 1 + after])
    return text.replace("\n", "\\n")


def explain_prompt(examples: Sequence[str], promoted: Sequence[str]) -> str:
    listed = "\n".join(f"{i + 1}. {example}" for i, example in enumerate(examples))
    return EXPLAIN.format(open=OPEN, close=CLOSE, examples=listed, promoted=", ".join(json.dumps(t) for t in promoted))


def detect_prompt(label: str, examples: Sequence[str]) -> str:
    listed = "\n".join(f"{i + 1}. {example}" for i, example in enumerate(examples))
    return DETECT.format(open=OPEN, close=CLOSE, label=label, count=len(examples), examples=listed)


def _json(text: str) -> dict[str, object]:
    """The last JSON object in a reply, {} if there is none (a reply may open with reasoning or a code fence)."""
    for candidate in reversed(re.findall(r"\{[^{}]*\}", text, flags=re.S)):
        try:
            found = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(found, dict):
            return found
    return {}


def parse_label(reply: str) -> tuple[str, str]:
    """(label, category) of an explain reply; ("", "other") when it cannot be read."""
    found = _json(reply)
    label = str(found.get("label", "")).strip()
    category = str(found.get("category", "other")).strip().lower()
    return label, category if category in CATEGORIES else "other"


def parse_active(reply: str, count: int) -> set[int] | None:
    """The 0-based examples a detect reply names; None when it cannot be read."""
    found = _json(reply).get("active")
    if not isinstance(found, list):
        return None
    try:
        return {int(x) - 1 for x in found if 1 <= int(x) <= count}
    except (TypeError, ValueError):
        return None


def detection_score(named: set[int] | None, active: set[int], count: int) -> float | None:
    """Share of the `count` examples classified correctly; None for an unreadable reply."""
    if named is None:
        return None
    return sum((i in named) == (i in active) for i in range(count)) / count
