"""Where the top singular components of the weights are active: a fixed corpus of four text classes.

Component i of a matrix W = U diag(s) V^T is active on a token by the part of the module's output W z that
lies along its write direction: a_i = u_i . (W z) = s_i v_i . z, with z the module's input at that token.
Its positive and its negative side count as two features, as an SVD fixes a component only up to a sign.

The corpus has the classes qa, math, coding and general with the same number of windows each, of equal width;
a document is one source text (a Pile document, or one window of packed benchmark questions). A window of
questions holds whole questions only and is not always full, so qa has about a tenth fewer tokens.
A feature's class comes from its top tokens, the N tokens of the corpus with the largest activation: the share
of them in each class (class_counts), and how far the largest share is above the largest share after the
classes of the documents are shuffled (permutation_level), since top tokens that sit in one long document
would otherwise pass for a class.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

TEXT_CLASSES = ("qa", "math", "coding", "general")
NOT_SPECIFIC = -1


def qa_text(dataset: str, row: Mapping[str, Any]) -> str:
    """One benchmark item as the text the model would read, with its correct answer."""
    if dataset == "lambada":
        return str(row["text"])
    if dataset == "piqa":
        return f"Question: {row['goal']}\nAnswer: {row['sol2'] if int(row['label']) else row['sol1']}"
    if dataset == "winogrande":
        option = row["option1"] if str(row["answer"]) == "1" else row["option2"]
        return str(row["sentence"]).replace("_", str(option))
    if dataset == "arc_easy":
        choices = row["choices"]
        answer = choices["text"][list(choices["label"]).index(row["answerKey"])]
        return f"Question: {row['question']}\nAnswer: {answer}"
    if dataset == "sciq":
        support = f"{row['support']}\n" if row.get("support") else ""
        return f"{support}Question: {row['question']}\nAnswer: {row['correct_answer']}"
    raise ValueError(f"unknown dataset {dataset}")


def pack_windows(docs: Sequence[Sequence[int]], width: int, joiner: Sequence[int] = ()) -> list[list[int]]:
    """Fill windows of at most `width` tokens with whole short texts, `joiner` between them; long texts are cut."""
    windows: list[list[int]] = []
    current: list[int] = []
    for doc in docs:
        tokens = list(doc)[:width]
        if current and len(current) + len(joiner) + len(tokens) > width:
            windows.append(current)
            current = []
        current = current + list(joiner) + tokens if current else tokens
    if current:
        windows.append(current)
    return windows


def cut_windows(tokens: Sequence[int], width: int, limit: int | None = None) -> list[list[int]]:
    """The first full windows of one long text, at most `limit` of them."""
    count = len(tokens) // width
    if limit is not None:
        count = min(count, limit)
    return [list(tokens[i * width : (i + 1) * width]) for i in range(count)]


class TopTokens:
    """The N largest activations of each feature seen so far, with the positions of their tokens."""

    def __init__(self, features: int, n: int, device: torch.device | str = "cpu") -> None:
        self.values = torch.full((features, n), float("-inf"), device=device)
        self.positions = torch.full((features, n), -1, dtype=torch.long, device=device)

    def update(self, acts: torch.Tensor, positions: torch.Tensor) -> None:
        """acts (tokens, features), positions (tokens,): the index of each token in the corpus."""
        values = torch.cat([self.values, acts.T.to(self.values.dtype)], dim=1)
        where = torch.cat([self.positions, positions.expand(acts.shape[1], -1)], dim=1)
        self.values, index = values.topk(self.values.shape[1], dim=1)
        self.positions = where.gather(1, index)


def class_counts(labels: torch.Tensor, classes: int) -> torch.Tensor:
    """labels (features, N) with a class per top token (-1: none) -> counts (features, classes)."""
    valid = labels >= 0
    one_hot = torch.nn.functional.one_hot(labels.clamp(min=0), classes) * valid.unsqueeze(-1)
    return one_hot.sum(1)


def distinct_docs(docs: torch.Tensor, doc_class: torch.Tensor, classes: int) -> torch.Tensor:
    """docs (features, N): the document of each top token -> distinct documents per class (features, classes)."""
    ordered = docs.sort(dim=1).values
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    labels = torch.where(first & (ordered >= 0), doc_class[ordered.clamp(min=0)], torch.full_like(ordered, -1))
    return class_counts(labels, classes)


def permutation_level(
    docs: torch.Tensor, doc_class: torch.Tensor, classes: int, permutations: int = 200, quantile: float = 0.95,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Per feature, the `quantile` of its largest class share when the documents' classes are shuffled.

    docs (features, N) holds the document of each top token. Shuffling whole documents keeps the tokens of
    one document together, so a feature whose top tokens come from one document gets a level of 1.
    """
    valid = docs >= 0
    total = valid.sum(1).clamp(min=1)
    shares = []
    for _ in range(permutations):
        shuffled = doc_class[torch.randperm(doc_class.numel(), generator=generator, device=doc_class.device)]
        labels = torch.where(valid, shuffled[docs.clamp(min=0)], torch.full_like(docs, -1))
        shares.append(class_counts(labels, classes).max(1).values / total)
    return torch.stack(shares).float().quantile(quantile, dim=0)


def classify(counts: torch.Tensor, level: torch.Tensor, share: float = 0.5) -> torch.Tensor:
    """Class of each feature (features,): the class with at least `share` of the top tokens, if that share is
    also above the shuffled level; NOT_SPECIFIC otherwise."""
    total = counts.sum(1).clamp(min=1)
    best = counts.max(1)
    fraction = best.values / total
    return torch.where((fraction >= share) & (fraction > level), best.indices, torch.full_like(best.indices, NOT_SPECIFIC))
