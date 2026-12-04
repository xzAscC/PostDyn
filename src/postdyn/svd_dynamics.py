"""How the singular components of a model's weights change from checkpoint to checkpoint.

A matrix W that writes into the residual stream is W = U diag(s) V^T. Component i is s_i u_i v_i^T: column v_i
of V is its read direction, column u_i of U its write direction. Between two checkpoints a < b we measure
  update_shares     how the squared change per weight divides over groups of weights (a layer's attention, MLP)
  subspace_overlap  ||U_k(a)^T U_k(b)||_F^2 / k for the top-k write directions; blind to a reorder inside
  match_components  each top component of b is kept, reordered, entered, mixed or new relative to a
The top k components are a tenth of the rank (top_count).

A matrix is given by its factors: (W,) for a dense matrix, (A, B) for a product A @ B of thin factors, such as
the OV matrix W_O^(p) W_V^(p) of attention head p (rank: the head size). The difference of two products is again
a product (difference), so its SVD never needs the dense d x d matrix.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment

TOP_FRAC = 0.1
TAUS = (0.3, 0.5, 0.7)
CLASSES = ("kept", "reordered", "entered", "mixed", "new")
GRAM_FROM = 1500      # dense matrices with a smaller side above this are decomposed through the Gram matrix
Factors = tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class Svd:
    """U (m, r), singular values s (r,) from large to small, V (n, r); the matrix is U diag(s) V^T."""

    u: torch.Tensor
    s: torch.Tensor
    v: torch.Tensor


def top_count(rank: int, frac: float = TOP_FRAC) -> int:
    """How many components count as the top ones: a tenth of the rank, at least one."""
    return max(1, round(frac * rank))


def rank_of(factors: Factors) -> int:
    """The largest rank the matrix of these factors can have."""
    return min(factors[0].shape) if len(factors) == 1 else factors[0].shape[1]


def svd_product(a: torch.Tensor, b: torch.Tensor) -> Svd:
    """SVD of a @ b for thin a (m, r) and b (r, n), through the QR factors: only an r x r SVD is needed."""
    qa, ra = torch.linalg.qr(a, mode="reduced")
    qb, rb = torch.linalg.qr(b.T, mode="reduced")
    u, s, vh = torch.linalg.svd(ra @ rb.T)
    return Svd(qa @ u, s, qb @ vh.T)


def svd_gram(w: torch.Tensor) -> Svd:
    """SVD of a dense matrix from the eigenvectors of its smaller Gram matrix, computed in float64.

    For W (m, n) with m <= n: W W^T = U diag(s^2) U^T and V = W^T U diag(1/s). The time of a direct SVD grows
    with the cube of m; this one stays at seconds for m = 4096. Squaring loses the directions whose singular
    value is below 1e-6 of the largest: their s is given as 0 and their column of V (of U for m > n) as zeros.
    """
    tall = w.shape[0] > w.shape[1]
    small = w.double().T if tall else w.double()
    values, vectors = torch.linalg.eigh(small @ small.T)
    values, vectors = values.flip(0).clamp(min=0), vectors.flip(1)      # eigh sorts from small to large
    s = values.sqrt()
    found = s > 1e-6 * s[0]
    s = torch.where(found, s, torch.zeros_like(s))
    other = (small.T @ vectors) / torch.where(found, s, torch.ones_like(s)) * found
    u, v = (other, vectors) if tall else (vectors, other)
    return Svd(u.to(w.dtype), s.to(w.dtype), v.to(w.dtype))


def decompose(factors: Factors, gram_from: int = GRAM_FROM) -> Svd:
    """SVD of a dense matrix (W,) or of a product (A, B). A dense matrix whose smaller side is longer than
    `gram_from` goes through its Gram matrix (svd_gram)."""
    if len(factors) == 2:
        return svd_product(*factors)
    if min(factors[0].shape) > gram_from:
        return svd_gram(factors[0])
    # on a GPU the QR-based driver is about three times as fast as the default Jacobi one at 768 x 3072
    u, s, vh = torch.linalg.svd(factors[0], full_matrices=False, driver="gesvd" if factors[0].is_cuda else None)
    return Svd(u, s, vh.T)


def difference(cur: Factors, base: Factors) -> Factors:
    """Factors of cur - base: A_c B_c - A_b B_b = [A_c, -A_b] @ [B_c; B_b] for products."""
    if len(cur) == 1:
        return (cur[0] - base[0],)
    return (torch.cat([cur[0], -base[0]], dim=1), torch.cat([cur[1], base[1]], dim=0))


def subspace_overlap(ua: torch.Tensor, ub: torch.Tensor) -> float:
    """Share of the span of ua (m, k) that lies in the span of ub (m, k): 1 the same subspace, 0 orthogonal."""
    return float((ua.T @ ub).square().sum() / ua.shape[1])


def update_shares(
    prev: Mapping[str, torch.Tensor], cur: Mapping[str, torch.Tensor], groups: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, float]]:
    """q: mean squared change per weight of each group between two checkpoints; share: q over the sum of q."""
    q: dict[str, float] = {}
    for group, names in groups.items():
        changed = sum(float((cur[name] - prev[name]).square().sum()) for name in names)
        q[group] = changed / sum(cur[name].numel() for name in names)
    total = sum(q.values())
    return {"q": q, "share": {group: value / total if total else 0.0 for group, value in q.items()}}


def match_components(a: Svd, b: Svd, k: int, tau: float = 0.5, inside: float = 0.5) -> dict[str, Any]:
    """Class of each of the top k components of b, relative to the components of an earlier checkpoint a.

    Component i of a and j of b are the same feature when c_ij = (u_i . u'_j)(v_i . v'_j) > tau: the inner
    product of the two rank-1 matrices, which the signs of the vectors do not change. Since sum_i |c_ij| <= 1,
    a threshold of at least one half leaves at most one partner; below that, the one-to-one assignment with
    the largest total similarity decides. A matched component is kept (same rank), reordered (other rank
    within the top k) or entered (partner below the top k). An unmatched one is mixed when at least `inside`
    of it lies in the top-k block of a, p_j = ||U_k^T u'_j||^2 ||V_k^T v'_j||^2, and new otherwise.
    `flip` marks a matched component whose u and v both point against its partner's (an SVD fixes them only up
    to a common sign), so that the positive side of one is the negative side of the other.
    """
    k = min(k, b.s.numel())
    top_a = min(k, a.s.numel())
    write = a.u.T @ b.u[:, :k]
    c = write * (a.v.T @ b.v[:, :k])
    p = (a.u[:, :top_a].T @ b.u[:, :k]).square().sum(0) * (a.v[:, :top_a].T @ b.v[:, :k]).square().sum(0)
    weights = torch.where(c > tau, c, torch.zeros_like(c)).T.cpu().numpy()
    partner = [-1] * k
    for j, i in zip(*linear_sum_assignment(weights, maximize=True)):
        if weights[j, i] > 0:
            partner[j] = int(i)
    best = c.max(dim=0).values
    similarity = [float(c[partner[j], j]) if partner[j] >= 0 else float(best[j]) for j in range(k)]
    classes: list[str] = []
    for j in range(k):
        if partner[j] < 0:
            classes.append("mixed" if float(p[j]) >= inside else "new")
        elif partner[j] >= k:
            classes.append("entered")
        else:
            classes.append("kept" if partner[j] == j else "reordered")
    # an SVD is free to flip u and v together: flip says whether the partner's vectors point the other way
    flip = [partner[j] >= 0 and float(write[partner[j], j]) < 0 for j in range(k)]
    return {"counts": {name: classes.count(name) for name in CLASSES}, "class": classes, "partner": partner,
            "similarity": similarity, "inside": [float(x) for x in p], "flip": flip}


# GPT-NeoX (Pythia): query_key_value maps the residual to [q, k, v] of head 0, then of head 1, ...; the head
# outputs are concatenated in the same order before attention.dense, the output matrix W_O.
_NEOX = "gpt_neox.layers.{layer}."


def value_rows(head: int, size: int) -> slice:
    """Rows of query_key_value.weight that make the value vector of one head (size: the head size)."""
    start = head * 3 * size + 2 * size
    return slice(start, start + size)


def head_columns(head: int, size: int) -> slice:
    """Columns of attention.dense.weight that read the output of one head."""
    return slice(head * size, (head + 1) * size)


def neox_groups(layers: int) -> dict[str, list[str]]:
    """The projection matrices of each layer's attention and MLP, for update_shares."""
    groups: dict[str, list[str]] = {}
    for layer in range(layers):
        prefix = _NEOX.format(layer=layer)
        groups[f"L{layer}.attn"] = [prefix + "attention.query_key_value.weight", prefix + "attention.dense.weight"]
        groups[f"L{layer}.mlp"] = [prefix + "mlp.dense_h_to_4h.weight", prefix + "mlp.dense_4h_to_h.weight"]
    return groups


def neox_matrices(state: Mapping[str, torch.Tensor], layers: int, heads: int) -> dict[str, Factors]:
    """Per layer the MLP's W_down (L3.down) and W_up (L3.up), and each head's OV factors (L3.H5.ov)."""
    parts: dict[str, Factors] = {}
    for layer in range(layers):
        prefix = _NEOX.format(layer=layer)
        parts[f"L{layer}.down"] = (state[prefix + "mlp.dense_4h_to_h.weight"],)
        parts[f"L{layer}.up"] = (state[prefix + "mlp.dense_h_to_4h.weight"],)
        qkv, dense = state[prefix + "attention.query_key_value.weight"], state[prefix + "attention.dense.weight"]
        size = dense.shape[1] // heads
        for head in range(heads):
            parts[f"L{layer}.H{head}.ov"] = (dense[:, head_columns(head, size)], qkv[value_rows(head, size)])
    return parts


# Llama-style models (OLMo): v_proj writes the value vectors of head 0, then of head 1, ...; o_proj reads the head
# outputs in the same order.
_LLAMA = "model.layers.{layer}."


def llama_names(layers: int) -> list[str]:
    """The tensors that llama_matrices reads."""
    return [_LLAMA.format(layer=layer) + part + ".weight"
            for layer in range(layers) for part in ("mlp.down_proj", "self_attn.o_proj", "self_attn.v_proj")]


def llama_matrices(state: Mapping[str, torch.Tensor], layers: int, heads: int) -> dict[str, Factors]:
    """Per layer the MLP's W_down (L3.down) and each head's OV factors (L3.H5.ov): the two kinds of matrices
    that write into the residual stream. The MLP's input matrices (up_proj, gate_proj) are left out."""
    parts: dict[str, Factors] = {}
    for layer in range(layers):
        prefix = _LLAMA.format(layer=layer)
        parts[f"L{layer}.down"] = (state[prefix + "mlp.down_proj.weight"],)
        w_o, w_v = state[prefix + "self_attn.o_proj.weight"], state[prefix + "self_attn.v_proj.weight"]
        size = w_o.shape[1] // heads
        group = heads // (w_v.shape[0] // size)      # query heads per value head: 1 without GQA (OLMo 3 32B: 5)
        for head in range(heads):
            parts[f"L{layer}.H{head}.ov"] = (w_o[:, head_columns(head, size)], w_v[head_columns(head // group, size)])
    return parts


_PROJECTION = re.compile(r"layers\.(\d+)\.(self_attn|attention|mlp)\.[^.]+\.weight")


def projection_groups(shapes: Mapping[str, Sequence[int]]) -> dict[str, list[str]]:
    """The 2-D weight matrices of each layer's attention and MLP, from tensor names and shapes (GPT-NeoX and
    Llama-style layouts): L3.attn -> [...], L3.mlp -> [...]. Norm weights and biases are left out."""
    groups: dict[str, list[str]] = {}
    for name in sorted(shapes):
        match = _PROJECTION.search(name)
        if match and len(shapes[name]) == 2:
            part = "mlp" if match.group(2) == "mlp" else "attn"
            groups.setdefault(f"L{int(match.group(1))}.{part}", []).append(name)
    return dict(sorted(groups.items(), key=lambda item: (int(item[0][1:].split(".")[0]), item[0])))
