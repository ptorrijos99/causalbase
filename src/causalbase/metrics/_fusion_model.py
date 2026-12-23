"""The constraint model of the smallest fusion of a set of DAGs, as text for OR-Tools.

There is one Boolean per pair of variables for which goes first, made an order
by the transitivity clauses, and one per pair adjacent in no DAG for whether
the fusion joins it (the fill-in, which is minimised). For each DAG and
variable `y`, Booleans say which nodes are in the ancestral set of `y` and its
predecessors, and which are joined to `y` by a path of the moral graph of that
set whose inner nodes come after `y`. Implications in that one direction
suffice to minimise.

The model has hundreds of thousands of clauses on the larger inputs, so the
clauses are built and written by compiled code and OR-Tools reads the text.
"""

from __future__ import annotations

import numpy as np
from numba import njit

__all__ = ["clauses", "model_text"]

_HEAD = np.frombuffer(b"constraints{bool_or{literals:[", dtype=np.uint8)
_TAIL = np.frombuffer(b"]}}\n", dtype=np.uint8)


@njit(cache=True)
def _add(lits: np.ndarray, n: int, clause: tuple[int, int, int, int]) -> tuple[np.ndarray, int]:
    """Append to `lits` the length of the clause and its literals; zeros are not literals."""
    if n + 5 > lits.shape[0]:
        lits = np.concatenate((lits, np.zeros_like(lits)))
    end = n + 1
    for x in clause:
        if x != 0:
            lits[end] = x
            end += 1
    lits[n] = end - n - 1
    return lits, end


@njit(cache=True)
def _closure(links: np.ndarray, y: int) -> np.ndarray:
    """Return which nodes are `y` or can be reached from it; ``links[v, u]`` leads from v to u."""
    m = links.shape[0]
    seen = np.zeros(m, dtype=np.bool_)
    stack = np.empty(m, dtype=np.int64)
    seen[y] = True
    stack[0] = y
    top = 1
    while top > 0:
        top -= 1
        v = stack[top]
        for u in range(m):
            if links[v, u] and not seen[u]:
                seen[u] = True
                stack[top] = u
                top += 1
    return seen


@njit(cache=True)
def clauses(adjs: np.ndarray, skeleton: np.ndarray) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Return the clauses, how many there are, the number of variables and those of the fill-in.

    Variables count from 1 and a negative literal is a negation. The first
    ones are the order: one per pair ``u < v``, row by row, true when `u` goes
    before `v`. Each clause is its length followed by its literals.
    """
    r, m = adjs.shape[0], adjs.shape[1]
    lits = np.zeros(1 << 12, dtype=np.int64)
    n = 0
    count = 0
    names = 0
    before = np.zeros((m, m), dtype=np.int64)
    for u in range(m):
        for v in range(u + 1, m):
            names += 1
            before[u, v] = names
            before[v, u] = -names
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                a, b, c = before[i, j], before[j, k], before[i, k]
                lits, n = _add(lits, n, (-a, -b, c, 0))
                lits, n = _add(lits, n, (a, b, -c, 0))
                count += 2
    fill = np.zeros((m, m), dtype=np.int64)
    fills = np.zeros(m * m, dtype=np.int64)
    pairs = 0
    for i in range(r):
        adj = adjs[i]
        parents = adj.T != 0
        # The moral graph: each edge holds while its child is in the ancestral set.
        most = 0
        for c in range(m):
            degree = int(np.count_nonzero(parents[c]))
            most += degree * (degree + 1) // 2
        edges = np.zeros((most, 3), dtype=np.int64)
        moral = np.zeros((m, m), dtype=np.bool_)
        e = 0
        for c in range(m):
            for p in range(m):
                if not parents[c, p]:
                    continue
                for q in range(p + 1, m + 1):
                    other = c if q == m else q
                    if q == m or parents[c, q]:
                        edges[e, 0], edges[e, 1], edges[e, 2] = p, other, c
                        moral[p, other] = moral[other, p] = True
                        e += 1
        for y in range(m):
            fixed = _closure(parents, y)
            near = _closure(moral, y)
            inside = np.zeros(m, dtype=np.int64)
            reach = np.zeros(m, dtype=np.int64)
            for v in range(m):
                if near[v] and not fixed[v]:
                    names += 1
                    inside[v] = names
                    lits, n = _add(lits, n, (-before[v, y], inside[v], 0, 0))
                    count += 1
                if near[v] and v != y:
                    names += 1
                    reach[v] = names
            for c in range(m):
                for p in range(m):
                    if inside[c] != 0 and parents[c, p] and inside[p] != 0:
                        lits, n = _add(lits, n, (-inside[c], inside[p], 0, 0))
                        count += 1
            for k in range(most):
                if not near[edges[k, 0]]:
                    continue
                for side in range(2):
                    s, t, c = edges[k, side], edges[k, 1 - side], edges[k, 2]
                    if t == y:
                        continue
                    if s == y:
                        lits, n = _add(lits, n, (-inside[c], reach[t], 0, 0))
                    else:  # the path goes on through s when s comes after y
                        lits, n = _add(lits, n, (-inside[c], -reach[s], before[s, y], reach[t]))
                    count += 1
            for t in range(m):
                if reach[t] != 0 and not skeleton[t, y]:
                    u, v = min(t, y), max(t, y)
                    if fill[u, v] == 0:
                        names += 1
                        fill[u, v] = names
                        fills[pairs] = names
                        pairs += 1
                    lits, n = _add(lits, n, (-reach[t], -before[t, y], fill[u, v], 0))
                    count += 1
    return lits[:n], count, names, fills[:pairs]


@njit(cache=True)
def _written(lits: np.ndarray, count: int, head: np.ndarray, tail: np.ndarray) -> np.ndarray:
    """Return the clauses as text, where variable `v` is ``v - 1`` and its negation ``-v``."""
    out = np.zeros(count * (head.shape[0] + tail.shape[0]) + 12 * lits.shape[0], dtype=np.uint8)
    digits = np.zeros(20, dtype=np.uint8)
    end = 0
    n = 0
    for _ in range(count):
        size = lits[n]
        out[end : end + head.shape[0]] = head
        end += head.shape[0]
        for j in range(n + 1, n + 1 + size):
            if j > n + 1:
                out[end] = 44  # a comma
                end += 1
            x = lits[j]
            if x < 0:
                out[end] = 45  # a minus sign
                end += 1
                x = -x
            else:
                x -= 1
            d = 0
            while d == 0 or x > 0:
                digits[d] = 48 + x % 10
                x //= 10
                d += 1
            while d > 0:
                d -= 1
                out[end] = digits[d]
                end += 1
        out[end : end + tail.shape[0]] = tail
        end += tail.shape[0]
        n += size + 1
    return out[:end]


def model_text(adjs: np.ndarray, skeleton: np.ndarray, most: int, order: np.ndarray) -> str:
    """Return the model whose optimum is the least fill-in, at most `most`, starting from `order`.

    `skeleton` is the union of the skeletons of the DAGs `adjs`.
    """
    lits, count, names, fills = clauses(adjs, skeleton)
    m = adjs.shape[1]
    rank = np.empty(m, dtype=np.int64)
    rank[order] = np.arange(m)
    u, v = np.triu_indices(m, 1)
    hint = (rank[u] < rank[v]).astype(np.int64)

    def joined(values: np.ndarray) -> str:
        return ",".join(map(str, values.tolist()))

    total = f"vars:[{joined(fills - 1)}] coeffs:[{joined(np.ones_like(fills))}]"
    return "".join(
        [
            "variables{domain:[0,1]}\n" * names,
            _written(lits, count, _HEAD, _TAIL).tobytes().decode("ascii"),
            f"constraints{{linear{{{total} domain:[0,{most}]}}}}\n",
            f"objective{{{total}}}\n",
            f"solution_hint{{vars:[{joined(np.arange(hint.shape[0]))}] values:[{joined(hint)}]}}",
        ]
    )
