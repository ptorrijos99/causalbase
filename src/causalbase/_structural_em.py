"""Learning a structure over categories from incomplete data.

The structural EM algorithm (Friedman, 1997) in its stochastic form: fill the
gaps with draws from the network learned last, learn from the filled table, and
start again until the structure stays. The first network is the tree that
explains the pairs of variables best (Chow and Liu, 1968), with its counts from
the rows that have each pair, so that the first draws already follow the
dependences instead of blurring them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numba import njit

from causalbase.data import DiscreteDataset
from causalbase.graph import DAG

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from causalbase.data._incomplete import Incomplete
    from causalbase.search._result import SearchResult

__all__ = ["structural_em"]

MAX_ROUNDS = 20
"""Networks learned at most, after which the last one stays."""

FIRST_SWEEPS, SWEEPS = 20, 5
"""Passes over the gaps, from arbitrary values and from those of the round before."""

_MOST_CELLS = 10**7
"""Largest table of a node given its parents; further parents are left out of the draws."""


def structural_em(
    data: Incomplete, learn: Callable[[DiscreteDataset], SearchResult], seed: int = 0
) -> tuple[SearchResult, DiscreteDataset]:
    """Return what `learn` finds in `data` once its gaps are filled, and the filled data."""
    filled = data.filled
    assert isinstance(filled, DiscreteDataset)
    rng = np.random.default_rng(seed)
    cards = filled.cardinalities.astype(np.int64)
    values = np.ascontiguousarray(filled.values).astype(np.int64)
    gaps = np.ascontiguousarray(data.missing)
    rows = np.flatnonzero(gaps.any(axis=1))
    dag = _tree(values, gaps, cards)
    model = _Model(dag, values, cards, gaps)
    for j in range(len(cards)):
        gap = gaps[:, j]
        values[gap, j] = rng.choice(values[~gap, j], int(gap.sum()))
    model.draw(values, gaps, rows, rng, FIRST_SWEEPS)
    table = DiscreteDataset(values, filled.cardinalities, filled.names, filled.categories)
    result = learn(table)
    for _ in range(MAX_ROUNDS - 1):
        before = result.cpdag
        model = _Model(result.dag, values, cards)
        values = values.copy()
        model.draw(values, gaps, rows, rng, SWEEPS)
        table = DiscreteDataset(values, filled.cardinalities, filled.names, filled.categories)
        result = learn(table)
        if result.cpdag == before:
            break
    return result, table


class _Model:
    """A network with its probabilities, to draw missing values from."""

    def __init__(
        self,
        dag: DAG,
        values: npt.NDArray[np.int64],
        cards: npt.NDArray[np.int64],
        gaps: npt.NDArray[np.bool_] | None = None,
    ) -> None:
        n = dag.num_nodes
        self._cards = cards
        parents: list[list[int]] = []
        tables, sizes = [], [0]
        for v in range(n):
            chosen: list[int] = []
            cells = int(cards[v])
            for u in sorted(dag.parents(v), key=lambda u: int(cards[u])):
                if cells * int(cards[u]) > _MOST_CELLS:
                    break
                chosen.append(u)
                cells *= int(cards[u])
            parents.append(chosen)
            rows = values
            if gaps is not None:
                rows = values[~gaps[:, [v, *chosen]].any(axis=1)]
            code = np.zeros(len(rows), dtype=np.int64)
            for u in [*chosen, v]:
                code = code * cards[u] + rows[:, u]
            counts = np.bincount(code, minlength=cells).reshape(-1, int(cards[v])) + 1 / cards[v]
            tables.append(np.log(counts / counts.sum(axis=1, keepdims=True)).ravel())
            sizes.append(sizes[-1] + cells)
        children: list[list[int]] = [[] for _ in range(n)]
        for v, chosen in enumerate(parents):
            for u in chosen:
                children[u].append(v)
        self._parents, self._children = _ragged(parents), _ragged(children)
        self._offsets = np.array(sizes[:-1], dtype=np.int64)
        self._log_p = np.concatenate(tables)

    def draw(
        self,
        values: npt.NDArray[np.int64],
        gaps: npt.NDArray[np.bool_],
        rows: npt.NDArray[np.int64],
        rng: np.random.Generator,
        sweeps: int,
    ) -> None:
        """Replace the missing `values` by Gibbs sampling, `sweeps` times over."""
        n_gaps = int(gaps.sum())
        for _ in range(sweeps):
            _sweep(
                values,
                gaps,
                rows,
                self._cards,
                *self._parents,
                *self._children,
                self._offsets,
                self._log_p,
                rng.random(n_gaps),
            )


def _ragged(lists: list[list[int]]) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Return where each list starts, and the lists one after another."""
    start = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(np.int64)
    return start, np.array([v for x in lists for v in x], dtype=np.int64)


@njit(cache=True, nogil=True)
def _sweep(
    values: np.ndarray,
    gaps: np.ndarray,
    rows: np.ndarray,
    cards: np.ndarray,
    pa_start: np.ndarray,
    pa: np.ndarray,
    ch_start: np.ndarray,
    ch: np.ndarray,
    offsets: np.ndarray,
    log_p: np.ndarray,
    uniform: np.ndarray,
) -> None:
    """Draw every missing value once, given the others of its row."""
    p = cards.shape[0]
    weight = np.empty(cards.max())
    drawn = 0
    for r in rows:
        for v in range(p):
            if not gaps[r, v]:
                continue
            k = cards[v]
            top = -np.inf
            for x in range(k):
                values[r, v] = x
                total = 0.0
                for e in range(ch_start[v] - 1, ch_start[v + 1]):
                    node = v if e < ch_start[v] else ch[e]
                    code = 0
                    for a in range(pa_start[node], pa_start[node + 1]):
                        code = code * cards[pa[a]] + values[r, pa[a]]
                    total += log_p[offsets[node] + code * cards[node] + values[r, node]]
                weight[x] = total
                top = max(top, total)
            mass = 0.0
            for x in range(k):
                weight[x] = np.exp(weight[x] - top)
                mass += weight[x]
            left = uniform[drawn] * mass
            drawn += 1
            x = 0
            while x < k - 1 and left > weight[x]:
                left -= weight[x]
                x += 1
            values[r, v] = x


@njit(cache=True, nogil=True)
def _pair_gains(values: np.ndarray, gaps: np.ndarray, cards: np.ndarray) -> np.ndarray:
    """Return what an edge between each two variables adds to the BIC of the complete pairs."""
    n, p = values.shape
    gains = np.zeros((p, p))
    top = cards.max()
    table = np.zeros((top, top))
    for i in range(p):
        for j in range(i):
            table[:] = 0.0
            seen = 0
            for r in range(n):
                if not (gaps[r, i] or gaps[r, j]):
                    table[values[r, i], values[r, j]] += 1.0
                    seen += 1
            if seen == 0:
                continue
            gain = 0.0
            for a in range(cards[i]):
                for b in range(cards[j]):
                    if table[a, b] > 0.0:
                        rows, cols = table[a].sum(), table[:, b].sum()
                        gain += table[a, b] * np.log(table[a, b] * seen / (rows * cols))
            gain -= 0.5 * np.log(seen) * (cards[i] - 1) * (cards[j] - 1)
            gains[i, j] = gain
            gains[j, i] = gain
    return gains


def _tree(
    values: npt.NDArray[np.int64], gaps: npt.NDArray[np.bool_], cards: npt.NDArray[np.int64]
) -> DAG:
    """Return the forest whose edges gain the most, by Prim's algorithm."""
    n = len(cards)
    gains = _pair_gains(np.asfortranarray(values), np.asfortranarray(gaps), cards)
    out = np.ones(n, dtype=bool)
    best, source = np.zeros(n), np.full(n, -1)
    edges = []
    for _ in range(n):
        v = int(np.argmax(np.where(out, best, -1.0)))
        out[v] = False
        if source[v] >= 0:
            edges.append((int(source[v]), v))
        better = out & (gains[v] > best)
        best[better], source[better] = gains[v][better], v
    return DAG.from_edges(n, edges)
