"""The PC algorithm and CD-NOD, its extension to data whose mechanisms change.

Both run the same three steps on a :class:`~causalbase.constraint.CITest`:

1. The skeleton, by levels of conditioning-set size (PC-stable; Colombo and
   Maathuis, 2014). At level ``d`` each ordered pair ``(x, y)`` of adjacent
   variables is tested given every ``d``-subset of the other neighbours of
   ``x``, the neighbours being those at the start of the level, and the edges
   found independent are removed together at its end, so the result does not
   depend on the order of the variables. Every subset of the level is tested,
   from both ends of the edge, and the nodes of the subsets that separated the
   pair are kept. The built-in tests run a level in compiled code, the pairs
   spread over threads, each into its own slot, so the result does not depend
   on the threads either.
2. Unshielded colliders: ``x - y - z`` with ``x`` and ``z`` apart becomes
   ``x -> y <- z`` when ``y`` is in none of the sets that separated them.
   When two colliders disagree on an edge, the first one oriented is kept.
3. Meek's rules, to a fixpoint.

Tests that contradict each other can make steps 2 and 3 close a directed
cycle; an orientation that would is not made, so the result never has one.
Otherwise the steps follow causal-learn's ``pc`` with its defaults
(``stable=True``, ``uc_rule=0``, ``uc_priority=2``), and the triples are
visited in the same order, so that the two agree on the same tests except
where causal-learn's result has a directed cycle: it does not check colliders
for cycles, and its check in Meek's rules can miss one.

References
----------
Spirtes, P., Glymour, C., and Scheines, R. (2000). *Causation, Prediction, and
Search*, 2nd ed. MIT Press.

Colombo, D., and Maathuis, M. H. (2014). Order-independent constraint-based
causal structure learning. *JMLR*, 15, 3741-3782.

Huang, B., Zhang, K., Zhang, J., Ramsey, J., Sanchez-Romero, R., Glymour, C.,
and Schölkopf, B. (2020). Causal discovery from heterogeneous/nonstationary
data. *JMLR*, 21(89), 1-53.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np

from causalbase.graph.pdag import PDAG
from causalbase.knowledge import check_knowledge, constraints_on

if TYPE_CHECKING:
    import numpy.typing as npt

    from causalbase.constraint.citest import CITest
    from causalbase.graph.dag import DAG
    from causalbase.knowledge import Constraints, Knowledge

__all__ = ["CDNODResult", "PCResult", "cdnod", "pc"]

# Edge marks in the orientation steps: G[i, j] = G[j, i] = TAIL is i - j, and
# G[i, j] = TAIL with G[j, i] = ARROW is i -> j (causal-learn's encoding).
TAIL = -1
ARROW = 1

Pair = tuple[int, int]
Triple = tuple[int, int, int]
Skeleton = tuple[
    "npt.NDArray[np.bool_]", dict[Pair, tuple[int, ...]], dict[Pair, frozenset[int]], int, int
]


@dataclass
class PCResult:
    """What :func:`pc` learned.

    Attributes
    ----------
    cpdag : PDAG
        The learned graph. Under faithfulness and with correct tests it is the
        CPDAG of the true DAG; on a sample, conflicting tests can leave a graph
        that no DAG extends, though never one with a directed cycle.
    sepsets : dict of (int, int) to tuple of int
        For each pair ``(i, j)``, ``i < j``, whose edge was removed, the first
        set that separated them.
    separating_nodes : dict of (int, int) to frozenset of int
        For the same pairs, every node of some set that separated them at the
        level where the edge was removed, from either end. ``i - k - j`` is
        oriented as a collider exactly when ``k`` is not among them.
    n_tests : int
        Conditional independence tests run.
    max_level : int
        The largest conditioning-set size tested; -1 if none was.
    """

    cpdag: PDAG
    sepsets: dict[Pair, tuple[int, ...]] = field(default_factory=dict)
    separating_nodes: dict[Pair, frozenset[int]] = field(default_factory=dict)
    n_tests: int = 0
    max_level: int = -1

    @property
    def dag(self) -> DAG | None:
        """DAG or None: A DAG that `cpdag` extends to, or None if there is none."""
        try:
            return self.cpdag.to_dag()
        except ValueError:
            return None


@dataclass
class CDNODResult(PCResult):
    """What :func:`cdnod` learned, over the variables and the context together.

    Attributes
    ----------
    context : int
        Index of the context variable C in `cpdag`.
    changing : tuple of int
        The variables adjacent to C, whose causal mechanisms change with it,
        in increasing order.
    """

    context: int = -1
    changing: tuple[int, ...] = ()


def _check_args(alpha: object, max_cond_size: object) -> None:
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be a number in (0, 1), got {alpha!r}")
    if max_cond_size is not None and (
        isinstance(max_cond_size, bool)
        or not isinstance(max_cond_size, Integral)
        or max_cond_size < 0
    ):
        raise ValueError(
            f"max_cond_size must be a non-negative integer or None, got {max_cond_size!r}"
        )


def _test_level(
    test: CITest,
    near: npt.NDArray[np.bool_],
    pairs: npt.NDArray[np.bool_],
    level: int,
    alpha: float,
    sepsets: dict[Pair, tuple[int, ...]],
    separating: dict[Pair, frozenset[int]],
    removed: npt.NDArray[np.bool_],
) -> int:
    """Test each ``(x, y)`` of `pairs` given the sets of `level` nodes of ``near[x]`` but `y`.

    Those found independent are marked in `removed`, both ways, with their first
    set and the nodes of all of them. Return the tests run.
    """
    deg = near.sum(axis=1).astype(np.int64)
    # The candidates of each variable, in increasing order.
    nbr = np.argsort(~near, axis=1, kind="stable")[:, : int(deg.max())].astype(np.int64)
    xs, ys = np.nonzero(pairs)
    xs, ys = xs.astype(np.int64), ys.astype(np.int64)
    found, first, used, tests = test._separate_level(near, nbr, deg, xs, ys, level, alpha)
    hit = np.flatnonzero(found)
    lo = np.minimum(xs[hit], ys[hit]).tolist()
    hi = np.maximum(xs[hit], ys[hit]).tolist()
    if level == 0:
        same = list(zip(lo, hi, strict=True))
        sepsets.update(dict.fromkeys(same, ()))
        separating.update(dict.fromkeys(same, frozenset()))
    else:
        nodes: dict[Pair, set[int]] = {}
        # Pairs in order of their first variable, so the first set found is
        # the one from the lower end.
        for t, pair in zip(hit.tolist(), zip(lo, hi, strict=True), strict=True):
            x, y = int(xs[t]), int(ys[t])
            cand = nbr[x, : deg[x]]
            cand = cand[cand != y]
            sepsets.setdefault(pair, tuple(first[t].tolist()))
            nodes.setdefault(pair, set()).update(cand[used[t, : len(cand)]].tolist())
        separating.update((pair, frozenset(v)) for pair, v in nodes.items())
    removed[xs[hit], ys[hit]] = True
    removed[ys[hit], xs[hit]] = True
    return int(tests.sum())


def _skeleton(
    test: CITest,
    alpha: float,
    max_cond_size: int | None,
    knowledge: Constraints | None,
    within: npt.NDArray[np.bool_] | None = None,
) -> Skeleton:
    """Return the adjacency, first separating sets, separating nodes, tests run and last level.

    A pair apart is separated by the parents of one of the two, so with
    `knowledge` a set only takes neighbours that may be parents of the variable
    whose they are. `within` gives them instead, at ``[x, v]``, and removes no pair.
    """
    n = test.n_vars
    adj = ~np.eye(n, dtype=bool)
    may = adj if knowledge is None else knowledge.may
    if within is None:
        within = may.T
    kept = np.zeros((n, n), dtype=bool)
    if knowledge is not None:
        kept = knowledge.must | knowledge.must.T
    sepsets: dict[Pair, tuple[int, ...]] = {}
    separating: dict[Pair, frozenset[int]] = {}
    n_tests = 0
    level = -1
    while max_cond_size is None or level < max_cond_size:
        near = adj & within  # near[x, v]: v is a neighbour of x that may be its parent
        pairs = adj & ~kept & (near.sum(axis=1)[:, None] - near > level)
        if not pairs.any():
            break
        level += 1
        removed = np.zeros((n, n), dtype=bool)
        n_tests += _test_level(test, near, pairs, level, alpha, sepsets, separating, removed)
        adj = adj & ~removed
    if knowledge is not None:
        adj &= may | may.T
    return adj, sepsets, separating, n_tests, level


class _Marks:
    """The edge marks of the orientation steps, with each node's children kept for path checks.

    ``G[i, j] = G[j, i] = TAIL`` is ``i - j``, and ``G[i, j] = TAIL`` with
    ``G[j, i] = ARROW`` is ``i -> j``, causal-learn's encoding. Edges are only
    ever oriented, never reversed, so the children only grow.
    """

    def __init__(self, adj: npt.NDArray[np.bool_]) -> None:
        self.G = np.where(adj, TAIL, 0).astype(np.int8)
        self.children: list[set[int]] = [set() for _ in range(adj.shape[0])]

    def directed(self, i: int, j: int) -> bool:
        return bool(self.G[i, j] == TAIL and self.G[j, i] == ARROW)

    def undirected(self, i: int, j: int) -> bool:
        return bool(self.G[i, j] == TAIL and self.G[j, i] == TAIL)

    def orient(self, i: int, j: int) -> None:
        self.G[i, j] = TAIL
        self.G[j, i] = ARROW
        self.children[i].add(j)

    def reaches(self, source: int, target: int) -> bool:
        """Return whether a directed path leads from `source` to `target`."""
        seen = {source}
        stack = [source]
        while stack:
            for nxt in self.children[stack.pop()]:
                if nxt == target:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    def adjacencies(self) -> list[Pair]:
        """Every ordered adjacent pair, in the order of causal-learn's ``find_adj``."""
        rows, cols = np.nonzero(self.G == TAIL)
        tails = list(zip(cols.tolist(), rows.tolist(), strict=True))
        rows, cols = np.nonzero(self.G == ARROW)
        return tails + list(zip(cols.tolist(), rows.tolist(), strict=True))

    def triples(self, pairs: list[Pair], shielded: bool) -> list[Triple]:
        """Return the paths ``a - b - c``, ends adjacent if `shielded`, in `pairs`' order."""
        after: dict[int, list[int]] = {}
        for a, b in pairs:
            after.setdefault(a, []).append(b)
        G = self.G
        return [
            (a, b, c)
            for a, b in pairs
            for c in after.get(b, ())
            if c != a and (G[a, c] != 0) == shielded
        ]

    def kites(self, triangles: list[Triple]) -> list[tuple[int, int, int, int]]:
        """Return ``(i, j, k, w)`` for triangles ``i j w`` and ``i k w`` with ``j < k`` apart."""
        by_ends: dict[Pair, list[int]] = {}
        for i, j, w in triangles:
            by_ends.setdefault((i, w), []).append(j)
        G = self.G
        return [
            (i, j, k, w) for i, j, w in triangles for k in by_ends[(i, w)] if j < k and G[j, k] == 0
        ]


def _orient(
    adj: npt.NDArray[np.bool_],
    separating_nodes: dict[Pair, frozenset[int]],
    context: int | None = None,
    knowledge: Constraints | None = None,
) -> PDAG:
    """Orient the skeleton `adj`: what is known, the context, colliders, then Meek's rules.

    A pair that only the knowledge sets apart has no separating set, and no rule
    reads anything from it.
    """
    marks = _Marks(adj)
    if knowledge is not None:
        only = adj & knowledge.may & ~knowledge.may.T
        arcs = [*np.argwhere(only & knowledge.must), *np.argwhere(only & ~knowledge.must)]
        for u, v in ((int(u), int(v)) for u, v in arcs):
            if marks.reaches(v, u):  # no graph with these edges agrees: one has to go
                marks.G[u, v] = marks.G[v, u] = 0
            else:
                marks.orient(u, v)
        adj = marks.G != 0

    def separated(x: int, z: int) -> bool:
        return (min(x, z), max(x, z)) in separating_nodes

    if context is not None:
        for v in np.flatnonzero(adj[context]).tolist():
            marks.orient(context, v)

    for x, y, z in marks.triples(marks.adjacencies(), shielded=False):
        # The first collider oriented wins an edge that two disagree on, and
        # none may close a directed cycle through y.
        if (
            x < z
            and separated(x, z)
            and y not in separating_nodes[(x, z)]
            and not marks.directed(y, x)
            and not marks.directed(y, z)
            and not marks.reaches(y, x)
            and not marks.reaches(y, z)
        ):
            marks.orient(x, y)
            marks.orient(z, y)

    pairs = marks.adjacencies()
    unshielded = [t for t in marks.triples(pairs, shielded=False) if separated(t[0], t[2])]
    triangles = marks.triples(pairs, shielded=True)
    kites = [kite for kite in marks.kites(triangles) if separated(kite[1], kite[2])]
    changed = True
    while changed:
        changed = False
        # R1: i -> j - k, i and k apart, gives j -> k.
        for i, j, k in unshielded:
            if marks.directed(i, j) and marks.undirected(j, k) and not marks.reaches(k, j):
                marks.orient(j, k)
                changed = True
        # R2: i -> j -> k and i - k gives i -> k.
        for i, j, k in triangles:
            if (
                marks.directed(i, j)
                and marks.directed(j, k)
                and marks.undirected(i, k)
                and not marks.reaches(k, i)
            ):
                marks.orient(i, k)
                changed = True
        # R3: i - j -> w, i - k -> w, i - w, j and k apart, gives i -> w.
        for i, j, k, w in kites:
            if (
                marks.undirected(i, j)
                and marks.undirected(i, k)
                and marks.directed(j, w)
                and marks.directed(k, w)
                and marks.undirected(i, w)
                and not marks.reaches(w, i)
            ):
                marks.orient(i, w)
                changed = True
        if knowledge is None:
            continue
        # R4: i - j -> w -> k and i - k, j and k apart, i and w adjacent, gives i -> k. Only
        # the directions of the knowledge can bring it about.
        for i, a, b, w in kites:
            for j, k in ((a, b), (b, a)):
                if (
                    marks.undirected(i, j)
                    and marks.directed(j, w)
                    and marks.directed(w, k)
                    and marks.undirected(i, k)
                    and not marks.reaches(k, i)
                ):
                    marks.orient(i, k)
                    changed = True

    G = marks.G
    directed = (G == TAIL) & (G.T == ARROW)
    return PDAG.from_adjacency(directed | (adj & ~directed.T))


def pc(
    test: CITest,
    alpha: float = 0.05,
    max_cond_size: int | None = None,
    knowledge: Knowledge | Constraints | None = None,
) -> PCResult:
    """Learn a CPDAG with the PC algorithm (PC-stable).

    Parameters
    ----------
    test : CITest
        The conditional independence test, which fixes the variables.
    alpha : float, default=0.05
        Significance level: a pair is independent when the p-value exceeds it.
        Smaller values remove fewer edges.
    max_cond_size : int or None, default=None
        Largest conditioning set tried. ``None`` goes on while some variable
        has enough neighbours.
    knowledge : Knowledge, optional
        What is known of the graph. A pair is then only tested given variables
        that may be parents of one of the two, required edges are not tested, and
        the edges take the directions known before any other.

    Returns
    -------
    PCResult

    Raises
    ------
    ValueError
        If `alpha` is not in (0, 1), `max_cond_size` is negative, or no graph
        agrees with `knowledge`.

    Examples
    --------
    >>> from causalbase.constraint import DSeparation, pc
    >>> from causalbase.graph import DAG
    >>> truth = DAG.from_edges(4, [(0, 2), (1, 2), (2, 3)])
    >>> pc(DSeparation(truth)).cpdag.directed_edges()
    [(0, 2), (1, 2), (2, 3)]
    """
    _check_args(alpha, max_cond_size)
    known = constraints_on(knowledge, test)
    adj, sepsets, nodes, n_tests, level = _skeleton(test, float(alpha), max_cond_size, known)
    return PCResult(_orient(adj, nodes, knowledge=known), sepsets, nodes, n_tests, level)


def cdnod(
    test: CITest,
    context: int = -1,
    alpha: float = 0.05,
    max_cond_size: int | None = None,
    knowledge: Knowledge | None = None,
) -> CDNODResult:
    """Learn a causal graph from nonstationary or heterogeneous data with CD-NOD.

    CD-NOD (Huang et al., 2020) runs PC over the variables and a context
    variable C (the domain, site or time index), which stands for the
    unobserved factors that change between contexts. A variable that stays
    dependent on C given every subset of the others has a causal mechanism
    that changes with C, and keeps an edge from it. Since nothing causes the
    context, every edge at C is oriented out of it, and two rules follow from
    the changes: for ``C - x - y`` with C and y apart, ``x`` outside the sets
    that separate C from y means ``C -> x <- y``, and inside them ``x -> y``.
    These are the collider rule and Meek's first rule of :func:`pc` with C as
    one end. Colliders and Meek's rules then orient the rest. The test runs
    on C as on any other variable, so C must be a column of the test's data.

    Parameters
    ----------
    test : CITest
        The conditional independence test over the variables and C.
    context : int, default=-1
        Index of C among the test's variables; the last one by default.
    alpha : float, default=0.05
        Significance level of the tests.
    max_cond_size : int or None, default=None
        Largest conditioning set tried; ``None`` for no limit.
    knowledge : Knowledge, optional
        What is known of the graph, as in :func:`pc`. That C has no causes is
        added to it.

    Returns
    -------
    CDNODResult
        Over every variable of the test, C included. C is never a child.

    Raises
    ------
    ValueError
        If `alpha` is not in (0, 1), `max_cond_size` is negative, `context` is
        not a variable of the test, or no graph agrees with `knowledge`.

    Notes
    -----
    The third step of CD-NOD, which orients edges between two changing
    variables by the independence of their changes, needs kernel embeddings of
    the changing mechanisms and is not implemented; causal-learn does not
    implement it either. Those edges are oriented by the rules above only.

    Examples
    --------
    >>> import numpy as np
    >>> from causalbase.constraint import FisherZ, cdnod
    >>> rng = np.random.default_rng(0)
    >>> c = np.repeat([0.0, 1.0], 1000)
    >>> x0 = rng.normal(size=2000) + 2.0 * c  # its mechanism changes with c
    >>> x1 = 0.8 * x0 + rng.normal(size=2000)
    >>> result = cdnod(FisherZ(np.column_stack([x0, x1, c])))
    >>> result.changing, result.cpdag.directed_edges()
    ((0,), [(0, 1), (2, 0)])
    """
    _check_args(alpha, max_cond_size)
    n = test.n_vars
    if isinstance(context, bool) or not isinstance(context, Integral) or not -n <= context < n:
        raise ValueError(f"context must be a variable index in [{-n}, {n}), got {context!r}")
    c = int(context) % n
    check_knowledge(knowledge)
    known = None
    if knowledge:
        known = constraints_on(replace(knowledge, roots=[*knowledge.roots, c]), test)
    adj, sepsets, nodes, n_tests, level = _skeleton(test, float(alpha), max_cond_size, known)
    changing = tuple(int(v) for v in np.flatnonzero(adj[c]))
    return CDNODResult(_orient(adj, nodes, c, known), sepsets, nodes, n_tests, level, c, changing)
