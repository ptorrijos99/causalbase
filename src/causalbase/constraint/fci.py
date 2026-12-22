"""The FCI algorithm, for data in which some variables may be latent.

A latent variable that causes two of the observed ones makes them dependent
whatever is held fixed, and PC, which takes every common cause to be in the
data, then draws arcs that are not there. FCI (Spirtes, Meek and Richardson,
1995; Zhang, 2008) assumes no such thing and learns a
:class:`~causalbase.graph.PAG`, in which each end of an edge says what the
data tell of it. Its steps are:

1. The skeleton and the colliders of :func:`~causalbase.constraint.pc`.
2. More separations. With latent variables the set that separates two variables
   need not be among their neighbours, but it is in the Possible-D-SEP set of
   one of them. The pairs still adjacent are tested given the subsets of those
   sets, by levels as in PC-stable, all sets being those of the graph of step
   1, so that the result does not depend on the order of the variables. Of a
   Possible-D-SEP set only the nodes on some path between the two are used
   (Colombo et al., 2012), and pairs whose set has nothing beyond the
   neighbours of step 1 are left alone.
3. The colliders again, on the graph that is left, and the rules of Zhang
   (2008), which find every mark that the independences settle.

References
----------
Spirtes, P., Meek, C., and Richardson, T. (1995). Causal inference in the
presence of latent variables and selection bias. *UAI 1995*, 499-506.

Zhang, J. (2008). On the completeness of orientation rules for causal discovery
in the presence of latent confounders and selection bias. *Artificial
Intelligence*, 172(16-17), 1873-1896.

Colombo, D., Maathuis, M. H., Kalisch, M., and Richardson, T. S. (2012).
Learning high-dimensional directed acyclic graphs with latent and selection
variables. *Annals of Statistics*, 40(1), 294-321.

Andrews, B., Spirtes, P., and Cooper, G. F. (2020). On the completeness of
causal discovery in the presence of latent confounding with tiered background
knowledge. *AISTATS 2020*, 4002-4011.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from causalbase.constraint.pc import Pair, _check_args, _check_size, _skeleton, _test_level
from causalbase.graph import _pag_kernels as kernels
from causalbase.graph._pag_kernels import ARROW, CIRCLE
from causalbase.graph.pag import PAG
from causalbase.knowledge import Constraints, Knowledge, check_knowledge

if TYPE_CHECKING:
    import numpy.typing as npt

    from causalbase.constraint.citest import CITest

__all__ = ["FCIResult", "fci"]


@dataclass
class FCIResult:
    """What :func:`fci` learned.

    Attributes
    ----------
    pag : PAG
        The learned graph. Under faithfulness and with correct tests it is the
        PAG of the true graph, latent variables included.
    sepsets : dict of (int, int) to tuple of int
        For each pair ``(i, j)``, ``i < j``, whose edge was removed, the first
        set that separated them.
    separating_nodes : dict of (int, int) to frozenset of int
        For the same pairs, every node of some set that separated them at the
        level where the edge was removed.
    n_tests : int
        Conditional independence tests run.
    max_level : int
        The largest conditioning-set size tested; -1 if none was.
    n_removed_later : int
        Edges removed given sets beyond the neighbours, which PC would keep.
    """

    pag: PAG
    sepsets: dict[Pair, tuple[int, ...]] = field(default_factory=dict)
    separating_nodes: dict[Pair, frozenset[int]] = field(default_factory=dict)
    n_tests: int = 0
    max_level: int = -1
    n_removed_later: int = 0


def _later(knowledge: Knowledge | None, test: CITest) -> npt.NDArray[np.bool_] | None:
    """Return at ``[u, v]`` whether `v` is known not to cause `u`, or None if nothing is known."""
    check_knowledge(knowledge)
    if not knowledge:
        return None
    if knowledge != Knowledge(
        tiers=knowledge.tiers, roots=knowledge.roots, leaves=knowledge.leaves
    ):
        raise ValueError(
            "with latent variables knowledge can only have tiers, roots and leaves: "
            "an edge of the graph need not be an arc"
        )
    return ~Constraints(knowledge, test.n_vars, test.names).may.T


def _blocks(adj: npt.NDArray[np.bool_]) -> list[list[int]]:
    """Return the biconnected components of three or more nodes (Hopcroft and Tarjan, 1973).

    The nodes on some path between two adjacent ones are those of the component
    of their edge.
    """
    n = len(adj)
    near = [np.flatnonzero(row).tolist() for row in adj]
    depth, low = [-1] * n, [0] * n
    out: list[list[int]] = []
    for root in range(n):
        if depth[root] >= 0:
            continue
        depth[root] = 0
        path, kept = [(root, iter(near[root]))], [root]
        while path:
            u, rest = path[-1]
            for v in rest:
                if depth[v] < 0:
                    depth[v] = low[v] = depth[u] + 1
                    path.append((v, iter(near[v])))
                    kept.append(v)
                    break
                low[u] = min(low[u], depth[v])
            else:
                path.pop()
                if path:
                    up = path[-1][0]
                    low[up] = min(low[up], low[u])
                    if low[u] >= depth[up]:  # `up` parts what is below `u` from the rest
                        at = kept.index(u)
                        if len(kept) - at > 1:
                            out.append(sorted([up, *kept[at:]]))
                        del kept[at:]
    return out


def _oriented(
    adj: npt.NDArray[np.bool_],
    separating: dict[Pair, frozenset[int]],
    later: npt.NDArray[np.bool_] | None,
    rules: bool = True,
) -> npt.NDArray[np.int8]:
    """Return the marks of the skeleton `adj`: what is known, the colliders and the rules."""
    n = len(adj)
    marks = np.where(adj, np.int8(CIRCLE), np.int8(0))
    if later is not None:
        marks[adj & later] = ARROW
    where = np.full((n, n), -1, dtype=np.int64)
    sizes, nodes = [0], []
    for k, ((i, j), between) in enumerate(separating.items()):
        where[i, j] = where[j, i] = k
        nodes.extend(sorted(between))
        sizes.append(len(nodes))
    lists, start = np.array(nodes, dtype=np.int64), np.array(sizes, dtype=np.int64)
    truth = np.zeros((0, 0), dtype=np.int8)
    kernels.orient(marks, where, lists, start, truth, rules)
    return marks


def fci(
    test: CITest,
    alpha: float = 0.05,
    max_cond_size: int | None = None,
    knowledge: Knowledge | None = None,
    max_dsep_size: int | None = 3,
) -> FCIResult:
    """Learn a PAG with the FCI algorithm, which allows for latent variables.

    Parameters
    ----------
    test : CITest
        The conditional independence test, which fixes the variables.
    alpha : float, default=0.05
        Significance level: a pair is independent when the p-value exceeds it.
    max_cond_size : int or None, default=None
        Largest conditioning set tried, in both searches. ``None`` is no limit.
    knowledge : Knowledge, optional
        The order in time of the variables: its tiers, roots and leaves. A
        variable does not cause those before it, and no pair is tested given
        what comes after both.
    max_dsep_size : int or None, default=3
        Largest conditioning set of the second search, over the sets that go
        beyond the neighbours. ``None`` is no limit, and its tests can then be
        billions with some tens of variables.

    Returns
    -------
    FCIResult

    Raises
    ------
    ValueError
        If `alpha` is not in (0, 1), `max_cond_size` or `max_dsep_size` is
        negative, or `knowledge` has something else than an order.

    Notes
    -----
    The second search looks for the separations that latent variables take out
    of the reach of the first, and few of them need large sets: on samples of
    linear models with 25 to 100 variables, going beyond three changes the
    graph little, for the better or the worse, and takes from ten to a hundred
    times longer. With tests that never err, a pair that only a larger set
    separates keeps its edge.

    The data must not be selected by a consequence of the variables: marks
    that only selection bias can explain are not looked for. On a sample the
    tests may contradict each other; a mark that would close a directed cycle is
    then left as a circle.

    Examples
    --------
    >>> from causalbase.constraint import DSeparation, fci
    >>> from causalbase.graph import DAG
    >>> truth = DAG.from_edges(5, [(0, 1), (3, 2), (4, 1), (4, 2)])
    >>> fci(DSeparation(truth, latent=[4])).pag.edges()
    [(0, 'o->', 1), (1, '<->', 2), (3, 'o->', 2)]
    """
    _check_args(alpha, max_cond_size)
    _check_size("max_dsep_size", max_dsep_size)
    alpha = float(alpha)
    later = _later(knowledge, test)
    within = None if later is None else ~later
    adj, sepsets, separating, n_tests, level = _skeleton(
        test, alpha, max_cond_size, None, None if within is None else within.copy()
    )
    first, before = adj.copy(), len(sepsets)
    possible = kernels.possible_sets(_oriented(adj, separating, None, rules=False))
    if within is not None:
        possible &= within
    parts = []
    for nodes in _blocks(first):
        inside = np.zeros(len(adj), dtype=bool)
        inside[nodes] = True
        near = possible & inside & inside[:, None]
        more = (near & ~first).any(axis=1)  # the subsets of the neighbours have been tested
        if more.any():
            parts.append((near, inside & more, inside))
    size = 0
    limit = min((s for s in (max_cond_size, max_dsep_size) if s is not None), default=len(adj))
    while parts and size < limit:
        size += 1
        removed = np.zeros_like(adj)
        busy = False
        for near, rows, columns in parts:
            pairs = adj & rows[:, None] & columns
            pairs &= near.sum(axis=1)[:, None] - near >= size
            if pairs.any():
                busy = True
                level = max(level, size)
                n_tests += _test_level(test, near, pairs, size, alpha, sepsets, separating, removed)
        if not busy:
            break
        adj &= ~removed
    marks = _oriented(adj, separating, later)
    return FCIResult(PAG(marks), sepsets, separating, n_tests, level, len(sepsets) - before)
