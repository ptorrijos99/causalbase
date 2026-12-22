"""Fusion of DAGs and the fusion similarity between two of them.

The fusion of a set of DAGs for an order of the variables is the union of
their minimal I-maps for that order (Puerta et al., 2021): a DAG that states
only conditional independences holding in every input, and the sparsest one
compatible with the order. The fusion similarity of two DAGs counts the
adjacencies their fusion adds to each, so it is zero exactly when both state
the same independences.

* :func:`minimal_imap` and :func:`fusion` take the order.
* :func:`smallest_fusion` looks for the order whose fusion has the fewest
  arcs, and :func:`fsim` is the fusion similarity for that order.

The size of a fusion depends on the order, and the order of the original
definition is a heuristic one, so its value is an upper bound. Here the
smallest fusion is found exactly: variables that can close the order are
taken out, the rest is split into connected parts, and each part goes through
a bounded search and then, when the search does not finish, through a
constraint model (it needs OR-Tools: ``pip install causalbase[fusion]``).

References
----------
Puerta, J. M., Aledo, J. A., Gámez, J. A., and Laborda, J. D. (2021).
Efficient and accurate structural fusion of Bayesian networks. *Information
Fusion*, 66, 155-169.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.graph.dag import DAG
from causalbase.metrics import _fusion_kernels as kernels

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = [
    "FsimResult",
    "FusionResult",
    "fsim",
    "fusion",
    "minimal_imap",
    "smallest_fusion",
]


@dataclass(frozen=True)
class FusionResult:
    """A fusion of a set of DAGs with few arcs.

    Attributes
    ----------
    size : int
        Number of arcs of the fusion for `order`.
    lower : int
        Proven lower bound on the arcs of any fusion.
    order : tuple of int
        The order of the variables.
    """

    size: int
    lower: int
    order: tuple[int, ...]

    @property
    def optimal(self) -> bool:
        """Whether no order gives a fusion with fewer arcs."""
        return self.size == self.lower


@dataclass(frozen=True)
class FsimResult:
    """The fusion similarity between two DAGs.

    Attributes
    ----------
    value : int
        Adjacencies that the fusion for `order` adds to the two DAGs.
    lower : int
        Proven lower bound on the value for any order.
    order : tuple of int
        The order of the variables.
    """

    value: int
    lower: int
    order: tuple[int, ...]

    @property
    def optimal(self) -> bool:
        """Whether no order gives a smaller value."""
        return self.value == self.lower


def _stack(dags: Sequence[DAG]) -> npt.NDArray[np.uint8]:
    if len(dags) == 0:
        raise ValueError("at least one DAG is needed")
    n = dags[0].num_nodes
    for g in dags:
        if g.num_nodes != n:
            raise ValueError(f"node count mismatch: {n} != {g.num_nodes}")
    return (
        np.stack([g.adjacency().view(np.uint8) for g in dags])
        if n
        else np.zeros((len(dags), 0, 0), np.uint8)
    )


def _order(order: Sequence[int], n: int) -> npt.NDArray[np.int64]:
    given = np.asarray(order)
    if given.size and not np.issubdtype(given.dtype, np.integer):
        raise ValueError(f"order must be a permutation of the {n} variables, not {given.dtype}")
    out = given.astype(np.int64)
    if sorted(out.tolist()) != list(range(n)):
        raise ValueError(f"order must be a permutation of the {n} variables")
    return out


def fusion(dags: Sequence[DAG], order: Sequence[int]) -> DAG:
    """Return the fusion of `dags` for an order of the variables.

    Parameters
    ----------
    dags : sequence of DAG
        DAGs over the same variables.
    order : sequence of int
        The variables, each one after its parents in the fusion.

    Returns
    -------
    DAG
        The union of the minimal I-maps of the DAGs for `order`.

    Raises
    ------
    ValueError
        If there is no DAG, they differ in the number of nodes, or `order`
        is not a permutation of the variables.

    Examples
    --------
    >>> from causalbase.graph import DAG
    >>> from causalbase.metrics import fusion
    >>> dags = [DAG.from_edges(3, [(0, 1)]), DAG.from_edges(3, [(2, 1)])]
    >>> fusion(dags, order=[0, 2, 1]).edges()
    [(0, 1), (2, 1)]
    """
    adjs = _stack(dags)
    sigma = _order(order, adjs.shape[1])
    return DAG.from_amat(kernels.wide_fusion(*kernels.lists(adjs), sigma))


def minimal_imap(dag: DAG, order: Sequence[int]) -> DAG:
    """Return the minimal I-map of `dag` for an order of the variables.

    Parameters
    ----------
    dag : DAG
        The DAG.
    order : sequence of int
        The variables, each one after its parents in the result.

    Returns
    -------
    DAG
        The DAG with the fewest arcs among those compatible with `order`
        whose d-separations all hold in `dag`. It is `dag` itself for any
        of its topological orders.

    Raises
    ------
    ValueError
        If `order` is not a permutation of the variables.

    Examples
    --------
    >>> from causalbase.graph import DAG
    >>> from causalbase.metrics import minimal_imap
    >>> collider = DAG.from_edges(3, [(0, 1), (2, 1)])
    >>> minimal_imap(collider, order=[1, 0, 2]).edges()  # one arc more
    [(0, 2), (1, 0), (1, 2)]
    """
    return fusion([dag], order)


def _model(
    adjs: npt.NDArray[np.uint8], skeleton: npt.NDArray[np.bool_], cp_model: Any
) -> tuple[Any, Any, Any]:
    """Build the constraint model of the smallest fusion of the DAGs `adjs`.

    There is one Boolean per pair of variables for which goes first, made an
    order by the transitivity clauses, and one per pair adjacent in no DAG for
    whether the fusion joins it (the fill-in, which is minimised). For each
    DAG and variable `y`, Booleans say which nodes are in the ancestral set
    of `y` and its predecessors and which are joined to `y` by a path through
    later nodes; implications in that one direction suffice to minimise.
    """
    m = adjs.shape[1]
    model = cp_model.CpModel()
    first = {p: model.new_bool_var("") for p in combinations(range(m), 2)}

    def before(u: int, v: int) -> Any:
        return first[u, v] if u < v else first[v, u].negated()

    for i, j, k in combinations(range(m), 3):
        model.add_bool_or([first[i, j].negated(), first[j, k].negated(), first[i, k]])
        model.add_bool_or([first[i, j], first[j, k], first[i, k].negated()])
    fill: dict[tuple[int, int], Any] = {}
    for adj in adjs:
        parents = [np.flatnonzero(adj[:, v]).tolist() for v in range(m)]
        arcs = [(p, c) for c in range(m) for p in parents[c]]
        for y in range(m):
            fixed = {y}
            stack = [y]
            while stack:
                for p in parents[stack.pop()]:
                    if p not in fixed:
                        fixed.add(p)
                        stack.append(p)
            inside = {v: model.new_bool_var("") for v in range(m) if v not in fixed}
            for v, var in inside.items():
                model.add_implication(before(v, y), var)
            for p, c in arcs:
                if c in inside and p in inside:
                    model.add_implication(inside[c], inside[p])
            # The moral graph: each edge holds while its child is in the ancestral set.
            edges = []
            near: list[set[int]] = [set() for _ in range(m)]
            for c in range(m):
                active = [inside[c].negated()] if c in inside else []
                for p, q in [(p, c) for p in parents[c]] + list(combinations(parents[c], 2)):
                    edges.append((p, q, active))
                    near[p].add(q)
                    near[q].add(p)
            reachable = {y}
            stack = [y]
            while stack:
                for u in near[stack.pop()]:
                    if u not in reachable:
                        reachable.add(u)
                        stack.append(u)
            reach: dict[int, Any] = {}
            for u, v, active in edges:
                if u not in reachable:
                    continue
                for s, t in ((u, v), (v, u)):
                    if t == y:
                        continue
                    if s != y and s not in reach:
                        reach[s] = model.new_bool_var("")
                    if t not in reach:
                        reach[t] = model.new_bool_var("")
                    cond = active + ([] if s == y else [reach[s].negated()])
                    model.add_bool_or([*cond, before(t, y), reach[t]])
                    if not skeleton[t, y]:
                        pair = (min(t, y), max(t, y))
                        if pair not in fill:
                            fill[pair] = model.new_bool_var("")
                        model.add_bool_or([*cond, before(y, t), fill[pair]])
    return model, first, list(fill.values())


def _solve(
    adjs: npt.NDArray[np.uint8],
    skeleton: npt.NDArray[np.bool_],
    edges: int,
    upper: int,
    order: npt.NDArray[np.int64],
    time_limit: float | None,
) -> tuple[int, npt.NDArray[np.int64]] | None:
    """Return a lower bound on the fusion of `adjs` and the best order found, with the solver.

    `upper` is the fusion size for `order`, which the solver starts from.
    Returns ``None``, with a warning, when OR-Tools cannot be loaded.
    """
    try:
        from ortools.sat.python import cp_model
    except (ImportError, OSError) as error:
        # OSError: its libraries clash with those another package loaded first in this process.
        warnings.warn(
            f"the search left a part of {adjs.shape[1]} variables open and OR-Tools could not be "
            f"loaded ({error}), so the result is an upper bound; "
            "install it with: pip install 'causalbase[fusion]'",
            RuntimeWarning,
            stacklevel=4,
        )
        return None
    m = adjs.shape[1]
    model, first, fill = _model(adjs, skeleton, cp_model)
    total = sum(fill)
    model.minimize(total)
    model.add(total <= upper - edges)
    rank = np.empty(m, dtype=np.int64)
    rank[order] = np.arange(m)
    for (u, v), var in first.items():
        model.add_hint(var, bool(rank[u] < rank[v]))
    solver = cp_model.CpSolver()
    # One worker searching by unsatisfiable cores, with light presolve: the fastest for this model.
    solver.parameters.num_workers = 1
    solver.parameters.linearization_level = 0
    solver.parameters.optimize_with_core = True
    solver.parameters.cp_model_probing_level = 0
    solver.parameters.max_presolve_iterations = 1
    solver.parameters.symmetry_level = 0
    if time_limit is not None:
        solver.parameters.max_time_in_seconds = float(time_limit)
    status = solver.solve(model)
    # The proven bound on the fill-in; it equals the objective when the solver ends.
    # After a timeout with no bound found, CP-SAT may report an infinite one.
    bound = solver.best_objective_bound
    lower = edges + (max(0, round(bound)) if math.isfinite(bound) else 0)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return lower, order
    place = np.zeros(m, dtype=np.int64)
    for (u, v), var in first.items():
        place[v if solver.value(var) else u] += 1
    return lower, np.argsort(place, kind="stable").astype(np.int64)


def _part(
    adjs: npt.NDArray[np.uint8], exact: bool, search_budget: int | None, time_limit: float | None
) -> tuple[int, int, npt.NDArray[np.int64]]:
    """Return the size, a lower bound and the order of a small fusion of connected DAGs."""
    r, m = adjs.shape[0], adjs.shape[1]
    skeleton = (adjs | adjs.transpose(0, 2, 1)).any(axis=0)
    edges = int(skeleton.sum()) // 2
    narrow = m <= kernels.MAX_BITS
    csr = kernels.lists(adjs)
    if narrow:
        packed = [kernels.masks(a) for a in adjs]
        pas, chs, ancs = (np.stack([p[k] for p in packed]) for k in range(3))

    def size_of(order: npt.NDArray[np.int64]) -> int:
        if narrow:
            return int(kernels.fusion_cost(pas, chs, ancs, order))
        return int(kernels.wide_fusion(*csr, order).sum())

    best, order = -1, np.arange(m, dtype=np.int64)
    for i in range(r):
        start = kernels.topological(adjs[i])
        local = (
            kernels.insertion(pas, chs, ancs, start)
            if narrow
            else kernels.wide_insertion(*csr, start)
        )
        size = size_of(local)
        if best < 0 or size < best:
            best, order = size, local
        if best == edges:
            break
    if best == edges or not exact:
        return best, edges, order
    if narrow:
        # Up to 20 variables the search ends sooner than the solver; above, it rarely ends.
        budget = (300_000 if m <= 20 else 3_000) if search_budget is None else search_budget
        fill, found = kernels.search(pas, chs, ancs, best - edges, budget)
        if fill >= 0:
            return edges + int(fill), edges + int(fill), found if found.shape[0] else order
    solved = _solve(adjs, skeleton, edges, best, order, time_limit)
    if solved is None:
        return best, edges, order
    lower, found = solved
    size = size_of(found)
    if size < best:
        best, order = size, found
    return best, min(lower, best), order


def smallest_fusion(
    dags: Sequence[DAG],
    *,
    exact: bool = True,
    search_budget: int | None = None,
    time_limit: float | None = None,
) -> FusionResult:
    """Return a fusion of `dags` with as few arcs as possible, over every order.

    Parameters
    ----------
    dags : sequence of DAG
        DAGs over the same variables.
    exact : bool, default=True
        Whether to prove that no order gives fewer arcs. When ``False`` the
        result comes from a local search over orders: an upper bound, fast.
    search_budget : int, optional
        Number of sets of variables the search may branch on in each
        connected part before the part goes to the solver. The default is
        300 000 for parts of up to 20 variables and 3 000 for the others;
        ``0`` sends every part that its bounds do not settle to the solver.
    time_limit : float, optional
        Seconds the solver may spend on each part. The default is no limit.

    Returns
    -------
    FusionResult
        The size, a lower bound and the order. ``optimal`` is false when
        `exact` is false and the bounds differ, when the time ran out, or
        when a part needed the solver and OR-Tools is not installed.

    Raises
    ------
    ValueError
        If there is no DAG or they differ in the number of nodes.

    Notes
    -----
    The search is exhaustive on parts of up to 62 variables; larger parts go
    straight to the solver.

    Examples
    --------
    >>> from causalbase.graph import DAG
    >>> from causalbase.metrics import smallest_fusion
    >>> chain = DAG.from_edges(3, [(0, 1), (1, 2)])
    >>> collider = DAG.from_edges(3, [(0, 1), (2, 1)])
    >>> result = smallest_fusion([chain, collider])
    >>> result.size, result.optimal
    (3, True)
    """
    adjs = _stack(dags)
    n = adjs.shape[1]
    rest = adjs.copy()
    sinks, size = kernels.common_sinks(rest)
    size = lower = int(size)
    order: list[int] = []
    skeleton = (rest | rest.transpose(0, 2, 1)).any(axis=0)
    label = np.full(n, -1, dtype=np.int64)
    for root in range(n):
        if label[root] >= 0 or not skeleton[root].any():
            continue
        label[root] = root
        stack = [root]
        while stack:
            for v in np.flatnonzero(skeleton[stack.pop()]):
                if label[v] < 0:
                    label[v] = root
                    stack.append(int(v))
        nodes = np.flatnonzero(label == root)
        part_size, part_lower, part_order = _part(
            np.ascontiguousarray(rest[:, nodes][:, :, nodes]), exact, search_budget, time_limit
        )
        size += part_size
        lower += part_lower
        order += nodes[part_order].tolist()
    order += sinks[::-1].tolist()
    return FusionResult(size, lower, tuple(order))


def fsim(
    g1: DAG,
    g2: DAG,
    *,
    exact: bool = True,
    search_budget: int | None = None,
    time_limit: float | None = None,
) -> FsimResult:
    """Return the fusion similarity between two DAGs.

    Parameters
    ----------
    g1 : DAG
        First DAG.
    g2 : DAG
        Second DAG, with the same `num_nodes` as `g1`.
    exact : bool, default=True
        Whether to prove that no order gives a smaller value. When ``False``
        the value comes from a local search over orders: an upper bound, fast.
    search_budget : int, optional
        Number of sets of variables the search may branch on in each
        connected part before the part goes to the solver. The default is
        300 000 for parts of up to 20 variables and 3 000 for the others.
    time_limit : float, optional
        Seconds the solver may spend on each part. The default is no limit.

    Returns
    -------
    FsimResult
        The value ``2 * |fusion| - |g1| - |g2|`` for the best order found,
        a lower bound and the order. It is zero when the DAGs are Markov
        equivalent and at least the number of adjacencies that only one has.

    Raises
    ------
    ValueError
        If `g1` and `g2` have a different number of nodes.

    Examples
    --------
    >>> from causalbase.graph import DAG
    >>> from causalbase.metrics import fsim
    >>> chain = DAG.from_edges(3, [(0, 1), (1, 2)])
    >>> collider = DAG.from_edges(3, [(0, 1), (2, 1)])
    >>> fsim(chain, DAG.from_edges(3, [(2, 1), (1, 0)])).value  # the same class
    0
    >>> fsim(chain, collider).value
    2
    """
    result = smallest_fusion(
        [g1, g2], exact=exact, search_budget=search_budget, time_limit=time_limit
    )
    arcs = g1.num_edges + g2.num_edges
    return FsimResult(2 * result.size - arcs, 2 * result.lower - arcs, result.order)
