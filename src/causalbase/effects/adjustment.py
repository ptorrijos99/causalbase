"""Sets of variables to adjust for, in a DAG, a CPDAG or a PAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from causalbase.effects import _paths as paths
from causalbase.graph import DAG, PAG, PDAG
from causalbase.graph._kernels import consistent_extension
from causalbase.graph._pag_kernels import ARROW, CIRCLE, TAIL
from causalbase.graph.cpdag import apply_meek_rules

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from causalbase.effects._paths import Marks, Mask

__all__ = ["adjustment_set", "is_adjustment_set"]


@dataclass
class Question:
    """The effect of `x` on `y` in a graph, as what a valid adjustment set must do.

    Attributes
    ----------
    unsettled : tuple of int
        The nodes next to `x` from which it may cause `y` by an edge that may
        also be, or hide, something else. No set is valid unless it is empty.
    causal : ndarray of bool
        The nodes, `y` included, by which `x` causes `y` in `marks`.
    forbidden : ndarray of bool
        `x` and what it may cause on the way to `y`, or from there on.
    marks : ndarray of int8
        A graph without circles nor undirected edges that the given one stands
        for, less the arcs by which `x` starts to cause `y`. A valid set is one
        without forbidden nodes that separates `x` from `y` in it, and whether
        it does is the same for all the graphs it could be (Perkovic et al., 2018).
    latent : bool
        Whether there may be latent variables.
    """

    x: int
    y: int
    unsettled: tuple[int, ...]
    causal: Mask
    forbidden: Mask
    marks: Marks
    latent: bool

    def ancestors(self, nodes: Mask) -> Mask:
        """Return `nodes` and their ancestors, by the arcs that are left."""
        arcs = (self.marks == ARROW) & (self.marks.T == TAIL)
        return paths.reached(arcs.T, nodes)

    def answers(self, given: Mask) -> bool:
        """Return whether `given` is a valid adjustment set."""
        if self.unsettled or (given & self.forbidden).any():
            return False
        open_to = paths.connected(self.marks, self.x, given, self.ancestors(given))
        return not open_to[self.y]


def closed(pdag: PDAG) -> PDAG:
    """Return a copy of `pdag` with the directions that follow from the others."""
    out = pdag.copy()
    if out.undirected_edges() and out.directed_edges():
        apply_meek_rules(out)
    return out


def unsettled(pdag: PDAG, x: int, y: int) -> tuple[int, ...]:
    """Return the nodes joined to `x` without a direction by which it may cause `y`.

    The one on the shortest path comes first. No path goes through a parent of
    `x`, since then it cannot be directed.
    """
    blocked = pdag.parents(x) | {x}
    found = []
    for v in pdag.undirected_neighbors(x):
        lengths = [far for (_, w), far in paths.walk(pdag, [v], blocked).items() if w == y]
        if lengths:
            found.append((min(lengths), v))
    return tuple(v for _, v in sorted(found))


def _dag_of(pag: PAG) -> Marks:
    """Return the marks of an ancestral graph that `pag` stands for (Zhang, 2008, Theorem 2)."""
    M = pag.marks.copy()
    circles = (M == CIRCLE) & (M.T == CIRCLE)
    order, ok = consistent_extension(circles.astype(np.uint8))
    if not ok:
        raise ValueError("this PAG stands for no graph: its edges o-o form a cycle without chords")
    M[(M == CIRCLE) & (M.T == ARROW)] = TAIL
    arcs = order.astype(bool)
    M[circles & arcs], M[circles & arcs.T] = ARROW, TAIL
    return M


def ask(graph: DAG | PDAG | PAG, x: int, y: int) -> Question:
    """Return what the effect of `x` on `y` needs."""
    n = graph.num_nodes
    for v in (x, y):
        if not 0 <= v < n:
            raise ValueError(f"{v!r} is not a node of a graph of {n}")
    if x == y:
        raise ValueError(f"the cause and the effect are the same variable, {x}")
    start, end = paths.mask(n, [x]), paths.mask(n, [y])
    open_: tuple[int, ...] = ()
    forbidden = None
    if isinstance(graph, PDAG):
        pdag = closed(graph)
        dag = pdag.to_dag()
        open_ = unsettled(pdag, x, y)
        parents = pdag.parents(x)
        first = pdag.children(x)
        onwards = {v for _, v in paths.walk(pdag, first, parents | {x})}
        back = {v for _, v in paths.walk(pdag, [y], parents | {x}, back=True)}
        beyond = {v for _, v in paths.walk(pdag, onwards & back, frozenset([x]))}
        forbidden = paths.mask(n, beyond) | start
        marks = paths.marks_of(dag)
    elif isinstance(graph, PAG):
        marks = _dag_of(graph)
        M = graph.marks
        may = paths.possible_arcs(M)
        blocked = (M[:, x] == ARROW) | start
        until = paths.reached(may.T, end, blocked)
        open_ = tuple(
            v
            for v in np.flatnonzero(may[x] & until).tolist()
            if M[v, x] != TAIL or not paths.visible(M, x, v)
        )
        after = paths.reached(may, may[x], blocked)
        forbidden = paths.reached(may, after & until, start) | start
    else:
        marks = paths.marks_of(graph)
    arcs = (marks == ARROW) & (marks.T == TAIL)
    causal = paths.reached(arcs, arcs[x]) & paths.reached(arcs.T, end)
    if forbidden is None:
        forbidden = paths.reached(arcs, causal) | start
    gone = arcs[x] & causal
    marks[x, gone] = marks[gone, x] = 0
    return Question(x, y, open_, causal, forbidden, marks, latent=isinstance(graph, PAG))


def find(question: Question, barred: Mask, precise: bool = True) -> Mask | None:
    """Return a valid adjustment set without `barred` nodes, or None if there is none.

    The most precise one if `precise` and it is known, and otherwise a minimal one.
    """
    q = question
    if q.unsettled:
        return None
    ends = paths.mask(len(barred), [q.x, q.y])
    barred = barred | q.forbidden | ends
    if precise and q.causal.any() and not q.latent:
        parents: Mask = ((q.marks[:, q.causal] == ARROW) & (q.marks[q.causal].T == TAIL)).any(
            axis=1
        )
        best = parents & ~q.forbidden
        if not (best & barred).any():
            return best
    # If a set of the nodes left is valid, so are all the ancestors among them
    # (van der Zander, Liskiewicz and Textor, 2019), and then the ones nearest
    # to `y`, without which some path would be open.
    above = q.ancestors(ends)
    given = above & ~barred
    if not q.answers(given):
        return None
    marks = np.where(np.outer(above, above), q.marks, np.int8(0))
    for end in (q.y, q.x):
        given = given & paths.connected(marks, end, given, above)
    return given


def adjustment_set(
    graph: DAG | PDAG | PAG, x: int, y: int, exclude: Iterable[int] = ()
) -> frozenset[int] | None:
    """Return the variables to adjust for to get the effect of `x` on `y`.

    Parameters
    ----------
    graph : DAG, PDAG or PAG
        The causal graph, or a class of them such as an estimator's ``cpdag_``
        or ``pag_``.
    x, y : int
        The cause and the effect.
    exclude : iterable of int, default=()
        Variables that cannot be used, for instance because they were not
        measured.

    Returns
    -------
    frozenset of int or None
        A set valid in every graph of the class, or None if there is none.
        Without `exclude` nor latent variables, it is the one whose estimate
        has the smallest asymptotic variance in a linear model (Henckel,
        Perkovic and Maathuis, 2022). Otherwise no variable of the set can be left
        out, and among such sets it is the nearest to `y`.

    Raises
    ------
    ValueError
        If `x` or `y` is not a node, they are the same, or `graph` stands for no
        DAG.

    Notes
    -----
    If `x` cannot cause `y` the effect is zero, whether or not some adjustment
    gives it: none does when `y` causes `x` directly, and this returns None.
    :func:`total_effect` returns the zero.

    Examples
    --------
    >>> from causalbase.effects import adjustment_set
    >>> from causalbase.graph import DAG
    >>> dag = DAG.from_edges(4, [(0, 1), (0, 2), (1, 2), (3, 2)])
    >>> sorted(adjustment_set(dag, 1, 2))  # 3 explains part of 2, which helps
    [0, 3]
    >>> adjustment_set(dag, 1, 2, exclude=[0]) is None
    True
    """
    question = ask(graph, x, y)
    n = graph.num_nodes
    barred = [int(v) for v in exclude]
    if any(not 0 <= v < n for v in barred):
        raise ValueError(f"exclude has a node that is not one of the {n} of the graph")
    found = find(question, paths.mask(n, barred))
    return None if found is None else frozenset(np.flatnonzero(found).tolist())


def is_adjustment_set(graph: DAG | PDAG | PAG, x: int, y: int, z: Collection[int]) -> bool:
    """Return whether adjusting for `z` gives the effect of `x` on `y`.

    Parameters
    ----------
    graph : DAG, PDAG or PAG
        The causal graph, or a class of them.
    x, y : int
        The cause and the effect.
    z : collection of int
        The variables adjusted for.

    Returns
    -------
    bool
        Whether it does in every graph of the class. The criterion is complete:
        if False, in some graph and some distribution it does not (Perkovic et
        al., 2018).

    Raises
    ------
    ValueError
        If `x` or `y` is not a node, they are the same or in `z`, or `graph`
        stands for no DAG.

    Examples
    --------
    >>> from causalbase.effects import is_adjustment_set
    >>> from causalbase.graph import DAG
    >>> dag = DAG.from_edges(4, [(0, 1), (0, 2), (1, 2), (2, 3)])
    >>> is_adjustment_set(dag, 1, 2, [0]), is_adjustment_set(dag, 1, 2, [0, 3])
    (True, False)
    """
    question = ask(graph, x, y)
    given = [int(v) for v in z]
    if x in given or y in given:
        raise ValueError("z must have neither the cause nor the effect, nor either twice")
    if any(not 0 <= v < graph.num_nodes for v in given):
        raise ValueError(f"z has something that is not a node of a graph of {graph.num_nodes}")
    return question.answers(paths.mask(graph.num_nodes, given))
