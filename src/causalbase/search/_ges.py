"""Greedy Equivalence Search (Chickering, 2002), and with interventions (Hauser, 2012)."""

from __future__ import annotations

import time
from numbers import Integral
from typing import TYPE_CHECKING

from causalbase.graph import DAG, PDAG
from causalbase.graph.cpdag import class_of
from causalbase.knowledge import constraints_on
from causalbase.search._engine import (
    DELETE,
    INSERT,
    REVERSE,
    Engine,
    cut_of,
    marginal_pairs,
    rules_of,
)
from causalbase.search._result import SearchResult

if TYPE_CHECKING:
    from causalbase.knowledge import Constraints, Knowledge
    from causalbase.scores import Score
    from causalbase.search._engine import Pair

__all__ = ["ges"]


def _check_limit(name: str, value: object) -> None:
    """Raise unless `value` is None or a non-negative integer."""
    if value is None:
        return
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None, got {value!r}")


def _check_score(score: Score) -> tuple[Score, int]:
    """Return the score to search in place of `score`, and its number of variables.

    That is the score's ``_search_view()`` when it has one (see
    :class:`~causalbase.scores.FamilyScore`), the score itself otherwise.
    """
    view = getattr(score, "_search_view", None)
    searched: Score = view() if view is not None else score
    return searched, int(searched.n_vars)


def _start(score: Score, initial_graph: DAG | PDAG | None, knowledge: Constraints | None) -> PDAG:
    """Return the class a search over `score` starts from, with `knowledge` imposed."""
    n_vars = int(score.n_vars)
    if initial_graph is not None and initial_graph.num_nodes != n_vars:
        raise ValueError(f"initial_graph has {initial_graph.num_nodes} nodes, expected {n_vars}")
    if initial_graph is None:
        start = DAG(n_vars)
    elif isinstance(initial_graph, DAG):
        start = initial_graph
    else:
        start = initial_graph.to_dag()
    return class_of(start if knowledge is None else knowledge.impose(start), cut_of(score))


def member(cpdag: PDAG, knowledge: Constraints | None) -> DAG:
    """Return a DAG of an equivalence class, one that agrees with `knowledge`."""
    if knowledge is None or not knowledge.directed:
        return cpdag.to_dag()
    dag = knowledge.member(cpdag)
    assert dag is not None  # the search only visits classes that have one
    return dag


def value(score: Score, graph: DAG | PDAG, knowledge: Constraints | None = None) -> float:
    """Return the score of `graph`, or of a DAG of its equivalence class."""
    dag = graph if isinstance(graph, DAG) else member(graph, knowledge)
    return float(sum(score.local_score(v, dag.parents(v)) for v in range(dag.num_nodes)))


def ges(
    score: Score,
    initial_graph: DAG | PDAG | None = None,
    *,
    candidates: frozenset[Pair] | None = None,
    max_t_size: int | None = None,
    knowledge: Knowledge | Constraints | None = None,
    max_parents: int | None = None,
    forward: bool = True,
    backward: bool = True,
    turning: bool = False,
    one_edge_faithfulness: bool = False,
) -> SearchResult:
    """Run GES with `score` and return the learned equivalence class.

    Parameters
    ----------
    score : Score
        Decomposable score; the graph has ``score.n_vars`` nodes. For
        ``BDeuScore(prior="tetrad")`` the search runs on the Bernoulli BDeu
        with the same differences between families (see
        :class:`~causalbase.scores.BDeuScore`), so it learns Tetrad's
        structures.
    initial_graph : DAG or PDAG, optional
        Where the search starts: the equivalence class of a DAG, or of a
        consistent extension of a PDAG. The empty graph by default.
    candidates : frozenset of (int, int), optional
        Restrict both phases to these ordered pairs ``(x, y)``.
    max_t_size : int or None, default=None
        Largest conditioning subset tried by an Insert. ``None`` tries every
        one that can be valid, as Chickering defines the operator; only the
        subsets that keep a clique are visited, so this costs little more than
        a cap unless the neighbours of a node form a large clique.
    knowledge : Knowledge, optional
        What is known of the graph. The search starts from `initial_graph` with
        it imposed, and visits only the equivalence classes with a DAG that
        agrees with it.
    max_parents : int or None, optional
        No Insert gives its child more parents than this. ``None`` is no limit.
    forward, backward : bool, default=True
        Which phases to run.
    turning : bool, default=False
        Run a third phase, which turns edges around while the score improves,
        and start over from the first until none of the three changes the
        graph, as GIES does (Hauser and Bühlmann, 2012).
    one_edge_faithfulness : bool, default=False
        Insert an edge only between variables that the score finds dependent
        on their own, as fGES does (Ramsey et al., 2017). Much faster on many
        variables; it misses an edge whose paths cancel exactly.

    Returns
    -------
    SearchResult
        ``cpdag`` is the learned equivalence class and ``dag`` one DAG of it,
        ``score`` the score of `dag` under `score` (Tetrad's value with its
        prior). ``n_iter`` counts the operators applied, the ``trace`` has an
        entry at the start and after each phase that changed the graph, and
        ``info`` holds ``"forward_steps"``, ``"backward_steps"`` and
        ``"turning_steps"``.

    Notes
    -----
    With a score of data from interventions (`interventions` of
    :func:`~causalbase.scores.make_score`) it is GIES: the classes it moves
    between are those that the interventions do not tell apart.

    Raises
    ------
    ValueError
        If `initial_graph` has another number of nodes, or a limit is out of
        range.

    Examples
    --------
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.scores import BDeuScore
    >>> from causalbase.search import ges
    >>> ges(BDeuScore(load_asia().data)).cpdag
    PDAG(num_nodes=8, directed=..., undirected=...)
    """
    original = score
    score, n_vars = _check_score(score)
    _check_limit("max_t_size", max_t_size)
    _check_limit("max_parents", max_parents)
    known = constraints_on(knowledge, original)
    t0 = time.perf_counter()
    start = _start(score, initial_graph, known)
    trace = [(0.0, 0, value(original, start, known))]
    screen = marginal_pairs(score, n_vars) if forward and one_edge_faithfulness else None
    engine = Engine(
        score,
        allowed=rules_of(n_vars, candidates, known, screen),
        max_t_size=max_t_size,
        max_parents=max_parents,
        knowledge=known,
    )
    climb = engine.start(start)
    phases = [("forward_steps", INSERT, forward), ("backward_steps", DELETE, backward)]
    phases.append(("turning_steps", REVERSE, turning))
    info = {name: 0 for name, _, _ in phases}
    seen = set()
    while True:
        before = climb.steps
        for name, kind, run in phases:
            if not run:
                continue
            steps = engine.climb(climb, (kind,))
            climb.wake()
            info[name] += steps
            if steps:
                now = value(original, climb.pdag(), known)
                trace.append((time.perf_counter() - t0, climb.steps, now))
        # With a score that is not score-equivalent the phases could undo each other for ever.
        if not turning or climb.steps == before or climb.key() in seen:
            break
        seen.add(climb.key())
    dag = member(climb.pdag(), known)
    return SearchResult(dag, value(original, dag), climb.steps, trace, info, known, cut_of(score))
