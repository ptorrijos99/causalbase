"""Extremely Greedy Equivalence Search (Nazaret and Blei, 2024)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from causalbase.knowledge import constraints_on
from causalbase.search import _kernels as kernels
from causalbase.search._engine import (
    DELETE,
    INSERT,
    REVERSE,
    Climb,
    Engine,
    cut_of,
    marginal_pairs,
    rules_of,
)
from causalbase.search._ges import _check_limit, _check_score, _start, member, value
from causalbase.search._result import SearchResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from causalbase.graph import DAG, PDAG
    from causalbase.knowledge import Constraints, Knowledge
    from causalbase.scores import Score

__all__ = ["xges"]

_XGES0 = (DELETE, REVERSE, INSERT)


def xges(
    score: Score,
    initial_graph: DAG | PDAG | None = None,
    *,
    extended: bool = True,
    max_t_size: int | None = None,
    knowledge: Knowledge | Constraints | None = None,
    max_parents: int | None = None,
    one_edge_faithfulness: bool = False,
) -> SearchResult:
    """Run XGES with `score` and return the learned equivalence class.

    XGES-0 applies, at every step, the best Delete that improves the score; if
    there is none, the best Reverse; if there is none, the best Insert. It
    stops where none of the three improves. With `extended`, XGES then forces
    out each edge in turn, bars the search from putting it back the same way,
    runs XGES-0 again and keeps the result if it scores higher, until no
    forced deletion pays. As in the authors' code, an accepted bar stays for
    the rest of the search; unlike it, the search ends with XGES-0 free of
    bars, and starts over if that improves, so the result is a local optimum
    of the whole neighbourhood.

    Parameters
    ----------
    score : Score
        Decomposable score; the graph has ``score.n_vars`` nodes. For
        ``BDeuScore(prior="tetrad")`` the search runs on the Bernoulli BDeu
        with the same differences between families (see
        :class:`~causalbase.scores.BDeuScore`), so it learns Tetrad's
        structures.
    initial_graph : DAG or PDAG, optional
        Where the search starts. The empty graph by default.
    extended : bool, default=True
        Run the forced deletions after XGES-0; ``False`` is XGES-0 alone.
    max_t_size, knowledge, max_parents, one_edge_faithfulness
        As in :func:`~causalbase.search.ges`. The screen of
        `one_edge_faithfulness` limits Inserts only.

    Returns
    -------
    SearchResult
        As :func:`~causalbase.search.ges` returns it, but ``n_iter`` counts
        every operator XGES-0 applied, those of the forced deletions it then
        rejected included; the ``trace`` has an entry at the start, after
        XGES-0 and after each round of forced deletions that improved the
        score, and ``info`` holds ``"rounds"``, the rounds of forced deletions.

    Raises
    ------
    ValueError
        If `initial_graph` has another number of nodes, or a limit is out of
        range.

    Examples
    --------
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.scores import BDeuScore
    >>> from causalbase.search import xges
    >>> xges(BDeuScore(load_asia().data)).cpdag
    PDAG(num_nodes=8, directed=..., undirected=...)
    """
    original = score
    score, n_vars = _check_score(score)
    _check_limit("max_t_size", max_t_size)
    _check_limit("max_parents", max_parents)
    known = constraints_on(knowledge, original)
    t0 = time.perf_counter()
    engine = Engine(
        score,
        allowed=rules_of(
            n_vars,
            knowledge=known,
            screen=marginal_pairs(score, n_vars) if one_edge_faithfulness else None,
        ),
        max_t_size=max_t_size,
        max_parents=max_parents,
        knowledge=known,
    )
    climb = engine.start(_start(score, initial_graph, known))
    trace = [(0.0, 0, value(original, climb.pdag(), known))]
    steps = engine.climb(climb, _XGES0)
    best = value(original, climb.pdag(), known)
    if steps:
        trace.append((time.perf_counter() - t0, steps, best))
    rounds = 0
    if extended:
        tol = kernels.REL_TOL * max(abs(value(score, climb.pdag(), known)), 1.0)
        free = engine.rules.allowed.copy()
        # As in the climb, a score that is not score-equivalent can bring the rounds back
        # to a graph they started from; they stop then (never with a score-equivalent one).
        # Nor are its claimed gains the real ones, so what they lead to is scored instead.
        seen = {climb.key()} if engine.check_cycles else None

        def gain(old: Climb, new: Climb, claimed: float) -> float:
            if not engine.check_cycles:
                return claimed
            return value(score, new.pdag(), known) - value(score, old.pdag(), known)

        while True:
            climb, done = _force_deletions(engine, climb, tol, gain)
            steps += done
            rounds += 1
            now = value(original, climb.pdag(), known)
            if now > best:
                best = now
                trace.append((time.perf_counter() - t0, steps, best))
            # The bars may hold back an improving Insert or Reverse; free them and see.
            engine.rules.allowed[:] = free
            again = _again(climb, engine)
            steps += engine.climb(again, _XGES0)
            if gain(climb, again, again.gain) <= tol or (seen is not None and again.key() in seen):
                break
            climb = again
            if seen is not None:
                seen.add(climb.key())
    dag = member(climb.pdag(), known)
    info = {"rounds": rounds}
    return SearchResult(dag, value(original, dag), steps, trace, info, known, cut_of(score))


def _again(climb: Climb, engine: Engine) -> Climb:
    """Return a climb from a copy of the graph of `climb`, with every child to score."""
    adj, nbr, deg = climb.graph
    graph = kernels.Graph(adj.copy(), nbr.copy(), deg.copy())
    return Climb(graph, engine.n, engine.words, pending=True)


def _force_deletions(
    engine: Engine, climb: Climb, tol: float, gain: Callable[[Climb, Climb, float], float]
) -> tuple[Climb, int]:
    """Try each Delete, improving or not, followed by XGES-0; keep any gain.

    A trial starts from what the forced deletion changed, since the rest of the
    graph is at XGES-0's optimum, and ends at XGES-0's optimum again. Each pass
    tries the Deletes of the graph it started from, best first, re-derived on
    the current graph; a pass that accepts none ends the search. Accepting
    needs a `gain`, of one climb over another given the gain claimed, above
    `tol`. Returns the climb it ends at and the operators applied; the bars it
    leaves are in the rules of `engine`.
    """
    allowed = engine.rules.allowed
    bar = np.uint8(1 << DELETE)
    # Graphs accepted, to stop if one comes back (see `xges`).
    seen = {climb.key()} if engine.check_cycles else None
    steps = 0
    accepted = True
    while accepted:
        accepted = False
        moves = sorted(
            (-delta, x, y)
            for y in range(engine.n)
            for x, (delta, _) in engine.operators(climb, DELETE, y, improving=False).items()
        )
        for _, x, y in moves:
            current = engine.operators(climb, DELETE, y, improving=False)
            if x not in current:
                continue  # no longer an edge into `y`
            delta, subset = current[x]
            before = allowed[x, y]
            allowed[x, y] = before & bar  # neither an Insert nor a Reverse may bring it back
            trial = engine.force(climb, DELETE, x, y, subset)
            steps += engine.climb(trial, _XGES0, exhaustive=False)
            if trial.key() == climb.key() or gain(climb, trial, delta + trial.gain) <= tol:
                allowed[x, y] = before
                continue
            climb = trial
            accepted = True
            if seen is not None:
                if climb.key() in seen:
                    return climb, steps
                seen.add(climb.key())
    return climb, steps
