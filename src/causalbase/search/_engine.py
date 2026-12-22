"""The greedy climb that drives GES's phases and XGES, over compiled kernels.

:mod:`causalbase.search._kernels` holds the operators, the graph and the climb.
An :class:`Engine` ties them to a score and to what the search may do: it
serves the families the kernels ask for, and gives them more room when a graph
or a table outgrows its own.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.graph import PDAG
from causalbase.graph._kernels import NO_CUT
from causalbase.scores._families import mask_of, nodes_of, scorer_of, tables_of
from causalbase.search import _kernels as kernels
from causalbase.search._kernels import DELETE, INSERT, REVERSE

if TYPE_CHECKING:
    import numpy.typing as npt

    from causalbase.knowledge import Constraints
    from causalbase.scores import Score

__all__ = [
    "DELETE",
    "INSERT",
    "REVERSE",
    "Climb",
    "Engine",
    "Pair",
    "cut_of",
    "marginal_pairs",
    "rules_of",
]

Pair = tuple[int, int]

_ALL = np.array((DELETE, REVERSE, INSERT), dtype=np.int64)


def _near_singular(matrix: npt.NDArray[np.float64]) -> bool:
    """Return whether the others explain some variable of a covariance matrix but for 1e-8."""
    scale = np.sqrt(np.diag(matrix))
    if not np.all(scale > 0):
        return True
    correlation = matrix / np.outer(scale, scale)
    try:
        np.linalg.cholesky(correlation - 1e-8 * np.eye(scale.size))
    except np.linalg.LinAlgError:
        return True
    return False


def cut_of(score: Any) -> npt.NDArray[np.uint8]:
    """Return the pairs of variables that the interventions behind `score` cut."""
    cut: npt.NDArray[np.uint8] = getattr(score, "_cut", NO_CUT)
    return cut


def marginal_pairs(score: Score, n: int) -> npt.NDArray[np.bool_]:
    """Return at ``[x, y]`` whether an edge between `x` and `y` alone improves the score.

    The first step of fGES under its one-edge faithfulness assumption (Ramsey
    et al., 2017): pairs that the score finds marginally independent never
    become adjacent. Both directions of a pair are kept if either improves,
    which for a score-equivalent score is the same as both.
    """
    found = np.zeros((n, n), dtype=np.bool_)
    nodes = np.arange(n, dtype=np.intp)
    for y in range(n if n > 1 else 0):
        xs = nodes[nodes != y]
        alone = float(score.local_score(y, frozenset()))
        with_x = np.asarray(score.local_scores_with(y, frozenset(), xs), dtype=np.float64)
        scale = np.maximum(np.maximum(np.abs(with_x), abs(alone)), 1.0)
        found[xs, y] = with_x - alone > kernels.REL_TOL * scale
    return found | found.T


def rules_of(
    n: int,
    candidates: Collection[Pair] | None = None,
    knowledge: Constraints | None = None,
    screen: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.uint8]:
    """Return at ``[x, y]`` the kinds of operator `(x, y)` a search may apply, as bits.

    Parameters
    ----------
    n : int
        Number of variables.
    candidates : collection of (int, int), optional
        If given, the only ordered pairs that Inserts and Deletes consider.
    knowledge : Constraints, optional
        No Insert or Reverse adds an arc it rules out, and no Delete removes an
        edge it requires.
    screen : np.ndarray, optional
        The pairs an Insert may join, as :func:`marginal_pairs` returns them.
    """
    add = np.ones((n, n), dtype=np.bool_)
    if candidates is not None:
        add[:] = False
        for x, y in candidates:
            add[x, y] = True
    remove = add.copy()
    reverse = np.ones((n, n), dtype=np.bool_)
    if screen is not None:
        add &= screen
    if knowledge is not None:
        add &= knowledge.may
        remove &= ~(knowledge.must | knowledge.must.T)
        reverse &= knowledge.may
    out: npt.NDArray[np.uint8] = (
        add.astype(np.uint8) << INSERT
        | remove.astype(np.uint8) << DELETE
        | reverse.astype(np.uint8) << REVERSE
    ).astype(np.uint8)
    return out


class Climb:
    """A graph being edited, with the operators cached for it."""

    def __init__(self, graph: kernels.Graph, n: int, words: int, *, pending: bool) -> None:
        self.graph = graph
        self.state = kernels.State(
            np.full((3, n), -np.inf),
            np.zeros((3, n), dtype=np.int64),
            np.zeros((3, n, words), dtype=np.uint64),
            np.full((3, n), pending),
            np.zeros((3, n), dtype=np.bool_),
            np.array([pending]),
            np.zeros(1),
            np.zeros(1, dtype=np.int64),
        )

    @property
    def gain(self) -> float:
        """float: The improvements applied so far."""
        return float(self.state.gain[0])

    @property
    def steps(self) -> int:
        """int: The operators applied so far."""
        return int(self.state.steps[0])

    def key(self) -> bytes:
        """Return what identifies the graph."""
        return self.graph.adj.tobytes()

    def pdag(self) -> PDAG:
        """Return the graph."""
        return PDAG.from_adjacency(self.graph.adj)

    def wake(self) -> None:
        """Have every child scored again: a climb keeps up only the kinds of operator it uses."""
        self.state.pending[:] = True
        self.state.full[0] = True

    def widen(self) -> None:
        """Give every node room for twice as many neighbours."""
        adj, nbr, deg = self.graph
        self.graph = kernels.Graph(adj, np.concatenate((nbr, np.zeros_like(nbr)), axis=1), deg)


class Engine:
    """The climb over equivalence classes with one score and one set of limits.

    Parameters
    ----------
    score : Score
        Decomposable score. The families it scores are kept in its tables.
    allowed : np.ndarray, optional
        What :func:`rules_of` returns. Everything is allowed by default.
    max_t_size : int or None, default=None
        Largest `T` an Insert or a Reverse tries; ``None`` tries every subset.
    max_parents : int or None, default=None
        No Insert or Reverse gives its child more parents than this.
    knowledge : Constraints, optional
        Every class the climb visits has a DAG that agrees with it. The rules on
        single operators are in `allowed`.
    """

    def __init__(
        self,
        score: Score,
        *,
        allowed: npt.NDArray[np.uint8] | None = None,
        max_t_size: int | None = None,
        max_parents: int | None = None,
        knowledge: Constraints | None = None,
    ) -> None:
        self.score = score
        self.n = n = int(score.n_vars)
        self.words = words = (n + 63) // 64
        directed = knowledge is not None and knowledge.directed
        none = np.zeros((0, 0), dtype=np.uint8)
        self.rules = kernels.Rules(
            rules_of(n) if allowed is None else allowed,
            n if max_t_size is None else min(int(max_t_size), n),
            n if max_parents is None else min(int(max_parents), n),
            directed,
            knowledge.codes if knowledge is not None and directed else none,
            cut_of(score),
        )
        self.tables = tables_of(score)
        self.scorer = scorer_of(score, self.tables)
        matrices = self.scorer.M
        # Only a score that is not score-equivalent can bring a search back to a graph it
        # has left; one that does not say is watched. The Gaussian scores stop being
        # equivalent when a variable is a combination of others: its residual is rounding.
        self.check_cycles = not getattr(score, "score_equivalent", False) or (
            matrices is not None and any(_near_singular(matrix) for matrix in matrices)
        )
        self._found = kernels.Found(
            np.zeros(n), np.zeros((n, words), dtype=np.uint64), np.zeros(1, dtype=np.bool_)
        )
        side = 0 if matrices is None else n
        self._scratch = kernels.Scratch(
            np.empty((side, side)),
            np.empty(side),
            np.empty(side),
            np.empty(n, dtype=np.int64),
            np.empty(n, dtype=np.int64),
            np.empty(n, dtype=np.bool_),
            np.zeros(words, dtype=np.uint64),
            np.zeros(words, dtype=np.uint64),
            np.empty((side, side)),
            np.zeros((side, words), dtype=np.uint64),
            np.full(side, np.nan),
            np.empty((side, side)),
            np.zeros((n, n), dtype=np.uint8) if directed else none,
        )

    def start(self, pdag: PDAG) -> Climb:
        """Return a climb from `pdag`, a class of DAGs under the score's interventions, a copy."""
        nbr, deg = pdag._neighbour_lists()
        graph = kernels.Graph(pdag.adjacency().astype(np.uint8), nbr.copy(), deg.copy())
        return Climb(graph, self.n, self.words, pending=True)

    def _serve(self) -> None:
        """Have the families the kernels asked for."""
        self.tables.serve()
        self.scorer = self.scorer._replace(singles=self.tables.singles, rows=self.tables.rows)

    def _find(self, climb: Climb, kind: int, y: int, improving: bool) -> None:
        self.tables.advance()
        while True:
            status = kernels.find(
                climb.graph, self.scorer, self.rules, kind, y, improving,
                self._found, self.tables.need, self._scratch,
            )  # fmt: skip
            if status == kernels.DONE:
                return
            if status == kernels.ROOM:
                climb.widen()
            else:
                self._serve()

    def operators(
        self, graph: PDAG | Climb, kind: int, y: int, *, improving: bool = True
    ) -> dict[int, tuple[float, frozenset[int]]]:
        """Return, for each `x`, the best valid operator of `kind` ``(x, y, subset)``.

        Nodes without one that improves the score are left out; with
        ``improving=False``, for Deletes, every one counts whatever its sign.
        """
        climb = graph if isinstance(graph, Climb) else self.start(graph)
        self._find(climb, kind, y, improving)
        delta, subset, _ = self._found
        return {
            x: (
                float(delta[x]),
                frozenset(nodes_of(subset[x]).tolist()),
            )
            for x in np.flatnonzero(delta > -np.inf).tolist()
        }

    def climb(self, climb: Climb, kinds: Iterable[int], *, exhaustive: bool = True) -> int:
        """Apply the best operator of the first of `kinds` that has one, until none improves.

        Edits `climb` and returns the operators applied. See
        :func:`causalbase.search._kernels.climb` for `exhaustive`. With a score
        that is not score-equivalent a step may claim a gain the class does not
        have, and the climb return to a graph it has left. It then goes on from
        there, with the gain it had claimed on reaching it, without Reverses; if
        that happens again, with Inserts and then Deletes alone, which cannot.
        """
        kinds = tuple(kinds)
        before = climb.steps
        if self._climb(climb, kinds, exhaustive) and len(kinds) > 1:
            fewer = tuple(k for k in kinds if k != kernels.REVERSE)
            stages: list[tuple[int, ...]] = [(k,) for k in (kernels.INSERT, kernels.DELETE)]
            if fewer != kinds and not self._climb(climb, fewer, exhaustive):
                stages = []
            for stage in stages:
                climb.state.pending[:] = True
                self._climb(climb, tuple(k for k in stage if k in kinds), exhaustive)
        return climb.steps - before

    def _climb(self, climb: Climb, kinds: tuple[int, ...], exhaustive: bool) -> bool:
        """Climb with `kinds`, and return whether it stopped because a graph came back."""
        order = np.array(kinds, dtype=np.int64)
        turns = True if kernels.REVERSE in order else None
        before = climb.steps
        seen = {climb.key(): climb.gain} if self.check_cycles else None
        done = None
        while True:
            # Watched, the climb stops after each step, to compare the graph with those before.
            budget = -1 if seen is None else before + len(seen) - climb.steps
            status = kernels.climb(
                climb.graph, self.scorer, self.rules, climb.state, order, turns, exhaustive,
                budget, self._found, self.tables.need, self._scratch,
            )  # fmt: skip
            if status == kernels.MISS:
                now = climb.steps, int(climb.state.pending.sum())
                if now != done:
                    done = now
                    self.tables.advance()
                self._serve()
                continue
            if status == kernels.ROOM:
                climb.widen()
                continue
            if status == kernels.STUCK:
                raise ValueError("the graph has no consistent extension")
            if seen is not None and climb.steps == before + len(seen):
                key = climb.key()
                if key in seen:
                    climb.state.gain[0] = seen[key]
                    return True
                seen[key] = climb.gain
            if status == kernels.DONE:
                return False

    def force(self, climb: Climb, kind: int, x: int, y: int, subset: Iterable[int]) -> Climb:
        """Return a climb from the graph of `climb`, not modified, after one operator.

        `climb` must have ended at a local optimum: only what the operator may
        have altered is scored again.
        """
        adj, nbr, deg = climb.graph
        out = Climb(
            kernels.Graph(adj.copy(), nbr.copy(), deg.copy()), self.n, self.words, pending=False
        )
        out.state.blocked[:] = climb.state.blocked
        mask = mask_of(subset, self.words)
        status = kernels.force(
            out.graph, out.state, _ALL, kind, x, y, mask, False, self.rules.directed, self.rules.cut
        )
        if status == kernels.STUCK:
            raise ValueError("the graph has no consistent extension")
        return out
