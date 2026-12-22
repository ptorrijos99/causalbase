"""Local search over orders with insertion moves, on top of :class:`OrderScorer`.

A move takes one variable ``v`` and reinserts it at the position that gives
the best order score (the neighbourhood of OBS, INOBS and BOSS). All positions
are scored in one sweep: ``v`` jumps over its neighbours one at a time, and a
jump over ``u`` changes only the results of ``u`` and ``v``.

Almost no jump changes anything, so the sweep asks the evaluator only when it
can. Adding ``v`` to the predecessors of ``u`` changes ``u`` only if ``v``
would beat a step of ``u``'s greedy path or improve its final state
(:meth:`OrderScorer.breaks`, computed once per predecessor set for all
candidates). Removing ``v`` changes ``u`` only if ``v`` is toggled on that path
(:meth:`OrderScorer.path_moves`). Every other jump adds exactly zero, so the
gains, and hence the moves, are bit for bit those of a sweep that calls the
evaluator at every jump.

With an :class:`OrderScorer` that replays its paths, the default, the sweep and
the climbs run in compiled code (:mod:`causalbase.order._insertion_kernels`) and
make the same moves; the code here serves its subclasses and
``incremental=False``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from causalbase.order import _insertion_kernels as kernels
from causalbase.order.evaluator import OrderScorer
from causalbase.scores._families import make_table, nodes_of, scorer_of, tables_of, widened

if TYPE_CHECKING:
    from causalbase.knowledge import Constraints

__all__ = ["InsertionSearch"]


class InsertionSearch:
    """First-improvement insertion local search over orders.

    Parameters
    ----------
    scorer : OrderScorer
        Order evaluator; its caches are shared by every move. :meth:`run` does
        what it says in compiled code, except with ``incremental=False``.
    knowledge : Constraints, optional
        What is known of the graph, which the start order has to respect; only
        for the compiled code.

    Attributes
    ----------
    parents : list of frozenset of int
        The parents of every node in the network of the last order :meth:`run`
        returned.
    """

    def __init__(self, scorer: OrderScorer, knowledge: Constraints | None = None) -> None:
        self.scorer = scorer
        self.parents: list[frozenset[int]] = []
        compiled = type(scorer) is OrderScorer and scorer.incremental
        if knowledge is not None and not compiled:
            raise ValueError("knowledge needs an OrderScorer with incremental=True")
        self._compiled = _CompiledInsertion(scorer, knowledge) if compiled else None
        n = scorer.n_vars
        # Row u: OrderScorer.breaks(u, preds) and the path moves of u as a mask,
        # for the predecessor set each row was computed with (None: not yet).
        self._brk = np.full((n, n), -1, dtype=np.int32)
        self._mov = np.zeros((n, n), dtype=bool)
        self._brk_preds: list[int | None] = [None] * n
        self._mov_preds: list[int | None] = [None] * n
        # Prefix masks and array of the order of the last call to best_move.
        self._order: list[int] | None = None
        self._pre: list[int] = []
        self._nodes = np.zeros(0, dtype=np.int64)

    def _moves_mask(self, node: int, preds: int) -> np.ndarray:
        mask = np.zeros(self.scorer.n_vars, dtype=bool)
        moves = self.scorer.path_moves(node, preds)
        if moves:
            mask[self.scorer._idx(moves)] = True
        return mask

    def _breaks_rows(self, nodes: Sequence[int], preds: Sequence[int]) -> np.ndarray:
        for u, p in zip(nodes, preds, strict=True):
            if self._brk_preds[u] != p:
                self._brk[u] = self.scorer.breaks(u, p)
                self._brk_preds[u] = p
        return self._brk

    def _moves_rows(self, nodes: Sequence[int], preds: Sequence[int]) -> np.ndarray:
        for u, p in zip(nodes, preds, strict=True):
            if self._mov_preds[u] != p:
                self._mov[u] = self._moves_mask(u, p)
                self._mov_preds[u] = p
        return self._mov

    def best_move(self, order: Sequence[int], v: int) -> tuple[float, int]:
        """Return the gain and new index of the best reinsertion of ``v``.

        The gain is 0 and the index its own if no reinsertion improves.

        Only the positions where a jump changes ``u`` or ``v`` are visited: the
        gain is constant in between, so the best position, found by the same
        rule as a sweep over every position, is always one of them.
        """
        sc = self.scorer
        n = len(order)
        i = order.index(v)
        if self._order != order:  # the prefix masks serve every move tried on the same order
            self._order = list(order)
            pre = [0] * (n + 1)  # pre[j]: bitmask of order[:j]
            for j, u in enumerate(order):
                pre[j + 1] = pre[j] | (1 << u)
            self._pre = pre
            self._nodes = np.asarray(order, dtype=np.int64)
        pre = self._pre
        nodes = self._nodes
        best_gain, best_j = 0.0, i
        bit_v = 1 << v

        # Leftwards: v jumps over order[i-1], order[i-2], ...; u gains v, v loses u.
        left = nodes[:i][::-1]  # left[e] = order[i - 1 - e]
        brk = self._breaks_rows(order[:i], pre[:i])
        u_changes = brk[left, v] >= 0
        pv = pre[i]
        sv = sc.local(v, pv)[0]
        v_changes = self._moves_mask(v, pv)[left]
        gain = 0.0
        e = 0
        while True:
            hits = np.flatnonzero(u_changes[e:] | v_changes[e:])
            if not hits.size:
                break
            e += int(hits[0])
            j = i - 1 - e
            u = order[j]
            pu = pre[j]
            du = sc.local(u, pu | bit_v)[0] - sc.local(u, pu)[0] if u_changes[e] else 0.0
            dv = 0.0
            if v_changes[e]:
                sv_new = sc.local(v, pu)[0]  # v's predecessors are now order[:j]
                dv = sv_new - sv
                sv = sv_new
                v_changes = v_changes.copy()
                v_changes[e + 1 :] = self._moves_mask(v, pu)[left[e + 1 :]]
            gain += dv + du
            if gain > best_gain + 1e-9:
                best_gain, best_j = gain, j
            e += 1

        # Rightwards: v jumps over order[i+1], order[i+2], ...; u loses v, v gains u.
        right = nodes[i + 1 :]  # right[e] = order[i + 1 + e]
        mov = self._moves_rows(order[i + 1 :], pre[i + 1 : n])
        u_changes = mov[right, v]
        pv = pre[i]
        sv = sc.local(v, pv)[0]
        v_changes = sc.breaks(v, pv)[right] >= 0
        gain = 0.0
        e = 0
        while True:
            hits = np.flatnonzero(u_changes[e:] | v_changes[e:])
            if not hits.size:
                break
            e += int(hits[0])
            j = i + 1 + e
            u = order[j]
            pu = pre[j]  # holds v
            du = sc.local(u, pu & ~bit_v)[0] - sc.local(u, pu)[0] if u_changes[e] else 0.0
            dv = 0.0
            if v_changes[e]:
                pv = pre[j + 1] & ~bit_v  # v's predecessors now include order[i+1..j]
                sv_new = sc.local(v, pv)[0]
                dv = sv_new - sv
                sv = sv_new
                v_changes = v_changes.copy()
                v_changes[e + 1 :] = sc.breaks(v, pv)[right[e + 1 :]] >= 0
            gain += dv + du
            if gain > best_gain + 1e-9:
                best_gain, best_j = gain, j
            e += 1
        return best_gain, best_j

    def run(
        self,
        order: Sequence[int],
        rng: np.random.Generator,
        max_passes: int | None = None,
        deadline: float | None = None,
    ) -> tuple[list[int], float]:
        """Apply improving moves, visiting the variables in a random order each pass.

        Stops after a pass without improvement, after ``max_passes`` passes or
        at ``deadline`` (a ``time.perf_counter`` value). Returns the order and
        its score.
        """
        if self._compiled is not None:
            out, total, self.parents = self._compiled.run(order, rng, max_passes, deadline)
            return out, total
        order = self._climb([int(u) for u in order], rng, max_passes, deadline)
        result = self.scorer.score(order)
        self.parents = list(result.parents)
        return order, result.total

    def _climb(
        self,
        order: list[int],
        rng: np.random.Generator,
        max_passes: int | None,
        deadline: float | None,
    ) -> list[int]:
        passes = 0
        while True:
            improved = False
            for v in rng.permutation(len(order)):
                v = int(v)
                g, j = self.best_move(order, v)
                if g > 1e-9:
                    order.remove(v)
                    order.insert(j, v)
                    improved = True
                if deadline is not None and time.perf_counter() > deadline:
                    return order
            passes += 1
            if not improved or (max_passes is not None and passes >= max_passes):
                return order


class _CompiledInsertion:
    """:meth:`InsertionSearch.run` over :mod:`causalbase.order._insertion_kernels`."""

    def __init__(self, scorer: OrderScorer, knowledge: Constraints | None) -> None:
        score = scorer.family_score
        self.n = n = int(score.n_vars)
        self.codes = np.zeros((0, 0), np.uint8) if knowledge is None else knowledge.codes
        self.words = (n + 63) // 64
        self.climbs, self.max_steps = scorer.n_restarts + 1, int(scorer.max_steps)
        self.tables = tables_of(score)
        # The rows of the tables have a value per variable, and the states a few moves.
        self.tables.limit = 0.75 * scorer._budget
        self.limit = 0.25 * scorer._budget
        self.scorer = scorer_of(score, self.tables)
        self.scratch = kernels.make_scratch(n, self.words, self.scorer.M)
        self.states = self._no_states()

    def _no_states(self) -> kernels.States:
        room = max(256, 4 * self.n)
        return kernels.States(
            make_table(room, self.words, 1),
            np.full(self.n, -1, dtype=np.int64),
            np.zeros(room + 1, dtype=np.int64),
            np.zeros(8 * room, dtype=np.int64),
            np.zeros(8 * room, dtype=np.int64),
            self.codes,
        )

    def _make_room(self, may_clear: bool) -> bool:
        """Widen by half the states, or forget them if that would pass the limit.

        Returns whether it forgot them, which it does only if it may.
        """
        table, root, first, move, to, _ = self.states
        nbytes = sum(a.nbytes for a in (*table, first, move, to))
        if may_clear and 1.5 * nbytes > self.limit:
            self.states = self._no_states()
            self.scratch.held[0] = -1
            return True
        if int(table.count[0]) == table.keys.shape[0]:
            table = widened(table)
            first = _longer(first, table.keys.shape[0] + 1)
        else:
            move, to = (_longer(a, a.size + a.size // 2) for a in (move, to))
        self.states = kernels.States(table, root, first, move, to, self.codes)
        return False

    def _advance(self, order: np.ndarray, visit: np.ndarray, at: np.ndarray, stop: int) -> None:
        """Reinsert the variables of `visit` from ``at[0]`` to `stop`."""
        sweep = self.sweep
        served = cleared = None
        while True:
            status = kernels.one_pass(
                self.scorer, self.states, order, visit, at, stop, self.climbs, self.max_steps,
                self.tables.need, self.scratch, sweep,
            )  # fmt: skip
            if status == kernels.DONE:
                return
            now = (int(at[0]), int(np.count_nonzero(sweep.state < 0)), *sweep.at.tolist())
            if status == kernels.FULL:
                # Once per variable at most, or one that needs them all would never end.
                if self._make_room(cleared != now[0]):
                    cleared = now[0]
                    sweep.state[:] = -1
                    sweep.at[:] = 0
                continue
            if now != served:
                served = now
                self.tables.advance()
            self.tables.serve()
            self.scorer = self.scorer._replace(singles=self.tables.singles, rows=self.tables.rows)

    def run(
        self,
        start: Sequence[int],
        rng: np.random.Generator,
        max_passes: int | None,
        deadline: float | None,
    ) -> tuple[list[int], float, list[frozenset[int]]]:
        """Return the order, its score and the parents of every node."""
        if self.scorer.M is None:  # the tables may have grown in another search
            self.scorer = self.scorer._replace(singles=self.tables.singles, rows=self.tables.rows)
        order = np.array([int(u) for u in start], dtype=np.int64)
        n = order.size
        self.sweep = kernels.Sweep(
            np.zeros(4, dtype=np.int64),
            np.zeros(3),
            np.zeros(n, dtype=np.bool_),
            np.zeros(n, dtype=np.bool_),
            np.full(n, -1, dtype=np.int64),
        )
        passes = 0
        late = False
        while not late:
            visit = rng.permutation(n).astype(np.int64)
            at = np.zeros(2, dtype=np.int64)
            while at[0] < n and not late:
                self._advance(order, visit, at, n if deadline is None else int(at[0]) + 1)
                late = deadline is not None and time.perf_counter() > deadline
            passes += 1
            if at[1] == 0 or (max_passes is not None and passes >= max_passes):
                break
        table, state = self.states.table, self.sweep.state
        total = 0.0
        for v in order.tolist():
            total += float(table.values[state[v], 0])
        parents = [frozenset(nodes_of(table.keys[s, 1:]).tolist()) for s in state.tolist()]
        return order.tolist(), total, parents


def _longer(a: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros(size, dtype=a.dtype)
    out[: a.size] = a
    return out
