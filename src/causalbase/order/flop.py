"""FLOP (Wienöbst, Henckel and Weichwald, ICLR 2026) ported to every score here (a baseline).

Follows ``flopsearch`` (v0.3.0): for each node, a non-greedy grow-shrink (accept
any parent that improves, candidates in shuffled order, then remove any that
improves) warm-started from the previous parent set, with its two early breaks
(an added candidate that does not improve leaves the parents as they were; a
removed node that was not a parent changes nothing); reinsertion of every
variable at its best position, visiting the variables in their current order;
and iterated local search from the best order with ``round(ln p)`` random swaps,
each restart rebuilding the parent sets from scratch and accepted only when
strictly better. The local score is any :class:`~causalbase.scores.FamilyScore` (a
:class:`~causalbase.scores.BDeuScore` is scored with its compiled engine), with a per-node
cache, so only the evaluator differs from
:class:`~causalbase.order.ils.IteratedLocalSearch`. The Gaussian BIC and BGe
have the whole local search compiled instead, over updated Cholesky factors as
in ``flopsearch``, with the grow-shrink taking the best parent instead of a
random one that improves (:mod:`causalbase.order._flop_kernels`).
"""

from __future__ import annotations

import math
import random
import sys
import time
from collections.abc import Callable, Sequence
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from causalbase._validation import check_count, check_positive, check_time_limit, resolve_seed
from causalbase.graph import DAG
from causalbase.knowledge import constraints_on
from causalbase.order import _flop_kernels as kernels
from causalbase.order.polished import start_order
from causalbase.scores import BGeScore, GaussianBICScore
from causalbase.scores._compiled import engine_of
from causalbase.search import SearchResult, xges
from causalbase.search._ges import value as value_of

if TYPE_CHECKING:
    from causalbase.knowledge import Constraints, Knowledge
    from causalbase.scores import FamilyScore

__all__ = ["flop"]

EPS = 1e-9


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


class _Evaluator:
    def __init__(
        self,
        fast: Any,
        n: int,
        seed: int,
        cache_mb: float | None,
        knowledge: Constraints | None = None,
    ) -> None:
        self.fast = fast
        # Per node, as masks: its possible parents, those it has if they come before it, and
        # the nodes that come before it.
        self.may, self.must, self.before = [-1] * n, [0] * n, [0] * n
        if knowledge is not None:
            self.may, self.must, self.before = (
                [sum(1 << int(u) for u in np.flatnonzero(column)) for column in matrix.T]
                for matrix in (knowledge.may, knowledge.must, knowledge.before)
            )
        self.rng = random.Random(seed)
        # Per node: parent mask -> local score. A dict entry, a mask as wide as the
        # network and a float take about 100 + key + 24 bytes.
        self.cache: list[dict[int, float]] = [{} for _ in range(n)]
        per_entry = 124 + sys.getsizeof((1 << n) - 1)
        self.cap = math.inf if cache_mb is None else cache_mb * 2**20 / per_entry
        self.size = 0
        self.evicted = 0

    def _store(self, c: dict[int, float], mask: int, s: float) -> None:
        c[mask] = s
        self.size += 1
        if self.size > self.cap:
            # Every node drops its oldest quarter. The draws never depend on what is
            # cached, so this changes no result, only what has to be scored again.
            for d in self.cache:
                for k in list(islice(d, (len(d) + 3) // 4)):
                    del d[k]
                    self.evicted += 1
            self.size = sum(len(d) for d in self.cache)

    def ls(self, v: int, mask: int) -> float:
        c = self.cache[v]
        s = c.get(mask)
        if s is None:
            s = self.fast.local_score(v, _bits(mask))
            self._store(c, mask, s)
        return s

    def add(self, v: int, mask: int, w: int) -> float:
        c = self.cache[v]
        m = mask | (1 << w)
        s = c.get(m)
        if s is None:
            s = float(self.fast.local_scores_add(v, _bits(mask), [w])[0])
            self._store(c, m, s)
        return s

    def _ahead(self, v: int, mask: int, cands: list[int]) -> None:
        """Score and store `v` given `mask` and each of `cands`, where not yet known."""
        c = self.cache[v]
        missing = [w for w in cands if mask | (1 << w) not in c]
        for w, s in zip(
            missing, self.fast.local_scores_add(v, _bits(mask), missing).tolist(), strict=True
        ):
            self._store(c, mask | (1 << w), s)

    def grow(self, v: int, P: int, cur: float, Z: int) -> tuple[int, float]:
        Z &= self.may[v]
        if Z & self.must[v] & ~P:
            P |= Z & self.must[v]
            cur = self.ls(v, P)
        while True:
            changed = False
            cand = _bits(Z & ~P)
            self.rng.shuffle(cand)
            # Scores are much cheaper by the batch, but a parent that is accepted
            # wastes the rest of one: they grow while none is.
            batch = 16
            for i, w in enumerate(cand):
                if P | (1 << w) not in self.cache[v]:
                    self._ahead(v, P, cand[i : i + batch])
                    batch *= 2
                s = self.add(v, P, w)
                if s > cur:
                    P |= 1 << w
                    cur = s
                    changed = True
                    batch = 16
            if not changed:
                return P, cur

    def shrink(self, v: int, P: int, cur: float) -> tuple[int, float]:
        while True:
            changed = False
            par = _bits(P & ~self.must[v])
            self.rng.shuffle(par)
            for w in par:
                s = self.ls(v, P & ~(1 << w))
                if s > cur:
                    P &= ~(1 << w)
                    cur = s
                    changed = True
            if not changed:
                return P, cur

    def fit(self, v: int, Z: int) -> tuple[int, float]:
        return self.shrink(v, *self.grow(v, 0, self.ls(v, 0), Z))

    def minus(self, v: int, P: int, cur: float, Z: int, r: int) -> tuple[int, float]:
        if not (P >> r) & 1:
            return P, cur
        P &= ~(1 << r)
        return self.shrink(v, *self.grow(v, P, self.ls(v, P), Z))

    def plus(self, v: int, P: int, cur: float, Z: int, r: int) -> tuple[int, float]:
        if not (self.may[v] >> r) & 1:
            return P, cur
        s = self.add(v, P, r)
        if not s > cur and not (self.must[v] >> r) & 1:
            return P, cur
        return self.shrink(v, *self.grow(v, P | (1 << r), s, Z))


def _reinsert(ev: _Evaluator, perm: list[int], par: list[int], sc: list[float], v: int) -> float:
    n = len(perm)
    i = perm.index(v)
    pre = [0] * (n + 1)
    for j, u in enumerate(perm):
        pre[j + 1] = pre[j] | (1 << u)
    best, best_pos = 0.0, i
    v_at: dict[int, tuple[int, float]] = {}
    z_at: dict[int, tuple[int, float]] = {}
    Pv, sv, diff = par[v], sc[v], 0.0
    for pos in range(i - 1, -1, -1):
        z = perm[pos]
        if (ev.before[v] >> z) & 1:
            break
        Pv, ns = ev.minus(v, Pv, sv, pre[pos], z)
        diff += ns - sv
        sv = ns
        zP, zs = ev.plus(z, par[z], sc[z], pre[pos] | (1 << v), v)
        diff += zs - sc[z]
        z_at[pos] = (zP, zs)
        if diff > best + EPS:
            best, best_pos = diff, pos
            v_at[pos] = (Pv, sv)
    Pv, sv, diff = par[v], sc[v], 0.0
    for pos in range(i + 1, n):
        z = perm[pos]
        if (ev.before[z] >> v) & 1:
            break
        Pv, ns = ev.plus(v, Pv, sv, pre[pos + 1] & ~(1 << v), z)
        diff += ns - sv
        sv = ns
        zP, zs = ev.minus(z, par[z], sc[z], pre[pos] & ~(1 << v), v)
        diff += zs - sc[z]
        z_at[pos] = (zP, zs)
        if diff > best + EPS:
            best, best_pos = diff, pos
            v_at[pos] = (Pv, sv)
    if best_pos == i:
        return 0.0
    par[v], sc[v] = v_at[best_pos]
    span = range(best_pos, i) if best_pos < i else range(i + 1, best_pos + 1)
    for pos in span:
        par[perm[pos]], sc[perm[pos]] = z_at[pos]
    perm.pop(i)
    perm.insert(best_pos, v)
    return best


def _local_search(
    ev: _Evaluator, perm: list[int], deadline: float | None
) -> tuple[list[int], list[int], list[float]]:
    n = len(perm)
    par, sc = [0] * n, [0.0] * n
    pre = 0
    for v in perm:
        par[v], sc[v] = ev.fit(v, pre)
        pre |= 1 << v
    while True:
        last = sum(sc)
        for v in list(perm):
            _reinsert(ev, perm, par, sc, v)
            if deadline is not None and time.perf_counter() > deadline:
                return perm, par, sc
        if sum(sc) - last <= EPS:
            return perm, par, sc


class _GaussianSearch:
    """The local search of :func:`_local_search` on a Gaussian score, compiled.

    It draws nothing at random: the kernels see every candidate parent at once
    and take the best one (see :mod:`causalbase.order._flop_kernels`).
    """

    evicted = 0  # it caches no score

    def __init__(
        self, score: GaussianBICScore | BGeScore, knowledge: Constraints | None = None
    ) -> None:
        n = score.n_vars
        matrix, a, b, c = score._exact_parts()
        floor = np.array([score._floor(v) for v in range(n)])
        codes = np.zeros((0, 0), dtype=np.uint8) if knowledge is None else knowledge.codes
        self.model = kernels.Model(
            matrix, np.ascontiguousarray(a), np.ascontiguousarray(b), c, floor, codes
        )
        # A family per node, `v` at its best, and the node at each position.
        self.families = kernels.make_families(2 * n + 1, 8)
        self._make_workspaces()

    def _make_workspaces(self) -> None:
        n, room = self.model.M.shape[0], self.families.parents.shape[1]
        self.workspaces = [kernels.make_workspace(n, room) for _ in range(2)]

    def _run(self, kernel: Callable[..., float], *args: Any) -> float:
        """Run `kernel`, again with more room while a family does not fit."""
        while True:
            gain = kernel(self.model, self.families, *self.workspaces, *args)
            if gain != kernels.FULL:
                return gain
            self.families = kernels.make_room(self.families)
            self._make_workspaces()

    def local_search(
        self, perm: list[int], deadline: float | None
    ) -> tuple[list[int], list[int], list[float]]:
        """Return what :func:`_local_search` does from `perm`.

        Nothing is random, so the search ends as soon as every variable has
        been tried since the last move, without a last full round.
        """
        order = np.array(perm, dtype=np.int64)
        n = order.size
        self._run(kernels.fit_all, order)
        idle = 0
        while idle < n:
            for v in order.tolist():
                idle = 0 if self._run(kernels.reinsert, order, v) > 0.0 else idle + 1
                if idle >= n:
                    break
                if deadline is not None and time.perf_counter() > deadline:
                    idle = n
                    break
        parents = [self.families.parents[v, : self.families.size[v]].tolist() for v in range(n)]
        masks = [sum(1 << u for u in ps) for ps in parents]
        return order.tolist(), masks, self.families.value[:n, kernels.SCORE].tolist()


def flop(
    score: FamilyScore,
    initial_order: Sequence[int] | None = None,
    *,
    max_iter: int | None = None,
    time_limit: float | None = None,
    random_state: int | None = None,
    cache_mb: float | None = 2048,
    polish: Literal["none", "xges"] = "none",
    knowledge: Knowledge | Constraints | None = None,
) -> SearchResult:
    """Run FLOP: its local search over orders, then its iterated local search.

    One iteration is one kick of the iterated local search: ``round(ln p)``
    random swaps of the best order, a local search from there with the parent
    sets rebuilt from scratch, and a move there if it is strictly better.

    Parameters
    ----------
    score : FamilyScore
        The score: BDeu with either prior (scored with its compiled engine),
        BIC, Gaussian BIC or BGe, or a score of one's own.
    initial_order : sequence of int, optional
        Order the first local search starts from. By default a topological
        order of the network GES learns on the same score, learned before the
        time limit starts.
    max_iter : int or None, default=None
        Kicks after the first local search; 0 runs the first local search only.
    time_limit : float or None, default=None
        Seconds of search, checked inside the local searches too. At least one
        of `max_iter` and `time_limit` must be set.
    random_state : int or None, default=None
        Seeds the candidate orders of the grow-shrink and the kicks; None draws
        a fresh seed.
    cache_mb : float or None, default=2048
        Memory budget of the cache of local scores, in MiB; None leaves it
        unbounded. Past it, every node drops its oldest quarter of scores. The
        search does not change, only how many families it scores again.
        The Gaussian BIC and BGe keep no such cache: like ``flopsearch``, they
        update the Cholesky factor of each family.
    polish : {"none", "xges"}, default="none"
        ``"xges"`` ends every local search with XGES from its network, as
        :func:`~causalbase.order.order_search` does, and compares and keeps the
        polished networks (the kicks then swap a topological order of the
        best one). ``"none"`` is FLOP as published. XGES has no time limit of
        its own, so a local search that ends past `time_limit` is dropped
        instead of polished.
    knowledge : Knowledge, optional
        What is known of the graph: every order and every network the search
        visits agrees with it.

    Returns
    -------
    SearchResult
        ``n_iter`` counts the kicks. ``info`` holds ``"order"`` (the best order),
        ``"parents"`` (the parent set of each node, as frozensets, consistent
        with that order), ``"restarts"`` (local searches run, ``n_iter + 1``)
        and ``"cache_evicted"`` (scores dropped to keep within `cache_mb`).

    Raises
    ------
    ValueError
        If neither limit is set, or an option is out of range.

    Examples
    --------
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.order import flop
    >>> from causalbase.scores import BDeuScore
    >>> flop(BDeuScore(load_asia().data), max_iter=2, random_state=0).n_iter
    2
    """
    check_count("max_iter", max_iter, allow_none=True)
    check_time_limit(time_limit)
    if cache_mb is not None:
        check_positive("cache_mb", cache_mb)
    if max_iter is None and time_limit is None:
        raise ValueError("set max_iter, time_limit or both, or the search never ends")
    if polish not in ("none", "xges"):
        raise ValueError(f"polish must be 'none' or 'xges', got {polish!r}")
    seed = resolve_seed(random_state)
    known = constraints_on(knowledge, score)
    start = start_order(score, initial_order, known)
    # FLOP counts local searches: the first one, then one per kick.
    max_restarts = None if max_iter is None else max_iter + 1
    n = len(start)
    ev: _Evaluator | _GaussianSearch
    # By exact type: a subclass may score its families in another way.
    if type(score) in (GaussianBICScore, BGeScore):
        ev = _GaussianSearch(score, known)  # type: ignore[arg-type]
    else:
        ev = _Evaluator(engine_of(score), n, seed, cache_mb, known)

    def local_search(order: list[int]) -> tuple[list[int], list[int], list[float]]:
        if isinstance(ev, _GaussianSearch):
            return ev.local_search(order, deadline)
        return _local_search(ev, order, deadline)

    rng = random.Random(seed + 1)
    k = max(1, round(math.log(n)))
    t0 = time.perf_counter()
    deadline = None if time_limit is None else t0 + time_limit

    def finish(
        perm: list[int], par: list[int], sc: list[float]
    ) -> tuple[list[int], list[frozenset[int]], float]:
        parents = [frozenset(_bits(m)) for m in par]
        network = None
        if polish != "none" or known is not None:
            network = DAG.from_edges(n, [(u, v) for v in range(n) for u in parents[v]])
        if network is None or (polish == "none" and known.satisfied_by(network)):  # type: ignore[union-attr]
            return perm, parents, sum(sc)
        if polish == "none":  # a required parent that the others determine was left out
            dag = known.impose(network)  # type: ignore[union-attr]
            value = value_of(score, dag)
        else:
            found = xges(score, initial_graph=network, knowledge=known)
            dag, value = found.dag, float(found.score)
        order = [int(v) for v in dag.topological_order()]
        if known is not None:
            order = known.order(order)
        return order, [frozenset(dag.parents(v)) for v in range(n)], value

    def late() -> bool:
        return polish != "none" and deadline is not None and time.perf_counter() >= deadline

    best_perm, best_par, best = finish(*local_search(list(start)))
    trace = [(time.perf_counter() - t0, 0, best)]
    restarts = 1
    while (max_restarts is None or restarts < max_restarts) and (
        deadline is None or time.perf_counter() < deadline
    ):
        perm = list(best_perm)
        for _ in range(k):
            i, j = rng.randrange(n), rng.randrange(n)
            perm[i], perm[j] = perm[j], perm[i]
        if known is not None:
            perm = known.order(perm)
        found = local_search(perm)
        restarts += 1
        if late():
            break
        perm, par, sc = finish(*found)
        if sc > best + EPS:
            best_perm, best_par, best = perm, par, sc
            trace.append((time.perf_counter() - t0, restarts - 1, best))
    parents = best_par
    dag = DAG.from_edges(n, [(u, v) for v in range(n) for u in parents[v]])
    info = {
        "order": list(best_perm),
        "parents": parents,
        "restarts": restarts,
        "cache_evicted": ev.evicted,
    }
    return SearchResult(dag, best, restarts - 1, trace, info, known)
