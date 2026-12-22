"""Compiled kernels of FLOP on the Gaussian scores.

The search is the one of :mod:`causalbase.order.flop`: a grow-shrink per node,
warm-started from its previous parents, and the reinsertion of every variable
at its best position. A family is scored from partial covariances instead of
being scored anew (see :mod:`causalbase.scores._gaussian_kernels` for the
notation). For a node ``y`` with parents ``P``, a :class:`Workspace` holds for
every variable ``x`` at once

* the pivot ``M_xx - M_xP M_PP^-1 M_Px``, what `P` leaves unexplained of ``x``;
* the cross term ``M_xy - M_xP M_PP^-1 M_Py``,

so that the residual of ``y`` with ``x`` as one more parent is
``s - cross_x^2 / pivot_x``. One more parent updates both with a row of the
Cholesky factor of ``M`` that starts with `P`, in one pass over the variables
that vectorises. Since every candidate is then known, the grow phase adds the
one of largest gain, and the shrink phase removes the parent whose removal
gains most, where ``flopsearch`` takes them in random order.

A variable whose pivot vanishes is a combination of the parents it would join.
It explains nothing more and is never added, even if it is a required parent: the
caller adds those at the end.

Between calls a family keeps only its parents and its own factor, in a slot of
:class:`Families`: enough to test one more parent with a triangular solve. A
slot has room for a fixed number of parents; a kernel that runs out of it
returns ``FULL`` before it has changed the order or any node's own family, and
the caller makes room and calls again.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from causalbase._numba import helper
from causalbase.knowledge import BEFORE, MAY, MUST
from causalbase.scores._gaussian_kernels import PIVOT

__all__ = [
    "FULL",
    "Families",
    "Model",
    "Workspace",
    "fit_all",
    "make_families",
    "make_room",
    "make_workspace",
    "reinsert",
]

FULL = -1.0
"""What a kernel returns when a family has no room for one more parent."""

EPS = 1e-9
"""Gains below this are rounding: score-equivalent moves tie, and rounding must not choose."""

# Columns of the values of a family.
RESIDUAL, LOG_DET, SCORE, LIMIT = 0, 1, 2, 3


class Models(NamedTuple):
    """A Gaussian score, as in :class:`~causalbase.scores._families.Scorer`."""

    M: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: float
    floor: np.ndarray
    which: np.ndarray
    codes: np.ndarray  # (n, n), uint8: Constraints.codes, or empty without knowledge


class Model(NamedTuple):
    """What scores one node: ``a[k] + b[k] log(max(s, floor[y])) + c log |M_PP|``."""

    M: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: float
    floor: np.ndarray
    codes: np.ndarray


class Families(NamedTuple):
    """Families with their factors, one per slot."""

    parents: np.ndarray  # (slot, position)
    size: np.ndarray  # (slot,)
    L: np.ndarray  # (slot, packed lower triangle by rows)
    w: np.ndarray  # (slot, position): L^-1 M_Py
    value: np.ndarray  # (slot, 4): residual, log determinant, score, limit


class Workspace(NamedTuple):
    """One family with its partial covariances with every variable."""

    parents: np.ndarray  # (position,)
    size: np.ndarray  # (1,)
    T: np.ndarray  # (position, variable): rows of the Cholesky factor of M, parents first
    pivot: np.ndarray  # (variable,)
    cross: np.ndarray  # (variable,)
    w: np.ndarray  # (position,)
    value: np.ndarray  # (4,)
    inverse: np.ndarray  # (position, position): scratch of the shrink phase


def make_families(slots: int, room: int) -> Families:
    """Return `slots` empty families with room for `room` parents each."""
    return Families(
        np.zeros((slots, room), dtype=np.int64),
        np.zeros(slots, dtype=np.int64),
        np.zeros((slots, room * (room + 1) // 2)),
        np.zeros((slots, room)),
        np.zeros((slots, 4)),
    )


def make_room(families: Families) -> Families:
    """Return the same families with room for twice as many parents."""
    slots, room = families.parents.shape
    wider = make_families(slots, 2 * room)
    wider.parents[:, :room] = families.parents
    wider.size[:] = families.size
    # Row i of a packed triangle starts at i (i + 1) / 2 whatever the room.
    wider.L[:, : families.L.shape[1]] = families.L
    wider.w[:, :room] = families.w
    wider.value[:] = families.value
    return wider


def make_workspace(n_vars: int, room: int) -> Workspace:
    """Return a workspace over `n_vars` variables for up to `room` parents."""
    return Workspace(
        np.zeros(room, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.zeros((room, n_vars)),
        np.zeros(n_vars),
        np.zeros(n_vars),
        np.zeros(room),
        np.zeros(4),
        np.zeros((room, room)),
    )


@helper
def _at(models: Models, y: int) -> Model:
    """Return what scores the node `y`."""
    i = models.which[y]
    return Model(models.M[i], models.a[i], models.b[i], models.c, models.floor, models.codes)


@helper
def _score(model: Model, y: int, k: int, residual: float, log_det: float) -> float:
    value = model.a[k] + model.b[k] * math.log(max(residual, model.floor[y]))
    if model.c != 0.0:
        value += model.c * log_det
    return value


@helper
def _settle(model: Model, value: np.ndarray, y: int, k: int) -> None:
    """Fill the score of a family of `k` parents from its residual and determinant, and its limit.

    The limit is a residual above which one more parent cannot improve the
    family. It spares the logarithm of nearly every candidate on a score
    without the determinant. Its margin is wider than the rounding of the
    score, which still decides whatever passes.
    """
    score = _score(model, y, k, value[RESIDUAL], value[LOG_DET])
    value[SCORE] = score
    if model.c != 0.0 or k + 1 >= model.a.shape[0] or model.b[k + 1] >= 0.0:
        value[LIMIT] = math.inf
    else:
        value[LIMIT] = math.exp((score - model.a[k + 1]) / model.b[k + 1]) * (1.0 + 1e-9)


@helper
def _clear(ws: Workspace, model: Model, y: int) -> None:
    """Make `ws` the family of `y` without parents."""
    M = model.M
    for x in range(M.shape[0]):
        ws.pivot[x] = M[x, x]
        ws.cross[x] = M[y, x]
    ws.size[0] = 0
    ws.value[RESIDUAL], ws.value[LOG_DET] = M[y, y], 0.0
    _settle(model, ws.value, y, 0)


@helper
def _push(ws: Workspace, model: Model, p: int) -> None:
    """Add the parent `p`, whose pivot must be positive, leaving the score to :func:`_settle`."""
    M, k = model.M, ws.size[0]
    n = M.shape[0]
    pivot = ws.pivot[p]
    root = math.sqrt(pivot)
    row = ws.T[k]
    source = M[p]
    for x in range(n):
        row[x] = source[x]
    for j in range(k):
        above = ws.T[j]
        factor = above[p]
        for x in range(n):
            row[x] -= factor * above[x]
    scale = 1.0 / root
    c = ws.cross[p] * scale
    pivots, cross = ws.pivot, ws.cross
    for x in range(n):
        row[x] *= scale
        pivots[x] -= row[x] * row[x]
        cross[x] -= row[x] * c
    ws.w[k] = c
    ws.parents[k] = p
    ws.size[0] = k + 1
    ws.value[RESIDUAL] -= c * c
    ws.value[LOG_DET] += math.log(pivot)


@helper
def _load(ws: Workspace, model: Model, fam: Families, y: int, without: int) -> None:
    """Make `ws` the family of `y` in its slot, less the parent `without` (-1 for none)."""
    _clear(ws, model, y)
    for i in range(fam.size[y]):
        p = fam.parents[y, i]
        if p != without:
            _push(ws, model, p)
    _settle(model, ws.value, y, ws.size[0])


@helper
def _store(ws: Workspace, fam: Families, slot: int) -> None:
    """Keep the family of `ws` in `slot`."""
    k = ws.size[0]
    fam.size[slot] = k
    at = 0
    for i in range(k):
        p = ws.parents[i]
        fam.parents[slot, i] = p
        fam.w[slot, i] = ws.w[i]
        for j in range(i + 1):
            fam.L[slot, at] = ws.T[j, p]
            at += 1
    for i in range(4):
        fam.value[slot, i] = ws.value[i]


@helper
def _copy(fam: Families, src: int, dst: int) -> None:
    k = fam.size[src]
    fam.size[dst] = k
    for i in range(k):
        fam.parents[dst, i] = fam.parents[src, i]
        fam.w[dst, i] = fam.w[src, i]
    for i in range(k * (k + 1) // 2):
        fam.L[dst, i] = fam.L[src, i]
    for i in range(4):
        fam.value[dst, i] = fam.value[src, i]


@helper
def _extended(
    model: Model, value: np.ndarray, y: int, k: int, scale: float, pivot: float, cross: float
) -> float:
    """Return the score of a family of `k` parents with one more, -inf if it does not improve.

    `pivot` and `cross` are the new parent's, and `scale` its variance.
    """
    if pivot <= PIVOT * scale:
        return -math.inf
    residual = value[RESIDUAL] - cross * cross / pivot
    if residual > value[LIMIT]:
        return -math.inf
    score = _score(model, y, k + 1, residual, value[LOG_DET] + math.log(pivot))
    return score if score > value[SCORE] else -math.inf


@helper
def _gains_from(model: Model, fam: Families, y: int, x: int, t: np.ndarray) -> bool:
    """Return whether the family of `y` in its slot takes `x`, by a triangular solve.

    It does if it improves, or if `x` is required.
    """
    M = model.M
    ruled = model.codes.shape[0] > 0
    if ruled and not model.codes[x, y] & MAY:
        return False
    k = fam.size[y]
    pivot, cross = M[x, x], M[x, y]
    row = M[x]
    at = 0
    for i in range(k):
        s = row[fam.parents[y, i]]
        for j in range(i):
            s -= fam.L[y, at + j] * t[j]
        s /= fam.L[y, at + i]
        at += i + 1
        t[i] = s
        pivot -= s * s
        cross -= s * fam.w[y, i]
    if ruled and model.codes[x, y] & MUST:
        return pivot > PIVOT * M[x, x]
    return _extended(model, fam.value[y], y, k, M[x, x], pivot, cross) > -math.inf


@helper
def _grow(ws: Workspace, model: Model, y: int, allowed: np.ndarray) -> bool:
    """Add the allowed parent of largest gain until none improves, after those required.

    A parent's own pivot is zero, so none is added twice. Returns False if
    there is no room for one more.
    """
    M, codes = model.M, model.codes
    n, room = allowed.shape[0], ws.parents.shape[0]
    ruled = codes.shape[0] > 0
    if ruled:
        for x in range(n):
            if allowed[x] and codes[x, y] & MUST and ws.pivot[x] > PIVOT * M[x, x]:
                if ws.size[0] == room:
                    return False
                _push(ws, model, x)
        _settle(model, ws.value, y, ws.size[0])
    while True:
        k = ws.size[0]
        if k + 1 >= n:
            return True
        best, best_x = -math.inf, np.int64(-1)
        if model.c == 0.0:
            # The largest gain is the largest fall of the residual.
            least = ws.value[RESIDUAL] - ws.value[LIMIT]
            for x in range(n):
                fall = ws.cross[x] * ws.cross[x]
                if allowed[x] and fall >= least * ws.pivot[x] and ws.pivot[x] > PIVOT * M[x, x]:
                    fall /= ws.pivot[x]
                    if fall > best and (not ruled or codes[x, y] & MAY):
                        best, best_x = fall, x
            if (
                best_x < 0
                or _extended(
                    model, ws.value, y, k, M[best_x, best_x], ws.pivot[best_x], ws.cross[best_x]
                )
                == -math.inf
            ):
                return True
        else:
            for x in range(n):
                if allowed[x] and (not ruled or codes[x, y] & MAY):
                    score = _extended(model, ws.value, y, k, M[x, x], ws.pivot[x], ws.cross[x])
                    if score > best:
                        best, best_x = score, x
            if best_x < 0:
                return True
        if k == room:
            return False
        _push(ws, model, best_x)
        _settle(model, ws.value, y, k + 1)


@helper
def _drop(ws: Workspace, model: Model, y: int, position: int) -> None:
    """Remove the parent at `position`, adding the others again."""
    k = ws.size[0]
    _clear(ws, model, y)
    for i in range(k):
        if i != position:
            # `_push` never writes past the parent it is given, so the rest are intact.
            _push(ws, model, ws.parents[i])
    _settle(model, ws.value, y, k - 1)


@helper
def _shrink(ws: Workspace, model: Model, y: int) -> None:
    """Remove the parent whose removal gains most until none improves, but for those required.

    With ``G = M_PP^-1`` and the coefficients ``beta = G M_Py``, removing the
    parent ``j`` raises the residual by ``beta_j^2 / G_jj`` and
    ``log |M_PP|`` by ``log G_jj``.
    """
    while ws.size[0] > 0:
        k = ws.size[0]
        inverse = ws.inverse
        for i in range(k):  # the inverse of the lower triangular factor
            p = ws.parents[i]
            d = ws.T[i, p]
            for j in range(i):
                s = 0.0
                for r in range(j, i):
                    s -= ws.T[r, p] * inverse[r, j]
                inverse[i, j] = s / d
            inverse[i, i] = 1.0 / d
        best, best_i = ws.value[SCORE], np.int64(-1)
        for i in range(k):
            if model.codes.shape[0] > 0 and model.codes[ws.parents[i], y] & MUST:
                continue
            g = beta = 0.0
            for r in range(i, k):
                g += inverse[r, i] * inverse[r, i]
                beta += inverse[r, i] * ws.w[r]
            score = _score(
                model, y, k - 1, ws.value[RESIDUAL] + beta * beta / g,
                ws.value[LOG_DET] + math.log(g),
            )  # fmt: skip
            if score > best:
                best, best_i = score, i
        if best_i < 0:
            return
        _drop(ws, model, y, best_i)


@helper
def _find(parents: np.ndarray, size: int, x: int) -> int:
    """Return the position of `x` among the first `size` of `parents`, or -1."""
    for i in range(size):
        if parents[i] == x:
            return i
    return -1


@njit(cache=True, nogil=True)
def fit_all(
    models: Models, fam: Families, ws: Workspace, _other: Workspace, perm: np.ndarray
) -> float:
    """Fit every node, from no parents, among those before it in `perm`.

    Returns 0, or ``FULL``.
    """
    allowed = np.zeros(perm.shape[0], dtype=np.bool_)
    for v in perm:
        model = _at(models, v)
        _clear(ws, model, v)
        if not _grow(ws, model, v, allowed):
            return FULL
        _shrink(ws, model, v)
        _store(ws, fam, v)
        allowed[v] = True
    return 0.0


@njit(cache=True, nogil=True)
def reinsert(
    models: Models, fam: Families, moving: Workspace, other: Workspace, perm: np.ndarray, v: int
) -> float:
    """Move `v` to the position of `perm` that scores best.

    Slots ``0..n-1`` hold the families of the nodes for `perm`; the slots
    after them are scratch: one for `v` at the best position so far, and one
    per position for the node `v` passes there. Returns the improvement, 0 if
    `v` stays, or ``FULL``, with nothing moved.
    """
    n, room = perm.shape[0], fam.parents.shape[1]
    model = its = _at(models, v)
    several = models.M.shape[0] > 1
    codes = model.codes
    ruled = codes.shape[0] > 0
    at_best, passed = n, n + 1
    allowed = np.zeros(n, dtype=np.bool_)
    t = np.empty(room)
    # Whether the node at each position changes when `v` passes it.
    touched = np.zeros(n, dtype=np.bool_)
    start = 0
    while perm[start] != v:
        allowed[perm[start]] = True
        start += 1
    best, best_pos = 0.0, start

    # Towards the front: `v` loses each node it passes, which may gain `v`.
    _load(moving, model, fam, v, np.int64(-1))
    diff = 0.0
    for pos in range(start - 1, -1, -1):
        z = perm[pos]
        if ruled and codes[z, v] & BEFORE:
            break
        allowed[z] = False
        held = _find(moving.parents, moving.size[0], z)
        if held >= 0:
            before = moving.value[SCORE]
            _drop(moving, model, v, held)
            if not _grow(moving, model, v, allowed):
                return FULL
            _shrink(moving, model, v)
            diff += moving.value[SCORE] - before
        if several:
            its = _at(models, z)
        if _gains_from(its, fam, z, v, t):
            if fam.size[z] == room:
                return FULL
            _load(other, its, fam, z, np.int64(-1))
            _push(other, its, v)
            _settle(its, other.value, z, other.size[0])
            allowed[v] = True
            fits = _grow(other, its, z, allowed)
            allowed[v] = False
            if not fits:
                return FULL
            _shrink(other, its, z)
            _store(other, fam, passed + pos)
            touched[pos] = True
            diff += other.value[SCORE] - fam.value[z, SCORE]
        if diff > best + EPS:
            best, best_pos = diff, pos
            _store(moving, fam, at_best)

    # Towards the back: `v` may gain each node it passes, which loses `v`.
    for pos in range(start):
        allowed[perm[pos]] = True
    _load(moving, model, fam, v, np.int64(-1))
    diff = 0.0
    for pos in range(start + 1, n):
        z = perm[pos]
        if ruled and codes[v, z] & BEFORE:
            break
        gain = _extended(
            model, moving.value, v, moving.size[0], model.M[z, z], moving.pivot[z], moving.cross[z]
        )
        takes = gain > -math.inf
        if ruled and codes[z, v] & MUST:
            takes = moving.pivot[z] > PIVOT * model.M[z, z]
        elif ruled and not codes[z, v] & MAY:
            takes = False
        if takes:
            if moving.size[0] == room:
                return FULL
            before = moving.value[SCORE]
            _push(moving, model, z)
            _settle(model, moving.value, v, moving.size[0])
            if not _grow(moving, model, v, allowed):
                return FULL
            _shrink(moving, model, v)
            diff += moving.value[SCORE] - before
        if _find(fam.parents[z], fam.size[z], v) >= 0:
            if several:
                its = _at(models, z)
            _load(other, its, fam, z, v)
            if not _grow(other, its, z, allowed):
                return FULL
            _shrink(other, its, z)
            _store(other, fam, passed + pos)
            touched[pos] = True
            diff += other.value[SCORE] - fam.value[z, SCORE]
        allowed[z] = True
        if diff > best + EPS:
            best, best_pos = diff, pos
            _store(moving, fam, at_best)

    if best_pos == start:
        return 0.0
    _copy(fam, at_best, v)
    step = 1 if best_pos > start else -1
    pos = start
    while pos != best_pos:
        pos += step
        z = perm[pos]
        if touched[pos]:
            _copy(fam, passed + pos, z)
        perm[pos - step] = z
    perm[best_pos] = v
    return best
