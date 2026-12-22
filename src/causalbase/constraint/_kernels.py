"""Compiled kernels behind the conditional independence tests and the skeleton search.

A level of the skeleton search tests each ordered pair ``(x, y)`` of adjacent
variables given every subset of a fixed size of the other neighbours of
``x``. :func:`fisher_level` and :func:`discrete_level` run a whole level in one
call, one pair per task over numba's threads, and write each pair's outcome to
its own row, so the result depends neither on the number of threads nor on
their scheduling.

The subsets of a pair are visited in lexicographic order, in which
consecutive subsets share a prefix. What the prefix determines is kept and
only the rest recomputed: the rows of the Cholesky factor of the correlation
block for Fisher's z, and the configuration index of every row for the
discrete tests. A pair is tested from both ends, and from its upper end a
subset of neighbours of the lower end is skipped: the lower end tests it, and
its outcome counts for the pair whichever end found it.

The p-values of the chi-square family come from the regularised upper
incomplete gamma function, computed here (series or continued fraction, as in
Numerical Recipes) because SciPy's cannot be called from numba.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from causalbase._numba import helper

__all__ = [
    "chi2_sf",
    "discrete_level",
    "discrete_level_parallel",
    "discrete_pair",
    "discrete_statistic",
    "fisher_level",
    "fisher_level_parallel",
    "fisher_pair",
    "fisher_statistic",
]

PIVOT = 1e-12
"""A pivot below this fraction of its diagonal entry marks a linearly dependent variable."""

_EPS = 1e-15
_TINY = 1e-300
_MAX_INDEX = 1 << 62
"""Configuration indices stay below this, so that they never overflow an int64."""
_REMAP_LIMIT = 1 << 22
"""Most configurations relabelled through a lookup table; more are relabelled by sorting."""


# ----------------------------------------------------------------- p-values


@njit(cache=True, nogil=True)
def _gamma_q(a: float, x: float) -> float:
    """Return the regularised upper incomplete gamma function ``Q(a, x)``."""
    if x <= 0.0:
        return 1.0
    log_prefix = -x + a * math.log(x) - math.lgamma(a)
    max_iter = 10000 + int(10.0 * math.sqrt(a))
    if x < a + 1.0:
        # Series for P(a, x), then Q = 1 - P.
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(max_iter):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * _EPS:
                break
        return max(0.0, 1.0 - total * math.exp(log_prefix))
    # Continued fraction for Q(a, x), by the modified Lentz method.
    b = x + 1.0 - a
    c = 1.0 / _TINY
    d = 1.0 / b
    h = d
    for i in range(1, max_iter):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + an / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return min(1.0, math.exp(log_prefix) * h)


@njit(cache=True, nogil=True)
def chi2_sf(statistic: float, dof: float) -> float:
    """Return the survival function of a chi-square distribution with `dof` degrees of freedom."""
    return _gamma_q(0.5 * dof, 0.5 * statistic)


@njit(cache=True, nogil=True)
def _next_subset(idx: np.ndarray, m: int) -> int:
    """Advance `idx` to the next subset of ``range(m)`` in lexicographic order.

    Returns the first position that changed, or -1 after the last subset.
    """
    d = idx.shape[0]
    i = d - 1
    while i >= 0 and idx[i] == m - d + i:
        i -= 1
    if i < 0:
        return -1
    idx[i] += 1
    for j in range(i + 1, d):
        idx[j] = idx[j - 1] + 1
    return i


@njit(cache=True, nogil=True)
def _skipped(cond: np.ndarray, skip: np.ndarray) -> bool:
    """Return whether `cond` is to be skipped: `skip` is given and marks all of it."""
    if skip.shape[0] == 0:
        return False
    for v in cond:  # noqa: SIM110 - an explicit loop, which numba compiles to an early exit
        if not skip[v]:
            return False
    return True


@njit(cache=True, nogil=True)
def _candidates(nbr: np.ndarray, deg: np.ndarray, x: int, y: int) -> np.ndarray:
    """Return the neighbours of `x` but `y`, in the order of ``nbr[x]``.

    Under knowledge `y` need not be one, if it cannot be a parent of `x`.
    """
    cand = np.empty(deg[x], np.int64)
    j = 0
    for i in range(deg[x]):
        v = nbr[x, i]
        if v != y:
            cand[j] = v
            j += 1
    return cand[:j]


# ---------------------------------------------------------------- Fisher's z


@njit(cache=True, nogil=True)
def _fisher_rows(
    R: np.ndarray,
    x: int,
    y: int,
    cond: np.ndarray,
    start: int,
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> None:
    """Recompute rows ``start..`` of the factor of ``R[cond, cond]`` and of its solves for x and y.

    Rows before `start` belong to a prefix of `cond` that has not changed. A
    variable whose pivot falls below ``PIVOT`` of its diagonal is one the
    variables before it determine: its row stays zero, as if it were dropped.
    """
    k = cond.shape[0]
    for i in range(start, k):
        ci = cond[i]
        for j in range(i):
            if L[j, j] > 0.0:
                s = R[ci, cond[j]]
                for t in range(j):
                    s -= L[i, t] * L[j, t]
                L[i, j] = s / L[j, j]
            else:
                L[i, j] = 0.0
        s = R[ci, ci]
        for t in range(i):
            s -= L[i, t] * L[i, t]
        if s > PIVOT * R[ci, ci]:
            L[i, i] = math.sqrt(s)
            sa = R[ci, x]
            sb = R[ci, y]
            for t in range(i):
                sa -= L[i, t] * a[t]
                sb -= L[i, t] * b[t]
            a[i] = sa / L[i, i]
            b[i] = sb / L[i, i]
        else:
            L[i, i] = 0.0
            for t in range(i):
                L[i, t] = 0.0
            a[i] = 0.0
            b[i] = 0.0


@njit(cache=True, nogil=True)
def _fisher_z(
    R: np.ndarray, n_rows: int, x: int, y: int, L: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple:
    """Return ``(z, p)`` from the factor of the conditioning set; see :func:`fisher_statistic`."""
    cxx = R[x, x]
    cyy = R[y, y]
    cxy = R[x, y]
    rank = 0
    for i in range(a.shape[0]):
        cxx -= a[i] * a[i]
        cyy -= b[i] * b[i]
        cxy -= a[i] * b[i]
        if L[i, i] > 0.0:
            rank += 1
    n_eff = n_rows - rank - 3
    if n_eff <= 0 or cxx <= PIVOT * R[x, x] or cyy <= PIVOT * R[y, y]:
        return 0.0, 1.0
    r = cxy / math.sqrt(cxx * cyy)
    bound = 1.0 - 2.220446049250313e-16
    r = min(bound, max(-bound, r))
    z = math.sqrt(n_eff) * 0.5 * math.log((1.0 + r) / (1.0 - r))
    return z, math.erfc(abs(z) / math.sqrt(2.0))


@njit(cache=True, nogil=True)
def fisher_statistic(R: np.ndarray, n_rows: int, x: int, y: int, cond: np.ndarray) -> tuple:
    """Return ``(z, p)``: Fisher's z statistic of the partial correlation and its p-value.

    The partial correlation of `x` and `y` given `cond` comes from the
    correlation matrix `R`. ``z = sqrt(n - |cond| - 3) * atanh(r)``, two-sided
    against the standard normal, where ``|cond|`` counts the conditioning
    variables that the others do not determine. With ``n - |cond| - 3 <= 0``,
    or with `x` or `y` determined by `cond`, the data cannot reject
    independence: ``(0, 1)``.
    """
    lo, hi = min(x, y), max(x, y)
    k = cond.shape[0]
    L = np.zeros((k, k))
    a = np.zeros(k)
    b = np.zeros(k)
    _fisher_rows(R, lo, hi, cond, 0, L, a, b)
    return _fisher_z(R, n_rows, lo, hi, L, a, b)


@njit(cache=True, nogil=True)
def fisher_pair(
    R: np.ndarray,
    n_rows: int,
    x: int,
    y: int,
    cand: np.ndarray,
    depth: int,
    alpha: float,
    used: np.ndarray,
    first: np.ndarray,
    skip: np.ndarray,
) -> tuple:
    """Test ``x _||_ y | S`` for every `depth`-subset ``S`` of `cand`, in lexicographic order.

    Subsets of the variables marked in `skip` are left out (none, when `skip`
    is empty). Marks in `used`
    the positions of `cand` that belong to some ``S`` with a p-value above
    `alpha`, and writes the first such ``S`` to `first`. Returns whether there
    was one, and the number of tests run.
    """
    m = cand.shape[0]
    if depth > m:
        return False, 0
    lo, hi = min(x, y), max(x, y)
    idx = np.arange(depth)
    cond = np.empty(depth, np.int64)
    L = np.zeros((depth, depth))
    a = np.zeros(depth)
    b = np.zeros(depth)
    found = False
    n_tests = 0
    start = 0
    valid = 0  # rows of the factor that belong to the current subset
    while True:
        for i in range(start, depth):
            cond[i] = cand[idx[i]]
        valid = min(valid, start)
        if not _skipped(cond, skip):
            _fisher_rows(R, lo, hi, cond, valid, L, a, b)
            valid = depth
            _, p = _fisher_z(R, n_rows, lo, hi, L, a, b)
            n_tests += 1
            if p > alpha:
                if not found:
                    first[:depth] = cond
                    found = True
                for i in range(depth):
                    used[idx[i]] = True
        start = _next_subset(idx, m)
        if start < 0:
            return found, n_tests


@helper
def _fisher_pairs(
    R: np.ndarray,
    n_rows: int,
    adj: np.ndarray,
    nbr: np.ndarray,
    deg: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    depth: int,
    alpha: float,
    found: np.ndarray,
    first: np.ndarray,
    used: np.ndarray,
    n_tests: np.ndarray,
    start: int,
    stop: int,
) -> None:
    """Run :func:`fisher_level` for the pairs from `start` to `stop`."""
    nothing = np.zeros(0, np.bool_)
    for t in range(start, stop):
        x, y = xs[t], ys[t]
        cand = _candidates(nbr, deg, x, y)
        skip = adj[y] if x > y else nothing
        f, k = fisher_pair(R, n_rows, x, y, cand, depth, alpha, used[t], first[t], skip)
        found[t] = f
        n_tests[t] = k


@njit(cache=True, nogil=True)
def fisher_level(
    R: np.ndarray,
    n_rows: int,
    adj: np.ndarray,
    nbr: np.ndarray,
    deg: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    depth: int,
    alpha: float,
    found: np.ndarray,
    first: np.ndarray,
    used: np.ndarray,
    n_tests: np.ndarray,
) -> None:
    """Run :func:`fisher_pair` for every pair ``(xs[t], ys[t])``, into row ``t`` of the outputs.

    The candidates of a pair are the neighbours of ``xs[t]`` in `nbr` but
    ``ys[t]``, and ``used[t]`` refers to their positions. `adj` is the
    adjacency of the level, from which the upper end of a pair skips the
    subsets the lower end tests.
    """
    _fisher_pairs(
        R, n_rows, adj, nbr, deg, xs, ys, depth, alpha, found, first, used, n_tests, 0, xs.shape[0]
    )


@njit(cache=True, nogil=True, parallel=True)
def fisher_level_parallel(
    R: np.ndarray,
    n_rows: int,
    adj: np.ndarray,
    nbr: np.ndarray,
    deg: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    depth: int,
    alpha: float,
    found: np.ndarray,
    first: np.ndarray,
    used: np.ndarray,
    n_tests: np.ndarray,
) -> None:
    """Do as :func:`fisher_level`, over as many threads as numba is set to."""
    for t in prange(xs.shape[0]):
        _fisher_pairs(
            R, n_rows, adj, nbr, deg, xs, ys, depth, alpha, found, first, used, n_tests, t, t + 1
        )


# ------------------------------------------------- chi-square and the G-test


@njit(cache=True, nogil=True)
def _stratum(table: np.ndarray, base: int, cx: int, cy: int, g_square: bool) -> tuple:
    """Return the statistic and degrees of freedom of the ``cx x cy`` counts at ``table[base:]``."""
    rows = np.zeros(cx)
    cols = np.zeros(cy)
    total = 0.0
    for i in range(cx):
        for j in range(cy):
            o = table[base + i * cy + j]
            rows[i] += o
            cols[j] += o
        total += rows[i]
    if total == 0.0:
        return 0.0, 0
    n_rows = 0
    n_cols = 0
    for i in range(cx):
        if rows[i] > 0.0:
            n_rows += 1
    for j in range(cy):
        if cols[j] > 0.0:
            n_cols += 1
    stat = 0.0
    for i in range(cx):
        if rows[i] == 0.0:
            continue
        for j in range(cy):
            if cols[j] == 0.0:
                continue
            e = rows[i] * cols[j] / total
            o = float(table[base + i * cy + j])
            if g_square:
                if o > 0.0:
                    stat += 2.0 * o * math.log(o / e)
            else:
                stat += (o - e) * (o - e) / e
    return stat, (n_rows - 1) * (n_cols - 1)


@njit(cache=True, nogil=True)
def _grouped_strata(
    lab: np.ndarray, k: int, xy: np.ndarray, cx: int, cy: int, g_square: bool
) -> tuple:
    """Return the statistic and degrees of freedom, visiting only the cells that occur.

    Row ``r`` is in stratum ``lab[r]``, one of `k`, and cell ``xy[r]``. The
    rows are grouped by stratum with a counting sort, and each stratum counted
    into a scratch table that is cleared only where it was touched, so the
    work is proportional to the rows, however many cells the tables have.
    Pearson's statistic is ``sum O^2 / E - N`` over the cells that occur,
    since the expected counts of a stratum add up to its size, and the G
    statistic has no term for an empty cell.
    """
    n = xy.shape[0]
    start = np.zeros(k + 1, np.int64)
    for r in range(n):
        start[lab[r] + 1] += 1
    for s in range(k):
        start[s + 1] += start[s]
    fill = start[:k].copy()
    order = np.empty(n, np.int64)
    for r in range(n):
        order[fill[lab[r]]] = r
        fill[lab[r]] += 1
    scratch = np.zeros(cx * cy, np.int64)
    touched = np.empty(min(n, cx * cy), np.int64)
    rows = np.zeros(cx)
    cols = np.zeros(cy)
    stat = 0.0
    dof = 0
    for s in range(k):
        a, b = start[s], start[s + 1]
        if a == b:
            continue
        n_cells = 0
        n_rows = 0
        n_cols = 0
        for t in range(a, b):
            cell = xy[order[t]]
            if scratch[cell] == 0:
                touched[n_cells] = cell
                n_cells += 1
            scratch[cell] += 1
            i, j = cell // cy, cell % cy
            if rows[i] == 0.0:
                n_rows += 1
            if cols[j] == 0.0:
                n_cols += 1
            rows[i] += 1.0
            cols[j] += 1.0
        total = float(b - a)
        part = 0.0
        for u in range(n_cells):
            cell = touched[u]
            o = float(scratch[cell])
            e = rows[cell // cy] * cols[cell % cy] / total
            part += 2.0 * o * math.log(o / e) if g_square else o * o / e
        stat += part if g_square else part - total
        dof += (n_rows - 1) * (n_cols - 1)
        for u in range(n_cells):
            cell = touched[u]
            scratch[cell] = 0
            rows[cell // cy] = 0.0
            cols[cell % cy] = 0.0
    return max(stat, 0.0), dof


@njit(cache=True, nogil=True)
def _relabel_by_sorting(ids: np.ndarray, labels: np.ndarray) -> int:
    """Write to `labels` the rank of each row's id among the distinct ids; return their number."""
    n = ids.shape[0]
    if n == 0:
        return 1
    order = np.argsort(ids, kind="mergesort")
    label = 0
    previous = ids[order[0]]
    for i in range(n):
        value = ids[order[i]]
        if value != previous:
            label += 1
            previous = value
        labels[order[i]] = label
    return label + 1


@njit(cache=True, nogil=True)
def _overflow_ids(data: np.ndarray, card: np.ndarray, cond: np.ndarray) -> tuple:
    """Return the configuration of `cond` of every row, and how many there are, without overflow."""
    n = data.shape[0]
    ids = np.zeros(n, np.int64)
    labels = np.empty(n, np.int64)
    n_cfg = 1
    for v in cond:
        c = card[v]
        if n_cfg > _MAX_INDEX // c:
            n_cfg = _relabel_by_sorting(ids, labels)
            ids[:] = labels
        for r in range(n):
            ids[r] = ids[r] * c + data[r, v]
        n_cfg *= c
    return ids, n_cfg


@njit(cache=True, nogil=True)
def _count_and_test(
    xy: np.ndarray,
    cx: int,
    cy: int,
    ids: np.ndarray,
    n_cfg: int,
    g_square: bool,
    labels: np.ndarray,
    seen: np.ndarray,
    slot: np.ndarray,
    stamp: int,
    table: np.ndarray,
) -> tuple:
    """Count and test one conditioning set whose configuration of each row is in `ids`.

    ``xy[r]`` is ``x * cy + y`` of row ``r``. When the table over all
    ``n_cfg`` configurations is small, it is indexed by them directly;
    otherwise the configurations that occur are first numbered ``0..k-1``,
    through the lookup table `seen`/`slot` (marked with `stamp`, so it never
    needs clearing) when they fit in it, by sorting when they do not. A table
    still much larger than the data, as with variables of many levels, is
    never built: only the cells that occur are visited (:func:`_grouped_strata`).

    Returns ``(statistic, dof, p, seen, slot, table)``; the buffers may have
    been reallocated.
    """
    n = xy.shape[0]
    cxy = cx * cy
    if n_cfg * cxy <= 4 * n + 4096:
        lab = ids
        k = n_cfg
    elif n_cfg <= _REMAP_LIMIT:
        if seen.shape[0] < n_cfg:
            size = min(max(n_cfg, 2 * seen.shape[0]), _REMAP_LIMIT)
            seen = np.zeros(size, np.int64)
            slot = np.empty(size, np.int64)
        k = 0
        for r in range(n):
            i = ids[r]
            if seen[i] != stamp:
                seen[i] = stamp
                slot[i] = k
                k += 1
            labels[r] = slot[i]
        lab = labels
    else:
        k = _relabel_by_sorting(ids, labels)
        lab = labels
    size = k * cxy
    if size > 4 * n + 4096:
        stat, dof = _grouped_strata(lab, k, xy, cx, cy, g_square)
    else:
        if table.shape[0] < size:
            table = np.zeros(max(size, 2 * table.shape[0]), np.int32)
        else:
            table[:size] = 0
        for r in range(n):
            table[lab[r] * cxy + xy[r]] += 1
        stat = 0.0
        dof = 0
        for s in range(k):
            st, df = _stratum(table, s * cxy, cx, cy, g_square)
            stat += st
            dof += df
    p = 1.0 if dof == 0 else chi2_sf(stat, float(dof))
    return stat, dof, p, seen, slot, table


@njit(cache=True, nogil=True)
def _xy_codes(data: np.ndarray, x: int, y: int, cy: int) -> np.ndarray:
    n = data.shape[0]
    xy = np.empty(n, np.int64)
    for r in range(n):
        xy[r] = data[r, x] * cy + data[r, y]
    return xy


@njit(cache=True, nogil=True)
def discrete_statistic(
    data: np.ndarray, card: np.ndarray, x: int, y: int, cond: np.ndarray, g_square: bool
) -> tuple:
    """Return ``(statistic, dof, p)`` of Pearson's chi-square or the G-test of ``x _||_ y | cond``.

    The statistic is summed over the configurations of `cond` that occur in
    the data. Each contributes ``(r - 1)(c - 1)`` degrees of freedom, with
    ``r`` and ``c`` the levels of `x` and `y` seen in it, since a level that
    does not occur fixes its whole row or column of expected counts at zero.
    With no degrees of freedom left the data cannot reject independence, and
    the p-value is 1.
    """
    lo, hi = min(x, y), max(x, y)
    n = data.shape[0]
    cx, cy = card[lo], card[hi]
    xy = _xy_codes(data, lo, hi, cy)
    ids, n_cfg = _overflow_ids(data, card, cond)
    stat, dof, p, _, _, _ = _count_and_test(
        xy,
        cx,
        cy,
        ids,
        n_cfg,
        g_square,
        np.empty(n, np.int64),
        np.zeros(0, np.int64),
        np.zeros(0, np.int64),
        1,
        np.zeros(0, np.int32),
    )
    return stat, dof, p


@njit(cache=True, nogil=True)
def discrete_pair(
    data: np.ndarray,
    card: np.ndarray,
    x: int,
    y: int,
    cand: np.ndarray,
    depth: int,
    alpha: float,
    g_square: bool,
    used: np.ndarray,
    first: np.ndarray,
    skip: np.ndarray,
) -> tuple:
    """Do what :func:`fisher_pair` does, with the chi-square or the G-test."""
    m = cand.shape[0]
    if depth > m:
        return False, 0
    n = data.shape[0]
    lo, hi = min(x, y), max(x, y)
    cx, cy = card[lo], card[hi]
    # The buffers over the rows are made at the first test, which the upper end
    # of a pair may never run.
    ready = False
    xy = np.empty(0, np.int64)
    # prefix[i] is the configuration index of the first i conditioning variables,
    # and size[i] how many configurations they have (-1 past an overflow).
    prefix = np.zeros((0, 0), np.int64)
    size = np.ones(depth + 1, np.int64)
    labels = np.empty(0, np.int64)
    seen = np.zeros(0, np.int64)
    slot = np.zeros(0, np.int64)
    table = np.zeros(0, np.int32)
    idx = np.arange(depth)
    cond = np.empty(depth, np.int64)
    found = False
    n_tests = 0
    start = 0
    valid = 0  # prefixes that belong to the current subset
    while True:
        for i in range(start, depth):
            cond[i] = cand[idx[i]]
        valid = min(valid, start)
        if not _skipped(cond, skip):
            if not ready:
                ready = True
                xy = _xy_codes(data, lo, hi, cy)
                prefix = np.zeros((depth + 1, n), np.int64)
                labels = np.empty(n, np.int64)
            for i in range(valid, depth):
                v = cond[i]
                c = card[v]
                if size[i] < 0 or size[i] > _MAX_INDEX // c:
                    size[i + 1] = -1
                else:
                    size[i + 1] = size[i] * c
                    for r in range(n):
                        prefix[i + 1, r] = prefix[i, r] * c + data[r, v]
            valid = depth
            if size[depth] >= 0:
                ids = prefix[depth]
                n_cfg = size[depth]
            else:
                ids, n_cfg = _overflow_ids(data, card, cond)
            n_tests += 1
            _, _, p, seen, slot, table = _count_and_test(
                xy, cx, cy, ids, n_cfg, g_square, labels, seen, slot, n_tests, table
            )
            if p > alpha:
                if not found:
                    first[:depth] = cond
                    found = True
                for i in range(depth):
                    used[idx[i]] = True
        start = _next_subset(idx, m)
        if start < 0:
            return found, n_tests


@helper
def _discrete_pairs(
    data: np.ndarray,
    card: np.ndarray,
    g_square: bool,
    adj: np.ndarray,
    nbr: np.ndarray,
    deg: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    depth: int,
    alpha: float,
    found: np.ndarray,
    first: np.ndarray,
    used: np.ndarray,
    n_tests: np.ndarray,
    start: int,
    stop: int,
) -> None:
    """Run :func:`discrete_level` for the pairs from `start` to `stop`."""
    nothing = np.zeros(0, np.bool_)
    for t in range(start, stop):
        x, y = xs[t], ys[t]
        cand = _candidates(nbr, deg, x, y)
        skip = adj[y] if x > y else nothing
        f, k = discrete_pair(
            data, card, x, y, cand, depth, alpha, g_square, used[t], first[t], skip
        )
        found[t] = f
        n_tests[t] = k


@njit(cache=True, nogil=True)
def discrete_level(
    data: np.ndarray,
    card: np.ndarray,
    g_square: bool,
    adj: np.ndarray,
    nbr: np.ndarray,
    deg: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    depth: int,
    alpha: float,
    found: np.ndarray,
    first: np.ndarray,
    used: np.ndarray,
    n_tests: np.ndarray,
) -> None:
    """Run :func:`discrete_pair` for every pair ``(xs[t], ys[t])``, as :func:`fisher_level` does."""
    _discrete_pairs(
        data,
        card,
        g_square,
        adj,
        nbr,
        deg,
        xs,
        ys,
        depth,
        alpha,
        found,
        first,
        used,
        n_tests,
        0,
        xs.shape[0],
    )


@njit(cache=True, nogil=True, parallel=True)
def discrete_level_parallel(
    data: np.ndarray,
    card: np.ndarray,
    g_square: bool,
    adj: np.ndarray,
    nbr: np.ndarray,
    deg: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    depth: int,
    alpha: float,
    found: np.ndarray,
    first: np.ndarray,
    used: np.ndarray,
    n_tests: np.ndarray,
) -> None:
    """Do as :func:`discrete_level`, over as many threads as numba is set to."""
    for t in prange(xs.shape[0]):
        _discrete_pairs(
            data,
            card,
            g_square,
            adj,
            nbr,
            deg,
            xs,
            ys,
            depth,
            alpha,
            found,
            first,
            used,
            n_tests,
            t,
            t + 1,
        )
