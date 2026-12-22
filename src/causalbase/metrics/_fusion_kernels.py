"""Compiled routines for the fusion of DAGs.

`common_sinks`, `topological` and the ``wide_`` routines take adjacency
matrices or the parent and child lists of `lists`, for any number of variables.
The others work on bit masks held in ``int64``, so they take at most `MAX_BITS`
variables: a DAG is three arrays, ``pa[v]``, ``ch[v]`` and ``anc[v]`` (`v` and
its ancestors), and several DAGs are the same arrays stacked along a first axis.

The parents of `y` in the minimal I-map of a DAG for an order are the
predecessors of `y` joined to it, in the moral graph of the ancestral set of
`y` and its predecessors, by a path whose inner nodes are not predecessors.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from causalbase.graph._kernels import cpdag_of_dag

__all__ = [
    "MAX_BITS",
    "boundary",
    "common_sinks",
    "fusion_cost",
    "insertion",
    "lists",
    "lowest_bit",
    "masks",
    "popcount",
    "search",
    "separated",
    "topological",
    "wide_fusion",
    "wide_insertion",
]

MAX_BITS = 62

_DEBRUIJN = 0x03F79D71B4CB0A89
_INDEX = np.zeros(64, dtype=np.int64)
for _i in range(64):
    _INDEX[(((1 << _i) * _DEBRUIJN) % 2**64) >> 58] = _i


@njit(cache=True)
def lowest_bit(x: int) -> int:
    """Return the index of the lowest set bit of the non-zero mask `x`."""
    low = np.uint64(x & -x)
    return _INDEX[np.int64((low * np.uint64(_DEBRUIJN)) >> np.uint64(58))]


@njit(cache=True)
def popcount(x: int) -> int:
    """Return the number of set bits of the non-negative mask `x`."""
    count = 0
    while x != 0:
        x &= x - 1
        count += 1
    return count


@njit(cache=True)
def masks(adj: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the parent, child and ancestor-or-self masks of the DAG `adj`."""
    n = adj.shape[0]
    pa = np.zeros(n, dtype=np.int64)
    ch = np.zeros(n, dtype=np.int64)
    for u in range(n):
        for v in range(n):
            if adj[u, v]:
                pa[v] |= 1 << u
                ch[u] |= 1 << v
    anc = np.zeros(n, dtype=np.int64)
    for v in range(n):
        anc[v] = pa[v] | (1 << v)
    changed = True
    while changed:
        changed = False
        for v in range(n):
            new = anc[v]
            x = anc[v]
            while x != 0:
                low = x & -x
                new |= anc[lowest_bit(low)]
                x ^= low
            if new != anc[v]:
                anc[v] = new
                changed = True
    return pa, ch, anc


@njit(cache=True)
def boundary(pa: np.ndarray, ch: np.ndarray, anc: np.ndarray, y: int, prefix: int) -> int:
    """Return the parents of `y` in the minimal I-map, given the mask of its predecessors."""
    closed = prefix | (1 << y)
    ancestral = anc[y]
    x = prefix
    while x != 0:
        low = x & -x
        ancestral |= anc[lowest_bit(low)]
        x ^= low
    out = 0
    visited = 1 << y
    todo = 1 << y
    while todo != 0:
        low = todo & -todo
        v = lowest_bit(low)
        todo ^= low
        inside = ch[v] & ancestral
        near = pa[v] | inside
        while inside != 0:
            low = inside & -inside
            near |= pa[lowest_bit(low)]
            inside ^= low
        out |= near & prefix
        new = near & ~closed & ~visited
        visited |= new
        todo |= new
    return out


@njit(cache=True)
def _cost(pas: np.ndarray, chs: np.ndarray, ancs: np.ndarray, y: int, prefix: int) -> int:
    """Return the number of parents of `y` in the fusion, given its predecessors."""
    union = 0
    for i in range(pas.shape[0]):
        union |= boundary(pas[i], chs[i], ancs[i], y, prefix)
    return popcount(union)


@njit(cache=True)
def fusion_cost(pas: np.ndarray, chs: np.ndarray, ancs: np.ndarray, order: np.ndarray) -> int:
    """Return the number of arcs of the fusion of the DAGs for `order`."""
    total = 0
    prefix = 0
    for y in order:
        total += _cost(pas, chs, ancs, y, prefix)
        prefix |= 1 << y
    return total


@njit(cache=True)
def insertion(pas: np.ndarray, chs: np.ndarray, ancs: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Return a local optimum of the fusion size under moves of one variable to another position."""
    m = start.shape[0]
    s = start.copy()
    pre = np.zeros(m, dtype=np.int64)
    hv = np.zeros(m, dtype=np.int64)
    improved = True
    while improved:
        improved = False
        for var in range(m):
            prefix = 0
            p = -1
            for i in range(m):
                pre[i] = prefix
                hv[i] = _cost(pas, chs, ancs, s[i], prefix)
                if s[i] == var:
                    p = i
                prefix |= 1 << s[i]
            bit = 1 << var
            best_delta = 0
            best_q = p
            mine = pre[p]
            delta = 0
            for q in range(p - 1, -1, -1):  # var jumps before s[q]
                u = s[q]
                delta += _cost(pas, chs, ancs, u, pre[q] | bit) - hv[q]
                mine &= ~(1 << u)
                d = delta + _cost(pas, chs, ancs, var, mine) - hv[p]
                if d < best_delta:
                    best_delta = d
                    best_q = q
            mine = pre[p]
            delta = 0
            for q in range(p + 1, m):  # var jumps after s[q]
                u = s[q]
                delta += _cost(pas, chs, ancs, u, pre[q] & ~bit) - hv[q]
                mine |= 1 << u
                d = delta + _cost(pas, chs, ancs, var, mine) - hv[p]
                if d < best_delta:
                    best_delta = d
                    best_q = q
            if best_q < p:
                for i in range(p, best_q, -1):
                    s[i] = s[i - 1]
                s[best_q] = var
                improved = True
            elif best_q > p:
                for i in range(p, best_q):
                    s[i] = s[i + 1]
                s[best_q] = var
                improved = True
    return s


@njit(cache=True)
def separated(pa: np.ndarray, ch: np.ndarray, anc: np.ndarray, x: int, y: int, z: int) -> bool:
    """Return whether `x` and `y` are d-separated given the mask `z`."""
    ancestral = anc[x] | anc[y]
    rest = z
    while rest != 0:
        low = rest & -rest
        ancestral |= anc[lowest_bit(low)]
        rest ^= low
    target = 1 << y
    visited = 1 << x
    todo = 1 << x
    while todo != 0:
        low = todo & -todo
        v = lowest_bit(low)
        todo ^= low
        inside = ch[v] & ancestral
        near = pa[v] | inside
        while inside != 0:
            low = inside & -inside
            near |= pa[lowest_bit(low)]
            inside ^= low
        if near & target:
            return False
        new = near & ~z & ~visited
        visited |= new
        todo |= new
    return True


@njit(cache=True)
def _slot(keys: np.ndarray, vals: np.ndarray, key: int) -> int:
    mask = keys.shape[0] - 1
    i = np.int64((np.uint64(key) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(24)) & mask
    while vals[i] >= 0 and keys[i] != key:
        i = (i + 1) & mask
    return i


@njit(cache=True)
def _put(keys: np.ndarray, vals: np.ndarray, key: int, val: int) -> int:
    """Keep the smallest value seen for `key`; return 1 when the key is new."""
    i = _slot(keys, vals, key)
    if vals[i] < 0:
        keys[i] = key
        vals[i] = val
        return 1
    if val < vals[i]:
        vals[i] = val
    return 0


@njit(cache=True)
def _grow(keys: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    new_keys = np.zeros(2 * keys.shape[0], dtype=np.int64)
    new_vals = np.full(2 * keys.shape[0], -1, dtype=np.int64)
    for i in range(keys.shape[0]):
        if vals[i] >= 0:
            _put(new_keys, new_vals, keys[i], vals[i])
    return new_keys, new_vals


@njit(cache=True)
def search(
    pas: np.ndarray, chs: np.ndarray, ancs: np.ndarray, upper: int, budget: int
) -> tuple[int, np.ndarray]:
    """Return the smallest fill-in of a fusion of the DAGs, and an order when it is below `upper`.

    `upper` is the fill-in of a known order: the arcs of its fusion that join
    no pair adjacent in some DAG. The search goes over the sets of variables
    still to place, the others coming after them, and keeps a set while its
    fill-in stays below the best known. A variable goes last without branching
    when, in every DAG, it has no descendant in the set and no member of its
    boundary can be separated from it by a subset of the set: its arcs are
    then in every fusion, and moving it to the end adds none to the others.
    The fill-in is ``-1`` when more than `budget` sets branch.
    """
    r, m = pas.shape
    empty = np.empty(0, dtype=np.int64)
    if budget <= 0:
        return -1, empty
    near = np.zeros(m, dtype=np.int64)
    adj = np.zeros((r, m), dtype=np.int64)
    desc = np.zeros((r, m), dtype=np.int64)
    for i in range(r):
        for v in range(m):
            adj[i, v] = pas[i, v] | chs[i, v]
            near[v] |= adj[i, v]
            x = ancs[i, v] & ~(1 << v)
            while x != 0:
                low = x & -x
                desc[i, lowest_bit(low)] |= 1 << v
                x ^= low
    full = (1 << m) - 1
    best = upper
    last = 0
    keys = np.zeros(16, dtype=np.int64)
    vals = np.full(16, -1, dtype=np.int64)
    _put(keys, vals, full, 0)
    layer_keys = [keys]  # layer k holds the sets of m - k variables
    layer_vals = [vals]
    branched = 0
    popped = 0
    for _size in range(m, 1, -1):
        next_keys = np.zeros(64, dtype=np.int64)
        next_vals = np.full(64, -1, dtype=np.int64)
        count = 0
        for s in range(keys.shape[0]):
            fill = vals[s]
            if fill < 0 or fill >= best:
                continue
            alive = keys[s]
            popped += 1
            if popped > 50 * budget:
                return -1, empty
            if (count + m) * 2 > next_keys.shape[0]:
                next_keys, next_vals = _grow(next_keys, next_vals)
            free = -1
            free_cost = 0
            c = alive
            while c != 0 and free < 0:
                low = c & -c
                y = lowest_bit(low)
                c ^= low
                ok = True
                for i in range(r):
                    if desc[i, y] & alive:
                        ok = False
                        break
                if not ok:
                    continue
                prefix = alive & ~low
                union = 0
                for i in range(r):
                    b = boundary(pas[i], chs[i], ancs[i], y, prefix)
                    union |= b
                    x = b & ~adj[i, y]
                    while x != 0 and ok:
                        bit = x & -x
                        v = lowest_bit(bit)
                        x ^= bit
                        given = (ancs[i, v] | ancs[i, y]) & alive & ~bit & ~low
                        if separated(pas[i], chs[i], ancs[i], v, y, given):
                            ok = False
                    if not ok:
                        break
                if ok:
                    free = y
                    free_cost = popcount(union) - popcount(near[y] & prefix)
            if free >= 0:
                if fill + free_cost < best:
                    count += _put(next_keys, next_vals, alive & ~(1 << free), fill + free_cost)
                continue
            branched += 1
            if branched > budget:
                return -1, empty
            c = alive
            while c != 0:
                low = c & -c
                y = lowest_bit(low)
                c ^= low
                prefix = alive & ~low
                g = fill + _cost(pas, chs, ancs, y, prefix) - popcount(near[y] & prefix)
                if g < best:
                    count += _put(next_keys, next_vals, prefix, g)
        keys = next_keys
        vals = next_vals
        layer_keys.append(keys)
        layer_vals.append(vals)
    for s in range(keys.shape[0]):
        if vals[s] >= 0 and vals[s] < best:
            best = vals[s]
            last = keys[s]
    if best == upper:
        return best, empty
    # Walk back from the last variable left: the order is the reverse of the removals.
    order = np.empty(m, dtype=np.int64)
    order[0] = lowest_bit(last)
    alive = last
    fill = best
    for size in range(2, m + 1):
        keys = layer_keys[m - size]
        vals = layer_vals[m - size]
        found = False
        rest = full & ~alive
        while rest != 0 and not found:
            low = rest & -rest
            y = lowest_bit(low)
            rest ^= low
            s = _slot(keys, vals, alive | low)
            if vals[s] < 0:
                continue
            if vals[s] + _cost(pas, chs, ancs, y, alive) - popcount(near[y] & alive) == fill:
                order[size - 1] = y
                fill = vals[s]
                alive |= low
                found = True
        if not found:
            return -1, empty
    return best, order


@njit(cache=True)
def common_sinks(adjs: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove, one at a time, a variable that can be a sink in a DAG equivalent to each input.

    Such a variable goes last in some smallest fusion, with the variables
    adjacent to it in some input as parents, and what is left is the same
    problem on the other variables. `adjs` holds the adjacency matrices of
    the DAGs and is changed in place: the arcs of the removed variables are
    cleared. Returns the variables in the order they were removed, and the
    number of arcs they take in the fusion.
    """
    r, n = adjs.shape[0], adjs.shape[1]
    alive = np.ones(n, dtype=np.bool_)
    removed = np.empty(n, dtype=np.int64)
    count = 0
    arcs = 0
    while True:
        ok = alive.copy()
        for i in range(r):
            c = cpdag_of_dag(adjs[i], np.zeros((0, 0), dtype=np.uint8))
            for x in range(n):
                if not ok[x]:
                    continue
                good = True
                for v in range(n):
                    if c[x, v] and not c[v, x]:  # an arc out of x in every member of the class
                        good = False
                        break
                    if c[x, v] and c[v, x]:  # v - x: the others next to x must be next to v
                        for w in range(n):
                            if w != v and (c[x, w] or c[w, x]) and not (c[v, w] or c[w, v]):
                                good = False
                                break
                        if not good:
                            break
                if not good:
                    ok[x] = False
        y = -1
        for x in range(n):
            if ok[x]:
                y = x
                break
        if y < 0:
            break
        for v in range(n):
            adjacent = False
            for i in range(r):
                if adjs[i, y, v] or adjs[i, v, y]:
                    adjacent = True
                adjs[i, y, v] = 0
                adjs[i, v, y] = 0
            if adjacent:
                arcs += 1
        alive[y] = False
        removed[count] = y
        count += 1
    return removed[:count], arcs


@njit(cache=True)
def topological(adj: np.ndarray) -> np.ndarray:
    """Return a topological order of the DAG `adj`."""
    n = adj.shape[0]
    indegree = np.zeros(n, dtype=np.int64)
    for u in range(n):
        for v in range(n):
            if adj[u, v]:
                indegree[v] += 1
    order = np.empty(n, dtype=np.int64)
    tail = 0
    for v in range(n):
        if indegree[v] == 0:
            order[tail] = v
            tail += 1
    head = 0
    while head < tail:
        u = order[head]
        head += 1
        for v in range(n):
            if adj[u, v]:
                indegree[v] -= 1
                if indegree[v] == 0:
                    order[tail] = v
                    tail += 1
    return order


@njit(cache=True)
def lists(adjs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the parent and child lists of each DAG of `adjs`, as padded CSR arrays.

    The parents of `v` in DAG `i` are ``pa[i, pptr[i, v] : pptr[i, v + 1]]``,
    and the children the same with `cptr` and `ch`.
    """
    r, n = adjs.shape[0], adjs.shape[1]
    most = 1
    for i in range(r):
        most = max(most, int(np.count_nonzero(adjs[i])))
    pptr = np.zeros((r, n + 1), dtype=np.int64)
    cptr = np.zeros((r, n + 1), dtype=np.int64)
    pa = np.zeros((r, most), dtype=np.int64)
    ch = np.zeros((r, most), dtype=np.int64)
    for i in range(r):
        for u in range(n):
            for v in range(n):
                if adjs[i, u, v]:
                    pptr[i, v + 1] += 1
                    cptr[i, u + 1] += 1
        for v in range(n):
            pptr[i, v + 1] += pptr[i, v]
            cptr[i, v + 1] += cptr[i, v]
        pfill = pptr[i, :-1].copy()
        cfill = cptr[i, :-1].copy()
        for u in range(n):
            for v in range(n):
                if adjs[i, u, v]:
                    pa[i, pfill[v]] = u
                    pfill[v] += 1
                    ch[i, cfill[u]] = v
                    cfill[u] += 1
    return pptr, pa, cptr, ch


@njit(cache=True)
def _wide_parents(
    pptr: np.ndarray,
    pa: np.ndarray,
    cptr: np.ndarray,
    ch: np.ndarray,
    y: int,
    prefix: np.ndarray,
    out: np.ndarray,
) -> int:
    """Mark in `out` the parents of `y` in the fusion, given its predecessors; count the new."""
    n = prefix.shape[0]
    added = 0
    stack = np.empty(n, dtype=np.int64)
    for i in range(pptr.shape[0]):
        ancestral = np.zeros(n, dtype=np.bool_)
        top = 0
        for v in range(n):
            if prefix[v] or v == y:
                ancestral[v] = True
                stack[top] = v
                top += 1
        while top > 0:
            top -= 1
            v = stack[top]
            for k in range(pptr[i, v], pptr[i, v + 1]):
                p = pa[i, k]
                if not ancestral[p]:
                    ancestral[p] = True
                    stack[top] = p
                    top += 1
        visited = np.zeros(n, dtype=np.bool_)
        visited[y] = True
        stack[0] = y
        top = 1
        while top > 0:
            top -= 1
            v = stack[top]
            # Neighbours of v in the moral graph: parents, children, other parents of its children.
            for side in range(2):
                lo, hi = (pptr[i, v], pptr[i, v + 1]) if side == 0 else (cptr[i, v], cptr[i, v + 1])
                for k in range(lo, hi):
                    w = pa[i, k] if side == 0 else ch[i, k]
                    if side == 1 and not ancestral[w]:
                        continue
                    for j in range(-1, pptr[i, w + 1] - pptr[i, w] if side == 1 else 0):
                        t = w if j < 0 else pa[i, pptr[i, w] + j]
                        if visited[t]:
                            continue
                        visited[t] = True
                        if prefix[t]:
                            if not out[t]:
                                out[t] = True
                                added += 1
                        else:
                            stack[top] = t
                            top += 1
    return added


@njit(cache=True)
def _wide_cost(
    pptr: np.ndarray, pa: np.ndarray, cptr: np.ndarray, ch: np.ndarray, y: int, prefix: np.ndarray
) -> int:
    out = np.zeros(prefix.shape[0], dtype=np.bool_)
    return _wide_parents(pptr, pa, cptr, ch, y, prefix, out)


@njit(cache=True)
def wide_fusion(
    pptr: np.ndarray, pa: np.ndarray, cptr: np.ndarray, ch: np.ndarray, order: np.ndarray
) -> np.ndarray:
    """Return the adjacency matrix of the fusion of the DAGs for `order`."""
    n = pptr.shape[1] - 1
    out = np.zeros((n, n), dtype=np.uint8)
    prefix = np.zeros(n, dtype=np.bool_)
    for y in order:
        marks = np.zeros(n, dtype=np.bool_)
        _wide_parents(pptr, pa, cptr, ch, y, prefix, marks)
        for x in range(n):
            if marks[x]:
                out[x, y] = 1
        prefix[y] = True
    return out


@njit(cache=True)
def wide_insertion(
    pptr: np.ndarray, pa: np.ndarray, cptr: np.ndarray, ch: np.ndarray, start: np.ndarray
) -> np.ndarray:
    """Do as `insertion`, for any number of variables."""
    m = start.shape[0]
    s = start.copy()
    hv = np.zeros(m, dtype=np.int64)
    improved = True
    while improved:
        improved = False
        for var in range(m):
            cur = np.zeros(m, dtype=np.bool_)
            p = -1
            for i in range(m):
                hv[i] = _wide_cost(pptr, pa, cptr, ch, s[i], cur)
                if s[i] == var:
                    p = i
                cur[s[i]] = True
            best_delta = 0
            best_q = p
            cur[:] = False
            for i in range(p):
                cur[s[i]] = True
            delta = 0
            for q in range(p - 1, -1, -1):  # var jumps before s[q]
                u = s[q]
                cur[u] = False
                mine = _wide_cost(pptr, pa, cptr, ch, var, cur)
                cur[var] = True
                delta += _wide_cost(pptr, pa, cptr, ch, u, cur) - hv[q]
                cur[var] = False
                d = delta + mine - hv[p]
                if d < best_delta:
                    best_delta = d
                    best_q = q
            cur[:] = False
            for i in range(p):
                cur[s[i]] = True
            delta = 0
            for q in range(p + 1, m):  # var jumps after s[q]
                u = s[q]
                delta += _wide_cost(pptr, pa, cptr, ch, u, cur) - hv[q]
                cur[u] = True
                d = delta + _wide_cost(pptr, pa, cptr, ch, var, cur) - hv[p]
                if d < best_delta:
                    best_delta = d
                    best_q = q
            if best_q < p:
                for i in range(p, best_q, -1):
                    s[i] = s[i - 1]
                s[best_q] = var
                improved = True
            elif best_q > p:
                for i in range(p, best_q):
                    s[i] = s[i + 1]
                s[best_q] = var
                improved = True
    return s
