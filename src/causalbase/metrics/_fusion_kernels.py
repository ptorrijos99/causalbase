"""Compiled routines for the fusion of DAGs.

`common_sinks`, `topological` and the ``wide_`` routines take any number of
variables: adjacency matrices, the parent and child lists of `lists` or the
sets of `wide_masks`, which are arrays of ``int64`` words. The others work on
bit masks held in one ``int64``, so they take at most `MAX_BITS` variables: a
DAG is three arrays, ``pa[v]``, ``ch[v]`` and ``anc[v]`` (`v` and its
ancestors), and several DAGs are the same arrays stacked along a first axis.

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
    "heuristic_order",
    "lists",
    "lowest_bit",
    "masks",
    "pattern_bound",
    "patterns",
    "popcount",
    "refine",
    "search",
    "separated",
    "topological",
    "wide_fusion",
    "wide_masks",
    "wide_refine",
]

MAX_BITS = 62
_WORD = 62  # variables per word of the wide sets
_KICKS = 6  # random moves that perturb an order before the local search goes on from it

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
def _reach(pa: np.ndarray, ch: np.ndarray, y: int, prefix: int, ancestral: int) -> int:
    """Return the parents of `y`, given the ancestral set of `y` and its predecessors."""
    closed = prefix | (1 << y)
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
def boundary(pa: np.ndarray, ch: np.ndarray, anc: np.ndarray, y: int, prefix: int) -> int:
    """Return the parents of `y` in the minimal I-map, given the mask of its predecessors."""
    ancestral = anc[y]
    x = prefix
    while x != 0:
        low = x & -x
        ancestral |= anc[lowest_bit(low)]
        x ^= low
    return _reach(pa, ch, y, prefix, ancestral)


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
def _below(state: np.ndarray, n: int) -> int:
    """Return a pseudo-random integer below `n` and advance `state` (SplitMix64)."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return int(np.int64((z ^ (z >> np.uint64(31))) >> np.uint64(2)) % n)


@njit(cache=True)
def _move(order: np.ndarray, a: int, b: int) -> None:
    """Move the variable at position `a` of `order` to position `b`."""
    v = order[a]
    step = 1 if b > a else -1
    while a != b:
        order[a] = order[a + step]
        a += step
    order[b] = v


@njit(cache=True)
def _perturbed(par: np.ndarray, state: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """Return a random order near the fusion `par`, and mark in `moved` the variables to look at.

    `par[y, x]` says whether `x` is a parent of `y`; it is changed in place.
    Reversing covered arcs gives another DAG with the same independences, whose
    topological orders have a fusion no larger. A few random moves follow.
    """
    m = par.shape[0]
    count = np.zeros(m, dtype=np.int64)
    for y in range(m):
        count[y] = np.count_nonzero(par[y])
    for _ in range(4 * m):
        y = _below(state, m)
        if count[y] == 0:
            continue
        k = _below(state, count[y])
        x = 0
        while not par[y, x] or k > 0:
            if par[y, x]:
                k -= 1
            x += 1
        covered = count[y] == count[x] + 1
        for z in range(m):
            if not covered:
                break
            covered = z == x or par[y, z] == par[x, z]
        if covered:
            par[y, x] = False
            par[x, y] = True
            count[y] -= 1
            count[x] += 1
    order = np.empty(m, dtype=np.int64)
    ready = np.empty(m, dtype=np.int64)
    top = 0
    for v in range(m):
        if count[v] == 0:
            ready[top] = v
            top += 1
    for k in range(m):
        j = _below(state, top)
        u = ready[j]
        top -= 1
        ready[j] = ready[top]
        order[k] = u
        for v in range(m):
            if par[v, u]:
                count[v] -= 1
                if count[v] == 0:
                    ready[top] = v
                    top += 1
    for _ in range(_KICKS):
        a = _below(state, m)
        b = _below(state, m)
        _move(order, a, b)
        for i in range(min(a, b), max(a, b) + 1):
            moved[order[i]] = True
    return order


@njit(cache=True)
def _cached(
    pas: np.ndarray,
    chs: np.ndarray,
    ancs: np.ndarray,
    y: int,
    prefix: int,
    base: np.ndarray,
    keys: np.ndarray,
    vals: np.ndarray,
) -> int:
    """Do as `_cost` with memory; ``base[i]`` is the ancestral set of `prefix` in DAG `i`."""
    h = (np.uint64(prefix) * np.uint64(0x9E3779B97F4A7C15)) ^ (
        np.uint64(y + 1) * np.uint64(0xC2B2AE3D27D4EB4F)
    )
    k = np.int64((h ^ (h >> np.uint64(29))) & np.uint64(keys.shape[0] - 1))
    if keys[k] == prefix and vals[k] >= 0 and vals[k] % 64 == y:
        return vals[k] // 64
    union = 0
    for i in range(pas.shape[0]):
        union |= _reach(pas[i], chs[i], y, prefix, base[i] | ancs[i, y])
    cost = popcount(union)
    keys[k] = prefix
    vals[k] = 64 * cost + y
    return cost


@njit(cache=True)
def _local(
    pas: np.ndarray,
    chs: np.ndarray,
    ancs: np.ndarray,
    s: np.ndarray,
    queue: np.ndarray,
    keys: np.ndarray,
    vals: np.ndarray,
) -> int:
    """Move variables of the order `s` while the fusion shrinks, and return its size.

    Each variable marked in `queue` goes to its best position. A move changes
    the costs only between the old and the new position, and marks those
    variables again.
    """
    r, m = pas.shape
    pre = np.zeros(m + 1, dtype=np.int64)
    ancestral = np.zeros((m + 1, r), dtype=np.int64)
    cost = np.zeros(m, dtype=np.int64)
    pos = np.zeros(m, dtype=np.int64)
    base = np.zeros(r, dtype=np.int64)
    lo, hi = 0, m - 1
    left = np.count_nonzero(queue)
    var = -1
    while True:
        for i in range(lo, hi + 1):
            y = s[i]
            pos[y] = i
            cost[i] = _cached(pas, chs, ancs, y, pre[i], ancestral[i], keys, vals)
            pre[i + 1] = pre[i] | (1 << y)
            for d in range(r):
                ancestral[i + 1, d] = ancestral[i, d] | ancs[d, y]
        lo, hi = 0, -1
        if left == 0:
            return int(cost.sum())
        var = (var + 1) % m
        while not queue[var]:
            var = (var + 1) % m
        queue[var] = False
        left -= 1
        p = pos[var]
        bit = 1 << var
        best, to = 0, p
        delta = -cost[p]
        for q in range(p - 1, -1, -1):  # var jumps before s[q]
            for d in range(r):
                base[d] = ancestral[q, d] | ancs[d, var]
            delta += _cached(pas, chs, ancs, s[q], pre[q] | bit, base, keys, vals) - cost[q]
            new = delta + _cached(pas, chs, ancs, var, pre[q], ancestral[q], keys, vals)
            if new < best:
                best, to = new, q
        delta = -cost[p]
        mine = pre[p]
        base[:] = ancestral[p]
        for q in range(p + 1, m):  # var jumps after s[q]
            u = s[q]
            delta += _cached(pas, chs, ancs, u, mine, base, keys, vals) - cost[q]
            mine |= 1 << u
            for d in range(r):
                base[d] |= ancs[d, u]
            new = delta + _cached(pas, chs, ancs, var, mine, base, keys, vals)
            if new < best:
                best, to = new, q
        if to != p:
            _move(s, p, to)
            lo, hi = min(p, to), max(p, to)
            for i in range(lo, hi + 1):
                if not queue[s[i]]:
                    queue[s[i]] = True
                    left += 1


@njit(cache=True)
def refine(
    pas: np.ndarray,
    chs: np.ndarray,
    ancs: np.ndarray,
    starts: np.ndarray,
    patience: int,
    floor: int,
) -> tuple[int, np.ndarray]:
    """Return the size and the order of a small fusion, by iterated local search from `starts`.

    The best order is perturbed and searched again until `patience` rounds in a
    row bring nothing or the size reaches `floor`, a lower bound on it.
    """
    m = pas.shape[1]
    slots = 1 << min(16, 8 + m // 4)
    keys = np.zeros(slots, dtype=np.int64)
    vals = np.full(slots, -1, dtype=np.int64)
    state = np.ones(1, dtype=np.uint64)
    order = starts[0].copy()
    size = _local(pas, chs, ancs, order, np.ones(m, dtype=np.bool_), keys, vals)
    for k in range(1, starts.shape[0]):
        s = starts[k].copy()
        new = _local(pas, chs, ancs, s, np.ones(m, dtype=np.bool_), keys, vals)
        if new < size:
            size, order = new, s
    par = np.zeros((m, m), dtype=np.bool_)
    stale = 0
    while stale < patience and size > floor:
        stale += 1
        prefix = 0
        for y in order:
            union = 0
            for i in range(pas.shape[0]):
                union |= boundary(pas[i], chs[i], ancs[i], y, prefix)
            for x in range(m):
                par[y, x] = (union >> x) & 1
            prefix |= 1 << y
        moved = np.zeros(m, dtype=np.bool_)
        s = _perturbed(par, state, moved)
        new = _local(pas, chs, ancs, s, moved, keys, vals)
        if new < size:
            stale = 0
        if new <= size:
            size, order = new, s
    return size, order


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
def _table(pas: np.ndarray, chs: np.ndarray, nodes: np.ndarray, open_: np.ndarray) -> np.ndarray:
    """Return, for each subset of `nodes`, the least fill-in among them of any way to place it.

    The DAGs are cut down to `nodes`, which only takes parents away, and the
    fill-in counts the pairs ``(x, y)`` with bit `y` in ``open_[x]``. Bit `j` of
    an index stands for ``nodes[j]``; the nodes out of the subset come after it.
    """
    r, k = pas.shape[0], nodes.shape[0]
    pa = np.zeros((r, k), dtype=np.int64)
    ch = np.zeros((r, k), dtype=np.int64)
    anc = np.zeros((r, k), dtype=np.int64)
    counted = np.zeros(k, dtype=np.int64)
    for x in range(k):
        for y in range(k):
            counted[x] |= ((open_[nodes[x]] >> nodes[y]) & 1) << y
            for i in range(r):
                pa[i, x] |= ((pas[i, nodes[x]] >> nodes[y]) & 1) << y
                ch[i, x] |= ((chs[i, nodes[x]] >> nodes[y]) & 1) << y
    for i in range(r):
        for x in range(k):
            anc[i, x] = pa[i, x] | (1 << x)
        for _ in range(k):
            for x in range(k):
                rest = anc[i, x]
                while rest != 0:
                    anc[i, x] |= anc[i, lowest_bit(rest)]
                    rest &= rest - 1
    out = np.zeros(1 << k, dtype=np.int64)
    for subset in range(1, 1 << k):
        best = -1
        rest = subset
        while rest != 0:
            y = lowest_bit(rest)
            rest &= rest - 1
            before = subset & ~(1 << y)
            if best >= 0 and out[before] >= best:
                continue
            union = 0
            for i in range(r):
                union |= boundary(pa[i], ch[i], anc[i], y, before)
            fill = out[before] + popcount(union & counted[y])
            if best < 0 or fill < best:
                best = fill
        out[subset] = best
    return out


@njit(cache=True)
def _pattern(
    pas: np.ndarray, chs: np.ndarray, near: np.ndarray, open_: np.ndarray, seed: int, size: int
) -> tuple[np.ndarray, int]:
    """Grow a connected set of nodes from `seed`, each time with the node that adds most fill-in."""
    nodes = np.empty(size, dtype=np.int64)
    nodes[0] = seed
    inside = 1 << seed
    around = near[seed]
    value = 0
    for k in range(1, size):
        candidates = around & ~inside
        if candidates == 0:
            return nodes[:k], value
        best, links, chosen = -1, -1, -1
        while candidates != 0:
            v = lowest_bit(candidates)
            candidates &= candidates - 1
            nodes[k] = v
            fill = _table(pas, chs, nodes[: k + 1], open_)[-1]
            degree = popcount(near[v] & inside)
            if fill > best or (fill == best and degree > links):
                best, links, chosen = fill, degree, v
        nodes[k] = chosen
        inside |= 1 << chosen
        around |= near[chosen]
        value = best
    return nodes, value


@njit(cache=True)
def patterns(
    pas: np.ndarray, chs: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return small sets of nodes whose least fill-ins add up to the lower bound `pattern_bound`.

    No pair of nodes counts in two sets. Each has at most `size` nodes and is
    the best grown from any seed on the pairs left. The result is the nodes of
    each set, a row per set, and the number of them, and the tables of `_table`
    one after another with the position where each starts.
    """
    r, m = pas.shape
    near = np.zeros(m, dtype=np.int64)
    for i in range(r):
        for v in range(m):
            near[v] |= pas[i, v] | chs[i, v]
    open_ = np.empty(m, dtype=np.int64)
    for v in range(m):
        open_[v] = ((1 << m) - 1) & ~(1 << v) & ~near[v]
    grown = np.zeros((m, size), dtype=np.int64)
    length = np.zeros(m, dtype=np.int64)
    value = np.zeros(m, dtype=np.int64)
    mask = np.zeros(m, dtype=np.int64)
    most = m * m // 2 + 1  # each set takes a pair of its own
    members = np.zeros((most, size), dtype=np.int64)
    count = np.zeros(most, dtype=np.int64)
    first = np.zeros(most, dtype=np.int64)
    tables = np.zeros(1 << size, dtype=np.int64)
    end = 0
    found = 0
    used = 0  # nodes of the last set: what was grown with a pair of them is out of date
    while True:
        for v in range(m):
            if found == 0 or popcount(mask[v] & used) >= 2:
                nodes, value[v] = _pattern(pas, chs, near, open_, v, size)
                length[v] = nodes.shape[0]
                mask[v] = 0
                for j in range(nodes.shape[0]):
                    grown[v, j] = nodes[j]
                    mask[v] |= 1 << nodes[j]
        top = np.argmax(value)
        if value[top] == 0:
            return members[:found], count[:found], tables, first[:found]
        nodes = grown[top, : length[top]].copy()
        table = _table(pas, chs, nodes, open_)
        k = 0
        while k < nodes.shape[0]:  # a node that adds nothing would only use pairs up
            fewer = np.concatenate((nodes[:k], nodes[k + 1 :]))
            smaller = _table(pas, chs, fewer, open_)
            if smaller[-1] == table[-1]:
                nodes, table = fewer, smaller
            else:
                k += 1
        used = 0
        for x in nodes:
            used |= 1 << x
        for x in nodes:
            open_[x] &= ~used
        members[found, : nodes.shape[0]] = nodes
        count[found] = nodes.shape[0]
        first[found] = end
        while tables.shape[0] < end + table.shape[0]:
            tables = np.concatenate((tables, np.zeros_like(tables)))
        tables[end : end + table.shape[0]] = table
        end += table.shape[0]
        found += 1


@njit(cache=True)
def pattern_bound(
    alive: int, members: np.ndarray, count: np.ndarray, tables: np.ndarray, first: np.ndarray
) -> int:
    """Return a lower bound on the fill-in among the nodes `alive`, still to place, of any order."""
    total = 0
    for k in range(count.shape[0]):
        subset = 0
        for j in range(count[k]):
            subset |= ((alive >> members[k, j]) & 1) << j
        total += tables[first[k] + subset]
    return total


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
    pas: np.ndarray,
    chs: np.ndarray,
    ancs: np.ndarray,
    upper: int,
    budget: int,
    members: np.ndarray,
    count: np.ndarray,
    tables: np.ndarray,
    first: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Return the smallest fill-in of a fusion of the DAGs, and an order when it is below `upper`.

    `upper` is the fill-in of a known order: the arcs of its fusion that join
    no pair adjacent in some DAG. The search goes over the sets of variables
    still to place, the others coming after them, and keeps a set while its
    fill-in plus the `pattern_bound` of the set, given by the last arguments,
    stays below the best known. A variable goes last without branching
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
        stored = 0
        for s in range(keys.shape[0]):
            fill = vals[s]
            if fill < 0 or fill >= best:
                continue
            alive = keys[s]
            popped += 1
            if popped > 50 * budget:
                return -1, empty
            if (stored + m) * 2 > next_keys.shape[0]:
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
                g = fill + free_cost
                rest = alive & ~(1 << free)
                if g + pattern_bound(rest, members, count, tables, first) < best:
                    stored += _put(next_keys, next_vals, rest, g)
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
                if g < best and g + pattern_bound(prefix, members, count, tables, first) < best:
                    stored += _put(next_keys, next_vals, prefix, g)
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
def wide_masks(adjs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return what `masks` does for each DAG, with each set as a row of words."""
    r, n = adjs.shape[0], adjs.shape[1]
    words = (n + _WORD - 1) // _WORD
    pas = np.zeros((r, n, words), dtype=np.int64)
    chs = np.zeros((r, n, words), dtype=np.int64)
    ancs = np.zeros((r, n, words), dtype=np.int64)
    for i in range(r):
        for v in topological(adjs[i]):
            ancs[i, v, v // _WORD] |= 1 << (v % _WORD)
            for u in range(n):
                if adjs[i, u, v]:
                    pas[i, v, u // _WORD] |= 1 << (u % _WORD)
                    chs[i, u, v // _WORD] |= 1 << (v % _WORD)
                    for x in range(words):
                        ancs[i, v, x] |= ancs[i, u, x]
    return pas, chs, ancs


@njit(cache=True)
def _sink_cost(pa: np.ndarray, ch: np.ndarray, x: int, union: np.ndarray) -> int:
    """Return the arcs reversed and added to make `x` a sink, by the count of Puerta et al. (2021).

    `union` is scratch space for a set.
    """
    words = pa.shape[1]
    union[:] = 0
    cost = 0
    for k in range(words):
        left = ch[x, k]
        while left != 0:
            c = k * _WORD + lowest_bit(left)
            left &= left - 1
            cost += 1
            for j in range(words):
                cost += popcount(pa[x, j] & ~pa[c, j])
                union[j] |= pa[c, j]
    union[x // _WORD] &= ~(1 << (x % _WORD))
    for j in range(words):
        cost += popcount(union[j] & ~(pa[x, j] | ch[x, j]))
    return cost


@njit(cache=True)
def _first_child(ch: np.ndarray, kids: np.ndarray, below: np.ndarray, stack: np.ndarray) -> int:
    """Return the position in `kids`, children of a variable, of the first no other one reaches.

    Its arc can be reversed without a cycle. `below` and `stack` are scratch space.
    """
    below[:] = 0
    top = kids.shape[0]
    stack[:top] = kids
    while top > 0:
        top -= 1
        v = stack[top]
        for j in range(ch.shape[1]):
            new = ch[v, j] & ~below[j]
            below[j] |= new
            while new != 0:
                stack[top] = j * _WORD + lowest_bit(new)
                new &= new - 1
                top += 1
    i = 0
    while below[kids[i] // _WORD] >> (kids[i] % _WORD) & 1:
        i += 1
    return i


@njit(cache=True)
def _remove_as_sink(
    pa: np.ndarray, ch: np.ndarray, x: int, kids: np.ndarray, near: np.ndarray, stack: np.ndarray
) -> None:
    """Reverse the arcs that leave `x`, each covered first, and remove `x` from the DAG.

    Leaves in `near` the variables that were adjacent to `x` at the end, the
    only ones whose `_sink_cost` may have changed. `kids` and `stack` are
    scratch space.
    """
    words = pa.shape[1]
    count = 0
    for k in range(words):
        left = ch[x, k]
        while left != 0:
            kids[count] = k * _WORD + lowest_bit(left)
            left &= left - 1
            count += 1
    x_word, x_bit = x // _WORD, 1 << (x % _WORD)
    while count > 0:
        i = _first_child(ch, kids[:count], near, stack) if count > 1 else 0
        c = kids[i]
        count -= 1
        for j in range(i, count):
            kids[j] = kids[j + 1]
        c_word, c_bit = c // _WORD, 1 << (c % _WORD)
        pa[c, x_word] &= ~x_bit
        for k in range(words):
            left = pa[x, k] & ~pa[c, k]
            while left != 0:
                ch[k * _WORD + lowest_bit(left), c_word] |= c_bit
                left &= left - 1
            pa[c, k] |= pa[x, k]
            pa[x, k] = pa[c, k]
        pa[x, c_word] |= c_bit
        ch[x, c_word] &= ~c_bit
    for k in range(words):
        near[k] = left = pa[x, k]
        pa[x, k] = 0
        while left != 0:
            ch[k * _WORD + lowest_bit(left), x_word] &= ~x_bit
            left &= left - 1


@njit(cache=True)
def heuristic_order(adjs: np.ndarray) -> np.ndarray:
    """Return the order of the heuristic of Puerta et al. (2021) for the DAGs of `adjs`.

    It is built from the end. Each step takes the variable that costs the
    fewest arcs to make a sink of every DAG, the lowest on ties, and removes
    it from them. Only its neighbours need their costs computed again.
    """
    pas, chs, _ = wide_masks(adjs)
    r, n, words = pas.shape
    costs = np.empty((r, n), dtype=np.int64)
    near = np.empty(words, dtype=np.int64)
    union = np.empty(words, dtype=np.int64)
    kids = np.empty(n, dtype=np.int64)
    stack = np.empty(2 * n, dtype=np.int64)
    total = np.zeros(n, dtype=np.int64)
    for i in range(r):
        for v in range(n):
            costs[i, v] = _sink_cost(pas[i], chs[i], v, union)
            total[v] += costs[i, v]
    placed = np.zeros(n, dtype=np.bool_)
    order = np.empty(n, dtype=np.int64)
    for last in range(n - 1, -1, -1):
        x = -1
        for v in range(n):
            if not placed[v] and (x < 0 or total[v] < total[x]):
                x = v
        order[last] = x
        placed[x] = True
        for i in range(r):
            _remove_as_sink(pas[i], chs[i], x, kids, near, stack)
            for k in range(words):
                left = near[k]
                while left != 0:
                    v = k * _WORD + lowest_bit(left)
                    left &= left - 1
                    cost = _sink_cost(pas[i], chs[i], v, union)
                    total[v] += cost - costs[i, v]
                    costs[i, v] = cost
    return order


@njit(cache=True)
def _visit(
    x: int,
    near: int,
    prefix: np.ndarray,
    out: np.ndarray,
    visited: np.ndarray,
    todo: np.ndarray,
) -> None:
    """Take the neighbours `near` of word `x`: parents if predecessors, or else nodes to visit."""
    out[x] |= near & prefix[x]
    new = near & ~visited[x]
    visited[x] |= new
    todo[x] |= new


@njit(cache=True)
def _wide_reach(
    pas: np.ndarray,
    chs: np.ndarray,
    ancs: np.ndarray,
    y: int,
    prefix: np.ndarray,
    base: np.ndarray,
    work: np.ndarray,
) -> int:
    """Leave in ``work[0]`` the parents of `y` in the fusion and return how many there are.

    ``base[i]`` is the ancestral set of `prefix` in DAG `i`.
    """
    r, _, words = pas.shape
    out, visited, todo, ancestral = work[0], work[1], work[2], work[3]
    out[:] = 0
    for i in range(r):
        for x in range(words):
            ancestral[x] = base[i, x] | ancs[i, y, x]
            visited[x] = prefix[x]
            todo[x] = 0
        a = y // _WORD
        visited[a] |= 1 << (y % _WORD)
        todo[a] = 1 << (y % _WORD)
        while a < words:
            v = a * _WORD + lowest_bit(todo[a])
            todo[a] &= todo[a] - 1
            for x in range(words):
                _visit(x, pas[i, v, x], prefix, out, visited, todo)
            for c in range(words):
                inside = chs[i, v, c] & ancestral[c]
                _visit(c, inside, prefix, out, visited, todo)
                while inside != 0:
                    w = c * _WORD + lowest_bit(inside)
                    inside &= inside - 1
                    for x in range(words):
                        _visit(x, pas[i, w, x], prefix, out, visited, todo)
            a = 0
            while a < words and todo[a] == 0:
                a += 1
    total = 0
    for x in range(words):
        total += popcount(out[x])
    return total


@njit(cache=True)
def _wide_cached(
    pas: np.ndarray,
    chs: np.ndarray,
    ancs: np.ndarray,
    y: int,
    prefix: np.ndarray,
    base: np.ndarray,
    keys: np.ndarray,
    vals: np.ndarray,
    work: np.ndarray,
) -> int:
    """Do as `_cached`, on the sets of `wide_masks`."""
    n, words = pas.shape[1], pas.shape[2]
    h = np.uint64(y + 1) * np.uint64(0xC2B2AE3D27D4EB4F)
    for x in range(words):
        h = (h ^ np.uint64(prefix[x])) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
    k = np.int64(h & np.uint64(keys.shape[0] - 1))
    if vals[k] >= 0 and vals[k] % n == y:
        x = 0
        while x < words and keys[k, x] == prefix[x]:
            x += 1
        if x == words:
            return vals[k] // n
    cost = _wide_reach(pas, chs, ancs, y, prefix, base, work)
    for x in range(words):
        keys[k, x] = prefix[x]
    vals[k] = n * cost + y
    return cost


@njit(cache=True)
def _wide_local(
    pas: np.ndarray,
    chs: np.ndarray,
    ancs: np.ndarray,
    s: np.ndarray,
    queue: np.ndarray,
    keys: np.ndarray,
    vals: np.ndarray,
    work: np.ndarray,
) -> int:
    """Do as `_local`, on the sets of `wide_masks`."""
    r, m, words = pas.shape
    pre = np.zeros((m + 1, words), dtype=np.int64)
    ancestral = np.zeros((m + 1, r, words), dtype=np.int64)
    cost = np.zeros(m, dtype=np.int64)
    pos = np.zeros(m, dtype=np.int64)
    mine = np.zeros(words, dtype=np.int64)
    base = np.zeros((r, words), dtype=np.int64)
    lo, hi = 0, m - 1
    left = np.count_nonzero(queue)
    var = -1
    while True:
        for i in range(lo, hi + 1):
            y = s[i]
            pos[y] = i
            cost[i] = _wide_cached(pas, chs, ancs, y, pre[i], ancestral[i], keys, vals, work)
            for x in range(words):
                pre[i + 1, x] = pre[i, x]
                for d in range(r):
                    ancestral[i + 1, d, x] = ancestral[i, d, x] | ancs[d, y, x]
            pre[i + 1, y // _WORD] |= 1 << (y % _WORD)
        lo, hi = 0, -1
        if left == 0:
            return int(cost.sum())
        var = (var + 1) % m
        while not queue[var]:
            var = (var + 1) % m
        queue[var] = False
        left -= 1
        p = pos[var]
        best, to = 0, p
        delta = -cost[p]
        for q in range(p - 1, -1, -1):  # var jumps before s[q]
            for x in range(words):
                mine[x] = pre[q, x]
                for d in range(r):
                    base[d, x] = ancestral[q, d, x] | ancs[d, var, x]
            mine[var // _WORD] |= 1 << (var % _WORD)
            delta += _wide_cached(pas, chs, ancs, s[q], mine, base, keys, vals, work) - cost[q]
            new = delta + _wide_cached(pas, chs, ancs, var, pre[q], ancestral[q], keys, vals, work)
            if new < best:
                best, to = new, q
        delta = -cost[p]
        mine[:] = pre[p]
        base[:] = ancestral[p]
        for q in range(p + 1, m):  # var jumps after s[q]
            u = s[q]
            delta += _wide_cached(pas, chs, ancs, u, mine, base, keys, vals, work) - cost[q]
            mine[u // _WORD] |= 1 << (u % _WORD)
            for x in range(words):
                for d in range(r):
                    base[d, x] |= ancs[d, u, x]
            new = delta + _wide_cached(pas, chs, ancs, var, mine, base, keys, vals, work)
            if new < best:
                best, to = new, q
        if to != p:
            _move(s, p, to)
            lo, hi = min(p, to), max(p, to)
            for i in range(lo, hi + 1):
                if not queue[s[i]]:
                    queue[s[i]] = True
                    left += 1


@njit(cache=True)
def wide_refine(
    pas: np.ndarray,
    chs: np.ndarray,
    ancs: np.ndarray,
    starts: np.ndarray,
    patience: int,
    floor: int,
) -> tuple[int, np.ndarray]:
    """Do as `refine`, on the sets of `wide_masks`."""
    r, m, words = pas.shape
    keys = np.zeros((1 << 16, words), dtype=np.int64)
    vals = np.full(1 << 16, -1, dtype=np.int64)
    work = np.zeros((4, words), dtype=np.int64)
    state = np.ones(1, dtype=np.uint64)
    order = starts[0].copy()
    size = _wide_local(pas, chs, ancs, order, np.ones(m, dtype=np.bool_), keys, vals, work)
    for k in range(1, starts.shape[0]):
        s = starts[k].copy()
        new = _wide_local(pas, chs, ancs, s, np.ones(m, dtype=np.bool_), keys, vals, work)
        if new < size:
            size, order = new, s
    par = np.zeros((m, m), dtype=np.bool_)
    prefix = np.zeros(words, dtype=np.int64)
    base = np.zeros((r, words), dtype=np.int64)
    stale = 0
    while stale < patience and size > floor:
        stale += 1
        prefix[:] = 0
        base[:] = 0
        for y in order:
            _wide_reach(pas, chs, ancs, y, prefix, base, work)
            for x in range(m):
                par[y, x] = (work[0, x // _WORD] >> (x % _WORD)) & 1
            prefix[y // _WORD] |= 1 << (y % _WORD)
            for d in range(r):
                for x in range(words):
                    base[d, x] |= ancs[d, y, x]
        moved = np.zeros(m, dtype=np.bool_)
        s = _perturbed(par, state, moved)
        new = _wide_local(pas, chs, ancs, s, moved, keys, vals, work)
        if new < size:
            stale = 0
        if new <= size:
            size, order = new, s
    return size, order
