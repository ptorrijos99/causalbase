"""Every maximal ancestral graph over a few variables, and the true PAG of each class.

By enumeration, straight from the definitions, to check what works by rules.
A graph is a dict from pairs ``u < v`` to ``(mark at u, mark at v)``.
"""

import functools
import itertools

import numpy as np

from causalbase.graph import DAG

CIRCLE, ARROW, TAIL = 1, 2, 3
KINDS = ((TAIL, ARROW), (ARROW, TAIL), (ARROW, ARROW))


def ancestors(n, graph):
    """Return the matrix of who is an ancestor of whom, oneself included."""
    reach = np.eye(n, dtype=bool)
    for (u, v), kind in graph.items():
        if kind == (TAIL, ARROW):
            reach[u, v] = True
        elif kind == (ARROW, TAIL):
            reach[v, u] = True
    for k in range(n):
        reach |= np.outer(reach[:, k], reach[k])
    return reach


def canonical(n, graph):
    """Return a DAG with a latent variable, numbered from `n`, for each edge ``u <-> v``."""
    edges, m = [], n
    for (u, v), kind in graph.items():
        if kind == (TAIL, ARROW):
            edges.append((u, v))
        elif kind == (ARROW, TAIL):
            edges.append((v, u))
        else:
            edges += [(m, u), (m, v)]
            m += 1
    return m, edges


def separated(m, edges, x, y, cond):
    """Return whether `cond` d-separates `x` from `y`, by the moral graph of their ancestors."""
    parents = [[u for u, w in edges if w == v] for v in range(m)]
    keep, stack = {x, y, *cond}, [x, y, *cond]
    while stack:
        for p in parents[stack.pop()]:
            if p not in keep:
                keep.add(p)
                stack.append(p)
    near = {v: set() for v in keep}
    for v in keep:
        for p, q in itertools.combinations([v, *parents[v]], 2):
            near[p].add(q)
            near[q].add(p)
    seen, stack = {x}, [x]
    while stack:
        for w in near[stack.pop()]:
            if w == y:
                return False
            if w not in seen and w not in cond:
                seen.add(w)
                stack.append(w)
    return True


def questions(n):
    """Return every ``(x, y, set)`` that a test can be asked about `n` variables."""
    return [
        (x, y, c)
        for x, y in itertools.combinations(range(n), 2)
        for k in range(n - 1)
        for c in itertools.combinations([v for v in range(n) if v not in (x, y)], k)
    ]


def independences(m, edges, n):
    """Return the questions about the first `n` variables that are true."""
    return frozenset(q for q in questions(n) if separated(m, edges, *q))


def is_ancestral(n, graph):
    """Return whether no node has an arrowhead from a descendant."""
    reach = ancestors(n, graph)
    return all(
        not (mark_u == ARROW and reach[u, v]) and not (mark_v == ARROW and reach[v, u])
        for (u, v), (mark_u, mark_v) in graph.items()
    )


def pag_of(n, graphs):
    """Return the marks that all of `graphs`, with the same edges, share, and circles elsewhere."""
    marks = np.zeros((n, n), dtype=np.int8)
    for u, v in graphs[0]:
        for i, j, end in ((v, u, 0), (u, v, 1)):
            found = {graph[(u, v)][end] for graph in graphs}
            marks[i, j] = found.pop() if len(found) == 1 else CIRCLE
    return marks


@functools.cache
def classes(n):
    """Return, for each Markov equivalence class of MAGs over `n` variables, its members."""
    pairs = list(itertools.combinations(range(n), 2))
    out = {}
    for kinds in itertools.product((None, *KINDS), repeat=len(pairs)):
        graph = {pair: kind for pair, kind in zip(pairs, kinds, strict=True) if kind is not None}
        if not is_ancestral(n, graph):
            continue
        model = independences(*canonical(n, graph), n)
        if {(x, y) for x, y, _ in model} == set(pairs) - set(graph):  # maximal
            out.setdefault(model, []).append(graph)
    return list(out.values())


def members(n, model):
    """Return the MAGs over `n` variables with the independences of `model`."""
    pairs = set(itertools.combinations(range(n), 2))
    edges = sorted(pairs - {(x, y) for x, y, _ in model})
    asked = questions(n)
    out = []
    for kinds in itertools.product(KINDS, repeat=len(edges)):
        graph = dict(zip(edges, kinds, strict=True))
        if is_ancestral(n, graph):
            m, arcs = canonical(n, graph)
            if all(separated(m, arcs, *q) == (q in model) for q in asked):
                out.append(graph)
    return out


def oracle(n, graph):
    """Return a DAG that `graph` stands for, and its latent variables."""
    m, edges = canonical(n, graph)
    return DAG.from_edges(m, edges), range(n, m)


def random_latent(n, latent, n_edges, seed):
    """Return a random DAG of `n` observed variables and then `latent` that are not."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n + latent)
    pairs = [(i, j) for i in range(n + latent) for j in range(i + 1, n + latent)]
    chosen = rng.choice(len(pairs), n_edges, replace=False)
    return DAG.from_edges(
        n + latent, [(int(order[pairs[k][0]]), int(order[pairs[k][1]])) for k in chosen]
    )
