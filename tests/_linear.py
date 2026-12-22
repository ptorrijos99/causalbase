"""Whether a set of variables gives an effect, judged by a linear model and not by the graph.

In a linear Gaussian model with coefficients drawn at random, the regression of
an effect on its cause and a set of variables gives the total effect if the set
is a valid adjustment, and otherwise it does not, except by a coincidence of
probability zero (Perkovic et al., 2018).
"""

import itertools

import numpy as np

from causalbase.graph import DAG, PDAG, dag_to_cpdag
from causalbase.graph.cpdag import apply_meek_rules


class Linear:
    """The covariance matrix and the total effects of a random linear model on a graph."""

    def __init__(self, n, edges, seed=0):
        rng = np.random.default_rng(seed)
        B = np.zeros((n, n))
        for u, v in edges:
            B[u, v] = rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
        self.effects = np.linalg.inv(np.eye(n) - B)
        self.cov = self.effects.T @ np.diag(rng.uniform(0.5, 1.5, n)) @ self.effects

    def slope(self, x, y, adjustment):
        """Return the coefficient of `x`, and the asymptotic variance of its estimate."""
        given = [x, *adjustment]
        inverse = np.linalg.inv(self.cov[np.ix_(given, given)])
        slopes = inverse @ self.cov[given, y]
        return slopes[0], (self.cov[y, y] - self.cov[given, y] @ slopes) * inverse[0, 0]

    def valid(self, x, y, adjustment):
        """Return whether the regression gives the total effect."""
        return abs(self.slope(x, y, adjustment)[0] - self.effects[x, y]) < 1e-9


def subsets(items):
    """Return every subset of `items`."""
    items = list(items)
    return [c for k in range(len(items) + 1) for c in itertools.combinations(items, k)]


def random_dag(n, n_edges, seed):
    """Return a random DAG."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    pairs = list(itertools.combinations(range(n), 2))
    chosen = rng.choice(len(pairs), min(n_edges, len(pairs)), replace=False)
    return DAG.from_edges(n, [(int(order[pairs[k][0]]), int(order[pairs[k][1]])) for k in chosen])


def told(dag, n_known, seed):
    """Return the class of `dag`, once `n_known` of the directions it leaves open are known."""
    rng = np.random.default_rng(seed)
    out = dag_to_cpdag(dag)
    for _ in range(n_known):
        left = out.undirected_edges()
        if not left:
            break
        u, v = left[rng.integers(len(left))]
        out.orient(*((u, v) if dag.has_edge(u, v) else (v, u)))
        apply_meek_rules(out)
    return out


def members(pdag):
    """Return every DAG that `pdag` stands for."""
    target = dag_to_cpdag(pdag.to_dag())
    kept, left = pdag.directed_edges(), pdag.undirected_edges()
    out = []
    for flips in itertools.product((False, True), repeat=len(left)):
        edges = kept + [(v, u) if f else (u, v) for (u, v), f in zip(left, flips, strict=True)]
        try:
            dag = DAG.from_edges(pdag.num_nodes, edges)
        except ValueError:
            continue
        if dag_to_cpdag(dag) == target:
            out.append(dag)
    return out


def classes_of(n):
    """Return the CPDAG of each class of DAGs over `n` variables."""
    pairs = list(itertools.combinations(range(n), 2))
    out = {}
    for kinds in itertools.product((None, 0, 1), repeat=len(pairs)):
        edges = [
            (u, v) if k else (v, u) for (u, v), k in zip(pairs, kinds, strict=True) if k is not None
        ]
        try:
            pdag = dag_to_cpdag(DAG.from_edges(n, edges))
        except ValueError:
            continue
        out[pdag.adjacency().tobytes()] = pdag
    return list(out.values())


__all__ = ["Linear", "PDAG", "classes_of", "members", "random_dag", "subsets", "told"]
