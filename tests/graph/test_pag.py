"""Partial ancestral graphs, and the one that a DAG with latent variables has."""

import numpy as np
import pytest

from _mags import (
    ARROW,
    CIRCLE,
    TAIL,
    ancestors,
    classes,
    independences,
    members,
    oracle,
    pag_of,
    random_latent,
)
from _r import rscript, run_r
from causalbase.graph import DAG, PAG, dag_to_pag
from causalbase.graph._pag_kernels import orient, possible_sets


@pytest.mark.parametrize("n", [2, 3, 4])
def test_every_graph_of_a_few_variables(n):
    """Against the marks that all the MAGs of a class share, found by listing them."""
    for group in classes(n):
        truth = pag_of(n, group)
        for graph in group[:3]:
            assert np.array_equal(dag_to_pag(*oracle(n, graph)).marks, truth), graph


@pytest.mark.parametrize("seed", range(12))
def test_five_variables(seed):
    dag = random_latent(5, 3, 9 + seed % 4, seed)
    group = members(5, independences(8, dag.edges(), 5))
    assert np.array_equal(dag_to_pag(dag, range(5, 8)).marks, pag_of(5, group))


# Graphs in which R2, the longer paths of R4, and R10 settle some mark.
@pytest.mark.parametrize(
    ("latent", "n_edges", "seed"),
    [(3, 8, 180229), (3, 8, 177093), (2, 8, 16164), (2, 9, 21828), (2, 9, 9732), (2, 9, 111372)],
)
def test_the_rules_that_few_graphs_need(latent, n_edges, seed):
    dag = random_latent(5, latent, n_edges, seed)
    group = members(5, independences(5 + latent, dag.edges(), 5))
    assert np.array_equal(dag_to_pag(dag, range(5, 5 + latent)).marks, pag_of(5, group))


def test_an_arc_that_two_others_give():
    """R8: ``0 -> 1 -> 2`` and ``0 o-> 2`` give ``0 -> 2``."""
    marks = np.array([[0, ARROW, ARROW], [TAIL, 0, ARROW], [CIRCLE, TAIL, 0]], dtype=np.int8)
    none = np.zeros(0, dtype=np.int64)
    orient(marks, np.full((3, 3), -1), none, none, np.zeros((0, 0), dtype=np.int8), True)
    assert marks[2, 0] == TAIL and marks[0, 2] == ARROW


def test_what_causes_what():
    """`causes` says yes or no only where every graph of the class agrees."""
    for group in classes(4):
        pag = PAG(pag_of(4, group))
        reach = np.array([ancestors(4, graph) for graph in group])
        for u in range(4):
            for v in range(4):
                if u != v:
                    said = pag.causes(u, v)
                    assert said is None or (reach[:, u, v] == said).all()
                    if not reach[:, u, v].any():
                        assert said is False


def test_edges():
    # The Y structure, in which 2 -> 3 has no latent common cause.
    pag = dag_to_pag(DAG.from_edges(4, [(0, 2), (1, 2), (2, 3)]))
    assert pag.edges() == [(0, "o->", 2), (1, "o->", 2), (2, "-->", 3)]
    assert pag.directed_edges() == [(2, 3)] and pag.bidirected_edges() == []
    assert pag.adjacent(2) == {0, 1, 3} and pag.num_nodes == 4
    assert pag.causes(2, 3) is True and pag.causes(3, 2) is False and pag.causes(0, 3) is None
    assert repr(pag) == "PAG(num_nodes=4, num_edges=3)"
    # Two instruments around a confounded pair.
    pag = dag_to_pag(DAG.from_edges(5, [(0, 1), (3, 2), (4, 1), (4, 2)]), latent=[4])
    assert pag.edges() == [(0, "o->", 1), (1, "<->", 2), (3, "o->", 2)]
    assert pag.bidirected_edges() == [(1, 2)]


def test_latent_variables_are_left_out_wherever_they_are():
    dag = DAG.from_edges(5, [(1, 2), (4, 3), (0, 2), (0, 3)])  # 0 is the latent one
    assert dag_to_pag(dag, [0]).edges() == [(0, "o->", 1), (1, "<->", 2), (3, "o->", 2)]
    with pytest.raises(ValueError, match="latent"):
        dag_to_pag(dag, [7])


def test_marks_are_checked_and_cannot_change():
    good = np.array([[0, 2], [1, 0]])
    pag = PAG(good)
    assert pag.edges() == [(0, "o->", 1)]
    assert pag == PAG(good) and pag != PAG(good.T) and hash(pag) == hash(PAG(good))
    with pytest.raises(ValueError):
        pag.marks[0, 1] = 1
    for bad in (
        [[0, 2], [0, 0]],
        [[1, 0], [0, 0]],
        [[0, 4], [1, 0]],
        [[0, 1, 1]],
        [[0, 3], [1, 0]],
    ):
        with pytest.raises(ValueError, match="marks"):
            PAG(bad)


def test_exports():
    pag = dag_to_pag(DAG.from_edges(5, [(0, 1), (3, 2), (4, 1), (4, 2)]), latent=[4])
    dot = pag.to_dot(list("abcd"))
    assert '"a" -> "b" [dir=both, arrowtail=odot, arrowhead=normal];' in dot
    assert '"b" -> "c" [dir=both, arrowtail=normal, arrowhead=normal];' in dot
    nx = pytest.importorskip("networkx")
    graph = pag.to_networkx(list("abcd"))
    assert isinstance(graph, nx.DiGraph) and graph.number_of_edges() == 6
    assert graph.edges["a", "b"]["mark"] == "arrow" and graph.edges["b", "a"]["mark"] == "circle"


def test_possible_separating_sets():
    """By their definition, over every path of random graphs.

    The search is over edges, so on marks that no graph has it may find a few
    more, by going through a node twice.
    """

    def by_paths(marks, x):
        out, stack = set(), [(x, v) for v in np.flatnonzero(marks[x]).tolist()]
        while stack:
            path = stack.pop()
            out.add(path[-1])
            u, v = path[-2:]
            for w in np.flatnonzero(marks[v]).tolist():
                collider = marks[u, v] == ARROW and marks[w, v] == ARROW
                if w not in path and (collider or marks[u, w]):
                    stack.append((*path, w))
        return out

    rng = np.random.default_rng(0)
    beyond = more = 0
    for _ in range(200):
        marks = np.triu(rng.integers(0, 2, (6, 6)) * rng.integers(1, 3, (6, 6)), 1)
        marks = (marks + np.triu((marks > 0) * rng.integers(1, 3, (6, 6)), 1).T).astype(np.int8)
        found = possible_sets(marks)
        for x in range(6):
            exact, got = by_paths(marks, x), set(np.flatnonzero(found[x]).tolist())
            assert exact <= got
            more += len(got - exact)
            beyond += len(exact - set(np.flatnonzero(marks[x]).tolist()))
    assert beyond > 100 and more < 0.1 * beyond


R_CODE = """
suppressPackageStartupMessages(library(pcalg))
# Independence as a partial correlation of zero in a linear model with these arcs.
exact <- function(x, y, S, suffStat) as.numeric(abs(pcorOrder(x, y, S, suffStat$C)) < 1e-9)
out <- lapply(payload, function(one) {
  B <- matrix(unlist(one$weights), nrow = one$n, byrow = TRUE)
  dimnames(B) <- list(as.character(1:one$n), as.character(1:one$n))
  A <- solve(diag(one$n) - B)
  L <- unlist(one$latent)
  C <- cov2cor(t(A) %*% A)
  pag <- dag2pag(list(C = C), exact, as((B != 0) + 0, "graphNEL"), L, alpha = 0.5)
  matrix(as.integer(pag@amat), nrow = one$n - length(L))
})
cat(jsonlite::toJSON(out))
"""
RSCRIPT = rscript("pcalg")


@pytest.mark.skipif(RSCRIPT is None, reason="needs R with the pcalg and jsonlite packages")
def test_agrees_with_pcalg(tmp_path):
    rng = np.random.default_rng(0)
    cases, found = [], []
    for case in range(40):
        n = 7 + case % 4
        arcs = np.triu(rng.random((n, n)) < 0.35, 1)
        latent = sorted(rng.choice(n, 2, replace=False).tolist())
        weights = arcs * rng.uniform(0.3, 1.0, (n, n)) * rng.choice([-1, 1], (n, n))
        cases.append({"n": n, "weights": weights.tolist(), "latent": [v + 1 for v in latent]})
        dag = DAG.from_edges(n, [(int(u), int(v)) for u, v in np.argwhere(arcs)])
        found.append(dag_to_pag(dag, latent).marks.tolist())
    theirs = run_r(RSCRIPT, R_CODE, cases, tmp_path)
    assert [i for i in range(40) if found[i] != theirs[i]] == []
