"""Adjustment sets, against linear models on every graph that a class stands for."""

import itertools

import numpy as np
import pytest

from _linear import Linear, classes_of, members, random_dag, subsets, told
from _mags import canonical, classes, pag_of
from _r import rscript, run_r
from causalbase.effects import adjustment_set, is_adjustment_set
from causalbase.graph import DAG, PAG, PDAG, dag_to_cpdag
from causalbase.graph._pag_kernels import latent_projection


def check(graph, models, observed, seed=0):
    """Compare both functions with what is true in all of `models`, for every pair and set."""
    rng = np.random.default_rng(seed)
    for x, y in itertools.permutations(observed, 2):
        rest = [v for v in observed if v not in (x, y)]
        valid = {z for z in subsets(rest) if all(m.valid(x, y, z) for m in models)}
        for z in subsets(rest):
            assert is_adjustment_set(graph, x, y, z) == (z in valid), (graph, x, y, z)
        found = adjustment_set(graph, x, y)
        assert (found is None) == (not valid), (graph, x, y)
        assert found is None or tuple(sorted(found)) in valid
        banned = [v for v in rest if rng.random() < 0.4]
        allowed = {z for z in valid if not set(z) & set(banned)}
        found = adjustment_set(graph, x, y, exclude=banned)
        assert (found is None) == (not allowed), (graph, x, y, banned)
        assert found is None or tuple(sorted(found)) in allowed


@pytest.mark.parametrize("n", [2, 3, 4])
def test_every_class_of_a_few_variables(n):
    for k, pdag in enumerate(classes_of(n)):
        dags = members(pdag)
        check(pdag, [Linear(n, d.edges(), k) for d in dags], range(n), k)
        check(dags[-1], [Linear(n, dags[-1].edges(), k)], range(n), k)


@pytest.mark.parametrize("seed", range(60))
def test_known_directions(seed):
    n = 4 + seed % 3
    pdag = told(random_dag(n, n + seed % 5, seed), 1 + seed % 2, seed)
    check(pdag, [Linear(n, d.edges(), seed) for d in members(pdag)], range(n), seed)


@pytest.mark.parametrize("seed", range(20))
def test_variables_that_cannot_be_used(seed):
    """Those not observed, in a graph that is known."""
    dag = random_dag(7, 9 + seed % 4, seed)
    model = Linear(7, dag.edges(), seed)
    for x, y in itertools.permutations(range(5), 2):
        sets = subsets(v for v in range(5) if v not in (x, y))
        valid = [set(z) for z in sets if model.valid(x, y, z)]
        found = adjustment_set(dag, x, y, exclude=[5, 6])
        assert (found is None) == (not valid)
        if found is not None:
            assert found in valid
            if adjustment_set(dag, x, y) != found:
                assert not any(z < found for z in valid)  # none of it can be left out


@pytest.mark.parametrize("seed", range(20))
def test_no_set_is_more_precise(seed):
    dag = random_dag(6, 8 + seed % 4, seed)
    for graph in (dag, dag_to_cpdag(dag)):
        model = Linear(6, dag.edges(), seed)
        for x, y in itertools.permutations(range(6), 2):
            best = adjustment_set(graph, x, y)
            if best is None or abs(model.effects[x, y]) < 1e-9:
                continue
            variance = model.slope(x, y, best)[1]
            for z in subsets(v for v in range(6) if v not in (x, y)):
                if is_adjustment_set(graph, x, y, z):
                    assert variance <= model.slope(x, y, z)[1] + 1e-12


def confounded(n, graph):
    """Return DAGs that a MAG stands for: with and without a common cause behind each arc."""
    m, edges = canonical(n, graph)

    def marks(m, edges):
        hidden = np.arange(m) >= n
        return latent_projection(DAG.from_edges(m, edges).adjacency(), hidden)[:n, :n]

    out = [(m, edges)]
    for u, v in [e for e in edges if max(e) < n]:
        more = [*edges, (m, u), (m, v)]
        if np.array_equal(marks(m + 1, more), marks(m, edges)):
            out.append((m + 1, more))
    return out


@pytest.mark.parametrize("n", [2, 3, 4])
def test_latent_variables(n):
    for k, group in enumerate(classes(n)):
        models = [Linear(*dag, k) for graph in group for dag in confounded(n, graph)]
        check(PAG(pag_of(n, group)), models, range(n), k)


PCALG = """
suppressMessages(library(pcalg))
out <- lapply(payload, function(q) {
  n <- q$n; amat <- matrix(unlist(q$amat), n, n, byrow = TRUE)
  dimnames(amat) <- list(1:n, 1:n)
  lapply(q$asked, function(a) gac(amat, a[[1]], a[[2]], unlist(a[[3]]), type = q$type)$gac)
})
cat(jsonlite::toJSON(out, auto_unbox = TRUE))
"""


@pytest.mark.skipif(rscript("pcalg") is None, reason="needs R with pcalg")
def test_agrees_with_pcalg(tmp_path):
    """On DAGs and CPDAGs of more variables than can be enumerated.

    With known directions and with latent variables pcalg 2.7.12 gives another
    answer now and then, and not that of the graphs that the class stands for.
    """
    payload, ours = [], []
    for seed in range(16):
        rng = np.random.default_rng(seed)
        dag = random_dag(9, 10 + seed % 5, seed)
        kind = ("dag", "cpdag")[seed % 2]
        graph = dag if kind == "dag" else dag_to_cpdag(dag)
        amat = graph.adjacency().T  # at [v, u] whether u -> v
        n, asked = graph.num_nodes, []
        for x, y in itertools.permutations(range(n), 2):
            best = adjustment_set(graph, x, y)
            z = [v for v in range(n) if v not in (x, y) and rng.random() < 0.4]
            for given in (z, *([] if best is None else [sorted(best)])):
                asked.append([x + 1, y + 1, [v + 1 for v in given]])
                ours.append(is_adjustment_set(graph, x, y, given))
        payload.append(
            {"n": n, "type": kind, "amat": np.asarray(amat, int).tolist(), "asked": asked}
        )
    theirs = run_r(rscript("pcalg"), PCALG, payload, tmp_path)
    assert [v for part in theirs for v in part] == ours
    assert 300 < sum(ours) < len(ours) - 300


def test_a_cause_of_the_treatment():
    """Nothing makes the effect of a variable on its own cause come out as zero."""
    assert adjustment_set(DAG.from_edges(2, [(0, 1)]), 1, 0) is None
    assert adjustment_set(DAG(2), 1, 0) == frozenset()


def test_a_class_not_closed_under_the_rules():
    """A direction added by hand has consequences: here, ``1 -> 2``."""
    pdag = PDAG(3)
    pdag.add_directed(0, 1)
    pdag.add_undirected(1, 2)
    assert adjustment_set(pdag, 1, 2) == frozenset()
    assert pdag.undirected_edges() == [(1, 2)]  # and it is not written to


@pytest.mark.parametrize(
    ("args", "match"),
    [((0, 0), "same"), ((0, 3), "node"), ((-1, 2), "node"), ((0, 1, [1]), "either")],
)
def test_what_is_not_a_question(args, match):
    with pytest.raises(ValueError, match=match):
        is_adjustment_set(DAG(3), *(args if len(args) == 3 else (*args, [])))


def test_a_graph_of_no_class():
    pdag = PDAG(4)
    for u, v in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        pdag.add_undirected(u, v)
    with pytest.raises(ValueError, match="no consistent DAG extension"):
        adjustment_set(pdag, 0, 2)
    marks = np.where(pdag.adjacency() | pdag.adjacency().T, 1, 0)
    with pytest.raises(ValueError, match="PAG"):
        adjustment_set(PAG(marks), 0, 2)
