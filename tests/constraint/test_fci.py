"""FCI against the true PAG, and its estimator."""

import numpy as np
import pandas as pd
import pytest

from _mags import ancestors, classes, oracle, pag_of, random_latent
from causalbase import FCI, Bootstrap, Knowledge
from causalbase.constraint import CITest, DSeparation, FisherZ, fci, pc
from causalbase.graph import DAG, CycleError, dag_to_pag
from causalbase.metrics import shd


def test_the_oracle_leaves_out_what_is_latent():
    test = DSeparation(DAG.from_edges(4, [(1, 0), (1, 2), (2, 3)]), latent=[1])
    assert test.n_vars == 3 and test.names == ("x0", "x2", "x3")
    assert test.pvalue(0, 1) == 0.0 and test.pvalue(0, 2, [1]) == 1.0


@pytest.mark.parametrize("n", [2, 3, 4])
def test_every_graph_of_a_few_variables(n):
    for group in classes(n):
        dag, latent = oracle(n, group[0])
        assert np.array_equal(fci(DSeparation(dag, latent=latent)).pag.marks, pag_of(n, group))


@pytest.mark.parametrize("seed", range(40))
def test_random_graphs(seed):
    n, latent = 7 + seed % 4, 3 + seed % 3
    dag = random_latent(n, latent, int(1.4 * (n + latent)) + seed % 5, seed)
    hidden = range(n, n + latent)
    assert fci(DSeparation(dag, latent=hidden)).pag == dag_to_pag(dag, hidden)


@pytest.mark.parametrize("seed", range(30))
def test_separations_beyond_the_neighbours(seed):
    """0 and 4 are only apart given 1, 2 and 3, and 2 is next to neither (Spirtes et al., 2000).

    PC keeps the edge. The other variables hang from these at random.
    """
    edges = [(5, 0), (5, 1), (6, 3), (6, 4), (2, 1), (2, 3), (1, 4), (3, 0)]
    rng = np.random.default_rng(seed)
    n = 7 if seed == 0 else 11
    for v in range(7, n):
        for u in rng.choice(v, 2, replace=False).tolist():
            edges.append((u, v) if u > 4 or rng.random() < 0.5 else (v, u))
    try:
        dag = DAG.from_edges(n, edges)
    except CycleError:
        pytest.skip("not a DAG")
    result = fci(DSeparation(dag, latent=[5, 6]), max_dsep_size=None)
    assert result.pag == dag_to_pag(dag, [5, 6])
    if seed == 0:
        assert result.n_removed_later == 1 and result.sepsets[(0, 4)] == (1, 2, 3)
        assert pc(DSeparation(dag, latent=[5, 6])).cpdag.adjacency()[[0, 4], [4, 0]].any()


@pytest.mark.parametrize("n", [3, 4])
def test_the_order_in_time(n):
    """What the graphs of a class share when the last variables cannot cause the first ones."""
    rng = np.random.default_rng(0)
    groups = classes(n)
    for k in rng.permutation(len(groups)):
        group = groups[k]
        dag, latent = oracle(n, group[0])
        moments = {v: int(m) for v, m in enumerate(rng.integers(3, size=n))}

        def agrees(graph, moments=moments):
            reach = ancestors(n, graph)
            return all(
                not reach[u, v] for u in range(n) for v in range(n) if moments[u] > moments[v]
            )

        left = [graph for graph in group if agrees(graph)]
        if left and agrees(group[0]):
            result = fci(DSeparation(dag, latent=latent), knowledge=Knowledge(tiers=moments))
            assert np.array_equal(result.pag.marks, pag_of(n, left)), (group[0], moments)


def test_nothing_is_tested_given_what_comes_later():
    dag = random_latent(8, 4, 18, seed=5)
    moments = {v: v // 3 for v in range(8)}
    oracle_test, asked = DSeparation(dag, latent=range(8, 12)), []

    class Recorder(CITest):
        n_vars, names = oracle_test.n_vars, oracle_test.names

        def test(self, x, y, cond=()):
            asked.append((x, y, *cond))
            return oracle_test.test(x, y, cond)

    fci(Recorder(), knowledge=Knowledge(tiers=moments))
    assert any(len(q) > 2 for q in asked)
    assert all(moments[v] <= max(moments[x], moments[y]) for x, y, *cond in asked for v in cond)


def test_only_an_order_is_known():
    test = DSeparation(DAG.from_edges(3, [(0, 1), (1, 2)]))
    assert fci(test, knowledge=Knowledge(roots=[0])).pag.edges() == [(0, "o->", 1), (1, "-->", 2)]
    with pytest.raises(ValueError, match="tiers, roots and leaves"):
        fci(test, knowledge=Knowledge(required_arcs=[(0, 1)]))


def _sample(dag, rows, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((rows, dag.num_nodes))
    for v in dag.topological_order():
        x[:, v] = rng.normal(size=rows)
        for u in sorted(dag.parents(v)):
            x[:, v] += rng.choice([-1, 1]) * rng.uniform(0.6, 1.2) * x[:, u]
    return x


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_the_compiled_levels_do_what_one_test_at_a_time_does(n_jobs):
    dag = random_latent(12, 4, 26, seed=3)
    fast = FisherZ(_sample(dag, 400, seed=0)[:, :12], n_jobs=n_jobs)

    class Slow(CITest):
        n_vars, names = fast.n_vars, fast.names

        def test(self, x, y, cond=()):
            return fast.test(x, y, cond)

    a, b = fci(fast, 0.05), fci(Slow(), 0.05)
    assert a.pag == b.pag and (a.sepsets, a.n_tests) == (b.sepsets, b.n_tests)


@pytest.mark.parametrize("seed", range(8))
def test_a_sample_never_gives_a_directed_cycle(seed):
    dag = random_latent(12, 4, 28, seed)
    pag = fci(FisherZ(_sample(dag, 150, seed)[:, :12]), 0.1).pag
    DAG.from_edges(12, pag.directed_edges())  # raises if there is one


def test_the_second_search_stops_at_the_size_it_is_told():
    dag = DAG.from_edges(7, [(5, 0), (5, 1), (6, 3), (6, 4), (2, 1), (2, 3), (1, 4), (3, 0)])
    oracle_test = DSeparation(dag, latent=[5, 6])  # 0 and 4 are apart given three variables
    assert fci(oracle_test, max_dsep_size=2).n_removed_later == 0
    assert fci(oracle_test, max_dsep_size=3).n_removed_later == 1
    assert fci(oracle_test, max_cond_size=2).n_removed_later == 0

    x = _sample(random_latent(14, 4, 34, seed=1), 300, seed=1)[:, :14]
    test = FisherZ(x)
    tests = [fci(test, max_dsep_size=size).n_tests for size in (0, 1, 2, 3, 4, None)]
    assert tests == sorted(tests) and tests[3] < tests[4] < tests[5]
    assert tests[0] == pc(test).n_tests
    assert fci(test).n_tests == tests[3] == FCI().fit(x).n_tests_
    assert FCI(max_dsep_size=1).fit(x).n_tests_ == tests[1]


def test_the_estimator():
    dag = DAG.from_edges(5, [(0, 1), (3, 2), (4, 1), (4, 2)])
    frame = pd.DataFrame(_sample(dag, 4000, seed=0)[:, :4], columns=list("abcd"))
    model = FCI(alpha=0.01).fit(frame)
    assert model.pag_ == dag_to_pag(dag, [4])
    assert model.adjacency_.loc["a", "b"] == 2 and model.adjacency_.loc["b", "a"] == 1
    assert model.sepsets_[("a", "c")] == () and model.n_tests_ > 0
    assert model.feature_names_in_.tolist() == list("abcd") and model.n_features_in_ == 4
    assert repr(model) == "FCI(alpha=0.01)"
    gaps = frame.mask(np.random.default_rng(0).random(frame.shape) < 0.1)
    assert FCI(alpha=0.01, missing="em").fit(gaps).pag_ == model.pag_
    tiers = FCI(alpha=0.01, knowledge=Knowledge(roots=["a"])).fit(frame)
    assert tiers.pag_ == model.pag_
    with pytest.raises(ValueError, match="alpha"):
        FCI(alpha=2).fit(frame)
    with pytest.raises(ValueError, match="max_cond_size"):
        FCI(max_cond_size=-1).fit(frame)
    with pytest.raises(ValueError, match="max_dsep_size"):
        FCI(max_dsep_size=-1).fit(frame)
    with pytest.raises(TypeError, match="FCI"):
        Bootstrap(FCI()).fit(frame)


def test_the_distance_between_two():
    dag = DAG.from_edges(5, [(0, 1), (3, 2), (4, 1), (4, 2)])
    known, blind = dag_to_pag(dag, [4]), dag_to_pag(DAG.from_edges(4, [(0, 1), (3, 2)]))
    assert shd(known, known) == 0 and shd(known, blind) == 3
    with pytest.raises(TypeError, match="PAG"):
        shd(known, DAG(4))
