"""Total effects, against the models that the data come from."""

import itertools
import re

import numpy as np
import pandas as pd
import pytest

from _linear import Linear, members, random_dag, told
from causalbase.data import as_discrete
from causalbase.effects import adjustment_set, possible_effects, total_effect
from causalbase.exceptions import CausalBaseError, NotIdentifiedError
from causalbase.graph import DAG, PDAG, dag_to_cpdag, dag_to_pag

TRIANGLE = DAG.from_edges(3, [(0, 1), (0, 2), (1, 2)])


def sample_with(cov, n_rows=200, seed=0):
    """Return data whose covariance matrix is exactly `cov`."""
    z = np.random.default_rng(seed).normal(size=(n_rows, len(cov)))
    z -= z.mean(axis=0)
    z = z @ np.linalg.inv(np.linalg.cholesky(z.T @ z / n_rows)).T
    return z @ np.linalg.cholesky(cov).T


@pytest.mark.parametrize("seed", range(10))
def test_the_effect_of_a_linear_model(seed):
    dag = random_dag(6, 9, seed)
    model = Linear(6, dag.edges(), seed)
    data = sample_with(model.cov)
    for x, y in itertools.permutations(range(6), 2):
        for graph in (dag, dag_to_cpdag(dag)):
            try:
                effect = total_effect(graph, data, x, y)
            except NotIdentifiedError:
                assert graph is not dag and adjustment_set(graph, x, y) is None
                continue
            assert effect.value == pytest.approx(model.effects[x, y], abs=1e-9)


@pytest.mark.parametrize("seed", range(30))
def test_every_effect_of_a_class_once(seed):
    """Those of its DAGs, each with the regression on the parents of the cause."""
    n = 5 + seed % 2
    dag = random_dag(n, n + seed % 4, seed)
    pdag = told(dag, seed % 3, seed)
    model = Linear(n, dag.edges(), seed)
    data = sample_with(model.cov)
    dags = members(pdag)
    for x, y in itertools.permutations(range(n), 2):
        true = [
            0.0 if y in d.parents(x) else model.slope(x, y, sorted(d.parents(x)))[0] for d in dags
        ]
        found = possible_effects(pdag, data, x, y)
        values = [effect.value for effect in found]
        assert np.allclose(np.unique(np.round(true, 7)), np.unique(np.round(values, 7)))
        settled = [frozenset(effect.graph.directed_edges()) for effect in found]
        assert len(set(settled)) == len(found)
        # Each stands for some of the DAGs, and each DAG is in one.
        inside = [sum(arcs <= set(d.edges()) for arcs in settled) for d in dags]
        assert inside == [1] * len(dags)


def test_no_effect_comes_twice():
    """Whatever the class, there are as many as different ones."""
    for seed in range(40):
        dag = random_dag(6, 8, seed)
        model = Linear(6, dag.edges(), seed)
        data = sample_with(model.cov)
        for x, y in itertools.permutations(range(6), 2):
            values = [e.value for e in possible_effects(dag_to_cpdag(dag), data, x, y)]
            assert len(np.unique(np.round(values, 7))) == len(values)


def test_a_graph_that_leaves_no_doubt():
    data = np.random.default_rng(0).normal(size=(50, 3))
    (only,) = possible_effects(TRIANGLE, data, 1, 2)
    assert only == total_effect(TRIANGLE, data, 1, 2)
    with pytest.raises(TypeError, match="PAG"):
        possible_effects(dag_to_pag(TRIANGLE), data, 1, 2)


def noise(rng, scale):
    return scale * rng.standard_exponential(len(scale)) - scale


@pytest.mark.parametrize("uneven", [False, True])
def test_the_interval_has_the_effect_as_often_as_it_says(uneven):
    rng, hits = np.random.default_rng(1), 0
    for _ in range(500):
        a = rng.normal(size=400)
        b = 0.8 * a + rng.normal(size=400)
        scale = np.exp(0.4 * b) if uneven else np.ones(400)
        c = 0.5 * b - a + noise(rng, scale)
        low, high = total_effect(TRIANGLE, np.column_stack([a, b, c]), 1, 2).interval()
        hits += low < 0.5 < high
    assert 0.92 < hits / 500 < 0.98


def patients(n_rows, seed=0):
    """Return a treatment given more often to the old, who get better less."""
    rng = np.random.default_rng(seed)
    age = rng.normal(60, 10, n_rows)
    treated = rng.random(n_rows) < 1 / (1 + np.exp(-(age - 60) / 10))
    weight = rng.choice(["high", "low", "mid"], n_rows)
    score = 100 - age + 8 * treated + 3 * (weight == "low") + rng.normal(0, 5, n_rows)
    return pd.DataFrame({"age": age, "treated": treated, "weight": weight, "score": score})


CLINIC = DAG.from_edges(4, [(0, 1), (0, 3), (1, 3), (2, 3)])


def test_a_treatment_and_an_amount():
    effect = total_effect(CLINIC, patients(4000), "treated", "score")
    assert effect.adjustment == ("age", "weight")
    assert abs(effect.value - 8) < 3 * effect.standard_error < 1
    back = total_effect(CLINIC, patients(4000), "treated", "score", levels=("True", "False"))
    assert back.value == pytest.approx(-effect.value)


def test_a_category_of_three_levels():
    data = patients(4000)
    with pytest.raises(ValueError, match="levels.*high.*low.*mid"):
        total_effect(CLINIC, data, "weight", "score")
    effect = total_effect(CLINIC, data, "weight", "score", levels=("mid", "low"))
    assert abs(effect.value - 3) < 3 * effect.standard_error
    none = total_effect(CLINIC, data, "weight", "score", levels=("mid", "high"))
    assert abs(none.value) < 3 * none.standard_error


def test_the_effect_of_some_units():
    data = patients(500)
    one = total_effect(CLINIC, data, "age", "score")
    ten = total_effect(CLINIC, data, 0, 3, levels=(50, 60))
    assert one.adjustment == ("weight",)
    assert ten.value == pytest.approx(10 * one.value)
    assert ten.standard_error == pytest.approx(10 * one.standard_error)


def test_the_probability_of_a_category():
    data = patients(4000)
    data["well"] = data.pop("score") > 40
    effect = total_effect(CLINIC, data, "treated", "well")
    assert total_effect(CLINIC, data, "treated", "well", outcome="False").value == pytest.approx(
        -effect.value
    )
    assert 0.1 < effect.value < 0.4


def test_categories_only():
    """The formula of adjustment, by hand."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 3000)
    b = rng.random(3000) < np.array([0.2, 0.5, 0.7])[a]
    c = rng.random(3000) < 0.2 + 0.1 * a + 0.3 * b * (a > 0)
    data = pd.DataFrame({"a": a.astype(str), "b": b.astype(str), "c": c.astype(str)})
    by_hand = sum(
        (a == k).mean() * (c[(a == k) & b].mean() - c[(a == k) & ~b].mean()) for k in range(3)
    )
    effect = total_effect(TRIANGLE, data, "b", "c")
    assert effect.value == pytest.approx(by_hand)
    assert total_effect(TRIANGLE, as_discrete(data), "b", "c") == effect
    assert abs(effect.value - 0.2) < 3 * effect.standard_error
    draws = [
        total_effect(TRIANGLE, data.iloc[rng.integers(0, 3000, 3000)], "b", "c").value
        for _ in range(200)
    ]
    assert effect.standard_error == pytest.approx(np.std(draws), rel=0.2)


def test_groups_without_one_of_the_levels():
    """The old are all treated: nothing says what happens to them otherwise."""
    data = pd.DataFrame({"a": ["y"] * 40 + ["o"] * 10, "b": ["n", "s"] * 20 + ["s"] * 10})
    data["c"] = ["bad", "good", "bad", "bad"] * 10 + ["good"] * 10
    with pytest.warns(UserWarning, match="10 of the 50 rows"):
        effect = total_effect(TRIANGLE, data, "b", "c")
    assert effect.value == pytest.approx(0.5)
    data["a"] = data["b"]
    with pytest.raises(ValueError, match="no rows"):
        total_effect(TRIANGLE, data, "b", "c")


def test_fewer_variables_when_the_best_ones_leave_rows_alone():
    """What only makes the estimate more precise is not worth losing rows."""
    rng = np.random.default_rng(0)
    b = rng.random(200) < 0.5
    helps = rng.integers(0, 60, 200)
    data = pd.DataFrame({"a": helps.astype(str), "b": b, "c": rng.random(200) < 0.2 + 0.4 * b})
    graph = DAG.from_edges(3, [(0, 2), (1, 2)])
    assert adjustment_set(graph, 1, 2) == {0}
    effect = total_effect(graph, data, "b", "c")  # and does not warn
    assert effect.adjustment == ()
    assert effect.value == pytest.approx(data["c"][b].mean() - data["c"][~b].mean())


def test_missing_values():
    data = patients(3000)
    rng = np.random.default_rng(1)
    holed = data.mask(rng.random(data.shape) < 0.15)
    with pytest.raises(ValueError, match="missing='em'"):
        total_effect(CLINIC, holed, "treated", "score")
    whole = total_effect(CLINIC, data, "treated", "score")
    effect = total_effect(CLINIC, holed, "treated", "score", missing="em")
    assert abs(effect.value - 8) < 3 * effect.standard_error
    assert whole.standard_error < effect.standard_error < 2 * whole.standard_error
    assert total_effect(CLINIC, holed, "treated", "score", missing="em") == effect
    low = total_effect(CLINIC, holed, "weight", "score", levels=("low", "high"), missing="em")
    assert abs(low.value + 3) < 3 * low.standard_error
    same = total_effect(CLINIC, data, "treated", "score", missing="em")
    assert same == whole


def test_what_the_graph_says_is_zero():
    effect = total_effect(TRIANGLE, np.random.default_rng(0).normal(size=(20, 3)), 2, 1)
    assert (effect.value, effect.standard_error, effect.adjustment) == (0.0, 0.0, None)
    assert effect.interval() == (0.0, 0.0)


def test_effects_that_the_graph_does_not_give():
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 3)), columns=list("abc"))
    with pytest.raises(NotIdentifiedError, match="possible_effects") as caught:
        total_effect(dag_to_cpdag(TRIANGLE), data, "a", "b")
    assert isinstance(caught.value, CausalBaseError) and isinstance(caught.value, ValueError)
    with pytest.raises(NotIdentifiedError, match="latent"):
        total_effect(dag_to_pag(TRIANGLE), data, "a", "b")
    with pytest.raises(NotIdentifiedError, match="'a'"):
        total_effect(TRIANGLE, data, "b", "c", exclude=["a"])


def test_what_is_refused():
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 3)), columns=list("abc"))
    with pytest.raises(ValueError, match="'z'"):
        total_effect(TRIANGLE, data, "z", "c")
    with pytest.raises(ValueError, match="4 nodes.*3 variables"):
        total_effect(DAG(4), data, "a", "c")
    with pytest.raises(ValueError, match="outcome"):
        total_effect(TRIANGLE, data, "a", "c", outcome="yes")
    with pytest.raises(ValueError, match="level"):
        total_effect(TRIANGLE, data.assign(a="u"), "a", "c")
    with pytest.raises(ValueError, match="'q'.*not a level"):
        total_effect(CLINIC, patients(50), "weight", "score", levels=("mid", "q"))
    with pytest.raises(ValueError, match="rows"):
        total_effect(TRIANGLE, data.iloc[:3], "b", "c")
    with pytest.raises(ValueError, match="follows from"):
        total_effect(TRIANGLE, data.assign(b=2 * data["a"]), "b", "c")
    with pytest.raises(ValueError, match="level"):
        total_effect(TRIANGLE, data, "b", "c").interval(1.5)


def test_repr():
    pdag = PDAG(2)
    pdag.add_undirected(0, 1)
    data = pd.DataFrame({"a": [0.0, 1, 2, 3], "b": [0.0, 2, 1, 3]})
    first, second = possible_effects(pdag, data, "a", "b")
    assert re.fullmatch(r"Effect\(0\.8 \+- [\d.]+, adjusting for nothing\)", repr(first))
    assert repr(second) == "Effect(0, by the graph)"
