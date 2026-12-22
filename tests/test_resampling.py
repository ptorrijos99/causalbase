"""How often an estimator learns each edge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causalbase import GES, PC, RCD, Bootstrap, OrderSearch
from causalbase.data import as_discrete
from causalbase.datasets import load_asia
from causalbase.exceptions import NotFittedError
from causalbase.graph import PDAG


def _collider(n_rows: int = 1500, seed: int = 0) -> pd.DataFrame:
    """``a -> c <- b``, and ``d`` apart, with no correlation in the sample but theirs."""
    e = np.random.default_rng(seed).normal(size=(n_rows, 4))
    e = np.linalg.qr(e - e.mean(axis=0))[0] * np.sqrt(n_rows)
    c = e[:, 0] + e[:, 1] + 0.5 * e[:, 2]
    return pd.DataFrame({"a": e[:, 0], "b": e[:, 1], "c": c, "d": e[:, 3]})


class Scripted:
    """An estimator that learns the graphs it was given, one after another."""

    graphs: list[np.ndarray] = []
    seen: list[pd.DataFrame] = []

    def __init__(self, first: int = 0) -> None:
        self.first = first

    def get_params(self, deep: bool = True) -> dict[str, int]:
        return {"first": self.first}

    def fit(self, X: pd.DataFrame) -> Scripted:
        self.adjacency_ = pd.DataFrame(
            Scripted.graphs[len(Scripted.seen)], index=X.columns, columns=X.columns
        )
        Scripted.seen.append(X)
        return self


def _script(*edge_lists: str) -> None:
    """Each string lists the edges of one graph: ``"ab b-c"`` is ``a -> b`` and ``b - c``."""
    Scripted.seen, Scripted.graphs = [], []
    for edges in edge_lists:
        A = np.zeros((3, 3), dtype=int)
        for edge in edges.split():
            u, v = "abc".index(edge[0]), "abc".index(edge[-1])
            A[u, v] = 1
            if "-" in edge:
                A[v, u] = 1
        Scripted.graphs.append(A)


def _edges(graph: PDAG) -> int:
    return len(graph.directed_edges()) + len(graph.undirected_edges())


def _three() -> pd.DataFrame:
    return pd.DataFrame(np.arange(30.0).reshape(10, 3), columns=list("abc"))


def test_frequencies_count_the_graphs_learned() -> None:
    _script("ab bc", "ab b-c", "ba", "ab bc")
    model = Bootstrap(Scripted(), n_resamples=4, random_state=0).fit(_three())
    F = model.edge_frequencies_
    assert list(F.index) == list(F.columns) == ["a", "b", "c"]
    assert F.loc["a", "b"] == F.loc["b", "a"] == 1.0
    assert F.loc["b", "c"] == F.loc["c", "b"] == 0.75
    assert F.loc["a", "c"] == 0.0 and F.loc["a", "a"] == 0.0
    D = model.arrow_frequencies_
    assert D.loc["a", "b"] == 0.75 and D.loc["b", "a"] == 0.25
    assert D.loc["b", "c"] == 0.5 and D.loc["c", "b"] == 0.0


def test_the_graph_keeps_the_edges_and_directions_most_resamples_share() -> None:
    _script("ab b-c", "ab b-c", "ab bc", "ab a-c")
    model = Bootstrap(Scripted(), n_resamples=4, random_state=0).fit(_three())
    expected = PDAG(3)
    expected.add_directed(0, 1)
    expected.add_undirected(1, 2)
    assert model.graph_ == expected
    assert model.adjacency_.loc["a", "b"] == 1 and model.adjacency_.loc["b", "a"] == 0
    # A lower threshold lets the rarer edge in.
    assert _edges(model.graph(0.2)) == 3
    assert _edges(model.graph(1.0)) == 1


def test_directions_that_would_close_a_cycle_are_left_out() -> None:
    # Each arrow is in two of three graphs, and the three together are a cycle.
    _script("ab bc", "bc ca", "ca ab")
    graph = Bootstrap(Scripted(), n_resamples=3, random_state=0).fit(_three()).graph_
    assert len(graph.directed_edges()) == 2 and len(graph.undirected_edges()) == 1


def test_the_edge_table_lists_edges_by_frequency() -> None:
    _script("ab bc", "ab b-c", "ab", "ba")
    model = Bootstrap(Scripted(), n_resamples=4, random_state=0).fit(_three())
    table = model.edges_
    assert list(table.columns) == ["from", "to", "frequency", "forward", "backward"]
    assert table.iloc[0].tolist() == ["a", "b", 1.0, 0.75, 0.25]
    assert table.iloc[1].tolist() == ["b", "c", 0.5, 0.25, 0.0]
    assert len(table) == 2


def test_resamples_are_drawn_as_asked() -> None:
    X = _three()
    _script(*["ab"] * 3)
    Bootstrap(Scripted(), n_resamples=3, random_state=0).fit(X)
    assert all(len(seen) == 10 for seen in Scripted.seen)
    assert any(seen["a"].duplicated().any() for seen in Scripted.seen)
    _script(*["ab"] * 3)
    Bootstrap(Scripted(), n_resamples=3, sample_size=0.5, replace=False, random_state=0).fit(X)
    assert all(len(seen) == 5 and not seen["a"].duplicated().any() for seen in Scripted.seen)


@pytest.mark.parametrize(
    "estimator",
    [
        GES(criterion="gaussian_bic"),
        PC(),
        OrderSearch(criterion="gaussian_bic", max_iter=1, time_limit=None, random_state=0),
    ],
    ids=["GES", "PC", "OrderSearch"],
)
def test_finds_a_collider_with_the_estimators_of_the_package(estimator) -> None:
    X = _collider()
    model = Bootstrap(estimator, n_resamples=10, random_state=0).fit(X)
    assert model.edge_frequencies_.loc["a", "c"] == model.edge_frequencies_.loc["b", "c"] == 1.0
    assert model.edge_frequencies_.loc["a", "b"] < 0.5
    assert {(0, 2), (1, 2)} <= set(model.graph_.directed_edges())
    assert not hasattr(estimator, "adjacency_")  # the estimator given is left as it was


def test_the_result_does_not_depend_on_n_jobs() -> None:
    X = _collider(400)
    one, two = (
        Bootstrap(GES(criterion="gaussian_bic"), n_resamples=8, n_jobs=k, random_state=3).fit(X)
        for k in (1, 2)
    )
    pd.testing.assert_frame_equal(one.arrow_frequencies_, two.arrow_frequencies_)


def test_a_level_a_resample_lacks_still_counts() -> None:
    # One row has the third level of `x`; the network is scored over three levels in every
    # resample, as a DiscreteDataset's subset is.
    x = np.array(["no"] * 60 + ["yes"] * 59 + ["maybe"])
    y = np.where(x == "yes", "1", "0")
    data = as_discrete(pd.DataFrame({"x": x, "y": y}))
    frame = Bootstrap(GES(), n_resamples=5, random_state=0).fit(data.to_pandas())
    encoded = Bootstrap(GES(), n_resamples=5, random_state=0).fit(data)
    pd.testing.assert_frame_equal(frame.edge_frequencies_, encoded.edge_frequencies_)


def test_works_with_a_method_that_learns_a_dag() -> None:
    e = np.random.default_rng(0).laplace(size=(3000, 2))
    x = np.column_stack([e[:, 0], 0.8 * e[:, 0] + e[:, 1]])
    model = Bootstrap(RCD(), n_resamples=5, random_state=0).fit(x)
    assert model.arrow_frequencies_.loc["x0", "x1"] == 1.0


def test_refuses_bad_settings() -> None:
    X = _collider(50)
    for kwargs, match in [
        ({"n_resamples": 0}, "n_resamples"),
        ({"sample_size": 0.0}, "sample_size"),
        ({"sample_size": 1.5, "replace": False}, "sample_size"),
        ({"threshold": 1.5}, "threshold"),
        ({"n_jobs": 0}, "n_jobs"),
    ]:
        with pytest.raises(ValueError, match=match):
            Bootstrap(GES(criterion="gaussian_bic"), **kwargs).fit(X)
    with pytest.raises(NotFittedError):
        _ = Bootstrap(GES()).adjacency_


def test_is_a_scikit_learn_estimator() -> None:
    sklearn_base = pytest.importorskip("sklearn.base")
    model = Bootstrap(GES(ess=2.0), n_resamples=7)
    copy = sklearn_base.clone(model)
    assert copy.n_resamples == 7 and copy.estimator.ess == 2.0
    assert copy.estimator is not model.estimator


def test_its_graph_can_be_drawn():
    pytest.importorskip("matplotlib").use("agg")
    from causalbase.plot import plot_graph

    model = Bootstrap(PC(), n_resamples=5, random_state=0).fit(_collider(200, 0))
    ax = plot_graph(model)
    assert {t.get_text() for t in ax.texts} >= set(model.feature_names_in_)


def test_a_direction_needs_the_agreement_asked_for():
    """Arrows one way in 7 of the 10 graphs with the edge, and the other in 3."""
    model = Bootstrap(GES(), n_resamples=10, random_state=0).fit(load_asia().data)
    model._edges = np.array([[0.0, 1.0], [1.0, 0.0]])
    model._arrows = np.array([[0.0, 0.7], [0.3, 0.0]])
    model.n_features_in_ = 2
    assert model.graph(0.5).directed_edges() == [(0, 1)]
    assert model.graph(0.5, agreement=0.6).directed_edges() == [(0, 1)]
    assert model.graph(0.5, agreement=0.7).undirected_edges() == [(0, 1)]
    for wrong in (0.4, 1.0):
        with pytest.raises(ValueError, match="agreement"):
            model.graph(0.5, agreement=wrong)
