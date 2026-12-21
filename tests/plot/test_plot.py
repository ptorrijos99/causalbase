"""The figures of causalbase.plot: layout, edge comparison, graphs and traces."""

from __future__ import annotations

import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from causalbase import GES, OrderSearch  # noqa: E402
from causalbase.datasets import load_asia  # noqa: E402
from causalbase.graph import DAG, PDAG, dag_to_cpdag  # noqa: E402
from causalbase.metrics import compare_edges, shd  # noqa: E402
from causalbase.plot import layered_layout, plot_graph, plot_trace  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _chain_with_errors() -> tuple[DAG, PDAG]:
    """Truth 0->1->2, 0->3; learned keeps 0->1, reverses 1->2, adds 2-3, drops 0->3."""
    truth = DAG.from_edges(4, [(0, 1), (1, 2), (0, 3)])
    learned = PDAG(4)
    learned.add_directed(0, 1)
    learned.add_directed(2, 1)
    learned.add_undirected(2, 3)
    return truth, learned


def test_compare_edges_sorts_every_pair_shd_counts() -> None:
    truth, learned = _chain_with_errors()
    c = compare_edges(truth, learned)
    assert c.correct == [(0, 1)]
    assert c.misoriented == [(2, 1)]
    assert c.extra == [(2, 3)]
    assert c.missing == [(0, 3)]
    assert len(c.misoriented) + len(c.extra) + len(c.missing) == shd(truth, learned)


def test_compare_edges_on_a_learned_network() -> None:
    bundle = load_asia()
    model = GES().fit(bundle.data)
    truth = dag_to_cpdag(bundle.truth)
    c = compare_edges(truth, model.cpdag_)
    assert len(c.misoriented) + len(c.extra) + len(c.missing) == shd(truth, model.cpdag_)
    n_learned = len(model.cpdag_.directed_edges()) + len(model.cpdag_.undirected_edges())
    assert len(c.correct) + len(c.misoriented) + len(c.extra) == n_learned
    with pytest.raises(ValueError, match="node count"):
        compare_edges(DAG(3), DAG(4))


def test_the_layout_puts_every_parent_above_its_children() -> None:
    truth = load_asia().truth
    pos = layered_layout(truth)
    assert pos.shape == (truth.num_nodes, 2)
    for u, v in truth.edges():
        assert pos[u, 1] > pos[v, 1]
    # Nodes of one layer never share a position.
    rows = {}
    for x, y in pos:
        rows.setdefault(round(y, 9), []).append(x)
    for xs in rows.values():
        assert len(set(np.round(xs, 9))) == len(xs)
    assert np.array_equal(pos, layered_layout(truth))  # deterministic


def test_the_layout_takes_an_equivalence_class_and_an_empty_graph() -> None:
    _, learned = _chain_with_errors()
    assert layered_layout(learned).shape == (4, 2)
    assert layered_layout(DAG(3)).shape == (3, 2)
    assert np.isfinite(layered_layout(DAG(1))).all()


def test_plot_graph_draws_one_arrow_per_edge_and_names_the_nodes() -> None:
    bundle = load_asia()
    model = GES().fit(bundle.data)
    ax = plot_graph(model)
    names = {t.get_text() for t in ax.texts}
    assert set(model.feature_names_in_) <= names
    n_edges = len(model.cpdag_.directed_edges()) + len(model.cpdag_.undirected_edges())
    assert len(ax.patches) - len(model.feature_names_in_) == n_edges
    assert ax.get_legend() is None


def test_plot_graph_against_the_truth_counts_each_kind_of_edge_in_the_legend() -> None:
    truth, learned = _chain_with_errors()
    # A PDAG truth is compared as given, not turned into its class.
    ax = plot_graph(learned, truth=PDAG.from_dag(truth), names=["A", "B", "C", "D"])
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["Correct (1)", "Wrong direction (1)", "Extra (1)", "Missing (1)"]
    # Four edges, one of them missing and drawn dashed, plus four nodes.
    assert len(ax.patches) == 8


def test_plot_graph_compares_a_class_with_the_class_of_a_true_dag() -> None:
    bundle = load_asia()
    model = GES().fit(bundle.data)
    ax = plot_graph(model, truth=bundle.truth)
    c = compare_edges(dag_to_cpdag(bundle.truth), model.cpdag_)
    expected = f"Correct ({len(c.correct)})"
    assert expected in [t.get_text() for t in ax.get_legend().get_texts()]


def test_plot_graph_takes_an_axes_positions_and_a_dag() -> None:
    truth = load_asia().truth
    fig, ax = plt.subplots()
    pos = layered_layout(truth)
    assert plot_graph(truth, pos=pos, ax=ax) is ax
    with pytest.raises(ValueError, match="names"):
        plot_graph(truth, names=["a"])
    with pytest.raises(ValueError, match="pos"):
        plot_graph(truth, pos=pos[:3])
    with pytest.raises(TypeError, match="DAG, a PDAG or a fitted estimator"):
        plot_graph("not a graph")  # type: ignore[arg-type]


def test_plot_trace_draws_one_line_per_search() -> None:
    data = load_asia().data
    a = OrderSearch(max_iter=3, time_limit=None, random_state=0).fit(data)
    b = OrderSearch(max_iter=3, time_limit=None, random_state=1).fit(data)
    ax = plot_trace([a, b], labels=["Seed 0", "Seed 1"])
    assert len(ax.get_lines()) == 2
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Seed 0", "Seed 1"]
    assert ax.get_xlabel() == "Time (s)" and ax.get_ylabel() == "Score"
    single = plot_trace(a)
    assert single.get_legend() is None and len(single.get_lines()) == 1
    assert len(plot_trace(a, x="iteration").get_lines()) == 1
    with pytest.raises(ValueError, match="labels"):
        plot_trace([a, b], labels=["One"])


def test_a_missing_matplotlib_says_how_to_install_it(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r"causalbase\[plot\]"):
        plot_graph(DAG(2))


def test_an_empty_graph_is_refused():
    with pytest.raises(ValueError, match="no nodes"):
        plot_graph(DAG(0))


def test_plot_trace_says_when_an_estimator_is_not_fitted():
    from causalbase.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        plot_trace(GES())


def test_plot_trace_takes_traces_read_back_as_lists():
    # A trace saved to JSON comes back as lists, not tuples.
    ax = plot_trace([[[0.0, 0, -10.0], [0.5, 1, -8.0]], [[0.0, 0, -9.0]]], labels=["A", "B"])
    assert len(ax.get_legend().get_texts()) == 2
