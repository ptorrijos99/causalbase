"""The figures of causalbase.plot: layout, edge comparison, graphs and traces."""

from __future__ import annotations

import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from causalbase import GES, Knowledge, OrderSearch  # noqa: E402
from causalbase.datasets import load_alarm, load_asia, load_insurance  # noqa: E402
from causalbase.graph import DAG, PAG, PDAG, dag_to_cpdag, dag_to_pag  # noqa: E402
from causalbase.metrics import compare_edges, shd  # noqa: E402
from causalbase.plot import layered_layout, plot_graph, plot_trace  # noqa: E402
from causalbase.plot._layout import NODE_HEIGHT, compute_layout  # noqa: E402
from causalbase.plot._route import route, rows_of  # noqa: E402
from causalbase.plot._style import label_widths  # noqa: E402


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


def test_plot_graph_counts_what_the_knowledge_directs_as_the_truth_does() -> None:
    bundle = load_asia()
    knowledge = Knowledge(tiers=[["smoke"], ["lung", "bronc"]], required=[("asia", "tub")])
    model = GES(knowledge=knowledge).fit(bundle.data)
    ax = plot_graph(model, truth=bundle.truth)
    assert "Correct (8)" in [t.get_text() for t in ax.get_legend().get_texts()]
    # Knowledge that the truth contradicts says nothing about its class.
    model = GES(knowledge=Knowledge(roots="either")).fit(bundle.data)
    c = compare_edges(dag_to_cpdag(bundle.truth), model.cpdag_)
    ax = plot_graph(model, truth=bundle.truth)
    assert f"Correct ({len(c.correct)})" in [t.get_text() for t in ax.get_legend().get_texts()]


def test_plot_graph_takes_an_axes_positions_and_a_dag() -> None:
    truth = load_asia().truth
    fig, ax = plt.subplots()
    pos = layered_layout(truth)
    assert plot_graph(truth, pos=pos, ax=ax) is ax
    with pytest.raises(ValueError, match="names"):
        plot_graph(truth, names=["a"])
    with pytest.raises(ValueError, match="pos"):
        plot_graph(truth, pos=pos[:3])
    with pytest.raises(TypeError, match="DAG, a PDAG, a PAG or a fitted estimator"):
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


def _sampled(curve: np.ndarray) -> np.ndarray:
    """Return points along a cubic Bezier curve given by its control points."""
    t = np.linspace(0, 1, 60)[:, None]
    return np.vstack(
        [
            (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d
            for a, b, c, d in (curve[i : i + 4] for i in range(0, len(curve) - 1, 3))
        ]
    )


@pytest.mark.parametrize("load", [load_asia, load_insurance, load_alarm])
def test_no_edge_goes_over_a_node(load) -> None:
    bundle = load()
    names = [str(name) for name in bundle.data.names]
    pos = layered_layout(bundle.truth, names)
    half = np.column_stack([label_widths(names) / 2, np.full(len(names), NODE_HEIGHT / 2)])
    # The arcs of the network, and as many pairs that it does not have.
    rng = np.random.default_rng(0)
    others = [tuple(rng.choice(len(names), 2, replace=False).tolist()) for _ in range(8)]
    edges = list(dict.fromkeys(bundle.truth.edges() + others))
    curves = route(pos, 2 * half[:, 0], rows_of(pos[:, 1]), edges)
    over = []
    for (u, v), curve in zip(edges, curves, strict=True):
        points = _sampled(curve)
        assert np.hypot(*(points[0] - pos[u])) < np.hypot(*(points[0] - pos[v]))
        inside = (np.abs(points[:, None, :] - pos[None, :, :]) < half[None, :, :]).all(2)
        over += [(names[u], names[v], names[w]) for w in np.flatnonzero(inside.any(0))]
    assert over == []


def test_the_curves_have_no_corners() -> None:
    bundle = load_alarm()
    names = [str(name) for name in bundle.data.names]
    pos = layered_layout(bundle.truth, names)
    for curve in route(pos, label_widths(names), rows_of(pos[:, 1]), bundle.truth.edges()):
        step = np.diff(_sampled(curve), axis=0)
        step = step[np.hypot(*step.T) > 1e-9]
        angle = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
        length = np.hypot(*step.T)
        turn = np.abs(np.diff(angle)) / ((length[1:] + length[:-1]) / 2)
        assert turn.max() < 12.0  # radians per inch: no bend tighter than a node's corner


def test_positions_that_are_not_in_rows_are_joined_by_straight_edges() -> None:
    pos = np.array([[0.0, 0.0], [2.0, 0.3], [1.0, 2.0]])
    assert rows_of(pos[:, 1]) is None
    ax = plot_graph(DAG.from_edges(3, [(0, 1), (1, 2)]), pos=pos)
    assert len(ax.patches) == 5


def test_a_name_is_printed_as_it_is() -> None:
    ax = plot_graph(DAG(2), names=["cost_$", "a$b$"])
    ax.figure.canvas.draw()
    assert [t.get_text() for t in ax.texts] == [r"cost_\$", r"a\$b\$"]


def test_plot_trace_keeps_the_style_of_the_axes_it_is_given() -> None:
    trace = [(0.0, 0, -10.0), (0.5, 1, -8.0)]
    _, ax = plt.subplots()
    before = ax.get_facecolor()
    plot_trace(trace, ax=ax)
    assert ax.get_facecolor() == before
    assert ax.spines["top"].get_visible()


def _crossings_of(layout) -> int:
    """Return how many times the arcs of a layout cross, between its rows."""
    x, y = layout.pos.T
    steps = [s for path in layout.routes.values() for s in zip(path, path[1:], strict=False)]
    return sum(
        (x[a] - x[c]) * (x[b] - x[d]) < -1e-12
        for i, (a, b) in enumerate(steps)
        for c, d in steps[:i]
        if y[a] == y[c]
    )


def test_a_network_that_can_be_drawn_without_crossings_is() -> None:
    asia = load_asia()
    assert _crossings_of(compute_layout(asia.truth, asia.data.names)) == 0
    rng = np.random.default_rng(3)
    tree = DAG.from_edges(30, [(int(rng.integers(max(0, i - 6), i)), i) for i in range(1, 30)])
    assert _crossings_of(compute_layout(tree, [str(i) for i in range(30)])) == 0


def test_the_legend_stays_inside_the_axes_it_is_given() -> None:
    truth, learned = _chain_with_errors()
    fig, axes = plt.subplots(2, 1, figsize=(5, 8))
    for ax in axes:
        plot_graph(learned, truth=PDAG.from_dag(truth), ax=ax, title="Title")
    fig.canvas.draw()
    legend = axes[0].get_legend().get_window_extent()
    assert legend.y0 > axes[1].title.get_window_extent().y1
    lowest = min(p.get_window_extent().y0 for p in axes[0].patches)
    assert legend.y1 <= lowest


def _confounded() -> DAG:
    """0 -> 1 and 3 -> 2, with 4, which is latent, behind 1 and 2."""
    return DAG.from_edges(5, [(0, 1), (3, 2), (4, 1), (4, 2)])


def test_a_pag_is_drawn_with_a_mark_at_each_end() -> None:
    pag = dag_to_pag(_confounded(), [4])  # 0 o-> 1 <-> 2 <-o 3
    ax = plot_graph(pag, names=list("abcd"))
    heads = [p for c in ax.collections for p in c.get_paths()]
    circles = [p for p in ax.patches if isinstance(p, matplotlib.patches.Circle)]
    assert len(heads) == 4 and len(circles) == 2
    assert [t.get_text() for t in ax.texts] == list("abcd")


def test_a_pag_is_compared_with_the_true_one() -> None:
    truth = dag_to_pag(_confounded(), [4])
    learned = dag_to_pag(DAG.from_edges(4, [(0, 1), (1, 2), (3, 2)]))
    c = compare_edges(truth, learned)
    assert sum(map(len, c[1:])) == shd(truth, learned) and len(c.correct) + shd(truth, learned) == 3
    ax = plot_graph(learned, truth=truth)
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts[0] == f"Correct ({len(c.correct)})"
    assert texts[1] == f"Wrong marks ({len(c.misoriented)})"
    # A true DAG without latent variables stands for its own PAG.
    whole = DAG.from_edges(4, [(0, 1), (1, 2), (3, 2)])
    legend = plot_graph(learned, truth=whole).get_legend()
    assert legend.get_texts()[0].get_text() == "Correct (3)"


def test_every_edge_of_a_pag_has_a_place_in_the_layout() -> None:
    marks = np.where(~np.eye(5, dtype=bool), 1, 0)  # all circles, which no order fits
    pos = layered_layout(PAG(marks))
    assert len({tuple(p) for p in pos.tolist()}) == 5
