"""The estimators, the bootstrap and the plots with data from interventions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import causalbase as cb
from _interventions import interventional
from _r import rscript, run_r
from causalbase.graph import DAG, PDAG, dag_to_cpdag
from causalbase.scores import log_likelihood, make_score

TARGETS = [[], [0], [2, 3], [4]]

ESTIMATORS: dict[str, Any] = {
    "GES": cb.GES(),
    "GIES": cb.GIES(),
    "XGES": cb.XGES(),
    "HillClimbing": cb.HillClimbing(),
    "OrderSearch": cb.OrderSearch(max_iter=3, time_limit=None, random_state=0),
    "FLOP": cb.FLOP(max_iter=3, time_limit=None, random_state=0),
    "ExactSearch": cb.ExactSearch(),
}


@pytest.mark.parametrize("name", ESTIMATORS)
@pytest.mark.parametrize(
    ("criterion", "kind"),
    [("gaussian_bic", "numbers"), ("bdeu", "categories"), ("mixed_bic", "mixed")],
)
def test_every_estimator_with_a_score_learns_from_them(
    name: str, criterion: str, kind: str
) -> None:
    data, who, _ = interventional(6, 0.35, TARGETS, 300, 3, kind)
    model = ESTIMATORS[name].set_params(criterion=criterion)
    model.fit(data, interventions=who)
    assert sorted(model.targets_) == [(), (0,), (2, 3), (4,)]
    assert model.cpdag_ == dag_to_cpdag(model.dag_, TARGETS)
    score = make_score(criterion, data, interventions=who)  # type: ignore[arg-type]
    assert model.score_ == pytest.approx(score.score_dag(model.dag_))
    model.fit(data)
    assert model.targets_ is None and model.cpdag_ == dag_to_cpdag(model.dag_)


def test_the_variables_go_by_name() -> None:
    pytest.importorskip("matplotlib").use("agg")
    from causalbase.plot import plot_graph

    data, who, dag = interventional(6, 0.35, TARGETS, 1500, 3)
    frame = pd.DataFrame(data.values, columns=list("abcdef"))
    named = [["abcdef"[v] for v in t] or None for t in who]
    model = cb.GIES("gaussian_bic").fit(frame, interventions=named)
    assert model.cpdag_ == dag_to_cpdag(dag, TARGETS)
    # What it is compared with is the class that the interventions leave.
    correct = [
        plot_graph(graph, truth=dag).get_legend().get_texts()[0].get_text()
        for graph in (model, model.cpdag_)
    ]
    assert correct[0] == f"Correct ({len(dag.edges())})" != correct[1]


def test_knowledge_and_interventions_add_up() -> None:
    data, who, dag = interventional(6, 0.5, [[], [0]], 1500, 5)
    cpdag = dag_to_cpdag(dag, [[0]])
    assert cpdag.undirected_edges()
    u, v = next(e for e in dag.edges() if cpdag.has_undirected(*e))
    known = cb.Knowledge(required_arcs=[(u, v)])
    model = cb.XGES("gaussian_bic", knowledge=known).fit(data, interventions=who)
    assert model.cpdag_.has_directed(u, v)
    assert model.cpdag_ == known.class_of(dag_to_cpdag(model.dag_, [[0]]))


@pytest.mark.parametrize(
    ("criterion", "kind"),
    [("gaussian_bic", "numbers"), ("bdeu", "categories"), ("mixed_bic", "mixed")],
)
def test_the_score_of_new_rows_leaves_out_what_was_set(criterion: Any, kind: str) -> None:
    data, who, _ = interventional(5, 0.5, [[], [0], [1, 2]], 100, 1, kind)
    half = np.arange(data.n_rows) % 2 == 0
    train, test = data.subset(np.flatnonzero(half)), data.subset(np.flatnonzero(~half))
    known = [t for t, h in zip(who, half, strict=True) if h]
    new = [t for t, h in zip(who, half, strict=True) if not h]
    model = cb.GIES(criterion).fit(train, interventions=known)
    want = 0.0
    lone = DAG(5)
    for v in range(5):  # what v adds is the likelihood with its parents less that without any
        a = train.subset(np.flatnonzero([v not in t for t in known]))
        b = test.subset(np.flatnonzero([v not in t for t in new]))
        mine = DAG.from_edges(5, [(u, v) for u in model.dag_.parents(v)])
        rest = 0.0
        for u in range(5):
            if u != v:
                rest += _alone(u, a, b)
        want += log_likelihood(mine, a, b) - rest
    assert model.score(test, interventions=new) == pytest.approx(want / test.n_rows)
    assert lone.num_nodes == 5
    # Without saying what was set, its unlikely values count too.
    if kind == "numbers":
        assert model.score(test) < model.score(test, interventions=new)


def _alone(u: int, train: Any, test: Any) -> float:
    """The likelihood of one variable without parents."""
    from causalbase.scores.likelihood import likelihood_of

    return likelihood_of([u], DAG(5), train, test, ess=1.0, degree=3)


def test_a_randomised_treatment_is_left_without_causes() -> None:
    rng = np.random.default_rng(0)
    age = rng.normal(size=2000)
    treated = rng.integers(0, 2, 2000).astype(float)
    outcome = age + treated + rng.normal(size=2000)
    frame = pd.DataFrame({"treated": treated, "outcome": outcome, "age": age})
    assert cb.GES("gaussian_bic").fit(frame[["treated", "outcome"]]).cpdag_.undirected_edges()
    for name, model in ESTIMATORS.items():
        model.set_params(criterion="gaussian_bic")
        model.fit(frame[["treated", "outcome"]], interventions=["treated"] * 2000)
        assert model.cpdag_.directed_edges() == [(0, 1)], name


def test_the_bootstrap_resamples_the_interventions_with_the_rows() -> None:
    data, who, dag = interventional(6, 0.35, TARGETS, 400, 3)
    boot = cb.Bootstrap(cb.GIES("gaussian_bic"), n_resamples=20, random_state=0)
    boot.fit(data, interventions=who)
    want = dag_to_cpdag(dag, TARGETS)
    sure = [(u, v) for u, v in want.directed_edges() if u in (0, 4) or v in (0, 4)]
    assert sure
    for u, v in sure:
        assert boot.arrow_frequencies_.iloc[u, v] > 0.8
    # An array goes by the names the estimators give its columns.
    named = [[f"x{v}" for v in t] for t in who]
    again = cb.Bootstrap(cb.GIES("gaussian_bic"), n_resamples=20, random_state=0)
    again.fit(data.values, interventions=named)
    np.testing.assert_array_equal(again.arrow_frequencies_, boot.arrow_frequencies_)


def test_missing_values_of_amounts_are_taken_and_of_categories_refused() -> None:
    data, who, dag = interventional(6, 0.35, TARGETS, 800, 3)
    values = data.values.copy()
    values[np.random.default_rng(0).random(values.shape) < 0.05] = np.nan
    model = cb.GIES("gaussian_bic", missing="em").fit(values, interventions=who)
    assert model.cpdag_ == dag_to_cpdag(dag, TARGETS)
    codes = pd.DataFrame(np.where(np.isnan(values), None, (values > 0).astype(int)))
    with pytest.raises(ValueError, match="missing categories"):
        cb.GIES(missing="em").fit(codes, interventions=who)


@pytest.fixture(scope="module")
def pcalg() -> str:
    exe = rscript("pcalg")
    if exe is None:
        pytest.skip("needs R with pcalg")
    return exe


_GIES = """
suppressMessages(library(pcalg))
out <- lapply(payload, function(case) {
  x <- do.call(rbind, lapply(case$x, unlist))
  targets <- lapply(case$targets, function(t) as.integer(unlist(t)))
  score <- new("GaussL0penIntScore", data = x, targets = targets,
               target.index = as.integer(unlist(case$index)), lambda = case$penalty)
  found <- gies(score)
  arcs <- function(g) lapply(g$.in.edges, as.integer)
  list(repr = unname(arcs(found$repr)), class = unname(arcs(found$essgraph)),
       score = score$global.score(found$repr))
})
cat(jsonlite::toJSON(out, auto_unbox = FALSE, digits = 12))
"""


def _of_parents(parents: list[list[int]], n: int) -> np.ndarray:
    out = np.zeros((n, n), dtype=np.uint8)
    for v, ps in enumerate(parents):
        out[[p - 1 for p in ps], v] = 1
    return out


def test_gies_does_as_well_as_pcalg(pcalg: str, tmp_path: Any) -> None:
    """Its class, its score and what its search reaches, on data that sets each variable once."""
    cases, payload = [], []
    for seed in range(8):
        # As many rows for every variable, so that a single penalty is that of the BIC here.
        order = np.random.default_rng(seed).permutation(8).tolist()
        targets = [[], *(sorted(order[i : i + 2]) for i in range(0, 8, 2))]
        data, who, _ = interventional(8, 0.4, targets, 40, seed)
        cases.append((data, who, targets))
        payload.append(
            {
                "x": data.values.tolist(),
                "targets": [[v + 1 for v in t] for t in targets],
                "index": [targets.index(t) + 1 for t in who],
                "penalty": float(np.log(160) / 2),
            }
        )
    gaps = []
    for (data, who, targets), theirs in zip(
        cases, run_r(pcalg, _GIES, payload, tmp_path), strict=True
    ):
        dag = DAG.from_amat(_of_parents(theirs["repr"], 8))
        assert dag_to_cpdag(dag, targets) == PDAG.from_adjacency(_of_parents(theirs["class"], 8))
        model = cb.GIES("gaussian_bic", expected_parents=None).fit(data, interventions=who)
        score = make_score("gaussian_bic", data, expected_parents=None, interventions=who)
        gaps.append(score.score_dag(dag) - theirs["score"][0])
        assert model.score_ >= score.score_dag(dag) - 1e-6
    assert np.ptp(gaps) < 1e-6  # pcalg leaves out what does not depend on the network
