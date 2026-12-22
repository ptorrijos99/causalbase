"""Scores of data from interventions."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest

from _interventions import interventional
from causalbase.data._interventions import read_interventions
from causalbase.graph import DAG, dag_to_cpdag
from causalbase.scores import make_score

KINDS = {
    "bdeu": "categories",
    "bds": "categories",
    "bic": "categories",
    "gaussian_bic": "numbers",
    "bge": "numbers",
    "mixed_bic": "mixed",
}
TARGETS = [[], [0], [1, 2], [3]]


def _mask(who: list[list[int]], p: int) -> np.ndarray:
    return np.array([[v in t for v in range(p)] for t in who])


def test_the_ways_to_say_what_was_intervened_on_agree() -> None:
    names = ("a", "b", "c")
    want = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=bool)
    ways: list[Any] = [
        want,
        want.astype(int),
        pd.DataFrame(want, columns=list(names)),
        pd.DataFrame(want[:, [2, 0, 1]], columns=["c", "a", "b"]),
        [None, "a", ("b", "c"), "c"],
        [[], ["a"], {"c", "b"}, ["c"]],
        [None, 0, [1, 2], np.int64(2)],
        pd.Series([None, "a", ["b", "c"], "c"], index=[7, 8, 9, 10]),
        pd.Series([np.nan, "a", ("b", "c"), "c"]),
    ]
    for way in ways:
        assert np.array_equal(read_interventions(way, 4, names), want)
    only_a = read_interventions(pd.DataFrame({"a": [True, False]}), 2, names)
    assert only_a is not None and only_a.tolist() == [[True, False, False], [False] * 3]
    for none in (None, [None, None], np.zeros((2, 3))):
        assert read_interventions(none, 2, names) is None


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ([None], "1 rows and the data 2"),
        (["a", "z"], "'z', which is not a variable"),
        ([3, None], "3, which is not a variable"),
        ([-1, None], "-1, which is not"),
        ([True, False], "True, which is not"),
        (np.zeros((2, 2)), "2 columns and the data 3"),
        (np.full((2, 3), 2), "only True and False"),
        (pd.DataFrame({"z": [0, 1]}), "'z', which is not"),
    ],
)
def test_what_does_not_fit_the_data_is_refused(given: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_interventions(given, 2, ("a", "b", "c"))


@pytest.mark.parametrize("name", KINDS)
def test_a_family_is_scored_without_the_rows_that_set_its_variable(name: Any) -> None:
    data, who, _ = interventional(5, 0.5, TARGETS, 60, 0, KINDS[name])
    score = make_score(name, data, interventions=who)
    for v in range(5):
        rows = np.flatnonzero([v not in t for t in who])
        alone = make_score(name, data.subset(rows))
        others = [u for u in range(5) if u != v]
        for k in range(4):
            for parents in itertools.combinations(others, k):
                assert score.local_score(v, parents) == pytest.approx(alone.local_score(v, parents))
            extra = others[k:]
            found = score.local_scores_with(v, frozenset(others[:k]), extra)
            assert found == pytest.approx(
                [alone.local_score(v, [*others[:k], x]) for x in extra], rel=1e-9
            )


@pytest.mark.parametrize("name", [k for k in KINDS if k != "bds"])
def test_dags_score_the_same_when_the_interventions_do_not_tell_them_apart(name: Any) -> None:
    data, who, _ = interventional(4, 0.6, TARGETS, 50, 1, KINDS[name])
    score = make_score(name, data, interventions=who)
    values: dict[bytes, list[float]] = {}
    for order in itertools.permutations(range(4)):
        pairs = list(itertools.combinations(order, 2))
        for keep in itertools.product((False, True), repeat=6):
            dag = DAG.from_edges(4, [e for e, k in zip(pairs, keep, strict=True) if k])
            key = dag_to_cpdag(dag, TARGETS).adjacency().tobytes()
            values.setdefault(key, []).append(score.score_dag(dag))
    assert max(np.ptp(v) for v in values.values()) < 1e-7
    assert score.score_equivalent
    # and they are told apart otherwise
    means = np.sort([v[0] for v in values.values()])
    assert (np.diff(means) > 1e-7).mean() > 0.9


def test_no_intervention_at_all_is_the_plain_score() -> None:
    data, who, _ = interventional(4, 0.5, [[]], 50, 0)
    assert type(make_score("bge", data, interventions=who)) is type(make_score("bge", data))


def test_a_variable_that_every_row_sets_has_no_parents() -> None:
    data, _, _ = interventional(4, 0.9, [[]], 200, 2)
    score = make_score("gaussian_bic", data, interventions=[1] * 200)
    assert score.local_score(1, []) == 0
    assert score.local_score(1, [0]) < -1e5


def test_tetrads_prior_is_refused() -> None:
    data, who, _ = interventional(4, 0.5, TARGETS, 50, 0, "categories")
    with pytest.raises(ValueError, match="tetrad"):
        make_score("bdeu", data, prior="tetrad", interventions=who)
