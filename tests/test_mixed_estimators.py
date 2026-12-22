"""Mixed data through every estimator."""

import numpy as np
import pytest

from _mixed_data import mixed_network
from causalbase import FLOP, GES, PC, XGES, Bootstrap, ExactSearch, HillClimbing, OrderSearch
from causalbase.graph.cpdag import dag_to_cpdag

# Hill climbing with a tabu list, since a plain climb stops at a local optimum here.
MORE = {
    HillClimbing: {"tabu_length": 10, "max_tabu_moves": 10},
    FLOP: {"max_iter": 2, "time_limit": None},
    OrderSearch: {"time_limit": 1.0},
}
MODELS = (GES, XGES, HillClimbing, OrderSearch, FLOP, ExactSearch)


@pytest.fixture(scope="module")
def problem():
    data, dag = mixed_network(3000, seed=0)
    return data.to_pandas(), dag


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_every_search_finds_the_network(model, problem):
    frame, dag = problem
    fitted = model(criterion="mixed_bic", **MORE.get(model, {})).fit(frame)
    assert np.array_equal(fitted.cpdag_.adjacency(), dag_to_cpdag(dag).adjacency())
    assert fitted.feature_names_in_.tolist() == ["a", "x", "b", "c", "z"]


def test_degree_reaches_the_score_and_the_likelihood(problem):
    frame, _ = problem
    curved, straight = (GES(criterion="mixed_bic", degree=d).fit(frame[:2000]) for d in (3, 1))
    assert curved.score(frame[2000:]) > straight.score(frame[2000:])
    with pytest.raises(ValueError, match="degree"):
        GES(criterion="mixed_bic", degree=0).fit(frame)


def test_bootstrap(problem):
    frame, _ = problem
    model = Bootstrap(GES(criterion="mixed_bic"), n_resamples=5, random_state=0).fit(frame)
    assert model.edge_frequencies_.loc["x", "z"] == 1.0


def test_the_other_kinds_point_to_it(problem):
    frame, _ = problem
    for model in (GES(criterion="gaussian_bic"), PC()):
        with pytest.raises(ValueError, match=r"'a' is not numeric.*mixed"):
            model.fit(frame)
    with pytest.warns(UserWarning, match=r"'x', 'z'.*mixed_bic"):
        GES().fit(frame[:200])


def test_few_numbers_are_as_good_as_categories(problem):
    """Three values and a curve of degree two or more leave nothing to a line of categories."""
    frame, _ = problem
    codes = frame["a"].map({"p": 0, "q": 1, "r": 2})
    amounts, categories = (
        GES(criterion="mixed_bic").fit(frame.assign(a=column))
        for column in (codes, codes.astype("category"))
    )
    assert amounts.cpdag_ == categories.cpdag_
