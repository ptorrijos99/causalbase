import time

import numpy as np
import pytest

from _samples import load_cell
from causalbase.order import SearchResult, flop
from causalbase.scores import BDeuScore
from causalbase.search import ges, xges


@pytest.fixture(scope="module")
def alarm_small():
    full, _ = load_cell("alarm", 0)
    return full.subset(np.arange(500))


def test_flop_returns_a_dag_that_follows_its_order_and_scores_what_it_claims(alarm_small):
    ds = alarm_small
    fast = BDeuScore(ds, prior="tetrad")
    flop(fast, list(range(ds.n_vars)), random_state=0, max_iter=0)  # compiles the kernels
    t0 = time.perf_counter()
    res = flop(fast, list(range(ds.n_vars)), random_state=0, time_limit=3.0)
    assert time.perf_counter() - t0 < 3.0 + 2.0
    assert isinstance(res, SearchResult)
    assert set(res.info) == {"order", "parents", "restarts", "cache_evicted"}
    pos = {v: i for i, v in enumerate(res.info["order"])}
    for v, ps in enumerate(res.info["parents"]):
        assert all(pos[u] < pos[v] for u in ps)
    assert abs(res.score - fast.score_dag(res.dag)) < 1e-6
    assert res.info["restarts"] >= 1
    assert res.n_iter == res.info["restarts"] - 1


def test_max_iter_counts_the_kicks_after_the_first_local_search(alarm_small):
    fast = BDeuScore(alarm_small, prior="tetrad")
    res = flop(fast, list(range(alarm_small.n_vars)), max_iter=2, random_state=3)
    assert res.n_iter == 2 and res.info["restarts"] == 3
    res = flop(fast, list(range(alarm_small.n_vars)), max_iter=0, random_state=3)
    assert res.n_iter == 0 and res.info["restarts"] == 1


def test_random_state_reproduces_the_old_seed(alarm_small):
    # Recorded with the retired flop_search(seed=1, max_restarts=3) from the GES order.
    score = BDeuScore(alarm_small, prior="tetrad")
    res = flop(score, max_iter=2, random_state=1)
    assert res.score == pytest.approx(-6063.186205815752, rel=1e-12)
    assert [i for _, i, _ in res.trace] == [0, 1]
    assert len(res.dag.edges()) == 39
    start = list(ges(score).dag.topological_order())
    again = flop(BDeuScore(alarm_small, prior="tetrad"), start, max_iter=2, random_state=1)
    assert again.score == res.score and sorted(again.dag.edges()) == sorted(res.dag.edges())


def test_flop_needs_a_limit(alarm_small):
    with pytest.raises(ValueError, match="max_iter"):
        flop(BDeuScore(alarm_small, prior="tetrad"), list(range(alarm_small.n_vars)))


def test_xges_polish_ends_each_local_search_with_xges(alarm_small):
    fast = BDeuScore(alarm_small, prior="tetrad")
    plain = flop(fast, max_iter=0, random_state=4)
    polished = flop(fast, max_iter=0, random_state=4, polish="xges")
    # One local search, then XGES from its network: the score XGES reaches from there, never lower.
    assert polished.score == pytest.approx(xges(fast, initial_graph=plain.dag).score, abs=1e-6)
    assert polished.score >= plain.score - 1e-9
    assert abs(polished.score - fast.score_dag(polished.dag)) < 1e-6
    pos = {v: i for i, v in enumerate(polished.info["order"])}
    for v, ps in enumerate(polished.info["parents"]):
        assert ps == frozenset(polished.dag.parents(v))
        assert all(pos[u] < pos[v] for u in ps)
    more = flop(fast, max_iter=3, random_state=4, polish="xges")
    assert more.score >= polished.score - 1e-9 and more.n_iter == 3
    with pytest.raises(ValueError, match="polish"):
        flop(fast, max_iter=1, polish="ges")


def test_a_tight_cache_budget_gives_the_same_search(alarm_small):
    # The draws do not depend on cache hits, so dropping scores only costs their recomputation.
    fast = BDeuScore(alarm_small, prior="tetrad")
    free = flop(fast, max_iter=6, random_state=2)
    tight = flop(fast, max_iter=6, random_state=2, cache_mb=0.02)
    assert tight.score == free.score
    assert tight.info["order"] == free.info["order"]
    assert sorted(tight.dag.edges()) == sorted(free.dag.edges())
    assert tight.info["cache_evicted"] > 0 and free.info["cache_evicted"] == 0
    with pytest.raises(ValueError, match="cache_mb"):
        flop(fast, max_iter=1, cache_mb=0)


def test_xges_polish_stops_at_the_time_limit(alarm_small):
    # XGES has no time limit: past the deadline no further local search is polished.
    fast = BDeuScore(alarm_small, prior="tetrad")
    result = flop(fast, time_limit=1e-6, random_state=4, polish="xges")
    assert result.n_iter <= 1
    assert abs(result.score - fast.score_dag(result.dag)) < 1e-6


def test_the_estimator_takes_polish():
    from causalbase import FLOP
    from causalbase.datasets import load_asia

    data = load_asia().data
    plain = FLOP(max_iter=0, time_limit=None, random_state=0).fit(data)
    polished = FLOP(max_iter=0, time_limit=None, random_state=0, polish="xges").fit(data)
    assert polished.score_ >= plain.score_ - 1e-9
    with pytest.raises(ValueError, match="polish"):
        FLOP(max_iter=0, time_limit=None, polish="ges").fit(data)
