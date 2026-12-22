import numpy as np
import pytest

from _samples import load_cell
from causalbase.graph import DAG
from causalbase.graph.cpdag import dag_to_cpdag
from causalbase.order import OrderScorer, SearchResult, order_search
from causalbase.order.insertion import InsertionSearch
from causalbase.order.polished import PolishedILS
from causalbase.scores import BDeuScore
from causalbase.search import ges, xges


def _tetrad(data, bitsets=True):
    """BDeuScore(prior="tetrad"), counting row by row without `bitsets`."""
    score = BDeuScore(data, prior="tetrad")
    if not bitsets:
        score._bits = np.zeros((0, 1), np.uint64)
    return score


@pytest.fixture(scope="module")
def alarm_small():
    full, _ = load_cell("alarm", 0)
    return full.subset(np.arange(500))


def _dag(parents):
    return DAG.from_edges(len(parents), [(u, v) for v, ps in enumerate(parents) for u in ps])


def _ges_order(score):
    return list(ges(score).dag.topological_order())


def test_polishing_an_order_result_never_lowers_its_score(alarm_small):
    fast = BDeuScore(alarm_small, prior="tetrad")
    sc = OrderScorer(fast)
    order, _ = InsertionSearch(sc).run(
        list(np.random.default_rng(0).permutation(alarm_small.n_vars)),
        np.random.default_rng(1),
        max_passes=1,
    )
    dag = _dag(sc.score(order).parents)
    polished = ges(fast, dag).dag
    assert fast.score_dag(polished) >= fast.score_dag(dag) - 1e-6


def test_order_search_reports_the_score_of_its_dag_and_beats_polished_ges(alarm_small):
    fast = BDeuScore(alarm_small, prior="tetrad")
    start = ges(fast).dag
    res = order_search(fast, list(start.topological_order()), max_iter=8, random_state=3)
    assert isinstance(res, SearchResult)
    assert res.n_iter == 8
    assert set(res.info) == {"accepted"}
    assert abs(res.score - fast.score_dag(res.dag)) < 1e-6
    assert res.score >= fast.score_dag(ges(fast, start).dag) - 1e-6
    scores = [s for _, _, s in res.trace]
    assert all(b > a for a, b in zip(scores, scores[1:], strict=False))


def test_order_search_starts_from_the_ges_order_by_default(alarm_small):
    a = order_search(BDeuScore(alarm_small, prior="tetrad"), max_iter=3, random_state=2)
    score = BDeuScore(alarm_small, prior="tetrad")
    b = order_search(score, _ges_order(score), max_iter=3, random_state=2)
    assert a.score == b.score and sorted(a.dag.edges()) == sorted(b.dag.edges())
    assert [(i, s) for _, i, s in a.trace] == [(i, s) for _, i, s in b.trace]


def test_order_search_same_random_state_same_result(alarm_small):
    def go():
        fast = BDeuScore(alarm_small, prior="tetrad")
        return order_search(fast, list(range(alarm_small.n_vars)), max_iter=5, random_state=5)

    a, b = go(), go()
    assert a.score == b.score and set(a.dag.edges()) == set(b.dag.edges())


def test_order_search_needs_a_limit_and_a_known_polish(alarm_small):
    score = BDeuScore(alarm_small, prior="tetrad")
    start = list(range(alarm_small.n_vars))
    with pytest.raises(ValueError, match="max_iter"):
        order_search(score, start)
    with pytest.raises(ValueError, match="polish"):
        order_search(score, start, polish="bes", max_iter=1)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def xor():
    """C = A xor B (5 % noise), D independent: no single parent of C helps, the pair does."""
    import pandas as pd

    from causalbase.data import DiscreteDataset

    rng = np.random.default_rng(0)
    n = 3000
    a, b, d = rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n)
    c = (a ^ b) ^ (rng.random(n) < 0.05)
    return DiscreteDataset.from_pandas(
        pd.DataFrame({"A": a, "B": b, "C": c.astype(int), "D": d}).astype(str)
    )


def test_order_search_without_pairs_misses_the_xor_family(xor):
    res = order_search(BDeuScore(xor, prior="tetrad"), [0, 1, 2, 3], max_iter=3, random_state=0)
    assert len(res.dag.edges()) == 0


def test_order_search_with_pairs_finds_the_xor_family(xor):
    fast = BDeuScore(xor, prior="tetrad")
    res = order_search(fast, [0, 1, 2, 3], n_pair_candidates=10, max_iter=3, random_state=0)
    triple = {0, 1, 2}
    assert any(set(res.dag.parents(x)) == triple - {x} for x in triple)
    assert abs(res.score - fast.score_dag(res.dag)) < 1e-6


def test_xges_from_an_order_result_never_lowers_the_score(alarm_small):
    fast = BDeuScore(alarm_small, prior="tetrad")
    sc = OrderScorer(fast)
    order, _ = InsertionSearch(sc).run(
        list(np.random.default_rng(0).permutation(alarm_small.n_vars)),
        np.random.default_rng(1),
        max_passes=1,
    )
    dag = _dag(sc.score(order).parents)
    assert fast.score_dag(xges(fast, dag).dag) >= fast.score_dag(dag) - 1e-6


def test_order_search_with_xges_polish_reports_the_score_of_its_dag(alarm_small):
    fast = BDeuScore(alarm_small, prior="tetrad")
    res = order_search(
        fast, list(range(alarm_small.n_vars)), polish="xges", max_iter=3, random_state=3
    )
    assert abs(res.score - fast.score_dag(res.dag)) < 1e-6


def test_bdeu_score_keeps_the_equivalent_sample_size(alarm_small):
    fast10 = BDeuScore(alarm_small, ess=10.0, prior="tetrad")
    empty = DAG.from_edges(alarm_small.n_vars, [])
    polished = ges(fast10, empty).dag
    assert fast10.score_dag(polished) == pytest.approx(fast10.score_dag(ges(fast10).dag))


def test_polished_ils_takes_the_equivalent_sample_size_from_its_scorer(alarm_small):
    ils = PolishedILS(OrderScorer(BDeuScore(alarm_small, ess=10.0, prior="tetrad")))
    assert ils.ess == 10.0


def test_order_search_gives_what_it_gave_before(alarm_small):
    # Before the evaluator and the counting kernel were optimised (restarts=2, seed 5, 6 kicks).
    score = BDeuScore(alarm_small, prior="tetrad")
    res = order_search(
        score, list(range(alarm_small.n_vars)), n_restarts=2, max_iter=6, random_state=5,
        polish="ges",
    )  # fmt: skip
    # Recorded on Linux; the last bit of a sum of lgamma terms differs between platforms' libm.
    assert res.score == pytest.approx(-6080.819658808304, rel=1e-13)
    assert res.info["accepted"] == 6
    assert [i for _, i, _ in res.trace] == [0, 1]
    assert [s for _, _, s in res.trace] == pytest.approx(
        [-6090.443358848632, -6080.819658808304], rel=1e-13
    )


def test_order_search_does_not_depend_on_the_kernel_or_on_the_caches(alarm_small):
    def go(bitsets=True, **kw):
        sc = OrderScorer(_tetrad(alarm_small, bitsets), n_restarts=2, **kw)
        res = PolishedILS(sc, random_state=9).run(list(range(alarm_small.n_vars)), max_iterations=4)
        return res.score, sorted(res.dag.edges()), [(i, s) for _, i, s in res.trace]

    expected = go()
    assert go(bitsets=False) == expected
    assert go(incremental=False) == expected
    score = BDeuScore(alarm_small, prior="tetrad")
    res = order_search(score, list(range(alarm_small.n_vars)), max_iter=4, random_state=9)
    assert (res.score, sorted(res.dag.edges()), [(i, s) for _, i, s in res.trace]) == expected


def test_order_search_under_a_tight_cache_budget_finds_the_same_network(alarm_small):
    score = BDeuScore(alarm_small, prior="tetrad")
    free = order_search(score, max_iter=3, random_state=4)
    tight = order_search(score, max_iter=3, random_state=4, cache_mb=0.05)
    assert tight.score == free.score
    assert sorted(tight.dag.edges()) == sorted(free.dag.edges())


# Ablation options: kick, acceptance and polish.

ALARM_SMALL_SEED11_EDGES = [
    (0, 11), (4, 12), (4, 24), (5, 25), (5, 28), (10, 11), (10, 17), (11, 7), (11, 20), (12, 32),
    (13, 9), (14, 7), (14, 20), (14, 23), (14, 33), (14, 36), (15, 6), (18, 9), (18, 12), (20, 23),
    (20, 24), (20, 33), (22, 30), (26, 3), (26, 34), (27, 34), (29, 16), (29, 19), (29, 26),
    (29, 27), (31, 36), (32, 6), (32, 13), (32, 25), (32, 28), (33, 4), (33, 22), (34, 13),
    (36, 30),
]  # fmt: skip


@pytest.fixture(scope="module")
def asia():
    from causalbase.datasets import load_asia

    return load_asia().data


def _forbidden(*args, **kwargs):
    raise AssertionError("must not be called")


def _record_locals(ils):
    """Wrap ``ils._local`` and return the list its results ``(order, dag, score)`` go to."""
    outs, local = [], ils._local

    def recorded(*args, **kwargs):
        out = local(*args, **kwargs)
        outs.append(out)
        return out

    ils._local = recorded
    return outs


def _record_kicks(ils):
    """Wrap ``ils.kick`` and return the list its calls ``(dag, order, kicked order)`` go to."""
    kicks, kick = [], ils.kick

    def recorded(dag, order):
        out = kick(dag, order)
        kicks.append((dag, list(order), list(out)))
        return out

    ils.kick = recorded
    return kicks


def _best_so_far(outs, strict=False):
    """Index of the best local search after each one (ties move the best unless strict)."""
    best, out = 0, [0]
    for i in range(1, len(outs)):
        gap = outs[i][-1] - outs[best][-1]
        if gap > 1e-9 or (not strict and gap >= -1e-9):
            best = i
        out.append(best)
    return out


def test_order_search_defaults_spelled_out_give_what_they_gave_before(alarm_small):
    # Recorded before kick, accept and polish="none" existed (restarts=2, seed 11, 6 kicks).
    score = BDeuScore(alarm_small, prior="tetrad")
    res = order_search(
        score, list(range(alarm_small.n_vars)), max_iter=6, random_state=11,
        kick="mixed", accept="ties", polish="ges",
    )  # fmt: skip
    assert sorted(res.dag.edges()) == ALARM_SMALL_SEED11_EDGES
    assert res.info["accepted"] == 5
    assert [i for _, i, _ in res.trace] == [0, 1]
    assert [s for _, _, s in res.trace] == pytest.approx(
        [-6086.293778190449, -6055.23775284225], rel=1e-13
    )
    # The defaults are these options with the XGES step (the default since it became ILS-GES).
    spelled = order_search(
        score, list(range(alarm_small.n_vars)), max_iter=6, random_state=11,
        kick="mixed", accept="ties", polish="xges",
    )  # fmt: skip
    default = order_search(score, list(range(alarm_small.n_vars)), max_iter=6, random_state=11)
    assert sorted(default.dag.edges()) == sorted(spelled.dag.edges())
    assert default.info == spelled.info and default.score == spelled.score


def test_order_search_rejects_an_unknown_kick_or_acceptance(asia):
    score = BDeuScore(asia)
    with pytest.raises(ValueError, match="kick"):
        order_search(score, list(range(asia.n_vars)), kick="flip", max_iter=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="accept"):
        order_search(score, list(range(asia.n_vars)), accept="any", max_iter=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kick"):
        PolishedILS(OrderScorer(score), kick="flip")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="accept"):
        PolishedILS(OrderScorer(score), accept="any")  # type: ignore[arg-type]


def test_ties_acceptance_moves_to_equal_score_networks(asia):
    # Asia's local searches all reach the same score, so every kick but one ties and is accepted.
    res = order_search(
        BDeuScore(asia), list(range(asia.n_vars)), max_iter=8, random_state=0, polish="ges"
    )
    assert res.info["accepted"] == 7


def test_strict_acceptance_never_moves_to_an_equal_score_network(asia):
    ils = PolishedILS(OrderScorer(BDeuScore(asia)), random_state=0, accept="strict")
    outs = _record_locals(ils)
    kicks = _record_kicks(ils)
    res = ils.run(list(range(asia.n_vars)), max_iterations=8)
    best = _best_so_far(outs, strict=True)
    assert res.dag is outs[best[-1]][1]
    assert res.info["accepted"] == len(res.trace) - 1
    assert all(dag is outs[best[k]][1] for k, (dag, _, _) in enumerate(kicks))


def test_swaps_kick_transposes_the_best_order_without_a_topological_order(alarm_small, monkeypatch):
    import causalbase.order.polished as polished

    monkeypatch.setattr(polished, "random_topological", _forbidden)
    n = alarm_small.n_vars
    ils = PolishedILS(
        OrderScorer(BDeuScore(alarm_small, prior="tetrad")), random_state=1, kick="swaps", n_swaps=2
    )
    outs = _record_locals(ils)
    kicks = _record_kicks(ils)
    ils.run(list(range(n)), max_iterations=5)
    assert len(kicks) == 5
    best = _best_so_far(outs)
    for k, (dag, order, out) in enumerate(kicks):
        assert dag is outs[best[k]][1] and order == list(outs[best[k]][0])
        assert sorted(out) == list(range(n))
        assert 0 < sum(a != b for a, b in zip(order, out, strict=True)) <= 4


def test_topo_kick_draws_a_topological_order_of_the_best_network(alarm_small):
    ils = PolishedILS(
        OrderScorer(BDeuScore(alarm_small, prior="tetrad")), random_state=1, kick="topo"
    )
    outs = _record_locals(ils)
    kicks = _record_kicks(ils)
    ils.run(list(range(alarm_small.n_vars)), max_iterations=6)
    best = _best_so_far(outs)
    for k, (dag, _, out) in enumerate(kicks):
        assert dag is outs[best[k]][1]
        pos = {v: i for i, v in enumerate(out)}
        assert sorted(out) == list(range(alarm_small.n_vars))
        assert all(pos[u] < pos[v] for u, v in dag.edges())


def test_polish_none_never_runs_ges_and_keeps_the_order_network(alarm_small, monkeypatch):
    import causalbase.order.polished as polished

    monkeypatch.setattr(polished, "ges", _forbidden)
    monkeypatch.setattr(polished, "xges", _forbidden)
    score = BDeuScore(alarm_small, prior="tetrad")
    ils = PolishedILS(OrderScorer(score), random_state=0, polish="none")
    outs = _record_locals(ils)
    res = ils.run(list(range(alarm_small.n_vars)), max_iterations=3)
    for order, dag, s in outs:
        assert sorted(dag.edges()) == sorted(_dag(ils.scorer.score(order).parents).edges())
        assert s == pytest.approx(ils.scorer.score(order).total, rel=1e-12)
    assert abs(res.score - score.score_dag(res.dag)) < 1e-6
    res = order_search(
        score, list(range(alarm_small.n_vars)), polish="none", max_iter=3, random_state=0
    )
    assert abs(res.score - score.score_dag(res.dag)) < 1e-6


def test_a_class_is_polished_once(alarm_small, monkeypatch):
    from causalbase.order import polished

    seen = []
    plain = polished._polish

    def counted(kind, score, dag, *more):
        seen.append(dag_to_cpdag(dag))
        return plain(kind, score, dag, *more)

    monkeypatch.setattr(polished, "_polish", counted)
    order_search(BDeuScore(alarm_small, prior="tetrad"), max_iter=12, random_state=0)
    assert 1 <= len(seen) < 13
    assert all(a != b for i, a in enumerate(seen) for b in seen[:i])
