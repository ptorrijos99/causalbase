import numpy as np
import pytest

from _samples import load_cell
from causalbase.data import as_continuous, as_discrete
from causalbase.order import OrderScorer
from causalbase.order.insertion import InsertionSearch
from causalbase.scores import BDeuScore, make_score


def _tetrad(data, bitsets=True):
    """BDeuScore(prior="tetrad"), counting row by row without `bitsets`."""
    score = BDeuScore(data, prior="tetrad")
    if not bitsets:
        score._bits = np.zeros((0, 1), np.uint64)
    return score


def _mask(nodes):
    m = 0
    for u in nodes:
        m |= 1 << int(u)
    return m


def reference_best_insertion(scorer, order, v):
    """Best insertion of v by sweeping adjacent swaps, calling the evaluator at every jump."""
    i = order.index(v)
    pred = _mask(order[:i])
    best_gain, best_j = 0.0, i
    pv, gain = pred, 0.0
    sv = scorer.local(v, pv)[0]
    for j in range(i - 1, -1, -1):
        u = order[j]
        pu = pv & ~(1 << u)
        su_old, su_new = scorer.local(u, pu)[0], scorer.local(u, pu | (1 << v))[0]
        pv = pu
        sv_new = scorer.local(v, pv)[0]
        gain += (sv_new - sv) + (su_new - su_old)
        sv = sv_new
        if gain > best_gain + 1e-9:
            best_gain, best_j = gain, j
    pv, gain = pred, 0.0
    sv = scorer.local(v, pv)[0]
    for j in range(i + 1, len(order)):
        u = order[j]
        su_old, su_new = scorer.local(u, pv | (1 << v))[0], scorer.local(u, pv)[0]
        pv |= 1 << u
        sv_new = scorer.local(v, pv)[0]
        gain += (sv_new - sv) + (su_new - su_old)
        sv = sv_new
        if gain > best_gain + 1e-9:
            best_gain, best_j = gain, j
    return best_gain, best_j


def reference_search(scorer, order, rng):
    order = list(order)
    while True:
        improved = False
        for v in rng.permutation(len(order)):
            g, j = reference_best_insertion(scorer, order, int(v))
            if g > 1e-9:
                order.remove(int(v))
                order.insert(j, int(v))
                improved = True
        if not improved:
            return order


@pytest.fixture(scope="module")
def alarm():
    ds, _ = load_cell("alarm", 0)
    return ds


@pytest.mark.parametrize("restarts", [0, 2])
def test_breaks_mark_every_candidate_that_can_change_the_result(alarm, restarts):
    ds = alarm
    sc = OrderScorer(BDeuScore(ds, prior="tetrad"), n_restarts=restarts)
    oracle = OrderScorer(BDeuScore(ds, prior="tetrad"), incremental=False, n_restarts=restarts)
    rng = np.random.default_rng(0)
    changed = 0
    for _ in range(25):
        order = [int(x) for x in rng.permutation(ds.n_vars)]
        k = int(rng.integers(0, ds.n_vars))
        node, preds = order[k], _mask(order[:k])
        brk = sc.breaks(node, preds)
        base = oracle.local(node, preds)
        for c in order[k + 1 :]:
            new = oracle.local(node, preds | (1 << c))
            if brk[c] < 0:
                assert new == base
            changed += new != base
    assert changed > 0  # the check above is not vacuous


@pytest.mark.parametrize("restarts", [0, 2])
def test_removing_a_candidate_off_the_greedy_path_changes_nothing(alarm, restarts):
    ds = alarm
    sc = OrderScorer(BDeuScore(ds, prior="tetrad"), n_restarts=restarts)
    oracle = OrderScorer(BDeuScore(ds, prior="tetrad"), incremental=False, n_restarts=restarts)
    rng = np.random.default_rng(1)
    for _ in range(25):
        order = [int(x) for x in rng.permutation(ds.n_vars)]
        k = int(rng.integers(1, ds.n_vars))
        node, preds = order[k], _mask(order[:k])
        moves = sc.path_moves(node, preds)
        base = oracle.local(node, preds)
        for c in order[:k]:
            if not (moves >> c) & 1:
                assert oracle.local(node, preds & ~(1 << c)) == base


@pytest.mark.parametrize("restarts", [0, 2])
@pytest.mark.parametrize("net", ["alarm", "hepar2"])
def test_best_move_equals_reference_sweep_bit_for_bit(net, restarts):
    ds, _ = load_cell(net, 0)
    fast = BDeuScore(ds, prior="tetrad")
    search = InsertionSearch(OrderScorer(fast, n_restarts=restarts))
    ref = OrderScorer(fast, n_restarts=restarts)
    order = [int(x) for x in np.random.default_rng(2).permutation(ds.n_vars)]
    for v in order[:: max(1, ds.n_vars // 25)]:
        assert search.best_move(order, v) == reference_best_insertion(ref, order, v)


@pytest.mark.parametrize("restarts", [0, 2])
def test_search_reaches_the_reference_local_optimum(alarm, restarts):
    ds = alarm
    fast = BDeuScore(ds, prior="tetrad")
    start = [int(x) for x in np.random.default_rng(3).permutation(ds.n_vars)]
    expected = reference_search(
        OrderScorer(fast, n_restarts=restarts), start, np.random.default_rng(4)
    )
    sc = OrderScorer(fast, n_restarts=restarts)
    order, score = InsertionSearch(sc).run(start, np.random.default_rng(4))
    assert order == expected
    assert score == pytest.approx(sc.score(order).total, rel=1e-12)


# What the search gave before the evaluator and the counting kernel were optimised
# (start: default_rng(7).permutation; visiting order: default_rng(11)).
BEFORE = {
    ("alarm", 0): (
        [
            0,
            10,
            11,
            14,
            35,
            20,
            33,
            4,
            26,
            27,
            34,
            29,
            18,
            12,
            19,
            8,
            3,
            22,
            32,
            13,
            9,
            17,
            31,
            36,
            30,
            7,
            1,
            15,
            6,
            16,
            23,
            24,
            5,
            28,
            25,
            2,
            21,
        ],
        -53941.60046330815,
    ),
    ("alarm", 2): (
        [
            0,
            10,
            11,
            14,
            35,
            20,
            33,
            4,
            26,
            27,
            34,
            29,
            18,
            12,
            19,
            8,
            22,
            3,
            32,
            13,
            9,
            17,
            31,
            36,
            30,
            7,
            1,
            15,
            6,
            16,
            23,
            24,
            5,
            28,
            25,
            2,
            21,
        ],
        -53941.60046330815,
    ),
    ("child", 0): (
        [9, 13, 4, 12, 18, 3, 14, 17, 16, 2, 6, 15, 1, 0, 10, 7, 11, 5, 19, 8],
        -61999.82802742705,
    ),
    ("child", 2): (
        [9, 13, 4, 12, 18, 3, 14, 17, 16, 2, 6, 15, 1, 0, 10, 7, 11, 5, 19, 8],
        -61999.82802742705,
    ),
}


@pytest.mark.parametrize("net,restarts", list(BEFORE))
def test_search_gives_the_orders_and_scores_it_gave_before(net, restarts):
    ds, _ = load_cell(net, 0)
    sc = OrderScorer(BDeuScore(ds, prior="tetrad"), n_restarts=restarts)
    start = [int(v) for v in np.random.default_rng(7).permutation(ds.n_vars)]
    order, score = InsertionSearch(sc).run(start, np.random.default_rng(11))
    expected_order, expected_score = BEFORE[(net, restarts)]
    assert order == expected_order
    assert score == pytest.approx(expected_score, rel=1e-12)


@pytest.mark.parametrize("restarts", [0, 2])
def test_search_does_not_depend_on_the_kernel_or_on_the_caches(alarm, restarts):
    start = [int(v) for v in np.random.default_rng(3).permutation(alarm.n_vars)]

    def go(**kw):
        sc = OrderScorer(_tetrad(alarm, kw.pop("bitsets", True)), n_restarts=restarts, **kw)
        return InsertionSearch(sc).run(start, np.random.default_rng(4), max_passes=2)

    expected = go()
    assert go(bitsets=False) == expected
    assert go(memo_slots=1, exact_cap=0) == expected
    assert go(incremental=False) == expected


@pytest.mark.parametrize("restarts", [0, 2])
@pytest.mark.parametrize("name", ["gaussian_bic", "bge", "bic", "bdeu"])
def test_the_compiled_search_is_the_plain_one(name, restarts):
    rng = np.random.default_rng(5)
    for n_vars, rows in ((12, 300), (18, 500), (70, 200)):
        x = rng.normal(size=(rows, n_vars))
        for v in range(1, n_vars):
            for u in rng.choice(v, min(v, 2), replace=False):
                x[:, v] += rng.uniform(0.5, 1.5) * x[:, u]
        if name in ("gaussian_bic", "bge"):
            data = as_continuous(x)
        else:
            data = as_discrete(np.argsort(np.argsort(x, axis=0), axis=0) * 3 // rows)
        score = make_score(name, data)
        start = [int(v) for v in rng.permutation(n_vars)]
        passes = 1 if n_vars > 60 else None
        plain = InsertionSearch(OrderScorer(score, n_restarts=restarts))
        order = plain._climb(list(start), np.random.default_rng(1), passes, None)
        search = InsertionSearch(OrderScorer(score, n_restarts=restarts))
        got, total = search.run(start, np.random.default_rng(1), passes)
        expected = plain.scorer.score(order)
        assert total == pytest.approx(expected.total, rel=1e-9)
        assert got == order
        assert search.parents == list(expected.parents)


def test_the_compiled_search_makes_room_for_long_paths():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(1000, 30))
    x[:, 0] = x[:, 1:].sum(axis=1) + rng.normal(size=1000)
    search = InsertionSearch(OrderScorer(make_score("gaussian_bic", as_continuous(x))))
    order, _ = search.run([*range(1, 30), 0], np.random.default_rng(0))
    assert len(search.parents[0]) > 20
    assert sorted(order) == list(range(30))
