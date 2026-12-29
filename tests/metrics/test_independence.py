"""The fusion metrics against d-separation and against every order of the variables."""

import itertools
import json
import random
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

from causalbase.graph import DAG
from causalbase.metrics import _fusion_kernels as kernels
from causalbase.metrics.independence import (
    fsim,
    fusion,
    fusion_order,
    minimal_imap,
    smallest_fusion,
)

FIXTURE = Path(__file__).parent.parent / "fixtures" / "fusion" / "pairs.json"


@pytest.fixture
def solver() -> None:
    """Skip when OR-Tools is missing or its libraries cannot be loaded in this process."""
    try:
        from ortools.sat.python import cp_model  # noqa: F401
    except (ImportError, OSError) as error:
        pytest.skip(f"OR-Tools cannot be loaded: {error}")


def _random_dag(n: int, p: float, rng: random.Random) -> DAG:
    order = list(range(n))
    rng.shuffle(order)
    pairs = itertools.combinations(range(n), 2)
    return DAG.from_edges(n, [(order[i], order[j]) for i, j in pairs if rng.random() < p])


def _d_separated(dag: DAG, x: int, y: int, z: set[int]) -> bool:
    """Reachability of Koller and Friedman (Algorithm 3.1)."""
    ancestors = set(z)
    for v in z:
        ancestors |= dag.ancestors(v)
    visited: set[tuple[int, bool]] = set()
    todo = [(x, True)]
    while todo:
        v, up = todo.pop()
        if (v, up) in visited:
            continue
        visited.add((v, up))
        if v not in z and v == y:
            return False
        if up and v not in z:
            todo += [(p, True) for p in dag.parents(v)] + [(c, False) for c in dag.children(v)]
        elif not up:
            if v not in z:
                todo += [(c, False) for c in dag.children(v)]
            if v in z or v in ancestors:
                todo += [(p, True) for p in dag.parents(v)]
    return True


def _imap_by_definition(dag: DAG, order: list[int]) -> set[tuple[int, int]]:
    arcs = set()
    for k, y in enumerate(order):
        before = set(order[:k])
        arcs |= {(x, y) for x in before if not _d_separated(dag, x, y, before - {x})}
    return arcs


def _smallest_by_enumeration(dags: list[DAG]) -> int:
    """The parents of a variable depend on which variables precede it, not on their order."""
    n = dags[0].num_nodes
    best = {0: 0}
    for mask in range(1, 1 << n):
        sizes = []
        for y in (v for v in range(n) if mask >> v & 1):
            before = {v for v in range(n) if mask >> v & 1 and v != y}
            parents = {x for g in dags for x in before if not _d_separated(g, x, y, before - {x})}
            sizes.append(best[mask & ~(1 << y)] + len(parents))
        best[mask] = min(sizes)
    return best[(1 << n) - 1]


def _heuristic_by_definition(dags: list[DAG]) -> list[int]:
    """The order of `fusion_order`, computing every cost again at each step."""
    left = list(range(dags[0].num_nodes))
    parents = [{v: set(g.parents(v)) for v in left} for g in dags]
    order: list[int] = []

    def children(pa: dict[int, set[int]], x: int) -> list[int]:
        return [v for v in left if x in pa[v]]

    def cost(pa: dict[int, set[int]], x: int) -> int:
        kids = children(pa, x)
        to_kids = sum(len(pa[x] - pa[c]) for c in kids)
        to_x = set().union(*(pa[c] for c in kids)) - pa[x] - set(kids) - {x}
        return len(kids) + to_kids + len(to_x)

    def ancestors(pa: dict[int, set[int]], v: int) -> set[int]:
        return pa[v].union(*(ancestors(pa, p) for p in pa[v]))

    while left:
        x = min(left, key=lambda v: (sum(cost(pa, v) for pa in parents), v))
        for pa in parents:
            kids = children(pa, x)
            while kids:
                c = next(c for c in kids if not ancestors(pa, c) & set(kids))
                kids.remove(c)
                pa[c] = pa[x] = pa[c] - {x} | pa[x]
                pa[x] = pa[x] | {c}
            del pa[x]
        left.remove(x)
        order.insert(0, x)
    return order


def _packed(dags: list[DAG]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = [kernels.masks(g.adjacency().view(np.uint8)) for g in dags]
    return tuple(np.stack([p[k] for p in parts]) for k in range(3))  # type: ignore[return-value]


def test_the_enumeration_agrees_with_every_permutation():
    rng = random.Random(12)
    dags = [_random_dag(5, 0.5, rng) for _ in range(2)]
    sizes = []
    for order in itertools.permutations(range(5)):
        arcs: set[tuple[int, int]] = set()
        for g in dags:
            arcs |= _imap_by_definition(g, list(order))
        sizes.append(len(arcs))
    assert _smallest_by_enumeration(dags) == min(sizes)


def test_minimal_imap_has_the_parents_that_d_separation_gives():
    rng = random.Random(1)
    for _ in range(150):
        n = rng.randint(2, 9)
        dag = _random_dag(n, rng.uniform(0.15, 0.6), rng)
        order = list(range(n))
        rng.shuffle(order)
        assert set(minimal_imap(dag, order).edges()) == _imap_by_definition(dag, order)


def test_minimal_imap_for_a_topological_order_is_the_dag_itself():
    rng = random.Random(2)
    for _ in range(50):
        dag = _random_dag(rng.randint(2, 30), 0.15, rng)
        assert minimal_imap(dag, dag.topological_order()) == dag


def test_fusion_is_the_union_of_the_minimal_imaps():
    rng = random.Random(3)
    dags = [_random_dag(8, 0.3, rng) for _ in range(3)]
    order = [3, 1, 7, 0, 2, 6, 5, 4]
    expected: set[tuple[int, int]] = set()
    for g in dags:
        expected |= set(minimal_imap(g, order).edges())
    assert set(fusion(dags, order).edges()) == expected


def test_fusion_order_places_last_the_variable_cheapest_to_make_a_sink():
    # 2 is a sink of both; without it, making 0 or 1 a sink takes one reversal, and 0 goes last.
    chain, fork = DAG.from_edges(3, [(0, 1), (1, 2)]), DAG.from_edges(3, [(1, 0), (1, 2)])
    assert fusion_order([chain, fork]) == [1, 0, 2]
    assert fusion_order([DAG(4)]) == [3, 2, 1, 0]  # ties go to the lowest index


@pytest.mark.parametrize(
    ("n", "count", "repeats"), [(4, 1, 100), (7, 3, 100), (20, 4, 20), (70, 3, 2)]
)
def test_fusion_order_is_the_one_of_its_definition(n, count, repeats):
    rng = random.Random(n)
    for _ in range(repeats):
        dags = [_random_dag(n, min(0.8, rng.uniform(1.0, 5.0) / n), rng) for _ in range(count)]
        before = [g.edges() for g in dags]
        assert fusion_order(dags) == _heuristic_by_definition(dags)
        assert [g.edges() for g in dags] == before


def test_fusion_without_an_order_takes_the_heuristic_one():
    rng = random.Random(5)
    dags = [_random_dag(12, 0.25, rng) for _ in range(3)]
    assert fusion(dags) == fusion(dags, fusion_order(dags))


def test_kernel_boundary_agrees_with_the_minimal_imap():
    rng = random.Random(4)
    for _ in range(100):
        n = rng.randint(2, 40)
        dag = _random_dag(n, rng.uniform(1.0, 3.0) / n, rng)
        pa, ch, anc = kernels.masks(dag.adjacency().view(np.uint8))
        order = list(range(n))
        rng.shuffle(order)
        imap = minimal_imap(dag, order)
        prefix = 0
        for y in order:
            b = int(kernels.boundary(pa, ch, anc, y, prefix))
            assert {x for x in range(n) if b >> x & 1} == set(imap.parents(y))
            prefix |= 1 << y


def test_kernel_separation_agrees_with_d_separation():
    rng = random.Random(14)
    for _ in range(300):
        n = rng.randint(3, 12)
        dag = _random_dag(n, rng.uniform(0.15, 0.5), rng)
        pa, ch, anc = kernels.masks(dag.adjacency().view(np.uint8))
        x, y = rng.sample(range(n), 2)
        given = {v for v in range(n) if v not in (x, y) and rng.random() < 0.4}
        mask = sum(1 << v for v in given)
        assert bool(kernels.separated(pa, ch, anc, x, y, mask)) == _d_separated(dag, x, y, given)


# Sets of DAGs on which the search goes wrong if a variable without descendants among those
# left is put last while some subset of them separates it from a member of its boundary.
SEPARABLE = [
    (
        8,
        [
            [(0, 2), (0, 4), (0, 6), (2, 6), (3, 1), (3, 7), (5, 2), (5, 7), (7, 4), (7, 6)],
            [
                (0, 2),
                (1, 2),
                (1, 3),
                (2, 3),
                (4, 0),
                (4, 2),
                (4, 3),
                (5, 4),
                (5, 6),
                (5, 7),
                (6, 0),
                (6, 3),
            ],
        ],
    ),
    (
        10,
        [
            [(0, 1), (0, 5), (0, 8), (3, 2), (3, 5), (5, 1), (8, 2), (8, 5), (9, 4), (9, 5)],
            [(1, 6), (1, 8), (3, 6), (5, 2), (6, 0), (8, 2)],
        ],
    ),
]


@pytest.mark.parametrize(("n", "arcs"), SEPARABLE)
def test_search_keeps_a_variable_that_a_subset_separates_from_its_boundary(n, arcs):
    dags = [DAG.from_edges(n, g) for g in arcs]
    pas, chs, ancs = _packed(dags)
    edges = len({frozenset(e) for g in arcs for e in g})
    fill, order = kernels.search(pas, chs, ancs, n * n, 10**7, *kernels.patterns(pas, chs, 6))
    assert edges + fill == _smallest_by_enumeration(dags)
    assert fusion(dags, order.tolist()).num_edges == edges + fill


def test_patterns_never_exceed_the_fill_in_of_any_way_to_place_what_is_left():
    rng = random.Random(15)
    positive = tight = 0
    for _ in range(80):
        n = rng.randint(5, 9)
        dags = [_random_dag(n, rng.uniform(0.2, 0.4), rng) for _ in range(rng.randint(2, 3))]
        pas, chs, ancs = _packed(dags)
        near = [int(np.bitwise_or.reduce(pas[:, v] | chs[:, v])) for v in range(n)]
        found = kernels.patterns(pas, chs, 5)
        least = [0] * (1 << n)
        for left in range(1, 1 << n):
            costs = []
            for y in (v for v in range(n) if left >> v & 1):
                before = left & ~(1 << y)
                parents = 0
                for i in range(len(dags)):
                    parents |= int(kernels.boundary(pas[i], chs[i], ancs[i], y, before))
                costs.append(least[before] + (parents & ~near[y]).bit_count())
            least[left] = min(costs)
            assert kernels.pattern_bound(left, *found) <= least[left]
        bound = int(kernels.pattern_bound((1 << n) - 1, *found))
        positive += bound > 0
        tight += bound == least[-1] > 0
    assert positive >= 20 and tight >= 10


@pytest.mark.parametrize("wide", [False, True])
def test_refining_returns_the_size_of_its_order_and_never_a_worse_one(wide):
    rng = random.Random(16)
    better = 0
    for _ in range(30):
        n = rng.randint(2, 30)
        dags = [_random_dag(n, 3.0 / n, rng) for _ in range(rng.randint(1, 3))]
        inputs = (
            kernels.wide_masks(np.stack([g.adjacency().view(np.uint8) for g in dags]))
            if wide
            else _packed(dags)
        )
        refine = kernels.wide_refine if wide else kernels.refine
        start = np.array([rng.sample(range(n), n)])
        once_size, once = refine(*inputs, start, 0, 0)
        size, order = refine(*inputs, start, 40, 0)
        assert fusion(dags, start[0].tolist()).num_edges >= once_size >= size
        assert fusion(dags, once.tolist()).num_edges == once_size
        assert fusion(dags, order.tolist()).num_edges == size
        better += size < once_size
    assert better > 0


def test_remembered_costs_are_those_of_the_variable_and_its_predecessors():
    """With a single slot every cost asked for collides with the one before."""
    rng = random.Random(17)
    dags = [_random_dag(9, 0.3, rng) for _ in range(2)]
    sets = _packed(dags)
    wide = kernels.wide_masks(np.stack([g.adjacency().view(np.uint8) for g in dags]))
    keys, vals = np.zeros(1, np.int64), np.full(1, -1, np.int64)
    wide_keys, wide_vals = np.zeros((1, 1), np.int64), np.full(1, -1, np.int64)
    work = np.zeros((4, 1), np.int64)
    for _ in range(300):
        prefix = rng.getrandbits(9)
        base = np.zeros(2, np.int64)
        for v in (v for v in range(9) if prefix >> v & 1):
            base |= sets[2][:, v]
        for y in (y for y in range(9) if not prefix >> y & 1):
            cost = kernels._cost(*sets, y, prefix)
            assert kernels._cached(*sets, y, prefix, base, keys, vals) == cost
            words = np.array([prefix])
            found = kernels._wide_cached(*wide, y, words, base[:, None], wide_keys, wide_vals, work)
            assert found == cost


def test_kernel_bit_helpers():
    for i in range(62):
        assert kernels.lowest_bit(1 << i) == i
        assert kernels.lowest_bit((1 << i) | (1 << 61)) == i
    rng = random.Random(5)
    for _ in range(200):
        x = rng.getrandbits(62)
        assert kernels.popcount(x) == bin(x).count("1")


def test_fsim_of_the_examples_of_the_paper():
    gold = DAG.from_edges(4, [(0, 2), (1, 2), (2, 3)])
    assert fsim(gold, DAG(4)).value == 3
    assert fsim(gold, DAG.from_edges(4, [(0, 1), (2, 0), (2, 1), (2, 3)])).value == 1


def test_fsim_of_markov_equivalent_dags_is_zero():
    rng = random.Random(6)
    for _ in range(40):
        dag = _random_dag(rng.randint(2, 20), 0.2, rng)
        other = dag.copy()
        for u, v in dag.edges():  # reverse the covered arcs one at a time
            if other.has_edge(u, v) and other.parents(v) - {u} == other.parents(u):
                other.remove_edge(u, v)
                other.add_edge(v, u)
        result = fsim(dag, other)
        assert (result.value, result.lower) == (0, 0)


def test_smallest_fusion_of_the_three_dags_of_the_paper_has_five_arcs():
    dags = [
        DAG.from_edges(4, [(0, 1), (1, 2), (3, 2)]),
        DAG.from_edges(4, [(0, 3), (1, 2), (3, 2)]),
        DAG.from_edges(4, [(0, 3), (0, 2), (2, 1)]),
    ]
    result = smallest_fusion(dags)
    assert (result.size, result.lower) == (5, 5)


@pytest.mark.parametrize("budget", [None, 3000, 0])
def test_smallest_fusion_is_the_smallest_over_every_order(budget, request):
    if budget == 0:
        request.getfixturevalue("solver")
    rng = random.Random(7)
    for trial in range(40):
        n = rng.randint(5, 8)
        dags = [_random_dag(n, rng.uniform(0.3, 0.6), rng) for _ in range(rng.randint(2, 3))]
        result = smallest_fusion(dags, search_budget=budget)
        assert result.optimal, trial
        assert result.size == _smallest_by_enumeration(dags), trial
        assert fusion(dags, result.order).num_edges == result.size, trial


def test_search_and_solver_agree_on_larger_pairs(solver):
    rng = random.Random(8)
    for trial in range(25):
        n = rng.randint(10, 22)
        a, b = _random_dag(n, 2.0 / n, rng), _random_dag(n, 2.5 / n, rng)
        searched = smallest_fusion([a, b], search_budget=200_000)
        solved = smallest_fusion([a, b], search_budget=0)
        assert searched.optimal and solved.optimal, trial
        assert searched.size == solved.size, trial
        assert fusion([a, b], solved.order).num_edges == solved.size, trial


def test_fsim_is_twice_the_fusion_minus_the_inputs_and_symmetric():
    rng = random.Random(9)
    for _ in range(30):
        n = rng.randint(4, 14)
        a, b = _random_dag(n, 0.25, rng), _random_dag(n, 0.25, rng)
        result = fsim(a, b)
        assert result.value == 2 * smallest_fusion([a, b]).size - a.num_edges - b.num_edges
        assert result.value == fsim(b, a).value
        assert result.value >= len(
            {frozenset(e) for e in a.edges()} ^ {frozenset(e) for e in b.edges()}
        )


def test_without_exact_the_value_is_an_upper_bound_with_a_valid_order():
    rng = random.Random(10)
    unproven = 0
    for _ in range(40):
        n = rng.randint(6, 16)
        a, b = _random_dag(n, 0.3, rng), _random_dag(n, 0.3, rng)
        quick, best = fsim(a, b, exact=False), fsim(a, b)
        assert quick.lower <= best.value <= quick.value
        assert 2 * fusion([a, b], quick.order).num_edges - a.num_edges - b.num_edges == quick.value
        unproven += best.optimal and not quick.optimal
    assert unproven > 0  # nothing is proved beyond the bounds, even when the value is the best


@pytest.mark.parametrize("bits", [62, 3])
def test_without_exact_the_value_is_mostly_the_smallest(monkeypatch, bits):
    monkeypatch.setattr(kernels, "MAX_BITS", bits)
    cases = json.loads(FIXTURE.read_text())
    reached = 0
    for case in cases:
        a = DAG.from_edges(case["n"], [tuple(e) for e in case["a"]])
        b = DAG.from_edges(case["n"], [tuple(e) for e in case["b"]])
        quick = fsim(a, b, exact=False)
        assert quick.value >= case["fsim"], case["net"]
        assert fsim(a, b, exact=False) == quick
        reached += quick.value == case["fsim"]
    assert reached >= 0.8 * len(cases)


def test_parts_too_wide_for_bit_masks_give_the_same_fusion(monkeypatch, solver):
    rng = random.Random(11)
    pairs = []
    for _ in range(12):
        n = rng.randint(12, 20)
        pairs.append([_random_dag(n, 2.5 / n, rng), _random_dag(n, 2.5 / n, rng)])
    narrow = [smallest_fusion(pair) for pair in pairs]
    monkeypatch.setattr(kernels, "MAX_BITS", 3)
    for pair, expected in zip(pairs, narrow, strict=True):
        result = smallest_fusion(pair)
        assert result.optimal and expected.optimal
        assert result.size == expected.size
        assert fusion(pair, result.order).num_edges == result.size


class _Broken(types.ModuleType):
    """A module whose libraries fail to load, as OR-Tools does next to an incompatible library."""

    def __getattr__(self, name: str) -> None:
        raise OSError("[WinError 127] procedure not found")


@pytest.mark.parametrize("module", [None, _Broken("ortools.sat.python")])
def test_without_the_solver_the_result_is_an_interval_and_a_warning(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "ortools.sat.python", module)
    rng = random.Random(8)
    open_pairs = 0
    for _ in range(25):
        n = rng.randint(10, 22)
        a, b = _random_dag(n, 2.0 / n, rng), _random_dag(n, 2.5 / n, rng)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = smallest_fusion([a, b], search_budget=0)
        best = smallest_fusion([a, b], search_budget=200_000)
        assert result.lower <= best.size <= result.size
        assert fusion([a, b], result.order).num_edges == result.size
        told = [
            w
            for w in caught
            if issubclass(w.category, RuntimeWarning) and "OR-Tools" in str(w.message)
        ]
        assert bool(told) == (not result.optimal)
        open_pairs += not result.optimal
    assert open_pairs > 0


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture not generated")
def test_when_the_time_runs_out_the_result_is_an_interval(solver):
    cases = [c for c in json.loads(FIXTURE.read_text()) if c["largest_part"] > 20]
    cases = sorted(cases, key=lambda c: -c["largest_part"])[:6]
    open_pairs = raised = 0
    for case in cases:
        a = DAG.from_edges(case["n"], [tuple(e) for e in case["a"]])
        b = DAG.from_edges(case["n"], [tuple(e) for e in case["b"]])
        result = fsim(a, b, search_budget=0, time_limit=0.01)
        raised += result.lower > fsim(a, b, exact=False).lower
        assert result.lower <= case["fsim"] <= result.value, case["net"]
        size = fusion([a, b], result.order).num_edges
        assert 2 * size - a.num_edges - b.num_edges == result.value, case["net"]
        open_pairs += not result.optimal
    assert open_pairs > 0
    assert raised >= 3  # by the patterns, before the solver proves anything


def test_small_parts_are_settled_without_the_solver(monkeypatch):
    monkeypatch.setitem(sys.modules, "ortools.sat.python", None)
    rng = random.Random(13)
    for trial in range(40):
        n = rng.randint(14, 20)
        a, b = _random_dag(n, 3.0 / n, rng), _random_dag(n, 3.0 / n, rng)
        assert fsim(a, b).optimal, trial


def test_orders_must_be_permutations():
    dag = DAG.from_edges(3, [(0, 1)])
    with pytest.raises(ValueError, match="permutation"):
        minimal_imap(dag, [0, 1])
    with pytest.raises(ValueError, match="permutation"):
        fusion([dag], [0, 1, 1])


def test_dags_without_variables_or_arcs():
    assert fusion_order([DAG(0)]) == []
    assert smallest_fusion([DAG(0), DAG(0)]).size == 0
    result = fsim(DAG(5), DAG(5))
    assert (result.value, result.lower, sorted(result.order)) == (0, 0, [0, 1, 2, 3, 4])


def test_inputs_must_share_the_variables():
    with pytest.raises(ValueError, match="node count mismatch"):
        fsim(DAG(3), DAG(4))
    with pytest.raises(ValueError, match="at least one"):
        smallest_fusion([])


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture not generated")
def test_fsim_of_pairs_of_learned_networks_solved_by_two_other_methods(solver):
    cases = json.loads(FIXTURE.read_text())
    assert len(cases) >= 50
    for case in cases:
        a = DAG.from_edges(case["n"], [tuple(e) for e in case["a"]])
        b = DAG.from_edges(case["n"], [tuple(e) for e in case["b"]])
        result = fsim(a, b, time_limit=120)
        assert result.optimal, case["net"]
        assert result.value == case["fsim"], case["net"]


def test_an_order_of_floats_is_refused():
    dag = DAG.from_edges(2, [(0, 1)])
    with pytest.raises(ValueError, match="permutation"):
        fusion([dag], [0.5, 1.0])
