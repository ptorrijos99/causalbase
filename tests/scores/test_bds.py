"""BDs (``BDeuScore(sparse=True)``): the imaginary sample spread over the configurations seen."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest

from causalbase.data import DiscreteDataset
from causalbase.scores import BDeuScore
from causalbase.scores._tetrad import TetradBDeuReference


def _data(n_rows: int = 400, seed: int = 0) -> DiscreteDataset:
    """Five variables of 2 to 4 levels; the third depends on the first two, so that some
    configurations of large parent sets never occur."""
    rng = np.random.default_rng(seed)
    cards = [2, 3, 4, 3, 2]
    v = np.column_stack([rng.integers(0, c, n_rows) for c in cards])
    v[:, 2] = (v[:, 0] + v[:, 1]) % 4
    return DiscreteDataset(
        v, cards, [f"X{i}" for i in range(5)], [[str(k) for k in range(c)] for c in cards]
    )


def _reference(
    data: DiscreteDataset, node: int, parents: tuple[int, ...], ess: float, sparse: bool
) -> float:
    """BDeu or BDs of a family by plain counting."""
    v = np.asarray(data.values)
    r = int(data.cardinalities[node])
    q = int(np.prod([data.cardinalities[p] for p in parents])) if parents else 1
    keys = [tuple(row) for row in v[:, list(parents)]] if parents else [()] * len(v)
    counts: dict[tuple, np.ndarray] = {}
    for k, x in zip(keys, v[:, node], strict=True):
        counts.setdefault(k, np.zeros(r, dtype=int))[x] += 1
    q_eff = len(counts) if sparse else q
    a_j, a_jk = ess / q_eff, ess / (q_eff * r)
    total = 0.0
    for nk in counts.values():
        total += math.lgamma(a_j) - math.lgamma(a_j + nk.sum())
        total += sum(math.lgamma(a_jk + c) - math.lgamma(a_jk) for c in nk)
    return total


FAMILIES = [
    (n, ps)
    for n in range(5)
    for k in range(4)
    for ps in combinations([i for i in range(5) if i != n], k)
]


@pytest.mark.parametrize("ess", [1.0, 10.0])
def test_kernel_matches_reference(ess: float) -> None:
    data = _data()
    score = BDeuScore(data, ess=ess, expected_parents=None, sparse=True)
    for node, ps in FAMILIES:
        got = score.compute_family(node, np.array(ps, dtype=np.int64))
        assert got == pytest.approx(_reference(data, node, ps, ess, True), rel=1e-12, abs=1e-9)


def test_compiled_engine_matches_kernel() -> None:
    """The engine of the order searches and the kernels of GES give the same BDs."""
    data = _data()
    score = BDeuScore(data, ess=1.0, expected_parents=1.0, sparse=True)
    engine = score._engine()
    for node, ps in FAMILIES:
        assert engine.local_score(node, ps) == pytest.approx(
            score.local_score(node, ps), rel=1e-12, abs=1e-9
        )


def test_extensions_match_single_families() -> None:
    data = _data()
    score = BDeuScore(data, ess=1.0, expected_parents=None, sparse=True)
    engine = score._engine()
    for node in range(5):
        for k in range(3):
            for ps in combinations([i for i in range(5) if i != node], k):
                extra = np.array([x for x in range(5) if x != node and x not in ps], dtype=np.int64)
                batch = score.compute_extensions(node, np.array(ps, dtype=np.int64), extra)
                single = [
                    score.compute_family(node, np.array(sorted(ps + (int(x),)), dtype=np.int64))
                    for x in extra
                ]
                assert np.array_equal(batch, single)
                comp = engine.local_scores_add(node, sorted(ps), extra)
                assert np.allclose(comp, single, rtol=1e-12, atol=1e-9)


def test_equals_bdeu_when_every_configuration_occurs() -> None:
    data = _data(n_rows=2000)
    bds = BDeuScore(data, ess=1.0, expected_parents=None, sparse=True)
    bdeu = BDeuScore(data, ess=1.0, expected_parents=None)
    for node, ps in [(0, ()), (1, (0,)), (3, (0, 1)), (4, (1,))]:
        assert bds.local_score(node, ps) == pytest.approx(bdeu.local_score(node, ps), rel=1e-12)


def test_differs_from_bdeu_with_unseen_configurations() -> None:
    data = _data()  # X2 is a function of X0 and X1: most (X0, X1, X2) configurations never occur
    bds = BDeuScore(data, ess=1.0, expected_parents=None, sparse=True)
    bdeu = BDeuScore(data, ess=1.0, expected_parents=None)
    assert bds.local_score(3, (0, 1, 2)) != pytest.approx(bdeu.local_score(3, (0, 1, 2)))


def test_tetrad_prior() -> None:
    """With Tetrad's prior the compiled values are the reference's, and BDeu stays as it was."""
    data = _data()
    score = BDeuScore(data, ess=1.0, expected_parents=1.0, prior="tetrad", sparse=True)
    ref = TetradBDeuReference(data, 1.0, 1.0, sparse=True)
    plain = TetradBDeuReference(data, 1.0, 1.0)
    for node, ps in FAMILIES[:20]:
        assert score.local_score(node, ps) == pytest.approx(ref.local_score(node, ps), rel=1e-12)
    assert ref.bdeu.sparse and not plain.bdeu.sparse
    assert score._search_view().sparse
