"""PC and CD-NOD learn what causal-learn's do, on the same tests and the same data.

``fixtures/causallearn/graphs.json`` holds the graphs causal-learn 0.1.4.4 learns
(``pc`` and ``cdnod`` with their defaults: stable skeleton, ``uc_rule=0``,
``uc_priority=2``) on the problems of ``_constraint_data.py``; see
``fixtures/causallearn/record.py``. If this fails, fix the code: never record
the fixture from causalbase.

The skeleton must always agree. The orientations may differ only where
causal-learn's result has a directed cycle and ours has none: its check for
cycles in Meek's rules keeps an incomplete set of ancestors and can let one
through.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from _constraint_data import problem
from causalbase.constraint import cdnod, make_ci_test, pc
from causalbase.graph import DAG, PDAG

FIXTURE = Path(__file__).parent.parent / "fixtures" / "causallearn" / "graphs.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


def _graph(n: int, case: dict) -> PDAG:
    graph = PDAG(n)
    for u, v in case["directed"]:
        graph.add_directed(u, v)
    for u, v in case["undirected"]:
        graph.add_undirected(u, v)
    return graph


def _acyclic(graph: PDAG) -> bool:
    directed = np.zeros((graph.num_nodes, graph.num_nodes), dtype=bool)
    for u, v in graph.directed_edges():
        directed[u, v] = True
    try:
        DAG.from_amat(directed)
    except ValueError:
        return False
    return True


def test_pc_and_cdnod_agree_with_causal_learn() -> None:
    assert len(CASES) == 60
    differ = []
    for case in CASES:
        data = problem(case)
        test = make_ci_test(case["test"], data)
        ours = (
            pc(test, case["alpha"]).cpdag
            if case["method"] == "pc"
            else cdnod(test, -1, case["alpha"]).cpdag
        )
        theirs = _graph(data.shape[1], case)
        skeleton = ours.adjacency() | ours.adjacency().T
        assert np.array_equal(skeleton, theirs.adjacency() | theirs.adjacency().T), case
        if ours != theirs:
            assert _acyclic(ours) and not _acyclic(theirs), case
            differ.append(case)
    # The comparison means something only if nearly every case agrees outright.
    assert len(differ) <= 2
