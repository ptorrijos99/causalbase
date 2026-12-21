"""Graphs out: DOT text for Graphviz, and networkx graphs."""

from __future__ import annotations

import pytest

from causalbase.graph import DAG, PDAG


def _pdag() -> PDAG:
    g = PDAG(3)
    g.add_directed(0, 1)
    g.add_undirected(1, 2)
    return g


def test_to_dot_writes_every_node_and_edge() -> None:
    dot = DAG.from_edges(3, [(0, 1), (0, 2)]).to_dot(names=["Rain", "Wet grass", "Traffic"])
    assert dot.startswith("digraph {") and dot.rstrip().endswith("}")
    assert '"Rain" -> "Wet grass";' in dot and '"Rain" -> "Traffic";' in dot
    assert '"Traffic";' in dot.replace('"Rain" -> "Traffic";', "")
    pdag = _pdag().to_dot()
    assert '"0" -> "1";' in pdag and '"1" -> "2" [dir=none];' in pdag


def test_to_dot_escapes_quotes_and_checks_the_names() -> None:
    assert '"say \\"hi\\""' in DAG(1).to_dot(names=['say "hi"'])
    with pytest.raises(ValueError, match="names"):
        DAG(2).to_dot(names=["only one"])


def test_to_networkx_keeps_nodes_edges_and_marks() -> None:
    nx = pytest.importorskip("networkx")
    g = DAG.from_edges(3, [(0, 1), (1, 2)]).to_networkx(names=["a", "b", "c"])
    assert isinstance(g, nx.DiGraph)
    assert list(g.nodes) == ["a", "b", "c"] and sorted(g.edges) == [("a", "b"), ("b", "c")]
    h = _pdag().to_networkx()
    assert h.edges[0, 1]["directed"] and not h.edges[1, 2]["directed"]
    assert h.has_edge(2, 1) and not h.has_edge(1, 0)  # an undirected edge goes both ways


def test_repeated_names_are_refused() -> None:
    # Two nodes with one name would merge into one in DOT and in networkx.
    with pytest.raises(ValueError, match="distinct"):
        DAG.from_edges(2, [(0, 1)]).to_dot(names=["A", "A"])
