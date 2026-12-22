"""DOT text and networkx graphs, for :meth:`DAG.to_dot` and the rest."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = ["check_names", "quoted", "to_dot", "to_networkx"]


def check_names(names: Sequence[str] | None, n: int) -> list[Any]:
    """Return the labels of `n` nodes: `names`, or the node indices if it is None."""
    if names is None:
        return list(range(n))
    names = list(names)
    if len(names) != n:
        raise ValueError(f"names has {len(names)} entries for a graph of {n} nodes")
    if len(set(names)) != n:
        raise ValueError("names must be distinct: a repeated name would merge two nodes")
    return names


def quoted(label: object) -> str:
    """Return `label` as a string of DOT."""
    text = str(label).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def to_dot(
    n: int,
    directed: list[tuple[int, int]],
    undirected: list[tuple[int, int]],
    names: Sequence[str] | None,
) -> str:
    """Return a graph in Graphviz's DOT language, undirected edges drawn without arrowheads."""
    labels = check_names(names, n)
    lines = ["digraph {"]
    lines += [f"    {quoted(label)};" for label in labels]
    lines += [f"    {quoted(labels[u])} -> {quoted(labels[v])};" for u, v in directed]
    lines += [f"    {quoted(labels[u])} -> {quoted(labels[v])} [dir=none];" for u, v in undirected]
    lines.append("}")
    return "\n".join(lines) + "\n"


def to_networkx(
    n: int,
    directed: list[tuple[int, int]],
    undirected: list[tuple[int, int]],
    names: Sequence[str] | None,
) -> Any:
    """Return a ``networkx.DiGraph``; an undirected edge is a pair of arcs marked undirected."""
    try:
        import networkx as nx
    except ImportError as error:
        raise ImportError("to_networkx needs networkx: pip install networkx") from error
    labels = check_names(names, n)
    graph = nx.DiGraph()
    graph.add_nodes_from(labels)
    graph.add_edges_from(((labels[u], labels[v]) for u, v in directed), directed=True)
    for u, v in undirected:
        graph.add_edge(labels[u], labels[v], directed=False)
        graph.add_edge(labels[v], labels[u], directed=False)
    return graph
