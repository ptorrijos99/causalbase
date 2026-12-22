"""Partial ancestral graphs: what data tell when some variables are not observed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.graph import _pag_kernels as kernels
from causalbase.graph._export import check_names, quoted
from causalbase.graph._pag_kernels import ARROW, CIRCLE, TAIL

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import numpy.typing as npt

    from causalbase.graph.dag import DAG

__all__ = ["PAG", "dag_to_pag"]

_LEFT = {CIRCLE: "o", ARROW: "<", TAIL: "-"}
_RIGHT = {CIRCLE: "o", ARROW: ">", TAIL: "-"}
_NAMES = {CIRCLE: "circle", ARROW: "arrow", TAIL: "tail"}
_DOT = {CIRCLE: "odot", ARROW: "normal", TAIL: "none"}


class PAG:
    """A partial ancestral graph over integer nodes ``0..num_nodes-1``.

    It describes all the causal graphs that data cannot tell apart when some
    variables may be latent, as a CPDAG does when none is. An arrowhead at `v`
    says that `v` does not cause the other end, in any of them; a tail, that it
    does, perhaps through other variables; and a circle, that they do not agree:

    - ``u --> v``: `u` causes `v`.
    - ``u <-> v``: neither causes the other, so a latent variable causes both.
    - ``u o-> v``: `v` does not cause `u`; `u` causes `v`, or a latent variable
      causes both, or both things happen.
    - ``u o-o v``: they depend on each other whatever is held fixed, and the
      data do not tell why.

    Parameters
    ----------
    marks : array-like of int, shape (n, n)
        At ``[u, v]``, the mark at `v` of the edge between `u` and `v`: 1 a
        circle, 2 an arrowhead and 3 a tail, and 0 without an edge.

    Raises
    ------
    ValueError
        If `marks` is not square, has other values, an edge with one mark
        only, or a tail without an arrowhead at the other end, which only
        selection bias can leave.

    Examples
    --------
    >>> from causalbase.graph import DAG, dag_to_pag
    >>> truth = DAG.from_edges(4, [(0, 2), (1, 2), (2, 3)])
    >>> pag = dag_to_pag(truth)
    >>> pag.edges()
    [(0, 'o->', 2), (1, 'o->', 2), (2, '-->', 3)]
    >>> pag.causes(2, 3), pag.causes(3, 0), pag.causes(0, 2)
    (True, False, None)
    """

    def __init__(self, marks: npt.ArrayLike) -> None:
        given = np.asarray(marks)
        if given.ndim != 2 or given.shape[0] != given.shape[1]:
            raise ValueError(f"marks must be a square matrix, got shape {given.shape}")
        out = given.astype(np.int8)
        if not np.array_equal(out, given) or out.min(initial=0) < 0 or out.max(initial=0) > TAIL:
            raise ValueError("marks must be 0, 1 (circle), 2 (arrowhead) or 3 (tail)")
        if np.diag(out).any() or ((out == 0) != (out.T == 0)).any():
            raise ValueError("marks must have both ends of each edge, between different nodes")
        if ((out == TAIL) & (out.T != ARROW)).any():
            raise ValueError("marks must have an arrowhead at the other end of a tail")
        out.flags.writeable = False
        self._marks = out

    @property
    def num_nodes(self) -> int:
        """int: Number of nodes."""
        return len(self._marks)

    @property
    def marks(self) -> npt.NDArray[np.int8]:
        """numpy.ndarray of int8: The matrix of marks, which cannot be written to."""
        return self._marks

    def adjacency(self) -> npt.NDArray[np.bool_]:
        """Return the symmetric matrix of which nodes have an edge."""
        out: npt.NDArray[np.bool_] = self._marks != 0
        return out

    def adjacent(self, v: int) -> frozenset[int]:
        """Return the nodes with an edge to `v`."""
        return frozenset(np.flatnonzero(self._marks[v]).tolist())

    def edges(self) -> list[tuple[int, str, int]]:
        """Return the edges as ``(u, kind, v)``, `u` before `v` where both ends are alike.

        `kind` is ``"-->"``, ``"<->"``, ``"o->"`` or ``"o-o"``.
        """
        out = []
        for u, v in np.argwhere(self._marks != 0).tolist():
            left, right = int(self._marks[v, u]), int(self._marks[u, v])
            if (right == ARROW and left != ARROW) or (left == right and u < v):
                out.append((u, f"{_LEFT[left]}-{_RIGHT[right]}", v))
        return out

    def directed_edges(self) -> list[tuple[int, int]]:
        """Return the pairs ``(u, v)`` with ``u --> v``."""
        return [(u, v) for u, kind, v in self.edges() if kind == "-->"]

    def bidirected_edges(self) -> list[tuple[int, int]]:
        """Return the pairs ``(u, v)``, `u` before `v`, with ``u <-> v``."""
        return [(u, v) for u, kind, v in self.edges() if kind == "<->"]

    def causes(self, u: int, v: int) -> bool | None:
        """Return whether `u` causes `v`, directly or through others.

        Returns
        -------
        bool or None
            True if a directed path leads from `u` to `v`; False if no path
            can be directed, so that `u` does not cause `v` in any of the
            graphs; and None otherwise.
        """
        M = self._marks
        if self._path(M.T == TAIL, u, v):
            return True
        onwards = (M != 0) & (M.T != ARROW) & (M != TAIL)
        return None if self._path(onwards, u, v) else False

    def _path(self, arcs: npt.NDArray[np.bool_], u: int, v: int) -> bool:
        seen = np.zeros(self.num_nodes, dtype=bool)
        new = arcs[u].copy()
        while new.any():
            if new[v]:
                return True
            seen |= new
            new = arcs[new].any(axis=0) & ~seen
        return False

    def to_dot(self, names: Sequence[str] | None = None) -> str:
        """Return the graph in Graphviz's DOT language.

        Parameters
        ----------
        names : sequence of str, optional
            A label per node; the node indices by default.
        """
        labels = check_names(names, self.num_nodes)
        lines = ["digraph {", *(f"    {quoted(label)};" for label in labels)]
        for u, _, v in self.edges():
            tail, head = _DOT[int(self._marks[v, u])], _DOT[int(self._marks[u, v])]
            lines.append(
                f"    {quoted(labels[u])} -> {quoted(labels[v])} "
                f"[dir=both, arrowtail={tail}, arrowhead={head}];"
            )
        return "\n".join([*lines, "}"]) + "\n"

    def to_networkx(self, names: Sequence[str] | None = None) -> Any:
        """Return a ``networkx.DiGraph`` with two arcs per edge.

        The arc from `u` to `v` has as ``mark`` the one at `v`: ``"circle"``,
        ``"arrow"`` or ``"tail"``.

        Parameters
        ----------
        names : sequence of str, optional
            A label per node; the node indices by default.
        """
        try:
            import networkx as nx
        except ImportError as error:
            raise ImportError("to_networkx needs networkx: pip install networkx") from error
        labels = check_names(names, self.num_nodes)
        graph = nx.DiGraph()
        graph.add_nodes_from(labels)
        for u, v in np.argwhere(self._marks != 0).tolist():
            graph.add_edge(labels[u], labels[v], mark=_NAMES[int(self._marks[u, v])])
        return graph

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PAG):
            return NotImplemented
        return bool(np.array_equal(self._marks, other._marks))

    def __hash__(self) -> int:
        return hash((self.num_nodes, self._marks.tobytes()))

    def __repr__(self) -> str:
        n_edges = int(np.count_nonzero(self._marks)) // 2
        return f"PAG(num_nodes={self.num_nodes}, num_edges={n_edges})"


def dag_to_pag(dag: DAG, latent: Iterable[int] = ()) -> PAG:
    """Return the PAG of a DAG of which some nodes are not observed.

    It is what :func:`~causalbase.constraint.fci` learns with tests that never
    err, and so what to compare it with when the true graph is known.

    Parameters
    ----------
    dag : DAG
        The true graph.
    latent : iterable of int, default=()
        The nodes that are not observed.

    Returns
    -------
    PAG
        Over the other nodes, numbered in the same order.

    Raises
    ------
    ValueError
        If a latent node is not in `dag`.

    Notes
    -----
    The nodes that no set of observed ones separates are joined (Richardson
    and Spirtes, 2002), and the marks that every graph with the same
    independences shares come from the rules of Zhang (2008), which find them
    all.

    Examples
    --------
    >>> from causalbase.graph import DAG, dag_to_pag
    >>> dag = DAG.from_edges(5, [(0, 1), (3, 2), (4, 1), (4, 2)])
    >>> dag_to_pag(dag, latent=[4]).edges()  # 1 and 2 have a latent common cause
    [(0, 'o->', 1), (1, '<->', 2), (3, 'o->', 2)]
    """
    n = dag.num_nodes
    hidden = np.zeros(n, dtype=bool)
    for v in latent:
        if not 0 <= v < n:
            raise ValueError(f"latent has {v!r}, which is not a node of a graph of {n}")
        hidden[v] = True
    seen = np.flatnonzero(~hidden)
    truth = kernels.latent_projection(dag.adjacency(), hidden)[np.ix_(seen, seen)]
    truth = np.ascontiguousarray(truth)
    marks = np.where(truth != 0, np.int8(CIRCLE), np.int8(0))
    none = np.zeros(0, dtype=np.int64)
    kernels.orient(marks, np.zeros((0, 0), dtype=np.int64), none, none, truth, True)
    return PAG(marks)
