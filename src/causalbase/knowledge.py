"""Background knowledge: what is known of the graph before seeing the data."""

from __future__ import annotations

import heapq
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.graph._kernels import consistent_extension
from causalbase.graph.cpdag import apply_meek_rules, dag_to_cpdag
from causalbase.graph.dag import DAG
from causalbase.graph.pdag import PDAG

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["Knowledge"]

Variable = int | str
"""A variable, by name or by column index."""

PairLike = Collection[Variable]
"""Two variables. The order matters in an arc, from the cause to the effect."""

GroupLike = Variable | Collection[Variable]
"""Some variables, or a single one."""

MAY, MUST, BEFORE = 1, 2, 4
"""The bits of :attr:`Constraints.codes`."""


def _variable(value: object) -> Variable:
    if isinstance(value, str):
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    raise ValueError(f"{value!r} is neither a variable name nor an index")


def _pairs(name: str, pairs: Iterable[PairLike]) -> list[tuple[Variable, Variable]]:
    if isinstance(pairs, str):
        raise ValueError(f"{name} must be a sequence of pairs, got {pairs!r}")
    out = []
    for pair in pairs:
        ends = () if isinstance(pair, (str, Integral)) else tuple(_variable(end) for end in pair)
        if len(ends) != 2 or ends[0] == ends[1]:
            raise ValueError(f"{pair!r} is not a pair of two distinct variables")
        out.append((ends[0], ends[1]))
    return out


def _group(group: GroupLike) -> frozenset[Variable]:
    if isinstance(group, (str, int, Integral)):
        return frozenset((_variable(group),))
    return frozenset(_variable(v) for v in group)


@dataclass(frozen=True, repr=False)
class Knowledge:
    """What is known of the graph before seeing the data.

    Every estimator takes one as `knowledge`, and learns a graph that agrees with
    it. Variables go by name, or by column index.

    Parameters
    ----------
    required, forbidden : iterable of pairs
        Pairs of variables that are adjacent, or that are not, whatever the
        direction of the edge.
    required_arcs, forbidden_arcs : iterable of pairs
        Arcs ``(cause, effect)`` that are in the graph, or that are not. A
        forbidden arc leaves room for the opposite one.
    tiers : sequence of groups, or mapping of variable to number
        The variables in the order they happen, a group for each moment: no
        arc goes from a group to an earlier one. A group is a collection of
        variables, or a single one. A mapping gives the moment of each variable
        instead. A variable left out can have arcs with any other.
    roots, leaves : group
        Variables without causes, such as age or a treatment assigned at
        random, and variables without effects.

    Examples
    --------
    >>> import causalbase as cb
    >>> from causalbase.datasets import load_asia
    >>> knowledge = cb.Knowledge(
    ...     tiers=[
    ...         ["asia", "smoke"],
    ...         ["tub", "lung", "bronc", "either"],
    ...         ["xray", "dysp"],
    ...     ],
    ...     required_arcs=[("asia", "tub")],
    ... )
    >>> model = cb.GES(knowledge=knowledge).fit(load_asia().data)
    >>> (
    ...     int(model.adjacency_.loc["asia", "tub"]),
    ...     int(model.adjacency_.loc["tub", "asia"]),
    ... )
    (1, 0)

    Notes
    -----
    Data alone leave some directions open: all the DAGs of a Markov equivalence
    class explain them equally well. Knowledge discards those that contradict
    it, so an estimator's ``cpdag_`` also has the directions that knowledge
    settles, and those that follow from them (Meek, 1995).

    Raises
    ------
    ValueError
        On creation if something is not a pair, or a variable is in two tiers;
        when fitting if a variable is unknown or two pieces contradict each
        other.
    """

    required: Iterable[PairLike] = ()
    forbidden: Iterable[PairLike] = ()
    required_arcs: Iterable[PairLike] = ()
    forbidden_arcs: Iterable[PairLike] = ()
    tiers: Sequence[GroupLike] | Mapping[Any, Any] = ()
    roots: GroupLike = ()
    leaves: GroupLike = ()

    def __post_init__(self) -> None:
        def keep(name: str, value: object) -> None:
            object.__setattr__(self, name, value)

        for name in ("required", "forbidden"):
            keep(name, frozenset(frozenset(p) for p in _pairs(name, getattr(self, name))))
        for name in ("required_arcs", "forbidden_arcs"):
            keep(name, frozenset(_pairs(name, getattr(self, name))))
        tiers = self.tiers
        if isinstance(tiers, str):
            raise ValueError(f"tiers must be a sequence of groups of variables, got {tiers!r}")
        if isinstance(tiers, Mapping):
            moments = sorted(set(tiers.values()))
            tiers = [[v for v, moment in tiers.items() if moment == m] for m in moments]
        groups = tuple(_group(group) for group in tiers)
        if len(frozenset().union(*groups)) < sum(map(len, groups)):
            raise ValueError("a variable is in two tiers")
        keep("tiers", groups)
        keep("roots", _group(self.roots))
        keep("leaves", _group(self.leaves))

    @classmethod
    def from_pairs(
        cls,
        required: Iterable[PairLike] = (),
        forbidden: Iterable[PairLike] = (),
        names: Sequence[str] = (),
    ) -> Knowledge:
        """Build knowledge of adjacencies over the variables `names`, checking it.

        Parameters
        ----------
        required, forbidden : iterable of pairs
            As in the class.
        names : sequence of str
            The variables, in column order.

        Returns
        -------
        Knowledge
            In column indices.

        Raises
        ------
        ValueError
            If a variable is not in `names`, or a pair is both required and
            forbidden.
        """
        knowledge = cls(required, forbidden)
        Constraints(knowledge, len(names), names)
        index = {name: i for i, name in enumerate(names)}

        def by_index(pairs: Iterable[PairLike]) -> list[PairLike]:
            return [[index[v] if isinstance(v, str) else v for v in pair] for pair in pairs]

        return cls(by_index(knowledge.required), by_index(knowledge.forbidden))

    def class_of(self, graph: DAG | PDAG, names: Sequence[str] | None = None) -> PDAG:
        """Return the DAGs equivalent to `graph` that agree with the knowledge, as one graph.

        It is what a search with this knowledge can learn at best when `graph` is
        the true one, and so what to compare its ``cpdag_`` with.

        Parameters
        ----------
        graph : DAG or PDAG
            A DAG, or the CPDAG of a class.
        names : sequence of str, optional
            The variables, in column order, if the knowledge goes by name.

        Returns
        -------
        PDAG
            An edge has a direction when all those DAGs agree on it.

        Raises
        ------
        ValueError
            If none of them agrees with the knowledge.

        Examples
        --------
        >>> import causalbase as cb
        >>> from causalbase.graph import DAG
        >>> chain = DAG.from_edges(3, [(0, 1), (1, 2)])
        >>> cb.Knowledge(roots=0).class_of(chain).directed_edges()
        [(0, 1), (1, 2)]
        """
        cpdag = dag_to_cpdag(graph) if isinstance(graph, DAG) else graph
        return Constraints(self, graph.num_nodes, names).orient(cpdag)

    def impose(self, dag: DAG, names: Sequence[str] | None = None) -> DAG:
        """Return `dag` if it agrees with the knowledge, or else a DAG close to it that does.

        Parameters
        ----------
        dag : DAG
            Any DAG over the variables.
        names : sequence of str, optional
            The variables, in column order, if the knowledge goes by name.

        Returns
        -------
        DAG
            Without the edges forbidden and with those required.
        """
        return Constraints(self, dag.num_nodes, names).impose(dag)

    def __bool__(self) -> bool:
        return any(getattr(self, field.name) for field in fields(self))

    def __repr__(self) -> str:
        def plain(value: Any) -> Any:
            if isinstance(value, frozenset):
                return sorted(map(plain, value), key=repr)
            if isinstance(value, tuple) and any(isinstance(v, frozenset) for v in value):
                return [plain(v) for v in value]
            return value

        given = ((field.name, getattr(self, field.name)) for field in fields(self))
        return f"Knowledge({', '.join(f'{k}={plain(v)!r}' for k, v in given if v)})"

    def _with(self, required: Iterable[PairLike], forbidden: Iterable[PairLike]) -> Knowledge:
        """Return this knowledge with more required and forbidden pairs."""
        values = {field.name: getattr(self, field.name) for field in fields(self)}
        values["required"] = [*values["required"], *required]
        values["forbidden"] = [*values["forbidden"], *forbidden]
        return Knowledge(**values)


class Constraints:
    """A :class:`Knowledge` over the columns of a data set, checked and closed.

    Raises ValueError if it names an unknown variable, or no DAG agrees with it.

    Parameters
    ----------
    knowledge : Knowledge
        What is known.
    n : int
        Number of variables.
    names : sequence of str, optional
        Their names. Without them, `knowledge` can only use indices.

    Attributes
    ----------
    may : ndarray of bool, (n, n)
        At ``[u, v]``, whether the arc ``u -> v`` can be in the graph.
    must : ndarray of bool, (n, n)
        Whether `u` is a parent of `v` in any graph where `u` comes before `v`:
        both ways for a pair that may be joined either way, one for an arc.
    before : ndarray of bool, (n, n)
        Pairs of an order of the variables that every graph that agrees with the
        knowledge has a topological order for.
    codes : ndarray of uint8, (n, n)
        The three as bits, for the kernels.
    directed : bool
        Whether some pair can only be joined one way.
    """

    def __init__(self, knowledge: Knowledge, n: int, names: Sequence[str] | None = None) -> None:
        self.n = n
        self.names = tuple(names) if names is not None else tuple(f"x{i}" for i in range(n))
        index = {} if names is None else {name: i for i, name in enumerate(names)}

        def find(v: Variable) -> int:
            if isinstance(v, str):
                if v not in index:
                    raise ValueError(f"unknown variable {v!r}")
                return index[v]
            if not 0 <= v < n:
                raise ValueError(f"no variable at index {v!r}")
            return v

        def ends(pair: Iterable[Variable]) -> tuple[int, int]:
            u, v = (find(end) for end in pair)
            if u == v:
                raise ValueError(f"{tuple(pair)!r} is not a pair of two distinct variables")
            return u, v

        may = ~np.eye(n, dtype=np.bool_)
        for u, v in map(ends, knowledge.forbidden):
            may[u, v] = may[v, u] = False
        for u, v in map(ends, knowledge.forbidden_arcs):
            may[u, v] = False
        earlier: list[int] = []
        for tier in knowledge.tiers:
            now = [find(v) for v in tier]  # type: ignore[union-attr]
            may[np.ix_(now, earlier)] = False
            earlier += now
        if len(set(earlier)) < len(earlier):
            raise ValueError("a variable is in two tiers")
        may[:, [find(v) for v in knowledge.roots]] = False  # type: ignore[union-attr]
        may[[find(v) for v in knowledge.leaves]] = False  # type: ignore[union-attr]
        arcs = np.zeros((n, n), dtype=np.bool_)
        for u, v in map(ends, knowledge.required_arcs):
            if not may[u, v]:
                raise ValueError(
                    f"the arc {self.names[u]} -> {self.names[v]} is both required and forbidden"
                )
            arcs[u, v] = True
        either = [ends(pair) for pair in knowledge.required]
        # No arc closes a cycle with the required ones, which can leave a required pair
        # with one direction, and that is one more required arc.
        while True:
            ahead = _closed(arcs)
            if ahead.diagonal().any():
                around = [self.names[v] for v in np.flatnonzero(ahead.diagonal())]
                raise ValueError(f"the required arcs make a cycle through {around}")
            may &= ~ahead.T
            impossible = [(u, v) for u, v in either if not may[u, v] and not may[v, u]]
            if impossible:
                named = sorted(tuple(sorted((self.names[u], self.names[v]))) for u, v in impossible)
                raise ValueError(f"pairs both required and forbidden: {named}")
            settled = [(u, v) if may[u, v] else (v, u) for u, v in either if may[u, v] != may[v, u]]
            if all(arcs[arc] for arc in settled):
                break
            for arc in settled:
                arcs[arc] = True
        self.may = may
        self.must = arcs.copy()
        for u, v in either:
            self.must[u, v], self.must[v, u] = may[u, v], may[v, u]
        # If the arcs that may be lead from u to v and not back, u can always go first.
        ahead = _closed(may)
        self.before = _closed(arcs | (ahead & ~ahead.T))
        self.codes = (self.may * MAY + self.must * MUST + self.before * BEFORE).astype(np.uint8)
        self.directed = bool((may != may.T).any())

    def order(self, order: Iterable[int]) -> list[int]:
        """Return the order closest to `order` that respects ``before``.

        Each position goes to the first variable of `order` left whose
        predecessors are all placed, so an order that already agrees stays.
        """
        position = {int(v): i for i, v in enumerate(order)}
        waiting = self.before.sum(axis=0)
        ready = [(i, v) for v, i in position.items() if waiting[v] == 0]
        heapq.heapify(ready)
        out: list[int] = []
        while ready:
            _, u = heapq.heappop(ready)
            out.append(u)
            for v in np.flatnonzero(self.before[u]).tolist():
                waiting[v] -= 1
                if waiting[v] == 0:
                    heapq.heappush(ready, (position[v], v))
        return out

    def satisfied_by(self, dag: DAG) -> bool:
        """Return whether `dag` agrees with the knowledge."""
        arcs = dag.adjacency()
        return not (arcs & ~self.may).any() and not (self.must & ~(arcs | arcs.T)).any()

    def _marks(self, cpdag: PDAG) -> npt.NDArray[np.bool_] | None:
        """Return the matrix of `cpdag` with the directions known, None if one contradicts it."""
        marks = np.asarray(cpdag.adjacency(), dtype=np.bool_)
        joined = marks | marks.T
        kept = marks & self.may
        if (joined & ~(kept | kept.T)).any() or (self.must & ~joined).any():
            return None
        known = kept & ~kept.T
        for u, v in np.argwhere(known & marks.T).tolist():
            # Another arc into `v` must not make a collider that the class lacks.
            if (known[:, v] & ~joined[:, u] & (np.arange(self.n) != u)).any():
                return None
        return kept

    def member(self, cpdag: PDAG) -> DAG | None:
        """Return a DAG of the class of `cpdag` that agrees with the knowledge, if any does."""
        kept = self._marks(cpdag)
        if kept is None:
            return None
        dag, extends = consistent_extension(kept.astype(np.uint8))
        return DAG.from_amat(dag) if extends else None

    def orient(self, cpdag: PDAG) -> PDAG:
        """Return the DAGs of the class of `cpdag` that agree with the knowledge, as one graph.

        An edge is directed when all of them agree on its direction (Meek,
        1995). There must be one.
        """
        kept = self._marks(cpdag)
        if kept is None:
            raise ValueError("no DAG of the class agrees with the knowledge")
        graph = PDAG.from_adjacency(kept)
        apply_meek_rules(graph)
        return graph

    def impose(self, dag: DAG) -> DAG:
        """Return `dag` if it agrees, or else a DAG that does and is close to it.

        Preferably another DAG of its class. Otherwise its edges follow an order
        that respects the knowledge, without those forbidden and with those
        required.
        """
        if self.satisfied_by(dag):
            return dag
        same = self.member(dag_to_cpdag(dag))
        if same is not None:
            return same
        position = {v: i for i, v in enumerate(self.order(dag.topological_order()))}
        edges = [sorted(edge, key=position.__getitem__) for edge in dag.edges()]
        kept = {(u, v) for u, v in edges if self.may[u, v]}
        kept |= {(u, v) for u, v in np.argwhere(self.must).tolist() if position[u] < position[v]}
        return DAG.from_edges(self.n, sorted(kept))


def _closed(before: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Return the transitive closure of `before`."""
    out = before.copy()
    for v in np.flatnonzero(out.any(axis=0) & out.any(axis=1)):
        out[out[:, v]] |= out[v]
    return out


def check_knowledge(knowledge: object) -> None:
    """Raise ValueError if `knowledge` is neither None nor a Knowledge."""
    if knowledge is not None and not isinstance(knowledge, Knowledge):
        raise ValueError(f"knowledge must be a Knowledge, got {knowledge!r}")


def constraints_of(
    knowledge: Knowledge | Constraints | None, n: int, names: Sequence[str] | None
) -> Constraints | None:
    """Return `knowledge` over `n` variables, None if there is none to respect."""
    if knowledge is None or isinstance(knowledge, Constraints):
        return knowledge
    check_knowledge(knowledge)
    return Constraints(knowledge, n, names) if knowledge else None


def constraints_on(knowledge: Knowledge | Constraints | None, score: Any) -> Constraints | None:
    """Return `knowledge` over the variables of a score or a test, by name if it knows them."""
    names = getattr(score, "names", None) or getattr(getattr(score, "data", None), "names", None)
    return constraints_of(knowledge, int(score.n_vars), names)
