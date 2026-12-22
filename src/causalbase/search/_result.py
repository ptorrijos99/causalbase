"""What every search returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

from causalbase.graph._kernels import NO_CUT
from causalbase.graph.cpdag import class_of

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from causalbase.graph import DAG, PDAG
    from causalbase.knowledge import Constraints

__all__ = ["SearchResult"]


@dataclass
class SearchResult:
    """The network a search found, its score, and what it took to find it.

    Returned by every search: :func:`~causalbase.search.ges`,
    :func:`~causalbase.search.xges`, :func:`~causalbase.search.hill_climbing`,
    :func:`~causalbase.order.order_search`, :func:`~causalbase.order.flop` and
    :func:`~causalbase.exact.exact_search`.

    Attributes
    ----------
    dag : DAG
        The best network found.
    score : float
        Its score, as the search computed it.
    n_iter : int
        Iterations of the search; each function says what one is.
    trace : list of (float, int, float)
        ``(seconds, iteration, best score)`` at the start and each time the best
        score improved.
    info : dict
        What else the search reports, by name; each function lists its keys.
    cpdag : PDAG
        The Markov equivalence class of `dag`, which GES and XGES learn
        directly. If the search was given knowledge, only the DAGs of the class
        that agree with it, so more edges can have a direction; and so do those
        that the interventions in the data settle.
    """

    dag: DAG
    score: float
    n_iter: int
    trace: list[tuple[float, int, float]] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    _constraints: Constraints | None = field(default=None, repr=False, compare=False)
    _cut: npt.NDArray[np.uint8] = field(default_factory=lambda: NO_CUT, repr=False, compare=False)

    @cached_property
    def cpdag(self) -> PDAG:
        """PDAG: The Markov equivalence class of `dag`, as its CPDAG."""
        cpdag = class_of(self.dag, self._cut)
        known = self._constraints
        return known.orient(cpdag) if known is not None and known.directed else cpdag
