"""What the order searches, hill climbing, FLOP and the exact searches score BDeu with.

:class:`CompiledBDeu` gives the local scores of a :class:`~causalbase.scores.BDeuScore`,
with either of its structure priors, straight from the counting kernels of
:mod:`causalbase.scores._kernels`. It caches nothing: those searches keep the
families they need themselves, and hold far fewer than they score.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from typing import Any

import numpy as np

from causalbase.graph import DAG
from causalbase.scores.bdeu import BDeuScore

__all__ = ["CompiledBDeu", "engine_of"]


class CompiledBDeu:
    """The local scores of a BDeu, uncached: its engine, ``score._engine()``.

    The local score of a family is its BDeu log marginal likelihood plus the
    structure prior of ``k`` parents: ``k * log(p / (1 - p))`` with
    ``p = min(expected_parents / (n_vars - 1), 1/2)`` for ``prior="bernoulli"``
    (exactly as :class:`~causalbase.scores.FamilyScore` computes it), or
    Tetrad 7.6.5's ``k log(p) + (N - 1 - k) log(1 - p)`` with
    ``p = expected_parents / (N - 1)`` and ``N`` rows for ``prior="tetrad"``.

    Parameters
    ----------
    score : BDeuScore
        The score.

    Attributes
    ----------
    n_families : int
        Families scored so far, single or batched: the work of a search,
        separate from the speed of the kernels.
    """

    def __init__(self, score: BDeuScore) -> None:
        self._score = score
        self._threads = score._threads
        self._kess = score._kess
        self.data = score.data
        self.n_vars = score.n_vars
        self.n_families = 0

    def _prior_term(self, num_parents: int) -> float:
        if self._score.prior == "bernoulli":
            return num_parents * self._score._log_odds
        e = self._score.expected_parents
        if not e:
            return 0.0
        vm = self.data.n_rows - 1
        return num_parents * math.log(e / vm) + (vm - num_parents) * math.log(1.0 - (e / vm))

    def score_dag(self, dag: DAG) -> float:
        """Return the score of `dag`: the sum of its families' local scores."""
        return float(sum(self.local_score(v, dag.parents(v)) for v in range(dag.num_nodes)))

    def local_score(self, node: int, parents: Collection[int]) -> float:
        """Return the local score of ``node`` given ``parents``."""
        self.n_families += 1
        family = np.array(sorted(parents), dtype=np.int64)
        s = self._score.compute_family(int(node), family) + self._prior_term(len(family))
        return s if math.isfinite(s) else math.nan

    def local_scores_add(
        self, node: int, parents: Collection[int], cands: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        """Return the local scores of ``node`` given ``parents`` plus each one of ``cands``.

        Equal, bit for bit, to calling :meth:`local_score` once per candidate.
        """
        self.n_families += len(cands)
        family = np.array(sorted(parents), dtype=np.int64)
        extra = np.asarray(cands, dtype=np.int64)
        out = self._score.compute_extensions(int(node), family, extra)
        out += self._prior_term(len(family) + 1)
        out[~np.isfinite(out)] = np.nan
        return out


def engine_of(score: Any) -> Any:
    """Return what the order searches, hill climbing, FLOP and the exact searches score with.

    That is ``score._engine()`` for a :class:`~causalbase.scores.BDeuScore`.
    Any other object with ``local_score(node, parents)`` and
    ``local_scores_add(node, parents, candidates)`` is returned as it is: every
    other :class:`~causalbase.scores.FamilyScore`, an engine, or a score of
    one's own.

    Raises
    ------
    TypeError
        If `score` is neither.
    """
    if isinstance(score, BDeuScore):
        return score._engine()
    if hasattr(score, "local_score") and hasattr(score, "local_scores_add"):
        return score
    raise TypeError(
        "the search takes a score with local_score and local_scores_add, such as a "
        f"FamilyScore, got {type(score).__name__}"
    )
