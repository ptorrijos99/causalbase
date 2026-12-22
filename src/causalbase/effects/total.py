"""How much a variable changes when another is set to a value."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.data._incomplete import Incomplete, check_missing, read
from causalbase.data._moments import _em
from causalbase.effects import _paths as paths
from causalbase.effects.adjustment import ask, closed, find, unsettled
from causalbase.exceptions import NotIdentifiedError
from causalbase.graph import DAG, PAG, PDAG
from causalbase.graph.cpdag import apply_meek_rules

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import numpy.typing as npt
    import pandas as pd

    from causalbase.data import ContinuousDataset, DiscreteDataset, MixedDataset
    from causalbase.data._incomplete import Missing

    Floats = npt.NDArray[np.float64]

__all__ = ["Effect", "possible_effects", "total_effect"]

_RESAMPLES = 100
"""Resamples behind the standard error when values are missing."""

_COLLINEAR = 1e-8


@dataclass(frozen=True, repr=False)
class Effect:
    """How much a variable changes when another is set to a value.

    Attributes
    ----------
    value : float
        The estimate.
    standard_error : float
        Its standard error, given the graph: that the graph may be wrong is
        not in it.
    adjustment : tuple of str or None
        The variables adjusted for; None if the effect is zero by the graph,
        since the cause cannot reach the effect.
    graph : DAG, PDAG or PAG
        The graph it holds in.
    """

    value: float
    standard_error: float
    adjustment: tuple[str, ...] | None
    graph: DAG | PDAG | PAG = field(compare=False)

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """Return the confidence interval of a `level`, by the normal approximation."""
        if not 0 < level < 1:
            raise ValueError(f"level must be between 0 and 1, got {level!r}")
        half = NormalDist().inv_cdf((1 + level) / 2) * self.standard_error
        return self.value - half, self.value + half

    def __repr__(self) -> str:
        if self.adjustment is None:
            return "Effect(0, by the graph)"
        given = ", ".join(self.adjustment) or "nothing"
        return f"Effect({self.value:.3g} +- {self.standard_error:.2g}, adjusting for {given})"


class _Contrast:
    """The question put to the data: which variables, and which of their values."""

    def __init__(
        self,
        X: Any,
        x: int | str,
        y: int | str,
        levels: Sequence[Any] | None,
        outcome: str | None,
        exclude: Iterable[int | str],
        missing: Missing,
    ) -> None:
        check_missing(missing)
        data: Any = read(X, "mixed", missing)
        self.gaps: npt.NDArray[np.bool_] | None = None
        if isinstance(data, Incomplete):
            data, self.gaps = data.filled, data.missing
        self.data: MixedDataset = data
        self.x, self.y = self._index(x), self._index(y)
        self.exclude = [self._index(v) for v in exclude]
        self.kinds = data.categories
        #: The change in `x`: from a value to another, or a number of units.
        self.change = self._change(levels)
        self.outcome = self._outcome(outcome)

    def _index(self, variable: int | str) -> int:
        names = self.data.names
        if isinstance(variable, str):
            if variable not in names:
                raise ValueError(f"{variable!r} is not a variable of the data: {list(names)}")
            return names.index(variable)
        if not 0 <= variable < len(names):
            raise ValueError(f"{variable!r} is not one of the {len(names)} variables of the data")
        return int(variable)

    def _code(self, variable: int, level: object) -> int:
        kinds = self.kinds[variable] or ()
        if str(level) not in kinds:
            raise ValueError(
                f"{level!r} is not a level of {self.data.names[variable]!r}: {list(kinds)}"
            )
        return kinds.index(str(level))

    def _change(self, levels: Sequence[Any] | None) -> tuple[float, float]:
        kinds, name = self.kinds[self.x], self.data.names[self.x]
        if levels is not None and (isinstance(levels, str) or len(levels) != 2):
            raise ValueError(f"levels must be two values of {name!r}, before and after")
        if kinds is None:
            low, high = (0.0, 1.0) if levels is None else (float(levels[0]), float(levels[1]))
            return low, high
        if levels is None:
            if len(kinds) != 2:
                raise ValueError(
                    f"{name!r} has {len(kinds)} levels; say which change with "
                    f"levels=(before, after), from {list(kinds)}"
                )
            return 0, 1
        return self._code(self.x, levels[0]), self._code(self.x, levels[1])

    def _outcome(self, outcome: str | None) -> int | None:
        kinds, name = self.kinds[self.y], self.data.names[self.y]
        if kinds is None:
            if outcome is not None:
                raise ValueError(f"outcome is for categories, and {name!r} is an amount")
            return None
        if outcome is not None:
            return self._code(self.y, outcome)
        if len(kinds) != 2:
            raise ValueError(
                f"{name!r} has {len(kinds)} levels; say whose probability with "
                f"outcome, from {list(kinds)}"
            )
        return 1

    def estimate(self, given: list[int]) -> tuple[float, float]:
        """Return the effect and its standard error, adjusting for `given`."""
        used = [self.x, *given, self.y]
        gaps = None if self.gaps is None else self.gaps[:, used]
        if gaps is not None and gaps.any():
            return self._regress(given, gaps)
        if all(self.kinds[v] is not None for v in used):
            return self._standardise(given)
        return self._regress(given, None)

    def _response(self) -> Floats:
        y = self.data.values[:, self.y]
        return y if self.outcome is None else (y == self.outcome).astype(np.float64)

    def lone(self, given: list[int]) -> int:
        """Return how many rows have none alike in `given` with the other level of `x`."""
        used = [self.x, *given, self.y]
        if any(self.kinds[v] is None for v in used):
            return 0
        if self.gaps is not None and self.gaps[:, used].any():
            return 0
        size, count, _ = self._groups(given)
        return int(size[(count == 0).any(axis=0)].sum())

    def _groups(self, given: list[int]) -> tuple[Floats, Floats, Floats]:
        """Count the rows alike in `given`, and those with each level of `x`, with their mean."""
        values, y = self.data.values, self._response()
        _, group = np.unique(values[:, given], axis=0, return_inverse=True)
        group = np.zeros(len(y), dtype=np.int64) if not given else group.reshape(-1)
        size = np.bincount(group).astype(np.float64)
        count, mean = np.empty((2, len(size))), np.empty((2, len(size)))
        for k, level in enumerate(self.change):
            rows = values[:, self.x] == level
            count[k] = np.bincount(group[rows], minlength=len(size))
            total = np.bincount(group[rows], weights=y[rows], minlength=len(size))
            mean[k] = total / np.maximum(count[k], 1)
        return size, count, mean

    def _standardise(self, given: list[int]) -> tuple[float, float]:
        """Compare the levels of `x` among the rows that are alike in `given`."""
        size, count, mean = self._groups(given)
        n_rows = int(size.sum())
        both = (count > 0).all(axis=0)
        name = self.data.names[self.x]
        if not both.any():
            raise ValueError(
                f"no rows that are alike in what is adjusted for have both levels of {name!r}"
            )
        kept = size[both].sum()
        if kept < n_rows:
            warnings.warn(
                f"the effect leaves out {n_rows - int(kept)} of the {n_rows} rows, which have "
                f"none to be compared with: the same values of "
                f"{', '.join(repr(self.data.names[v]) for v in given)} and another of {name!r}",
                UserWarning,
                stacklevel=5,
            )
        weight = size[both] / kept
        difference = mean[1, both] - mean[0, both]
        value = float(weight @ difference)
        # A group with a single row, or with all alike, is not known for certain.
        rate = (mean[:, both] * count[:, both] + 0.5) / (count[:, both] + 1)
        within = (weight**2 * (rate * (1 - rate) / count[:, both]).sum(axis=0)).sum()
        between = weight @ (difference - value) ** 2 / kept
        return value, float(np.sqrt(within + between))

    def _columns(self, variable: int) -> tuple[Floats, Floats | None]:
        """Return the columns of a regressor, and the codes of the levels they are for."""
        values = self.data.values[:, variable]
        if self.kinds[variable] is None:
            return values[:, np.newaxis], None
        seen = values if self.gaps is None else values[~self.gaps[:, variable]]
        levels = np.unique(seen)[1:]
        return (values[:, np.newaxis] == levels).astype(np.float64), levels

    def _regress(self, given: list[int], gaps: npt.NDArray[np.bool_] | None) -> tuple[float, float]:
        """Regress `y` on `x` and `given`, a category being a column for each level but one."""
        name = self.data.names[self.x]
        blocks, owner = [], []
        own: Floats | None = None
        for j, variable in enumerate([self.x, *given]):
            columns, levels = self._columns(variable)
            blocks.append(columns)
            owner += [j] * columns.shape[1]
            if j == 0:
                own = levels
        W, y = np.column_stack(blocks), self._response()
        weights = np.zeros(W.shape[1])
        before, after = self.change
        if self.kinds[self.x] is None:
            weights[0] = after - before
        else:
            seen = self.data.values[:, self.x]
            seen = seen if self.gaps is None else seen[~self.gaps[:, self.x]]
            for level in self.change:
                if not (seen == level).any():
                    raise ValueError(f"no row has the level {self.kinds[self.x][int(level)]!r}")
            assert own is not None
            weights[: len(own)] = (own == after).astype(float) - (own == before)
        if len(y) <= W.shape[1] + 1:
            raise ValueError(
                f"{len(y)} rows are too few to adjust for {len(given)} variables, "
                f"which take {W.shape[1]} columns"
            )
        if gaps is None:
            return _least_squares(W, y, weights, name)
        table = np.column_stack([W, y])
        holes = gaps[:, [*owner, gaps.shape[1] - 1]]
        value = _from_moments(table, holes, weights)
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(_RESAMPLES):
            rows = rng.integers(0, len(y), len(y))
            draws.append(_from_moments(table[rows], holes[rows], weights))
        return value, float(np.std(draws, ddof=1))


def _least_squares(W: Floats, y: Floats, weights: Floats, name: str) -> tuple[float, float]:
    """Return a combination of the slopes, and its error whatever the variance of each row is."""
    centred = W - W.mean(axis=0)
    scale = np.sqrt((centred**2).mean(axis=0))
    scale[scale == 0] = 1.0
    U, s, Vt = np.linalg.svd(centred / scale, full_matrices=False)
    live = s > _COLLINEAR * max(s[0], 1e-300)
    U, s, Vt = U[:, live], s[live], Vt[live]
    wanted = weights / scale
    if np.abs(wanted - Vt.T @ (Vt @ wanted)).max() > 1e-6 * np.abs(wanted).max(initial=1e-300):
        raise ValueError(f"{name!r} does not vary, or follows from what is adjusted for")
    y = y - y.mean()
    # The part of each row in the estimate, then HC3 (MacKinnon and White, 1985).
    part = U @ ((Vt @ wanted) / s)
    residual = y - U @ (U.T @ y)
    leverage = np.minimum((U**2).sum(axis=1) + 1 / len(y), 1 - 1e-10)
    return float(part @ y), float(np.sqrt(((part * residual / (1 - leverage)) ** 2).sum()))


def _from_moments(table: Floats, gaps: npt.NDArray[np.bool_], weights: Floats) -> float:
    """Return a combination of the slopes of the last column, by the EM algorithm."""
    _, cov = _em(table, gaps)
    scale = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    slopes, *_ = np.linalg.lstsq(
        cov[:-1, :-1] / np.outer(scale[:-1], scale[:-1]), cov[:-1, -1] / scale[:-1], rcond=1e-8
    )
    return float(weights @ (slopes / scale[:-1]))


def _check_size(graph: DAG | PDAG | PAG, contrast: _Contrast) -> None:
    if graph.num_nodes != contrast.data.n_vars:
        raise ValueError(
            f"the graph has {graph.num_nodes} nodes and the data {contrast.data.n_vars} variables"
        )


def _effect(graph: DAG | PDAG | PAG, contrast: _Contrast) -> Effect:
    q, names = ask(graph, contrast.x, contrast.y), contrast.data.names
    cause, effect = repr(names[contrast.x]), repr(names[contrast.y])
    if q.unsettled:
        near = ", ".join(repr(names[v]) for v in q.unsettled)
        raise NotIdentifiedError(
            f"whether {cause} causes {effect} by way of {near} depends on a latent variable, "
            "or a direction, that the graph does not settle"
            if isinstance(graph, PAG)
            else f"the effect of {cause} on {effect} depends on directions that the graph does "
            f"not settle, next to {near}; possible_effects gives the value for each"
        )
    if not q.causal.any():
        return Effect(0.0, 0.0, None, graph)
    found = find(q, paths.mask(graph.num_nodes, contrast.exclude))
    if found is None:
        raise NotIdentifiedError(
            f"no adjustment gives the effect of {cause} on {effect}"
            + (
                f" without {', '.join(repr(names[v]) for v in contrast.exclude)}"
                if contrast.exclude
                else ""
            )
        )
    given = np.flatnonzero(found).tolist()
    alone = contrast.lone(given)
    if alone:  # fewer variables may leave fewer rows without another alike
        fewest = find(q, paths.mask(graph.num_nodes, contrast.exclude), precise=False)
        assert fewest is not None
        fewer = np.flatnonzero(fewest).tolist()
        given = fewer if contrast.lone(fewer) < alone else given
    return Effect(*contrast.estimate(given), tuple(names[v] for v in given), graph)


def total_effect(
    graph: DAG | PDAG | PAG,
    X: pd.DataFrame | npt.ArrayLike | DiscreteDataset | ContinuousDataset | MixedDataset,
    x: int | str,
    y: int | str,
    *,
    levels: Sequence[Any] | None = None,
    outcome: str | None = None,
    exclude: Iterable[int | str] = (),
    missing: Missing = "error",
) -> Effect:
    """Estimate how much `y` changes when `x` is set to a value, directly or through others.

    Parameters
    ----------
    graph : DAG, PDAG or PAG
        The causal graph over the variables of `X`, or a class of them such as
        an estimator's ``cpdag_`` or ``pag_``.
    X : pandas.DataFrame, array-like or dataset
        The data. Numbers are amounts and everything else is categories; pass
        codes as :func:`~causalbase.data.as_discrete` does. Leave out the rows
        of experiments that set `y` or a variable between `x` and `y`.
    x, y : int or str
        The cause and the effect, by name or by column.
    levels : pair, optional
        The change in `x`, from the first value to the second. By default, one
        unit of an amount, and from the first level to the second of a category
        that has two; needed for one with more.
    outcome : str, optional
        If `y` is a category, the level whose probability changes; by default,
        the second of two, and needed if it has more.
    exclude : iterable of int or str, default=()
        Variables not to adjust for.
    missing : {"error", "em"}, default="error"
        What to do with missing values: refuse them, or estimate from the
        values that are there, which takes them to be missing at random given
        the cause, the effect and what is adjusted for.

    Returns
    -------
    Effect
        The change in the mean of `y`, or in the probability of `outcome`.

    Raises
    ------
    NotIdentifiedError
        If the graph does not say what the effect is, or no adjustment gives it.
    ValueError
        If something named does not exist, there are too few rows, or `x`
        does not vary once the adjustment is made.

    Warns
    -----
    UserWarning
        If, with categories only, some rows have nothing to be compared with,
        and the effect leaves them out.

    Notes
    -----
    It adjusts for the variables of :func:`adjustment_set`, or for a minimal set
    if with those some rows have nothing to be compared with. If all of the
    variables used are categories, the levels of `x` are compared within each
    combination of the others, which assumes nothing about how they act. With
    amounts it is a linear regression, in which effects add up; its standard
    error (HC3; MacKinnon and White, 1985) does not need the noise to have the
    same variance everywhere. With missing values the regression comes from the
    EM algorithm and the standard error from 100 resamples.

    The error does not include the doubt about the graph, and if the same data
    gave the graph, it is optimistic.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from causalbase.effects import total_effect
    >>> from causalbase.graph import DAG
    >>> rng = np.random.default_rng(0)
    >>> age = rng.normal(size=1000)
    >>> dose = age + rng.normal(size=1000)
    >>> pain = 2 * age - 0.5 * dose + rng.normal(size=1000)
    >>> data = pd.DataFrame({"age": age, "dose": dose, "pain": pain})
    >>> graph = DAG.from_edges(3, [(0, 1), (0, 2), (1, 2)])
    >>> total_effect(graph, data, "dose", "pain")
    Effect(-0.493 +- 0.03, adjusting for age)
    """
    contrast = _Contrast(X, x, y, levels, outcome, exclude, missing)
    _check_size(graph, contrast)
    return _effect(graph, contrast)


def possible_effects(
    graph: DAG | PDAG,
    X: pd.DataFrame | npt.ArrayLike | DiscreteDataset | ContinuousDataset | MixedDataset,
    x: int | str,
    y: int | str,
    *,
    levels: Sequence[Any] | None = None,
    outcome: str | None = None,
    exclude: Iterable[int | str] = (),
    missing: Missing = "error",
) -> list[Effect]:
    """Estimate every effect that `x` may have on `y`, when the graph leaves directions open.

    Data alone often do not settle the direction of some edges, and the effect
    can depend on them. What all the graphs of the class agree on can still say
    much: the smallest effect in absolute value is one that `x` has for sure.

    Parameters
    ----------
    graph : DAG or PDAG
        The class of causal graphs, such as an estimator's ``cpdag_``.
    X, x, y, levels, outcome, exclude, missing
        As in :func:`total_effect`.

    Returns
    -------
    list of Effect
        One for each effect that differs, with the directions it needs in its
        ``graph``. Each DAG of the class is in exactly one of those graphs.

    Raises
    ------
    NotIdentifiedError
        If in some of the graphs no adjustment gives the effect, which only
        happens with `exclude`.
    TypeError
        If `graph` is a PAG.
    ValueError
        As :func:`total_effect`, or if `graph` stands for no DAG.

    Notes
    -----
    The answer is that of IDA (Maathuis, Kalisch and Bühlmann, 2009), found by
    giving directions only to the edges on which the effect depends (Guo and
    Perkovic, 2021), so that no effect comes twice, with a slightly different
    estimate, for two graphs that do not differ in it.

    Examples
    --------
    >>> import numpy as np
    >>> from causalbase.effects import possible_effects
    >>> from causalbase.graph import DAG, dag_to_cpdag
    >>> rng = np.random.default_rng(0)
    >>> a = rng.normal(size=1000)
    >>> b = a + rng.normal(size=1000)
    >>> chain = dag_to_cpdag(DAG.from_edges(2, [(0, 1)]))  # which causes which?
    >>> possible_effects(chain, np.column_stack([a, b]), 0, 1)
    [Effect(1.06 +- 0.033, adjusting for nothing), Effect(0, by the graph)]
    """
    if isinstance(graph, PAG):
        raise TypeError("possible_effects takes a DAG or a PDAG, not a PAG")
    contrast = _Contrast(X, x, y, levels, outcome, exclude, missing)
    _check_size(graph, contrast)
    if isinstance(graph, DAG):
        return [_effect(graph, contrast)]
    out = []
    left = [closed(graph)]
    left[0].to_dag()  # raises if there is none
    while left:
        pdag = left.pop()
        near = unsettled(pdag, contrast.x, contrast.y)
        if not near:
            out.append(_effect(pdag, contrast))
            continue
        for arc in ((near[0], contrast.x), (contrast.x, near[0])):
            settled = pdag.copy()
            settled.orient(*arc)
            apply_meek_rules(settled)
            left.append(settled)
    return out
