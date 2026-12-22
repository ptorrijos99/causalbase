"""How well a structure, with parameters learned from one dataset, explains another."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from causalbase.data import ContinuousDataset, DiscreteDataset, MixedDataset
from causalbase.data._blocks import check_degree
from causalbase.data._incomplete import Incomplete
from causalbase.data._moments import moments
from causalbase.scores._kernels import family_score, make_work

if TYPE_CHECKING:
    from collections.abc import Iterable

    from causalbase.graph import DAG

__all__ = ["likelihood_of", "log_likelihood"]


def log_likelihood(
    dag: DAG,
    train: DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete,
    test: DiscreteDataset | ContinuousDataset | MixedDataset,
    *,
    ess: float = 1.0,
    degree: int = 3,
) -> float:
    """Return the log likelihood of `test`'s rows under `dag`, its parameters learned from `train`.

    Discrete data gets the Bayesian predictive likelihood under a BDeu prior
    of equivalent sample size `ess`: the marginal likelihood of `train` and
    `test` together divided by that of `train`, which is the same for every
    DAG of an equivalence class. Continuous data gets the likelihood of a
    linear Gaussian model fitted to `train` by maximum likelihood. Mixed data
    gets that of the same model, with the indicators of the levels as the
    columns of a category, and the powers of the amounts among the parents (see
    :class:`~causalbase.scores.MixedBICScore`): it compares structures, and its
    value is not the probability of the categories.

    Parameters
    ----------
    dag : DAG
        The structure.
    train, test : DiscreteDataset, ContinuousDataset or MixedDataset
        Over the same variables, of the same kind and with the same levels.
    ess : float, default=1.0
        Equivalent sample size of the BDeu prior, for discrete data.
    degree : int, default=3
        Highest power of the amounts as parents, for mixed data.

    Returns
    -------
    float
        The total over `test`'s rows; divide by ``test.n_rows`` for a mean.

    Raises
    ------
    ValueError
        If the datasets do not share their variables, or their levels.

    Examples
    --------
    >>> from causalbase.graph import DAG
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.io import forward_sample
    >>> from causalbase.scores import log_likelihood
    >>> bundle = load_asia()
    >>> test = forward_sample(bundle.network, n=1000, seed=1)
    >>> round(log_likelihood(bundle.truth, bundle.data, test), 1)
    -2215.2
    >>> round(log_likelihood(DAG(8), bundle.data, test), 1)  # without any arc
    -2960.7
    """
    return likelihood_of(range(dag.num_nodes), dag, train, test, ess=ess, degree=degree)


def likelihood_of(
    nodes: Iterable[int],
    dag: DAG,
    train: DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete,
    test: DiscreteDataset | ContinuousDataset | MixedDataset,
    *,
    ess: float,
    degree: int,
) -> float:
    """Return the part of :func:`log_likelihood` that the families of `nodes` give."""
    if train.names != test.names:
        raise ValueError(f"test has variables {test.names}, expected {train.names}")
    if isinstance(train, DiscreteDataset) and isinstance(test, DiscreteDataset):
        if train.categories != test.categories:
            raise ValueError("train and test must encode every variable with the same levels")
        return _discrete(nodes, dag, train, test, ess)
    kind = train.filled if isinstance(train, Incomplete) else train
    if isinstance(kind, ContinuousDataset) and isinstance(test, ContinuousDataset):
        return _gaussian(nodes, dag, train, test)  # type: ignore[arg-type]
    if isinstance(kind, MixedDataset) and isinstance(test, MixedDataset):
        if kind.categories != test.categories:
            raise ValueError("train and test must encode every variable with the same levels")
        return _mixed(nodes, dag, train, test, degree)  # type: ignore[arg-type]
    raise ValueError("train and test must be of the same kind: discrete, continuous or mixed")


def _discrete(
    nodes: Iterable[int], dag: DAG, train: DiscreteDataset, test: DiscreteDataset, ess: float
) -> float:
    cards = train.cardinalities.astype(np.int64)
    both = np.asfortranarray(np.vstack([train.values, test.values]))
    alone = np.asfortranarray(train.values)
    works = [make_work(len(rows), cards) for rows in (both, alone)]
    none = np.zeros((0, 1), np.uint64), np.zeros(0, np.int64)  # no bitsets: few families
    total = 0.0
    for v in nodes:
        parents = np.array(sorted(dag.parents(v)), dtype=np.int64)
        total += family_score(both, cards, v, parents, ess, *none, works[0])
        total -= family_score(alone, cards, v, parents, ess, *none, works[1])
    return float(total)


def _gaussian(
    nodes: Iterable[int], dag: DAG, train: ContinuousDataset | Incomplete, test: ContinuousDataset
) -> float:
    if train.n_rows == 0:
        raise ValueError("the training data has no rows")
    _, mean, cov, _ = moments(train)
    centred = test.values - mean
    total = 0.0
    for v in nodes:
        parents = np.array(sorted(dag.parents(v)), dtype=np.int64)
        residual = centred[:, v]
        variance = float(cov[v, v])
        if parents.size:
            beta = np.linalg.lstsq(cov[np.ix_(parents, parents)], cov[parents, v], rcond=None)[0]
            residual = residual - centred[:, parents] @ beta
            variance -= float(cov[parents, v] @ beta)
        variance = max(variance, 1e-12 * max(float(cov[v, v]), 1e-12))
        total -= test.n_rows / 2 * math.log(2 * math.pi * variance)
        total -= float(residual @ residual) / (2 * variance)
    return total


def _mixed(
    nodes: Iterable[int],
    dag: DAG,
    train: MixedDataset | Incomplete,
    test: MixedDataset,
    degree: int,
) -> float:
    check_degree(degree)
    if train.n_rows == 0:
        raise ValueError("the training data has no rows")
    _, mean, cov, blocks = moments(train, degree)
    assert blocks is not None
    start = blocks.start
    centred = blocks.columns(test) - mean
    total = 0.0
    for v in nodes:
        # An amount by its first column alone, itself: a likelihood then depends on
        # the degree only through the parents.
        size = int(start[v + 1] - start[v])
        own = np.arange(start[v], start[v] + (size if test.discrete[v] else min(size, 1)))
        if own.size == 0:
            continue
        cols = np.concatenate(
            [
                np.zeros(0, dtype=np.int64),
                *(np.arange(start[u], start[u + 1]) for u in sorted(dag.parents(v))),
            ]
        )
        left = cov[np.ix_(own, own)] + 1e-12 * np.diag(np.diag(cov)[own])
        rest = centred[:, own]
        if cols.size:
            scale = np.sqrt(np.diag(cov)[cols])
            shared = cov[np.ix_(cols, own)] / scale[:, np.newaxis]
            beta = np.linalg.lstsq(
                cov[np.ix_(cols, cols)] / np.outer(scale, scale), shared, rcond=1e-12
            )[0]
            left = left - shared.T @ beta
            rest = rest - (centred[:, cols] / scale) @ beta
        total -= len(rest) / 2 * (own.size * math.log(2 * math.pi) + np.linalg.slogdet(left)[1])
        total -= float(np.sum(rest * np.linalg.solve(left, rest.T).T)) / 2
    return total
