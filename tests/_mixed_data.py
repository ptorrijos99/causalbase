"""Data with amounts and categories, drawn the same way by every test of mixed data."""

from __future__ import annotations

import numpy as np

from causalbase.data import MixedDataset
from causalbase.graph import DAG


def mixed_network(n_rows: int, seed: int) -> tuple[MixedDataset, DAG]:
    """``a -> x -> b <- c`` and ``x -> z``, with `a`, `b` and `c` categorical and `x`, `z` amounts.

    `z` falls and then rises with `x`, but not evenly, or it would seem
    independent of `b`.
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(3, size=n_rows)
    x = np.array([-1.0, 1.0, 0.0])[a] + rng.normal(size=n_rows)
    c = rng.integers(2, size=n_rows)
    # The effects of x and c on the probability of b add up, as the model takes them to.
    b = (rng.random(n_rows) < 0.1 + 0.5 / (1 + np.exp(-2 * x)) + 0.3 * c).astype(int)
    z = (x + 1) ** 2 / 2 + rng.normal(size=n_rows)
    data = MixedDataset(
        np.column_stack([a, x, b, c, z]),
        ["a", "x", "b", "c", "z"],
        [("p", "q", "r"), None, ("no", "yes"), ("no", "yes"), None],
    )
    return data, DAG.from_edges(5, [(0, 1), (1, 2), (3, 2), (1, 4)])


def random_mixed(p: int, n_rows: int, seed: int) -> MixedDataset:
    """Random dependent columns, about half of them cut into two to four levels."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_rows, p))
    categories: list[tuple[str, ...] | None] = []
    for v in range(p):
        weights = rng.uniform(0.4, 1.0, size=v) * (rng.random(v) < 0.5)
        x[:, v] = x[:, :v] @ weights + rng.normal(size=n_rows)
        if rng.random() < 0.5:
            k = int(rng.integers(2, 5))
            x[:, v] = np.searchsorted(np.quantile(x[:, v], np.arange(1, k) / k), x[:, v])
            categories.append(tuple("abcd"[:k]))
        else:
            categories.append(None)
    return MixedDataset(x, [f"x{i}" for i in range(p)], categories)
