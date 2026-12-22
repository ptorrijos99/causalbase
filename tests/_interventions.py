"""Random data from interventions on a random network."""

from __future__ import annotations

from typing import Any

import numpy as np

from causalbase.data import as_continuous, as_discrete, as_mixed
from causalbase.graph import DAG


def random_targets(rng: np.random.Generator, p: int, k: int, size: int = 2) -> list[list[int]]:
    """Return `k` experiments on up to `size` variables each, the first of them on none."""
    out: list[list[int]] = [[]]
    for _ in range(k - 1):
        chosen = rng.choice(p, size=int(rng.integers(1, size + 1)), replace=False)
        out.append(sorted(chosen.tolist()))
    return out


def interventional(
    p: int, density: float, targets: list[list[int]], rows: int, seed: int, kind: str = "numbers"
) -> tuple[Any, list[list[int]], DAG]:
    """Return a dataset with `rows` rows per target, the target of each row and the network.

    What an experiment does to a variable is to draw it on its own.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(p).tolist()
    edges = [
        (order[i], order[j]) for i in range(p) for j in range(i + 1, p) if rng.random() < density
    ]
    weight = {e: rng.choice([-1, 1]) * rng.uniform(0.6, 1.2) for e in edges}
    who = [t for t in targets for _ in range(rows)]
    x = np.zeros((len(who), p))
    for v in order:
        x[:, v] = rng.normal(size=len(who))
        for (a, b), w in weight.items():
            if b == v:
                x[:, v] += w * x[:, a]
        setby = np.array([v in t for t in who])
        x[setby, v] = 1.5 + rng.normal(size=int(setby.sum()))
        if kind == "categories" or (kind == "mixed" and v % 2):
            x[:, v] = np.digitize(x[:, v], [-0.5, 0.7])
    if kind == "categories":
        data: Any = as_discrete(x.astype(np.int64))
    elif kind == "mixed":
        import pandas as pd

        frame = pd.DataFrame(x, columns=[f"x{v}" for v in range(p)])
        for v in range(1, p, 2):
            frame[f"x{v}"] = frame[f"x{v}"].astype(int).astype(str)
        data = as_mixed(frame)
    else:
        data = as_continuous(x)
    return data, who, DAG.from_edges(p, edges)
