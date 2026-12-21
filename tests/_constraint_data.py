"""Data for the constraint-based tests, drawn the same way by the tests and the fixture recorder.

The comparison with causal-learn runs on these problems: each bundled network's
sample (discrete tests), and data simulated on its graph (Fisher's z).
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from causalbase.graph import DAG

if TYPE_CHECKING:
    from causalbase.datasets import NetworkBundle


def linear_gaussian(dag: DAG, n_rows: int, seed: int) -> np.ndarray:
    """A linear Gaussian model on `dag`, weights uniform in +-[0.5, 1.5], unit noise."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_rows, dag.num_nodes))
    for v in dag.topological_order():
        x[:, v] = rng.normal(size=n_rows)
        for p in sorted(dag.parents(v)):
            x[:, v] += rng.uniform(0.5, 1.5) * rng.choice([-1.0, 1.0]) * x[:, p]
    return x


def nonstationary(
    dag: DAG, n_rows: int, seed: int, n_domains: int = 3, share: float = 0.3
) -> tuple[np.ndarray, np.ndarray]:
    """`linear_gaussian`, with the noise mean of about `share` of the variables changing by domain.

    Returns the data and the domain of each row, in blocks of equal size.
    """
    rng = np.random.default_rng(seed)
    c = np.repeat(np.arange(n_domains), n_rows // n_domains)
    n = len(c)
    changing = rng.random(dag.num_nodes) < share
    x = np.zeros((n, dag.num_nodes))
    for v in dag.topological_order():
        x[:, v] = rng.normal(size=n)
        if changing[v]:
            x[:, v] += rng.normal(0.0, 1.5, size=n_domains)[c] + 0.8 * c
        for p in sorted(dag.parents(v)):
            x[:, v] += rng.uniform(0.5, 1.5) * rng.choice([-1.0, 1.0]) * x[:, p]
    return x, c


NETWORKS = ("cancer", "asia", "child", "insurance", "alarm")


def cases() -> list[dict]:
    """Every problem of the comparison, without its data: see :func:`problem`."""
    out: list[dict] = []
    for net in NETWORKS:
        for test in ("chisq", "gsq"):
            for alpha in (0.05, 0.01):
                out.append({"method": "pc", "net": net, "test": test, "alpha": alpha})
        for seed in (0, 1):
            for alpha in (0.05, 0.01):
                out.append(
                    {"method": "pc", "net": net, "test": "fisherz", "alpha": alpha, "seed": seed}
                )
            out.append(
                {"method": "cdnod", "net": net, "test": "fisherz", "alpha": 0.05, "seed": seed}
            )
        for test in ("chisq", "gsq"):
            out.append({"method": "cdnod", "net": net, "test": test, "alpha": 0.05})
    return out


@cache
def _bundle(net: str) -> NetworkBundle:
    from causalbase.datasets import load_network

    return load_network(net)


def problem(case: dict) -> np.ndarray:
    """The data of `case`; for CD-NOD with the context as the last column."""
    bundle = _bundle(case["net"])
    if case["test"] != "fisherz":
        codes = np.asarray(bundle.data.values, dtype=np.int64)
        if case["method"] == "pc":
            return codes
        # The two halves of the sample as two domains.
        c = (np.arange(len(codes)) >= len(codes) // 2).astype(np.int64)
        return np.column_stack([codes, c])
    if case["method"] == "pc":
        return linear_gaussian(bundle.truth, 2000, case["seed"])
    x, c = nonstationary(bundle.truth, 3000, case["seed"])
    return np.column_stack([x, c.astype(float)])
