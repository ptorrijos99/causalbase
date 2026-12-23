"""Bayesian network structure learning and causal discovery.

Ten estimators cover the common cases:

* :class:`GES` learns a causal structure, and :class:`XGES` does so with a
  search that removes edges as it goes.
* :class:`OrderSearch` learns a Bayesian network by iterated local search
  over variable orders, polished by GES or XGES, and :class:`FLOP` with
  FLOP's search over orders.
* :class:`HillClimbing` climbs over DAGs, optionally as a tabu search with
  restarts, and :class:`ExactSearch` finds the network of highest score.
* :class:`RCD` learns a linear non-Gaussian model from continuous data through
  its higher-order cumulants, with HC-LiNGAM and HC among its settings.
* :class:`PC` learns a causal structure from conditional independence
  tests, :class:`FCI` does so when some variables may not be in the data, and
  :class:`CDNOD` when causal mechanisms change between domains, sites or over
  time.

All of them take what is known beforehand (arcs, forbidden arcs, an order in
time) as a :class:`Knowledge`. :class:`Bootstrap` learns with any of them from
many resamples of the data and counts how often each edge comes back, and
:mod:`causalbase.effects` estimates how much one variable changes another in a
known or learned graph.

Each score-based estimator takes any of the five scores by name
(``criterion``): BDeu, BDs or BIC on discrete data, the Gaussian BIC or BGe on
continuous data. All of them follow scikit-learn's conventions:
hyperparameters go to the constructor, ``fit`` learns, and results end in an
underscore. The function behind each score-based estimator, which takes a
score object and returns a :class:`~causalbase.search.SearchResult`, is in its
subpackage; PC and CD-NOD take a conditional independence test instead, from
:mod:`causalbase.constraint`, and :mod:`causalbase.plot` draws what they learn. Federated
learning over data held by several sites lives in the ``fedcausal`` package,
which builds on this one.

The kernels are compiled the first time each is used, which :func:`compile_kernels`
(or ``python -m causalbase compile``) does for all at once.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from causalbase._compile import compile_kernels
    from causalbase.constraint import CDNOD, FCI, PC
    from causalbase.exact import ExactSearch
    from causalbase.graph import DAG, PAG, PDAG
    from causalbase.knowledge import Knowledge
    from causalbase.lingam import RCD
    from causalbase.order import FLOP, OrderSearch
    from causalbase.resampling import Bootstrap
    from causalbase.search import GES, GIES, XGES, HillClimbing

__version__ = "0.4.0"

__all__ = [
    "CDNOD",
    "DAG",
    "FCI",
    "FLOP",
    "GES",
    "GIES",
    "PAG",
    "PC",
    "PDAG",
    "RCD",
    "XGES",
    "Bootstrap",
    "ExactSearch",
    "HillClimbing",
    "Knowledge",
    "OrderSearch",
    "__version__",
    "compile_kernels",
]

# Imported on first use, so that a subpackage (causalbase.graph, say) loads
# without the others.
_HOMES = {
    "DAG": "causalbase.graph",
    "PAG": "causalbase.graph",
    "PDAG": "causalbase.graph",
    "Knowledge": "causalbase.knowledge",
    "GES": "causalbase.search",
    "GIES": "causalbase.search",
    "XGES": "causalbase.search",
    "HillClimbing": "causalbase.search",
    "OrderSearch": "causalbase.order",
    "FLOP": "causalbase.order",
    "ExactSearch": "causalbase.exact",
    "RCD": "causalbase.lingam",
    "Bootstrap": "causalbase.resampling",
    "PC": "causalbase.constraint",
    "CDNOD": "causalbase.constraint",
    "FCI": "causalbase.constraint",
    "compile_kernels": "causalbase._compile",
}


def __getattr__(name: str) -> Any:
    if name in _HOMES:
        value = getattr(importlib.import_module(_HOMES[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'causalbase' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
