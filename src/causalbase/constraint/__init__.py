"""Constraint-based causal discovery: conditional independence tests, PC, FCI and CD-NOD.

The searches remove the edge between two variables that a conditional
independence test finds independent given some set of others, then orient
what the independences imply. Every search takes a :class:`CITest`, which
fixes the variables, as the score-based searches take a score:

- :class:`FisherZ`, the partial correlation of continuous data;
  :class:`ChiSquare` and :class:`GSquare` for discrete data; :class:`MixedTest` for data
  with both; and :class:`DSeparation`, the oracle of a known DAG.
- :func:`pc`, the PC algorithm in its order-independent form (PC-stable), and
  :class:`PC`, its estimator.
- :func:`fci` and :class:`FCI`: the FCI algorithm (Spirtes et al., 1995), which
  allows for variables that are not in the data.
- :func:`cdnod` and :class:`CDNOD`: CD-NOD (Huang et al., 2020), PC over the
  variables and a context variable for data whose causal mechanisms change
  between domains, sites or over time.
"""

from __future__ import annotations

from causalbase.constraint.citest import (
    CI_TESTS,
    ChiSquare,
    CITest,
    CITestResult,
    DSeparation,
    FisherZ,
    GSquare,
    MixedTest,
    TestName,
    make_ci_test,
)
from causalbase.constraint.estimator import CDNOD, FCI, PC
from causalbase.constraint.fci import FCIResult, fci
from causalbase.constraint.pc import CDNODResult, PCResult, cdnod, pc

__all__ = [
    "CDNOD",
    "CI_TESTS",
    "FCI",
    "PC",
    "CDNODResult",
    "CITest",
    "CITestResult",
    "ChiSquare",
    "DSeparation",
    "FCIResult",
    "FisherZ",
    "GSquare",
    "MixedTest",
    "PCResult",
    "TestName",
    "cdnod",
    "fci",
    "make_ci_test",
    "pc",
]
