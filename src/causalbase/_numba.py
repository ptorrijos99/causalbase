"""How the kernels are compiled."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from numba import njit
from numba.core import event

__all__ = ["copy_to", "equal", "helper", "notice", "scan"]


class _Notice(event.Listener):
    """Say once why a call takes long, when kernels have been compiling for a while."""

    after = 2.0
    """Seconds of compilation before saying it."""

    def __init__(self) -> None:
        self.enabled = True
        self._depth, self._since, self._spent = 0, 0.0, 0.0

    def on_start(self, event: Any) -> None:
        """Start the clock, or see how long it has been running."""
        if self._depth == 0:
            self._since = time.perf_counter()
        self._depth += 1
        self._look()

    def on_end(self, event: Any) -> None:
        """See how long the clock has been running, and stop it after the outermost."""
        self._look()
        self._depth -= 1
        if self._depth == 0:
            self._spent += time.perf_counter() - self._since

    def _look(self) -> None:
        if self.enabled and self._spent + time.perf_counter() - self._since > self.after:
            self.enabled = False
            logging.getLogger("causalbase").warning(
                "causalbase is compiling its kernels, which happens the first time each is used "
                "in an environment and can take a minute. To do it all at once, run: "
                "python -m causalbase compile"
            )


notice = _Notice()
event.register("numba:compile", notice)

helper = njit(  # type: ignore[call-overload]
    cache=True, nogil=True, no_cpython_wrapper=True, no_cfunc_wrapper=True
)
"""Compile a function that only other kernels call: Python cannot, which spares its wrappers.

Numba compiles a function once per set of argument types, and optimises it again in
every function that calls it. So a kernel should call its helpers with one integer type
(a variable that starts at ``-1`` needs ``np.int64(-1)``, and what is read from an
``int32`` array a cast), and chains of calls should be short. A loop compiles much faster
than the array operation it spells out: ``a[:] = b`` alone, or one ``np.argsort``, takes
as long as a kernel. Hence :func:`copy_to` and :func:`equal`.
"""


scan = njit(  # type: ignore[call-overload]
    cache=True,
    nogil=True,
    no_cpython_wrapper=True,
    no_cfunc_wrapper=True,
    error_model="numpy",
    fastmath={"nnan", "nsz"},
)
"""Compile a helper that LLVM should vectorise: no NaN matters, nor a division by zero."""


@helper
def copy_to(target: np.ndarray, source: np.ndarray) -> None:
    """Do ``target[:] = source`` for vectors of one length."""
    for i in range(target.shape[0]):
        target[i] = source[i]


@helper
def equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Return whether two vectors of one length are equal."""
    for i in range(a.shape[0]):  # noqa: SIM110 (a generator would not compile)
        if a[i] != b[i]:
            return False
    return True
