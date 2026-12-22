"""Compiled kernels behind the score of mixed data.

Every variable is a block of columns of one Gaussian with covariance matrix
``M`` (see :mod:`causalbase.data._blocks`). The family of a node with columns
``Y`` and parents with columns ``P`` is scored from the determinant of
``M_YY - M_YP M_PP^-1 M_PY``, whose logarithm these functions return. As in
:mod:`causalbase.scores._gaussian_kernels`, a column of the parents that the
others determine is dropped, and what is left of a column of the node is at
least ``PIVOT`` times its variance.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from causalbase.scores._gaussian_kernels import PIVOT, _factor, _whiten

__all__ = ["block_extensions", "block_family", "columns_of"]


@njit(cache=True, nogil=True)
def columns_of(start: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Return the columns of the blocks of `nodes`, one block after another."""
    size = 0
    for v in nodes:
        size += start[v + 1] - start[v]
    out = np.empty(size, np.int64)
    k = 0
    for v in nodes:
        for c in range(start[v], start[v + 1]):
            out[k] = c
            k += 1
    return out


@njit(cache=True, nogil=True)
def _floored_log_det(S: np.ndarray, M: np.ndarray, first: int) -> float:
    """Return ``log |S|``, overwriting `S`, which is what is left of the columns from `first`."""
    total = 0.0
    k = S.shape[0]
    for i in range(k):
        floor = PIVOT * M[first + i, first + i]
        for t in range(i):
            S[i, i] -= S[i, t] * S[i, t]
        pivot = S[i, i]
        total += math.log(max(pivot, floor))
        root = math.sqrt(pivot) if pivot > floor else 0.0
        for j in range(i + 1, k):
            s = S[j, i]
            for t in range(i):
                s -= S[j, t] * S[i, t]
            S[j, i] = s / root if root > 0.0 else 0.0
    return total


@njit(cache=True, nogil=True)
def _residual(M: np.ndarray, first: int, size: int, W: np.ndarray) -> np.ndarray:
    """Return ``M_YY - W W'`` for the `size` columns from `first`, whitened as the rows of `W`."""
    S = np.empty((size, size))
    for i in range(size):
        for j in range(i + 1):
            s = M[first + i, first + j] - np.dot(W[i], W[j])
            S[i, j] = s
            S[j, i] = s
    return S


@njit(cache=True, nogil=True)
def _whitened(M: np.ndarray, cols: np.ndarray, L: np.ndarray, first: int, size: int) -> np.ndarray:
    W = np.empty((size, cols.shape[0]))
    for i in range(size):
        W[i] = _whiten(M, cols, L, first + i)
    return W


@njit(cache=True, nogil=True)
def block_family(M: np.ndarray, start: np.ndarray, node: int, parents: np.ndarray) -> float:
    """Return the log determinant of what `parents` leave of the columns of `node`."""
    cols = columns_of(start, parents)
    first, size = start[node], start[node + 1] - start[node]
    L, _ = _factor(M, cols)
    return _floored_log_det(_residual(M, first, size, _whitened(M, cols, L, first, size)), M, first)


@njit(cache=True, nogil=True)
def block_extensions(
    M: np.ndarray, start: np.ndarray, node: int, parents: np.ndarray, extra: np.ndarray
) -> np.ndarray:
    """Return :func:`block_family` of `node` given the parents and each `x` in `extra`."""
    cols = columns_of(start, parents)
    first, size = start[node], start[node + 1] - start[node]
    L, _ = _factor(M, cols)
    W = _whitened(M, cols, L, first, size)
    base = _residual(M, first, size, W)
    out = np.empty(extra.shape[0])
    for e in range(extra.shape[0]):
        x, dx = start[extra[e]], start[extra[e] + 1] - start[extra[e]]
        S = base.copy()
        V = _whitened(M, cols, L, x, dx)
        # The factor of what the parents leave of x, a column at a time, and
        # what each column takes away from the node.
        K = np.zeros((dx, dx))
        B = np.zeros((dx, size))
        for i in range(dx):
            for j in range(i + 1):
                s = M[x + i, x + j] - np.dot(V[i], V[j])
                for t in range(j):
                    s -= K[i, t] * K[j, t]
                if i == j:
                    K[i, i] = math.sqrt(s) if s > PIVOT * M[x + i, x + i] else 0.0
                elif K[j, j] > 0.0:
                    K[i, j] = s / K[j, j]
            if K[i, i] == 0.0:
                K[i, :] = 0.0
                continue
            for y in range(size):
                s = M[x + i, first + y] - np.dot(V[i], W[y])
                for t in range(i):
                    s -= K[i, t] * B[t, y]
                B[i, y] = s / K[i, i]
        for a in range(size):
            for b in range(size):
                for t in range(dx):
                    S[a, b] -= B[t, a] * B[t, b]
        out[e] = _floored_log_det(S, M, first)
    return out
