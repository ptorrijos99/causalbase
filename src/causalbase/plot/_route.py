"""The way of every edge between the rows of a layered drawing.

An edge crosses each row on its way through a gap between boxes, chosen by
dynamic programming so that the edge is short and keeps off the others. Its
curve is the cubic spline that bends least among those that stay in the gaps.
The edges of a side of a box leave it side by side, in the order of where they
go. Lengths are in inches at full size, and y grows upwards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline

from causalbase.plot._layout import LAYER_GAP, NODE_HEIGHT

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    Points = npt.NDArray[np.float64]

__all__ = ["bezier", "route", "rows_of"]

_CLEAR = 0.07  # between an edge and the boxes it passes
_APART = 0.12  # between two edges in one gap
_STEP = 0.06  # between the places tried in a row
_REACH = 3.0  # how far from the straight line they go
_PORT_GAP = 0.17
_AIR = 0.03  # between a box and the ends of its edges


def rows_of(y: Points) -> list[list[int]] | None:
    """Return the nodes of each row, from the top, or None if they are not in rows."""
    rows: list[list[int]] = []
    last = np.inf
    for v in np.argsort(-y, kind="stable").tolist():
        if last - y[v] > 1e-6:
            if last - y[v] < 0.6 * LAYER_GAP:
                return None
            rows.append([])
            last = float(y[v])
        rows[-1].append(v)
    return rows


class _Row:
    """The boxes of a row, and where edges have crossed it."""

    def __init__(self, y: float, x: Points, widths: Points) -> None:
        self.y = y
        order = np.argsort(x)
        self.left = (x - widths / 2)[order] - _CLEAR
        self.right = (x + widths / 2)[order] + _CLEAR
        self.used: list[float] = []

    def blocked(self, x: Points) -> npt.NDArray[np.bool_]:
        """Return which places are on a box."""
        i = np.searchsorted(self.left, x, side="right") - 1
        inside: npt.NDArray[np.bool_] = (i >= 0) & (x < self.right[np.maximum(i, 0)])
        return inside

    def room(self, x: float) -> tuple[float, float]:
        """Return how far an edge that crosses at `x` can move, keeping off boxes and edges."""
        used = np.array(self.used)
        low = max(self.right[self.right <= x], default=-np.inf)
        high = min(self.left[self.left > x], default=np.inf)
        low = max([low, *(np.minimum(used[used <= x] + _APART, x))])
        high = min([high, *(np.maximum(used[used > x] - _APART, x))])
        return float(low), float(high)

    def crowded(self, x: Points) -> Points:
        """Return how close to other edges each place is, from 0 to 1."""
        if not self.used:
            return np.zeros(len(x))
        near = np.abs(x[:, None] - np.array(self.used)[None, :]).min(axis=1)
        return np.asarray(np.maximum(0.0, 1.0 - near / _APART))


def _through(rows: list[_Row], a: Points, b: Points) -> list[float]:
    """Return where an edge from `a` down to `b` crosses each of `rows`."""
    tried = np.arange(-_REACH, _REACH + _STEP / 2, _STEP)
    xs = [a[:1]]
    costs = []
    for row in rows:
        x = a[0] + (b[0] - a[0]) * (a[1] - row.y) / (a[1] - b[1]) + tried
        xs.append(x)
        costs.append(100.0 * row.blocked(x) + 0.4 * row.crowded(x))
    xs.append(b[:1])
    ys = [a[1], *(row.y for row in rows), b[1]]
    best = np.zeros(1)
    back = []
    for k in range(1, len(xs)):
        dy = ys[k - 1] - ys[k]
        dx = xs[k][None, :] - xs[k - 1][:, None]
        cost = best[:, None] + dx**2 / dy
        aside = dx / dy * NODE_HEIGHT / 2  # not across a corner of a box, above or below a row
        if k > 1:
            cost = cost + 20.0 * rows[k - 2].blocked(xs[k - 1][:, None] + aside)
        if k <= len(rows):
            cost = cost + 20.0 * rows[k - 1].blocked(xs[k][None, :] - aside) + costs[k - 1]
        back.append(cost.argmin(axis=0))
        best = cost.min(axis=0)
    out = []
    j = 0
    for k in range(len(rows), 0, -1):
        j = int(back[k][j])
        out.append(float(xs[k][j]))
    return out[::-1]


def route(
    xy: Points, widths: Points, rows: list[list[int]], edges: Sequence[tuple[int, int]]
) -> list[Points]:
    """Return the control points of a cubic Bezier curve for each edge ``(u, v)``, from u to v."""
    row_of = {v: k for k, row in enumerate(rows) for v in row}
    grid = [_Row(float(xy[row[0], 1]), xy[row, 0], widths[row]) for row in rows]
    span = [abs(row_of[u] - row_of[v]) for u, v in edges]
    ends = [(u, v) if row_of[u] <= row_of[v] else (v, u) for u, v in edges]
    middle: dict[int, Points] = {}
    room: dict[int, Points] = {}
    for e in sorted(range(len(edges)), key=span.__getitem__):
        up, down = ends[e]
        crossed = grid[row_of[up] + 1 : row_of[down]]
        found = _through(crossed, xy[up], xy[down]) if crossed else []
        free = [(row.y, *row.room(x)) for row, x in zip(crossed, found, strict=True)]
        room[e] = np.array(free).reshape(-1, 3)
        middle[e] = _spline(xy[up], room[e], xy[down])[2:-2:3]
        for row, (x, _) in zip(crossed, middle[e], strict=True):
            row.used.append(float(x))

    # Every edge leaves the bottom of its upper node for the top of the lower one. One
    # within a row goes over it, or under the top row.
    sides: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for e, (up, down) in enumerate(ends):
        over = 1 if row_of[up] else -1
        points = [xy[up], *middle[e], xy[down]]
        sides.setdefault((up, -1 if span[e] else over), []).append((float(points[1][0]), e))
        sides.setdefault((down, 1 if span[e] else over), []).append((float(points[-2][0]), e))
    port: dict[tuple[int, int], Points] = {}
    for (v, side), leaving in sides.items():
        k = len(leaving)
        gap = min(_PORT_GAP, 0.72 * widths[v] / k)
        for i, (_, e) in enumerate(sorted(leaving)):
            shift = [(i - (k - 1) / 2) * gap, side * (NODE_HEIGHT / 2 + _AIR)]
            port[(e, v)] = xy[v] + shift

    curves = []
    for e, (up, down) in enumerate(ends):
        a, b = port[(e, up)], port[(e, down)]
        if span[e]:
            curve = bezier(_spline(a, room[e], b))
        else:
            rise = min(0.52, 0.28 + 0.05 * abs(a[0] - b[0])) * (1 if row_of[up] else -1)
            curve = np.array([a, a + [0, rise], b + [0, rise], b])
        curves.append(curve if (up, down) == tuple(edges[e]) else curve[::-1])
    return curves


def _spline(a: Points, room: Points, b: Points) -> Points:
    """Return points on the least bent curve from `a` down to `b` through `room`.

    `room` has a row ``(y, low, high)`` for each row of boxes crossed, and the
    curve stays between `low` and `high` from the top of the boxes to their bottom.
    """
    if not len(room):
        return np.array([a, b])
    half = NODE_HEIGHT / 2
    y = np.array([a[1], *(row[0] + s for row in room for s in (half, 0.0, -half)), b[1]])
    low = np.array([a[0], *np.repeat(room[:, 1], 3), b[0]])
    high = np.array([a[0], *np.repeat(room[:, 2], 3), b[0]])
    # Bending energy as a quadratic form in the positions, with a little tension.
    h = -np.diff(y)
    m = len(y)
    second = np.asarray(CubicSpline(-y, np.eye(m), bc_type="natural")(-y, 2))
    gram = np.zeros((m, m))
    for i in range(m - 1):
        gram[[i, i + 1], [i, i + 1]] += h[i] / 3
        gram[[i, i + 1], [i + 1, i]] += h[i] / 6
    d = np.diff(np.eye(m), axis=0)
    energy = second.T @ gram @ second + 0.5 * d.T @ (d / h[:, None])
    # The bounds that hold are found by fixing those broken and freeing those that pull away.
    x = np.interp(-y, [-y[0], -y[-1]], [a[0], b[0]])
    side = np.zeros(m)
    side[[0, -1]] = 2  # the ends never move
    for _ in range(4 * m):
        x = np.where(side == 1, high, np.where(side == -1, low, x))
        free, fixed = side == 0, side != 0
        if free.any():
            x[free] = np.linalg.solve(
                energy[np.ix_(free, free)], -energy[np.ix_(free, fixed)] @ x[fixed]
            )
        over = np.maximum(x - high, low - x)
        pull = side * (energy @ x)
        if over.max() > 1e-9:
            worst = int(over.argmax())
            side[worst] = 1 if x[worst] > high[worst] else -1
        elif (np.abs(side) == 1).any() and pull[1:-1].max() > 1e-9:
            side[1 + int(pull[1:-1].argmax())] = 0
        else:
            break
    return np.column_stack([np.clip(x, low, high), y])


def bezier(points: Points) -> Points:
    """Return the Bezier control points of a smooth curve down through `points`.

    Between two points only, it is an S, steeper at the ends than in the middle.
    """
    x, y = points[:, 0], points[:, 1]
    if len(points) == 2:
        slope = np.full(2, 0.45 * (x[1] - x[0]) / (y[1] - y[0]))
    else:
        slope = -np.asarray(CubicSpline(-y, x, bc_type="natural")(-y, 1))
    third = np.diff(y) / 3
    out = [points[0]]
    for i, t in enumerate(third):
        out += [
            points[i] + [slope[i] * t, t],
            points[i + 1] - [slope[i + 1] * t, t],
            points[i + 1],
        ]
    return np.array(out)
