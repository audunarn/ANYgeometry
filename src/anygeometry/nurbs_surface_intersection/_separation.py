"""Exact proof that two close NURBS surfaces do not meet, by separating planes.

Axis-aligned boxes of two close, sloping surfaces overlap until the cells are about as small as the gap. A plane
along the surface separates much larger cells. The search for cells and planes runs in float64 and proves nothing.
Every cell pair it proposes is then decided in exact arithmetic on the control points: with positive weights a
cell lies in the convex hull of its projected control points, so a direction in which ALL control points of one
cell are strictly below ALL those of the other proves the cells apart. A tie or any doubt is not a separation.

The only possible answers are "proved apart" and "nothing learned"; the caller then goes on as if this had not run.
The search evaluates at most as many cell pairs as the caller's box limit leaves (and never above ``_MAX_CELLS``),
within its depth limit. An attempt that learns nothing is not charged: it is separate, bounded work of at most that
size, once per query, so that every other result stays the same under the same limit.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ._bernstein import subbox

__all__ = ["prove_separated"]

_MAX_CELLS = 20000
_AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))      # a tuple: the planning capture refuses arrays here


class _Cell:
    """One Bezier cell: its exact knot box, its span indices and an approximate control net."""

    __slots__ = ("box", "indices", "grid", "points", "low", "high", "normal", "sizes")

    def __init__(self, box, indices, grid):
        self.box, self.indices, self.grid = box, indices, grid
        net = grid[..., :3] / grid[..., 3:]
        self.points = net.reshape(-1, 3)
        self.low, self.high = self.points.min(axis=0), self.points.max(axis=0)
        normal = np.cross(net[-1, 0] - net[0, -1], net[-1, -1] - net[0, 0])
        length = np.linalg.norm(normal)
        self.normal = normal / length if length > 0 else None
        self.sizes = (np.ptp(net, axis=0).max(), np.ptp(net, axis=1).max())

    def halves(self):
        axis = 0 if self.sizes[0] >= self.sizes[1] else 1
        grid = np.moveaxis(self.grid, axis, 0)
        left, right = [grid[0]], [grid[-1]]
        while len(grid) > 1:
            grid = (grid[1:] + grid[:-1]) / 2
            left.append(grid[0])
            right.append(grid[-1])
        lo, hi = self.box[axis]
        middle = (lo + hi) / 2
        for ends, part in (((lo, middle), left), ((middle, hi), right[::-1])):
            box = list(self.box)
            box[axis] = ends
            yield _Cell(tuple(box), self.indices, np.moveaxis(np.array(part), 0, axis))


def _selected(surface, axis):
    """Index and exact interval of every knot span inside the selected support."""
    low, high = surface.ranges[axis]
    return [(k, (max(a, low), min(b, high))) for k, (a, b) in enumerate(surface.spans[axis]) if max(a, low) < min(b, high)]


def _cells(surface, spans, tick):
    """The Bezier cells with approximate nets, or ``None`` when float64 has no picture of one of them.

    Dividing by the largest weight keeps the products in float range.
    """
    out = []
    for i, u in spans[0]:
        for j, v in spans[1]:
            tick()
            net = _net(surface, (u, v), (i, j))
            scale = max(point[3] for row in net for point in row)
            try:
                grid = np.array([[[float(x / scale) for x in point] for point in row] for row in net])
            except (OverflowError, ZeroDivisionError):
                return None
            out.append(_Cell((u, v), (i, j), grid))
    return out


def _net(surface, box, indices):
    (u0, u1), (v0, v1) = surface.local(box, indices)
    return subbox(surface.piece(*indices)[0], u0, u1, v0, v1)


def _gap(a, b):
    """Largest approximate gap over the candidate directions, and that direction (from ``a`` towards ``b``)."""
    along, against = b.low - a.high, a.low - b.high
    k, m = int(np.argmax(along)), int(np.argmax(against))
    best = max((float(along[k]), 0, _AXES[k]), (float(against[m]), 1, tuple(-x for x in _AXES[m])), key=lambda x: x[0])
    best = (best[0], best[2])
    if best[0] > 0:
        return best
    for normal in (a.normal, b.normal):
        if normal is not None:
            p, q = a.points @ normal, b.points @ normal
            for gap, direction in ((q.min() - p.max(), normal), (p.min() - q.max(), -normal)):
                if gap > best[0]:
                    best = (float(gap), direction)
    return best


def _propose(first, second, limit, depth_limit, tick):
    """Cell pairs covering the whole product with an apparent separating direction each, or ``None``."""
    a_spans, b_spans = (tuple(_selected(surface, axis) for axis in (0, 1)) for surface in (first, second))
    evaluated = len(a_spans[0]) * len(a_spans[1]) * len(b_spans[0]) * len(b_spans[1])
    if evaluated > limit:
        return None
    a_cells = _cells(first, a_spans, tick)
    b_cells = a_cells and _cells(second, b_spans, tick)
    if not b_cells:
        return None
    scale = max(float(np.abs(c.points).max()) for c in (*a_cells, *b_cells))
    if not np.isfinite(scale):
        return None
    margin = 1e-12 * scale
    stack = []
    for a in a_cells:
        for b in b_cells:
            if len(stack) % 64 == 0:
                tick()
            stack.append((*_gap(a, b), a, b, 0))
    found, seen = [], 0
    while stack:
        gap, direction, a, b, depth = stack.pop()
        seen += 1
        if seen % 64 == 0:
            tick()
        if gap > margin:
            found.append((a, b, direction))
            continue
        evaluated += 2
        if evaluated > limit or depth >= depth_limit:
            return None
        if max(a.sizes) >= max(b.sizes):
            children = [(*_gap(x, b), x, b, depth + 1) for x in a.halves()]
        else:
            children = [(*_gap(a, x), a, x, depth + 1) for x in b.halves()]
        # The closer child is examined first, so a contact ends the search after few cells.
        stack.extend(sorted(children, key=lambda c: -c[0]))
    return found


def prove_separated(first, second, limit, depth_limit, tick):
    """Number of exactly separated cell pairs covering both surfaces, or 0 when nothing is proved."""
    with np.errstate(all="ignore"):
        found = _propose(first, second, min(limit, _MAX_CELLS), depth_limit, tick)
    if not found:
        return 0
    nets = ({}, {})

    def exact(which, surface, cell):
        points = nets[which].get(cell.box)
        if points is None:
            points = []
            for row in _net(surface, cell.box, cell.indices):
                for x, y, z, w in row:
                    if w <= 0:
                        return None
                    points.append((x / w, y / w, z / w))
            nets[which][cell.box] = points
        return points

    for count, (a, b, direction) in enumerate(found):
        if count % 32 == 0:
            tick()
        n = tuple(Fraction(float(x)) for x in direction)              # any exact direction is valid
        p, q = exact(0, first, a), exact(1, second, b)
        if p is None or q is None:
            return 0
        if not (max(n[0]*x + n[1]*y + n[2]*z for x, y, z in p) < min(n[0]*x + n[1]*y + n[2]*z for x, y, z in q)):
            return 0
    return len(found)
