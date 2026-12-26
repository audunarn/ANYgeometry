"""Area and centroid of a face as it is trimmed (``editing.measure``).

A face is measured by one of two routes, and refused with a
:class:`~anygeometry.errors.GeometryError` when neither applies.

**Trim route.** Green's theorem along the face's own boundary edges, on a
support that every edge is first checked to lie on: a plane (stored, or fitted
to the *whole* boundary of a face with no curved support), a cylinder or cone,
an extruded surface, or a NURBS surface in its own chart. The area is the outer
loop minus the holes; loop directions are not relied on.

**Map route.** A face whose surface *is* its ``(u, v)`` map over the unit square
(a warped four-sided plate, a ruled or Coons surface) is integrated over that
square, after checking that the face's edges are the sides of the square. It
never covers a face with holes.

The values are quadrature refined until two successive estimates agree, not
certified bounds. A face whose boundary crosses itself is invalid topology and
is not detected here.

Every integral is taken in a frame fitted to the face (:func:`_frame`), so that
the tolerances are relative to the face's own length *and width*. A loop must
close again in the coordinates it was integrated in, and a face whose area is
lost in the rounding of its boundary integrals is refused.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import replace

import numpy as np

from ._cross3 import _gauss_legendre
from ._fixed_sums import weighted_columns, weighted_rows
from .errors import GeometryError
from .surfaces import (Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface,
                       _evaluate_surface_many, _surface_derivatives_many)

_EPS = float(np.finfo(float).eps)
# Relative accuracy aimed at, and the worst one still accepted when the work budget ends.
_TARGET, _ACCEPT = 1e-12, 1e-9
_NOISE = 1e-6            # the most rounding of far-off coordinates a result is refined against
_LOST = 1e-2             # rounding of the coordinates above which a face's width is not known
_NOISE_AT_END = 1e-4     # the most accepted of a map's rounding when its work budget ends
_SAMPLES = 33            # boundary points per edge for the on-support checks
_FLOOR = 1e-14           # rounding of a quantity of order one
# A fitted plane: how far off it may be, relative to the face's width (the area error goes as its square).
_FLAT = 1e-5
_FLAT_WITH_MAP = 1e-9    # the same, for a face whose (u, v) map can be integrated instead
_MAP_POINTS = 200_000    # work limit of the map route
_MAP_PIECES = 300_000      # the most pieces a map's sample data may have; more work is allowed for them


class _NoRegion(GeometryError):
    """The face covers no definite region, whichever way it is integrated."""


def face_area_centroid(geometry, face_id: int) -> tuple[float, np.ndarray]:
    """``(area, centroid)`` of the trimmed face, or a :class:`GeometryError`."""

    face = geometry.faces[face_id]
    try:
        area, centroid = _typed(_trim_route, geometry, face_id, face)
    except _NoRegion:
        raise
    except GeometryError as refusal:
        if not _map_route_possible(face):
            raise
        try:
            area, centroid = _typed(_map_route, geometry, face_id, face)
        except GeometryError as second:
            prefix = f"cannot measure face {face_id}: "
            raise GeometryError(
                f"{prefix}{str(refusal).removeprefix(prefix)}; its (u, v) map cannot be used either: "
                f"{str(second).removeprefix(prefix)}"
            ) from refusal
    if not (math.isfinite(area) and area > 0.0 and np.all(np.isfinite(centroid))):
        raise GeometryError(f"cannot measure face {face_id}: it has no area")
    return area, centroid


def _typed(route, geometry, face_id, face):
    """Run a route; a numeric failure is a refusal like any other."""

    try:
        return route(geometry, face_id, face)
    except GeometryError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise GeometryError(f"cannot measure face {face_id}: {error}") from error


# ------------------------------------------------------------------ quadrature


def _integrate(function, breaks=(), *, order: int = 12, budget: int = 256, pieces_without_breaks: int = 4,
               noise: float = 0.0, units=1.0):
    """``int_0^1 function(t) dt`` for a vectorized ``(n,) -> (n, k)`` integrand: ``(value, error, mass)``.

    Each interval's error is the difference between its rule and the rules of
    its two halves; the worst interval is halved until every component's total
    is small against its ``mass`` (``int |f|``). ``units``: the size a
    component has when the face fills its frame, which sets the level below
    which it is rounding; ``noise``: the relative rounding of the evaluations,
    which no refinement removes.
    """

    nodes, weights = _gauss_legendre(order)

    def rule(a, b):
        samples = function(a + (b - a) * 0.5 * (nodes + 1.0))
        half = 0.5 * (b - a)
        return half * weighted_columns(weights, samples), half * weighted_columns(weights, np.abs(samples))

    def interval(a, b, whole):
        middle = 0.5 * (a + b)
        left, left_mass = rule(a, middle)
        right, right_mass = rule(middle, b)
        error = np.abs(left + right - whole)
        return (-float(np.max(error / units)), a, b, middle, left, right, left_mass + right_mass, error)

    pieces = sorted({0.0, 1.0, *(float(t) for t in breaks if 0.0 < t < 1.0)})
    if len(pieces) == 2:
        pieces = [k / pieces_without_breaks for k in range(pieces_without_breaks + 1)]
    heap = [interval(a, b, rule(a, b)[0]) for a, b in zip(pieces, pieces[1:])]
    heapq.heapify(heap)
    for step in range(budget + 1):
        error = sum(item[7] for item in heap)
        mass = sum(item[6] for item in heap)
        if np.all(error <= np.maximum(_TARGET * mass, max(_FLOOR, min(noise, _NOISE)) * units)):
            break
        if step == budget or heap[0][2] - heap[0][1] <= 64.0 * _EPS * heap[0][2]:
            if np.all(error <= np.maximum(_ACCEPT * mass, 1e-11 * units)):
                break
            raise GeometryError("the boundary integral did not settle")
        _, a, b, middle, left, right, _mass, _error = heapq.heappop(heap)
        heapq.heappush(heap, interval(a, middle, left))
        heapq.heappush(heap, interval(middle, b, right))
    return sum(item[4] + item[5] for item in heap), error, mass


def _frame(points):
    """``(centre, axes, scales)``: principal axes of a point cloud and its half widths along them.

    ``axes`` are rows. The last scale is not allowed to fall below the second,
    so that a flat cloud still has coordinates of order one.
    """

    middle = points.mean(axis=0)
    offsets = points - middle
    axes = np.linalg.svd(offsets, full_matrices=False)[2]
    along = offsets @ axes.T
    centre = middle + (0.5 * (along.max(axis=0) + along.min(axis=0))) @ axes
    scales = np.abs((points - centre) @ axes.T).max(axis=0)
    _require_width(scales, points, axes)
    scales[2] = max(scales[2], scales[1])
    return centre, axes, scales


def _rounding(points, direction) -> float:
    """How coarsely the points are rounded along a unit ``direction``: axis-aligned thin faces lose little."""

    return 8.0 * _EPS * float(np.abs(direction) @ np.max(np.abs(points), axis=0))


def _noise(points, axes, scales) -> float:
    """The relative rounding of the points in a face's frame: coarse far from the origin, compared with the face."""

    return max(_rounding(points, axes[k]) / float(scales[k]) for k in (0, 1))


def _require_precision(face_id, noise):
    """For evaluations made in model coordinates: far from the origin a narrow face is lost in their rounding."""

    if noise > _LOST:
        raise GeometryError(f"cannot measure face {face_id}: its width is lost in the rounding of its coordinates")


def _require_width(scales, points, axes):
    """A face narrower than the rounding of its own coordinates has no measurable area."""

    if not scales[1] > max(4.0 * _EPS * float(scales[0]), _rounding(points, axes[1])):
        raise GeometryError("cannot measure a face whose boundary lies on a line")


def _far_from_zero(limits) -> bool:
    low, high = min(limits), max(limits)
    return abs(low) + abs(high) > 16.0 * (high - low)


def _rebased_curve(curve):
    """The same NURBS curve with its knots near zero: far from it, a parameter in [0, 1] is rounded coarsely."""

    from .nurbs import NurbsCurve

    if type(curve) is not NurbsCurve:
        return curve
    limits = curve.domain if curve.domain is not None else (curve.knots[0], curve.knots[-1])
    if not _far_from_zero(limits):
        return curve
    low = min(limits)
    domain = None if curve.domain is None else tuple(value - low for value in curve.domain)
    return replace(curve, knots=tuple(knot - low for knot in curve.knots), domain=domain)


def _local_surface(surface, at):
    """``(surface', base)``: the same surface moved by ``-base``, with its knots near zero.

    The moved surface is evaluated without the rounding of the distance to the
    model's origin, or to the zero of its knots.
    """

    base = np.asarray(surface.evaluate_many(np.asarray(at, dtype=float).reshape(1, 2)), dtype=float)[0]
    changes = {"controls": tuple(tuple(tuple(float(x) for x in np.asarray(point) - base) for point in row)
                                 for row in surface.controls)}
    for knots_name, range_name in (("knots_u", "u_range"), ("knots_v", "v_range")):
        knots, limits = getattr(surface, knots_name), getattr(surface, range_name)
        active = limits if limits is not None else (knots[0], knots[-1])
        if _far_from_zero(active):
            low = min(active)
            changes[knots_name] = tuple(knot - low for knot in knots)
            if limits is not None:
                changes[range_name] = tuple(value - low for value in limits)
    return replace(surface, **changes), base


def _cluster(breaks, curve) -> np.ndarray:
    """Parameters that see every knot span of a curve, and the ends of each span closely.

    A span may be a tiny part of [0, 1], and unequal weights crowd a curve's
    course towards the ends of a span.
    """

    spans = np.asarray(sorted({0.0, 1.0, *(float(b) for b in breaks if 0.0 < b < 1.0)}))
    costly = type(curve).__name__ not in ("NurbsCurve", "CurveOnSurface", "BezierPath", "EllipticArc")
    if costly or len(spans) > 201:
        inside = np.asarray((0.25, 0.5, 0.75))
    else:
        ends = 2.0 ** -np.arange(4.0, 21.0)
        inside = np.concatenate((np.linspace(0.0, 1.0, 9), ends, 1.0 - ends))
    start, width = spans[:-1, None], np.diff(spans)[:, None]
    return np.unique(np.concatenate((spans, np.clip(start + width * inside, 0.0, 1.0).ravel())))


# ------------------------------------------------------------------ trim route


class _Edge:
    """One boundary curve in its own direction, with points to check the support against."""

    def __init__(self, geometry, edge_id):
        from .arrangement_geometry import LinePath, freeze_edge

        edge = geometry.edges[edge_id]
        try:
            curve = freeze_edge(geometry, edge_id)
        except GeometryError:
            curve = edge.curve
        if not (hasattr(curve, "evaluate") and hasattr(curve, "derivative")):
            raise GeometryError(f"edge {edge_id} has a curve that cannot be integrated")
        self.curve = _rebased_curve(curve)
        self.straight = type(self.curve) is LinePath
        breakpoints = getattr(self.curve, "breakpoints", None)
        self.breaks = () if breakpoints is None else tuple(breakpoints())
        # Also along a straight edge: its ends lie on a cylinder while its middle does not.
        self.parameters = np.linspace(0.0, 1.0, _SAMPLES)
        if not self.straight:
            self.parameters = np.union1d(self.parameters, _cluster(self.breaks, self.curve))
        self.points = np.asarray(self.curve.evaluate(self.parameters), dtype=float)
        # A NURBS or Bezier curve lies in a plane exactly when its control points do.
        active = getattr(self.curve, "_active_controls", None)     # a NURBS curve may run on part of its controls
        controls = active() if active is not None else getattr(self.curve, "controls", None)
        self.hull = None if controls is None else np.asarray(controls, dtype=float)

    def offsets(self, t, origin, shift=0.0):
        """``point(t) - origin - shift``.

        A straight edge is interpolated near the face: far from the model's
        origin its own points are rounded coarsely.
        """

        if self.straight:
            start = (self.points[0] - origin) - shift
            return start + np.asarray(t, dtype=float)[:, None] * (self.points[-1] - self.points[0])
        return (np.asarray(self.curve.evaluate(t), dtype=float) - origin) - shift

    def integral(self, integrand, origin, noise, units, shift=0.0):
        """``int integrand(offsets, tangents) dt`` over the curve, as :func:`_integrate` returns it."""

        def function(t):
            return integrand(self.offsets(t, origin, shift), np.asarray(self.curve.derivative(t), dtype=float))

        if self.straight:        # polynomial integrands on planes; smooth otherwise
            nodes, weights = _gauss_legendre(8)
            coarse = 0.5 * weighted_columns(weights, function(0.5 * (nodes + 1.0)))
            fine_nodes, fine_weights = _gauss_legendre(12)
            samples = function(0.5 * (fine_nodes + 1.0))
            fine = 0.5 * weighted_columns(fine_weights, samples)
            if np.all(np.abs(fine - coarse) <= _FLOOR * units):
                return fine, np.abs(fine - coarse), 0.5 * weighted_columns(fine_weights, np.abs(samples))
        return _integrate(function, self.breaks, noise=noise, units=units)


def _loops(geometry, face):
    """``[[(edge, sign), ...], ...]``: the outer loop first; each edge read once."""

    edges: dict[int, _Edge] = {}
    loops = []
    for loop in (face.loop, *face.holes):
        uses = []
        for use in loop:
            if use.edge not in edges:
                edges[use.edge] = _Edge(geometry, use.edge)
            uses.append((edges[use.edge], 1.0 if use.forward else -1.0))
        loops.append(uses)
    points = np.vstack([edge.points for edge in edges.values()])
    return loops, points


def _sum_loops(loops, integrand, origin, noise, units, shift=0.0):
    """Per loop ``(total, uncertainty)``; the uncertainty is that of the area, component 0."""

    values = {}
    totals = []
    for loop in loops:
        total, uncertainty = 0.0, 0.0
        for edge, sign in loop:
            if id(edge) not in values:
                values[id(edge)] = edge.integral(integrand, origin, noise, units, shift)
            value, error, mass = values[id(edge)]
            total = total + sign * value
            uncertainty += float(error[0]) + 4.0 * _EPS * float(mass[0])
        totals.append((total, uncertainty))
    return totals


def _require_closed(face_id, gap, limit):
    """The coordinates' own changes add up to nothing round a loop, unless part of one was missed."""

    if float(np.max(np.abs(gap))) > limit:
        raise GeometryError(f"cannot measure face {face_id}: a boundary loop does not close in its integrals")


def _combine(face_id, areas, moments, uncertainty, noise) -> tuple[float, np.ndarray]:
    """Outer loop minus holes, whatever direction each loop runs."""

    signs = [1.0 if value >= 0.0 else -1.0 for value in areas]
    area = abs(areas[0]) - sum(abs(value) for value in areas[1:])
    if not area > 1e-12 * abs(areas[0]):
        raise GeometryError(f"cannot measure face {face_id}: its loops leave no area")
    if uncertainty > max(1e-7, min(4.0 * noise, _NOISE)) * area:
        raise GeometryError(f"cannot measure face {face_id}: it is too thin for its boundary to be integrated")
    moment = signs[0] * moments[0]
    for sign, value in zip(signs[1:], moments[1:]):
        moment = moment - sign * value
    return area, moment / area


def _trim_route(geometry, face_id, face):
    from .nurbs import NurbsSurface
    from .nurbs_sweep_chart import has_sweep_chart

    support = face.surface
    if isinstance(support, NurbsSurface) or has_sweep_chart(face):
        return _nurbs_trim(geometry, face_id, face)
    loops, points = _loops(geometry, face)
    low, high = points.min(axis=0), points.max(axis=0)
    extent = float(np.linalg.norm(high - low))
    if not extent > 0.0:
        raise GeometryError(f"cannot measure face {face_id}: its boundary is a point")
    tolerance = 4.0 * geometry.tolerance.effective_surface_residual(extent)
    # The same points measured from one of them, without the rounding of their distance from the origin.
    base = points[0]
    local = np.vstack([edge.offsets(edge.parameters, base) for loop in loops for edge, _sign in loop])
    offsets = local - local.mean(axis=0)
    axes = np.linalg.svd(offsets, full_matrices=False)[2]
    width = float(np.max(np.abs(offsets @ axes[1])))
    tolerance = min(tolerance, max(_FLAT * width, _rounding(points, axes[1]), _rounding(points, axes[2])))
    checked = np.vstack([local, *(edge.hull - base for loop in loops for edge, _sign in loop
                                  if edge.hull is not None and edge.hull.shape[1] == 3)])
    flat = _FLAT_WITH_MAP if _map_route_possible(face) else _FLAT
    if isinstance(support, (Cylinder, Cone)):
        return _angular_trim(face_id, support, loops, points, extent, tolerance)
    bare = support is None or (isinstance(support, CoonsSurface) and not support.has_boundaries)
    if bare and face.parameterization is None and not _planar(checked, points, tolerance, flat):
        from .extruded_supports import extruded_support

        # A translated profile without a stored surface (the kernel recognises it): much faster than its map.
        support = extruded_support(geometry, face_id) or support
    if isinstance(support, ExtrudedSurface):
        return _extruded_trim(face_id, support, loops, points, extent, tolerance)
    if isinstance(support, Plane):
        normal = np.cross(support.u_vector, support.v_vector)
        normal = normal / np.linalg.norm(normal)
        origin = np.asarray(support.origin, dtype=float) - base
    elif support is None or isinstance(support, (CoonsSurface, RuledSurface)):
        # The plane of the whole boundary, not of the corner vertices: a curved side may leave that one.
        origin, normal, limit = _fitted_plane(local, points, tolerance, flat)
        if isinstance(support, RuledSurface) or (support is not None and support.has_boundaries):
            data = ((support.first_boundary, support.second_boundary) if isinstance(support, RuledSurface)
                    else (support.bottom, support.right, support.top, support.left))
            if float(np.max(np.abs((np.vstack(data) - base - origin) @ normal))) > limit:
                _require_flat_under_trim(face_id, support, loops, base, origin, normal, limit)
        tolerance = limit
    else:
        raise GeometryError(f"cannot measure face {face_id}: no measure for a {type(support).__name__}")
    if float(np.max(np.abs((checked - origin) @ normal))) > tolerance:
        raise GeometryError(f"cannot measure face {face_id}: its boundary does not lie in one plane")
    return _plane_trim(face_id, loops, points, base, local, origin, normal, tolerance)


def _fitted_plane(points, world, tolerance, flat):
    """``(origin, normal, limit)``: the plane through a point cloud, and how far off it a point may be.

    Within the model's tolerance, and small against the face's *width*: a narrow
    warped strip can lie within tolerance of a plane that misses its area by
    percents. ``flat`` is that part of the width; it is stricter where the
    face's map can be integrated instead, since a centroid moves with the warp
    itself and not with its square.
    """

    origin = points.mean(axis=0)
    offsets = points - origin
    vectors = np.linalg.svd(offsets, full_matrices=False)[2]
    width = float(np.max(np.abs(offsets @ vectors[1])))
    limit = min(tolerance, max(flat * width, _rounding(world, vectors[2])))
    return origin, vectors[2], limit


def _data_breaks(support) -> tuple[np.ndarray, np.ndarray]:
    """The ``u`` and ``v`` lines between which a stored Coons or ruled surface is one bilinear patch."""

    if isinstance(support, RuledSurface):
        u, v = [*_bends(support.first_boundary), *_bends(support.second_boundary)], []
    else:
        u = [*_bends(support.bottom), *_bends(support.top)]
        v = [*_bends(support.left), *_bends(support.right)]
    return np.unique([0.0, *u, 1.0]), np.unique([0.0, *v, 1.0])


def _chart_on(support, points, limit) -> np.ndarray | None:
    """The chart of each point on a stored surface, or ``None`` where one lies farther off than ``limit``.

    A bilinear patch of the surface lies within the box of its corners, so only
    the patches whose box holds a point can carry it.
    """

    u, v = _data_breaks(support)
    if len(u) * len(v) > 250_000:
        return None

    def evaluate(uv):
        return np.asarray(_evaluate_surface_many(support, uv), dtype=float).reshape(-1, 3)

    grid = evaluate(np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)).reshape(len(u), len(v), 3)
    corners = np.stack((grid[:-1, :-1], grid[1:, :-1], grid[:-1, 1:], grid[1:, 1:]))
    least, most = corners.min(axis=0).reshape(-1, 3) - limit, corners.max(axis=0).reshape(-1, 3) + limit
    chart, distance = np.zeros((len(points), 2)), np.full(len(points), np.inf)
    for start in ((0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)):
        missing = np.flatnonzero(distance > limit)
        if not len(missing):
            break
        pairs = []
        for part in np.array_split(missing, 1 + len(missing) * len(least) // 2_000_000):
            holds = np.all((points[part, None, :] >= least[None]) & (points[part, None, :] <= most[None]), axis=2)
            which, cell = np.nonzero(holds)
            pairs.append((part[which], cell))
        at = np.concatenate([pair[0] for pair in pairs])
        cell = np.concatenate([pair[1] for pair in pairs])
        if not len(at) or len(at) > 2_000_000:
            return None
        i, j = np.divmod(cell, len(v) - 1)
        low, high = np.column_stack((u[i], v[j])), np.column_stack((u[i + 1], v[j + 1]))
        uv = low + np.asarray(start) * (high - low)
        target = points[at]
        for _ in range(16):
            # Derivatives of the cell's own side of each bend.
            inner = low + np.clip((uv - low) / (high - low), 1e-9, 1.0 - 1e-9) * (high - low)
            du, dv = _surface_derivatives_many(support, inner)
            gap = target - evaluate(uv)
            a, b, c = np.sum(du * du, axis=1), np.sum(du * dv, axis=1), np.sum(dv * dv, axis=1)
            d, e = np.sum(du * gap, axis=1), np.sum(dv * gap, axis=1)
            det = a * c - b * b
            det = np.where(det > 0.0, det, np.inf)
            uv = np.clip(uv + np.column_stack(((c * d - b * e) / det, (a * e - b * d) / det)), low, high)
        away = np.linalg.norm(evaluate(uv) - target, axis=1)
        for k in np.lexsort((away, at))[::-1]:          # the nearest of a point's cells is written last
            if away[k] < distance[at[k]]:
                distance[at[k]], chart[at[k]] = away[k], uv[k]
    return chart if float(distance.max()) <= limit else None


def _require_flat_under_trim(face_id, support, loops, base, origin, normal, limit):
    """A bent stored surface trimmed to one of its flat parts: every edge on it, and it flat inside them.

    Between its data's bends the surface is bilinear, so a cell that reaches
    into the trim is flat there only if all four of its corners are in the plane.
    """

    refusal = f"cannot measure face {face_id}: its surface is not the plane of its edges"
    rings = []
    for loop in loops:
        ring = []
        for edge, sign in loop:
            t = edge.parameters
            fine = np.append((t[:-1, None] + np.linspace(0.0, 1.0, 9)[None, :-1] * np.diff(t)[:, None]).ravel(), t[-1])
            ring.append(edge.offsets(fine, base)[::1 if sign > 0 else -1])
        chart = _chart_on(support, np.vstack(ring) + base, limit)
        if chart is None:
            raise GeometryError(refusal)
        rings.append(chart)

    u, v = _data_breaks(support)
    if len(u) * len(v) > 1_000_000:
        raise GeometryError(refusal)
    corners = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1)
    world = np.asarray(_evaluate_surface_many(support, corners.reshape(-1, 2)), dtype=float).reshape(-1, 3)
    off = (np.abs((world - base - origin) @ normal) > limit).reshape(len(u), len(v))
    bad = off[:-1, :-1] | off[1:, :-1] | off[:-1, 1:] | off[1:, 1:]
    if not np.any(bad):
        return
    i, j = np.nonzero(bad)
    if len(i) > 20_000:
        raise GeometryError(refusal)
    size = np.column_stack((np.diff(u)[i], np.diff(v)[j]))
    low = np.column_stack((u[i], v[j]))
    centre = low + 0.5 * size
    low, high = low + 1e-9 * size, low + (1.0 - 1e-9) * size
    inside = np.zeros(len(centre), dtype=bool)
    for ring in rings:
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            step = b - a
            # A cell that the trim's edge passes through reaches into the trim.
            enter, leave = np.zeros(len(low)), np.ones(len(low))
            for axis in (0, 1):
                if step[axis] == 0.0:
                    enter[(a[axis] <= low[:, axis]) | (a[axis] >= high[:, axis])] = 2.0
                    continue
                first = (low[:, axis] - a[axis]) / step[axis]
                last = (high[:, axis] - a[axis]) / step[axis]
                enter = np.maximum(enter, np.minimum(first, last))
                leave = np.minimum(leave, np.maximum(first, last))
            if np.any(enter < leave):
                raise GeometryError(refusal)
            if step[1] != 0.0:
                crosses = (a[1] > centre[:, 1]) != (b[1] > centre[:, 1])
                inside ^= crosses & (centre[:, 0] < a[0] + (centre[:, 1] - a[1]) / step[1] * step[0])
    if np.any(inside):
        raise GeometryError(refusal)


def _planar(checked, world, tolerance, flat) -> bool:
    origin, normal, limit = _fitted_plane(checked, world, tolerance, flat)
    return float(np.max(np.abs((checked - origin) @ normal))) <= limit


def _plane_trim(face_id, loops, world, base, points, origin, normal, tolerance):
    """``points``, ``origin`` and the result's offset are measured from ``base``."""

    curved = not all(edge.straight for loop in loops for edge, _sign in loop)
    seen = world if curved else points
    flat = points - np.outer((points - origin) @ normal, normal)
    centre, axes, scales = _frame(flat)
    axis_x = axes[0] - float(axes[0] @ normal) * normal
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = np.cross(normal, axis_x)
    ex = float(np.max(np.abs((flat - centre) @ axis_x)))
    ey = float(np.max(np.abs((flat - centre) @ axis_y)))
    _require_width((ex, ey), seen, (axis_x, axis_y))
    noise = _noise(seen, (axis_x, axis_y), (ex, ey))
    _require_precision(face_id, noise)
    units = np.ones(5)

    def integrand(offset, tangent):
        x = offset @ axis_x / ex
        y = offset @ axis_y / ey
        dx, dy = tangent @ axis_x / ex, tangent @ axis_y / ey
        return np.column_stack((x * dy, 0.5 * x * x * dy, x * y * dy, dx, dy))

    closed = 1e-6 + 4.0 * tolerance / ey
    areas, moments, uncertainty = [], [], 0.0
    for total, unsure in _sum_loops(loops, integrand, base, noise, units, shift=centre):
        _require_closed(face_id, total[3:5], closed)
        areas.append(float(total[0]) * ex * ey)
        moments.append((total[1] * ex * axis_x + total[2] * ey * axis_y) * ex * ey)
        uncertainty += unsure * ex * ey
    area, offset = _combine(face_id, areas, moments, uncertainty, noise)
    return area, base + (centre + offset)


def _angular_trim(face_id, support, loops, points, extent, tolerance):
    """Cylinder or cone, in ``(angle, axial length)``: ``dA = slant/height r(z) dangle dz``.

    Each integral is ``-oint F(z) dangle`` with ``F`` an antiderivative in ``z``
    that vanishes at the anchor: a cone's apex, where the angle of the boundary
    jumps, or else the middle of the face. ``z`` is read from the anchor and the
    antiderivatives are factored in ``z``, so that a small band loses no digits.
    Only ``z``, the point and the rate of the angle are read, so a seam does not
    matter.
    """

    if isinstance(support, Cone):
        r0, r1 = float(support.radius_start), float(support.radius_end)
    else:
        r0 = r1 = float(support.radius)
    height = float(support.height)
    origin = np.asarray(support.origin, dtype=float)
    axis = np.asarray(support.axis, dtype=float)
    radial = np.asarray(support.radial_direction, dtype=float)
    around = np.asarray(support.circumferential_direction, dtype=float)
    rise = r1 - r0
    slant = math.hypot(height, rise)
    slope = rise / height

    offsets = points - origin
    stations = offsets @ axis / height
    distances = np.hypot(offsets @ radial, offsets @ around)
    if float(np.max(np.abs(distances - (r0 + rise * stations)))) > tolerance:
        raise GeometryError(f"cannot measure face {face_id}: an edge does not lie on its "
                            f"{type(support).__name__.lower()}")

    base, apex = float(np.mean(stations)), None
    radius_at_base = r0 + rise * base
    for radius, station in ((r0, 0.0), (r1, 1.0)):
        if radius == 0.0:
            base, apex, radius_at_base = station, station, 0.0
    anchor = origin + base * height * axis
    if apex is not None:
        apex = anchor
    reference = radius_at_base / extent
    noise = 8.0 * _EPS * float(np.max(np.abs(points))) / extent
    wide = 1.0 + max(abs(r0), abs(r1)) / extent
    units = np.asarray((1.0, wide, wide, wide, 1.0, 1.0))

    def integrand(offset, tangent):
        z = offset @ axis / extent
        x, y = offset @ radial, offset @ around
        dx, dy = tangent @ radial, tangent @ around
        square = x * x + y * y
        if np.any(square <= 0.0):
            raise GeometryError(f"cannot measure face {face_id}: a boundary runs along the axis")
        angle_rate = (x * dy - y * dx) / square
        rho = np.sqrt(square)
        grown = slope * z
        f0 = z * (reference + 0.5 * grown)
        f1 = z * (reference * reference + reference * grown + grown * grown / 3.0)
        f2 = z * z * (0.5 * reference + grown / 3.0)
        return np.column_stack((-f0 * angle_rate, -f1 * x / rho * angle_rate, -f1 * y / rho * angle_rate,
                                -f2 * angle_rate, angle_rate / math.tau, tangent @ axis / extent))

    scale = slant / height
    areas, moments, uncertainty = [], [], 0.0
    for loop, (total, unsure) in zip(loops, _sum_loops(loops, integrand, anchor, noise, units)):
        at_apex = apex is not None and any(
            float(np.linalg.norm(end - apex)) <= tolerance
            for edge, _sign in loop for end in (edge.points[0], edge.points[-1]))
        if abs(float(total[4])) > (1.0 + 1e-6 if at_apex else 1e-6):
            raise GeometryError(f"cannot measure face {face_id}: a loop goes round the axis")
        _require_closed(face_id, total[5], 1e-6 + 4.0 * tolerance / extent)
        areas.append(float(total[0]) * scale * extent ** 2)
        moments.append((total[1] * radial + total[2] * around + total[3] * axis) * scale * extent ** 3)
        uncertainty += unsure * abs(scale) * extent ** 2
    area, offset = _combine(face_id, areas, moments, uncertainty, noise)
    return area, anchor + offset


def _extruded_trim(face_id, support, loops, points, extent, tolerance):
    """Extruded surface: ``dA = rho(u) du dv``, integrated as ``-oint F(u, v) du`` with ``dF/dv`` the density."""

    from .extruded_chart import area_density, chart_rates

    uv = support.local_uv_many(points)
    if float(np.max(np.linalg.norm(np.asarray(support.evaluate_many(uv)) - points, axis=1))) > tolerance:
        raise GeometryError(f"cannot measure face {face_id}: an edge does not lie on its extruded surface")
    centre, axes, scales = _frame(points)
    sheet = float(scales[0] * scales[1])
    noise = _noise(points, axes, scales)
    _require_precision(face_id, noise)
    units = np.ones(6)
    base = float(np.mean(uv[:, 1]))
    step = np.asarray(support.vector, dtype=float) * (support.v_range[1] - support.v_range[0])

    def integrand(world, tangent):
        chart = support.local_uv_many(world)
        u, v = chart[:, 0], chart[:, 1]
        rates = chart_rates(support, world, tangent)
        du = rates[:, 0]
        density = area_density(support, u) / sheet
        point = (world - centre) / extent
        rise = v - base
        # S(u, s) = P + (s - v) step: int_base^v S ds = rise P - rise^2 step / 2
        moment = rise[:, None] * point - (0.5 * rise ** 2)[:, None] * (step / extent)
        return np.column_stack((-density * rise * du, -(density * du)[:, None] * moment, du, rates[:, 1]))

    areas, moments, uncertainty = [], [], 0.0
    for total, unsure in _sum_loops(loops, integrand, np.zeros(3), noise, units):
        _require_closed(face_id, total[4:6], 1e-6 + 4.0 * tolerance / float(scales[1]))
        areas.append(float(total[0]) * sheet)
        moments.append(total[1:4] * sheet * extent)
        uncertainty += unsure * sheet
    area, offset = _combine(face_id, areas, moments, uncertainty, noise)
    return area, centre + offset


# ------------------------------------------------------------------ NURBS chart


def _flat_normal(samples):
    """The normal of a surface whose sampled points all lie in one plane, else ``None``."""

    offsets = samples - samples.mean(axis=0)
    vectors = np.linalg.svd(offsets, full_matrices=False)[2]
    along = np.abs(offsets @ vectors.T).max(axis=0)
    return vectors[2] if along[2] <= 1e-9 * along[1] else None


def _resolved_partition(surface, axis, edges, others, sheet, noise, normal=None):
    """Split the knot spans along ``axis`` until an 8-point rule resolves ``|S_u x S_v|`` on each piece.

    Unequal weights can crowd a surface's parameter into a sliver of a knot span,
    which fixed rules miss entirely while agreeing with each other. ``others``:
    the values of the other chart coordinate that are looked at.
    """

    nodes, weights = _gauss_legendre(8)
    unit = 0.5 * (nodes + 1.0)

    def integrals(starts, ends):
        width = ends - starts
        s = starts[:, None] + width[:, None] * unit[None, :]
        along = np.broadcast_to(s[None, :, :], (len(others), *s.shape))
        across = np.broadcast_to(others[:, None, None], along.shape)
        pair = (along, across) if axis == 0 else (across, along)
        uv = np.column_stack((pair[0].ravel(), pair[1].ravel()))
        du, dv = surface.derivatives_many(uv)
        cross = np.cross(du, dv)
        if normal is not None:
            turned = cross @ normal
            bound = 1e-9 * float(np.max(np.abs(turned), initial=0.0))
            if np.any(turned > bound) and np.any(turned < -bound):
                raise _NoRegion("cannot measure a flat surface that folds over itself")
        density = (np.linalg.norm(cross, axis=1) / sheet).reshape(along.shape)
        sums = weighted_rows(density.reshape(-1, len(weights)), weights).reshape(density.shape[:2])
        return 0.5 * width[None, :] * sums

    starts, ends = edges[:-1].copy(), edges[1:].copy()
    kept = [edges]
    done = np.zeros(len(others))
    for _level in range(60):
        middle = 0.5 * (starts + ends)
        whole = integrals(starts, ends)
        halves = integrals(starts, middle) + integrals(middle, ends)
        total = done + halves.sum(axis=1)
        rough = np.any(np.abs(halves - whole) > max(1e-12, noise) * total[:, None], axis=0)
        done = done + halves[:, ~rough].sum(axis=1)
        if not np.any(rough) or 2 * int(rough.sum()) + sum(len(k) for k in kept) > 256:
            break
        kept.append(middle[rough])
        starts, ends = (np.concatenate((starts[rough], middle[rough])),
                        np.concatenate((middle[rough], ends[rough])))
    return np.unique(np.concatenate(kept)), float(np.max(total))


def _nurbs_trim(geometry, face_id, face):
    """``oint G(u, v) dv`` with ``G = int_0^u (J, J S) ds``, ``J = |S_u x S_v|``, in the surface chart."""

    from .nurbs import NurbsCurve
    from .nurbs_domain import _chart_points, _knot_crossings, _u_breakpoints, _v_breakpoints, chart_curve_of

    domain = geometry._material_domain(face_id)  # noqa: SLF001
    charts = {}
    reached = []
    for loop in domain.boundaries:
        for path in loop:
            chart = _rebased_curve(chart_curve_of(domain, path.curve))
            charts[id(path.curve)] = chart
            stations = np.union1d(np.linspace(0.0, 1.0, 9), np.asarray(tuple(chart.breakpoints()), dtype=float))
            reached.append(np.atleast_2d(_chart_points(chart, stations)))
    reached = np.vstack(reached)
    low, high = reached.min(axis=0), reached.max(axis=0)
    if not np.all(high > low):
        raise GeometryError(f"cannot measure face {face_id}: its trim has no extent in the surface chart")

    surface, base = _local_surface(domain.support, reached[0])
    grid = [np.linspace(low[axis], high[axis], 5) for axis in (0, 1)]
    inside = np.asarray(surface.evaluate_many(np.asarray([(u, v) for u in grid[0] for v in grid[1]])))
    samples = np.vstack((np.asarray(surface.evaluate_many(reached)), inside))
    centre, axes, scales = _frame(samples)
    sheet = float(scales[0] * scales[1])
    noise = _noise(samples, axes, scales)
    _require_precision(face_id, noise)

    partitions, reference = [], 1.0
    for axis, breakpoints, other in ((0, _u_breakpoints, _v_breakpoints), (1, _v_breakpoints, _u_breakpoints)):
        knots = np.asarray(breakpoints(surface), dtype=float)
        across = np.asarray(other(surface), dtype=float)
        edges = np.unique(np.concatenate((
            [low[axis]], knots[(knots > low[axis]) & (knots < high[axis])], [high[axis]])))
        # Just inside the trim's extent and never on a knot: a crease there takes its derivative from one side.
        stops = np.unique(np.concatenate((
            [low[1 - axis]], across[(across > low[1 - axis]) & (across < high[1 - axis])], [high[1 - axis]])))
        span = high[1 - axis] - low[1 - axis]
        others = np.unique(np.concatenate((
            0.5 * (stops[:-1] + stops[1:]), low[1 - axis] + span * np.arange(1, 16, 2) / 16.0,
            [low[1 - axis] + 1e-6 * span, high[1 - axis] - 1e-6 * span])))
        others = others[~np.isin(others, across)]
        partition, total = _resolved_partition(surface, axis, edges, others, sheet, noise, _flat_normal(inside))
        partitions.append(np.unique(np.concatenate(([0.0, 1.0], knots, partition))))
        if axis == 0:
            reference = max(total, 1e-12)
    u_edges, v_edges = partitions
    # Green's theorem holds from any u: start at the trim, not at the far side of the support.
    u_start = np.clip(low[0], u_edges[:-1], u_edges[1:])

    # Many knot spans are many short pieces, each of which needs few points.
    pieces = sum(int(np.sum((e >= low[k]) & (e <= high[k]))) for k, e in enumerate(partitions))
    counts = (8, 12, 20, 32, 64) if pieces <= 34 else (4, 6, 8, 12, 20, 32, 64)
    order, outer = (8, 6) if pieces <= 34 else (4, 4)

    def inner_rule(u, v, count):
        nodes, weights = _gauss_legendre(count)
        width = np.clip(u[:, None], u_edges[:-1], u_edges[1:]) - u_start     # signed
        point_index, piece = np.nonzero(width != 0.0)
        total = np.zeros((len(u), 4))
        if not len(point_index):
            return total
        width = width[point_index, piece]
        s = u_start[piece][:, None] + width[:, None] * 0.5 * (nodes[None, :] + 1.0)
        uv = np.column_stack((s.ravel(), np.repeat(v[point_index], count)))
        du, dv = surface.derivatives_many(uv)
        density = np.linalg.norm(np.cross(du, dv), axis=1) / sheet
        point = (np.asarray(surface.evaluate_many(uv)) - centre) @ axes.T / scales
        values = np.column_stack((density, density[:, None] * point)).reshape(len(s), count, 4)
        sums = weighted_rows(values.transpose(0, 2, 1).reshape(-1, count), weights).reshape(len(s), 4)
        np.add.at(total, point_index, 0.5 * width[:, None] * sums)
        return total

    # Many knot spans are many short pieces, each of which needs few points.
    counts = (8, 12, 20, 32, 64) if len(u_edges) <= 17 else (4, 6, 8, 12, 20, 32, 64)
    order, outer = (8, 6) if len(u_edges) + len(v_edges) <= 34 else (4, 4)

    def inner(u, v):
        previous = inner_rule(u, v, counts[0])
        for count in counts[1:]:
            value = inner_rule(u, v, count)
            if float(np.max(np.abs(value - previous), initial=0.0)) <= max(1e-11, noise) * reference:
                return value
            previous = value
        raise GeometryError(f"cannot measure face {face_id}: the surface integral did not settle")

    def along(q, dq):
        values = np.zeros((len(q), 6))
        moving = dq[:, 1] != 0.0
        if np.any(moving):
            values[moving, :4] = inner(q[moving, 0], q[moving, 1]) * dq[moving, 1][:, None]
        values[:, 4:] = dq
        return values

    def crossings(start, step):
        """Stations of a straight chart segment at the partition lines it crosses."""

        return [(value - start[axis]) / step[axis]
                for axis, edges in enumerate((u_edges, v_edges)) if step[axis] != 0.0 for value in edges]

    units = np.ones(6)

    def segment(start, end):
        """A straight chart segment, run at uniform speed (weights move no point off it)."""

        step = end - start
        if step[1] == 0.0:
            return np.concatenate((np.zeros(4), step)), np.zeros(6), np.zeros(6)
        return _integrate(lambda t: along(start + t[:, None] * step, np.broadcast_to(step, (len(t), 2))),
                          crossings(start, step), order=order, budget=64, noise=noise, units=units)

    def boundary(curve):
        chart = charts[id(curve)]
        if isinstance(chart, NurbsCurve) and chart.degree == 1:
            stations = sorted({0.0, 1.0, *chart.breakpoints()})
            ends = _chart_points(chart, np.asarray(stations))
            parts = [segment(a, b) for a, b in zip(ends, ends[1:])]
            return tuple(sum(part[k] for part in parts) for k in range(3))
        witness = getattr(chart, "derivative_witness", None)
        derivative = witness if witness is not None else chart.derivative
        breaks = set(chart.breakpoints())
        if isinstance(chart, NurbsCurve):
            breaks.update(_knot_crossings(surface, chart))
        return _integrate(
            lambda t: along(_chart_points(chart, t), np.atleast_2d(derivative(t))),
            breaks, order=outer, budget=64, pieces_without_breaks=2, noise=max(noise, 1e-10), units=units)

    areas, moments, uncertainty = [], [], 0.0
    for loop in domain.boundaries:
        total = np.zeros(6)
        for path in loop:
            value, error, mass = boundary(path.curve)
            total = total + value
            uncertainty += (float(error[0]) + 4.0 * _EPS * float(mass[0])) * sheet
        _require_closed(face_id, total[4:6], 1e-6)
        areas.append(float(total[0]) * sheet)
        moments.append((total[1:4] * scales) @ axes * sheet)
    area, offset = _combine(face_id, areas, moments, uncertainty, noise)
    return area, base + (centre + offset)


# ------------------------------------------------------------------ map route


def _map_route_possible(face) -> bool:
    return not face.holes and len(face.corners) == 4


def _sample_lines(surface) -> tuple[np.ndarray, np.ndarray] | None:
    """The lines between which a map with a shape of its own is one smooth piece, or ``None`` where it has none."""

    from .nurbs import NurbsSurface

    if isinstance(surface, RuledSurface) or (isinstance(surface, CoonsSurface) and surface.has_boundaries):
        return _data_breaks(surface)
    if isinstance(surface, NurbsSurface):
        return tuple(np.unique([0.0, *((knot - low) / (high - low) for knot in knots if low < knot < high), 1.0])
                     for knots, (low, high) in ((surface.knots_u, surface.u_range), (surface.knots_v, surface.v_range)))
    return None


def _map_of(geometry, face, limit):
    """What the face's ``(u, v)`` map is evaluated from, or ``None`` where it is built from its own edges.

    A stored surface with a shape of its own is authoritative: an optional
    display map counts only where all of it lies on that surface, to ``limit``.
    """

    support, shown = face.surface, face.parameterization
    if support is not None and (not isinstance(support, CoonsSurface) or support.has_boundaries):
        if shown is not support and isinstance(support, (CoonsSurface, RuledSurface)):
            lines = _sample_lines(shown)
            if lines is not None:
                u, v = [np.union1d(np.linspace(0.0, 1.0, 17), np.concatenate(
                    [b[:-1] + step * np.diff(b) for step in (0.0, 0.25, 0.5, 0.75)] + [b[-1:]])) for b in lines]
                if len(u) * len(v) <= 100_000:
                    uv = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
                    points = np.asarray(_evaluate_surface_many(shown, uv), dtype=float).reshape(-1, 3)
                    if _chart_on(support, points, limit) is not None:
                        return shown
        return support
    evaluable = shown if shown is not None else support
    if isinstance(evaluable, CoonsSurface) and not evaluable.has_boundaries:
        return None
    return evaluable


def _edge_stations(geometry, edge_id) -> np.ndarray:
    """Parameters that see the whole of an edge, narrow knot spans included."""

    curve = geometry.edges[edge_id].curve
    breaks = getattr(curve, "breakpoints", None)
    return np.union1d(np.linspace(0.0, 1.0, 17), _cluster(() if breaks is None else breaks(), curve))


def _require_boundary_on_square(geometry, face_id, face, evaluable, tolerance):
    """The face's loop and the boundary of its map's unit square must be the same curve, run once.

    A stored map fixes its own square, so the face's corners and sides say
    nothing here: only where the loop's points are.
    """

    square = (lambda s: (s, np.zeros_like(s)), lambda s: (np.ones_like(s), s),
              lambda s: (1.0 - s, np.ones_like(s)), lambda s: (np.zeros_like(s), 1.0 - s))
    coarse = np.linspace(0.0, 1.0, 257)

    def evaluate(index, s):
        return np.asarray(_evaluate_surface_many(evaluable, np.column_stack(square[index](s))),
                          dtype=float).reshape(-1, 3)

    samples = []
    for use in face.loop:
        values = _edge_stations(geometry, use.edge)
        samples.append(geometry.sample_edge(use.edge, values if use.forward else values[::-1]))
    samples = np.vstack(samples)
    best = np.full(len(samples), np.inf)
    around = np.zeros(len(samples))
    for index in range(4):
        table = evaluate(index, coarse)
        station = coarse[np.argmin(np.linalg.norm(samples[:, None, :] - table[None, :, :], axis=2), axis=1)]
        for _ in range(8):
            h = 1e-7
            low, high = np.clip(station - h, 0.0, 1.0), np.clip(station + h, 0.0, 1.0)
            tangent = (evaluate(index, high) - evaluate(index, low)) / (high - low)[:, None]
            gap = samples - evaluate(index, station)
            length = np.sum(tangent * tangent, axis=1)
            station = np.clip(station + np.sum(gap * tangent, axis=1) / np.where(length > 0, length, 1.0), 0.0, 1.0)
        distance = np.linalg.norm(samples - evaluate(index, station), axis=1)
        closer = distance < best
        best[closer], around[closer] = distance[closer], index + station[closer]
    steps = (np.diff(around, append=around[0]) + 2.0) % 4.0 - 2.0
    total = float(np.sum(steps))
    if (float(np.max(best)) > tolerance or abs(abs(total) - 4.0) > 1e-6
            or np.any(steps * math.copysign(1.0, total) < -1e-6)):
        raise GeometryError(f"face {face_id}: its edges are not the sides of its (u, v) square")
    _require_square_on_boundary(geometry, face_id, face, evaluable, evaluate, tolerance)


def _require_square_on_boundary(geometry, face_id, face, evaluable, evaluate, tolerance):
    """The other way round: a side of the square may leave the trim between two of the trim's samples."""

    counts = [len(values) for name in ("first_boundary", "second_boundary", "bottom", "top", "left", "right")
              for values in (getattr(evaluable, name, None),) if values is not None]
    stations = [np.linspace(0.0, 1.0, 65)]
    for count in set(counts):
        samples = np.linspace(0.0, 1.0, count)
        stations.extend((samples, 0.5 * (samples[:-1] + samples[1:])))
    stations = np.unique(np.concatenate(stations))
    wanted = np.vstack([evaluate(index, stations) for index in range(4)])
    best = np.full(len(wanted), np.inf)
    for use in face.loop:
        parameters = np.union1d(np.linspace(0.0, 1.0, 129), _edge_stations(geometry, use.edge))
        points = np.asarray(geometry.sample_edge(use.edge, parameters), dtype=float)
        low, high = points.min(axis=0), points.max(axis=0)
        reach = tolerance + float(np.linalg.norm(np.diff(points, axis=0), axis=1).max())
        near = np.flatnonzero((best > tolerance)
                              & np.all((wanted >= low - reach) & (wanted <= high + reach), axis=1))
        if not len(near):
            continue
        targets = wanted[near]
        at = np.concatenate([np.argmin(np.linalg.norm(part[:, None, :] - points[None, :, :], axis=2), axis=1)
                             for part in np.array_split(targets, 1 + len(targets) // 256)])
        station = parameters[at]
        for _ in range(8):
            h = 1e-7
            before, after = np.clip(station - h, 0.0, 1.0), np.clip(station + h, 0.0, 1.0)
            tangent = (np.asarray(geometry.sample_edge(use.edge, after))
                       - np.asarray(geometry.sample_edge(use.edge, before))) / (after - before)[:, None]
            gap = targets - np.asarray(geometry.sample_edge(use.edge, station))
            length = np.sum(tangent * tangent, axis=1)
            station = np.clip(station + np.sum(gap * tangent, axis=1) / np.where(length > 0, length, 1.0), 0.0, 1.0)
        distance = np.linalg.norm(targets - np.asarray(geometry.sample_edge(use.edge, station)), axis=1)
        best[near] = np.minimum(best[near], distance)
    if float(np.max(best)) > tolerance:
        raise GeometryError(f"face {face_id}: its edges are not the sides of its (u, v) square")


def _curve_breaks(curve) -> tuple[float, ...]:
    """Where a boundary curve may change its course sharply: its knots, and near them if its weights are unequal."""

    method = getattr(curve, "breakpoints", None)
    found = () if method is None else tuple(method())
    weights = getattr(curve, "weights", None)
    if weights is not None and max(weights) > 4.0 * min(weights):
        spans = sorted({0.0, 1.0, *found})
        ends = [2.0 ** -k for k in range(2, 21, 3)]
        found += tuple(a + (b - a) * s for a, b in zip(spans, spans[1:]) for e in ends for s in (e, 1.0 - e))
    return found


def _bends(samples) -> list[float]:
    """Parameters of evenly spaced polyline samples at which the polyline bends or changes its speed."""

    points = np.asarray(samples, dtype=float)
    # Each coordinate's own rounding: a shallow bend stays one however far off the face lies.
    noise = 64.0 * _EPS * (np.max(np.abs(points), axis=0) + float(np.ptp(points, axis=0).max()))
    at = np.nonzero(np.any(np.abs(np.diff(points, n=2, axis=0)) > noise, axis=1))[0] + 1
    return [float(index) / (len(points) - 1) for index in at]


def _map_breaks(geometry, face, evaluable) -> tuple[set, set]:
    """Parameters where the map may have a kink: joints of side chains, sample points and knots."""

    u, v = set(), set()
    if evaluable is None:
        for index, side in enumerate(face.sides()):
            lengths = np.asarray([geometry.edge_length(use.edge) for use in side])
            starts = np.concatenate(([0.0], np.cumsum(lengths)))
            found = list(starts[1:-1] / starts[-1])
            for use, start, length in zip(side, starts, lengths):
                found.extend((start + (b if use.forward else 1.0 - b) * length) / starts[-1]
                             for b in _curve_breaks(geometry.edges[use.edge].curve))
            target = u if index in (0, 2) else v
            target.update(float(t) if index < 2 else float(1.0 - t) for t in found)
        return u, v
    if isinstance(evaluable, RuledSurface):
        u.update(_bends(evaluable.first_boundary), _bends(evaluable.second_boundary))
    elif isinstance(evaluable, CoonsSurface):
        for target, a, b in ((u, evaluable.bottom, evaluable.top), (v, evaluable.left, evaluable.right)):
            target.update(_bends(a), _bends(b))
    else:
        for target, knots, limits in ((u, "knots_u", "u_range"), (v, "knots_v", "v_range")):
            if hasattr(evaluable, knots):
                low, high = getattr(evaluable, limits)
                target.update((knot - low) / (high - low) for knot in getattr(evaluable, knots))
    return u, v


def _map_route(geometry, face_id, face):
    """``int int (1, S) |S_u x S_v| du dv`` over the unit square."""

    points = np.vstack([geometry.sample_edge(use.edge, _edge_stations(geometry, use.edge)) for use in face.loop])
    low, high = points.min(axis=0), points.max(axis=0)
    extent = float(np.linalg.norm(high - low))
    if not extent > 0.0:
        raise GeometryError(f"face {face_id} has coincident corners")
    centre, axes, scales = _frame(points)
    sheet = float(scales[0] * scales[1])
    noise = _noise(points, axes, scales)
    _require_precision(face_id, noise)
    # Small against the face's width too: a trim can cut a large part off a narrow support within tolerance.
    near = min(4.0 * geometry.tolerance.effective_surface_residual(extent),
               max(1e-8 * float(scales[1]), _rounding(points, axes[1]), _rounding(points, axes[0])))
    mapped = _map_of(geometry, face, near)
    if mapped is not None:
        _require_boundary_on_square(geometry, face_id, face, mapped, near)
    u_breaks, v_breaks = _map_breaks(geometry, face, mapped)

    def pieces(breaks):
        return sorted({0.0, 1.0, *(float(t) for t in breaks if 0.0 < t < 1.0)})

    topology = mapped is None
    evaluated = [0]
    sizes = (len(pieces(u_breaks)) - 1) * (len(pieces(v_breaks)) - 1)
    if sizes > _MAP_PIECES:
        raise GeometryError(f"face {face_id}: its map has too many pieces to integrate")
    order = 6 if sizes <= 256 else 3 if sizes <= 40_000 else 2
    limit = _MAP_POINTS + 2 * 5 * order ** 2 * (sizes if sizes > 256 else 0)

    def evaluate(uv):
        """Points and both derivatives; one evaluation of the edges where the map is built from them."""

        evaluated[0] += len(uv)
        if evaluated[0] > limit:
            raise GeometryError(f"face {face_id}: the surface integral did not settle")
        if not topology:
            return (np.asarray(_evaluate_surface_many(mapped, uv), dtype=float).reshape(-1, 3),
                    # A spline surface has exact derivatives of its own; the shared helper would difference it.
                    *(mapped.derivatives_many(uv) if hasattr(mapped, "derivatives_many")
                      else _surface_derivatives_many(mapped, uv)))
        if not geometry._batch_topology_supported(face):  # noqa: SLF001
            made = [geometry._topology_face_point_and_derivatives(face_id, float(u), float(v))  # noqa: SLF001
                    for u, v in uv]
            return tuple(np.asarray([item[k] for item in made]) for k in range(3))
        world, du, dv = geometry._topology_face_points_many(face_id, uv, _derivatives=True)  # noqa: SLF001
        return world, du, dv

    nodes, weights = _gauss_legendre(order)
    unit = 0.5 * (nodes + 1.0)

    def rules(boxes):
        """The rule of each box, from one evaluation of all their points."""

        if len(boxes) > 4096:
            return np.concatenate([rules(boxes[k:k + 4096]) for k in range(0, len(boxes), 4096)])
        a, b, c, d = np.asarray(boxes, dtype=float).T
        u = a[:, None] + (b - a)[:, None] * unit[None, :]
        v = c[:, None] + (d - c)[:, None] * unit[None, :]
        uv = np.stack((np.repeat(u[:, :, None], order, axis=2), np.repeat(v[:, None, :], order, axis=1)), axis=-1)
        world, du, dv = evaluate(uv.reshape(-1, 2))
        density = np.linalg.norm(np.cross(du, dv), axis=1) / sheet
        point = (world - centre) @ axes.T / scales
        values = np.column_stack((density, density[:, None] * point)).reshape(len(a), order * order, 4)
        weight = np.outer(weights, weights).ravel()[None, :] * 0.25 * ((b - a) * (d - c))[:, None]
        return np.array([weighted_columns(row, value) for row, value in zip(weight, values)]).reshape(len(a), 4)

    def cells(boxes, wholes):
        """Each box with its halves in the direction that changes its value most."""

        halved = []
        for a, b, c, d in boxes:
            m, n = 0.5 * (a + b), 0.5 * (c + d)
            halved.extend(((a, m, c, d), (m, b, c, d), (a, b, c, n), (a, b, n, d)))
        values = rules(halved)
        made = []
        for k, (box, whole) in enumerate(zip(boxes, wholes)):
            found = [(float(np.max(np.abs(values[j] + values[j + 1] - whole))), halved[j:j + 2], values[j:j + 2])
                     for j in (4 * k, 4 * k + 2)]
            error, children, halves = max(found, key=lambda item: item[0])
            made.append((-error, box, children, halves))
        return made

    boxes = [(a, b, c, d) for a, b in zip(pieces(u_breaks), pieces(u_breaks)[1:])
             for c, d in zip(pieces(v_breaks), pieces(v_breaks)[1:])]
    heap = cells(boxes, rules(boxes))
    heapq.heapify(heap)
    error = -sum(item[0] for item in heap)
    area = sum(value[0] for item in heap for value in item[3])
    for step in range(1025):
        if error <= max(1e-11, min(noise, _NOISE)) * area:
            break
        if step == 1024 or evaluated[0] + 2 * 4 * len(nodes) ** 2 > limit:
            if error <= max(1e-7, min(noise, _NOISE_AT_END)) * area:
                break
            raise GeometryError(f"face {face_id}: the surface integral did not settle")
        worst, _box, children, values = heapq.heappop(heap)
        error += worst
        area -= sum(value[0] for value in values)
        for item in cells(children, values):
            heapq.heappush(heap, item)
            error -= item[0]
            area += sum(value[0] for value in item[3])
    total = sum(value for item in heap for value in item[3])
    area = float(total[0])
    if not area > 0.0:
        raise GeometryError(f"face {face_id} has no area")
    return area * sheet, centre + (total[1:] / area * scales) @ axes


__all__ = ["face_area_centroid"]
