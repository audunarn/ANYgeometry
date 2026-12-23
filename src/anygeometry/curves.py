"""Curve shapes carried by edges.

An edge owns its topology (a start and an end vertex); the curve shape says how
the edge sweeps between them. Point-driven curves refer to topology vertices;
analytic intersection curves retain immutable geometric definitions. Their
endpoint vertices must agree with those definitions.

The point-driven shapes are:

``Straight``
    A line between the two end points.

``Arc``
    A circular arc from the start point to the end point passing through a
    third *via* point.  Defining an arc by an existing point keeps modelling
    point-driven: the user places points, then connects them.

``Spline``
    A Bezier curve whose control points are persistent topology vertices.

``EllipticArc``, ``CylinderIntersectionCurve``, ``QuadricIntersectionCurve`` and ``BezierQuadricCurve``
    Exact intersection geometry, transformed together with its endpoints.

A full circle is modelled as two arcs.  That keeps every edge open, so the
topology never needs a special case for an edge whose start and end coincide.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np

from ._cross3 import _cross3
from .exact_curves import EllipticArc, CylinderIntersectionCurve
from .quadric_curves import QuadricIntersectionCurve
from .branch_curves import BezierQuadricCurve
from .line_ranges import LineRange
from .rational_conic_span import RationalConicSpan
from .retained_cylinder_branch import RetainedCylinderBranch
from .algebraic_trim_span import AlgebraicTrimSpan

__all__ = [
    "Arc",
    "EllipticArc",
    "CylinderIntersectionCurve",
    "QuadricIntersectionCurve",
    "BezierQuadricCurve",
    "ArcFrame",
    "CurveShape",
    "DegenerateArcError",
    "Straight",
    "LineRange",
    "Spline",
    "arc_frame",
    "arc_tangent",
    "sample_arc",
    "sample_spline",
    "sample_straight",
    "spline_tangent",
    "straight_tangent",
]

# Relative tolerance for deciding that three points are collinear, applied to
# the squared triangle normal against the squared edge lengths.
_COLLINEAR_RTOL = 1.0e-12


class DegenerateArcError(ValueError):
    """Raised when three points cannot define a circular arc."""


@dataclass(frozen=True)
class Straight:
    """A straight line between the edge end points."""

    __slots__ = ()


@dataclass(frozen=True)
class Arc:
    """A circular arc through ``via_vertex``.

    The arc runs from the edge start point to the edge end point along the
    circle through all three points, taking whichever of the two possible
    sweeps actually passes through the via point.  Sweeps greater than 180
    degrees are therefore supported.
    """

    via_vertex: int


@dataclass(frozen=True)
class Spline:
    """Bezier spline through topology-owned control vertices.

    This deliberately small representation keeps spline support lightweight
    and deterministic.  More elaborate interpolation policies can be added
    without changing edge identity or the topology model.
    """

    control_vertices: Tuple[int, ...]


CurveShape = Union[Straight, LineRange, RationalConicSpan, RetainedCylinderBranch, AlgebraicTrimSpan,
                   Arc, Spline, EllipticArc, CylinderIntersectionCurve, QuadricIntersectionCurve,
                   BezierQuadricCurve]


@dataclass(frozen=True)
class ArcFrame:
    """Resolved circle geometry for an arc.

    The arc is ``center + radius * (cos(t*sweep) * e1 + sin(t*sweep) * e2)``
    for ``t`` in ``[0, 1]``, which is the start point at ``t = 0`` and the end
    point at ``t = 1``.  ``sweep`` is signed: negative means the arc runs
    clockwise about ``normal``.
    """

    center: np.ndarray
    radius: float
    e1: np.ndarray
    e2: np.ndarray
    normal: np.ndarray
    sweep: float

    def __post_init__(self) -> None:
        for name in ("center", "e1", "e2", "normal"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def length(self) -> float:
        return float(self.radius * abs(self.sweep))


def arc_frame(
    start: np.ndarray, via: np.ndarray, end: np.ndarray
) -> ArcFrame:
    """Resolve the circle through three points into a sampling frame.

    Raises ``DegenerateArcError`` when the points are collinear or coincident,
    because no unique circle exists.
    """

    a = np.asarray(start, dtype=float)
    b = np.asarray(via, dtype=float)
    c = np.asarray(end, dtype=float)

    ab = b - a
    ac = c - a
    normal = _cross3(ab, ac)
    normal_sq = float(normal @ normal)
    scale = float((ab @ ab) * (ac @ ac))
    if scale <= 0.0 or normal_sq <= _COLLINEAR_RTOL * scale:
        raise DegenerateArcError(
            "arc points are collinear or coincident; no unique circle exists"
        )

    # Circumcenter of the triangle a, b, c.
    center = a + (
        float(ab @ ab) * _cross3(ac, normal)
        + float(ac @ ac) * _cross3(normal, ab)
    ) / (2.0 * normal_sq)

    radial = a - center
    radius = float(np.linalg.norm(radial))
    if radius <= 0.0:
        raise DegenerateArcError("degenerate arc: zero radius")

    unit_normal = normal / np.sqrt(normal_sq)
    e1 = radial / radius
    e2 = _cross3(unit_normal, e1)

    theta_via = _wrapped_angle(b - center, e1, e2)
    theta_end = _wrapped_angle(c - center, e1, e2)
    if theta_end <= 0.0:
        raise DegenerateArcError(
            "arc end point coincides with its start point; "
            "model a full circle as two arcs"
        )

    # The via point selects which of the two sweeps is meant.  If it lies
    # before the end point going counter-clockwise, the arc runs
    # counter-clockwise; otherwise it runs the other way round.
    sweep = theta_end if theta_via < theta_end else theta_end - 2.0 * np.pi

    return ArcFrame(
        center=center,
        radius=radius,
        e1=e1,
        e2=e2,
        normal=unit_normal,
        sweep=float(sweep),
    )


def _wrapped_angle(
    radial: np.ndarray, e1: np.ndarray, e2: np.ndarray
) -> float:
    """Angle of a radial vector in the circle plane, wrapped into [0, 2*pi)."""

    angle = float(np.arctan2(radial @ e2, radial @ e1))
    if angle < 0.0:
        angle += 2.0 * np.pi
    return angle


def sample_straight(
    start: np.ndarray, end: np.ndarray, t: np.ndarray
) -> np.ndarray:
    """Sample a straight line at parameters ``t`` in ``[0, 1]``."""

    t_column = np.asarray(t, dtype=float).reshape(-1, 1)
    return start + t_column * (end - start)


def sample_arc(frame: ArcFrame, t: np.ndarray) -> np.ndarray:
    """Sample an arc at parameters ``t`` in ``[0, 1]``.

    Uniform ``t`` gives uniform angle and therefore uniform arc length.
    """

    angle = np.asarray(t, dtype=float).reshape(-1, 1) * frame.sweep
    return frame.center + frame.radius * (
        np.cos(angle) * frame.e1 + np.sin(angle) * frame.e2
    )


def straight_tangent(
    start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    """Unit tangent of a straight line, constant along its length."""

    direction = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm <= 0.0:
        raise ValueError("cannot take the tangent of a zero-length line")
    return direction / norm


def arc_tangent(frame: ArcFrame, t: float) -> np.ndarray:
    """Unit tangent of an arc at parameter ``t``."""

    angle = float(t) * frame.sweep
    tangent = frame.sweep * (
        -np.sin(angle) * frame.e1 + np.cos(angle) * frame.e2
    )
    norm = float(np.linalg.norm(tangent))
    if norm <= 0.0:
        raise ValueError("cannot take the tangent of a zero-sweep arc")
    return tangent / norm


def sample_spline(control_points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Sample a Bezier spline using stable de Casteljau interpolation."""

    points = np.asarray(control_points, dtype=float)
    parameters = np.asarray(t, dtype=float).reshape(-1)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("a spline needs at least two finite 3D control points")
    result = np.empty((len(parameters), 3), dtype=float)
    # Vectorize within bounded chunks. A single broadcast over a very large
    # batch would require O(samples * control_points) live storage plus
    # similarly sized temporaries, which is hostile to mesher-scale calls.
    maximum_work_values = 262_144
    chunk_size = max(
        1,
        min(
            len(parameters),
            maximum_work_values // max(1, len(points) * 3),
        ),
    )
    for start in range(0, len(parameters), chunk_size):
        stop = min(len(parameters), start + chunk_size)
        selected = parameters[start:stop]
        work = np.broadcast_to(
            points[None, :, :], (len(selected), len(points), 3)
        ).copy()
        weights = selected[:, None, None]
        for level in range(1, len(points)):
            width = len(points) - level
            work[:, :width, :] = (
                (1.0 - weights) * work[:, :width, :]
                + weights * work[:, 1 : width + 1, :]
            )
        result[start:stop] = work[:, 0, :]
    return result


def spline_tangent(control_points: np.ndarray, t: float) -> np.ndarray:
    """Unit tangent of a Bezier spline."""

    points = np.asarray(control_points, dtype=float)
    derivative = (len(points) - 1) * (points[1:] - points[:-1])
    tangent = (
        derivative[0]
        if len(derivative) == 1
        else sample_spline(derivative, np.array([float(t)]))[0]
    )
    length = float(np.linalg.norm(tangent))
    if length <= 0.0:
        raise ValueError("cannot take the tangent of a degenerate spline")
    return tangent / length


# Asked of every face: kept here so that ``in_plane_curves`` is loaded only for faces that need it (decision 168(b)).
def has_in_plane_curves(model, face) -> bool:
    """A plane face with at least one ``CurveOnSurface`` edge."""
    from .nurbs import CurveOnSurface
    from .surfaces import Plane
    return isinstance(face.surface, Plane) and any(
        isinstance(model.edges[item.edge].curve, CurveOnSurface)
        for loop in (face.loop,) + tuple(face.holes) for item in loop)


def has_certified_boundary(model, face) -> bool:
    """A plane face with ``CurveOnSurface`` edges and otherwise only straight ones: what ``in_plane_curves`` decides."""
    from .nurbs import CurveOnSurface
    return has_in_plane_curves(model, face) and all(
        isinstance(model.edges[item.edge].curve, (Straight, CurveOnSurface))
        for loop in (face.loop,) + tuple(face.holes) for item in loop)
