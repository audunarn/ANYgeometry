"""Refuse an applied intersection whose quadric edge computes points off its supports (owner decision 220).

``QuadricIntersectionCurve.evaluate`` can lose precision next to a fold end. A point is judged off a support only
when a lower bound of its distance to the stored quadric, less the rounding of that bound and of the point itself,
exceeds the model's surface residual tolerance. This is a sample and a one-sided test: it does not show that an
accepted edge is right, and a point displaced along the curve can still lie on both surfaces.
"""
from __future__ import annotations

import numpy as np

from .errors import GeometryError
from .quadric_curves import IDENTITY, QuadricIntersectionCurve

_UNIT = 2.0**-53
# Both ends of the chart as close as floats allow, where rounding next to a fold grows, and the interior.
_SAMPLE = (0.0, 5e-324, 8e-323, 1e-300, 1e-15, 1e-12, 1e-9, 0.25, 0.5, 0.75,
           1 - 1e-9, 1 - 1e-12, 1 - 1e-15, 1 - 2.0**-52, 1 - 2.0**-53, 1.0)
_INTERIOR = tuple(_SAMPLE.index(t) for t in (0.25, 0.5, 0.75))


def quadric_edges(model):
    """``{edge id: curve}`` of the model's quadric edges, taken before an application to know its new ones."""
    return {identifier: edge.curve for identifier, edge in model.edges.items()
            if type(edge.curve) is QuadricIntersectionCurve}


def require_new_edges_on_supports(model, before, check):
    """Raise unless every quadric edge that is new since ``before`` computes its points on both supports."""
    for identifier, curve in sorted(quadric_edges(model).items()):
        if before.get(identifier) != curve:
            check()
            _require_on_supports(model, identifier, curve)


def _require_on_supports(model, identifier, curve):
    reference = curve if curve.transform == IDENTITY else curve._reference_copy()
    with np.errstate(all="ignore"):
        # Both evaluation paths: consumers sample arrays, the arrangement asks single parameters.
        points = np.vstack([reference.evaluate(np.array(_SAMPLE)), [reference.evaluate(t) for t in _SAMPLE]])
        world, stretch = points, 1.0
        if reference is not curve:
            world = curve._apply_transform(points)
            # A distance in the reference frame shrinks by at most the smallest singular value of the image.
            stretch = float(np.linalg.svd(np.asarray(curve.transform)[:3, :3], compute_uv=False)[-1])
    parameters = _SAMPLE + _SAMPLE
    finite = np.isfinite(world).all(axis=1)
    if not finite.all():
        _refuse(identifier, f"the point at parameter {parameters[int(np.argmin(finite))]!r} is not finite")
    # The size the tolerance follows comes from the vertices and interior points, never from ``bounds()``.
    edge = model.edges[identifier]
    corners = np.vstack([model.vertex_position(edge.start), model.vertex_position(edge.end),
                         world[list(_INTERIOR)]])
    tolerance = model.tolerance.effective_surface_residual(float(np.linalg.norm(np.ptp(corners, axis=0))))
    rounding = 4 * _UNIT * np.linalg.norm(world, axis=1)
    frame = tuple(float(v) for v in points[_INTERIOR[1]])
    for support in (curve.first.quadric(), curve.second):
        with np.errstate(all="ignore"):
            away = stretch * _lower_distance(support, points, frame) - rounding
        if not np.all(away <= tolerance):          # a distance that cannot be bounded refuses too
            worst = int(np.argmax(np.where(np.isnan(away), np.inf, away)))
            _refuse(identifier, f"at parameter {parameters[worst]!r} the point is {away[worst]:.3g} or more from "
                                f"one of them (tolerance {tolerance:.3g})")


def _lower_distance(support, points, frame):
    """A lower bound, per point, of the distance to the quadric ``y.M.y + 2 l.y + c = 0`` taken about ``frame``.

    The coefficients are exact about ``frame``, a point of the edge, so the rounding of the residual stays small
    however far the model is from the world origin. A zero at distance ``d`` needs ``|Q| <= |grad Q| d + |M| d^2``.
    """
    from .r4_legacy_member_support import _support_form
    matrix, linear, constant = _support_form(support, frame)
    m = np.array([[float(v) for v in row] for row in matrix])
    l = np.array([float(v) for v in linear])
    c = float(constant)
    y = points - np.array(frame)
    my = y @ m
    value = np.einsum("ij,ij->i", y, my + 2 * l) + c
    magnitude = np.abs(y) @ np.abs(m)
    rounding = 16 * _UNIT * (np.einsum("ij,ij->i", np.abs(y), magnitude + 2 * np.abs(l)) + abs(c))
    gradient = 2 * (np.linalg.norm(my + l, axis=1) + 16 * _UNIT * np.linalg.norm(magnitude + np.abs(l), axis=1))
    low = np.maximum(np.abs(value) - rounding, 0.0)
    root = gradient + np.sqrt(gradient * gradient + 4 * np.linalg.norm(m) * low)
    return np.where(low == 0, 0.0, 2 * low / root)


def _refuse(identifier, detail):
    raise GeometryError(f"edge {identifier}: computed points of its intersection curve do not lie on both support "
                        f"surfaces; {detail}. The curve loses precision there (rounding next to a fold), so the "
                        "application is refused")
