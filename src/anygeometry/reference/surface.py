"""Reference of the compiled ``bspline_surface_evaluate`` kernel: tensor-product B-spline/NURBS surface points and chart derivatives.

The raw interface of ``native/_core.cpp`` (formulas in ``native/include/surface.hpp``) and the single Python source of the
math of ``NurbsSurface.evaluate_many``, ``derivatives_many`` and ``second_derivatives_many``, with the same checks before
anything is written.

``degree_u``, ``degree_v``: 1..15. ``knots_u``, ``knots_v``: clamped knot vectors of ``n + degree + 1`` values.
``controls``: ``(nu, nv, 3)``. ``weights``: ``(nu, nv)`` positive (scaled by the caller), or empty for weight 1.
``uv``: ``(m, 2)`` parameters already mapped from the chart onto the knot domains. ``ranges``: ``(u0, u1, v0, v1)``, the chart's
images of 0 and 1 (signed; the larger end of each is where the inward span applies). ``order``: 0..2.
``out``: ``(m, order + 1, 3)``: order 0 gives ``S``, order 1 ``(S_u, S_v)``, order 2 ``(S_uu, S_uv, S_vv)``, derivatives with
respect to the chart (multiplied by the signed chart scales). Order 0 uses the right-hand span of every parameter; orders 1
and 2 use the span to the left at the upper end of the chart.
"""
from __future__ import annotations

import operator

import numpy as np

from . import bspline as _bspline
from ._buffers import double_buffer as _buffer

MAX_DEGREE = 15


def inward_spans(degree: int, knots: np.ndarray, count: int, s: np.ndarray, top: float) -> np.ndarray:
    """Knot spans for one-sided derivatives inside the chart whose upper parameter is ``top``.

    ``find_spans`` takes the span to the right of a knot; at the chart's upper end that span lies outside a trimmed chart, so
    there the span to the left (ending at ``s``) is used.
    """
    spans = _bspline.find_spans(degree, knots, count, s)
    at_top = (s == top) & (knots[spans] == s)
    if np.any(at_top):
        left = np.searchsorted(knots, s, side="left") - 1
        spans = np.where(at_top, np.maximum(left, degree), spans)
    return spans


def checked_orders(degree_u, degree_v, order):
    """``(degree_u, degree_v, order)`` as integers: ``operator.index`` (a float raises ``TypeError``), then the supported bounds."""
    p, q, order = (operator.index(value) for value in (degree_u, degree_v, order))
    if not (1 <= p <= MAX_DEGREE and 1 <= q <= MAX_DEGREE and 0 <= order <= 2):
        raise ValueError("bspline_surface_evaluate: unsupported degree or order")
    return p, q, order


def _check_knots(degree, knots, count):
    problem = None
    if not np.all(np.isfinite(knots)):
        problem = "knots must be finite"
    elif np.any(np.diff(knots) < 0):
        problem = "knots must be non-decreasing"
    else:
        lower, upper = knots[degree], knots[count]
        if not (np.all(knots[: degree + 1] == lower) and np.all(knots[count:] == upper)):
            problem = "knots must be clamped: each end value repeated degree + 1 times"
        elif not lower < upper or knots[degree + 1] == lower or knots[count - 1] == upper:
            problem = "knots must be clamped with a non-empty domain and end multiplicity degree + 1"
        else:
            interior = knots[degree + 1: count]
            if interior.size:
                _, multiplicity = np.unique(interior, return_counts=True)
                if int(multiplicity.max()) > degree:
                    problem = "interior knot multiplicity must not exceed the degree"
    if problem is not None:
        raise ValueError(f"bspline_surface_evaluate: {problem}")


def _local(array, rows, cols):
    return array[rows[:, :, None], cols[:, None, :]]


def _evaluate(p, q, knots_u, knots_v, points, weights, u, v, ranges, order):
    """Result array ``(m, order + 1, 3)``; the formulas of the old NurbsSurface paths, moved here unchanged."""
    count_u, count_v = points.shape[:2]
    if weights.size == 0:
        weights = np.full((count_u, count_v), 0.5)       # the weight 1 of a polynomial surface, scaled as the others
    scale_u, scale_v = ranges[1] - ranges[0], ranges[3] - ranges[2]
    if order == 0:
        spans_u = _bspline.find_spans(p, knots_u, count_u, u)
        spans_v = _bspline.find_spans(q, knots_v, count_v, v)
        basis_u = _bspline.basis_derivatives(p, knots_u, spans_u, u, 0)[:, 0, :]
        basis_v = _bspline.basis_derivatives(q, knots_v, spans_v, v, 0)[:, 0, :]
        homogeneous = np.concatenate((points * weights[..., None], weights[..., None]), axis=-1)
        rows = spans_u[:, None] - p + np.arange(p + 1)[None, :]
        cols = spans_v[:, None] - q + np.arange(q + 1)[None, :]
        values = np.einsum("mi,mj,mijd->md", basis_u, basis_v, _local(homogeneous, rows, cols))
        return (values[:, :3] / values[:, 3:])[:, None, :]
    spans_u = inward_spans(p, knots_u, count_u, u, max(ranges[0], ranges[1]))
    spans_v = inward_spans(q, knots_v, count_v, v, max(ranges[2], ranges[3]))
    nu = _bspline.basis_derivatives(p, knots_u, spans_u, u, order)
    nv = _bspline.basis_derivatives(q, knots_v, spans_v, v, order)
    rows = spans_u[:, None] - p + np.arange(p + 1)[None, :]
    cols = spans_v[:, None] - q + np.arange(q + 1)[None, :]
    local_points = _local(points, rows, cols)                                  # (m, p+1, q+1, 3)
    local_weights = _local(weights, rows, cols)                                # (m, p+1, q+1)

    def weight(a, b):
        return np.einsum("mi,mj,mij->m", nu[:, a], nv[:, b], local_weights)

    def moment(a, b, vectors):
        return np.einsum("mi,mj,mij,mijd->md", nu[:, a], nv[:, b], local_weights, vectors)

    # Frame anchored at the first active control: offsets are small differences, so a translated surface has the same
    # derivatives and a constant net gives exact zeros.
    w = weight(0, 0)
    anchor = local_points[:, 0, 0, :]
    delta = local_points - anchor[:, None, None, :]
    offset = moment(0, 0, delta) / w[:, None]
    differences = delta - offset[:, None, None, :]
    s_u = moment(1, 0, differences) / w[:, None]
    s_v = moment(0, 1, differences) / w[:, None]
    result = np.empty((len(u), order + 1, 3))
    if order == 1:
        s_u *= scale_u
        s_v *= scale_v
        result[:, 0, :], result[:, 1, :] = s_u, s_v
        return result
    w_u, w_v = weight(1, 0), weight(0, 1)
    s_uu = (moment(2, 0, differences) - 2 * w_u[:, None] * s_u) / w[:, None]
    s_uv = (moment(1, 1, differences) - w_u[:, None] * s_v - w_v[:, None] * s_u) / w[:, None]
    s_vv = (moment(0, 2, differences) - 2 * w_v[:, None] * s_v) / w[:, None]
    result[:, 0, :] = s_uu * (scale_u * scale_u)
    result[:, 1, :] = s_uv * (scale_u * scale_v)
    result[:, 2, :] = s_vv * (scale_v * scale_v)
    return result


def bspline_surface_evaluate(degree_u, degree_v, knots_u, knots_v, controls, weights, uv, ranges, order, out):
    buffers = (_buffer(knots_u, "knots_u"), _buffer(knots_v, "knots_v"), _buffer(controls, "controls"),
               _buffer(weights, "weights"), _buffer(uv, "uv"), _buffer(ranges, "ranges"))
    out = _buffer(out, "out", writable=True)
    knots_u, knots_v, controls, weights, uv, ranges = buffers
    p, q, order = checked_orders(degree_u, degree_v, order)
    if (controls.ndim != 3 or controls.shape[2] != 3 or knots_u.ndim != 1 or knots_v.ndim != 1 or uv.ndim != 2
            or uv.shape[1] != 2 or ranges.shape != (4,) or out.ndim != 3):
        raise ValueError("bspline_surface_evaluate: inconsistent buffer shapes")
    count_u, count_v, m = controls.shape[0], controls.shape[1], uv.shape[0]
    if (count_u < p + 1 or count_v < q + 1 or knots_u.size != count_u + p + 1 or knots_v.size != count_v + q + 1
            or out.shape != (m, order + 1, 3)
            or weights.shape not in ((0,), (count_u, count_v))):
        raise ValueError("bspline_surface_evaluate: inconsistent buffer shapes")
    if any(np.shares_memory(out, other) for other in buffers):
        raise ValueError("bspline_surface_evaluate: out must not overlap an input")
    _check_knots(p, knots_u, count_u)
    _check_knots(q, knots_v, count_v)
    lower_u, upper_u, lower_v, upper_v = knots_u[p], knots_u[count_u], knots_v[q], knots_v[count_v]
    if not (np.all((ranges[:2] >= lower_u) & (ranges[:2] <= upper_u))
            and np.all((ranges[2:] >= lower_v) & (ranges[2:] <= upper_v))):
        raise ValueError("bspline_surface_evaluate: chart range outside the knot domain")
    if not (ranges[0] != ranges[1] and ranges[2] != ranges[3]):
        raise ValueError("bspline_surface_evaluate: chart range must have distinct endpoints")
    u, v = uv[:, 0], uv[:, 1]
    if not (np.all((u >= ranges[:2].min()) & (u <= ranges[:2].max()))
            and np.all((v >= ranges[2:].min()) & (v <= ranges[2:].max()))):
        raise ValueError("bspline_surface_evaluate: parameter outside the chart range")
    if not np.all(np.isfinite(controls)):
        raise ValueError("bspline_surface_evaluate: controls must be finite")
    if weights.size and not (np.all(np.isfinite(weights)) and np.all(weights > 0.0)):
        raise ValueError("bspline_surface_evaluate: weights must be positive and finite")
    result = _evaluate(p, q, knots_u, knots_v, controls, weights, u, v, ranges, order)
    if not np.all(np.isfinite(result)):
        raise ValueError("bspline_surface_evaluate: result is not representable in float64")
    out[...] = result
