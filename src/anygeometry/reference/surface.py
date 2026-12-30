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

For very narrow charts, split the chart scales into mantissas and exponents if their product risks underflow.
Recompute rows at risk of basis product underflow using homogeneous de Boor for points and row sums for derivatives.
Ordinary rows retain NumPy's einsum summation order.
"""
from __future__ import annotations

import math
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


_TINY = float(np.finfo(float).tiny)


def _scaled2(value, a, b):
    """``value * a * b`` without losing a representable result to the product ``a * b``.

    A normal finite product is used as before (the old expression, bitwise); a subnormal, zero or overflowing one is replaced by
    mantissas and one power-of-two scaling (sign kept, so reversed axes work). ``ldexp`` rounds again only for a subnormal result.
    """
    a, b = float(a), float(b)
    product = a * b
    if math.isfinite(product) and abs(product) >= _TINY:
        return value * product
    mantissa_a, exponent_a = math.frexp(a)
    mantissa_b, exponent_b = math.frexp(b)
    return np.ldexp(value * (mantissa_a * mantissa_b), exponent_a + exponent_b)


def _underflow_risk(knots_u, spans_u, u, basis_u, knots_v, spans_v, v, basis_v):
    """Rows whose basis values or tensor products may have underflowed (the guard of ``native/include/surface.hpp``).

    Strictly inside a knot span every active basis value is positive, so a zero or subnormal one has underflowed; a product of
    the smallest non-zero values of both directions below the normal range also counts. Ordinary rows are never flagged.
    """
    def scan(knots, spans, s, basis):
        magnitude = np.abs(basis)
        interior = (knots[spans] < s) & (s < knots[spans + 1])
        suspect = interior & np.any(magnitude < _TINY, axis=1)
        return suspect, np.minimum(1.0, np.min(np.where(magnitude > 0.0, magnitude, 1.0), axis=1))

    suspect_u, lowest_u = scan(knots_u, spans_u, u, basis_u)
    suspect_v, lowest_v = scan(knots_v, spans_v, v, basis_v)
    return suspect_u | suspect_v | (lowest_u * lowest_v < _TINY)


def _deboor_points(p, q, knots_u, knots_v, spans_u, spans_v, u, v, local_homogeneous):
    """Rare fallback for order 0: local homogeneous de Boor (u, then v) on ``(w * P, w)``, shape ``(k, 3)``.

    ``local_homogeneous`` is ``(k, p + 1, q + 1, 4)``. Each step is a convex combination, so a large control meets the small
    factors one at a time instead of an underflowed basis product. Both factors are distances to the bounding knots over the same
    width (not ``1 - alpha``), so a small left factor survives ``alpha`` rounding to one. Elementwise only: a row's result does
    not depend on the batch.
    """
    net = np.array(local_homogeneous, dtype=float)
    for r in range(1, p + 1):
        for i in range(p, r - 1, -1):
            left = spans_u - p + i
            lo, hi = knots_u[left], knots_u[left + p - r + 1]
            width = hi - lo
            beta = ((hi - u) / width)[:, None, None]
            alpha = ((u - lo) / width)[:, None, None]
            net[:, i] = beta * net[:, i - 1] + alpha * net[:, i]
    column = net[:, p]                                                          # (k, q + 1, 4)
    for r in range(1, q + 1):
        for j in range(q, r - 1, -1):
            left = spans_v - q + j
            lo, hi = knots_v[left], knots_v[left + q - r + 1]
            width = hi - lo
            beta = ((hi - v) / width)[:, None]
            alpha = ((v - lo) / width)[:, None]
            column[:, j] = beta * column[:, j - 1] + alpha * column[:, j]
    final = column[:, q]
    return final[:, :3] / final[:, 3:]


def _factored_moment(row_u, row_v, weights, vectors):
    """``sum_i row_u_i * sum_j row_v_j * (w_ij * vector_ij)`` with explicit elementwise additions (no ``einsum`` order)."""
    total = 0.0
    for i in range(row_u.shape[1]):
        inner = 0.0
        for j in range(row_v.shape[1]):
            inner = inner + row_v[:, j, None] * (weights[:, i, j, None] * vectors[:, i, j])
        total = total + row_u[:, i, None] * inner
    return total


def _derivatives(order, nu, nv, local_points, local_weights, scale_u, scale_v, factored):
    """Result ``(k, order + 1, 3)`` from the local bases and nets. ``factored`` selects the guarded row-factored sums."""
    if factored:
        ones = np.ones(local_weights.shape + (1,))

        def weight(a, b):
            return _factored_moment(nu[:, a], nv[:, b], local_weights, ones)[:, 0]

        def moment(a, b, vectors):
            return _factored_moment(nu[:, a], nv[:, b], local_weights, vectors)
    else:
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
    result = np.empty((len(w), order + 1, 3))
    if order == 1:
        s_u *= scale_u
        s_v *= scale_v
        result[:, 0, :], result[:, 1, :] = s_u, s_v
        return result
    w_u, w_v = weight(1, 0), weight(0, 1)
    s_uu = (moment(2, 0, differences) - 2 * w_u[:, None] * s_u) / w[:, None]
    s_uv = (moment(1, 1, differences) - w_u[:, None] * s_v - w_v[:, None] * s_u) / w[:, None]
    s_vv = (moment(0, 2, differences) - 2 * w_v[:, None] * s_v) / w[:, None]
    result[:, 0, :] = _scaled2(s_uu, scale_u, scale_u)
    result[:, 1, :] = _scaled2(s_uv, scale_u, scale_v)
    result[:, 2, :] = _scaled2(s_vv, scale_v, scale_v)
    return result


def _evaluate(p, q, knots_u, knots_v, points, weights, u, v, ranges, order):
    """Result array ``(m, order + 1, 3)``: the formulas of the old NurbsSurface paths, plus the guarded underflow paths.

    Raw helper: it assumes the validation of ``bspline_surface_evaluate`` (valid clamped knots, finite controls, positive weights,
    parameters inside the chart). The ordinary path uses ``einsum``, whose summation order is NumPy's choice, so results are
    reproducible per NumPy version only; rows flagged by ``_underflow_risk`` are recomputed with elementwise code whose result does
    not depend on the batch. Ordinary rows are unchanged by the fallback.
    """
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
        local_homogeneous = _local(homogeneous, rows, cols)
        values = np.einsum("mi,mj,mijd->md", basis_u, basis_v, local_homogeneous)
        result = (values[:, :3] / values[:, 3:])[:, None, :]
        risky = np.flatnonzero(_underflow_risk(knots_u, spans_u, u, basis_u, knots_v, spans_v, v, basis_v))
        if risky.size:
            result[risky, 0, :] = _deboor_points(p, q, knots_u, knots_v, spans_u[risky], spans_v[risky], u[risky], v[risky],
                                                 local_homogeneous[risky])
        return result
    spans_u = inward_spans(p, knots_u, count_u, u, max(ranges[0], ranges[1]))
    spans_v = inward_spans(q, knots_v, count_v, v, max(ranges[2], ranges[3]))
    nu = _bspline.basis_derivatives(p, knots_u, spans_u, u, order)
    nv = _bspline.basis_derivatives(q, knots_v, spans_v, v, order)
    rows = spans_u[:, None] - p + np.arange(p + 1)[None, :]
    cols = spans_v[:, None] - q + np.arange(q + 1)[None, :]
    local_points = _local(points, rows, cols)                                  # (m, p+1, q+1, 3)
    local_weights = _local(weights, rows, cols)                                # (m, p+1, q+1)
    result = _derivatives(order, nu, nv, local_points, local_weights, scale_u, scale_v, False)
    risky = np.flatnonzero(_underflow_risk(knots_u, spans_u, u, nu[:, 0, :], knots_v, spans_v, v, nv[:, 0, :]))
    if risky.size:
        result[risky] = _derivatives(order, nu[risky], nv[risky], local_points[risky], local_weights[risky],
                                     scale_u, scale_v, True)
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
