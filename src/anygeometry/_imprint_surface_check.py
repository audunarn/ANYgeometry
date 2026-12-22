"""Refuse an applied intersection whose quadric edge computes points off its supports (owner decision 220).

``QuadricIntersectionCurve.evaluate`` can lose precision next to a fold end. The edge is evaluated as consumers
evaluate it, and a computed point is judged off a support only when the exact quadric has no point within the
model's surface residual tolerance of it, widened by a few floats of the point itself. That is decided in integer
arithmetic, so no coefficient or coordinate size changes the answer. It is a sample and a one-sided test: it does
not show that an accepted edge is right, and a point displaced along the curve can still lie on both surfaces.
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction

import numpy as np

from .errors import GeometryError
from .quadric_algebra import RuledSupport, _inverse3
from .quadric_curves import IDENTITY, QuadricIntersectionCurve

# Both ends of the chart as close as floats allow, where rounding next to a fold grows, and the interior.
_SAMPLE = (0.0, 5e-324, 8e-323, 1e-300, 1e-15, 1e-12, 1e-9, 0.25, 0.5, 0.75,
           1 - 1e-9, 1 - 1e-12, 1 - 1e-15, 1 - 2.0**-52, 1 - 2.0**-53, 1.0)
_INTERIOR = tuple(_SAMPLE.index(t) for t in (0.25, 0.5, 0.75))
# A correct point stored in floats is off by the spacing of its coordinates.
_ROUNDING_ULPS = 4


def quadric_edges(model):
    """``{edge id: (curve, start, end)}`` of the model's quadric edges, taken before an application."""
    return {identifier: (edge.curve, edge.start, edge.end) for identifier, edge in model.edges.items()
            if type(edge.curve) is QuadricIntersectionCurve}


def require_new_edges_on_supports(model, before, check):
    """Raise unless every quadric edge new or changed since ``before`` computes its points on both supports."""
    for identifier, record in sorted(quadric_edges(model).items()):
        if before.get(identifier) != record:
            check()
            _require_on_supports(model, identifier, record[0])


def _require_on_supports(model, identifier, curve):
    with np.errstate(all="ignore"):
        # Both evaluation paths: consumers sample arrays, the arrangement asks single parameters.
        computed = [*curve.evaluate(np.array(_SAMPLE)), *(curve.evaluate(t) for t in _SAMPLE)]
    points = [tuple(float(value) for value in point) for point in computed]
    parameters = _SAMPLE + _SAMPLE
    for parameter, point in zip(parameters, points):
        if not all(map(math.isfinite, point)):
            _refuse(identifier, f"the point at parameter {parameter!r} is not finite")
    # The size the tolerance follows comes from the vertices and interior points, never from ``bounds()``.
    edge = model.edges[identifier]
    corners = [tuple(float(value) for value in model.vertex_position(v)) for v in (edge.start, edge.end)]
    corners += [points[index] for index in _INTERIOR]
    size = math.hypot(*(max(axis) - min(axis) for axis in zip(*corners)))
    tolerance = model.tolerance.effective_surface_residual(min(size, sys.float_info.max))
    forms = [_integer_form(form, curve.transform)
             for form in (_first_form(curve.first), curve.second.exact_relative((0., 0., 0.)))]
    checked = set()
    for parameter, point in zip(parameters, points):
        if point in checked:
            continue
        checked.add(point)
        if any(_provably_off(form, point, min(tolerance, sys.float_info.max)) for form in forms):
            _refuse(identifier, f"at parameter {parameter!r} the point is more than {tolerance:.3g} from one of them")


def _first_form(support):
    """Exact ``(M, l, c)`` of the ruled surface the curve is built on.

    A cylinder or cone is read in its stored frame, ``origin + s axis + (radius + slope s)(cos t e1 + sin t e2)``:
    the stored axis and directions need not be exactly orthonormal, and ``quadric()`` assumes a unit axis.
    """
    from .r4_legacy_member_support import _symmetric_form
    if type(support) is not RuledSupport:
        return support.quadric().exact_relative((0., 0., 0.))       # an ellipse's quadric is exact in its frame
    columns = (support.radial_direction, support.circumferential_direction, support.axis)
    first, second, axial = _inverse3(tuple(tuple(Fraction(column[i]) for column in columns) for i in range(3)))
    radius, slope = Fraction(support.radius), Fraction(support.slope)
    matrix = tuple(tuple(first[i] * first[j] + second[i] * second[j] - slope * slope * axial[i] * axial[j]
                         for j in range(3)) for i in range(3))
    linear = tuple(-radius * slope * axial[i] for i in range(3))
    return _symmetric_form((matrix, linear, -radius * radius), tuple(-Fraction(value) for value in support.origin))


def _integer_form(form, transform):
    """Integers ``(M, l, c)``: a positive multiple of the world quadric ``x.M.x + 2 l.x + c = 0`` of ``form``."""
    from .r4_legacy_member_support import _symmetric_form
    matrix, linear, constant = _symmetric_form(form)
    if transform != IDENTITY:
        # World points are ``A r + t``, so the quadric of ``r`` is read at ``r = B x + s``.
        inverse = _inverse3(tuple(tuple(Fraction(value) for value in row[:3]) for row in transform[:3]))
        shift = tuple(-sum(inverse[i][j] * Fraction(transform[j][3]) for j in range(3)) for i in range(3))
        moved = tuple(sum(matrix[i][j] * shift[j] for j in range(3)) + linear[i] for i in range(3))
        constant += sum(shift[i] * (moved[i] + linear[i]) for i in range(3))
        linear = tuple(sum(inverse[j][i] * moved[j] for j in range(3)) for i in range(3))
        matrix = tuple(tuple(sum(inverse[a][i] * matrix[a][b] * inverse[b][j] for a in range(3) for b in range(3))
                             for j in range(3)) for i in range(3))
    values = [*(value for row in matrix for value in row), *linear, constant]
    scale = math.lcm(*(value.denominator for value in values))
    values = [value.numerator * (scale // value.denominator) for value in values]
    return (values[0:3], values[3:6], values[6:9]), values[9:12], values[12]


def _integers(floats):
    """``(numerators, denominator)``: the floats exactly, over one power of two."""
    ratios = [value.as_integer_ratio() for value in floats]
    scale = max(denominator for _numerator, denominator in ratios)
    return [numerator * (scale // denominator) for numerator, denominator in ratios], scale


def _provably_off(form, point, tolerance):
    """True only when the quadric has no point in the box of ``tolerance`` and a few floats about ``point``.

    Taylor's expansion of a quadric ends at the second order, ``Q(p + h) = Q(p) + g.h + h.M.h``, so ``Q`` cannot
    vanish while ``|Q(p)| > sum |g_i| reach_i + sum |M_ij| reach_i reach_j``. The reach is added exactly: in
    floats the small part is lost, or the sum overflows.
    """
    matrix, linear, constant = form
    x, w = _integers(point)
    (least, *floats), v = _integers((tolerance, *map(math.ulp, point)))
    h = [least + _ROUNDING_ULPS * value for value in floats]
    half = [sum(matrix[i][j] * x[j] for j in range(3)) + linear[i] * w for i in range(3)]       # M p + l
    value = sum(x[i] * (half[i] + linear[i] * w) for i in range(3)) + constant * w * w
    first = sum(2 * abs(half[i]) * h[i] for i in range(3))
    second = sum(abs(matrix[i][j]) * h[i] * h[j] for i in range(3) for j in range(3))
    return abs(value) * v * v > first * w * v + second * w * w


def _refuse(identifier, detail):
    raise GeometryError(f"edge {identifier}: computed points of its intersection curve do not lie on both support "
                        f"surfaces; {detail}. The curve loses precision there (rounding next to a fold), so the "
                        "application is refused")
