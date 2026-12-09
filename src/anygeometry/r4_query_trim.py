"""Certified query-side trim membership on cylinder and cone faces (R4 E4).

The default query fallback in ``curved_intersections`` used to decide whether a
root, interval midpoint or trace midpoint lies in a cylinder or cone face by
float ray parity on a sampled uv polygon (17 samples per curved trim edge). The
chord sag of a curved trim, the seam wrap of a projected u and the projection
seed could all change that decision. This module decides it from the world
point instead, with no uv projection:

1. the authored trim certificate (``r4_trim_membership.certificate_for`` and
   ``classify_point``), when the face binds one; else
2. the closed angular loops of the face's stored chart
   (``r4_angular_loop.AngularLoop``), with the world point lifted by interval
   arithmetic; else
3. a typed refusal (``TrimMembershipRefusal``).

States are ``Interior``, ``Exterior`` and ``Boundary`` (within the tolerance of
a trim boundary). Owner decisions 2026-12-09: Boundary is inside the closed
material (A, "edge = inside"); the band is measured to the trim projected onto
the support, not to the authored 3D edges (A, "projected trim": the face
material is a region on the support, as in AngularLoop and MaterialDomain).
"""

from __future__ import annotations

import math
from fractions import Fraction

from .errors import GeometryError
from .exact_predicates import Box, Canonical, _BudgetExhausted, exact
from .r4_trim_membership import TrimMembershipRefusal, certificate_for, classify_point
from .surfaces import Cone, Cylinder


def applies(model, face_id) -> bool:
    return type(model.faces[face_id].surface) in (Cylinder, Cone)


class QueryTrim:
    """Per-query binding of one face; the binding is computed at most once."""

    __slots__ = ("model", "face_id", "_bound", "_certificate", "_loops", "_refusal")

    def __init__(self, model, face_id):
        self.model, self.face_id = model, face_id
        self._bound = False
        self._certificate = self._loops = self._refusal = None

    def _bind(self):
        if self._bound:
            return
        self._bound = True
        reasons = []
        try:
            self._certificate = certificate_for(self.model, self.face_id, material_holes=True)
        except TrimMembershipRefusal as error:
            reasons.append(f"{error.predicate}: {error.reason}")
        if self._certificate is not None:
            return
        try:
            self._loops = _angular_loops(self.model, self.face_id)
        except TrimMembershipRefusal as error:
            reasons.append(f"{error.predicate}: {error.reason}")
        except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
            reasons.append(f"angular_loop_binding: {error}")
        if self._loops is None:
            self._refusal = TrimMembershipRefusal(self.face_id, "query_trim", "; ".join(reasons) or "no binding")

    def state(self, point, tolerance):
        """Certified state of the world ``point`` (three floats) or a TrimMembershipRefusal.

        Refuses where the point is certainly in the closed material but
        Interior and Boundary cannot be told apart (see ``contains``).
        """
        state, decided = self.verdict(point, tolerance)
        if not decided:
            raise TrimMembershipRefusal(self.face_id, "query_trim_offset",
                                        "Interior and Boundary are undecided within the support offset")
        return state

    def contains(self, point, tolerance):
        """Certified closed-material membership (Boundary is inside, owner decision 2026-12-09)."""
        return self.verdict(point, tolerance)[0] != "Exterior"

    def contains_trace(self, point, tolerance):
        """Closed-material membership of the radial projection S of a world ``point``.

        Used for a trace chord midpoint, which lies off the support by the
        chord sag: the witness is S itself (the support point at the point's
        angle and height, on its side of a collapsed apex), built exactly as a
        rational box, never by a float inversion or a uv average. A point with
        no unique radial projection (on the axis) is refused.
        """
        try:
            return self._contains_trace(point, tolerance)
        except TrimMembershipRefusal:
            raise
        except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
            raise TrimMembershipRefusal(self.face_id, "query_trim_witness", str(error)) from error

    def _contains_trace(self, point, tolerance):
        from .r4_angular_loop import _radii
        from .r4_default_ordering import StoredChart
        from .r4_trim_membership import _linear, _local_point

        self._bind()
        if self._refusal is not None:
            raise self._refusal
        support = self.model.faces[self.face_id].surface
        chart = self._loops[0] if self._loops is not None else StoredChart.bind(self.face_id, support)
        boxes = tuple(Box(exact(float(x)), exact(float(x))) for x in point)
        local = _local_point(chart, boxes)
        if any(box.lo != box.hi for box in local):
            chart.refuse("query_trim_witness", "trace witness has no exact local coordinates")
        x, y, z = (box.lo for box in local)
        if x == 0 and y == 0:
            chart.refuse("query_trim_witness", "trace witness on the axis has no unique radial projection")
        if self._certificate is None:
            # The angular loops classify the patch point at the lifted angle
            # and height: S itself, with no offset.
            from .r4_angular_loop import _beyond_apex, _lift

            engine = Canonical(1)
            try:
                uv = _beyond_apex(engine, chart, _lift(engine, chart, local))
            except _BudgetExhausted:
                chart.refuse("angular_loop_station", "trace witness has no unique angular lift")
            _outer_chart, outer, holes = self._loops
            return _combine(outer, holes, uv, exact(tolerance)) != "Exterior"
        r0, r1 = _radii(support)
        radius = abs(r0 + (r1 - r0) * z / chart.height)
        rho_lo, rho_hi = _sqrt_bounds(x * x + y * y)
        scale = Box(radius / rho_hi, radius / rho_lo)
        local_s = (_scaled(x, scale), _scaled(y, scale), Box(z, z))
        radial, transverse, axis = _frame_columns(chart, all_columns=True)
        world = []
        for i in range(3):
            # P - origin = x radial + y transverse + z axis (stored frame columns).
            part = _linear(local_s, (radial[i], transverse[i], axis[i]))
            world.append(Box(chart.origin[i] + part.lo, chart.origin[i] + part.hi))
        return classify_point(self._certificate, tuple(world), tolerance).state != "Exterior"

    def verdict(self, point, tolerance):
        """(state, decided): decided False means certainly in the closed material,
        Interior or Boundary undecided. Refusals are TrimMembershipRefusal."""
        try:
            return self._verdict(point, tolerance)
        except TrimMembershipRefusal:
            raise
        except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
            raise TrimMembershipRefusal(self.face_id, "query_trim", str(error)) from error

    def _verdict(self, point, tolerance):
        """(state, decided); decided False means certainly inside, Interior or Boundary."""
        self._bind()
        if self._refusal is not None:
            raise self._refusal
        if self._certificate is not None:
            return classify_point(self._certificate, tuple(float(x) for x in point), tolerance).state, True
        chart, outer, holes = self._loops
        tolerance = exact(tolerance)
        uv, offset = _lift_point(chart, point)
        # The loops classify the patch point S at the lifted chart coordinates
        # against the trim projected onto the support (owner decision: the band
        # is measured to the projected trim); the query point P is
        # |P - S| <= offset from it. Interior/Exterior with
        # the band widened by the offset, or Boundary with it narrowed, hold
        # for P itself (closed material, owner decision 2026-12-09).
        wide = _combine(outer, holes, uv, tolerance + offset)
        if wide != "Boundary" or offset == 0:
            return wide, True
        if tolerance < offset:
            raise TrimMembershipRefusal(self.face_id, "query_trim_offset",
                                        "query point lies farther from the support than the boundary band")
        narrow = _combine(outer, holes, uv, tolerance - offset)
        if narrow == "Exterior":
            raise TrimMembershipRefusal(self.face_id, "query_trim_offset",
                                        "support offset leaves the boundary band undecided")
        # Narrow Interior: S is inside, so P is in the closed material, but
        # |P - boundary| may lie on either side of the tolerance.
        return narrow, narrow == "Boundary"


def _combine(outer, holes, uv, band):
    states = [outer.classify(uv, band)] + [hole.classify(uv, band) for hole in holes]
    if states[0] == "Exterior" or any(state == "Interior" for state in states[1:]):
        return "Exterior"
    if any(state == "Boundary" for state in states):
        return "Boundary"
    return "Interior"


def _angular_loops(model, face_id):
    from . import r4_angular_loop
    from .material_arrangement import MaterialDomain

    face = model.faces[face_id]
    if face.parameterization is not None and face.parameterization is not face.surface:
        raise TrimMembershipRefusal(face_id, "query_trim", "separate face parameterization has no angular chart")
    for loop in (face.loop, *face.holes):
        if any(model.oriented_end_vertex(a) != model.oriented_start_vertex(b)
               for a, b in zip(loop, loop[1:] + loop[:1], strict=True)):
            raise TrimMembershipRefusal(face_id, "angular_loop_closure", "authored boundary does not close by vertex identity")
    domain = MaterialDomain.from_model(model, face_id)
    if domain.support is not face.surface:
        raise TrimMembershipRefusal(face_id, "query_trim", "material domain does not bind the authored support")
    chart = domain._stored_angular_chart()  # noqa: SLF001
    outer, *holes = (r4_angular_loop.AngularLoop.bind(chart, loop) for loop in domain.boundaries)
    return chart, outer, tuple(holes)


def _lift_point(chart, point):
    """Chart coordinates of the patch point S at the query point's angle and
    height, and an exact upper bound of the world distance |P - S|."""
    from .r4_angular_loop import _beyond_apex, _lift, _radii
    from .r4_trim_membership import _local_point

    engine = Canonical(1)
    boxes = tuple(Box(exact(float(x)), exact(float(x))) for x in point)
    local = _local_point(chart, boxes)
    try:
        uv = _beyond_apex(engine, chart, _lift(engine, chart, local))
    except _BudgetExhausted:
        chart.refuse("angular_loop_station", "query point has no unique angular lift")
    return uv, _offset_bound(chart, local, _radii(chart.support))


def _offset_bound(chart, local, radii):
    # In stored local coordinates P = (rho cos t, rho sin t, z) and
    # S = (|r(z)| cos t, |r(z)| sin t, z). The stored frame F maps
    # local to world: |F (c, s, 0)|^2 <= max(a.a, b.b) + |a.b| for the
    # radial and transverse columns a, b, so |P - S| <= |rho - r(z)| * k.
    x, y, z = local
    if any(box.lo != box.hi for box in local):
        chart.refuse("query_trim_offset", "query point has no exact local coordinates")
    x, y, z = x.lo, y.lo, z.lo
    r0, r1 = radii
    radius = r0 + (r1 - r0) * z / chart.height
    squared = x * x + y * y
    rho_lo, rho_hi = _sqrt_bounds(squared)
    # Beyond a collapsed apex (r(z) < 0) _beyond_apex turns the lift by pi, so
    # S lies on P's side of the axis at |r(z)|.
    radius = abs(radius)
    gap = max(abs(rho_lo - radius), abs(rho_hi - radius))
    a, b = _frame_columns(chart)
    dot = lambda p, q: sum((i * j for i, j in zip(p, q, strict=True)), Fraction(0))
    k_squared = max(dot(a, a), dot(b, b)) + abs(dot(a, b))
    return _sqrt_bounds(gap * gap * k_squared)[1]


def _frame_columns(chart, *, all_columns=False):
    from .r4_angular_patch import certified_support_patch_frame

    frame, _inverse = certified_support_patch_frame(chart.support, entities=(chart.face_id,))
    return tuple(frame) if all_columns else (frame[0], frame[1])


def _scaled(value, scale):
    ends = sorted((value * scale.lo, value * scale.hi))
    return Box(ends[0], ends[1])


def _sqrt_bounds(value):
    """Exact rationals lo, hi with lo*lo <= value <= hi*hi, hi - lo about 2^-60 relative."""
    value = Fraction(value)
    if value <= 0:
        return Fraction(0), Fraction(0)
    product = value.numerator * value.denominator
    shift = max(0, (122 - product.bit_length()) // 2 + 1)
    root = math.isqrt(product << (2 * shift))
    scale = value.denominator << shift
    return Fraction(root, scale), Fraction(root + 1, scale)


def radial_deviation_bound(model, edge_id, support):
    """Exact upper bound of |rho - R| over a whole Arc or Straight edge on a Cylinder.

    rho is the world distance from the support axis. None where no bound is
    available (another curve type or support). Used to make the curve-on-
    support interval branch's trim events complete for the projected trim.
    """
    from .curves import Arc, Straight

    if type(support) is not Cylinder:
        return None
    edge = model.edges[edge_id]
    origin = tuple(exact(float(v)) for v in support.origin)
    axis = tuple(exact(float(v)) for v in support.axis)
    axis_sq = _dot(axis, axis)
    radius = exact(float(support.radius))
    if axis_sq == 0 or radius <= 0:
        return None

    def radial_sq(vector):
        along = _dot(vector, axis)
        return _dot(vector, vector) - along * along / axis_sq

    if type(edge.curve) is Straight:
        p0, p1 = (tuple(exact(float(v)) - o for v, o in zip(model.vertex_position(vertex), origin, strict=True))
                  for vertex in (edge.start, edge.end))
        d = tuple(q - p for p, q in zip(p0, p1, strict=True))
        a, b, c = radial_sq(d), 2 * (_dot(p0, d) - _dot(p0, axis) * _dot(d, axis) / axis_sq), radial_sq(p0)
        values = [c, a + b + c]
        if a > 0 and 0 < -b / (2 * a) < 1:
            t = -b / (2 * a)
            values.append(a * t * t + b * t + c)
        low, high = min(values), max(values)
    elif type(edge.curve) is Arc:
        from .curved_intersections import _exact_circumcircle

        points = tuple(model.vertex_position(v) for v in (edge.start, edge.curve.via_vertex, edge.end))
        circle = _exact_circumcircle(points)
        if circle is None:
            return None
        center, _radial, circle_sq, normal, normal_sq = circle
        offset_sq = radial_sq(tuple(c - o for c, o in zip(center, origin, strict=True)))
        tilt_sq = _dot(normal, axis) ** 2 / (normal_sq * axis_sq)   # (n.a)^2 for unit n, a
        offset = _sqrt_bounds(max(offset_sq, Fraction(0)))[1]
        circle_hi = _sqrt_bounds(circle_sq)[1]
        reach_lo = _sqrt_bounds(circle_sq * tilt_sq)[0]
        rho_lo, rho_hi = max(Fraction(0), reach_lo - offset), circle_hi + offset
        return max(rho_hi - radius, radius - rho_lo, Fraction(0))
    else:
        return None
    rho_lo, rho_hi = _sqrt_bounds(max(low, Fraction(0)))[0], _sqrt_bounds(max(high, Fraction(0)))[1]
    return max(rho_hi - radius, radius - rho_lo, Fraction(0))


def _dot(first, second):
    return sum((a * b for a, b in zip(first, second, strict=True)), Fraction(0))
