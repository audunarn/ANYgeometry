"""Agreement of a stored angular loop with a finite native sector."""
from __future__ import annotations

from dataclasses import dataclass
from math import pi

from . import r4_cylinder_ordering as order
from .arrangement_geometry import LinePath
from .exact_curves import EllipticArc
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_dot
from .line_ranges import LineRange
from .surfaces import Cylinder
from .r4_default_ordering import StoredChart, _ray_phase
from .r4_trim_membership import _coordinates, _curve_station, _local_point


def _magnitude(box):
    return max(abs(box.lo), abs(box.hi))


def _residual(first, second):
    return sum(_magnitude(order._sub(a, b)) for a, b in zip(first, second, strict=True))


def _vec_at(engine, u, v, angle):
    sine, cosine = order._sincos(engine, angle)
    return (tuple(order._add(order._scale(cosine, a), order._scale(sine, b)) for a, b in zip(u, v, strict=True)),
            tuple(order._sub(order._scale(cosine, b), order._scale(sine, a)) for a, b in zip(u, v, strict=True)))


@dataclass(frozen=True, slots=True)
class NativePartialLoop:
    chart: StoredChart
    start: object
    radii: tuple
    corners: tuple
    metric_error: object
    boundary_error: object
    # Both native rulings have a length enclosure that excludes zero, so ``_segment_squared``
    # cannot exhaust its level; set by ``bind``. Gates the lazy band check in ``contains``.
    rulings_divisible: bool = False

    @property
    def support(self):
        return self.chart.support

    @property
    def face_id(self):
        return self.chart.face_id

    @classmethod
    def bind(cls, chart, loop, stored_corners=None):
        """Bound the closed source loop pointwise against native rims and rulings."""
        support = chart.support
        start = exact(support.start_angle)
        if type(support) is Cylinder:
            r0 = r1 = exact(support.radius)
        else:
            r0, r1 = exact(support.radius_start), exact(support.radius_end)
        radii = r0, r1
        if not 0 < abs(chart.sweep) <= exact(pi):
            chart.refuse("partial_trim_source", "loop needs a native minor sector")
        engine = Canonical(L_MAX)
        zero, height = engine.box(0), engine.box(chart.height)
        cap_angles = start, start+chart.sweep
        corners = tuple((*_vec_at(engine, (r, 0), (0, r), a)[0], z)
                        for r, z in ((r0, zero), (r1, height)) for a in cap_angles)
        a, b, c, d = corners
        template = (((r0, zero, start, chart.sweep),) if r0 else ()) + ((b, d),)
        template += (((r1, height, cap_angles[1], -chart.sweep),) if r1 else ()) + ((c, a),)
        vertices = ((a,) if r0 else ()) + (b,) + ((d,) if r1 else ()) + (c,)
        if len(loop) != len(template) or stored_corners is None:
            chart.refuse("partial_trim_source", "loop needs a closed authored rim and rulings")
        curves = tuple(path.curve for path in loop)
        # Design section 11: a registered reversed copy (an EllipticArc) is measured as its authored curve traversed
        # the other way.
        from .r4_angular_loop import _authored
        authored = tuple(_authored(chart, path) for path in loop)
        if any(type(curve) not in (EllipticArc, LinePath, LineRange) for curve in curves):
            chart.refuse("partial_trim_source", "unsupported curve on nominal angular loop")
        points = tuple(tuple(engine.box(value) for value in _coordinates(p, chart.origin, chart.frame))
                       for p in stored_corners)
        candidates = []
        for direction in (1, -1):
            for offset in range(len(curves)):
                indices = tuple((offset+direction*i) % len(curves) for i in range(len(curves)))
                uses = tuple(authored[i if direction == 1 else (i-1) % len(curves)] for i in indices)
                bounds = tuple(_edge_error(engine, chart, curve, native, direction, reverse)
                               for (curve, reverse), native in zip(uses, template, strict=True))
                if any(value is None for value in bounds):
                    continue
                candidates.append(max(*bounds, *(_residual(points[i], vertex)
                                                 for i, vertex in zip(indices, vertices, strict=True))))
        if not candidates:
            chart.refuse("partial_trim_source", "native rim and ruling order is unproved")
        frame = (support.radial_direction, support.circumferential_direction, support.axis)
        metric_error = max(sum(abs(exact_dot(a, b)-(i == j)) for j, b in enumerate(frame))
                           for i, a in enumerate(frame))
        if metric_error >= 1:
            chart.refuse("partial_trim_source", "angular chart metric has no positive lower bound")
        # Radial projection adds at most twice the transverse displacement
        # and the radius change caused by the axial displacement.
        slope = abs((r1-r0)/chart.height)
        residual = min(candidates)
        if max(1, slope)*residual >= min(radius for radius in radii if radius > 0):
            chart.refuse("partial_trim_source", "rim and ruling transport may cross the azimuth axis")
        if not r0 or not r1:
            apex = (0, 0, 0 if not r0 else chart.height)
            apex_slots = [i for i, value in enumerate(points) if all(
                box.lo == box.hi == coordinate for box, coordinate in zip(value, apex, strict=True))]
            if len(apex_slots) != 1:
                chart.refuse("partial_trim_source", "collapsed corner needs one exact authored apex")
            slot = apex_slots[0]
            for curve, end in ((curves[slot-1], 1), (curves[slot], 0)):
                if type(curve) not in (LinePath, LineRange):
                    chart.refuse("partial_trim_source", "collapsed corner needs straight source rulings")
                world = curve.exact_point(end) if type(curve) is LineRange else (curve.end if end else curve.start)
                if _coordinates(world, chart.origin, chart.frame) != apex:
                    chart.refuse("partial_trim_source", "ruling does not terminate at the authored apex")
        if r0 == r1:
            # Cylinder: x -> r x/|x| in the cross-section has Lipschitz constant r/rho where
            # |x| >= rho, and keeps z. A stored point p within the (L1, hence Euclidean)
            # residual of a native point q on the rim lies at |p_xy| >= r - residual > 0 (checked
            # above), and so does the segment pq, so |proj(p) - q| <= r/(r-residual) |p - q|.
            # This replaces the triangle bound |proj(p) - p| + |p - q| <= 2 |p - q|.
            projection = max(1, r0/(r0-residual))
        else:
            projection = max(2, 1+slope)
        error = 2*projection*residual
        divisible = all(_divisible(_ruling_length_squared(engine, first, second)) for first, second in ((a, c), (b, d)))
        return cls(chart, start, radii, corners, metric_error, error, divisible)

    def contains(self, tolerance, *, uv=None, curve=None, parameter=None, boundary=True):
        chart = self.chart
        tolerance = exact(tolerance)
        error = self.boundary_error
        if not 0 <= error <= tolerance:
            chart.refuse("partial_trim_source", "nominal loop error exceeds the membership band")
        r0, r1 = self.radii
        for level in range(L_MAX+1):
            engine = Canonical(level)
            try:
                if uv is None:
                    point, _ = _curve_station(engine, chart, curve, parameter)
                    x, y, z = _local_point(chart, point)
                    if z.lo == z.hi and any(r == 0 and z.lo == h for r, h in
                                              zip(self.radii, (0, chart.height), strict=True)):
                        return boundary
                    rho = engine.sqrt(order._add(order._square(x), order._square(y)))
                    phase = _ray_phase(engine, (x, y), self.start+chart.sweep/2)
                    u = order._add(engine.box(exact(.5)), order._scale(phase, 1/chart.sweep))
                    v = order._scale(z, 1/chart.height)
                    radius = order._add(engine.box(r0), order._scale(v, r1-r0))
                    x, y = (order._product(value, order._divide(radius, rho)) for value in (x, y))
                else:
                    u, v = (engine.box(exact(value)) for value in uv)
                    if abs((u.lo-exact(.5))*chart.sweep) > exact(pi):
                        chart.refuse("partial_trim_membership", "coordinate lies outside the certified chart lift")
                    z = order._scale(v, chart.height)
                    radius = order._add(engine.box(r0), order._scale(v, r1-r0))
                    sine, cosine = order._sincos(engine, self.start+u.lo*chart.sweep)
                    x, y = order._product(radius, cosine), order._product(radius, sine)
                if radius.lo < 0:
                    end_distance = max(0, -v.hi, v.lo-1)*abs(chart.height)
                    if (1-self.metric_error)*end_distance**2 > (tolerance+error)**2:
                        return False
                    continue
                if uv is not None and self.rulings_divisible:
                    # The verdict below uses only min(hi) for the band and min(lo) for a side; every
                    # distance is exact box arithmetic that cannot raise once both rulings are
                    # divisible (bind). (1+metric_error) > 0 is monotone, so the band verdict holds
                    # as soon as one distance meets it: return it then, nearest native side first;
                    # otherwise the same complete list follows.
                    distances = []
                    for items in self._lazy_boundary_distances(engine, (x, y, z), u, v, radius):
                        distances.extend(items)
                        if any((1+self.metric_error)*value.hi <= (tolerance-error)**2 for value in items):
                            return boundary
                else:
                    distances = self._boundary_distances(engine, (x, y, z), u, radius)
                lower = (1-self.metric_error)*min(value.lo for value in distances)
                upper = (1+self.metric_error)*min(value.hi for value in distances)
                if upper <= (tolerance-error)**2:
                    return boundary
                if lower > (tolerance+error)**2:
                    if any(value.hi < 0 or value.lo > 1 for value in (u, v)):
                        return False
                    if all(0 < value.lo and value.hi < 1 for value in (u, v)):
                        return True
            except _BudgetExhausted:
                continue
        chart.refuse("partial_trim_membership", "stored and nominal boundary verdicts do not agree")

    def _boundary_distances(self, engine, point, u, radius):
        a, b, c, d = self.corners
        squared = [_segment_squared(engine, point, start, end) for start, end in ((a, c), (b, d))]
        for radius_at_cap, ends in zip(self.radii, ((a, b), (c, d)), strict=True):
            cap = order._add(order._square(order._sub(engine.box(radius_at_cap), radius)),
                             order._square(order._sub(ends[0][2], point[2])))
            endpoints = [_squared(engine, point, end) for end in ends]
            if 0 <= u.lo <= u.hi <= 1:
                squared.append(cap)
            elif u.hi < 0 or u.lo > 1:
                squared.extend(endpoints)
            else:
                squared.append(Box(min(cap.lo, *(value.lo for value in endpoints)),
                                   min(value.hi for value in endpoints)))
        return squared

    def _lazy_boundary_distances(self, engine, point, u, v, radius):
        """The items of ``_boundary_distances`` grouped by native side, nearest side (by u, v) first."""
        a, b, c, d = self.corners

        def cap(radius_at_cap, ends):
            value = order._add(order._square(order._sub(engine.box(radius_at_cap), radius)),
                               order._square(order._sub(ends[0][2], point[2])))
            if 0 <= u.lo <= u.hi <= 1:
                return [value]
            endpoints = [_squared(engine, point, end) for end in ends]
            if u.hi < 0 or u.lo > 1:
                return endpoints
            return [Box(min(value.lo, *(item.lo for item in endpoints)), min(item.hi for item in endpoints))]

        sides = ((u.lo, 0, lambda: [_segment_squared(engine, point, a, c)]),
                 (1-u.hi, 1, lambda: [_segment_squared(engine, point, b, d)]),
                 (v.lo, 2, lambda: cap(self.radii[0], (a, b))),
                 (1-v.hi, 3, lambda: cap(self.radii[1], (c, d))))
        for _key, _order, side in sorted(sides, key=lambda entry: entry[:2]):
            yield side()


def _ruling_length_squared(engine, a, b):
    delta = tuple(order._sub(y, x) for x, y in zip(a, b, strict=True))
    return _sum_box(engine, (order._square(x) for x in delta))


def _divisible(box):
    return box.lo > 0 or box.hi < 0


def _edge_error(engine, chart, curve, native, direction, reverse=False):
    """``direction``: the loop's traversal (1, -1) against the native template. ``reverse``: ``curve`` is the
    authored curve of a registered reversed copy (design section 11), measured as its exact reversal: a segment
    with its ends swapped, an arc from ``start + sweep`` over ``-sweep`` (same centre and axes). Only the curve's
    own orientation flips; the loop's traversal ``direction`` is unchanged."""
    if len(native) == 2:
        if type(curve) not in (LinePath, LineRange):
            return None
        ends = (curve.start, curve.end) if type(curve) is LinePath else tuple(curve.exact_point(t) for t in (0, 1))
        local = tuple(tuple(engine.box(x) for x in _coordinates(point, chart.origin, chart.frame)) for point in ends)
        local = local[::-1] if reverse else local
        return max(_residual(a, b) for a, b in zip(local[::direction], native, strict=True))
    # An arc in a loop traversed against the template is not certified here (the caller falls back). Negating the
    # angular derivative as well as the sweep would certify the opposite semicircle; admitting backward loops would
    # be a new route and needs its own slice.
    if type(curve) is not EllipticArc or direction != 1:
        return None
    radius, z, start, sweep = native
    if abs(exact(curve.sweep_angle)) >= 2*exact(pi):
        return None
    center = tuple(engine.box(x) for x in _coordinates(curve.center, chart.origin, chart.frame))
    u, v = (tuple(exact_dot(vector, row) for row in chart.frame) for vector in (curve.u_vector, curve.v_vector))
    angle, span = exact(curve.start_angle), exact(curve.sweep_angle)
    if reverse:
        angle, span = angle+span, -span
    actual = _vec_at(engine, u, v, angle)
    expected = _vec_at(engine, (radius, 0, 0), (0, radius, 0), start)
    return (_residual(center, (engine.box(0), engine.box(0), z))
            + sum(_residual(a, b) for a, b in zip(actual, expected, strict=True))
            + 2*radius*abs(span-sweep))


def _squared(engine, first, second):
    return _sum_box(engine, (order._square(order._sub(a, b)) for a, b in zip(first, second, strict=True)))


def _sum_box(engine, boxes):
    result = engine.box(0)
    for box in boxes:
        result = order._add(result, box)
    return result


def _segment_squared(engine, point, a, b):
    delta = tuple(order._sub(y, x) for x, y in zip(a, b, strict=True))
    offset = tuple(order._sub(y, x) for x, y in zip(a, point, strict=True))
    dot = _sum_box(engine, (order._product(x, y) for x, y in zip(delta, offset, strict=True)))
    length_squared = _sum_box(engine, (order._square(x) for x in delta))
    t = order._divide(dot, length_squared)
    t = Box(max(0, min(1, t.lo)), max(0, min(1, t.hi)))
    projection = tuple(order._add(x, order._product(t, d)) for x, d in zip(a, delta, strict=True))
    return _squared(engine, point, projection)
