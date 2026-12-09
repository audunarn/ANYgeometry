"""Certified membership of closed angular paths without an authored trim certificate."""

from dataclasses import dataclass, replace
from fractions import Fraction
from math import tau

from . import r4_cylinder_ordering as interval
from .arrangement_geometry import BezierPath, LinePath
from .branch_curves import BezierQuadricCurve
from .exact_curves import CylinderIntersectionCurve, EllipticArc
from .exact_predicates import Box, Canonical, Outcome, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .line_ranges import LineRange
from .quadric_curves import IDENTITY, QuadricIntersectionCurve
from .r4_angular_patch import require_single_turn
from .r4_native_partial_trim import _squared
from .r4_oblique_cone_section import section_sincos
from .r4_trim_membership import _coordinates, _curve_station, _local_point
from .surfaces import Cylinder


# Operations after which the membership walk continues on a fresh engine.
_RENEW_OPERATIONS = 100_000


def _hull(*points):
    return tuple(Box(min(v.lo for v in values), max(v.hi for v in values))
                 for values in zip(*points, strict=True))


def _midpoint(box):
    return (box.lo+box.hi)/2


def _trig(engine, angle):
    """Lipschitz enclosure valid across trigonometric reduction cuts."""
    middle = _midpoint(angle)
    width = (angle.hi-angle.lo)/2
    return tuple(Box(max(-1, value.lo-width), min(1, value.hi+width))
                 for value in (section_sincos(engine, middle) if middle else (engine.box(0), engine.box(1))))


def _lift(engine, chart, point):
    x, y, z = point
    center = exact(chart.support.start_angle)+chart.sweep/2
    sine, cosine = interval._sincos(engine, center)
    along = interval._add(interval._product(x, cosine), interval._product(y, sine))
    across = interval._sub(interval._product(y, cosine), interval._product(x, sine))
    if along.lo <= 0 and across.lo <= 0 <= across.hi:
        raise _BudgetExhausted()
    phase = engine.atan2(across, along)
    return interval._add(engine.box(Fraction(1, 2)), interval._scale(phase, 1/chart.sweep)), interval._scale(z, 1/chart.height)


def _radial_error(engine, chart, point, rho):
    """World distance bound between chart-local points and the patch points of their lifts."""
    z = point[2]
    r0, r1 = _radii(chart.support)
    radius = interval._add(engine.box(r0), interval._scale(z, (r1-r0)/chart.height))
    if radius.lo < 0:
        raise _BudgetExhausted()            # beyond an apex the patch point is not radial
    residual = engine.sub(rho, radius)
    return max(abs(residual.lo), abs(residual.hi))*engine.sqrt(1+_metric_error(chart.support)).hi


def _period(engine, chart):
    """Chart-coordinate shift of one full turn, 2*pi/sweep (not 1 for a binary64 sweep)."""
    pi = engine.pi()
    return interval._scale(Box(2*pi.lo, 2*pi.hi), 1/chart.sweep)


def _whole_turns(engine, chart, gap):
    """The integer number of full turns ``gap`` certifiably lies within a quarter of."""
    period = _period(engine, chart)
    turns = round(_midpoint(gap)/_midpoint(period))
    rest = interval._sub(gap, interval._scale(period, turns))
    if not (rest.lo > -Fraction(1, 4) and rest.hi < Fraction(1, 4)):
        raise _BudgetExhausted()
    return turns


def _polygon_side(polygon, u, v):
    """Whether the horizontal segment ``u`` x {v} lies inside ``polygon``.

    Crossings of the rightward ray are counted with the half-open rule; an edge
    or vertex that meets the segment itself leaves the side open.
    """
    inside = False
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:]+polygon[:1], strict=True):
        if ay == v and u.lo <= ax <= u.hi:
            raise _BudgetExhausted()
        if ay == by:
            if ay == v and min(ax, bx) <= u.hi and u.lo <= max(ax, bx):
                raise _BudgetExhausted()
            continue
        if (ay > v) == (by > v):
            continue
        x = ax+(v-ay)*(bx-ax)/(by-ay)
        if u.lo <= x <= u.hi:
            raise _BudgetExhausted()
        inside ^= x > u.hi
    return inside


def _principal(engine, chart, x, y):
    """Angle relative to the chart centre, taking the cut representative near +pi."""
    center = exact(chart.support.start_angle)+chart.sweep/2
    sine, cosine = interval._sincos(engine, center)
    along = interval._add(interval._product(x, cosine), interval._product(y, sine))
    across = interval._sub(interval._product(y, cosine), interval._product(x, sine))
    if not (along.lo <= 0 and across.lo <= 0 <= across.hi):
        return engine.atan2(across, along)
    if along.hi < 0:
        return engine.add(engine.pi(), engine.atan(engine.div(across, along)))
    raise _BudgetExhausted()


def _radii(support):
    if type(support) is Cylinder:
        return exact(support.radius), exact(support.radius)
    return exact(support.radius_start), exact(support.radius_end)


def _metric_error(support):
    frame = support.radial_direction, support.circumferential_direction, support.axis
    return max(sum(abs(exact_dot(a, b)-(i == j)) for j, b in enumerate(frame))
               for i, a in enumerate(frame))


@dataclass(frozen=True, slots=True)
class _Span:
    chart: object
    coefficients: tuple
    kind: str
    fold_side: int | None = None
    # Full-turn charts: the span's midpoint ray and its angle, so the span lifts
    # continuously through the chart seam, and the integer chart copy chained
    # from the previous span.
    reference: tuple | None = None
    copy: int = 0

    @classmethod
    def bind(cls, chart, curve):
        if type(curve) in (LinePath, LineRange, BezierPath):
            if type(curve) is LineRange:
                controls = tuple(curve.exact_point(t) for t in (0, 1))
            else:
                controls = (curve.start, curve.end) if type(curve) is LinePath else curve.controls
            local = tuple(_coordinates(p, chart.origin, chart.frame) for p in controls)
            return cls(chart, local, "polynomial")
        if type(curve) is EllipticArc:
            center = _coordinates(curve.center, chart.origin, chart.frame)
            u, v = (tuple(exact_dot(vector, basis) for basis in chart.frame)
                    for vector in (curve.u_vector, curve.v_vector))
            return cls(chart, (center, u, v, exact(curve.start_angle), exact(curve.sweep_angle)), "ellipse")
        if type(curve) is CylinderIntersectionCurve:
            return cls(chart, _cylinder_branch(chart, curve), "cylinder_branch")
        if type(curve) is BezierQuadricCurve:
            return cls(chart, (curve,), "bezier_quadric")
        if type(curve) is QuadricIntersectionCurve:
            return cls(chart, (curve,), "quadric")
        chart.refuse("angular_loop_source", f"unbound boundary curve {type(curve).__name__}")

    def uv(self, engine, t):
        if self.kind == "cylinder_branch":
            u, v = self.cylinder_uv(engine, t)[0]
        else:
            u, v = self._lifted(engine, self._point(engine, t))
        if self.copy:
            u = interval._add(u, interval._scale(_period(engine, self.chart), self.copy))
        return u, v

    def uv_radial(self, engine, t):
        """``uv`` and a bound on the world distance from each enclosed point to its patch point.

        The lift keeps the angle and height of a point and drops its radius. A quadric span
        encloses the scalar published output (owner decisions 13 and 19), which can lie off the
        support; the dropped radial part is returned so that closure, clearance and boundary
        decisions see it (Codex round 6, HIGH 2). Other spans return 0.
        """
        return self.uv_rho(engine, t)[:2]

    def uv_rho(self, engine, t):
        """``uv_radial`` and the box of the enclosed points' actual radii (``None``: on the support)."""
        if self.kind != "quadric":
            return self.uv(engine, t), 0, None
        point = self._point(engine, t)
        u, v = self._lifted(engine, point)
        if self.copy:
            u = interval._add(u, interval._scale(_period(engine, self.chart), self.copy))
        x, y, _ = point
        rho = engine.sqrt(engine.add(engine.square(x), engine.square(y)))
        return (u, v), _radial_error(engine, self.chart, point, rho), rho

    def _lifted(self, engine, point):
        if self.reference is None:
            return _lift(engine, self.chart, point)
        x, y, z = point
        (mx, my), phase = self.reference
        along = interval._add(interval._product(x, mx), interval._product(y, my))
        across = interval._sub(interval._product(mx, y), interval._product(my, x))
        if along.lo <= 0 and across.lo <= 0 <= across.hi:
            raise _BudgetExhausted()
        phase = interval._add(phase, engine.atan2(across, along))
        chart = self.chart
        return (interval._add(engine.box(Fraction(1, 2)), interval._scale(phase, 1/chart.sweep)),
                interval._scale(z, 1/chart.height))

    def _point(self, engine, t):
        """Chart-local enclosure of the span over ``t`` (a lifted ray stands in on an axis ray)."""
        chart = self.chart
        if self.kind == "bezier_quadric":
            from .r4_branch_station import branch_jet

            if self.fold_side is not None:
                t = Box((self.fold_side+t.lo)/2, (self.fold_side+t.hi)/2)
            point, = branch_jet(engine, self.coefficients[0], t, order=0, fold_side=self.fold_side)
            return _local_point(chart, point)
        if self.kind == "quadric":
            from .r4_quadric_station import fold_branch_enclosure, linear_branch_enclosure

            curve = self.coefficients[0]
            enclose = linear_branch_enclosure if curve.parameterization == "linear" else fold_branch_enclosure
            return _local_point(chart, enclose(engine, curve, t))
        if self.kind == "ellipse":
            center, u, v, angle, sweep = self.coefficients
            sine, cosine = _trig(engine, interval._add(engine.box(angle), interval._scale(t, sweep)))
            point = tuple(interval._add(engine.box(c), interval._add(interval._scale(cosine, a), interval._scale(sine, b)))
                          for c, a, b in zip(center, u, v, strict=True))
            return point
        controls = self.coefficients
        if len(controls) == 2:
            first, last = controls
            point = tuple(interval._add(engine.box(a), interval._scale(t, b-a)) for a, b in zip(first, last, strict=True))
            if first[0]*last[1] == first[1]*last[0] and exact_dot(first[:2], last[:2]) >= 0:
                ray = first if any(first[:2]) else last
                for end, touches in ((first, t.lo == 0), (last, t.hi == 1)):
                    if touches and not any(end[:2]):
                        r0, r1 = _radii(chart.support)
                        if r0+(r1-r0)*end[2]/chart.height:
                            chart.refuse("angular_loop_lift", "boundary meets an axis without a native apex")
                if any(ray[:2]):
                    return engine.box(ray[0]), engine.box(ray[1]), point[2]
            return point
        nets = tuple(tuple(engine.box(value) for value in row) for row in controls)
        while len(nets) > 1:
            nets = tuple(tuple(interval._add(x, interval._product(t, interval._sub(y, x)))
                               for x, y in zip(a, b, strict=True)) for a, b in zip(nets, nets[1:]))
        return nets[0]

    def cylinder_uv(self, engine, t, *, measure_projection=False):
        from .r4_cylinder_branch import axial_range, world_range

        chart = self.chart
        angle, sweep, bound, branch, native_angle = self.coefficients
        fold = None
        if type(bound) is not tuple:
            from .r4_fold_station import fold_ranges

            fold = fold_ranges(engine, bound, t)
            theta = fold[0]
        else:
            theta = interval._add(engine.box(angle), interval._scale(t, sweep))
        if not native_angle:
            local = _local_point(chart, fold[2] if fold else world_range(engine, bound, branch, theta))
            error = 0
            if measure_projection:
                x, y, _ = local
                radius = engine.sqrt(engine.add(engine.square(x), engine.square(y)))
                residual = engine.sub(radius, exact(chart.support.radius))
                scale = engine.sqrt(1+_metric_error(chart.support))
                error = max(abs(residual.lo), abs(residual.hi))*scale.hi
            return _lift(engine, chart, local), error
        native_start = exact(chart.support.start_angle)
        center = native_start+chart.sweep/2
        if max(abs(theta.lo-center), abs(theta.hi-center)) >= engine.pi().lo:
            theta = _gap_lift(engine, chart, native_start, theta)
        return ((interval._scale(interval._sub(theta, engine.box(native_start)), 1/chart.sweep),
                 interval._scale(fold[1] if fold else axial_range(engine, bound, branch, theta), 1/chart.height)), 0)


def _gap_lift(engine, chart, start, theta):
    """Read a native station in the seam gap of a full-turn chart on its nearer seam copy.

    Only a chart whose stored sweep is exactly binary64 2 pi (the identity used by
    ``r4_periodic_chart.full_turn_sector``) qualifies: its native interval misses the
    2 pi - float(2 pi) sliver at the seam, which is the seam itself, not a hole. A station
    proved inside that sliver is returned on the copy of the nearer edge (u just above 1
    or just below 0), decided by a certified comparison; a station not proved inside it, or
    equally near both edges at this precision, refuses. Any other chart refuses as before.
    """
    from math import tau

    if abs(chart.support.sweep_angle) != tau:
        raise _BudgetExhausted()
    sweep = chart.sweep
    period = engine.mul(2, engine.pi())
    low, high = sorted((start, start+sweep))
    upper = engine.add(engine.box(low), period)
    for shift in (engine.box(0), period, engine.neg(period)):
        value = engine.add(theta, shift)
        if value.lo > high and value.hi < upper.lo:
            to_high = engine.sub(value, engine.box(high))
            to_low = engine.sub(upper, value)
            near_high = to_high.hi < to_low.lo
            if not near_high and not to_low.hi < to_high.lo:
                raise _BudgetExhausted()
            return value if near_high else engine.sub(value, period)
    raise _BudgetExhausted()


def _cylinder_branch(chart, curve):
    """Bind one stored carrier. Only the first carrier supplies the source angle."""
    from .r4_cylinder_branch import definition

    surface = chart.support
    from .r4_fold_station import FOLD_PARAMETERIZATIONS
    if (type(surface) is not Cylinder or curve.transform != IDENTITY
            or curve.parameterization not in ("linear", *FOLD_PARAMETERIZATIONS)):
        chart.refuse("angular_loop_source", "cylinder branch has no bound linear native chart")
    first, second = (exact(source.radius) == exact(surface.radius)
                     and all(exact_vector(getattr(source, field)) == exact_vector(getattr(surface, field))
                             for field in ("origin", "axis", "radial_direction"))
                     for source in (curve.first, curve.second))
    if not (first or second):
        chart.refuse("angular_loop_source", "cylinder branch lacks an identical native carrier")
    radial, transverse, axis = (exact_vector(row) for row in
                                (surface.radial_direction, surface.circumferential_direction, surface.axis))
    native_angle = first and exact_cross(axis, radial) == transverse
    # A fold chart keeps the curve itself; its certified ranges come from r4_fold_station.
    bound = definition(curve) if curve.parameterization == "linear" else curve
    return exact(curve.start_angle), exact(curve.sweep_angle), bound, curve.branch, native_angle


def _local_patch(engine, chart, uv):
    u, v = uv
    start = exact(chart.support.start_angle)
    r0, r1 = _radii(chart.support)
    sine, cosine = _trig(engine, interval._add(engine.box(start), interval._scale(u, chart.sweep)))
    # A negative radius is the point of the double cone beyond a collapsed
    # apex: the same exact formula, on the opposite nappe.
    radius = interval._add(engine.box(r0), interval._scale(v, r1-r0))
    return interval._product(radius, cosine), interval._product(radius, sine), interval._scale(v, chart.height)


@dataclass(frozen=True, slots=True)
class AngularLoop:
    chart: object
    spans: tuple
    metric_error: Fraction

    @classmethod
    def bind(cls, chart, loop):
        require_single_turn(chart.sweep, (chart.face_id,))
        error = _metric_error(chart.support)
        if len(loop) < 2 or error >= 1:
            chart.refuse("angular_loop_source", "closed angular chart and positive metric needed")
        spans = []
        for path in loop:
            span = _Span.bind(chart, path.curve)
            if type(path.curve) is BezierQuadricCurve and path.curve.parameterization == "both_sine":
                # The two fold corrections can give distinct one-sided
                # witnesses at the join. Treat them as separate spans so the
                # closure proof covers the gap and its winding contribution.
                spans.extend(replace(span, fold_side=side) for side in (0, 1))
            else:
                spans.append(span)
        return cls(chart, tuple(spans), error)

    def classify(self, uv, tolerance, *, check=None):
        engine = Canonical(1)
        uv = tuple(engine.box(v) for v in uv)
        chart = self.chart
        tolerance = exact(tolerance)
        if tolerance < 0:
            chart.refuse("angular_loop_membership", "membership band must be nonnegative")
        try:
            return self._classify(engine, uv, tolerance, check)
        except _BudgetExhausted:
            chart.refuse("angular_loop_membership", "lift, closure or boundary band could not be certified")

    def _seam_spans(self, engine):
        """Spans of a full-turn chart lifted through its seam onto one chain of chart copies."""
        half, ends = engine.box(Fraction(1, 2)), (engine.box(0), engine.box(1))
        spans = []
        for span in self.spans:
            if span.kind != "cylinder_branch":
                x, y, _ = span._point(engine, half)
                span = replace(span, reference=((x, y), _principal(engine, self.chart, x, y)))
            if spans:
                previous = spans[-1].uv(engine, ends[1])[0]
                gap = interval._sub(previous, span.uv(engine, ends[0])[0])
                span = replace(span, copy=_whole_turns(engine, self.chart, gap))
            spans.append(span)
        closing = interval._sub(spans[-1].uv(engine, ends[1])[0], spans[0].uv(engine, ends[0])[0])
        if _whole_turns(engine, self.chart, closing):
            self.chart.refuse("angular_loop_closure", "authored loop winds around the full-turn chart")
        return tuple(spans)

    def _classify(self, engine, uv, tolerance, check):
        chart = self.chart
        tolerance_squared = tolerance*tolerance
        relative = interval._scale(interval._sub(uv[0], engine.box(Fraction(1, 2))), chart.sweep)
        pi = engine.pi()
        full_turn = abs(chart.sweep) >= exact(tau)
        spans = self.spans
        if full_turn:
            # Every angle has a representative in each chart copy; the spans
            # are chained through the seam and the query is tested in each copy.
            cut = False
            spans = self._seam_spans(engine)
        else:
            if relative.lo > pi.hi or relative.hi < -pi.hi:
                return "Exterior"
            # A query at the angular cut opposite the chart centre has two chart
            # representatives. Its patch point is still exact, so the boundary
            # band and the walk below are metric; only the final polygon side
            # needs one representative and is replaced by the angular hull test.
            cut = max(abs(relative.lo), abs(relative.hi)) >= pi.lo
        target = _local_patch(engine, chart, uv)
        # Each end: (uv, radial error), see ``_Span.uv_radial``.
        partitions = tuple((span.uv_radial(engine, engine.box(0)), span.uv_radial(engine, engine.box(1)))
                           for span in spans)
        connectors = tuple((_hull(last, first), last, first, last_error, first_error)
                           for ((_, (last, last_error)), ((first, first_error), _))
                           in zip(partitions, partitions[1:]+partitions[:1], strict=True))
        for box, last, first, last_error, first_error in connectors:
            margin = tolerance-last_error-first_error
            if last == first and all(value.lo == value.hi for value in last) and margin == tolerance:
                continue
            gap = _squared(engine, _local_patch(engine, chart, last), _local_patch(engine, chart, box))
            if margin < 0 or (1+self.metric_error)*gap.hi > margin*margin:
                chart.refuse("angular_loop_closure", "declared consecutive endpoints cannot close within the band")
        if any(self._on_boundary(engine, uv, target, end, tolerance, error)
               for ends in partitions for end, error in ends):
            return "Boundary"
        polygon = []
        uncertain = False
        visited = 0
        hull = [connector[0][0] for connector in connectors]
        for span, ((first, first_error), (last, last_error)), (connector, _, following, _, following_error) in zip(
                spans, partitions, connectors, strict=True):
            polygon.append(tuple(_midpoint(b) for b in first))
            todo = [(Fraction(0), Fraction(1), first, last, first_error, last_error, 0)]
            while todo:
                if check is not None:
                    check()
                visited += 1
                if visited > 4096:
                    raise _BudgetExhausted()
                if engine.operations > _RENEW_OPERATIONS:
                    # Enclosures already formed stay valid; the visit bound
                    # above, not one engine's operation count, bounds the walk.
                    engine = Canonical(engine.level)
                lower, upper, left, right, left_error, right_error, depth = todo.pop()
                try:
                    box, _error, rho = span.uv_rho(engine, engine.box(lower, upper))
                    box = _hull(box, left, right)
                    # The span box's own radii cover every point it stands for (the stations
                    # at its ends included), so clearance is measured off the support exactly.
                    if self._clear(engine, uv, box, tolerance, radii=rho):
                        polygon.append(tuple(_midpoint(b) for b in right))
                        hull.append(box[0])
                        continue
                except _BudgetExhausted:
                    pass
                middle = (lower+upper)/2
                station, station_error = span.uv_radial(engine, engine.box(middle))
                # A quadric station off the binary64 grid encloses the exact curve only: no
                # published point witnesses it, so it may split the span but not certify a
                # boundary (owner decision 13; Codex round 7).
                witnessed = span.kind != "quadric" or exact(float(middle)) == middle
                if witnessed and self._on_boundary(engine, uv, target, station, tolerance, station_error):
                    return "Boundary"
                if depth == 54:
                    uncertain = True
                    continue
                todo.append((middle, upper, station, right, station_error, right_error, depth+1))
                todo.append((lower, middle, left, station, left_error, station_error, depth+1))
            if not self._clear(engine, uv, connector, tolerance, last_error+following_error):
                if any(self._on_boundary(engine, uv, target, end, tolerance, error)
                       for end, error in ((last, last_error), (following, following_error))):
                    return "Boundary"
                uncertain = True
        if uncertain:
            raise _BudgetExhausted()
        if cut:
            return self._exterior_across_cut(relative, hull, pi)
        from .exact_predicates import point_in_polygon

        query = tuple(_midpoint(b) for b in uv)
        verdict = point_in_polygon(query, polygon)
        if verdict is Outcome.EQUAL:
            raise _BudgetExhausted()
        inside = verdict is Outcome.ABOVE
        if full_turn:
            # Accepted boxes are metric-clear of every patch-point copy of the
            # query (copies 2*pi/sweep apart in u), so each copy's polygon side
            # is exact; copies beyond the polygon's u-range are outside it.
            period = _period(engine, chart)
            lowest = min(vertex[0] for vertex in polygon)-query[0]
            highest = max(vertex[0] for vertex in polygon)-query[0]
            ends = sorted((lowest/_midpoint(period), highest/_midpoint(period)))
            for copy in range(int(ends[0]//1)-1, int(-(-ends[1]//1))+2):
                if copy and _polygon_side(polygon, interval._add(uv[0], interval._scale(period, copy)), query[1]):
                    if inside:
                        raise _BudgetExhausted()
                    inside = True
        return "Interior" if inside else "Exterior"

    def _exterior_across_cut(self, relative, hull, pi):
        """Exterior when every boundary lift stays clear of the query's angles.

        The boundary lifts are principal angles in (-pi, pi), so the region they
        bound lies in their angular hull. The query's angles, reduced to the same
        range, lie within ``reach`` of the cut at +-pi.
        """
        sweep = self.chart.sweep
        lowest = min(interval._scale(interval._sub(box, Box(Fraction(1, 2), Fraction(1, 2))), sweep).lo for box in hull)
        highest = max(interval._scale(interval._sub(box, Box(Fraction(1, 2), Fraction(1, 2))), sweep).hi for box in hull)
        if relative.hi >= pi.lo:
            reach = max(relative.hi-pi.lo, pi.hi-relative.lo)
        else:
            reach = max(-pi.lo-relative.lo, relative.hi+pi.hi)
        if highest < pi.lo-reach and lowest > reach-pi.lo:
            return "Exterior"
        raise _BudgetExhausted()

    def _clear(self, engine, uv, enclosure, tolerance, radial_error=0, *, radii=None):
        """Whether every point the enclosure stands for lies beyond the band about the query.

        ``radial_error`` bounds the distance from those points to the patch points of their
        lifts, so the patch distance must exceed the band by it. ``radii``, when given, is a box
        of the points' actual radii: the distance below is then measured to the points
        themselves, (rho - r)^2 + 4 rho r sin^2(angle/2) + height^2, with no band widening.
        """
        tolerance_squared = (tolerance+radial_error)**2
        if not any(a.hi < b.lo or b.hi < a.lo for a, b in zip(uv, enclosure, strict=True)):
            return False
        chart = self.chart
        r0, r1 = _radii(chart.support)
        first_radius = interval._add(engine.box(r0), interval._scale(uv[1], r1-r0))
        second_radius = interval._add(engine.box(r0), interval._scale(enclosure[1], r1-r0))
        if radii is not None:
            if second_radius.lo < 0:
                return False                # beyond an apex: the lift is not radial
            second_radius = radii
        if second_radius.lo < 0:
            return False
        axial = interval._scale(interval._sub(uv[1], enclosure[1]), chart.height)
        angle = interval._scale(interval._sub(uv[0], enclosure[0]), chart.sweep)
        if first_radius.lo < 0 <= first_radius.hi:
            # The query patch point lies within max(|radius|) of the axis.
            radial = max(0, second_radius.lo-max(-first_radius.lo, first_radius.hi))
            distance = interval._square(axial).lo+radial*radial
            return (1-self.metric_error)*distance > tolerance_squared
        if first_radius.hi < 0:
            # Beyond the apex: radius |r| at the opposite angle.
            first_radius = Box(-first_radius.hi, -first_radius.lo)
            angle = interval._add(angle, engine.pi())
        radial = interval._sub(first_radius, second_radius)
        pi = engine.pi()
        turns = round(_midpoint(angle)/(2*_midpoint(pi)))
        if turns:
            # The query and the box lie in different chart copies: compare
            # their angles in the same copy.
            angle = interval._sub(angle, interval._scale(Box(2*pi.lo, 2*pi.hi), turns))
        unwrapped = interval._square(angle)
        if unwrapped.lo > 0:
            near = min(abs(angle.lo), abs(angle.hi))
            far = max(abs(angle.lo), abs(angle.hi))
            # The nearest wrapped angle is at most pi. The sine of its half
            # is bounded below by that wrapped angle divided by pi, and by
            # y - y**3/6 with y half the angle (both hold on [0, pi/2]).
            wrapped = min(near, max(0, 2*pi.lo-far))
            half = wrapped/2
            sine = max(wrapped/pi.hi, half-half**3/6)
            angular = 4*first_radius.lo*second_radius.lo*sine**2
        else:
            angular = 0
        distance = interval._square(axial).lo+interval._square(radial).lo+angular
        return (1-self.metric_error)*distance > tolerance_squared

    def _on_boundary(self, engine, query, target, uv, tolerance, radial_error=0):
        margin = tolerance-radial_error
        if margin < 0:
            return False
        if query == uv and all(value.lo == value.hi for value in query):
            return True
        distance = _squared(engine, target, _local_patch(engine, self.chart, uv))
        return (1+self.metric_error)*distance.hi <= margin*margin


@dataclass(frozen=True, slots=True)
class AuthoredAngularLoops:
    chart: object
    boundaries: tuple
    classifiers: tuple

    @property
    def support(self):
        return self.chart.support

    @property
    def face_id(self):
        return self.chart.face_id

    def classify(self, loop, uv, tolerance):
        for source, classifier in zip(self.boundaries, self.classifiers, strict=True):
            if loop is source:
                return classifier.classify(uv, tolerance)
        self.chart.refuse("angular_loop_source", "authored certificate does not bind the query loop")


def _exact_line_station(chart, curve, parameter):
    if type(curve) is LineRange:
        first, last = (curve.exact_point(t) for t in (0, 1))
    elif type(curve) is LinePath:
        first, last = curve.start, curve.end
    else:
        return None
    first, last = (_coordinates(p, chart.origin, chart.frame) for p in (first, last))
    return tuple(a+(b-a)*parameter for a, b in zip(first, last, strict=True))


def _singular_station_uv(engine, chart, point):
    """Chart coordinates of an exact station that has no principal angular lift.

    A station exactly at a collapsed cone apex maps to the whole chart segment of
    that height; a station strictly behind the axis of a sector chart takes the
    representative through the angular cut opposite the chart centre. Membership
    of both is decided by ``AngularLoop.classify`` from the patch metric alone.
    """
    if abs(chart.sweep) >= exact(tau):
        return None
    x, y, z = point
    height = z/chart.height
    if not x and not y:
        r0, r1 = _radii(chart.support)
        if r0+(r1-r0)*height:
            return None
        return Box(Fraction(0), Fraction(1)), engine.box(height)
    center = exact(chart.support.start_angle)+chart.sweep/2
    sine, cosine = interval._sincos(engine, center)
    along = interval._add(interval._scale(cosine, x), interval._scale(sine, y))
    if along.hi >= 0:
        return None
    across = interval._sub(interval._scale(cosine, y), interval._scale(sine, x))
    phase = engine.add(engine.pi(), engine.atan(engine.div(across, along)))
    return interval._add(engine.box(Fraction(1, 2)), interval._scale(phase, 1/chart.sweep)), engine.box(height)


def _beyond_apex(engine, chart, uv):
    """Chart coordinates whose patch point is the radial projection of the station.

    A station beyond a collapsed cone apex lifts to a height with negative
    chart radius. That patch point lies at the opposite angle, so the angle is
    turned by pi to keep the projection on the station's own side of the axis.
    """
    u, v = uv
    r0, r1 = _radii(chart.support)
    radius = interval._add(engine.box(r0), interval._scale(v, r1-r0))
    if radius.lo >= 0:
        return uv
    if radius.hi >= 0:
        # The station's side of the apex is not resolved.
        raise _BudgetExhausted()
    relative = interval._scale(interval._sub(u, engine.box(Fraction(1, 2))), chart.sweep)
    turn = engine.pi() if relative.hi <= 0 else engine.neg(engine.pi())
    return interval._add(u, interval._scale(turn, 1/chart.sweep)), v


def station_uv(chart, curve, parameter):
    engine = Canonical(1)
    parameter = exact(parameter)
    if not 0 <= parameter <= 1:
        chart.refuse("angular_loop_station", "station lies outside the finite curve")
    try:
        if type(curve) in (LinePath, LineRange, BezierPath, EllipticArc, CylinderIntersectionCurve, BezierQuadricCurve):
            uv = _Span.bind(chart, curve).uv(engine, engine.box(parameter))
        else:
            point, _ = _curve_station(engine, chart, curve, parameter)
            uv = _lift(engine, chart, _local_point(chart, point))
        return _beyond_apex(engine, chart, uv)
    except _BudgetExhausted:
        point = _exact_line_station(chart, curve, parameter)
        if point is not None:
            try:
                uv = _singular_station_uv(engine, chart, point)
                if uv is not None:
                    return _beyond_apex(engine, chart, uv)
            except _BudgetExhausted:
                pass
        chart.refuse("angular_loop_station", "station has no unique angular lift")


def contains_cylinder_station(domain, curve, parameter, tolerance, *, boundary):
    """Require the projected membership to survive the radial projection error."""
    chart = domain._stored_angular_chart()
    engine = Canonical(1)
    parameter, tolerance = exact(parameter), exact(tolerance)
    if not 0 <= parameter <= 1 or tolerance < 0:
        chart.refuse("angular_loop_station", "invalid finite station or membership band")
    try:
        uv, error = _Span.bind(chart, curve).cylinder_uv(engine, engine.box(parameter),
                                                        measure_projection=True)
    except _BudgetExhausted:
        chart.refuse("angular_loop_station", "station has no unique angular lift")
    if error > tolerance:
        chart.refuse("angular_loop_station", "radial projection exceeds the membership band")
    inner = domain.contains_uv(uv, tolerance-error, boundary=boundary)
    if error and domain.contains_uv(uv, tolerance+error, boundary=boundary) != inner:
        chart.refuse("angular_loop_station", "radial projection leaves membership unresolved")
    return inner


def left_probe(chart, curve, tolerance):
    engine = Canonical(1)
    try:
        uv = station_uv(chart, curve, Fraction(1, 2))
        endpoint = interval.Endpoint(chart, curve, Fraction(1, 2), 1)
        (du, dv), _ = endpoint.jet(engine)
        r0, r1 = _radii(chart.support)
        radius = interval._add(engine.box(r0), interval._scale(uv[1], r1-r0))
        angular = interval._product(radius, interval._scale(dv, chart.sweep))
        slant_squared = chart.height**2+(r1-r0)**2
        normal_length = engine.sqrt(interval._add(interval._square(angular),
                                                   interval._scale(interval._square(du), slant_squared)))
        step = interval._divide(engine.box(32*exact(tolerance)), normal_length)
        return interval._sub(uv[0], interval._product(step, dv)), interval._add(uv[1], interval._product(step, du))
    except _BudgetExhausted:
        chart.refuse("angular_cell_ownership", "left-hand probe cannot be certified")

