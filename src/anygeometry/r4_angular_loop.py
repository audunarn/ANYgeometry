"""Certified membership of closed angular paths without an authored trim certificate."""

import math
from dataclasses import dataclass, field, replace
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
from .r4_trim_membership import TrimMembershipRefusal, _coordinates, _curve_station, _local_point
from .surfaces import Cylinder


# Operations after which the membership walk continues on a fresh engine.
_RENEW_OPERATIONS = 100_000


def _ahead(engine, span, direction):
    """A positive lower bound of the along-centre component of every point of ``span``, or None. Whether every point of ``span`` (local frame) lies certainly ahead of the axis along the chart centre's
    direction (``direction`` encloses its sine and cosine), so its lift is continuous and never meets the chart
    cut opposite the centre: a far run of such spans is a continuous chart path. Polynomial: its controls (convex
    hull). Ellipse: the value at an anchor angle on a 1/64 grid (one cached sine and cosine per anchor) less the
    Lipschitz bound |u.d| + |v.d| times the parameter's largest distance from the anchor. Other kinds: False."""
    sine, cosine = direction
    # Only a bound of at least a sixteenth of the support's largest radius counts: a lift whose along component
    # is certified positive at a far smaller scale may still not be formable (Codex re-review of 61c50d6).
    floor = max(abs(radius) for radius in _radii(span.chart.support))/16

    def lowest(x, y):
        return min(x*cosine.lo, x*cosine.hi)+min(y*sine.lo, y*sine.hi)

    def largest(x, y):
        return max(abs(x*cosine.lo+y*sine.lo), abs(x*cosine.hi+y*sine.hi),
                   abs(x*cosine.lo+y*sine.hi), abs(x*cosine.hi+y*sine.lo))
    if span.kind == "polynomial":
        bound = min(lowest(control[0], control[1]) for control in span.coefficients)
        return bound if bound > 0 and bound >= floor else None
    if span.kind == "ellipse":
        center, u, v, start, sweep = span.coefficients

        def projected(x, y):
            return interval._add(interval._scale(cosine, x), interval._scale(sine, y))
        offset, first, second = projected(center[0], center[1]), projected(u[0], u[1]), projected(v[0], v[1])
        rate = largest(u[0], u[1])+largest(v[0], v[1])
        # The parameter range in pieces of at most 1/32, each bounded from its nearest 1/64 grid anchor.
        low, high = min(start, start+sweep), max(start, start+sweep)
        pieces = max(1, math.ceil((high-low)*32))
        if pieces > 512:
            return None
        bound = None
        for index in range(pieces):
            a, b = low+(high-low)*index/pieces, low+(high-low)*(index+1)/pieces
            anchor = Fraction(round((a+b)*32), 64)
            try:
                anchor_sine, anchor_cosine = engine.sincos(engine.box(anchor))
            except _BudgetExhausted:
                return None
            along = interval._add(offset, interval._add(interval._product(anchor_cosine, first),
                                                        interval._product(anchor_sine, second)))
            value = along.lo-rate*max(abs(a-anchor), abs(b-anchor))
            if value <= 0:
                return None
            bound = value if bound is None else min(bound, value)
        return bound if bound >= floor else None
    return None


def _centre_direction(chart, cache):
    """``(engine, enclosures of the sine and cosine of the chart centre's angle)``, once per chart, or None."""
    key = id(chart)
    if key not in cache:
        engine = Canonical(1)
        try:
            cache[key] = (chart, engine, interval._sincos(engine, exact(chart.support.start_angle)+chart.sweep/2))
        except _BudgetExhausted:
            cache[key] = (chart, None, None)
    _, engine, direction = cache[key]
    return (engine, direction) if engine is not None else None


def _joined(previous, span, low, radius, metric_error, tolerance_squared):
    """Whether the end of ``previous`` and the start of ``span`` (both ahead of the axis by at least ``low``) have
    patch points certainly within the tolerance band of each other on a cylinder of ``radius``: equal polynomial
    end controls, or one ellipse (equal centre and axes) whose parameter gap times its Lipschitz bound (sum of the
    axis components' magnitudes) is small enough. The radial projection onto the cylinder is radius/low Lipschitz
    away from the axis. Otherwise not certified (False)."""
    if previous.kind == span.kind == "polynomial":
        return previous.coefficients[-1] == span.coefficients[0]
    if previous.kind == span.kind == "ellipse" and previous.coefficients[:3] == span.coefficients[:3]:
        center, u, v, start, sweep = previous.coefficients
        gap = abs(start+sweep-span.coefficients[3])*sum(abs(value) for value in (*u, *v))
        stretch = max(1, (radius/low)**2)
        return (1+metric_error)*stretch*gap*gap <= tolerance_squared
    return False


def _beyond(box, query):
    """1 when ``box`` lies certainly above the interval ``query``, -1 when certainly below, else 0."""
    if box.lo > query.hi:
        return 1
    if box.hi < query.lo:
        return -1
    return 0


def _renewed(engine):
    """``engine``, or a fresh engine of its level once it is past ``_RENEW_OPERATIONS`` (enclosures already formed
    stay valid; only the operation budget of one engine is reset)."""
    return Canonical(engine.level) if engine.operations > _RENEW_OPERATIONS else engine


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
        if type(curve) is QuadricIntersectionCurve and curve.parameterization == "linear":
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
            from .r4_quadric_station import linear_branch_enclosure

            point = linear_branch_enclosure(engine, self.coefficients[0], t)
            return _local_point(chart, point)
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
        theta = interval._add(engine.box(angle), interval._scale(t, sweep))
        if not native_angle:
            local = _local_point(chart, world_range(engine, bound, branch, theta))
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
            raise _BudgetExhausted()
        return ((interval._scale(interval._sub(theta, engine.box(native_start)), 1/chart.sweep),
                 interval._scale(axial_range(engine, bound, branch, theta), 1/chart.height)), 0)


def _cylinder_branch(chart, curve):
    """Bind one stored carrier. Only the first carrier supplies the source angle."""
    from .r4_cylinder_branch import definition

    surface = chart.support
    if type(surface) is not Cylinder or curve.transform != IDENTITY or curve.parameterization != "linear":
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
    return exact(curve.start_angle), exact(curve.sweep_angle), definition(curve), curve.branch, native_angle


def _local_patch(engine, chart, uv):
    u, v = uv
    start = exact(chart.support.start_angle)
    r0, r1 = _radii(chart.support)
    sine, cosine = _trig(engine, interval._add(engine.box(start), interval._scale(u, chart.sweep)))
    # A negative radius is the point of the double cone beyond a collapsed
    # apex: the same exact formula, on the opposite nappe.
    radius = interval._add(engine.box(r0), interval._scale(v, r1-r0))
    return interval._product(radius, cosine), interval._product(radius, sine), interval._scale(v, chart.height)


#: Visits of one span's walk profile; past this the span is walked, not shortcut.
_PROFILE_VISITS = 64
#: Lifts formed by the walk and clearance profiles, per chart (held, so its id is not reused while cached) by span
#: data and parameter range (a level-1 lift is a deterministic function of them, so the walks' own lifts are the
#: same); cleared when full.
_PROFILE_LIFTS = {}
_PROFILE_LIFTS_SIZE = 1 << 16


def _profile_uv(engine, span, lower, upper=None):
    """``span.uv`` over [lower, upper] (a point when ``upper`` is None) on a level-1 engine, shared by the
    profiles: the same enclosure, or the same failure (``_BudgetExhausted`` or the refusal), as the walks form."""
    held = _PROFILE_LIFTS.get(id(span.chart))
    if held is None or held[0] is not span.chart:
        # A snapshot of the charts (another thread may add one meanwhile).
        if len(_PROFILE_LIFTS) >= 64 or sum(len(lifts) for _, lifts in list(_PROFILE_LIFTS.values())) >= _PROFILE_LIFTS_SIZE:
            _PROFILE_LIFTS.clear()
        held = _PROFILE_LIFTS[id(span.chart)] = (span.chart, {})
    lifts = held[1]
    key = (span.coefficients, span.kind, span.fold_side, span.reference, span.copy, lower, upper)
    try:
        found = lifts.get(key)
    except TypeError:                                 # unhashable span data: not shared
        found, key = None, None
    if found is None:
        try:
            found = (True, span.uv(engine, engine.box(lower) if upper is None else engine.box(lower, upper)))
        except (_BudgetExhausted, TrimMembershipRefusal) as failure:
            found = (False, failure)
        if key is not None:
            lifts[key] = found
    formed, value = found
    if not formed:
        raise value
    return value


def _walk_profile(span):
    """What the membership walk (``AngularLoop._classify``) forms on ``span``, independent of the query:
    ``(start box, end box, (lowest v, highest v))`` over the end lifts, every station the walk computes and every
    box it tests (the hull of the span over a node of its dyadic parameter tree with the node's end stations), down
    to the first node whose box is formed. None when the walk could not form them: an end, a station or the depth
    fails (the walk refuses there), or the profile's visits run out. Same arithmetic as the walk (a level-1
    engine is deterministic), so for a query whose v range lies beyond this v range by more than the band the walk
    clears exactly these boxes, the connectors between them and every station, and finds none on the boundary."""
    engine = Canonical(1)
    try:
        first, last = _profile_uv(engine, span, Fraction(0)), _profile_uv(engine, span, Fraction(1))
        boxes, todo, visited = [first, last], [(Fraction(0), Fraction(1), first, last, 0)], 0
        while todo:
            visited += 1
            if visited > _PROFILE_VISITS:
                return None
            engine = _renewed(engine)
            lower, upper, left, right, depth = todo.pop()
            try:
                boxes.append(_hull(_profile_uv(engine, span, lower, upper), left, right))
                continue
            except _BudgetExhausted:
                pass
            if depth == 54:
                return None
            middle = (lower+upper)/2
            station = _profile_uv(engine, span, middle)
            boxes.append(station)
            todo.append((middle, upper, station, right, depth+1))
            todo.append((lower, middle, left, station, depth+1))
    except (_BudgetExhausted, TrimMembershipRefusal):
        return None
    return first, last, (min(box[1].lo for box in boxes), max(box[1].hi for box in boxes))


def _joint_gap(chart, last, first):
    """The walk's closure bound of the connector from end box ``last`` to start box ``first`` (squared patch
    distance, upper end; to be scaled by 1 + metric error), 0 for one exact point, None when it cannot be formed."""
    if last == first and all(value.lo == value.hi for value in last):
        return 0
    engine = Canonical(1)
    try:
        return _squared(engine, _local_patch(engine, chart, last), _local_patch(engine, chart, _hull(last, first))).hi
    except _BudgetExhausted:
        return None


@dataclass(frozen=True, slots=True)
class AngularLoop:
    chart: object
    spans: tuple
    metric_error: Fraction
    # Query-independent walk profiles of the spans and closure bounds of their joints, formed on first use by
    # ``_far_runs`` (``_walk_profile``, ``_joint_gap``).
    profiles: dict = field(default_factory=dict, compare=False, repr=False)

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

    def classify(self, uv, tolerance, *, check=None, far_runs=False):
        """``far_runs`` (cylinders): runs of spans certainly beyond the query's v range by more than the tolerance,
        certainly away from the chart cut, and joined with a closure certified by an exact bound, are one chord each
        (``_far_runs``); the verdict is the span walk's wherever the walk decides."""
        engine = Canonical(1)
        uv = tuple(engine.box(v) for v in uv)
        chart = self.chart
        tolerance = exact(tolerance)
        if tolerance < 0:
            chart.refuse("angular_loop_membership", "membership band must be nonnegative")
        try:
            return self._classify(engine, uv, tolerance*tolerance, check, far_runs)
        except _BudgetExhausted:
            chart.refuse("angular_loop_membership", "lift, closure or boundary band could not be certified")

    def _seam_spans(self, engine, check=None):
        """Spans of a full-turn chart lifted through its seam onto one chain of chart copies."""
        half, ends = engine.box(Fraction(1, 2)), (engine.box(0), engine.box(1))
        spans = []
        for span in self.spans:
            if check is not None:
                check()
            engine = _renewed(engine)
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

    def _classify(self, engine, uv, tolerance_squared, check, far_runs=False):
        # ``check`` (cancellation and predicate budget) is polled before the seam lift, per span end and connector,
        # in the walk and after the final side predicate; the arithmetic engine is renewed between spans (enclosures
        # already formed stay valid), so a long loop is not refused for one engine's operation count.
        if check is not None:
            check()
        chart = self.chart
        relative = interval._scale(interval._sub(uv[0], engine.box(Fraction(1, 2))), chart.sweep)
        pi = engine.pi()
        full_turn = abs(chart.sweep) >= exact(tau)
        spans = self.spans
        if full_turn:
            # Every angle has a representative in each chart copy; the spans
            # are chained through the seam and the query is tested in each copy.
            cut = False
            spans = self._seam_spans(engine, check)
        else:
            # Contract (owner decision 6, 2026-12-09): a chart coordinate whose
            # angle lies certainly beyond the chart's angular window [-pi, pi]
            # about the centre is Exterior, decided before any metric check.
            # There is no tolerance band at the sector cut; a query that only
            # touches the cut is handled below as a cut representative.
            # Pinned by test_standalone_winding_uses_source_enclosures.
            if relative.lo > pi.hi or relative.hi < -pi.hi:
                return "Exterior"
            # A query at the angular cut opposite the chart centre has two chart
            # representatives. Its patch point is still exact, so the boundary
            # band and the walk below are metric; only the final polygon side
            # needs one representative and is replaced by the angular hull test.
            cut = max(abs(relative.lo), abs(relative.hi)) >= pi.lo
        target = _local_patch(engine, chart, uv)
        # A run of consecutive spans whose v range lies certainly beyond the query's, farther than the tolerance
        # (the patch distance is at least the axial one), is one far piece: no end of it is on the boundary, and
        # the run, its connectors and the chord between the midpoints of its end boxes (when those boxes lie beyond
        # the query too) all lie in a half-plane of the chart that excludes the query, so replacing the run by the
        # chord keeps the polygon's winding about the query. Partial charts away from the cut only.
        groups = [[span] for span in spans]
        if far_runs and not full_turn and not cut:
            groups = self._far_runs(spans, uv[1], tolerance_squared, check)
        partitions = []
        for group in groups:
            if check is not None:
                check()
            engine = _renewed(engine)
            if len(group) == 1:
                partitions.append((group[0].uv(engine, engine.box(0)), group[0].uv(engine, engine.box(1))))
            else:
                partitions.append((group[0].uv(engine, engine.box(0)), group[-1].uv(engine, engine.box(1))))
        far = [len(group) > 1 for group in groups]
        for position, group in enumerate(groups):
            # A far run whose end boxes reach the query's v range is walked span by span after all.
            first, last = partitions[position]
            if far[position] and not all(_beyond(box[1], uv[1]) == _beyond(first[1], uv[1]) != 0
                                         for box in (first, last)):
                far[position] = None
        if None in far:
            regrouped, repartitioned, flags = [], [], []
            for position, group in enumerate(groups):
                if far[position] is None:
                    for span in group:
                        engine = _renewed(engine)
                        regrouped.append([span])
                        repartitioned.append((span.uv(engine, engine.box(0)), span.uv(engine, engine.box(1))))
                        flags.append(False)
                else:
                    regrouped.append(group)
                    repartitioned.append(partitions[position])
                    flags.append(far[position])
            groups, partitions, far = regrouped, repartitioned, flags
        partitions = tuple(partitions)
        spans = [group[0] for group in groups]
        connectors = tuple((_hull(last, first), last, first)
                           for (_, last), (first, _) in zip(partitions, partitions[1:]+partitions[:1], strict=True))
        for box, last, first in connectors:
            if last == first and all(value.lo == value.hi for value in last):
                continue
            if check is not None:
                check()
            engine = _renewed(engine)
            gap = _squared(engine, _local_patch(engine, chart, last), _local_patch(engine, chart, box))
            if (1+self.metric_error)*gap.hi > tolerance_squared:
                chart.refuse("angular_loop_closure", "declared consecutive endpoints cannot close within the band")
        for ends, distant in zip(partitions, far, strict=True):
            if check is not None:
                check()
            engine = _renewed(engine)
            if not distant and any(self._on_boundary(engine, uv, target, end, tolerance_squared) for end in ends):
                return "Boundary"
        polygon = []
        uncertain = False
        visited = 0
        hull = [connector[0] for connector, _, _ in connectors]
        for span, (first, last), (connector, _, following), distant in zip(spans, partitions, connectors, far,
                                                                            strict=True):
            polygon.append(tuple(_midpoint(b) for b in first))
            todo = [(Fraction(0), Fraction(1), first, last, 0)]
            if distant:
                polygon.append(tuple(_midpoint(b) for b in last))
                todo = []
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
                lower, upper, left, right, depth = todo.pop()
                try:
                    box = _hull(span.uv(engine, engine.box(lower, upper)), left, right)
                    if self._clear(engine, uv, box, tolerance_squared):
                        polygon.append(tuple(_midpoint(b) for b in right))
                        hull.append(box[0])
                        continue
                except _BudgetExhausted:
                    pass
                middle = (lower+upper)/2
                station = span.uv(engine, engine.box(middle))
                if self._on_boundary(engine, uv, target, station, tolerance_squared):
                    return "Boundary"
                if depth == 54:
                    uncertain = True
                    continue
                todo.append((middle, upper, station, right, depth+1))
                todo.append((lower, middle, left, station, depth+1))
            if not self._clear(engine, uv, connector, tolerance_squared):
                if any(self._on_boundary(engine, uv, target, end, tolerance_squared) for end in (last, following)):
                    return "Boundary"
                uncertain = True
        if uncertain:
            raise _BudgetExhausted()
        if cut:
            return self._exterior_across_cut(relative, hull, pi)
        from .exact_predicates import point_in_polygon

        query = tuple(_midpoint(b) for b in uv)
        verdict = point_in_polygon(query, polygon)
        if check is not None:
            check()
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
                if check is not None:
                    check()
                if copy and _polygon_side(polygon, interval._add(uv[0], interval._scale(period, copy)), query[1]):
                    if inside:
                        raise _BudgetExhausted()
                    inside = True
        return "Interior" if inside else "Exterior"

    def _far_runs(self, spans, query, tolerance_squared, check=None):
        """Spans grouped into maximal runs of two or more consecutive spans on one side of the query's v range,
        each farther than the tolerance from it (in loop order, not across the loop's start); other spans alone.

        A run is a shortcut of the span walk and may skip only what the walk would certify (owner decision 35):
        every span of it has a walk profile (``_walk_profile``: its end lifts, the stations and the boxes the walk
        forms on it) whose v range, not only the span's exact one, is beyond the query by more than the band, so the
        walk clears each of those boxes and the connectors between them, and finds no end or station on the
        boundary; and every inner joint passes the walk's own closure check (``_joint_gap``). The chord then keeps
        the walk polygon's winding (all the replaced vertices lie in a half-plane without the query). The bound
        ahead of the axis (``_ahead``, from a sixteenth of the radius) and the exact joint (``_joined``) are only
        prefilters. What the run still skips is walk budget: its visits and cancellation polls."""
        chart = self.chart
        if type(chart.support) is not Cylinder:
            return [[span] for span in spans]
        height = abs(chart.height)
        factor = 1-self.metric_error
        found = _centre_direction(chart, {})
        if found is None:
            return [[span] for span in spans]
        engine, direction = found
        radius = exact(chart.support.radius)

        def side(position, span):
            bounds = _axial_range(span)
            ahead = _ahead(engine, span, direction) if bounds is not None else None
            if ahead is None:
                return 0, None
            profile = self._walk_profile(position, span, check)
            if profile is None:
                return 0, None
            low, high = min(bounds[0], profile[2][0]), max(bounds[1], profile[2][1])
            if low > query.hi and factor*((low-query.hi)*height)**2 > tolerance_squared:
                return 1, ahead
            if high < query.lo and factor*((query.lo-high)*height)**2 > tolerance_squared:
                return -1, ahead
            return 0, None

        groups, previous, previous_ahead = [], 0, None
        for position, span in enumerate(spans):
            current, ahead = side(position, span)
            # A run continues only across a joint whose closure is certified exactly (prefilter) and passes the
            # walk's interval closure check: its inner connectors are not checked by the walk.
            if (current and current == previous
                    and _joined(groups[-1][-1], span, min(ahead, previous_ahead), radius, self.metric_error,
                                tolerance_squared)
                    and self._joint_closes(position, tolerance_squared)):
                groups[-1].append(span)
            else:
                groups.append([span])
            previous, previous_ahead = current, ahead
        # A one-span group stays walked span by span (unchanged).
        return groups

    def _walk_profile(self, position, span, check=None):
        """``_walk_profile`` of the span at ``position``, formed once per loop."""
        key = ("span", position)
        if key not in self.profiles:
            if check is not None:
                check()
            self.profiles[key] = _walk_profile(span)
        return self.profiles[key]

    def _joint_closes(self, position, tolerance_squared):
        """Whether the joint from span ``position``-1 to span ``position`` passes the walk's closure check (both
        profiles formed): the band test on the bound formed once per loop (``_joint_gap``)."""
        key = ("joint", position)
        if key not in self.profiles:
            before, after = (self.profiles.get(("span", index)) for index in (position-1, position))
            gap = None
            if before is not None and after is not None:
                gap = _joint_gap(self.chart, before[1], after[0])
            self.profiles[key] = gap
        gap = self.profiles[key]
        return gap is not None and (1+self.metric_error)*gap <= tolerance_squared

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

    def _clear(self, engine, uv, enclosure, tolerance_squared):
        if not any(a.hi < b.lo or b.hi < a.lo for a, b in zip(uv, enclosure, strict=True)):
            return False
        chart = self.chart
        r0, r1 = _radii(chart.support)
        first_radius = interval._add(engine.box(r0), interval._scale(uv[1], r1-r0))
        second_radius = interval._add(engine.box(r0), interval._scale(enclosure[1], r1-r0))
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

    def _on_boundary(self, engine, query, target, uv, tolerance_squared):
        if query == uv and all(value.lo == value.hi for value in query):
            return True
        distance = _squared(engine, target, _local_patch(engine, self.chart, uv))
        return (1+self.metric_error)*distance.hi <= tolerance_squared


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


def _periodic_probe_station(chart, curve):
    """Full-turn fallback for a probe station with no centred lift, else None.

    A full-turn chart has a representative of every angle in each chart copy
    and ``AngularLoop.classify`` tests the query in every copy, so the
    certified periodic lift of the source station serves as well as a centred
    one. It is the station's own meridian only where the chart radius at the
    station height is positive: on a cone it is used for an exact line station
    strictly on the regular nappe (never at or beyond the apex).
    """
    if abs(chart.sweep) != exact(tau) or type(curve) not in (LinePath, LineRange, EllipticArc):
        return None
    if type(chart.support) is not Cylinder:
        point = _exact_line_station(chart, curve, Fraction(1, 2))
        if point is None:
            return None
        r0, r1 = _radii(chart.support)
        if r0+(r1-r0)*point[2]/chart.height <= 0:
            return None
    from .r4_default_ordering import periodic_coordinates

    try:
        return periodic_coordinates(chart, curve, Fraction(1, 2))
    except TrimMembershipRefusal:
        return None


def _probe_step(engine, chart, curve, tolerance, uv, quarter_turn, steps=32):
    endpoint = interval.Endpoint(chart, curve, Fraction(1, 2), 1)
    (du, dv), _ = endpoint.jet(engine)
    r0, r1 = _radii(chart.support)
    radius = interval._add(engine.box(r0), interval._scale(uv[1], r1-r0))
    angular = interval._product(radius, interval._scale(dv, chart.sweep))
    slant_squared = chart.height**2+(r1-r0)**2
    normal_length = engine.sqrt(interval._add(interval._square(angular),
                                               interval._scale(interval._square(du), slant_squared)))
    step = interval._divide(engine.box(steps*exact(tolerance)), normal_length)
    shift = interval._product(step, dv)
    height = interval._add(uv[1], interval._product(step, du))
    if quarter_turn:
        # The periodic lift is only the station's own side while the probe
        # turns by less than a quarter turn about the axis and stays on the
        # regular nappe (a negative chart radius is the opposite meridian).
        turn = interval._scale(shift, chart.sweep)
        probe_radius = interval._add(engine.box(r0), interval._scale(height, r1-r0))
        if not (max(abs(turn.lo), abs(turn.hi)) < engine.pi().lo/2 and probe_radius.lo > 0):
            raise _BudgetExhausted()
    return interval._sub(uv[0], shift), height


def _left_probe_segment(chart, curve, tolerance, steps=32):
    """``(station, probe)``: the chart boxes of the curve's station at 1/2 and of the point
    ``steps`` tolerances along the left chart normal."""
    engine = Canonical(1)
    try:
        uv = station_uv(chart, curve, Fraction(1, 2))
    except TrimMembershipRefusal:
        # Only after the centred lift refused; any failure keeps its refusal.
        uv = _periodic_probe_station(chart, curve)
        if uv is None:
            raise
        try:
            return uv, _probe_step(engine, chart, curve, tolerance, uv, True, steps)
        except (_BudgetExhausted, TrimMembershipRefusal):
            pass
        raise
    try:
        return uv, _probe_step(engine, chart, curve, tolerance, uv, False, steps)
    except _BudgetExhausted:
        chart.refuse("angular_cell_ownership", "left-hand probe cannot be certified")


def left_probe(chart, curve, tolerance):
    return _left_probe_segment(chart, curve, tolerance)[1]


#: Probe steps, in tolerances, tried in turn by ``certified_left_probe``: the
#: unchanged 32-tolerance step first, then halved down to two tolerances.
_PROBE_STEPS = (32, 16, 8, 4, 2)
#: Walk bounds of one clearance proof (segment piece x curve piece visits, depth).
_CLEARANCE_VISITS = 4096
_CLEARANCE_DEPTH = 60


def _curve_spans(chart, curve):
    """Spans of one boundary curve, lifted continuously through a full-turn seam."""
    span = _Span.bind(chart, curve)
    spans = ([replace(span, fold_side=side) for side in (0, 1)]
             if type(curve) is BezierQuadricCurve and curve.parameterization == "both_sine" else [span])
    if abs(chart.sweep) < exact(tau):
        return spans
    engine = Canonical(1)
    lifted = []
    for span in spans:
        if span.kind != "cylinder_branch":
            try:
                x, y, _ = span._point(engine, engine.box(Fraction(1, 2)))
                span = replace(span, reference=((x, y), _principal(engine, chart, x, y)))
            except _BudgetExhausted:
                pass                                  # the centred lift; a cut piece is never cleared
        lifted.append(span)
    return lifted


def _loop_pieces(chart, edge_ids, loop, check=None):
    """Clearance pieces ``(edge id or None, piece)`` of one cycle: its spans, and its connectors.

    A connector is the chart hull of a span's end and the next span's start, as in
    ``AngularLoop._classify``, which closes these gaps as boundary; on a full-turn
    chart the next start is moved to the end's chart copy (an unresolved copy is
    an unbounded piece and is never cleared).
    """
    spans = []
    for edge, path in zip(edge_ids, loop, strict=True):
        if check is not None:
            check()
        spans.extend((edge, span) for span in _curve_spans(chart, path.curve))
    pieces = list(spans)
    for (edge, span), (next_edge, following) in zip(spans, spans[1:]+spans[:1], strict=True):
        # The connector between the two fold sides of one both_sine branch is part of that edge
        # (its station at 1/2 lies on it); every other connector, a closing one included, is checked.
        owner = edge if edge == next_edge and (span.fold_side, following.fold_side) == (0, 1) else None
        if check is not None:
            check()
        pieces.append((owner, _Connector(chart, span, following)))
    return pieces


class _Connector:
    """The chart hull of a span's end and the next span's start, formed on first use (``box``); on a full-turn
    chart the next start is moved to the end's chart copy. None when it cannot be formed (an unbounded piece,
    never cleared). Its v range lies in the hull of the two spans' v ranges."""

    __slots__ = ("chart", "span", "following", "_box", "_made")

    def __init__(self, chart, span, following):
        self.chart, self.span, self.following, self._box, self._made = chart, span, following, None, False

    def box(self):
        if not self._made:
            chart = self.chart
            engine = Canonical(1)                     # each connector has its own arithmetic budget
            try:
                end = self.span.uv(engine, engine.box(1))
                start = self.following.uv(engine, engine.box(0))
                if abs(chart.sweep) >= exact(tau):
                    turns = _whole_turns(engine, chart, interval._sub(start[0], end[0]))
                    start = (interval._sub(start[0], interval._scale(_period(engine, chart), turns)), start[1])
                self._box = _hull(end, start)
            except _BudgetExhausted:
                self._box = None
            self._made = True
        return self._box


def probe_boundaries(chart, cycles, *, check=None):
    """Clearance pieces of the material cycles ``(edge ids, loop)``, bound once per arrangement;
    ``check`` (cancellation and predicate budget) is called per edge and per connector."""
    pieces = ProbePieces(piece for edge_ids, loop in cycles for piece in _loop_pieces(chart, edge_ids, loop, check))
    pieces.__dict__["_check"] = check
    return pieces


class ProbePieces(tuple):
    """Clearance pieces ``(edge id or None, piece)`` with an axial index built once, on first use (polling the
    ``check`` given to ``probe_boundaries`` per piece)."""

    @property
    def axial_index(self):
        index = self.__dict__.get("_axial_index")
        if index is None:
            index = self.__dict__["_axial_index"] = _AxialIndex([piece for _, piece in self],
                                                                self.__dict__.get("_check"))
        return index


def _axial_range(piece, directions=None):
    """Exact range of the chart coordinate v (local axial coordinate over the chart height) of every patch point
    of a clearance piece, or None when it is not bounded here. A span's patch points are its lifted curve points,
    whose v is the curve point's local axial coordinate over the height (affine), so the range of the controls
    (a polynomial's convex hull) or the ellipse centre plus or minus the sum of its axial semi-axis components
    encloses it; a connector is a fixed chart box."""
    if piece is None:
        return None
    if isinstance(piece, _Connector):
        # Only between two spans whose lifts are certainly continuous and away from the cut: otherwise the
        # connector may not be formable, and an unbounded piece is never cleared (it is always walked).
        directions = {} if directions is None else directions
        if abs(piece.chart.sweep) >= exact(tau):
            return None                               # a full-turn connector's chart copy may not be resolvable
        found = _centre_direction(piece.chart, directions)
        if found is None:
            return None
        for span in (piece.span, piece.following):
            key = ("ahead", id(span))
            if key not in directions:
                directions[key] = (span, _ahead(found[0], span, found[1]))
            if directions[key][1] is None:
                return None
        ranges = [_axial_range(piece.span), _axial_range(piece.following)]
        if None in ranges:
            return None
        return min(r[0] for r in ranges), max(r[1] for r in ranges)
    if not isinstance(piece, _Span):
        return piece[1].lo, piece[1].hi
    height = piece.chart.height
    if not height:
        return None
    if piece.kind == "polynomial":
        values = [control[2] for control in piece.coefficients]
        low, high = min(values), max(values)
    elif piece.kind == "ellipse":
        center, u, v, _, _ = piece.coefficients
        reach = abs(u[2])+abs(v[2])
        low, high = center[2]-reach, center[2]+reach
    else:
        return None
    low, high = low/height, high/height
    return (low, high) if low <= high else (high, low)


def _clearance_profile(piece, metric_error):
    """The v range of every box the clearance walk (``_piece_clear``) tests on ``piece``, independent of the probe
    segment, or None when the walk could not form them: a connector's box (None when it cannot be formed); a span's
    hull over a node of its dyadic parameter tree with the node's end lifts, down to the first node whose hull is
    formed, within the walk's visits (a node at depth d is visited once per segment piece, 2**d times) and depth.
    Also None where the walk's clearance could fail for another reason than the axial gap: a box reaching a
    negative radius (beyond a cone apex) or a metric error of 1 or more. Same arithmetic as the walk (a level-1
    engine is deterministic), so a segment whose v range is disjoint from this range is cleared by the walk at
    exactly these boxes."""
    if metric_error >= 1:
        return None
    if isinstance(piece, _Connector):
        if not piece._made and abs(piece.chart.sweep) < exact(tau):
            # The connector's box from the profiles' shared end lifts (the same as ``box`` forms).
            engine = Canonical(1)
            try:
                piece._box = _hull(_profile_uv(engine, piece.span, Fraction(1)),
                                   _profile_uv(engine, piece.following, Fraction(0)))
            except _BudgetExhausted:
                piece._box = None
            except TrimMembershipRefusal:
                return None                           # ``box`` raises it
            piece._made = True
        box = piece.box()
        if box is None:
            return None
        boxes = [box]
    else:
        engine, boxes, todo, visited = Canonical(1), [], [(Fraction(0), Fraction(1), 0)], 0
        while todo:
            t0, t1, depth = todo.pop()
            visited += 1 << depth
            if visited > _CLEARANCE_VISITS:
                return None
            engine = _renewed(engine)
            try:
                boxes.append(_hull(_profile_uv(engine, piece, t0, t1), _profile_uv(engine, piece, t0),
                                   _profile_uv(engine, piece, t1)))
                continue
            except _BudgetExhausted:
                pass
            except TrimMembershipRefusal:
                return None                           # the walk raises it
            if depth == _CLEARANCE_DEPTH:
                return None
            middle = (t0+t1)/2
            todo.extend(((middle, t1, depth+1), (t0, middle, depth+1)))
    r0, r1 = _radii(piece.chart.support)
    origin = Box(r0, r0)
    if any(interval._add(origin, interval._scale(box[1], r1-r0)).lo < 0 for box in boxes):
        return None
    return min(box[1].lo for box in boxes), max(box[1].hi for box in boxes)


def _index_range(piece, directions, metric_error):
    """The axial index range of a piece: its exact v range (``_axial_range``, a prefilter) widened to its
    clearance profile; None (always walked) without either."""
    bounds = _axial_range(piece, directions)
    if bounds is None or not isinstance(piece, (_Span, _Connector)):
        return bounds
    profile = _clearance_profile(piece, metric_error)
    if profile is None:
        return None
    return min(bounds[0], profile[0]), max(bounds[1], profile[1])


class _AxialIndex:
    """Pieces by their v range: a query returns, in their original order, the pieces whose range meets the query
    range, and every piece without a range. The index is a shortcut of the clearance walk and skips only what the
    walk would certify (owner decision 35): a span's or connector's range covers its exact v range and every box
    the walk tests on it (``_clearance_profile``), so a piece whose range is disjoint from the probe segment's v
    range (that of the walk's segment enclosure, ``_segment_box`` over [0, 1], which contains every segment piece
    the walk forms) is cleared by the walk at its first box per segment piece. What it skips is walk budget only:
    visits and cancellation polls. Sorted by the lower end with a max-of-upper tree: a query costs O(log n + k)."""

    def __init__(self, pieces, check=None):
        directions, errors, ranges = {}, {}, []
        for position, piece in enumerate(pieces):
            if check is not None:
                check()
            error = None
            if isinstance(piece, (_Span, _Connector)):
                key = ("metric", id(piece.chart))
                if key not in errors:
                    errors[key] = _metric_error(piece.chart.support)
                error = errors[key]
            ranges.append((_index_range(piece, directions, error), position))
        self.unbounded = [position for bounds, position in ranges if bounds is None]
        entries = sorted((bounds[0], bounds[1], position) for bounds, position in ranges if bounds is not None)
        self.lows = [entry[0] for entry in entries]
        self.entries = entries
        size = 1
        while size < max(1, len(entries)):
            size *= 2
        self.size = size
        tree = [None]*(2*size)
        for slot, entry in enumerate(entries):
            tree[size+slot] = entry[1]
        for node in range(size-1, 0, -1):
            children = [value for value in (tree[2*node], tree[2*node+1]) if value is not None]
            tree[node] = max(children) if children else None
        self.tree = tree

    def query(self, low, high):
        from bisect import bisect_right

        limit = bisect_right(self.lows, high)          # entries[:limit] start at or below the query's top
        found = list(self.unbounded)
        stack = [(1, 0, self.size)]
        while stack:
            node, first, last = stack.pop()
            if first >= limit or self.tree[node] is None or self.tree[node] < low:
                continue
            if last-first == 1:
                found.append(self.entries[first][2])
                continue
            middle = (first+last)//2
            stack.append((2*node+1, middle, last))
            stack.append((2*node, first, middle))
        return sorted(found)


def _segment_box(engine, start, end, lower, upper):
    """Enclosure of the chart segment from any point of ``start`` to any point of ``end``
    over the segment parameters [lower, upper] (the segment is linear in its parameter)."""
    def at(s):
        return tuple(interval._add(a, interval._scale(interval._sub(b, a), s)) for a, b in zip(start, end, strict=True))
    return _hull(at(lower), at(upper))


def _piece_clear(clearance, start, end, piece, check):
    """Whether every patch point of the chart segment start-end is certified at a positive
    metric distance from every patch point of ``piece`` (a span, or a fixed connector box);
    False when not proved within the walk bounds of this piece."""
    if check is not None:
        check()
    if isinstance(piece, _Connector):
        piece = piece.box()
    if piece is None:
        return False
    engine = Canonical(1)
    fixed = not isinstance(piece, _Span)
    todo = [(Fraction(0), Fraction(1), Fraction(0), Fraction(1), 0)]
    visited = 0
    while todo:
        if check is not None:
            check()
        visited += 1
        if visited > _CLEARANCE_VISITS:
            return False
        if engine.operations > _RENEW_OPERATIONS:
            engine = Canonical(engine.level)
        s0, s1, t0, t1, depth = todo.pop()
        try:
            box = piece if fixed else _hull(piece.uv(engine, engine.box(t0, t1)), piece.uv(engine, engine.box(t0)),
                                            piece.uv(engine, engine.box(t1)))
            if clearance._clear(engine, _segment_box(engine, start, end, s0, s1), box, 0):
                continue
        except _BudgetExhausted:
            pass
        if depth == _CLEARANCE_DEPTH:
            return False
        sm, tm = (s0+s1)/2, (t0+t1)/2
        halves = ((t0, t1),) if fixed else ((t0, tm), (tm, t1))
        todo.extend((a, b, c, d, depth+1) for a, b in ((s0, sm), (sm, s1)) for c, d in halves)
    return True


def certified_left_probe(chart, curve, boundaries, source, tolerance, decide, *, check=None):
    """Left probe of ``curve`` at 1/2 whose step is proved to cross no other boundary.

    Owner decision 15 (2026-12-09). ``boundaries`` (``probe_boundaries``) are the
    pieces of the material cycles whose classification decides ownership;
    ``source`` is the probed edge's id. A step is kept only when the straight chart segment from
    the station box to the probe box is certified at a positive patch distance
    from every span of those cycles except the source edge's, and from every
    connector the angular winding closes between consecutive spans. The probe
    then lies in the region left of the station or across the source edge
    itself, where the caller's classification refuses or is unchanged. Edges of
    discarded (negligible or non-material) cycles are out of scope: crossing them
    reaches no region that another kept cycle classifies differently.
    The unchanged 32-tolerance step is tried first, then halved down to two
    tolerances. ``decide(probe)`` returns the caller's decision for a cleared
    probe, or None when it is not decisive at that step (a classifier refusal
    counts as not decisive); the first decision is returned. A step whose probe
    cannot be constructed is skipped. When no step decides: the first
    construction refusal if no probe was constructed, else the first refusal
    raised by ``decide``, else the caller's ownership refusal if a cleared probe
    was not decisive, else a clearance refusal.
    Exact decisions only: no tolerance decides the clearance.
    """
    if isinstance(boundaries, ProbePieces):
        if check is not None and boundaries.__dict__.get("_check") is None:
            boundaries.__dict__["_check"] = check     # the index polls per piece as it forms their lifts
        index = boundaries.axial_index
    else:
        index = _AxialIndex([piece for _, piece in boundaries], check)
    clearance = AngularLoop(chart, (), _metric_error(chart.support))
    construction, constructed, cleared, undecided = None, False, False, None
    for steps in _PROBE_STEPS:
        if check is not None:
            check()
        try:
            station, probe = _left_probe_segment(chart, curve, tolerance, steps)
        except TrimMembershipRefusal as refusal:
            construction = construction or refusal
            continue
        constructed = True
        # The v range of the walk's own segment enclosure (it contains each segment piece the walk forms).
        span = _segment_box(None, station, probe, Fraction(0), Fraction(1))[1]
        candidates = (boundaries[position] for position in index.query(span.lo, span.hi))
        if not all(_piece_clear(clearance, station, probe, piece, check)
                   for edge, piece in candidates if edge is None or edge != source):
            continue
        cleared = True
        try:
            decision = decide(probe)
        except TrimMembershipRefusal as refusal:
            decision, undecided = None, undecided or refusal
        if decision is not None:
            return decision
    if not constructed:
        raise construction
    if undecided is not None:
        raise undecided
    if cleared:
        chart.refuse("angular_cell_ownership", "hole probe has no unique certified material owner")
    chart.refuse("angular_cell_ownership", "probe step crosses or cannot clear another boundary")
