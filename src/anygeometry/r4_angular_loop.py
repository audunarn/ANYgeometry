"""Certified membership of closed angular paths without an authored trim certificate."""
from __future__ import annotations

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


# --------------------------------------------------------------------- shortcut envelope (owner decision 38)
#
# The far runs (``AngularLoop._far_runs``) and the axial index (``_AxialIndex``) skip work of the full walks
# (``AngularLoop._classify``, ``_piece_clear``). They are taken only inside an envelope in which every refusal the
# walks could raise on a skipped piece provably cannot occur; outside it every piece is walked. The envelope is a
# set of magnitude bounds checked per chart and per span, with cheap exact checks (no sine, cosine or arctangent of
# a span's own data) where magnitude alone is not enough. The argument, step by step:
#
# A1 Arithmetic. The walks run on level-1 engines (``Canonical(1)``, outward rounding to a 2**-112 grid,
#    deterministic: the same inputs give the same enclosure), renewed past ``_RENEW_OPERATIONS`` at visit and span
#    boundaries, so the operation budget (200,000) is never reached by the few thousand operations of one lift. The
#    exact helpers (``interval._add`` ...) do not round. Chart data are exact (``exact`` start angle, ``Fraction``
#    sweep and height: checked), so v = z/height is exact.
# A2 Sine and cosine. At an exact argument x with |x| <= 2**22, ``engine.sincos`` forms (sin x, cos x) unless the
#    quotient x/(pi/2) (width below 2**-77: pi is enclosed within 2**-100) straddles a quadrant cut, i.e. unless x
#    lies within 2**-76 of an odd multiple of pi/4; ``section_sincos`` then halves x, which lies at least
#    pi/8 - 2**-76 from every such cut, so it never fails. The enclosures contain the true values and have width at
#    most ``_SINE_WIDTH`` = 2**-60 (reduction error below 2**-77, Taylor series in intervals at most e times that
#    plus 2**-100 of rounding and tail, at most four times more after the half-angle products; measured on this
#    platform: 2**-83, pinned by test_the_envelope_width_bounds_hold). ``_trig`` adds the half-width of the angle
#    box on each side and clips to [-1, 1]. The chart centre's own enclosure is formed once here exactly as
#    ``_lift`` forms it and its width is checked.
# A3 Arctangent. ``engine.atan2(across, along)`` with along.lo > 0 is atan(across/along): a division by a positive
#    box (rounding 2**-111) and ``atan``, which reduces every argument to |r| <= tan(pi/8) + 2**-100 < 1/2 where its
#    series converges within its term bound, so it never raises; the enclosure contains the true values and has
#    width at most ``_ATAN_GAIN`` times the input width plus ``_ATAN_WIDTH`` (straddling and large arguments are
#    split into point evaluations or 1/x of slope at most 1; the reduction x/(1+sqrt(1+x*x)) has slope at most 3/4,
#    the series at most 1.25, the doubling 2: below 2w + 2**-101; measured: 2w + 2**-103).
# A4 Lift. ``_lift`` raises only when along.lo <= 0 and across straddles 0 (A3), so along.lo > 0 is sufficient.
#    Polynomial spans: the walk's chart-local boxes (``_Span._point``, exact) are formed here exactly as the walk
#    forms them (any refusal there, such as a ray through the axis, leaves the span outside the envelope), and along
#    with the centre enclosure as ``_lift`` does: the check is exact. Ellipse spans (parameter angles at most
#    ``_ENVELOPE_ANGLE`` = 2**20, so A2 applies): every box the walk forms contains the true along values, which
#    ``_ahead`` bounds below by L >= radius/16 over the whole parameter range, and its width is at most
#    ``_spread(trig width)`` (the cosine and sine boxes of the span have width at most 2**-60 plus the parameter
#    angle range); L above that width proves along.lo > 0.
# A5 First visit. With the lifts of the span over [0, 1] and of its two ends formed (A4), the walks' first box is
#    formed; its v range is the exact z range over height (polynomial: formed here; ellipse: the centre's axial
#    coordinate plus or minus the axial axis components, as the cosine and sine boxes are clipped to [-1, 1]).
#    ``AngularLoop._clear`` of a box whose v range is disjoint from the query's returns True as soon as
#    (1 - metric error) times the squared axial gap exceeds the band (the radial and angular terms are not negative;
#    on a cone the box's radius must not be negative: checked on the v range), so a far span is cleared at its
#    first visit, without stations; a connector between two such spans is formed (end lifts, partial chart) and lies
#    in the hull of their v ranges.
# A6 Projection. The patch point of any lift box (``_local_patch``, used by the boundary and closure checks) is the
#    sine and cosine of start + u*sweep with |start| <= 2**20 and |u*sweep - sweep/2| <= pi: A2 applies, it never
#    fails, and an end beyond the query by more than the band is not on the boundary.
# A7 Closure. A far run continues only across a joint of two polynomial ends with identical point boxes, or of two
#    ends of one ellipse (equal centre and axes) at parameter angles g apart. The walk's closure check bounds the
#    patch distance of the end lift box from the hull of both lift boxes; both patch enclosures contain the patch
#    point of the end's true lift, so per coordinate the distance is at most the sum of their widths. A lift box
#    contains the true phase and has phase width w at most ``_ATAN_GAIN`` times the arctangent argument's width
#    plus ``_ATAN_WIDTH`` (A3, from the end's along and across boxes); the two true points are at most g (|u| + |v|)
#    apart and at least L (A4) from the axis, so their phases differ by at most (pi/2) g (|u| + |v|)/L < 2 g (...)/L
#    (chord and arc), and their axial coordinates by g (|u_z| + |v_z|). A patch box of phase width W has x and y
#    widths at most radius (2**-60 + W) (A2). The run continues only when (1 + metric error) times the resulting
#    bound (``_joint_bound``) is within the band.
# A8 Budget. A far span costs the walk exactly one visit; the classifier counts them against its visit limit and
#    polls cancellation per span. The clearance walk has per-piece limits that one visit never reaches.
#
# The shortcuts poll ``check`` (cancellation and predicate budget) fewer times than the full walks; this budget
# saving is accepted (owner decision 47).
#
#: Magnitude bound of the chart start angle and of an ellipse span's parameter start angle and sweep (A2, A6).
_ENVELOPE_ANGLE = 1 << 20
#: Width bound of a level-1 sine or cosine enclosure at an exact argument of magnitude at most 2**22 (A2).
_SINE_WIDTH = Fraction(1, 1 << 60)
#: Width bound of a level-1 arctangent: gain times the input width plus this (A3).
_ATAN_GAIN = 8
_ATAN_WIDTH = Fraction(1, 1 << 96)
#: Rounding of one level-1 division (two grid steps of 2**-112, generous).
_DIVISION_WIDTH = Fraction(1, 1 << 110)
#: Depth of the clearance walk's piece tree by which an indexed span's nodes are all formed (A8): at most
#: 1 + 4 + ... + 4**5 = 1365 visits, within ``_CLEARANCE_VISITS``.
_INDEX_DEPTH = 5


@dataclass(frozen=True, slots=True)
class _Envelope:
    """A chart inside the shortcut envelope: its centre's sine and cosine enclosures (formed as ``_lift`` forms
    them), its largest radius and metric error."""
    chart: object
    sine: Box
    cosine: Box
    radius: Fraction
    metric_error: Fraction
    # Level-1 enclosures of the sine and cosine of ``_ahead``'s anchor angles (deterministic, so a concurrent first
    # use stores equal values).
    anchors: dict = field(default_factory=dict, compare=False, repr=False)


def _chart_envelope(chart):
    """The chart's ``_Envelope``, or None outside the envelope (A1, A2, A6): exact chart data, a partial chart
    (|sweep| <= 6 < 2 pi), |start angle| <= 2**20, a nonzero height and radius, metric error below 1, and a centre
    enclosure formed within the width bound."""
    support = chart.support
    sweep, height = chart.sweep, chart.height
    if type(sweep) is not Fraction or type(height) is not Fraction or not height or not 0 < abs(sweep) <= 6:
        return None
    start = exact(support.start_angle)
    radius = max(abs(value) for value in _radii(support))
    error = _metric_error(support)
    if abs(start) > _ENVELOPE_ANGLE or not radius or error >= 1:
        return None
    try:
        sine, cosine = interval._sincos(Canonical(1), start+sweep/2)
    except _BudgetExhausted:
        return None
    if max(sine.hi-sine.lo, cosine.hi-cosine.lo) > _SINE_WIDTH:
        return None
    return _Envelope(chart, sine, cosine, radius, error)


@dataclass(frozen=True, slots=True)
class _Profile:
    """What the walks form at a span's first visit, within the envelope: ``low``, ``high`` bound the v range of its
    boxes and end lifts (A5); ``ends`` the ``_End`` at t = 0 and t = 1 (A7); ``single``: its first box is formed."""
    low: Fraction
    high: Fraction
    ends: tuple
    single: bool


@dataclass(frozen=True, slots=True)
class _End:
    """A span end for the closure bound (A7): ``key`` (polynomial: its point boxes; ellipse: centre and axes),
    ``angle`` (ellipse parameter angle, else None), the lift's phase width bound, the z box width bound, and for an
    ellipse the lower bound L ahead of the axis and the xy and axial Lipschitz rates."""
    key: tuple
    angle: Fraction | None
    phase: Fraction
    axial: Fraction
    lowest: Fraction = Fraction(0)
    rates: Fraction = Fraction(0)
    axial_rates: Fraction = Fraction(0)


def _phase_width(quotient):
    """Phase width bound of a lift whose arctangent argument has width at most ``quotient`` before rounding (A3)."""
    return _ATAN_GAIN*(quotient+_DIVISION_WIDTH)+_ATAN_WIDTH


def _joint_bound(envelope, end, start):
    """Bound of the walk's closure measure (squared patch distance, before the metric factor) of the connector from
    the lift of ``end`` to that of the next span's ``start``, or None when they are not joined here (A7)."""
    if end.key != start.key:
        return None
    if end.angle is None:
        turn = shift = Fraction(0)
    else:
        gap = abs(end.angle-start.angle)
        turn = 2*gap*end.rates/min(end.lowest, start.lowest)
        shift = gap*end.axial_rates
    radius = envelope.radius
    radial = radius*(_SINE_WIDTH+end.phase)+radius*(_SINE_WIDTH+turn+end.phase+start.phase)
    axial = end.axial+(shift+end.axial+start.axial)
    return 2*radial*radial+axial*axial


def _along(x, y, sine, cosine):
    """The along-centre box of a chart-local point box, as ``_lift`` forms it."""
    return interval._add(interval._product(x, cosine), interval._product(y, sine))


def _span_profile(span, envelope):
    """The span's ``_Profile`` inside the envelope, else None (the span is walked). Polynomial and ellipse spans of
    a partial chart only (no seam reference, chart copy or fold side).

    The clearance walk (``_piece_clear``) splits a piece node whose lift is not formed into halves, each tested
    against both halves of the segment, so a node at depth d is visited 2**d times; a formed node beyond the query
    is cleared (A5). Polynomial: that tree is formed here with the walk's own chart-local boxes, a node counted as
    formed only when along.lo > 0 for its box and both end points (A4; the walk may form more, so the visits counted
    are an upper bound and every node's v range is included). Ellipse: every node of depth at least D is formed,
    D the least depth whose parameter angle range keeps the along bound above the box width (A4), at most
    ``_INDEX_DEPTH``; the visits are at most 1 + 4 + ... + 4**D. ``single``: the root is formed (one visit), as
    the far runs need."""
    if (envelope is None or span.chart is not envelope.chart or span.reference is not None or span.copy
            or span.fold_side is not None):
        return None
    chart = span.chart
    height = chart.height
    sine, cosine = envelope.sine, envelope.cosine
    if span.kind == "polynomial":
        engine = Canonical(1)
        points = {}

        def point(t):
            if t not in points:
                points[t] = span._point(engine, engine.box(t))
            return points[t]
        try:
            boxes, todo, visits, single = [], [(Fraction(0), Fraction(1), 0)], 0, None
            while todo:
                t0, t1, depth = todo.pop()
                visits += 1 << depth
                if visits > _CLEARANCE_VISITS:
                    return None
                node = (span._point(engine, engine.box(t0, t1)), point(t0), point(t1))
                boxes.extend(node)
                formed = all(_along(x, y, sine, cosine).lo > 0 for x, y, _ in node)
                single = formed if single is None else single
                if formed:
                    continue
                if depth == _INDEX_DEPTH:
                    return None
                middle = (t0+t1)/2
                todo.extend(((middle, t1, depth+1), (t0, middle, depth+1)))
        except (_BudgetExhausted, TrimMembershipRefusal):
            return None
        ends = []
        for x, y, z in (points[Fraction(0)], points[Fraction(1)]):
            along = _along(x, y, sine, cosine)
            across = interval._sub(interval._product(y, cosine), interval._product(x, sine))
            quotient = ((across.hi-across.lo)/along.lo
                        + max(abs(across.lo), abs(across.hi))*(along.hi-along.lo)/(along.lo*along.lo))
            ends.append(_End(("point", x, y, z), None, _phase_width(quotient), z.hi-z.lo))
        heights = [interval._scale(z, 1/height) for _, _, z in boxes]
        low, high = min(box.lo for box in heights), max(box.hi for box in heights)
    elif span.kind == "ellipse":
        center, u, v, start, sweep = span.coefficients
        if max(abs(start), abs(sweep)) > _ENVELOPE_ANGLE:
            return None
        bound = _ahead(span, envelope)
        if bound is None:
            return None
        scale = max(abs(sine.lo), abs(sine.hi), abs(cosine.lo), abs(cosine.hi))
        error = max(sine.hi-sine.lo, cosine.hi-cosine.lo)
        rates = abs(u[0])+abs(v[0])+abs(u[1])+abs(v[1])
        reach = abs(center[0])+abs(center[1])+rates

        def spread(width):
            # Width bound of the along and across boxes when the span's cosine and sine boxes have ``width``.
            return rates*width*scale+reach*error
        depth = next((depth for depth in range(_INDEX_DEPTH+1)
                      if bound > spread(_SINE_WIDTH+abs(sweep)/(1 << depth))), None)
        if depth is None:
            return None
        single = depth == 0
        point = spread(_SINE_WIDTH)
        lowest = bound-point
        phase = _phase_width(2*point*reach*scale/(lowest*lowest))
        axial_rates = abs(u[2])+abs(v[2])
        ends = tuple(_End(("ellipse", center, u, v), start+sweep*t, phase, _SINE_WIDTH*axial_rates, bound, rates,
                          axial_rates) for t in (0, 1))
        heights = interval._scale(Box(center[2]-axial_rates, center[2]+axial_rates), 1/height)
        low, high = heights.lo, heights.hi
    else:
        return None
    if type(chart.support) is not Cylinder:
        # A cone box beyond the apex (negative radius) is not cleared by ``_clear`` (A5).
        r0, r1 = _radii(chart.support)
        if min(r0+(r1-r0)*low, r0+(r1-r0)*high) < 0:
            return None
    return _Profile(low, high, tuple(ends), single)


def _coarse(box):
    """``box`` rounded outward to a 2**-64 grid (a valid enclosure with shorter fractions)."""
    return Box(Fraction(math.floor(box.lo*(1 << 64)), 1 << 64), Fraction(math.ceil(box.hi*(1 << 64)), 1 << 64))


def _ahead(span, envelope):
    """A lower bound of at least a sixteenth of the support's largest radius of the along-centre component of every
    point of the ellipse ``span`` (local frame; the envelope encloses the sine and cosine of the chart centre's
    angle), or None. The value at an anchor angle on a 1/64 grid (one sine and cosine per anchor, held by the
    envelope; enclosures rounded outward to 2**-64 for speed) less the Lipschitz bound |u.d| + |v.d| times the parameter's largest distance from the anchor. Other
    kinds: None."""
    if span.kind != "ellipse":
        return None
    sine, cosine = _coarse(envelope.sine), _coarse(envelope.cosine)
    # Only a bound of at least a sixteenth of the support's largest radius counts: a lift whose along component
    # is certified positive at a far smaller scale may still not be formable (Codex re-review of 61c50d6).
    floor = max(abs(radius) for radius in _radii(span.chart.support))/16

    def largest(x, y):
        return max(abs(x*cosine.lo+y*sine.lo), abs(x*cosine.hi+y*sine.hi),
                   abs(x*cosine.lo+y*sine.hi), abs(x*cosine.hi+y*sine.lo))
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
        if anchor not in envelope.anchors:
            engine = Canonical(1)
            try:
                envelope.anchors[anchor] = tuple(_coarse(box) for box in engine.sincos(engine.box(anchor)))
            except _BudgetExhausted:
                envelope.anchors[anchor] = None
        if envelope.anchors[anchor] is None:
            return None
        anchor_sine, anchor_cosine = envelope.anchors[anchor]
        along = interval._add(offset, interval._add(interval._product(anchor_cosine, first),
                                                    interval._product(anchor_sine, second)))
        value = along.lo-rate*max(abs(a-anchor), abs(b-anchor))
        if value <= 0:
            return None
        bound = value if bound is None else min(bound, value)
    return bound if bound >= floor else None


@dataclass(frozen=True, slots=True)
class AngularLoop:
    chart: object
    spans: tuple
    metric_error: Fraction
    # The chart's envelope and the spans' query-independent profiles, formed on first use by ``_far_runs``
    # (``_chart_envelope``, ``_span_profile``; deterministic, so a concurrent first use stores equal values).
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
        sizes = [len(group) for group in groups]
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
        for span, (first, last), (connector, _, following), distant, size in zip(spans, partitions, connectors, far,
                                                                                  sizes, strict=True):
            polygon.append(tuple(_midpoint(b) for b in first))
            todo = [(Fraction(0), Fraction(1), first, last, 0)]
            if distant:
                polygon.append(tuple(_midpoint(b) for b in last))
                todo = []
                # The walk visits each span of a far run exactly once (envelope A5, A8): same polls, same limit.
                for _ in range(size):
                    if check is not None:
                        check()
                    visited += 1
                if visited > 4096:
                    raise _BudgetExhausted()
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

        A run is a shortcut of the span walk, taken only inside the envelope (owner decision 38, argument A1-A8
        above ``_Envelope``): every span of it has a ``_Profile`` (its first box and end lifts are formed and their
        v range is beyond the query by more than the band, so the walk clears it at its first visit, clears the
        connectors between such spans and finds no end on the boundary), and every inner joint joins identical end
        point boxes whose closure bound is within the band (A7). The chord then keeps the walk polygon's winding
        (all the replaced vertices lie in a half-plane without the query); the classifier still counts the run's
        visits and polls per span (A8). Cylinders only; outside the envelope every span is walked."""
        chart = self.chart
        singles = [[span] for span in spans]
        if type(chart.support) is not Cylinder:
            return singles
        envelope = self._envelope()
        if envelope is None:
            return singles
        height = abs(chart.height)
        factor = 1-self.metric_error

        def side(position, span):
            profile = self._profile(position, span, envelope, check)
            if profile is None or not profile.single:
                return 0
            if profile.low > query.hi and factor*((profile.low-query.hi)*height)**2 > tolerance_squared:
                return 1
            if profile.high < query.lo and factor*((query.lo-profile.high)*height)**2 > tolerance_squared:
                return -1
            return 0

        groups, previous = [], 0
        for position, span in enumerate(spans):
            current = side(position, span)
            # A run continues only across a joint the walk's closure check passes (A7): its inner connectors are
            # not checked by the walk.
            if current and current == previous and self._joint_closes(position, tolerance_squared):
                groups[-1].append(span)
            else:
                groups.append([span])
            previous = current
        # A one-span group stays walked span by span (unchanged).
        return groups

    def _envelope(self):
        """``_chart_envelope`` of the loop's chart, formed once per loop."""
        if "envelope" not in self.profiles:
            self.profiles["envelope"] = _chart_envelope(self.chart)
        return self.profiles["envelope"]

    def _profile(self, position, span, envelope, check=None):
        """``_span_profile`` of the span at ``position``, formed once per loop (polled per span)."""
        key = ("span", position)
        if key not in self.profiles:
            if check is not None:
                check()
            self.profiles[key] = _span_profile(span, envelope)
        return self.profiles[key]

    def _joint_closes(self, position, tolerance_squared):
        """Whether the joint from span ``position``-1 to span ``position`` (both profiled) joins identical end point
        boxes whose closure bound passes the walk's band test (A7)."""
        before, after = (self.profiles.get(("span", index)) for index in (position-1, position))
        if before is None or after is None:
            return False
        bound = _joint_bound(self.profiles["envelope"], before.ends[1], after.ends[0])
        return bound is not None and (1+self.metric_error)*bound <= tolerance_squared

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


def _index_range(piece, profile):
    """The axial index range of a clearance piece: a span's profile range, a connector's hull of its two spans'
    profile ranges (A5); None (always walked) for every other piece. A fixed box has no range (owner decision 47):
    the walk's radius check (a box past a cone's apex is never cleared) is not made here. ``profile(span)`` is the
    span's ``_Profile`` or None."""
    if isinstance(piece, _Connector):
        found = [profile(piece.span), profile(piece.following)]
        if None in found:
            return None
        return min(item.low for item in found), max(item.high for item in found)
    if isinstance(piece, _Span):
        found = profile(piece)
        return None if found is None else (found.low, found.high)
    return None


class _AxialIndex:
    """Pieces by their v range: a query returns, in their original order, the pieces whose range meets the query
    range, and every piece without a range. The index is a shortcut of the clearance walk and skips only what the
    walk would certify (owner decision 35): a span's or connector's range covers its exact v range and every box
    the walk tests on it (``_clearance_profile``), so a piece whose range is disjoint from the probe segment's v
    range (that of the walk's segment enclosure, ``_segment_box`` over [0, 1], which contains every segment piece
    the walk forms) is cleared by the walk at its first box per segment piece. What it skips is walk budget only:
    visits and cancellation polls. Sorted by the lower end with a max-of-upper tree: a query costs O(log n + k)."""

    def __init__(self, pieces, check=None):
        envelopes, profiles = {}, {}

        def profile(span):
            # Per span object and chart, held so their ids are not reused during the build.
            key = id(span)
            if key not in profiles:
                chart = span.chart
                if id(chart) not in envelopes:
                    envelopes[id(chart)] = (chart, _chart_envelope(chart))
                profiles[key] = (span, _span_profile(span, envelopes[id(chart)][1]))
            return profiles[key][1]
        ranges = []
        for position, piece in enumerate(pieces):
            if check is not None:
                check()
            ranges.append((_index_range(piece, profile), position))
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
