"""Certified membership of closed angular paths without an authored trim certificate."""

from contextvars import ContextVar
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
from .surfaces import Cone, Cylinder


# Operations after which the membership walk continues on a fresh engine.
_RENEW_OPERATIONS = 100_000

# A query station's own error (``contains_station``): ``AngularLoop.classify`` then decides
# Boundary within ``tolerance - error`` and clearance beyond ``tolerance + error``, so its verdict
# holds for every point within ``error`` of the station, or it refuses.
_STATION_ERROR = ContextVar("r4_angular_station_error", default=0)
_SPAN_MEMO = 1 << 14     # entries per span before its memo is cleared

# ``AngularLoop.bind`` results by (id(chart), id(loop)), holding both objects.
_BOUND = {}


def _rho_terms(center, u, v):
    """The exact coefficients of rho^2 = A + B cos + C sin + D cos 2a + E sin 2a of an ellipse
    in chart coordinates, and the bound on the derivative of the right-hand side."""
    (cx, cy, _), (ux, uy, _), (vx, vy, _) = center, u, v
    uu, vv = ux*ux+uy*uy, vx*vx+vy*vy
    terms = (cx*cx+cy*cy+(uu+vv)/2, 2*(cx*ux+cy*uy), 2*(cx*vx+cy*vy), (uu-vv)/2, ux*vx+uy*vy)
    return terms, abs(terms[1])+abs(terms[2])+2*abs(terms[3])+2*abs(terms[4])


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


def _radial_error(engine, chart, point, rho, scale=None):
    """World distance bound between chart-local points and the patch points of their lifts.

    ``scale`` is ``sqrt(1 + metric error)`` rounded up, when the caller has it already."""
    z = point[2]
    r0, r1 = _radii(chart.support)
    radius = interval._add(engine.box(r0), interval._scale(z, (r1-r0)/chart.height))
    if radius.lo < 0:
        raise _BudgetExhausted()            # beyond an apex the patch point is not radial
    residual = engine.sub(rho, radius)
    if scale is None:
        scale = engine.sqrt(1+_metric_error(chart.support)).hi
    return max(abs(residual.lo), abs(residual.hi))*scale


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
    # The source curve of a polynomial or elliptic span, whose evaluator's published output
    # it encloses (owner decision 26).
    source: object = None
    # sqrt(1 + metric error) rounded up, set once per loop (``AngularLoop.bind``).
    scale: Fraction | None = None
    # Per chart-local coordinate, the published deviation from the exact curve (``None``:
    # not computed yet; polynomial and elliptic loop spans get it at bind).
    widths: tuple | None = None
    # Enclosures already formed, by engine level, parameter box with its endpoint types (a
    # float and a Fraction box of equal value enclose apart; Codex r12 LOW) and ``radial``: a walk
    # revisits the same boxes for every query on a loop. Each one depends only on the span and
    # those keys (``Canonical`` is deterministic per level); refusals are never stored. Not an
    # init field, so ``replace`` starts a fresh memo.
    _memo: dict = field(default_factory=dict, init=False, compare=False, hash=False, repr=False)

    @classmethod
    def bind(cls, chart, curve):
        if type(curve) in (LinePath, LineRange, BezierPath):
            if type(curve) is LineRange:
                controls = tuple(curve.exact_point(t) for t in (0, 1))
            else:
                controls = (curve.start, curve.end) if type(curve) is LinePath else curve.controls
            local = tuple(_coordinates(p, chart.origin, chart.frame) for p in controls)
            return cls(chart, local, "polynomial", source=curve)
        if type(curve) is EllipticArc:
            center = _coordinates(curve.center, chart.origin, chart.frame)
            u, v = (tuple(exact_dot(vector, basis) for basis in chart.frame)
                    for vector in (curve.u_vector, curve.v_vector))
            return cls(chart, (center, u, v, exact(curve.start_angle), exact(curve.sweep_angle)), "ellipse",
                       source=curve)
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

        The lift keeps the angle and height of a point and drops its radius. A span encloses
        its evaluator's published output (owner decisions 13, 19 and 26), and a chord or a
        published point can lie off the support; the dropped radial part is returned so that
        closure, clearance and boundary decisions see it (Codex round 6 HIGH 2, round 8 HIGH 2).
        """
        return self.uv_rho(engine, t)[:2]

    def uv_rho(self, engine, t, *, radial=True):
        """``uv_radial``, the box of the enclosed points' radii (``None``: on the support) and
        the part of the error that ``rho`` does not cover (a published point off an axis ray).

        ``radial=False`` leaves the radial error out (``None``): the walk measures clearance
        from ``rho`` itself."""
        if self.kind == "cylinder_branch":
            return self.uv(engine, t), 0, None, 0
        key = ("uv_rho", engine.level, type(t.lo), t.lo, type(t.hi), t.hi, radial)
        found = self._memo.get(key)
        if found is None:
            found = self._remember(key, self._uv_rho(engine, t, radial))
        return found

    def _remember(self, key, value):
        if len(self._memo) >= _SPAN_MEMO:
            self._memo.clear()
        self._memo[key] = value
        return value

    def _uv_rho(self, engine, t, radial):
        lifted, point, extra, rho = self._points(engine, t)
        u, v = self._lifted(engine, lifted)
        if self.copy:
            u = interval._add(u, interval._scale(_period(engine, self.chart), self.copy))
        x, y, z = point
        if rho is None:
            rho = engine.sqrt(engine.add(engine.square(x), engine.square(y)))
        # A box that holds the axis keeps the published displacement off the ray for clearance:
        # rho bounds the radius, not the angle (Codex r10 HIGH 3).
        clear = extra if extra is not None else self._ray_extra(engine)
        if not radial:
            return (u, v), None, rho, clear
        if extra is not None:
            return (u, v), _radial_error(engine, self.chart, point, rho, self.metric_scale(engine))+extra, rho, extra
        # The box holds the axis and the ray stands in for the angle: a point and its patch
        # point lie at one height, within rho and |radius| of the axis. Clearance needs no
        # angle there (the box's least radius is zero).
        r0, r1 = _radii(self.chart.support)
        radius = interval._add(engine.box(r0), interval._scale(z, (r1-r0)/self.chart.height))
        reach = rho.hi+max(abs(radius.lo), abs(radius.hi))
        return (u, v), reach*self.metric_scale(engine), rho, clear

    def _ray_extra(self, engine):
        """Twice the planar published deviation: the world displacement a published point off
        an axis ray may add to the ray's exact angle."""
        return 2*sum(self.published_widths(engine)[:2])*self.metric_scale(engine)

    def metric_scale(self, engine):
        if self.scale is not None:
            return self.scale
        return engine.sqrt(1+_metric_error(self.chart.support)).hi

    def _planar(self, engine, deviation):
        """Bounds, per chart-local coordinate, of a world deviation given per world coordinate."""
        return tuple(sum(abs(basis[i])*deviation[i] for i in range(3)) for basis in self.chart.frame)

    def published_widths(self, engine):
        """Chart-local bounds of the source evaluator's deviation from the exact curve."""
        if self.widths is not None:
            return self.widths
        from .r4_published_span import ellipse_deviation, line_deviation

        if type(self.source) is EllipticArc:
            return self._planar(engine, ellipse_deviation(self.source))
        return self._planar(engine, line_deviation(self.source))

    def with_widths(self, engine):
        if self.source is None or (self.kind == "polynomial" and len(self.coefficients) != 2):
            return self
        try:
            return replace(self, widths=self.published_widths(engine))
        except _BudgetExhausted:
            return self                     # refused where a deviation is first needed

    def end_point(self, engine, t):
        """Chart-local box of the points the span stands for at ``t`` (``None``: cylinder branch)."""
        if self.kind == "cylinder_branch":
            return None
        return self._points(engine, t)[1]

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
        return self._points(engine, t)[0]

    def _points(self, engine, t):
        """``(lifted, point, extra, rho)``: the enclosure to lift, the enclosure of the points
        themselves, a world distance bound between each point and a point of ``lifted``'s
        angle with the same radius and height, and a box of the points' radii (``None``: take
        it from ``point``).

        ``lifted`` is ``point`` with ``extra`` 0, except on an axis ray, where the exact ray
        stands in for the angle: ``extra`` is then twice the published deviation from the exact
        line (a point at distance d from a point on the ray is within 2d of the ray's point at
        its own radius), or ``None`` when the box holds the axis.
        """
        key = ("points", engine.level, type(t.lo), t.lo, type(t.hi), t.hi)
        found = self._memo.get(key)
        if found is None:
            found = self._remember(key, self._enclose(engine, t))
        return found

    def _enclose(self, engine, t):
        chart = self.chart
        if self.kind == "bezier_quadric":
            from .r4_branch_station import branch_jet

            if self.fold_side is not None:
                t = Box((self.fold_side+t.lo)/2, (self.fold_side+t.hi)/2)
            point, = branch_jet(engine, self.coefficients[0], t, order=0, fold_side=self.fold_side)
            point = _local_point(chart, point)
            return point, point, 0, None
        if self.kind == "quadric":
            from .r4_quadric_station import fold_branch_enclosure, linear_branch_enclosure

            curve = self.coefficients[0]
            enclose = linear_branch_enclosure if curve.parameterization == "linear" else fold_branch_enclosure
            point = _local_point(chart, enclose(engine, curve, t))
            return point, point, 0, None
        if self.kind == "ellipse":
            return self._ellipse(engine, t)
        controls = self.coefficients
        if len(controls) == 2:
            first, last = controls
            point = self._published(engine, t, tuple(
                interval._add(engine.box(a), interval._scale(t, b-a)) for a, b in zip(first, last, strict=True)))
            rho = self._segment_rho(engine, t, first, last)
            if first[0]*last[1] == first[1]*last[0] and exact_dot(first[:2], last[:2]) >= 0:
                ray = first if any(first[:2]) else last
                for end, touches in ((first, t.lo == 0), (last, t.hi == 1)):
                    if touches and not any(end[:2]):
                        r0, r1 = _radii(chart.support)
                        if r0+(r1-r0)*end[2]/chart.height:
                            chart.refuse("angular_loop_lift", "boundary meets an axis without a native apex")
                if any(ray[:2]):
                    from .r4_published_span import line_deviation

                    lifted = engine.box(ray[0]), engine.box(ray[1]), point[2]
                    x, y, _ = point
                    if self.source is None:
                        return lifted, point, 0, rho
                    if x.lo <= 0 <= x.hi and y.lo <= 0 <= y.hi:
                        return lifted, point, None, rho
                    # The deviation in the chart's x and y (z is in the box itself).
                    planar = sum(self.published_widths(engine)[:2])
                    return lifted, point, 2*planar*self.metric_scale(engine), rho
            return point, point, 0, rho
        nets = tuple(tuple(engine.box(value) for value in row) for row in controls)
        while len(nets) > 1:
            nets = tuple(tuple(interval._add(x, interval._product(t, interval._sub(y, x)))
                               for x, y in zip(a, b, strict=True)) for a, b in zip(nets, nets[1:]))
        point = self._published(engine, t, nets[0])
        return point, point, 0, None

    def _segment_rho(self, engine, t, first, last):
        """Radii of a two-point span over ``t``: the exact range of the quadratic |a + t d|^2 in the
        chart's x and y, widened by the published deviation."""
        a, d = first[:2], (last[0]-first[0], last[1]-first[1])
        ad, dd = a[0]*d[0]+a[1]*d[1], d[0]*d[0]+d[1]*d[1]
        candidates = [t.lo, t.hi]
        if dd and t.lo < -ad/dd < t.hi:
            candidates.append(-ad/dd)
        values = [a[0]*a[0]+a[1]*a[1]+2*s*ad+s*s*dd for s in candidates]
        rho = engine.sqrt(Box(min(values), max(values)))
        if self.source is None:
            return rho
        from .r4_published_span import float_parameters

        if float_parameters(t) is None:
            return rho
        width = sum(self.published_widths(engine)[:2])
        return Box(max(0, rho.lo-width), rho.hi+width)

    def _ellipse(self, engine, t):
        """The elliptic span over ``t``: exact enclosure, published widening, and its radii from
        the trigonometric polynomial rho^2 = A + B cos + C sin + D cos 2a + E sin 2a in mean-value
        form (exact for a circle about the axis)."""
        from .r4_published_span import ellipse_published_range, float_parameters

        chart = self.chart
        center, u, v, angle, sweep = self.coefficients
        middle = angle+sweep*(t.lo+t.hi)/2
        width = abs(sweep)*(t.hi-t.lo)/2
        at = section_sincos(engine, middle) if middle else (engine.box(0), engine.box(1))
        sine, cosine = (Box(max(-1, value.lo-width), min(1, value.hi+width)) for value in at)
        point = tuple(interval._add(engine.box(c), interval._add(interval._scale(cosine, a), interval._scale(sine, b)))
                      for c, a, b in zip(center, u, v, strict=True))
        terms, slope = self._memo.get("rho terms") or self._remember("rho terms", _rho_terms(center, u, v))
        s_m, c_m = at
        double = (interval._sub(interval._square(c_m), interval._square(s_m)),
                  interval._scale(interval._product(s_m, c_m), 2))
        value = engine.box(terms[0])
        for k, trig in zip(terms[1:], (c_m, s_m, *double), strict=True):
            value = interval._add(value, interval._scale(trig, k))
        rho = engine.sqrt(Box(max(0, value.lo-slope*width), max(0, value.hi+slope*width)))
        if self.source is not None:
            ends = float_parameters(t)
            if ends is not None and ends[0] == ends[1]:
                # One binary64 parameter: the published point itself.
                point = _hull(point, _local_point(chart, ellipse_published_range(engine, self.source, t)))
                rho = None
            elif ends is not None:
                widths = self.published_widths(engine)
                point = tuple(Box(box.lo-w, box.hi+w) for box, w in zip(point, widths, strict=True))
                rho = Box(max(0, rho.lo-widths[0]-widths[1]), rho.hi+widths[0]+widths[1])
        return point, point, 0, rho

    def _published(self, engine, t, point):
        """Hull a polynomial span's exact enclosure with its evaluator's published output over ``t``."""
        from . import r4_published_span as published

        curve = self.source
        if curve is None:
            return point
        bound = {LinePath: published.line_published_range, LineRange: published.line_range_published_range,
                 BezierPath: published.bezier_published_range}[type(curve)]
        world = bound(curve, t)
        if world is None:
            return point
        return _hull(point, _local_point(self.chart, world))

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


def _snapshot(loop):
    """The curves of ``loop`` with bitwise snapshots of their storage, or ``None`` (not cacheable)."""
    curves = tuple(path.curve for path in loop)
    keys = _snapshot_keys(curves)
    return None if keys is None else (curves, keys)


def _same_snapshot(first, second):
    """Whether two ``_snapshot`` results show the same curves with equal storage."""
    return (first is not None and second is not None and len(first[0]) == len(second[0])
            and all(a is b for a, b in zip(first[0], second[0])) and first[1] == second[1])


def _snapshot_keys(curves):
    from .r4_published_span import stored_geometry

    keys = []
    for curve in curves:
        if type(curve) in (LinePath, LineRange, BezierPath, EllipticArc):
            try:
                keys.append(stored_geometry(curve))
            except _BudgetExhausted:
                return None
        else:
            keys.append(None)       # the other curve types normalise to immutable storage
    return tuple(keys)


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
    # Query-independent span ends, computed on first use (deterministic, so a race only repeats work).
    # Not an init field: ``replace`` with other spans must not inherit them (Codex r12 HIGH 2).
    _memo: dict = field(default_factory=dict, init=False, compare=False, hash=False, repr=False)

    @classmethod
    def bind(cls, chart, loop):
        """Bind ``loop`` on ``chart``; a repeated bind of the same two objects reuses the result
        (both are immutable; the identity check rules out a recycled id)."""
        key = id(chart), id(loop)
        snapshot = _snapshot(loop)
        entry = _BOUND.get(key)
        # Paths may be replaced and stored rows changed in place, so a hit also needs the same
        # curves with bitwise equal storage (Codex r10 HIGH 4); a curve without a snapshot
        # is not cached.
        if (snapshot is not None and entry is not None and entry[0] is chart and entry[1] is loop
                and _same_snapshot(entry[2], snapshot)):
            return entry[3]
        bound = cls._bind(chart, loop)
        bound._memo["snapshot"] = loop, snapshot
        if snapshot is not None:
            if len(_BOUND) >= 512:
                _BOUND.clear()
            _BOUND[key] = chart, loop, snapshot, bound
        return bound

    @classmethod
    def _bind(cls, chart, loop):
        require_single_turn(chart.sweep, (chart.face_id,))
        error = _metric_error(chart.support)
        if len(loop) < 2 or error >= 1:
            chart.refuse("angular_loop_source", "closed angular chart and positive metric needed")
        spans = []
        engine = Canonical(1)
        scale = engine.sqrt(1+error).hi
        for path in loop:
            if type(path.curve) in (CylinderIntersectionCurve, BezierQuadricCurve):
                # Owner decision 26 asks loop spans to enclose their evaluator's published output;
                # these two evaluators have no published-output bound yet (no ordinary test reaches
                # them in a loop), so their loops refuse instead.
                chart.refuse("angular_loop_source",
                             f"{type(path.curve).__name__} span has no published-output bound")
            if type(path.curve) in (LinePath, LineRange, BezierPath, EllipticArc):
                from .r4_published_span import stored_geometry

                try:
                    stored_geometry(path.curve)
                except _BudgetExhausted:
                    # The published-output model needs binary64 storage (Codex r10 HIGH 2).
                    chart.refuse("angular_loop_source",
                                 f"{type(path.curve).__name__} span is not stored as binary64")
            spans.append(replace(_Span.bind(chart, path.curve), scale=scale).with_widths(engine))
        return cls(chart, tuple(spans), error)

    def classify(self, uv, tolerance, *, check=None):
        self._require_bound_storage()
        verdict = self._classify_bound(uv, tolerance, check)
        # The walk's ``check`` may itself change the loop (Codex r12 HIGH 1).
        self._require_bound_storage()
        return verdict

    def _require_bound_storage(self):
        """Spans, ends and seam boxes describe the loop seen at bind: the same paths and curves
        with bitwise equal storage (Codex r11 HIGH 1, r12 HIGH 1)."""
        bound = self._memo.get("snapshot")
        if bound is None:
            return                      # bound without ``bind`` (no live loop to compare)
        loop, snapshot = bound
        if snapshot is None or not _same_snapshot(snapshot, _snapshot(loop)):
            self.chart.refuse("angular_loop_source", "loop storage changed after the bind")

    def _classify_bound(self, uv, tolerance, check):
        engine = Canonical(1)
        uv = tuple(engine.box(v) for v in uv)
        chart = self.chart
        tolerance = exact(tolerance)
        error = _STATION_ERROR.get()
        if tolerance-error < 0:
            chart.refuse("angular_loop_membership", "membership band must be nonnegative")
        try:
            return self._classify(engine, uv, tolerance-error, check, outer=tolerance+error)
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

    def _ends(self, engine, spans):
        """Per span, the (uv, radial error) and the point box at its two ends."""
        result = []
        for span in spans:
            ends = []
            for t in (engine.box(0), engine.box(1)):
                if span.kind == "cylinder_branch":
                    ends.append((span.uv_radial(engine, t), None))
                    continue
                (uv, error, _rho, _extra) = span.uv_rho(engine, t)
                ends.append(((uv, error), span.end_point(engine, t)))
            result.append(tuple(ends))
        return tuple(result)

    def _classify(self, engine, uv, tolerance, check, *, outer=None):
        """``tolerance`` decides Boundary; clearance must exceed ``outer`` (default ``tolerance``)."""
        chart = self.chart
        outer = tolerance if outer is None else outer
        relative = interval._scale(interval._sub(uv[0], engine.box(Fraction(1, 2))), chart.sweep)
        pi = engine.pi()
        full_turn = abs(chart.sweep) >= exact(tau)
        spans = self.spans
        if full_turn:
            # Every angle has a representative in each chart copy; the spans
            # are chained through the seam and the query is tested in each copy.
            cut = False
            if "seam" not in self._memo:
                self._memo["seam"] = self._seam_spans(engine)
            spans = self._memo["seam"]
        else:
            if relative.lo > pi.hi or relative.hi < -pi.hi:
                return "Exterior"
            # A query at the angular cut opposite the chart centre has two chart
            # representatives. Its patch point is still exact, so the boundary
            # band and the walk below are metric; only the final polygon side
            # needs one representative and is replaced by the angular hull test.
            cut = max(abs(relative.lo), abs(relative.hi)) >= pi.lo
        target = _local_patch(engine, chart, uv)
        # Each end: (uv, radial error), see ``_Span.uv_radial``, and its point box.
        if "ends" not in self._memo:
            self._memo["ends"] = self._ends(engine, spans)
        ends = self._memo["ends"]
        partitions = tuple((first, last) for (first, _), (last, _) in ends)
        points = tuple((first, last) for (_, first), (_, last) in ends)
        connectors = tuple((_hull(last, first), last, first, last_error, first_error)
                           for ((_, (last, last_error)), ((first, first_error), _))
                           in zip(partitions, partitions[1:]+partitions[:1], strict=True))
        for (box, last, first, last_error, first_error), (_, last_point), (first_point, _) in zip(
                connectors, points, points[1:]+points[:1], strict=True):
            margin = tolerance-last_error-first_error
            if last == first and all(value.lo == value.hi for value in last) and margin == tolerance:
                continue
            if last_point is not None and first_point is not None:
                # Both ends are boxes of the points themselves: their world distance is measured
                # directly, without the patch detour and its radial errors.
                gap = _squared(engine, last_point, _hull(last_point, first_point))
                if (1+self.metric_error)*gap.hi <= tolerance*tolerance:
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
                    box, _error, rho, extra = span.uv_rho(engine, engine.box(lower, upper), radial=False)
                    box = _hull(box, left, right)
                    # The span box's own radii cover every point it stands for (the stations
                    # at its ends included), so clearance is measured off the support exactly.
                    if self._clear(engine, uv, box, outer, extra, radii=rho):
                        polygon.append(tuple(_midpoint(b) for b in right))
                        hull.append(box[0])
                        continue
                except _BudgetExhausted:
                    pass
                middle = (lower+upper)/2
                station, station_error, station_rho, station_extra = span.uv_rho(engine, engine.box(middle))
                # A station off the binary64 grid encloses the exact curve only: no published
                # point witnesses it, so it may split the span but not certify a boundary
                # (owner decisions 13 and 26; Codex rounds 7 and 8).
                witnessed = exact(float(middle)) == middle
                if witnessed and self._on_boundary(engine, uv, target, station, tolerance, station_error):
                    return "Boundary"
                if witnessed and not self._clear(
                        engine, uv, station, outer, station_error if station_rho is None else station_extra,
                        radii=station_rho):
                    # A published point neither within the band nor clear of it: every box that
                    # holds it stays undecided, so only a refusal (or a Boundary elsewhere) can
                    # follow. Refuse now instead of walking to the visit bound.
                    raise _BudgetExhausted()
                if depth == 54:
                    uncertain = True
                    continue
                todo.append((middle, upper, station, right, station_error, right_error, depth+1))
                todo.append((lower, middle, left, station, left_error, station_error, depth+1))
            if not self._clear(engine, uv, connector, outer, last_error+following_error):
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
        if abs(chart.sweep) >= exact(tau) and not (uv[1].hi < enclosure[1].lo or enclosure[1].hi < uv[1].lo):
            # Full turn: the walk replaces an accepted box by a chord and every chart copy of the
            # query takes its side from that polygon, so no copy may lie in the box (Codex r9
            # HIGH: a distance measured to off-support points does not exclude it).
            period = _period(engine, chart)
            step = _midpoint(period)
            ends = sorted(((enclosure[0].lo-uv[0].hi)/step, (enclosure[0].hi-uv[0].lo)/step))
            for copy in range(int(ends[0]//1)-1, int(-(-ends[1]//1))+2):
                shifted = interval._add(uv[0], interval._scale(period, copy))
                if copy and not (shifted.hi < enclosure[0].lo or enclosure[0].hi < shifted.lo):
                    return False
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
            # The exact station; its published point enters as an error (``contains_station``).
            uv = replace(_Span.bind(chart, curve), source=None).uv(engine, engine.box(parameter))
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


def _station_point(engine, chart, curve, parameter):
    """Chart-local box of the exact station of ``curve`` at ``parameter``."""
    t = engine.box(parameter)
    if type(curve) is CylinderIntersectionCurve:
        from .r4_cylinder_branch import world_range

        angle, sweep, bound, branch, _native = _cylinder_branch(chart, curve)
        if type(bound) is not tuple:
            from .r4_fold_station import fold_ranges

            return _local_point(chart, fold_ranges(engine, bound, t)[2])
        theta = interval._add(engine.box(angle), interval._scale(t, sweep))
        return _local_point(chart, world_range(engine, bound, branch, theta))
    if type(curve) in (LinePath, LineRange, BezierPath, EllipticArc, BezierQuadricCurve):
        return replace(_Span.bind(chart, curve), source=None)._points(engine, t)[1]
    point, _ = _curve_station(engine, chart, curve, parameter)
    return _local_point(chart, point)


def _publication_error(engine, chart, curve, parameter):
    """World distance bound between the published ``curve.evaluate(t)`` and the exact station.

    A query station's certificate covers its published point too (owner decision 13); a
    parameter that is not binary64 has no published point and no error. At zero both signed
    zeros are evaluated, since the exact parameter no longer carries the caller's sign and an
    evaluator may publish them apart (Codex r11 HIGH 3); ``local`` is the hull of both."""
    import math

    import numpy as np

    from .errors import GeometryError

    if exact(float(parameter)) != parameter:
        return 0, None
    points = []
    for t in ((0.0, -0.0) if parameter == 0 else (float(parameter),)):
        try:
            with np.errstate(all="ignore"):
                published = tuple(float(v) for v in curve.evaluate(t))
        except (ArithmeticError, ValueError, TypeError, GeometryError):
            raise _BudgetExhausted() from None
        if len(published) != 3 or not all(math.isfinite(v) for v in published):
            raise _BudgetExhausted()
        points.append(tuple(engine.box(v) for v in _coordinates(published, chart.origin, chart.frame)))
    local = _hull(*points)
    distance = _squared(engine, local, _station_point(engine, chart, curve, parameter)).hi
    error = _metric_error(chart.support)
    if error >= 1:
        raise _BudgetExhausted()
    return engine.sqrt(distance/(1-error)).hi, local


def _published_uv(engine, chart, local):
    """The lift of a published station point (its angle and height), or ``None`` (no unique lift)."""
    try:
        return _beyond_apex(engine, chart, _lift(engine, chart, local))
    except _BudgetExhausted:
        return None


def contains_station(domain, curve, parameter, tolerance, *, boundary):
    """Membership of a query station whose exact and published points must agree on it."""
    chart = domain._stored_angular_chart()
    engine = Canonical(1)
    parameter, tolerance = exact(parameter), exact(tolerance)
    if not 0 <= parameter <= 1 or tolerance < 0:
        chart.refuse("angular_loop_station", "invalid finite station or membership band")
    uv = station_uv(chart, curve, parameter)
    try:
        error, published = _publication_error(engine, chart, curve, parameter)
    except _BudgetExhausted:
        chart.refuse("angular_loop_station", "published station cannot be bounded")
    return _within_error(domain, chart, uv, error, tolerance, boundary, banded=True,
                         published=None if published is None else _published_uv(engine, chart, published))


_SAME = object()       # ``_within_error``: the published lift lies in the query box


def _within_error(domain, chart, uv, error, tolerance, boundary, what="station error", *, banded=False,
                  published=None):
    """Membership of the station at ``uv`` that holds for every point within ``error`` of it.

    A distance band does not fix the side: a chord off the support can pass between two lifts
    that are both far from it in space (Codex r10 HIGH 1). So the lift of the published point
    (``published``) must get the same answer, unless it lies in the query box ``uv`` (membership
    is certified for every point of a query box): first the hull of both lifts is queried, and
    where that does not resolve, each lift on its own. A published point with no lift refuses.

    Two calls at ``tolerance -+ error`` fix the answer within ``error`` of the station; the
    published lift then needs only its side, at ``tolerance`` itself."""
    if error > tolerance:
        chart.refuse("angular_loop_station", f"{what} exceeds the membership band")
    if error and published is None:
        chart.refuse("angular_loop_station", f"{what}: the published station has no angular lift")
    if published is _SAME or published is not None and all(
            a.lo <= b.lo and b.hi <= a.hi for a, b in zip(uv, published, strict=True)):
        published = uv
    elif error:
        # First the box that holds both lifts (one query, certified for each of its points);
        # where it does not resolve, each lift on its own.
        try:
            return _within_error(domain, chart, _hull(uv, published), error, tolerance, boundary, what,
                                 banded=banded, published=_SAME)
        except TrimMembershipRefusal:
            pass
    if banded and error and _angular_only(domain):
        # One walk per lift decides for the whole band (``_STATION_ERROR``).
        token = _STATION_ERROR.set(error)
        try:
            inner = domain.contains_uv(uv, tolerance, boundary=boundary)
            if published is not uv and domain.contains_uv(published, tolerance, boundary=boundary) != inner:
                chart.refuse("angular_loop_station", f"{what} leaves membership unresolved")
            return inner
        except _BudgetExhausted:
            chart.refuse("angular_loop_station", f"{what} leaves membership unresolved")
        finally:
            _STATION_ERROR.reset(token)
    inner = domain.contains_uv(uv, tolerance-error, boundary=boundary)
    if error and (domain.contains_uv(uv, tolerance+error, boundary=boundary) != inner
                  or published is not uv and domain.contains_uv(published, tolerance, boundary=boundary) != inner):
        chart.refuse("angular_loop_station", f"{what} leaves membership unresolved")
    return inner


def _angular_only(domain):
    """Whether every loop of ``domain`` is decided by its ``AuthoredAngularLoops`` certificate."""
    if domain._r4_trim_certificate(require_cylinder=True) is not None:
        return False
    partial = domain._partial_trim_certificate()
    # No certificate: ``MaterialDomain.contains_loop`` binds an ``AngularLoop`` on the stored chart.
    return isinstance(partial, AuthoredAngularLoops) or (partial is None and type(domain.support) in (Cylinder, Cone))


def contains_cylinder_station(domain, curve, parameter, tolerance, *, boundary):
    """Require the projected membership to survive the radial projection error and the
    distance to the published point."""
    chart = domain._stored_angular_chart()
    engine = Canonical(1)
    parameter, tolerance = exact(parameter), exact(tolerance)
    if not 0 <= parameter <= 1 or tolerance < 0:
        chart.refuse("angular_loop_station", "invalid finite station or membership band")
    try:
        uv, error = _Span.bind(chart, curve).cylinder_uv(engine, engine.box(parameter),
                                                        measure_projection=True)
        publication, published = _publication_error(engine, chart, curve, parameter)
        error += publication
    except _BudgetExhausted:
        chart.refuse("angular_loop_station", "station has no unique angular lift")
    return _within_error(domain, chart, uv, error, tolerance, boundary, "radial projection",
                         published=uv if published is None else _published_uv(engine, chart, published))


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

