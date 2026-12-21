"""Certified membership of closed angular paths without an authored trim certificate."""
from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import tau
from types import MemberDescriptorType

from . import exact_predicates as _predicates
from . import r4_cylinder_ordering as interval
from .arrangement_geometry import BezierPath, LinePath
from .branch_curves import BezierQuadricCurve
from .exact_curves import CylinderIntersectionCurve, EllipticArc, authored_reading
from .exact_predicates import (Box, Canonical, Outcome, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector,
                               grid_bits)
from .line_ranges import LineRange
from .quadric_curves import IDENTITY, QuadricIntersectionCurve
from .r4_angular_patch import require_single_turn
from .r4_native_partial_trim import _squared
from .r4_oblique_cone_section import section_sincos
from .r4_trim_membership import (TrimMembershipRefusal, _coordinates, _curve_station, _local_point,
                                 require_supported_range)
from . import r4_trim_membership as _trim
from .surfaces import Cone, Cylinder


# Operations after which the membership walk continues on a fresh engine.
_RENEW_OPERATIONS = 100_000

# A query station's own error (``contains_station``): ``AngularLoop.classify`` then decides
# Boundary within ``tolerance - error`` and clearance beyond ``tolerance + error``, so its verdict
# holds for every point within ``error`` of the station, or it refuses. Empty (None, read as 0) outside
# that call: the planning ledger requires an idle context variable to be None.
_STATION_ERROR = ContextVar("r4_angular_station_error", default=None)
# The REQUESTED tolerance of the membership query being decided (docs/PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md, C3): a
# caller that widens or narrows the walk's band (station error, radial projection) sets it, so the loop's closure
# is decided at the requested tolerance on every pass. ``None``: the band is the requested tolerance.
_CLOSURE = ContextVar("r4_angular_closure", default=None)
_SPAN_MEMO = 1 << 14     # entries per span before its memo is cleared
_PATCH_MEMO = 1 << 11    # projections per loop (``AngularLoop._patch``) before its memo is cleared

# Bound loops kept per chart (``AngularLoop.bind``).
_CHART_BINDS = 512


def _rho_terms(center, u, v):
    """The exact coefficients of rho^2 = A + B cos + C sin + D cos 2a + E sin 2a of an ellipse
    in chart coordinates, and the bound on the derivative of the right-hand side."""
    (cx, cy, _), (ux, uy, _), (vx, vy, _) = center, u, v
    uu, vv = ux*ux+uy*uy, vx*vx+vy*vy
    terms = (cx*cx+cy*cy+(uu+vv)/2, 2*(cx*ux+cy*uy), 2*(cx*vx+cy*vy), (uu-vv)/2, ux*vx+uy*vy)
    return terms, abs(terms[1])+abs(terms[2])+2*abs(terms[3])+2*abs(terms[4])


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


def _plain_fractions(*values):
    """Whether every value is exactly a ``Fraction`` whose numerator and denominator are exactly ``int`` (a
    ``Fraction`` may hold numpy or other integers, whose arithmetic can overflow or be overloaded)."""
    for value in values:
        if type(value) is not Fraction or type(value.numerator) is not int or type(value.denominator) is not int:
            return False
    return True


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
    # A span of a bound loop splits a both_sine branch box across 1/2 (``cylinder_uv(split_fold=True)``); the loop's
    # closure check certifies that the two anchored halves meet within the band.
    split: bool = False
    # Reversal provenance (design C4): a reversed loop path binds its AUTHORED cylinder branch traversed backwards
    # (span parameter t reads the authored curve at 1-t); ``alias`` is the path's reversed copy, whose published
    # output the span also encloses.
    reverse: bool = False
    alias: object = field(default=None, compare=False)
    # Any other span kind (an EllipticArc, design section 11): ``reverse`` reads the authored curve at 1-t in
    # ``_enclose``; ``alias_span`` is the bound reversed copy, whose published output is enclosed too (hulled).
    alias_span: object = field(default=None, compare=False)
    # Enclosures already formed, by engine level, parameter box with its endpoint types (a
    # float and a Fraction box of equal value enclose apart; Codex r12 LOW) and ``radial``: a walk
    # revisits the same boxes for every query on a loop. Each one depends only on the span and
    # those keys (``Canonical`` is deterministic per level); refusals are never stored. Not an
    # init field, so ``replace`` starts a fresh memo.
    _memo: dict = field(default_factory=dict, init=False, compare=False, hash=False, repr=False)

    @classmethod
    def bind(cls, chart, curve):
        """The span of ``curve``'s stored fields, which its evaluator reads (a reversed curve too, design section 13).
        Loop binds read a reversed path on its authored curve instead (``_authored``)."""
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
            return cls(chart, _cylinder_branch(chart, curve), "cylinder_branch", source=curve)
        if type(curve) is BezierQuadricCurve:
            return cls(chart, (curve,), "bezier_quadric", source=curve)
        if type(curve) is QuadricIntersectionCurve:
            return cls(chart, (curve,), "quadric")
        chart.refuse("angular_loop_source", f"unbound boundary curve {type(curve).__name__}")

    def uv(self, engine, t):
        if self.kind == "cylinder_branch":
            u, v = self._cylinder_box(engine, t)[0]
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
            uv, error, rho, extra = self._cylinder_box(engine, t)
            if self.copy:
                uv = (interval._add(uv[0], interval._scale(_period(engine, self.chart), self.copy)), uv[1])
            return uv, error, rho, extra
        key = ("uv_rho", engine.level, type(t.lo), t.lo, type(t.hi), t.hi, radial)
        found = self._memo.get(key)
        if found is None:
            found = self._remember(key, self._uv_rho(engine, t, radial))
        return found

    def _cylinder_box(self, engine, t):
        """``(uv, radial error, rho, extra)`` of a cylinder-branch span over ``t``.

        The exact branch lies on the support (no radial part). A span that keeps its ``source`` also encloses the
        points its evaluator publishes for every binary64 parameter in ``t`` (owner decision 26;
        ``cylinder_published_range``): their chart box is hulled with the exact one, and the radial distance of the
        published points from the support is the span's radial error. Where the published output cannot be
        bounded (a full-turn chart, a point on the axis, an unsupported range) the enclosure is refused."""
        authored = Box(1-exact(t.hi), 1-exact(t.lo)) if self.reverse else t
        uv, error = self.cylinder_uv(engine, authored, split_fold=self.split, measure_projection=True)
        if self.source is None:
            return uv, 0, None, 0
        chart = self.chart
        if abs(chart.sweep) >= exact(tau):
            raise _BudgetExhausted()
        # The exact branch: an anchored (fold) branch can leave the support by the stored anchor's residual, which
        # ``cylinder_uv`` measures (zero on a native first carrier).
        radius = exact(chart.support.radius)
        rho = Box(radius-error, radius+error)
        from .r4_published_span import cylinder_published_range

        worlds = [cylinder_published_range(engine, self.source, authored)]
        if self.alias is not None:
            worlds.append(cylinder_published_range(engine, self.alias, t))
        for world in worlds:
            if world is None:
                continue
            point = _local_point(chart, world)
            uv = _hull(uv, _lift(engine, chart, point))
            x, y, _z = point
            published = engine.sqrt(engine.add(engine.square(x), engine.square(y)))
            error = max(error, _radial_error(engine, chart, point, published, self.metric_scale(engine)))
            rho = Box(min(rho.lo, published.lo), max(rho.hi, published.hi))
        return uv, error, rho, 0

    def _remember(self, key, value):
        if len(self._memo) >= _SPAN_MEMO:
            self._memo.clear()
        self._memo[key] = value
        return value

    def _uv_rho(self, engine, t, radial):
        lifted = self._points(engine, t)[0]
        u, v = self._lifted(engine, lifted)
        if self.copy:
            u = interval._add(u, interval._scale(_period(engine, self.chart), self.copy))
        return ((u, v), *self.radial_parts(engine, t, radial))

    def radial_parts(self, engine, t, radial=True):
        """``(radial error, rho, clear)`` of ``uv_rho`` without the lift (the far runs' closure bound reads the
        walk's own radial error of a polynomial end, ``_far_record``)."""
        _, point, extra, rho = self._points(engine, t)
        x, y, z = point
        if rho is None:
            rho = engine.sqrt(engine.add(engine.square(x), engine.square(y)))
        # A box that holds the axis keeps the published displacement off the ray for clearance:
        # rho bounds the radius, not the angle (Codex r10 HIGH 3).
        clear = extra if extra is not None else self._ray_extra(engine)
        if not radial:
            return None, rho, clear
        if extra is not None:
            return _radial_error(engine, self.chart, point, rho, self.metric_scale(engine))+extra, rho, extra
        # The box holds the axis and the ray stands in for the angle: a point and its patch
        # point lie at one height, within rho and |radius| of the axis. Clearance needs no
        # angle there (the box's least radius is zero).
        r0, r1 = _radii(self.chart.support)
        radius = interval._add(engine.box(r0), interval._scale(z, (r1-r0)/self.chart.height))
        reach = rho.hi+max(abs(radius.lo), abs(radius.hi))
        return reach*self.metric_scale(engine), rho, clear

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
        if (self.source is None or self.kind not in ("polynomial", "ellipse")
                or (self.kind == "polynomial" and len(self.coefficients) != 2)):
            return self
        try:
            return replace(self, widths=self.published_widths(engine))
        except _BudgetExhausted:
            return self                     # refused where a deviation is first needed

    def witnessed(self, parameter):
        """Whether the curve parameter of span parameter ``parameter`` is binary64, so a published point
        witnesses the station (owner decisions 13 and 26; a fold-side span halves its curve's range)."""
        if self.fold_side is not None:
            parameter = (self.fold_side+parameter)/2
        return exact(float(parameter)) == parameter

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
        if (self.reverse or self.alias_span is not None) and self.kind != "cylinder_branch":
            inner = replace(self, reverse=False, alias_span=None)
            found = inner._enclose(engine, Box(1-exact(t.hi), 1-exact(t.lo)) if self.reverse else t)
            if self.alias_span is None:
                return found
            other = self.alias_span._points(engine, t)
            extra = None if found[2] is None or other[2] is None else max(found[2], other[2])
            rho = (None if found[3] is None or other[3] is None
                   else Box(min(found[3].lo, other[3].lo), max(found[3].hi, other[3].hi)))
            return _hull(found[0], other[0]), _hull(found[1], other[1]), extra, rho
        chart = self.chart
        if self.kind == "bezier_quadric":
            from .r4_branch_station import branch_jet

            if self.fold_side is not None:
                t = Box((self.fold_side+t.lo)/2, (self.fold_side+t.hi)/2)
            point, = branch_jet(engine, self.coefficients[0], t, order=0, fold_side=self.fold_side)
            point = _local_point(chart, point)
            # Owner decisions 26 and 61: hull the evaluator's published output over ``t`` (proved bound,
            # ``bezier_quadric_published_range``; it refuses where it cannot bound).
            from .r4_published_span import bezier_quadric_published_range

            published = None if self.source is None else bezier_quadric_published_range(engine, self.source, t)
            if published is not None:
                point = _hull(point, _local_point(chart, published))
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
        exact_range = _segment_range(first, last, t)
        if exact_range is not None:
            rho = engine.sqrt(exact_range)
        else:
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
        return _hull(point, _published_point(self.chart, world))

    def cylinder_uv(self, engine, t, *, measure_projection=False, split_fold=False, turn_lift=False):
        from .r4_cylinder_branch import axial_range, world_range

        chart = self.chart
        angle, sweep, bound, branch, native_angle = self.coefficients
        fold = None
        if type(bound) is not tuple:
            from .r4_fold_station import fold_ranges

            fold = _cylinder_fold(engine, bound, t) if split_fold else fold_ranges(engine, bound, t)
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
            if turn_lift and abs(chart.support.sweep_angle) == tau:
                # A neighbouring trace can run past the seam gap onto the next copy of the chart. Its
                # representative is adopted only when the whole box is proved inside the stored interval
                # (shorter than 2 pi, so there is one at most); the sliver and anything straddling a
                # stored end keep the seam proof of _gap_lift.
                low, high = sorted((native_start, native_start + chart.sweep))
                try:
                    lifted = _turn_lift(engine, center, theta)
                except _BudgetExhausted:
                    lifted = None
                if lifted is not None and low <= lifted.lo and lifted.hi <= high:
                    theta = lifted
                else:
                    theta = _gap_lift(engine, chart, native_start, theta)
            elif turn_lift and abs(chart.support.sweep_angle) < tau:
                theta = _turn_lift(engine, center, theta)
            else:
                theta = _gap_lift(engine, chart, native_start, theta)
        return ((interval._scale(interval._sub(theta, engine.box(native_start)), 1/chart.sweep),
                 interval._scale(fold[1] if fold else axial_range(engine, bound, branch, theta), 1/chart.height)), 0)


# ``_Span._published`` projects an interval of world coordinates to the chart as ``_local_point`` does. With
# d_i = w_i - origin_i (an interval per axis) and a frame row b, the row's image is
#     [sum_i min(d_i.lo*b_i, d_i.hi*b_i), sum_i max(d_i.lo*b_i, d_i.hi*b_i)],
# and the extreme of each term is fixed by the sign of b_i (b_i >= 0: lo*b_i is the least, else hi*b_i). Over one
# positive integer D for the six bounds and the origin (d_i = dl_i/D .. dh_i/D) and one F for the nine frame members
# (b_ij = B_ij/F, not necessarily a power of two), each end is an integer sum over D*F, normalized once by ``Fraction``.
# Equal rationals are the same ``Fraction``, so the ends equal the ones ``_local_point`` sums. Only the plain case is
# taken (below); everything else, and any replaced name it relies on, is left to the original ``_local_point``.
_NATIVE_LOCAL_POINT = _local_point
_NATIVE_LINEAR = _trim._linear
# ``_predicates._native_values()`` compares the hot members of ``Fraction`` but not ``__sub__``, which the original
# ``_local_point`` calls for every displaced bound (world coordinate less origin). The import-time raw entry of the
# class namespace, taken from the snapshot ``exact_predicates`` made before any caller code could replace it (None
# where the running Python has no such entry: then no replacement can be told from the original and the fast route
# is never taken).
_NATIVE_FRACTION_SUB = next((value for name, value in _predicates._NATIVE_FRACTION_NAMESPACE if name == "__sub__"),
                            None)
# The raw import-time entries of the three further operators ``_Span._segment_rho`` applies (see
# ``_native_segment_operators``), taken at load from the same snapshot (None where it lacks the name).
_NATIVE_FRACTION_NEG = next((value for name, value in _predicates._NATIVE_FRACTION_NAMESPACE if name == "__neg__"),
                            None)
_NATIVE_FRACTION_BOOL = next((value for name, value in _predicates._NATIVE_FRACTION_NAMESPACE if name == "__bool__"),
                             None)
_NATIVE_FRACTION_RMUL = next((value for name, value in _predicates._NATIVE_FRACTION_NAMESPACE if name == "__rmul__"),
                             None)


def _native_subtraction():
    """Whether the raw ``__sub__`` entry of the ``Fraction`` namespace is the import-time object. The entry is read
    from the class dictionary and compared by identity: no descriptor is bound and no replacement runs. Called after
    ``_predicates._native_values()``, which has shown that ``Fraction`` is the native class."""
    return _NATIVE_FRACTION_SUB is not None and vars(Fraction).get("__sub__") is _NATIVE_FRACTION_SUB


def _published_point(chart, world):
    """``_local_point(chart, world)``, on integers when ``world`` is a tuple of three ordered native ``Box`` of native
    ``Fraction`` bounds and ``chart`` an exact ``StoredChart`` of native ``Fraction`` origin and frame; else the
    original ``_local_point`` itself (so a replaced or refusing ``Fraction.__sub__``, which the original calls, is
    observed). Nothing here runs a caller's code before that choice is made."""
    if (_local_point is _NATIVE_LOCAL_POINT and _trim._linear is _NATIVE_LINEAR
            and _trim.Box is Box and _trim.Fraction is Fraction
            and _predicates.Box is Box and _predicates.Fraction is Fraction and _predicates._native_values()
            and _native_subtraction()):
        rows = _stored_rows(chart)
        if rows is not None:
            found = _integer_image(*rows, world)
            if found is not None:
                return found
    return _local_point(chart, world)


def _stored_rows(chart):
    """``(origin, frame)`` of an exact ``StoredChart``, read from its two slots, else None (no caller code runs: the
    class has no attribute hook and both names are its own slot descriptors)."""
    try:
        from .r4_default_ordering import StoredChart   # at call time: no import cycle at load
    except ImportError:
        return None
    if type(chart) is not StoredChart or type(StoredChart) is not type:
        return None
    members = vars(StoredChart)
    if ("__getattribute__" in members or "__getattr__" in members
            or type(members.get("origin")) is not MemberDescriptorType
            or type(members.get("frame")) is not MemberDescriptorType):
        return None
    try:
        return chart.origin, chart.frame
    except AttributeError:
        return None


def _plain_parts(values):
    """``(numerators, denominators)`` of ``values`` when each is exactly a ``Fraction`` of exactly ``int`` parts and a
    positive denominator (``_plain_fractions`` and the sign), else None."""
    numerators, denominators = [], []
    for value in values:
        if type(value) is not Fraction:
            return None
        numerator, denominator = value.numerator, value.denominator
        if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
            return None
        numerators.append(numerator)
        denominators.append(denominator)
    return numerators, denominators


def _native_segment_operators():
    """Whether the raw ``Fraction`` entries of the operators ``_Span._segment_rho`` applies beyond the ones
    ``_predicates._native_values()`` and ``_native_subtraction()`` compare (negation, truth value, reflected
    product) are the import-time objects of the ``exact_predicates`` snapshot. Raw class-dictionary reads: no
    replacement runs. A name the snapshot lacks (None here) is not taken as native, so the route is not taken. The
    originals are read once at module load (``_NATIVE_FRACTION_NEG`` and the two after it), not from the snapshot."""
    members = vars(Fraction)
    return (_NATIVE_FRACTION_NEG is not None and members.get("__neg__") is _NATIVE_FRACTION_NEG
            and _NATIVE_FRACTION_BOOL is not None and members.get("__bool__") is _NATIVE_FRACTION_BOOL
            and _NATIVE_FRACTION_RMUL is not None and members.get("__rmul__") is _NATIVE_FRACTION_RMUL)


def _segment_range(first, last, t):
    """The ``Box`` of the exact range over ``t`` of ``|a + s d|^2`` in x and y (``a`` the first control, ``d`` the
    direction to ``last``) that ``_Span._segment_rho`` takes the square root of, on integers; else None (the
    original statements then run). With ``a = (ax, ay)/D`` and ``d = (dx, dy)/D`` over one positive integer ``D`` and
    ``t = lo/T .. hi/T``, the value at ``s = n/T`` is ``(AA*T^2 + 2*n*T*AD + n^2*DD)/(D*T)^2``; the vertex
    ``s = -AD/DD`` is the minimum when strictly inside ``t`` and is then ``cross^2/(D^2*DD)`` (Lagrange identity).
    The ends are compared as integers over one denominator, and the original ``min`` / ``max`` keep the first value
    on a tie (equal ends: one object for both bounds; an interior vertex is strictly below both ends). Taken only
    for exact tuples of native ``Fraction`` of ``int`` parts and an ordered native ``Box``; the gates read no caller
    code (class dictionaries and ``type`` only) and run before any value is read."""
    if (type(first) is not tuple or type(last) is not tuple or len(first) < 2 or len(last) < 2
            or _predicates.Box is not Box or _predicates.Fraction is not Fraction
            or not _predicates._native_values() or not _native_subtraction() or not _native_segment_operators()):
        return None
    coordinates = _plain_parts((first[0], first[1], last[0], last[1]))
    parts = _predicates._box_parts(t)
    if coordinates is None or parts is None:
        return None
    numerators, denominators = coordinates
    common = math.lcm(*denominators)
    ax, ay, bx, by = (n * (common // d) for n, d in zip(numerators, denominators))
    dx, dy = bx - ax, by - ay
    aa, ad, dd, cross = ax*ax + ay*ay, ax*dx + ay*dy, dx*dx + dy*dy, ax*dy - ay*dx
    lo_n, lo_d, hi_n, hi_d = parts
    step = math.lcm(lo_d, hi_d)
    low, high = lo_n * (step // lo_d), hi_n * (step // hi_d)
    at_low = aa*step*step + 2*low*step*ad + low*low*dd
    at_high = aa*step*step + 2*high*step*ad + high*high*dd
    scale = common * common * step * step
    lower = Fraction(at_low, scale)
    upper = lower if at_low == at_high else Fraction(at_high, scale)
    top = lower if at_low >= at_high else upper
    bottom = lower if at_low <= at_high else upper
    if dd and low*dd < -ad*step < high*dd:
        bottom = Fraction(cross*cross, common*common*dd)
    return Box(bottom, top)


def _integer_image(origin, frame, world):
    """The three chart-local ``Box`` of ``_local_point`` for plain ``origin``, ``frame`` and ``world`` (see the
    comment above), else None."""
    if (type(world) is not tuple or len(world) != 3 or type(origin) is not tuple or len(origin) != 3
            or type(frame) is not tuple or len(frame) != 3
            or any(type(basis) is not tuple or len(basis) != 3 for basis in frame)):
        return None
    boxes = tuple(map(_predicates._box_parts, world))
    shifts = _plain_parts(origin)
    members = _plain_parts((*frame[0], *frame[1], *frame[2]))
    if shifts is None or members is None or any(parts is None for parts in boxes):
        return None
    origin_numerators, origin_denominators = shifts
    member_numerators, member_denominators = members
    common = math.lcm(*origin_denominators, *(d for _, lo_d, _, hi_d in boxes for d in (lo_d, hi_d)))
    low, high = [], []
    for (lo_n, lo_d, hi_n, hi_d), numerator, denominator in zip(boxes, origin_numerators, origin_denominators):
        shift = numerator * (common // denominator)
        low.append(lo_n * (common // lo_d) - shift)
        high.append(hi_n * (common // hi_d) - shift)
    frame_common = math.lcm(*member_denominators)
    scale = common * frame_common
    image = []
    for row in (0, 3, 6):
        lower = upper = 0
        for i in range(3):
            b = member_numerators[row+i] * (frame_common // member_denominators[row+i])
            if b >= 0:
                lower += low[i] * b
                upper += high[i] * b
            else:
                lower += high[i] * b
                upper += low[i] * b
        image.append(Box(Fraction(lower, scale), Fraction(upper, scale)))
    return tuple(image)


def _cylinder_fold(engine, curve, t):
    """``fold_ranges`` of the exact CylinderIntersectionCurve over ``t``; a both_sine box across 1/2 is the hull of
    its two anchored halves. A box that starts at 1/2 also takes the start-anchor point at 1/2: the stored binary64
    anchors need not give the same point there, so both are enclosed."""
    from .r4_fold_station import fold_ranges

    half = Fraction(1, 2)
    if curve.parameterization != "both_sine" or not t.lo <= half < t.hi:
        return fold_ranges(engine, curve, t)
    pieces = [fold_ranges(engine, curve, Box(t.lo, half))]
    pieces.append(fold_ranges(engine, curve, Box(half, t.hi), meeting=True))
    return tuple(Box(min(b.lo for b in boxes), max(b.hi for b in boxes)) if isinstance(boxes[0], Box)
                 else tuple(Box(min(b.lo for b in c), max(b.hi for b in c)) for c in zip(*boxes, strict=True))
                 for boxes in zip(*pieces, strict=True))


def _turn_lift(engine, center, theta):
    """The angle box ``theta`` of a native station read on the representative within half a turn of the centre of a
    partial chart (``center``): the whole number of turns that does so is the one that puts every angle of the
    box strictly inside ``(center - pi, center + pi)``. A box that holds no such representative (it straddles the
    antipode of the chart) has no unique lift and refuses."""
    period = engine.mul(2, engine.pi())
    pi = engine.pi()
    turns = round(((theta.lo+theta.hi)/2-center)/((period.lo+period.hi)/2))
    value = engine.sub(theta, engine.mul(turns, period)) if turns else theta
    if value.lo-center > -pi.lo and value.hi-center < pi.lo:
        return value
    raise _BudgetExhausted()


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


def _snapshot(loop, chart=None):
    """The curves of ``loop`` with bitwise snapshots of their storage, or ``None`` (not cacheable). The authored
    curves registered for reversed paths on ``chart`` (design C4) are part of it."""
    curves = tuple(path.curve for path in loop)
    registered = tuple(entry[1] for entry in (_registered(chart, curve) for curve in curves) if entry is not None)
    curves += registered
    keys = _snapshot_keys(curves)
    if keys is None:
        return None
    # The r3 parameter source of a registered path is part of its provenance (``_authored``; Codex gap1 r1 M3).
    sources = tuple((id(source.curve), source.curve, source.start, source.end) if source is not None else None
                    for source in (getattr(path, "parameter_source", None) for path in loop
                                   if _registered(chart, path.curve) is not None))
    # So is the direction of each registered path (reversed copy or double reversal; Codex gap1 r2 L7).
    directions = tuple(entry[2] for entry in (_registered(chart, curve) for curve in curves[:len(loop)])
                       if entry is not None)
    return curves, (*keys, sources, directions)


def _registered(chart, curve):
    """``(curve, authored, reversed)`` when ``curve`` is a reversed EllipticArc or CylinderIntersectionCurve or a
    double reversal (``reversed`` False): its ``reversal_of`` chain names the authored curve (design section 13;
    ``chart`` is not consulted), otherwise None."""
    if type(curve) not in (CylinderIntersectionCurve, EllipticArc) or curve.reversal_of is None:
        return None
    authored, reverse = authored_reading(curve)
    return curve, authored, reverse


def _authored(chart, path):
    """``(curve, reversed)``: the authored curve a loop path stands for (design C4, section 13). A reversed curve
    names, through its ``reversal_of`` chain, the curve it reads backwards (a double reversal reads it forwards); every
    other path is its own authored curve. An r3 parameter source that reads another curve refuses."""
    curve = path.curve if hasattr(path, "curve") else path         # a path, or an arrangement edge's own curve
    entry = _registered(chart, curve)
    if entry is None:
        return curve, False
    _alias, authored, reversed_ = entry
    source = getattr(path, "parameter_source", None)
    if source is not None:
        # The r3 source is the model's curve, which may itself be a reversal (B r1 M2): it must read the same
        # authored curve, and the path must read the source in the direction its anchors state.
        held, held_reverse = authored_reading(source.curve)
        if (held is not authored
                or (source.start, source.end) != ((1, 0) if reversed_ != held_reverse else (0, 1))):
            chart.refuse("angular_loop_source", "reversed span lost its authored anchors")
    return authored, reversed_


def _require_folds(chart, curves, tolerance, check=None):
    """Design C1: every both_sine CylinderIntersectionCurve of ``curves`` (authored curves) is continuous at the
    requested ``tolerance``: the exact world points of its two anchored halves at t = 1/2 are proved within world
    distance ``tolerance`` (no chart lift, metric factor, radial error, query offset or station error). Proved
    farther, undecided or not enclosable: typed refusal ``angular_loop_closure``. The enclosure of a box across 1/2
    hulls both halves (``_cylinder_fold``); this check is the contract that the hulled gap is the band's."""
    from .r4_fold_station import fold_ranges

    tolerance = exact(tolerance)
    half = Fraction(1, 2)
    for curve in curves:
        if type(curve) is not CylinderIntersectionCurve or curve.parameterization != "both_sine":
            continue
        if tolerance < 0:
            chart.refuse("angular_loop_membership", "membership band must be nonnegative")
        if check is not None:
            check()
        engine = Canonical(1)
        try:
            sides = (fold_ranges(engine, curve, Box(half, half))[2],
                     fold_ranges(engine, curve, Box(half, half+Fraction(1, 2**100)), meeting=True)[2])
        except _BudgetExhausted:
            chart.refuse("angular_loop_closure", "both_sine halves cannot be enclosed at 1/2")
        gap = _squared(engine, sides[0], sides[1])
        if gap.hi > tolerance*tolerance:
            chart.refuse("angular_loop_closure", "both_sine halves cannot meet within the band")


def require_fold_continuity(chart, loop, tolerance, check=None):
    """Design C1 for the paths of ``loop`` (their authored curves) on a route without a bound walk (the
    curve-identity shortcut, the G26-G28 fallbacks)."""
    curves = [_authored(chart, path)[0] for path in loop if type(path.curve) is CylinderIntersectionCurve]
    _require_folds(chart, curves, tolerance, check)


def _path_end(engine, chart, path, end):
    """Chart-local box of the exact start (``end`` False) or end of ``path`` read on its authored curve (C4)."""
    curve, reverse = _authored(chart, path)
    t = Fraction(int(end != reverse))
    if type(curve) is CylinderIntersectionCurve:
        from .r4_fold_station import FOLD_PARAMETERIZATIONS, fold_ranges

        if curve.parameterization in FOLD_PARAMETERIZATIONS:
            return _local_point(chart, fold_ranges(engine, curve, Box(t, t))[2])
        # Other parameterizations (``linear`` interior pieces): the exact station, no chart binding (Opus F1).
        return _local_point(chart, _curve_station(engine, chart, curve, t)[0])
    return _station_point(engine, chart, curve, t)


def require_world_closure(chart, loop, tolerance, check=None):
    """Design C1-C2 for a loop the stored-chart walk does not bind (a CylinderIntersectionCurve span with no
    published-output bound: full-turn Cylinders, Cones): its both_sine folds (C1) and every connector, the exact end
    of a path and the exact start of the next (authored curves), proved within world distance ``tolerance`` (the
    chart-local measure: the world distance d of a chart-local gap g obeys d^2 <= g^2/(1-e), e the frame's metric
    error, so g^2 <= (1-e)*band^2 is required; the band is ``tolerance`` less the station error, as for
    ``require_closed``). Proved farther, undecided or not enclosable: typed refusal ``angular_loop_closure``."""
    require_fold_continuity(chart, loop, tolerance, check)
    band = exact(tolerance)-_station_error()
    if band < 0:
        chart.refuse("angular_loop_membership", "membership band must be nonnegative")
    limit = (1-_metric_error(chart.support))*band*band
    engine = Canonical(1)
    for index, path in enumerate(loop):
        if check is not None:
            check()
        engine = _renewed(engine)                  # one budget per connector, as the walk (Codex gap1 r4 L)
        try:
            gap = _squared(engine, _path_end(engine, chart, path, True),
                           _path_end(engine, chart, loop[(index+1) % len(loop)], False))
        except _BudgetExhausted:
            chart.refuse("angular_loop_closure", "a connector cannot be enclosed")
        if gap.hi > limit:
            chart.refuse("angular_loop_closure", "declared consecutive endpoints cannot close within the band")


def _same_snapshot(first, second):
    """Whether two ``_snapshot`` results show the same curves with equal storage."""
    return (first is not None and second is not None and len(first[0]) == len(second[0])
            and all(a is b for a, b in zip(first[0], second[0])) and first[1] == second[1])


def _snapshot_keys(curves):
    from .r4_published_span import stored_geometry

    keys = []
    for curve in curves:
        if type(curve) in (LinePath, LineRange, BezierPath, EllipticArc, CylinderIntersectionCurve):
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


def _projection_inputs(chart):
    """The stored scalars ``_local_patch`` reads, as a key of the memo of ``AngularLoop._patch``; ``None`` where the
    projection may not be shared: a support that is not exactly a ``Cylinder`` or ``Cone`` (no user equality is
    consulted), a scalar that is not a float, int or Fraction, or an attribute that is missing (the projection then
    raises as before). A start angle or radius is read through ``exact``, so equal values are interchangeable; the
    sweep and height scale boxes directly (a float is float arithmetic), so their types are part of the key."""
    try:
        support = chart.support
        if type(support) is Cylinder:
            values = support.start_angle, support.radius
        elif type(support) is Cone:
            values = support.start_angle, support.radius_start, support.radius_end
        else:
            return None
        sweep, height = chart.sweep, chart.height
    except AttributeError:
        return None
    if all(type(value) in (float, int, Fraction) for value in (*values, sweep, height)):
        return values, type(sweep), sweep, type(height), height
    return None


# --------------------------------------------------------------------- shortcut envelope (owner decision 38)
#
# The axial index (``_AxialIndex``) skips work of the full clearance walk (``_piece_clear``). It is taken only
# inside an envelope in which every refusal the walk could raise on a skipped piece provably cannot occur; outside
# it every piece is walked. The envelope is a set of magnitude bounds checked per chart and per span, with cheap
# exact checks (no sine, cosine or arctangent of a span's own data) where magnitude alone is not enough. The far
# runs of ``AngularLoop._far_runs`` are taken inside the same envelope (A1-A9).
# The argument, step by step:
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
#    box and ``atan``, which reduces every argument to |r| <= at most 1/2 (an interval reduction can reach it), where its series converges
#    within its term bound, so it never raises (measured widths: test_the_envelope_width_bounds_hold).
# A4 Lift. ``_lift`` raises only when along.lo <= 0 and across straddles 0 (A3), so along.lo > 0 is sufficient.
#    Polynomial spans: the walk's chart-local boxes (``_Span._point``, the exact enclosure hulled with the source
#    evaluator's published output, owner decision 26) are formed here exactly as the walk forms them (any refusal
#    there, such as a ray through the axis, leaves the span outside the envelope), and along with the centre
#    enclosure as ``_lift`` does: the check is exact. Ellipse spans (parameter angles at most ``_ENVELOPE_ANGLE`` =
#    2**20, so A2 applies): every box the walk forms is the exact enclosure, widened per chart-local coordinate by
#    the published deviation w (``_Span.published_widths``, which also bounds a single published point's distance
#    from the exact one). The exact enclosure contains the true along values, which ``_ahead`` bounds below by
#    L >= radius/16 over the whole parameter range, and its width is at most ``_spread(trig width)`` (the cosine
#    and sine boxes of the span have width at most 2**-60 plus the parameter angle range); the widening lowers
#    along.lo by at most (s + e)(w_x + w_y), s the centre's largest sine or cosine bound and e their width. L above
#    both proves along.lo > 0.
# A5 First visit. With the lifts of the span over [0, 1] and of its two ends formed (A4), the walk's first box is
#    formed; its v range lies in the profile range (polynomial: formed here; ellipse: the centre's axial coordinate
#    plus or minus the axial axis components and w_z, as the cosine and sine boxes are clipped to [-1, 1]).
#    ``AngularLoop._clear`` with a zero band of a box whose v range is disjoint from the segment's returns True
#    (the axial term is positive; the radial and angular terms are not negative; on a cone the box's radius must
#    not be negative: checked on the v range), so such a span is cleared at its first visit, without stations; a
#    connector between two such spans is formed (end lifts, partial chart) and lies in the hull of their v ranges.
# A6 Projection. The patch point of any lift box (``_local_patch``) is the sine and cosine of start + u*sweep with
#    |start| <= 2**20 and |u*sweep - sweep/2| <= pi: A2 applies, it never fails.
# A7 Budget. The clearance walk has per-piece limits that one visit per formed node never reaches (``_INDEX_DEPTH``).
# A8 Closure (far runs, owner decision 59). Inside a far run the walk's closure check (``_check_closure``) of the
#    connector from end P of one span to start Q of the next passes at its direct test, (1 + metric error)
#    |P - hull(P, Q)|^2 <= tolerance^2, whenever (1 + metric error) G <= tolerance^2 with G the sum over the three
#    chart-local coordinates of the squared extent of hull(B_P, B_Q), for boxes B_P >= P and B_Q >= Q: per
#    coordinate the walk's difference interval P - hull(P, Q) is formed with the exact helpers (no rounding) and
#    its magnitude is at most that extent. A polynomial end's B is the walk's own point box (``_Span.end_point``,
#    no lift). An ellipse end at parameter angle a (|a| <= 2**21) is the hull of the exact enclosure X (cosine and
#    sine boxes of width at most 2**-60 by A2, so per coordinate k X lies within W_k = (|u_k| + |v_k|) 2**-60 of
#    the exact point E(a), which it holds) and the published box (``ellipse_published_range`` at the binary64
#    parameter: every published value, each within the published deviation w_k of E(a), owner decision 26). So
#    E(a) lies within w_k of the published box and B = published box widened by W_k + w_k (rounded outward)
#    holds the walk's box.
#    The end lifts inside the run are not formed by the shortcut; A4 proves that the walk forms them.
# A9 Radial error (far runs). The walk's radial error of a span end (``_Span.radial_parts``) bounds its band
#    widening at an inner connector. Polynomial: the walk's own value, computed without the lift. Ellipse at a
#    binary64 end: the walk computes rho = sqrt(x^2 + y^2) of its end box with ``engine.square``, ``add`` and
#    ``sqrt`` (each outward to the level-1 grid of 2**-112), then |rho - R| (``engine.sub``) times the metric
#    scale. Every point of B has rho^2 in [N, F] (nearest and farthest squared xy distance of B), and
#    |rho - R| <= |rho^2 - R^2|/R for rho >= 0 and the cylinder radius R > 0; the grid roundings move the
#    computed rho by at most sqrt(3 * 2**-112) + 2**-112 and the residual by a further 2**-112, all below
#    ``_RADIAL_ROUNDING`` = 2**-50. The bound is (max(0, (F - R^2)/R, (R^2 - N)/R) + 2**-50) times the scale.
#
# The shortcut polls ``check`` (cancellation and predicate budget) fewer times than the full walk; this budget
# saving is accepted (owner decision 47).
#
#: Magnitude bound of the chart start angle and of an ellipse span's parameter start angle and sweep (A2, A6).
_ENVELOPE_ANGLE = 1 << 20
#: Width bound of a level-1 sine or cosine enclosure at an exact argument of magnitude at most 2**22 (A2).
_SINE_WIDTH = Fraction(1, 1 << 60)
#: Depth of the clearance walk's piece tree by which an indexed span's nodes are all formed (A7): at most
#: 1 + 4 + ... + 4**5 = 1365 visits, within ``_CLEARANCE_VISITS``.
_INDEX_DEPTH = 5
#: Bound of the level-1 grid roundings in the walk's radial error of one end (A9).
_RADIAL_ROUNDING = Fraction(1, 1 << 50)
assert grid_bits(1) >= 102      # A9 needs a level-1 grid of at most 2**-102 (Codex r1 LOW)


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
    """What the clearance walk forms at a span's first visit, within the envelope: ``low``, ``high`` bound the v
    range of its boxes and end lifts (A5); ``single``: its first box is formed."""
    low: Fraction
    high: Fraction
    single: bool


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
    ``_INDEX_DEPTH``; the visits are at most 1 + 4 + ... + 4**D. ``single``: the root is formed (one visit)."""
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
        heights = [interval._scale(z, 1/height) for _, _, z in boxes]
        low, high = min(box.lo for box in heights), max(box.hi for box in heights)
    elif span.kind == "ellipse":
        center, u, v, start, sweep = span.coefficients
        if max(abs(start), abs(sweep)) > _ENVELOPE_ANGLE:
            return None
        bound = _ahead(span, envelope)
        if bound is None:
            return None
        # The walk's boxes are the exact enclosure widened by the published deviation (owner decision 26, A4).
        widths = (0, 0, 0)
        if span.source is not None:
            try:
                widths = span.published_widths(Canonical(1))
            except _BudgetExhausted:
                return None
        scale = max(abs(sine.lo), abs(sine.hi), abs(cosine.lo), abs(cosine.hi))
        error = max(sine.hi-sine.lo, cosine.hi-cosine.lo)
        rates = abs(u[0])+abs(v[0])+abs(u[1])+abs(v[1])
        reach = abs(center[0])+abs(center[1])+rates
        # The widening moves x and y by at most w_x, w_y: along by (scale + error) (w_x + w_y) (A4).
        published = (scale+error)*(widths[0]+widths[1])

        def spread(width):
            # Lowering bound of along.lo below the exact along values when the span's cosine and sine boxes have
            # ``width`` (the exact enclosure's width plus the published widening).
            return rates*width*scale+reach*error+published
        depth = next((depth for depth in range(_INDEX_DEPTH+1)
                      if bound > spread(_SINE_WIDTH+abs(sweep)/(1 << depth))), None)
        if depth is None:
            return None
        single = depth == 0
        axial_rates = abs(u[2])+abs(v[2])+widths[2]
        heights = interval._scale(Box(center[2]-axial_rates, center[2]+axial_rates), 1/height)
        low, high = heights.lo, heights.hi
    else:
        return None
    if type(chart.support) is not Cylinder:
        # A cone box beyond the apex (negative radius) is not cleared by ``_clear`` (A5).
        r0, r1 = _radii(chart.support)
        if min(r0+(r1-r0)*low, r0+(r1-r0)*high) < 0:
            return None
    return _Profile(low, high, single)


@dataclass(frozen=True, slots=True)
class _FarRecord:
    """A span's lift-free far-run data (owner decision 59): ``low``, ``high`` its profile's v range (A5);
    ``clear`` the ray extra the walk passes to ``_clear`` at its first visit; ``ends`` per end (t = 0, 1) a box
    holding the walk's end point box and a bound of the walk's radial error of that end (A8, A9)."""
    low: Fraction
    high: Fraction
    clear: Fraction
    ends: tuple


def _far_record(span, envelope):
    """The span's ``_FarRecord`` inside the envelope, or None (the span is walked): its profile's root is formed
    (``single``), and its end boxes and error bounds are formed without a lift, sine, cosine or arctangent of
    the span's own data. Polynomial ends are the walk's own point boxes and radial errors (``radial_parts``, no
    lift); ellipse ends are bounded (A8, A9). A span read backwards or hulled with a reversed copy (section 11) is
    walked: its ends and profile widths are not the authored source's forward ones (Opus section 11 review F1).

    Design section 13: an ellipse span read backwards and hulled with its reversed copy has the record of both. The
    forward source's record with its ends swapped (t -> 1 - t is exact at 0 and 1) and the copy's own record: the
    union of their v ranges holds the v range of every hulled box, and each end box is the hull of both ends with
    the larger radial error."""
    if span.kind != "cylinder_branch" and (span.reverse or span.alias_span is not None):
        if span.kind != "ellipse" or not span.reverse or span.alias_span is None:
            return None
        inner = _far_record(replace(span, reverse=False, alias_span=None), envelope)
        alias = _far_record(span.alias_span, envelope) if inner is not None else None
        if alias is None:
            return None
        ends = tuple((tuple(Box(min(a.lo, b.lo), max(a.hi, b.hi)) for a, b in zip(first[0], second[0], strict=True)),
                      max(first[1], second[1]))
                     for first, second in zip(inner.ends[::-1], alias.ends, strict=True))
        return _FarRecord(min(inner.low, alias.low), max(inner.high, alias.high), max(inner.clear, alias.clear), ends)
    profile = _span_profile(span, envelope)
    if profile is None or not profile.single:
        return None
    engine = Canonical(1)
    try:
        if span.kind == "polynomial":
            clear = span.radial_parts(engine, engine.box(Fraction(0), Fraction(1)), radial=False)[2]
            ends = tuple((span.end_point(engine, t), span.radial_parts(engine, t)[0])
                         for t in (engine.box(0), engine.box(1)))
        else:
            clear = 0           # an ellipse span has no axis ray (``_Span._ellipse``)
            ends = tuple(_ellipse_end(engine, span, t) for t in (0, 1))
            if None in ends:
                return None
    except (_BudgetExhausted, TrimMembershipRefusal):
        return None
    return _FarRecord(profile.low, profile.high, clear, ends)


def _ellipse_end(engine, span, t):
    """``(box, radial error bound)`` of the ellipse span's end at ``t`` (0 or 1), or None (A8, A9)."""
    from .r4_published_span import ellipse_published_range

    if span.source is None:
        return None
    published = ellipse_published_range(engine, span.source, engine.box(t))
    if published is None:
        return None
    pads = span._memo.get("far pads")
    if pads is None:
        # Per coordinate W_k + w_k, rounded up to a 2**-110 grid (short fractions for speed).
        _, u, v, _, _ = span.coefficients
        pads = span._remember("far pads", tuple(
            _outward(0, (abs(a)+abs(b))*_SINE_WIDTH+w, 110).hi
            for a, b, w in zip(u, v, span.published_widths(engine), strict=True)))
    # Rounded outward to the same grid (a larger box).
    box = tuple(_outward(p.lo-pad, p.hi+pad, 110)
                for p, pad in zip(_local_point(span.chart, published), pads, strict=True))
    radius = exact(span.chart.support.radius)
    x, y = box[0], box[1]
    farthest = max(x.lo*x.lo, x.hi*x.hi)+max(y.lo*y.lo, y.hi*y.hi)
    nearest = sum(0 if c.lo <= 0 <= c.hi else min(c.lo*c.lo, c.hi*c.hi) for c in (x, y))
    # |rho - R| <= |rho^2 - R^2|/R for rho >= 0, R > 0.
    residual = max(0, (farthest-radius*radius)/radius, (radius*radius-nearest)/radius)
    return box, (residual+_RADIAL_ROUNDING)*span.metric_scale(engine)


def _coarse(box):
    """``box`` rounded outward to a 2**-64 grid (a valid enclosure with shorter fractions)."""
    return _outward(box.lo, box.hi, 64)


def _outward(lo, hi, bits):
    """``[lo, hi]`` rounded outward to a 2**-bits grid."""
    return Box(Fraction(math.floor(lo*(1 << bits)), 1 << bits), Fraction(math.ceil(hi*(1 << bits)), 1 << bits))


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
    # Query-independent span ends, seam spans and first visits, computed on first use (deterministic, so a race
    # only repeats work). Not an init field: ``replace`` with other spans must not inherit them (Codex r12 HIGH 2).
    _memo: dict = field(default_factory=dict, init=False, compare=False, hash=False, repr=False)

    @classmethod
    def bind(cls, chart, loop):
        """Bind ``loop`` on ``chart``; a repeated bind of the same two objects reuses the result
        (both are immutable; the identity check rules out a recycled id)."""
        # The reuse lives on the chart itself (``StoredChart._binds``), not in module state: the planning
        # ledger cannot capture a module-level store of live loops (Codex fold r4).
        binds = getattr(chart, "_binds", None)
        key = id(loop)
        snapshot = _snapshot(loop, chart)
        entry = None if type(binds) is not dict else binds.get(key)
        # Paths may be replaced and stored rows changed in place, so a hit also needs the same
        # curves with bitwise equal storage (Codex r10 HIGH 4); a curve without a snapshot
        # is not cached.
        if (snapshot is not None and entry is not None and entry[0] is loop
                and _same_snapshot(entry[1], snapshot)):
            return entry[2]
        bound = cls._bind(chart, loop)
        bound._memo["snapshot"] = loop, snapshot
        if snapshot is not None and type(binds) is dict:
            if len(binds) >= _CHART_BINDS:
                binds.clear()
            binds[key] = loop, snapshot, bound
        return bound

    @classmethod
    def _bind(cls, chart, loop):
        require_supported_range(chart.face_id, chart.support)
        require_single_turn(chart.sweep, (chart.face_id,))
        error = _metric_error(chart.support)
        if len(loop) < 2 or error >= 1:
            chart.refuse("angular_loop_source", "closed angular chart and positive metric needed")
        spans = []
        engine = Canonical(1)
        scale = engine.sqrt(1+error).hi
        for path in loop:
            # Supported-range limit (owner decision 66): projected queries refuse these loops too.
            if type(path.curve) is CylinderIntersectionCurve and abs(chart.sweep) >= exact(tau):
                # Owner decision 26 asks loop spans to enclose their evaluator's published output. The
                # published-output bound (``cylinder_published_range``) is lifted on a partial chart only; a
                # full-turn chart needs the seam lift of the published points and still refuses.
                chart.refuse("angular_loop_source", "CylinderIntersectionCurve span has no published-output bound")
            if type(path.curve) in (LinePath, LineRange, BezierPath, EllipticArc, CylinderIntersectionCurve):
                from .r4_published_span import stored_geometry

                try:
                    stored_geometry(path.curve)
                except _BudgetExhausted:
                    # The published-output model needs binary64 storage (Codex r10 HIGH 2).
                    chart.refuse("angular_loop_source",
                                 f"{type(path.curve).__name__} span is not stored as binary64")
            authored, reversed_ = _authored(chart, path)
            try:
                bound = _Span.bind(chart, authored)
            except (TrimMembershipRefusal, _BudgetExhausted):
                if type(path.curve) is not CylinderIntersectionCurve:
                    raise
                # A branch outside the native-carrier contract keeps the old refusal, which selects the G26-G28
                # main-route fallback (``_unsupported_default_refusal``).
                chart.refuse("angular_loop_source", "CylinderIntersectionCurve span has no published-output bound")
            if authored is not path.curve:
                # The path's own copy (a reversal, or a double reversal read forwards) is also published: its output
                # is enclosed too (Codex gap1 r1 M5; any span kind, section 11).
                if type(path.curve) is CylinderIntersectionCurve:
                    bound = replace(bound, reverse=reversed_, alias=path.curve)
                else:
                    copy = replace(_Span.bind(chart, path.curve), scale=scale, split=True).with_widths(engine)
                    bound = replace(bound, reverse=reversed_, alias_span=copy)
            spans.append(replace(bound, scale=scale, split=True).with_widths(engine))
        return cls(chart, tuple(spans), error)

    def classify(self, uv, tolerance, *, check=None, far_runs=False, projected=False, closure=None):
        """``far_runs`` (cylinders, partial charts away from the cut): runs of consecutive spans that the walk
        certainly clears at their first visit by their axial distance alone, joined by connectors it clears the
        same way, are one chord each (``_far_runs``); the verdict and every refusal are the span walk's.

        ``projected`` (point queries, owner decisions 28 and 60): the band is measured on the support to the trim
        projected onto it, i.e. to the patch points of the spans' lifts, with no radial error, ray extra or
        measure to points off the support (decision 26 stays with the other callers). The spans still enclose
        the exact curve (hulled with the published output), so a Boundary or a clearance holds for the projected
        exact trim.

        ``check`` must not change the loop's storage. A change it leaves in place is reported (a
        refusal) and drops every enclosure formed from it; so does any other exception it raises
        while the storage is changed, which then comes through unchanged. A change that ``check``
        makes and undoes within one walk is outside the supported range (the walk compares the
        storage after it, not at every poll; enclosures formed meanwhile would stay cached)."""
        self._require_bound_storage()
        try:
            if closure is None:
                closure = _CLOSURE.get()
            verdict = self._classify_bound(uv, tolerance, check, far_runs and not projected, projected,
                                           tolerance if closure is None else closure)
        except TrimMembershipRefusal:
            # A refusal of a walk whose ``check`` changed the loop reports the change.
            self._require_bound_storage()
            raise
        except BaseException:
            # Any other exception (a cancellation) keeps its identity; enclosures formed from a
            # changed storage are dropped (Codex merge r2 P2).
            self._drop_if_changed()
            raise
        # The walk's ``check`` may itself change the loop (Codex r12 HIGH 1).
        self._require_bound_storage()
        return verdict

    def _drop_if_changed(self):
        """Drop the memoized enclosures when the loop's storage differs from the bind's; True then."""
        bound = self._memo.get("snapshot")
        if bound is None:
            return False
        loop, snapshot = bound
        if snapshot is not None and _same_snapshot(snapshot, _snapshot(loop, self.chart)):
            return False
        for span in (*self.spans, *self._memo.get("seam", ())):
            span._memo.clear()
        for key in [key for key in self._memo if key != "snapshot"]:
            del self._memo[key]
        return True

    def _require_bound_storage(self):
        """Spans, ends and seam boxes describe the loop seen at bind: the same paths and curves
        with bitwise equal storage (Codex r11 HIGH 1, r12 HIGH 1)."""
        bound = self._memo.get("snapshot")
        if bound is None:
            return                      # bound without ``bind`` (no live loop to compare)
        # Ends, seam spans, far records and the spans' own enclosures formed during this walk may describe
        # the changed storage: drop them, so a restored storage is walked afresh (Codex merge r1).
        if self._drop_if_changed():
            self.chart.refuse("angular_loop_source", "loop storage changed after the bind")

    def _classify_bound(self, uv, tolerance, check, far_runs=False, projected=False, closure=None):
        """``closure``: the REQUESTED tolerance of the query (design C3; default ``tolerance``): the loop's
        closure is decided there, the walk's Boundary band and clearance at ``tolerance``."""
        engine = Canonical(1)
        uv = tuple(engine.box(v) for v in uv)
        chart = self.chart
        tolerance = exact(tolerance)
        closure = tolerance if closure is None else exact(closure)
        error = _station_error()
        if tolerance-error < 0 or closure-error < 0:
            chart.refuse("angular_loop_membership", "membership band must be nonnegative")
        self.require_fold_continuity(closure, check)
        try:
            return self._classify(engine, uv, tolerance-error, check, outer=tolerance+error, far_runs=far_runs,
                                  projected=projected, closure=closure-error)
        except _BudgetExhausted:
            chart.refuse("angular_loop_membership", "lift, closure or boundary band could not be certified")

    def _seam_spans(self, engine, check=None, base=None):
        """Spans of a full-turn chart (``base``, default the bound spans) lifted through its seam onto one chain
        of chart copies."""
        half, ends = engine.box(Fraction(1, 2)), (engine.box(0), engine.box(1))
        spans = []
        for span in self.spans if base is None else base:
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

    def _chain(self, engine, check=None, projected=False):
        """The loop's spans: chained through the seam on a full-turn chart (formed once), else as bound.
        ``projected`` (point queries, owner decisions 28 and 60): the spans of the exact authored trim, without
        the evaluators' published output (decision 26 stays with the other callers)."""
        spans = self.spans
        if projected:
            if "exact" not in self._memo:
                # Exact spans: no published output, so no reversed copy's either (``alias_span``; ``reverse`` stays;
                # Codex gap1 r5 M1).
                self._memo["exact"] = tuple(replace(span, source=None, widths=None, alias_span=None)
                                            for span in self.spans)
            spans = self._memo["exact"]
        if abs(self.chart.sweep) < exact(tau):
            return spans
        key = "seam exact" if projected else "seam"
        if key not in self._memo:
            self._memo[key] = self._seam_spans(engine, check, spans)
        return self._memo[key]

    def _span_ends(self, engine, spans, position, check=None, projected=False):
        """Per end of the span at ``position`` (t = 0, 1), the (uv, radial error) and the point box (``None``:
        cylinder branch). Query independent: formed once per loop (``check`` polled and the engine renewed per
        span). ``projected``: the radial errors are not formed (0), as the projected measure drops them."""
        key = ("ends", position, projected)
        found = self._memo.get(key)
        if found is None:
            if check is not None:
                check()
            engine = _renewed(engine)
            span = spans[position]
            ends = []
            for t in (engine.box(0), engine.box(1)):
                if span.kind == "cylinder_branch":
                    ends.append((span.uv_radial(engine, t), None))
                    continue
                (uv, error, _rho, _extra) = span.uv_rho(engine, t, radial=not projected)
                error = 0 if projected else error
                ends.append(((uv, error), span.end_point(engine, t)))
            found = self._memo[key] = tuple(ends)
        return found

    def _connector(self, engine, spans, position, check=None, projected=False):
        """``(box, last, first, last_error, first_error)`` of the connector from the span at ``position`` to the
        next span's start."""
        (last, last_error), _ = self._span_ends(engine, spans, position, check, projected)[1]
        (first, first_error), _ = self._span_ends(engine, spans, (position+1) % len(spans), check, projected)[0]
        return _hull(last, first), last, first, last_error, first_error

    def _loop_ends(self, engine, full_turn, check=None, projected=False):
        """``(spans, partitions, connectors)``: the spans (chained through the seam on a full-turn chart), per span
        its two ends ``(uv, radial error)``, and per span the connector to the next span's start ``(box, last,
        first, last_error, first_error)``. Query independent: formed once per loop (``check`` polled meanwhile)."""
        spans = self._chain(engine, check, projected)
        partitions = tuple((first, last) for (first, _), (last, _)
                           in (self._span_ends(engine, spans, position, check, projected)
                               for position in range(len(spans))))
        connectors = tuple(self._connector(engine, spans, position, projected=projected)
                           for position in range(len(spans)))
        return spans, partitions, connectors

    def require_fold_continuity(self, tolerance, check=None):
        """Design C1 on the loop's both_sine spans (their authored curves) at the REQUESTED ``tolerance``."""
        self._require_bound_storage()
        tolerance = exact(tolerance)
        key = ("fold continuity", tolerance)
        if not self._memo.get(key):
            folds = [span.coefficients[2] for span in self.spans
                     if span.kind == "cylinder_branch" and type(span.coefficients[2]) is not tuple]
            _require_folds(self.chart, folds, tolerance, check)
            if sum(type(item) is tuple and item[0] == "fold continuity" for item in self._memo) >= 64:
                for item in [item for item in self._memo if type(item) is tuple and item[0] == "fold continuity"]:
                    del self._memo[item]
            self._memo[key] = True
        self._require_bound_storage()

    def require_closed(self, tolerance, check=None, *, projected=False):
        """Design C3: the loop is closed at the REQUESTED ``tolerance`` (fold continuity C1, connector closure C2 at
        ``tolerance`` less the station error, as the walk measures it). Every walk on the loop for a query at that
        tolerance requires it, whatever band the walk itself is given."""
        self._require_bound_storage()
        try:
            self.require_fold_continuity(tolerance, check)
            band = exact(tolerance)-_station_error()
            if band < 0:
                self.chart.refuse("angular_loop_membership", "membership band must be nonnegative")
            try:
                self._check_closure(Canonical(1), band, check, projected=projected)
            except _BudgetExhausted:
                self.chart.refuse("angular_loop_membership", "lift, closure or boundary band could not be certified")
        except TrimMembershipRefusal:
            # The storage discipline of ``classify`` (Codex gap1 r2 M6): a refusal of a check whose ``check``
            # changed the loop reports the change and drops the enclosures formed from it.
            self._require_bound_storage()
            raise
        except BaseException:
            self._drop_if_changed()
            raise
        self._require_bound_storage()

    def _check_closure(self, engine, tolerance, check=None, certified=frozenset(), projected=False):
        """Refuse unless every connector of the loop closes within ``tolerance`` less the radial errors of its two
        ends. ``certified``: connectors (by the position of the span they leave) whose closure the far runs proved
        to pass this very check without forming their ends (``_far_runs``, envelope A8). Query independent: the
        connectors passed are remembered per tolerance. ``projected`` (``classify``): the patch measure only, with
        no radial errors (the direct measure between off-support points does not bound the projected one)."""
        key = ("closed", tolerance, projected)
        passed = self._memo.get(key)
        if passed is True:
            return
        chart = self.chart
        spans = self._chain(engine, check, projected)
        passed = set(certified) if passed is None else passed | certified
        for position in range(len(spans)):
            if position in passed:
                continue
            following = (position+1) % len(spans)
            (_, last_point), (_, first_point) = (self._span_ends(engine, spans, position, check, projected)[1],
                                                 self._span_ends(engine, spans, following, check, projected)[0])
            box, last, first, last_error, first_error = self._connector(engine, spans, position, check, projected)
            passed.add(position)
            margin = tolerance if projected else tolerance-last_error-first_error
            if last == first and all(value.lo == value.hi for value in last) and margin == tolerance:
                continue
            if check is not None:
                check()
            engine = _renewed(engine)
            if last_point is not None and first_point is not None and not projected:
                # Both ends are boxes of the points themselves: their world distance is measured
                # directly, without the patch detour and its radial errors.
                gap = _squared(engine, last_point, _hull(last_point, first_point))
                if (1+self.metric_error)*gap.hi <= tolerance*tolerance:
                    continue
            gap = _squared(engine, _local_patch(engine, chart, last), _local_patch(engine, chart, box))
            if margin < 0 or (1+self.metric_error)*gap.hi > margin*margin:
                chart.refuse("angular_loop_closure", "declared consecutive endpoints cannot close within the band")
        if sum(type(item) is tuple and item[0] == "closed" for item in self._memo) >= 64:
            for item in [item for item in self._memo if type(item) is tuple and item[0] == "closed"]:
                del self._memo[item]
        self._memo[key] = True if len(passed) >= len(spans) else passed

    def _classify(self, engine, uv, tolerance, check, *, outer=None, far_runs=False, projected=False, closure=None):
        """``tolerance`` decides Boundary; clearance must exceed ``outer`` (default ``tolerance``); connector
        closure is decided at ``closure`` (default ``tolerance``; design C2), fold continuity by the caller (C1)."""
        # ``check`` (cancellation and predicate budget) is polled before the seam lift, per span end and connector,
        # in the walk and after the final side predicate; the arithmetic engine is renewed between spans (enclosures
        # already formed stay valid), so a long loop is not refused for one engine's operation count.
        if check is not None:
            check()
        chart = self.chart
        outer = tolerance if outer is None else outer
        relative = interval._scale(interval._sub(uv[0], engine.box(Fraction(1, 2))), chart.sweep)
        pi = engine.pi()
        full_turn = abs(chart.sweep) >= exact(tau)
        if full_turn:
            # Every angle has a representative in each chart copy; the spans
            # are chained through the seam and the query is tested in each copy.
            cut = False
        else:
            # Contract (owner decision 6, 2026-12-09): a chart coordinate whose
            # angle lies certainly beyond the chart's angular window [-pi, pi]
            # about the centre is Exterior, decided before any metric check.
            # There is no tolerance band at the sector cut; a query that only
            # touches the cut is handled below as a cut representative.
            # Pinned by test_standalone_winding_uses_source_enclosures.
            if relative.lo > pi.hi or relative.hi < -pi.hi:
                # Design C3: the answer still needs the loop closed at the requested tolerance (Codex gap1 r1 M2).
                self._check_closure(engine, tolerance if closure is None else closure, check, projected=projected)
                return "Exterior"
            # A query at the angular cut opposite the chart centre has two chart
            # representatives. Its patch point is still exact, so the boundary
            # band and the walk below are metric; only the final polygon side
            # needs one representative and is replaced by the angular hull test.
            cut = max(abs(relative.lo), abs(relative.hi)) >= pi.lo
        target = _local_patch(engine, chart, uv)
        spans = self._chain(engine, check, projected)
        # A far run (``_far_runs``) is one chord: its spans are cleared at their first visit, its inner connectors
        # are cleared and close, and no end of it is on the boundary (envelope A5, A8, A9); the ends inside it are
        # not formed. Every other closure is checked here, as the walk does.
        groups, certified = [[position] for position in range(len(spans))], frozenset()
        if far_runs and not full_turn and not cut:
            groups, certified = self._far_runs(spans, uv[1], tolerance, outer, check)
        if closure is None or closure == tolerance:
            self._check_closure(engine, tolerance, check, certified, projected)
        else:
            self._check_closure(engine, closure, check, frozenset(), projected)
        # The projected measure (``classify``) drops every radial error, ray extra and off-support radius.
        keep = (lambda value: 0) if projected else (lambda value: value)
        far = [False]*len(spans)
        for group in groups:
            if len(group) > 1:
                for position in group:
                    far[position] = True
        for position in range(len(spans)):
            if far[position]:
                continue
            ((first, first_error), _), ((last, last_error), _) = self._span_ends(engine, spans, position, check,
                                                                                 projected)
            if check is not None:
                check()
            engine = _renewed(engine)
            if any(self._on_boundary(engine, uv, target, end, tolerance, keep(error))
                   for end, error in ((first, first_error), (last, last_error))):
                return "Boundary"
        polygon = []
        uncertain = False
        visited = 0
        # The connectors' angular hull serves the cut test only (no far runs there).
        hull = [self._connector(engine, spans, position, check, projected)[0][0] for position in range(len(spans))] if cut else []
        for group in groups:
            span = spans[group[0]]
            ((first, first_error), _), _ = self._span_ends(engine, spans, group[0], check, projected)
            _, ((last, last_error), _) = self._span_ends(engine, spans, group[-1], check, projected)
            connector, _, following, _, following_error = self._connector(engine, spans, group[-1], check, projected)
            polygon.append(tuple(_midpoint(b) for b in first))
            todo = [(Fraction(0), Fraction(1), first, last, first_error, last_error, 0)]
            if len(group) > 1:
                polygon.append(tuple(_midpoint(b) for b in last))
                todo = []
                # The walk visits each span of a far run exactly once: same polls, same limit.
                for _ in group:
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
                lower, upper, left, right, left_error, right_error, depth = todo.pop()
                try:
                    box, _error, rho, extra = span.uv_rho(engine, engine.box(lower, upper), radial=False)
                    box = _hull(box, left, right)
                    # The span box's own radii cover every point it stands for (the stations
                    # at its ends included), so clearance is measured off the support exactly.
                    if self._clear(engine, uv, box, outer, keep(extra), radii=None if projected else rho):
                        polygon.append(tuple(_midpoint(b) for b in right))
                        hull.append(box[0])
                        continue
                except _BudgetExhausted:
                    pass
                middle = (lower+upper)/2
                station, station_error, station_rho, station_extra = span.uv_rho(engine, engine.box(middle),
                                                                                 radial=not projected)
                # A station off the binary64 grid encloses the exact curve only: no published
                # point witnesses it, so it may split the span but not certify a boundary
                # (owner decisions 13 and 26; Codex rounds 7 and 8).
                # Supported-range limit (owner decision 66): so Boundary is not certified at a station
                # that only the exact curve reaches.
                witnessed = span.witnessed(middle)
                if witnessed and self._on_boundary(engine, uv, target, station, tolerance, keep(station_error)):
                    return "Boundary"
                if witnessed and not self._clear(
                        engine, uv, station, outer, keep(station_error if station_rho is None else station_extra),
                        radii=None if projected else station_rho):
                    # A published point neither within the band nor clear of it: every box that
                    # holds it stays undecided, so only a refusal (or a Boundary elsewhere) can
                    # follow. Refuse now instead of walking to the visit bound.
                    raise _BudgetExhausted()
                if depth == 54:
                    uncertain = True
                    continue
                todo.append((middle, upper, station, right, station_error, right_error, depth+1))
                todo.append((lower, middle, left, station, left_error, station_error, depth+1))
            if not self._clear(engine, uv, connector, outer, keep(last_error+following_error)):
                if any(self._on_boundary(engine, uv, target, end, tolerance, keep(error))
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

    def _far_runs(self, spans, query, tolerance, outer, check=None):
        """``(groups, certified)``: span positions grouped into maximal runs of two or more consecutive spans on
        one side of the query's v range (in loop order, not across the loop's start), other spans alone; and the
        inner connectors of the runs (by the position of the span they leave), whose closure is proved here.

        A run is a lift-free shortcut of the span walk (owner decisions 35, 38 and 59), taken only inside the
        envelope (A1-A9 above ``_Envelope``): it answers only what the walk certifies, refusal for refusal. A span
        joins a run only when its ``_FarRecord`` exists (its first box and end lifts are formed, A4, A5) and its v
        range lies beyond the query's by an axial distance d with (1 - metric error) (d |height|)^2 >
        (outer + clear)^2, ``clear`` the ray extra the walk passes to ``_clear``; and the run continues only across
        a connector whose two end boxes close within the walk's direct closure test (A8) and whose v range (in the
        hull of both spans' ranges) lies beyond the query the same way with the band widened by the bounds of the
        radial errors of its two ends (A9), on the same side. Then, in the walk:
        - every end lift of the run is formed (A4) and every inner closure check passes (A8), so the walk
          refuses on neither; the other connectors are checked (``_check_closure``);
        - ``_clear`` clears the first visit and each inner connector: the v ranges are disjoint, the radial and
          angular terms of its distance are not negative (a cylinder's radius, and ``rho``, are not negative),
          so its distance is at least (d |height|)^2 and exceeds the band widened by those errors (A5, A9);
        - no end of the run is on the boundary: each end box lies in the span's v range, the patch distance
          enclosure is at least the axial one, (1 + metric error) >= (1 - metric error), and the boundary margin
          (tolerance - station error - end error) is at most ``outer``;
        - the walk would visit each span once (counted against its visit limit, ``check`` polled per span).
        The run's polygon vertices, its inner connectors and the chord between its outer ends all lie in the
        open half-plane of the chart beyond the query's v range, which does not hold the query point, so the
        chord keeps the polygon's winding about it. Cylinders of positive radius only; partial charts away from
        the cut only (``_classify``); the closing connector of the loop never joins a run."""
        singles = [[position] for position in range(len(spans))], frozenset()
        chart = self.chart
        if type(chart.support) is not Cylinder or exact(chart.support.radius) <= 0:
            return singles
        if "envelope" not in self._memo:
            self._memo["envelope"] = _chart_envelope(chart)
        envelope = self._memo["envelope"]
        if envelope is None:
            return singles
        height = abs(chart.height)
        factor, closing = 1-self.metric_error, 1+self.metric_error

        def side(low, high, band):
            if low > query.hi and factor*((low-query.hi)*height)**2 > band*band:
                return 1
            if high < query.lo and factor*((query.lo-high)*height)**2 > band*band:
                return -1
            return 0
        groups, certified, previous, before = [], set(), 0, None
        for position, span in enumerate(spans):
            record = self._far_record(position, span, envelope, check)
            current = 0 if record is None else side(record.low, record.high, outer+record.clear)
            if position and current and current == previous:
                (last, last_error), (first, first_error) = before.ends[1], record.ends[0]
                # A8: the walk's direct closure measure is at most the squared extents of the two end boxes' hull.
                gap = sum((max(a.hi, b.hi)-min(a.lo, b.lo))**2 for a, b in zip(last, first, strict=True))
                if (closing*gap <= tolerance*tolerance
                        and side(min(before.low, record.low), max(before.high, record.high),
                                 outer+last_error+first_error) == current):
                    groups[-1].append(position)
                    certified.add(position-1)
                    previous, before = current, record
                    continue
            groups.append([position])
            previous, before = current, record
        return groups, frozenset(certified)

    def _far_record(self, position, span, envelope, check=None):
        """``_far_record`` of the span at ``position``, formed once per loop (polled per span)."""
        key = ("far", position)
        if key not in self._memo:
            # Not polled: the discovery must not cost polls the walk does not make (Codex r1, r2 MEDIUM); a
            # record costs about a millisecond (fewer polls than the walk: owner decision 47).
            self._memo[key] = _far_record(span, envelope)
        return self._memo[key]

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
        pi = None
        # Axial shortcut (cylinders). The heights are strictly disjoint, so the full-turn copy test below does not
        # apply, and a cylinder of radius r >= 0 (and ``radii.lo >= 0``, else the cone guard answers False) always
        # reaches the final formula, which calls ``engine.pi()`` once (made here, at the same point, so its charge,
        # refusal and state are the old ones; the formula then takes it from here). Its radial and angular terms
        # (both radii non-negative, the sine factor non-negative) are not negative, so
        # (1 - e) axial^2 > tolerance^2 decides True exactly as the whole formula does (it needs 1 - e > 0 as
        # tolerance^2 >= 0); axial^2 is that of ``interval._square(axial).lo`` (the nearer end of the gap). Anything
        # else, or any doubt (non-rational types, another support), runs the formula below unchanged.
        below, above = uv[1], enclosure[1]
        gap = (above.lo-below.hi if below.hi < above.lo
               else below.lo-above.hi if above.hi < below.lo else None)
        height = None if gap is None else chart.height
        if (gap is not None and type(chart.support) is Cylinder and type(gap) in (Fraction, int)
                and type(height) is Fraction and type(self.metric_error) is Fraction
                and (radii is None or radii.lo >= 0) and exact(chart.support.radius) >= 0):
            pi = engine.pi()
            if (1-self.metric_error)*(gap*height)**2 > tolerance_squared:
                return True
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
        # Angular shortcut (cylinders, zero band). With tolerance^2 == 0, metric_error < 1 and an exact positive
        # radius r, a call whose angle, formed as below (the sorted ``_scale`` of ``_sub``), lies strictly inside
        # (0, pi.lo) or (-pi.lo, 0) has turns == 0 (|midpoint| < pi.lo <= midpoint(pi), so the quotient is within
        # (-1/2, 1/2)), a nearest wrapped angle > 0 (near > 0, 2 pi.lo - far > pi.lo), sine >= wrapped/pi.hi > 0 and so
        # angular = 4 r^2 sine^2 > 0, while the axial term is a square (>= 0) and the radial term is [r, r] - [r, r]
        # squared (0): the distance is positive and (1 - e) distance > 0 is True, as the formula returns. ``pi`` is made
        # here, at the one place the formula makes it (nothing between returns or refuses for such a call; the
        # formula reuses it), so its charge, refusal and state are the old ones. Every other call (types, another
        # support or engine, radii given, a band, any angle outside the open range, a seam) runs the formula unchanged.
        # The formula forms ``engine.box`` before ``engine.pi``, so an engine that carries an instance-level ``box`` or
        # ``pi`` (a hook the formula would reach, and may refuse at, before the shortcut's ``pi``) is not shortcut, and
        # no ``pi`` is made early for it. Every rational the shortcut computes with must be a ``Fraction`` of plain
        # ``int`` parts (numpy parts can overflow), and the band's type is read before it is compared.
        band_type = type(tolerance_squared)
        if ((band_type is int or band_type is Fraction) and tolerance_squared == 0 and radii is None
                and type(engine) is Canonical and type(chart.support) is Cylinder
                and type(uv) is tuple and type(enclosure) is tuple and len(uv) == len(enclosure) == 2
                and type(uv[0]) is Box and type(uv[1]) is Box
                and type(enclosure[0]) is Box and type(enclosure[1]) is Box
                and _plain_fractions(self.metric_error, chart.height, chart.sweep,
                                     uv[0].lo, uv[0].hi, uv[1].lo, uv[1].hi,
                                     enclosure[0].lo, enclosure[0].hi, enclosure[1].lo, enclosure[1].hi)
                and (band_type is int or _plain_fractions(tolerance_squared))
                and self.metric_error < 1
                and type(engine.__dict__) is dict and "box" not in engine.__dict__ and "pi" not in engine.__dict__
                and _plain_fractions(native_radius := exact(chart.support.radius)) and native_radius > 0):
            angle = interval._scale(interval._sub(uv[0], enclosure[0]), chart.sweep)
            if angle.lo > 0 or angle.hi < 0:
                pi = engine.pi() if pi is None else pi
                if (type(pi) is Box and _plain_fractions(pi.lo, pi.hi) and pi.lo <= pi.hi
                        and (angle.lo > -pi.lo if angle.hi < 0 else angle.hi < pi.lo)):
                    return True
        r0, r1 = _radii(chart.support)
        first_radius = interval._add(engine.box(r0), interval._scale(uv[1], r1-r0))
        second_radius = interval._add(engine.box(r0), interval._scale(enclosure[1], r1-r0))
        axial = interval._scale(interval._sub(uv[1], enclosure[1]), chart.height)
        if radii is not None:
            if second_radius.lo < 0:
                # At or beyond a cone apex the lift's angle is not the points' angle (a published
                # point may lie just across the axis), but ``radii`` are their actual radii and
                # ``enclosure[1]`` their heights: |p - q|^2 >= (rho - |r|)^2 + height^2 for every
                # angle, with |r| the query patch point's distance from the axis.
                if first_radius.lo < 0 <= first_radius.hi:
                    near, far = 0, max(-first_radius.lo, first_radius.hi)
                else:
                    near, far = min(abs(first_radius.lo), abs(first_radius.hi)), max(abs(first_radius.lo),
                                                                                      abs(first_radius.hi))
                radial = max(0, near-radii.hi, radii.lo-far)
                distance = interval._square(axial).lo+radial*radial
                return (1-self.metric_error)*distance > tolerance_squared
            second_radius = radii
        # Supported-range limit (owner decision 66): this cone guard also keeps some spans that are
        # axially separated from the query uncleared; the walk then refuses rather than answers.
        if second_radius.lo < 0:
            return False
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
        pi = engine.pi() if pi is None else pi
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
        distance = _squared(engine, target, self._patch(engine, uv))
        return (1+self.metric_error)*distance.hi <= margin*margin

    def _patch(self, engine, uv):
        """``_local_patch(engine, chart, uv)``, replayed from the loop's memo when the same box was projected before.

        Only a projection that succeeded is kept, under the exact bounds of ``uv`` (type and value), the engine level
        (which fixes the grid), whether its ``pi`` was still unmade, and the projection's own inputs read now
        (``_projection_inputs``: the support's start angle and radii, the chart's sweep and height), so a changed
        shape parameter is another key; a projection that made ``pi`` is not kept (the next one, on an
        engine with ``pi`` made, is). A hit replays the charges through the engine if they fit the budget. Otherwise
        the projection is formed again, so a budget refusal falls at the same operation. The memo
        is part of ``_memo``: dropped with the loop's other enclosures when its storage changes, and bounded."""
        key = None
        if (type(engine) is Canonical and type(uv) is tuple and len(uv) == 2
                and all(type(box) is Box and type(box.lo) is Fraction and type(box.hi) is Fraction for box in uv)):
            inputs = _projection_inputs(self.chart)
            if inputs is not None:
                key = (engine.level, engine._pi is None, engine.bits, engine.grid,
                       uv[0].lo, uv[0].hi, uv[1].lo, uv[1].hi, inputs)
        if key is None:
            return _local_patch(engine, self.chart, uv)
        patches = self._memo.get("patch")
        found = None if patches is None else patches.get(key)
        if found is not None:
            patch, charged = found
            if _replay_charges(engine, charged):
                return patch
            return _local_patch(engine, self.chart, uv)
        unset, before = key[1], engine.operations
        patch = _local_patch(engine, self.chart, uv)
        # Kept only if the projection also ended within the operation limit (a fallback inside it may have
        # recovered an overshoot, which a replay would not reproduce).
        if (engine._pi is None) == unset and engine.operations <= _predicates._MAX_OPERATIONS:
            if patches is None:
                patches = self._memo["patch"] = {}
            elif len(patches) >= _PATCH_MEMO:
                patches.clear()
            patches[key] = patch, engine.operations-before
        return patch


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


# Supported-range limit (owner decision 66): one ``BezierQuadricCurve`` station found in review
# still answers False here, as on the base.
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


def _station_error():
    """The query station's error set by ``_within_error``, 0 outside it."""
    error = _STATION_ERROR.get()
    return 0 if error is None else error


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
    if published is not None and all(
            a.lo <= b.lo and b.hi <= a.hi for a, b in zip(uv, published, strict=True)):
        published = uv
    elif error:
        # First the box that holds both lifts (one query, certified for each of its points);
        # where it does not resolve, each lift on its own.
        try:
            # The hull's own box as the published lift: it lies in the query box.
            hull = _hull(uv, published)
            return _within_error(domain, chart, hull, error, tolerance, boundary, what,
                                 banded=banded, published=hull)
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
    # Design C3: the loops' closure is decided at the requested ``tolerance`` in both calls.
    token = _CLOSURE.set(tolerance)
    try:
        inner = domain.contains_uv(uv, tolerance-error, boundary=boundary)
        if error and (domain.contains_uv(uv, tolerance+error, boundary=boundary) != inner
                      or published is not uv and domain.contains_uv(published, tolerance, boundary=boundary) != inner):
            chart.refuse("angular_loop_station", f"{what} leaves membership unresolved")
    finally:
        _CLOSURE.reset(token)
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
        # The station of a CylinderIntersectionCurve of a neighbouring sector reads on the representative within half
        # a turn of the chart centre (``_turn_lift``): planning clips such traces against every adjacent face.
        uv, error = _Span.bind(chart, curve).cylinder_uv(engine, engine.box(parameter),
                                                        measure_projection=True, turn_lift=True)
        publication, published = _publication_error(engine, chart, curve, parameter)
        error += publication
    except _BudgetExhausted:
        chart.refuse("angular_loop_station", "station has no unique angular lift")
    return _within_error(domain, chart, uv, error, tolerance, boundary, "radial projection",
                         published=uv if published is None else _published_uv(engine, chart, published))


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


def _probe_step(engine, chart, curve, tolerance, uv, quarter_turn, steps=32, reverse=False):
    endpoint = interval.Endpoint(chart, curve, Fraction(1, 2), 1)
    (du, dv), _ = endpoint.jet(engine)
    if reverse:
        # The authored curve of a reversed path (design C4): its traversal, and so its left side, is backwards.
        du, dv = interval._scale(du, -1), interval._scale(dv, -1)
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
    ``steps`` tolerances along the left chart normal. A registered reversed copy is probed on its authored curve
    (design C4: the station at 1/2 is the same parameter, the left side is reversed)."""
    engine = Canonical(1)
    curve, reverse = _authored(chart, curve)
    try:
        uv = station_uv(chart, curve, Fraction(1, 2))
    except TrimMembershipRefusal:
        # Only after the centred lift refused; any failure keeps its refusal.
        uv = _periodic_probe_station(chart, curve)
        if uv is None:
            raise
        try:
            return uv, _probe_step(engine, chart, curve, tolerance, uv, True, steps, reverse)
        except (_BudgetExhausted, TrimMembershipRefusal):
            pass
        raise
    try:
        return uv, _probe_step(engine, chart, curve, tolerance, uv, False, steps, reverse)
    except _BudgetExhausted:
        chart.refuse("angular_cell_ownership", "left-hand probe cannot be certified")


def left_probe(chart, curve, tolerance):
    require_supported_range(chart.face_id, chart.support, tolerance)
    return _left_probe_segment(chart, curve, tolerance)[1]


#: Probe steps, in tolerances, tried in turn by ``certified_left_probe``: the
#: unchanged 32-tolerance step first, then halved down to two tolerances.
_PROBE_STEPS = (32, 16, 8, 4, 2)
#: Walk bounds of one clearance proof (segment piece x curve piece visits, depth).
_CLEARANCE_VISITS = 4096
_CLEARANCE_DEPTH = 60


def _curve_spans(chart, curve, reverse=False):
    """Spans of one boundary curve, lifted continuously through a full-turn seam. ``reverse``: ``curve`` is the
    authored curve of a reversed path (design C4), read backwards."""
    span = _Span.bind(chart, curve)
    if span.kind == "cylinder_branch":
        # Probes use the exact branch, as before the published bound, with the fold split: a both_sine box across or
        # starting at 1/2 is the hull of both anchored halves (ANYmesher L9: unsplit, such a box never clears).
        span = replace(span, source=None, split=True, reverse=reverse)
    elif reverse:
        span = replace(span, reverse=True)            # the authored curve read backwards (section 11)
    spans = ([replace(span, fold_side=side) for side in ((1, 0) if reverse else (0, 1))]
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
        spans.extend((edge, span) for span in _curve_spans(chart, *_authored(chart, path)))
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
    def _lift_store(self):
        """The lifts of span enclosures that the clearance walks of every probe on these pieces share
        (``_span_uv``): private, bounded, and as long-lived as the pieces (and so their spans) it holds."""
        return self.__dict__.setdefault("_lifts", {})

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


def _replay_charges(engine, count):
    """Replay a completed calculation only if it fits. Otherwise let the original calculation run.

    A trigonometric reduction may handle a budget exception internally. Never predict that path.
    Only calls leaving pi unchanged are stored. As in the engine's series cache, each replayed
    charge passes through the engine so it also reaches every enclosing function record.
    """
    if type(engine) is not Canonical or engine.operations+count > _predicates._MAX_OPERATIONS:
        return False
    for _ in range(count):
        engine._charge()
    return True


#: Keys of the clearance loop's ``_memo`` that ``certified_left_probe`` sets for its walks (and removes after them).
_STEP_SEGMENTS = "probe step segments"
_SHARED_LIFTS = "probe lifts"
#: Bounds: segment boxes of one probe step, and lifts shared by the probes on one ``ProbePieces``.
_STEP_SEGMENT_BOXES = 1 << 13
_PROBE_LIFTS = 1 << 12


class _StepSegments:
    """The segment enclosures of ONE probe step, shared by the walks of all its pieces. ``_segment_box`` reads only
    the segment's ends and the parameter range (no engine, no charge, no refusal), so a box formed for one piece is
    the box every other piece would form. Bound to the very boxes ``start`` and ``end`` of the step: a walk of any
    other segment never reads it. Only the first ``_STEP_SEGMENT_BOXES`` ranges are kept."""

    __slots__ = ("start", "end", "boxes")

    def __init__(self, start, end, root):
        self.start, self.end = start, end
        self.boxes = {(Fraction(0), Fraction(1)): root}


def _span_uv(engine, span, t, lifts, shared=None):
    """``span.uv(engine, t)`` where a lift already formed for the same enclosure is reused.

    The enclosure of the span over ``t`` is always formed by ``span._point`` (its memo hits charge nothing, as
    before). Only the lift of that point is reused: a lift that succeeded is kept in ``lifts`` under the identity of
    the point (held, so the identity is not reused), the engine level and whether its ``pi`` was still unmade; a
    repeat charges exactly the operations the lift charged. A lift that makes ``pi`` is not kept (the next one,
    on an engine with ``pi`` made, is); a refused lift is never kept, nor one that ended past the operation limit (a
    fallback inside it may have recovered the overshoot, which a replay does not reproduce). A cylinder branch has
    no point to key on.

    Both the walk and the optional ``ProbePieces`` store check the live chart scalars, even on a local hit:
    a poll may have run between visits. Holding the frozen span and its point pins their identities. A different
    span (including its lift reference and chart copy) or a fresh point after a memo drop cannot hit."""
    if type(span) is not _Span or span.kind == "cylinder_branch" or type(engine) is not Canonical:
        return span.uv(engine, t)
    inputs = _projection_inputs(span.chart)
    if inputs is None:
        return span.uv(engine, t)
    point = span._point(engine, t)
    unset = engine._pi is None
    key = (id(span), span.copy, inputs, id(point), engine.level, engine.bits, engine.grid, unset)
    found = lifts.get(key)
    if found is None and shared is not None:
        found = shared.get(key)
    if found is not None and found[0] is span and found[1] is point and _replay_charges(engine, found[2]):
        return found[3]
    before = engine.operations
    u, v = span._lifted(engine, point)
    if span.copy:
        u = interval._add(u, interval._scale(_period(engine, span.chart), span.copy))
    if (engine._pi is None) == unset and engine.operations <= _predicates._MAX_OPERATIONS:
        lifts[key] = (span, point, engine.operations-before, (u, v))
        if shared is not None:
            if len(shared) >= _PROBE_LIFTS:
                shared.clear()
            shared[key] = lifts[key]
    return u, v


def _piece_clear(clearance, start, end, piece, check):
    """Whether every patch point of the chart segment start-end is certified at a positive
    metric distance from every patch point of ``piece`` (a span, or a fixed connector box);
    False when not proved within the walk bounds of this piece.

    Within one call the lift of a span enclosure formed before (``_span_uv``) and the segment enclosure of a
    parameter range are reused; the operations charged, the renewal and every refusal are those of forming them
    again. The loop memo of ``certified_left_probe`` may also hold the segment enclosures of this very segment
    (``_StepSegments``) and the lifts of the pieces (``_SHARED_LIFTS``); a direct call on any other ``clearance``
    forms its own."""
    if check is not None:
        check()
    if isinstance(piece, _Connector):
        piece = piece.box()
    if piece is None:
        return False
    engine = Canonical(1)
    fixed = not isinstance(piece, _Span)
    memo = getattr(clearance, "_memo", None)
    step, shared = (memo.get(_STEP_SEGMENTS), memo.get(_SHARED_LIFTS)) if type(memo) is dict else (None, None)
    if type(step) is not _StepSegments or step.start is not start or step.end is not end:
        step = None
    if type(shared) is not dict:
        shared = None
    lifts, segments = {}, ({} if step is None else step.boxes)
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
            box = piece if fixed else _hull(_span_uv(engine, piece, engine.box(t0, t1), lifts, shared),
                                            _span_uv(engine, piece, engine.box(t0), lifts, shared),
                                            _span_uv(engine, piece, engine.box(t1), lifts, shared))
            segment = segments.get((s0, s1))
            if segment is None:
                segment = _segment_box(engine, start, end, s0, s1)
                if len(segments) < _STEP_SEGMENT_BOXES:
                    segments[s0, s1] = segment
            if clearance._clear(engine, segment, box, 0):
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
    require_supported_range(chart.face_id, chart.support, tolerance)
    if isinstance(boundaries, ProbePieces):
        if check is not None and boundaries.__dict__.get("_check") is None:
            boundaries.__dict__["_check"] = check     # the index polls per piece as it forms their lifts
        index = boundaries.axial_index
    else:
        index = _AxialIndex([piece for _, piece in boundaries], check)
    clearance = AngularLoop(chart, (), _metric_error(chart.support))
    construction, constructed, cleared, undecided = None, False, False, None
    # The walks of this call's pieces share the segment enclosures of their step and, on ``ProbePieces``, the lifts
    # of the pieces' spans (``_piece_clear``, ``_span_uv``). Both live in the short-lived clearance loop's memo
    # only for the walks of the step / call.
    shared = getattr(clearance, "_memo", None)
    if type(shared) is not dict:
        shared = {}                 # a clearance stand-in without a memo: its walks form everything themselves
    if isinstance(boundaries, ProbePieces):
        shared[_SHARED_LIFTS] = boundaries._lift_store
    try:
        for steps in _PROBE_STEPS:
            shared.pop(_STEP_SEGMENTS, None)
            if check is not None:
                check()
            try:
                station, probe = _left_probe_segment(chart, curve, tolerance, steps)
            except TrimMembershipRefusal as refusal:
                construction = construction or refusal
                continue
            constructed = True
            # The v range of the walk's own segment enclosure (it contains each segment piece the walk forms); the
            # box is also the walks' segment enclosure of the whole parameter range.
            root = _segment_box(None, station, probe, Fraction(0), Fraction(1))
            span = root[1]
            shared[_STEP_SEGMENTS] = _StepSegments(station, probe, root)
            candidates = (boundaries[position] for position in index.query(span.lo, span.hi))
            if not all(_piece_clear(clearance, station, probe, piece, check)
                       for edge, piece in candidates if edge is None or edge != source):
                continue
            shared.pop(_STEP_SEGMENTS, None)
            cleared = True
            try:
                decision = decide(probe)
            except TrimMembershipRefusal as refusal:
                decision, undecided = None, undecided or refusal
            if decision is not None:
                return decision
    finally:
        shared.pop(_STEP_SEGMENTS, None)
        shared.pop(_SHARED_LIFTS, None)
    if not constructed:
        raise construction
    if undecided is not None:
        raise undecided
    if cleared:
        chart.refuse("angular_cell_ownership", "hole probe has no unique certified material owner")
    chart.refuse("angular_cell_ownership", "probe step crosses or cannot clear another boundary")
