"""Certified membership of closed angular paths without an authored trim certificate."""
from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import tau
from operator import is_
from types import FunctionType, MemberDescriptorType

import numpy as np

from . import exact_predicates as _predicates
from . import r4_published_span as _published_span
from . import runtime_diagnostics as _diagnostics
from . import r4_cylinder_ordering as interval
from .arrangement_geometry import BezierPath, LinePath
from .branch_curves import BezierQuadricCurve
from .errors import GeometryError
from .exact_curves import CylinderIntersectionCurve, EllipticArc, authored_reading
from .exact_predicates import (Box, Canonical, Outcome, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector,
                               grid_bits)
from .line_ranges import LineRange
from .quadric_curves import IDENTITY, QuadricIntersectionCurve
from .r4_angular_patch import require_single_turn
from . import r4_native_partial_trim as _partial
from .r4_native_partial_trim import _squared
from .r4_default_ordering import StoredChart     # already imported at load by r4_native_partial_trim: no new cycle
from .r4_oblique_cone_section import section_sincos
from . import r4_oblique_cone_section as _section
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
_TRIG_MEMO = 16          # u intervals per loop whose patch sine and cosine ``AngularLoop._cylinder_patch`` keeps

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
    # The transverse lift (``_lift_pair``) of the last lifted pair (x, y) of a reference span: one entry, outside
    # ``_memo`` (its size and eviction are untouched). Not an init field, so ``replace`` starts it empty; emptied
    # with the loop's other enclosures (``AngularLoop._drop_if_changed``).
    _lift_memo: list = field(default_factory=lambda: [None], init=False, compare=False, hash=False, repr=False)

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

    def uv_rho(self, engine, t, *, radial=True, _line=None):
        """``uv_radial``, the box of the enclosed points' radii (``None``: on the support) and
        the part of the error that ``rho`` does not cover (a published point off an axis ray).

        ``radial=False`` leaves the radial error out (``None``): the walk measures clearance
        from ``rho`` itself.

        ``_line`` is private: the ``_LineStation`` that the default clearance walk (``AngularLoop._classify``) carries
        for this span (``_line_uv_rho``). It only reaches the one place that forms a missing ``"points"`` entry
        (``_points``); every other caller leaves it None and every call below is then made exactly as it always was."""
        if self.kind == "cylinder_branch":
            uv, error, rho, extra = self._cylinder_box(engine, t)
            if self.copy:
                uv = (interval._add(uv[0], interval._scale(_period(engine, self.chart), self.copy)), uv[1])
            return uv, error, rho, extra
        key = ("uv_rho", engine.level, type(t.lo), t.lo, type(t.hi), t.hi, radial)
        found = self._memo.get(key)
        if found is None:
            found = self._remember(key, self._uv_rho(engine, t, radial) if _line is None
                                   else self._uv_rho(engine, t, radial, _line))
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
        worlds = [_published_span.cylinder_published_range(engine, self.source, authored)]
        if self.alias is not None:
            worlds.append(_published_span.cylinder_published_range(engine, self.alias, t))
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

    def _uv_rho(self, engine, t, radial, _line=None):
        # Only the first read of the enclosure may form it (a miss); ``radial_parts`` below reads the entry just stored.
        points = self._points(engine, t) if _line is None else self._points(engine, t, _line)
        lifted = points[0]
        # The lifted point is the very point of the span (an oblique line, an ellipse): its transverse part varies and
        # ``_lift_pair`` would not hit, so it is not asked and its slot is left as it is. A lifted ray (another
        # object) or a replaced ``_lift_pair`` goes through it. The identity only chooses the route: both give ``_lifted``.
        # ``_lift_pair`` is read raw from the class dictionary of an exact ``_Span`` without attribute hooks: no descriptor
        # or caller code runs to choose the route (any other span asks ``self._lift_pair``).
        if lifted is points[1] and type(self) is _Span and _native_lift_route():
            u, v = self._lifted(engine, lifted)
        else:
            u, v = self._lift_pair(engine, lifted)
        if self.copy:
            u = interval._add(u, interval._scale(_period(engine, self.chart), self.copy))
        return ((u, v), *self.radial_parts(engine, t, radial))

    def _lift_pair(self, engine, point):
        """``self._lifted(engine, point)``, with the transverse part u reused when the same pair (x, y) was lifted last.

        Only for a span with a seam ``reference`` that is a plain ``((Box, Box), Box)`` (``_plain_reference``), on a
        native ``StoredChart`` of a native ``Cylinder`` (``_native_chart``), a native engine and plain boxes: nothing
        else is read or skipped, so every other span runs ``_lifted`` as before. u depends only on the lifted x and y,
        the reference, the chart's sweep, the engine's level and its ``pi`` (the height enters v alone): a lift that
        completed (no refusal, no budget overshoot, ``pi`` neither made nor changed) is kept with the operations it
        charged, and a repeat charges exactly those through the engine (``_replay_charges``, so enclosing function
        records see them) when they fit the budget; else the lift is formed again, so a refusal or exhaustion falls
        at the same operation. v is formed as ``_lifted`` forms it."""
        reference = self.reference
        if reference is None:
            return self._lifted(engine, point)
        slot = self._lift_memo
        found = slot[0]
        held = found is not None and found[1] is reference          # the kept reference was proved plain
        key = _lift_key(self, engine, point, held)
        if key is None:
            return self._lifted(engine, point)
        chart = self.chart
        if held and found[2] is chart and found[0] == key and _replay_charges(engine, found[3]):
            return found[4], interval._scale(point[2], 1/chart.height)
        before, pi = engine.operations, engine._pi
        u, v = self._lifted(engine, point)
        if engine._pi is pi and engine.operations <= _predicates._MAX_OPERATIONS:
            slot[0] = key, reference, chart, engine.operations-before, u
        return u, v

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
        if type(self.source) is EllipticArc:
            return self._planar(engine, _published_span.ellipse_deviation(self.source))
        return self._planar(engine, _published_span.line_deviation(self.source))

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
        phase = interval._add(phase, _lifted_atan2(engine, across, along))
        chart = self.chart
        return (interval._add(engine.box(Fraction(1, 2)), interval._scale(phase, 1/chart.sweep)),
                interval._scale(z, 1/chart.height))

    def _point(self, engine, t):
        """Chart-local enclosure of the span over ``t`` (a lifted ray stands in on an axis ray)."""
        return self._points(engine, t)[0]

    def _points(self, engine, t, _line=None):
        """``(lifted, point, extra, rho)``: the enclosure to lift, the enclosure of the points
        themselves, a world distance bound between each point and a point of ``lifted``'s
        angle with the same radius and height, and a box of the points' radii (``None``: take
        it from ``point``).

        ``lifted`` is ``point`` with ``extra`` 0, except on an axis ray, where the exact ray
        stands in for the angle: ``extra`` is then twice the published deviation from the exact
        line (a point at distance d from a point on the ray is within 2d of the ray's point at
        its own radius), or ``None`` when the box holds the axis.

        ``_line`` (private, see ``uv_rho``): on a memo miss the line station of the walk forms the enclosure
        (``_line_enclose``) when it serves ``t``; it answers None, with nothing charged, otherwise, and ``_enclose``
        runs as ever. The memo key, its entry and its eviction are the same either way.
        """
        key = ("points", engine.level, type(t.lo), t.lo, type(t.hi), t.hi)
        found = self._memo.get(key)
        if found is None:
            formed = None if _line is None else _line_enclose(self, _line, engine, t)
            found = self._remember(key, self._enclose(engine, t) if formed is None else formed)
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
            # Two hull calls, as on main (a replaced or refusing ``_hull`` sees both; the two results are distinct objects).
            lifted = _hull(found[0], other[0])
            return lifted, _hull(found[1], other[1]), extra, rho
        chart = self.chart
        if self.kind == "bezier_quadric":
            from .r4_branch_station import branch_jet

            if self.fold_side is not None:
                t = Box((self.fold_side+t.lo)/2, (self.fold_side+t.hi)/2)
            point, = branch_jet(engine, self.coefficients[0], t, order=0, fold_side=self.fold_side)
            point = _local_point(chart, point)
            # Owner decisions 26 and 61: hull the evaluator's published output over ``t`` (proved bound,
            # ``bezier_quadric_published_range``; it refuses where it cannot bound).
            published = (None if self.source is None
                         else _published_span.bezier_quadric_published_range(engine, self.source, t))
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
        if _published_span.float_parameters(t) is None:
            return rho
        width = sum(self.published_widths(engine)[:2])
        return Box(max(0, rho.lo-width), rho.hi+width)

    def _ellipse(self, engine, t):
        """The elliptic span over ``t``: exact enclosure, published widening, and its radii from
        the trigonometric polynomial rho^2 = A + B cos + C sin + D cos 2a + E sin 2a in mean-value
        form (exact for a circle about the axis)."""
        chart = self.chart
        center, u, v, angle, sweep = self.coefficients
        middle = angle+sweep*(t.lo+t.hi)/2
        width = abs(sweep)*(t.hi-t.lo)/2
        at = section_sincos(engine, middle) if middle else (engine.box(0), engine.box(1))
        # The enclosure and the radii polynomial run on integers (``_ellipse_point``, ``_ellipse_radii``) when the
        # gate holds (nothing it reads runs caller code); a decline of either leaves its original statements.
        native = _native_ellipse(engine)
        point = _ellipse_point(center, u, v, at, width) if native else None
        if point is None:
            sine, cosine = (Box(max(-1, value.lo-width), min(1, value.hi+width)) for value in at)
            point = tuple(interval._add(engine.box(c), interval._add(interval._scale(cosine, a),
                                                                      interval._scale(sine, b)))
                          for c, a, b in zip(center, u, v, strict=True))
        terms, slope = self._memo.get("rho terms") or self._remember("rho terms", _rho_terms(center, u, v))
        # The point step (or its fallback) and the terms lookup may have run caller code (a replaced ``_remember``, a
        # coefficient subclass): the gate is asked again, and a decline leaves the original statements below.
        reach = _ellipse_radii(terms, slope, width, at) if native and _native_ellipse(engine) else None
        if reach is None:
            s_m, c_m = at
            double = (interval._sub(interval._square(c_m), interval._square(s_m)),
                      interval._scale(interval._product(s_m, c_m), 2))
            value = engine.box(terms[0])
            for k, trig in zip(terms[1:], (c_m, s_m, *double), strict=True):
                value = interval._add(value, interval._scale(trig, k))
            reach = Box(max(0, value.lo-slope*width), max(0, value.hi+slope*width))
        rho = engine.sqrt(reach)
        if self.source is not None:
            ends = _published_span.float_parameters(t)
            if ends is not None and ends[0] == ends[1]:
                # One binary64 parameter: the published point itself.
                world = _published_span.ellipse_published_range(engine, self.source, t)
                point = _hull(point, _local_point(chart, world))
                rho = None
            elif ends is not None:
                widths = self.published_widths(engine)
                point = tuple(Box(box.lo-w, box.hi+w) for box, w in zip(point, widths, strict=True))
                rho = Box(max(0, rho.lo-widths[0]-widths[1]), rho.hi+widths[0]+widths[1])
        return point, point, 0, rho

    def _published(self, engine, t, point):
        """Hull a polynomial span's exact enclosure with its evaluator's published output over ``t``."""
        curve = self.source
        if curve is None:
            return point
        bound = {LinePath: _published_span.line_published_range,
                 LineRange: _published_span.line_range_published_range,
                 BezierPath: _published_span.bezier_published_range}[type(curve)]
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


# The raw import-time ``__hash__`` and ``__eq__`` of ``Fraction`` from the same snapshot (None where it lacks the name:
# ``_native_key_hashing`` is then never true and a station replay looks its record up after the engine state, as before).
_NATIVE_FRACTION_HASH = next((value for name, value in _predicates._NATIVE_FRACTION_NAMESPACE if name == "__hash__"),
                             None)
_NATIVE_FRACTION_EQ = next((value for name, value in _predicates._NATIVE_FRACTION_NAMESPACE if name == "__eq__"), None)


def _native_key_hashing():
    """Whether the raw ``Fraction`` ``__hash__`` and ``__eq__`` entries are the import-time objects (class dictionary
    reads, nothing runs): hashing and comparing a station key then runs no caller code."""
    members = vars(Fraction)
    return (_NATIVE_FRACTION_HASH is not None and members.get("__hash__") is _NATIVE_FRACTION_HASH
            and _NATIVE_FRACTION_EQ is not None and members.get("__eq__") is _NATIVE_FRACTION_EQ)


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


# ``_Span._ellipse`` on integers. Its enclosure and radii are sums of products of ordered boxes with plain ``Fraction``
# coefficients, so every endpoint is a signed integer over one common denominator (the ``lcm`` of the operands': any
# rational is taken, a binary one is the cheap case), formed as ``Fraction`` once. The extreme of each product is fixed
# by the sign of the coefficient (``interval._scale``) or taken over the corners (``interval._product``), the square of a
# box holding zero starts at zero (``interval._square``), and the clamps keep the original ends (``max(-1, ...)`` and the
# like give the int itself on a tie, which only the radii box keeps: ``_ellipse_radii`` returns the int 0 where
# ``max(0, ...)`` does). Nothing is rounded or narrowed. Anything the gate or a part does not take (``_native_ellipse``,
# ``_ellipse_point`` and ``_ellipse_radii`` answer None) runs the original statements, which no integer step has changed
# or charged: the engine is not touched here.
_NATIVE_FRACTION_POW = next((value for name, value in _predicates._NATIVE_FRACTION_NAMESPACE if name == "__pow__"), None)
_NATIVE_ENGINE_BOX = vars(_predicates._NATIVE_CANONICAL_CLASS).get("box")
# ``interval.F`` is the ``Fraction`` that ``interval._square`` calls for a box through zero. The import-time helpers the
# integer steps and their gate call are held here and called directly (never as ``_predicates.<name>`` or ``math.lcm``,
# which a caller may have replaced: the original statements call none of them, so no replacement may run). The box
# parts are ``_NATIVE_BOX_PARTS`` (below).
_INTERVAL_NAMES = ("_add", "_sub", "_scale", "_product", "_square", "_ordered", "_box_parts", "Box", "F")
_NATIVE_INTERVAL = tuple(vars(interval).get(name) for name in _INTERVAL_NAMES)
_NATIVE_PLAIN_GRID = _predicates._plain_grid
_NATIVE_VALUES = _predicates._native_values
_LCM = math.lcm


def _native_ellipse(engine):
    """Whether the statements of ``_Span._ellipse`` between ``section_sincos`` and ``engine.sqrt`` run no caller code: a
    native ``Canonical`` (``_plain_grid``) whose ``box`` is the import-time function, native ``Fraction`` and ``Box``
    with their raw ``__sub__``, ``__pow__`` and (as ``_segment_rho``) ``__neg__``, ``__bool__`` and ``__rmul__``
    entries (a clamp to -1 or 1 can leave a plain ``int`` for ``Fraction.__rmul__``), and the interval helpers and
    ``interval.F`` they call. Raw class and module dictionary reads and identity tests only; the helpers of this
    gate are the import-time objects, so a replaced one is never run."""
    return (vars(_predicates).get("_native_values") is _NATIVE_VALUES and _NATIVE_PLAIN_GRID(engine) is not None
            and _NATIVE_ENGINE_BOX is not None
            and vars(type(engine)).get("box") is _NATIVE_ENGINE_BOX and "box" not in engine.__dict__
            and _predicates.Box is Box and _predicates.Fraction is Fraction and _predicates.exact is exact
            and _NATIVE_VALUES() and _native_subtraction() and _native_segment_operators()
            and _NATIVE_FRACTION_POW is not None and vars(Fraction).get("__pow__") is _NATIVE_FRACTION_POW
            and all(map(is_, map(vars(interval).get, _INTERVAL_NAMES), _NATIVE_INTERVAL)))


def _ellipse_point(center, u, v, at, width):
    """The point box of ``_Span._ellipse``: ``center + cos*u + sin*v`` per chart coordinate, with the sine and cosine
    boxes of ``at`` widened by ``width`` and clamped to ``[-1, 1]``; else None. Taken for exact tuples of three native
    ``Fraction`` (and the ordered boxes of ``_box_parts``), and when the clamped boxes stay ordered."""
    if (type(center) is not tuple or type(u) is not tuple or type(v) is not tuple or len(center) != 3
            or len(u) != 3 or len(v) != 3 or (type(at) is not tuple and type(at) is not list) or len(at) != 2):
        return None
    shape = _plain_parts((*center, *u, *v, width))
    sine, cosine = map(_NATIVE_BOX_PARTS, at)
    if shape is None or sine is None or cosine is None:
        return None
    numerators, denominators = shape
    (sln, sld, shn, shd), (cln, cld, chn, chd) = sine, cosine
    one = _LCM(sld, shd, cld, chd, denominators[9])                # the trig boxes' denominator
    pad = numerators[9] * (one // denominators[9])
    s_lo, s_hi = max(sln*(one//sld) - pad, -one), min(shn*(one//shd) + pad, one)
    c_lo, c_hi = max(cln*(one//cld) - pad, -one), min(chn*(one//chd) + pad, one)
    if s_lo > s_hi or c_lo > c_hi:
        return None
    common = _LCM(*denominators[:9])
    scale = common * one
    point = []
    for i in range(3):
        c = numerators[i] * (common // denominators[i])
        a = numerators[i+3] * (common // denominators[i+3])
        b = numerators[i+6] * (common // denominators[i+6])
        base = c*one
        low = base + (c_lo*a if a >= 0 else c_hi*a) + (s_lo*b if b >= 0 else s_hi*b)
        high = base + (c_hi*a if a >= 0 else c_lo*a) + (s_hi*b if b >= 0 else s_lo*b)
        point.append(Box(Fraction(low, scale), Fraction(high, scale)))
    return tuple(point)


def _ellipse_radii(terms, slope, width, at):
    """The box ``_Span._ellipse`` takes the square root of: the range over ``at = (sine, cosine)`` of
    ``A + B cos + C sin + D (cos^2 - sin^2) + E (2 sin cos)`` for ``terms = (A, B, C, D, E)``, widened by
    ``slope * width`` and clamped below at the int 0 (as ``max(0, ...)``); else None."""
    if (type(terms) is not tuple or len(terms) != 5 or (type(at) is not tuple and type(at) is not list)
            or len(at) != 2):
        return None
    shape = _plain_parts((*terms, slope, width))
    sine, cosine = map(_NATIVE_BOX_PARTS, at)
    if shape is None or sine is None or cosine is None:
        return None
    numerators, denominators = shape
    (sln, sld, shn, shd), (cln, cld, chn, chd) = sine, cosine
    one = _LCM(sld, shd, cld, chd)
    s_lo, s_hi, c_lo, c_hi = sln*(one//sld), shn*(one//shd), cln*(one//cld), chn*(one//chd)
    cc, ss = sorted((c_lo*c_lo, c_hi*c_hi)), sorted((s_lo*s_lo, s_hi*s_hi))
    c_square = (cc[0] if c_lo > 0 or c_hi < 0 else 0, cc[1])           # ``interval._square``
    s_square = (ss[0] if s_lo > 0 or s_hi < 0 else 0, ss[1])
    corners = (s_lo*c_lo, s_lo*c_hi, s_hi*c_lo, s_hi*c_hi)
    d_lo, d_hi = c_square[0] - s_square[1], c_square[1] - s_square[0]       # cos^2 - sin^2
    e_lo, e_hi = 2*min(corners), 2*max(corners)                              # 2 sin cos
    common = _LCM(*denominators[:5])
    a, b, c, d, e = (n * (common // m) for n, m in zip(numerators[:5], denominators[:5]))
    low = (a*one*one + one*((b*c_lo if b >= 0 else b*c_hi) + (c*s_lo if c >= 0 else c*s_hi))
           + (d*d_lo if d >= 0 else d*d_hi) + (e*e_lo if e >= 0 else e*e_hi))
    high = (a*one*one + one*((b*c_hi if b >= 0 else b*c_lo) + (c*s_hi if c >= 0 else c*s_lo))
            + (d*d_hi if d >= 0 else d*d_lo) + (e*e_hi if e >= 0 else e*e_lo))
    scale = common * one * one
    pad_n, pad_d = numerators[5] * numerators[6], denominators[5] * denominators[6]       # slope * width
    low, high, scale = low*pad_d - pad_n*scale, high*pad_d + pad_n*scale, scale*pad_d
    return Box(Fraction(low, scale) if low > 0 else 0, Fraction(high, scale) if high > 0 else 0)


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
    keys = []
    for curve in curves:
        if type(curve) in (LinePath, LineRange, BezierPath, EllipticArc, CylinderIntersectionCurve):
            try:
                keys.append(_published_span.stored_geometry(curve))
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


# Import-time objects that the reuse of ``_Span._lift_pair`` and ``AngularLoop._cylinder_patch`` stands on: every one
# is compared by identity at the call, and a replaced one leaves the original statements to run.
_NATIVE_FUNCTION_KEY = _predicates._function_key
_NATIVE_REUSED = _predicates._reused
_NATIVE_SPAN_LIFTED = vars(_Span)["_lifted"]
_NATIVE_LIFT_PAIR = vars(_Span)["_lift_pair"]       # ``_Span._uv_rho`` skips it only while it is this object
_NATIVE_LIFT_HELPERS = (interval._add, interval._sub, interval._product, interval._scale,
                        interval._ordered, interval._box_parts, interval.Box)


def _patch_helpers():
    """The cylinder patch reuses the angle at a different height. Check its skipped reads in both replay routes."""
    return (_local_patch, _radii, exact, _trig, _midpoint, section_sincos, interval._add, interval._scale,
            interval._product, interval.Box, vars(_predicates).get("_sincos_series_on_grid"),
            vars(_predicates).get("_NATIVE_SINCOS"), vars(math).get("floor"),
            # The grid sine and cosine and the reduction, stop and charge helpers that ``_StationHeight`` reads in place of it.
            *map(vars(_predicates).get, ("_sincos_on_grid", "_sincos_helpers_native", "_sincos_reduction",
                                         "_sincos_stop", "_sincos_charges")))


_NATIVE_PATCH_HELPERS = _patch_helpers()


def _native_arithmetic():
    """Whether the ``Fraction`` operators the reused statements apply are the import-time ones (the hot members that
    ``_predicates._native_values`` compares, subtraction, negation, truth value and reflected product; raw class
    dictionary reads, no replacement runs): a reused calculation then skips no operator of a caller."""
    return _predicates._native_values() and _native_subtraction() and _native_segment_operators()


def _engine_state(engine):
    """``(level, (bits, grid), pi)`` of an untouched native ``Canonical`` (``pi`` ``None`` or its two bounds), else
    ``None``: the gate of the series reuse of ``exact_predicates`` (``_function_key``: exactly ``Canonical`` with its
    import-time namespace, a plain instance dict of the engine's own five names, native ``Box`` and ``Fraction``),
    native ``Fraction`` operators, and ``pi`` is a plain box. No caller code runs."""
    if (type(engine) is not Canonical or _predicates.Canonical is not Canonical or _predicates.Box is not Box
            or _predicates.Fraction is not Fraction or _predicates._function_key is not _NATIVE_FUNCTION_KEY
            or _predicates._reused is not _NATIVE_REUSED or not _native_arithmetic()):
        return None
    grid = _NATIVE_FUNCTION_KEY(engine)
    if grid is None:
        return None
    pi = engine._pi
    if pi is None:
        return engine.level, grid, None
    try:
        if type(pi) is Box and _plain_fractions(pi.lo, pi.hi):
            return engine.level, grid, (pi.lo, pi.hi)
    except AttributeError:
        pass
    return None


# ------------------------------------------------------------------ near-zero atan of ``_Span._lifted``
#
# ``_lifted`` forms ``engine.atan2(across, along)``. For ``along.lo > 0`` that is ``atan(div(across, along))`` (the
# first branch of ``Canonical.atan2``), and the quotient of a lift near an axis of the reference is a tiny grid box,
# often one that straddles zero. ``Canonical.atan`` of such a box is, by ``_atan_uncached`` (grid ``g = 2**bits``,
# every value below an integer ``v`` standing for ``v / g``):
#   * ``0 <= lo``:  the terminal branch on [lo, hi];   * ``hi < 0``: the negation of the terminal branch on [-hi, -lo];
#   * ``lo < 0 <= hi``: ``Box(atan([lo, lo]).lo, atan([hi, hi]).hi)``, i.e. the terminals on [-lo, -lo] and [hi, hi].
# The terminal branch on [xl, xh] (``_atan_terminal_on_grid``) reduces to d = [dl, dh] (steps 1-5 below, exactly as
# there) and runs the series loop on d. With ``dh ** 3 <= 3 * 2**(2 bits - 4)`` (the loop's own test at n = 0, decided
# on the integers) the series stops in its first pass: three charges (div, add, mul), the pre-tail interval is
# [dl, dh] (the term d / 1), and the final add of the padding [-t, t], t = (dh/g)**3 / 3 <= 1 / (16 g), floors the
# lower end of dl - t g and ceils the upper end of dh + t g on the grid: dl - 1 and dh + 1 when t > 0 (dh > 0, which
# holds exactly when xh > 0), else no padding and [0, 0]. ``mul(2, .)`` of grid multiples is exactly the doubling.
# Charges per tiny terminal: square, add, sqrt, add, div, square, three charges of one loop pass, the tail add, the
# final mul = 11 (negations charge nothing). A tiny terminal is computed first without touching the engine; its 11
# charges follow through ``_replay_charges`` (every one is an ``engine._charge()`` call, so an open function record
# sees it) only if all of them fit the operation limit, else the original ``engine.atan`` runs and refuses at its own
# operation. A
# terminal that is not tiny (more series passes) but lies in [0, 1] is run by the original
# ``_atan_terminal_on_grid`` itself (``finish=True``), which charges each step before its arithmetic, as
# ``_atan_uncached`` reaches it: the shortcut skips the ``_reused`` lookup and the outer ``atan`` calls around it, and the
# series' closing add and the final mul of 2 run as their two charges plus exact integer arithmetic (no ``Fraction`` power). A half whose argument is
# above 1, a box that is not on the grid and any failed guard run the original ``engine.atan`` in the original order.
# Cache state: the original ``atan`` stores each completed box in ``_FUNCTION_CACHE``; a shortcut stores nothing
# there, so the cache only lacks entries the original would have added (a later identical ``atan`` forms the same value
# with the same charges). The returned bits, the engine's ``operations`` and ``pi``, the refusals and the counts every
# enclosing function record sees are those of the original; no other module state is touched.

# The ``exact_predicates`` names the original ``atan`` chain reads or calls (the arithmetic primitives, ``pi`` and the
# series reuse with their record, key and copy helpers, the outward-rounding helpers ``mul``, ``div`` and ``square``
# call, and ``_NATIVE_ATAN``): a static tuple, every name a real import-time object of that module (a missing one fails
# the lookup below at load; nothing is filtered).
_NATIVE_ATAN_NAMES = (
    "Canonical", "Box", "Fraction", "exact", "grid_bits", "_function_key", "_reused", "_atan_terminal_on_grid",
    "_atan_series_on_grid", "_grid_multiples", "_grid_mul", "_native_values", "_box_parts", "_BudgetExhausted",
    "_begin_record", "_end_record", "_note_pi_made", "_count_charge", "_plain_grid", "_ordered_parts",
    "_pi_cache_key", "_memo_engine", "_NATIVE_ATAN", "_mul_outward", "_outward", "_div_outward", "_square_outward",
    "_plain_int", "_plain_fraction", "_plain_argument", "_int_parts", "_frozen", "_thawed", "_pi_marks", "_copied")
# The stores the chain reads (``_FUNCTION_CACHE``, ``_FUNCTION_RECORDS``, ``_PI_CACHE``, ``_MEMO_PI_CACHE``: plain
# ``dict``; ``_PI_CACHE_LOCK``: the lock type of import time) are checked by type, so no mutable store is held here.
_NATIVE_ATAN_VALUES = tuple(vars(_predicates)[name] for name in _NATIVE_ATAN_NAMES)
_NATIVE_ATAN_STORES = ("_FUNCTION_CACHE", "_FUNCTION_RECORDS", "_PI_CACHE", "_MEMO_PI_CACHE")
_NATIVE_LOCK_TYPE = type(_predicates._PI_CACHE_LOCK)
_NATIVE_BOX_PARTS = _predicates._box_parts
_ISQRT = math.isqrt                                       # ``math.isqrt`` of import time (also read by the chain)
_TERMINAL_ON_GRID = _predicates._atan_terminal_on_grid      # the original terminal branch, called as it is
_ATAN_MIN_BITS = 16         # the series test shifts by 2 bits - 4
_ATAN_SMALL_SHIFT = 38      # a terminal runs only on arguments of at most g >> 38 (the exact test below decides)


def _native_atan_chain():
    """Whether every ``exact_predicates`` name the original ``atan`` chain reads is the import-time object (compared
    by identity, raw module dictionary reads; no replacement runs)."""
    found = vars(_predicates).get
    return (all(map(is_, map(found, _NATIVE_ATAN_NAMES), _NATIVE_ATAN_VALUES))
            and all(type(found(name)) is dict for name in _NATIVE_ATAN_STORES)
            and type(found("_PI_CACHE_LOCK")) is _NATIVE_LOCK_TYPE
            and found("math") is math and vars(math).get("isqrt") is _ISQRT       # read by the terminal's sqrt step
            and _TERMINAL_ON_GRID is found("_atan_terminal_on_grid"))


def _atan_unit(g, bits, xl, xh):
    """``(lo, hi)`` scaled by g of ``Canonical._atan_terminal_on_grid(engine, xl, xh)`` for scaled 0 <= xl <= xh when
    its series stops at n = 0, else None. Pure integer arithmetic; steps 1-5 are those of ``_atan_terminal_on_grid``."""
    if xh > g >> _ATAN_SMALL_SHIFT:
        return None
    sl, sh = (xl * xl) >> bits, -((-(xh * xh)) >> bits)                       # 1. square
    ah = (g + sh) * g                                                         # 2. add (exact)
    tl, th = _ISQRT((g + sl) * g), _ISQRT(ah)                                 # 3. sqrt
    if th * th < ah:
        th += 1
    dl, dh = (xl * g) // (g + th), -((-(xh * g)) // (g + tl))                 # 4. add (exact), 5. div
    if dh ** 3 > 3 << (2 * bits - 4):                                         # the series' stop test at n = 0
        return None
    return (2 * (dl - 1), 2 * (dh + 1)) if dh else (0, 0)


def _terminal_atan(engine, bits, g, xl, xh):
    """The terminal branch of ``Canonical._atan_uncached`` on the scaled grid multiples [xl, xh] (a ``Box``), or None
    with nothing charged when the original ``atan`` must run: an argument outside [0, g], or a tiny terminal whose 11
    charges would not fit the operation limit (the original then refuses at its own operation). The guards of
    ``_lifted_atan2`` (native engine, chain and ``_replay_charges``) have held. A tiny terminal is the integer
    arithmetic of ``_atan_unit`` with its charges replayed through the engine; any other is the original
    ``_atan_terminal_on_grid`` itself with its private ``finish`` route, which charges before each step (so an exhausted
    budget stops where the original stops) and closes the series and the doubling on the integers (the closing add
    and mul are two ``engine._charge()`` calls, exact on the grid: the stop test fixes the padding). No ``_reused`` call (and no cache store) happens around it: the gate ``_atan_uncached`` applies before the
    terminal (``_grid_multiples``: ``_function_key`` and ``_native_values``, boxes of grid multiples) is what
    ``_engine_state``, ``_native_atan_chain`` and the divisibility test of ``_near_zero_atan`` have proved."""
    if not 0 <= xl <= xh <= g:
        return None
    unit = _atan_unit(g, bits, xl, xh)
    if unit is None:
        return _TERMINAL_ON_GRID(engine, xl, xh, finish=True)
    if not _replay_charges(engine, 11):
        return None
    return Box(Fraction(unit[0], g), Fraction(unit[1], g))


def _near_zero_atan(engine, quotient, bits, g):
    """``engine.atan(quotient)`` (``quotient`` the box ``engine.div`` returned, the guards of ``_lifted_atan2`` held)."""
    parts = _NATIVE_BOX_PARTS(quotient)
    if parts is None or g % parts[1] or g % parts[3]:
        return engine.atan(quotient)
    lo, hi = parts[0] * (g // parts[1]), parts[2] * (g // parts[3])
    if lo >= 0:
        found = _terminal_atan(engine, bits, g, lo, hi)
        return engine.atan(quotient) if found is None else found
    if hi < 0:
        found = _terminal_atan(engine, bits, g, -hi, -lo)
        return engine.atan(quotient) if found is None else Box(-found.hi, -found.lo)
    if -lo > g and hi > g:
        return engine.atan(quotient)
    # The original forms both halves in this order; a half that is not run here is the original call.
    low = _terminal_atan(engine, bits, g, -lo, -lo)
    low = engine.atan(engine.box(quotient.lo)).lo if low is None else -low.hi
    high = _terminal_atan(engine, bits, g, hi, hi)
    high = engine.atan(engine.box(quotient.hi)).hi if high is None else high.hi
    return Box(low, high)


def _lifted_atan2(engine, across, along):
    """``engine.atan2(across, along)``; for a native engine and ``along`` of positive lower bound it is
    ``_near_zero_atan(engine, engine.div(across, along), ...)`` (the first branch of ``Canonical.atan2``, ``engine.div``
    called once as there). Every other input, and any guard that fails before the first charge, calls ``atan2``."""
    # The helper identities first (raw reads, nothing runs): ``_engine_state`` and ``_NATIVE_BOX_PARTS`` call
    # ``_pi_cache_key``, ``_plain_*`` and the like, which a replacement must not see probed before the original runs.
    if not _native_atan_chain() or _replay_charges is not _NATIVE_REPLAY_CHARGES:
        return engine.atan2(across, along)
    state = _engine_state(engine)
    if state is None:
        return engine.atan2(across, along)
    bits, g = state[1]
    if bits < _ATAN_MIN_BITS:
        return engine.atan2(across, along)
    parts = _NATIVE_BOX_PARTS(along)
    if parts is None or parts[0] <= 0 or _NATIVE_BOX_PARTS(across) is None:
        return engine.atan2(across, along)
    return _near_zero_atan(engine, engine.div(across, along), bits, g)


def _plain_reference(reference):
    """Whether ``reference`` is exactly a ``((Box, Box), Box)`` of native tuples and native ``Box`` whose bounds are
    exactly ``int`` or plain ``Fraction`` (immutable, native equality). Only ``type`` and the stored bounds are read."""
    if type(reference) is not tuple or len(reference) != 2:
        return False
    ray, phase = reference
    if type(ray) is not tuple or len(ray) != 2:
        return False
    for box in (*ray, phase):
        if type(box) is not Box:
            return False
        for bound in (box.lo, box.hi):
            if type(bound) is not int and not _plain_fractions(bound):
                return False
    return True


_NATIVE_PLAIN_REFERENCE = _plain_reference


# The import-time objects ``_native_chart`` compares by identity (module load; ``StoredChart`` is already imported by
# ``r4_native_partial_trim``): the class, its ``support`` slot descriptor, its ``sweep`` and ``height`` properties with
# their getter, code object and the ``exact`` the getter reads from its module, and ``Cylinder``. A chart attribute is
# read only after every one of them is shown unchanged; no ``__qualname__`` or other replaceable label is trusted.
_NATIVE_STORED_CHART = StoredChart
_NATIVE_CYLINDER = Cylinder
_NATIVE_CHART_SUPPORT = vars(StoredChart).get("support")
_NATIVE_CHART_PROPERTIES = tuple(vars(StoredChart).get(name) for name in ("sweep", "height"))
_NATIVE_CHART_PLAIN = (type(_NATIVE_CHART_SUPPORT) is MemberDescriptorType
                       and all(type(found) is property and type(found.fget) is FunctionType
                               for found in _NATIVE_CHART_PROPERTIES))
_NATIVE_CHART_GETTERS = (tuple((found.fget, found.fget.__code__, found.fget.__globals__.get("exact"))
                               for found in _NATIVE_CHART_PROPERTIES) if _NATIVE_CHART_PLAIN else ())
# A stored scalar the chart's properties read may be a class-level default or a slot, never a descriptor of a caller.
_NATIVE_SCALAR_ENTRIES = (type(None), int, float, np.float64, MemberDescriptorType)
_NATIVE_SCALAR_TYPES = (float, np.float64)


def _native_chart(chart):
    """Whether ``chart`` is exactly a native ``StoredChart`` of an exact native ``Cylinder``, whose ``support`` is its
    slot and whose ``sweep`` and ``height`` are the class's own properties (over ``exact`` of the support's stored
    angle and height): reading them runs no caller code, so a reuse that skips a read skips no effect. Class
    dictionaries, identities and ``type`` only (``_stored_rows`` is the model); a custom chart, a subclass, a class
    hook, a replaced property (its getter, code object or the ``exact`` it reads) or a stored scalar of the support
    that is not exactly ``float`` or ``np.float64`` is not native, and no property of the chart is read before this
    is known (the ``support`` slot is read first and only when the class is the original)."""
    if (not _NATIVE_CHART_PLAIN or StoredChart is not _NATIVE_STORED_CHART or Cylinder is not _NATIVE_CYLINDER
            or type(chart) is not StoredChart or type(StoredChart) is not type):
        return False
    members = vars(StoredChart)
    if ("__getattribute__" in members or "__getattr__" in members
            or members.get("support") is not _NATIVE_CHART_SUPPORT):
        return False
    found = members.get("sweep"), members.get("height")
    if not all(map(is_, found, _NATIVE_CHART_PROPERTIES)):
        return False
    for item, (getter, code, held) in zip(found, _NATIVE_CHART_GETTERS):
        if item.fget is not getter or getter.__code__ is not code or getter.__globals__.get("exact") is not held:
            return False
    shape = vars(Cylinder)
    if "__getattribute__" in shape or "__getattr__" in shape:
        return False
    if not all(type(shape.get(name)) in _NATIVE_SCALAR_ENTRIES
               for name in ("start_angle", "sweep_angle", "radius", "height")):
        return False
    try:
        support = chart.support
        if type(support) is not Cylinder:
            return False
        scalars = support.start_angle, support.sweep_angle, support.radius, support.height
    except AttributeError:
        return False
    return all(type(value) in _NATIVE_SCALAR_TYPES for value in scalars)


def _lift_chain_native():
    """Whether the helpers ``_Span._lifted`` runs for a reference span beyond the ones ``_lift_key`` calls itself (the
    near-zero arctangent and its terminal, the unit, the chain check, the charge replay and the integer box parts) are
    the import-time objects, and ``exact_predicates`` is native for the original ``atan`` chain. A kept lift (a warm
    ``_lift_pair`` hit, a station replay) skips all of them, so a replaced or refusing one must send the lift to the
    original statements, which call it: raw identities and dictionary reads, nothing of a caller runs. The current
    objects are read by name here, at every call; the import-time ones are held by ``_NATIVE_LIFT_CHAIN``."""
    return (all(map(is_, (_lifted_atan2, _near_zero_atan, _terminal_atan, _atan_unit, _native_atan_chain,
                          _replay_charges, _NATIVE_BOX_PARTS), _NATIVE_LIFT_CHAIN))
            and _native_atan_chain())


def _native_lift_route():
    """Whether ``_Span._lift_pair`` is the import-time object in the class dictionary (a raw read, no descriptor runs)
    and ``_Span`` has no attribute hook."""
    members = vars(_Span)
    return (members.get("_lift_pair") is _NATIVE_LIFT_PAIR and "__getattribute__" not in members
            and "__getattr__" not in members)


def _lift_key(span, engine, point, proven=False):
    """The inputs of u in ``_Span._lifted(engine, point)`` of a reference span: the engine's state (level, grid,
    ``pi``), the bounds of the lifted x and y and the chart's sweep as read now; ``None`` where the lift is not
    shared (anything but a native span and engine, helpers and ``Fraction`` operators, plain ``Fraction`` boxes, a
    plain reference, a native chart with a plain ``Fraction`` sweep, and the native arctangent chain of the lift: a
    kept lift is then used warm only while everything it skips is native, cold or warm). ``proven``: the span's
    reference is the one a kept entry holds, which was proved plain by the native ``_plain_reference`` (a replaced one
    is called again). The reference and the chart are held by the entry itself. Helpers are compared by identity: no
    caller ``__eq__`` runs."""
    members = vars(_Span)
    if (type(span) is not _Span or "__getattribute__" in members or "__getattr__" in members
            or members.get("_lifted") is not _NATIVE_SPAN_LIFTED
            or not all(map(is_, (interval._add, interval._sub, interval._product, interval._scale,
                                interval._ordered, interval._box_parts, interval.Box), _NATIVE_LIFT_HELPERS))
            or not _lift_chain_native()
            or type(point) is not tuple or len(point) != 3 or type(point[0]) is not Box or type(point[1]) is not Box
            or not ((proven and _plain_reference is _NATIVE_PLAIN_REFERENCE) or _plain_reference(span.reference))):
        return None
    chart = span.chart
    if not _native_chart(chart):
        return None
    state = _engine_state(engine)
    if state is None:
        return None
    x, y = point[0], point[1]
    try:
        sweep = chart.sweep
    except Exception:           # ``_lifted`` raises it again, at its own place in the charges
        return None
    if not _plain_fractions(sweep, x.lo, x.hi, y.lo, y.hi):
        return None
    return (*state, x.lo, x.hi, y.lo, y.hi, sweep)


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
    if span.source is None:
        return None
    published = _published_span.ellipse_published_range(engine, span.source, engine.box(t))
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
    # The sine and cosine of the patch angle of recent u intervals on a native cylinder (``_cylinder_patch``), at most
    # ``_TRIG_MEMO`` of them: outside ``_memo`` (the ``"patch"`` entry and its eviction are untouched), empty at
    # start (not an init field: ``replace`` gives a fresh one) and emptied with the loop's enclosures.
    _trig_memo: dict = field(default_factory=dict, init=False, compare=False, hash=False, repr=False)
    # The one engine that has read this bound loop (``_sole_reader``): at most one constant key, holding ``id(engine)``
    # and then, for good, ``None`` once a different engine has read it. Only a setup proof's reuse looks at it.
    _reader: dict = field(default_factory=dict, init=False, compare=False, hash=False, repr=False)

    def _sole_reader(self, engine):
        """Register ``engine`` as a reader of this bound loop and say whether it is still the only one. A different
        engine makes the mark ``None`` for good (never regained, nothing retained), so a walk that shares this bound
        loop with another reader neither replays nor captures a setup proof. Atomic dict operations on a native key."""
        mark, me = self._reader, id(engine)
        first = mark.setdefault("reader", me)
        if first == me:
            return True
        if first is not None:
            mark["reader"] = None
        return False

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
                try:
                    _published_span.stored_geometry(path.curve)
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
        for span in (*self.spans, *self._memo.get("seam", ()), *self._memo.get("seam exact", ()),
                     *self._memo.get("exact", ())):
            slot = getattr(span, "_lift_memo", None)
            if type(slot) is list and slot:
                slot[0] = None
        # The keys come from one ``dict.copy`` (the memo may be filled or evicted by another reader meanwhile), each is
        # removed with ``pop(..., None)`` (a racing eviction may have removed it already).
        memo = self._memo
        for key in memo.copy():
            if key != "snapshot":
                memo.pop(key, None)
        self._trig_memo.clear()
        return True

    def _expire(self, name):
        """Bounded expiry of the memo's ``(name, ...)`` entries (``"closed"`` and ``"fold continuity"``): once 64 are
        held they are all dropped. A bound loop is shared by concurrent read-only users (the stored chart reuses it),
        whose fills and evictions may run at any point of this one. The keys are read from ONE ``dict.copy`` (atomic;
        the live memo is never iterated) and each is removed with ``pop(..., None)``, which does nothing for a key a
        racing eviction removed first. An entry filled meanwhile stays or is lost: a recompute, never a wrong value."""
        memo = self._memo
        stale = [item for item in memo.copy() if type(item) is tuple and item[0] == name]
        if len(stale) >= 64:
            for item in stale:
                memo.pop(item, None)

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
        # Register this reader before anything of the loop is written or its spans are handed out: a second engine
        # on this bound loop ends any setup proof capture or replay on it (``_sole_reader``).
        self._sole_reader(engine)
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
            self._expire("fold continuity")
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
        self._expire("closed")
        self._memo[key] = True if len(passed) >= len(spans) else passed

    def _setup_fresh(self):
        """Whether this walk is the first on a freshly bound loop whose spans nothing has touched: the loop memo holds
        only the bind's snapshot, the fold continuity of this call and the proof slot, and every span (and reversed
        copy) has an empty memo and lift slot. Reads only types and sizes (of one ``dict.copy`` of the memo, which
        other readers of the shared loop may be filling)."""
        memo = self._memo
        if type(memo) is not dict or type(self._trig_memo) is not dict or self._trig_memo:
            return False
        held = memo.copy()
        if len(held) != 3:
            return False
        extras = [key for key in held if not (type(key) is str and key in ("snapshot", SETUP_PROOF_SLOT))]
        if len(extras) != 1 or "snapshot" not in held:
            return False
        fold = extras[0]
        return (type(fold) is tuple and len(fold) == 2 and type(fold[0]) is str and fold[0] == "fold continuity"
                and held[fold] is True)

    def _setup_key(self, engine, band, index):
        """The fingerprint of everything the setup of this fresh full-turn walk reads, or ``None`` (not taken): the
        engine's state (level, grid, ``pi``), the requested closure, the chart's stored rows and scalars, the loop's
        bitwise storage snapshot (signed zeros apart; no parameter sources) and every span's own data. Compared
        with ``_bits_equal``: no caller ``__eq__`` runs. Taken only for a native level-1 engine with ``pi`` made, an
        exact ``StoredChart`` of a native ``Cylinder`` of one full turn, two ``LinePath`` and two to four
        ``EllipticArc`` spans (a reversed arc with its bound copy), native helpers and no ambient context."""
        chart, spans = self.chart, self.spans
        state = _engine_state(engine)
        if (state is None or state[0] != 1 or state[2] is None or type(engine.operations) is not int
                or type(self) is not AngularLoop or type(spans) is not tuple or not 4 <= len(spans) <= 6
                or not _native_chart(chart) or not _plain_fractions(band) or not _setup_idle() or not _setup_native()):
            return None
        rows, inputs = _stored_rows(chart), _projection_inputs(chart)
        held = self._memo.get("snapshot")
        snapshot = held[1] if type(held) is tuple and len(held) == 2 else None
        if rows is None or inputs is None or type(snapshot) is not tuple or len(snapshot) != 2:
            return None
        keys = snapshot[1]
        if (type(keys) is not tuple or len(keys) < 2 or type(keys[-2]) is not tuple
                or any(source is not None for source in keys[-2])
                or not _plain_fractions(self.metric_error) or abs(chart.sweep) != exact(tau)):
            return None
        lines = arcs = 0
        found = []
        for span in spans:
            if not _fresh_span(span):
                return None
            lines += span.kind == "polynomial"
            arcs += span.kind == "ellipse"
            found.append(_span_key(span))
        if lines != 2 or not 2 <= arcs <= 4:
            return None
        return ("full-turn setup", index, band, state, rows, inputs, self.metric_error, keys, tuple(found))

    def _setup_begin(self, engine, tolerance, closure):
        """Before the setup (``_chain`` and ``_check_closure``) of a default walk: replay the proof of an earlier fresh
        walk on the same inputs (the memos it filled are rebuilt on THIS walk's spans and its operations charged) and
        return that very ``_SetupProof`` (the local object the replay installed, never read from the slot again), or
        return the capture token (a tuple) that ``_setup_end`` keeps this walk's own setup by. ``None``: nothing was
        taken (a replay that does not fit included), the original setup runs unchanged. The walk registers as a reader
        first (before the freshness test): on a loop another engine has read, nothing is taken."""
        if not self._sole_reader(engine):
            return None
        holder = self._memo.get(SETUP_PROOF_SLOT)
        if type(holder) is not tuple or len(holder) != 2:
            return None
        slot, index = holder
        if (type(slot) is not list or len(slot) != 1 or type(index) is not int or not self._setup_fresh()
                or not _plain_fractions(tolerance) or not (closure is None or _plain_fractions(closure))):
            return None
        band = tolerance if closure is None or closure == tolerance else closure
        key = self._setup_key(engine, band, index)
        if key is None:
            return None
        proof = slot[0]
        if type(proof) is _SetupProof and _bits_equal(proof.key, key):
            return proof if self._setup_replay(engine, proof) else None
        return key, engine.operations, engine._pi, slot, band, tuple(self._memo.copy())

    def _setup_replay(self, engine, proof):
        """Install ``proof`` on this walk and charge its operations; False (nothing changed) when they do not stay
        below the renewal cutoff and the operation limit: the original setup then runs and renews or refuses where
        it always did. The seam spans are this walk's own spans with the saved reference and copy; every dictionary
        is a copy, every value immutable."""
        spans, chart, memo = self.spans, self.chart, self._memo
        if (len(spans) != len(proof.seam) or engine.operations+proof.count > _RENEW_OPERATIONS):
            return False
        seam = []
        for base, (reference, copy, items, lift) in zip(spans, proof.seam, strict=True):
            span = replace(base, reference=reference, copy=copy)
            span._memo.update(items)
            if lift is not None:
                span._lift_memo[0] = (lift[0], reference, chart, lift[1], lift[2])
            seam.append(span)
        if not _replay_charges(engine, proof.count):
            return False
        for base, items, alias in zip(spans, proof.base, proof.alias, strict=True):
            base._memo.update(items)
            if alias is not None:
                base.alias_span._memo.update(alias)
        memo["seam"] = tuple(seam)
        for key, value in proof.ends:
            memo[key] = value
        memo[proof.closed] = True
        return True

    def _setup_end(self, engine, token):
        """After a successful setup: keep it as the slot's proof when it left everything it changed in the shape the
        replay rebuilds (the loop memo's seam, end and closure entries, and the spans' own memos and lift slots),
        ``pi`` unchanged and the engine never past the renewal cutoff. Anything else keeps nothing."""
        key, before, pi, slot, band, pre = token
        if (type(engine) is not Canonical or engine._pi is not pi or type(engine.operations) is not int
                or engine.operations > _RENEW_OPERATIONS or engine.operations > _predicates._MAX_OPERATIONS
                or engine.operations < before or not _bits_equal(_engine_state(engine), key[3])
                or type(slot) is not list or len(slot) != 1 or not _frozen_value(key) or not _setup_native()):
            return
        spans, chart, memo = self.spans, self.chart, self._memo
        size, held = len(spans), len(pre)
        current = list(memo.copy().items())
        if len(current) != held+size+2 or not all(map(is_, pre, (item[0] for item in current[:held]))):
            return
        (seam_key, seam), *added = current[held:]
        (closed, passed), ends = added[size], added[:size]
        if (type(seam_key) is not str or seam_key != "seam" or type(seam) is not tuple or len(seam) != size
                or passed is not True or type(closed) is not tuple or len(closed) != 3 or type(closed[0]) is not str
                or closed[0] != "closed" or closed[2] is not False or not _bits_equal(closed[1], band)):
            return
        for position, (name, value) in enumerate(ends):
            if (type(name) is not tuple or len(name) != 3 or type(name[0]) is not str or name[0] != "ends"
                    or type(name[1]) is not int or name[1] != position or name[2] is not False
                    or not _frozen_value(value)):
                return
        fields = ("chart", "coefficients", "kind", "fold_side", "source", "scale", "widths", "split", "reverse",
                  "alias", "alias_span")
        mirrored, base_items, alias_items, copies = [], [], [], set()
        for base, span in zip(spans, seam, strict=True):
            if (type(span) is not _Span or span is base or type(span.copy) is not int
                    or not all(getattr(span, name) is getattr(base, name) for name in fields)
                    or span.reference is None or not _frozen_value(span.reference)
                    or type(span._memo) is not dict or type(base._memo) is not dict):
                return
            items, kept = tuple(span._memo.copy().items()), span._lift_memo
            if (not _frozen_value(items) or type(kept) is not list or len(kept) != 1
                    or type(base._lift_memo) is not list or len(base._lift_memo) != 1
                    or base._lift_memo[0] is not None):
                return
            lift = kept[0]
            if lift is not None:
                if (type(lift) is not tuple or len(lift) != 5 or lift[1] is not span.reference or lift[2] is not chart
                        or type(lift[3]) is not int or not _frozen_value((lift[0], lift[4]))):
                    return
                lift = lift[0], lift[3], lift[4]
            mirrored.append((span.reference, span.copy, items, lift))
            base_items.append(tuple(base._memo.copy().items()))
            reversed_copy = base.alias_span
            if reversed_copy is None:
                alias_items.append(None)
                continue
            if (id(reversed_copy) in copies or type(reversed_copy._memo) is not dict
                    or type(reversed_copy._lift_memo) is not list or len(reversed_copy._lift_memo) != 1
                    or reversed_copy._lift_memo[0] is not None):
                return
            copies.add(id(reversed_copy))
            alias_items.append(tuple(reversed_copy._memo.copy().items()))
        if not _frozen_value((tuple(base_items), tuple(alias_items))) or self._reader.get("reader") is None:
            return
        # Final snapshot taken: the token's walk registered first, so the mark is its own engine's id until another
        # reader of this bound loop has made it ``None``; then what was copied may hold that reader's fills.
        slot[0] = _SetupProof(key, engine.operations-before, tuple(mirrored), tuple(base_items), tuple(alias_items),
                              tuple(ends), closed)

    def _setup_ledger(self, setup):
        """The ``_StationLedger`` of this default walk, or None (every other walk calls ``uv_rho`` as before).

        ``setup`` is what ``_setup_begin`` returned. A capture token (a tuple): this walk ran the setup cold and is the
        first of its proof, so it GATHERS the completed line stations of its walk (``_setup_keep`` freezes them). The
        ``_SetupProof`` that walk replayed (that very local object, not read from the slot): its stations, when it
        has any, are indexed in a map of THIS walk. ``None``: no ledger. The helpers and class members of the setup
        are shown native once, here."""
        gather = type(setup) is tuple
        if not gather and (type(setup) is not _SetupProof or not setup.stations):
            return None
        if type(self) is not AngularLoop or not _setup_native() or not _native_chart(self.chart):
            return None
        return _StationLedger(None, []) if gather else _StationLedger(dict(setup.stations), None)

    def _arc_ledger(self, setup):
        """The ``_ArcLedger`` of this default walk, or None: as ``_setup_ledger`` for the elliptic stations. A capture
        token (a tuple) GATHERS the walk's completed elliptic stations (``_setup_keep`` freezes them); the
        ``_SetupProof`` the walk replayed, when it has any, indexes them in a map of THIS walk."""
        gather = type(setup) is tuple
        if not gather and (type(setup) is not _SetupProof or type(setup.arcs) is not tuple or not setup.arcs):
            return None
        if type(self) is not AngularLoop or not _setup_native() or not _native_chart(self.chart):
            return None
        return _ArcLedger(None, [], {}) if gather else _ArcLedger(dict(setup.arcs), None, None)

    def _setup_keep(self, token, ledger, arcs=None):
        """After a successful gathering walk: freeze its station records (at most ``_STATION_RECORDS`` immutable
        pairs, and the elliptic ones of ``arcs``, at most ``_ARC_RECORDS``) into the proof its own setup kept, ONCE,
        and only while the slot still holds that very setup (its key object) with no stations and no elliptic
        records. Nothing is kept for a refusal (this is not reached) or another proof. ``token`` is a capture token
        of ``_setup_begin`` or None."""
        lines = ledger.taken if ledger is not None and ledger.taken else None
        arcs = arcs.taken if arcs is not None and arcs.taken else None
        if token is None or (lines is None and arcs is None):
            return
        slot = token[3]
        held = slot[0] if type(slot) is list and len(slot) == 1 else None
        stations, curves = tuple(lines or ()), tuple(arcs or ())
        # The walk registered first (its token); a mark made ``None`` since means another reader of this bound loop.
        # The mark is tested LAST, after the validation (``_frozen_value`` runs code a second reader can enter) and
        # right before the publication. Both snapshots are validated by ONE ``_frozen_value`` call.
        if (type(held) is _SetupProof and held.key is token[0] and not held.stations and not held.arcs
                and _frozen_value((stations, curves)) and self._reader.get("reader") is not None):
            slot[0] = _SetupProof(held.key, held.count, held.seam, held.base, held.alias, held.ends, held.closed,
                                  stations, curves)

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
        # The setup below (chain, ends, closure) depends on the loop's inputs, not on the query: a default walk
        # (no ``check``, not projected) on a fresh loop replays an earlier fresh walk's completed setup, or keeps
        # its own (``_setup_begin``, ``_setup_end``); every other walk runs it as it always did.
        begin = full_turn and check is None and not projected
        # None (not taken), a capture token (a tuple: this walk keeps its own setup) or the very ``_SetupProof`` the
        # walk replayed; only a token goes to ``_setup_end`` and ``_setup_keep``.
        setup = self._setup_begin(engine, tolerance, closure) if begin else None
        proof = setup if type(setup) is tuple else None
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
        if proof is not None:
            self._setup_end(engine, proof)
        # The line stations of this first default walk are kept in its proof, or replayed from an earlier proof's
        # (``_StationLedger``); every other walk has no ledger and calls ``uv_rho`` as it always did.
        ledger = self._setup_ledger(setup) if setup is not None else None
        # The elliptic stations are kept apart from the line stations (``_ArcLedger``): same walk, own records.
        arcs = self._arc_ledger(setup) if setup is not None else None
        # The projected measure (``classify``) drops every radial error, ray extra and off-support radius.
        keep = (lambda value: 0) if projected else (lambda value: value)
        far = [False]*len(spans)
        # ``guard``: the height decision of a default native full-turn walk (no poll, not projected; ``_height_plan``).
        # ``[False, None]``: its plan is formed once, at the first witnessed station (a short walk never pays for it);
        # ``[None, None]``: not taken. The second slot is ``(engine, size of its instance dictionary, its pi)`` of the
        # engine last shown native (``_StationHeight.far``, which also compares ``_height_watch`` at every decision).
        guard = [False if full_turn and check is None and not projected else None, None]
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
            # An elliptic span replays its own records (``_arc_uv_rho``), every other span the line stations.
            walker, owner = ((_arc_uv_rho, arcs) if arcs is not None and span.kind == "ellipse"
                             else (_station_uv_rho, ledger))
            ((first, first_error), _), _ = self._span_ends(engine, spans, group[0], check, projected)
            _, ((last, last_error), _) = self._span_ends(engine, spans, group[-1], check, projected)
            connector, _, following, _, following_error = self._connector(engine, spans, group[-1], check, projected)
            # A default native line walk (no poll, not projected, no ledger, one straight span) carries its line
            # evaluator on THIS stack: after the first visit that does not clear (a short walk never pays for it),
            # ``line`` is the group's immutable ``_LineStation`` (``_line_owner``; None: not served) and ``owner`` of
            # ``_line_uv_rho``, which hands it to ``span.uv_rho`` as the private ``_line`` argument. Nothing is read
            # from the context or kept anywhere else, so a nested walk (own call, own stack) never sees this one's.
            # ``shown`` is the engine last shown native (``_line_pick``), checked again only when the walk's engine
            # is another object (a renewal).
            pending = (ledger is None and check is None and not projected and len(group) == 1
                       and walker is _station_uv_rho and span.kind == "polynomial")
            line = shown = None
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
                if line is not None:
                    walker, owner, shown = _line_pick(line, engine, shown, ledger)
                try:
                    box, _error, rho, extra = walker(owner, span, group[0], engine, engine.box(lower, upper), False)
                    box = _hull(box, left, right)
                    # The span box's own radii cover every point it stands for (the stations
                    # at its ends included), so clearance is measured off the support exactly.
                    if self._clear(engine, uv, box, outer, keep(extra), radii=None if projected else rho):
                        polygon.append(tuple(_midpoint(b) for b in right))
                        hull.append(box[0])
                        continue
                except _BudgetExhausted:
                    pass
                if pending:
                    # The first visit did not clear: a walk of many visits follows. The owner is formed once here.
                    pending, line = False, _line_owner(self, engine, span)
                    if line is not None:
                        walker, owner, shown = _line_pick(line, engine, shown, ledger)
                middle = (lower+upper)/2
                station, station_error, station_rho, station_extra = walker(
                    owner, span, group[0], engine, engine.box(middle), not projected)
                # A station off the binary64 grid encloses the exact curve only: no published
                # point witnesses it, so it may split the span but not certify a boundary
                # (owner decisions 13 and 26; Codex rounds 7 and 8).
                # Supported-range limit (owner decision 66): so Boundary is not certified at a station
                # that only the exact curve reaches.
                witnessed = span.witnessed(middle)
                if witnessed and guard[0] is False:
                    guard[0] = _height_plan(self, engine, uv, tolerance, outer)
                # A station whose height alone puts it beyond both bands: ``_on_boundary`` is False and ``_clear`` True
                # (``_StationHeight``), whose charges are replayed; every other station runs the two statements below.
                near = not (witnessed and guard[0] is not None
                            and guard[0].far(guard, engine, station, station_error, station_rho, station_extra))
                if witnessed and near and self._on_boundary(engine, uv, target, station, tolerance, keep(station_error)):
                    self._setup_keep(proof, ledger, arcs)
                    return "Boundary"
                if witnessed and near and not self._clear(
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
                    self._setup_keep(proof, ledger, arcs)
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
        self._setup_keep(proof, ledger, arcs)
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
        patch = self._cylinder_patch(engine, uv, inputs)
        if patch is None:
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

    def _cylinder_patch(self, engine, uv, inputs):
        """``_local_patch(engine, chart, uv)`` of an exact native ``Cylinder`` with the sine and cosine of the patch
        angle reused from the last projections of the same u interval (``None``: not taken, nothing was formed).

        The cylinder's radius is the same at every v, so the only engine work of a projection is ``_trig`` of the
        angle of u; it depends on u, the start angle, the sweep, the engine's level and its ``pi`` alone. A call that
        completed (``pi`` neither made nor changed, within the operation limit) keeps its sine, cosine and the
        operations it charged; a repeat of u, at any v, charges exactly those through the engine
        (``_replay_charges``) when they fit the budget, else forms ``_trig`` again, so a budget refusal falls at the
        same operation. The statements before and after ``_trig`` are those of ``_local_patch``, in its order.
        ``inputs`` are the ``_projection_inputs`` just read (a cylinder's has two stored scalars); only a native
        ``StoredChart`` of a native ``Cylinder`` is taken (``_native_chart``), and no attribute of the chart is read
        again: the scalars are those ``inputs`` holds (nothing runs between their read and this call)."""
        if (type(self) is not AngularLoop or len(inputs[0]) != 2
                or _replay_charges is not _NATIVE_REPLAY_CHARGES
                or not all(map(is_, _patch_helpers(), _NATIVE_PATCH_HELPERS))
                or not _native_atan_chain()     # shared grid, rounding, cache and engine helpers of both series
                or not _native_chart(self.chart)):
            return None
        state = _engine_state(engine)
        u, v = uv
        sweep, height = inputs[2], inputs[4]
        if state is None or not _plain_fractions(u.lo, u.hi, sweep):
            return None
        start = exact(inputs[0][0])
        r0 = r1 = exact(inputs[0][1])
        key = (*state, u.lo, u.hi, inputs[0][0], inputs[1], sweep)
        memo = self._trig_memo
        found = memo.get(key)
        if found is not None and _replay_charges(engine, found[2]):
            sine, cosine = found[0], found[1]
        else:
            before, pi = engine.operations, engine._pi
            sine, cosine = _trig(engine, interval._add(engine.box(start), interval._scale(u, sweep)))
            if engine._pi is pi and engine.operations <= _predicates._MAX_OPERATIONS:
                if len(memo) >= _TRIG_MEMO:
                    memo.clear()
                memo[key] = sine, cosine, engine.operations-before
        radius = interval._add(engine.box(r0), interval._scale(v, r1-r0))
        return interval._product(radius, cosine), interval._product(radius, sine), interval._scale(v, height)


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


def station_uv(chart, curve, parameter, *, _kept=None):
    """The chart box of the exact station. ``_kept``: a list that gets the span it is formed on (``_station_point``)."""
    engine = Canonical(1)
    parameter = exact(parameter)
    if not 0 <= parameter <= 1:
        chart.refuse("angular_loop_station", "station lies outside the finite curve")
    try:
        if type(curve) in (LinePath, LineRange, BezierPath, EllipticArc, CylinderIntersectionCurve, BezierQuadricCurve):
            # The exact station; its published point enters as an error (``contains_station``).
            span = replace(_Span.bind(chart, curve), source=None)
            if _kept is not None:
                _kept.append(span)
            uv = span.uv(engine, engine.box(parameter))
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


def _station_point(engine, chart, curve, parameter, span=None):
    """Chart-local box of the exact station of ``curve`` at ``parameter``. ``span``: the one ``station_uv`` bound for this very
    question; it still holds the enclosure of the station, which is not formed again."""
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
        return (replace(_Span.bind(chart, curve), source=None) if span is None else span)._points(engine, t)[1]
    point, _ = _curve_station(engine, chart, curve, parameter)
    return _local_point(chart, point)


def _publication_error(engine, chart, curve, parameter, span=None):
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
    distance = _squared(engine, local, _station_point(engine, chart, curve, parameter, span)).hi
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
    kept = []
    uv = station_uv(chart, curve, parameter, _kept=kept)
    try:
        error, published = _publication_error(engine, chart, curve, parameter, *kept)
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
    cover = None
    if _angular_only(domain):
        # A station that the kept boxes of a full-turn cylinder face decide is not walked (``StationCover``).
        from .r4_loop_cover import StationCover
        cover = StationCover.of(domain, tolerance)
        answer = None if cover is None else cover.answer(uv, published, error, boundary)
        if answer is not None:
            return answer
    inner = _walk_within_error(domain, chart, uv, error, tolerance, boundary, what, banded, published)
    if cover is not None:
        cover.walked(uv, published, error, boundary, inner)
    return inner


def _walk_within_error(domain, chart, uv, error, tolerance, boundary, what, banded, published):
    """``_within_error`` by walks of the trim."""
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


def _left_probe_segment(chart, curve, tolerance, steps=32, *, short_turn=False):
    """``(station, probe)``: the chart boxes of the curve's station at 1/2 and of the point
    ``steps`` tolerances along the left chart normal. A registered reversed copy is probed on its authored curve
    (design C4: the station at 1/2 is the same parameter, the left side is reversed). ``short_turn``: refused unless
    the step certainly turns by less than a quarter turn and stays on the regular nappe."""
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
        return uv, _probe_step(engine, chart, curve, tolerance, uv, short_turn, steps, reverse)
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
#: The long step tried before them (``_long_probe``): this part of the edge's length and of the distance to the
#: nearest other edge, when that is at least ``_LONG_STEP_LEAST`` tolerances; at most ``_LONG_STEP_PIECES`` pieces in
#: its axial range are walked, each within ``_LONG_STEP_VISITS`` visits. Choices of cost only: a long step that does
#: not decide changes nothing.
_LONG_STEP_LENGTH = 8
_LONG_STEP_ROOM = 4
_LONG_STEP_LEAST = 1 << 10
_LONG_STEP_PIECES = 64
_LONG_STEP_VISITS = 256
_CHORDS = tuple(k/8 for k in range(9))


def _chords(curve):
    """Rounded points of ``curve`` at the ends of eight chords."""
    points = np.asarray(curve.evaluate(np.array(_CHORDS)), dtype=float)
    if points.shape != (len(_CHORDS), 3):
        raise ValueError("no chords")
    return points


def _line_box(span):
    """A chart box of every point of a two-point line span, published points included, or None.

    Both ends, widened by the bound of the published deviation (which holds at every parameter), lie in the box. A
    sector of less than half a turn about the axis is convex, and so is a height range: they hold the points
    between too. A split walk over such a line needs hundreds of boxes, as its coordinates vary together."""
    if (type(span) is not _Span or span.kind != "polynomial" or len(span.coefficients) != 2
            or span.alias_span is not None or span.fold_side is not None or type(span.source) is not LinePath):
        return None
    engine = Canonical(1)
    try:
        widths = span.published_widths(engine)
        first, last = (span._lifted(engine, tuple(Box(exact(value)-width, exact(value)+width)
                                                  for value, width in zip(control, widths, strict=True)))
                       for control in span.coefficients)
        u, v = _hull(first, last)
        if not (u.hi-u.lo)*abs(span.chart.sweep) < 3:
            return None
        if span.copy:
            u = interval._add(u, interval._scale(_period(engine, span.chart), span.copy))
        return u, v
    except _BudgetExhausted:
        return None


def _long_step_clear(clearance, station, probe, steps, pieces, source, check):
    """Whether the long step is proved to cross no edge: no piece of another edge anywhere, and none of the probed
    edge beyond ``_PROBE_STEPS[-1]`` tolerances from the station. The probe then lies in the region that every
    shorter step beyond that lies in: crossing its own edge (a deep notch) would lead into another one. An error of
    this extra walk is only a step that is not cleared; one raised by ``check`` comes through."""
    raised = []

    def poll():
        try:
            check()
        except BaseException as error:
            raised.append(error)
            raise
    try:
        for edge, piece in pieces:
            first = Fraction(_PROBE_STEPS[-1], steps) if edge is not None and edge == source else Fraction(0)
            if not _piece_clear(clearance, station, probe, _line_box(piece) or piece, None if check is None else poll,
                                _LONG_STEP_VISITS, first):
                return False
        return True
    except GeometryError as error:
        if any(error is other for other in raised):
            raise
        return False


def _chord_distance(points, station):
    """The rounded distance from ``station`` to the nearest chord of ``points`` (curves x points x 3)."""
    starts, chords = points[:, :-1].reshape(-1, 3), np.diff(points, axis=1).reshape(-1, 3)
    offsets, squares = station-starts, np.einsum("ij,ij->i", chords, chords)
    along = np.clip(np.einsum("ij,ij->i", offsets, chords)/np.where(squares > 0, squares, 1.), 0., 1.)
    return np.linalg.norm(offsets-along[:, None]*chords, axis=1).min(initial=math.inf)


def _long_probe(chart, boundaries, cycle, tolerance):
    """``(edge id, curve, steps)`` of the long first step of ``certified_left_probe`` (``steps`` tolerances, a power of
    two), or None. It starts at the longest edge of ``cycle`` that is a ruling or lies at one height: such an edge is
    cleared at its first box, a slanted one only after hundreds. A rounded estimate: it chooses which step is
    tried, never what is decided."""
    try:
        rows, points = boundaries._chord_table
        mine = points[[rows[edge] for edge, _ in cycle]]
        lengths = np.linalg.norm(np.diff(mine, axis=1), axis=2).sum(axis=1)
        straight = [type(curve) is LinePath for _, curve in cycle]
        lengths[~(np.ptp(mine @ np.asarray(chart.support.axis, dtype=float), axis=1) <= tolerance) & ~np.array(straight)] = 0.
        longest = int(np.argmax(lengths))
        source, curve = cycle[longest]
        step = float(lengths[longest])/_LONG_STEP_LENGTH
        if not step >= _LONG_STEP_LEAST*tolerance:
            return None
        # The room at the station, and at the station of the usual steps: beside another edge there they refuse,
        # and a long step from elsewhere is mostly not to answer instead (measured to chords, so beside a long
        # curved edge it may: a proven answer all the same).
        room = min(_chord_distance(np.delete(points, rows[cycle[row][0]], axis=0), mine[row, len(_CHORDS)//2])
                   for row in {0, longest})
        steps = float(min(step, room/_LONG_STEP_ROOM))/float(tolerance)
        return (source, curve, 1 << math.frexp(steps)[1]-1) if _LONG_STEP_LEAST <= steps < math.inf else None
    except Exception:            # an estimate only: no long step
        return None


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
    cycles = tuple(cycles)
    pieces = ProbePieces(piece for edge_ids, loop in cycles for piece in _loop_pieces(chart, edge_ids, loop, check))
    pieces.__dict__["_check"] = check
    pieces.__dict__["_curves"] = tuple((edge, path.curve) for edge_ids, loop in cycles
                                       for edge, path in zip(edge_ids, loop))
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
    def _chord_table(self):
        """``({edge id: row}, points)``: rounded points of the curves ``(edge id, curve)`` that the builder of the
        pieces named in ``_curves``, formed once, for the choice of the long step only (``_long_probe``)."""
        table = self.__dict__.get("_chords")
        if table is None:
            curves = dict(self.__dict__["_curves"])
            table = self.__dict__["_chords"] = ({edge: row for row, edge in enumerate(curves)},
                                                np.array([_chords(curve) for curve in curves.values()]))
        return table

    @property
    def _far_boxes(self):
        """The rounded chart boxes of the pieces that every probe on them compares (``_FarPieces``)."""
        return self.__dict__.setdefault("_far", {})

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


#: Key of ``AngularLoop._memo`` under which the default membership caller hands a freshly bound loop the model's
#: proof slot, ``(slot, index of the loop among its face's boundaries)`` (``attach_setup_slot``).
SETUP_PROOF_SLOT = "setup proof slot"


@dataclass(frozen=True, slots=True, eq=False)
class _SetupProof:
    """The completed setup of one fresh full-turn walk, immutable (nothing of the walk's live state): ``key`` the
    fingerprint of its inputs (``AngularLoop._setup_key``), ``count`` the operations it charged, ``seam`` per span
    ``(reference, copy, memo items, kept lift or None)`` of its seam span, ``base`` and ``alias`` the memo items of
    the bound spans and of their reversed copies, ``ends`` the loop memo's ``(key, value)`` end entries in their
    order and ``closed`` the key of its closure entry."""
    key: tuple
    count: int
    seam: tuple
    base: tuple
    alias: tuple
    ends: tuple
    closed: tuple
    # ``((position, lo, hi, radial), record)`` pairs, at most ``_STATION_RECORDS``, of the line stations the proof's
    # first walk completed (``_station_uv_rho``): frozen once by ``AngularLoop._setup_keep``, else empty.
    stations: tuple = ()
    # ``((position, lo, hi, radial), record)`` pairs, at most ``_ARC_RECORDS``, of the elliptic stations the proof's first
    # walk completed (``_arc_uv_rho``): its own field, independent of ``stations``; frozen once with them, else empty.
    arcs: tuple = ()


#: Most station records one proof keeps.
_STATION_RECORDS = 64
#: Most elliptic records one proof keeps, and most of them for one span position (so the first spans visited do not
#: use the room of the others).
_ARC_RECORDS = 256
_ARC_PER_SPAN = 64


class _ArcLedger:
    """The elliptic stations of ONE default walk, local to it (never stored): ``taken`` the list (and ``counts`` the
    per-position count) a gathering walk appends to (``replay`` None), or None for a walk that replays ``replay``, a
    dict of the proof's records."""

    __slots__ = ("replay", "taken", "counts")

    def __init__(self, replay, taken, counts):
        self.replay, self.taken, self.counts = replay, taken, counts


class _StationLedger:
    """The line stations of ONE default walk, local to it (never stored): ``taken`` is the list a gathering walk
    appends to (``replay`` None), or None for a walk that replays ``replay``, a dict of the proof's records."""

    __slots__ = ("replay", "taken")

    def __init__(self, replay, taken):
        self.replay, self.taken = replay, taken


def _station_uv_rho(ledger, span, position, engine, t, radial):
    """``span.uv_rho(engine, t, radial=radial)`` for the clearance walk of a default full-turn walk.

    Without a ledger, for any span but a seam ``LinePath`` span of two controls (no reversal, alias or fold side), for
    a ``t`` that is not a box of plain ``Fraction``, a non-native engine or ``pi`` unmade, or a ``t`` whose
    ``"points"`` or ``"uv_rho"`` entry is already in the span's memo (or whose memo has no room for both), it is
    exactly that call. A GATHERING walk calls it and, only when the call formed both entries afresh and left ``pi``
    and the limit alone, keeps ``(engine state, operations charged, points, result, lift key, lift charges, u)``:
    either with the lift the call left in ``_lift_pair``'s one slot (a new one, or the held one when its full key is
    the one this call's lift uses: ``_held_lift``), or, for a call that lifted the span's own point (``points[0] is
    points[1]``: ``_uv_rho`` does not ask ``_lift_pair``) with the slot exactly as it was, with the last three fields
    ``None``. A REPLAYING walk, on a record of the same span position, ``t``, ``radial`` and engine state, charges its
    operations through ``_replay_charges`` (only if they fit), enters the two memo entries in the order the call does,
    rebinds the lift slot to this walk's reference and chart (a record without a lift leaves it alone) and returns
    the result; a record that does not fit or match runs the call itself, so it falls at its own operation."""
    if (ledger is None or type(span) is not _Span or span.kind != "polynomial" or len(span.coefficients) != 2
            or type(span.source) is not LinePath or span.reference is None or span.reverse
            or span.alias is not None or span.alias_span is not None or span.fold_side is not None
            or type(t) is not Box or not _plain_fractions(t.lo, t.hi) or type(radial) is not bool):
        return span.uv_rho(engine, t, radial=radial)
    memo, slot, taken = span._memo, span._lift_memo, ledger.taken
    if (type(memo) is not dict or type(slot) is not list or len(slot) != 1 or len(memo) + 2 > _SPAN_MEMO
            or (taken is not None and len(taken) >= _STATION_RECORDS) or type(engine.operations) is not int):
        return span.uv_rho(engine, t, radial=radial)
    lo, hi, level = t.lo, t.hi, engine.level
    points_key = ("points", level, Fraction, lo, Fraction, hi)
    found_key = ("uv_rho", level, Fraction, lo, Fraction, hi, radial)
    if points_key in memo or found_key in memo:             # a memo hit: the call itself, nothing else is read
        return span.uv_rho(engine, t, radial=radial)
    key, record = (position, lo, hi, radial), None
    if (taken is None and type(ledger) is _StationLedger and type(position) is int and type(ledger.replay) is dict
            and _native_key_hashing()):
        # About half the replays find no record: that is the call itself, before the engine state is read (which has no
        # effect). The lookup runs only where the key's own ``Fraction`` hash and equality are native, so no caller code
        # runs here that the original did not reach.
        record = ledger.replay.get(key)
        if record is None:
            return span.uv_rho(engine, t, radial=radial)
    state = _engine_state(engine)
    if state is None or state[2] is None:
        return span.uv_rho(engine, t, radial=radial)
    if taken is None:
        if record is None:
            record = ledger.replay.get(key)
        if (record is not None and _bits_equal(record[0], state) and _plain_reference(span.reference)
                and _replay_charges(engine, record[1])):
            memo[points_key], memo[found_key] = record[2], record[3]
            if record[4] is not None:           # no lift in the record of a span's own point: the slot stays as it is
                slot[0] = record[4], span.reference, span.chart, record[5], record[6]
            return record[3]
        return span.uv_rho(engine, t, radial=radial)
    before, pi, size, held = engine.operations, engine._pi, len(memo), slot[0]
    found = span.uv_rho(engine, t, radial=radial)
    after = slot[0]
    if (engine._pi is pi and engine.operations <= _predicates._MAX_OPERATIONS and len(memo) == size+2
            and memo.get(found_key) is found):
        points, lift = memo.get(points_key), None
        if type(points) is tuple and len(points) == 4 and points[0] is points[1]:
            # The span's own point was lifted (``_uv_rho`` does not ask ``_lift_pair``): no axial lift to keep, and the
            # slot must be as it was.
            lift = (None, None, None) if after is held else None
        elif (points is not None and type(after) is tuple and len(after) == 5 and after[1] is span.reference
              and after[2] is span.chart and type(after[3]) is int and type(after[0]) is tuple
              and _bits_equal(after[0][:3], state)
              and (after is not held or _held_lift(span, engine, points, found, after))):
            lift = after[0], after[3], after[4]
        if lift is not None and _frozen_value(record := (state, engine.operations-before, points, found, *lift)):
            taken.append((key, record))
    return found


def _arc_uv_rho(ledger, span, position, engine, t, radial):
    """``span.uv_rho(engine, t, radial=radial)`` for an elliptic seam span of the clearance walk of a default full-turn
    walk.

    Without an ``_ArcLedger``, for any span but an exact ``_Span`` of an ``EllipticArc`` with a seam reference (no
    fold side, no ``alias``; a reversed arc's bound copy is an exact ``_Span`` of an ``EllipticArc`` with no copy of its
    own), for a ``t`` that is not a box of plain ``Fraction``, a ``radial`` that is not a ``bool``, a memo without room
    for the entries (``_SPAN_MEMO``: no clearing can happen inside the call), or a ``t`` whose ``"points"`` or
    ``"uv_rho"`` entry is already in a memo, it is exactly that call. A GATHERING walk calls it and, only when the call
    formed its memo entries afresh (``"points"`` and ``"uv_rho"`` of the span, ``"points"`` of its reversed copy, each
    with the ``"rho terms"`` that was absent) and left ``pi`` and the limit alone, keeps ``(engine state, operations
    charged, copy, reference, entries of the span, entries of its copy, whether each held ``"rho terms"`` before,
    result, lift)``, the lift being the one the call left in ``_lift_pair``'s slot (a new tuple, not a hit), or None for
    a call that lifted the span's own point (``points[0] is points[1]``: the slot untouched). A REPLAYING walk, on a
    record of the same span position, ``t``, ``radial``, engine state, copy and reference, and the same ``"rho terms"``
    pre-state, charges the operations through ``_replay_charges`` (only if they fit), enters the entries in the order
    the call does, rebinds the lift slot to this walk's reference and chart and returns the result; any other record
    runs the call itself, so it falls at its own operation."""
    if (type(ledger) is not _ArcLedger or type(span) is not _Span or span.kind != "ellipse"
            or type(span.source) is not EllipticArc or span.reference is None or span.fold_side is not None
            or span.alias is not None or type(span.copy) is not int or type(position) is not int
            or type(t) is not Box or not _plain_fractions(t.lo, t.hi) or type(radial) is not bool):
        return span.uv_rho(engine, t, radial=radial)
    memo, slot, other, taken = span._memo, span._lift_memo, span.alias_span, ledger.taken
    held_memo = None if other is None else other._memo
    if (type(memo) is not dict or type(slot) is not list or len(slot) != 1 or len(memo)+3 > _SPAN_MEMO
            or type(engine.operations) is not int
            or (other is not None and (type(other) is not _Span or other.kind != "ellipse"
                                       or type(other.source) is not EllipticArc or other.alias_span is not None
                                       or other.fold_side is not None or type(held_memo) is not dict
                                       or len(held_memo)+3 > _SPAN_MEMO))
            or (taken is not None and (len(taken) >= _ARC_RECORDS or type(ledger.counts) is not dict
                                       or ledger.counts.get(position, 0) >= _ARC_PER_SPAN))):
        return span.uv_rho(engine, t, radial=radial)
    lo, hi, level = t.lo, t.hi, engine.level
    points_key = ("points", level, Fraction, lo, Fraction, hi)
    found_key = ("uv_rho", level, Fraction, lo, Fraction, hi, radial)
    if points_key in memo or found_key in memo or (other is not None and points_key in held_memo):
        return span.uv_rho(engine, t, radial=radial)             # a memo hit: the call itself, nothing else is read
    key, record = (position, lo, hi, radial), None
    if taken is None:
        # A walk with no record at a key runs the call before the engine state is read; the lookup runs only where the
        # key's own ``Fraction`` hash and equality are native (as ``_station_uv_rho``).
        if type(ledger.replay) is not dict or not _native_key_hashing():
            return span.uv_rho(engine, t, radial=radial)
        record = ledger.replay.get(key)
        if record is None:
            return span.uv_rho(engine, t, radial=radial)
    state = _engine_state(engine)
    if state is None or state[2] is None:
        return span.uv_rho(engine, t, radial=radial)
    terms = "rho terms" in memo, other is not None and "rho terms" in held_memo
    if taken is None:
        if type(record) is tuple and len(record) == 9:
            held, charges, copy, reference, items, copies, before, found, lift = record
            if (type(charges) is int and type(copy) is int and span.copy == copy and before == terms
                    and type(items) is tuple and type(copies) is tuple and bool(copies) == (other is not None)
                    and _bits_equal(held, state) and _bits_equal(reference, span.reference)
                    and _plain_reference(span.reference) and _replay_charges(engine, charges)):
                for name, value in items:
                    memo[name] = value
                for name, value in copies:
                    held_memo[name] = value
                if lift is not None:
                    slot[0] = lift[0], span.reference, span.chart, lift[1], lift[2]
                return found
        return span.uv_rho(engine, t, radial=radial)
    before, pi, size, copied, kept = engine.operations, engine._pi, len(memo), 0, slot[0]
    if other is not None:
        copied = len(held_memo)
    found = span.uv_rho(engine, t, radial=radial)
    after = slot[0]
    if (engine._pi is pi and before <= engine.operations <= _predicates._MAX_OPERATIONS
            and memo.get(found_key) is found and len(memo) > size and type(found) is tuple):
        # One ``dict.copy`` each (atomic): another reader of a shared loop may fill the live memos meanwhile, and a
        # record made of what it added is no call's own (``_arc_entries``), and the reader mark forbids its keeping.
        items = tuple(memo.copy().items())[size:]
        copies = () if other is None else tuple(held_memo.copy().items())[copied:]
        # Exactly the entries the call makes: ``points`` and ``uv_rho`` of the span and, for a reversed arc, ``points``
        # of its copy, each after the ``rho terms`` that was absent (a reversed arc's own are formed on a throwaway).
        points = items[-2][1] if len(items) >= 2 else None
        shape = (_arc_entries(items, (points_key, found_key), terms[0]) and items[-1][1] is found
                 and len(found) == 4 and type(points) is tuple and len(points) == 4
                 and (_arc_entries(copies, (points_key,), terms[1]) if other is not None else not copies))
        lift = False                                        # no record: the slot is not the call's own
        if shape and points[0] is points[1]:
            lift = None if after is kept else False         # the span's own point: the slot stays as it was
        elif (shape and after is not kept and type(after) is tuple and len(after) == 5
              and after[1] is span.reference and after[2] is span.chart and type(after[3]) is int
              and type(after[0]) is tuple and _bits_equal(after[0][:3], state)):
            lift = after[0], after[3], after[4]
        if (lift is not False and _frozen_value(
                record := (state, engine.operations-before, span.copy, span.reference, items, copies, terms, found,
                           lift))):
            taken.append((key, record))
            ledger.counts[position] = ledger.counts.get(position, 0)+1
    return found


def _arc_entries(items, tail, held):
    """Whether the memo entries ``items`` a call added are ``tail`` (keys, in order, compared with ``_bits_equal``),
    after at most the ``"rho terms"`` entry (only when the memo did not hold it before: ``held``)."""
    head = len(items)-len(tail)
    if head < 0 or head > 1 or not all(map(_bits_equal, (name for name, _ in items[head:]), tail)):
        return False
    return not head or (not held and type(items[0][0]) is str and items[0][0] == "rho terms")


def _held_lift(span, engine, points, found, lift):
    """Whether ``lift``, the slot entry that ``_Span._lift_pair`` left as it was, is the lift of the call just made.

    A span whose transverse ``(x, y)`` repeats (a vertical line) hits the previous lift, which the setup or an earlier
    station installed, and keeps the slot object: the entry is still the lift of this call when the full key
    ``_lift_pair`` forms for this ``points[0]`` now (engine state with ``pi``, exact bounds of x and y, the chart's
    sweep: ``_lift_key``, the reference plain as checked there) equals the entry's, and the u the call returned is the
    entry's own (a hit returns it; a lift formed again would be another object). The caller has shown that the entry
    holds this span's reference and chart, that ``pi`` and the limit were left alone and that the call formed both memo
    entries. An entry of another key, an unshared lift (no key) or a lift formed anew without being kept is no match."""
    if type(points) is not tuple or len(points) != 4 or type(found) is not tuple or type(found[0]) is not tuple:
        return False
    key = _lift_key(span, engine, points[0])
    return key is not None and _bits_equal(key, lift[0]) and (bool(span.copy) or found[0][0] is lift[4])


def attach_setup_slot(bound, slot, index):
    """Hand ``bound`` (a freshly bound loop) the proof slot (a list of one: ``None`` or a ``_SetupProof``) of its
    face's model, as loop number ``index`` of the face. Nothing else of ``bound`` changes."""
    if (type(bound) is AngularLoop and type(bound._memo) is dict and type(slot) is list and len(slot) == 1
            and type(index) is int):
        bound._memo.setdefault(SETUP_PROOF_SLOT, (slot, index))


def _bits_equal(first, second):
    """Whether two setup values are the same bits: native tuples, ``str``, ``bytes``, ``int``, ``float`` (by its
    hex, so signed zeros stay apart), plain ``Fraction`` and ``Box``, numpy float64 and the same class objects. Any
    other pair is unequal, and no ``__eq__`` of a caller runs."""
    if first is second:
        return True
    kind = type(first)
    if kind is not type(second):
        return False
    if kind is tuple:
        return len(first) == len(second) and all(map(_bits_equal, first, second))
    if kind is Fraction:
        return (_plain_fractions(first, second) and first.numerator == second.numerator
                and first.denominator == second.denominator)
    if kind is Box:
        return _bits_equal(first.lo, second.lo) and _bits_equal(first.hi, second.hi)
    if kind is int or kind is str or kind is bytes:
        return first == second
    if kind is float:
        return first.hex() == second.hex()
    if kind is np.float64:
        return first.tobytes() == second.tobytes()
    return False


def _frozen_value(value):
    """Whether ``value`` is made of immutable native parts only (so two walks may share it): tuples, ``Box`` and
    ``Fraction`` of plain ints, ``int``, ``float``, ``bool``, ``str``, ``bytes``, ``None``, numpy float64 and the
    classes ``int``, ``float`` and ``Fraction`` (memo keys name the type of a bound)."""
    if value is int or value is float or value is Fraction:
        return True
    kind = type(value)
    if kind is tuple:
        return all(map(_frozen_value, value))
    if kind is Box:
        return all(type(bound) is int or _plain_fractions(bound) for bound in (value.lo, value.hi))
    if kind is Fraction:
        return _plain_fractions(value)
    return kind in (int, float, bool, str, bytes, type(None), np.float64)


def _fresh_span(span, copy=False):
    """Whether ``span`` is a span ``AngularLoop._bind`` just made (``copy``: its reversed copy) and nothing has used:
    exactly ``_Span``, empty memo and lift slot, no seam reference or chart copy, a straight line (two controls) or
    an elliptic arc whose reversed copy, if any, is itself fresh."""
    if type(span) is not _Span or type(span._memo) is not dict or span._memo:
        return False
    lift = span._lift_memo
    if (type(lift) is not list or len(lift) != 1 or lift[0] is not None or span.reference is not None
            or type(span.copy) is not int or span.copy != 0 or span.alias is not None or span.fold_side is not None):
        return False
    if span.kind == "polynomial":
        return type(span.source) is LinePath and len(span.coefficients) == 2 and span.alias_span is None
    if span.kind != "ellipse" or type(span.source) is not EllipticArc:
        return False
    other = span.alias_span
    return other is None or (not copy and _fresh_span(other, True))


def _span_key(span):
    """The data of a fresh span (and its reversed copy) that its setup reads."""
    other = span.alias_span
    return (span.kind, span.coefficients, span.scale, span.widths, span.split, span.reverse,
            None if other is None else _span_key(other))


def _setup_idle():
    """Whether no ambient context that a walk's setup could report to is active: no station error, function record,
    diagnostics collector or decision trace."""
    return (_STATION_ERROR.get() is None and not getattr(_predicates, "_FUNCTION_RECORDS", True)
            and all(type(found) is tuple and not found
                    for found in (_diagnostics._COLLECTORS.get(), _diagnostics._RECORD_COLLECTORS.get(),
                                  _predicates._TRACE.get())))


# The ``r4_published_span`` names the setup's line and arc publication reads beyond the ones named in
# ``_setup_dependencies``: ``line_published_range`` (``_float_box`` over ``_up`` and ``_down``, ``_native_line_points``
# over ``_line_rows`` and ``_binary64``, ``_ends``), ``line_deviation`` and ``stored_geometry`` (``_binary64``) and the
# arc's ``ellipse_published_range`` (``_trig_bound``, the float-box operations), ``ellipse_deviation``; and the constants
# they bound with (compared by identity: another object of an equal value is also a replacement).
_PUBLISHED_DEPENDENCIES = (
    "_native_line_points", "_line_rows", "_binary64", "_ends", "_float_box", "_up", "_down", "_box", "_const", "_add",
    "_mul", "_trig_bound", "_ellipse_deviation", "_singleton_points", "_MAGNITUDE", "_TINY", "_ULP", "NUMPY_ULPS",
    "exact", "Box", "Fraction", "_ZERO", "replace", "_BudgetExhausted", "np", "math", "MemberDescriptorType")


def _setup_dependencies():
    """The objects the setup (and its replay) runs or skips, each named statically, in one fixed order: the helpers
    of this module, the helpers it imports (this module's own bindings and the attributes of the modules they come
    from), the interval helpers, the raw class-dictionary entries of the curve classes whose published output the
    setup encloses (``EllipticArc.evaluate`` and the helpers it publishes through, which can refuse or change a
    published point, and ``LinePath.evaluate``) and the replay itself. It is called once at the end of the module
    (``_NATIVE_SETUP_DEPENDENCIES``) and again at every admission (``_setup_native``), which compares the two tuples
    member by member with ``is``: a replaced, wrapped or counting object differs, and no ``__eq__`` runs. A name that
    a class dictionary lacks reads as ``None`` at both times."""
    return (
        _principal, _whole_turns, _renewed, _hull, _squared, _period, _lift, *_patch_helpers(),
        _local_point, _coordinates, _engine_state, _native_chart, _stored_rows, _projection_inputs,
        _plain_fractions, _plain_parts, _published_point, _integer_image, _segment_range, _native_subtraction,
        _native_segment_operators, _rho_terms, _radial_error, _metric_error, _lift_key, _plain_reference,
        _native_arithmetic, _bits_equal, _frozen_value, _fresh_span, _span_key, _setup_idle,
        _replay_charges, Box, Canonical, Fraction, replace, StoredChart, Cylinder,
        interval._sub, interval._sincos, interval._square, interval.F,
        _published_span.ellipse_published_range, _published_span.line_published_range,
        _published_span.ellipse_deviation, _published_span.line_deviation, _published_span.float_parameters,
        _published_span.stored_geometry, vars(_published_span).get("_singleton"),
        vars(_published_span).get("_singleton_points"),
        _trim._linear, _trim.Box, _trim.Fraction,
        _predicates.Box, _predicates.Fraction, _predicates.Canonical, _predicates._native_values,
        _predicates._function_key, _predicates._reused, _predicates._box_parts,
        vars(EllipticArc).get("evaluate"), vars(EllipticArc).get("_singleton"),
        vars(EllipticArc).get("_singleton_points"), vars(LinePath).get("evaluate"),
        # The near-zero arctangent of ``_Span._lifted`` and the station replay of the clearance walk.
        _lifted_atan2, _near_zero_atan, _terminal_atan, _atan_unit, _native_atan_chain, _plain_reference,
        _station_uv_rho, _held_lift, _StationLedger, _SetupProof, _Span, LinePath,
        _arc_uv_rho, _arc_entries, _ArcLedger, EllipticArc,
        _lift_chain_native, _NATIVE_BOX_PARTS, _native_lift_route,
        _native_key_hashing, interval._ordered, interval._box_parts, vars(math).get("lcm"),
        vars(_section).get("section_sincos"), vars(math).get("frexp"), vars(math).get("nextafter"),
        vars(math).get("isfinite"), vars(math).get("inf"),
        # The fused line stations of a default walk (``_line_enclose``) and what they read.
        _line_owner, _line_stamp, _line_enclose, _line_plan, _line_pick, _line_uv_rho, _LineStation,
        # The line and arc publication the setup runs (raw module reads of static names; a name the module lacks reads
        # as ``None`` at both times) and its constants.
        *map(vars(_published_span).get, _PUBLISHED_DEPENDENCIES),
    )


def _setup_native():
    """Whether every helper, member and operator the setup runs is the import-time object (compared by identity and
    by raw class dictionary: no replacement, hook or counting wrapper runs or is skipped). The dependencies are those
    of ``_setup_dependencies``, recorded once at the end of the module."""
    found, held = _setup_dependencies(), _NATIVE_SETUP_DEPENDENCIES
    # Check the identity of ``_native_atan_chain`` before using it. The setup and line stations both rely on
    # the module bindings the original arctangent reads (including ``_mul_outward``).
    return (type(found) is tuple and len(found) == len(held) and all(map(is_, found, held)) and _native_atan_chain()
            and all("__getattribute__" not in vars(cls) and "__getattr__" not in vars(cls)
                    and all(vars(cls).get(name) is value for name, value in members)
                    for cls, members in _NATIVE_SETUP_MEMBERS)
            and _native_arithmetic())


# ---------------------------------------------------------------- fused line stations of a default native walk
#
# ``_Span._enclose`` of a two-control ``LinePath`` span forms, per fresh station, the exact point over ``t``
# (``_add`` / ``_scale``), the published range of ``LinePath.evaluate`` (``line_published_range``: the binary64
# parameters in ``t``, ``fl(s + fl(t*fl(e - s)))`` at both ends), its image under the chart (``_published_point``:
# the axis-aligned world box, each frame member taking the end its sign selects), the hull of both
# (``_hull``) and the radii (``_segment_rho``), all on ``Fraction``. ``_LineStation`` forms the same numbers on integers:
# every constant of the span (controls, source floats, chart origin and frame, widths, scale) is scaled once into a
# plan; per call the parameter box gives two binary64 ends (``_up`` / ``_down`` decided on cross products), the six
# published floats are scaled by one power of two, the image and the exact point are compared on integers and only the
# six hull bounds, the radii argument and the result are normalised into ``Fraction``. The values equal the original
# statements' (equal rationals are equal ``Fraction``).
#
# Charges and order. Of the engine calls of the original ``_enclose`` only two can be observed on a native engine:
# ``engine.sqrt`` of the radii argument (the one charged operation; it is the call at which an exhausted budget
# refuses) and, for a ray, ``engine.box`` of its two coordinates after it. The station makes exactly these two kinds of
# calls, in that order, on the same arguments. The three ``engine.box`` of the exact point that the original makes
# before the radii are NOT made: a native ``Canonical.box`` of a ``Fraction`` charges nothing, cannot refuse and keeps
# no state, which is why the route requires the engine to be native (``_engine_state``: exactly ``Canonical``, its
# import-time namespace, no instance attribute such as a ``box`` or ``sqrt`` hook). Before ``engine.sqrt`` nothing is
# charged, so a station that refuses (the budget is exhausted there) leaves the engine's operations at the value the
# original leaves them at; every case it does not serve returns None before anything is charged.
#
# Where the route lives. Not in any ambient state: ``AngularLoop._classify`` carries it on its own stack. Once the first
# visit of a one-span group has not cleared (a short walk pays nothing), ``_line_owner`` shows the loop, the chart, the
# engine, the span and every helper and class member of ``_setup_dependencies`` native once, and returns the group's
# immutable ``_LineStation`` (None: not served). It is then the ``owner`` of ``_line_uv_rho``, which only passes it to
# ``span.uv_rho`` as the private ``_line`` argument, down to the one miss of ``_Span._points`` that forms the enclosure
# (``_line_enclose``). A walk with a ``check``, a projected walk, a walk with a ledger, a nested or ordinary caller of
# ``uv_rho`` never has an owner, so every call is the original call with the original arguments. The walk's engine is
# shown native again only when it is another object (``_line_pick``).
#
# Plain-input boundary. Taken only for an exact ``_Span`` of an exact ``LinePath`` whose ``start`` and ``end`` are the
# class's own slots holding immutable tuples of three ``float`` or ``np.float64``, plain ``Fraction`` controls, chart
# rows, widths and scale (``int`` or ``Fraction`` of ``int`` parts), and a parameter box inside [0, 1] that holds a
# binary64 number. Anything else (a malformed or missing stored member included, whose own failure then comes from the
# original statements, not from here) returns None, as does a span whose ends lie on the axis (the original raises its
# ray refusals). The station is checked against the live objects it stands on at every call (identity of each stored
# row, chart row and field, read only after the source and chart are shown to be the stamped ones), so a replaced
# row is not served; it is immutable and lives on the stack of its group only.


def _line_owner(loop, engine, span):
    """The immutable ``_LineStation`` of ``span`` for the default clearance walk of ``loop`` on ``engine``, or None (the
    span is not served). Everything the fused route relies on is shown native here, once: the helpers and class
    members and operators of the setup (``_setup_native``), the loop, the chart and its rows, the engine."""
    if type(loop) is not AngularLoop or type(span) is not _Span or not _setup_native():
        return None
    chart = loop.chart
    if (span.chart is not chart or not _native_chart(chart) or _stored_rows(chart) is None
            or _engine_state(engine) is None):
        return None
    stamp = _line_stamp(span)
    plan = None if stamp is None else _line_plan(span, stamp)
    return None if plan is None else _LineStation(span, chart, stamp, plan)


def _line_stamp(span):
    """The stored objects a line station is formed from, as ``_line_enclose`` compares them, or None. The source is
    exactly a ``LinePath`` whose two row names are its own slot descriptors before any of its members is read; a member
    that is not set (a malformed input) gives None here, so the original statements raise their own failure."""
    source, chart = span.source, span.chart
    members = vars(LinePath)
    if (type(source) is not LinePath or type(members.get("start")) is not MemberDescriptorType
            or type(members.get("end")) is not MemberDescriptorType):
        return None
    try:
        return (span.coefficients, source, source.start, source.end, chart.origin, chart.frame, span.widths, span.scale)
    except AttributeError:
        return None


def _line_pick(line, engine, shown, ledger):
    """``(walker, owner, shown)`` for the next visit of a walk that holds the line station ``line``: ``_line_uv_rho``
    while ``engine`` is native (shown once per engine object, ``shown`` the one last shown), else the walk's own
    ``_station_uv_rho`` with its ``ledger``."""
    if engine is shown or _engine_state(engine) is not None:
        return _line_uv_rho, line, engine
    return _station_uv_rho, ledger, None


def _line_uv_rho(owner, span, position, engine, t, radial):
    """``span.uv_rho(engine, t, radial=radial)`` of the default clearance walk, carrying the group's line station into
    the one place that forms a missing enclosure; the same call (a memo hit, any other span) without it."""
    if type(owner) is not _LineStation or owner.span is not span:
        return span.uv_rho(engine, t, radial=radial)
    return span.uv_rho(engine, t, radial=radial, _line=owner)


def _line_enclose(span, owner, engine, t):
    """``span._enclose(engine, t)`` of a two-control span from its walk's ``owner``, or None (the original statements
    run; nothing was charged): the owner is another span's, the span, the chart or any stored object it stands on is not
    the stamped one, the engine is not exactly ``Canonical``, or the station does not serve ``t``."""
    if (type(owner) is not _LineStation or owner.span is not span or type(span) is not _Span
            or type(engine) is not Canonical or span.chart is not owner.chart or span.reverse
            or span.alias_span is not None or span.kind != "polynomial"):
        return None
    held = owner.stamp
    source = span.source
    if source is not held[1]:
        return None                  # the stamped source was shown to be an exact LinePath; no member of another is read
    chart = span.chart
    try:
        stamp = (span.coefficients, source, source.start, source.end, chart.origin, chart.frame, span.widths, span.scale)
    except AttributeError:
        return None
    if not all(map(is_, stamp, held)):
        return None
    return owner.enclose(engine, t)


def _line_plan(span, stamp):
    """The scaled constants of a span's stamp for ``_LineStation.enclose``, or None where the span stays on the original
    statements (anything not plain, an end on the axis of a ray, widths or scale not set)."""
    coefficients, source, start, end, origin, frame, widths, scale = stamp
    if (span.kind != "polynomial" or span.reverse or span.alias_span is not None or type(coefficients) is not tuple
            or len(coefficients) != 2 or type(widths) is not tuple or len(widths) != 3
            or not all(type(w) is int or _plain_fractions(w) for w in widths) or not _plain_fractions(scale)):
        return None
    first, last = coefficients
    if type(first) is not tuple or type(last) is not tuple or len(first) != 3 or len(last) != 3:
        return None
    controls = _plain_parts((*first, *last))
    if controls is None:
        return None
    common = math.lcm(*controls[1])
    scaled = [n*(common//d) for n, d in zip(*controls)]
    a, b = scaled[:3], scaled[3:]
    steps = [y-x for x, y in zip(a, b)]
    # ``_enclose``'s test of an exact ray through the axis (the same on the common denominator).
    ray = None
    if a[0]*b[1] == a[1]*b[0] and a[0]*b[0]+a[1]*b[1] >= 0:
        if not ((a[0] or a[1]) and (b[0] or b[1])):
            return None                    # an end on the axis: the apex refusals are the original's
        ray = first[0], first[1]
    # The evaluator's own floats (``_native_line_points``: exact tuples of three float / np.float64, magnitude bound).
    if type(start) is not tuple or type(end) is not tuple or len(start) != 3 or len(end) != 3:
        return None
    floats = []
    for value in (*start, *end):
        if type(value) is not float and type(value) is not np.float64:
            return None
        value = float(value)
        if not abs(value) <= _published_span._MAGNITUDE:
            return None
        floats.append(value)
    # The chart rows (``_integer_image``).
    if (type(origin) is not tuple or len(origin) != 3 or type(frame) is not tuple or len(frame) != 3
            or any(type(row) is not tuple or len(row) != 3 for row in frame)):
        return None
    shifts, members = _plain_parts(origin), _plain_parts((*frame[0], *frame[1], *frame[2]))
    if shifts is None or members is None:
        return None
    shift_common, member_common = math.lcm(*shifts[1]), math.lcm(*members[1])
    offsets = [n*(shift_common//d) for n, d in zip(*shifts)]
    weights = [n*(member_common//d) for n, d in zip(*members)]
    rows = tuple((tuple((i, w) for i, w in enumerate(row) if w > 0), tuple((i, w) for i, w in enumerate(row) if w < 0),
                  sum(w*o for w, o in zip(row, offsets))) for row in (weights[0:3], weights[3:6], weights[6:9]))
    # ``_segment_range`` on the common denominator: |a + s d|^2 = (aa + 2 s ad + s^2 dd) / common^2.
    segment = (a[0]*a[0]+a[1]*a[1], a[0]*steps[0]+a[1]*steps[1], steps[0]*steps[0]+steps[1]*steps[1],
               a[0]*steps[1]-a[1]*steps[0])
    planar = sum(widths[:2])
    return (common, tuple(a), tuple(steps), segment, tuple(floats[:3]), tuple(e-s for s, e in zip(floats[:3], floats[3:])),
            rows, shift_common, shift_common*member_common, ray, planar, 2*planar*scale)


class _LineStation:
    """An immutable evaluator of one span of ONE default walk (``span`` and its ``chart``; ``stamp``: the objects it was
    formed from, compared by identity) and its ``plan`` (``_line_plan``). It lives on the stack of its group."""

    __slots__ = ("span", "chart", "stamp", "plan")

    def __init__(self, span, chart, stamp, plan):
        object.__setattr__(self, "span", span)
        object.__setattr__(self, "chart", chart)
        object.__setattr__(self, "stamp", stamp)
        object.__setattr__(self, "plan", plan)

    def __setattr__(self, name, value):
        raise AttributeError("a line station is immutable")

    def enclose(self, engine, t):
        """The ``(lifted, point, extra, rho)`` of ``_Span._enclose`` over ``t``, or None with nothing charged."""
        parts = _NATIVE_BOX_PARTS(t)
        if parts is None:
            return None
        ln, ld, hn, hd = parts
        if ln < 0 or hn > hd:
            return None                       # outside [0, 1]: ``_float_box`` refuses, the original runs
        # The binary64 parameters in ``t`` (``_float_box``): ``_up`` of the lower and ``_down`` of the upper bound.
        lo, hi = ln/ld, hn/hd
        n, d = lo.as_integer_ratio()
        if n*ld < ln*d:
            lo = math.nextafter(lo, math.inf)
        n, d = hi.as_integer_ratio()
        if n*hd > hn*d:
            hi = math.nextafter(hi, -math.inf)
        if lo > hi:
            return None                       # no binary64 parameter: the exact enclosure alone, the original runs
        common, a, steps, (aa, ad, dd, cross), starts, deltas, rows, od, odf, ray, planar, extra = self.plan
        # The published floats of both ends (finite: every stored magnitude is at most 2**1020), per coordinate the
        # least and the greatest (``fl(s + fl(t*d))`` is monotone in ``t``), each as an integer over one 2**K.
        ratios = []
        for s, d in zip(starts, deltas):
            x, y = s+lo*d, s+hi*d
            ratios += (min(x, y).as_integer_ratio(), max(x, y).as_integer_ratio())
        k = max(d.bit_length() for _, d in ratios)-1
        world = [n << (k+1-d.bit_length()) for n, d in ratios]
        # The exact point over ``t`` on one denominator ``common * step`` (``step`` the common one of both bounds).
        step = math.lcm(ld, hd)
        low, high = ln*(step//ld), hn*(step//hd)
        point = []
        for (positive, negative, constant), origin, slope in zip(rows, a, steps):
            image_lo = od*(sum(w*world[2*i] for i, w in positive)+sum(w*world[2*i+1] for i, w in negative))-(constant << k)
            image_hi = od*(sum(w*world[2*i+1] for i, w in positive)+sum(w*world[2*i] for i, w in negative))-(constant << k)
            base = origin*step
            exact_lo, exact_hi = (base+low*slope, base+high*slope) if slope >= 0 else (base+high*slope, base+low*slope)
            scale, whole = odf << k, common*step
            lower = (image_lo, scale) if image_lo*whole < exact_lo*scale else (exact_lo, whole)
            upper = (image_hi, scale) if image_hi*whole > exact_hi*scale else (exact_hi, whole)
            point.append(Box(Fraction(*lower), Fraction(*upper)))
        point = tuple(point)
        # ``_segment_range`` / ``_segment_rho``: the exact range of the radii squared, its root, the published widening.
        at_low = aa*step*step+2*low*step*ad+low*low*dd
        at_high = aa*step*step+2*high*step*ad+high*high*dd
        scale = common*common*step*step
        lower = Fraction(at_low, scale)
        upper = lower if at_low == at_high else Fraction(at_high, scale)
        top = lower if at_low >= at_high else upper
        bottom = lower if at_low <= at_high else upper
        if dd and low*dd < -ad*step < high*dd:
            bottom = Fraction(cross*cross, common*common*dd)
        rho = engine.sqrt(Box(bottom, top))
        rho = Box(max(0, rho.lo-planar), rho.hi+planar)
        if ray is None:
            return point, point, 0, rho
        x, y, _ = point
        lifted = engine.box(ray[0]), engine.box(ray[1]), point[2]
        if x.lo <= 0 <= x.hi and y.lo <= 0 <= y.hi:
            return lifted, point, None, rho
        return lifted, point, extra, rho


# ----------------------------------------------------- height decision of a witnessed midpoint of a default walk
#
# At a witnessed midpoint the walk asks ``_on_boundary`` (a patch projection: ``_trig`` of the station's angle, the only
# engine work it charges; ``_squared`` and the interval helpers are exact and charge nothing) and then ``_clear`` (whose
# axial shortcut charges nothing once ``pi`` is made). On a native exact full-turn ``Cylinder`` of positive radius and
# height both answers follow from the heights alone. Let g > 0 be the gap between the ordered v intervals of the query and
# the station, h = chart.height > 0, e = metric error in [0, 1), and ``used`` the radial error that ``_clear`` is given
# (``error`` without radii, else the ray extra; >= 0). The z part of the query target less the station's patch point is
# the difference of two exact scalings by h, so every value in it has magnitude >= g h and its squared box has ``hi``
# >= (g h)^2; the x and y parts add squares (hi >= 0), the sum is exact. So distance.hi >= (g h)^2, and
#     (1 - e) (g h)^2 > (outer + used)^2        (the one test of ``far``)
# gives, with 0 <= error <= tolerance <= outer (error <= tolerance: the margin tolerance - error is not negative, else
# ``_on_boundary`` returns False before any projection and the replay below would charge what it does not):
#   _on_boundary: (1 + e) distance.hi >= (1 - e) (g h)^2 > (outer + used)^2 >= outer^2 >= margin^2, so it is False (the
#     query and the station differ in v, so the equality shortcut is not taken either);
#   _clear: the v intervals are disjoint, ``radii.lo >= 0`` (checked), the support is a ``Cylinder`` of radius >= 0 and
#     ``pi`` is made, so its axial shortcut returns True on the very inequality above (``outer + used`` is its band).
# What is skipped is ``_trig(engine, angle)``, ``angle = [start, start] + u * sweep``, whose midpoint is theta = start +
# sweep * mid(u). For theta == 0 it charges nothing. Otherwise ``section_sincos`` calls ``engine.sincos(theta)``: with
# ``pi`` made and a native engine it is ``_sincos_on_grid``, which charges 4 (reduction) + 3 j (series passes) + 2
# (padding) = 6 + 3 j (``exact_predicates._sincos_charges``; j is the terminal pass of ``_sincos_series_on_grid``). A
# reduction that declines (an ambiguous quadrant, a magnitude past 4/5, |theta| >= 2**32: the original halves or
# refuses) or a series that runs out is not decided here: nothing is charged and the two statements run. The charges
# are replayed through ``_replay_charges`` (every one an ``engine._charge()``, so enclosing function records see them)
# only when all of them fit the operation limit; else nothing is charged and the original refuses at its own operation.
# Nothing is kept (no incomplete value); the loop's patch and trigonometric memos simply stay colder.
# The plan lives on the stack of its walk (``guard``), nothing is ambient or global. It is shown native once per walk
# (``_height_plan``); at every decision ``far`` compares the cheap part again (``_height_watch``: identities only, the
# raw class and module entries, including the span's ``witnessed`` that the walk calls before each decision, which a
# caller may replace to change arithmetic after the plan) and the engine's instance dictionary size and ``pi``, so a
# replacement met mid-walk declines the decision (nothing charged) without running the full gate at every bisection.


def _plain_number(value):
    return type(value) is int or _plain_fractions(value)


def _height_helpers():
    """The objects the skipped statements of a height decision would have run, besides ``_patch_helpers``."""
    return (_squared, vars(_partial).get("_squared"), vars(_partial).get("_sum_box"), interval._sub, interval._square,
            _engine_state, _plain_number)


def _height_watch_objects():
    """What ``_StationHeight.far`` runs or stands on at every decision, besides ``_height_helpers`` and
    ``_patch_helpers``, by raw reads (module and class dictionaries; nothing of a caller runs): the charge replay, the
    plain checks, the arithmetic gates with the ``Fraction`` and ``Box`` names they read, ``Box`` equality (the skipped
    ``_on_boundary`` compares the query with the station), the span's ``witnessed`` (the walk calls it before every
    decision and a replacement may change arithmetic) and the chart's three class entries."""
    found = vars(_predicates).get
    return (_replay_charges, _plain_fractions, _native_arithmetic, _native_subtraction, _native_segment_operators,
            found("_native_values"), found("Box"), found("Fraction"), Box, Fraction, vars(Box).get("__eq__"),
            vars(_Span).get("witnessed"), *(vars(StoredChart).get(name) for name in ("support", "sweep", "height")))


def _height_watch():
    """The cheap part of the native gate, run at every decision (``_StationHeight.far``) and first at admission: every
    object above, the helpers of the skipped statements and the loop's own members are still the import-time ones. The
    identities are all compared (raw reads) before the one call it makes, ``_native_arithmetic``, so a replaced helper
    is never run by the gate. What is shown once per walk (the loop, the chart's values, the engine, the whole setup) is
    not read again here."""
    members = vars(AngularLoop)
    return (all(map(is_, _height_watch_objects(), _NATIVE_HEIGHT_WATCH))
            and all(map(is_, _height_helpers(), _NATIVE_HEIGHT_HELPERS))
            and all(map(is_, _patch_helpers(), _NATIVE_PATCH_HELPERS))
            and all(members.get(name) is value for name, value in _NATIVE_HEIGHT_MEMBERS)
            and _native_arithmetic())


def _height_native():
    """Whether every object the skipped ``_on_boundary`` and ``_clear`` would have run is the import-time one: the
    helpers above, the loop's own members (class dictionary, no hook), the setup and grid sine and cosine. Every
    identity is shown (``_height_watch``, ``_setup_native``, which includes the identity of ``_sincos_helpers_native``)
    before ``_predicates._sincos_helpers_native`` is called, so a replacement of it is not newly run."""
    return _height_watch() and _setup_native() and _predicates._sincos_helpers_native()


@dataclass(frozen=True, slots=True, eq=False)
class _StationHeight:
    """The constants of one default native walk's height decision (``_height_plan``): the chart's height, ``1 - e``,
    start angle and sweep, the query's v bounds, the band ``tolerance`` and ``outer``."""
    height: Fraction
    factor: Fraction
    start: Fraction
    sweep: Fraction
    low: Fraction
    high: Fraction
    tolerance: object
    outer: object

    def far(self, guard, engine, station, error, rho, extra):
        """Whether the station is certainly beyond both bands by height alone (see above): then the charges of the
        skipped ``_trig`` are replayed and True is returned. Otherwise False with nothing charged or changed."""
        if type(station) is not tuple or len(station) != 2:
            return False
        u, v = station
        if type(u) is not Box or type(v) is not Box:
            return False
        # The plan was shown native once; what a caller can change since (a replaced helper, ``witnessed``, a class
        # entry) is compared here, by identity and before any helper is run, at every decision.
        if not _height_watch():
            return False
        if not _plain_fractions(u.lo, u.hi, v.lo, v.hi) or u.lo > u.hi or v.lo > v.hi:
            return False                # malformed, unordered or not plain: the two statements run on it
        if v.lo > self.high:
            gap = v.lo-self.high
        elif v.hi < self.low:
            gap = self.low-v.hi
        else:
            return False
        used = error if rho is None else extra
        if (not _plain_number(error) or not 0 <= error <= self.tolerance or not _plain_number(used) or used < 0
                or not (rho is None or (type(rho) is Box and _plain_number(rho.lo) and rho.lo >= 0))):
            return False
        reach = gap*self.height
        if self.factor*reach*reach <= (self.outer+used)**2:
            return False
        shown = guard[1]
        if type(shown) is not tuple or shown[0] is not engine:
            state = _engine_state(engine)
            if state is None or state[2] is None:
                return False            # not native, or ``pi`` unmade: the original statements make it where they do
            # The engine shown native: its instance dictionary (a hook added since changes its size) and its ``pi``.
            guard[1] = shown = engine, len(engine.__dict__), engine._pi
        elif (type(engine) is not Canonical or type(engine.__dict__) is not dict or len(engine.__dict__) != shown[1]
              or engine._pi is not shown[2] or type(engine.operations) is not int):
            guard[1] = None             # changed since it was shown: shown again (or declined) at the next decision
            return False
        middle = self.start+self.sweep*((u.lo+u.hi)/2)
        charges = 0
        if middle:
            charges = _predicates._sincos_charges(engine, Box(middle, middle), engine._pi)
            if charges is None:
                return False
        return _replay_charges(engine, charges)


def _height_plan(loop, engine, uv, tolerance, outer):
    """The ``_StationHeight`` of the default walk of ``loop`` on ``engine`` for the query ``uv`` at ``tolerance`` and
    ``outer``, or None (not taken). Shown native once per walk: the loop and its members, the chart (a native
    ``StoredChart`` of a native ``Cylinder`` of one full turn, positive plain height and radius, ``e`` in [0, 1)), the
    engine and every helper and class member the skipped statements run. The caller has shown: no poll, not projected."""
    if type(loop) is not AngularLoop or not _height_native():
        return None
    chart = loop.chart
    if not _native_chart(chart) or _engine_state(engine) is None:
        return None
    sweep, height, error = chart.sweep, chart.height, loop.metric_error
    start, radius = exact(chart.support.start_angle), exact(chart.support.radius)
    # The query's boxes: exactly ``Box`` (u too: the skipped ``_on_boundary`` compares the whole query with the station)
    # of plain bounds in order, so no comparison of the plan or of the skipped statements can reach a caller's code.
    if (type(uv) is not tuple or len(uv) != 2 or type(uv[0]) is not Box or type(uv[1]) is not Box
            or not all(map(_plain_number, (uv[0].lo, uv[0].hi))) or uv[0].lo > uv[0].hi
            or not _plain_fractions(sweep, height, error, start, radius, uv[1].lo, uv[1].hi) or uv[1].lo > uv[1].hi
            or abs(sweep) < exact(tau) or not 0 < height or not 0 < radius or not 0 <= error < 1
            or not _plain_number(tolerance) or not _plain_number(outer) or not 0 <= tolerance <= outer):
        return None
    return _StationHeight(height, 1-error, start, sweep, uv[1].lo, uv[1].hi, tolerance, outer)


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


def _piece_clear(clearance, start, end, piece, check, visits=None, first=Fraction(0)):
    """Whether every patch point of the chart segment start-end is certified at a positive
    metric distance from every patch point of ``piece`` (a span, or a fixed connector box);
    False when not proved within the walk bounds of this piece (``visits``: default ``_CLEARANCE_VISITS``).
    ``first``: only the part of the segment from this parameter on.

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
    todo = [(first, Fraction(1), Fraction(0), Fraction(1), 0)]
    visited = 0
    while todo:
        if check is not None:
            check()
        visited += 1
        if visited > (_CLEARANCE_VISITS if visits is None else visits):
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


#: How often ``_FarPieces`` halves a span before it leaves it to the clearance walk (a choice of cost only: the enclosure of a
#: plate's cut of a cylinder is far wider than the cut itself, and seven halvings told all of a tripod's apart); the least gap in
#: chart units, and the largest chart number, that rounded comparisons decide.
_FAR_DEPTH = 7
_FAR_GAP = 1./(1 << 30)
_FAR_REACH = 64


class _FarPieces:
    """The pieces of a cylinder that are certainly apart from a whole probe step, told by comparisons of kept boxes.

    ``far(position, piece)``: the box of the piece, or those of its parts down to ``_FAR_DEPTH`` halvings that together make it
    up, are apart from the step's box in height, or in angle in every chart copy. Two points of a cylinder of positive radius
    at different heights or angles are apart, so the walk's claim, a positive distance from every point of the piece, is
    proved; the walk (``_piece_clear``) needs the sines and cosines of both boxes for it, at every probe. What it could not
    prove within its bounds may be proved here (owner decision 280).

    The box of a part is its enclosure over the part's whole range (``_span_uv``): it holds all that the walk's own enclosures
    of the range hold, the ends too (they are dyadic), so the walk's further enclosures at the two ends add no point. A connector's is its ``box``. Each is known up to whole turns, which is all that
    is compared. They are rounded to nearest: all compared numbers are at most ``_FAR_REACH``, so rounding moves none by more
    than ``2**-47``, and each comparison keeps ``_FAR_GAP``. ``kept``: ``{(position, depth, index): box or None}`` with the
    pieces, for every probe on them. A piece beside the step is left to the walk after about one box per halving."""

    def __init__(self, chart, kept, lifts, check):
        self.chart, self.kept, self.lifts, self.check, self.step = chart, kept, lifts, check, None
        self.serves = (type(chart.support) is Cylinder and exact(chart.support.radius) > 0
                       and _metric_error(chart.support) < 1)
        if self.serves:
            period = _period(Canonical(1), chart)
            self.period = abs(float(_midpoint(period)))
            self.serves = 1 <= self.period <= _FAR_REACH and float(period.hi-period.lo) < _FAR_GAP/(1 << 10)

    def at(self, segment):
        """Compare with the step whose box is ``segment``."""
        self.step = _rounded_box(segment) if self.serves else None

    def far(self, position, piece):
        return self.step is not None and self._far(position, piece, 0, 0)

    def _far(self, position, piece, depth, index):
        key = position, depth, index
        if key in self.kept:
            box = self.kept[key]
        else:
            if self.check is not None:
                self.check()
            box = self.kept[key] = _rounded_box(self._box(piece, Fraction(index, 1 << depth), Fraction(index+1, 1 << depth)))
        if box is not None and self._apart(box):
            return True
        return (depth < _FAR_DEPTH and isinstance(piece, _Span) and self._far(position, piece, depth+1, 2*index)
                and self._far(position, piece, depth+1, 2*index+1))

    def _box(self, piece, first, last):
        """The enclosure of ``piece`` from ``first`` to ``last``, or None: a refused one is left to the walk."""
        try:
            if isinstance(piece, _Connector):
                return piece.box()
            if not isinstance(piece, _Span):
                return piece
            engine = Canonical(1)
            return _span_uv(engine, piece, engine.box(first, last), {}, self.lifts)
        except (_BudgetExhausted, GeometryError):
            return None

    def _apart(self, box):
        low_u, high_u, low_v, high_v = self.step
        left, right, bottom, top = box
        if bottom-high_v > _FAR_GAP or low_v-top > _FAR_GAP:
            return True
        # The step less the box: apart in every copy when a whole number of periods is neither in the range nor near it.
        least, most = low_u-right, high_u-left
        copy = math.floor(least/self.period)
        return least-copy*self.period > _FAR_GAP and (copy+1)*self.period-most > _FAR_GAP


def _rounded_box(box):
    """``(u low, u high, v low, v high)`` rounded to nearest, or None (no box, or beyond ``_FAR_REACH``)."""
    if box is None:
        return None
    ends = tuple(value for side in box for value in (side.lo, side.hi))
    return tuple(map(float, ends)) if all(-_FAR_REACH <= value <= _FAR_REACH for value in ends) else None


def certified_left_probe(chart, curve, boundaries, source, tolerance, decide, *, check=None, cycle=None):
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
    A long step (``_long_probe``, a part of an edge's length) is tried first: a probe far
    from the edge is classified in far fewer halvings. It starts at an edge of ``cycle``, the
    ``(edge id, curve)`` of the walked cycle that ``curve`` starts (default: only ``curve``): the walk
    keeps one region on the left of all of them. It must clear that edge too, beyond the shortest
    step (``_long_step_clear``), so it lies in that region. Only its decision is used: when it is not
    constructed, not cleared or not decisive it is forgotten, and the outcome is that of the other
    steps.
    The unchanged 32-tolerance step is tried next, then halved down to two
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
    # Kept boxes, as kept band walks, serve only an arrangement attempt without a predicate budget: such a budget counts the
    # polls of the walks alone, so a budgeted call ends where it did.
    from .r4_legacy_member_support import _active_band_walks
    kept = boundaries._far_boxes if isinstance(boundaries, ProbePieces) else {}
    far = _FarPieces(chart, kept, shared.get(_SHARED_LIFTS), check)
    far.serves = far.serves and _active_band_walks() is not None
    try:
        long = _long_probe(chart, boundaries, ((source, curve),) if cycle is None else cycle, tolerance)
        for steps in (*(() if long is None else (long,)), *_PROBE_STEPS):
            shared.pop(_STEP_SEGMENTS, None)
            long = type(steps) is tuple      # (edge id, curve, steps)
            if check is not None:
                check()
            try:
                if long:
                    edge, path, steps = steps
                    station, probe = _left_probe_segment(chart, path, tolerance, steps, short_turn=True)
                else:
                    station, probe = _left_probe_segment(chart, curve, tolerance, steps)
            except TrimMembershipRefusal as refusal:
                if not long:
                    construction = construction or refusal
                continue
            constructed = constructed or not long
            # The v range of the walk's own segment enclosure (it contains each segment piece the walk forms); the
            # box is also the walks' segment enclosure of the whole parameter range.
            root = _segment_box(None, station, probe, Fraction(0), Fraction(1))
            span = root[1]
            shared[_STEP_SEGMENTS] = _StepSegments(station, probe, root)
            # A piece certainly apart from the whole step needs no walk, whichever step it is.
            far.at(root)
            candidates = [boundaries[position] for position in index.query(span.lo, span.hi)
                          if not far.far(position, boundaries[position][1])]
            if long:
                if len(candidates) > _LONG_STEP_PIECES or not _long_step_clear(
                        clearance, station, probe, steps, candidates, edge, check):
                    continue
            elif not all(_piece_clear(clearance, station, probe, piece, check)
                         for owner, piece in candidates if owner is None or owner != source):
                continue
            shared.pop(_STEP_SEGMENTS, None)
            cleared = cleared or not long
            try:
                decision = decide(probe)
            except TrimMembershipRefusal as refusal:
                decision = None
                if not long:
                    undecided = undecided or refusal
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


# The import-time objects the setup replay stands on (``_setup_native``), taken last so every name is bound: what
# ``_setup_dependencies`` returns, once (no module lookup by name, no module or namespace object is kept), and the
# raw members of ``_Span`` and ``AngularLoop`` the setup runs, whose classes must also carry no attribute hook. A
# replaced one leaves the original setup to run.
_NATIVE_SETUP_DEPENDENCIES = _setup_dependencies()
_NATIVE_REPLAY_CHARGES = _replay_charges        # ``_lifted_atan2`` charges through it only while it is this object
_NATIVE_LIFT_CHAIN = (_lifted_atan2, _near_zero_atan, _terminal_atan, _atan_unit, _native_atan_chain, _replay_charges,
                      _NATIVE_BOX_PARTS)        # what ``_lift_chain_native`` compares by identity, in its order
_NATIVE_SETUP_MEMBERS = tuple((owner, tuple((name, vars(owner).get(name)) for name in names)) for owner, names in (
    (_Span, ("uv", "uv_rho", "_uv_rho", "_lift_pair", "_lifted", "_point", "_points", "_enclose", "_ellipse",
             "_published", "_segment_rho", "radial_parts", "_ray_extra", "metric_scale", "_planar",
             "published_widths", "with_widths", "end_point", "_remember", "bind")),
    (AngularLoop, ("_seam_spans", "_chain", "_span_ends", "_connector", "_check_closure", "_setup_fresh",
                   "_setup_key", "_setup_begin", "_setup_replay", "_setup_end", "_classify", "_expire",
                   "_setup_ledger", "_arc_ledger", "_setup_keep", "_sole_reader", "_reader")),
    # The straight spans' source: its own two slots and evaluator (``_published_span._line_rows`` reads the slots).
    (LinePath, ("start", "end", "evaluate"))))
# What the height decision (``_StationHeight``) skips beyond the setup's dependencies: the helpers of ``_height_helpers``
# and the loop's own two decisions and the projection they call, as import-time objects (compared by identity).
_NATIVE_HEIGHT_HELPERS = _height_helpers()
_NATIVE_HEIGHT_MEMBERS = tuple((name, vars(AngularLoop).get(name))
                               for name in ("_on_boundary", "_clear", "_patch", "_cylinder_patch"))
# What ``_height_watch`` compares at every decision beyond those (``_height_watch_objects``, import-time).
_NATIVE_HEIGHT_WATCH = _height_watch_objects()
