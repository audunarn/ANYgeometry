"""Certificate for the default (legacy) plane/cylinder support result (R4 inventory E6).

The legacy producer in :mod:`analytic_supports` decides with float roots, an angular merge band, a tolerance-slack
patch test and distance deduplication. Its published binary64 records are kept unchanged; this module proves them
against the exact intersection of the stored supports, or raises a typed :class:`LegacyPlaneCylinderRefusal`.

Exact source (owner decision 2026-12-09, option B: the ROUND cylinder). The axis line ``o + h a`` and the radius
``r`` are the stored doubles read exactly; the stored frame only fixes the angle origin and orientation: with
``p1 = e1 - (e1.a / a.a) a`` (the stored radial direction projected off the axis) and ``w = a x p1``, the support is

    X(t, h) = o + h a + r (cos t p1 / |p1| + sin t w / |w|),   t in [start, start + sweep],  h in [0, height].

The stored frame's deviation from orthonormal is proved, not assumed (:func:`certified_support_patch_frame`,
at most seven unit roundoffs), so the legacy records that use the stored frame differ from ``X`` by a publication
error that the positional bounds below absorb. The plane is ``N . (x - p) = 0``, ``N`` the exact cross product of
the stored plane vectors. Along the support it reads ``c + rho cos(t - phi)`` with ``c = N.(o - p) + h N.a``,
``rho^2 = r^2 |N_perp|^2`` (rational) and ``phi = atan2(N.w, |a| N.p1)``; the number and multiplicity of the events
on one level are decided by the exact sign of ``rho^2 - c^2``.

Certificate (decision 13: the published output, not the exact curve, is enclosed):

* exact events: window ends and cap events (ruling events when the plane is parallel to the axis) enclosed at a
  canonical level, disjoint, strictly inside or exactly on the window;
* monotone correspondence by position: in traversal order, each exact event point is within ``tolerance / 2`` of
  its own published cut; a published cut matched to no event only subdivides one exact interval;
* each published interval carries the class (material or not) of its exact interval, decided by the exact height
  at an interior rational angle; published isolated points are exactly the exact events on the patch with no
  adjacent material interval;
* positional bound: the published ellipse is within the admitted ``elliptic_route_bound`` (a round-cylinder
  residual, at most tolerance / 4) of both supports at every angle and its ends within ``tolerance / 2`` of the
  exact events; published rulings have both ends within ``tolerance`` of the exact ruling ends.

The tolerance only bounds the positional error of published records; it never decides an event, an identity or a
classification. The legacy patch test (:func:`r4_angular_patch.angular_patch_contains`, an r4 predicate on the
literal stored frame) must agree with every exact verdict, or the pair refuses (decision B consistency condition).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from itertools import permutations
from math import ceil, floor

from .exact_predicates import Box, exact, exact_cross, exact_dot, exact_vector
from .r4_round_cylinder import (RoundCylinder, RoundCylinderRefusal, _Undecided, _atan2, _sincos, _sub,
                                distance_squared as _distance_squared, levels)


class LegacyPlaneCylinderRefusal(RoundCylinderRefusal):
    """The legacy plane/cylinder records could not be certified against the exact stored supports."""

    subject = "plane/cylinder support certificate"


# None (off) when idle: the planning ledger requires an idle context variable to be None.
_INCIDENT = ContextVar("anygeometry_sector_endpoint_incidence", default=None)

#: Storage-rounding allowance in units of the machine epsilon (absolute radians), the SAME at every decision site. The
#: producer's root slack is ``min(tolerance / max(radius, 1), 4 eps)`` (``analytic_supports._events``): the convention
#: applies only where that slack is the full ``4 eps`` (``_gated``), so the allowance leaves a margin of ``2 eps`` for the
#: producer's root rounding. A tolerance/radius below the gate keeps the exact-window refusal (fail closed).
ENDPOINT_ROUNDING_EPS = 2
_SLACK_GATE_EPS = 4


def sector_endpoint_incidence_enabled():
    """The opt-in is active and no other R4 context is (their support routes do not implement the convention)."""
    if _INCIDENT.get() is not True:
        return False
    from .analytic_supports import _r4_contexts_on
    return not _r4_contexts_on()


@contextmanager
def experimental_sector_endpoint_incidence():
    """Opt in to docs/SECTOR_ENDPOINT_INCIDENCE.md: a shared sector endpoint is closed for both neighbours.

    Default off: owner decision 2026-12-09 option A (stored window ends are read exactly) stays in force."""
    token = _INCIDENT.set(True)
    try:
        yield
    finally:
        _INCIDENT.reset(token)


@contextmanager
def sector_endpoint_incidence_suspended():
    """Run a classifier that does not implement the convention (the single-pair fallback) with the opt-in off."""
    token = _INCIDENT.set(None)
    try:
        yield
    finally:
        _INCIDENT.reset(token)


def endpoint_allowance():
    """Storage-rounding allowance (radians, exact rational) of a stored sector endpoint.

    A stored window end is the double nearest the intended boundary angle, not the real boundary. An exact event within
    this allowance of an open window end is incident to the closed end (the shared endpoint of adjacent sectors). The
    model tolerance enters only through the gate ``_gated`` (producer slack not reduced), never as a larger allowance."""
    return Fraction(ENDPOINT_ROUNDING_EPS, 2**52)


def _gated(tolerance, radius):
    return exact(tolerance)/max(exact(radius), 1) >= Fraction(_SLACK_GATE_EPS, 2**52)


class _IncidentWindow(RoundCylinder):
    """The round cylinder with each open window end widened by the endpoint allowance (rulings of a parallel plane)."""

    def window(self, engine):
        ends = super().window(engine)
        if self.closed:
            return ends
        lower, upper = ends
        allowance = endpoint_allowance()
        return lower - allowance, upper + allowance


def _widens(round_, tolerance):
    """Widening applies to a partial sweep that stays a partial turn after widening (no periodic copies)."""
    return (sector_endpoint_incidence_enabled() and _gated(tolerance, round_.r) and not round_.closed
            and abs(round_.sweep) + 2*endpoint_allowance() < exact(_TAU_FLOAT))


def start_edge_incident(plane, cylinder, tolerance):
    """Whether an exactly axial plane has a ruling within the allowance of the stored START edge of an open sweep
    (angular proof, not a distance bound: near tangency a small residual does not bound the angle). Refused rulings
    that are not established return False."""
    if not sector_endpoint_incidence_enabled():
        return False
    try:
        round_, n, c0, slope = _source(plane, cylinder)
        if slope or round_.closed or not _widens(round_, tolerance):
            return False
        rho2, y, x = round_.harmonic(n)
        view = object.__new__(_IncidentWindow)
        view.__dict__.update(round_.__dict__)
        allowance = endpoint_allowance()

        def near(engine):
            for event in _events(engine, view, rho2, y, x, c0):
                if event.hi - event.lo > allowance/4:
                    raise _Undecided("event width")
                if round_.start-allowance <= event.lo and event.hi <= round_.start+allowance:
                    return True
            return False

        return levels(near, LegacyPlaneCylinderRefusal("ruling_enclosure"))
    except RoundCylinderRefusal:
        return False


def _events(engine, cylinder, rho2, y, x, c):
    """Angle boxes of ``c + rho cos(t - phi) = 0`` lifted into the window (strictly inside or exactly on an end).

    A closed turn (``|sweep| == fl(2 pi)``) is the whole circle: each event is lifted once into ``[lower, upper)``,
    ``upper = lower + 2 pi`` being the same point as ``lower``."""
    if not rho2:
        return []
    disc = rho2-c*c
    if disc < 0:
        return []
    phi = _atan2(engine, y, engine.mul(x, engine.sqrt(cylinder.aa)))
    if disc == 0:
        principal = [phi if c < 0 else engine.add(phi, engine.pi())]
    else:
        alpha = _atan2(engine, engine.sqrt(disc), -c)
        principal = [engine.sub(phi, alpha), engine.add(phi, alpha)]
    tau = engine.mul(engine.pi(), 2)
    lower, upper = (engine.box(end) for end in cylinder.window(engine))
    rational = [end.lo for end in (lower, upper) if end.lo == end.hi]
    # A window end can be an exact event only at angle 0: an event at angle t makes exp(i t) a root of a nonzero
    # polynomial with algebraic coefficients (c + rho cos(t - phi) = 0, the coefficients of rho cos(t - phi) are
    # algebraic), so exp(i t) is algebraic, which for a nonzero rational t contradicts Lindemann-Weierstrass. At angle
    # 0 the event ``c + r x / |p1| = 0`` is decided exactly. (The irrational end of a closed turn is the rational end.)
    zero_root = (0 in rational and
                 ((c == 0 and x == 0) or (c*x < 0 and c*c*cylinder.pp == cylinder.r*cylinder.r*x*x)))
    result = []
    for angle in principal:
        first = floor(engine.div(engine.sub(lower, angle), tau).lo)
        last = ceil(engine.div(engine.sub(upper, angle), tau).hi)
        if last-first > 8:
            raise LegacyPlaneCylinderRefusal("event_lift_budget")
        at_zero, kept = False, []
        for turn in range(first, last+1):
            event = engine.add(angle, engine.mul(turn, tau))
            if event.hi < lower.lo or event.lo > upper.hi:
                continue
            if event.lo < lower.hi or event.hi > upper.lo:
                # A straddle at a window end is the exact root 0 or undecided. At the irrational end of a closed
                # turn the same test applies to the copy one turn back; each principal root claims 0 at most once.
                copy = event
                if cylinder.closed and upper.lo != upper.hi and event.hi > upper.lo:
                    copy = engine.sub(event, engine.sub(upper, lower))
                elif cylinder.closed and lower.lo != lower.hi and event.lo < lower.hi:
                    copy = engine.add(event, engine.sub(upper, lower))
                if zero_root and copy.lo <= 0 <= copy.hi:
                    at_zero = True
                    continue
                raise _Undecided("window end")
            kept.append(event)
        if at_zero and not any(event.lo <= 0 <= event.hi for event in kept):
            kept.append(Box(Fraction(0), Fraction(0)))
        result.extend(kept)
    if zero_root and sum(event.lo <= 0 <= event.hi for event in result) > 1:
        raise _Undecided("root at the window end")
    return result


def _height(engine, cylinder, n, slope, c0, angle):
    """Exact height box of the plane section at an angle box."""
    sine, cosine = _sincos(engine, angle)
    x, y = exact_dot(n, cylinder.p1), exact_dot(n, cylinder.w)
    s1 = engine.sqrt(cylinder.pp)
    s2 = engine.sqrt(cylinder.aa*cylinder.pp)
    value = engine.add(c0, engine.add(engine.div(engine.mul(cylinder.r*x, cosine), s1),
                                      engine.div(engine.mul(cylinder.r*y, sine), s2)))
    return engine.div(engine.neg(value), slope)


def _classify(box, lower, upper):
    if box.lo >= lower and box.hi <= upper:
        return True
    if box.hi < lower or box.lo > upper:
        return False
    raise _Undecided("height")


def _source(plane, cylinder):
    round_ = RoundCylinder(cylinder)
    n = exact_cross(exact_vector(plane.u_vector), exact_vector(plane.v_vector))
    if not any(n):
        raise LegacyPlaneCylinderRefusal("zero_plane_normal")
    c0 = exact_dot(n, _sub(round_.o, exact_vector(plane.origin)))
    slope = exact_dot(n, round_.a)
    return round_, n, c0, slope


def certify_parallel(plane, cylinder, segments, tolerance, check):
    """Certify legacy rulings of a plane parallel to the axis (exact determinant zero)."""
    round_, n, c0, slope = _source(plane, cylinder)
    if slope:
        raise LegacyPlaneCylinderRefusal("parallel_route_mismatch")
    tolerance = exact(tolerance)
    if _widens(round_, tolerance):
        incident = object.__new__(_IncidentWindow)
        incident.__dict__.update(round_.__dict__)
        round_ = incident
    rho2, y, x = round_.harmonic(n)
    width = tolerance/64

    def rulings(engine):
        check()
        ends = []
        for event in _events(engine, round_, rho2, y, x, c0):
            ends.append(tuple(round_.point(engine, event, h) for h in (Fraction(0), round_.height)))
        if any(box.width > width for end in ends for point in end for box in point):
            raise _Undecided("ruling width")
        return ends

    exact_rulings = levels(rulings, LegacyPlaneCylinderRefusal("ruling_enclosure"))
    # Distinct exact rulings have pairwise distinct end stations (distinct generators, height > 0), so the published
    # stations must be pairwise distinct: a shared endpoint would assert an incidence the exact result lacks.
    stations = [tuple(float(v) for v in end) for segment in segments for end in segment]
    if len(set(stations)) != len(stations):
        raise LegacyPlaneCylinderRefusal("published_rulings_collapse")
    if len(segments) != len(exact_rulings):
        raise LegacyPlaneCylinderRefusal("ruling_count", f"published {len(segments)}, exact {len(exact_rulings)}")
    limit = tolerance*tolerance
    near = [{k for k, ends in enumerate(exact_rulings)
             if all(_distance_squared(point, end) <= limit for point, end in zip(segment, ends, strict=True))}
            for segment in segments]
    # A perfect matching (at most two rulings): each published ruling within the bound of its own exact ruling.
    if not any(all(k in options for k, options in zip(order, near, strict=True))
               for order in permutations(range(len(segments)))):
        raise LegacyPlaneCylinderRefusal("ruling_correspondence")


_UNIT_ROUNDOFF = Fraction(1, 2**53)
_TAU_FLOAT = 2*3.141592653589793


def _published_arcs(events, carrier, route_bound, n, a, tolerance):
    """Whole-arc publication bounds of the legacy EllipticArc records (independent of the exact events).

    * Distance to the INTERSECTION, not to each support: a point within ``b`` of the plane and of the cylinder lies
      within ``b + 2 b / s`` of their intersection, ``s = |N.a| / (|N| |a|)`` (move from its foot on the cylinder
      along the axis, a ruling of the cylinder, until it meets the plane). Required ``3 b / s <= tolerance / 4``.
    * The cuts strictly advance in traversal order and each arc's float sweep has the same sign, so the published
      arcs advance once over the published cut range (no retrace).
    * Angle evaluation ``start + t sweep`` and each arc's rounded sweep (half an ulp of the difference) err relative
      to the angle magnitude, which the route bound's absolute event-angle allowance does not cover:
      ``speed * 4 u * (max |cut| + |sweep|) <= tolerance / 16``.
    """
    b = exact(route_bound)
    s2 = exact_dot(n, a)**2/(exact_dot(n, n)*exact_dot(a, a))
    if not 144*b*b <= tolerance*tolerance*s2:
        raise LegacyPlaneCylinderRefusal("route_bound_off_the_intersection")
    values = [exact(value) for value in events]
    direction = 1 if values[-1] >= values[0] else -1
    if any((y-x)*direction <= 0 for x, y in zip(values, values[1:])):
        raise LegacyPlaneCylinderRefusal("published_order")
    for fx, fy in zip(events, events[1:]):
        # The arc from cut x has float sweep fl(y - x): same sign as y - x and within half an ulp of it, so the
        # arcs advance once over the cut range; the end mismatch is inside the angle-rounding bound below.
        if (fy-fx)*direction <= 0:
            raise LegacyPlaneCylinderRefusal("published_arc_tiling")
    speed = sum(abs(exact(value)) for value in (*carrier.u_vector, *carrier.v_vector))
    magnitude = max(abs(value) for value in values)+abs(values[-1]-values[0])
    if not speed*4*_UNIT_ROUNDOFF*magnitude <= tolerance/16:
        raise LegacyPlaneCylinderRefusal("published_angle_rounding")


def _exact_fraction(value):
    return value if isinstance(value, Fraction) else exact(value)


class _ChartMap:
    """Exact angle of the plane-chart points: a published :class:`BezierQuadricCurve` of the fallback is a branch of
    the stored plane cut with the exact round cylinder over a chart interval of ``t``, so its exact source is an
    angle arc of the round support.

    A linear functional ``l`` of the space reads on the section ``X(t, h(t))`` (``h`` from the plane equation) as
    ``l(X) = const + K (P cos t + Q sin t / |a|)`` with ``K = r / |p1|`` and rational ``P = l.p1 - x l.a / s``,
    ``Q = l.w - y l.a / s`` (``s = N.a``, ``x = N.p1``, ``y = N.w``). For the chart coordinate this gives
    ``U(tau) = K (Pt cos t + Qt sin t / |a|) = R cos(t - psi)`` with ``U`` rational in the chart parameter, ``R^2``
    rational and ``psi = atan2(Qt, Pt |a|)``: the two points of chart ``tau`` are ``t = psi +- gamma``,
    ``gamma = atan2(sqrt(R^2 - U^2), U)`` in ``[0, pi]``, and the folds (``D = 0``) are ``gamma = 0`` and ``pi``.
    On the ruling coordinate the point ``psi + gamma`` has the larger ``s`` exactly when ``Qs Pt - Ps Qt > 0``
    (``s(psi + g) - s(psi - g) = 2 sin g (Qs Pt - Ps Qt) K^2 / (|a| R)``), and branch ``+1`` is the larger root
    ``(-B + sqrt D) / 2A`` (``A > 0``), so branch ``b`` is ``t = psi + b sign(Qs Pt - Ps Qt) gamma``.
    """

    def __init__(self, plane, cylinder, round_, n, c0, slope, support):
        from .plane_ruled import PlaneRuledSupport
        from .quadric_algebra import _fraction_cross
        if not isinstance(support, PlaneRuledSupport):
            raise LegacyPlaneCylinderRefusal("plane_chart_support")
        stored = {tuple(map(float, plane.u_vector)), tuple(map(float, plane.v_vector))}
        if (tuple(map(float, support.base)) != tuple(map(float, plane.origin))
                or {tuple(support.directrix_vector), tuple(support.ruling)} != stored
                or support.directrix_vector == support.ruling):
            raise LegacyPlaneCylinderRefusal("plane_chart_support", "the chart is not built on the stored plane")
        self.support = support
        w1, w2 = exact_vector(support.directrix_vector), exact_vector(support.ruling)
        nn = _fraction_cross(w1, w2)
        norm = exact_dot(nn, nn)
        lam1 = tuple(v/norm for v in _fraction_cross(w2, nn))
        lam2 = tuple(v/norm for v in _fraction_cross(nn, w1))
        self.round = round_
        rho2, y, x = round_.harmonic(n)
        del rho2

        def harmonic(lam):
            la = exact_dot(lam, round_.a)
            return exact_dot(lam, round_.p1)-x*la/slope, exact_dot(lam, round_.w)-y*la/slope, la

        pt, qt, lat = harmonic(lam1)
        ps, qs, _ = harmonic(lam2)
        self.k2 = round_.r*round_.r/round_.pp
        self.r2 = self.k2*(pt*pt+qt*qt/round_.aa)
        if not self.r2:
            raise LegacyPlaneCylinderRefusal("plane_chart_degenerate")
        side = qs*pt-ps*qt
        if not side:
            raise LegacyPlaneCylinderRefusal("plane_chart_degenerate")
        self.side = 1 if side > 0 else -1
        self.pt, self.qt = pt, qt
        self.ps, self.qs = ps, qs
        # U(tau) = tau length + t0 + lam1.base - (lam1.o - c0 lam1.a / s)
        self.shift = (_exact_fraction(Fraction(support.t0)) + exact_dot(lam1, exact_vector(support.base))
                      - exact_dot(lam1, round_.o)+c0*lat/slope)
        self.length = Fraction(support.length)

    def psi(self, engine):
        return _atan2(engine, self.qt, engine.mul(self.pt, engine.sqrt(self.round.aa)))

    def u(self, tau):
        return tau*self.length+self.shift

    def on_cap(self, branch, tau, x, y, c1):
        """Whether the regular chart point ``(branch, tau)`` lies exactly on the cap line ``x X + y Y = c1``.

        In ``X = K cos t``, ``Y = K sin t / |a|`` (``X^2 + |a|^2 Y^2 = K^2``) the chart point is on the line
        ``Pt X + Qt Y = U(tau)`` and the cap events on ``x X + y Y = c1`` (``c1 = -slope level - c0``, the height
        equation of :func:`_height`). Distinct lines meet in one rational point: it is the chart point when it is on
        the ellipse and on the branch's side of the chord midpoint ``M = U (Pt, Qt / aa) / (Pt^2 + Qt^2 / aa)`` (the
        ruling coordinate ``Ps X + Qs Y`` larger exactly on branch ``+1``). Equal lines: every chart point is on the cap.
        """
        u, pt, qt = self.u(tau), self.pt, self.qt
        det = pt*y-qt*x
        if not det:
            return pt*c1 == x*u and qt*c1 == y*u
        px, py = (u*y-qt*c1)/det, (pt*c1-x*u)/det
        aa = self.round.aa
        if px*px+aa*py*py != self.k2:
            return False
        norm = pt*pt+qt*qt/aa
        mx, my = u*pt/norm, u*qt/aa/norm
        side = self.ps*(px-mx)+self.qs*(py-my)
        return side != 0 and (side > 0) == (branch > 0)

    def gamma(self, engine, tau, fold):
        """``gamma`` of the chart point ``tau`` (a Fraction); at a fold end the exact fold nearer ``tau``."""
        u = self.u(tau)
        if fold:
            if not u:
                raise LegacyPlaneCylinderRefusal("plane_chart_fold_end")
            return ("fold", 0) if u > 0 else ("fold", 1)
        disc = self.r2-u*u
        if disc < 0:
            raise LegacyPlaneCylinderRefusal("plane_chart_end_off_the_section",
                                             "a chart end lies beyond the exact fold")
        if disc == 0:
            return ("fold", 0) if u > 0 else ("fold", 1)
        return _atan2(engine, engine.sqrt(disc), u)


def _height_class(engine, round_, n, slope, c0, angle):
    return _classify(_height(engine, round_, n, slope, c0, angle), round_.lower, round_.upper)


_FAR = Fraction(1, 8)


def _require_scale(radius, tolerance, extents):
    """Owner decision 45 ("refuse tiny, keep rest"): a material run whose own far points may lie within the tolerance
    is refused. Two points of one run at circular angle distance ``d > 1/8`` rad are at least ``2 r sin(1/16)`` apart
    horizontally, more than ``1.12 tolerance`` when ``r > 9 tolerance``; otherwise a run longer than ``1/8`` rad
    (``extents``: upper bounds of the runs' angular lengths) refuses. The R4 supported input range (decisions 46, 70,
    75) starts at ``r >= 8 tolerance``: radii from 8 to 9 tolerances are inside it and still refused here for such
    runs.
    """
    if radius <= 9*tolerance and any(extent > _FAR for extent in extents):
        raise LegacyPlaneCylinderRefusal("run_below_tolerance_scale",
                                         "a run's own far points may lie within the tolerance")


def _run_extents(widths, classes, cyclic):
    """Upper bounds of the angular lengths of the maximal material runs (``widths[i]``: upper bound of interval i)."""
    runs, current = [], None
    for width, material in zip(widths, classes, strict=True):
        if material:
            current = (current or 0)+width
        elif current is not None:
            runs.append(current)
            current = None
    if current is not None:
        if cyclic and runs and classes[0]:
            runs[0] += current
        else:
            runs.append(current)
    return runs


def _require_separation(engine, radius, tolerance, gaps):
    """Owner decision 42 (require separation): distinct exact features are farther apart than the tolerance.

    ``gaps``: the angular gaps (boxes, radians) between consecutive features of the section in cyclic angle order,
    the window seam included; a feature is a material run or an exact isolated point, widened by the exact angles of
    the published records attributed to it. Two points of the section at circular angle distance ``d <= pi`` are
    at least their horizontal chord ``2 r sin(d / 2)`` apart, and any two points of distinct features (or of one
    feature across its seam gap) are at circular distance at least the smallest gap they cross, so a horizontal
    chord ``2 r sin(min(g, pi) / 2) > tolerance`` for every gap separates them. A single feature crosses its own
    gap only when the gap is shorter than pi. The criterion is sufficient, not necessary (height is ignored): its
    failure is a typed refusal, never an acceptance.
    """
    pi = engine.pi()
    limit = tolerance*tolerance
    full = 4*radius*radius

    def chord2(angle, upper):
        if angle <= 0:
            return Fraction(0)
        if angle >= (pi.lo if upper else pi.hi):
            return full
        sine = _sincos(engine, engine.box(angle/2))[0]
        bound = sine.hi if upper else sine.lo
        return full*bound*bound if bound > 0 else Fraction(0)

    for gap in gaps:
        if len(gaps) == 1 and gap.lo >= pi.hi:
            continue
        if chord2(gap.lo, False) > limit:
            continue
        if chord2(gap.hi, True) <= limit:
            raise LegacyPlaneCylinderRefusal("features_not_separated",
                                             "distinct exact features (or published records) within the tolerance")
        raise _Undecided("separation")


def certify_plane_chart(plane, cylinder, result, tolerance, check):
    """Certify the plane-chart fallback records (:func:`plane_ruled_support.plane_ruled_cylinder_support`) against
    the exact round plane/cylinder section (owner decisions 27 B and 33; slice 1b).

    Exact structure: the window and cap events of the section (as for the elliptic route), the exact class of each
    interval between consecutive events and the exact on-patch verdict of each event. A closed turn is the whole
    circle (cyclic intervals, no window events).

    Published curves: each is a chart of one branch over ``[start, start + sweep]`` of the plane chart, its exact
    source an arc of angles (:class:`_ChartMap`; a fold end is the exact fold). Its distance to that arc is the
    fallback's own derived whole-curve bound (:func:`plane_ruled_support.curve_error_bound`, at most a quarter
    tolerance; a derived first-order bound with a factor-two margin, plane_ruled_support module docstring P3). The
    arcs, lifted into the window by their middles, are swept together with the exact events in angle order: inside
    a material interval exactly one arc covers each angle, inside a non-material one none, except at

    * a run end: a published arc end may fall short of or pass its exact event by at most ``tolerance / 2``
      (published end point to the exact event point), but no arc may bridge an exact gap or skip a run;
    * a junction of two arcs inside a run (a fold, or a chart split): their published end points are within
      ``tolerance / 2`` and every exact event between them has material on both sides.

    Published points are exactly the exact events on the patch with no adjacent material, each within
    ``tolerance / 2``. Distinct published records share an end point only at a junction. The tolerance bounds
    positional publication error only: the fallback's tolerance rules (the near-full-turn seam drop, a short piece
    published as a point) are accepted only where the exact topology agrees, else typed refusals.
    """
    from .branch_curves import BezierQuadricCurve
    from .plane_ruled_support import curve_error_bound
    from .quadric_algebra import QuadricSupport
    from .quadric_curves import IDENTITY
    import numpy as np

    round_, n, c0, slope = _source(plane, cylinder)
    if not slope:
        raise LegacyPlaneCylinderRefusal("plane_chart_route_mismatch")
    if abs(round_.sweep) > exact(_TAU_FLOAT):
        raise LegacyPlaneCylinderRefusal("window_over_full_turn")
    tolerance = exact(tolerance)
    quarter = float(tolerance)/4
    half2 = (tolerance/2)**2
    rho2, y, x = round_.harmonic(n)
    width = tolerance/64
    closed = round_.closed
    quadric = QuadricSupport.from_surface(cylinder)
    curves = list(result.curves)
    charts, ends, maps = [], [], {}
    for curve in curves:
        check()
        if (not isinstance(curve, BezierQuadricCurve) or curve.second != quadric
                or curve.transform != IDENTITY):
            raise LegacyPlaneCylinderRefusal("plane_chart_record", "not an untransformed chart of this pair")
        if curve.first not in maps:
            maps[curve.first] = _ChartMap(plane, cylinder, round_, n, c0, slope, curve.first)
        bound = curve_error_bound(curve.plan(), curve.first, curve, cylinder, with_ends=False)[0]
        if not bound <= quarter:
            raise LegacyPlaneCylinderRefusal("plane_chart_curve_bound", f"{bound!r} > {quarter!r}")
        chart_start = Fraction(curve.start)
        chart = (chart_start, chart_start+Fraction(curve.sweep))
        charts.append((maps[curve.first], curve.branch, chart, (curve._is_fold_end(0), curve._is_fold_end(1)),
                       (float(curve.start), float(curve.start+curve.sweep))))
        with np.errstate(all="ignore"):
            points = curve.evaluate(np.asarray((0., 1.)))
        if not np.all(np.isfinite(points)):
            raise LegacyPlaneCylinderRefusal("plane_chart_record", "non-finite end point")
        ends.append(tuple(tuple(float(v) for v in point) for point in points))
    published_points = [tuple(float(v) for v in point) for point in result.points]

    def near(published, enclosure):
        return _distance_squared(published, enclosure) <= half2

    def close(p, q):
        return sum((exact(a)-exact(b))**2 for a, b in zip(p, q, strict=True)) <= half2

    def attempt(engine):
        check()
        tau = engine.mul(engine.pi(), 2)
        lower, upper = (engine.box(end) for end in round_.window(engine))
        # -- exact structure, ascending angle in [lower, upper] (closed: [lower, upper), cyclic)
        tagged = [] if closed else [(lower, None), (upper, None)]
        for level in (round_.lower, round_.upper):
            if not rho2 and c0+slope*level == 0:
                continue
            tagged.extend((event, level) for event in _events(engine, round_, rho2, y, x, c0+slope*level))
        tagged.sort(key=lambda item: item[0].lo)
        events = []
        for angle, level in tagged:
            if events and angle.lo == angle.hi and events[-1][0] == angle:
                if events[-1][1] is None:
                    events[-1] = (angle, level)
                continue
            if events and angle.lo <= events[-1][0].hi:
                raise _Undecided("event overlap")
            events.append((angle, level))
        points = []
        for angle, level in events:
            h = engine.box(level) if level is not None else _height(engine, round_, n, slope, c0, angle)
            points.append(round_.point(engine, angle, h))
        if any(box.width > width for point in points for box in point):
            raise _Undecided("event width")
        on_patch = [True if level is not None else _height_class(engine, round_, n, slope, c0, angle)
                    for angle, level in events]
        classes = []                       # classes[i]: the interval after event i (closed: cyclic)
        for i, (a, _) in enumerate(events):
            if i+1 < len(events):
                middle = engine.box((a.hi+events[i+1][0].lo)/2)
            elif closed:
                middle = engine.div(engine.add(engine.add(a.hi, events[0][0].lo), tau), 2)
            else:
                break
            classes.append(_height_class(engine, round_, n, slope, c0, middle))
        if closed and not events:
            whole = _height_class(engine, round_, n, slope, c0, engine.box(round_.start))
            _require_scale(round_.r, tolerance, [tau.hi] if whole else [])
        else:
            widths = [(events[i+1][0].hi if i+1 < len(events) else events[0][0].hi+tau.hi)-a.lo
                      for i, (a, _) in enumerate(events[:len(classes)])]
            _require_scale(round_.r, tolerance, _run_extents(widths, classes, closed))

        def class_before(i):
            if i > 0:
                return classes[i-1]
            return classes[-1] if closed else False

        def class_after(i):
            return classes[i] if i < len(classes) else False

        # -- published arcs as exact angle intervals, lifted into the window by their middles. Every arc end carries
        # an identity key: a fold end is the exact fold ``psi + m pi``; a regular end is the exact chart point of
        # its branch at its exact chart value. Equal keys are the same exact point; distinct keys are ordered by
        # disjoint enclosures (or undecided).
        arcs = []
        psi = {}
        seam_zero = {}
        for j, (chart_map, branch, chart, folds, floats) in enumerate(charts):
            if chart_map not in psi:
                psi[chart_map] = chart_map.psi(engine)
                # psi is exactly 0 or pi when Qt = 0; a fold then sits exactly on the angle-0 seam of a closed turn
                seam_zero[chart_map] = (chart_map.qt == 0 and (round_.start == 0 if closed else
                                                               0 in (round_.start, round_.start+round_.sweep)))
            sign = branch*chart_map.side
            angles, keys = [], []
            for tau_, fold, value in zip(chart, folds, floats, strict=True):
                g = chart_map.gamma(engine, tau_, fold)
                if isinstance(g, tuple):
                    m = sign*g[1]
                    angles.append(engine.add(psi[chart_map], engine.mul(engine.pi(), m)))
                    keys.append(["fold", id(chart_map), m % 2, (m-m % 2)//2])
                else:
                    angles.append(engine.add(psi[chart_map], engine.mul(g, sign)))
                    keys.append(["cut", id(chart_map), branch, tau_, 0, value])
            if keys[0][:4] == keys[1][:4] and keys[0][0] == "fold":
                raise LegacyPlaneCylinderRefusal("plane_chart_record", "a chart from a fold to itself")
            if angles[0].hi < angles[1].lo:
                lo_end, hi_end = 0, 1
            elif angles[1].hi < angles[0].lo:
                lo_end, hi_end = 1, 0
            else:
                raise _Undecided("arc ends")
            middle = engine.div(engine.add(angles[0], angles[1]), 2)
            turn = floor(engine.div(engine.sub(middle, lower), tau).lo)
            for shift in (-turn, -turn-1, -turn+1):
                lifted = engine.add(middle, engine.mul(shift, tau))
                if lifted.lo >= lower.hi and lifted.hi <= upper.lo:
                    break
                if lifted.hi >= lower.lo and lifted.lo <= upper.hi:
                    raise _Undecided("arc middle at a window end")
            else:
                raise LegacyPlaneCylinderRefusal("published_outside_patch", "an arc lies outside the window")
            lifted_ends = [engine.add(angle, engine.mul(shift, tau)) for angle in angles]
            for key in keys:
                key[3 if key[0] == "fold" else 4] += shift
            arcs.append([lifted_ends[lo_end], lifted_ends[hi_end], keys[lo_end], keys[hi_end],
                         ends[j][lo_end], ends[j][hi_end], lo_end])

        def on_seam(key):
            """Whether a fold end is exactly the angle-0 start of a closed turn (psi exact, start 0)."""
            if key[0] != "fold":
                return None
            chart_map = next(c for c in maps.values() if id(c) == key[1])
            if not seam_zero[chart_map]:
                return None
            half_turns = key[2]+2*key[3]+(0 if chart_map.pt > 0 else 1)
            return half_turns//2 if half_turns % 2 == 0 else None

        # -- marks: (angle, order, key, kind, index); kinds 'S' / 'F' arc start / end, 'E' class-changing event
        depth = 0
        marks = []
        zero = Box(Fraction(0), Fraction(0))
        for j, (a, b, ka, kb, *_rest) in enumerate(arcs):
            turns_a, turns_b = on_seam(ka), on_seam(kb)
            if not closed:
                # A fold exactly at angle 0, a rational window end: the window event's own exact point.
                if turns_a == 0:
                    a, ka = zero, ["zero"]
                if turns_b == 0:
                    b, kb = zero, ["zero"]
            if closed:
                if turns_a is not None:                  # exactly on the seam: the start point itself
                    a, ka = zero, ["zero"]
                    depth += turns_a < 0
                elif a.hi < lower.lo:
                    a, ka = engine.add(a, tau), ka[:]
                    ka[3 if ka[0] == "fold" else 4] += 1
                    depth += 1
                elif a.lo < lower.hi:
                    raise _Undecided("arc end at the closed seam")
                if turns_b is not None:
                    b, kb = zero, ["zero"]
                    depth += turns_b > 0
                elif b.lo > upper.hi:
                    b, kb = engine.sub(b, tau), kb[:]
                    kb[3 if kb[0] == "fold" else 4] -= 1
                    depth += 1
                elif b.hi > upper.lo:
                    raise _Undecided("arc end at the closed seam")
            marks.append((a, 2, tuple(ka[:5]), "S", j))
            marks.append((b, 0, tuple(kb[:5]), "F", j))
        cut_ends = [(m[0], m[2]) for m in marks if m[2][0] == "cut"]
        for i, (angle, level) in enumerate(events):
            key = ("zero",) if angle.lo == angle.hi == 0 else None
            if key is None and level is not None:
                # A regular chart end exactly on this cap event (exact identity, same lift): one exact point.
                c1 = -slope*level-c0
                same = {k for box, k in cut_ends if box.lo <= angle.hi and angle.lo <= box.hi
                        and next(c for c in maps.values() if id(c) == k[1]).on_cap(k[2], k[3], x, y, c1)}
                if len(same) == 1:
                    key = same.pop()
            if class_before(i) != class_after(i):
                marks.append((angle, 1, key, "E", i))
            elif on_patch[i] and not class_before(i):
                marks.append((angle, 1, key, "I", i))         # an exact isolated point: no arc may cover it
        canonical = {}
        marks = [(canonical.setdefault(m[2], m[0]) if m[2] is not None else m[0], *m[1:]) for m in marks]
        marks.sort(key=lambda m: (m[0].lo, m[1]))
        for left, right in zip(marks, marks[1:]):
            if left[2] is not None and left[2] == right[2]:
                continue                   # the same exact point
            if not left[0].hi < right[0].lo:
                raise _Undecided("mark order")
        # -- sweep: every segment between consecutive marks has a class and a depth
        if closed and not events:
            current = whole
        elif closed:
            current = classes[-1]
        else:
            current = False
        junctions = set()
        gaps = []                          # (left mark, right mark, across the seam): no material, no record
        if closed and not marks and current:
            raise LegacyPlaneCylinderRefusal("published_gap", "a closed material section without records")

        def point_of(mark):
            kind, index = mark[3], mark[4]
            if kind == "S":
                return arcs[index][4]
            if kind == "F":
                return arcs[index][5]
            return None

        def matched(left, right):
            """Whether the published point of an arc end is within tolerance / 2 of the exact event point."""
            if left[3] == "E":
                return near(point_of(right), points[left[4]])
            return near(point_of(left), points[right[4]])

        def same_cut(left, right):
            """A chart split: two arcs of one branch cut at the same binary64 chart value (their exact ends differ
            only by the rounding of ``start + sweep``)."""
            kl = arcs[left[4]][2 if left[3] == "S" else 3]
            kr = arcs[right[4]][2 if right[3] == "S" else 3]
            return (left[4] != right[4] and kl[0] == kr[0] == "cut" and kl[1:3] == kr[1:3] and kl[4] == kr[4]
                    and kl[5] == kr[5] and close(point_of(left), point_of(right)))

        # Cyclic: the last segment runs back to the first mark (a single mark closes on itself: no pair to check).
        sequence = marks+[marks[0]] if closed and len(marks) > 1 else marks+[None] if closed else marks
        for position, mark in enumerate(sequence):
            if position == len(marks):
                break
            kind = mark[3]
            if kind == "E":
                current = class_after(mark[4])
            elif kind == "I":
                if depth:
                    raise LegacyPlaneCylinderRefusal("isolated_point", "an exact isolated point inside a record")
            elif kind == "S":
                depth += 1
            else:
                depth -= 1
            nxt = sequence[position+1] if position+1 < len(sequence) else None
            if (current, depth) == (False, 0) and (nxt is not None or closed):
                gaps.append((mark, nxt if nxt is not None else mark, nxt is None or position == len(marks)-1))
            if nxt is None:
                if (current, depth) not in ((True, 1), (False, 0)) if closed else (depth or current):
                    raise LegacyPlaneCylinderRefusal("published_outside_patch")
                break
            if mark[2] is not None and mark[2] == nxt[2]:
                # The same exact point: a junction of two different arcs inside material, or an arc end exactly on
                # its run's end event; nothing else.
                pair = (kind, nxt[3])
                if pair == ("F", "S") and mark[4] != nxt[4] and current and depth == 0:
                    junctions.add(frozenset(((kind, mark[4]), (nxt[3], nxt[4]))))
                elif not ((pair == ("F", "E") and current and depth == 0 and not class_after(nxt[4]))
                          or (pair == ("E", "S") and current and depth == 0)):
                    raise LegacyPlaneCylinderRefusal("published_junction", "a shared exact end outside material")
                continue
            pair = (kind, nxt[3])
            if (current, depth) in ((True, 1), (False, 0)):
                continue
            ok = False
            if current and depth == 0:
                ok = ((pair == ("F", "S") and same_cut(mark, nxt))
                      or (pair == ("F", "E") and not class_after(nxt[4]) and matched(mark, nxt))
                      or (pair == ("E", "S") and class_after(mark[4]) and matched(mark, nxt)))
                reason = "published_gap"
            elif current and depth == 2:
                ok = pair == ("S", "F") and same_cut(mark, nxt)
                reason = "published_overlap"
            elif not current and depth == 1:
                ok = ((pair == ("E", "F") and not class_after(mark[4]))
                      or (pair == ("S", "E") and class_after(nxt[4]))) and matched(mark, nxt)
                reason = "published_outside_patch"
            else:
                reason = "published_overlap" if depth > 1 else "published_outside_patch"
            if not ok:
                raise LegacyPlaneCylinderRefusal(reason, f"segment {pair} class {current} depth {depth}")
            if pair in (("F", "S"), ("S", "F")):
                junctions.add(frozenset(((kind, mark[4]), (nxt[3], nxt[4]))))
        if marks and not closed:
            gaps.append((marks[-1], marks[0], True))   # the window seam: outside the window there is no patch
        _require_separation(engine, round_.r, tolerance,
                            [Box(right[0].lo-left[0].hi+(tau.lo if wrap else 0),
                                 right[0].hi-left[0].lo+(tau.hi if wrap else 0)) for left, right, wrap in gaps])
        # -- isolated exact points
        isolated = [points[i] for i in range(len(events))
                    if on_patch[i] and not class_before(i) and not class_after(i)]
        # junction members as (curve, parameter end)
        lo_ends = [arc[6] for arc in arcs]
        named = {frozenset((j, lo_ends[j] if kind == "S" else 1-lo_ends[j]) for kind, j in pair)
                 for pair in junctions}
        return isolated, named

    isolated, junctions = levels(attempt, LegacyPlaneCylinderRefusal("plane_chart_isolation"))
    if len(published_points) != len(isolated) or len(set(published_points)) != len(published_points):
        raise LegacyPlaneCylinderRefusal("isolated_point",
                                         f"published {len(published_points)} points, exact {len(isolated)}")
    for exact_point in isolated:
        if sum(near(point, exact_point) for point in published_points) != 1:
            raise LegacyPlaneCylinderRefusal("isolated_point", "no one-to-one correspondence")
    for point in published_points:
        if sum(near(point, exact_point) for exact_point in isolated) != 1:
            raise LegacyPlaneCylinderRefusal("isolated_point", "no one-to-one correspondence")
    # Incidence: equal published end points only at junctions; points never on a curve end.
    stations = {}
    for j, (start_point, end_point) in enumerate(ends):
        if start_point == end_point:
            raise LegacyPlaneCylinderRefusal("published_incidence", "a curve with equal end points")
        for end, point in ((0, start_point), (1, end_point)):
            stations.setdefault(point, []).append((j, end))
    for point, owners in stations.items():
        if point in published_points:
            raise LegacyPlaneCylinderRefusal("published_incidence", "a point on a curve end")
        if len(owners) > 2:
            raise LegacyPlaneCylinderRefusal("published_incidence", "three records share an end point")
        if len(owners) == 2 and frozenset(owners) not in junctions:
            raise LegacyPlaneCylinderRefusal("published_incidence", "distinct records share an end point")


def certify_elliptic(plane, cylinder, events, cut_points, raw, inside, emitted, carrier, route_bound, tolerance,
                     check):
    """Certify the legacy elliptic records.

    ``events``: the legacy cut angles (floats, traversal order); ``cut_points``: their legacy points; ``raw[j]``: the
    r4 patch predicate's verdict at cut ``j`` (must equal the exact verdict for an event: consistency condition);
    ``inside[j]``: the published end points of the arc kept between cuts ``j`` and ``j + 1``, or None when the
    legacy dropped it; ``emitted[j]``: whether cut ``j`` was published as an isolated point; ``carrier``: the
    published EllipticArc carrier; ``route_bound``: its admitted ``elliptic_route_bound``.
    """
    round_, n, c0, slope = _source(plane, cylinder)
    if not slope:
        raise LegacyPlaneCylinderRefusal("elliptic_route_mismatch")
    tolerance = exact(tolerance)
    _published_arcs(events, carrier, route_bound, n, round_.a, tolerance)
    published_points = [tuple(point) for point, flag in zip(cut_points, emitted) if flag]
    if len(set(map(tuple, map(lambda p: tuple(float(v) for v in p), published_points)))) != len(published_points):
        raise LegacyPlaneCylinderRefusal("published_points_collapse")
    rho2, y, x = round_.harmonic(n)
    lower, upper = round_.lower, round_.upper
    width = tolerance/64

    def structure(engine):
        check()
        # A closed turn ends at start +- 2 pi exactly (the start point itself), not at the stored float sweep.
        end = (engine.add(round_.start, engine.mul(engine.pi(), 2 if round_.sweep > 0 else -2)) if round_.closed
               else engine.box(round_.start+round_.sweep))
        tagged = [(engine.box(round_.start), None), (end, None)]
        for level in (lower, upper):
            if not rho2 and c0+slope*level == 0:
                continue            # the whole section lies on this cap: no isolated events
            tagged.extend((event, level) for event in _events(engine, round_, rho2, y, x, c0+slope*level))
        tagged.sort(key=lambda item: round_.parameter(item[0]).lo)
        distinct = []
        for angle, level in tagged:
            if distinct and angle.lo == angle.hi and distinct[-1][0] == angle:
                if distinct[-1][1] is None:
                    distinct[-1] = (angle, level)
                continue
            if distinct and round_.parameter(angle).lo <= round_.parameter(distinct[-1][0]).hi:
                raise _Undecided("event overlap")
            distinct.append((angle, level))
        if round_.closed:
            # The end of a closed turn is its start point: same cap level, height and patch verdict.
            distinct[-1] = (distinct[-1][0], distinct[0][1])
        points = []
        for index, (angle, level) in enumerate(distinct):
            at = distinct[0][0] if round_.closed and index == len(distinct)-1 else angle
            h = engine.box(level) if level is not None else _height(engine, round_, n, slope, c0, at)
            points.append(round_.point(engine, angle, h))
        if any(box.width > width for point in points for box in point):
            raise _Undecided("event width")
        classes = []
        for (a, _), (b, _) in zip(distinct, distinct[1:]):
            middle = (a.hi+b.lo)/2 if round_.sweep > 0 else (a.lo+b.hi)/2
            classes.append(_classify(_height(engine, round_, n, slope, c0, Box(middle, middle)), lower, upper))
        on_patch = [True if level is not None
                    else _classify(_height(engine, round_, n, slope, c0, angle), lower, upper)
                    for angle, level in distinct]
        if round_.closed:
            on_patch[-1] = on_patch[0]
        return points, classes, on_patch, [angle for angle, _ in distinct]

    points, classes, on_patch, angles = levels(structure, LegacyPlaneCylinderRefusal("event_isolation"))
    limit = (tolerance/2)**2
    # Monotone correspondence: a cut either stands for the next exact event in traversal order or only
    # subdivides the current exact interval. Two distinct exact events close in space (the two ends of a closed
    # turn, a near-tangent pair) need two published cuts, and the interval between them is classified exactly.
    matched, cursor = [], 0
    for cut in cut_points:
        if cursor < len(points) and _distance_squared(cut, points[cursor]) <= limit:
            matched.append(cursor)
            cursor += 1
        else:
            matched.append(None)
    if [k for k in matched if k is not None] != list(range(len(points))):
        raise LegacyPlaneCylinderRefusal("event_correspondence",
                                         f"published {len(cut_points)} cuts, exact {len(points)} events")
    owner, current = [], -1
    for j in range(len(cut_points)-1):
        if matched[j] is not None:
            current = matched[j]
        owner.append(current)
    if len(inside) != len(owner):
        raise LegacyPlaneCylinderRefusal("published_interval_count")
    stations = {}
    for j, ends in enumerate(inside):
        for end, cut in zip(ends or (), (j, j+1)):
            stations.setdefault(tuple(float(v) for v in end), set()).add(cut)
    seam = {0, len(cut_points)-1}
    for cuts in stations.values():
        # A published station stands for one cut (one exact point); a closed turn's two ends are one point.
        if len(cuts) > 1 and not (round_.closed and cuts == seam):
            raise LegacyPlaneCylinderRefusal("published_incidence", "distinct cuts share a published end point")
    for j, (ends, k) in enumerate(zip(inside, owner, strict=True)):
        if not 0 <= k < len(classes) or (ends is not None) != classes[k]:
            raise LegacyPlaneCylinderRefusal("interval_classification")
        if ends is None:
            continue
        for end, cut in zip(ends, (j, j+1), strict=True):
            if matched[cut] is not None and _distance_squared(end, points[matched[cut]]) > limit:
                raise LegacyPlaneCylinderRefusal("arc_end_position")
    if round_.closed and sum(bool(emitted[j]) for j, k in enumerate(matched) if k in (0, len(points)-1)) > 1:
        raise LegacyPlaneCylinderRefusal("isolated_point", "both ends of a closed turn published as points")
    for j, k in enumerate(matched):
        check()
        if k is None:
            if emitted[j]:
                raise LegacyPlaneCylinderRefusal("point_at_subdivision")
            continue
        if bool(raw[j]) != on_patch[k]:
            raise LegacyPlaneCylinderRefusal("patch_verdict_disagrees")
        adjacent = (k > 0 and classes[k-1]) or (k < len(classes) and classes[k])
        if round_.closed and k in (0, len(points)-1):
            # The two ends of a closed turn are one point: its neighbours are the first and the last interval.
            adjacent = bool(classes) and (classes[0] or classes[-1])
        if bool(emitted[j]) != (on_patch[k] and not adjacent):
            raise LegacyPlaneCylinderRefusal("isolated_point")
    # -- owner decision 42: features (material runs widened by their published cut angles, isolated points) in
    # traversal distance from the start, then their cyclic gaps.
    sign = 1 if round_.sweep > 0 else -1

    def distance(box):
        lo, hi = sorted(((box.lo-round_.start)*sign, (box.hi-round_.start)*sign))
        return Box(lo, hi)

    features, run = [], None
    for k, material in enumerate(classes):
        if material:
            if run is None:
                run = [distance(angles[k]), None]
            run[1] = distance(angles[k+1])
            for j, owned in enumerate(owner):
                if owned == k and inside[j] is not None:
                    for cut in (events[j], events[j+1]):
                        d = exact(cut)
                        d = Box((d-round_.start)*sign, (d-round_.start)*sign)
                        run = [Box(min(run[0].lo, d.lo), min(run[0].hi, d.hi)),
                               Box(max(run[1].lo, d.lo), max(run[1].hi, d.hi))]
            continue
        if run is not None:
            features.append(run)
            run = None
    if run is not None:
        features.append(run)
    for k in range(len(points)):
        if round_.closed and k == len(points)-1:
            break                          # the start point again
        adjacent = (k > 0 and classes[k-1]) or (k < len(classes) and classes[k])
        if round_.closed and k == 0:
            adjacent = bool(classes) and (classes[0] or classes[-1])
        if on_patch[k] and not adjacent:
            features.append([distance(angles[k])]*2)
    features.sort(key=lambda feature: feature[0].lo)
    seam_material = round_.closed and bool(classes) and classes[0] and classes[-1]
    widths = [b.hi-a.lo for a, b in zip(map(distance, angles), map(distance, angles[1:]))]
    _require_scale(round_.r, tolerance, _run_extents(widths, classes, round_.closed))

    def separation(engine):
        check()
        tau = engine.mul(engine.pi(), 2)
        gaps = [Box(b[0].lo-a[1].hi, b[0].hi-a[1].lo) for a, b in zip(features, features[1:])]
        if features and not seam_material:
            gaps.append(Box(features[0][0].lo+tau.lo-features[-1][1].hi, features[0][0].hi+tau.hi-features[-1][1].lo))
        _require_separation(engine, round_.r, tolerance, gaps)

    levels(separation, LegacyPlaneCylinderRefusal("feature_separation"))
