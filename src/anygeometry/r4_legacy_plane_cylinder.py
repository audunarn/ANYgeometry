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

from fractions import Fraction
from itertools import permutations
from math import ceil, floor

from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, _NotEvaluable, exact, exact_cross, exact_dot, exact_vector
from .r4_angular_patch import certified_support_patch_frame
from .r4_support_events import R4SupportRefusal


class LegacyPlaneCylinderRefusal(R4SupportRefusal):
    """The legacy plane/cylinder records could not be certified against the exact stored supports."""

    def __init__(self, reason, detail=""):
        self.reason = reason
        super().__init__(f"plane/cylinder support certificate refused: {reason}" + (f" ({detail})" if detail else ""))


class _Undecided(Exception):
    """Not decided at this canonical level."""


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


class RoundCylinder:
    """Exact round support of a stored Cylinder (axis line, radius; the frame fixes only the angle origin)."""

    def __init__(self, cylinder):
        try:
            certified_support_patch_frame(cylinder)
        except Exception as error:      # AngularPatchRefusal and malformed frames
            raise LegacyPlaneCylinderRefusal("uncertified_stored_frame", str(error)) from None
        self.o = exact_vector(cylinder.origin)
        self.a = exact_vector(cylinder.axis)
        self.aa = exact_dot(self.a, self.a)
        e1 = exact_vector(cylinder.radial_direction)
        self.p1 = tuple(x-exact_dot(e1, self.a)/self.aa*y for x, y in zip(e1, self.a, strict=True))
        self.pp = exact_dot(self.p1, self.p1)
        if not self.aa or not self.pp:
            raise LegacyPlaneCylinderRefusal("degenerate_stored_frame")
        self.w = exact_cross(self.a, self.p1)
        self.r = exact(cylinder.radius)
        if self.r <= 0:
            raise LegacyPlaneCylinderRefusal("nonpositive_radius")
        self.start, self.sweep = exact(cylinder.start_angle), exact(cylinder.sweep_angle)
        if not self.sweep:
            raise LegacyPlaneCylinderRefusal("zero_angular_span")
        self.lower, self.upper = sorted((Fraction(0), exact(cylinder.height)))
        self.height = exact(cylinder.height)

    def harmonic(self, n):
        """``(rho^2, y, x)`` of ``n . (X - o - h a) = rho cos(t - phi)``: ``phi = atan2(y, x |a|)`` (x, y rational)."""
        x, y = exact_dot(n, self.p1), exact_dot(n, self.w)
        return self.r*self.r*(x*x/self.pp+y*y/(self.aa*self.pp)), y, x

    def point(self, engine, angle, h):
        sine, cosine = _sincos(engine, angle)
        s1 = engine.sqrt(self.pp)
        s2 = engine.sqrt(self.aa*self.pp)
        cu, sv = engine.div(engine.mul(self.r, cosine), s1), engine.div(engine.mul(self.r, sine), s2)
        return tuple(engine.add(engine.add(o, engine.mul(h, a)), engine.add(engine.mul(cu, p), engine.mul(sv, q)))
                     for o, a, p, q in zip(self.o, self.a, self.p1, self.w, strict=True))

    def parameter(self, box):
        """Normalised window parameter box of an angle box."""
        lo, hi = sorted(((box.lo-self.start)/self.sweep, (box.hi-self.start)/self.sweep))
        return Box(lo, hi)


def _sincos(engine, angle):
    """``(sin, cos)``; a box on an odd multiple of pi/4 (ambiguous reduction at every level) via the half angle."""
    try:
        return engine.sincos(angle)
    except _BudgetExhausted:
        sine, cosine = engine.sincos(engine.div(angle, 2))
        return (engine.mul(2, engine.mul(sine, cosine)),
                engine.sub(engine.mul(cosine, cosine), engine.mul(sine, sine)))


def _atan2(engine, y, x):
    """atan2 on (-pi, pi], also across the negative x axis (there through the opposite vector, mod 2 pi)."""
    try:
        return engine.atan2(y, x)
    except _NotEvaluable:
        y, x = engine.box(y), engine.box(x)
        if x.hi < 0:
            return engine.add(engine.atan2(engine.neg(y), engine.neg(x)), engine.pi())
        raise


def _events(engine, cylinder, rho2, y, x, c):
    """Angle boxes of ``c + rho cos(t - phi) = 0`` lifted into the window (strictly inside or exactly on an end)."""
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
    lower, upper = sorted((cylinder.start, cylinder.start+cylinder.sweep))
    # A window end can be an exact event only at angle 0 (Lindemann-Weierstrass: cos and sin of a nonzero rational
    # are transcendental, the coefficients here are algebraic). There ``c + r x / |p1| = 0`` is decided exactly.
    zero_root = (0 in (lower, upper) and
                 ((c == 0 and x == 0) or (c*x < 0 and c*c*cylinder.pp == cylinder.r*cylinder.r*x*x)))
    result = []
    for angle in principal:
        first = floor(engine.div(engine.sub(lower, angle), tau).lo)
        last = ceil(engine.div(engine.sub(upper, angle), tau).hi)
        if last-first > 8:
            raise LegacyPlaneCylinderRefusal("event_lift_budget")
        for turn in range(first, last+1):
            event = engine.add(angle, engine.mul(turn, tau))
            if event.hi < lower or event.lo > upper:
                continue
            if event.lo < lower or event.hi > upper:
                if zero_root and event.lo <= 0 <= event.hi:
                    event = Box(Fraction(0), Fraction(0))
                else:
                    raise _Undecided("window end")
            result.append(event)
    if zero_root and sum(event.lo <= 0 <= event.hi for event in result) > 1:
        raise _Undecided("root at the window end")
    return result


def _distance_squared(published, enclosure):
    """Upper bound of the squared distance from a published float point to every point of an exact enclosure."""
    return sum(max(abs(exact(v)-box.lo), abs(exact(v)-box.hi))**2
               for v, box in zip(published, enclosure, strict=True))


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


def _levels(attempt, reason):
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            return attempt(engine)
        except (_Undecided, _BudgetExhausted):
            continue
    raise LegacyPlaneCylinderRefusal(reason)


def certify_parallel(plane, cylinder, segments, tolerance, check):
    """Certify legacy rulings of a plane parallel to the axis (exact determinant zero)."""
    round_, n, c0, slope = _source(plane, cylinder)
    if slope:
        raise LegacyPlaneCylinderRefusal("parallel_route_mismatch")
    tolerance = exact(tolerance)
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

    exact_rulings = _levels(rulings, "ruling_enclosure")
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


def certify_elliptic(plane, cylinder, cut_points, inside, emitted, tolerance, check):
    """Certify the legacy elliptic records.

    ``cut_points``: the legacy points of the angular cuts in traversal order; ``inside[j]``: the published end
    points of the arc kept between cuts ``j`` and ``j + 1``, or None when the legacy dropped it; ``emitted[j]``:
    whether cut ``j`` was published as an isolated point.
    """
    round_, n, c0, slope = _source(plane, cylinder)
    if not slope:
        raise LegacyPlaneCylinderRefusal("elliptic_route_mismatch")
    tolerance = exact(tolerance)
    rho2, y, x = round_.harmonic(n)
    lower, upper = round_.lower, round_.upper
    width = tolerance/64

    def structure(engine):
        check()
        tagged = [(engine.box(round_.start), None), (engine.box(round_.start+round_.sweep), None)]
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
        points = []
        for angle, level in distinct:
            h = engine.box(level) if level is not None else _height(engine, round_, n, slope, c0, angle)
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
        return points, classes, on_patch

    points, classes, on_patch = _levels(structure, "event_isolation")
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
    for j, (ends, k) in enumerate(zip(inside, owner, strict=True)):
        if not 0 <= k < len(classes) or (ends is not None) != classes[k]:
            raise LegacyPlaneCylinderRefusal("interval_classification")
        if ends is None:
            continue
        for end, cut in zip(ends, (j, j+1), strict=True):
            if matched[cut] is not None and _distance_squared(end, points[matched[cut]]) > limit:
                raise LegacyPlaneCylinderRefusal("arc_end_position")
    for j, k in enumerate(matched):
        check()
        if k is None:
            if emitted[j]:
                raise LegacyPlaneCylinderRefusal("point_at_subdivision")
            continue
        adjacent = (k > 0 and classes[k-1]) or (k < len(classes) and classes[k])
        if bool(emitted[j]) != (on_patch[k] and not adjacent):
            raise LegacyPlaneCylinderRefusal("isolated_point")
