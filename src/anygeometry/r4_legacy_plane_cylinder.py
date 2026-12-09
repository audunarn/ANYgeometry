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

from .exact_predicates import Box, exact, exact_cross, exact_dot, exact_vector
from .r4_round_cylinder import (RoundCylinder, RoundCylinderRefusal, _Undecided, _atan2, _sincos, _sub,
                                distance_squared as _distance_squared, levels)


class LegacyPlaneCylinderRefusal(RoundCylinderRefusal):
    """The legacy plane/cylinder records could not be certified against the exact stored supports."""

    subject = "plane/cylinder support certificate"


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
    # A window end can be an exact event only at angle 0: an event at angle t makes exp(i t) a root of a nonzero
    # polynomial with algebraic coefficients (c + rho cos(t - phi) = 0, the coefficients of rho cos(t - phi) are
    # algebraic), so exp(i t) is algebraic, which for a nonzero rational t contradicts Lindemann-Weierstrass. At angle
    # 0 the event ``c + r x / |p1| = 0`` is decided exactly.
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


def guard_plane_chart_route(cylinder):
    """The plane-chart fallback drops both seam planes when ``| |sweep| - 2 pi | <= 1e-12`` (plane_ruled_support.py);
    that joins a real seam gap unless the stored window is a closed turn (``|sweep| == fl(2 pi)``, the R4 full-turn
    convention). Refuse the other cases on the default route instead of publishing across the gap. The fallback's
    remaining decisions are certified by E6 slice 1b (owner decision 2026-12-09)."""
    import math
    sweep = abs(float(cylinder.sweep_angle))
    # R4 full-turn convention (periodic lift P = 2 pi / |sweep|, as in A5 and the seam modules): a stored sweep
    # equal to fl(2 pi) is the closed turn, so dropping its seam is no gap. Decision A (window ends read exactly)
    # concerns the end points of partial sweeps. Any other near-full sweep would bridge a real seam gap.
    if abs(sweep-math.tau) <= 1e-12 and sweep != math.tau:
        raise LegacyPlaneCylinderRefusal("plane_chart_seam_drop",
                                         "the stored angular window is not an exactly closed turn")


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

    points, classes, on_patch = levels(structure, LegacyPlaneCylinderRefusal("event_isolation"))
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
        if bool(raw[j]) != on_patch[k]:
            raise LegacyPlaneCylinderRefusal("patch_verdict_disagrees")
        adjacent = (k > 0 and classes[k-1]) or (k < len(classes) and classes[k])
        if bool(emitted[j]) != (on_patch[k] and not adjacent):
            raise LegacyPlaneCylinderRefusal("isolated_point")
