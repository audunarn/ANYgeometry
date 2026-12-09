"""Certificate for the default (legacy) plane/cylinder support result (R4 inventory E6).

The legacy producer in :mod:`analytic_supports` decides with float roots, an angular merge band, a tolerance-slack
patch test and distance deduplication. Its published binary64 records are kept unchanged; this module proves them
against the exact intersection of the STORED supports, or raises a typed :class:`LegacyPlaneCylinderRefusal`.

Exact source (the R4 convention, as :mod:`r4_plane_cylinder`): the cylinder is the affine map
``o + r cos(t) e1 + r sin(t) e2 + h a`` of its stored doubles for ``t`` between ``start`` and ``start + sweep`` (both
read exactly) and ``h`` between 0 and ``height``; the plane is ``N . (x - p) = 0`` with ``N`` the exact cross product
of the stored plane vectors. Along the cylinder the plane reads ``c0 + c1 cos t + c2 sin t + slope h``.

Certificate (decision 13: the published output, not the exact curve, is enclosed):

* every finite angular event (window ends, cap roots; rulings in the parallel case) is enclosed by
  :func:`r4_support_events.lifted_harmonic_roots`, disjoint, and identified only by exact equality;
* every published event lies within ``delta`` of exactly one exact event, in order, with disjoint ``delta``
  neighbourhoods; a published event matched to none (the legacy periodic split) must lie strictly inside one
  exact interval: it subdivides a curve and changes no coverage;
* every published interval has the material classification of the exact interval containing it (exact heights at a
  rational interior station, :func:`r4_plane_cylinder._height_inside`); published isolated points are exactly the
  exact events on the patch with no adjacent material interval;
* positional bound: the published ellipse is within the admitted ``elliptic_route_bound`` (at most tolerance / 4)
  of both supports at every angle, and its ends are at most ``speed * delta = tolerance / 2`` beyond or short of
  the exact events; published rulings and their ends are within ``tolerance`` of the exact rulings.

The tolerance only bounds the positional error of published records; it never decides an event, an identity or a
classification.
"""
from __future__ import annotations

from fractions import Fraction

from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .r4_plane_cylinder import _angle, _height_inside
from .r4_support_events import R4SupportRefusal, lifted_harmonic_roots


class LegacyPlaneCylinderRefusal(R4SupportRefusal):
    """The legacy plane/cylinder records could not be certified against the exact stored supports."""

    def __init__(self, reason, detail=""):
        self.reason = reason
        super().__init__(f"plane/cylinder support certificate refused: {reason}" + (f" ({detail})" if detail else ""))


def _source(plane, cylinder):
    o = exact_vector(cylinder.origin)
    axis = exact_vector(cylinder.axis)
    r = exact(cylinder.radius)
    u, v = (tuple(r*value for value in exact_vector(vector))
            for vector in (cylinder.radial_direction, cylinder.circumferential_direction))
    n = exact_cross(exact_vector(plane.u_vector), exact_vector(plane.v_vector))
    if not any(n):
        raise LegacyPlaneCylinderRefusal("zero_plane_normal")
    relative = tuple(a-b for a, b in zip(o, exact_vector(plane.origin), strict=True))
    coefficients = tuple(exact_dot(n, vector) for vector in (relative, u, v, axis))
    return o, axis, u, v, coefficients


def _roots(coefficients, start, sweep, check):
    """Exact parameter boxes in [0, 1] of ``c0 + c1 cos + c2 sin`` on the stored window (empty when identically 0)."""
    c0, c1, c2 = coefficients
    if not (c0 or c1 or c2):
        return ()
    try:
        return tuple(lifted_harmonic_roots((c0, c1, c2, 0, 0), start, sweep, check))
    except R4SupportRefusal as error:
        if isinstance(error, LegacyPlaneCylinderRefusal):
            raise
        raise LegacyPlaneCylinderRefusal("event_isolation", str(error)) from None


def _l1(vector):
    return sum(abs(exact(value)) for value in vector)


def _distance_squared_bound(published, enclosure):
    """Upper bound of the squared distance from a published float point to any point of an exact box enclosure."""
    total = Fraction(0)
    for value, box in zip(published, enclosure, strict=True):
        value = exact(value)
        total += max(abs(value-box.lo), abs(value-box.hi))**2
    return total


def _sincos(engine, angle):
    """``(sin, cos)`` enclosures; a box straddling an odd multiple of pi/4 (where the engine's quadrant reduction is
    ambiguous at every level) is evaluated through the half angle."""
    try:
        return engine.sincos(angle)
    except _BudgetExhausted:
        sine, cosine = engine.sincos(engine.div(angle, 2))
        return (engine.mul(2, engine.mul(sine, cosine)),
                engine.sub(engine.mul(cosine, cosine), engine.mul(sine, sine)))


def _point(engine, data, angle):
    sine, cosine = _sincos(engine, angle)
    center, u, v = data
    return tuple(engine.add(o, engine.add(engine.mul(x, cosine), engine.mul(y, sine)))
                 for o, x, y in zip(center, u, v, strict=True))


def _ruling_ends(o, axis, u, v, height, start, sweep, root, width):
    """Exact enclosures of the ruling's ends at a root parameter box."""
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            angle = _angle(engine, start, sweep, root)
            ends = []
            for h in (Fraction(0), height):
                base = tuple(p+h*a for p, a in zip(o, axis, strict=True))
                ends.append(_point(engine, (base, u, v), angle))
            if all(box.width <= width for end in ends for box in end):
                return ends
        except _BudgetExhausted:
            continue
    raise LegacyPlaneCylinderRefusal("ruling_enclosure")


def certify_parallel(plane, cylinder, segments, tolerance, check):
    """Certify legacy rulings of a plane parallel to the axis (exact determinant zero)."""
    o, axis, u, v, (c0, c1, c2, slope) = _source(plane, cylinder)
    if slope:
        raise LegacyPlaneCylinderRefusal("parallel_route_mismatch")
    start, sweep, height = exact(cylinder.start_angle), exact(cylinder.sweep_angle), exact(cylinder.height)
    tolerance = exact(tolerance)
    roots = _roots((c0, c1, c2), start, sweep, check)
    rulings = [_ruling_ends(o, axis, u, v, height, start, sweep, root, tolerance/64) for root in roots]
    limit = tolerance*tolerance
    # Distinct exact rulings must be separated by more than twice the publication bound, or a published record
    # could stand for either (identity by proximity is not a proof).
    for i, first in enumerate(rulings):
        for second in rulings[i+1:]:
            gap = sum(min(abs(a.lo-b.hi), abs(a.hi-b.lo)) if (a.hi < b.lo or b.hi < a.lo) else Fraction(0)
                      for a, b in zip(first[0], second[0], strict=True))
            # L1 lower bound of the box separation; Euclidean >= L1 / sqrt(3) > L1 / 2.
            if gap <= 4*tolerance:
                raise LegacyPlaneCylinderRefusal("rulings_within_publication_bound")
    if len(segments) != len(rulings):
        raise LegacyPlaneCylinderRefusal("ruling_count", f"published {len(segments)}, exact {len(rulings)}")
    used = set()
    for segment in segments:
        check()
        matches = [k for k, ends in enumerate(rulings)
                   if all(_distance_squared_bound(point, end) <= limit
                          for point, end in zip(segment, ends, strict=True))]
        if len(matches) != 1 or matches[0] in used:
            raise LegacyPlaneCylinderRefusal("ruling_correspondence")
        used.add(matches[0])


def certify_elliptic(plane, cylinder, events, inside, emitted, ellipse, tolerance, check):
    """Certify the legacy elliptic records.

    ``events``: the legacy angular cuts in traversal order; ``inside[j]``: whether the legacy kept the arc between
    cuts ``j`` and ``j + 1``; ``emitted[k]``: whether cut ``k`` was published as an isolated point; ``ellipse``: the
    published carrier (its vectors give the speed bound).
    """
    o, axis, u, v, (c0, c1, c2, slope) = _source(plane, cylinder)
    if not slope:
        raise LegacyPlaneCylinderRefusal("elliptic_route_mismatch")
    start, sweep = exact(cylinder.start_angle), exact(cylinder.sweep_angle)
    lower, upper = sorted((Fraction(0), exact(cylinder.height)))
    tolerance = exact(tolerance)
    coeffs = (c0, c1, c2, slope)
    zero, one = Box(Fraction(0), Fraction(0)), Box(Fraction(1), Fraction(1))
    exact_events = [zero, one]
    for level in (lower, upper):
        exact_events.extend(_roots((c0+slope*level, c1, c2), start, sweep, check))
    # Identity only by exact equality of point enclosures; any other overlap is undecided.
    distinct = []
    for box in sorted(exact_events, key=lambda item: (item.lo, item.hi)):
        if distinct and box == distinct[-1] and box.lo == box.hi:
            continue
        if distinct and box.lo <= distinct[-1].hi:
            raise LegacyPlaneCylinderRefusal("exact_events_overlap")
        distinct.append(box)
    # Publication radius in the normalised parameter: speed * |sweep| * delta_s <= tolerance / 2.
    speed = _l1(ellipse.u_vector)+_l1(ellipse.v_vector)
    if not speed:
        raise LegacyPlaneCylinderRefusal("degenerate_carrier")
    delta = tolerance/(2*speed*abs(sweep))
    for a, b in zip(distinct, distinct[1:]):
        if a.hi+delta >= b.lo-delta:
            raise LegacyPlaneCylinderRefusal("events_within_publication_bound")
    published = [(exact(value)-start)/sweep for value in events]
    if any(b <= a for a, b in zip(published, published[1:])):
        raise LegacyPlaneCylinderRefusal("published_order")
    # Monotone correspondence: published cut -> exact event index, or None for a pure subdivision.
    matched, cursor = [], 0
    for value in published:
        while cursor < len(distinct) and distinct[cursor].hi+delta < value:
            cursor += 1
        if cursor < len(distinct) and distinct[cursor].lo-delta <= value:
            matched.append(cursor)
        else:
            matched.append(None)
    hits = [k for k in matched if k is not None]
    if hits != list(range(len(distinct))):
        raise LegacyPlaneCylinderRefusal("event_correspondence",
                                         f"published {len(events)} cuts, exact {len(distinct)} events")
    # Exact interval k lies between exact events k and k + 1; its class at a rational interior station.
    classes = []
    for a, b in zip(distinct, distinct[1:]):
        check()
        middle = (a.hi+b.lo)/2
        classes.append(_height_inside(coeffs, Box(middle, middle), start, sweep, lower, upper))
    owner, current = [], -1
    for j in range(len(published)-1):
        if matched[j] is not None:
            current = matched[j]
        owner.append(current)
    if len(inside) != len(owner):
        raise LegacyPlaneCylinderRefusal("published_interval_count")
    for flag, k in zip(inside, owner, strict=True):
        if k < 0 or k >= len(classes) or bool(flag) != classes[k]:
            raise LegacyPlaneCylinderRefusal("interval_classification")
    # Isolated contacts: an exact event on the finite patch with no adjacent material interval.
    for j, k in enumerate(matched):
        check()
        if k is None:
            if emitted[j]:
                raise LegacyPlaneCylinderRefusal("point_at_subdivision")
            continue
        adjacent = (k > 0 and classes[k-1]) or (k < len(classes) and classes[k])
        if adjacent:
            isolated = False
        elif 0 < k < len(distinct)-1:
            isolated = True             # a cap root: on a cap, inside the window by construction
        else:
            isolated = _height_inside(coeffs, distinct[k], start, sweep, lower, upper)
        if bool(emitted[j]) != isolated:
            raise LegacyPlaneCylinderRefusal("isolated_point")
