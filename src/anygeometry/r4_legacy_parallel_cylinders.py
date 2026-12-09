"""Certificate for parallel cylinder/cylinder support results on the default route (R4 inventory E6, slice 2).

Both default producers of an exactly parallel pair are checked against one exact verdict on the ROUND supports
(:mod:`r4_round_cylinder`): the legacy ``analytic_supports._parallel`` (frames not exactly orthonormal) and the r4
module ``r4_parallel_cylinders.parallel_cylinder_geometry`` (exactly orthonormal frames, where the round and the
literal stored support coincide). A published result that disagrees with the exact verdict refuses; this is also
the owner's consistency condition for decision B: an E6 verdict and an r4 module verdict on the same pair agree, or
the pair refuses.

Exact verdict. With ``d = o2 - o1``, ``z0 = d.a1 / a1.a1`` and the radial offset ``D = d - z0 a1``:

* ``D = 0`` (coaxial): coincident supports exactly when ``r1 = r2``; otherwise no intersection;
* otherwise the transverse circles meet when ``(r1 - r2)^2 <= D.D <= (r1 + r2)^2``, at the radial offsets
  ``q = w D +- sqrt(k / a1.a1) (a1 x D)`` from the first axis, ``w = (r1^2 - r2^2 + D.D) / (2 D.D)``,
  ``k = r1^2 / D.D - w^2`` (one generator when ``k = 0``);
* the common axial interval, in the first axis parameter, is the exact overlap of ``[0, h1]`` and
  ``[z0, z0 + lambda h2]`` (``a2 = lambda a1``): empty, one point, or a segment;
* a generator belongs to the result when its azimuth lies in both closed angular windows (decided by enclosure;
  an azimuth exactly at a window end of angle 0 is decided exactly).

Publication: same coincidence flag, same number and dimension of records, each record's ends within ``tolerance``
of its own exact generator ends (a perfect matching). The tolerance never decides existence, dimension or identity.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import permutations
from math import ceil, floor

from .exact_predicates import Box, exact, exact_cross, exact_dot, exact_vector
from .r4_round_cylinder import RoundCylinder, RoundCylinderRefusal, _Undecided, _atan2, distance_squared, levels


class ParallelCylinderCertificateRefusal(RoundCylinderRefusal):
    """A parallel cylinder pair's published support records disagree with, or cannot be proved against, the exact
    round verdict."""

    subject = "parallel cylinder support certificate"


def _scaled(vector, weight):
    return tuple(weight*x for x in vector)


def _plus(a, b):
    return tuple(x+y for x, y in zip(a, b, strict=True))


def _signed_root_sign(alpha, beta, g):
    """Exact sign of ``alpha + beta sqrt(g)`` (``g >= 0``)."""
    if not beta or not g:
        return (alpha > 0)-(alpha < 0)
    if not alpha:
        return (beta > 0)-(beta < 0)
    if (alpha > 0) == (beta > 0):
        return 1 if alpha > 0 else -1
    # Opposite signs: compare alpha^2 with beta^2 g.
    difference = alpha*alpha-beta*beta*g
    if not difference:
        return 0
    return (1 if alpha > 0 else -1) if difference > 0 else (1 if beta > 0 else -1)


def _rational_root(value):
    """``sqrt(value)`` when it is rational, else None."""
    from math import isqrt
    n, d = value.numerator, value.denominator
    rn, rd = isqrt(n), isqrt(d)
    return Fraction(rn, rd) if rn*rn == n and rd*rd == d else None


def _in_window(engine, cylinder, base, step, g):
    """Whether the azimuth of the radial offset ``base + sqrt(g) step`` lies in the closed stored window."""
    if cylinder.closed:
        return True                      # a closed turn (|sweep| == fl(2 pi)) is the whole circle
    y_sign = _signed_root_sign(exact_dot(base, cylinder.w), exact_dot(step, cylinder.w), g)
    x_sign = _signed_root_sign(exact_dot(base, cylinder.p1), exact_dot(step, cylinder.p1), g)
    lower, upper = sorted((cylinder.start, cylinder.start+cylinder.sweep))
    if y_sign == 0 and x_sign > 0 and 0 in (lower, upper):
        return True                      # azimuth exactly 0 = the window end 0; other lifts are irrational
    root = engine.sqrt(g)
    q = tuple(engine.add(b, engine.mul(root, s)) for b, s in zip(base, step, strict=True))
    y = engine.add(engine.add(engine.mul(q[0], cylinder.w[0]), engine.mul(q[1], cylinder.w[1])),
                   engine.mul(q[2], cylinder.w[2]))
    x = engine.add(engine.add(engine.mul(q[0], cylinder.p1[0]), engine.mul(q[1], cylinder.p1[1])),
                   engine.mul(q[2], cylinder.p1[2]))
    angle = _atan2(engine, y, engine.mul(x, engine.sqrt(cylinder.aa)))
    tau = engine.mul(engine.pi(), 2)
    first = floor(engine.div(engine.sub(lower, angle), tau).lo)
    last = ceil(engine.div(engine.sub(upper, angle), tau).hi)
    if last-first > 8:
        raise ParallelCylinderCertificateRefusal("azimuth_lift_budget")
    inside = False
    for turn in range(first, last+1):
        lifted = engine.add(angle, engine.mul(turn, tau))
        if lifted.hi < lower or lifted.lo > upper:
            continue
        if lifted.lo < lower or lifted.hi > upper:
            raise _Undecided("azimuth at a window end")
        inside = True
    return inside


def exact_parallel_verdict(first, second, tolerance, check):
    """``(coincident, records, generators)``: records are tuples of exact end enclosures (one for a point, two for a
    segment); generators are ``(radial offset enclosure from the first axis, (in first window, in second window))``
    for every transverse intersection over a common axial interval, admitted or not."""
    one, two = RoundCylinder(first), RoundCylinder(second)
    a1, aa = one.a, one.aa
    if any(exact_cross(a1, two.a)):
        raise ParallelCylinderCertificateRefusal("axes_not_parallel")
    d = tuple(y-x for x, y in zip(one.o, two.o, strict=True))
    z0 = exact_dot(d, a1)/aa
    offset = _plus(d, _scaled(a1, -z0))
    distance2 = exact_dot(offset, offset)
    r1, r2 = one.r, two.r
    if not distance2:
        return r1 == r2, (), ()
    if distance2 > (r1+r2)**2 or distance2 < (r1-r2)**2:
        return False, (), ()
    scale = exact_dot(two.a, a1)/aa
    low, high = max(one.lower, min(z0, z0+scale*two.height)), min(one.upper, max(z0, z0+scale*two.height))
    if low > high:
        return False, (), ()
    w = (r1*r1-r2*r2+distance2)/(2*distance2)
    k = r1*r1/distance2-w*w
    across = exact_cross(a1, offset)
    g = k/aa
    base_first = _scaled(offset, w)
    base_second = _plus(base_first, _scaled(offset, -1))
    heights = (low,) if low == high else (low, high)
    width = exact(tolerance)/64

    exact_root = _rational_root(g)

    def attempt(engine):
        check()
        records, generators = [], []
        for sign in ((1,) if not k else (-1, 1)):
            step = _scaled(across, sign)
            verdicts = (_in_window(engine, one, base_first, step, g), _in_window(engine, two, base_second, step, g))
            admitted = all(verdicts)
            root = Box(exact_root, exact_root) if exact_root is not None else engine.sqrt(g)
            radial = tuple(engine.add(b, engine.mul(root, s)) for b, s in zip(base_first, step, strict=True))
            generators.append((radial, verdicts))
            if not admitted:
                continue
            ends = []
            for h in heights:
                if exact_root is not None:
                    # Rational generator: exact ends (a zero tolerance can then still be met).
                    ends.append(tuple(Box(*(2*[o+h*a+b+exact_root*s]))
                                      for o, a, b, s in zip(one.o, a1, base_first, step, strict=True)))
                    continue
                root = engine.sqrt(g)
                ends.append(tuple(engine.add(o+h*a+b, engine.mul(root, s))
                                  for o, a, b, s in zip(one.o, a1, base_first, step, strict=True)))
            if any(box.width > width for end in ends for box in end):
                raise _Undecided("generator width")
            records.append(tuple(ends))
        if any(box.width > width for radial, _ in generators for box in radial):
            raise _Undecided("generator width")
        return tuple(records), tuple(generators)

    records, generators = levels(attempt, ParallelCylinderCertificateRefusal("generator_enclosure"))
    return False, records, generators


def _published_records(result):
    published = [tuple(tuple(point) for point in segment) for segment in result.segments]
    published += [(tuple(point),) for point in result.points]
    # Distinct exact records need distinct published records, and a segment needs two distinct ends: a matching of
    # slots alone would accept duplicates or a collapsed segment within the tolerance.
    # Distinct exact records have pairwise distinct stations (distinct generators or distinct heights), so every
    # published station must be distinct too: no shared endpoint may suggest an incidence the exact result lacks.
    stations = [point for item in published for point in item]
    if len(set(stations)) != len(stations):
        raise ParallelCylinderCertificateRefusal("published_records_collapse")
    return published


def certify_parallel_pair(first, second, result, tolerance, check, *, candidates=None):
    """Prove a published parallel-pair :class:`SupportIntersection` against the exact round verdict, or refuse.

    ``candidates``: the legacy producer's ``(middle point, (first patch verdict, second patch verdict))`` per
    generator it tested; each operand's r4 patch verdict must equal that operand's exact window verdict of its own
    generator (consistency condition)."""
    coincident, records, generators = exact_parallel_verdict(first, second, tolerance, check)
    if bool(result.coincident) != coincident:
        raise ParallelCylinderCertificateRefusal("coincidence", f"published {bool(result.coincident)}, exact {coincident}")
    published = _published_records(result)
    limit = exact(tolerance)**2
    if len(published) != len(records):
        raise ParallelCylinderCertificateRefusal("record_count", f"published {len(published)}, exact {len(records)}")
    near = [{k for k, ends in enumerate(records)
             if len(ends) == len(item) and any(
                 all(distance_squared(point, end) <= limit for point, end in zip(order, ends, strict=True))
                 for order in (item, item[::-1]))}
            for item in published]
    if not any(all(k in options for k, options in zip(order, near, strict=True))
               for order in permutations(range(len(published)))):
        raise ParallelCylinderCertificateRefusal("record_correspondence")
    if candidates:
        one = RoundCylinder(first)
        for middle, admitted in candidates:
            check()
            offset = tuple(exact(m)-o for m, o in zip(middle, one.o, strict=True))
            along = exact_dot(offset, one.a)/one.aa
            radial = tuple(x-along*a for x, a in zip(offset, one.a, strict=True))
            own = [flags for box, flags in generators if distance_squared(radial, box) <= limit]
            if len(own) != 1:
                raise ParallelCylinderCertificateRefusal("candidate_correspondence")
            if tuple(map(bool, admitted)) != own[0]:
                raise ParallelCylinderCertificateRefusal("patch_verdict_disagrees")
