"""The default route's answer where an R4 support certificate cannot confirm a tolerance contact (owner, 2026-12-17).

With both R4 contexts off, the pre-R4 record of a pair is published although its certificate refuses, in exactly these
cases, all of them ordinary joints whose stored doubles are one rounding away from the incidence they describe:

- the record is one contact (a point or a ruling), the exact supports have none (the certificate found none, or the
  exact parallel verdict is a radial or axial gap within the tolerance), and every published point lies within the
  tolerance of both stored patches (``_near``, an upper bound of the distance in exact arithmetic): a tangent plate,
  touching pipes, the node of equal pipes;
- a descending full turn (owner decision 111).

A nonparallel record whose only defect lies at a window end within the angle rounding (a curve end at a fold ~1e-16 rad
beyond the stored window) is not admitted: such a record is not the exact answer of any pair with widened windows (it
leaves material of the other branch uncovered), so it still refuses (open owner question, 2026-12-17).

Every other refusal stands, and with an opt-in on (an R4 context, or sector endpoint incidence) every refusal stands, as
on main. The answer is not proved: code that reads a certificate as a proof must call the certificate itself.

Stated limit (fail closed): on a cylinder with a partial angular window the nearness bound uses libm cos/sin with an
allowance of about ``radius * 2^-51``; where the tolerance is below a few times that (for example radius 2^18 and
tolerance 1e-10), a contact that main answered may be refused.

"""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction

from .r4_support_events import R4SupportRefusal

#: ``(reason, detail)`` of a certificate that found no exact contact for the one published.
_ONE_CONTACT = frozenset({("isolated_correspondence", "published 1, exact 0"), ("ruling_count", "published 1, exact 0"),
                          ("record_count", "published 1, exact 0")})
#: Exact parallel verdicts that prove the supports apart by a gap within the tolerance (``r4_parallel_cylinders``).
_GAP_WITHIN_TOLERANCE = frozenset({"external cylinder gap reaches the pair tolerance",
                                   "nested cylinder gap reaches the pair tolerance",
                                   "axial cylinder gap reaches the pair tolerance"})
#: Bits of the outward square-root bounds in ``_sqrt_bounds``.
_SQRT_BITS = 128


def _r4_context_on():
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled
    return bool(angular_patch_enabled() or trim_membership_enabled())


def opt_in_on():
    """Whether an opt-in is active: an R4 context (angular patch, trim membership) or sector endpoint incidence. With
    one on, the default route behaves as on main (every certificate refusal, main's seam precondition and input range);
    ``query_intersection`` suspends sector endpoint incidence (its single-pair classifier never applies the opt-in)."""
    from .r4_angular_patch import angular_patch_enabled
    from .r4_legacy_plane_cylinder import _INCIDENT
    from .r4_trim_membership import trim_membership_enabled
    return bool(angular_patch_enabled() or trim_membership_enabled() or _INCIDENT.get() is True
                or _SECTOR_OPT_IN_SUSPENDED.get() is True)


#: Set while ``query_intersection`` runs with sector endpoint incidence suspended from an opted-in caller: the convention
#: is off for the single-pair classifier, but the opt-in still keeps main's refusals (``opt_in_on``).
_SECTOR_OPT_IN_SUSPENDED = ContextVar("anygeometry_sector_opt_in_suspended", default=None)


@contextmanager
def single_pair_scope():
    """Suspend sector endpoint incidence for the single-pair classifier, remembering an opt-in for ``opt_in_on``."""
    from .r4_legacy_plane_cylinder import _INCIDENT, sector_endpoint_incidence_suspended
    token = _SECTOR_OPT_IN_SUSPENDED.set(True if _SECTOR_OPT_IN_SUSPENDED.get() is True or _INCIDENT.get() is True
                                         else None)
    try:
        with sector_endpoint_incidence_suspended():
            yield
    finally:
        _SECTOR_OPT_IN_SUSPENDED.reset(token)


def _exact_vector(values):
    from .exact_predicates import exact
    return tuple(exact(float(value)) for value in values)


def _dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), Fraction(0))


def _sqrt_bounds(value):
    """``(lower, upper)`` rationals with ``lower <= sqrt(value) <= upper``, relative width about ``2^-_SQRT_BITS``."""
    if value <= 0:
        return Fraction(0), Fraction(0)
    numerator, denominator = value.numerator, value.denominator
    shift = max(0, _SQRT_BITS - (numerator*denominator).bit_length()//2)
    scaled = numerator*denominator << (2*shift)
    root = math.isqrt(scaled)
    scale = denominator << shift
    return Fraction(root, scale), Fraction(root if root*root == scaled else root+1, scale)


def _distance_bound(support, point):
    """An upper bound (exact rational) of the distance from ``point`` to the stored plane or round cylinder patch, or
    None.

    Plane: the exact distance to the plane through the stored origin with the exact normal ``u x v``.

    Cylinder: the round patch of the R4 certificates (radius ``r`` about the exact stored axis ``a``, the axial range
    ``h a`` for ``h`` between 0 and the height, the window measured in the exact frame ``e1``, ``e2``: ``e1`` the stored
    radial ``u`` made perpendicular to ``a`` and unit, ``e2 = a/|a| x e1``). The bound is the distance to one patch point
    plus two error terms. The point ``Q = o + r (c u + s v) + h a`` uses the stored ``u`` and ``v = fl(a x u)``, an
    angle ``theta`` in the stored window and ``c, s`` its libm cosine and sine; ``|X - Q|`` is exact with an outward
    square-root bound. The round point at the same ``theta`` and ``h`` differs from ``Q`` by at most
    ``r (|cos - c| |u| + |sin - s| |v|) + r (|u - e1| + |v - e2|)``, bounded by
    ``r (|u| |c| + |v| |s|) 2^-51`` plus a subnormal floor (libm within 2 ulps; zero at ``theta = 0``) and ``r K``
    with ``|u - e1| <= |u.a|/|a| + |u.u - 1| + (u.a)^2/(a.a)`` and
    ``|v - e2| <= |v - a x u| + |a.a - 1| |u| + |u - e1|`` (all exact rationals). Doubles only choose ``theta`` and
    ``h``: the bound holds for any choice."""
    from .exact_predicates import exact
    from .surfaces import Cylinder
    if not all(math.isfinite(float(value)) for value in (*point, *support.origin)):
        return None
    target = _exact_vector(point)
    origin = _exact_vector(support.origin)
    offset = tuple(p-o for p, o in zip(target, origin, strict=True))
    if not isinstance(support, Cylinder):
        (ux, uy, uz), (vx, vy, vz) = _exact_vector(support.u_vector), _exact_vector(support.v_vector)
        normal = (uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx)
        norm_squared = _dot(normal, normal)
        if norm_squared == 0:
            return None
        along = _dot(offset, normal)
        return _sqrt_bounds(along*along/norm_squared)[1]
    axis, radial = _exact_vector(support.axis), _exact_vector(support.radial_direction)
    circumferential = _exact_vector(support.circumferential_direction)
    aa = _dot(axis, axis)
    radius, height = exact(float(support.radius)), exact(float(support.height))
    if aa == 0 or radius <= 0 or not all(math.isfinite(float(x)) for x in (*circumferential, height)):
        return None
    # Choose the patch parameters (any choice gives a bound): the axial level exactly, clamped into the height range;
    # the angle in doubles from the offset made exactly perpendicular to the axis.
    along = _dot(offset, axis)/aa
    level = min(max(along, min(Fraction(0), height)), max(Fraction(0), height))
    across = tuple(d-along*a for d, a in zip(offset, axis, strict=True))
    x, y = float(_dot(across, radial)), float(_dot(across, circumferential))
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    start, sweep = float(support.start_angle), float(support.sweep_angle)
    theta = math.atan2(y, x)
    full = not abs(sweep) < 2*math.pi
    if full:
        # Any point of the full circle will do: a rational one (c^2 + s^2 = 1 exactly) needs no libm term. The direction
        # is scaled to at most 1 first (only the direction matters), so nothing below overflows.
        scale = max(abs(x), abs(y))
        if scale > 0:
            x, y = x/scale, y/scale
        r_xy = math.hypot(x, y)
        if not math.isfinite(r_xy):
            return None
        if r_xy == 0:
            c, s = Fraction(1), Fraction(0)
        else:
            # Half-angle of the direction or of its opposite (the denominator is at least r_xy: no overflow).
            sign = 1 if x >= 0 else -1
            half = exact((sign*y)/(r_xy+sign*x))
            c, s = sign*(1-half*half)/(1+half*half), sign*2*half/(1+half*half)
    else:
        low, high = sorted((exact(start), exact(start)+exact(sweep)))
        begin = float(low)
        turn = 2*math.pi
        theta = begin+(theta-begin) % turn
        if exact(theta) > high:
            past, before = theta-float(high), begin+turn-theta
            theta = float(high) if past <= before else begin
        while exact(theta) > high:
            theta = math.nextafter(theta, -math.inf)
        while exact(theta) < low:
            theta = math.nextafter(theta, math.inf)
        c, s = (Fraction(1), Fraction(0)) if theta == 0 else (exact(math.cos(theta)), exact(math.sin(theta)))
    patch = tuple(o+radius*(c*u+s*v)+level*a for o, u, v, a in zip(origin, radial, circumferential, axis, strict=True))
    gap = tuple(t-q for t, q in zip(target, patch, strict=True))
    distance = _sqrt_bounds(_dot(gap, gap))[1]
    u_norm, v_norm = _sqrt_bounds(_dot(radial, radial))[1], _sqrt_bounds(_dot(circumferential, circumferential))[1]
    a_low = _sqrt_bounds(aa)[0]
    ua = _dot(radial, axis)
    u_off = abs(ua)/a_low+abs(_dot(radial, radial)-1)+ua*ua/aa
    cross = (axis[1]*radial[2]-axis[2]*radial[1], axis[2]*radial[0]-axis[0]*radial[2],
             axis[0]*radial[1]-axis[1]*radial[0])
    v_drift = _sqrt_bounds(sum((w-z)**2 for w, z in zip(circumferential, cross, strict=True)))[1]
    v_off = v_drift+abs(aa-1)*u_norm+u_off
    # libm cos/sin within 2 ulps of the result (relative 2^-51, plus a subnormal floor); none at theta = 0 or on a full
    # circle (rational point).
    floor = Fraction(1, 2**1073)
    trig = 0 if full or theta == 0 else radius*(u_norm*(abs(c)/2**51+floor)+v_norm*(abs(s)/2**51+floor))
    return distance+trig+radius*(u_off+v_off)


def _near(support, point, tolerance):
    """Whether ``point`` lies within ``tolerance`` of the stored patch (decided on an upper bound of the distance)."""
    from .exact_predicates import exact
    if not math.isfinite(float(tolerance)):
        return False
    bound = _distance_bound(support, point)
    return bound is not None and bound <= exact(float(tolerance))


def _one_near_contact(first, second, result, tolerance):
    if result.curves or result.coincident or len(result.points)+len(result.segments) != 1:
        return False
    points = result.points or result.segments[0]
    if not result.points and tuple(map(float, points[0])) == tuple(map(float, points[-1])):
        return False                                    # a ruling of zero length is a collapsed record: refuse
    return all(_near(support, point, tolerance) for support in (first, second) for point in points)


def _admitted(refusal, first, second, result, tolerance):
    reason = getattr(refusal, "reason", None)
    if reason == "descending_full_turn":
        return True
    one_contact = ((reason, getattr(refusal, "detail", None)) in _ONE_CONTACT
                   or (type(refusal) is R4SupportRefusal and str(refusal) in _GAP_WITHIN_TOLERANCE))
    return one_contact and _one_near_contact(first, second, result, tolerance)


def proved_or_main(certify, main, check, first, second, tolerance):
    """``certify(check)``; where it refuses, the pre-R4 record ``main()`` in the cases stated above.

    An exception of the caller's ``check`` is the caller's: it is never taken for the certificate's refusal, whatever
    its type."""
    strict = opt_in_on()
    failed = []

    def tracked():
        try:
            return check()
        except BaseException:
            failed.append(True)
            raise
    try:
        return certify(tracked)
    except R4SupportRefusal as refusal:
        if failed:
            raise
        if getattr(refusal, "reason", None) == "descending_full_turn":
            # Main's own fallback (f239304): strict only under an R4 context, not under sector endpoint incidence.
            if _r4_context_on():
                raise
        elif strict or opt_in_on():
            raise
        result = main()
        if not _admitted(refusal, first, second, result, tolerance):
            raise
    from .runtime_diagnostics import _increment
    _increment("r4_unproved_main_answers")
    return result
