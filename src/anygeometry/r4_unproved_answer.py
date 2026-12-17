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

Stated limit: the azimuth of a point against a cylinder window is a double ``atan2`` with a rounding margin of about
``1e-14 * max(1, |window ends|)`` radians; at a tolerance below that margin times the radius a contact at a window end is
refused (fail closed).
"""
from __future__ import annotations

import math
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
#: Relative error bound of the azimuth ``atan2`` of two correctly rounded coordinates and of its reduction against a
#: window of stored angles up to ``scale`` (a generous multiple of the double unit roundoff 2^-53).
_AZIMUTH_ULPS = 64


def opt_in_on():
    """Whether an opt-in is active: an R4 context (angular patch, trim membership) or sector endpoint incidence. With
    one on, the default route behaves as on main (every certificate refusal, main's seam precondition and input range);
    ``query_intersection`` suspends sector endpoint incidence (its single-pair classifier never applies the opt-in)."""
    from .r4_angular_patch import angular_patch_enabled
    from .r4_legacy_plane_cylinder import _INCIDENT
    from .r4_trim_membership import trim_membership_enabled
    return bool(angular_patch_enabled() or trim_membership_enabled() or _INCIDENT.get() is True)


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
    """An upper bound (exact rational) of the distance from ``point`` to the stored plane or cylinder patch, or None.

    Plane: the exact distance to the plane through the stored origin with the exact normal ``u x v``. Cylinder: the
    length of a path to the patch, radially to the cylinder, then along the axis into the height range, then around
    the circle into the angular window; radial and axial terms are exact with outward square-root bounds, the arc is a
    double ``atan2`` with the margin ``_AZIMUTH_ULPS``."""
    from .exact_predicates import exact
    from .surfaces import Cylinder
    if not all(math.isfinite(float(value)) for value in (*point, *support.origin)):
        return None
    offset = tuple(p-o for p, o in zip(_exact_vector(point), _exact_vector(support.origin), strict=True))
    if not isinstance(support, Cylinder):
        (ux, uy, uz), (vx, vy, vz) = _exact_vector(support.u_vector), _exact_vector(support.v_vector)
        normal = (uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx)
        norm_squared = _dot(normal, normal)
        if norm_squared == 0:
            return None
        along = _dot(offset, normal)
        return _sqrt_bounds(along*along/norm_squared)[1]
    axis = _exact_vector(support.axis)
    aa = _dot(axis, axis)
    radius, height = exact(float(support.radius)), exact(float(support.height))
    if aa == 0 or radius <= 0:
        return None
    along = _dot(offset, axis)
    rho_low, rho_high = _sqrt_bounds(max(Fraction(0), _dot(offset, offset)-along*along/aa))
    radial = max(rho_high-radius, radius-rho_low, Fraction(0))
    norm_low, norm_high = _sqrt_bounds(aa)
    z_low, z_high = (along/norm_high, along/norm_low) if along >= 0 else (along/norm_low, along/norm_high)
    low, high = sorted((Fraction(0), height))
    axial = max(low-z_low, z_high-high, Fraction(0))
    start, sweep = float(support.start_angle), float(support.sweep_angle)
    arc = Fraction(0)
    if abs(sweep) < 2*math.pi:
        x = float(_dot(offset, _exact_vector(support.radial_direction)))
        y = float(_dot(offset, _exact_vector(support.circumferential_direction)))
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        begin, end = sorted((start, start+sweep))
        margin = _AZIMUTH_ULPS*2.**-53*max(1., abs(begin), abs(end))
        turn = 2*math.pi
        beyond = (math.atan2(y, x)-begin) % turn         # from the window's start, in [0, turn)
        gap = max(0., min(beyond-(end-begin), turn-beyond))
        if not (gap == 0. and margin < min(beyond, end-begin-beyond)):
            arc = exact(gap+margin)*radius*(1+Fraction(1, 2**40))
    return radial+axial+arc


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
        if strict or failed or opt_in_on():
            raise
        result = main()
        if not _admitted(refusal, first, second, result, tolerance):
            raise
    from .runtime_diagnostics import _increment
    _increment("r4_unproved_main_answers")
    return result
