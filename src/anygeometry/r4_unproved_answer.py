"""The default route's answer where an R4 support certificate cannot confirm a tolerance contact (owner, 2026-12-17).

With both R4 contexts off, the pre-R4 record of a pair is published although its certificate refuses, in exactly these
cases, all of them ordinary joints whose stored doubles are one rounding away from the incidence they describe:

- the record is one contact (a point or a ruling), the exact supports have none (the certificate found none, or the
  exact parallel verdict is a gap within the tolerance), and the published contact lies within the tolerance of both
  stored patches, decided in exact arithmetic (``_near``): a tangent plate, touching pipes, the node of equal pipes;
- a descending full turn (owner decision 111).

A nonparallel record whose only defect lies at a window end within the angle rounding (a curve end at a fold ~1e-16 rad
beyond the stored window) is not admitted: such a record is not the exact answer of any pair with widened windows (it
leaves material of the other branch uncovered), so it still refuses (open owner question, 2026-12-17).

Every other refusal stands, and with an R4 context on every refusal stands, as on main. The answer is not proved: code
that reads a certificate as a proof must call the certificate itself.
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
                                   "nested cylinder gap reaches the pair tolerance"})
#: Relative error bound of the azimuth ``atan2`` of two correctly rounded coordinates and of its reduction against a
#: window of stored angles up to ``scale`` (a generous multiple of the double unit roundoff 2^-53).
_AZIMUTH_ULPS = 64


def contexts_on():
    """Whether an opt-in R4 context (angular patch or trim membership) is active."""
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled
    return bool(angular_patch_enabled() or trim_membership_enabled())


def seam_precondition_on():
    """Whether the batch planner keeps main's plane/cylinder seam precondition: with an R4 context on, or with the
    sector endpoint incidence opt-in (decisions 134, 137: the opt-in route is main's, unchanged). With every opt-in
    off there is no seam precondition, as before R4. The single-pair query never applies it."""
    from .r4_legacy_plane_cylinder import _INCIDENT
    return contexts_on() or _INCIDENT.get() is True


def _exact_vector(values):
    from .exact_predicates import exact
    return tuple(exact(float(value)) for value in values)


def _dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), Fraction(0))


def _at_least(value, factor, norm_squared):
    """Exactly ``value >= factor * sqrt(norm_squared)``."""
    if value >= 0 and factor <= 0:
        return True
    if value < 0 and factor >= 0:
        return False
    if value >= 0:
        return value*value >= factor*factor*norm_squared
    return value*value <= factor*factor*norm_squared


def _near(support, point, tolerance):
    """Whether ``point`` lies within ``tolerance`` of a stored plane, or of a stored cylinder patch.

    Distances to the plane, to the cylinder's axis and along it are exact. The azimuth against the angular window is a
    double ``atan2`` of the exactly computed, once-rounded frame coordinates; it is accepted only with a margin that
    bounds its rounding (``_AZIMUTH_ULPS``), so a point that is not within the tolerance is never accepted."""
    from .exact_predicates import exact
    from .surfaces import Cylinder
    if not all(math.isfinite(float(value)) for value in (*point, *support.origin, tolerance)):
        return False
    t = exact(float(tolerance))
    offset = tuple(p-o for p, o in zip(_exact_vector(point), _exact_vector(support.origin), strict=True))
    if not isinstance(support, Cylinder):
        normal = _exact_vector(support.normal)
        distance = _dot(offset, normal)
        return distance*distance <= t*t*_dot(normal, normal)
    axis = _exact_vector(support.axis)
    aa = _dot(axis, axis)
    radius, height = exact(float(support.radius)), exact(float(support.height))
    if aa == 0 or radius <= 0:
        return False
    along = _dot(offset, axis)
    squared = _dot(offset, offset)-along*along/aa         # squared distance from the axis line
    if squared > (radius+t)**2 or (radius > t and squared < (radius-t)**2):
        return False
    low, high = sorted((Fraction(0), height))
    if not (_at_least(along, low-t, aa) and _at_least(-along, -(high+t), aa)):
        return False
    start, sweep = float(support.start_angle), float(support.sweep_angle)
    if abs(sweep) >= 2*math.pi:
        return True
    x = float(_dot(offset, _exact_vector(support.radial_direction)))
    y = float(_dot(offset, _exact_vector(support.circumferential_direction)))
    begin, end = sorted((start, start+sweep))
    scale = max(1., abs(begin), abs(end))
    margin = _AZIMUTH_ULPS*2.**-53*scale
    turn = 2*math.pi
    beyond = (math.atan2(y, x)-begin) % turn             # from the window's start, in [0, turn)
    gap = max(0., min(beyond-(end-begin), turn-beyond))
    if gap == 0. and margin < min(beyond, end-begin-beyond):
        return True                                      # inside the window by more than the rounding
    return (gap+margin)*float(radius)*(1+2.**-50) <= float(t)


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
    strict = contexts_on()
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
        if strict or failed or contexts_on():
            raise
        result = main()
        if not _admitted(refusal, first, second, result, tolerance):
            raise
    from .runtime_diagnostics import _increment
    _increment("r4_unproved_main_answers")
    return result
