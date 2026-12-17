"""The default route's answer where an R4 support certificate cannot confirm a tolerance contact (owner, 2026-12-17).

With both R4 contexts off, the pre-R4 record of a pair is published although its certificate refuses, in exactly these
cases, all of them ordinary joints whose stored doubles are one rounding away from the incidence they describe:

- the record is one contact (a point or a ruling), the exact supports have none, and the published contact lies within
  the model tolerance of both patches (a tangent plate, touching pipes, the node of equal pipes);
- the only defect found is at a window end that coincides with an event: a published end, or an uncovered piece, within
  the window's own angle rounding (``rounding_only``), and the tolerance covers that rounding allowance in space (the
  allowance times the larger radius). A tolerance finer than the stored angles can resolve, or a radius so large that
  their rounding exceeds it, keeps the refusal.
  Near a fold an angle rounding is of the order of its square root in space (1e-8 at unit scale), so such a record may
  exceed the tolerance by that much, as before R4;
- a descending full turn (owner decision 111).

Every other refusal stands, and with an R4 context on every refusal stands, as on main. The answer is not proved: code that reads a
certificate as a proof must call the certificate itself.
"""
from __future__ import annotations

import math

import numpy as np

from .r4_support_events import R4SupportRefusal

#: ``(reason, detail)`` of a certificate that found no exact contact for the one published.
_ONE_CONTACT = frozenset({("isolated_correspondence", "published 1, exact 0"), ("ruling_count", "published 1, exact 0"),
                          ("record_count", "published 1, exact 0")})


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


def _near(support, point, tolerance):
    """Whether ``point`` lies within ``tolerance`` of a stored plane, or of a stored cylinder patch."""
    from .surfaces import Cylinder
    offset = np.asarray(point, dtype=float)-np.asarray(support.origin, dtype=float)
    if not isinstance(support, Cylinder):
        return abs(float(offset @ np.asarray(support.normal))) <= tolerance
    axial = float(offset @ np.asarray(support.axis))
    low, high = sorted((0.0, float(support.height)))
    x = float(offset @ np.asarray(support.radial_direction))
    y = float(offset @ np.asarray(support.circumferential_direction))
    if not (abs(math.hypot(x, y)-support.radius) <= tolerance and low-tolerance <= axial <= high+tolerance):
        return False
    start, end = sorted((float(support.start_angle), float(support.start_angle+support.sweep_angle)))
    turn = 2*math.pi
    beyond = (math.atan2(y, x)-start) % turn             # from the window's start, in [0, turn)
    gap = max(0.0, min(beyond-(end-start), turn-beyond))
    return gap*support.radius <= tolerance


def _one_near_contact(first, second, result, tolerance):
    if result.curves or result.coincident or len(result.points)+len(result.segments) != 1:
        return False
    points = result.points or result.segments[0]
    return all(_near(support, point, tolerance) for support in (first, second) for point in points)


def _admitted(refusal, first, second, result, tolerance):
    reason = getattr(refusal, "reason", None)
    if reason == "descending_full_turn":
        return True
    if getattr(refusal, "rounding_only", False):
        angle = getattr(refusal, "rounding_angle", None)
        radius = max(float(getattr(support, "radius", 0.0)) for support in (first, second))
        return angle is not None and math.isfinite(radius) and float(angle)*radius <= tolerance
    return ((reason, getattr(refusal, "detail", None)) in _ONE_CONTACT
            and _one_near_contact(first, second, result, tolerance))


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
