"""Analytic Plane/Cylinder support intersections and finite chart clipping.

This layer intersects the original supports. Face-material arrangements apply
their additional trim constraints separately. Polynomial roots define chart
events; midpoint evaluations classify intervals only after all events are
isolated. No display polyline defines the intersection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import numpy as np

from .analytic_roots import trigonometric_roots
from .errors import GeometryError
from .exact_curves import CylinderIntersectionCurve, EllipticArc, _node_angle_images
from .r4_angular_patch import angular_patch_contains, angular_patch_enabled, both_patch_candidates
from .r4_unproved_answer import proved_or_main
from .surfaces import Cylinder, Plane


@dataclass(frozen=True, slots=True)
class SupportIntersection:
    curves: tuple = ()
    segments: tuple = ()
    points: tuple = ()
    coincident: bool = False
    # Transient exact construction for clipping a finite cap to authored faces.
    cap_source: object = field(default=None, kw_only=True, compare=False, repr=False, metadata={"definition": False})


def _events(coefficients, cylinder, tolerance, cancellation_check):
    if not np.any(coefficients):
        # A coincident constraint contributes no isolated chart events.
        return ()
    return trigonometric_roots(coefficients, start=cylinder.start_angle,
                              sweep=cylinder.sweep_angle,
                              tolerance=min(tolerance, 4*np.finfo(float).eps),
                              cancellation_check=cancellation_check)


def _linear_events(center, cosine, sine, cylinder, tolerance, cancellation_check):
    return _events((center, cosine, sine, 0, 0), cylinder, tolerance, cancellation_check)


def _ordered(values, cylinder, tolerance):
    values = sorted(values, reverse=cylinder.sweep_angle < 0)
    result = []
    for value in values:
        if not result or abs(value-result[-1]) > tolerance:
            result.append(value)
    return result


#: Relative angular envelope inside which distinct chart events are one event: the same ``64 eps max(1, |angle|)``
#: that ``CylinderIntersectionCurve`` accepts as a transition landing on its chart end (rounding of the event roots).
_EVENT_ENVELOPE = 64*float(np.finfo(float).eps)


def _r4_contexts_on():
    """Whether an opt-in R4 context (angular patch or trim membership) is active (owner decision 111: with both
    off the legacy routes answer as on main where the R4 certificate supports, or certifies, main's answer)."""
    from .r4_trim_membership import trim_membership_enabled
    return bool(angular_patch_enabled() or trim_membership_enabled())


class EventMergeRefusal(GeometryError):
    """Owner decision 79: distinct angular chart events of a cylinder pair lie within the angular tolerance but
    farther apart than the rounding envelope. Merging them drops the cells between them (a near-double fold loses
    its whole loop, a cap or radial crossing moves a trim boundary), so the legacy support refuses instead."""


def _merged_events(values, cylinder, tolerance):
    """:func:`_ordered` for the cylinder/cylinder chart, certified: every merged group of distinct values spans at
    most the rounding envelope ``_EVENT_ENVELOPE max(1, |angle|)``, and the angular tolerance is at least twice that
    envelope (so the midpoint witness of the following interval lies beyond the merged group). Otherwise
    :class:`EventMergeRefusal`. Exactly equal values and rounding-level merges are kept as before (bit-identical).

    OPEN (owner decision pending; Codex folds reviews r1/r2): a merge INSIDE the envelope is not certified. Next to
    a fold or a cap the material it erases, adds or re-anchors is amplified (axial ~ sqrt(gap), ~1/slope): a fold
    swallowing a face's last piece at a 7.1e-15 rad gap loses 1.2e-4 of material at tolerance 1e-10, and a cap
    crossing merged into a face end moves the membership witness. Ordinary main-passing tests carry such merges
    (548 groups, 104 with a fold; slivers <= 1.2e-16 rad holding up to 7.4e-9 of material at tolerance 1e-10), so
    refusing them, or keeping the events, changes ordinary results."""
    ordered = sorted(values, reverse=cylinder.sweep_angle < 0)
    result = []
    for value in ordered:
        if result and abs(value-result[-1]) <= tolerance:
            if value != result[-1]:
                envelope = _EVENT_ENVELOPE*max(1., abs(value), abs(result[-1]))
                if abs(value-result[-1]) > envelope or tolerance < 2*envelope:
                    raise EventMergeRefusal(
                        f"cylinder/cylinder chart events {result[-1]!r} and {value!r} are distinct within the "
                        f"angular tolerance {tolerance!r}: merging them is not certified (owner decision 79)")
            continue
        result.append(value)
    return result


def _inside(cylinder, point, tolerance):
    return angular_patch_contains(cylinder, point, tolerance)


def _checker(cancellation_check):
    def check():
        if cancellation_check is not None and cancellation_check():
            raise GeometryError("plane/cylinder support certificate cancelled")
    return check


def plane_cylinder_support(plane, cylinder, *, tolerance=1e-10, cancellation_check=None, face_pair=None):
    """All exact intersections within a Cylinder's native finite rectangle."""
    if not isinstance(plane, Plane) or not isinstance(cylinder, Cylinder):
        raise GeometryError("analytic plane/cylinder intersection needs Plane and Cylinder")
    from .r4_support_events import admit_r4_inputs
    admit_r4_inputs((plane, cylinder), tolerance, what="plane/cylinder")      # decision 104; no-op with R4 off
    if angular_patch_enabled():
        from .r4_generated_event import axis_normal_source
        from .r4_plane_cylinder import plane_cylinder_geometry

        def check():
            if cancellation_check is not None and cancellation_check():
                raise GeometryError("R4 plane/cylinder event isolation cancelled")

        curves, segments, points = plane_cylinder_geometry(plane, cylinder, tolerance, check)
        return SupportIntersection(curves=curves, segments=segments, points=points,
                                   cap_source=axis_normal_source(plane,cylinder))
    normal = plane.normal
    e1, e2 = cylinder.radial_direction, cylinder.circumferential_direction
    center = float((cylinder.origin-plane.origin) @ normal)
    cosine, sine = cylinder.radius*float(e1 @ normal), cylinder.radius*float(e2 @ normal)
    axial = float(cylinder.axis @ normal)
    angle_tolerance = tolerance/max(cylinder.radius, 1.)
    # Route by the EXACT determinant of the stored doubles (the rounded normal's axial coefficient can be zero when
    # the stored plane is not parallel to the axis and nonzero when it is).
    from .plane_ruled import elliptic_route_bound, exact_parallel
    parallel = exact_parallel(plane, cylinder)
    if not parallel:
        admissible, route_bound = False, math.inf
        if axial != 0:
            with np.errstate(all="ignore"):
                c0 = cylinder.origin-center/axial*cylinder.axis
                u_vec = cylinder.radius*e1-cosine/axial*cylinder.axis
                v_vec = cylinder.radius*e2-sine/axial*cylinder.axis
            route_bound = elliptic_route_bound(plane, cylinder, c0, u_vec, v_vec, limit=.25*tolerance)
            admissible = route_bound <= .25*tolerance
        from .runtime_diagnostics import _increment
        if not admissible:
            from .plane_ruled_support import plane_ruled_cylinder_support
            from .r4_legacy_plane_cylinder import certify_plane_chart
            _increment("plane_cylinder_plane_chart_routes")
            result = plane_ruled_cylinder_support(plane, cylinder, tolerance=tolerance,
                                                  cancellation_check=cancellation_check, face_pair=face_pair)
            # R4 E6 slice 1b: the fallback's records are published unchanged only when proved (decision 33).
            def certify(check):
                certify_plane_chart(plane, cylinder, result, tolerance, check)
                return result
            return proved_or_main(certify, lambda: result, _checker(cancellation_check), plane, cylinder, tolerance)
        _increment("plane_cylinder_elliptic_routes")
    if parallel:
        # A Cylinder's orthonormal frame is part of its support definition.
        # Expanding a tangent into independently rounded sine/cosine coefficients
        # can give their exact-rational polynomial zero or two roots instead of
        # the single generator (depending only on the seam rotation). Preserve
        # the geometric tangency identity before forming that polynomial.
        from .r4_legacy_plane_cylinder import certify_parallel

        def rulings(segments):
            result = SupportIntersection(segments=tuple(segments))

            def certify(check):
                certify_parallel(plane, cylinder, segments, tolerance, check)
                return result
            return proved_or_main(certify, lambda: result, _checker(cancellation_check), plane, cylinder, tolerance)
        normal_length = float(np.linalg.norm(normal))
        if abs(center) == cylinder.radius * normal_length:
            start = cylinder.origin - center / float(normal @ normal) * normal
            segments = ()
            if _inside(cylinder, start, tolerance):
                end = start + cylinder.height * cylinder.axis
                segments = ((tuple(start), tuple(end)),)
            return rulings(segments)
        angles = _linear_events(center, cosine, sine, cylinder, angle_tolerance,
                                cancellation_check)
        segments = []
        for angle in angles:
            start = cylinder.origin+cylinder.radius*(math.cos(angle)*e1+math.sin(angle)*e2)
            end = start+cylinder.height*cylinder.axis
            if not any(np.linalg.norm(start-np.asarray(item[0])) <= tolerance for item in segments):
                segments.append((tuple(start), tuple(end)))
        return rulings(segments)
    ellipse = EllipticArc(
        cylinder.origin-center/axial*cylinder.axis,
        cylinder.radius*e1-cosine/axial*cylinder.axis,
        cylinder.radius*e2-sine/axial*cylinder.axis,
        cylinder.start_angle, cylinder.sweep_angle)
    events = [cylinder.start_angle, cylinder.start_angle+cylinder.sweep_angle]
    for height in (0., cylinder.height):
        events.extend(_linear_events(center+height*axial, cosine, sine, cylinder,
                                     angle_tolerance, cancellation_check))
    # Every returned edge has an open parameter interval with distinct ends.
    # A periodic seam is represented by two charts, even without another cut.
    if abs(abs(cylinder.sweep_angle)-math.tau) <= angle_tolerance:
        events.append(cylinder.start_angle+.5*cylinder.sweep_angle)
    events = _ordered(events, cylinder, angle_tolerance)
    curves, points, inside, emitted, cut_points, raw = [], [], [], [], [], []
    for start, end in zip(events, events[1:]):
        curve = EllipticArc(ellipse.center, ellipse.u_vector, ellipse.v_vector, start, end-start)
        kept = _inside(cylinder, curve.evaluate(.5), tolerance)
        inside.append((curve.evaluate(0.), curve.evaluate(1.)) if kept else None)
        if kept:
            curves.append(curve)
    for angle in events:
        point = ellipse.evaluate(min(1., max(0., (angle-cylinder.start_angle)/cylinder.sweep_angle)))
        cut_points.append(point)
        raw.append(_inside(cylinder, point, tolerance))
        kept = raw[-1] and not any(
            np.linalg.norm(point-curve.evaluate(t)) <= tolerance
            for curve in curves for t in (0., 1.))
        emitted.append(kept)
        if kept:
            points.append(tuple(point))
    # R4 E6: the records above are published unchanged only when proved against the exact stored supports.
    from .r4_legacy_plane_cylinder import certify_elliptic
    result = SupportIntersection(curves=tuple(curves), points=tuple(points))

    def certify(check):
        certify_elliptic(plane, cylinder, events, cut_points, raw, inside, emitted, ellipse, route_bound, tolerance,
                         check)
        return result
    return proved_or_main(certify, lambda: result, _checker(cancellation_check), plane, cylinder, tolerance)


def _quadratic_trig(center, cosine, sine, radius):
    return (float(center @ center+.5*(cosine @ cosine+sine @ sine)-radius**2),
            float(2*center @ cosine), float(2*center @ sine),
            float(.5*(cosine @ cosine-sine @ sine)), float(cosine @ sine))


def _plane_branch_events(first, second, normal, offset, tolerance, cancellation_check):
    """Both quadratic branches crossing an infinite plane."""
    e1, e2 = first.radial_direction, first.circumferential_direction
    denominator = float(normal @ first.axis)
    c0 = float(normal @ first.origin-offset)
    cc, cs = first.radius*float(normal @ e1), first.radius*float(normal @ e2)
    if denominator == 0:
        return _linear_events(c0, cc, cs, first, tolerance, cancellation_check)
    center = first.origin-c0/denominator*first.axis-second.origin
    cosine = first.radius*e1-cc/denominator*first.axis
    sine = first.radius*e2-cs/denominator*first.axis
    project = np.eye(3)-np.outer(second.axis, second.axis)
    return _events(_quadratic_trig(project @ center, project @ cosine, project @ sine,
                                  second.radius), first, tolerance, cancellation_check)


def _certified_nodes(first, second):
    """``{fold sign: node}`` of the exact double folds of two Cylinder supports (empty when none)."""
    from .exact_curves import _CylinderSupport, _double_nodes

    class _Pair:
        __slots__ = ("first", "second")

    pair = _Pair()
    pair.first, pair.second = _CylinderSupport.from_surface(first), _CylinderSupport.from_surface(second)
    return {node.sign: node for node in _double_nodes(pair)}


@dataclass(frozen=True)
class UndecidableContact:
    """Fold contacts of a Cylinder pair that are undecidable at stored precision (K6, F550 class).

    ``points``: the contact point of every undecidable fold (``exact_curves._fold_undecidable``) of both orders of the
    supports, each kept (no deduplication: every one is tested and, where required, witnessed).
    ``reaches``: per point, the bound-derived distance beyond which the stored branches and the double-contact
    geometry agree within tolerance (:func:`_order_contacts`).
    ``admitted``: whether the pair is inside the scale gates (:func:`undecidable_contact`). Inside them a face
    requires the witness only where a contact point lies in it or within ``_REACH_MARGIN`` reaches of its boundary
    curves (a conservative geometric test, not a proof); outside them, wherever a point is within ``near_radius``
    of both faces' boundary boxes.
    ``near_radius``: ``min(r1, r2) / 4``, the coarse radius used outside the gates.
    ``support``: when admitted, both folds are undecidable and the pair is well conditioned, the double-contact
    intersection as the two bisector-plane ellipses, certified to lie within ``tolerance |a1 x a2|`` of both
    cylinders (so within about ``tolerance`` of their intersection away from the contacts); otherwise None (no chart
    is offered: the pair stage refuses wherever a witness is required).
    """
    points: tuple
    reaches: tuple
    admitted: bool
    near_radius: float
    support: SupportIntersection | None


#: Conditioning of the mitre construction: the axes' common point is solved with 1 - (a1.a2)^2 = sin^2 of their
#: angle as denominator; admitted like the K3 node gate (sin^2 >= 2^-8, axes at least about 3.6 degrees apart).
_MITRE_CONDITION_LIMIT = 2.**-8


def _ellipse_cylinder_residual(ellipse, cylinder):
    """Upper bound of ``max_theta | |q(theta)| - r |`` for the ellipse against a cylinder (``q`` the offset from the
    axis): ``|q|^2 - r^2`` is the trigonometric polynomial ``k0 + k1 cos + k2 sin + k3 cos 2t + k4 sin 2t``, so its
    modulus is at most ``|k0| + hypot(k1, k2) + hypot(k3, k4)``; a 32 eps allowance of unprojected times projected
    lengths covers the float evaluation (projection included), and ``| |q| - r | <= | |q|^2 - r^2 | / r``."""
    axis = cylinder.axis
    project = lambda vector: vector-float(vector @ axis)*axis
    q0 = project(np.asarray(ellipse.center)-cylinder.origin)
    qu, qv = project(np.asarray(ellipse.u_vector)), project(np.asarray(ellipse.v_vector))
    r = float(cylinder.radius)
    uu, vv, uv = float(qu @ qu), float(qv @ qv), float(qu @ qv)
    k0 = float(q0 @ q0)+.5*(uu+vv)-r*r
    k1, k2 = 2*float(q0 @ qu), 2*float(q0 @ qv)
    k3, k4 = .5*(uu-vv), uv
    # The projection's rounding is relative to the UNPROJECTED vectors (projecting a long axial offset cancels), and
    # it enters the squared lengths multiplied by the projected ones: the allowance is 32 eps times the product of
    # the unprojected and the projected length sums (each >= the corresponding true sum within rounding).
    unprojected = (float(np.linalg.norm(np.asarray(ellipse.center)-cylinder.origin))
                   +float(np.linalg.norm(ellipse.u_vector))+float(np.linalg.norm(ellipse.v_vector))+r)
    projected = float(np.linalg.norm(q0))+math.sqrt(uu)+math.sqrt(vv)+r
    return (abs(k0)+math.hypot(k1, k2)+math.hypot(k3, k4)+32*np.finfo(float).eps*unprojected*projected)/r


def _mitre_ellipses(first, second):
    """The two bisector-plane ellipses of a (near) equal-radius mitre: centre at the midpoint of the axes' common
    perpendicular, minor semi-axis ``r1 (a1 x a2)/|a1 x a2|`` (through the two double points), major semi-axis in
    each plane with normal ``a1 -+ a2``, sized so the ellipse is the plane's section of the first cylinder."""
    o1, a1, o2, a2 = first.origin, first.axis, second.origin, second.axis
    radius = float(first.radius)
    cross = np.cross(a1, a2)
    minor = cross/float(np.linalg.norm(cross))
    w0 = o1-o2
    b, d, e = float(a1 @ a2), float(a1 @ w0), float(a2 @ w0)
    denominator = 1-b*b
    s, t = (b*e-d)/denominator, (e-b*d)/denominator
    centre = .5*((o1+s*a1)+(o2+t*a2))
    ellipses = []
    for normal in (a1-a2, a1+a2):
        normal = normal/float(np.linalg.norm(normal))
        major = np.cross(normal, minor)
        major = major/float(np.linalg.norm(major))
        length = radius/math.sqrt(1-float(major @ a1)**2)
        ellipses.append(EllipticArc(tuple(centre), tuple(length*major), tuple(radius*minor), 0., math.tau))
    return ellipses


def _order_contacts(first, second, tolerance):
    """``(undecided signs, [(point, reach)])`` for the supports in this order (the kernel's fold coefficients are
    formed in the first support's radial basis, so classification can depend on the order), or None.

    ``point``: the contact point of an undecidable fold, where ``n(theta)`` is extremal (theta* = phi or phi + pi,
    by the sign of the fold), on the first cylinder, at the axial position of the (double) root.
    ``reach``: a conservative distance from ``point`` beyond which the stored branches and the double-contact
    geometry agree within ``tolerance``, plus a bound on the error of ``point`` itself:
      * Near the contact the axial root is ``z = (-b + branch sqrt(D)) / (2a)`` with ``D = -4 F(+1) F(-1)``; the
        stored fold factor differs from the double-contact one by its gap ``e``, ``|e| <= B_s / (2m)``, and with
        the other factor ``|G| <= 2m``, ``sqrt(D)`` moves by at most ``(m / a) |e| / |x|`` at a half-angle offset
        ``|x|`` (``|sqrt(x^2 + e) - |x|| <= |e| / |x|`` for ``e >= -x^2``; inside a gap, ``|x| <= sqrt|e|``). That is
        within the tolerance for ``|psi| >= B_s / (a m tolerance)`` (and beyond the gap, ``2 sqrt(B_s) / m``).
      * A point of either geometry at azimuth offset ``psi`` is within ``r1 |psi| (1 + 1 / sqrt(a))`` of the contact
        (the radial travel plus the axial travel, slope at most ``r1 / sqrt(a)``).
      * The contact point's own float error: ``256 eps (L + r1 + r2) / a`` (L the largest origin coordinate;
        the axial solve divides by ``a = |w|^2``).

    Stated limit (owner decision 89): the contact point is solved in floats (``atan2``, the projection and the axial
    division above), and the ``256 eps (L + r1 + r2) / a`` term is an allowance, not a proved bound on that solve's
    error. A proved enclosure of the contact point (and so of the reach) is left to a later slice.
    """
    from .exact_curves import _CylinderSupport, _fold_coefficient_bound, _fold_undecidable
    supports = (_CylinderSupport.from_surface(first), _CylinderSupport.from_surface(second))
    undecided = _fold_undecidable(*supports)
    if not undecided:
        return None
    cross = np.cross(first.axis, second.axis)
    e1, e2 = first.radial_direction, first.circumferential_direction
    nc, ns = first.radius*float(e1 @ cross), first.radius*float(e2 @ cross)
    phi = math.atan2(ns, nc)
    project = np.eye(3)-np.outer(second.axis, second.axis)
    w = project @ first.axis
    a = float(w @ w)
    m = math.hypot(nc, ns)
    r1, r2 = float(first.radius), float(second.radius)
    largest = max(float(np.max(np.abs(first.origin))), float(np.max(np.abs(second.origin))))
    eps = float(np.finfo(float).eps)
    entries = []
    for sign, tau in sorted(undecided.items()):
        angle = phi if tau > 0 else phi+math.pi
        base = first.origin+r1*(math.cos(angle)*e1+math.sin(angle)*e2)
        q = project @ (base-second.origin)
        point = base-float(q @ w)/a*first.axis
        bound = float(_fold_coefficient_bound(*supports, sign))
        psi = max(bound/(a*m*tolerance), 2*math.sqrt(bound)/m)
        reach = r1*psi*(1+1/math.sqrt(a))+256*eps*(largest+r1+r2)/a
        entries.append((tuple(point), reach if math.isfinite(reach) and all(map(math.isfinite, point)) else math.inf))
    return undecided, entries


#: A contact point within this many reaches of a face's boundary curves requires that face's witness.
_REACH_MARGIN = 16
#: Scale gates of the K6 near test (owner decision 2026-11-19, option 1), relative to r = min(r1, r2).
_REACH_LIMIT = 1e-3
_COORDINATE_LIMIT = 1e6
_TOLERANCE_FLOOR = 1e-12


def _exact_at_most(value, factor, scale):
    """``value <= factor*scale`` decided exactly on the doubles (False when any of them is not finite)."""
    values = (float(value), float(factor), float(scale))
    if not all(math.isfinite(x) for x in values):
        return False
    return Fraction(values[0]) <= Fraction(values[1])*Fraction(values[2])


def _exact_axes(first, second):
    """``(|a1 x a2|^2, |a1|^2, |a2|^2)`` of the stored axis doubles, exact."""
    a, b = ([Fraction(float(x)) for x in cylinder.axis] for cylinder in (first, second))
    cross = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    return sum(x*x for x in cross), sum(x*x for x in a), sum(x*x for x in b)


def _sine_squared_at_least(first, second, limit):
    """``sin^2 = |a1 x a2|^2 / (|a1|^2 |a2|^2) >= limit`` of the stored axes, exact (Codex r9)."""
    cross2, first2, second2 = _exact_axes(first, second)
    return cross2 >= Fraction(float(limit))*first2*second2


#: The residual bound projects with the stored axis as a unit vector: admitted only when ``| |a|^2 - 1 | <= 2^-49``
#: exactly (eight ulps of 1; a normalised float axis is within a few), Codex r9.
_UNIT_AXIS_SLACK = Fraction(1, 2**49)

#: Upward allowance on the residual bound's final float evaluation (at most six correctly rounded operations on
#: non-negative terms: relative error below 2^-50).
_RESIDUAL_ROUNDING = Fraction(1, 2**48)


def _residual_admitted(residual, tolerance, magnitude, first, second):
    """Mitre admission of one residual bound (R4 E6 contract A slice 5, Codex r8 MEDIUM): main's float test
    ``residual <= tolerance |a1 x a2|``, and exactly ``residual (1 + 2^-48) <= tolerance sin`` with
    ``sin = |a1 x a2| / (|a1| |a2|)`` of the stored axes (the bound rounded up against the sine, not its float)."""
    if not residual <= tolerance*magnitude:
        return False
    values = (float(residual), float(tolerance))
    if not all(math.isfinite(x) and x >= 0 for x in values):
        return False
    cross2, first2, second2 = _exact_axes(first, second)
    if abs(first2-1) > _UNIT_AXIS_SLACK or abs(second2-1) > _UNIT_AXIS_SLACK:
        return False
    upper = Fraction(values[0])*(1+_RESIDUAL_ROUNDING)
    return upper*upper*first2*second2 <= Fraction(values[1])**2*cross2


def undecidable_contact(first, second, *, tolerance=1e-10):
    """:class:`UndecidableContact` of two Cylinder supports, or None when no fold is undecidable in either order of
    the supports (every ordinary pair: main's path, bit-identical), or when either order has an exact double fold
    (main's K3 path).

    Admission (scale gates, r = min(r1, r2)): every contact's reach is at most ``_REACH_LIMIT r``; every origin and
    contact coordinate is at most ``_COORDINATE_LIMIT r`` in modulus; ``tolerance >= _TOLERANCE_FLOOR r``. The mitre
    ellipses are offered only when admitted, some order classifies both folds undecidable, the axes are at least
    about 3.6 degrees apart and the residual certificate holds within ``tolerance |a1 x a2|``: the distance from a
    point within ``e`` of both cylinders to their intersection is at most ``e / sin`` of the angle between the
    surface normals, which is the axes' angle at the major vertices and smaller only toward the contacts.

    Owner decision 43 (R4 E6 slice 3d): where the exact pair is a near miss (no double fold, for example equal radii
    within one ulp, ``r2 = 1 + 2^-52``) the mitre is kept as a stated approximation: away from the contacts it lies
    within the certified residual of both cylinders; near a contact it crosses where the exact branches pass
    ``2 sqrt(r2^2 - r1^2)`` apart (4.2e-8 at one ulp), inside the contact's reach ball, where the pair stage requires a
    witness or refuses. An exactly nonparallel pair whose float cross product underflows refuses (exact routing)."""
    if not isinstance(first, Cylinder) or not isinstance(second, Cylinder):
        return None
    if angular_patch_enabled():
        # The source-bound support route owns the fold decision in this mode.
        from .r4_angular_patch import patch_frame_coordinates
        for surface in (first,second):
            patch_frame_coordinates(surface,surface.origin)
        return None
    cross = np.cross(first.axis, second.axis)
    magnitude = float(np.linalg.norm(cross))
    if magnitude == 0:
        # R4 E6 slice 3d (Codex E6 class review 11): route on the exact cross product. An exactly nonparallel pair whose
        # float cross norm underflows (a 2^-600 tilt) has folds K6 cannot classify at stored precision; reporting "no
        # undecidable fold" would skip its witness, so it refuses as the support route does.
        from .r4_parallel_cylinders import require_parallel_axes
        require_parallel_axes(first, second)
        return None
    orders = [_order_contacts(first, second, tolerance), _order_contacts(second, first, tolerance)]
    if not any(orders):
        return None
    # Codex K6 R4 M4: an exact double in either order is K3's (main's path), never moved onto the witness path.
    if _certified_nodes(first, second) or _certified_nodes(second, first):
        return None
    # R4 E6 contract A slice 5 (Codex high 3): one model. K6's discriminant reads the raw stored frame; the round model
    # the certificate proves against can have an exact double fold K6 does not see. Such a pair is never a near miss:
    # it takes main's path, where the certificate refuses node_identity. Owner decision 87 (Codex r8 high 1): the double
    # fold is decided from the exact pair data alone (``exact_double_folds``, the verdict's own count), so a verdict
    # that refuses at root isolation or a window check cannot hide one. A near miss (no double fold, decision 43) keeps
    # its mitre in both orders; when even the round model refuses, nothing proves a near miss and no mitre is offered.
    from .r4_legacy_nonparallel_cylinders import exact_double_folds
    from .r4_round_cylinder import RoundCylinderRefusal
    try:
        if exact_double_folds(first, second):
            return None
        near_miss = True
    except RoundCylinderRefusal:
        near_miss = False
    points, reaches = [], []
    for order in orders:
        if order is not None:
            for point, reach in order[1]:
                points.append(point)
                reaches.append(reach)
    radius = min(float(first.radius), float(second.radius))
    largest = max(float(np.max(np.abs(np.concatenate([first.origin, second.origin, *map(np.asarray, points)])))),
                  0.)
    # R4 E6 contract A slice 5 (Codex r8 MEDIUM, gates): each float comparison is kept and must also hold exactly
    # on the stored doubles, so the rounding of a product can refuse admission but never grant it.
    admitted = (all(reach <= _REACH_LIMIT*radius for reach in reaches)
                and largest <= _COORDINATE_LIMIT*radius and tolerance >= _TOLERANCE_FLOOR*radius
                and all(_exact_at_most(reach, _REACH_LIMIT, radius) for reach in reaches)
                and _exact_at_most(largest, _COORDINATE_LIMIT, radius)
                and _exact_at_most(-float(tolerance), -_TOLERANCE_FLOOR, radius))
    support = None
    if (admitted and near_miss and any(order is not None and len(order[0]) == 2 for order in orders)
            and magnitude*magnitude >= _MITRE_CONDITION_LIMIT
            and _sine_squared_at_least(first, second, _MITRE_CONDITION_LIMIT)):
        # Codex K6 R5 M1: built from a canonical order of the supports (the construction uses the first radius and
        # basis), so both face orders get the same ellipses and the same certificate decision.
        key = lambda cylinder: (float(cylinder.radius), *map(float, cylinder.origin), *map(float, cylinder.axis),
                                *map(float, cylinder.radial_direction))
        ellipses = _mitre_ellipses(*sorted((first, second), key=key))
        if all(_residual_admitted(_ellipse_cylinder_residual(ellipse, cylinder), tolerance, magnitude, first, second)
               for ellipse in ellipses for cylinder in (first, second)):
            support = SupportIntersection(curves=tuple(ellipses))
    return UndecidableContact(tuple(points), tuple(reaches), admitted, .25*radius, support)


def cylinder_cylinder_support(first, second, *, tolerance=1e-10, cancellation_check=None,
                              _missing_contacts=True):
    """All analytic nonparallel branches, or parallel generators/coincidence.

    Owner decision 187 (tripod mitres): where the nonparallel certificate refuses ``node_identity`` (and no opt-in is
    on), the record built and proved in the swapped order is published before the refusal stands
    (:func:`_certified_rescue`): its curves are then ``CylinderIntersectionCurve(second, first, ...)``, parameterised
    on the angle of ``second`` (the curve's ``first`` is this call's ``second``).

    Owner decision 207 (1): where the certificate refuses only because the record omits exact isolated contacts on the
    patches' window edges (two walls sharing one corner point), the record with those points added is proved by the
    same certificate and published. ``_missing_contacts=False`` (the batch, which has an older answer to try first)
    leaves that refusal standing."""
    return _cylinder_cylinder_support(first, second, tolerance, cancellation_check, "rescue", _missing_contacts)


def _cylinder_cylinder_support(first, second, tolerance, cancellation_check, mode, missing_contacts=False):
    """``mode``: ``"rescue"`` (the public route) or ``"certified"`` (the swapped retry of
    :func:`_certified_rescue`: on the nonparallel route only the certificate's own proof is published, never
    ``proved_or_main``'s unproved record, and no rescue is tried)."""
    if not isinstance(first, Cylinder) or not isinstance(second, Cylinder):
        raise GeometryError("analytic cylinder intersection needs two Cylinders")
    from .r4_support_events import admit_r4_inputs
    admit_r4_inputs((first, second), tolerance, what="cylinder/cylinder")    # decision 104; no-op with R4 off
    # every failure of the caller's callback (a raise, or a cancel), so the descending-turn fallback below never
    # mistakes the caller's exception for the producer's refusal (Codex R7)
    caller_failed = []

    def check():
        if cancellation_check is not None:
            try:
                # Codex tripod r2: the result's truth value is the caller's too (a raising ``__bool__``).
                cancelled = bool(cancellation_check())
            except BaseException:
                caller_failed.append(True)
                raise
            if cancelled:
                caller_failed.append(True)
                raise GeometryError("R4 cylinder/cylinder support intersection cancelled")

    if angular_patch_enabled():
        from .exact_predicates import exact_cross, exact_vector
        from .r4_parallel_cylinders import parallel_cylinder_geometry

        if any(exact_cross(exact_vector(first.axis),exact_vector(second.axis))):
            from .r4_native_cylinders import native_nonparallel_geometry
            return native_nonparallel_geometry(first,second,tolerance,check)
        return parallel_cylinder_geometry(first, second, tolerance, check)
    cross = np.cross(first.axis, second.axis)
    magnitude = float(np.linalg.norm(cross))
    if magnitude == 0:
        from .r4_angular_patch import certified_support_patch_frame
        from .r4_parallel_cylinders import (
            parallel_cylinder_geometry,
            refuse_separated_affine_pair,
            require_parallel_axes,
        )

        check()
        require_parallel_axes(first, second)
        frames = [certified_support_patch_frame(surface) for surface in (first, second)]
        # The frame holds basis columns and the inverse holds rows. Their
        # tuples agree for an orthonormal basis.
        # R4 E6 slice 2: both producers are proved against one exact round verdict (owner decision B and its
        # consistency condition), or the pair refuses.
        from .r4_legacy_parallel_cylinders import certify_parallel_pair
        if all(frame == inverse for frame, inverse in frames):
            # A7 (decision 111) kept, decision 112: with orthonormal frames the r4 producer's record (its order and
            # bits) is the default route pinned by tests/test_r4_parallel_cylinders.py; main's order is not restored.
            def certify(check):
                result = parallel_cylinder_geometry(first, second, tolerance, check)
                certify_parallel_pair(first, second, result, tolerance, check)
                return result
            return proved_or_main(certify, lambda: _parallel(first, second, tolerance), check, first,
                                  second, tolerance)
        candidates = []
        result = _parallel(first, second, tolerance, candidates)

        def certify(check):
            if result.segments or result.points or result.coincident:
                check()
                first_frame, second_frame = (frame for frame, _ in frames)
                refuse_separated_affine_pair(first, second, first_frame, second_frame)
            certify_parallel_pair(first, second, result, tolerance, check, candidates=candidates)
            return result
        return proved_or_main(certify, lambda: result, check, first, second, tolerance)
    # Owner decision 81 (Codex r5): the pair (a private read-only snapshot) and the tolerance (one exact double) are
    # read once, before the first call of the caller's check; the producer, the decision-72 repair and the
    # certificate all read these, so a callback that mutates the caller's objects changes nothing. The callback is
    # trusted to cancel (return true or raise), not to mutate.
    from .r4_legacy_nonparallel_cylinders import _snapshot
    first, second, tolerance = _snapshot(first), _snapshot(second), float(tolerance)
    cross = np.cross(first.axis, second.axis)
    e1, e2 = first.radial_direction, first.circumferential_direction
    # D/4 = |a1 x a2|^2*r2^2 - ((base-o2).(a1 x a2))^2.
    n0 = float((first.origin-second.origin) @ cross)
    nc, ns = first.radius*float(e1 @ cross), first.radius*float(e2 @ cross)
    angle_tolerance = tolerance/max(first.radius, second.radius, 1.)
    transition = []
    nodes = _certified_nodes(first, second)
    for sign in (-1, 1):
        if sign in nodes:
            # Certified exact double fold (tangent contact node): one event at the node angle, not the
            # float roots of a double root (off by up to sqrt(eps), split in two, or missing).
            transition.extend(_node_angle_images(nodes[sign].angle, first.start_angle, first.sweep_angle))
            continue
        transition.extend(_linear_events(n0-sign*magnitude*second.radius, nc, ns,
                                         first, angle_tolerance, cancellation_check))
    events = [first.start_angle, first.start_angle+first.sweep_angle,
              first.start_angle+.5*first.sweep_angle, *transition]
    for owner in (first, second):
        for height in (0., owner.height):
            point = owner.origin+height*owner.axis
            events.extend(_plane_branch_events(first, second, owner.axis,
                                               float(owner.axis @ point), angle_tolerance,
                                               cancellation_check))
    # Second-cylinder seam and finite angular boundaries are radial planes.
    for angle in (second.start_angle, second.start_angle+second.sweep_angle):
        radial = math.cos(angle)*second.radial_direction+math.sin(angle)*second.circumferential_direction
        normal = np.cross(second.axis, radial)
        events.extend(_plane_branch_events(first, second, normal, float(normal @ second.origin),
                                           angle_tolerance, cancellation_check))
    def records(events, transition):
        events = _merged_events(events, first, angle_tolerance)
        curves, points = [], []
        for start, end in zip(events, events[1:]):
            angle = .5*(start+end)
            if abs(n0+nc*math.cos(angle)+ns*math.sin(angle)) > magnitude*second.radius:
                continue
            def regular(at):
                # Simple transitions need a square chart; a double contact has
                # a finite one-sided derivative in the linear angular chart.
                return any(abs(at-item) <= angle_tolerance for item in transition) and abs(-nc*math.sin(at)+ns*math.cos(at)) > angle_tolerance
            left, right = regular(start), regular(end)
            mode = "both_sine" if left and right else "left_square" if left else "right_square" if right else "linear"
            for branch in (-1, 1):
                curve = CylinderIntersectionCurve(first, second, start, end-start, branch, mode)
                point = curve.evaluate(.5)
                if both_patch_candidates(_inside, first, second, point, tolerance):
                    curves.append(curve)
        for angle in transition:
            base = first.origin+first.radius*(math.cos(angle)*e1+math.sin(angle)*e2)
            project = np.eye(3)-np.outer(second.axis, second.axis)
            q, w = project @ (base-second.origin), project @ first.axis
            point = base-float(q @ w)/float(w @ w)*first.axis
            if both_patch_candidates(_inside, first, second, point, tolerance) and not any(
                np.linalg.norm(point-curve.evaluate(t)) <= tolerance
                for curve in curves for t in (0., 1.)):
                points.append(tuple(point))
        return SupportIntersection(curves=tuple(curves), points=tuple(points))

    # R4 E6 slice 3b: the records are proved against the exact verdict of the round supports (owner decision B), or
    # the pair refuses (NonparallelCylinderCertificateRefusal).
    from .r4_legacy_nonparallel_cylinders import certified_support
    # Owner decision 72 (a stated changed result): a refused record is repaired once from the exact events the float
    # event list misses; owner decision 76: the proved record is what is published.
    # Owner decision 111 (C5) and the owner on 2026-12-17: with both R4 contexts off the record is published as built in
    # the few cases ``r4_unproved_answer`` states; every other refusal stands.
    from .r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
    if mode == "certified":
        return certified_support(first, second, records, events, transition, tolerance, angle_tolerance, check, nodes)
    try:
        return proved_or_main(
            lambda check: certified_support(first, second, records, events, transition, tolerance, angle_tolerance,
                                            check, nodes),
            lambda: records(events, transition), check, first, second, tolerance)
    except NonparallelCylinderCertificateRefusal as refusal:
        from .r4_unproved_answer import opt_in_on
        # With an opt-in on, every certificate refusal stands (``opt_in_on``; Codex r1 MEDIUM).
        if caller_failed or opt_in_on():
            raise
        if missing_contacts and refusal.reason == "isolated_correspondence":
            from .r4_legacy_nonparallel_cylinders import certified_missing_contacts
            result = certified_missing_contacts(first, second, lambda: records(events, transition), tolerance, check,
                                                nodes)
            if result is None:
                raise
            return result
        result = _certified_rescue(first, second, tolerance, cancellation_check, refusal)
        if result is None:
            raise
        return result


def _certified_rescue(first, second, tolerance, cancellation_check, refusal):
    """A certified answer for a pair whose nonparallel certificate refused, or None (the refusal stands). Owner
    decision 187 (A1); nothing here publishes an unproved record. ``node_identity``: the legacy node model reads the
    first cylinder's stored frame, so a frame that is not exactly orthonormal can hide a double fold the exact round
    model has (tripod arm-1 mitres). The record of the swapped order, built by the same producer and proved by the
    same certificate against the same round verdict (``mode="certified"``: never ``proved_or_main``'s unproved
    record), is published; its curves are parameterised on this call's ``second``. When the swapped order fails, None.
    The near-miss mitres (B2) are rescued in the batch (``batch_intersections._refused_mitre_support``), where the K6
    support is clipped to both faces."""
    if refusal.reason == "node_identity":
        # Fail closed: any failure of the swapped order other than the caller's own (its check raised or cancelled),
        # a refusal or an event-merge refusal alike, leaves the original refusal standing.
        failed = []

        def tracked():
            try:
                cancelled = bool(cancellation_check()) if cancellation_check is not None else False
            except BaseException:
                failed.append(True)
                raise
            if cancelled:
                failed.append(True)
            return cancelled
        try:
            return _cylinder_cylinder_support(second, first, tolerance, tracked, "certified")
        except Exception:
            if failed:
                raise
            return None
    return None


def _parallel(first, second, tolerance, candidates=None):
    offset = second.origin-first.origin
    radial_offset = offset-float(offset @ first.axis)*first.axis
    distance = float(np.linalg.norm(radial_offset))
    if distance == 0:
        return SupportIntersection(coincident=abs(first.radius-second.radius) <= tolerance)
    if distance > first.radius+second.radius+tolerance or distance < abs(first.radius-second.radius)-tolerance:
        return SupportIntersection()
    x = (first.radius**2-second.radius**2+distance**2)/(2*distance)
    height2 = first.radius**2-x*x
    if height2 < -tolerance*max(first.radius, second.radius):
        return SupportIntersection()
    along = radial_offset/distance
    across = np.cross(first.axis, along)
    segments, points = [], []
    roots = (0.,) if height2 <= 0 else (-math.sqrt(height2), math.sqrt(height2))
    for root in roots:
        base = first.origin+x*along+root*across
        second_start = float(offset @ first.axis)
        second_end = second_start+float(second.axis @ first.axis)*second.height
        lo = max(min(0., first.height), min(second_start, second_end))
        hi = min(max(0., first.height), max(second_start, second_end))
        if hi < lo-tolerance:
            continue
        middle = base+.5*(lo+hi)*first.axis
        admitted = both_patch_candidates(_inside, first, second, middle, tolerance)
        if candidates is not None:
            # Each operand's own r4 patch verdict is compared with its exact window verdict (consistency condition).
            candidates.append((tuple(middle), (_inside(first, middle, tolerance), _inside(second, middle, tolerance))))
        if not admitted:
            continue
        start, end = base+lo*first.axis, base+hi*first.axis
        if hi-lo <= tolerance:
            points.append(tuple(start))
        else:
            segments.append((tuple(start), tuple(end)))
    return SupportIntersection(segments=tuple(segments), points=tuple(points))
