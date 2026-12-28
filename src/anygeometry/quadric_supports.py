"""Patch-level exact intersections of a Cone with a Plane, Cylinder or Cone.

``cone_support`` is the Cone counterpart of ``plane_cylinder_support`` and
``cylinder_cylinder_support``: it intersects the *supports* inside their native
rectangles and returns exact curves; face material trims are applied afterwards by
the arrangement. Generic pairs return :class:`QuadricIntersectionCurve` charts cut
at every exact event; a plane meeting a cone in an ellipse (or circle) and coaxial
rings are returned as :class:`~anygeometry.exact_curves.EllipticArc`, which the
rest of the engine already integrates analytically.

All the exact work is shared per *support pair* through
:func:`~anygeometry.quadric_algebra.get_plan`, so the facets of a shell cost a
dictionary lookup and a handful of midpoint tests each.
"""
from __future__ import annotations

from fractions import Fraction
import math
import threading

import numpy as np

from .analytic_supports import SupportIntersection
from .definition_binding import definition_checksum
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import exact, exact_dot, exact_vector
from .extrusions import BezierDirectrix, EllipseDirectrix
from .quadric_algebra import QuadricSupport, RuledSupport, TWO_PI, circle_angles, get_plan, ruled_support
from .quadric_curves import IDENTITY, QuadricIntersectionCurve
from .r4_angular_patch import (
    AngularPatchRefusal, angular_patch_contains, angular_patch_enabled, angular_section_contains, both_patch_candidates,
    require_single_turn, support_patch_coordinates,
)
from .surfaces import Cone, Cylinder, ExtrudedSurface, Plane

_EPS = float(np.finfo(float).eps)


def _poll(check, message="quadric support intersection cancelled"):
    if check is not None and check():
        raise GeometryError(message)


def _angle_range(surface):
    """``(start, sweep)`` of the ruled support's angle parameter over the patch."""
    if isinstance(surface, ExtrudedSurface):
        directrix = surface.directrix
        t0, t1 = surface.u_range
        return directrix.start_angle + t0 * directrix.sweep_angle, (t1 - t0) * directrix.sweep_angle
    return float(surface.start_angle), float(surface.sweep_angle)


def _axial_range(surface):
    if isinstance(surface, ExtrudedSurface):
        length = float(np.linalg.norm(surface.vector))
        low, high = sorted(surface.v_range)
        return low * length, high * length
    height = float(surface.height)
    return min(0.0, height), max(0.0, height)


def _max_radius(surface):
    if isinstance(surface, ExtrudedSurface):
        return ruled_support(surface).radius
    if isinstance(surface, Cone):
        return max(float(surface.radius_start), float(surface.radius_end))
    return float(surface.radius)


def _extruded_slack(surface, tolerance):
    """Native-chart tolerances ``(angular, axial)`` of a world ``tolerance`` on an extruded patch."""
    (u0, u1), (v0, v1) = surface.u_range, surface.v_range
    t = u0 + np.linspace(0.0, 1.0, 17) * (u1 - u0)
    speed_u = float(np.max(np.linalg.norm(surface.directrix.derivative(t), axis=1))) * abs(u1 - u0)
    speed_v = float(np.linalg.norm(surface.vector)) * abs(v1 - v0)
    return tolerance / max(speed_u, tolerance), tolerance / max(speed_v, tolerance)


def _extruded_uv_many(surface, points):
    """Chart coordinates of points on an extruded support, the directrix parameter not clipped to the patch.

    A Bezier directrix inverts to the nearest parameter inside ``[0, 1]``, which would hide every point of the
    parabola beyond the patch's ends; a quadratic one has the closed form ``t = a / 2`` for the coordinate ``a``
    of the projected point along its first difference.
    """
    directrix = surface.directrix
    if isinstance(directrix, BezierDirectrix) and directrix.degree == 2:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        s = surface.extrusion_coordinate(points)
        p0, p1, p2 = (np.asarray(c) for c in directrix.controls)
        basis = np.column_stack((p1 - p0, p2 - 2 * p1 + p0))
        a = (np.linalg.pinv(basis) @ (points - s[:, None] * np.asarray(surface.vector) - p0).T)[0]
        (u0, u1), (v0, v1) = surface.u_range, surface.v_range
        return np.column_stack(((a / 2.0 - u0) / (u1 - u0), (s - v0) / (v1 - v0)))
    return surface.local_uv_many(points)


def _inside_patch(surface, point, tolerance):
    """Whether ``point`` (on the support) lies in the surface's native rectangle."""
    if isinstance(surface, (Cylinder, Cone)):
        return angular_patch_contains(surface, point, tolerance)
    if isinstance(surface, Plane):
        return True
    if isinstance(surface, ExtrudedSurface):
        u, v = _extruded_uv_many(surface, point)[0]
        angular, axial = _extruded_slack(surface, tolerance)
        return -angular <= u <= 1 + angular and -axial <= v <= 1 + axial
    raise GeometryError("unsupported native support patch")


def _inside_patch_many(surface, points, tolerance):
    """Classify batches with the same native predicate as the scalar entry."""
    if isinstance(surface, (Cylinder, Cone)):
        # A mixed int/float input must retain each stored scalar value.
        # NumPy's usual common dtype may round an integer before certification.
        values = np.asarray(points, dtype=object)
        rows = np.atleast_2d(values) if values.size else ()
        return np.asarray([angular_patch_contains(surface, point, tolerance) for point in rows], dtype=bool)
    points = np.atleast_2d(points)
    if isinstance(surface, Plane):
        return np.ones(len(points), dtype=bool)
    if isinstance(surface, ExtrudedSurface):
        uv = _extruded_uv_many(surface, points)
        angular, axial = _extruded_slack(surface, tolerance)
        return ((uv[:, 0] >= -angular) & (uv[:, 0] <= 1 + angular) & (uv[:, 1] >= -axial) & (uv[:, 1] <= 1 + axial))
    raise GeometryError("unsupported native support patch")


def _branch_points(plan, angles, branch):
    """Branch points at ``angles`` (no regularization; used only to qualify exact events)."""
    fs = plan.floats()
    theta = np.asarray(angles, dtype=float)
    a, b, c = fs.at(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        if plan.linear:
            s = -c / b
        else:
            radical = np.sqrt(np.maximum(fs.discriminant(theta), 0.0))
            sign_b = np.where(b >= 0, 1.0, -1.0)
            q = -.5 * (b + sign_b * radical)
            big = q / a
            small = np.where(q != 0, c / q, 0.0)
            plus = np.where(sign_b > 0, small, big)
            minus = np.where(sign_b > 0, big, small)
            s = plus if branch > 0 else minus
    cos, sin = np.cos(theta)[:, None], np.sin(theta)[:, None]
    p0, p1, p2 = (np.asarray(row) for row in fs.p_rows)
    d0, d1, d2 = (np.asarray(row) for row in fs.d_rows)
    return fs.origin + p0 + cos * p1 + sin * p2 + s[:, None] * (d0 + cos * d1 + sin * d2)


def _boundary_planes(surface):
    """Planes carrying a ruled patch's end rings and angular seams (as exact quadric descriptors)."""
    if isinstance(surface, ExtrudedSurface):
        normal = tuple(float(x) for x in surface.profile_normal)
        origin, vector = np.asarray(surface.profile_origin), np.asarray(surface.vector)
        planes = [QuadricSupport("plane", tuple(origin + s * vector), normal) for s in surface.v_range]
        directrix = surface.directrix
        closed = (isinstance(directrix, EllipseDirectrix) and abs(abs(directrix.sweep_angle) - TWO_PI) <= 1e-12
                  and sorted(surface.u_range) == [0.0, 1.0])
        if not closed:
            # One plane holds both seams: through the two end generators. A conic meets a line in two points at
            # most, so the plane meets the whole quadric in exactly these generators; a tangent plane would be
            # degenerate (a rounding error of its normal separates it from the surface altogether).
            start, end = (np.asarray(directrix.point(float(t))) for t in surface.u_range)
            seam = np.cross(vector, end - start)
            if float(np.linalg.norm(seam)) > 0.0:
                planes.append(QuadricSupport("plane", tuple(float(x) for x in start), tuple(float(x) for x in seam)))
        return planes
    axis = tuple(float(v) for v in surface.axis)
    origin = np.asarray(surface.origin)
    planes = []
    for z in (0.0, float(surface.height)):
        planes.append(QuadricSupport("plane", tuple(origin + z * np.asarray(axis)), axis))
    e1, e2 = np.asarray(surface.radial_direction), np.asarray(surface.circumferential_direction)
    for angle in (surface.start_angle, surface.start_angle + surface.sweep_angle):
        radial = math.cos(angle) * e1 + math.sin(angle) * e2
        normal = np.cross(np.asarray(axis), radial)
        planes.append(QuadricSupport("plane", tuple(origin), tuple(float(v) for v in normal)))
    return planes


def _in_range(angles, lo, hi, tolerance):
    return [a for a, _m in circle_angles(angles, lo, hi, tolerance)]


def _merge(values, tolerance):
    values = sorted(values)
    merged = []
    for value in values:
        if not merged or value - merged[-1] > tolerance:
            merged.append(value)
    return merged


# ---------------------------------------------------------------------------
# Generic branch charts


def _fold_split(plan):
    """``(fold angles, node angles)`` over the whole circle; higher-order contact is refused."""
    roots = plan.discriminant_roots()
    if any(m > 2 for _a, m in roots):
        raise GeometryError("higher-order contact of the supports (a cusp) is not supported")
    return [(a, m) for a, m in roots if m == 1], [(a, m) for a, m in roots if m == 2]


def charts_support(first_surface, second_surface, *, tolerance=1e-10, cancellation_check=None):
    """All exact branch charts of two supports inside both native rectangles.

    ``first_surface`` (a Cylinder or Cone) supplies the angle; the second is any
    quadric support. Events (folds, double contacts, poles, patch heights, the
    second patch's ring and seam planes) cut the angular range; each interval is
    kept only if its midpoint lies in both rectangles.
    """
    first = ruled_support(first_surface)
    plan = get_plan(first, second_surface)
    if all(h.is_zero() for h in plan.hp):
        return SupportIntersection(coincident=True)          # every ruling lies on the second support: one surface
    start, sweep = _angle_range(first_surface)
    lo, hi = sorted((start, start + sweep))
    tol = tolerance / max(1.0, _max_radius(first_surface))
    _poll(cancellation_check)
    if angular_patch_enabled() and (isinstance(first_surface,Cone) or isinstance(second_surface,Cone)):
        for surface in (first_surface,second_surface):
            if isinstance(surface,(Cylinder,Cone)) and surface.start_angle+surface.sweep_angle == surface.start_angle:
                raise GeometryError("R4 cone chart lacks distinct authored angular limits at the output scale")
    folds, nodes = _fold_split(plan)
    fold_angles = _in_range(folds, lo, hi, tol)
    node_angles = _in_range(nodes, lo, hi, tol)
    pole_angles = _in_range(plan.pole_roots(), lo, hi, tol)
    structural = [lo, hi, *fold_angles, *node_angles]
    if abs(abs(sweep) - TWO_PI) <= tol:
        structural.append(start + .5 * sweep)
    z_lo, z_hi = _axial_range(first_surface)
    boundary_slack = max(tolerance, 1e-8)
    candidate_events = []                       # (angle, kind, reference) crossings of a patch boundary
    for z in (z_lo, z_hi):
        candidate_events.extend((a, "height", z) for a in _in_range(plan.bound_roots(z), lo, hi, tol))
    if isinstance(second_surface, (Cylinder, Cone, ExtrudedSurface)):
        for plane in _boundary_planes(second_surface):
            _poll(cancellation_check)
            roots = plan.resultant_roots(plane)
            if roots:
                candidate_events.extend((a, "plane", plane) for a in _in_range(roots, lo, hi, tol))
    fs = plan.floats()
    # With the cone chart based at its apex, A*s² = 0 has only the
    # collapsed apex and the common generators where A also vanishes.
    collapsed_cone = first.is_cone and plan.hp[1].is_zero() and plan.hp[2].is_zero()
    branches = () if collapsed_cone or (plan.linear and plan.hp[1].is_zero()) else (1,) if plan.linear else (-1, 1)
    second = plan.second
    curves = []
    for branch in branches:
        events = list(structural)
        if candidate_events:
            # Keep only genuine crossings of a patch boundary by THIS branch inside the other patch.
            angles = np.array([a for a, _k, _r in candidate_events])
            pts = _branch_points(plan, angles, branch)
            axial = first.axial(pts)
            in_second = _inside_patch_many(second_surface, pts, boundary_slack)
            in_first = (axial >= z_lo - boundary_slack) & (axial <= z_hi + boundary_slack)
            for index, (angle, kind, reference) in enumerate(candidate_events):
                if not (in_second[index] and in_first[index]):
                    continue
                if kind == "height":
                    on_boundary = abs(axial[index] - reference) <= boundary_slack
                else:
                    on_boundary = (abs(float(reference.value(pts[index]))) / float(reference.gradient_norm(pts[index]))
                                   <= boundary_slack)
                if on_boundary:
                    events.append(angle)
        split = _merge(events, tol)
        if pole_angles:
            diverging = []
            for angle in pole_angles:
                if plan.linear:
                    diverging.append(angle)
                    continue
                b_at = fs.abc_scalar(float(angle))[1]
                if abs(b_at) <= 1e-9 * fs.scale or branch != (1 if b_at >= 0 else -1):
                    diverging.append(angle)
            split = _merge([*split, *diverging], tol)
        for e0, e1 in zip(split, split[1:]):
            if e1 - e0 <= tol:
                continue
            mid = .5 * (e0 + e1)
            if not plan.linear and fs.discriminant_scalar(float(mid)) <= 0.0:
                continue
            begin, length = (e0, e1 - e0) if sweep >= 0 else (e1, e0 - e1)
            left = any(abs(begin - f) <= tol for f in fold_angles)
            right = any(abs(begin + length - f) <= tol for f in fold_angles)
            mode = "both_sine" if left and right else "left_square" if left else "right_square" if right else "linear"
            curve = QuadricIntersectionCurve._make(first, second, begin, length, branch, mode)
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):          # a chart may run to a pole
                ends = curve.evaluate(np.array([0., .5, 1.]))
            if not np.all(np.isfinite(ends)):
                continue                                  # a chart that runs to a pole is not a curve of this pair
            if np.ptp(ends, axis=0).max() <= tolerance:
                continue                                  # the apex branch (s = 0 for every angle) is a point, not a curve
            point = ends[1]
            axial_mid = float(first.axial(point))
            if not (z_lo - tolerance <= axial_mid <= z_hi + tolerance):
                continue
            if not _inside_patch(second_surface, point, tolerance):
                continue
            curves.append(curve)
    points = []
    for angle in (() if collapsed_cone else (*fold_angles, *node_angles)):
        a, b, _c = fs.abc_scalar(float(angle))
        if plan.linear or a == 0:
            continue
        s = -b / (2 * a)
        point = _point_at(first, fs, float(angle), s)
        axial = float(first.axial(point))
        if (z_lo - tolerance <= axial <= z_hi + tolerance and _inside_patch(second_surface, point, tolerance)
                and not any(np.linalg.norm(point - curve.evaluate(t)) <= tolerance for curve in curves for t in (0., 1.))):
            points.append(tuple(point))
    segments = []
    for angle in _in_range(plan.common_roots(), lo, hi, tol):
        for start, end in _generator_segments(first_surface, second_surface, plan, float(angle), tolerance):
            if not any(np.linalg.norm(np.asarray(start) - np.asarray(a)) <= tolerance
                       and np.linalg.norm(np.asarray(end) - np.asarray(b)) <= tolerance for a, b in segments):
                segments.append((start, end))               # the seam of a full turn lists its generator twice
    for apex in _apex_contacts(first_surface, second_surface, tolerance):
        if not any(np.linalg.norm(np.asarray(apex) - np.asarray(old)) <= tolerance for old in points):
            points.append(apex)
    return SupportIntersection(curves=tuple(curves), segments=tuple(segments), points=tuple(points))


def _generator_segments(first_surface, second_surface, plan, angle, tolerance):
    """The stretches of the first support's generator at ``angle`` that lie in both patches.

    The generator is a component of the intersection by itself when ``A``, ``B`` and ``C`` all vanish at
    ``angle``: every point of the line satisfies the second support's equation.
    """
    fs = plan.floats()
    first = plan.first
    z_lo, z_hi = _axial_range(first_surface)
    start = _point_at(first, fs, angle, 0.0)
    direction = _point_at(first, fs, angle, 1.0) - start
    cuts = [z_lo, z_hi]
    if isinstance(second_surface, (Cylinder, Cone, ExtrudedSurface)):
        for plane in _boundary_planes(second_surface):
            normal = np.asarray(plane.axis)
            rate = float(normal @ direction)
            if abs(rate) > 1e-14:
                s = float(normal @ (np.asarray(plane.origin) - start)) / rate
                if z_lo < s < z_hi:
                    cuts.append(s)
    mixed_angular_patch = (angular_patch_enabled()
                           and {type(first_surface), type(second_surface)} == {Cylinder, ExtrudedSurface})
    # A fixed parameter gap can erase a positive-length common generator
    # before the two material domains get a chance to clip it.
    cuts = sorted(set(cuts)) if mixed_angular_patch else _merge(cuts, 1e-14)
    join_gap = 0.0 if mixed_angular_patch else 1e-14
    stretches = []
    for lower, upper in zip(cuts, cuts[1:]):
        if (upper - lower) * float(np.linalg.norm(direction)) <= tolerance:
            continue
        middle = start + .5 * (lower + upper) * direction
        if both_patch_candidates(_inside_patch, first_surface, second_surface, middle, tolerance):
            if stretches and abs(stretches[-1][1] - lower) <= join_gap:
                stretches[-1][1] = upper
            else:
                stretches.append([lower, upper])
    return [(tuple(start + a * direction), tuple(start + b * direction)) for a, b in stretches]


def _finite_cone_apex(surface):
    if not isinstance(surface, Cone):
        return None
    if surface.radius_start == 0:
        return exact_vector(surface.origin)
    if surface.radius_end == 0:
        return tuple(o + exact(surface.height) * a for o, a in zip(
            exact_vector(surface.origin), exact_vector(surface.axis), strict=True))
    return None


def _contains_apex_contact(surface, point, tolerance):
    if _finite_cone_apex(surface) == point:
        # The collapsed endpoint is in the patch for every admitted
        # azimuth. Its exact source identity supplies the station.
        entities = (definition_checksum(surface),)
        support_patch_coordinates(surface, point, entities=entities)
        require_single_turn(exact(surface.sweep_angle), entities)
        return True
    return _inside_patch(surface, point, tolerance)


def _apex_contacts(first_surface, second_surface, tolerance):
    """Apexes of the two supports that lie on the other support, inside both patches.

    A cone's apex is a singular point of the intersection: the branch ``s = 0`` of its rulings meets every
    other branch there, and when no curve ends at it the apex is an isolated contact.
    """
    contacts = []
    for cone, other in ((first_surface, second_surface), (second_surface, first_surface)):
        source = _finite_cone_apex(cone)
        if source is None:
            continue
        apex = np.asarray(source, dtype=float)
        quadric = QuadricSupport.from_surface(other)
        scale = float(quadric.gradient_norm(apex)) + tolerance
        if (abs(float(quadric.value(apex))) <= tolerance * scale
                and both_patch_candidates(_contains_apex_contact, cone, other, source, tolerance)):
            contacts.append(tuple(float(v) for v in apex))
    return contacts


def _point_at(first, fs, theta, s):
    c, sn = math.cos(theta), math.sin(theta)
    (p0, p1, p2), (d0, d1, d2) = fs.p_rows, fs.d_rows
    return np.array([fs.origin[i] + p0[i] + c * p1[i] + sn * p2[i] + s * (d0[i] + c * d1[i] + sn * d2[i])
                     for i in range(3)])


# ---------------------------------------------------------------------------
# Plane meeting a Cone


def plane_cone_support(plane, cone, *, tolerance=1e-10, cancellation_check=None, by_angle=None):
    """Exact plane/cone intersections inside the cone's native rectangle.

    Ellipses and circles are :class:`EllipticArc`; hyperbola and parabola branches are
    :class:`QuadricIntersectionCurve` charts split at the generators parallel to the
    plane; a plane through the apex gives generator segments or the apex point.

    ``by_angle``: the result of :func:`section_by_angle`, if the caller has it. It is returned itself where it holds.
    """
    if not isinstance(plane, Plane) or not isinstance(cone, Cone):
        raise GeometryError("analytic plane/cone intersection needs a Plane and a Cone")
    from .r4_support_events import admit_r4_inputs
    admit_r4_inputs((plane, cone), tolerance, what="plane/cone")              # decision 104; no-op with R4 off
    active = angular_patch_enabled()
    if active:
        from .r4_cone_support import certified_plane_section

        section = certified_plane_section(plane, cone, tolerance, lambda: _poll(cancellation_check))
        if section is not None:
            return section
    first = RuledSupport.from_surface(cone)
    plan = get_plan(first, plane)
    a_hp, b_hp, c_hp = plan.hp
    if c_hp.is_zero():
        if active:
            raise GeometryError("rounded cone support disagrees with the exact plane–apex incidence")
        return _plane_through_apex(plane, cone, plan, tolerance, cancellation_check)
    resolved = _resolved_by_angle(plane, cone, tolerance)
    if not resolved:
        ruling = tangent_ruling(plane, cone, plan, tolerance)
        parts = _AngularWindow(cone, tolerance).cut(*map(np.asarray, ruling)) if ruling else ()
        if parts:
            return SupportIntersection(segments=tuple(tuple(map(tuple, part)) for part in parts))
    closed = not plan.pole_roots()
    if closed:
        ellipse = by_angle or _plane_cone_ellipse(plane, cone, plan, tolerance, cancellation_check)
        if _ellipse_holds(ellipse, plane, cone, plan, tolerance, resolved):
            touches = () if resolved or ellipse.curves or ellipse.points else rim_touches(plane, cone, plan, tolerance)
            return SupportIntersection(points=touches) if touches else ellipse
    result = (not closed and by_angle) or charts_support(cone, plane, tolerance=tolerance,
                                                         cancellation_check=cancellation_check)
    return result if resolved else _with_steep_arms(result, plane, cone, plan, tolerance)


def section_by_angle(plane, cone, *, tolerance=1e-10, cancellation_check=None):
    """The section as ellipse or angular charts alone, or None where that is all :func:`plane_cone_support` does.

    Near the apex and next to a ruling this route may miss a part, so its answer needs a proof there. It goes first,
    because where it is complete it is the answer that was always given."""
    if angular_patch_enabled():
        return None
    first, resolved = RuledSupport.from_surface(cone), _resolved_by_angle(plane, cone, tolerance)
    if resolved and not _nearly_parabolic(plane, first):
        return None
    plan = get_plan(first, plane)
    closed = not plan.pole_roots()
    if plan.hp[2].is_zero() or resolved and not closed:
        return None
    if not closed:
        return charts_support(cone, plane, tolerance=tolerance, cancellation_check=cancellation_check)
    ellipse = _plane_cone_ellipse(plane, cone, plan, tolerance, cancellation_check)
    return None if resolved and _ellipse_holds(ellipse, plane, cone, plan, tolerance, resolved) else ellipse


NEAR_APEX_REFUSAL = ("a plane that passes close to the apex of a cone meets it in a curve that is not certified at "
                     "this tolerance")
#: Angles of one exact event, found twice, agree to this (the roots are isolated to a few ulp).
_SAME_ANGLE = 1e-14


class _ApexSection:
    """The section ``B(t) s + c = 0`` of a plane with a cone, ``B = b0 + b1 cos t + b2 sin t``, ``s`` from the apex.

    The four numbers are exact. With ``A^2 = b1^2 + b2^2`` and ``t = phi + tau`` a ruling station ``s`` is met where
    ``cos(tau) = -(c/s + b0)/A``: at ``tau`` and ``-tau``, or not at all. ``s cos(tau)`` is affine in ``s`` and
    ``A s |sin(tau)|`` is the root of ``Q(s) = A^2 s^2 - (c + b0 s)^2``, so a stretch of the section between two
    stations differs from the straight line between its ends by the interpolation error of ``sqrt(Q)`` alone.
    """

    def __init__(self, plane, plan):
        first = plan.first
        normal, slope = exact_vector(plane.normal), exact(first.slope)
        axis, radial, transverse = map(exact_vector, (first.axis, first.radial_direction,
                                                      first.circumferential_direction))
        reach = exact(first.radius) / slope
        offset = tuple(o - reach * a - p for o, a, p in zip(exact_vector(first.origin), axis,
                                                            exact_vector(plane.origin), strict=True))
        self.far, self.reach = max(abs(float(value)) for value in first.origin), float(reach)
        self.slope, self.b0, self.c = slope, exact_dot(normal, axis), exact_dot(normal, offset)
        b1, b2 = slope * exact_dot(normal, radial), slope * exact_dot(normal, transverse)
        self.a2 = b1 * b1 + b2 * b2
        self.phi = math.atan2(float(b2), float(b1))
        self.tau = math.atan2(math.sqrt(max(0.0, float(self.a2 - self.b0 * self.b0))), -float(self.b0))   # the pole

    def q(self, s):
        return self.a2 * s * s - (self.c + self.b0 * s) ** 2

    def crosses(self, s):
        return (self.c / s + self.b0) ** 2 < self.a2

    def station(self, angle):
        """The station ``s`` at ``angle``, from the distance to the pole and not from a cancelling sum."""
        tau = abs(math.remainder(angle - self.phi, TWO_PI))
        a, b0 = math.sqrt(float(self.a2)), float(self.b0)
        excess = float(self.b0 * self.b0 - self.a2)
        if excess < 0:
            value = -2.0 * a * math.sin((tau + self.tau) / 2) * math.sin((tau - self.tau) / 2)
        else:                                                       # B has no root: its smallest size and the rest
            half = math.sin(tau / 2) if b0 < 0 else math.cos(tau / 2)
            value = math.copysign(excess / (abs(b0) + a) + 2.0 * a * half * half, b0)
        return -float(self.c) / value if value else math.inf

    def reaches(self, s0, s1):
        """Whether the section has a point between two stations of one nappe, at any angle; one may be the apex."""
        if not s0 or not s1:
            far = s0 or s1                                   # B runs from its value there to c/0, with the sign of c far
            value = self.c / far + self.b0
            return value * (1 if self.c * far > 0 else -1) < 0 or value * value < self.a2
        low, high = sorted(self.c / s + self.b0 for s in (s0, s1))
        return low < 0 < high or min(low * low, high * high) < self.a2

    def rounding(self, s):
        """How far the crossed station ``s`` moves when its angle is rounded once: ``eps |ds/dtau|``."""
        return _EPS * abs(float(s)) * math.sqrt(max(0.0, float(self.q(exact(s))))) / abs(float(self.c))

    def noise(self, s):
        """How far a chart point at the station ``s`` is moved along the ruling by one rounding of anything it is made
        of. The chart takes the height ``z = -C/B`` over the first rim from two sums that cancel next to the pole: an
        error of ``e`` metres in them, or in a point compared with the chart, square to the plane, is ``e/|B|`` along
        the ruling, and ``B = -c/s``. The distance to the apex itself, far away on a slender cone, is not part of it."""
        s = abs(float(s))
        height, radius = abs(s - abs(self.reach)), abs(float(self.slope)) * s
        size = self.far + radius + height * (1.0 + abs(float(self.b0)) + math.sqrt(float(self.a2)))
        return _EPS * size * s / abs(float(self.c))

    def point(self, plan, side, s, apex_z):
        """The point of the arm on one ``side`` of ``phi`` at the crossed station ``s``."""
        # cos(tau) = -(c/s + b0)/A; the sine is taken from Q, which does not cancel next to phi
        tau = math.atan2(math.sqrt(float(self.q(s))), -float((self.c + self.b0 * s) * (1 if s > 0 else -1)))
        return tuple(_point_at(plan.first, plan.floats(), self.phi + side * tau, float(s - apex_z)))

    def gap(self, s):
        """How far the rim at the station ``s`` stays clear of the plane; negative, its depth, where it is crossed."""
        level, reach = abs(self.c + self.b0 * s), self.a2 * s * s
        size = float(level) + math.sqrt(float(reach))
        return float(level * level - reach) / size if size else 0.0

    def lowest(self, s):
        """The angle of the point of that rim nearest to the plane."""
        # n.(rim point) = c + s (b0 + A cos(t - phi))
        return self.phi + (math.pi if (self.c + self.b0 * s) * s > 0 else 0.0)

    def straight(self, s0, s1, tolerance):
        """Whether the arm between two crossed stations is proved to lie within ``tolerance`` of its chord.

        ``sqrt(Q)'' = -c^2 A^2 / Q^(3/2)`` and ``Q`` is smallest at an end, so the error of the chord is at most
        ``slope A c^2 (s1-s0)^2 / (8 min(Q)^(3/2))``. Points of the same station are compared: the bound holds both
        ways. Decided exactly, squared.
        """
        q = min(self.q(s0), self.q(s1))
        return self.slope ** 2 * self.a2 * self.c ** 4 * (s1 - s0) ** 4 <= 64 * q ** 3 * exact(tolerance) ** 2

    def bend(self, s0, s1):
        """The bound of :meth:`straight` in metres, rounded up."""
        q = float(min(self.q(s0), self.q(s1)))
        rise = abs(float(self.slope)) * math.sqrt(float(self.a2)) * float(self.c * (s1 - s0)) ** 2
        return rise / (8 * q ** 1.5) * (1 + 1e-9) if q > 0 else math.inf

    def at_apex(self, tolerance):
        """Whether the section near the apex is proved to lie within ``tolerance`` of the two chords to the apex.

        A point at distance ``x`` in angle from the pole has the station ``|c|/|B| <= pi |c| / (B' x)`` with
        ``B'^2 = A^2 - b0^2``, so it is at most ``pi slope |c| / B'`` from the chord; the arms turn round within
        ``2 |c| A / B'^2`` of the apex.
        """
        pole2 = float(self.a2 - self.b0 * self.b0)
        if pole2 <= 0.0:
            return False
        slope, c, a = abs(float(self.slope)), abs(float(self.c)), math.sqrt(float(self.a2))
        return (math.pi * slope * c / math.sqrt(pole2) + 2 * c * a / pole2 * math.hypot(1.0, slope)) * (1 + 1e-9) <= tolerance


def _resolved_by_angle(plane, cone, tolerance):
    """A float test for ordinary planes: no rim is touched, and a step along the section moves it by at most 4096 times
    the step in angle, so that angular charts lose no more than that many angular tolerances of it."""
    slope = (float(cone.radius_end) - float(cone.radius_start)) / float(cone.height)
    normal, axis = np.asarray(plane.normal), np.asarray(cone.axis)
    along = float(normal @ axis)
    offset = float(normal @ (np.asarray(cone.origin) - plane.origin)) - float(cone.radius_start) / slope * along
    across = abs(slope) * math.sqrt(max(0.0, float(normal @ normal) - along * along))
    ends = float(cone.radius_start) / slope, float(cone.radius_end) / slope
    far = max(map(abs, ends))
    return (far * far * across * math.hypot(1.0, slope) <= 4096 * abs(offset)
            and all(abs(abs(offset + along * s) - across * abs(s)) > 4 * tolerance for s in ends))


def _coordinate_rounding(cone):
    """A bound for the rounding of the coordinates of points on the patch."""
    return 32 * _EPS * (max(map(abs, map(float, cone.origin))) + _max_radius(cone) + abs(float(cone.height)))


def _chord_budget(cone, tolerance):
    """What the rounding of the coordinates leaves of ``tolerance``; refused when it leaves nothing."""
    budget = tolerance - _coordinate_rounding(cone)
    if budget <= 0:
        raise GeometryError(NEAR_APEX_REFUSAL)
    return budget


def _with_steep_arms(result, plane, cone, plan, tolerance):
    """``result`` of :func:`charts_support`, completed where angular charts cannot hold the section.

    A plane that misses the apex by little (a plate through the axis whose corners are rounded) cuts the cone in
    the two arms of a sharp hyperbola. Along an arm the angle hardly moves while the ruling station runs over the
    whole patch: ``charts_support`` drops it as an empty angular interval, or loses its ends to rounding. Which
    arms there are is decided exactly here (:class:`_ApexSection`):

    * what ``result`` holds stays as it is; when nothing is missing the result is returned unchanged;
    * a missing arm is the line between its exact ends, if it is proved to lie within ``tolerance`` of it;
    * a plane that touches the cone along a ruling, by the tolerance, gives that ruling;
    * a rim that the plane only touches gives that point;
    * anything else that is missing is a typed refusal, never an empty answer.
    """
    section = _ApexSection(plane, plan)
    first = plan.first
    reach = math.hypot(1.0, first.slope)
    # A patch end within the tolerance of the apex is the apex itself: both arms run into it.
    ends = [(z, s) for z, s in ((z, first.exact_station(z)) for z in _axial_range(cone))
            if abs(float(s)) * reach > tolerance]
    crossed = [(z, s) for z, s in ends if section.crosses(s)]
    apex_z = exact(first.radius) / section.slope
    window = _AngularWindow(cone, tolerance)
    points = list(result.points)
    points.extend(point for point in rim_touches(plane, cone, plan, tolerance)
                  if not any(np.linalg.norm(np.subtract(point, old)) <= tolerance for old in points))
    if len(points) > len(result.points):
        result = SupportIntersection(curves=result.curves, segments=result.segments, points=tuple(points))
    if not crossed:                                          # the section leaves the patch at neither end
        if len(ends) == 2 and not result.curves and section.reaches(ends[0][1], ends[1][1]):
            raise GeometryError(NEAR_APEX_REFUSAL)
        return result
    start, sweep = _angle_range(cone)
    if abs(start) > 4 * TWO_PI:                              # one ulp of so many turns is wider than an arm
        wrap = lambda angle: math.atan2(math.sin(angle), math.cos(angle))
        start, end = wrap(start), wrap(start + sweep)        # the two seams as the surface itself evaluates them
        sweep = end + round((start + sweep - end) / TWO_PI) * TWO_PI - start
    turned = _angle_range(cone)[0] - start                   # the charts keep the turns of the patch
    lo, hi = sorted((start, start + sweep))
    tol = tolerance / max(1.0, _max_radius(cone))
    budget = tolerance - _coordinate_rounding(cone)
    curves, segments = list(result.curves), []

    def angle_at(z, side):
        """The stored angle of the crossing of the end ``z`` on one side of ``phi``."""
        found = [math.remainder(angle - section.phi, TWO_PI) for angle, _m in plan.bound_roots(z)]
        if not found:
            raise GeometryError(NEAR_APEX_REFUSAL)
        return section.phi + next((tau for tau in found if side * tau > 0.0), side * abs(found[0]))

    def pieces(x0, s0, x1, s1):
        """``(whole, y0, s0, y1, s1)`` of an arc, wherever a turn of it lies in the angular range of the patch;
        an arc that leaves the range by no more than the angular tolerance is whole."""
        for turn in range(math.ceil((lo - tol - x1) / TWO_PI), math.floor((hi + tol - x0) / TWO_PI) + 1):
            a, b = x0 + turn * TWO_PI, x1 + turn * TWO_PI
            y0, y1 = max(a, lo), min(b, hi)
            whole = a >= lo - tol and b <= hi + tol
            if whole or y1 > y0:
                yield (whole, y0, s0 if y0 == a else section.station(y0), y1, s1 if y1 == b else section.station(y1))

    def held(y0, s0, y1, s1):
        """The curves of ``result`` on ``[y0, y1]``, whether they run exactly from one end to the other, and whether
        they also hold its two stations to the tolerance."""
        rows = sorted((*sorted((c.start_angle - turned, c.start_angle - turned + c.sweep_angle)), i)
                      for i, c in enumerate(curves)
                      if c is not None)
        rows = [row for row in rows if min(row[1], y1) - max(row[0], y0) > 0.0]
        joints = [(a[1], section.station(a[1]), b[0]) for a, b in zip(rows, rows[1:])]
        covered = bool(rows) and all(
            abs(a - b) <= _SAME_ANGLE or (abs(a - b) <= 2 * tol and abs(section.station(b) - s) * reach <= 4 * tolerance)
            for a, s, b in ((y0, s0, rows[0][0]), *joints, (y1, s1, rows[-1][1])))
        return rows, covered, covered and not (noisy(s0, rows[0]) or noisy(s1, rows[-1]))

    def noisy(s, row):
        """Whether rounding makes the chart ``row`` miss the station ``s`` at its end by more than the tolerance."""
        step = max(section.rounding(s), section.noise(s)) * reach if section.crosses(exact(s)) else 0.0
        if 64 * step <= tolerance:
            return False
        found = [float(first.axial(curves[row[2]].evaluate(t))) + float(apex_z) for t in (0.0, 1.0)]
        return not min(abs(value - s) for value in found) * reach <= tolerance

    def add(start_point, end_point):
        for piece in window.cut(np.asarray(start_point), np.asarray(end_point)):
            if np.linalg.norm(piece[1] - piece[0]) > tolerance and not any(
                    np.linalg.norm(piece[0] - p) <= tolerance and np.linalg.norm(piece[1] - q) <= tolerance
                    for p, q in segments):
                segments.append(tuple(map(tuple, piece)))         # the seam of a full turn lists a line twice

    if len(crossed) == 2:
        for side in (-1.0, 1.0):
            (x0, s0), (x1, s1) = sorted((angle_at(z, side), s) for z, s in crossed)
            straight = budget > 0 and section.straight(s0, s1, budget)
            chord = tuple(section.point(plan, side, s, apex_z) for s in (s0, s1))
            missing, complete, fragments = [], False, []
            for whole, y0, r0, y1, r1 in pieces(x0, float(s0), x1, float(s1)):
                rows, covered, sound = held(y0, r0, y1, r1) if y1 > y0 else ((), False, False)
                fragments.extend(rows)
                if sound or (covered and not straight):      # a chart that is only rounded: ``rounded_steep_section``
                    complete = complete or whole
                elif whole or abs(r1 - r0) * reach > 4 * tolerance:
                    missing.append(whole)
            missing = [whole for whole in missing if not (complete and whole)]
            # an arm beside the seam, outside the angular tolerance but not further off than the tolerance itself
            missing = missing or ([True] if not complete and not fragments and window.beside(*map(np.asarray, chord)) else [])
            if missing and not straight:
                raise GeometryError(NEAR_APEX_REFUSAL)
            if missing:                                      # the line stands for the arm at every turn of the patch
                for row in fragments:
                    curves[row[2]] = None
                add(*chord)
    else:
        (z, s), = crossed
        other = next((value for _z, value in ends if value != s), None)
        # The section turns round inside the patch, where |B| is largest: at phi or opposite to it.
        at_phi = (section.c * s if other is None else section.c / other + section.b0) < 0
        low, high = angle_at(z, -1.0), angle_at(z, 1.0)
        if not at_phi:
            low, high = high, low + TWO_PI
        turn = section.station(section.phi + (0.0 if at_phi else math.pi))
        lost = [row for row in pieces(low, float(s), high, float(s))
                if row[3] > row[1] and not held(*row[1:])[2]
                and (row[3] - row[1]) * _max_radius(cone)
                + (max(row[2], row[4], turn) - min(row[2], row[4], turn)) * reach > 4 * tolerance]
        if not lost:
            return result
        if other is not None or budget <= 0 or not section.at_apex(budget):
            raise GeometryError(NEAR_APEX_REFUSAL)
        curves = []
        apex = np.asarray(first.origin) - float(apex_z) * np.asarray(first.axis)
        for side in (-1.0, 1.0):
            add(section.point(plan, side, s, apex_z), apex)
    if not segments:
        return result
    return SupportIntersection(curves=tuple(c for c in curves if c is not None),
                               segments=(*result.segments, *segments), points=result.points)


class _AngularWindow:
    """The angular range of a cone patch as the two half planes of its seams, measured in metres."""

    def __init__(self, cone, tolerance):
        self.origin, self.tolerance = np.asarray(cone.origin), tolerance
        self.sweep = abs(float(cone.sweep_angle))
        axis, e1 = np.asarray(cone.axis), np.asarray(RuledSupport.from_surface(cone).radial_direction)
        e2 = np.cross(axis, e1)
        start, sweep = _angle_range(cone)
        # into the patch, square to each seam, and out along it
        self.seams = [(sign * (-math.sin(a) * e1 + math.cos(a) * e2), math.cos(a) * e1 + math.sin(a) * e2)
                      for a, sign in zip(sorted((start, start + sweep)), (1.0, -1.0))]

    def _inside(self, point):
        rel = point - self.origin
        (low, low_out), (high, high_out) = self.seams
        a, b = float(rel @ low), float(rel @ high)
        near = [abs(value) <= self.tolerance and float(rel @ out) >= -self.tolerance
                for value, out in ((a, low_out), (b, high_out))]
        if self.sweep >= TWO_PI * (1 - _EPS) or any(near):
            return True
        return (a > 0 and b > 0) if self.sweep <= math.pi else (a > 0 or b > 0)

    def cut(self, start, end):
        """The parts of a chord inside the range; a chord beside a seam within the tolerance is inside."""
        stops = [0.0, 1.0]
        for inward, out in self.seams:
            a, b = (float((point - self.origin) @ inward) for point in (start, end))
            for level in (-self.tolerance, 0.0, self.tolerance):
                if (a - level) * (b - level) < 0:
                    stops.append((level - a) / (b - a))
        stops = sorted(stops)
        at = lambda t: start if t == 0.0 else end if t == 1.0 else start + t * (end - start)
        kept = [(a, b) for a, b in zip(stops, stops[1:]) if b > a and self._inside(at(.5 * (a + b)))]
        joined = []
        for a, b in kept:
            if joined and joined[-1][1] == a:
                joined[-1] = (joined[-1][0], b)
            else:
                joined.append((a, b))
        return [(at(a), at(b)) for a, b in joined]

    def beside(self, start, end):
        """Whether some part of the chord lies in the range or within the tolerance of a seam."""
        return any(np.linalg.norm(b - a) > 4 * self.tolerance for a, b in self.cut(start, end))


def rim_touches(first_surface, second_surface, plan, tolerance):
    """The points where the plane of a pair touches a rim of the cone from outside, within ``tolerance``."""
    plane, cone = _plane_first(first_surface, second_surface)
    plan = get_plan(RuledSupport.from_surface(cone), plane) if plan is None else plan
    section, window, points = _ApexSection(plane, plan), _AngularWindow(cone, tolerance), []
    if tangent_ruling(plane, cone, plan, tolerance) is not None:
        return ()                                            # it touches along the whole ruling
    for z in _axial_range(cone):
        s = plan.first.exact_station(z)
        if section.a2 and s and 0 <= section.gap(s) <= tolerance:
            point = _point_at(plan.first, plan.floats(), section.lowest(s), z)
            if window._inside(point):
                points.append(tuple(map(float, point)))
    return tuple(points)


def tangent_ruling(first_surface, second_surface, plan, tolerance):
    """The ruling along which the plane of a pair touches a frustum, or None.

    Both rims come within ``tolerance`` of the plane, at the same angle, and cross it by no more than a few ulp of
    their coordinates. The ruling through the two nearest points then lies within the tolerance of both surfaces. A
    last digit of the stored corners decides whether the plane cuts the cone, touches it or misses it: the ruling is
    the exact answer for a plane that close. A deeper plane has two arms of its own beside the ruling.
    """
    plane, cone = _plane_first(first_surface, second_surface)
    plan = get_plan(RuledSupport.from_surface(cone), plane) if plan is None else plan
    section, first = _ApexSection(plane, plan), plan.first
    ends = [(z, first.exact_station(z)) for z in _axial_range(cone)]
    if not section.a2 or any(
            not s or not -_coordinate_rounding(cone) / 4 <= section.gap(s) <= tolerance for _z, s in ends):
        return None
    low, high = (section.lowest(s) for _z, s in ends)
    # a small rim is within the tolerance everywhere: that is the apex and no ruling
    if low != high or any(math.sqrt(float(section.a2)) * abs(float(s)) <= 4 * tolerance for _z, s in ends):
        return None
    return tuple(tuple(map(float, _point_at(first, plan.floats(), low, z))) for z, _s in ends)


def _nearly_parabolic(plane, first):
    """Whether a plane that cuts an ellipse is close to parallel to a ruling."""
    normal, axis = np.asarray(plane.normal), np.asarray(first.axis)
    along = float(normal @ axis) ** 2
    across = float(first.slope) ** 2 * max(0.0, float(normal @ normal) - along)
    return along - across <= 1e-2 * along                    # also true of a hyperbola


def _ellipse_holds(ellipse, plane, cone, plan, tolerance, resolved=False):
    """Whether the ellipse route kept the section: its arcs lie on the cone and end where the section leaves the patch.

    A plane parallel to a ruling cuts a parabola; one rounding makes it an ellipse of enormous length, whose centre
    and axes hold no point of the patch any more (the route then finds nothing, misses an end, or is far off).
    """
    if ellipse is None:
        return False
    first = plan.first
    if resolved and not _nearly_parabolic(plane, first):
        return True                                          # clearly an ellipse, and no rim is touched
    section = _ApexSection(plane, plan)
    stations = [first.exact_station(z) for z in _axial_range(cone)]
    if not ellipse.curves:
        return not any(stations) or not section.reaches(*stations)
    if not all(_arc_on_cone(arc, plan, tolerance) for arc in ellipse.curves):
        return False
    start, sweep = _angle_range(cone)
    lo, hi = sorted((start, start + sweep))
    margin = tolerance / max(1.0, _max_radius(cone))
    fs = plan.floats()
    ends = [curve.evaluate(t) for curve in ellipse.curves for t in (0.0, 1.0)]
    low, high = sorted(_axial_range(cone))
    if any(not low - 2 * tolerance <= float(first.axial(point)) <= high + 2 * tolerance for point in ends):
        return False
    events = [_point_at(first, fs, turned, z) for z in _axial_range(cone) for angle, _m in plan.bound_roots(z)
              for turned, _k in circle_angles([(angle, 1)], lo + margin, hi - margin, 0.0)]
    if not any(abs(arc.sweep_angle) >= TWO_PI - margin for arc in ellipse.curves):
        near, far = sorted(map(float, stations), key=abs)
        for angle in (lo, hi):
            s = section.station(angle)
            if s * far > 0 and abs(near) + tolerance < abs(s) < abs(far) - tolerance:
                events.append(_point_at(first, fs, angle, s - float(exact(first.radius) / section.slope)))
    return all(min(np.linalg.norm(point - end) for end in ends) <= tolerance for point in events)


def _arc_on_cone(arc, plan, slack):
    """Whether an elliptic arc is proved to stay within ``slack`` of the cone, from samples and its curvature."""
    first = plan.first
    axis, origin = np.asarray(first.axis), np.asarray(first.origin)
    # rho^2 - r^2 is a trigonometric polynomial of degree 2 in the parameter
    m = np.eye(3) - (1 + first.slope ** 2) * np.outer(axis, axis)
    u, v = np.asarray(arc.u_vector), np.asarray(arc.v_vector)
    linear = m @ (np.asarray(arc.center) - origin) - float(first.radius) * first.slope * axis
    bend = 2 * (abs(linear @ u) + abs(linear @ v)) + 2 * (abs(u @ m @ u - v @ m @ v) + 2 * abs(u @ m @ v))
    for count in (9, 65, 513):
        points = arc.evaluate(np.linspace(0.0, 1.0, count)) - origin
        axial = points @ axis
        radius = np.abs(float(first.radius) + first.slope * axial)
        rho = np.linalg.norm(points - axial[:, None] * axis, axis=1)
        value = np.abs(rho * rho - radius * radius)
        scale = max(float((rho + radius).min()), slack)
        if value.max() > slack * scale:
            return False
        if value.max() + bend * (arc.sweep_angle / (count - 1)) ** 2 / 8 <= slack * scale:
            return True
    return False


def rounded_steep_section(first_surface, second_surface, tolerance):
    """Whether eight roundings move a plane/cone section along the rulings by ``tolerance``.

    The search for the crossings of such a chart with a face boundary can miss them, although the chart itself holds
    the section: a caller compares what it found with :func:`section_chords`.
    """
    plane, cone = _plane_first(first_surface, second_surface)
    if not isinstance(plane, Plane) or not isinstance(cone, Cone):
        return False
    normal, axis, origin = (np.asarray(value, dtype=float) for value in (plane.normal, cone.axis, cone.origin))
    r0, r1, height = float(cone.radius_start), float(cone.radius_end), float(cone.height)
    slope = (r1 - r0) / height
    if not slope:
        return False
    far = max(r0, r1) / abs(slope)                           # the largest station
    lean = float(normal @ (origin - np.asarray(plane.origin))) - r0 / slope * float(normal @ axis)      # c, to rounding
    size = (1 + abs(slope)) * (float(np.abs(origin).max()) + max(r0, r1) + 2 * (1 + abs(slope)) * height)
    if abs(lean) * tolerance > 16 * _EPS * size * (far + tolerance):
        return False                                         # twice the bound below: ordinary pairs stop here
    plan = get_plan(RuledSupport.from_surface(cone), plane)
    if plan.hp[2].is_zero():
        return False
    section = _ApexSection(plane, plan)
    if tangent_ruling(plane, cone, plan, tolerance) is not None:
        return True                                          # one line stands for the two arms beside it
    return any(s and section.crosses(s) and 8 * section.noise(s) * math.hypot(1.0, plan.first.slope) > tolerance
               for s in map(plan.first.exact_station, _axial_range(cone)))


def section_rounding(first_surface, second_surface):
    """``f(station above the first rim)``: how far one rounding, of the angle or of a coordinate, moves the section
    along the ruling."""
    plane, cone = _plane_first(first_surface, second_surface)
    plan = get_plan(RuledSupport.from_surface(cone), plane)
    section, first = _ApexSection(plane, plan), plan.first
    reach = math.hypot(1.0, first.slope)
    return lambda z: section.noise(first.exact_station(z)) * reach + _coordinate_rounding(cone)


def ellipse_arcs(first_surface, second_surface, tolerance):
    """The arcs of the ellipse route that lie on the cone; whether they hold the whole section is not decided here."""
    plane, cone = _plane_first(first_surface, second_surface)
    plan = get_plan(RuledSupport.from_surface(cone), plane)
    ellipse = None if plan.pole_roots() else _plane_cone_ellipse(plane, cone, plan, tolerance, None)
    return () if ellipse is None else tuple(arc for arc in ellipse.curves if _arc_on_cone(arc, plan, tolerance))


def arc_on_cone(plane, cone, arc, tolerance):
    """Whether an elliptic arc is proved to stay within ``tolerance`` of the cone."""
    return _arc_on_cone(arc, get_plan(RuledSupport.from_surface(cone), plane), tolerance)


def certified_steep_lines(first_surface, second_surface, tolerance):
    """The two arms of a plane/cone section as segments from end to end of the cone, or None where not certified."""
    plane, cone = _plane_first(first_surface, second_surface)
    plan = get_plan(RuledSupport.from_surface(cone), plane)
    section = _ApexSection(plane, plan)
    ends = [plan.first.exact_station(z) for z in _axial_range(cone)]
    if not all(s and section.crosses(s) for s in ends) or not section.straight(
            *ends, _chord_budget(cone, tolerance)):
        return None
    apex_z = exact(plan.first.radius) / section.slope
    return tuple(tuple(section.point(plan, side, s, apex_z) for s in ends) for side in (-1.0, 1.0))


def _plane_first(a, b):
    return (a, b) if isinstance(a, Plane) else (b, a)


def _exact_root(value):
    """The square root of a non-negative Fraction to 200 bits below the leading one of its numerator."""
    shift = 200 + max(0, value.denominator.bit_length() - value.numerator.bit_length())
    return Fraction(math.isqrt((value.numerator * value.denominator) << (2 * shift)), value.denominator << shift)


def section_chords(first_surface, second_surface, tolerance, cancellation_check=None, *, rounded=True, judge=None):
    """Chords that follow the whole plane/cone section between the two ends of the cone, at any angle.

    Each is proved to lie within ``tolerance`` of the section, and the section within ``tolerance`` of them: two faces
    that hold no part of a chord have no crossing. For a section whose curves are not certified; a typed refusal where
    the chords are not either. ``rounded=False`` leaves the rounding of the coordinates to the caller.

    ``judge(start, end, middle, bound)`` may settle a longer stretch, which lies within ``bound`` of its chord and
    holds the point ``middle``: True yields it as it is, with a third item, False drops it, None has it refined.
    """
    plane, cone = _plane_first(first_surface, second_surface)
    plan = get_plan(RuledSupport.from_surface(cone), plane)
    section, first = _ApexSection(plane, plan), plan.first
    apex_z = exact(first.radius) / section.slope
    low, high = sorted(first.exact_station(z) for z in _axial_range(cone))
    if plan.hp[2].is_zero() or low * high < 0 or not section.a2:
        raise GeometryError(NEAR_APEX_REFUSAL)
    a = _exact_root(section.a2)
    tolerance = _chord_budget(cone, tolerance) if rounded else tolerance
    reach, bound = exact(math.hypot(1.0, first.slope) * (1 + 1e-9)), exact(tolerance)

    def small(s, end):
        """Whether the section from ``s`` to its turn at ``end`` lies within the tolerance of the chord across it."""
        width = section.slope ** 2 * section.q(s) * 4             # (A * the width between the two arms)^2
        room = bound - abs(end - s) * reach
        return room > 0 and width <= section.a2 * room * room

    def at(s, side):
        return section.point(plan, side, s, apex_z)

    turns = [end / root for end, root in ((-section.c, section.b0 + a), (section.c, a - section.b0)) if root]
    stops = [low, *sorted(t for t in turns if low < t < high), high]
    for u, v in zip(stops, stops[1:]):
        if section.q((u + v) / 2) <= 0:
            continue                                              # no section between these stations
        ends = []
        for end, inner in ((u, v), (v, u)):
            if section.q(end) > 0 and end not in turns:
                ends.append(end)
                continue
            _poll(cancellation_check)
            s = (end + inner) / 2
            while not (section.q(s) > 0 and small(s, end)):
                _poll(cancellation_check)
                s = (end + s) / 2
                if abs(end - s) * (1 << 160) < abs(end - inner):
                    raise GeometryError(NEAR_APEX_REFUSAL)
            _poll(cancellation_check)
            yield at(s, -1.0), at(s, 1.0)
            ends.append(s)
        todo = [(*ends, side) for side in (-1.0, 1.0)]
        while todo:
            _poll(cancellation_check)
            s0, s1, side = todo.pop()
            if section.straight(s0, s1, tolerance):
                yield at(s0, side), at(s1, side)
                continue
            middle = (s0 + s1) / 2
            verdict = None if judge is None else judge(at(s0, side), at(s1, side), at(middle, side),
                                                       section.bend(s0, s1))
            if verdict:
                yield at(s0, side), at(s1, side), True
            elif verdict is None:                                 # ends: the bound falls with the square of the length
                todo += [(s0, middle, side), (middle, s1, side)]


def _plane_through_apex(plane, cone, plan, tolerance, check):
    """The plane contains the apex: the section is the generators it contains (or just the apex)."""
    first = plan.first
    start, sweep = float(cone.start_angle), float(cone.sweep_angle)
    lo, hi = sorted((start, start + sweep))
    tol = tolerance / max(1.0, _max_radius(cone))
    roots = plan.pole_roots()                                   # B(theta) = 0: generators inside the plane
    segments = []
    fs = plan.floats()
    z_lo, z_hi = _axial_range(cone)
    for angle in _in_range(roots, lo, hi, tol):
        a = np.asarray(first.axis)
        c, s = math.cos(angle), math.sin(angle)
        rows = fs.d_rows
        direction = np.asarray(rows[0]) + c * np.asarray(rows[1]) + s * np.asarray(rows[2])
        ring = np.asarray(first.origin) + first.radius * (c * np.asarray(first.radial_direction)
                                                          + s * np.asarray(first.circumferential_direction))
        start_point, end_point = ring + z_lo * direction, ring + z_hi * direction
        if not angular_section_contains(cone, (start_point + end_point) / 2, tolerance, tol):
            continue
        if np.linalg.norm(end_point - start_point) <= tolerance:
            continue
        if any(np.linalg.norm(np.asarray(a) - start_point) <= tolerance and np.linalg.norm(np.asarray(b) - end_point) <= tolerance
               for a, b in segments):
            continue                                            # the seam of a full turn lists its generator twice
        segments.append((tuple(start_point), tuple(end_point)))
    points = []
    if not segments:
        apex = _finite_cone_apex(cone)
        if apex is not None and _contains_apex_contact(cone, apex, tolerance):
            points.append(tuple(map(float, apex)))
    return SupportIntersection(segments=tuple(segments), points=tuple(points))


def _plane_cone_ellipse(plane, cone, plan, tolerance, check):
    """A plane crossing every generator of a nappe: build the ellipse exactly and cut it at the events.

    ``None`` where its centre cannot be computed; :func:`_ellipse_holds` tells whether the result is usable."""
    first = plan.first
    origin = np.asarray(first.origin)
    axis = np.asarray(first.axis)
    e1 = np.asarray(first.radial_direction)
    e2 = np.asarray(first.circumferential_direction)
    radius, slope = first.radius, first.slope
    normal = np.asarray(plane.normal)
    offset = float(normal @ (np.asarray(plane.origin) - origin))
    # in-plane orthonormal basis
    seed = e1 - (e1 @ normal) * normal
    if np.linalg.norm(seed) < 1e-3:
        seed = e2 - (e2 @ normal) * normal
    w_u = seed / np.linalg.norm(seed)
    w_v = np.cross(normal, w_u)
    basis = np.column_stack((w_u, w_v))
    m_full = np.eye(3) - (1 + slope * slope) * np.outer(axis, axis)
    l_full = -radius * slope * axis
    c_full = -radius * radius
    p0 = offset * normal
    m2 = basis.T @ m_full @ basis
    l2 = basis.T @ (m_full @ p0 + l_full)
    c2 = float(p0 @ m_full @ p0 + 2 * l_full @ p0 + c_full)
    try:
        center2 = -np.linalg.solve(m2, l2)
    except np.linalg.LinAlgError:
        return None                                          # a parabola to rounding
    q0 = c2 + float(l2 @ center2)
    eigenvalues, vectors = np.linalg.eigh(m2)
    if np.any(eigenvalues * (-q0) <= 0):
        return SupportIntersection()                              # no real ellipse for this nappe pair
    semi = np.sqrt(-q0 / eigenvalues)
    center = origin + p0 + basis @ center2
    u_vec = semi[0] * (basis @ vectors[:, 0])
    v_vec = semi[1] * (basis @ vectors[:, 1])
    if np.cross(u_vec, v_vec) @ normal < 0:
        v_vec = -v_vec
    # event points from the exact branch events, mapped to the ellipse parameter
    start, sweep = float(cone.start_angle), float(cone.sweep_angle)
    lo, hi = sorted((start, start + sweep))
    tol = tolerance / max(1.0, _max_radius(cone))
    fs = plan.floats()
    thetas = [lo, hi]
    for z in (0.0, float(cone.height)):
        thetas.extend(_in_range(plan.bound_roots(z), lo, hi, tol))
    u2, v2 = float(u_vec @ u_vec), float(v_vec @ v_vec)

    def psi_of(point):
        rel = point - center
        return math.atan2(float(rel @ v_vec) / v2, float(rel @ u_vec) / u2)

    if not all(fs.abc_scalar(float(t))[1] for t in thetas):
        return None                                          # an end on the pole: a parabola to rounding
    psis = sorted((psi_of(_point_at(first, fs, float(t), -fs.abc_scalar(float(t))[2] / fs.abc_scalar(float(t))[1]))
                   % TWO_PI) for t in thetas)
    full_turn = abs(abs(sweep) - TWO_PI) <= tol
    if full_turn and len(set(round(p, 9) for p in psis)) < 2:
        psis = sorted({*psis, (psis[0] + math.pi) % TWO_PI}) if psis else [0.0, math.pi]
    merged = _merge(psis, tol)
    if len(merged) == 1:
        merged = [merged[0], (merged[0] + math.pi) % TWO_PI]
        merged.sort()
    curves = []
    for index, begin in enumerate(merged):
        end = merged[(index + 1) % len(merged)]
        length = end - begin if end > begin else end + TWO_PI - begin
        if length <= tol:
            continue
        mid = begin + .5 * length
        point = center + u_vec * math.cos(mid) + v_vec * math.sin(mid)
        if not angular_section_contains(cone, point, tolerance, tol):
            continue
        curves.append(EllipticArc(tuple(center), tuple(u_vec), tuple(v_vec), begin, length))
    return SupportIntersection(curves=tuple(curves))


# ---------------------------------------------------------------------------
# Cone meeting a Cylinder or Cone


def _coaxial(a, b, tolerance):
    """``(sigma, offset)`` when the two ruled supports share an axis line, else ``None``."""
    ax, bx = np.asarray(a.axis), np.asarray(b.axis)
    if np.linalg.norm(np.cross(ax, bx)) > 64 * _EPS:
        return None
    delta = np.asarray(b.origin) - np.asarray(a.origin)
    along = float(delta @ ax)
    if np.linalg.norm(delta - along * ax) > tolerance:
        return None
    return (1.0 if float(ax @ bx) > 0 else -1.0), along


def _slope(surface):
    if isinstance(surface, Cone):
        return (float(surface.radius_end) - float(surface.radius_start)) / float(surface.height)
    return 0.0


def _ring_radius(surface):
    return float(surface.radius_start) if isinstance(surface, Cone) else float(surface.radius)


def _coaxial_rings(a, b, relation, tolerance, check):
    """Use the exact common patch when the paired supports have an isolated ring."""
    sigma, along = relation
    ka, kb = _slope(a), _slope(b)
    ra, rb = _ring_radius(a), _ring_radius(b)
    denominator = ka - kb * sigma
    constant = ra - rb + kb * sigma * along
    scale = max(1.0, ra, rb)
    if abs(denominator) <= 64 * _EPS * max(1.0, abs(ka), abs(kb)):
        return SupportIntersection(coincident=abs(constant) <= tolerance)
    from .r4_coaxial_cone_section import coaxial_section

    section = coaxial_section(a, b, tolerance, check)
    if section is None:
        entities = tuple(sorted((definition_checksum(a), definition_checksum(b))))
        raise AngularPatchRefusal("uncertified_coaxial_support", entities)
    if not _r4_contexts_off():
        # A context on: main's ring is never published, so it is not built (its construction can raise on a
        # section the exact route has proved empty).
        return section
    # Owner decision 111 (A8): with both R4 contexts off main's ring is built as main builds it (raising where
    # main raises) and published unchanged (its bits) when the exact section has the same single ring over the
    # same stored angles within the tolerance.
    legacy = _legacy_coaxial_ring(a, b, sigma, along, ka, ra, constant, denominator, tolerance)
    if legacy is not None and _same_ring(legacy, section, tolerance):
        return legacy
    return section


def _r4_contexts_off():
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled
    return not (angular_patch_enabled() or trim_membership_enabled())


def _legacy_coaxial_ring(a, b, sigma, along, ka, ra, constant, denominator, tolerance):
    """Main's ``_coaxial_rings`` ring (``a`` the Cone), or None where main published no single ring."""
    z = -constant / denominator
    radius = ra + ka * z
    if radius <= tolerance:
        return None
    za_lo, za_hi = _axial_range(a)
    zb = sigma * (z - along)
    zb_lo, zb_hi = _axial_range(b)
    if not (za_lo - tolerance <= z <= za_hi + tolerance and zb_lo - tolerance <= zb <= zb_hi + tolerance):
        return None
    center = np.asarray(a.origin) + z * np.asarray(a.axis)
    arc = EllipticArc(tuple(center), tuple(radius * np.asarray(a.radial_direction)),
                      tuple(radius * np.asarray(a.circumferential_direction)),
                      float(a.start_angle), float(a.sweep_angle))
    return SupportIntersection(curves=(arc,))


def _same_ring(legacy, section, tolerance):
    """Exactly: ``section`` is one arc over the same stored angles as main's, and every point of main's arc is
    within ``tolerance`` of the section's point at the same angle (the L1 sum of the center and both semi-axis
    differences bounds that distance)."""
    if section.coincident or section.points or section.segments or len(section.curves) != 1:
        return False
    (mine,), (theirs,) = legacy.curves, section.curves
    if not isinstance(theirs, EllipticArc):
        return False
    if (float(mine.start_angle), float(mine.sweep_angle)) != (float(theirs.start_angle), float(theirs.sweep_angle)):
        return False
    gap = sum(abs(x - y) for field in ("center", "u_vector", "v_vector")
              for x, y in zip(exact_vector(getattr(mine, field)), exact_vector(getattr(theirs, field)), strict=True))
    return gap <= exact(tolerance)


_FIRST_CHOICE = {}
_FIRST_CHOICE_LOCK = threading.Lock()   # insertion and eviction are one step, so the size bound holds between threads


def _prefer_first(a, b):
    """Which of two ruled supports should supply the angle: the one whose branches fold least."""
    key = (ruled_support(a), QuadricSupport.from_surface(a), ruled_support(b), QuadricSupport.from_surface(b))
    choice = _FIRST_CHOICE.get(key)
    if choice is None:
        costs = []
        for first, second in ((a, b), (b, a)):
            plan = get_plan(ruled_support(first), second)
            costs.append(sum(m for _a, m in plan.discriminant_roots()) + 2 * len(plan.pole_roots()))
        choice = costs[0] <= costs[1]
        with _FIRST_CHOICE_LOCK:
            _FIRST_CHOICE[key] = choice
            if len(_FIRST_CHOICE) > 4096:
                _FIRST_CHOICE.pop(next(iter(_FIRST_CHOICE)), None)
    return choice


def _parabolic(surface):
    """A quadratic Bezier extrusion: a parabolic cylinder, a quadric without an angular chart of its own."""
    return (isinstance(surface, ExtrudedSurface) and isinstance(surface.directrix, BezierDirectrix)
            and surface.directrix.degree == 2)


def quadric_pair_support(a, b, *, tolerance=1e-10, cancellation_check=None):
    """Exact support intersection of two ruled quadrics given as Cylinder, Cone, extruded-ellipse or quadratic
    Bezier extrusion patches (the last only as the second support: its chart is polynomial, not angular)."""
    for surface in (a, b):
        if not (isinstance(surface, (Cylinder, Cone)) or (isinstance(surface, ExtrudedSurface) and (
                isinstance(surface.directrix, EllipseDirectrix) or _parabolic(surface)))):
            raise GeometryError("a quadric pair needs Cylinders, Cones, extruded ellipses or quadratic Bezier "
                                "extrusions")
    if _parabolic(a) and _parabolic(b):
        raise GeometryError("two parabolic extrusions of different directions are unsupported: neither has an "
                            "angular chart for the exact branch engine")
    if _parabolic(a) or _parabolic(b):
        first, second = (b, a) if _parabolic(a) else (a, b)
    else:
        first, second = (a, b) if _prefer_first(a, b) else (b, a)
    return charts_support(first, second, tolerance=tolerance, cancellation_check=cancellation_check)


def cone_support(a, b, *, tolerance=1e-10, cancellation_check=None):
    """Exact support intersection for a pair that includes a Cone.

    ``a`` and ``b`` may be given in either order. The result is a
    :class:`~anygeometry.analytic_supports.SupportIntersection`.
    """
    if isinstance(b, Cone) and not isinstance(a, Cone):
        a, b = b, a
    if not isinstance(a, Cone):
        raise GeometryError("cone_support needs a Cone")
    if isinstance(b, Plane):
        return plane_cone_support(b, a, tolerance=tolerance, cancellation_check=cancellation_check)
    if not isinstance(b, (Cylinder, Cone)):
        raise GeometryError("a Cone meets a Plane, Cylinder or Cone")
    from .r4_support_events import admit_r4_inputs
    admit_r4_inputs((a, b), tolerance, what="cone pair")                     # decision 104; no-op with R4 off
    if angular_patch_enabled():
        from .r4_cone_support import certified_parallel_section

        section = certified_parallel_section(a,b,tolerance,lambda: _poll(cancellation_check))
        if section is not None:
            return section
    else:
        relation = _coaxial(RuledSupport.from_surface(a), RuledSupport.from_surface(b), tolerance)
        if relation is not None:
            return _coaxial_rings(a, b, relation, tolerance, lambda: _poll(cancellation_check))
    first, second = (a, b) if _prefer_first(a, b) else (b, a)
    return charts_support(first, second, tolerance=tolerance, cancellation_check=cancellation_check)
