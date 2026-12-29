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


def plane_cone_support(plane, cone, *, tolerance=1e-10, cancellation_check=None):
    """Exact plane/cone intersections inside the cone's native rectangle.

    Ellipses and circles are :class:`EllipticArc`; hyperbola and parabola branches are
    :class:`QuadricIntersectionCurve` charts split at the generators parallel to the
    plane; a plane through the apex gives generator segments or the apex point.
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
    if not plan.pole_roots():
        return _plane_cone_ellipse(plane, cone, plan, tolerance, cancellation_check)
    return charts_support(cone, plane, tolerance=tolerance, cancellation_check=cancellation_check)


NEAR_APEX_REFUSAL = ("a plane that passes close to the apex of a cone meets it in a curve that is not certified at "
                     "this tolerance")


def steep_section(plane, cone, tolerance, edges=()):
    """The :class:`SteepSection` of a plane with a cone patch with some edges, for the pairs in which
    :func:`plane_cone_support` finds nothing."""
    if angular_patch_enabled():
        return None
    numbers = np.array((*plane.normal, *cone.axis, *cone.origin, *plane.origin, cone.radius_start, cone.radius_end,
                        cone.height, cone.start_angle, cone.sweep_angle), dtype=float)
    if not np.isfinite(numbers).all() or not cone.height or not np.any(numbers[:3]) or not np.any(numbers[3:6]):
        raise GeometryError(NEAR_APEX_REFUSAL)
    return SteepSection(plane, cone, tolerance, edges) if cone.radius_start != cone.radius_end else None


class SteepSection:
    """The section ``B(t) s + c = 0`` of a plane with a cone, ``B = b0 + b1 cos t + b2 sin t``, ``s`` from the apex.

    The numbers are exact. With ``A^2 = b1^2 + b2^2`` and ``t = phi + tau`` a ruling station ``s`` is met where
    ``cos(tau) = -(c/s + b0)/A``: at ``tau`` and ``-tau``, the two arms, or not at all. ``s cos(tau)`` is affine in
    ``s`` and ``A s |sin(tau)|`` is the root of ``Q(s) = A^2 s^2 - (c + b0 s)^2``, so a stretch of an arm differs from
    the straight line between its ends by the interpolation error of ``sqrt(Q)`` alone.
    """

    def __init__(self, plane, cone, tolerance, edges=()):
        self.cone = cone
        self.first = first = RuledSupport.from_surface(cone)
        normal, slope = exact_vector(plane.normal), exact(first.slope)
        axis, radial, transverse = map(exact_vector, (first.axis, first.radial_direction,
                                                      first.circumferential_direction))
        self.apex_z = exact(first.radius) / slope
        offset = tuple(o - self.apex_z * a - p for o, a, p in zip(exact_vector(first.origin), axis,
                                                                  exact_vector(plane.origin), strict=True))
        self.slope, self.b0, self.c = slope, exact_dot(normal, axis), exact_dot(normal, offset)
        b1, b2 = slope * exact_dot(normal, radial), slope * exact_dot(normal, transverse)
        self.a2, self.phi = b1 * b1 + b2 * b2, math.atan2(float(b2), float(b1))
        self.lean, self.normal = math.hypot(1.0, first.slope), np.asarray(plane.normal, dtype=float)
        self.tolerance = tolerance
        self.rounding = 32 * _EPS * (max(abs(float(value)) for value in first.origin) + _max_radius(cone)
                                     + abs(float(cone.height)))             # of the coordinates of a point
        # the edges of the face as they were drawn may reach beyond the nominal patch
        before, after, below, above = self._beyond(edges) if edges else (0, 0, 0, 0)
        self.angles = cone.start_angle - before, cone.start_angle + cone.sweep_angle + after
        low, high = map(first.exact_station, _axial_range(cone))
        self.ends = [low - below, high + above]
        self.tangent = self._tangent()

    def q(self, s):
        return self.a2 * s * s - (self.c + self.b0 * s) ** 2

    def at_tip(self, s):
        return abs(float(s)) * self.lean <= self.tolerance

    def point(self, side, s):
        """The point of the arm on one ``side`` of ``phi`` at the station ``s``; at a turn both sides are one."""
        return self._on_cone(self.phi + side * self._tau(s), s)

    def _tau(self, s):
        # cos(tau) = -(c/s + b0)/A; the sine is taken from Q, which does not cancel next to phi
        return math.atan2(math.sqrt(max(0.0, float(self.q(s)))), -float((self.c + self.b0 * s) * (1 if s > 0 else -1)))

    def _on_cone(self, angle, s):
        first = self.first
        out = math.cos(angle) * np.asarray(first.radial_direction) + math.sin(angle) * np.asarray(
            first.circumferential_direction)
        return tuple(map(float, np.asarray(first.origin) + float(s - self.apex_z) * np.asarray(first.axis)
                         + float(self.slope * s) * out))

    def _gap(self, s):
        """How far the rim at the station ``s`` stays clear of the plane; negative, its depth, where it is crossed."""
        level, reach = abs(self.c + self.b0 * s), self.a2 * s * s
        size = float(level) + math.sqrt(float(reach))
        return float(level * level - reach) / size if size else 0.0

    def _lowest(self, s):
        """The angle of the point of that rim nearest to the plane."""
        return self.phi + (math.pi if (self.c + self.b0 * s) * s > 0 else 0.0)

    def _tangent(self):
        """The ruling along which the plane touches the cone, or None.

        Both rims come within the tolerance of the plane, at the same angle, and cross it by no more than a few ulp of
        their coordinates. The ruling through the two nearest points then lies within the tolerance of both surfaces. A
        last digit of the stored corners decides whether the plane cuts the cone, touches it or misses it, so the
        ruling is the answer in all three cases. A deeper plane has two arms of its own beside it."""
        # a small rim has no angle to compare: all of it has to lie within the tolerance of the plane
        reach = math.sqrt(float(self.a2))
        wide = [s for s in self.ends if reach * abs(float(s)) > 4 * self.tolerance]
        if not wide or any(abs(float(self.c + self.b0 * s)) + reach * abs(float(s)) > self.tolerance
                           for s in self.ends if s not in wide):
            return None
        if any(not -self.rounding / 4 <= self._gap(s) <= self.tolerance for s in wide):
            return None
        angles = {self._lowest(s) for s in wide}
        return tuple(self._on_cone(angle, s) for angle in angles for s in self.ends) if len(angles) == 1 else None

    def width(self):
        """The largest distance of the section from the ruling ``tangent``."""
        stations = [*self.ends]
        if self.a2 != self.b0 * self.b0:                          # where Q has its extreme value
            top = self.b0 * self.c / (self.a2 - self.b0 * self.b0)
            stations += [top] if min(self.ends) < top < max(self.ends) else []
        return abs(float(self.slope)) * math.sqrt(max(0.0, *(float(self.q(s) / self.a2) for s in stations)))

    def heights(self, begin, end, s0, s1):
        """The least and the largest height above the plane of the points of the cone between two angles and stations,
        and how much of it each of the two makes."""
        turns = [(angle - self.phi) / math.pi for angle in (begin, end)]
        cosines = [math.cos(math.pi * turn) for turn in turns]
        inner = range(math.ceil(min(turns)), math.floor(max(turns)) + 1)
        cosines += [1.0] * any(k % 2 == 0 for k in inner) + [-1.0] * any(k % 2 for k in inner)
        size = math.sqrt(float(self.a2))
        ends = [[float(self.c + self.b0 * s) + size * float(s) * c for c in (min(cosines), max(cosines))] for s in (s0, s1)]
        return (min(map(min, ends)), max(map(max, ends)), max(abs(a - b) for a, b in ends),
                max(abs(a - b) for a, b in zip(*ends)))

    def _beyond(self, curves):
        """How far some curves on the cone reach beyond its nominal patch: before and after its angles, below and above its
        stations, or 0 within the rounding of the coordinates.

        A line and an arc are extreme at an end or where the slope of the angle or of the station is zero, a sinusoid along
        an arc. A Bezier curve is sampled, and what it can bend between two samples by its controls is added. Any other
        curve is taken by the boxes that it gives for its pieces, halved where they reach beyond the patch."""
        from .arrangement_geometry import BezierPath, LinePath
        first, cone = self.first, self.cone
        axis, rows, sags = np.asarray(first.axis, dtype=float), [], []
        for curve in curves:
            stations, sag = (0., 1.), np.zeros(3)
            if type(curve) is EllipticArc:
                centre = np.asarray(curve.center) - np.asarray(first.origin)
                u, v, start, sweep = np.asarray(curve.u_vector), np.asarray(curve.v_vector), curve.start_angle, curve.sweep_angle
                turn = lambda a, b: float(np.cross(a, b) @ axis)
                level = math.hypot(turn(centre, u), turn(centre, v))
                angles = [math.atan2(float(v @ axis), float(u @ axis)) + k * math.pi for k in (0, 1)]
                if level and abs(turn(u, v)) <= level:       # turn(centre, v) cos - turn(centre, u) sin + turn(u, v) = 0
                    middle, half = math.atan2(-turn(centre, u), turn(centre, v)), math.acos(-turn(u, v) / level)
                    angles += [middle - half, middle + half]
                stations += tuple(t for angle in angles for t in [(angle - start) % math.copysign(math.tau, sweep) / sweep] if t < 1)
            elif type(curve) is BezierPath:
                stations = np.linspace(0., 1., 65)
                controls = np.asarray(curve.controls, dtype=float)
                n = len(controls) - 1
                sag = n * (n - 1) * np.abs(np.diff(controls, 2, axis=0)).max(axis=0, initial=0.) / (8 * 64 ** 2)
            elif type(curve) is not LinePath:
                centres, halves = self._boxes_beyond(curve)
                rows += centres
                sags += halves
                continue
            rows += [curve.evaluate(t) for t in stations]
            sags += [sag] * len(stations)
        before, after, below, above = self._excess(rows, sags)
        return ((before, after) if cone.sweep_angle > 0 else (-after, -before)) + tuple(
            Fraction(excess) if excess > self.rounding else 0 for excess in (below, above))

    def _boxes_beyond(self, curve):
        """Boxes, as centres and halves, that together hold a curve, small where it is beyond the patch."""
        todo, centres, halves = [(0., 1.)], [], []
        while todo:
            lower, upper = todo.pop(0)
            low, high = (np.asarray(end, dtype=float) for end in curve.bounds(lower, upper))
            centre, half = (low + high) / 2, (high - low) / 2
            if len(todo) + len(centres) < 256 and lower < (lower + upper) / 2 < upper and half.max() > self.rounding and max(
                    self._excess([centre], [half])) > 0:
                todo += [(lower, (lower + upper) / 2), ((lower + upper) / 2, upper)]
            else:
                centres.append(centre)
                halves.append(half)
        return centres, halves

    def _excess(self, rows, sags):
        """How far points with a box around each reach beyond the patch: before and after its angles in the direction of the
        sweep, below and above its stations.

        The angles of a box whose centre is within 4 tolerances of the axis are counted from its half-size alone: with a
        half-size under 2 tolerances it may then count less than the angles it holds, also where it holds the axis."""
        first, cone = self.first, self.cone
        axis = np.asarray(first.axis, dtype=float)
        rows, sags = np.asarray(rows, dtype=float) - np.asarray(first.origin, dtype=float), np.asarray(sags)
        z, x, y = (rows @ np.asarray(v, dtype=float) for v in (first.axis, first.radial_direction, first.circumferential_direction))
        low, high = _axial_range(cone)
        middle, half = cone.start_angle + cone.sweep_angle / 2, abs(cone.sweep_angle) / 2
        wide = np.hypot(x, y)
        turns = (np.arctan2(y, x) - middle + math.pi) % (2 * math.pi) - math.pi
        turns = np.where(wide > 4 * self.tolerance, turns, 0.)
        wide = np.maximum(wide, 4 * self.tolerance)
        bent, sagged = 2 * np.linalg.norm(sags, axis=1) / wide, sags @ np.abs(axis)
        bent = np.where(bent < 1, bent, math.pi)             # every angle from a half-size of half ``wide`` on
        before, after = (float(max(0., np.max(side * turns + bent - half - self.rounding / wide))) for side in (-1, 1))
        return before, after, max(0., float(low - (z - sagged).min())), max(0., float((z + sagged).max() - high))

    def strip(self, begin, end, s0, s1):
        """Where the cone between two angles and stations is within the tolerance of the plane: the ends of a chord, a
        point of the cone beside its middle, and how far from the chord a point of that strip can be. None where the
        strip is not followed by one angle at each station.

        With ``u = t - phi`` the height ``h`` is met at ``cos(u) = -b0/A + (h - c)/(A s)``. So ``u`` is monotone in ``s``,
        ``|u'| <= U = |h - c|/(A s^2 |sin(u)|)`` and ``|u''| <= U (2/s + U/|sin(u)|)``, which bounds its distance from the
        line between its ends; and the point of the cone at an angle linear in ``s`` has a second derivative of at most
        ``r' (2 |u'| + s u'^2)``."""
        size, tolerance = math.sqrt(float(self.a2)), self.tolerance + self.rounding
        # From the station ``at``: that of a cone that is nearly a cylinder is so large that its rounding is metres
        at = (Fraction(s0) + Fraction(s1)) / 2
        level, base = float(self.c + self.b0 * at), size * float(at)
        s0, s1 = float(s0 - at), float(s1 - at)
        branch = math.floor(min(begin - self.phi, end - self.phi) / math.pi)
        turned = [min(max(angle - self.phi, branch * math.pi), (branch + 1) * math.pi) for angle in (begin, end)]
        if max(begin - self.phi, end - self.phi) > (branch + 1) * math.pi or not size or s0 == s1:
            return None
        rows = [(level + base * math.cos(u), float(self.b0) + size * math.cos(u)) for u in turned]   # height at an end: p + q s
        held = [s for s in (s0, s1) if min(p + q * s for p, q in rows) <= tolerance
                and max(p + q * s for p, q in rows) >= -tolerance]
        held += [s for p, q in rows if q for h in (-tolerance, tolerance) for s in [(h - p) / q]
                 if min(s0, s1) < s < max(s0, s1)]
        if len(held) < 2 or max(held) == min(held) or (float(at) + s0) * (float(at) + s1) <= 0:
            return None
        a, b = min(held), max(held)
        cosines = [[(h - level - float(self.b0) * s) / (base + size * s) for h in (-tolerance, tolerance)] for s in (a, b)]
        if any(abs(value) >= 1 for row in cosines for value in row):
            return None
        turns = [[math.pi * branch + math.acos(value) if branch % 2 == 0 else math.pi * (branch + 1) - math.acos(value)
                  for value in row] for row in cosines]
        sine = min(math.sqrt((1 - value) * (1 + value)) for row in cosines for value in row)
        near, wide, long = *sorted((abs(float(at) + a), abs(float(at) + b))), b - a
        most = (abs(float(self.c)) + tolerance) / (size * near * near * sine)
        ends = [self.phi + sum(row) / 2 for row in turns]
        off = max(abs(row[0] - row[1]) / 2 for row in turns) + most * (2 / near + most / sine) * long * long / 8
        turn, rim = abs(ends[1] - ends[0]), abs(float(self.slope))
        return (*(self._on_cone(angle, at + Fraction(s)) for angle, s in zip((*ends, sum(ends) / 2), (a, b, (a + b) / 2))),
                rim * wide * off + rim * (2 * turn * long + wide * turn * turn) / 8)

    def lowest_ruling(self):
        """The ruling of the cone nearest to the plane."""
        wide = max(self.ends, key=abs)
        return tuple(self._on_cone(self._lowest(wide), s) for s in self.ends)

    def level(self):
        """Whether both rims lie in the direction of the plane to four times the tolerance: a plate square to the axis.
        :func:`plane_cone_support` finds the circle of such a plate, and drops less than the tolerance of it."""
        return math.sqrt(float(self.a2)) * max(abs(float(s)) for s in self.ends) <= 4 * self.tolerance

    def touches(self):
        """The points where the plane touches a rim from outside, or the tip of the cone, within the tolerance."""
        for s in () if self.tangent else self.ends:
            if self.at_tip(s):
                if abs(float(self.c + self.b0 * s)) <= self.tolerance:
                    yield self._on_cone(0.0, s)
            elif not self.level() and 0 <= self._gap(s) <= self.tolerance:
                yield self._on_cone(self._lowest(s), s)

    def lines(self):
        """Segments proved to lie within the tolerance of the whole section between the two ends of the cone, and the
        section within it of them; empty where the plane is proved to miss the cone there; None without a proof."""
        if self.tangent:
            return (self.tangent,)
        crossed = [s for s in self.ends if self.q(s) > 0 and not self.at_tip(s)]
        if not crossed:
            return None if self._reaches(*self.ends) else ()
        budget = self.tolerance - self.rounding
        if len(crossed) == 2:
            return (tuple(tuple(self.point(side, s) for s in self.ends) for side in (-1.0, 1.0))
                    if budget > 0 and self.straight(*self.ends, budget) else None)
        tip, = (s for s in self.ends if s not in crossed)
        if not self.at_tip(tip) or not self._straight_to_tip(budget):
            return None
        return tuple((self.point(side, crossed[0]), self._on_cone(0.0, exact(0.0))) for side in (-1.0, 1.0))

    def _reaches(self, s0, s1):
        """Whether the section has a point between two stations of one nappe, at any angle; one may be the apex."""
        if not self.c:
            return self.b0 * self.b0 < self.a2
        if not s0 or not s1:
            far = s0 or s1                                   # B runs from its value there to c/0, with the sign of c far
            value = self.c / far + self.b0
            return value * (1 if self.c * far > 0 else -1) < 0 or value * value < self.a2
        low, high = sorted(self.c / s + self.b0 for s in (s0, s1))
        return low < 0 < high or min(low * low, high * high) < self.a2

    def straight(self, s0, s1, tolerance):
        """Whether the arm between two crossed stations is proved to lie within ``tolerance`` of its chord.

        ``sqrt(Q)'' = -c^2 A^2 / Q^(3/2)`` and ``Q`` is smallest at an end, so the error of the chord is at most
        ``slope A c^2 (s1-s0)^2 / (8 min(Q)^(3/2))``. Points of the same station are compared: the bound holds both
        ways. Decided exactly, squared."""
        q = min(self.q(s0), self.q(s1))
        return self.slope ** 2 * self.a2 * self.c ** 4 * (s1 - s0) ** 4 <= 64 * q ** 3 * exact(tolerance) ** 2

    def _bend(self, s0, s1):
        """The bound of :meth:`straight` in metres, rounded up."""
        q = float(min(self.q(s0), self.q(s1)))
        rise = abs(float(self.slope)) * math.sqrt(float(self.a2)) * float(self.c * (s1 - s0)) ** 2
        return rise / (8 * q ** 1.5) * (1 + 1e-9) if q > 0 else math.inf

    def _straight_to_tip(self, tolerance):
        """Whether the section near the apex is proved to lie within ``tolerance`` of the two chords to the apex.

        A point at distance ``x`` in angle from the pole has the station ``|c|/|B| <= pi |c| / (B' x)`` with
        ``B'^2 = A^2 - b0^2``, so it is at most ``pi slope |c| / B'`` from the chord; the arms turn round within
        ``2 |c| A / B'^2`` of the apex."""
        pole2 = float(self.a2 - self.b0 * self.b0)
        if pole2 <= 0.0:
            return False
        c, a = abs(float(self.c)), math.sqrt(float(self.a2))
        return (math.pi * abs(float(self.slope)) * c / math.sqrt(pole2) + 2 * c * a / pole2 * self.lean) * (1 + 1e-9) <= tolerance

    def _turns(self):
        """The stations where the two arms meet: at ``phi`` and opposite to it."""
        a = _exact_root(self.a2)
        return tuple(-self.c / value if value else None for value in (self.b0 + a, self.b0 - a))

    def chords(self, tolerance, check, judge):
        """Chords that follow the whole section between the two ends of the cone, at any angle.

        Each is proved to lie within ``tolerance`` of the section, and the section within ``tolerance`` of them: two
        faces that hold no part of a chord have no crossing. ``judge(start, end, middle, bound)`` may settle a longer
        stretch, which lies within ``bound`` of its chord and holds the point ``middle``: True yields it as it is, with
        a third item, False drops it, None has it refined."""
        low, high = sorted(self.ends)
        reach, bound = exact(self.lean * (1 + 1e-9)), exact(tolerance)

        def small(s, end):
            """Whether the section from ``s`` to its turn at ``end`` lies within the tolerance of the chord across it."""
            room = bound - abs(end - s) * reach
            return room > 0 and 4 * self.slope ** 2 * self.q(s) <= self.a2 * room * room      # the width, squared

        turns = self._turns()
        stops = [low, *sorted(t for t in turns if t is not None and low < t < high), high]
        for u, v in zip(stops, stops[1:]):
            if self.q((u + v) / 2) <= 0:
                continue                                          # no section between these stations
            ends = []
            for end, inner in ((u, v), (v, u)):
                if self.q(end) > 0 and end not in turns:
                    ends.append(end)
                    continue
                s = (end + inner) / 2
                while not (self.q(s) > 0 and small(s, end)):
                    _poll(check)
                    s = (end + s) / 2
                    if abs(end - s) * (1 << 160) < abs(end - inner):
                        raise GeometryError(NEAR_APEX_REFUSAL)
                _poll(check)
                yield self.point(-1.0, s), self.point(1.0, s)
                ends.append(s)
            todo = [(*ends, side) for side in (-1.0, 1.0)]
            while todo:
                _poll(check)
                s0, s1, side = todo.pop()
                start, end = self.point(side, s0), self.point(side, s1)
                if self.straight(s0, s1, tolerance):
                    yield start, end
                    continue
                middle = (s0 + s1) / 2
                verdict = judge(start, end, self.point(side, middle), self._bend(s0, s1))
                if verdict:
                    yield start, end, True
                elif verdict is None:                             # ends: the bound falls with the square of the length
                    todo += [(s0, middle, side), (middle, s1, side)]

    def beside(self, point):
        """The point of the section at the station of ``point``, on the arm that is nearer to it."""
        s = exact(float(self.first.axial(np.asarray(point)))) + self.apex_z
        return min((self.point(side, s) for side in (-1.0, 1.0)), key=lambda other: math.dist(other, point))


def _exact_root(value):
    """The square root of a non-negative Fraction to 200 bits below the leading one of its numerator."""
    shift = 200 + max(0, value.denominator.bit_length() - value.numerator.bit_length())
    return Fraction(math.isqrt((value.numerator * value.denominator) << (2 * shift)), value.denominator << shift)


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
    """A plane crossing every generator of a nappe: build the ellipse exactly and cut it at the events."""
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
    center2 = -np.linalg.solve(m2, l2)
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
