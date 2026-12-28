"""Read-only member-axis events in the shared material arrangement engine."""
from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from fractions import Fraction
import math
import numpy as np

from .analytic_roots import isolate_real_roots, trigonometric_roots
from .arrangement_geometry import (LinePath, BezierPath, freeze_edge, plane_roots,
                                   point_parameters, curve_junctions)
from .exact_curves import EllipticArc, CylinderIntersectionCurve
from .branch_curves import BezierQuadricCurve
from .quadric_curves import QuadricIntersectionCurve
from .errors import GeometryError
from .exact_predicates import exact_vector
from .nurbs import NurbsSurface
from .material_arrangement import ArrangementPath, ArrangementPoint, _clip, segment_on_support
from .r4_trim_membership import trim_membership_enabled
from .structural import Orientation
from .surfaces import Cone, Cylinder, ExtrudedSurface, Plane


@dataclass(frozen=True, slots=True)
class MemberAxisArrangement:
    edge_id: int
    member_ids: tuple[int, ...]
    curve: object
    split_parameters: tuple[float, ...]
    world_tolerance: float


@dataclass(frozen=True, slots=True)
class MemberPointContact:
    face_id: int | None
    position: tuple[float, float, float]
    member_parameters: tuple[tuple[int, float], ...]
    edge_ids: tuple[int, ...]
    world_tolerance: float


@dataclass(frozen=True, slots=True)
class MemberRootEvent:
    """Immutable source operands for one finite member/cylinder contact."""
    edge_id: int
    member_ids: tuple[int, ...]
    curve: LinePath | BezierPath | EllipticArc
    trim: object
    root: object
    state: str
    tolerance: float
    arc_vertices: tuple | None = None


@dataclass(frozen=True, slots=True)
class MemberRootPoint(ArrangementPoint):
    event: MemberRootEvent = dataclass_field(kw_only=True)


@dataclass(frozen=True, slots=True)
class MemberRootContact(MemberPointContact):
    event: MemberRootEvent = dataclass_field(kw_only=True)


def member_endpoint_visit(use, use_index, edge_endpoint):
    """Identify a vertex visit in the oriented member's stored stations."""
    local = edge_endpoint if use.orientation is Orientation.FORWARD else 1-edge_endpoint
    station = use.parent_range.end if local else use.parent_range.start
    return use.member_id,use_index+local,station


def _member_root_endpoint_key(model, contact, visit_orders):
    event = contact.event
    root = event.root
    endpoint = root.parameter.lo
    if endpoint != root.parameter.hi or endpoint not in (0,1):
        return None
    edge = model.edges[event.edge_id]
    vertex = edge.end if endpoint else edge.start
    position = tuple(model.vertex_position(vertex))
    if (position != contact.position or any(box.lo != Fraction(value) or box.hi != Fraction(value)
                                          for box,value in zip(root.point,position,strict=True))):
        return None
    visits = []
    for use_id in model._edge_member_uses.get(edge.id,()):
        use = model.member_edge_uses[use_id]
        if use.member_id not in event.member_ids:
            continue
        if use.member_id not in visit_orders:
            visit_orders[use.member_id] = {item:index for index,item in
                                          enumerate(model.members[use.member_id].edge_use_ids)}
        visits.append(member_endpoint_visit(use,visit_orders[use.member_id][use_id],int(endpoint)))
    return contact.face_id,vertex,tuple(sorted(visits)),event.state


def require_member_junction_incidence(ordering, points, check):
    """Check the source before the certified cylinder embedding consumes a point."""
    from ._r4_curve_face import cylinder_line_roots, root_witness, ruled_bezier_roots
    from .r4_trim_membership import classify_point
    for point in points:
        check()
        if type(point) is not MemberRootPoint:
            ordering.refuse("junction_incidence", "generated point lacks certified cylinder incidence")
        event = point.event
        if event.trim is not ordering.trim or point.member_ids != event.member_ids:
            ordering.refuse("junction_incidence", "generated member point has a different source")
        if type(event.curve) is LinePath:
            roots = cylinder_line_roots(event.curve.start, event.curve.end, ordering.trim.support)
        elif type(event.curve) is BezierPath:
            roots = ruled_bezier_roots(event.curve.controls, ordering.trim.support, lambda: check() or False)
        elif type(event.curve) is EllipticArc:
            from .r4_support_events import arc_member_roots
            roots = arc_member_roots(event.curve, ordering.trim.support, event.tolerance, check,
                                     arc_vertices=event.arc_vertices)
        else:
            ordering.refuse("junction_incidence", "generated member point has no certified source curve")
        if roots is None or event.root not in roots:
            ordering.refuse("junction_incidence", "generated member point has a different source")
        station, world, _ = root_witness(event.root,event.tolerance)
        if (world != point.position or classify_point(ordering.trim,event.root.point,event.tolerance).state
                != event.state or event.state not in ("Interior","Boundary")):
            ordering.refuse("junction_incidence", "generated member point disagrees with its source")
        if (event.root.parameter.lo != event.root.parameter.hi
                or Fraction(station) != event.root.parameter.lo
                or any(box.lo != box.hi or Fraction(value) != box.lo
                       for value,box in zip(world,event.root.point,strict=True))):
            ordering.refuse("junction_incidence", "member root has no exact binary64 station or world point")




def bezier_contact_split_parameter(event, descendant, previous):
    """Transport a certified member station into its exact right descendant."""
    from .r4_trim_membership import TrimMembershipRefusal

    fraction = event.root.parameter.lo
    previous = Fraction(previous)
    parameter = (fraction - previous) / (1 - previous)
    levels = [tuple(tuple(map(Fraction, point)) for point in event.curve.controls)]
    while len(levels[-1]) > 1:
        levels.append(tuple(
            tuple((1-previous)*a + previous*b for a,b in zip(first, second, strict=True))
            for first,second in zip(levels[-1], levels[-1][1:])
        ))
    controls = tuple(level[-1] for level in reversed(levels))
    if (type(descendant) is not BezierPath or controls != descendant.controls
            or fraction != event.root.parameter.hi
            or not 0 < parameter < 1 or Fraction(float(parameter)) != parameter):
        raise TrimMembershipRefusal(event.trim.face_id, "junction_incidence",
                                    "member split has no exact descendant station")
    return float(parameter)


def _support_roots(curve, support, tolerance, check, *, certify_roots=True):
    """Main's support answer: ``None`` (curve on the support) or contact stations.

    On a cylinder the answer is main's float result, proved by
    ``r4_legacy_member_support`` or refused (R4 item E2). ``certify_roots=False``
    is for callers that only test for ``None``; a tuple is then main's float
    tuple, unchecked, which those callers reject.
    """
    from .nurbs import NurbsSurface, CurveOnSurface, _IDENTITY
    from .support_curves import PlaneNurbsCurve
    if isinstance(support, NurbsSurface):
        check()
        from .nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
        if isinstance(curve,NurbsSurfaceIntersectionCurve):
            curve.for_support(support)._shape()
            return None
        if ((isinstance(curve, CurveOnSurface) and curve.support == support
             and curve.transform == _IDENTITY)
                or (isinstance(curve, PlaneNurbsCurve) and curve.surface == support)):
            return None  # Exact declared support identity, no inverse or sampled residual.
        raise GeometryError('curve contacts on this NURBS support are not certified')
    if isinstance(support, ExtrudedSurface):
        # No algebraic implicit form here: a curve is either on the surface (sampled residual) or unsupported.
        points = np.asarray(curve.evaluate(np.linspace(0., 1., 17)))
        if float(np.max(np.linalg.norm(support.evaluate_many(support.local_uv_many(points))-points, axis=1))) <= tolerance:
            return None
        raise GeometryError("a curve leaving an extruded support (a beam or axis contact) is not supported yet")
    if isinstance(support, Plane):
        if isinstance(curve, PlaneNurbsCurve):
            from .section_faces import _same_plane
            check()
            if _same_plane(support, curve):
                return None
            raise GeometryError('implicit section has a different declared generating plane')
        return plane_roots(curve, support.normal, float(support.normal @ support.origin),
                           tolerance=tolerance, cancellation_check=lambda: (check() or False))
    if isinstance(support, Cone) or isinstance(curve, (QuadricIntersectionCurve, BezierQuadricCurve)):
        from .quadric_events import curve_quadric_roots
        return curve_quadric_roots(curve, support, tolerance=tolerance,
                                   cancellation_check=lambda: (check() or False),
                                   certify_roots=certify_roots)
    if isinstance(curve, CylinderIntersectionCurve):
        from .cylinder_curve_events import cylinder_roots
        return cylinder_roots(curve, support, tolerance=tolerance,
                              cancellation_check=lambda: (check() or False))
    from .r4_angular_patch import angular_patch_enabled
    if type(support) is Cylinder and angular_patch_enabled():
        from .r4_support_events import arc_support_roots, polynomial_support_roots
        if type(curve) is EllipticArc:
            return arc_support_roots(curve, support, tolerance, check)
        if type(curve) is LinePath:
            return polynomial_support_roots((curve.start, curve.end), support, tolerance, check)
        if type(curve) is BezierPath:
            return polynomial_support_roots(curve.controls, support, tolerance, check)
        raise GeometryError("R4 cylinder member path has no certified support events")
    published = _legacy_cylinder_roots(curve, support, tolerance, check)
    if isinstance(support, Cylinder):
        from .r4_legacy_member_support import certify_cylinder_support
        return certify_cylinder_support(curve, support, tolerance, published, check,
                                        certify_roots=certify_roots)
    return published


def _legacy_cylinder_roots(curve, support, tolerance, check):
    """Main's float cylinder predicate, kept bit-identical; proved by the caller."""
    project = np.eye(3)-np.outer(support.axis, support.axis)
    implicit_tolerance = tolerance*(2*support.radius+tolerance)
    if isinstance(curve, EllipticArc):
        q0 = project @ (np.asarray(curve.center)-support.origin)
        qc, qs = project @ curve.u_vector, project @ curve.v_vector
        coefficients = (float(q0 @ q0+.5*(qc @ qc+qs @ qs)-support.radius**2),
                        float(2*q0 @ qc), float(2*q0 @ qs),
                        float(.5*(qc @ qc-qs @ qs)), float(qc @ qs))
        if sum(abs(value) for value in coefficients) <= implicit_tolerance:
            return None
        # A short arc of the support circle is rebuilt from its end points with a centre off by many
        # ulp, which spoils the full-circle coefficients but not the arc itself: bound the deviation
        # on the arc's own angular range (sampled, plus the Lipschitz slack between samples).
        samples = curve.start_angle+curve.sweep_angle*np.linspace(0., 1., 17)
        deviation = (coefficients[0]+coefficients[1]*np.cos(samples)+coefficients[2]*np.sin(samples)
                     +coefficients[3]*np.cos(2*samples)+coefficients[4]*np.sin(2*samples))
        slack = (abs(coefficients[1])+abs(coefficients[2])+2*abs(coefficients[3])+2*abs(coefficients[4])
                 )*abs(curve.sweep_angle)/32
        if float(np.max(np.abs(deviation)))+slack <= implicit_tolerance:
            return None
        angles = trigonometric_roots(coefficients, start=curve.start_angle,
            sweep=curve.sweep_angle, tolerance=4*np.finfo(float).eps,
            cancellation_check=lambda: (check() or False))
        return tuple(min(1., max(0., (angle-curve.start_angle)/curve.sweep_angle)) for angle in angles)
    if isinstance(curve, LinePath):
        q0 = project @ (np.asarray(curve.start)-support.origin)
        delta = project @ (np.asarray(curve.end)-curve.start)
        coefficients = (float(q0 @ q0-support.radius**2), float(2*q0 @ delta), float(delta @ delta))
        if sum(abs(value) for value in coefficients) <= implicit_tolerance:
            return None
    elif isinstance(curve, BezierPath):
        controls = (np.asarray(curve.controls)-support.origin) @ project.T
        degree = len(controls)-1
        powers = [[sum(Fraction(float(controls[i, coordinate]))*((-1)**(k-i)*math.comb(degree,i)
                          * math.comb(degree-i,k-i)) for i in range(k+1)) for k in range(degree+1)]
                  for coordinate in range(3)]
        coefficients = [Fraction(0)]*(2*degree+1)
        coefficients[0] = -Fraction(float(support.radius))**2
        for values in powers:
            for i, first in enumerate(values):
                for j, second in enumerate(values):
                    coefficients[i+j] += first*second
        if sum(abs(float(value)) for value in coefficients) <= implicit_tolerance:
            return None
    else:
        raise GeometryError("member support predicate is unsupported")
    return tuple(min(1., max(0., root.witness)) for root in isolate_real_roots(
        coefficients, tolerance=4*np.finfo(float).eps, cancellation_check=lambda: (check() or False))
        if -32*np.finfo(float).eps <= root.witness <= 1+32*np.finfo(float).eps)


def _authored_member_arc_vertices(model, edge_id):
    from .curves import Arc

    if not trim_membership_enabled():
        raise GeometryError("authored member arc binding requires active R4 trim membership")
    edge = model.edges[edge_id]
    if type(edge.curve) is Arc:
        return tuple(tuple(model.vertex_position(vertex)) for vertex in
                     (edge.start, edge.curve.via_vertex, edge.end))
    return None


def _face_hits(curve, domain, tolerance, check, *, arc_vertices=None):
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled
    active = angular_patch_enabled() and trim_membership_enabled()
    if active and type(domain.support) in (Cylinder, Cone) and type(curve) is EllipticArc:
        from .r4_support_events import arc_member_face_hits
        return arc_member_face_hits(curve, domain, tolerance, check, arc_vertices=arc_vertices)
    if active and type(domain.support) is Cone and type(curve) in (LinePath, BezierPath):
        from .r4_support_events import cone_polynomial_member_face_hits
        return cone_polynomial_member_face_hits(curve, domain, tolerance, check)
    if active and type(domain.support) is Cylinder:
        if type(curve) is LinePath:
            from .r4_support_events import line_member_face_hits
            return line_member_face_hits(curve, domain, tolerance, check, include_root=True)
        if type(curve) is BezierPath:
            from .r4_support_events import bezier_member_face_hits
            return bezier_member_face_hits(curve, domain, tolerance, check)
    roots = _support_roots(curve, domain.support, tolerance, check)
    if roots is None:
        return None
    hits = [parameter for parameter in roots if domain.contains(curve, parameter, tolerance)]
    if not active and not (type(domain.support) is Plane and type(curve) is LinePath):
        hits = _with_touching_ends(curve, domain, hits, tolerance)
    return ((parameter, tuple(curve.evaluate(parameter))) for parameter in hits)


def _with_touching_ends(curve, domain, hits, tolerance):
    """``hits`` and each end of ``curve`` that lies on the face within ``tolerance`` but has no hit of its own.

    The hits are roots of the exact support equation between the two ends. A member that ends on a pipe stops one
    rounding of its coordinates short of it as often as not (1e-13 at 1000 m) and then has no root there, although its
    end is a contact by the tolerance of the pair. ``plane_roots`` has always had that rule for a straight member.
    """
    ends = []
    for end, hit in ((0., min(hits, default=None)), (1., max(hits, default=None))):
        if (end != hit and _near_support(domain.support, curve.evaluate(end), tolerance)
                and domain.contains(curve, end, tolerance)
                # an end that reaches the next hit without leaving the support by more than the tolerance is that hit
                and not (hit is not None and _stays_on_support(curve, end, hit, domain.support, tolerance))):
            ends.append(end)
    return sorted((*hits, *ends)) if ends else hits


def _near_support(support, point, tolerance):
    """Whether ``point`` is proved to lie within ``tolerance`` of a Plane, Cylinder or Cone."""
    offset = [float(a - b) for a, b in zip(point, support.origin)]
    size = max(map(abs, offset))
    # A float test first: the exact one is only for points near the support.
    if type(support) is Plane:
        gap, scale = abs(sum(a * b for a, b in zip(offset, support.normal))), 1.
    elif type(support) in (Cylinder, Cone):
        first, last = ((support.radius, support.radius) if type(support) is Cylinder
                       else (support.radius_start, support.radius_end))
        slope = (float(last) - float(first)) / float(support.height)
        axial = sum(a * b for a, b in zip(offset, support.axis))
        radial = math.sqrt(sum((a - axial * b) ** 2 for a, b in zip(offset, support.axis)))
        gap, scale = abs(radial - float(first) - slope * axial), math.hypot(1., slope)
    else:
        return False
    if gap > scale * (2 * tolerance + 1e-12 * (size + abs(float(getattr(support, 'radius_start', 0.))))):
        return False
    if segment_on_support(support, point, point, tolerance):
        return True
    if type(support) is Cone and slope:                      # the apex itself is the nearest point beyond the cone
        apex = [float(a - first / slope * b) for a, b in zip(support.origin, support.axis)]
        return math.dist(apex, point) <= tolerance
    return False


def _stays_on_support(curve, start, end, support, tolerance):
    """Whether ``curve`` stays within ``tolerance`` of ``support`` between two parameters: proved, or a refusal."""
    if type(curve) is LinePath:
        points = curve.evaluate(start), curve.evaluate(end)
        answer = segment_on_support(support, *points, tolerance)
        if not answer and type(support) is Cone and any(
                float(support.radius_start) * float(support.height)
                + (float(support.radius_end) - float(support.radius_start)) * float(np.subtract(p, support.origin) @ support.axis)
                < 0 for p in points):
            answer = None                                    # an end beyond the apex, that far the proof does not go
    elif type(curve) is EllipticArc:
        answer = _arc_stays_on_support(curve, start, end, support, tolerance)
    else:
        answer = None
        if type(curve) is BezierPath:
            second = np.diff(np.asarray(curve.controls, dtype=float), n=2, axis=0)
            degree = len(curve.controls) - 1
            bend = degree * (degree - 1) * max(map(float, np.linalg.norm(second, axis=1)), default=0.)
            # Between two of ``count + 1`` stations the curve leaves its chord by at most an eighth of the tolerance.
            count = min(256, max(1, math.ceil(abs(end - start) * math.sqrt(bend / tolerance))))
            left = tolerance - bend * ((end - start) / count) ** 2 / 8
            points = [curve.evaluate(start + k * (end - start) / count) for k in range(count + 1)]
            if left > 0 and all(segment_on_support(support, a, b, left) for a, b in zip(points, points[1:])):
                answer = True
            elif not all(segment_on_support(support, point, point, tolerance) for point in points):
                answer = False
    if answer is None:
        raise GeometryError("whether a member end and the crossing next to it are one contact is not certified")
    return answer


def _across(vector, axis):
    """The part of an exact vector square to an exact axis."""
    share = sum(a * b for a, b in zip(vector, axis)) / sum(a * a for a in axis)
    return tuple(a - share * b for a, b in zip(vector, axis))


def _arc_stays_on_support(arc, start, end, support, tolerance):
    """As :func:`_stays_on_support` for an arc; None where neither is proved.

    The bounds are trigonometric polynomials of degree 2 in the angle. Samples and the size of their coefficients
    decide them: an arc that runs along the support has small ones, however long it is."""
    exact = tuple(a - b for a, b in zip(exact_vector(arc.center), exact_vector(support.origin)))
    offset = np.array([float(value) for value in exact])
    u, v = np.asarray(arc.u_vector, dtype=float), np.asarray(arc.v_vector, dtype=float)
    low, high = (arc.start_angle + t * arc.sweep_angle for t in (start, end))
    forms = []                                               # constant, cos, sin, cos 2, sin 2 and the size of the rounding
    if type(support) is Plane:
        normal = np.asarray(support.normal, dtype=float) / math.hypot(*support.normal)
        size = float(np.linalg.norm(offset) + np.linalg.norm(u) + np.linalg.norm(v)) + tolerance
        forms = [((sign * float(offset @ normal) + tolerance, sign * float(u @ normal), sign * float(v @ normal), 0., 0.),
                  size) for sign in (1., -1.)]
    else:
        first, last = ((support.radius, support.radius) if type(support) is Cylinder
                       else (support.radius_start, support.radius_end))
        slope = (float(last) - float(first)) / float(support.height)
        band, axis = tolerance * math.hypot(1., slope), np.asarray(support.axis, dtype=float)
        rise, turn = (float(u @ axis), float(v @ axis)), math.atan2(float(v @ axis), float(u @ axis))
        a, b = sorted((low, high))
        # the lowest and the highest point of the stretch: its ends, and the turns of the height inside it
        angles = [a, b, *(turn + k * math.pi for k in range(math.ceil((a - turn) / math.pi),
                                                            math.floor((b - turn) / math.pi) + 1))]
        heights = [float(offset @ axis) + rise[0] * math.cos(t) + rise[1] * math.sin(t) for t in angles]
        if min(float(first) + slope * height for height in heights) <= band:
            return None                                      # a stretch round the apex
        # The distance to the axis against the radius there: the height itself only counts through the slope.
        # Its large part, along the axis, is taken off before anything is rounded.
        o, p, q = (np.array([float(value) for value in _across(vector, exact_vector(support.axis))])
                   for vector in (exact, exact_vector(arc.u_vector), exact_vector(arc.v_vector)))
        for sign in (1., -1.):
            r, rp, rq = float(first) + sign * band + slope * float(offset @ axis), slope * rise[0], slope * rise[1]
            terms = (r * r - float(o @ o) + (rp * rp - float(p @ p) + rq * rq - float(q @ q)) / 2,
                     2 * (r * rp - float(o @ p)), 2 * (r * rq - float(o @ q)),
                     (rp * rp - float(p @ p) - rq * rq + float(q @ q)) / 2, rp * rq - float(p @ q))
            wide = abs(r) + abs(rp) + abs(rq) + sum(float(np.linalg.norm(vector)) for vector in (o, p, q))
            along = abs(slope) * (abs(float(offset @ axis)) + abs(rise[0]) + abs(rise[1]))
            forms.append((tuple(sign * term for term in terms), wide * (wide + along)))
    answer = True
    for terms, size in forms:
        error = 16 * np.finfo(float).eps * size
        bend = abs(terms[1]) + abs(terms[2]) + 4 * (abs(terms[3]) + abs(terms[4]))
        angles = np.linspace(low, high, 4097)
        values = (terms[0] + terms[1] * np.cos(angles) + terms[2] * np.sin(angles)
                  + terms[3] * np.cos(2 * angles) + terms[4] * np.sin(2 * angles))
        if values.min() < -error:
            return False
        if values.min() - error < bend * ((high - low) / 4096) ** 2 / 8:
            answer = None
    return answer


def _axis_face_step(curve, domain, tolerance, check, arc_vertices):
    """The contacts of one axis with one face, or None and its clipped parts when it lies on the support."""
    hits = _face_hits(curve, domain, tolerance, check, arc_vertices=arc_vertices)
    return (None, _clip(domain, curve, tolerance, check)) if hits is None else (tuple(hits), None)


def _member_parameters(model, edge_id, parameter, selected):
    values = []
    for use_id in model._edge_member_uses.get(edge_id, ()):
        use = model.member_edge_uses[use_id]
        if use.member_id not in selected:
            continue
        t = parameter if use.orientation is Orientation.FORWARD else 1-parameter
        values.append((use.member_id, use.parent_range.start+t*use.parent_range.length))
    return tuple(sorted(values))


#: Rows per array box test of :class:`_BoxTable` (bounds its temporary arrays).
_BOX_CHUNK = 4096


class _BoxTable:
    """The boxes of one operand list, for the pre-selection of the box tests in :func:`plan_member_arrangements`.

    ``passing`` applies the pair predicate of the loop (the same float64 subtractions and comparisons, with a padding
    that is at least the pair tolerance) to many rows at once, so it never drops a pair the loop's own predicate
    keeps; a NaN compares false and keeps the pair, as in the loop. The loop still decides every row returned."""

    def __init__(self, bounds):
        self.lows = np.array([lo for lo, _ in bounds], dtype=np.float64).reshape(len(bounds), 3)
        self.highs = np.array([hi for _, hi in bounds], dtype=np.float64).reshape(len(bounds), 3)

    @classmethod
    def of(cls, bounds):
        """The table, or None (the plain loop) unless every box is a pair of float64 3-vectors."""
        bounds = list(bounds)
        if not all(type(end) is np.ndarray and end.dtype == np.float64 and end.shape == (3,)
                   for box in bounds for end in box):
            return None
        return cls(bounds)

    def passing(self, lo, hi, padding, start=0):
        """Row numbers from ``start`` on, ascending; ``padding`` is a scalar or one value per row of the table."""
        rows = np.ndim(padding) == 1
        for first in range(start, len(self.lows), _BOX_CHUNK):
            part = slice(first, first + _BOX_CHUNK)
            pad = padding[part, None] if rows else padding
            apart = (np.any(hi < self.lows[part] - pad, axis=1) | np.any(self.highs[part] < lo - pad, axis=1))
            yield from (first + np.flatnonzero(~apart)).tolist()


def _face_table(model, face_items, domain_bounds):
    """(table, always, extents) of the faces for :func:`_faces_in_reach`, or None for the plain loop.

    ``always`` marks a face with a NURBS surface: the loop decides it by the query's own reach, not by this box."""
    bounds = [domain_bounds[face_id] for face_id, _ in face_items]
    table = _BoxTable.of(bounds)
    if table is None or not (np.all(np.isfinite(table.lows)) and np.all(np.isfinite(table.highs))):
        return None
    always = {row for row, (face_id, _) in enumerate(face_items)
              if isinstance(model.faces[face_id].surface, NurbsSurface)}
    return table, always, [np.linalg.norm(hi-lo) for lo, hi in bounds]


def _faces_in_reach(model, face_items, face_table, lo, hi, skipped):
    """The faces the loop's own test has to decide for one axis box, in the loop's order.

    The padding is the tolerance of the longest extent: ``effective_length`` does not decrease with the extent, so it
    is at least every pair tolerance of this axis."""
    table, always, extents = face_table
    longest = max((np.linalg.norm(hi-lo), *extents))
    if not np.isfinite(longest):
        return face_items                 # the loop refuses such an extent where it meets it
    keep = table.passing(lo, hi, model.tolerance.effective_length(longest))
    if always:
        keep = sorted(always.union(keep))
    return _selected(face_items, keep, 0, skipped)


def _selected(rows, keep, start, skipped):
    """The entries ``keep`` (ascending row numbers) of ``rows[start:]``; each run left out is charged to ``skipped``
    where the loop would have charged it, so the logical predicate count of a complete pass is unchanged."""
    following = start
    for row in keep:
        if row > following:
            skipped(row - following)
        following = row + 1
        yield rows[row]
    if len(rows) > following:
        skipped(len(rows) - following)


def plan_member_arrangements(model, selected, domains, traces, points, check, *,
                             include_axis_axis=True, include_axis_face=True, check_pair=None,
                             domain_bounds=None, paired_endpoint_roots=None, skipped=None, reuse=None):
    """Collect all original axis/axis and axis/material events before editing.

    ``skipped(count)`` charges ``count`` box tests at once (``account_skipped`` of the planner, which polls the
    cancellation in bounded chunks). With it the box tests are pre-selected by arrays (:class:`_BoxTable`): the
    remaining pairs come in the same order and pass the same predicate below. Without it - also for a policy with a
    budget, whose refusal point is one box test, or with a tolerance policy of another class - every pair is tested one
    by one.

    ``reuse`` is the planner's session on an ``IntersectionReuse``, which may answer the two predicates."""
    from .r4_angular_patch import angular_patch_enabled
    from .tolerance import TolerancePolicy

    if type(model.tolerance) is not TolerancePolicy:
        skipped = None                    # the pre-selection needs a tolerance that does not decrease with the extent
    bind_arcs = include_axis_face and angular_patch_enabled() and trim_membership_enabled()
    edge_ids = sorted({use.edge_id for use in model.member_edge_uses.values() if use.member_id in selected})
    curves = {edge_id: freeze_edge(model, edge_id) for edge_id in edge_ids}
    bounds = {edge_id: curve.bounds() for edge_id, curve in curves.items()}
    tolerances = {edge_id: model.tolerance.effective_length(float(np.linalg.norm(hi-lo)))
                  for edge_id, (lo, hi) in bounds.items()}
    split = {edge_id: {0., 1.} for edge_id in edge_ids}
    from .curved_intersections import edge_clear_of_face

    contacts = []
    shared_endpoint_contacts = {}
    paired_endpoint_index = None
    visit_orders = {}
    if domain_bounds is None:
        domain_bounds = {}
        for face_id, domain in domains.items():
            boxes = [path.curve.bounds() for loop in domain.boundaries for path in loop]
            domain_bounds[face_id] = (np.min([box[0] for box in boxes], axis=0),
                                      np.max([box[1] for box in boxes], axis=0))
    face_items = list(domains.items())
    face_table = _face_table(model, face_items, domain_bounds) if skipped is not None and include_axis_face else None
    for edge_id, curve in curves.items():
        members = tuple(sorted(set(member for member, _value in _member_parameters(model, edge_id, 0., selected))))
        lo1, hi1 = bounds[edge_id]
        arc_vertices = (_authored_member_arc_vertices(model, edge_id)
                        if bind_arcs and type(curve) is EllipticArc else None)
        faces = face_items if face_table is None else _faces_in_reach(model, face_items, face_table, lo1, hi1, skipped)
        for face_id, domain in faces:
            if not include_axis_face:
                break
            check()
            lo2, hi2 = domain_bounds[face_id]
            tolerance = model.tolerance.effective_length(max(np.linalg.norm(hi1-lo1),np.linalg.norm(hi2-lo2)))
            if isinstance(model.faces[face_id].surface, NurbsSurface):   # not the domain's: a Coons face may borrow a NURBS chart
                # The member query's own reach, so a contact it cannot answer cannot be planned either. The box of
                # the boundary curves below would miss a patch that bulges past them.
                if edge_clear_of_face(model, edge_id, face_id):
                    continue
            elif np.any(hi1 < lo2-tolerance) or np.any(hi2 < lo1-tolerance):
                continue
            if check_pair is not None:
                check_pair()
            # Exact shared axis topology is already an explicit connection.
            if any(path.source_edge == edge_id for loop in domain.boundaries for path in loop):
                continue
            if reuse is None:
                hits, parts = _face_hits(curve, domain, tolerance, check, arc_vertices=arc_vertices), None
            else:
                hits, parts = reuse.axis_face(curve, domain, tolerance, check, lambda: _axis_face_step(
                    curve, domain, tolerance, check, arc_vertices))
            if hits is None:
                for part in _clip(domain, curve, tolerance, check) if parts is None else parts:
                    traces[face_id].append(ArrangementPath(part, edge_id, (face_id,), False, members))
                    for t in (0.,1.):
                        split[edge_id].update(point_parameters(curve,part.evaluate(t),tolerance=tolerance))
                continue
            for hit in hits:
                parameter, position = hit[:2]
                parameters = _member_parameters(model, edge_id, parameter, selected)
                split[edge_id].add(parameter)
                if len(hit) == 2:
                    contacts.append(MemberPointContact(face_id,position,parameters,(edge_id,),tolerance))
                    points[face_id].append(ArrangementPoint(position,members))
                else:
                    root, state = hit[2:]
                    if root.parameter.lo == root.parameter.hi:
                        exact_parameters = {}
                        for use_id in model._edge_member_uses.get(edge_id, ()):
                            use = model.member_edge_uses[use_id]
                            if use.member_id not in members:
                                continue
                            t = root.parameter.lo if use.orientation is Orientation.FORWARD else 1-root.parameter.lo
                            lo, hi = Fraction(use.parent_range.start), Fraction(use.parent_range.end)
                            exact_parameters.setdefault(use.member_id,set()).add(lo+t*(hi-lo))
                        if any(Fraction(value) not in exact_parameters[member] for member,value in parameters):
                            from .r4_trim_membership import TrimMembershipRefusal
                            raise TrimMembershipRefusal(face_id,"junction_incidence",
                                "exact member parent station has no binary64 representation")
                    event = MemberRootEvent(edge_id,members,curve,domain._r4_trim_certificate(),
                                            root,state,tolerance,arc_vertices=arc_vertices)
                    contact = MemberRootContact(face_id,position,parameters,(edge_id,),tolerance,event=event)
                    point = MemberRootPoint(position,members,event=event)
                    key = _member_root_endpoint_key(model,contact,visit_orders)
                    if key is not None:
                        prior = shared_endpoint_contacts.get(key)
                        if prior is not None:
                            contact_index,point_index = prior
                            if (paired_endpoint_roots is not None and len(edge_ids) == 2 and key[2]
                                    and contacts[contact_index].event.edge_id != edge_id):
                                paired_endpoint_index = contact_index
                            if tolerance < contacts[contact_index].world_tolerance:
                                contacts[contact_index] = contact
                                points[face_id][point_index] = point
                            continue
                        shared_endpoint_contacts[key] = len(contacts),len(points[face_id])
                    contacts.append(contact)
                    points[face_id].append(point)
    axis_table = (_BoxTable.of(bounds[edge_id] for edge_id in edge_ids)
                  if skipped is not None and include_axis_axis else None)
    if axis_table is not None:
        axis_tolerances = np.array([tolerances[edge_id] for edge_id in edge_ids], dtype=np.float64)
    for index, first_id in enumerate(edge_ids):
        if not include_axis_axis:
            break
        first = curves[first_id]; lo1, hi1 = bounds[first_id]
        others = edge_ids[index+1:] if axis_table is None else _selected(
            edge_ids, axis_table.passing(lo1, hi1, np.maximum(axis_tolerances[index], axis_tolerances), index+1),
            index+1, skipped)
        for second_id in others:
            check()
            second = curves[second_id]; lo2, hi2 = bounds[second_id]
            tolerance = max(tolerances[first_id],tolerances[second_id])
            if np.any(hi1 < lo2-tolerance) or np.any(hi2 < lo1-tolerance):
                continue
            if check_pair is not None:
                check_pair()
            def junctions():
                return curve_junctions(first,second,tolerance=tolerance,
                                       cancellation_check=lambda: (check() or False))
            for a,b in junctions() if reuse is None else reuse.axis_axis(first,second,tolerance,check,junctions):
                parameters = (*_member_parameters(model,first_id,a,selected),
                              *_member_parameters(model,second_id,b,selected))
                first_edge, second_edge = model.edges[first_id], model.edges[second_id]
                first_vertex = first_edge.start if a == 0. else first_edge.end if a == 1. else None
                second_vertex = second_edge.start if b == 0. else second_edge.end if b == 1. else None
                if (first_vertex is not None and first_vertex == second_vertex
                        and all(value in (0., 1.) for _member, value in parameters)):
                    # Authored endpoint topology already gives these axes one
                    # station; preserve the established no-imprint contract.
                    continue
                split[first_id].add(a); split[second_id].add(b)
                position = tuple(first.evaluate(a))
                contacts.append(MemberPointContact(None,position,tuple(sorted(set(parameters))),
                                                   (first_id,second_id),tolerance))
    axes = tuple(MemberAxisArrangement(edge_id,
        tuple(sorted(set(member for member,_value in _member_parameters(model,edge_id,0.,selected)))),
        curves[edge_id],tuple(sorted(split[edge_id])),tolerances[edge_id]) for edge_id in edge_ids)
    if paired_endpoint_index is not None and all(split[edge] == {0.,1.} for edge in edge_ids):
        root = contacts[paired_endpoint_index]
        # The curve-pair pass may also report this exact authored endpoint.
        if all(other is root or (
                type(other) is MemberPointContact and other.face_id is None
                and other.edge_ids == tuple(edge_ids) and other.position == root.position
                and other.member_parameters == root.member_parameters) for other in contacts):
            paired_endpoint_roots.append(root)
    return axes, tuple(contacts)
