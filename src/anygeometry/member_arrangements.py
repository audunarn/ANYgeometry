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
from .line_ranges import LineRange
from .exact_predicates import exact_vector
from .nurbs import NurbsSurface
from .material_arrangement import (ArrangementPath, ArrangementPoint, _beside, _chord_bound, _clear_of, _clip, _closest,
                                   on_face, segment_on_support)
from .r3_source_stations import enabled as source_stations_enabled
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
    if type(domain.support) in (Cylinder, Cone) and not (angular_patch_enabled() or trim_membership_enabled()):
        hits = _with_touching_ends(curve, domain, hits, tolerance)
    return ((parameter, tuple(curve.evaluate(parameter))) for parameter in hits)


def _with_touching_ends(curve, domain, hits, tolerance):
    """``hits`` and each end of ``curve`` that lies on the face within ``tolerance`` but has no hit of its own.

    The hits are roots of the exact support equation between the two ends. A member that ends on a pipe stops one
    rounding of its coordinates short of it as often as not (1e-13 at 1000 m) and then has no root there, although its
    end is a contact by the tolerance of the pair. A member that stays on the face from end to end crosses it nowhere.
    """
    ends = []
    for end, hit in ((0., min(hits, default=None)), (1., max(hits, default=None))):
        if (end != hit and _near_support(domain.support, curve.evaluate(end), tolerance)
                and on_face(domain, curve.evaluate(end), tolerance)
                # an end that reaches the next hit without leaving the face by more than the tolerance is that hit
                and not (hit is not None and _stays_on_face(curve, end, hit, domain, tolerance))):
            ends.append(end)
    if len(ends) == 2 and not hits and _stays_on_face(curve, 0., 1., domain, tolerance):
        return hits
    return sorted((*hits, *ends)) if ends else hits


def _near_support(support, point, tolerance):
    """Whether ``point`` can lie within ``tolerance`` of a Cylinder or Cone: a float test, before the exact ones."""
    offset = [float(a - b) for a, b in zip(point, support.origin)]
    size = max(map(abs, offset))
    first, last = ((support.radius, support.radius) if type(support) is Cylinder
                   else (support.radius_start, support.radius_end))
    slope = (float(last) - float(first)) / float(support.height)
    axial = sum(a * b for a, b in zip(offset, support.axis))
    radial = math.sqrt(sum((a - axial * b) ** 2 for a, b in zip(offset, support.axis)))
    return abs(radial - float(first) - slope * axial) <= math.hypot(1., slope) * (
        2 * tolerance + 1e-12 * (size + abs(float(first))))


def _stays_on_face(curve, start, end, domain, tolerance):
    """As :func:`_stays_on_support`, and no edge of the face takes it off in between, to a length of 1e-6 m."""
    if type(curve) is LinePath and math.dist(curve.evaluate(start), curve.evaluate(end)) <= tolerance:
        return True                                          # the crossing found is a rounding from the end
    if not _stays_on_support(curve, start, end, domain.support, tolerance):
        return False
    try:
        return (all(on_face(domain, curve.evaluate(start + k * (end - start) / 32), tolerance) for k in range(1, 32))
                and not _passes_an_edge(curve, start, end, domain, tolerance))
    except GeometryError:                                    # not decided: the end, which is on the face, stands by itself
        return False


def _passes_an_edge(curve, start, end, domain, tolerance):
    """Whether a curve that stays on the support leaves the face for more than 4 times the tolerance, or may do so.

    It is halved until each piece is that short, or no edge comes near it, so that its middle decides for all of it, or it
    is proved to run beside an edge."""
    edges = [path.curve for loop in domain.boundaries for path in loop]
    todo = [tuple(sorted((start, end)))]
    for _ in range(512):
        if not todo:
            return False
        first, last = todo.pop(0)
        middle = (first + last) / 2
        point = np.asarray(curve.evaluate(middle), dtype=float)
        if not on_face(domain, point, tolerance):
            return True
        a, b, off = _chord_bound(curve, first, last)
        long = float(np.linalg.norm(b - a))
        if long + 4 * off <= 6 * tolerance:                  # its middle is within the tolerance: the rest within 4 times
            continue
        near = [edge for edge in edges if _closest(edge, point)[1] <= long / 2 + 2 * off + 2 * tolerance and not (
            long and _clear_of(LinePath(tuple(a), tuple(b)), edge, off + 2 * tolerance))]
        if near and not any(_beside(curve, first, last, edge, 4 * tolerance) for edge in near):
            todo += [(first, middle), (middle, last)]
    return True


def _stays_on_support(curve, start, end, support, tolerance):
    """Whether ``curve`` stays within ``tolerance`` of ``support`` between two parameters.

    Beyond the height of an apex of a cone, Bezier curves and arcs may be up to 1.5 times ``tolerance`` away.
    Lines and Bezier curves are decided in exact numbers, arcs to the rounding of their evaluation. Any other curve is
    decided by the boxes it gives for its pieces, to twice the tolerance. That proves short pieces only: a long one
    counts as leaving, so its end is a contact of its own."""
    if type(curve) is LinePath:
        return segment_on_support(support, curve.evaluate(start), curve.evaluate(end), tolerance)
    if type(curve) is EllipticArc:
        return _arc_stays_on_support(curve, start, end, support, tolerance)
    if type(curve) is BezierPath:
        return _bezier_stays_on_support(curve, *sorted((start, end)), support, tolerance)
    todo = [tuple(sorted((start, end)))]
    for _ in range(256):
        if not todo:
            return True
        low, high = todo.pop()
        a, b, off = _chord_bound(curve, low, high)
        centre, room = tuple(map(float, (a + b) / 2)), 2 * tolerance - off - float(np.linalg.norm(b - a)) / 2
        if room > 0 and segment_on_support(support, centre, centre, room):
            continue
        if not segment_on_support(support, centre, centre, 4 * tolerance - room) or not low < (low + high) / 2 < high:
            return False
        todo += [(low, (low + high) / 2), ((low + high) / 2, high)]
    return False


def _bezier_stays_on_support(curve, start, end, support, tolerance):
    """The distance conditions of ``segment_on_support`` as polynomials in the parameter, by the signs of their
    Bernstein coefficients on halved intervals. Beyond the height of an apex a point within the tolerance of the cone is
    also within the band ``wide`` of the apex; what fulfils both conditions there is within 1.5 times the tolerance."""
    origin, band = exact_vector(support.origin), Fraction(tolerance)
    controls = [tuple(a - b for a, b in zip(exact_vector(tuple(map(float, point))), origin)) for point in curve.controls]
    if end < 1:
        controls = _halves(controls, Fraction(end))[0]
    if start > 0:
        controls = _halves(controls, Fraction(start) / Fraction(end))[1]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    degree = len(controls) - 1

    def product(a, b):
        return [sum((math.comb(degree, i) * math.comb(degree, k - i) * dot(a[i], b[k - i])
                     for i in range(max(0, k - degree), min(degree, k) + 1)), Fraction(0)) / math.comb(2 * degree, k)
                for k in range(2 * degree + 1)]

    first, last = ((support.radius, support.radius) if type(support) is Cylinder
                   else (support.radius_start, support.radius_end))
    first, slope = Fraction(first), (Fraction(last) - Fraction(first)) / Fraction(support.height)
    axis = exact_vector(support.axis)
    norm = dot(axis, axis)
    radii = [first + slope * dot(point, axis) / norm for point in controls]
    across = [_across(point, axis) for point in controls]
    square, wide = product(across, across), band * Fraction(math.hypot(1., float(slope)))
    outer, inner = ([(radius + sign * wide,) for radius in radii] for sign in (1, -1))
    if not (_positive_where([r for r, in outer], [1])
            and _positive_where([a - b for a, b in zip(product(outer, outer), square)], [1])
            and _positive_where([b - a for a, b in zip(product(inner, inner), square)], [r for r, in inner])):
        return False
    if min(radii) >= 0:
        return True
    apex = tuple(-first / slope * a for a in axis)
    away = [tuple(a - b for a, b in zip(point, apex)) for point in controls]
    return _positive_where([wide ** 2 - value for value in product(away, away)], [-radius for radius in radii])


def _halves(controls, t):
    """De Casteljau: the control points of the two parts of a curve, or of a polynomial, at ``t``."""
    mix = ((lambda a, b: tuple(x + t * (y - x) for x, y in zip(a, b))) if isinstance(controls[0], tuple)
           else lambda a, b: a + t * (b - a))
    low, high = [controls[0]], [controls[-1]]
    while len(controls) > 1:
        controls = [mix(a, b) for a, b in zip(controls, controls[1:])]
        low.append(controls[0])
        high.append(controls[-1])
    return low, high[::-1]


def _positive_where(terms, guard):
    """Whether a polynomial is not negative wherever ``guard`` is not, both by their Bernstein coefficients.

    A place where it only touches zero is narrowed down to the spacing of the parameters and counts as positive."""
    todo = [(terms, guard, 0)]
    while todo:
        terms, guard, depth = todo.pop()
        if min(terms) >= 0 or max(guard) < 0:
            continue
        if any(terms[k] < 0 <= guard[k] for k in (0, -1)):
            return False
        if depth < 53:
            todo += [(*pair, depth + 1) for pair in zip(_halves(terms, Fraction(1, 2)), _halves(guard, Fraction(1, 2)))]
    return True


def _across(vector, axis):
    """The part of an exact vector square to an exact axis."""
    share = sum(a * b for a, b in zip(vector, axis)) / sum(a * a for a in axis)
    return tuple(a - share * b for a, b in zip(vector, axis))


def _arc_stays_on_support(arc, start, end, support, tolerance):
    """As :func:`_stays_on_support` for an arc, from the signs of trigonometric polynomials of degree 2 in the angle.

    Their coefficients are taken in exact numbers, because they cancel: an arc that runs along the support has small
    ones, however long it is."""
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    band = Fraction(tolerance)
    offset = tuple(a - b for a, b in zip(exact_vector(arc.center), exact_vector(support.origin)))
    u, v = exact_vector(arc.u_vector), exact_vector(arc.v_vector)
    low, high = sorted(arc.start_angle + t * arc.sweep_angle for t in (start, end))
    first, last = ((support.radius, support.radius) if type(support) is Cylinder
                   else (support.radius_start, support.radius_end))
    slope = (Fraction(last) - Fraction(first)) / Fraction(support.height)
    band *= Fraction(math.hypot(1., float(slope)))
    axis = exact_vector(support.axis)
    norm = dot(axis, axis)
    # the radius at the height of the arc, and the distance to the axis there, both as constant, cos and sin
    radius = [Fraction(first) + slope * dot(offset, axis) / norm, slope * dot(u, axis) / norm, slope * dot(v, axis) / norm]
    o, p, q = (_across(vector, axis) for vector in (offset, u, v))

    def form(sign):
        r, rp, rq = radius[0] + sign * band, radius[1], radius[2]
        return tuple(sign * term for term in (
            r * r - dot(o, o) + (rp * rp - dot(p, p) + rq * rq - dot(q, q)) / 2,
            2 * (r * rp - dot(o, p)), 2 * (r * rq - dot(o, q)),
            (rp * rp - dot(p, p) - rq * rq + dot(q, q)) / 2, rp * rq - dot(p, q)))

    if not (_stays_positive((radius[0] + band, radius[1], radius[2], 0, 0), low, high) and _stays_positive(form(1), low, high)
            and _stays_positive(form(-1), low, high, (radius[0] - band, radius[1], radius[2]))):
        return False
    if not slope:
        return True
    # beyond the height of an apex as for a Bezier curve
    apart = tuple(a + Fraction(first) / slope * b for a, b in zip(offset, axis))
    return _stays_positive((band * band - dot(apart, apart) - (dot(u, u) + dot(v, v)) / 2, -2 * dot(apart, u),
                            -2 * dot(apart, v), (dot(v, v) - dot(u, u)) / 2, -dot(u, v)), low, high, [-r for r in radius])


def _stays_positive(terms, low, high, guard=(1., 0., 0.)):
    """Whether ``c0 + c1 cos t + c2 sin t + c3 cos 2t + c4 sin 2t`` stays positive, or zero to the rounding, wherever
    ``guard``, the first three terms of another one, is not negative."""
    terms, guard = tuple(map(float, terms)), tuple(map(float, guard))
    size = sum(map(abs, terms))
    error = 4 * np.finfo(float).eps * size                    # a term: the sine 1 ulp, the product and four sums 1/2 each
    bend = abs(terms[1]) + abs(terms[2]) + 4 * (abs(terms[3]) + abs(terms[4]))
    todo = [(low, high)]
    while todo:
        a, b = todo.pop()
        middle, half = (a + b) / 2, (b - a) / 2
        c, s, c2, s2 = math.cos(middle), math.sin(middle), math.cos(2 * middle), math.sin(2 * middle)
        value = terms[0] + terms[1] * c + terms[2] * s + terms[3] * c2 + terms[4] * s2
        held, sway = guard[0] + guard[1] * c + guard[2] * s, abs(guard[1]) + abs(guard[2])
        doubt = 4 * np.finfo(float).eps * (abs(guard[0]) + sway)
        if held + doubt + sway * half < 0:
            continue
        if value < -error:
            if held > doubt or middle in (a, b):
                return False
            todo += [(middle, b), (a, middle)]
            continue
        steep = abs(-terms[1] * s + terms[2] * c - 2 * terms[3] * s2 + 2 * terms[4] * c2)
        if value + error < steep * half + bend * half * half / 2 and middle not in (a, b):
            todo += [(middle, b), (a, middle)]
    return True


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


def _straight(curve, tolerance):
    """Whether an axis is straight, also one that is stored as a spline with its control points on a line."""
    if type(curve) is BezierPath:
        start, *others, end = np.asarray(curve.controls, dtype=float)
        size = np.linalg.norm(end-start)
        way = (end-start)/size if size else end-start
        return all(np.linalg.norm(point-start-(point-start) @ way*way) <= tolerance for point in others)
    return type(curve) is LinePath


def touching_ends(curve, domain, parts, tolerance):
    """The ends (0. or 1.) of a straight axis in the plane of a flat face that lie on its outline, but on none of its
    ``parts`` on the face: the axis only touches a side or a corner there, and has no crossing and no stretch."""
    if type(domain.support) is not Plane or not _straight(curve, tolerance):
        return ()
    # The few parts first. A parameter past the end of a side counts as its end; the place itself must be so near.
    return tuple(end for end in (0., 1.)
                 if not any(point_parameters(part, curve.evaluate(end), tolerance=tolerance) for part in parts)
                 and any(np.linalg.norm(np.subtract(path.curve.evaluate(value), curve.evaluate(end))) <= tolerance
                         for loop in domain.boundaries for path in loop
                         for value in point_parameters(path.curve, curve.evaluate(end), tolerance=tolerance)))


def with_an_end_near_a_side(laid):
    """The pairs ``(edge, curve, face, domain, parts, tolerance)`` of ``laid`` that can have :func:`touching_ends`.

    For most members in the plane of a plate every side is clearly off both ends; one array per face finds that at once."""
    kept, faces = [], {}
    for number, item in enumerate(laid):
        faces.setdefault(item[2], []).append(number)
    for numbers in faces.values():
        sides = [path.curve for loop in laid[numbers[0]][3].boundaries for path in loop]
        # A side that is no line is clear of what is off its box, or off its chords by more than it can be itself. Not a number for a
        # line without length: that one counts as near.
        curved = [number for number, side in enumerate(sides) if type(side) is not LinePath]
        boxes = np.array([sides[number].bounds() for number in curved], dtype=float).reshape(-1, 2, 3)
        lines = np.array([(*side.start, *side.end) if type(side) is LinePath else (np.nan,)*6 for side in sides], dtype=float).reshape(-1, 2, 3)
        ways, room = lines[:, 1]-lines[:, 0], max(1, 100_000//max(1, len(sides)))
        sizes, scales = (ways**2).sum(axis=1), np.abs(lines).sum(axis=(1, 2))
        for low in range(0, len(numbers), room):
            some = [number for number in numbers[low:low+room] if type(laid[number][1]) in (LinePath, BezierPath)]
            if not some:
                continue
            curves = [laid[number][1] for number in some]
            ends = np.array([(curve.start, curve.end) if type(curve) is LinePath else (curve.controls[0], curve.controls[-1])
                             for curve in curves], dtype=float)[:, :, None]
            wide = 4.*np.array([laid[number][5] for number in some])[:, None, None]+1e-12*np.abs(ends).sum(axis=3)
            with np.errstate(all="ignore"):
                off = ends-lines[:, 0]
                off -= np.clip((off*ways).sum(axis=3)/sizes, 0., 1.)[..., None]*ways
                clear = (off**2).sum(axis=3) > (wide+1e-12*scales)**2
            wide = wide+1e-12*np.abs(boxes).sum(axis=(1, 2))
            clear[:, :, curved] = ((ends < boxes[:, 0]-wide[..., None]) | (ends > boxes[:, 1]+wide[..., None])).any(axis=3)
            for place, number in enumerate(curved):
                near = np.nonzero(~clear[:, :, number])
                if len(near[0]) and type(sides[number]) in (BezierPath, EllipticArc, LineRange):
                    clear[(*near, number)] = _off_chords(ends[:, :, 0][near], sides[number]) > wide[(*near, place)]
            kept += [number for number, all_clear in zip(some, clear.all(axis=(1, 2))) if not all_clear]
    return [laid[number] for number in sorted(kept)]


def _off_chords(places, curve):
    """How far places are at least from a spline, an elliptic arc or a line range: from its chords, less what it can be off them."""
    if type(curve) is BezierPath:
        # A piece of a Bezier curve is in the hull of its controls.
        pieces = [curve]
        for _ in range(5):
            pieces = [half for piece in pieces for half in piece._split(.5)]
        controls = np.array([piece.controls for piece in pieces], dtype=float)
        starts, stops = controls[:, 0], controls[:, -1]
        away = _off_segments(controls, starts[:, None], stops[:, None]).max()
    else:
        count = 64 if type(curve) is EllipticArc else 1
        points = np.asarray(curve.evaluate(np.linspace(0., 1., count+1)), dtype=float)
        starts, stops = points[:-1], points[1:]
        away = 0. if count == 1 else (curve.sweep_angle/count)**2/8.*(np.linalg.norm(curve.u_vector)+np.linalg.norm(curve.v_vector))
    return np.concatenate([_off_segments(places[low:low+1000, None], starts, stops).min(axis=1) for low in range(0, len(places), 1000)])-away


def _off_segments(places, starts, stops):
    ways, off = stops-starts, places-starts
    sizes = (ways**2).sum(axis=-1)
    return np.linalg.norm(off-np.clip((off*ways).sum(axis=-1)/np.where(sizes > 0., sizes, 1.), 0., 1.)[..., None]*ways, axis=-1)


def member_runs(on_outline, traces):
    """The (face, curve, its box) of each member's stretches on faces: ``on_outline`` are the (face, curve, member ids) of
    axes that are an edge of a face; the others are in ``traces``. No box for a curve that is not straight."""
    runs = {}
    for face_id, curve, members in (*on_outline, *((face_id, path.curve, path.member_ids)
                                                   for face_id, paths in traces.items() for path in paths)):
        box = tuple(zip(*map(sorted, zip(curve.start, curve.end)))) if type(curve) is LinePath else None
        for member in members:
            runs.setdefault(member, []).append((face_id, curve, box))
    return runs


def contact_parameters(contacts, done):
    """Adds the member parameters of contacts to ``done``, by face and member; by member also with face, place and tolerance."""
    for contact in contacts:
        for member, value in contact.member_parameters:
            done.setdefault((contact.face_id, member), []).append(value)
            done.setdefault(member, []).append((contact.face_id, contact.position, contact.world_tolerance))
    return done


def touching_contacts(model, touching, runs, domains, traces, points, selected, check, done):
    """A contact for each of ``touching``, the (edge, curve, face, end, tolerance) of :func:`touching_ends`; none for a
    second edge of a member that meets the first there.

    None for a member that runs up to that place on this face, or on one that is joined to it there: that run connects
    it. ``runs`` are the :func:`member_runs`, ``done`` the :func:`contact_parameters` so far. The tolerance is not more than the model's own length: a member end is not moved farther than that.
    Member and face can take the point of a corner of the face. None where that takes the end off a Plane, Cylinder or Cone
    that it is on: one of ``domains``, or a face that has the vertex of the end already, as from an earlier step.
    The opt-in source stations have no rule for such a place: none there."""
    if source_stations_enabled():
        return

    def outline(face_id, place, tolerance):
        """The edges of a face at a place, and their vertices there."""
        edges = {path.source_edge for loop in domains[face_id].boundaries for path in loop
                 if path.source_edge is not None and point_parameters(path.curve, place, tolerance=tolerance)}
        return edges, {vertex for edge in edges for vertex in (model.edges[edge].start, model.edges[edge].end)
                       if np.linalg.norm(model.vertex_position(vertex)-place) <= tolerance}

    def joined(first, second, place, tolerance):
        return (first == second
                or any(first in path.owners and point_parameters(path.curve, place, tolerance=tolerance)
                       for path in traces[second] if not path.member_ids)
                or all(any(not point.member_ids and np.linalg.norm(np.subtract(point.position, place)) <= tolerance
                           for point in points[face]) for face in (first, second))
                or any(not a.isdisjoint(b) for a, b in zip(*(outline(face, place, tolerance) for face in (first, second)))))

    def taken_off(parameters, face_id, place, tolerance, wide):
        """Whether a corner of the face there, the later place of the end, is off another face that the end is on."""
        # A corner at the rounding of the end moves nothing: nearly all of them.
        corners = [corner for corner in (model.vertex_position(vertex) for vertex in outline(face_id, place, tolerance)[1])
                   if np.linalg.norm(corner-place) > tolerance*1e-3]
        if not corners:
            return False
        kinds = (Plane, Cylinder, Cone)
        others = {(face, limit) for member, _value in parameters for face, other, limit in done.get(member, ())
                  if face not in (None, face_id) and math.dist(other, place) <= limit}
        # A run is known by the wider tolerance of this pair only; the narrow one is enough where the end is within it.
        others |= {(owner, limit) for member, _value in parameters for owner, run, _box in runs.get(member, ())
                   if owner != face_id and point_parameters(run, place, tolerance=tolerance) for limit in (tolerance, wide)}
        edge = model.edges[edge_id]
        stored = [model.faces[face].surface for use in model.edges_using_vertex(edge.end if end else edge.start)
                  for face in model.faces_using_edge(use) if face != face_id and face not in domains]
        tests = [lambda point, domain=domains[face], limit=limit: on_face(domain, point, limit)
                 for face, limit in others if face in domains and type(domains[face].support) in kinds]
        tests += [lambda point, support=support: segment_on_support(support, point, point, tolerance)
                  for support in stored if type(support) in kinds]
        return any(test(place) and not test(corner) for test in tests for corner in corners)

    for edge_id, curve, face_id, end, wide in touching:
        check()
        tolerance, place = min(wide, model.tolerance.length), curve.evaluate(end)
        if not touching_ends(curve, domains[face_id], (), tolerance).count(end):
            continue
        parameters = tuple((member, value) for member, value in _member_parameters(model, edge_id, end, selected)
                           if not any(abs(value-other) <= model.tolerance.parameter for other in done.get((face_id, member), ()))
                           and not any((box is None or all(lo-tolerance <= x <= hi+tolerance for lo, x, hi in zip(box[0], place, box[1])))
                                       and point_parameters(run, place, tolerance=tolerance)
                                       and joined(owner, face_id, place, tolerance)
                                       for owner, run, box in runs.get(member, ())))
        if parameters and not taken_off(parameters, face_id, place, tolerance, wide):
            contact = MemberPointContact(face_id, tuple(place), parameters, (edge_id,), tolerance)
            contact_parameters((contact,), done)
            yield contact


def without_touching(face_id, contacts, points, curves, support, check):
    """``contacts`` and the ``points`` of a face without those of :func:`touching_contacts` there; None if it has none.

    The sides of a plate get a point where a member touches them, so the plate is laid out. Where that refuses, as for a
    plate that is off its own stored plane, the member stays as it was before there were such contacts."""
    touching = [contact for contact in contacts if contact.face_id == face_id
                and only_touches(contact, curves, {face_id: support}, check)]
    if not touching:
        return None
    points = list(points)
    for contact in touching:
        points.remove(ArrangementPoint(contact.position, tuple(sorted({member for member, _value in contact.member_parameters}))))
    return tuple(contact for contact in contacts if contact not in touching), points


def only_touches(contact, curves, supports, check):
    """Whether a planned contact is one of :func:`touching_contacts`: its axis lies in the plane of the flat face."""
    if contact.face_id is None or len(contact.edge_ids) != 1:
        return False
    curve, support = curves[contact.edge_ids[0]], supports[contact.face_id]
    return (type(support) is Plane and _straight(curve, contact.world_tolerance)
            and _support_roots(curve, support, contact.world_tolerance, check) is None)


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
                             domain_bounds=None, paired_endpoint_roots=None, skipped=None, reuse=None, clear=None):
    """Collect all original axis/axis and axis/material events before editing.

    ``skipped(count)`` charges ``count`` box tests at once (``account_skipped`` of the planner, which polls the
    cancellation in bounded chunks). With it the box tests are pre-selected by arrays (:class:`_BoxTable`): the
    remaining pairs come in the same order and pass the same predicate below. Without it - also for a policy with a
    budget, whose refusal point is one box test, or with a tolerance policy of another class - every pair is tested one
    by one.

    ``reuse`` is the planner's session on an ``IntersectionReuse``, which may answer the two predicates.
    ``clear(edge, face)``: a further proof that an edge does not come near a NURBS face, for a plan with closed cuts."""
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
    laid, on_outline = [], []         # see touching_contacts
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
                if edge_clear_of_face(model, edge_id, face_id) or clear is not None and clear(edge_id, face_id):
                    continue
            elif np.any(hi1 < lo2-tolerance) or np.any(hi2 < lo1-tolerance):
                continue
            if check_pair is not None:
                check_pair()
            # Exact shared axis topology is already an explicit connection.
            if any(path.source_edge == edge_id for loop in domain.boundaries for path in loop):
                on_outline.append((face_id, curve, members))
                continue
            if reuse is None:
                hits, parts = _face_hits(curve, domain, tolerance, check, arc_vertices=arc_vertices), None
            else:
                hits, parts = reuse.axis_face(curve, domain, tolerance, check, lambda: _axis_face_step(
                    curve, domain, tolerance, check, arc_vertices))
            if hits is None:
                parts = _clip(domain, curve, tolerance, check) if parts is None else parts
                laid.append((edge_id, curve, face_id, domain, parts, tolerance))
                for part in parts:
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
    touching = [(edge_id, curve, face_id, end, tolerance) for edge_id, curve, face_id, domain, parts, tolerance in with_an_end_near_a_side(laid)
                for end in touching_ends(curve, domain, parts, tolerance)]
    if touching:
        done = contact_parameters(contacts, {})
        for contact in touching_contacts(model, touching, member_runs(on_outline, traces), domains, traces, points,
                                         selected, check, done):
            contacts.append(contact)
            points[contact.face_id].append(ArrangementPoint(
                contact.position, tuple(sorted({member for member, _value in contact.member_parameters}))))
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
