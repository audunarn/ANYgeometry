"""Experimental D1 membership for source-certified cylinder and cone sectors."""
from __future__ import annotations

import math

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations
from math import isqrt
from typing import Literal

from .arrangement_geometry import BezierPath, LinePath
from .curves import Arc, Straight
from .cylinder_angular_lifts import ExactRay, compare_exact_rays, exact_ray
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .line_ranges import LineRange
from .surfaces import Cone, Cylinder
from .rational_conic_span import RationalConicSpan
from .algebraic_trim_span import AlgebraicTrimSpan


_coverage = ContextVar("r4_experimental_trim_coverage", default=None)
_persisting = ContextVar("r4_persisting_document", default=None)
_RANGE_LIFTED = "range lifted"      # one face validation of a save, see stored_face_validation


@contextmanager
def experimental_trim_membership():
    """Enable candidate D1 decisions within this context and collect route counts."""
    coverage = Counter()
    token = _coverage.set(coverage)
    try:
        yield coverage
    finally:
        _coverage.reset(token)


def trim_membership_enabled():
    return _coverage.get() is not None


def record_trim_coverage(key):
    coverage = _coverage.get()
    if coverage is not None:
        coverage[key] += 1


class TrimMembershipRefusal(GeometryError):
    """A bounded route admitted the operands but could not certify a result."""

    def __init__(self, face_id, predicate, reason):
        self.face_id, self.predicate, self.reason = face_id, predicate, reason
        record_trim_coverage(f"refusal:{predicate}")
        super().__init__(f"R4 trim membership refused on face {face_id}: {predicate}: {reason}")


@dataclass(frozen=True, slots=True)
class CylinderTrim:
    face_id: int
    support: Cylinder
    origin: tuple
    frame: tuple
    sides: tuple[ExactRay, ExactRay]
    heights: tuple[Fraction, Fraction]
    radius: Fraction
    boundary_error: Fraction
    lower_cap_via: tuple = ()
    holes: tuple[CylinderTrim, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class RationalChildTrim(CylinderTrim):
    caps: tuple
    rulings: tuple
    cap_definitions: tuple
    shortest_ruling_span: Fraction


@dataclass(frozen=True, slots=True)
class AlgebraicChildTrim(CylinderTrim):
    """Cylinder rectangle recovered from exact retained boundary carriers."""


@dataclass(frozen=True, slots=True)
class OrthogonalCylinderTrim(CylinderTrim):
    """Closed source loops of finite projected caps and rulings."""

    projected_loops: tuple = ()


@dataclass(frozen=True, slots=True)
class ConeTrim:
    face_id: int
    support: Cone
    origin: tuple
    frame: tuple
    sides: tuple[ExactRay, ExactRay]
    heights: tuple[Fraction, Fraction]
    caps: tuple
    rulings: tuple
    boundary_error: Fraction = Fraction(0)


@dataclass(frozen=True, slots=True, kw_only=True)
class ConeGraphTrim(ConeTrim):
    """One cap and one certified graph cut of a regular cone sector."""
    graph: object
    cap_index: int
    ports: tuple


@dataclass(frozen=True, slots=True)
class Membership:
    state: Literal["Interior", "Exterior", "Boundary"]
    projected_distance_squared: Box
    distance_error: Fraction
    level: int

    def __bool__(self):
        raise TypeError("explicitly map the certified trim membership state")


def _coordinates(point, origin, frame):
    displacement = tuple(x - y for x, y in zip(exact_vector(point), origin, strict=True))
    return tuple(exact_dot(displacement, basis) for basis in frame)


def _det(first, second):
    return first.x * second.y - first.y * second.x


def _ray_dot(first, second):
    return first.x * second.x + first.y * second.y


def _positive_sector(points, face_id):
    start, via, end = (exact_ray(x, y) for x, y, _ in points)
    if len({start, via, end}) != 3:
        raise TrimMembershipRefusal(face_id, "cap_branch", "coincident source rays")
    relative_via = exact_ray(_ray_dot(start, via), _det(start, via))
    relative_end = exact_ray(_ray_dot(start, end), _det(start, end))
    if compare_exact_rays(relative_via, relative_end) >= 0:
        start, end = end, start
    if _det(start, end) <= 0:
        raise TrimMembershipRefusal(face_id, "cap_branch", "authored cap is not a strict minor sector")
    return start, end


def _sqrt(engine, value):
    if isinstance(value, Box):
        if value.lo != value.hi:
            return engine.sqrt(value)
        value = value.lo
    numerator, denominator = isqrt(value.numerator), isqrt(value.denominator)
    if numerator**2 == value.numerator and denominator**2 == value.denominator:
        return engine.box(Fraction(numerator, denominator))
    return engine.sqrt(value)


def _radial_error(engine, squared, radius):
    radial = _sqrt(engine, squared)
    return max(abs(radial.lo - radius), abs(radial.hi - radius))


def _outside_scope(reason):
    record_trim_coverage(f"outside_scope:{reason}")
    return None


def oblique_trim_bound(certificate):
    if not trim_membership_enabled():
        return False
    from .r4_oblique_trim import ObliqueCylinderTrim
    return isinstance(certificate,ObliqueCylinderTrim)


def require_supported_range(face_id, support, tolerance=None, positions=()):
    """Refuse a stored cylinder or cone outside the supported input range (owner decisions 46, 50, 70, 75).

    B1 binary64 storage (types compared by identity); B2 finite, nonzero magnitudes in [2^-64, 2^64];
    B6 0 < |sweep| <= float(2 pi); B5 |start angle| <= 64; B3 extent <= 2^52 tolerances; B4 radius (a cone's
    larger end radius) and |height| >= 8 tolerances. A chart without a tolerance gets B1, B2, B5 and B6.
    Comparisons are exact on the binary64 values (the tolerance factors are powers of two).
    """
    if _persisting.get() is _RANGE_LIFTED:
        return
    bound = _unsupported_bound(support, tolerance, positions)
    if bound is not None:
        raise TrimMembershipRefusal(face_id, "input_range", bound)


def _contexts_on():
    from .r4_unproved_answer import opt_in_on
    return opt_in_on()


def _unsupported_bound(support, tolerance, positions):
    import numpy as np

    radii = (support.radius_start, support.radius_end) if type(support) is Cone else (support.radius,)
    lengths = (*radii, support.height)
    arrays = (support.origin, support.axis, support.radial_direction, support._circumferential, *positions)
    scalars = (*lengths, support.start_angle, support.sweep_angle,
               *(() if tolerance is None else (tolerance,)))
    if (any(type(value) is not float and type(value) is not np.float64 for value in scalars)
            or any(type(array) is not np.ndarray or array.dtype.type is not np.float64
                   or not array.dtype.isnative or array.shape != (3,) for array in arrays)):
        return "B1"
    magnitudes = [abs(float(value)) for value in lengths]
    coordinates = [abs(float(value)) for array in (support.origin, *positions) for value in array]
    sized = magnitudes+coordinates
    # A coordinate below 2^-64 is rounding residue of a zero (``3*cos(pi/2)`` products), not a scale: with both R4
    # contexts off it is accepted, as before R4 (owner decision 2026-12-17). A length that small still refuses.
    floored = sized if _contexts_on() else magnitudes
    if (any(value != 0 and value < 2.0**-64 for value in floored) or any(value > 2.0**64 for value in sized)
            or not all(math.isfinite(value) for value in scalars)
            or not all(math.isfinite(value) for array in arrays for value in array)
            or tolerance is not None and not 2.0**-64 <= tolerance <= 2.0**64):
        return "B2"
    if not 0 < abs(support.sweep_angle) <= math.tau:
        return "B6"
    if not abs(support.start_angle) <= 64:
        return "B5"
    if tolerance is None:
        return None
    if not max(sized) <= 2.0**52 * tolerance:
        return "B3"
    if not (max(radii) >= 8 * tolerance and abs(support.height) >= 8 * tolerance):
        return "B4"
    return None


def require_supported_input(model, face_id, face=None):
    """``require_supported_range`` of one authored face: its support, every vertex its boundary edges reference
    (ends, arc via, spline controls), the model tolerance."""
    face = model.faces[face_id] if face is None else face
    vertices = {}
    for loop in (face.loop, *face.holes):
        for use in loop:
            edge = model.edges[use.edge]
            for vertex in (edge.start, edge.end, getattr(edge.curve, "via_vertex", None),
                           *getattr(edge.curve, "control_vertices", ())):
                if vertex is not None:
                    vertices[vertex] = None
    require_supported_range(face_id, face.surface, model.tolerance.length,
                            tuple(model.vertex_position(vertex) for vertex in vertices))


@contextmanager
def persisting_document(model):
    """Mark a save, export or load of ``model``: the input range limits geometric decisions only (decision 91).

    Yields a list that receives the faces validated without trim membership, so the caller does not
    reuse that qualification for a geometric query. Inside ``deciding_document`` this changes nothing.
    """
    unsupported = []
    if _persisting.get() is False:
        yield unsupported
        return
    token = _persisting.set((model, unsupported))
    try:
        yield unsupported
    finally:
        _persisting.reset(token)


@contextmanager
def deciding_document():
    """Mark a serialization that gates a geometric decision: no save in it lifts the input range."""
    token = _persisting.set(False)
    try:
        yield []
    finally:
        _persisting.reset(token)


@contextmanager
def observing_change():
    """Run committed-change hooks outside every document scope (decision 96 follow-up of 91).

    A hook is caller code that runs after the commit was validated, so the scope of the publication that
    notifies it (``deciding_document``, a save, or a lifted replay) does not reach it: a save in a hook is an
    ordinary save and a geometric decision in a hook is an ordinary decision.
    """
    before = _persisting.get()
    try:
        _persisting.set(None)       # inside the try: an interrupt may not leave the scope switched off
        yield
    finally:
        _persisting.set(before)


def require_supported_model(model):
    """``require_supported_input`` of every stored cylinder and cone face of ``model``, under trim membership.

    Feature replay consumes the whole live model (its executors run on it), so it is a geometric decision:
    an input outside the supported range refuses before any executor runs (decision 96). No save scope lifts it.
    """
    if not trim_membership_enabled():
        return
    with deciding_document():
        for face_id, face in model.faces.items():
            if type(face.surface) in (Cylinder, Cone):
                require_supported_input(model, face_id, face)


@contextmanager
def stored_face_validation(model, face_id):
    """While persisting ``model``, accept a face outside the input range on either earlier verdict.

    R4 validation without the range (what a save did before the range existed) is used when it accepts the
    face; otherwise the face is validated as with trim membership off. Every other face, and every call
    outside ``persisting_document``, is left as it is.
    """
    scope = _persisting.get()
    unsupported = scope[1] if type(scope) is tuple and scope[0] is model else None
    if (unsupported is None or not trim_membership_enabled()
            or type(model.faces[face_id].surface) not in (Cylinder, Cone)):
        yield
        return
    try:
        require_supported_input(model, face_id)
    except TrimMembershipRefusal:
        unsupported.append(face_id)
    else:
        yield
        return
    lifted = _persisting.set(_RANGE_LIFTED)
    try:
        accepted = _r4_accepts(model, face_id)
        if accepted:
            yield
    finally:
        _persisting.reset(lifted)
    if accepted:
        return
    token = _coverage.set(None)
    try:
        yield
    finally:
        _coverage.reset(token)


def replay_interior_edges(model, replay):
    """``replay()`` the interior-edge records of ``model``; while persisting it, lift the input range alone (decision 94).

    The replay runs unchanged first. Only if it refuses inside ``persisting_document(model)`` does it run once more
    with the supported input range lifted; every other check of the proof still applies, and the original
    refusal is raised if that replay also refuses. A replay that needed the lift marks the save as unsupported,
    so its qualification never gates a geometric query.
    """
    try:
        replay()
        return
    except GeometryError as error:
        scope = _persisting.get()
        if not (type(scope) is tuple and scope[0] is model):
            raise
        refusal = error
    lifted = _persisting.set(_RANGE_LIFTED)
    try:
        replay()
    except GeometryError:
        raise refusal from None
    finally:
        _persisting.reset(lifted)
    scope[1].append("interior_edges")


def _r4_accepts(model, face_id):
    from .r4_periodic_chart import validate_authored_angular_face

    try:
        return validate_authored_angular_face(model, face_id) == []
    except (GeometryError, ArithmeticError, ValueError):
        return False


def certificate_for(model, face_id, *, material_holes=False):
    """Bind a certificate to one authored face. None denotes structural exclusion."""
    face = model.faces[face_id]
    support = face.surface
    if isinstance(support, Cone):
        if type(support) is not Cone:
            raise TrimMembershipRefusal(face_id, "cone_source", "unbound cone subtype")
        from .r4_cone_trim import certificate_for as cone_certificate
        return cone_certificate(model, face_id)
    if type(support) is not Cylinder:
        return _outside_scope("support")
    require_supported_input(model, face_id)
    if any(type(model.edges[use.edge].curve) is AlgebraicTrimSpan
           for loop in (face.loop,*face.holes) for use in loop):
        from .interior_edges import _coalesced_trim
        original = None if face.holes else _coalesced_trim(model,face)
        if type(original) is not CylinderTrim:
            raise TrimMembershipRefusal(face_id,"algebraic_child_source","trim carriers do not recover one authored rectangle")
        return AlgebraicChildTrim(face_id,support,original.origin,original.frame,original.sides,
                                  original.heights,original.radius,original.boundary_error,original.lower_cap_via)
    from .r4_rational_child import certificate_if_applicable
    child = certificate_if_applicable(model, face_id)
    if child is not None:
        return child
    if face.holes and not material_holes:
        return _outside_scope("loop_shape")
    try:
        outer = _cylinder_loop(model, face_id, support, face.loop)
    except TrimMembershipRefusal as error:
        if error.predicate != "partitioned_cap":
            raise
        from .r4_orthogonal_trim import certificate_for_loops
        authored = certificate_for_loops(model,face_id,support)
        if authored is None:
            raise
        return authored
    if outer is None:
        from .r4_orthogonal_trim import certificate_for_loops
        return certificate_for_loops(model,face_id,support)
    if not face.holes:
        return outer

    holes = tuple(_cylinder_loop(model, face_id, support, loop) for loop in face.holes)
    if oblique_trim_bound(outer) or any(map(oblique_trim_bound,holes)):
        raise TrimMembershipRefusal(face_id,"hole_source","oblique sectors with holes need certified nesting")
    start, end = outer.sides
    low, high = outer.heights
    if any(hole is None or not (
        low < hole.heights[0] < hole.heights[1] < high
        and all(_det(start, ray) > 0 and _det(ray, end) > 0 for ray in hole.sides)
    ) for hole in holes):
        raise TrimMembershipRefusal(face_id, "hole_nesting", "expected strictly interior cylindrical sectors")
    for first, second in combinations(holes, 2):
        if (first.heights[1] < second.heights[0] or second.heights[1] < first.heights[0]
                or _det(first.sides[1], second.sides[0]) > 0
                or _det(second.sides[1], first.sides[0]) > 0):
            continue
        raise TrimMembershipRefusal(face_id, "hole_overlap", "projected hole sectors overlap or touch")
    record_trim_coverage("admitted:authored_sector_with_holes")
    return replace(outer, holes=holes)


def _cylinder_loop(model, face_id, support, loop):
    from .nurbs import NurbsCurve

    if len(loop)>=3 and any(type(model.edges[use.edge].curve) in (EllipticArc,RationalConicSpan) for use in loop):
        from .r4_oblique_trim import certificate_for_loop
        oblique = certificate_for_loop(model,face_id,support,loop)
        if oblique is not None:
            return oblique
    if len(loop)>=4 and any(type(model.edges[use.edge].curve) in (EllipticArc,NurbsCurve,RationalConicSpan) for use in loop):
        from .r4_partitioned_caps import certificate
        return certificate(model, face_id, support, loop)
    if len(loop)>4 and all(type(model.edges[use.edge].curve) in (Arc,Straight,LineRange) for use in loop):
        from .r4_partitioned_caps import certificate_for_arc_rectangle
        return certificate_for_arc_rectangle(model,face_id,support,loop)
    if len(loop) != 4:
        return _outside_scope("loop_shape")
    edges = tuple(model.edges[use.edge] for use in loop)
    kinds = tuple(Straight if type(edge.curve) is LineRange else type(edge.curve) for edge in edges)
    if kinds not in ((Arc, Straight, Arc, Straight), (Straight, Arc, Straight, Arc)):
        return _outside_scope("curve_types")
    origin = exact_vector(support.origin)
    axis, radial = exact_vector(support.axis), exact_vector(support.radial_direction)
    if exact_dot(axis, axis) != 1 or exact_dot(radial, radial) != 1 or exact_dot(axis, radial) != 0:
        return _outside_scope("frame")
    frame = (radial, exact_cross(axis, radial), axis)
    radius = exact(support.radius)
    source, local = [], []
    for edge in edges:
        indices = (edge.start, edge.curve.via_vertex, edge.end) if type(edge.curve) is Arc else (edge.start, edge.end)
        points = tuple(model.vertex_position(vertex) for vertex in indices)
        data = tuple(_coordinates(point, origin, frame) for point in points)
        if type(edge.curve) is Arc and len({p[2] for p in data}) != 1:
            return _outside_scope("oblique_cap")
        if type(edge.curve) in (Straight,LineRange):
            _check_retained_ruling(edge.curve,points,face_id)
            if data[0][:2]!=data[1][:2]:
                return _outside_scope("nonruling_line")
        source.append(points)
        local.append(data)

    # The authored vertex chain is authoritative. Frozen elliptic arc endpoints
    # can differ even when this native chain closes exactly.
    for a, b in zip(loop, (*loop[1:], loop[0]), strict=True):
        if model.oriented_end_vertex(a) != model.oriented_start_vertex(b):
            raise TrimMembershipRefusal(face_id, "source_closure", "native vertex chain is open")
    # Imported lazily to keep the E4 consumer free of an import cycle.
    from .curved_intersections import _exact_circumcircle

    caps, rulings, bounds = [], [], []
    engine = Canonical(0)
    for kind, points, local_points in zip(kinds, source, local, strict=True):
        if any(x == y == 0 for x, y, _ in local_points):
            raise TrimMembershipRefusal(face_id, "radial_projection", "authored vertex lies on the cylinder axis")
        if kind is Straight:
            (x, y, low), (_, _, high) = local_points
            rulings.append((tuple(sorted((low, high))), exact_ray(x, y)))
            bounds.append(_radial_error(engine, x*x + y*y, radius))
            continue
        circle = _exact_circumcircle(points)
        if circle is None:
            raise TrimMembershipRefusal(face_id, "radial_projection", "authored cap has no circumcircle")
        center, _, circle_radius_squared, _, _ = circle
        x, y, z = _coordinates(center, origin, frame)
        center_squared = x*x + y*y
        if center_squared >= circle_radius_squared:
            raise TrimMembershipRefusal(face_id, "radial_projection", "axis is outside the open cap disk")
        caps.append((z, _positive_sector(local_points, face_id)))
        bounds.append(_radial_error(engine, circle_radius_squared, radius) + _sqrt(engine, center_squared).hi)
    (first, sides), (second, other_sides) = caps
    heights = tuple(sorted((first, second)))
    if (first == second or sides != other_sides or any(h != heights for h, _ in rulings)
            or {ray for _, ray in rulings} != set(sides)):
        raise TrimMembershipRefusal(face_id, "projected_closure", "projected caps and rulings do not form one rectangle")
    record_trim_coverage("admitted:authored_sector")
    via = next(data[1][:2] for data in local if len(data) == 3 and data[1][2] == heights[0])
    return CylinderTrim(face_id, support, origin, frame, sides, heights, radius, max(bounds), via)


def _midpoint(box):
    return (box.lo + box.hi) / 2


def _linear(values, factors):
    ends = tuple(sorted((box.lo * f, box.hi * f)) for box, f in zip(values, factors, strict=True))
    return Box(sum((a for a, _ in ends), Fraction(0)), sum((b for _, b in ends), Fraction(0)))


def _check_retained_ruling(curve, points, face_id):
    if type(curve) is LineRange and tuple(curve.exact_point(t) for t in (0,1))!=tuple(map(exact_vector,points)):
        raise TrimMembershipRefusal(face_id,"retained_ruling_source","carrier endpoints differ from the authored vertices")


def _local_point(certificate, point):
    displacement = tuple(Box(b.lo - o, b.hi - o) for b, o in zip(point, certificate.origin, strict=True))
    return tuple(_linear(displacement, basis) for basis in certificate.frame)


def _endpoint_squared(engine, x, y, radius, ray):
    norm = _sqrt(engine, _ray_dot(ray, ray))
    if norm.lo == norm.hi:
        return engine.box((x - radius*ray.x/norm.lo)**2 + (y - radius*ray.y/norm.lo)**2)
    a = engine.sub(x, engine.div(radius*ray.x, norm))
    b = engine.sub(y, engine.div(radius*ray.y, norm))
    return engine.add(engine.square(a), engine.square(b))


def _projected_distance(engine, certificate, x, y, z):
    start, end = certificate.sides
    low, high = certificate.heights
    ends = tuple(_endpoint_squared(engine, x, y, certificate.radius, ray) for ray in certificate.sides)
    clamp_height = min(max(z, low), high)
    ruling_height_squared = (z - clamp_height)**2
    cap_height_squared = min((z - low)**2, (z - high)**2)
    # Along a minor arc, maximizing the planar dot product occurs on the
    # query ray when it belongs to the oriented wedge, else at an endpoint.
    if start.x*y - start.y*x >= 0 and x*end.y - y*end.x >= 0:
        radial = _sqrt(engine, x*x + y*y)
        cap = (engine.box((radial.lo - certificate.radius)**2) if radial.lo == radial.hi
               else engine.square(engine.sub(radial, certificate.radius)))
    else:
        cap = Box(min(bound.lo for bound in ends), min(bound.hi for bound in ends))
    return Box(min(*(b.lo + ruling_height_squared for b in ends), cap.lo + cap_height_squared),
               min(*(b.hi + ruling_height_squared for b in ends), cap.hi + cap_height_squared))


def _decide_local(engine, certificate, local, tolerance):
    x, y, z = local
    if type(certificate) is CylinderTrim and all(p.lo == p.hi for p in local):
        precise = _below_cap_via(certificate, x.lo, y.lo, z.lo, tolerance)
        if precise is not None:
            return precise
    if x.lo <= 0 <= x.hi and y.lo <= 0 <= y.hi:
        return None
    if isinstance(certificate, CylinderTrim):
        distance = _projected_distance
    else:
        from .r4_cone_trim import distance_squared as distance
    squared = distance(engine, certificate, *map(_midpoint, local))
    error = certificate.boundary_error + sum(point.width for point in local) / 2
    if tolerance >= error and squared.hi <= (tolerance - error)**2:
        return Membership("Boundary", squared, error, engine.level)
    if squared.lo <= (tolerance + error)**2:
        return None
    start, end = certificate.sides
    low, high = certificate.heights
    first = _linear((x, y), (-start.y, start.x))
    last = _linear((x, y), (end.y, -end.x))
    if low < z.lo and z.hi < high and first.lo > 0 and last.lo > 0:
        return Membership("Interior", squared, error, engine.level)
    if z.hi < low or z.lo > high or first.hi < 0 or last.hi < 0:
        return Membership("Exterior", squared, error, engine.level)
    return None


def _decide_holed_cylinder(engine, certificate, local, tolerance):
    outer = _decide_local(engine, certificate, local, tolerance)
    holes = tuple(_decide_local(engine, hole, local, tolerance) for hole in certificate.holes)
    if outer is None or any(hole is None for hole in holes):
        return None
    if outer.state == "Exterior" or any(hole.state == "Interior" for hole in holes):
        state = "Exterior"
    elif outer.state == "Boundary" or any(hole.state == "Boundary" for hole in holes):
        state = "Boundary"
    else:
        state = "Interior"
    boundaries = (outer, *holes)
    squared = Box(min(part.projected_distance_squared.lo for part in boundaries),
                  min(part.projected_distance_squared.hi for part in boundaries))
    return Membership(state, squared, max(part.distance_error for part in boundaries), engine.level)


def _classify(certificate, construct, tolerance, route, *, check_native=False):
    try:
        tolerance = exact(tolerance)
    except GeometryError as error:
        raise TrimMembershipRefusal(certificate.face_id, "tolerance", str(error)) from error
    if tolerance < 0:
        raise TrimMembershipRefusal(certificate.face_id, "tolerance", "expected a nonnegative length")
    record_trim_coverage(f"query:{route}")
    if isinstance(certificate, OrthogonalCylinderTrim):
        from .r4_orthogonal_trim import decide
    elif isinstance(certificate, ConeGraphTrim):
        from .r4_cone_graph_trim import decide
    elif oblique_trim_bound(certificate):
        from .r4_oblique_trim import decide
    else:
        decide = (_decide_holed_cylinder if type(certificate) is CylinderTrim and certificate.holes
                  else _decide_local)
    for level in range(L_MAX + 1):
        engine = Canonical(level)
        try:
            local = construct(engine)
            result = decide(engine, certificate, local, tolerance)
            if (result is not None and result.state != "Exterior"
                    and (check_native or type(certificate) is not CylinderTrim)):
                from .r4_cone_trim import require_native_extent
                require_native_extent(engine, certificate, local, tolerance)
        except _BudgetExhausted:
            continue
        except TrimMembershipRefusal:
            raise
        except (GeometryError, TypeError, OverflowError, ZeroDivisionError) as error:
            raise TrimMembershipRefusal(certificate.face_id, "query_construction", str(error)) from error
        if result is not None:
            record_trim_coverage(f"decision:{route}:{result.state}")
            return result
    raise TrimMembershipRefusal(certificate.face_id, "common_verdict", "band, radial lift or side remains unresolved")


def classify_point(certificate, point, tolerance):
    """Classify a Cartesian exact point or closed rational world box."""
    try:
        if len(point) != 3:
            raise ValueError("Cartesian point needs three coordinates")
        point = tuple(Box(exact(x.lo), exact(x.hi)) if isinstance(x, Box) else Box(exact(x), exact(x)) for x in point)
        if any(x.lo > x.hi for x in point):
            raise ValueError("reversed point enclosure")
    except (TypeError, ValueError, OverflowError) as error:
        raise TrimMembershipRefusal(certificate.face_id, "world_point", str(error)) from error
    return _classify(certificate, lambda _engine: _local_point(certificate, point), tolerance, "world_point")


def _bezier_value(controls, parameter):
    while len(controls) > 1:
        controls = tuple(tuple(a + parameter*(b-a) for a, b in zip(p, q, strict=True))
                         for p, q in zip(controls, controls[1:]))
    return controls[0]


def _curve_station(engine, certificate, curve, parameter):
    try:
        parameter = exact(parameter)
    except GeometryError as error:
        raise TrimMembershipRefusal(certificate.face_id, "station_parameter", str(error)) from error
    if not 0 <= parameter <= 1:
        raise TrimMembershipRefusal(certificate.face_id, "station_parameter", "outside the finite curve")
    if type(curve) in (LinePath,LineRange):
        start,end = (tuple(curve.exact_point(t) for t in (0,1)) if type(curve) is LineRange
                     else (exact_vector(curve.start),exact_vector(curve.end)))
        velocity = tuple(b-a for a, b in zip(start, end, strict=True))
        return (tuple(engine.box(a+parameter*v) for a, v in zip(start, velocity, strict=True)),
                tuple(engine.box(v) for v in velocity))
    if isinstance(certificate, RationalChildTrim) or (type(certificate) is CylinderTrim and certificate.holes):
        from .nurbs import NurbsCurve
        if type(curve) is NurbsCurve:
            from .r4_rational_child import quadratic_station, source_station
            if isinstance(certificate, RationalChildTrim):
                return source_station(engine, certificate, curve, parameter)
            low, high = sorted(map(exact, curve.domain))
            if (curve.degree == 2 and len(curve.controls) == 3 and curve.weights == (1., 1., 2.)
                    and curve.knots == (0., 0., 0., 1., 1., 1.) and 0 <= low < high <= 1):
                return quadratic_station(engine, curve, parameter)
    if type(curve) is BezierPath:
        controls = tuple(exact_vector(p) for p in curve.controls)
        degree = len(controls)-1
        derivatives = tuple(tuple(degree*(b-a) for a, b in zip(p, q, strict=True)) for p, q in zip(controls, controls[1:]))
        # A degree-0 (constant) Bezier has an empty difference net: zero velocity.
        return tuple(tuple(engine.box(x) for x in (_bezier_value(points, parameter) if points else (0, 0, 0)))
                     for points in (controls, derivatives))
    if type(curve) is RationalConicSpan:
        return tuple(tuple(engine.box(x) for x in row) for row in curve.exact_jet(parameter)[:2])
    if type(curve) is AlgebraicTrimSpan:
        return curve.source_jet(engine,parameter)
    if type(curve) is EllipticArc:
        sweep = exact(curve.sweep_angle)
        phase = exact(curve.start_angle) + parameter*sweep
        sine, cosine = (engine.box(0), engine.box(1)) if not phase else engine.sincos(phase)
        coordinates = tuple(zip(exact_vector(curve.center), exact_vector(curve.u_vector), exact_vector(curve.v_vector), strict=True))
        point = tuple(engine.add(c, engine.add(engine.mul(u, cosine), engine.mul(v, sine))) for c, u, v in coordinates)
        velocity = tuple(engine.mul(sweep, engine.sub(engine.mul(v, cosine), engine.mul(u, sine))) for _, u, v in coordinates)
        return point, velocity
    from .nurbs import NurbsCurve
    if type(curve) is NurbsCurve and curve.dimension==3:
        from .r4_nurbs_curve import exact_station_jet

        return tuple(tuple(engine.box(x) for x in row) for row in exact_station_jet(curve,parameter)[:2])
    from .exact_curves import CylinderIntersectionCurve
    if type(curve) is CylinderIntersectionCurve and curve.parameterization == "linear":
        from .r4_cylinder_branch import station_jet

        return station_jet(engine, curve, parameter)
    if type(curve) is CylinderIntersectionCurve:
        from .r4_fold_station import FOLD_PARAMETERIZATIONS, fold_station_jet

        if curve.parameterization in FOLD_PARAMETERIZATIONS:
            return fold_station_jet(engine, curve, parameter)
    from .branch_curves import BezierQuadricCurve
    if type(curve) is BezierQuadricCurve:
        from .r4_branch_station import branch_jet

        return branch_jet(engine, curve, parameter, order=1)
    from .quadric_curves import QuadricIntersectionCurve
    if type(curve) is QuadricIntersectionCurve:
        from .r4_quadric_station import station_from_definition

        return station_from_definition(engine, curve, parameter)
    raise TrimMembershipRefusal(certificate.face_id, "station_curve", f"unbound station type {type(curve).__name__}")


def _below_cap_via(certificate, x, y, z, tolerance):
    low = certificate.heights[0]
    if z >= low or (x, y) != certificate.lower_cap_via:
        return None
    a, b = certificate.sides
    if a.x*y-a.y*x <= 0 or x*b.y-y*b.x <= 0:
        return None
    # The authored minimum is vertical to its via vertex. Its projected
    # counterpart has the same azimuth and lies at the nominal radius.
    axial = (low-z)**2
    margin = tolerance**2-axial
    radius = certificate.radius
    if margin < 0:
        upper = axial + (abs(x)+radius)**2 + (abs(y)+radius)**2
        return Membership("Exterior", Box(axial, upper), certificate.boundary_error, 0)
    norm = x*x+y*y
    lhs = norm + radius*radius - margin
    if lhs <= 0 or lhs*lhs <= 4*norm*radius*radius:
        return Membership("Boundary", Box(axial, tolerance**2), certificate.boundary_error, 0)
    return None  # The two bands disagree. Preserve the canonical refusal.


def _start_clearance(certificate, curve, tolerance):
    """Bound the finite boundary from its two ruling planes and cap heights."""
    if certificate.frame != ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        return None
    try:
        t = exact(tolerance)
        start = exact_vector(curve.start)
        end = exact_vector(curve.end)  # Validate both endpoints as on the general route.
    except (GeometryError, TypeError, ValueError, OverflowError):
        return None
    if t < 0 or len(start) != 3 or len(end) != 3:
        return None
    x, y, z = (a-b for a, b in zip(start, certificate.origin, strict=True))
    low, high = certificate.heights
    precise = _below_cap_via(certificate, x, y, z, t)
    if precise is not None:
        return precise
    distance_z = min(abs(z-low), abs(z-high))
    a, b = certificate.sides
    left, right = a.x*y-a.y*x, x*b.y-y*b.x
    error = certificate.boundary_error
    radius = certificate.radius
    guard = t + error
    if distance_z > guard:
        # Each ruling lies in the vertical plane through its ray and the axis.
        lower = min(distance_z**2, left**2 / _ray_dot(a, a), right**2 / _ray_dot(b, b))
        if lower > guard**2:
            upper = (abs(x)+radius)**2 + (abs(y)+radius)**2 + distance_z**2
            inside = low < z < high and left > 0 and right > 0
            return Membership("Interior" if inside else "Exterior", Box(lower, upper), error, 0)
    if left > 0 and right > 0 and t >= error and distance_z <= t-error:
        # The nearest cap contains the query azimuth. Compare its radial
        # distance with the band using rational arithmetic and sign-safe squaring.
        upper = (t-error)**2
        rho2 = x*x + y*y
        lhs = rho2 + radius**2 - (upper-distance_z**2)
        if lhs <= 0 or lhs*lhs <= 4*rho2*radius**2:
            return Membership("Boundary", Box(distance_z**2, upper), error, 0)
    return None


def classify_station(certificate, curve, parameter, tolerance):
    """Enclose the stored curve station before chart inversion."""
    if (type(certificate) is CylinderTrim and not certificate.holes and type(curve) is LinePath
            and type(parameter) in (int, float) and parameter == 0):
        result = _start_clearance(certificate, curve, tolerance)
        if result is not None:
            record_trim_coverage("query:station")
            record_trim_coverage(f"decision:station:{result.state}")
            return result
    def construct(engine):
        point, _ = _curve_station(engine, certificate, curve, parameter)
        return _local_point(certificate, point)

    return _classify(certificate, construct, tolerance, "station")


def contains_station(certificate, curve, parameter, tolerance, *, boundary=True):
    """Closed-material membership of a curve station on an authored trim certificate.

    A station stands for the exact curve point and, at a binary64 parameter, for the point the
    curve's evaluator publishes there (owner decisions 13 and 26; at zero both signed zeros). Each
    is classified (``classify_station``, ``classify_point``) and they must give one answer, else a
    typed refusal: a published point on the other side of the band edge is not decided by the
    exact one (Codex fold-merge r1 HIGH, every station kind of ``_curve_station``)."""
    def member(result):
        return result.state == "Interior" or (result.state == "Boundary" and boundary)

    answer = member(classify_station(certificate, curve, parameter, tolerance))
    for point in _published_station_points(certificate, curve, parameter):
        if member(classify_point(certificate, point, tolerance)) != answer:
            raise TrimMembershipRefusal(certificate.face_id, "published_station",
                                        "the exact and published station points give different answers")
    return answer


def _published_station_points(certificate, curve, parameter):
    """The evaluator's published points at a binary64 ``parameter`` (none otherwise)."""
    import numpy as np

    try:
        value = exact(parameter)
    except GeometryError:
        return ()
    if not 0 <= value <= 1 or exact(float(value)) != value:
        return ()
    points = []
    for t in ((0.0, -0.0) if value == 0 else (float(value),)):
        try:
            with np.errstate(all="ignore"):
                point = tuple(float(v) for v in curve.evaluate(t))
        except (ArithmeticError, ValueError, TypeError, GeometryError) as error:
            raise TrimMembershipRefusal(certificate.face_id, "published_station", str(error)) from error
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            raise TrimMembershipRefusal(certificate.face_id, "published_station", "non-finite published point")
        points.append(point)
    return points


def classify_left_probe(certificate, curve, parameter, tolerance, offset_tolerance):
    """Construct the intended current left probe from the original station and derivative."""
    def construct(engine):
        point, velocity = _curve_station(engine, certificate, curve, parameter)
        x, y, z = _local_point(certificate, point)
        dx, dy, dz = (_linear(velocity, basis) for basis in certificate.frame)
        radial_squared = engine.add(engine.square(x), engine.square(y))
        rate = engine.div(engine.sub(engine.mul(x, dy), engine.mul(y, dx)), radial_squared)
        sweep, height = exact(certificate.support.sweep_angle), exact(certificate.support.height)
        angular_normal = engine.mul(-sweep/height, dz)
        axial_normal = engine.mul(height/sweep, rate)
        if isinstance(certificate, CylinderTrim):
            radius, slope = certificate.radius, 0
        else:
            support = certificate.support
            slope = (exact(support.radius_end)-exact(support.radius_start))/height
            radius = engine.add(exact(support.radius_start), engine.mul(z, slope))
            if radius.lo <= 0:
                raise TrimMembershipRefusal(certificate.face_id, "cone_probe", "nonpositive station radius")
        axial_squared = engine.square(axial_normal)
        if slope:
            axial_squared = engine.mul(1+slope*slope, axial_squared)
        length = engine.sqrt(engine.add(engine.square(engine.mul(radius, angular_normal)), axial_squared))
        step = engine.div(16*exact(offset_tolerance), length)
        angle = engine.mul(step, angular_normal)
        sine, cosine = engine.sincos(angle)
        if slope:
            radius = engine.add(radius, engine.mul(slope, engine.mul(step, axial_normal)))
            if radius.lo <= 0:
                raise TrimMembershipRefusal(certificate.face_id, "cone_probe", "probe crosses the apex")
        radial_scale = engine.div(radius, engine.sqrt(radial_squared))
        return (engine.mul(radial_scale, engine.sub(engine.mul(x, cosine), engine.mul(y, sine))),
                engine.mul(radial_scale, engine.add(engine.mul(x, sine), engine.mul(y, cosine))),
                engine.add(z, engine.mul(step, axial_normal)))

    return _classify(certificate, construct, tolerance, "cycle_probe")
