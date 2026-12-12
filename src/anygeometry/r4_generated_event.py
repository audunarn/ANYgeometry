"""Transient source and clipping evidence for transverse cylinder cap traces."""
from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from functools import cmp_to_key
from typing import Literal

from .arrangement_geometry import LinePath
from .cylinder_angular_lifts import ExactRay, exact_ray
from .definition_binding import definition_checksum
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .predicates import IntersectionComponent
from .r3_source_stations import enabled as source_station_identity_enabled
from .r4_angular_patch import patch_frame_coordinates
from .r4_periodic_chart import full_turn_sector, native_parameter, ray_angles, require_extent
from .r4_support_events import R4SupportRefusal, admit_r4_inputs, require_representable_arc
from .r4_trim_membership import (CylinderTrim, OrthogonalCylinderTrim, TrimMembershipRefusal, _decide_local,
                                 oblique_trim_bound, record_trim_coverage, trim_membership_enabled)
from .surfaces import Cylinder, Plane


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True, slots=True)
class AxisNormalSource:
    cylinder_digest: str
    plane_digest: str
    plane_equation: tuple
    height: F
    source_angles: tuple
    plane: Plane = field(repr=False, compare=False, metadata={"definition": False})


def axis_normal_source(plane, cylinder):
    """Bind the exact plane equation and the cylinder's oriented native interval."""
    if type(plane) is not Plane or type(cylinder) is not Cylinder:
        return None
    admit_r4_inputs((plane, cylinder), what="cap source", with_tolerance=False)                  # decision 104; no-op with R4 off
    n = exact_cross(exact_vector(plane.u_vector), exact_vector(plane.v_vector))
    axis = exact_vector(cylinder.axis)
    if any(exact_cross(n, axis)):
        return None
    if not any(n):
        raise R4SupportRefusal("cap event plane is singular")
    origin = exact_vector(cylinder.origin)
    patch_frame_coordinates(cylinder, origin)
    offset = exact_dot(n, exact_vector(plane.origin))
    height = (offset-exact_dot(n, origin))/exact_dot(n, axis)
    start = exact(cylinder.start_angle)
    return AxisNormalSource(definition_checksum(cylinder), definition_checksum(plane), (n, offset),
                            height, (start, start+exact(cylinder.sweep_angle)), plane)


@dataclass(frozen=True, slots=True)
class CapEndpoint:
    """One station of the finite trace, with its original support parameter.

    A boundary-band verdict describes physical distance. Only a bound
    authored ruling (including a proved exact tie) supplies a ruling key.
    """
    kind: 'Literal["authored_ruling", "native"]'
    ray: ExactRay | None
    native_parameter: F | None
    source_parameter: Box
    angle: Box
    world: tuple
    authored_vertex: tuple | None
    membership: 'Literal["Interior", "Boundary"]'
    station_key: tuple


@dataclass(frozen=True, slots=True)
class CapTraceEvent:
    source: AxisNormalSource
    face_id: int
    plane_face_id: int
    endpoints: tuple[CapEndpoint, CapEndpoint]
    level: int
    decision_tolerance: F
    curve_error: F
    curve_digest: str
    curve: EllipticArc = field(repr=False, compare=False, metadata={"definition": False})
    joined_from: "CapTraceEvent | None" = field(default=None, kw_only=True)

    @property
    def height(self):
        return self.source.height

    @property
    def rays(self):
        return tuple(p.ray for p in self.endpoints)

    @property
    def angles(self):
        return tuple(p.angle for p in self.endpoints)

    @property
    def endpoint_boxes(self):
        return tuple(p.world for p in self.endpoints)

    @property
    def source_vertices(self):
        return tuple(p.authored_vertex for p in self.endpoints)

    @property
    def plane_equation(self):
        return self.source.plane_equation

    @property
    def cylinder_digest(self):
        return self.source.cylinder_digest

    @property
    def plane_digest(self):
        return self.source.plane_digest

    @property
    def source_angles(self):
        return self.source.source_angles

    def reversed(self):
        from math import ulp

        curve = self.curve.subcurve(1., 0.)
        # Reversing the stored affine parameter rounds start+sweep to binary.
        # This phase shift applies uniformly over the reversed arc.
        start, sweep = exact(self.curve.start_angle), exact(self.curve.sweep_angle)
        phase = abs(exact(curve.start_angle)-start-sweep)
        # Decision 107: the reversed record's double end angle start'+sweep' and its grid half-spacing may also move
        # away from the original start; bound that growth of the binary-evaluation error (_published_error).
        old_end = self.curve.start_angle+self.curve.sweep_angle
        new_end = curve.start_angle+curve.sweep_angle
        old_grid = exact(ulp(max(abs(self.curve.start_angle), abs(old_end))))
        new_grid = exact(ulp(max(abs(curve.start_angle), abs(new_end))))
        speed = sum(abs(exact(v)) for v in (*curve.u_vector, *curve.v_vector))
        if _r4_context_on():                            # decision 109: R3-only records stay bit-identical
            phase = max(phase, abs(exact(new_end)-start)+max(F(0), new_grid-old_grid)/2)
            # The exact coefficients differ from the stored doubles by at most a relative 2**-52 (plus subnormal
            # spacing).
            speed = speed*(1+F(2)**-51)+F(2)**-1070
        return replace(self, endpoints=self.endpoints[::-1],
                       curve=curve, curve_digest=definition_checksum(curve), curve_error=self.curve_error+phase*speed)


@dataclass(frozen=True, slots=True, kw_only=True)
class CapIntersectionComponent(IntersectionComponent):
    """An opt-in query result carrying the same exact stations as batch clipping."""
    cap_event: CapTraceEvent = field(repr=False)


@dataclass(frozen=True, slots=True)
class PlateSide:
    edge: int | None
    start: tuple
    end: tuple
    inward: tuple


def _plate_disk(plane_domain, source, center, radius, tolerance, check, *, allow_partial=False):
    """Prove strict containment or separation, or retain the exact convex plate sides."""
    if len(plane_domain.boundaries) != 1:
        raise R4SupportRefusal("cap event needs one convex straight plate loop")
    loop = plane_domain.boundaries[0]
    if len(loop) < 3 or any(type(path.curve) is not LinePath for path in loop):
        raise R4SupportRefusal("cap event plate contains unsupported curved or missing sides")
    edges = [(exact_vector(path.curve.start), exact_vector(path.curve.end)) for path in loop]
    vertices = [p for p, _ in edges]
    if len(set(vertices)) != len(edges) or any(b != vertices[(i+1)%len(edges)] for i, (_, b) in enumerate(edges)):
        raise R4SupportRefusal("cap event plate loop has no exact closed chain")
    normal, offset = source.plane_equation
    if any(exact_dot(p, normal) != offset for p in vertices):
        raise R4SupportRefusal("cap event plate vertices do not lie on the source plane")
    oriented = []
    for a,b in edges:
        check()
        inward = exact_cross(normal, _sub(b,a))
        sides = [exact_dot(inward, _sub(p,a)) for p in vertices if p not in (a,b)]
        if all(s > 0 for s in sides):
            sense = 1
        elif all(s < 0 for s in sides):
            sense = -1
        else:
            raise R4SupportRefusal("cap event needs a strictly convex plate boundary")
        inward = tuple(sense*v for v in inward)
        oriented.append((exact_dot(inward,_sub(center,a)),exact_dot(inward,inward),inward))
    clearance2 = (radius+tolerance)**2
    if any(value < 0 and value*value > norm2*clearance2 for value,norm2,_ in oriented):
        return False
    if all(value > 0 and value*value > norm2*clearance2 for value,norm2,_ in oriented):
        return True
    if allow_partial:
        return tuple(PlateSide(path.source_edge,a,b,inward)
                     for path,(a,b),(_,_,inward) in zip(loop,edges,oriented,strict=True))
    raise R4SupportRefusal("partial plate clipping needs certified plate-edge stations")


def _lifts(engine, rays, reference):
    sine, cosine = engine.sincos(reference)
    lifts = []
    for ray in rays:
        if not ray.y and ray.x > 0 and abs(reference) <= 3:
            # This lift is exactly zero, including an authored native end at 0.
            lifts.append(engine.box(0))
            continue
        scale = max(abs(ray.x), abs(ray.y))
        x, y = ray.x/scale, ray.y/scale
        forward = engine.add(engine.mul(x,cosine), engine.mul(y,sine))
        lateral = engine.sub(engine.mul(y,cosine), engine.mul(x,sine))
        lifts.append(engine.add(reference, engine.atan2(lateral,forward)))
    return tuple(lifts)


def _world_points(engine, trim, center, rays):
    result=[]
    for ray in rays:
        norm=engine.sqrt(ray.x**2+ray.y**2)
        result.append(tuple(engine.add(o,engine.div(trim.radius*(ray.x*u+ray.y*v),norm))
                            for o,u,v in zip(center,*trim.frame[:2],strict=True)))
    return tuple(result)


def _clip_end(engine, authored, ray, native, parameter, lower):
    """Choose max at the low end and min at the high end of the common lift."""
    if authored.lo == authored.hi == native:
        return ray, authored, parameter
    if authored.hi < native:
        use_native = lower
    elif authored.lo > native:
        use_native = not lower
    else:
        raise _BudgetExhausted()
    if use_native:
        return None, engine.box(native), parameter
    return ray, authored, None


def _clipped_stations(engine, trim, source, tolerance):
    start, end = source.source_angles
    low, high = sorted((start, end))
    first, last = _lifts(engine, trim.sides, (low+high)/2)
    principal_overlap = first.hi < last.lo and first.hi < high and last.lo > low
    if not principal_overlap:
        # Put the CCW minor authored interval on its own unbroken lift, then
        # test its neighboring images. Each interval is shorter than pi:
        # distinct images cannot both intersect the native finite interval.
        if last.hi < first.lo:
            end_turn = 1
        elif first.hi < last.lo:
            end_turn = 0
        else:
            raise _BudgetExhausted()
        tau = engine.mul(2, engine.pi())

        def shifted(box, turn):
            return box if not turn else engine.add(box, engine.mul(turn,tau))

        possible, gaps = [], []
        for turn in (-1,0,1):
            a, b = shifted(first,turn), shifted(last,turn+end_turn)
            gap = max(a.lo-high, low-b.hi)
            if gap > 0:
                gaps.append(gap)
            else:
                possible.append((a,b))
        if not possible:
            # The minimum angular gap over these images is at most pi;
            # a lower chord bound establishes separation in both trim models.
            if 2*trim.radius*engine.sin(min(gaps)/2).lo > tolerance+trim.boundary_error:
                return None
            raise _BudgetExhausted()
        if len(possible) != 1:
            raise _BudgetExhausted()
        first,last = possible[0]
    increasing = start < end
    lo = _clip_end(engine, first, trim.sides[0], low, F(0 if increasing else 1), True)
    hi = _clip_end(engine, last, trim.sides[1], high, F(1 if increasing else 0), False)
    if lo[1].hi >= hi[1].lo:
        if lo[1].lo == lo[1].hi == hi[1].lo == hi[1].hi:
            raise R4SupportRefusal("isolated native/authored cap contact needs a point record")
        raise _BudgetExhausted()
    return (lo,hi) if increasing else (hi,lo)


class _EndpointBandUnresolved(_BudgetExhausted):
    def __init__(self, parameter, local):
        self.parameter = parameter
        self.local = local


def _endpoint(engine, choice, trim, source, plane_id, center, authored_vertex, tolerance):
    ray, angle, parameter = choice
    start, end = source.source_angles
    parameter_bounds = sorted(((angle.lo-start)/(end-start), (angle.hi-start)/(end-start)))
    parameter_box = (native_parameter(engine,trim,ray) if ray is not None and full_turn_sector(trim)
                     else Box(*parameter_bounds))
    if ray is None:
        # The native endpoint is a separate source station even if its
        # Cartesian output rounds onto an authored ruling or lies in its band.
        sine, cosine = engine.sincos(angle.lo)
        x, y = engine.mul(trim.radius, cosine), engine.mul(trim.radius, sine)
        local = (x, y, engine.box(source.height))
        verdict = _decide_local(engine, trim, local, tolerance)
        if verdict is None:
            raise _EndpointBandUnresolved(parameter, local)
        if verdict.state not in ("Boundary", "Interior"):
            raise R4SupportRefusal("native cap endpoint has no common finite material membership")
        world = tuple(engine.add(o, engine.add(engine.mul(a,x),engine.mul(b,y)))
                      for o,a,b in zip(center,*trim.frame[:2],strict=True))
        key = ("native_cap", trim.face_id, plane_id, source.cylinder_digest, source.plane_digest,
               source.height, source.source_angles, parameter)
        return CapEndpoint("native",None,parameter,parameter_box,angle,world,None,verdict.state,key)
    if authored_vertex is None:
        raise R4SupportRefusal("authored cap endpoint lacks its incident ruling station")
    x, y, z = patch_frame_coordinates(trim.support,authored_vertex)
    if z != source.height or not (x or y) or exact_ray(x,y) != ray:
        raise R4SupportRefusal("authored cap endpoint differs from its reported ruling station")
    if trim.boundary_error > tolerance:
        raise R4SupportRefusal("authored cap endpoint is outside the joint boundary-error allowance")
    world, = _world_points(engine,trim,center,(ray,))
    key = ("authored_ruling",trim.face_id,ray,source.height)
    return CapEndpoint("authored_ruling",ray,parameter,parameter_box,angle,world,
                       authored_vertex,"Boundary",key)


def _coefficients(trim, center):
    return (center, *(tuple(trim.radius*c for c in basis) for basis in trim.frame[:2]))


def _holes_on_cap(trim, height, tolerance):
    active = []
    for hole in trim.holes:
        low, high = hole.heights
        margin = tolerance+hole.boundary_error
        if height < low-margin or height > high+margin:
            continue
        if not low+margin < height < high-margin:
            raise R4SupportRefusal("cap meets a cylindrical hole's axial clearance band")
        active.append(hole)
    return tuple(active)


def _ordered_hole_rays(holes):
    def compare(first, second):
        a,b = first.sides[0],second.sides[0]
        det = a.x*b.y-a.y*b.x
        return -1 if det>0 else 1 if det<0 else 0

    return tuple(ray for hole in sorted(holes,key=cmp_to_key(compare)) for ray in hole.sides)


def _clipped_sections(engine, trim, source, tolerance, holes):
    increasing = source.source_angles[0] < source.source_angles[1]
    if full_turn_sector(trim):
        try:
            require_extent(trim,tolerance)
        except TrimMembershipRefusal as error:
            raise R4SupportRefusal(str(error)) from error
        left,right = trim.sides
        rays = (left,*_ordered_hole_rays(holes),right)
        angles = ray_angles(engine,trim,rays)
        if any(a.hi >= b.lo for a,b in zip(angles,angles[1:])):
            raise _BudgetExhausted()
        stations = tuple((ray,angle,None) for ray,angle in zip(rays,angles,strict=True))
        sections = tuple(zip(stations[::2],stations[1::2],strict=True))
        return sections if increasing else tuple((b,a) for a,b in reversed(sections))
    if isinstance(trim,OrthogonalCylinderTrim):
        from .r4_orthogonal_trim import section_rays
        pairs = section_rays(trim,source.height,tolerance)
        sections = []
        for rays in pairs:
            section = _clipped_stations(engine,replace(trim,sides=rays),source,tolerance)
            if section is None or any(choice[0] is None for choice in section):
                raise R4SupportRefusal("later cap lacks its original finite ruling incidences in the native interval")
            sections.append(section)
        return tuple(sections if source.source_angles[0]<source.source_angles[1] else reversed(sections))
    outer = _clipped_stations(engine,trim,source,tolerance)
    if outer is None:
        return ()
    if trim.holes and any(choice[0] is None for choice in outer):
        raise R4SupportRefusal("a holed cylinder cap requires both outer ruling incidences")
    if not holes:
        return (outer,)

    low, high = outer if increasing else outer[::-1]
    # With both outer ends bound to authored rulings, the native interval
    # contains every hole ray. Use its stored midpoint as the common lift.
    reference = sum(source.source_angles)/2

    hole_rays = _ordered_hole_rays(holes)
    inner = tuple((ray,angle,None) for ray,angle in zip(hole_rays,_lifts(engine,hole_rays,reference),strict=True))
    stations = (low,*inner,high)
    if any(a[1].hi >= b[1].lo for a,b in zip(stations,stations[1:])):
        raise _BudgetExhausted()
    sections = tuple(zip(stations[::2],stations[1::2],strict=True))
    return sections if increasing else tuple((b,a) for a,b in reversed(sections))


def _output_error(vectors, angles, curve):
    start,sweep = exact(curve.start_angle),exact(curve.sweep_angle)
    phase_error = max(max(abs(value-box.lo),abs(value-box.hi))
                      for value,box in zip((start,start+sweep),angles,strict=True))
    coefficient_error = sum(abs(exact(a)-b) for v,w in zip(
        (curve.center,curve.u_vector,curve.v_vector),vectors,strict=True) for a,b in zip(v,w,strict=True))
    return coefficient_error+phase_error*sum(abs(k) for v in vectors[1:] for k in v)


def _published_error(vectors, angles, curve):
    """Decision 104 (Codex r1): the error of the binary record as evaluate() forms it, a refusal bound only. The end
    angle is the double start+sweep; the double angle grid (spacing <= ulp(max |angle|)) adds half a spacing and the
    rounded product sweep*t adds ulp(|sweep|) (as r4_plane_cylinder._rounded_arc)."""
    from math import isfinite, ulp

    start, end = float(curve.start_angle), float(curve.start_angle)+float(curve.sweep_angle)
    if not isfinite(end):
        return None
    phase_error = max(max(abs(value-box.lo),abs(value-box.hi))
                      for value,box in zip((exact(start),exact(end)),angles,strict=True))
    phase_error += exact(ulp(max(abs(start),abs(end))))/2+exact(ulp(abs(float(curve.sweep_angle))))
    coefficient_error = sum(abs(exact(a)-b) for v,w in zip(
        (curve.center,curve.u_vector,curve.v_vector),vectors,strict=True) for a,b in zip(v,w,strict=True))
    return coefficient_error+phase_error*sum(abs(k) for v in vectors[1:] for k in v)


def _published_within(vectors, angles, curve, available_error):
    error = _published_error(vectors, angles, curve)
    return error is not None and error <= available_error


def _r4_context_on():
    from .r4_angular_patch import angular_patch_enabled

    return angular_patch_enabled() or trim_membership_enabled()


def _record_error(vectors, angles, curve):
    """Decision 107: the reported and replayed error of a cap record, the larger of the exact-interval error and the
    binary-evaluation bound (_published_error); None (no finite bound) where the double end angle is not finite.
    Decision 109: only with an R4 context on; otherwise (R3 source stations alone) the exact-interval error as
    before, so R3-only records stay bit-identical. Decision 108: neither bound covers the libm cos/sin and Cartesian
    rounding inside evaluate() (a documented limit)."""
    if not _r4_context_on():
        return _output_error(vectors, angles, curve)
    published = _published_error(vectors, angles, curve)
    return None if published is None else max(_output_error(vectors, angles, curve), published)


def _output_curve(trim, center, angles, source_angles, available_error):
    vectors = _coefficients(trim,center)
    try:
        rounded = tuple(tuple(map(float,v)) for v in vectors)
    except OverflowError:               # decision 102: beyond the binary range
        raise R4SupportRefusal("nonfinite plane/cylinder output") from None
    require_representable_arc(*rounded)
    # Preserve the existing native record when it also represents the exact
    # *clipped* interval to the owning error bound. It is purely an output
    # choice made after both source rays passed the finite-interval test.
    native_start, native_end = source_angles
    native = EllipticArc(*rounded,float(native_start),float(native_end-native_start))
    native_error = _output_error(vectors,angles,native)
    if native_error <= available_error and _published_within(vectors,angles,native,available_error):
        return native,_record_error(vectors,angles,native)                        # decision 107: honest error
    a,b = angles
    if float(a.lo) != float(a.hi) or float(b.lo-a.hi) != float(b.hi-a.lo):
        raise _BudgetExhausted()
    start = float(a.lo)
    sweep = float(b.lo-a.hi)
    if not sweep:
        raise R4SupportRefusal("cap trace endpoint angles collapse in the binary curve record")
    curve = EllipticArc(*rounded, start, sweep)
    error = _output_error(vectors,angles,curve)
    if error <= available_error and not _published_within(vectors,angles,curve,available_error):
        raise R4SupportRefusal("cap trace binary record misses its exact angular interval")
    honest = _record_error(vectors,angles,curve)                                  # decision 107: honest error
    if honest is None:
        raise R4SupportRefusal("cap trace binary record has no finite end angle")
    return curve, honest


def validate_event(event, certificate, curve, tolerance, check):
    """Validate the exact endpoint keys and their paired binary output witness."""
    if not trim_membership_enabled() and not source_station_identity_enabled():
        raise GeometryError("cap event validation requires active R4 trim membership or R3 source stations")
    admit_r4_inputs((getattr(certificate, "support", None),), tolerance, what="cap event")    # decision 104
    check()
    if (type(event) is not CapTraceEvent or certificate is None or event.face_id != certificate.face_id
            or event.cylinder_digest != definition_checksum(certificate.support)
            or event.curve is not curve or event.curve_digest != definition_checksum(curve)
            or len(event.endpoints) != 2 or (not oblique_trim_bound(certificate)
                                            and any(type(p) is not CapEndpoint for p in event.endpoints))):
        raise R4SupportRefusal("cap event source binding differs from its curve or authored trim")
    normal, offset = event.plane_equation
    axis = certificate.frame[2]
    start = exact(certificate.support.start_angle)
    if (not any(normal) or any(exact_cross(normal,axis))
            or event.height*exact_dot(normal,axis)+exact_dot(normal,certificate.origin) != offset
            or event.source_angles != (start,start+exact(certificate.support.sweep_angle))
            or event.source != axis_normal_source(event.source.plane,certificate.support)):
        raise R4SupportRefusal("cap event equation or native interval is inconsistent with its source")
    if type(event.level) is not int or not 0 <= event.level <= L_MAX or event.decision_tolerance < 0:
        raise R4SupportRefusal("cap event has no canonical refinement level")
    if event.joined_from is not None:
        from .r4_stored_ruling_join import joined_event

        original = event.joined_from
        if type(original) is not CapTraceEvent or original.joined_from is not None:
            raise R4SupportRefusal("joined cap lacks a detached original native event")
        validate_event(original, certificate, original.curve, tolerance, check)
        reverse = event.curve.sweep_angle < 0
        worlds = event.source_vertices[::-1] if reverse else event.source_vertices
        expected = joined_event(original, certificate, worlds, check)
        if reverse:
            expected = expected.reversed()
        if event != expected or event.curve_error + certificate.boundary_error > exact(tolerance):
            raise R4SupportRefusal("joined cap differs from the source-qualified ruling event")
        return event
    engine = Canonical(event.level)
    center = tuple(o+event.height*a for o,a in zip(certificate.origin,axis,strict=True))
    tolerance = exact(tolerance)
    if oblique_trim_bound(certificate):
        from .r4_oblique_sections import validate_oblique_event
        return validate_oblique_event(event,certificate,center,tolerance,check)
    holes = _holes_on_cap(certificate,event.height,max(tolerance,event.decision_tolerance))
    if isinstance(certificate,OrthogonalCylinderTrim):
        from .r4_orthogonal_trim import section_rays
        section_rays(certificate,event.height,max(tolerance,event.decision_tolerance))
    boundary_error = max(hole.boundary_error for hole in (certificate,*holes))
    trim = replace(certificate,boundary_error=boundary_error) if holes else certificate
    try:
        sections = _clipped_sections(engine,trim,event.source,event.decision_tolerance,holes)
        if (curve.sweep_angle > 0) != (event.source_angles[1] > event.source_angles[0]):
            sections = tuple(section[::-1] for section in sections)
        matching = [section for section in sections if tuple(choice[0] for choice in section)==event.rays]
        if len(matching)!=1:
            raise R4SupportRefusal("cap event endpoint keys lack a unique material interval on its source")
        choices, = matching
        endpoints = tuple(_endpoint(engine,choice,trim,event.source,event.plane_face_id,
                                    center,actual.authored_vertex,event.decision_tolerance)
                          for choice,actual in zip(choices,event.endpoints,strict=True))
        if tolerance != event.decision_tolerance:
            for choice,actual in zip(choices,event.endpoints,strict=True):
                _endpoint(engine,choice,trim,event.source,event.plane_face_id,
                          center,actual.authored_vertex,tolerance)
    except _BudgetExhausted as exc:
        raise R4SupportRefusal("cap event station enclosure cannot be reproduced") from exc
    record_error = _record_error(_coefficients(certificate,center),event.angles,curve)        # decision 107
    if endpoints != event.endpoints or record_error is None or record_error > event.curve_error:
        raise R4SupportRefusal("cap event endpoint or output witness differs from its source")
    low,high = certificate.heights
    if (not low+tolerance+certificate.boundary_error < event.height < high-tolerance-certificate.boundary_error
            or event.curve_error+boundary_error > tolerance):
        raise R4SupportRefusal("cap event lacks common finite-boundary clearance")
    return event


def clip_axis_normal_cap(plane_domain, cylinder_domain, source, tolerance, check):
    """Bind a single section for consumers that require a full-width cap."""
    sections = clip_axis_normal_cap_sections(plane_domain,cylinder_domain,source,tolerance,check)
    if len(sections)>1:
        raise R4SupportRefusal("multiple cap sections require source-bound hole junction ordering")
    return sections[0] if sections else None


def clip_axis_normal_cap_sections(plane_domain, cylinder_domain, source, tolerance, check, *, allow_partial=False):
    """Clip the complete source circle to its admitted authored cap sections.

    The convex plate must contain the full disk or be provably disjoint. At a
    separated interior height each event covers one exact material interval.
    The endpoint of a clipped hole is bound to its original finite ruling.
    """
    if not trim_membership_enabled() and not source_station_identity_enabled():
        raise GeometryError("cap section clipping requires active R4 trim membership or R3 source stations")
    admit_r4_inputs((plane_domain.support, cylinder_domain.support), tolerance, what="cap section")  # decision 104
    check()
    trim = cylinder_domain._r4_trim_certificate()
    if (source is None or trim is None
            or source != axis_normal_source(plane_domain.support, cylinder_domain.support)):
        raise R4SupportRefusal("axis-normal cap source lacks its bound authored domains")
    tol = exact(tolerance)
    if tol < 0:
        raise R4SupportRefusal("negative finite cap tolerance")
    if oblique_trim_bound(trim):
        from .r4_oblique_sections import oblique_cap_sections
        center = tuple(o+source.height*a for o,a in zip(trim.origin,trim.frame[2],strict=True))
        plate = _plate_disk(plane_domain,source,center,trim.radius,tol,check,allow_partial=allow_partial)
        if plate is False:
            return ()
        sections = oblique_cap_sections(trim,source,plane_domain.face_id,center,tol,check)
        if plate is True:
            return sections
        from .r4_partial_plate_cap import clip_partial_plate
        return clip_partial_plate(sections,trim,plate,center,tol,check)
    ordering = (cylinder_domain._r4_cylinder_ordering(material_holes=True) if trim is not None and trim.holes
                else cylinder_domain._r4_cylinder_ordering())
    if ordering is None:
        raise R4SupportRefusal("axis-normal cap source lacks its bound authored domains")
    z = source.height
    lo,hi = trim.heights
    native_lo,native_hi = sorted((0, exact(trim.support.height)))
    error = trim.boundary_error
    if z < lo-tol-error or z > hi+tol+error or z < native_lo-tol or z > native_hi+tol:
        return ()
    if (not lo+tol+error < z < hi-tol-error or not native_lo <= z <= native_hi):
        raise R4SupportRefusal("cap event meets an axial end or its uncertainty band")
    center = tuple(o+z*a for o,a in zip(trim.origin,trim.frame[2],strict=True))
    plate = _plate_disk(plane_domain,source,center,trim.radius,tol,check,allow_partial=allow_partial)
    if plate is False:
        return ()
    holes = _holes_on_cap(trim,z,tol)
    if holes:
        error=max(hole.boundary_error for hole in (trim,*holes))
        trim=replace(trim,boundary_error=error)
    start,end = source.source_angles
    if not full_turn_sector(trim) and not 0 < abs(end-start) <= 3:
        raise R4SupportRefusal("cap event needs a common partial angular lift")
    if isinstance(trim,OrthogonalCylinderTrim):
        from .r4_orthogonal_trim import section_rays
        rays = {ray for pair in section_rays(trim,z,tol) for ray in pair}
    else:
        rays = {ray for sector in (trim,*holes) for ray in sector.sides}
    rulings={}
    for edge in (*ordering.native,*(edge for loop in ordering.hole_native for edge in loop)):
        (x,y,z0),(u,v,z1) = edge.endpoints
        if (x,y)!=(u,v) or z0==z1:
            continue
        ray = exact_ray(x,y)
        interior = min(z0,z1)<z<max(z0,z1)
        subdivided_outer = type(trim) is CylinderTrim and ray in trim.sides and z in (z0,z1)
        if interior or subdivided_outer:
            world = tuple(o+x*a+y*b for o,a,b in zip(center,*trim.frame[:2],strict=True))
            if rulings.setdefault(ray,world)!=world:
                raise R4SupportRefusal("cap event finds inconsistent points on a ruling ray")
    if set(rulings) != rays:
        raise R4SupportRefusal("cap event lacks its exact incident authored rulings")
    levels = range(L_MAX+1) if plate is True else (L_MAX,)
    for level in levels:
        check()
        engine = Canonical(level)
        try:
            clipped = _clipped_sections(engine,trim,source,tol,holes)
            events = []
            for choices in clipped:
                check()
                endpoints = tuple(_endpoint(engine,choice,trim,source,plane_domain.face_id,
                                            center,rulings.get(choice[0]),tol) for choice in choices)
                angles = tuple(e.angle for e in endpoints)
                curve,curve_error = _output_curve(trim,center,angles,source.source_angles,tol-error)
                events.append((curve,CapTraceEvent(source,cylinder_domain.face_id,plane_domain.face_id,endpoints,
                                                   level,tol,curve_error,definition_checksum(curve),curve)))
        except _EndpointBandUnresolved as exhausted:
            if level == L_MAX:
                refusal = R4SupportRefusal("native cap endpoint has no certified common authored/projected band verdict")
                refusal.native_parameter = exhausted.parameter
                refusal.local_enclosure = exhausted.local
                raise refusal from exhausted
            continue
        except _BudgetExhausted:
            continue
        if any(event.curve_error+error>tol for _,event in events):
            continue
        ranges = sorted(tuple(sorted((exact(curve.start_angle),exact(curve.start_angle)+exact(curve.sweep_angle))))
                        for curve,_ in events)
        if any(first[1]>=second[0] for first,second in zip(ranges,ranges[1:])):
            raise R4SupportRefusal("cap sections share a rounded angular interval")
        for curve,event in events:
            validate_event(event,trim,curve,tol,check)
            record_trim_coverage("admitted:cap_trace_event")
        if plate is True:
            return tuple(events)
        from .r4_partial_plate_cap import clip_partial_plate
        return clip_partial_plate(tuple(events),trim,plate,center,tol,check)
    raise R4SupportRefusal("cap event source extent, endpoint lift or output bound is unresolved")
