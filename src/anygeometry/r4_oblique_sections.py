"""Axis-normal sections with authenticated ports on oblique cylinder caps."""

from dataclasses import dataclass
from typing import Literal  # noqa: F401 - resolves the string annotation (typing.get_type_hints)
from fractions import Fraction as F

from .cylinder_angular_lifts import exact_ray
from .definition_binding import definition_checksum
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_dot, exact_vector
from .r4_elliptic_curve import _clip, _slabs
from .r4_generated_event import CapEndpoint, CapTraceEvent, _coefficients, _output_curve, _record_error
from .r4_support_events import R4SupportRefusal
from .r4_trim_membership import (_linear, _local_point, _sqrt, classify_point, record_trim_coverage,
                                 trim_membership_enabled)
from .rational_conic_span import RationalConicSpan


@dataclass(frozen=True, slots=True)
class _Section:
    center: tuple
    u_vector: tuple
    v_vector: tuple
    start_angle: F
    sweep_angle: F


@dataclass(frozen=True, slots=True)
class ObliqueCapEndpoint(CapEndpoint):
    """An endpoint bound to an oblique cap or its existing split vertex."""

    # A string annotation, as in ``CapEndpoint``: a typing object in the slots class's annotation cell is
    # module state the planning ledger declines (tests/test_r4_planning_module_state.py).
    kind: 'Literal["authored_oblique_cap","authored_oblique_vertex"]'


def _overlap(first, second):
    return all(a.lo<=b.hi and b.lo<=a.hi for a,b in zip(first,second,strict=True))


def _exact_point(boxes):
    return tuple(value.lo for value in boxes) if all(value.lo==value.hi for value in boxes) else None


def _cap_roots(engine, trim, height, plane):
    offset,mx,my = plane
    norm_squared = mx*mx+my*my
    if not norm_squared:
        return ()
    residual = height-offset
    root_squared = (trim.radius**2-residual**2/norm_squared)/norm_squared
    if root_squared<0:
        return ()
    root = _sqrt(engine,root_squared)
    if root.lo==root.hi:
        return tuple((sign,tuple(map(engine.box,(
            residual*mx/norm_squared-sign*my*root.lo,
            residual*my/norm_squared+sign*mx*root.lo,
            height,
        )))) for sign in ((-1,1) if root_squared else (0,)))
    return tuple((sign,(
        engine.sub(residual*mx/norm_squared,engine.mul(sign*my,root)),
        engine.add(residual*my/norm_squared,engine.mul(sign*mx,root)),
        engine.box(height),
    )) for sign in ((-1,1) if root_squared else (0,)))


def _cap_parameter(engine, trim, curve, local):
    if type(curve) is EllipticArc:
        u,v = curve.u_vector,curve.v_vector
    elif type(curve) is RationalConicSpan:
        u,v = curve.radial,curve.tangent
    else:
        raise R4SupportRefusal("oblique section port has no certified cap parameterization")
    u,v = map(exact_vector,(u,v))
    x,y,_ = local
    radius_squared = trim.radius**2
    axes = trim.frame[:2]
    cosine_numerator = _linear((x,y),tuple(exact_dot(u,a) for a in axes))
    sine_numerator = _linear((x,y),tuple(exact_dot(v,a) for a in axes))
    if type(curve) is RationalConicSpan:
        start,end = curve.domain
        denominator = Box(radius_squared+cosine_numerator.lo,radius_squared+cosine_numerator.hi)
        if denominator.lo<=0:
            raise _BudgetExhausted()
        if sine_numerator.lo==sine_numerator.hi and denominator.lo==denominator.hi:
            station = sine_numerator.lo/denominator.lo
            parameter = engine.box((station-start)/(end-start))
        else:
            station = engine.div(sine_numerator,denominator)
            parameter = engine.div(engine.sub(station,start),end-start)
    else:
        cosine = engine.div(cosine_numerator,radius_squared)
        sine = engine.div(sine_numerator,radius_squared)
        sweep = exact(curve.sweep_angle)
        si,co = engine.sincos(exact(curve.start_angle)+sweep/2)
        forward = engine.add(engine.mul(cosine,co),engine.mul(sine,si))
        lateral = engine.sub(engine.mul(sine,co),engine.mul(cosine,si))
        if forward.lo<=0:
            raise _BudgetExhausted()
        parameter = engine.add(F(1,2),engine.div(engine.atan2(lateral,forward),sweep))
    if not 0<parameter.lo<=parameter.hi<1:
        raise R4SupportRefusal("oblique section port lies outside the authored cap interior")
    return parameter


def _authored_port(engine, trim, source, piece, side, point):
    at_vertex = _exact_point(point)
    if at_vertex is not None:
        vertices = {vertex for vertex,stored in piece.vertices if stored==at_vertex}
        if len(vertices)==1:
            vertex, = vertices
            return "authored_oblique_vertex",trim.face_id,vertex,source.height
    left,right = piece.sides
    if _linear(point[:2],(-left.y,left.x)).lo<=0 or _linear(point[:2],(right.y,-right.x)).lo<=0:
        raise R4SupportRefusal("oblique cap station lacks a source piece interior or exact vertex")
    cap_t = _cap_parameter(engine,trim,piece.curve,point)
    return ("authored_oblique_cap",trim.face_id,piece.edge,definition_checksum(piece.curve),source.height,side,cap_t)


def _endpoint(engine, trim, source, plane_id, root, candidates, tolerance):
    local = _local_point(trim,root.point)
    exact_local = _exact_point(local)
    t = root.parameter
    native = t.lo if t.lo==t.hi and t.lo in (0,1) else None
    start,end = source.source_angles
    angle = engine.add(start,engine.mul(end-start,t))
    matches = tuple((kind,index,side,point) for kind,index,side,point in candidates
                    if (_overlap(local,point) if native is None else
                        exact_local is not None and exact_local==_exact_point(point)))
    if not matches and native is not None:
        state = classify_point(trim,root.point,tolerance).state
        if state=="Exterior":
            raise R4SupportRefusal("native oblique section endpoint lacks common material membership")
        key = ("native_cap",trim.face_id,plane_id,source.cylinder_digest,source.plane_digest,
               source.height,source.source_angles,native)
        return CapEndpoint("native",None,native,t,angle,root.point,None,state,key)
    if not matches:
        raise R4SupportRefusal("oblique section station lacks a unique authored carrier root")
    kind,index,side,point = matches[0]
    key = None
    if len(matches)>1:
        if _exact_point(point) is None or any(other_kind!="authored_oblique_cap" or other_point!=point
                                             for other_kind,_,_,other_point in matches):
            raise R4SupportRefusal("oblique section station lacks a unique authored carrier root")
        keys = {_authored_port(engine,trim,source,piece,branch,station) for _,piece,branch,station in matches}
        if len(keys)!=1 or next(iter(keys))[0]!="authored_oblique_vertex":
            raise R4SupportRefusal("oblique section cap roots lack one shared source vertex")
        key, = keys
    transformed = tuple(_linear(point,basis) for basis in zip(*trim.frame,strict=True))
    world = tuple(Box(o+value.lo,o+value.hi) for o,value in zip(trim.origin,transformed,strict=True))
    vertex = _exact_point(world)
    if kind=="authored_ruling":
        ray = trim.sides[index]
        key = (kind,trim.face_id,ray,source.height)
        return CapEndpoint(kind,ray,native,t,angle,world,vertex,"Boundary",key)
    if key is None:
        key = _authored_port(engine,trim,source,index,side,point)
    return ObliqueCapEndpoint(key[0],None,native,t,angle,world,vertex,"Boundary",key)


def oblique_cap_sections(trim, source, plane_id, center, tolerance, check):
    """Clip the exact section and tie every emitted endpoint to its source."""
    if not trim_membership_enabled():
        raise GeometryError("oblique section clipping requires active R4 trim membership")
    check()
    z = source.height
    error = trim.boundary_error
    native_low,native_high = sorted((0,exact(trim.support.height)))
    if z<trim.heights[0]-tolerance-error or z>trim.heights[1]+tolerance+error:
        return ()
    if z<native_low-tolerance or z>native_high+tolerance:
        return ()
    if not native_low<=z<=native_high:
        raise R4SupportRefusal("oblique section reaches the native axial clearance band")
    if any(abs(z-h)<=tolerance+error for _,_,lo,hi in trim.rulings for h in (lo,hi)):
        raise R4SupportRefusal("oblique section meets a trim corner clearance band")
    if error>tolerance:
        raise R4SupportRefusal("oblique cap representation exceeds the section tolerance")
    pieces = tuple(piece for chain in trim.cap_sources for piece in chain)
    if any(piece.plane==(z,0,0) for piece in pieces):
        raise R4SupportRefusal("oblique section coincides with a horizontal cap piece")
    start,end = source.source_angles
    low,high = sorted((start,end))
    exact_curve = _Section(*_coefficients(trim,center),start,end-start)
    engine = Canonical(L_MAX)
    try:
        slabs = tuple(_slabs(engine,exact_curve,low,high))
        intervals = _clip(engine,slabs,trim,tolerance,start,end-start,check)
        if any(len(interval)!=2 for interval in intervals):
            raise R4SupportRefusal("isolated oblique cap contact needs a point record")
        candidates = [
            ("authored_ruling",i,None,tuple(map(engine.box,(x,y,z))))
            for i,(x,y,lo,hi) in enumerate(trim.rulings) if lo<z<hi
        ]
        roots = {plane:_cap_roots(engine,trim,z,plane) for plane in dict.fromkeys(piece.plane for piece in pieces)}
        for piece in pieces:
            left,right = piece.sides
            candidates.extend(("authored_oblique_cap",piece,side,point) for side,point in roots[piece.plane]
                              if _linear(point[:2],(-left.y,left.x)).hi>=0
                              and _linear(point[:2],(right.y,-right.x)).hi>=0)
        events = []
        for interval in intervals:
            check()
            endpoints = tuple(_endpoint(engine,trim,source,plane_id,root,candidates,tolerance) for root in interval)
            angles = tuple(end.angle for end in endpoints)
            curve,curve_error = _output_curve(trim,center,angles,source.source_angles,tolerance-error)
            if curve_error+error>tolerance:
                raise R4SupportRefusal("oblique section output exceeds its tolerance")
            events.append((curve,CapTraceEvent(source,trim.face_id,plane_id,endpoints,L_MAX,tolerance,
                                               curve_error,definition_checksum(curve),curve)))
            record_trim_coverage("admitted:oblique_cap_section")
        ranges = sorted(tuple(sorted((exact(curve.start_angle),exact(curve.start_angle)+exact(curve.sweep_angle))))
                        for curve,_ in events)
        if any(left[1]>=right[0] for left,right in zip(ranges,ranges[1:])):
            raise R4SupportRefusal("oblique cap sections share a rounded angular interval")
        return tuple(events)
    except _BudgetExhausted as error:
        raise R4SupportRefusal("oblique cap section event or authored port is unresolved") from error


def validate_oblique_event(event, trim, center, tolerance, check):
    if not trim_membership_enabled():
        raise GeometryError("oblique section validation requires active R4 trim membership")
    expected = oblique_cap_sections(trim,event.source,event.plane_face_id,center,event.decision_tolerance,check)
    forward = (event.curve.sweep_angle>0)==(event.source_angles[1]>event.source_angles[0])
    matches = tuple(candidate for _,candidate in expected
                    if event.endpoints==(candidate.endpoints if forward else candidate.endpoints[::-1]))
    record_error = _record_error(_coefficients(trim,center),event.angles,event.curve)        # decision 107
    if (len(matches)!=1 or event.level!=L_MAX or event.curve_error<0 or record_error is None
            or record_error>event.curve_error
            or event.curve_error+trim.boundary_error>tolerance):
        raise R4SupportRefusal("oblique section differs from its live authored ports or output allowance")
    return event
