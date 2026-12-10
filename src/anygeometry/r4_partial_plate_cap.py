"""Clip a certified cylinder section against the finite sides of its plate."""

from dataclasses import dataclass
from typing import Literal  # noqa: F401 - resolves the string annotation (typing.get_type_hints)
from fractions import Fraction as F

from .definition_binding import definition_checksum
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_dot
from .r4_generated_event import CapEndpoint, CapTraceEvent, _coefficients, _output_curve, _sub
from .r4_support_events import R4SupportRefusal
from .r4_trim_membership import (_linear, _local_point, _sqrt,
                                  classify_point, record_trim_coverage)


@dataclass(frozen=True, slots=True)
class PlateEdgeStation:
    edge: int
    start: tuple
    end: tuple
    parameter: Box


@dataclass(frozen=True, slots=True)
class PlateCapEndpoint(CapEndpoint):
    # String annotation, as in ``CapEndpoint`` (planning ledger; see ``ObliqueCapEndpoint``).
    kind: 'Literal["authored_plate_side"]'
    plate_station: PlateEdgeStation


@dataclass(frozen=True, slots=True)
class PartialPlateCapTrace(CapTraceEvent):
    plate_sides: tuple


@dataclass(frozen=True, slots=True)
class _PlateRoot:
    side: object
    parameter: Box
    world: tuple
    tangent: bool


def _roots(engine, sides, center, radius, check):
    for side in sides:
        check()
        a = _sub(side.start,center)
        direction = _sub(side.end,side.start)
        leading = exact_dot(direction,direction)
        middle = exact_dot(a,direction)
        discriminant = middle**2-leading*(exact_dot(a,a)-radius**2)
        if discriminant<0:
            continue
        root = _sqrt(engine,discriminant)
        for sign in (-1,1) if discriminant else (0,):
            check()
            limits = sorted(((-middle+sign*bound)/leading for bound in (root.lo,root.hi)))
            parameter = Box(*limits)
            if parameter.hi<0 or parameter.lo>1:
                continue
            point = tuple(Box(start+min(v*parameter.lo,v*parameter.hi),start+max(v*parameter.lo,v*parameter.hi))
                          for start,v in zip(side.start,direction,strict=True))
            yield _PlateRoot(side,parameter,point,not discriminant)


def _angle(engine, trim, point, reference, sine, cosine):
    x,y,_ = _local_point(trim,point)
    forward = engine.add(engine.mul(x,cosine),engine.mul(y,sine))
    if forward.hi<=0:
        return None  # The complete cylinder subarc lies in the reference semicircle.
    lateral = engine.sub(engine.mul(y,cosine),engine.mul(x,sine))
    return engine.add(reference,engine.atan2(lateral,forward))


def _gate(side, point):
    value = _linear(point,side.inward)
    offset = exact_dot(side.inward,side.start)
    return Box(value.lo-offset,value.hi-offset)


def _clear_of_other_sides(engine, sides, point, tolerance, *, carrier=None):
    for side in sides:
        if side is carrier:
            continue
        clearance = tolerance*_sqrt(engine,exact_dot(side.inward,side.inward)).hi
        if _gate(side,point).lo<=clearance:
            raise R4SupportRefusal("partial plate section reaches an unbound corner or boundary clearance band")


def _plate_endpoint(engine, root, angle, event, trim, sides, tolerance):
    if root.tangent:
        raise R4SupportRefusal("partial plate tangency needs a point or boundary-incidence record")
    if (root.side.edge is None or root.parameter.lo<=0 or root.parameter.hi>=1):
        raise R4SupportRefusal("partial plate root needs one finite authored side interior")
    _clear_of_other_sides(engine,sides,root.world,tolerance,carrier=root.side)
    state = classify_point(trim,root.world,tolerance).state
    if state!="Interior":
        raise R4SupportRefusal("partial plate edge reaches the cylinder boundary clearance band")
    start,end = event.source_angles
    source_parameter = engine.div(engine.sub(angle,start),end-start)
    if source_parameter.lo<=0 or source_parameter.hi>=1:
        raise R4SupportRefusal("partial plate root lacks a finite cylinder parameter")
    p = root.parameter
    a,b = root.side.start,root.side.end
    station = (PlateEdgeStation(root.side.edge,a,b,p) if a<b else
               PlateEdgeStation(root.side.edge,b,a,Box(1-p.hi,1-p.lo)))
    key = ("authored_plate_side",event.plane_face_id,station.edge,station.start,station.end,station.parameter)
    position = tuple(v.lo for v in root.world) if all(v.lo==v.hi for v in root.world) else None
    return PlateCapEndpoint("authored_plate_side",None,None,source_parameter,angle,root.world,
                            position,state,key,station)


_WITNESSES = (F(1,2),F(1,3),F(2,3))


def _inside(engine, trim, center, sides, low, high):
    _,u,v = _coefficients(trim,center)
    for weight in _WITNESSES:
        angle = low+weight*(high-low)
        try:
            sine,cosine = engine.sincos(angle)
        except _BudgetExhausted:
            # The midpoint can land in an unresolved range-reduction band.
            # Sign stays constant at every resolved sample of this open cell.
            continue
        point = tuple(engine.add(c,_linear((cosine,sine),(a,b))) for c,a,b in zip(center,u,v,strict=True))
        gates = tuple(_gate(side,point) for side in sides)
        if any(value.hi<0 for value in gates):
            return False
        if all(value.lo>0 for value in gates):
            return True
    raise R4SupportRefusal("partial plate interval has no strict interior sign witness")


def _clip_section(engine, event, trim, center, sides, roots, tolerance, check):
    forward = event.curve.sweep_angle>0
    first,last = event.endpoints if forward else event.endpoints[::-1]
    if first.angle.hi>=last.angle.lo:
        raise R4SupportRefusal("partial plate needs a separated cylinder interval")
    half_turn = engine.pi().lo/2
    low = max(first.angle.hi,last.angle.hi-half_turn)
    high = min(last.angle.lo,first.angle.lo+half_turn)
    if low>=high:
        raise R4SupportRefusal("partial plate cylinder interval lacks a common open semicircle")
    for weight in _WITNESSES:
        reference = low+weight*(high-low)
        try:
            sine,cosine = engine.sincos(reference)
            break
        except _BudgetExhausted:
            continue
    else:
        raise R4SupportRefusal("partial plate circle has no resolved angular reference")
    ordered = []
    for root in roots:
        check()
        angle = _angle(engine,trim,root.world,reference,sine,cosine)
        if angle is None or angle.hi<first.angle.lo or angle.lo>last.angle.hi:
            continue
        if angle.lo<=first.angle.hi or angle.hi>=last.angle.lo:
            raise R4SupportRefusal("partial plate and cylinder boundary stations cannot be separated")
        ordered.append(_plate_endpoint(engine,root,angle,event,trim,sides,tolerance))
    ordered.sort(key=lambda station:station.angle.lo)
    stations = (first,*ordered,last)
    accepted = []
    for a,b in zip(stations,stations[1:]):
        check()
        if a.angle.hi>=b.angle.lo:
            raise R4SupportRefusal("partial plate side stations cannot be ordered separately")
        if _inside(engine,trim,center,sides,a.angle.hi,b.angle.lo):
            for endpoint in (a,b):
                if type(endpoint) is not PlateCapEndpoint:
                    _clear_of_other_sides(engine,sides,endpoint.world,tolerance)
            accepted.append((a,b) if forward else (b,a))
    return accepted if forward else accepted[::-1]


def clip_partial_plate(sections, trim, sides, center, tolerance, check):
    """Bind every finite plate cut to its original side and exact root interval."""
    if not sections:
        return ()
    engine = Canonical(L_MAX)
    try:
        roots = tuple(_roots(engine,sides,center,trim.radius,check))
        events = []
        for _,event in sections:
            for endpoints in _clip_section(engine,event,trim,center,sides,roots,tolerance,check):
                angles = tuple(endpoint.angle for endpoint in endpoints)
                curve,error = _output_curve(trim,center,angles,event.source_angles,tolerance-trim.boundary_error)
                if error+trim.boundary_error>tolerance:
                    raise R4SupportRefusal("partial plate arc output exceeds the owning tolerance")
                events.append((curve,PartialPlateCapTrace(
                    event.source,event.face_id,event.plane_face_id,endpoints,L_MAX,tolerance,
                    error,definition_checksum(curve),curve,sides)))
                record_trim_coverage("admitted:partial_plate_cap")
        ranges = sorted(tuple(sorted((exact(curve.start_angle),exact(curve.start_angle)+exact(curve.sweep_angle))))
                        for curve,_ in events)
        if any(a[1]>=b[0] for a,b in zip(ranges,ranges[1:])):
            raise R4SupportRefusal("partial plate arcs overlap in their binary output interval")
        return tuple(events)
    except _BudgetExhausted as error:
        raise R4SupportRefusal("partial plate side root or common lift is unresolved") from error
