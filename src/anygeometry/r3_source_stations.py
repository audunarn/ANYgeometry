"""Opt-in C1/C2 comparisons on source stations, before output coordinate rounding."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass,replace
from fractions import Fraction as F

from .arrangement_geometry import BezierPath,LinePath
from .errors import GeometryError
from .exact_predicates import Box,Canonical,L_MAX,_BudgetExhausted,exact,exact_vector


class StationRefusal(GeometryError):
    """Source ownership or bounded station comparison could not be established."""


_ACTIVE=ContextVar("r3_source_station_identity",default=False)
_REGISTERED_CONTEXT=_ACTIVE

@contextmanager
def experimental_source_station_identity():
    variable=_ACTIVE
    token=variable.set(True)
    try:
        yield
    finally:
        variable.reset(token)

def enabled():
    return _ACTIVE.get()


def vector(values):
    try:
        result=exact_vector(values)
    except (TypeError,ValueError,GeometryError) as exc:
        raise StationRefusal("source station needs finite real coordinates") from exc
    if len(result)!=3:
        raise StationRefusal("source station requires three world coordinates")
    return result


@dataclass(frozen=True,slots=True)
class Station:
    # A stored endpoint, source curve/parameter, or validated root enclosure.
    point: tuple=()
    curve: object=None
    parameter: F|None=None
    enclosure: tuple=()

    @classmethod
    def stored(cls,world):
        return cls(point=vector(world))

    @classmethod
    def on_curve(cls,curve,t):
        t=exact(t)
        if not 0<=t<=1:
            raise StationRefusal("source station is outside its finite curve")
        from .nurbs import NurbsCurve
        from .exact_curves import EllipticArc
        if type(curve) not in (LinePath,BezierPath,NurbsCurve,EllipticArc):
            raise StationRefusal("curve has no certified source-station evaluator")
        return cls(curve=curve,parameter=t)

    def bounds(self,level):
        if self.point:
            return tuple(Box(v,v) for v in self.point)
        if self.enclosure:
            if len(self.enclosure)!=3 or any(type(v) is not Box or v.lo>v.hi for v in self.enclosure):
                raise StationRefusal("source root has invalid world enclosures")
            return self.enclosure
        from .exact_curves import EllipticArc
        from .nurbs import NurbsCurve
        c,t=self.curve,self.parameter
        if type(c) is EllipticArc:
            e=Canonical(level)
            sin,cos=e.sincos(exact(c.start_angle)+t*exact(c.sweep_angle))
            return tuple(e.add(o,e.add(e.mul(u,cos),e.mul(v,sin)))
                         for o,u,v in zip(c.center,c.u_vector,c.v_vector,strict=True))
        if type(c) is LinePath:
            endpoints=zip(vector(c.start),vector(c.end),strict=True)
            xyz=tuple(a+t*(b-a) for a,b in endpoints)
        else:
            if type(c) is NurbsCurve:
                degree=c.degree
                if len(c.controls)!=degree+1 or len(set(c.knots))!=2:
                    raise StationRefusal("source rational curve requires one clamped Bezier span")
                lo,hi=map(exact,c.domain)
                kl,kh=exact(c.knots[0]),exact(c.knots[-1])
                t=(lo+t*(hi-lo)-kl)/(kh-kl)
                if not 0<=t<=1:
                    raise StationRefusal("source rational station is outside its knot span")
                weights=c.weights if c.weights is not None else (1,)*len(c.controls)
            elif type(c) is BezierPath:
                weights=(1,)*len(c.controls)
            else:
                raise StationRefusal("generated point lacks a qualified source definition")
            controls=[tuple(v*exact(w) for v in vector(p))+(exact(w),)
                      for p,w in zip(c.controls,weights,strict=True)]
            while len(controls)>1:
                controls=[tuple(a+t*(b-a) for a,b in zip(p,q,strict=True))
                          for p,q in zip(controls,controls[1:])]
            x,y,z,w=controls[0]
            if not w:
                raise StationRefusal("source rational station has zero homogeneous weight")
            xyz=(x/w,y/w,z/w)
        return tuple(Box(v,v) for v in xyz)


def within(first,second,tolerance):
    from .r4_cylinder_ordering import _square,_sub
    tolerance=exact(tolerance)
    if tolerance<0:
        raise StationRefusal("negative vertex tolerance")
    for level in range(L_MAX+1):
        try:
            boxes=[_square(_sub(a,b)) for a,b in zip(first.bounds(level),second.bounds(level),strict=True)]
            if sum(b.hi for b in boxes)<=tolerance*tolerance:
                return True
            if sum(b.lo for b in boxes)>tolerance*tolerance:
                return False
        except _BudgetExhausted:
            continue
    raise StationRefusal("source-station squared distance straddles the vertex tolerance")


def output(station,tolerance):
    from ._r4_curve_face import CurveFaceRootRefusal,world_witness
    for level in range(L_MAX+1):
        try:
            return world_witness(station.bounds(level),tolerance)[0]
        except (CurveFaceRootRefusal,_BudgetExhausted):
            continue
    raise StationRefusal("source station has no bounded output point")


def first_fit(stations,station,tolerance):
    return next((i for i,other in enumerate(stations) if within(station,other,tolerance)),None)


@dataclass(frozen=True,slots=True)
class ParameterSource:
    curve: object
    start: F=F(0)
    end: F=F(1)

    def restrict(self,lo,hi):
        return ParameterSource(self.curve,self.start+exact(lo)*(self.end-self.start),
                               self.start+exact(hi)*(self.end-self.start))

    def at(self,t):
        return Station.on_curve(self.curve,self.start+exact(t)*(self.end-self.start))


def bound_path(path,curve,first,last,*,parameter_source=None,span=None,cap_source=None):
    from .material_arrangement import SourceStationPath
    if span is not None and isinstance(path,SourceStationPath):
        if path.identity_curve is not path.curve:
            raise StationRefusal("cannot inherit a modified source path")
        if span==(0,1):
            cap_source=path.cap_source
        if path.parameter_source is not None:
            parameter_source=path.parameter_source.restrict(*span)
    return SourceStationPath(curve,path.source_edge,path.owners,path.decomposition,path.member_ids,
                             event=path.event,identity_curve=curve,endpoint_stations=(first,last),
                             parameter_source=parameter_source,cap_source=cap_source)


def path_station(path,t,*,parameter_is_source=False):
    from .material_arrangement import SourceStationPath
    t=exact(t)
    if isinstance(path,SourceStationPath):
        if path.identity_curve is not path.curve:
            raise StationRefusal("path trimming lost its source-station binding")
        if t in (0,1):
            return path.endpoint_stations[int(t)]
        if parameter_is_source and path.parameter_source is not None:
            return path.parameter_source.at(t)
    raise StationRefusal("generated path station has no source parameter proof")

def certify_axis_normal_trace(model,domains,path,tolerance,check):
    """Recover only a finite common cap whose original support pair proves both ends."""
    from types import SimpleNamespace
    from .exact_curves import EllipticArc
    from .r4_cylinder_ordering import bind_ordering
    from .r4_generated_event import axis_normal_source,clip_axis_normal_cap
    from .r4_trim_membership import certificate_for
    from .surfaces import Cylinder,Plane
    if type(path.curve) is not EllipticArc or len(path.owners)!=2:
        return path
    left,right=(domains[i] for i in path.owners)
    plane,cylinder=(left,right) if type(left.support) is Plane else (right,left)
    if type(plane.support) is not Plane or type(cylinder.support) is not Cylinder:
        return path
    source=axis_normal_source(plane.support,cylinder.support)
    trim=certificate_for(model,cylinder.face_id)
    if source is None or trim is None:
        return path
    ordering=bind_ordering(model,cylinder.face_id,trim)
    explicit=SimpleNamespace(face_id=cylinder.face_id,support=cylinder.support,
                             _r4_trim_certificate=lambda:trim,_r4_cylinder_ordering=lambda:ordering)
    event=clip_axis_normal_cap(plane,explicit,source,tolerance,check)
    if event is None:
        return path
    original,event=event
    c=path.curve

    if ((c.center,c.u_vector,c.v_vector)!=(original.center,original.u_vector,original.v_vector)
            or not 0<exact(c.sweep_angle)*exact(original.sweep_angle) or abs(c.sweep_angle)>3):
        return path
    endpoints=[Station(enclosure=e.world) for e in event.endpoints]
    if not unique_cap_endpoints(c,endpoints,tolerance):
        raise StationRefusal("finite cap output does not uniquely identify both ordered source ends")
    return bound_path(path,c,*endpoints,cap_source=event)


def recover_ruling_splits(paths,face_id,tolerance):
    """Only an actual finite axis-normal cap can qualify a source line's plane cut."""
    from .material_arrangement import SourceStationPath
    cap_events=[(j,p.cap_source) for j,p in enumerate(paths) if isinstance(p,SourceStationPath)
                and p.cap_source is not None and p.cap_source.face_id==face_id]
    result={}
    for i,path in enumerate(paths):
        if not isinstance(path,SourceStationPath) or type(path.curve) is not LinePath or path.source_edge is None:
            continue
        a,b=(station.point for station in path.endpoint_stations)
        if not a or not b:
            continue
        d=tuple(y-x for x,y in zip(a,b))
        for j,event in cap_events:
            n,k=event.plane_equation
            # A ruling parallel to the source cylinder axis intersects this
            # transverse plane exactly once. No inverse curve scalar is trusted.
            from .exact_predicates import exact_cross,exact_dot
            if any(exact_cross(n,d)):continue
            den=exact_dot(n,d)
            if not den:continue
            t=(k-exact_dot(n,a))/den
            if not 0<t<1:continue
            station=Station.stored(tuple(x+t*dx for x,dx in zip(a,d)))
            matches=[k for k,e in enumerate(event.endpoints) if within(station,Station(enclosure=e.world),tolerance)]
            if len(matches)!=1:continue
            address=i,j
            if address in result and result[address]!=station:
                raise StationRefusal("two proven ruling cuts collapse to one output parameter")
            result[address]=(station,t,matches[0])
    return result

def bind_reported_junction(proven,lookup,first,second,a,b,paths,tolerance):
    for i,j,reported,other in ((first,second,a,b),(second,first,b,a)):
        if (i,j) not in proven:continue
        station,t,cap_end=proven[i,j]
        if not within(Station.on_curve(paths[j].curve,other),paths[j].endpoint_stations[cap_end],tolerance):
            raise StationRefusal("reported cap junction has a different endpoint occurrence")
        # The source pair has a unique line/plane crossing. Verify the
        # reported parameter is a permissible output of that same station.
        line=paths[i].parameter_source
        if line is None or not within(station,line.at(reported),tolerance):
            raise StationRefusal("reported ruling parameter exceeds its source accuracy")
        address=i,exact(reported)
        if address in lookup and lookup[address]!=(station,t):
            raise StationRefusal("different source cuts share one ruling output parameter")
        lookup[address]=(station,t)

def unique_cap_endpoints(curve,stations,tolerance):
    """Output error bands must separate the unique clipped interval's two ends."""
    if within(stations[0],stations[1],2*exact(tolerance)):
        return False
    for end in (0,1):
        witness=Station.on_curve(curve,end)
        if not within(witness,stations[end],tolerance) or within(witness,stations[1-end],tolerance):
            return False
    return True
