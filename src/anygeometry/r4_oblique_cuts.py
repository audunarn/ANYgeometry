"""Split a certified oblique cylinder loop at a complete transverse section."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from math import dist

from . import r3_source_stations as r3
from .arrangement_geometry import LinePath
from .exact_curves import EllipticArc
from .exact_predicates import Canonical, L_MAX, exact, exact_dot, exact_vector
from .r4_generated_event import CapTraceEvent, validate_event
from .r4_oblique_sections import oblique_cap_sections
from .r4_trim_membership import TrimMembershipRefusal, _coordinates, _midpoint, oblique_trim_bound
from .rational_conic_span import RationalConicSpan


@dataclass(frozen=True, slots=True)
class ObliqueCut:
    arrangement: object
    path_endpoints: tuple
    splits: tuple
    section: RationalConicSpan


def _refuse(trim, reason):
    raise TrimMembershipRefusal(trim.face_id,"oblique_ordering",reason)


def _coordinates_of(trim, point):
    return _coordinates(point,trim.origin,trim.frame)


def _source_endpoints(trim, path, piece):
    curve = path.curve
    if piece is None and type(curve) is LinePath:
        return exact_vector(curve.start),exact_vector(curve.end)
    if piece is not None and type(curve) is RationalConicSpan:
        return tuple(curve.exact_point(t) for t in (0,1))
    if piece is not None and type(curve) is EllipticArc:
        (x,y,_),(a,b,_) = (point for _,point in piece.vertices)
        (u,v),(m,n) = (tuple(exact_dot(axis,e) for e in trim.frame[:2])
                       for axis in map(exact_vector,(curve.u_vector,curve.v_vector)))
        same = (x*b-y*a)*(u*n-v*m)*exact(curve.sweep_angle)>0
        vertices = piece.vertices if same else piece.vertices[::-1]
        return tuple(tuple(o+sum(p*e for p,e in zip(point,basis,strict=True))
                           for o,basis in zip(trim.origin,zip(*trim.frame,strict=True),strict=True))
                     for _,point in vertices)
    _refuse(trim,"oblique cut boundary lacks an authored cap or ruling occurrence")


def exact_section_curve(trim, event, endpoints):
    (x,y,z),(a,b,_) = map(lambda p: _coordinates_of(trim,p),endpoints)
    determinant = x*b-y*a
    denominator = trim.radius**2+x*a+y*b
    if not determinant or denominator<=0:
        raise TrimMembershipRefusal(trim.face_id,"junction_incidence","section endpoints need a strict minor arc")
    sign = 1 if determinant>0 else -1
    center = tuple(o+z*w for o,w in zip(trim.origin,trim.frame[2],strict=True))
    radial = tuple(x*u+y*v for u,v in zip(*trim.frame[:2],strict=True))
    tangent = tuple(sign*(x*v-y*u) for u,v in zip(*trim.frame[:2],strict=True))
    curve = RationalConicSpan(center,radial,tangent,(0,abs(determinant)/denominator))
    if tuple(curve.exact_point(t) for t in (0,1))!=endpoints or z!=event.height:
        raise TrimMembershipRefusal(trim.face_id,"junction_incidence","section arc differs from its exact authored ports")
    return curve


def _port(trim, end, boundaries, caps, path_endpoints):
    point = end.authored_vertex
    if point is None or any(exact(float(value))!=value for value in point):
        _refuse(trim,"oblique cut needs representable exact authored ports")
    if end.kind=="authored_oblique_cap":
        edge = end.station_key[2]
        piece = caps.get(edge)
        station = end.station_key[-1]
        if (piece is None or type(piece.curve) is not RationalConicSpan or
                station.lo!=station.hi or not 0<station.lo<1):
            _refuse(trim,"oblique cut needs an exact rational cap split station")
        source_t = station.lo
        at,derivative,_ = piece.curve.exact_jet(source_t)
        if at!=point or exact_dot(derivative,trim.frame[2])==0:
            _refuse(trim,"section cap station is not an exact transverse split")
        indices = [i for i,path in enumerate(boundaries) if path.source_edge==edge]
        if len(indices)!=1:
            _refuse(trim,"section cap lacks a unique source occurrence")
        i, = indices
        forward = path_endpoints[i][0]==piece.curve.exact_point(0)
        return i,source_t if forward else 1-source_t,source_t
    if end.kind=="authored_ruling":
        x,y,z = _coordinates_of(trim,point)
        ports = []
        for i,path in enumerate(boundaries):
            if type(path.curve) is not LinePath:
                continue
            (a,b,lo),(c,d,hi) = map(lambda p: _coordinates_of(trim,p),path_endpoints[i])
            if (a,b)==(c,d)==(x,y) and min(lo,hi)<z<max(lo,hi):
                ports.append((i,(z-lo)/(hi-lo)))
        if len(ports)==1:
            i,t = ports[0]
            return i,t,None
    _refuse(trim,"oblique cut needs a unique finite ruling or transverse rational cap port")


def _signed_integral(engine, trim, loop, endpoints, planes):
    total = engine.box(0)
    for index,forward in loop:
        plane = planes[index]
        if plane is None:
            continue
        first,last = endpoints[index] if forward else endpoints[index][::-1]
        (x0,y0,_),(x1,y1,_) = map(lambda p: _coordinates_of(trim,p),(first,last))
        angle = engine.atan2(x0*y1-y0*x1,x0*x1+y0*y1)
        offset,mx,my = plane
        term = engine.add(engine.mul(offset,angle),mx*(y1-y0)+my*(x0-x1))
        total = engine.sub(total,term)
    return total


def arrange_oblique_cut(domain, traces, points, tolerance, area_tolerance, check):
    """Authenticate one simple cut and partition the authored loop into two cells."""
    from .material_arrangement import ArrangementCell, MaterialArrangement
    from .r4_coincident_curve import _native_extent

    check()
    trim = domain._r4_trim_certificate()
    if not oblique_trim_bound(trim) or points or len(traces)!=1:
        _refuse(trim,"oblique cuts require one complete source-bound junction without point contacts")
    trace, = traces
    event = trace.event
    if (type(event) is not CapTraceEvent or trace.source_edge is not None or trace.decomposition or trace.member_ids
            or set(trace.owners)!={event.face_id,event.plane_face_id} or len(trace.owners)!=2):
        _refuse(trim,"oblique cuts require a source-bound junction with two material owners")
    validate_event(event,trim,trace.curve,tolerance,check)
    _native_extent(trim,exact(tolerance))
    center = tuple(o+event.height*a for o,a in zip(trim.origin,trim.frame[2],strict=True))
    if len(oblique_cap_sections(trim,event.source,event.plane_face_id,center,event.decision_tolerance,check))!=1:
        _refuse(trim,"oblique junction does not cover the complete material section")

    boundaries, = domain.boundaries
    caps = {piece.edge:piece for chain in trim.cap_sources for piece in chain}
    source_endpoints = tuple(_source_endpoints(trim,path,caps.get(path.source_edge)) for path in boundaries)
    if any(first[1]!=second[0] for first,second in zip(source_endpoints,(*source_endpoints[1:],source_endpoints[0]),strict=True)):
        _refuse(trim,"oblique cut boundary occurrences do not form the authored closed loop")
    ports = {}
    splits = []
    for end in event.endpoints:
        i,t,source_t = _port(trim,end,boundaries,caps,source_endpoints)
        ports.setdefault(i,[]).append((t,end.authored_vertex))
        splits.append((boundaries[i].source_edge,source_t,end.authored_vertex))
    section = exact_section_curve(trim,event,event.source_vertices)
    paths,ends,planes = [],[],[]
    positions = {}
    for i,(path,(first,last)) in enumerate(zip(boundaries,source_endpoints,strict=True)):
        check()
        stations = [(F(0),first),*sorted(ports.get(i,())),(F(1),last)]
        piece = caps.get(path.source_edge)
        plane = None if piece is None else piece.plane
        for (a,start),(b,stop) in zip(stations,stations[1:]):
            if not a<b or start==stop:
                _refuse(trim,"oblique cut has competing source stations on one occurrence")
            if a!=0:
                positions[start] = len(paths)
            if len(stations)==2:
                child = path
            else:
                curve = (LinePath(*map(lambda p: tuple(map(float,p)),(start,stop))) if type(path.curve) is LinePath
                         else path.curve.subcurve(a,b))
                if r3.enabled():
                    child = r3.bound_path(path,curve,r3.Station.stored(start),r3.Station.stored(stop),span=(a,b))
                else:
                    child = replace(path,curve=curve)
            paths.append(child)
            ends.append((start,stop))
            planes.append(plane)
    if len(positions)!=2:
        _refuse(trim,"oblique junction ports do not partition the source loop")
    # The two boundary walks join the same distinct ports; the exact section is
    # inside the simple trim between them and closes the walks in opposite senses.
    i,j = (positions[point] for point in event.source_vertices)
    count = len(paths)
    def walk(a,b):
        return tuple(((a+k)%count,True) for k in range((b-a)%count))
    loops = ((*walk(i,j),(count,False)),(*walk(j,i),(count,True)))
    if min(map(len,loops))<3:
        _refuse(trim,"oblique junction leaves a cell with fewer than three occurrences")
    paths.append(trace)
    ends.append(event.source_vertices)
    planes.append((event.height,F(0),F(0)))
    engine = Canonical(L_MAX)
    scale = exact(trim.support.sweep_angle)*exact(trim.support.height)
    areas = tuple(engine.div(_signed_integral(engine,trim,loop,ends,planes),scale*trim.orientation) for loop in loops)
    if any(area.lo<=exact(tolerance)**2 or area.width>exact(area_tolerance) for area in areas):
        _refuse(trim,"oblique junction cells lack a positive certified area")
    area = engine.add(*areas)
    output = float(_midpoint(area))
    if max(abs(exact(output)-value) for value in (area.lo,area.hi))>exact(area_tolerance):
        _refuse(trim,"oblique junction area cannot be represented within its tolerance")
    if trim.orientation<0:
        loops = tuple(tuple((index,not forward) for index,forward in reversed(loop)) for loop in loops)
    arrangement = MaterialArrangement(trim.face_id,tuple(paths),tuple(ArrangementCell(loop) for loop in loops),
                                      output,tolerance,area_tolerance,trim.support,trim.orientation)
    return ObliqueCut(arrangement,tuple(ends),tuple(splits),section)


def section_incidence(arrangements, sections, vertices, check):
    """Carry exact port IDs onto paths adjacent to the section in both owners."""
    from .r4_child_support import section_key

    incidence = {}
    for arrangement in arrangements:
        for cell in arrangement.cells:
            for loop in (cell.outer,*cell.holes):
                for i,(index,forward) in enumerate(loop):
                    check()
                    path = arrangement.paths[index]
                    event = path.event
                    if type(event) is not CapTraceEvent or section_key(event) not in sections:
                        continue
                    for end,(adjacent,along),adjacent_end in (
                            (int(not forward),loop[i-1],True),
                            (int(forward),loop[(i+1)%len(loop)],False)):
                        world = event.source_vertices[end]
                        vertex = vertices[event.face_id,world]
                        parameter = int(along==adjacent_end)
                        witness = arrangement.paths[adjacent].curve.evaluate(float(parameter))
                        if not dist(witness,world)<=arrangement.world_tolerance:
                            raise TrimMembershipRefusal(event.face_id,"junction_incidence",
                                                        "adjacent edge endpoint escapes its certified section port")
                        key = arrangement.face_id,adjacent,parameter
                        if incidence.setdefault(key,vertex)!=vertex:
                            raise TrimMembershipRefusal(event.face_id,"junction_incidence",
                                                        "section port conflicts with an adjacent edge station")
    return incidence
