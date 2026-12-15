"""Project exact transverse sections onto the authored cylinder boundary graph."""

from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction as F
from functools import cmp_to_key

from . import r3_source_stations as r3
from .arrangement_geometry import LinePath
from .errors import GeometryError
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact
from .r4_cylinder_ordering import (NativeEdge, _ZERO, _add, _scale, _validate_cap,
                                   _world_for_local, embed_generated_pieces)
from .r4_generated_event import _holes_on_cap
from .r4_trim_membership import OrthogonalCylinderTrim, _det, _ray_dot, record_trim_coverage, trim_membership_enabled


def ordered_rays(rays):
    """Order rays already proved to lie within one common minor angular wedge."""
    def compare(a,b):
        determinant = _det(a,b)
        return (determinant<0)-(determinant>0)

    return tuple(sorted(set(rays),key=cmp_to_key(compare)))


def _pieces(ordering, boundaries, traces, tolerance, check):
    trim = ordering.trim
    native = (*ordering.native,*(edge for loop in ordering.hole_native for edge in loop))
    groups, splits, events = defaultdict(list), defaultdict(set), {}
    for path in traces:
        check()
        if path.source_edge is not None or path.decomposition or path.event is None:
            ordering.refuse("junction_incidence", "orthogonal cylinder cut requires a generated cap event")
        event = _validate_cap(ordering,path.event,path.curve,tolerance,check)
        if None in event.rays:
            ordering.refuse("junction_incidence", "orthogonal cylinder cut requires two finite authored ports")
        if len(path.owners)!=2 or set(path.owners)!={event.face_id,event.plane_face_id} or path.member_ids:
            ordering.refuse("junction_incidence", "orthogonal cap does not identify its two material owners")
        endpoints = []
        for ray, world in zip(event.rays,event.source_vertices,strict=True):
            check()
            ports = []
            for index,edge in enumerate(native):
                a,b = edge.endpoints
                if edge.keys()[0][0]==ray and a[:2]==b[:2] and min(a[2],b[2])<event.height<max(a[2],b[2]):
                    ports.append((index,a))
            if len(ports)!=1:
                ordering.refuse("junction_incidence", "cap endpoint lacks a unique finite ruling occurrence")
            (index,a), = ports
            local = (*a[:2],event.height)
            if world!=_world_for_local(ordering,local):
                ordering.refuse("junction_incidence", "cap endpoint differs from its authored ruling station")
            splits[index].add(event.height)
            endpoints.append(local)
        if events.setdefault(event.height,event.plane_face_id)!=event.plane_face_id:
            ordering.refuse("junction_incidence", "multiple plane owners at one cap level require an overlap proof")
        groups[event.height].append(frozenset(event.rays))
        direction = 1 if _det(*event.rays)>0 else -1
        yield path,NativeEdge(tuple(endpoints),(direction/ordering.sweep,F(0))),True

    for height, spans in groups.items():
        check()
        if isinstance(trim,OrthogonalCylinderTrim):
            from .r4_orthogonal_trim import section_rays
            pairs = section_rays(trim,height,exact(tolerance))
        else:
            holes = _holes_on_cap(trim,height,exact(tolerance))
            rays = ordered_rays(ray for sector in (trim,*holes) for ray in sector.sides)
            pairs = zip(rays[::2],rays[1::2],strict=True)
        expected = [frozenset(pair) for pair in pairs]
        if Counter(spans)!=Counter(expected):
            ordering.refuse("junction_incidence", "transverse sections do not cover the entire material cut")

    for index,(path,source) in enumerate(zip(boundaries,native,strict=True)):
        check()
        if index not in splits:
            yield path,source,False
            continue
        (x,y,start),(_,_,end) = source.endpoints
        levels = (start,*sorted(splits[index],reverse=end<start),end)
        for a,b in zip(levels,levels[1:]):
            check()
            local = ((x,y,a),(x,y,b))
            world = tuple(tuple(map(float,_world_for_local(ordering,p))) for p in local)
            yield replace(path,curve=LinePath(*world)),NativeEdge(local,source.direction),False


def _signed_area(edges):
    return sum(x0*z1-x1*z0 for (x0,z0),(x1,z1) in edges)/2


def _inside(edges, point):
    x,z = point
    return sum(a[0]==b[0] and a[0]>x and min(a[1],b[1])<z<max(a[1],b[1]) for a,b in edges)%2==1


def _probe(edge, xs, zs, sign):
    (x,z),(u,v) = edge

    def midpoint(value, direction, values):
        if direction>0:
            adjacent = next((p for p in values if p>value),value+1)
        else:
            adjacent = next((p for p in reversed(values) if p<value),value-1)
        return (value+adjacent)/2

    if x==u:
        return midpoint(x,sign*(z-v),xs),midpoint(z,v-z,zs)
    return midpoint(x,u-x,xs),midpoint(z,sign*(u-x),zs)


def _cells(ordering, cycles, ends, keys, trace_flags, tolerance, area_tolerance, check):
    rays = ordered_rays(ray for ray,_ in keys)
    rank = {ray:F(i) for i,ray in enumerate(rays)}
    heights = sorted({z for _,z in keys})
    trim = ordering.trim
    sign = 1 if ordering.sweep*ordering.height>0 else -1
    positive, negative = [],[]
    uses = Counter()
    orientation = None

    def material(point):
        x,z = point
        return (rank[trim.sides[0]]<x<rank[trim.sides[1]] and trim.heights[0]<z<trim.heights[1]
                and not any(rank[hole.sides[0]]<x<rank[hole.sides[1]] and hole.heights[0]<z<hole.heights[1]
                            for hole in trim.holes))

    if isinstance(trim,OrthogonalCylinderTrim):
        projected = tuple(tuple(((rank[a],lo),(rank[b],hi)) for (a,lo),(b,hi) in loop)
                          for loop in trim.projected_loops)
        # Replacing increasing azimuths with ranks preserves the winding.
        authored_area = sign*_signed_area(projected[0])
        if authored_area == 0:
            ordering.refuse("cycle_cover", "authored orthogonal outer loop has zero area")
        orientation = 1 if authored_area > 0 else -1

        def material(point):
            return _inside(projected[0],point) and not any(_inside(loop,point) for loop in projected[1:])

    for chain in cycles:
        check()
        edges = tuple(tuple((rank[keys[i][0]],keys[i][1]) for i in (ends[j] if forward else ends[j][::-1]))
                      for j,forward in chain)
        point = _probe(edges[0],list(rank.values()),heights,sign)
        if not material(point):
            continue
        area = sign*_signed_area(edges)
        if area==0:
            ordering.refuse("cycle_cover", "orthogonal material cycle has zero area")
        uses.update(chain)
        (positive if area>0 else negative).append((chain,edges,point))

    for i,trace in enumerate(trace_flags):
        check()
        forward,backward = uses[i,True],uses[i,False]
        if (trace and (forward,backward)!=(1,1)) or (not trace and forward+backward!=1):
            ordering.refuse("cycle_cover", "material cycles do not consume every source half-edge")
    holes = [[] for _ in positive]
    for chain,edges,point in negative:
        check()
        owners = [i for i,(_,outer,_) in enumerate(positive) if _inside(outer,point)]
        if len(owners)!=1:
            ordering.refuse("cycle_cover", "orthogonal hole does not have one material owner")
        holes[owners[0]].append((chain,edges))

    scale = abs(ordering.sweep*ordering.height)
    for level in range(L_MAX+1):
        check()
        engine = Canonical(level)
        try:
            angles = tuple(engine.atan2(_det(rays[0],ray),_ray_dot(rays[0],ray)) for ray in rays)
        except _BudgetExhausted:
            continue
        total = _ZERO
        areas = []
        for (_,outer,_),inner in zip(positive,holes,strict=True):
            check()
            area = _ZERO
            for edges in (outer,*(edges for _,edges in inner)):
                for (u,a),(v,b) in edges:
                    if u==v:
                        area = _add(area,_scale(angles[int(u)],sign*(b-a)/scale))
            areas.append(area)
            total = _add(total,area)
        output = float((total.lo+total.hi)/2)
        if (areas and all(area.lo>tolerance*tolerance for area in areas)
                and max(abs(exact(output)-total.lo),abs(exact(output)-total.hi))<=area_tolerance):
            return tuple((chain,tuple(chain for chain,_ in owned))
                         for (chain,_,_),owned in zip(positive,holes,strict=True)),output,orientation
    ordering.refuse("cycle_cover", "orthogonal cylinder cell areas are unresolved")


def arrange_cuts(domain, ordering, boundaries, traces, tolerance, area_tolerance, check):
    if not trim_membership_enabled():
        raise GeometryError("orthogonal cylinder cuts require active R4 trim membership")
    from .material_arrangement import ArrangementCell, MaterialArrangement, _walk_cycles
    from .r4_cylinder_ordering import _authored_loops

    pieces = tuple(_pieces(ordering,boundaries,traces,tolerance,check))
    paths,ends,outgoing,keys = embed_generated_pieces(
        ordering,tuple((path,native) for path,native,_ in pieces),exact(tolerance),check,
    )
    endpoints = tuple(tuple(_world_for_local(ordering,p) for p in native.endpoints) for _,native,_ in pieces)
    if r3.enabled():
        paths = tuple(r3.bound_path(path,path.curve,*map(r3.Station.stored,points))
                      for path,points in zip(paths,endpoints,strict=True))
    cycles = []
    _walk_cycles(paths,ends,outgoing,check,cycles.append)
    cells,area,orientation = _cells(ordering,cycles,ends,keys,tuple(flag for _,_,flag in pieces),
                                    exact(tolerance),exact(area_tolerance),check)
    if orientation is None:
        _,_,orientation = _authored_loops(ordering,0,check)
    record_trim_coverage("admitted:orthogonal_cylinder_cuts")
    arrangement = MaterialArrangement(domain.face_id,paths,tuple(ArrangementCell(*cell) for cell in cells),
                                      area,tolerance,area_tolerance,domain.support,orientation)
    return arrangement,endpoints


def partition_generator(model, face, trim, pieces, check):
    """Close the two sides of an exact occupied axial cut, including hole notches."""
    if not trim_membership_enabled():
        raise GeometryError("orthogonal generator partition requires active R4 trim membership")
    from .entities import OrientedEdge
    from .r4_trim_membership import CylinderTrim, TrimMembershipRefusal, _coordinates, exact_ray

    def refuse(reason):
        raise TrimMembershipRefusal(face.id,"parallel_crossing_hole",reason)

    if type(trim) not in (CylinderTrim,OrthogonalCylinderTrim):
        refuse("divider needs a bound authored orthogonal trim")

    def reverse(loop):
        return tuple(OrientedEdge(use.edge,not use.forward) for use in reversed(loop))

    loops = (face.loop,*face.holes)
    vertices = {model.oriented_start_vertex(use) for loop in loops for use in loop}
    vertices.update(vertex for a,b,_ in pieces for vertex in (a,b))
    local = {}
    for vertex in sorted(vertices):
        check()
        x,y,z = _coordinates(model.vertex_position(vertex),trim.origin,trim.frame)
        if x*x+y*y != trim.radius**2:
            refuse("divider graph station does not lie on the exact cylinder")
        local[vertex] = exact_ray(x,y),z
    ranks = {ray:index for index,ray in enumerate(ordered_rays(ray for ray,_ in local.values()))}
    projected = {vertex:(ranks[ray],z) for vertex,(ray,z) in local.items()}
    divider_rank = projected[pieces[0][0]][0]

    def chart(loop):
        return tuple((projected[model.oriented_start_vertex(use)],projected[model.oriented_end_vertex(use)])
                     for use in loop)

    signed = _signed_area(chart(face.loop))
    if not signed:
        refuse("source face has zero projected area")
    sign = 1 if signed>0 else -1
    hole_loops = tuple(reverse(loop) if sign*_signed_area(chart(loop))>0 else loop for loop in face.holes)
    loops = (face.loop,*hole_loops)
    sides = {-1:[],1:[]}
    for loop in loops:
        for use,((left,_),(right,_)) in zip(loop,chart(loop),strict=True):
            check()
            a,b = sorted((left-divider_rank,right-divider_rank))
            if a<0<b or a==b==0:
                refuse("source edge is unsplit or coincident with the divider")
            sides[-1 if a<0 else 1].append(use)

    for a,b,edge_id in pieces:
        check()
        x,z = projected[a]
        u,v = projected[b]
        if x!=divider_rank or u!=divider_rank or z==v:
            refuse("divider piece is not an exact axial interval")
        edge = model.edges[edge_id]
        if {edge.start,edge.end}!={a,b}:
            refuse("divider edge endpoints differ from the proved stations")
        side = -1 if sign*(v-z)>0 else 1
        sides[side].append(OrientedEdge(edge_id,edge.start==a))
        sides[-side].append(OrientedEdge(edge_id,edge.start==b))

    def cycles(uses):
        outgoing = {}
        for use in uses:
            check()
            start = model.oriented_start_vertex(use)
            if start in outgoing:
                refuse("child boundary branches at one exact station")
            outgoing[start] = use
        result = []
        while outgoing:
            start = current = min(outgoing)
            loop = []
            while True:
                check()
                use = outgoing.pop(current,None)
                if use is None:
                    refuse("child boundary does not form a closed directed loop")
                loop.append(use)
                current = model.oriented_end_vertex(use)
                if current==start:
                    break
            polygon = chart(loop)
            area = _signed_area(polygon)
            if not area:
                refuse("child boundary has zero projected area")
            result.append((tuple(loop),polygon,area))
        return result

    cells = []
    for uses in sides.values():
        rings = cycles(uses)
        outer = [(loop,polygon,[]) for loop,polygon,area in rings if sign*area>0]
        if not outer:
            refuse("divider does not separate material on both sides")
        for loop,polygon,area in rings:
            if sign*area>0:
                continue
            x,z = polygon[0][0]
            candidates = [holes for _,outline,holes in outer if sum(
                a==b and a>x and min(lo,hi)<=z<max(lo,hi) for (a,lo),(b,hi) in outline)%2]
            if len(candidates)!=1:
                refuse("retained hole does not belong to a unique child")
            candidates[0].append(loop)
        cells.extend((loop,tuple(holes)) for loop,_,holes in outer)
    if sum(_signed_area(chart(loop)) for outer,holes in cells for loop in (outer,*holes)) != sum(
            _signed_area(chart(loop)) for loop in loops):
        refuse("child loops do not preserve the projected material area")
    return tuple(cells)
