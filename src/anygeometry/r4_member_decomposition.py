"""Source-bound ruling decomposition of an exact quarter-cylinder member junction."""
from dataclasses import dataclass
from fractions import Fraction as F

from .arrangement_geometry import LinePath
from .entities import EntityRef, OrientedEdge
from .material_arrangement import ArrangementCell, ArrangementPath, MaterialArrangement
from .nurbs import NurbsCurve
from .r4_cylinder_ordering import _world_for_local
from .r4_trim_membership import TrimMembershipRefusal, _coordinates


@dataclass(frozen=True, slots=True)
class MemberJunctionArrangement(MaterialArrangement):
    nodes: tuple = ()
    ends: tuple = ()
    original_edges: tuple = ()
    root_edge: int = 0
    root_node: int = 0


def _refuse(face, reason):
    raise TrimMembershipRefusal(face,"junction_incidence",reason)


def _stored(ordering, local):
    world = _world_for_local(ordering,local)
    result = tuple(map(float,world))
    if tuple(map(F,result)) != world:
        _refuse(ordering.trim.face_id,"ruling or rational cap control is not exactly representable")
    return result


def ports_for_clearance(trim,x,y,z):
    """Squared axial and radial separations from the two adjacent sides."""
    for height in trim.heights:
        yield (z-height)**2
    for side in trim.sides:
        # The distance to the complete side line bounds from below the
        # distance to its endpoint on the finite circle.
        yield (x*side.y-y*side.x)**2/(side.x**2+side.y**2)


def member_junction_arrangement(domain, ordering, boundaries, traces, points, tolerance, area_tolerance, check):
    from .member_arrangements import require_member_junction_incidence
    from .material_arrangement import _generated_cylinder_arrangement
    points = tuple(points)
    require_member_junction_incidence(ordering,points,check)
    if len(points)!=1 or traces:
        _refuse(domain.face_id,"member ruling requires a single isolated face contact")
    point, = points
    event = point.event
    trim = ordering.trim
    x,y,z = _coordinates(point.position,trim.origin,trim.frame)
    low,high = trim.heights
    if (event.state!="Interior" or trim.boundary_error or not low<z<high or
            x*x+y*y!=trim.radius**2):
        _refuse(domain.face_id,"member ruling requires an exact circle and interior station")
    # Reuse the certified original cycle and area. Each cap below is the
    # same circular arc in rational half-angle coordinates. A strictly
    # interior angular meridian partitions the rectangle without overlap.
    original = _generated_cylinder_arrangement(domain,ordering,boundaries,(),tolerance,area_tolerance,check)
    nodes,ends,paths,sources = [],[],[],[]
    def append(path,source,start,end):
        for node in (start,end):
            if node not in nodes:
                nodes.append(node)
        paths.append(path)
        sources.append(source)
        ends.append((nodes.index(start),nodes.index(end)))
    cuts = {}
    for a in ports_for_clearance(trim,x,y,z):
        if a <= F(tolerance)**2:
            _refuse(domain.face_id,"member contacts or ruling ports are not separated")
    for path, native in zip(boundaries,ordering.native,strict=True):
        check()
        a,b = native.endpoints
        if a[2]!=b[2]:
            append(path,path.source_edge,_stored(ordering,a),_stored(ordering,b))
            continue
        if a[0]*b[0]+a[1]*b[1]!=0:
            _refuse(domain.face_id,"rational cap requires perpendicular authored rays")
        # Parameterize from the positive angular side in both cap traversals.
        increasing = a[0]*b[1]-a[1]*b[0] > 0
        u,v = (a,b) if increasing else (b,a)
        r2 = trim.radius**2
        sine = (x*v[0]+y*v[1])/r2
        cosine = (x*u[0]+y*u[1])/r2
        t = sine/(1+cosine)
        if not 0<t<1 or F(float(t))!=t or cosine*(1+t*t)!=1-t*t or sine*(1+t*t)!=2*t:
            _refuse(domain.face_id,"exact cap split is outside the stored rational chart")
        chart_area_lower = min(sine,cosine)*(high-low)/abs(ordering.sweep*ordering.height)
        if chart_area_lower <= F(tolerance)**2:
            _refuse(domain.face_id,"member ruling does not separate resolvable chart cells")
        mid = _stored(ordering,(x,y,a[2]))
        controls = tuple(_stored(ordering,p) for p in (u,(u[0]+v[0],u[1]+v[1],a[2]),v))
        spans = ((0.,float(t)),(float(t),1.)) if increasing else ((1.,float(t)),(float(t),0.))
        for span,start,end in zip(spans,(_stored(ordering,a),mid),(mid,_stored(ordering,b)),strict=True):
            curve = NurbsCurve(2,(0.,0.,0.,1.,1.,1.),controls,(1.,1.,2.),span)
            append(ArrangementPath(curve),path.source_edge,start,end)
        cuts[a[2]] = len(paths)-1
    boundary_count = len(paths)
    ports = [_stored(ordering,(x,y,h)) for h in (low,z,high)]
    for start,end in zip(ports,ports[1:]):
        append(ArrangementPath(LinePath(start,end),decomposition=True),None,start,end)
    def chain(first,last):
        count=(last-first)%boundary_count
        return tuple(((first+i)%boundary_count,True) for i in range(count))
    seam = ((boundary_count,True),(boundary_count+1,True))
    reverse_seam = tuple((i,False) for i,_ in reversed(seam))
    cells = (ArrangementCell(chain(cuts[low],cuts[high])+reverse_seam),
             ArrangementCell(chain(cuts[high],cuts[low])+seam))
    # The chains follow the authored loop, including its orientation.
    return MemberJunctionArrangement(domain.face_id,tuple(paths),cells,original.area,
            tolerance,area_tolerance,domain.support,1,False,tuple(nodes),tuple(ends),tuple(sources),
            event.edge_id,nodes.index(point.position))


def prepare_junction(model,arrangement,check):
    """Bind each path to explicit native vertex IDs after the member split."""
    from .curves import Arc
    face = model.faces[arrangement.face_id]
    def refuse(reason):
        _refuse(face.id,reason)
    corners = {tuple(model.vertex_position(v)):v for use in face.loop
               for v in (model.edges[use.edge].start,model.edges[use.edge].end)}
    descendants = model.resolve_ref(EntityRef("edge",arrangement.root_edge))
    root_world = arrangement.nodes[arrangement.root_node]
    matches = {v for child in descendants for v in (model.edges[child.id].start,model.edges[child.id].end)
               if tuple(model.vertex_position(v))==root_world}
    if len(matches)!=1:
        refuse("stored member split did not preserve its unique exact root vertex")
    root_id, = matches
    corners[root_world] = root_id
    vertices = [corners[p] if p in corners else model.add_point(*p) for p in arrangement.nodes]
    bound,children = [],{}
    for path,(a,b),source in zip(arrangement.paths,arrangement.ends,arrangement.original_edges,strict=True):
        check()
        start,end = vertices[a],vertices[b]
        if isinstance(path.curve,NurbsCurve):
            old = model.edges[source]
            if (type(old.curve) is not Arc or set(model.faces_using_edge(source))!={face.id}
                    or model.members_using_edge(source) or model._target_attachments.get(("edge",source))
                    or model.tags_for(old.ref)):
                refuse("rational cap split has another owner or retained edge data")
            new = model.add_curve(start,end,path.curve)
            model.tag(EntityRef("edge",new),"r4_member_rational_cap")
            children.setdefault(source,[]).append(new)
        elif source is None:
            new = model.add_line(start,end)
            model.tag(EntityRef("edge",new),"intersection_decomposition_seam")
        else:
            new = source
            if {model.edges[new].start,model.edges[new].end}!={start,end}:
                refuse("ruling boundary changed since planning")
        bound.append(OrientedEdge(new,model.edges[new].start==start))
    return bound,children,root_id


def retire_caps(model,children):
    for source,new in children.items():
        edge = model.edges[source]
        if model.edges[new[0]].start!=edge.start:
            new = list(reversed(new))
        model.remove_edge(source,record=False)
        model.record_replacement(edge.ref,tuple(EntityRef("edge",identifier) for identifier in new))
