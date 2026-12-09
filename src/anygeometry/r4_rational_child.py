"""Rebind exact finite cylindrical sectors delimited by persisted rational quarter-circle subarcs."""
from fractions import Fraction
from math import tau

from . import r4_trim_membership as trim
from .curves import Straight
from .cylinder_angular_lifts import exact_ray
from .exact_predicates import exact, exact_cross, exact_dot, exact_vector
from .nurbs import NurbsCurve
from .r4_angular_patch import require_trim_decision_frame


def _point(first, last, t, height):
    return tuple(((1-t*t)*a + 2*t*b)/(1+t*t) for a,b in zip(first,last)) + (height,)


def certificate_if_applicable(model, face_id):
    face = model.faces[face_id]
    edges = [model.edges[use.edge] for use in face.loop]
    rational = [e for e in edges if isinstance(e.curve,NurbsCurve)]
    if not rational and len(edges) != 5:
        return None
    tagged = any("r4_member_rational_cap" in model.tags_for(e.ref) for e in edges)
    split_loop = len(edges)==5 and len(rational)==2 and sum(type(e.curve) is Straight for e in edges)==3
    if not (tagged or split_loop):
        return None
    def refuse(reason):
        raise trim.TrimMembershipRefusal(face_id, "rational_cap_membership", reason)
    support = face.surface
    require_trim_decision_frame(support, face_id)
    if face.holes or len(edges) != 5 or (face.parameterization is not None and face.parameterization is not support):
        refuse("expected one five-edge cylindrical loop with the original chart")
    if abs(support.sweep_angle) >= tau:
        refuse("native angular lift is not finite and partial")
    origin = exact_vector(support.origin)
    axis, radial = exact_vector(support.axis), exact_vector(support.radial_direction)
    frame = radial, exact_cross(axis,radial), axis
    if (exact_dot(radial,radial) != 1 or exact_dot(axis,axis) != 1 or exact_dot(axis,radial)
            or frame[1] != exact_vector(support.circumferential_direction)):
        refuse("stored frame is not exactly orthonormal")
    radius, height = exact(support.radius), exact(support.height)
    starts = [model.oriented_start_vertex(use) for use in face.loop]
    ends = [model.oriented_end_vertex(use) for use in face.loop]
    if len(set(starts)) != 5 or starts[1:]+starts[:1] != ends:
        refuse("loop lacks five distinct continuously shared vertices")
    caps, chains, definitions = [], {}, []
    for edge in edges:
        a,b = (trim._coordinates(model.vertex_position(i),origin,frame) for i in (edge.start,edge.end))
        curve = edge.curve
        if type(curve) is Straight:
            if a[:2] != b[:2] or a[2] == b[2]:
                refuse("straight edge is not a finite axial ruling segment")
            chains.setdefault(a[:2],[]).append(tuple(sorted((a[2],b[2]))))
            continue
        if (type(curve) is not NurbsCurve or curve.degree != 2 or len(curve.controls) != 3
                or curve.weights != (1.,1.,2.) or curve.knots != (0.,0.,0.,1.,1.,1.)):
            refuse("unsupported rational cap basis")
        local = [trim._coordinates(p,origin,frame) for p in curve.controls]
        z = local[0][2]
        u, mid, v = (p[:2] for p in local)
        if (not 0 <= z/height <= 1 or any(p[2] != z for p in local)
                or exact_dot(u,u) != radius*radius or exact_dot(v,v) != radius*radius
                or exact_dot(u,v) != 0 or mid != tuple(i+j for i,j in zip(u,v))):
            refuse("homogeneous controls do not prove an axis-centered quarter circle")
        t0,t1 = map(exact,curve.domain)
        if not 0 <= min(t0,t1) < max(t0,t1) <= 1 or a != _point(u,v,t0,z) or b != _point(u,v,t1,z):
            refuse("active subdomain endpoints differ from their stored vertex coordinates")
        caps.append((z,u,v,tuple(sorted((t0,t1)))))
        definitions.append((tuple(curve.controls),min(t0,t1),max(t0,t1)))
    if len(caps) != 2 or sorted(map(len,chains.values())) != [1,2]:
        refuse("two caps and two finite rulings with one subdivision are required")
    (lo,u,v,domain),(hi,u2,v2,domain2) = sorted(caps)
    if lo == hi or (u,v,domain) != (u2,v2,domain2):
        refuse("cap heights or their oriented parent intervals do not match")
    endpoints = [_point(u,v,t,lo)[:2] for t in domain]
    if set(endpoints) != set(chains):
        refuse("cap endpoints and ruling ray ownership disagree")
    for spans in chains.values():
        spans.sort()
        if spans[0][0] != lo or spans[-1][1] != hi or any(a[1] != b[0] for a,b in zip(spans,spans[1:])):
            refuse("ruling subdivision overlaps or leaves an axial gap")
    shortest_ruling_span = min(end-start for spans in chains.values() for start,end in spans)
    # P(t)=((1-t²)U+2tV)/(1+t²), with signed angular derivative 2/(1+t²).
    forward = u[0]*v[1]-u[1]*v[0] > 0
    sides = tuple(exact_ray(*p) for p in (endpoints if forward else reversed(endpoints)))
    trim.record_trim_coverage("admitted:rational_child_sector")
    return trim.RationalChildTrim(face_id,support,origin,frame,sides,(lo,hi),radius,Fraction(0),
                                  caps=((lo,radius),(hi,radius)),
                                  rulings=tuple((p+(lo,),p+(hi,)) for p in endpoints),
                                  cap_definitions=tuple(definitions),
                                  shortest_ruling_span=shortest_ruling_span)


def source_station(engine, certificate, curve, parameter):
    controls = tuple(curve.controls)
    low,high = sorted(map(exact,curve.domain))
    if (curve.degree != 2 or curve.weights != (1.,1.,2.) or curve.knots != (0.,0.,0.,1.,1.,1.)
            or not any(controls == pts and a <= low < high <= b for pts,a,b in certificate.cap_definitions)):
        raise trim.TrimMembershipRefusal(certificate.face_id,"station_curve","unbound rational cap station")
    return quadratic_station(engine, curve, parameter)


def quadratic_station(engine, curve, parameter):
    """Evaluate the certified clamped quadratic with weights (1, 1, 2)."""
    a,b = map(exact,curve.domain)
    t = a+(b-a)*parameter
    weights = (1-t)**2,2*t*(1-t),2*t*t
    derivatives = 2*(t-1),2-4*t,4*t
    w,dw = sum(weights),sum(derivatives)
    position,velocity = [],[]
    for axis in zip(*map(exact_vector,curve.controls)):
        n = exact_dot(axis,weights)
        dn = exact_dot(axis,derivatives)
        position.append(engine.box(n/w))
        velocity.append(engine.box((b-a)*(dn*w-n*dw)/(w*w)))
    return tuple(position),tuple(velocity)
