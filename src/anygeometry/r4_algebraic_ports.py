"""Bind a skew branch station to the exact authored line or cap it meets."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .algebraic_trim_span import AlgebraicTrimSpan, ONE, ZERO, TrimStation, carrier_polynomials, carrier_world_enclosure
from .analytic_roots import _integer_row, _value
from .curves import Arc, Straight
from .entities import Edge, EntityRef, OrientedEdge
from .exact_predicates import Box, Canonical, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
from .line_ranges import LineRange
from .rational_conic_span import RationalConicSpan
from .r4_nonparallel_cylinders import _add, _isolations, _mul, _scale, _square_sum, _world
from .r4_support_events import R4SupportRefusal
from .r4_trim_membership import _coordinates, exact_ray


@dataclass(frozen=True, slots=True)
class AlgebraicCut:
    edge_id: int
    carrier: object
    station: TrimStation


def _source_cap(model, edge, trim):
    a,b = (exact_vector(model.vertex_position(v)) for v in (edge.start,edge.end))
    axis = trim.frame[2]
    z = _coordinates(a,trim.origin,trim.frame)[2]
    center = tuple(o+z*n for o,n in zip(trim.origin,axis,strict=True))
    radial,terminal = (tuple(x-y for x,y in zip(p,center,strict=True)) for p in (a,b))
    tangent = exact_cross(axis,radial)
    numerator = exact_dot(tangent,terminal)
    if numerator < 0:
        tangent = tuple(-x for x in tangent)
    denominator = trim.radius**2+exact_dot(radial,terminal)
    if not numerator or denominator <= 0:
        raise R4SupportRefusal("skew cap source does not have a strict minor span")
    carrier = RationalConicSpan(center,radial,tangent,(0,abs(numerator)/denominator))
    if carrier.exact_point(1) != b:
        raise R4SupportRefusal("skew cap source no longer agrees with its authored end")
    return carrier


def _implicit_polynomial(carrier, other):
    denominator,numerators = carrier_polynomials(carrier)
    relative = tuple(_add(row,_scale(denominator,-value))
                     for row,value in zip(numerators,other.origin,strict=True))
    x,y = (tuple(exact_dot(column,basis) for column in zip(*relative,strict=True))
           for basis in other.frame[:2])
    polynomial = _integer_row(_add(_square_sum(x,y),_scale(_mul(denominator,denominator),-other.radius**2)))
    return polynomial if polynomial[-1] > 0 else tuple(-x for x in polynomial)


def _parameter_box(engine, carrier, world):
    if type(carrier) is LineRange:
        start,end = (carrier.exact_point(t) for t in (0,1))
        index = next(i for i in range(3) if start[i] != end[i])
        return engine.div(engine.sub(world[index],start[index]),end[index]-start[index])
    offset = tuple(engine.sub(p,c) for p,c in zip(world,carrier.center,strict=True))
    def component(basis):
        result = engine.box(0)
        for value,direction in zip(offset,basis,strict=True):
            result = engine.add(result,engine.mul(value,direction))
        return result
    numerator = component(carrier.tangent)
    denominator = engine.add(exact_dot(carrier.radial,carrier.radial),component(carrier.radial))
    a,b = carrier.domain
    return engine.div(engine.sub(engine.div(numerator,denominator),a),b-a)


def match_station(carrier, station, other, check):
    """Identify the exact root on the boundary by its two support equations."""
    polynomial = _implicit_polynomial(carrier,other)
    if len(polynomial) < 2:
        return None
    try:
        engine = Canonical(4)
        source = _world(engine,station.chart,Box(station.root.lower,station.root.upper),
                        station.branch,station.fold)
        parameter = _parameter_box(engine,carrier,source)
    except _BudgetExhausted:
        return None
    if parameter.hi < 0 or parameter.lo > 1:
        return None
    roots = tuple(root for root in _isolations(polynomial,(0,1),check)
                  if root.lower <= parameter.hi and parameter.lo <= root.upper)
    if len(roots) != 1:
        return None
    root = roots[0]
    candidate = ((root.lower+root.upper)/2).limit_denominator(2**32)
    if root.lower <= candidate <= root.upper and _value(polynomial,candidate) == 0:
        return TrimStation.rational(candidate)
    return TrimStation(polynomial,root.lower,root.upper)


def binding_for_port(model, trim, other, gate, station, check):
    """Locate the unique interior carrier station on the named trim side."""
    choices = []
    for use in model.faces[trim.face_id].loop:
        edge = model.edges[use.edge]
        points = tuple(model.vertex_position(vertex) for vertex in (edge.start,edge.end))
        a,b = (_coordinates(p,trim.origin,trim.frame) for p in points)
        if gate in (0,1):
            if a[2] != trim.heights[gate] or b[2] != a[2]:
                continue
            if type(edge.curve) is Arc:
                carrier = _source_cap(model,edge,trim)
            elif type(edge.curve) is RationalConicSpan:
                carrier = edge.curve
            else:
                continue
        else:
            if type(edge.curve) is not Straight or a[2] == b[2] or exact_ray(*a[:2]) != trim.sides[gate-2]:
                continue
            carrier = LineRange(*points)
        # An overlapping parameter enclosure on the other support cannot
        # identify a point on an authored carrier that leaves its own support.
        if any(_implicit_polynomial(carrier, trim)):
            raise R4SupportRefusal("skew port carrier leaves its exact owning cylinder")
        root = match_station(carrier,station,other,check)
        if root is not None and 0 < root.lower <= root.upper < 1:
            choices.append(AlgebraicCut(edge.id,carrier,root))
    if len(choices) != 1:
        raise R4SupportRefusal("skew port could not be isolated on one authenticated boundary carrier")
    return choices[0]


def split_carrier(model, edge_id, cuts, vertices, tolerance, edge_preimage_draft):
    """Replace a complete authored edge by exact, ordered algebraic intervals."""
    old = model.edges[edge_id]
    owners = model.faces_using_edge(edge_id)
    if (len(owners) != 1 or model.members_using_edge(edge_id)
            or model._source_attachments.get(("edge",edge_id))
            or model._target_attachments.get(("edge",edge_id))):
        raise R4SupportRefusal("algebraic trim split requires certified incident-owner or attachment remapping")
    carrier = cuts[0].carrier
    if any(cut.carrier != carrier for cut in cuts):
        raise R4SupportRefusal("one authored boundary has inconsistent source carriers")
    endpoints = (ZERO,*(cut.station for cut in cuts),ONE)
    if any(a.upper >= b.lower for a,b in zip(endpoints,endpoints[1:])):
        raise R4SupportRefusal("algebraic trim ports cannot be ordered on the source")
    ids = (old.start,*vertices,old.end)
    edges = tuple(model.add_curve(start,end,AlgebraicTrimSpan(carrier,(a,b),tolerance))
                  for start,end,a,b in zip(ids[:-1],ids[1:],endpoints[:-1],endpoints[1:],strict=True))
    face = model.faces[owners[0]]
    index = next(i for i,use in enumerate(face.loop) if use.edge == edge_id)
    forward = face.loop[index].forward
    uses = tuple(OrientedEdge(edge,forward) for edge in (edges if forward else edges[::-1]))
    corners = tuple(corner+(len(edges)-1 if corner > index else 0) for corner in face.corners)
    model._put_entity("face",replace(face,loop=face.loop[:index]+uses+face.loop[index+1:],corners=corners))
    model._delete_entity("edge",edge_id)
    model.record_replacement(EntityRef("edge",edge_id),tuple(EntityRef("edge",edge) for edge in edges))
    if type(old.curve) is Arc:
        model._retire_unreferenced_owned_control(old.curve.via_vertex)
    if edge_preimage_draft is not None:
        from .edge_subcurve_preimages import _drop_edge_subcurve_records
        _drop_edge_subcurve_records(edge_preimage_draft,(edge_id,*edges))


def coalesce_loop(model, face):
    """Expose an exact full-carrier view after checking every child and joint vertex."""
    from itertools import groupby
    from types import SimpleNamespace

    edges = {use.edge:model.edges[use.edge] for use in face.loop}
    def label(use):
        curve = edges[use.edge].curve
        return curve.carrier if type(curve) is AlgebraicTrimSpan else ("edge",use.edge)

    def endpoint(use,end):
        edge = edges[use.edge]
        return edge.end if use.forward == end else edge.start

    loop = face.loop
    if any(endpoint(a,True) != endpoint(b,False) for a,b in zip(loop,(*loop[1:],loop[0]),strict=True)):
        return None
    index = next((i for i,use in enumerate(loop) if label(use) != label(loop[i-1])),None)
    if index is None:
        return None
    simplified = []
    extent = 4*exact(face.surface.radius)+abs(exact(face.surface.height))
    maximum_tolerance = max(exact(model.tolerance.length),exact(model.tolerance.relative_length)*extent)
    for carrier,group in groupby(loop[index:]+loop[:index],key=label):
        uses = tuple(group)
        if type(carrier) is tuple:
            simplified.extend(uses)
            continue
        previous = first = None
        for use in uses:
            curve = edges[use.edge].curve
            if curve.domain != (0,1) or curve.tolerance > maximum_tolerance:
                return None
            start,end = curve.stations if use.forward else curve.stations[::-1]
            if previous is None:
                first = start
            elif previous != start:
                return None
            if (first == ZERO and start.upper >= end.lower
                    or first == ONE and end.upper >= start.lower
                    or first not in (ZERO,ONE)):
                return None
            previous = end
            for root,vertex in ((start,endpoint(use,False)),(end,endpoint(use,True))):
                point = exact_vector(model.vertex_position(vertex))
                world = carrier_world_enclosure(carrier,Box(root.lower,root.upper))
                if sum(max(abs(p-box.lo),abs(p-box.hi)) for p,box in zip(point,world,strict=True)) > curve.tolerance:
                    return None
        if (first,previous) not in ((ZERO,ONE),(ONE,ZERO)):
            return None
        start,end = endpoint(uses[0],False),endpoint(uses[-1],True)
        forward = first == ZERO
        expected = tuple(carrier.exact_point(t) for t in ((0,1) if forward else (1,0)))
        if expected != tuple(exact_vector(model.vertex_position(vertex)) for vertex in (start,end)):
            return None
        identifier = max(edges)+1
        curve = Straight() if type(carrier) is LineRange else (carrier if forward else carrier.subcurve(1,0))
        edges[identifier] = Edge(identifier,start,end,curve)
        simplified.append(OrientedEdge(identifier,True))
    owner = replace(face,loop=tuple(simplified))
    return SimpleNamespace(faces={face.id:owner},edges=edges,
                           tolerance=model.tolerance,vertex_position=model.vertex_position,
                           oriented_start_vertex=lambda use: endpoint(use,False),
                           oriented_end_vertex=lambda use: endpoint(use,True)),owner
