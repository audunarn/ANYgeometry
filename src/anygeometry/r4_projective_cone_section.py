"""Projective quadratic output for certified non-elliptic plane/cone sections."""

from ._r4_curve_face import world_witness
from .analytic_supports import SupportIntersection
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact
from .nurbs import NurbsCurve
from .r4_angular_patch import require_single_turn
from .r4_oblique_cone_section import _combine, finite_cells, section_sincos
from .r4_support_events import R4SupportRefusal

_MAX_SPLIT_DEPTH = 8


def _homogeneous(engine, frame, coefficients, weight, x, y, sign):
    origin, radial, transverse, axis = frame
    offset, qc, qs, axial, first, slope = coefficients
    q = _combine(engine,qc,qs,x,y)
    denominator = engine.add(engine.mul(axial,weight),engine.mul(slope,q))
    height = engine.neg(_combine(engine,offset,first,weight,q))
    ring = first*axial-slope*offset
    numerators = tuple(engine.mul(sign,engine.add(_combine(engine,o,a,denominator,height),
                                                   engine.mul(ring,_combine(engine,u,v,x,y))))
                       for o,a,u,v in zip(origin,axis,radial,transverse,strict=True))
    return numerators,engine.mul(sign,denominator)


def _pieces(frame, coefficients, start, sweep, begin, end, sign, depth, check):
    check()
    engine = Canonical(L_MAX)
    left = engine.add(start,engine.mul(sweep,begin))
    right = engine.add(start,engine.mul(sweep,end))
    difference = engine.sub(right,left)
    if max(abs(difference.lo),abs(difference.hi)) <= 1:
        sy,sx = section_sincos(engine,left)
        ey,ex = section_sincos(engine,right)
        my,mx = section_sincos(engine,engine.div(engine.add(left,right),2))
        _, middle_weight = section_sincos(engine,engine.div(difference,2))
        # These are the homogeneous Bernstein controls of an exact circle.
        chord = ((1,sx,sy),(middle_weight,mx,my),(1,ex,ey))
        controls = tuple(_homogeneous(engine,frame,coefficients,w,x,y,sign) for w,x,y in chord)
        if all(weight.lo > 0 for _,weight in controls):
            yield controls
            return
    if depth >= _MAX_SPLIT_DEPTH:
        raise R4SupportRefusal("cone section has no certified positive projective controls")
    middle = engine.box((begin.hi+end.lo)/2)
    yield from _pieces(frame,coefficients,start,sweep,begin,middle,sign,depth+1,check)
    yield from _pieces(frame,coefficients,start,sweep,middle,end,sign,depth+1,check)


def _rounded_controls(pieces, tolerance):
    scale = max(weight.hi for piece in pieces for _,weight in piece)
    stored_points,stored_weights = [],[]
    for piece in pieces:
        engine = Canonical(L_MAX)
        controls, weights, point_error, weight_error = [],[],[],[]
        for numerator,weight in piece:
            projected = tuple(engine.div(value,weight) for value in numerator)
            point,error = world_witness(projected,tolerance)
            lo,hi = weight.lo/scale,weight.hi/scale
            rounded_weight = float((lo+hi)/2)
            if rounded_weight <= 0:
                raise R4SupportRefusal("cone section weight collapses at the output boundary")
            controls.append(point)
            weights.append(rounded_weight)
            point_error.append(exact(error))
            weight_error.append(max(abs(exact(rounded_weight)-lo),abs(exact(rounded_weight)-hi)))

        # The two weighted averages lie in the projected control hull. Anchor
        # the weight-error estimate at the first control to eliminate translation.
        hull_radius = max(sum(abs(exact(p)-exact(a)) for p,a in zip(point,controls[0],strict=True))
                          for point in controls)
        error = max(point_error)+2*hull_radius*max(weight_error)/exact(min(weights))
        if error > tolerance:
            raise R4SupportRefusal("rounded projective cone section exceeds its positional tolerance")
        if stored_points:
            if stored_points[-1] != controls[0] or stored_weights[-1] != weights[0]:
                raise R4SupportRefusal("split cone section does not share its output join")
            stored_points.extend(controls[1:])
            stored_weights.extend(weights[1:])
        else:
            stored_points.extend(controls)
            stored_weights.extend(weights)
    if stored_points[0] == stored_points[-1]:
        raise R4SupportRefusal("distinct cone section endpoints share an output point")
    return tuple(stored_points),tuple(stored_weights)


def projective_section(cone, frame, profile, coefficients, tolerance, entities, check):
    """Return finite parabolic or hyperbolic arcs and isolated cap contacts."""
    first,slope,height = profile
    offset,qc,qs,axial = coefficients
    start,sweep = map(exact,(cone.start_angle,cone.sweep_angle))
    require_single_turn(sweep,entities)
    tolerance = exact(tolerance)
    if tolerance < 0:
        raise R4SupportRefusal("negative plane/cone section tolerance")
    projective = (*coefficients,first,slope)
    poles = (axial,slope*qc,slope*qs)
    curves,points,ends = [],[],set()
    try:
        cells,isolated = finite_cells(start,sweep,(qc,qs),offset,axial,first,slope,height,check,
                                     poles=poles)
        for begin,end,sign in cells:
            pieces = tuple(_pieces(frame,projective,start,sweep,begin,end,sign,0,check))
            controls,weights = _rounded_controls(pieces,tolerance)
            boundary = {controls[0],controls[-1]}
            if ends & boundary:
                raise R4SupportRefusal("separate cone sections share an output point")
            ends.update(boundary)
            knots = (0.,)*3+tuple(i/len(pieces) for i in range(1,len(pieces)) for _ in range(2))+(1.,)*3
            curves.append(NurbsCurve(2,knots,controls,weights))
        for event in isolated:
            check()
            engine = Canonical(L_MAX)
            sine,cosine = section_sincos(engine,engine.add(start,engine.mul(sweep,event)))
            numerator,weight = _homogeneous(engine,frame,projective,1,cosine,sine,1)
            point,_error = world_witness(tuple(engine.div(value,weight) for value in numerator),
                                         tolerance)
            if point in ends:
                raise R4SupportRefusal("separate cone sections share an output point")
            ends.add(point)
            points.append(point)
    except _BudgetExhausted as error:
        raise R4SupportRefusal("projective cone section exceeds its enclosure budget") from error
    return SupportIntersection(curves=tuple(curves),points=tuple(points))
