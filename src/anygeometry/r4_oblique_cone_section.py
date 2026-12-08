"""Plane/cone ellipse events and output bounds in the authored angular chart."""

from ._r4_curve_face import world_witness
from .analytic_supports import SupportIntersection
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact
from .r4_angular_patch import require_single_turn
from .r4_plane_cylinder import _rounded_arc
from .r4_support_events import R4SupportRefusal, lifted_harmonic_roots


def _combine(engine, x, y, first, second):
    return engine.add(engine.mul(x, first), engine.mul(y, second))


def section_sincos(engine, angle):
    try:
        return engine.sincos(angle)
    except _BudgetExhausted:
        # A narrow enclosure can straddle the nearest-quadrant cut exactly.
        # Halving moves that cut into a quadrant interior.
        sine,cosine = engine.sincos(engine.div(angle,2))
        return (engine.mul(2,engine.mul(sine,cosine)),
                engine.sub(engine.mul(cosine,cosine),engine.mul(sine,sine)))


def _phase(engine, cosine, sine):
    # Use a continuous branch through pi when the end is behind the start.
    if cosine.hi < 0:
        return engine.sub(engine.pi(), engine.atan(engine.div(sine, engine.neg(cosine))))
    phase = engine.atan2(sine, cosine)
    if phase.lo > 0:
        return phase
    if phase.hi < 0:
        return engine.add(phase, engine.mul(2, engine.pi()))
    raise R4SupportRefusal("cone ellipse output phase overlaps the start")


def finite_cells(start, sweep, q, offset, axial, first, slope, height, check, *, poles=None):
    zero, one = Box(0, 0), Box(1, 1)
    events = {zero: None, one: None}
    low, high = sorted((0, height))
    caps = [(offset+axial*z, *((first+slope*z)*coefficient for coefficient in q))
            for z in (low, high)]
    constraints = [(cap,"cap") for cap in caps]
    if poles is not None:
        constraints.append((poles,"pole"))
    for constraint,kind in constraints:
        for root in lifted_harmonic_roots((*constraint, 0, 0), start, sweep, check):
            if events.get(root) is not None:
                raise R4SupportRefusal("distinct cone section events share an enclosure")
            events[root] = kind
    ordered = sorted(events, key=lambda event: event.lo)
    if any(a.hi >= b.lo for a,b in zip(ordered,ordered[1:])):
        raise R4SupportRefusal("cone section event enclosures overlap")

    cells = []
    covered = set()
    for a,b in zip(ordered,ordered[1:]):
        check()
        engine = Canonical(L_MAX)
        angle = start+sweep*(a.hi+b.lo)/2
        sine, cosine = section_sincos(engine,angle)
        sign = 1
        if poles is not None:
            c0,c1,c2 = poles
            denominator = engine.add(c0,_combine(engine,c1,c2,cosine,sine))
            if denominator.lo <= 0 <= denominator.hi:
                raise R4SupportRefusal("cone section cell has an unresolved pole")
            sign = -1 if denominator.hi < 0 else 1
        lower, upper = (engine.mul(sign,engine.add(c0,_combine(engine,c1,c2,cosine,sine)))
                        for c0,c1,c2 in caps)
        if lower.lo > 0 or upper.hi < 0:
            continue
        if lower.hi > 0 or upper.lo < 0 or "pole" in (events[a],events[b]):
            raise R4SupportRefusal("cone section cell does not certify finite cap containment")
        if cells and cells[-1][1] == a:
            cells[-1] = (cells[-1][0],b,sign)
        else:
            cells.append((a,b,sign))
        covered.update((a,b))
    isolated = tuple(event for event in ordered if events[event] == "cap" and event not in covered)
    return cells, isolated


def ellipse_section(cone, frame, profile, coefficients, tolerance, entities, check):
    """Clip an ellipse after proving the normalized plane solve has no pole."""
    origin, radial, transverse, axis = frame
    first, slope, height = profile
    offset, qc, qs, axial = coefficients
    offset, qc, qs = offset/axial, qc/axial, qs/axial
    wx, wy = slope*qc, slope*qs
    determinant = 1-wx*wx-wy*wy
    ring = first-slope*offset
    if ring <= 0:
        return SupportIntersection()
    start, sweep = map(exact, (cone.start_angle,cone.sweep_angle))
    require_single_turn(sweep, entities)
    tolerance = exact(tolerance)
    if tolerance < 0:
        raise R4SupportRefusal("negative plane/cone section tolerance")

    # Eliminate the axial coordinate. The transverse ellipse metric is I-ww^T.
    cx, cy = -ring*wx/determinant, -ring*wy/determinant
    pu, pv = (tuple(u-q*a for u,a in zip(basis,axis,strict=True))
              for q,basis in ((qc,radial),(qs,transverse)))
    origin = tuple(o-offset*a for o,a in zip(origin,axis,strict=True))
    center = tuple(o+cx*u+cy*v for o,u,v in zip(origin,pu,pv,strict=True))

    def radial_at(engine, parameter):
        angle = engine.add(start,engine.mul(sweep,parameter))
        sine, cosine = section_sincos(engine,angle)
        denominator = engine.add(1,_combine(engine,wx,wy,cosine,sine))
        radius = engine.div(ring,denominator)
        return engine.mul(radius,cosine), engine.mul(radius,sine)

    def vector(engine, x, y):
        return tuple(_combine(engine,x,y,u,v) for u,v in zip(pu,pv,strict=True))

    curves, points, seen = [], [], set()
    try:
        cells, isolated = finite_cells(start,sweep,(qc,qs),offset,1,first,slope,height,check)
        for begin,end,_sign in cells:
            check()
            engine = Canonical(L_MAX)
            x,y = radial_at(engine,begin)
            x,y = engine.sub(x,cx), engine.sub(y,cy)
            w_dot = _combine(engine,wx,wy,x,y)
            mx,my = engine.sub(x,engine.mul(wx,w_dot)),engine.sub(y,engine.mul(wy,w_dot))
            scale = engine.sqrt(determinant)
            # J M u / sqrt(det M) is the positively oriented conjugate radius.
            tx,ty = engine.div(engine.neg(my),scale),engine.div(mx,scale)
            ex,ey = radial_at(engine,end)
            ex,ey = engine.sub(ex,cx),engine.sub(ey,cy)
            cosine = _combine(engine,mx,my,ex,ey)
            sine = engine.mul(scale,engine.sub(engine.mul(x,ey),engine.mul(y,ex)))
            direction = 1 if sweep > 0 else -1
            phase = _phase(engine,cosine,engine.mul(direction,sine))
            arc = _rounded_arc((center,vector(engine,x,y),vector(engine,tx,ty)),
                               engine.box(0),engine.mul(direction,phase),tolerance)
            ends = {tuple(point) for point in arc.evaluate([0.,1.])}
            if len(ends) != 2 or seen & ends:
                raise R4SupportRefusal("separate cone ellipse events would share an output point")
            seen.update(ends)
            curves.append(arc)
        for event in isolated:
            check()
            engine = Canonical(L_MAX)
            position = vector(engine,*radial_at(engine,event))
            point,_error = world_witness(tuple(engine.add(o,p) for o,p in zip(origin,position,strict=True)),
                                         tolerance)
            if point in seen:
                raise R4SupportRefusal("separate cone ellipse events would share an output point")
            seen.add(point)
            points.append(point)
    except _BudgetExhausted as error:
        raise R4SupportRefusal("cone ellipse construction exceeds its enclosure budget") from error
    return SupportIntersection(curves=tuple(curves),points=tuple(points))
