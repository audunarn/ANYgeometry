"""Certified finite-cell projection onto a source-bound cone graph."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import dist, isfinite

import numpy as np

from .analytic_roots import _derivative, _value, isolate_real_roots
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_dot
from .r4_cone_graph_events import _dot, _linear, ruling_side
from .r4_cone_graph_trim import _squared_distance
from .r4_nonparallel_cylinders import _add, _box_eval, _mul, _scale, _sign
from .r4_quadric_station import _regular_root
from .r4_trim_membership import TrimMembershipRefusal, _sqrt, trim_membership_enabled


@dataclass(frozen=True, slots=True)
class _GraphChart:
    stop: F
    weight: tuple
    offset: tuple
    direction: tuple
    quadric: tuple

    def point(self, engine, curve, theta):
        c,b,a = (_box_eval(engine,row,theta) for row in self.quadric)
        station,_ = _regular_root(engine,curve,a,b,c)
        weight = _box_eval(engine,self.weight,theta)
        return tuple(engine.div(engine.add(_box_eval(engine,p,theta),
                                           engine.mul(station,_box_eval(engine,d,theta))),weight)
                     for p,d in zip(self.offset,self.direction,strict=True))

    def station_side(self, theta, station, branch):
        c,b,a = (_value(row,theta) for row in self.quadric)
        return ruling_side(_sign(a),_sign(2*a*station+b),_sign(a*station**2+b*station+c),branch)


def _chart(cert, first, last):
    """Use a bounded rational chart from the first authored unit ray."""
    cross = first[0]*last[1]-first[1]*last[0]
    stop = cross/(1+exact_dot(first,last))
    if not stop > 0:
        raise TrimMembershipRefusal(cert.face_id,"cone_graph_projection","invalid source angular span")

    weight = (F(1),F(0),F(1))
    x,y = first
    ray = ((x,-2*y,-x),(y,2*x,-y))
    zero = (F(0),)
    carrier = cert.graph.path.curve.first
    slope = exact(carrier.slope)
    if slope:
        offset = (zero,zero,_scale(weight,-cert.graph.reach))
        direction = (*(_scale(poly,slope) for poly in ray),weight)
    else:
        offset = (*(_scale(poly,exact(carrier.radius)) for poly in ray),zero)
        direction = (zero,zero,weight)

    axes = tuple(zip(*cert.frame,strict=True))
    p = tuple(_linear(offset,row) for row in axes)
    d = tuple(_linear(direction,row) for row in axes)
    matrix,linear,constant = cert.graph.quadric
    mp = tuple(_linear(p,row) for row in matrix)
    md = tuple(_linear(d,row) for row in matrix)
    normal = tuple(_add(row,_scale(weight,k)) for row,k in zip(mp,linear,strict=True))
    c = _add(_dot(p,mp),_mul(weight,_add(_scale(_linear(p,linear),2),_scale(weight,constant))))
    b = _scale(_dot(d,normal),2)
    a = _dot(d,md)
    return _GraphChart(stop,weight,offset,direction,(c,b,a))


def _stationary_result(chart, target):
    """Eliminate the ruling parameter from Q=0 and the distance derivative."""
    weight = chart.weight
    residual = tuple(_add(p,_scale(weight,-q)) for p,q in zip(chart.offset,target,strict=True))
    direction = chart.direction
    distance = (_dot(residual,residual),_scale(_dot(residual,direction),2),_dot(direction,direction))
    dt = tuple(_add(_mul(_derivative(row),weight),_scale(_mul(row,_derivative(weight)),-2))
               for row in distance)
    ds = (_mul(distance[1],weight),_scale(_mul(distance[2],weight),2))

    # Along Q=0, the stationary equation is
    # (K_t W - 2 K W_t) Q_s - W K_s Q_t = 0 for distance K/W².
    c,b,a = chart.quadric
    qdt = tuple(_derivative(row) for row in chart.quadric)
    qds = (b,_scale(a,2))
    h = [(F(0),)]*4
    for i,row in enumerate(dt):
        for j,derivative in enumerate(qds):
            h[i+j] = _add(h[i+j],_mul(row,derivative))
    for i,row in enumerate(ds):
        for j,derivative in enumerate(qdt):
            h[i+j] = _add(h[i+j],_scale(_mul(row,derivative),-1))
    h0,h1,h2,h3 = h

    if not any(a):
        # Substitute the regular linear ruling station s=-c/b.
        b2,c2 = _mul(b,b),_mul(c,c)
        return _add(_add(_mul(h0,_mul(b2,b)),_scale(_mul(h1,_mul(b2,c)),-1)),
                    _add(_mul(h2,_mul(b,c2)),_scale(_mul(h3,_mul(c2,c)),-1)))

    # Reduce a² H modulo Q. Its remainder is r1*s+r0. The expression
    # a*r0²-b*r0*r1+c*r1² vanishes at every interior stationary angle,
    # including possible drops in the quadratic degree.
    aa,bb = _mul(a,a),_mul(b,b)
    r1 = _add(_add(_mul(h3,_add(bb,_scale(_mul(a,c),-1))),
                   _scale(_mul(h2,_mul(a,b)),-1)),_mul(h1,aa))
    r0 = _add(_add(_mul(h3,_mul(b,c)),_scale(_mul(h2,_mul(a,c)),-1)),_mul(h0,aa))
    return _add(_add(_mul(a,_mul(r0,r0)),_scale(_mul(b,_mul(r0,r1)),-1)),_mul(c,_mul(r1,r1)))


def _ruling_candidates(cert, chart, rays, target):
    graph = cert.graph
    cap_sign = 1 if cert.cap_index == 0 else -1
    slope = exact(graph.path.curve.first.slope)
    for theta,ray,ruling in zip((F(0),chart.stop),rays,cert.rulings,strict=True):
        corner = ruling[cert.cap_index]
        direction = (slope*ray[0],slope*ray[1],F(1))
        dz = exact_dot(tuple(q-c for q,c in zip(target,corner,strict=True)),direction)/(1+slope**2)
        if cap_sign*dz <= 0:
            continue
        side = chart.station_side(theta,corner[2]+dz+graph.reach,graph.path.curve.branch)
        if side is None:
            raise TrimMembershipRefusal(cert.face_id,"cone_graph_projection","unresolved nearest station on ruling")
        if cap_sign*side < 0:
            yield tuple(p+dz*d for p,d in zip(corner,direction,strict=True))


def project_boundary(cert, point, target, tolerance, *, incidence=False):
    """Project when the full-sector minimizer is outside the generated cell.

    At a positive radius an interior minimum must align with the target
    bearing and solve the convex axial problem. This would be the admitted
    parent minimizer. Otherwise the cap, two rulings and graph are complete.
    """
    if not trim_membership_enabled():
        raise GeometryError("cone graph projection requires active R4 trim membership")
    from .r4_cone_trim import _rounded_rows, projection_within_tolerance, require_native_extent
    from .r4_cylinder_projection import chart_coordinates
    from .r4_trim_membership import _linear as project_basis

    start_radius = cert.caps[0][1]
    rays = tuple(tuple(value/start_radius for value in ruling[0][:2]) for ruling in cert.rulings)
    chart = _chart(cert,*rays)
    station = _stationary_result(chart,target)
    if not any(station):
        raise TrimMembershipRefusal(cert.face_id,"cone_graph_projection",
                                    "stationary equation has an unresolved coincident factor")
    roots = isolate_real_roots(station,interval=(0,chart.stop),tolerance=F(1,2**128))
    angles = (Box(F(0),F(0)),Box(chart.stop,chart.stop),
              *(Box(root.lower,root.upper) for root in roots
                if not (root.lower==root.upper and root.lower in (0,chart.stop))))
    corners = tuple(ruling[cert.cap_index] for ruling in cert.rulings)
    ruling_points = tuple(_ruling_candidates(cert,chart,rays,target))
    x,y,_ = target
    left,right = cert.sides
    cap_inside = left.x*y-left.y*x > 0 and x*right.y-y*right.x > 0
    graph = cert.graph
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            candidates = [tuple(map(engine.box,row)) for row in (*corners,*ruling_points)]
            if cap_inside:
                height,radius = cert.caps[cert.cap_index]
                rho = _sqrt(engine,x*x+y*y)
                candidates.append((engine.div(radius*x,rho),engine.div(radius*y,rho),engine.box(height)))
            candidates.extend(chart.point(engine,graph.path.curve,theta) for theta in angles)
            distances = tuple(_squared_distance(engine,target,candidate) for candidate in candidates)
            best = min(range(len(candidates)),key=lambda i:distances[i].hi)
            if any(distance.lo <= distances[best].hi for i,distance in enumerate(distances) if i!=best):
                continue
            nearest = candidates[best]
            if incidence and not projection_within_tolerance(engine,target,nearest,tolerance,cert.boundary_error):
                return None
            require_native_extent(engine,cert,nearest,F(0))
            uv = chart_coordinates(engine,cert.support,*nearest)
            world = tuple(engine.add(origin,project_basis(nearest,basis))
                          for origin,basis in zip(cert.origin,zip(*cert.frame,strict=True),strict=True))
            projected = np.asarray(_rounded_rows(world))
            distance = dist(projected,point)
            if isfinite(distance):
                return projected,uv,distance
        except _BudgetExhausted:
            continue
    raise TrimMembershipRefusal(cert.face_id,"cone_graph_projection","nearest station or chart output is unresolved")
