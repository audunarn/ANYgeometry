"""Finite material intervals of a source curve proved to lie on a ruled support."""

from dataclasses import dataclass
from fractions import Fraction as F

from ._r4_curve_face import (CurveFaceRootRefusal, CurveSupportRoot, _arc_charts, _arc_sweep,
                            _conic_polynomials, _semicircle_phase, _semicircle_polynomials)
from .analytic_roots import _value
from .curves import Arc, Spline, Straight
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_dot, exact_vector
from .line_ranges import LineRange
from .r4_generated_event import _lifts
from .r4_nonparallel_cylinders import _box_eval, _sign, _sign_at_event, unit_polynomial_events
from .r4_support_events import bezier_power
from .r4_trim_membership import (ConeGraphTrim, ConeTrim, OrthogonalCylinderTrim, _det, classify_point, oblique_trim_bound,
                                 trim_membership_enabled)
from .rational_conic_span import RationalConicSpan


@dataclass(frozen=True, slots=True)
class _CurveChart:
    """One rational segment with its original edge parameter lift."""

    numerator: tuple
    denominator: tuple
    arc: tuple | None = None
    domain: tuple | None = None
    minimum_weight: F | None = None

    def point(self, parameter):
        if parameter.lo==parameter.hi:
            divisor = _value(self.denominator,parameter.lo)
            return tuple(Box(value,value) for value in
                         (_value(p,parameter.lo)/divisor for p in zip(*self.numerator,strict=True)))
        engine = Canonical(L_MAX)
        divisor = _box_eval(engine,self.denominator,parameter)
        if self.minimum_weight is not None:
            divisor = Box(max(divisor.lo,self.minimum_weight),divisor.hi)
        return tuple(engine.div(_box_eval(engine,p,parameter),divisor) for p in zip(*self.numerator,strict=True))

    def parameter(self, interval):
        if self.domain is not None:
            start,end = self.domain
            return Box(start+(end-start)*interval.lo,start+(end-start)*interval.hi)
        if self.arc is None:
            return interval
        index,charts,normal_sq = self.arc
        if index==0 and interval.hi==0:
            return Box(F(0),F(0))
        if index==len(charts)-1 and interval.lo==1:
            return Box(F(1),F(1))
        engine = Canonical(L_MAX)
        scale = engine.sqrt(normal_sq)
        limit = charts[index][2]
        phase = _semicircle_phase(engine,scale,Box(limit*interval.lo,limit*interval.hi))
        if index:
            phase = engine.add(engine.pi(),phase)
        return engine.div(phase,_arc_sweep(engine,scale,charts))


def _rational_chart(center, radial, tangent, weights, cosine, sine, arc=None):
    numerator = tuple(tuple(w*c+a*r+b*v for c,r,v in zip(center,radial,tangent,strict=True))
                      for w,a,b in zip(weights,cosine,sine,strict=True))
    return _CurveChart(numerator,weights,arc)


def _charts(model, edge):
    curve = edge.curve
    if type(curve) is Straight or type(curve) is Spline:
        vertices = ((edge.start,edge.end) if type(curve) is Straight
                    else (edge.start,*curve.control_vertices,edge.end))
        controls = tuple(exact_vector(model.vertex_position(v)) for v in vertices)
        return (_CurveChart(bezier_power(controls),(F(1),)),)
    if type(curve) is LineRange:
        return (_CurveChart(bezier_power((curve.exact_point(0),curve.exact_point(1))),(F(1),)),)
    if type(curve) is RationalConicSpan:
        start,end = curve.domain
        return (_rational_chart(curve.center,curve.radial,curve.tangent,*_conic_polynomials(start,end-start)),)
    if type(curve) is Arc:
        from .curved_intersections import _exact_circumcircle

        points = tuple(model.vertex_position(v) for v in (edge.start,curve.via_vertex,edge.end))
        circle = _exact_circumcircle(points)
        charts = _arc_charts(circle,points[-1])
        center,_,_,_,normal_sq = circle
        return tuple(_rational_chart(center,radial,tangent,*_semicircle_polynomials(normal_sq,limit),
                                     arc=(i,charts,normal_sq)) for i,(radial,tangent,limit) in enumerate(charts))
    raise CurveFaceRootRefusal("coincident curve has no exact ruled-support chart")


def _native_extent(trim, tolerance):
    """Prove the whole authored trim envelope lies in one native finite lift."""
    support = trim.support
    height = exact(support.height)
    axial_slack = abs(height)*tolerance/max(abs(height),tolerance)
    if trim.heights[0]<min(0,height)-axial_slack or trim.heights[1]>max(0,height)+axial_slack:
        raise CurveFaceRootRefusal("coincident material exceeds the native axial extent")
    start,sweep = exact(support.start_angle),exact(support.sweep_angle)
    low,high = sorted((start,start+sweep))
    radius = (max(exact(support.radius_start), exact(support.radius_end))
              if isinstance(trim, ConeTrim) else trim.radius)
    slack = abs(sweep)*tolerance/max(radius*abs(sweep),tolerance)
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            if high-low+2*slack>=2*engine.pi().hi:
                return
            a,b = _lifts(engine,trim.sides,(low+high)/2)
        except _BudgetExhausted:
            continue
        if low-slack<=a.lo<=a.hi<b.lo<=b.hi<=high+slack:
            return
    raise CurveFaceRootRefusal("coincident material lacks a common finite angular lift")


def _loops(trim):
    if oblique_trim_bound(trim):
        return ()
    if isinstance(trim,OrthogonalCylinderTrim):
        return trim.projected_loops
    loops = []
    sectors = (trim,) if isinstance(trim, ConeTrim) else (trim, *trim.holes)
    for sector in sectors:
        a,b = sector.sides
        lo,hi = sector.heights
        corners = ((a,lo),(b,lo),(b,hi),(a,hi))
        loops.append(tuple(zip(corners,(*corners[1:],corners[0]),strict=True)))
    return tuple(loops)


def _walls(chart, trim, loops):
    weights = (*chart.denominator,*(F(0),)*(len(chart.numerator)-len(chart.denominator)))
    coordinates = tuple(tuple(exact_dot(tuple(v-w*o for v,o in zip(point,trim.origin,strict=True)),basis)
                              for point,w in zip(chart.numerator,weights,strict=True)) for basis in trim.frame)
    x,y,z = coordinates
    if oblique_trim_bound(trim):
        rays = {ray for cell in trim.cells for ray in cell.sides}
        planes = {piece.plane for chain in trim.cap_sources for piece in chain}
        angular = {ray:tuple(ray.x*b-ray.y*a for a,b in zip(x,y,strict=True)) for ray in rays}
        axial = {(origin,mx,my):tuple(c-origin*w-mx*a-my*b for a,b,c,w in zip(x,y,z,weights,strict=True))
                 for origin,mx,my in planes}
        return angular,axial
    keys = {node for loop in loops for edge in loop for node in edge}
    angular = {ray:tuple(ray.x*b-ray.y*a for a,b in zip(x,y,strict=True)) for ray,_ in keys}
    axial = {height:tuple(a-height*w for a,w in zip(z,weights,strict=True)) for _,height in keys}
    return angular,axial


def _material_state(trim, loops, angular, axial, sign):
    left,right = sign(angular[trim.sides[0]]),sign(angular[trim.sides[1]])
    if left<0 or right>0:
        return "Exterior"
    if oblique_trim_bound(trim):
        for cell in trim.cells:
            if sign(angular[cell.sides[0]])<0 or sign(angular[cell.sides[1]])>0:
                continue
            # At a common ray both cells evaluate the same cap heights.
            low,high = sign(axial[cell.lower.plane]),sign(axial[cell.upper.plane])
            if low<0 or high>0:
                return "Exterior"
            return "Interior" if left and right and low and high else "Boundary"
        raise CurveFaceRootRefusal("coincident station has no certified oblique cap cell")
    crossings = 0
    for loop in loops:
        for (a,lo),(b,hi) in loop:
            if a==b:
                lo,hi = sorted((lo,hi))
                bottom,top = sign(axial[lo]),sign(axial[hi])
                if bottom>=0 and top<=0:
                    side = sign(angular[a])
                    if side==0:
                        return "Boundary"
                    if side<0 and top<0:
                        crossings += 1
            elif sign(axial[lo])==0:
                first,last = (a,b) if _det(a,b)>0 else (b,a)
                if sign(angular[first])>=0 and sign(angular[last])<=0:
                    return "Boundary"
    return "Interior" if crossings%2 else "Exterior"


def _agrees(trim, point, state, tolerance):
    actual = classify_point(trim,point,tolerance).state
    if (state=="Exterior" and actual!="Exterior") or (state=="Boundary" and actual!="Boundary") or (
            state=="Interior" and actual=="Exterior"):
        raise CurveFaceRootRefusal("coincident interval has no common authored and projected material verdict")
    return state!="Exterior"


def clip_coincident_curve(model, edge, trim, tolerance, check):
    """Clip an exact common-support source by its complete algebraic trim-event order."""
    if not trim_membership_enabled():
        raise GeometryError("coincident cylinder intervals require active R4 trim membership")
    return clip_coincident_charts(_charts(model,edge),trim,tolerance,check)


def clip_coincident_charts(charts, trim, tolerance, check):
    tolerance = exact(tolerance)
    cone = isinstance(trim, ConeTrim)
    if not cone:
        _native_extent(trim,tolerance)
    loops = _loops(trim)
    ends,inside = [],[]
    try:
        for index,chart in enumerate(charts):
            angular,axial = _walls(chart,trim,loops)
            graph = None
            if isinstance(trim,ConeGraphTrim):
                from .r4_cone_graph_events import graph_trim_events
                graph = graph_trim_events(trim,chart)
            if cone:
                # Along one generatrix the ray is constant between trim events.
                # The native extent then follows from agreement at the admitted
                # stations and the cap heights, which the source binds in range.
                ray_coefficients = tuple(zip(*(angular[side] for side in trim.sides), strict=True))
                anchor = next(((x,y) for x,y in ray_coefficients if x or y), (0,0))
                a,b = anchor
                if not (a or b) or any(a*y-b*x for x,y in ray_coefficients):
                    _native_extent(trim,tolerance)
            polynomials = (*angular.values(),*axial.values())
            if graph is not None:
                polynomials += graph.polynomials()
            roots,_ = unit_polynomial_events(polynomials,check)
            for i,root in enumerate(roots):
                check()
                parameter = Box(root.lower,root.upper)
                point = chart.point(parameter)
                sign = _sign_at_event(root,check)
                state = _material_state(trim,loops,angular,axial,sign)
                if graph is not None:
                    state = graph.state(state,sign)
                accepted = _agrees(trim,point,state,tolerance)
                if not index or i:
                    ends.append((CurveSupportRoot(chart.parameter(parameter),point,False),accepted))
                elif ends[-1][1]!=accepted:
                    raise CurveFaceRootRefusal("common chart station has inconsistent material proof")
                if i==len(roots)-1:
                    continue
                next_root = roots[i+1]
                if root.upper>=next_root.lower:
                    raise CurveFaceRootRefusal("coincident trim events do not separate")
                t = (root.upper+next_root.lower)/2
                # Complete roots make every gate sign constant in this open
                # cell. The witness also checks the physical boundary band.
                def sign_between(poly):
                    return _sign(_value(poly,t))
                state = _material_state(trim,loops,angular,axial,sign_between)
                if graph is not None:
                    state = graph.state(state,sign_between)
                inside.append(_agrees(trim,chart.point(Box(t,t)),state,tolerance))
    except _BudgetExhausted as error:
        raise CurveFaceRootRefusal("coincident interval enclosure is unresolved") from error
    return coincident_components(ends,inside,check)


def coincident_components(ends, inside, check):
    """Assemble closed material intervals and isolated stations in source order."""
    components = []
    if any(in_material and not (ends[i][1] and ends[i+1][1]) for i,in_material in enumerate(inside)):
        raise CurveFaceRootRefusal("coincident material interval lacks its closed boundary stations")
    i = 0
    while i<len(ends):
        check()
        station,accepted = ends[i]
        if i<len(inside) and inside[i]:
            while i<len(inside) and inside[i]:
                i += 1
            components.append((station,ends[i][0]))
        elif accepted:
            components.append((station,))
        i += 1
    return tuple(components)
