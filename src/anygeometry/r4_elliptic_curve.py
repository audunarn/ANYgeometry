"""Certified stored ellipse events on finite authored ruled trims."""

from dataclasses import dataclass
from fractions import Fraction as F

from ._r4_curve_face import (CurveFaceRootRefusal, CurveSupportRoot, _finite_roots,
                            _rational_support_polynomial, _semicircle_phase,
                            _semicircle_polynomials, curve_endpoint_window)
from .analytic_roots import _value
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact_dot, exact_vector
from .r4_coincident_curve import (_CurveChart, _agrees, _loops, _material_state, _native_extent,
                                  _rational_chart, _walls, coincident_components)
from .r4_nonparallel_cylinders import _sign, _sign_at_event, unit_polynomial_events
from .r4_support_events import _distinct_output_stations
from .r4_trim_membership import trim_membership_enabled


_ZERO = Box(F(0),F(0))
_ONE = Box(F(1),F(1))


@dataclass(frozen=True, slots=True)
class _Slab:
    turn: int
    chart: _CurveChart
    first: Box
    last: Box


def _half_turn(engine, angle):
    quotient = engine.div(angle,engine.pi())
    if quotient.lo//1 != quotient.hi//1:
        raise _BudgetExhausted()
    return quotient.lo//1


def _chart_limit(engine, angle, turn):
    if not angle:
        return _ZERO if turn==0 else _ONE
    half_phase = engine.div(engine.sub(angle,engine.mul(turn,engine.pi())),2)
    sine,cosine = engine.sincos(half_phase)
    return engine.div(sine,engine.add(sine,cosine))


def _slabs(engine, curve, low, high):
    first = _half_turn(engine,low)
    last = _half_turn(engine,high) if high else -1
    if not 0<=last-first<=3:
        raise CurveFaceRootRefusal("elliptic chart exceeds the finite half-turn bound")
    center,u,v = map(exact_vector,(curve.center,curve.u_vector,curve.v_vector))
    polynomials = _semicircle_polynomials(F(1),F(1))
    for turn in range(first,last+1):
        sign = -1 if turn%2 else 1
        radial,tangent = tuple(sign*x for x in u),tuple(sign*x for x in v)
        first_q = _chart_limit(engine,low,turn) if turn==first else _ZERO
        last_q = _chart_limit(engine,high,turn) if turn==last else _ONE
        if not 0<=first_q.lo<=first_q.hi<last_q.lo<=last_q.hi<=1:
            raise _BudgetExhausted()
        chart = _rational_chart(center,radial,tangent,*polynomials)
        yield _Slab(turn,chart,first_q,last_q),center,radial,tangent


def _compare(first, second):
    if first.hi < second.lo:
        return -1
    if first.lo > second.hi:
        return 1
    if first.lo==first.hi==second.lo==second.hi:
        return 0
    raise CurveFaceRootRefusal("elliptic event cannot be separated from a native endpoint")


def _edge_parameter(engine, slabs, slab, station, start, sweep):
    if slab is slabs[0][0] and station==slab.first:
        return _ZERO if sweep>0 else _ONE
    if slab is slabs[-1][0] and station==slab.last:
        return _ONE if sweep>0 else _ZERO
    if station==_ONE:
        angle = engine.mul(slab.turn+1,engine.pi())
    else:
        relative = _semicircle_phase(engine,engine.box(1),station)
        angle = engine.add(engine.mul(slab.turn,engine.pi()),relative)
    parameter = engine.div(engine.sub(angle,start),sweep)
    if not 0<parameter.lo<=parameter.hi<1:
        raise _BudgetExhausted()
    return parameter


def _finite_contacts(engine, slabs, support, start, sweep, spend):
    polynomials = _semicircle_polynomials(F(1),F(1))
    roots = []
    for index,(slab,center,radial,tangent) in enumerate(slabs):
        coefficients = _rational_support_polynomial(center,radial,tangent,support,*polynomials)
        for root in _finite_roots(coefficients,slab.chart.point,spend,"elliptic slab",output_parameters=False):
            q = root.parameter
            if _compare(q,slab.first)<0 or _compare(q,slab.last)>0 or (index and q==_ZERO):
                continue
            parameter = _edge_parameter(engine,slabs,slab,q,start,sweep)
            roots.append(CurveSupportRoot(parameter,root.point,root.tangent))
    if sweep<0:
        roots.reverse()
    if any(a.parameter.hi>=b.parameter.lo for a,b in zip(roots,roots[1:])):
        raise CurveFaceRootRefusal("elliptic root parameters do not separate on the stored curve")
    _distinct_output_stations((root.parameter.lo,root.parameter.hi) for root in roots)
    return tuple(roots)


def _clip(engine, slabs, trim, tolerance, start, sweep, spend):
    _native_extent(trim,tolerance)
    loops = _loops(trim)
    ends,inside = [],[]
    for index,(slab,_,_,_) in enumerate(slabs):
        chart = slab.chart
        angular,axial = _walls(chart,trim,loops)
        events,_ = unit_polynomial_events((*angular.values(),*axial.values()),spend)
        stations = [(slab.first,None)]
        for event in events:
            q = Box(event.lower,event.upper)
            if _compare(q,slab.first)>0 and _compare(q,slab.last)<0:
                stations.append((q,event))
        stations.append((slab.last,None))

        def classify(sign):
            return _material_state(trim,loops,angular,axial,sign)

        for i,(q,event) in enumerate(stations):
            spend()
            point = chart.point(q)
            middle = (q.lo+q.hi)/2
            state = classify(_sign_at_event(event,spend) if event else lambda p: _sign(_value(p,middle)))
            accepted = _agrees(trim,point,state,tolerance)
            if not index or i:
                parameter = _edge_parameter(engine,slabs,slab,q,start,sweep)
                ends.append((CurveSupportRoot(parameter,point,False),accepted))
            elif ends[-1][0].point!=point or ends[-1][1]!=accepted:
                raise CurveFaceRootRefusal("elliptic slabs disagree at their shared angular seam")
            if i+1<len(stations):
                next_q = stations[i+1][0]
                if q.hi>=next_q.lo:
                    raise CurveFaceRootRefusal("elliptic trim events do not separate")
                t = (q.hi+next_q.lo)/2
                state = classify(lambda p: _sign(_value(p,t)))
                inside.append(_agrees(trim,chart.point(Box(t,t)),state,tolerance))
    intervals = coincident_components(ends,inside,spend)
    if sweep<0:
        intervals = tuple(interval[::-1] for interval in reversed(intervals))
    return intervals


def elliptic_curve_contacts(curve, trim, tolerance, policy, extent, spend):
    """Certify isolated roots or finite material intervals on a stored ellipse."""
    if not trim_membership_enabled():
        raise GeometryError("elliptic ruled-support queries require active R4 trim membership")
    start,sweep = F(curve.start_angle),F(curve.sweep_angle)
    low,high = sorted((start,start+sweep))
    engine = Canonical(L_MAX)
    tolerance = F(tolerance)
    try:
        slabs = tuple(_slabs(engine,curve,low,high))
        center, radial, tangent = map(exact_vector, (curve.center, curve.u_vector, curve.v_vector))
        coefficients = _rational_support_polynomial(
            center, radial, tangent, trim.support, *_semicircle_polynomials(F(1), F(1))
        )
        if not any(coefficients):
            return (),_clip(engine,slabs,trim,tolerance,start,sweep,spend),None
        roots = _finite_contacts(engine,slabs,trim.support,start,sweep,spend)
        if not roots:
            return (),(),None
        u,v = map(exact_vector,(curve.u_vector,curve.v_vector))
        uu,vv,uv = exact_dot(u,u),exact_dot(v,v),exact_dot(u,v)
        trace = uu+vv
        determinant = uu*vv-uv*uv
        length = Box(abs(sweep)*engine.sqrt(determinant/trace).lo,
                     abs(sweep)*engine.sqrt(trace).hi)
        return roots,(),curve_endpoint_window(length,policy,extent)
    except _BudgetExhausted as error:
        raise CurveFaceRootRefusal("elliptic event or angular endpoint enclosure is unresolved") from error



def elliptic_carrier_roots(curve, support, spend):
    """Isolate the roots of a stored ellipse before any trim or station decision."""
    start, sweep = F(curve.start_angle), F(curve.sweep_angle)
    engine = Canonical(L_MAX)
    try:
        slabs = tuple(_slabs(engine, curve, *sorted((start, start+sweep))))
        return _finite_contacts(engine, slabs, support, start, sweep, spend)
    except _BudgetExhausted as error:
        raise CurveFaceRootRefusal("elliptic member root enclosure is unresolved") from error
