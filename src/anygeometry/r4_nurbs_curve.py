"""Finite NURBS/cylinder contacts with exact joins between homogeneous spans."""

from collections import Counter
from fractions import Fraction as F
from itertools import groupby

from ._r4_curve_face import (CurveFaceRootRefusal, CurveSupportRoot, _finite_roots,
                            bezier_length_bounds, curve_endpoint_window, support_curve_polynomial)
from .analytic_roots import _derivative, _value
from .errors import GeometryError
from .exact_levels import _bernstein_to_power, _extraction
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted
from .r4_coincident_curve import _CurveChart, clip_coincident_charts
from .r4_support_events import _distinct_output_stations, bezier_power
from .r4_trim_membership import trim_membership_enabled


_START = Box(F(0),F(0))
_END = Box(F(1),F(1))


def exact_station_jet(curve, parameter):
    """Evaluate a finite NURBS station and its first two exact parameter derivatives."""
    start,end = map(F,curve.domain)
    knot = start+parameter*(end-start)
    spans = _extraction(curve)
    # Use the right span at an interior knot, and the inward span at the
    # domain's upper endpoint, as the public NURBS evaluator does.
    span = spans[-1] if knot==max(start,end) else next(s for s in spans if s.s0<=knot<s.s1)
    position = (knot-span.s0)/(span.s1-span.s0)
    scale = (end-start)/(span.s1-span.s0)
    polynomials = tuple(tuple(_bernstein_to_power(list(row))) for row in zip(*span.points,strict=True))
    value = tuple(_value(poly,position) for poly in polynomials)
    first = tuple(scale*_value(_derivative(poly),position) for poly in polynomials)
    second = tuple(scale**2*_value(_derivative(_derivative(poly)),position) for poly in polynomials)
    weight = value[-1]
    point = tuple(x/weight for x in value[:-1])
    tangent = tuple((dx-first[-1]*x)/weight for dx,x in zip(first[:-1],point,strict=True))
    acceleration = tuple((ddx-2*first[-1]*dx-second[-1]*x)/weight for ddx,dx,x in
                         zip(second[:-1],tangent,point,strict=True))
    return point,tangent,acceleration


def _charts(curve, support, spend):
    start,end = map(F,curve.domain)
    low,high = sorted((start,end))
    knots = Counter(curve.knots)
    cuts = {k for k in knots if low<k<high} | {low,high}
    insertions = sum(max(0,curve.degree-knots[k]) for k in cuts)
    # Knot insertion and the span lookup scan the refined arrays. Reserve
    # this work before entering the shared exact extractor.
    spend((len(curve.knots)+insertions)*(len(cuts)+insertions))
    spans = _extraction(curve)
    for span in spans if end>start else reversed(spans):
        spend()
        first,last,points = (span.s0,span.s1,span.points) if end>start else (span.s1,span.s0,span.points[::-1])
        coordinates = tuple(point[:-1] for point in points)
        weights = tuple(point[-1] for point in points)
        numerator = bezier_power(coordinates)
        denominator = tuple(_bernstein_to_power(list(weights)))
        denominator += (F(0),)*(len(numerator)-len(denominator))
        domain = ((first-start)/(end-start),(last-start)/(end-start))
        chart = _CurveChart(numerator,denominator,domain=domain,minimum_weight=min(weights))
        poly = support_curve_polynomial(numerator, denominator, support)
        controls = tuple(tuple(x/w for x in row) for row,w in zip(coordinates,weights,strict=True))
        yield chart,poly,controls


def _inside_sign(poly, end):
    """Sign on the first nonzero term approaching the selected span end."""
    direction, sign = (-1 if end else 1), 1
    value = _value(poly,end)
    while not value:
        poly = _derivative(poly)
        sign *= direction
        value = _value(poly,end)
    return sign*value > 0


def _roots(spans, spend):
    for i,(chart,poly,_) in enumerate(spans):
        if not any(poly):
            continue
        following = spans[i+1][1] if i+1<len(spans) else None
        for root in _finite_roots(poly,chart.point,spend,"NURBS span",output_parameters=False):
            station = root.parameter
            if station==_START and i:
                continue  # The previous span or its coincident run owns the knot.
            tangent = root.tangent
            if station==_END and following is not None:
                if not any(following):
                    continue  # The following coincident run includes the knot.
                tangent = _inside_sign(poly,1)==_inside_sign(following,0)
            yield CurveSupportRoot(chart.parameter(station),root.point,tangent)


def _endpoint_window(spans, policy, extent):
    bounds = [bezier_length_bounds(points) for _,_,points in spans]
    lower = sum(box.lo for box in bounds)
    if not lower:
        # A closed span has zero endpoint chord but need not be constant.
        # At least one of degree+1 distinct samples separates a nonconstant span.
        engine = Canonical(L_MAX)
        for chart,_,points in spans:
            start = tuple(b.lo for b in chart.point(_START))
            distances = []
            for k in range(1,len(points)):
                t = F(k,len(points))
                end = tuple(b.lo for b in chart.point(Box(t,t)))
                distances.append(engine.sqrt(sum((a-b)**2 for a,b in zip(start,end,strict=True))).lo)
            lower += max(distances)
    return curve_endpoint_window(Box(lower,sum(box.hi for box in bounds)),policy,extent)


def nurbs_curve_contacts(curve, trim, tolerance, policy, extent, spend):
    """Return ordered finite roots and the clipped runs of coincident spans."""
    if not trim_membership_enabled():
        raise GeometryError("NURBS cylinder queries require active R4 trim membership")
    try:
        spans = tuple(_charts(curve,trim.support,spend))
        for (left,_,_),(right,_,_) in zip(spans,spans[1:]):
            if left.domain[1]!=right.domain[0] or left.point(_END)!=right.point(_START):
                raise CurveFaceRootRefusal("NURBS spans lack an exact common knot station")
        roots = tuple(_roots(spans,spend))
        intervals = []
        for finite,run in groupby(spans,key=lambda row: any(row[1])):
            if not finite:
                intervals.extend(clip_coincident_charts(tuple(chart for chart,_,_ in run),trim,tolerance,spend))
        ordered = (*roots,*(root for interval in intervals for root in interval))
        _distinct_output_stations(sorted((root.parameter.lo,root.parameter.hi) for root in ordered))
        window = _endpoint_window(spans,policy,extent) if roots else None
        return roots,tuple(intervals),window
    except _BudgetExhausted as exc:
        raise CurveFaceRootRefusal("NURBS curve span enclosure is unresolved") from exc
