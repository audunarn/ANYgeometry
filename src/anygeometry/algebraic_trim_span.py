"""An exact authored trim carrier delimited by rational or algebraic stations."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import dist, isfinite

import numpy as np

from .analytic_roots import _derivative, _value
from .errors import GeometryError
from .exact_predicates import Box, Canonical, _BudgetExhausted, exact, exact_dot, exact_vector
from .line_ranges import LineRange
from .rational_conic_span import RationalConicSpan


@dataclass(frozen=True, slots=True)
class TrimStation:
    polynomial: tuple
    lower: Fraction
    upper: Fraction

    @classmethod
    def rational(cls, value):
        value = exact(value)
        return cls((-value.numerator,value.denominator),value,value)


ZERO, ONE = (TrimStation.rational(t) for t in (0,1))


def carrier_polynomials(carrier):
    """Positive common denominator and Cartesian numerators over source [0,1]."""
    if type(carrier) is LineRange:
        p,q = (carrier.exact_point(t) for t in (0,1))
        return (1,),tuple((x,y-x) for x,y in zip(p,q,strict=True))
    a,b = carrier.domain
    d = b-a
    denominator = 1+a*a,2*a*d,d*d
    numerators = tuple((c*denominator[0]+(1-a*a)*u+2*a*v,
                        c*denominator[1]-2*a*d*u+2*d*v,d*d*(c-u))
                       for c,u,v in zip(carrier.center,carrier.radial,carrier.tangent,strict=True))
    return denominator,numerators


def carrier_world(engine, carrier, parameter):
    from .r4_nonparallel_cylinders import _box_eval

    denominator,numerators = carrier_polynomials(carrier)
    den = _box_eval(engine,denominator,parameter)
    return tuple(engine.div(_box_eval(engine,row,parameter),den) for row in numerators)


def carrier_world_enclosure(carrier, parameter, depth=0):
    """``carrier_world`` at the fixed level 4; where one box is undecided (its denominator enclosure meets zero although
    the denominator is positive), the union of the halves' enclosures. Decision 102: a typed refusal, never the
    internal budget signal, when even the finest split is undecided."""
    try:
        return carrier_world(Canonical(4),carrier,parameter)
    except _BudgetExhausted:
        if depth >= 16 or parameter.lo == parameter.hi:
            raise GeometryError("algebraic trim carrier enclosure is undecided at the finest level") from None
    middle = (parameter.lo+parameter.hi)/2
    halves = (carrier_world_enclosure(carrier,Box(parameter.lo,middle),depth+1),
              carrier_world_enclosure(carrier,Box(middle,parameter.hi),depth+1))
    return tuple(Box(min(a.lo,b.lo),max(a.hi,b.hi)) for a,b in zip(*halves,strict=True))


@dataclass(frozen=True, slots=True)
class AlgebraicTrimSpan:
    carrier: object
    stations: tuple[TrimStation, TrimStation]
    tolerance: Fraction
    domain: tuple = (Fraction(0),Fraction(1))

    def __post_init__(self):
        if (type(self.carrier) not in (LineRange,RationalConicSpan)
                or type(self.tolerance) is not Fraction or self.tolerance <= 0
                or len(self.stations) != 2 or any(type(p) is not TrimStation for p in self.stations)
                or any(not 0 <= p.lower <= p.upper <= 1 for p in self.stations)
                or not (self.stations[0].upper < self.stations[1].lower
                        or self.stations[1].upper < self.stations[0].lower)
                or len(self.domain) != 2 or self.domain[0] == self.domain[1]
                or any(type(x) is not Fraction or not 0 <= x <= 1 for x in self.domain)):
            raise GeometryError("algebraic trim span has an invalid carrier or interval")

    def _parameter(self, value):
        value = exact(value)
        if not 0 <= value <= 1:
            raise GeometryError("trim parameter must be in [0, 1]")
        a,b = self.domain
        return a+(b-a)*value

    def station_interval(self, value):
        t = self._parameter(value)
        a,b = self.stations
        return Box((1-t)*a.lower+t*b.lower,(1-t)*a.upper+t*b.upper)

    def evaluate(self, parameters):
        from ._r4_curve_face import world_witness

        values = np.asarray(parameters)
        points = [world_witness(carrier_world_enclosure(self.carrier,self.station_interval(t)),
                                self.tolerance)[0] for t in values.flat]
        return np.asarray(points,dtype=float).reshape(values.shape+(3,))

    def derivative(self, parameters):
        from ._r4_curve_face import world_witness

        values = np.asarray(parameters)
        engine = Canonical(4)
        try:
            rows = [world_witness(self.source_jet(engine,value)[1],self.tolerance)[0]
                    for value in values.flat]
        except _BudgetExhausted:
            raise GeometryError("algebraic trim derivative is undecided at the finest level") from None
        return np.asarray(rows,dtype=float).reshape(values.shape+(3,))

    def source_jet(self, engine, value):
        from .r4_nonparallel_cylinders import _box_eval

        denominator,numerators = carrier_polynomials(self.carrier)
        a,b = self.stations
        scale = engine.mul(self.domain[1]-self.domain[0],Box(b.lower-a.upper,b.upper-a.lower))
        t = self.station_interval(value)
        den = _box_eval(engine,denominator,t)
        den_prime = _box_eval(engine,_derivative(denominator),t)
        world,velocity = [],[]
        for poly in numerators:
            p,p_prime = (_box_eval(engine,row,t) for row in (poly,_derivative(poly)))
            numerator = engine.sub(engine.mul(p_prime,den),engine.mul(p,den_prime))
            world.append(engine.div(p,den))
            velocity.append(engine.mul(scale,engine.div(numerator,engine.square(den))))
        return tuple(world),tuple(velocity)

    def bounds(self, lower=0, upper=1):
        from .nurbs import _float_down, _float_up

        if lower > upper:
            raise GeometryError("algebraic trim bound interval is reversed")
        a,b = (self.station_interval(value) for value in (lower,upper))
        boxes = carrier_world_enclosure(self.carrier,Box(min(a.lo,b.lo),max(a.hi,b.hi)))
        return (np.asarray([_float_down(box.lo) for box in boxes]),
                np.asarray([_float_up(box.hi) for box in boxes]))

    def subcurve(self, lower, upper):
        return replace(self,domain=tuple(self._parameter(v) for v in (lower,upper)))

    def transformed(self, matrix):
        return replace(self,carrier=self.carrier.transformed(matrix))

    def parameters_of(self, point, *, tolerance):
        carrier = self.carrier
        if type(carrier) is LineRange:
            start,end = (carrier.exact_point(t) for t in (0,1))
            direction = tuple(b-a for a,b in zip(start,end,strict=True))
            delta = tuple(q-p for p,q in zip(start,exact_vector(point),strict=True))
            parameter = exact_dot(delta,direction)/exact_dot(direction,direction)
        else:
            parameter = carrier._projected_parameter(point)
        ends = tuple((interval.lo+interval.hi)/2 for interval in (self.station_interval(0),self.station_interval(1)))
        candidates = (0.,1.) if parameter is None else (
            float(max(0,min(1,(parameter-ends[0])/(ends[1]-ends[0])))),
        )
        return tuple(t for t in candidates if dist(self.evaluate(t),point) <= tolerance)


def _rational_list(values):
    return [str(x) for x in values]


def span_document(curve):
    carrier = curve.carrier
    if type(carrier) is LineRange:
        source = {"kind":"line","a":list(carrier.a),"b":list(carrier.b),"domain":_rational_list(carrier.domain)}
    else:
        source = {"kind":"conic", **{name:_rational_list(getattr(carrier,name))
                                    for name in ("center","radial","tangent","domain")}}
    return {"type":"algebraic_trim_span","carrier":source,"tolerance":str(curve.tolerance),
            "domain":_rational_list(curve.domain),
            "stations":[{"polynomial":list(item.polynomial),"root":_rational_list((item.lower,item.upper))}
                        for item in curve.stations]}


def span_from_document(raw):
    from .analytic_roots import _integer_row
    from .r4_nonparallel_cylinders import _isolations

    def fields(value,names):
        if type(value) is not dict or set(value) != set(names.split()):
            raise GeometryError("algebraic trim span has missing or unknown fields")

    def fraction(value):
        if type(value) is not str or str(result := Fraction(value)) != value:
            raise GeometryError("algebraic trim span requires canonical rational text")
        return result

    def vector(value,size):
        if type(value) is not list or len(value) != size:
            raise GeometryError("algebraic trim span has invalid coordinate dimensions")
        return tuple(map(fraction,value))

    fields(raw,"type carrier tolerance domain stations")
    source = raw["carrier"]
    if not isinstance(source,dict):
        raise GeometryError("algebraic trim needs a typed source carrier")
    if source.get("kind") == "line":
        fields(source,"kind a b domain")
        if any(type(values) is not list or len(values) != 3 or any(
            type(x) not in (int,float) or not isfinite(x) for x in values
        ) for values in (source["a"],source["b"])):
            raise GeometryError("algebraic trim ruling has invalid source endpoints")
        carrier = LineRange(source["a"],source["b"],vector(source["domain"],2))
    elif source.get("kind") == "conic":
        fields(source,"kind center radial tangent domain")
        carrier = RationalConicSpan(*(vector(source[name],3) for name in ("center","radial","tangent")),
                                   vector(source["domain"],2))
    else:
        raise GeometryError("algebraic trim needs a line or conic carrier")
    if type(raw["stations"]) is not list or len(raw["stations"]) != 2:
        raise GeometryError("algebraic trim needs two source stations")
    stations = []
    for item in raw["stations"]:
        fields(item,"polynomial root")
        polynomial = item["polynomial"]
        if (type(polynomial) is not list or not 2 <= len(polynomial) <= 5
                or any(type(x) is not int for x in polynomial)
                or tuple(polynomial) != _integer_row(polynomial)
                or polynomial[-1] <= 0):
            raise GeometryError("algebraic trim has a noncanonical source polynomial")
        lo,hi = vector(item["root"],2)
        if not 0 <= lo <= hi <= 1 or (
            int(_value(polynomial,lo)==0) if lo == hi else len(_isolations(polynomial,(lo,hi),lambda: None))
        ) != 1:
            raise GeometryError("algebraic trim station does not isolate one finite root")
        stations.append(TrimStation(tuple(polynomial),lo,hi))
    return AlgebraicTrimSpan(carrier,tuple(stations),fraction(raw["tolerance"]),vector(raw["domain"],2))
