"""Persisted rational source charts and isolated events of a cylinder branch."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite

import numpy as np

from .analytic_roots import IsolatedRoot, _derivative, _integer_gcd, _value
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact


_IDENTITY = tuple(tuple(Fraction(int(i == j)) for j in range(4)) for i in range(3))


def _endpoint_order(station):
    from .r4_nonparallel_cylinders import _isolations

    if not station.fold:
        return 0
    lo,hi = station.root.lower,station.root.upper
    derivative = _derivative(station.chart.discriminant)
    if lo == hi:
        return 1 if _value(derivative,lo) else 2
    shared = _integer_gcd(station.polynomial,derivative)
    return 2 if len(shared)>1 and _isolations(shared,(lo,hi),lambda: None) else 1


@dataclass(frozen=True, slots=True)
class RetainedCylinderBranch:
    """A directed subrange of an isolated, regularized algebraic branch."""
    branch: object
    fold_orders: tuple
    domain: tuple = (Fraction(0),Fraction(1))
    affine: tuple = _IDENTITY

    @classmethod
    def from_source(cls, branch):
        return cls(branch, tuple(_endpoint_order(station) for station in (branch.start,branch.end)))

    def __post_init__(self):
        from .r4_nonparallel_cylinders import Branch

        branch = self.branch
        if (type(branch) is not Branch or branch.start.chart != branch.end.chart
                or branch.start.branch != branch.end.branch or branch.start.branch not in (-1,1)
                or not 0 <= branch.start.root.lower <= branch.start.root.upper < branch.end.root.lower
                or not branch.end.root.lower <= branch.end.root.upper <= 1
                or branch.start.chart.a <= 0 or branch.tolerance <= 0
                or not isfinite(branch.tolerance)
                or len(self.domain) != 2 or self.domain[0] == self.domain[1]
                or not all(type(x) is Fraction and 0 <= x <= 1 for x in self.domain)
                or len(self.fold_orders) != 2 or any(x not in (0,1,2) for x in self.fold_orders)):
            raise GeometryError("retained cylinder branch has an invalid source or interval")
        if len(self.affine) != 3 or any(len(row) != 4 for row in self.affine):
            raise GeometryError("retained cylinder branch transform must be affine")

    def _parameter(self, parameter):
        parameter = exact(parameter)
        if not 0 <= parameter <= 1:
            raise GeometryError("retained cylinder branch parameter is outside [0, 1]")
        start,end = self.domain
        return start+(end-start)*parameter

    def _chart_parameter(self, s):
        left,right = (order == 1 for order in self.fold_orders)
        if left and right:
            denominator = s*s+(1-s)**2
            return s*s/denominator, 2*s*(1-s)/denominator**2
        if left:
            return s*s,2*s
        if right:
            return s*(2-s),2*(1-s)
        return s,Fraction(1)

    def _affine_world(self, engine, local, translate):
        return tuple(engine.add(row[3] if translate else 0,
                                sum_box(engine,(engine.mul(a,v) for a,v in zip(row[:3],local,strict=True))))
                     for row in self.affine)

    def _world(self, engine, s):
        from .r4_nonparallel_cylinders import _world

        branch = self.branch
        t,_ = self._chart_parameter(s)
        fold = (s == 0 and branch.start.fold) or (s == 1 and branch.end.fold)
        return self._affine_world(engine,
            _world(engine,branch.start.chart,branch.coefficient_interval(t),branch.start.branch,fold),
            translate=True)

    def _derivative(self, engine, s):
        from .r4_nonparallel_cylinders import _DEN, _box_eval

        branch = self.branch
        chart = branch.start.chart
        q,dq = self._chart_parameter(s)
        t = branch.coefficient_interval(q)
        a,b = branch.start.root,branch.end.root
        span = Box(b.lower-a.upper,b.upper-a.lower)
        slope = engine.mul(span,dq)
        denominator = _box_eval(engine,_DEN,t)
        denominator_prime = engine.mul(engine.mul(2,t),slope)
        delta_prime = _box_eval(engine,_derivative(chart.discriminant),t)
        endpoint = 0 if s == 0 else 1 if s == 1 else None
        order = self.fold_orders[endpoint] if endpoint is not None else 0
        if order:
            radical = engine.box(0)
            direction = 1 if endpoint == 0 else -1
            if order == 1:
                radical_prime = engine.mul(direction,engine.sqrt(engine.mul(direction,engine.mul(delta_prime,span))))
            else:
                half_second = engine.div(_box_eval(engine,_derivative(_derivative(chart.discriminant)),t),2)
                radical_prime = engine.mul(direction,engine.mul(slope,engine.sqrt(half_second)))
        else:
            radical = engine.sqrt(_box_eval(engine,chart.discriminant,t))
            if radical.lo <= 0:
                raise _BudgetExhausted()
            radical_prime = engine.div(engine.mul(delta_prime,slope),engine.mul(2,radical))
        offset = _box_eval(engine,chart.b,t)
        offset_prime = engine.mul(_box_eval(engine,_derivative(chart.b),t),slope)
        axial = engine.div(engine.sub(engine.mul(branch.start.branch,radical),offset),chart.a)
        axial_prime = engine.div(engine.sub(engine.mul(branch.start.branch,radical_prime),offset_prime),chart.a)
        result = []
        for row,axis in zip(chart.base,chart.axis,strict=True):
            numerator = engine.add(_box_eval(engine,row,t),engine.mul(axis,axial))
            prime = engine.add(engine.mul(_box_eval(engine,_derivative(row),t),slope),
                               engine.mul(axis,axial_prime))
            result.append(engine.div(engine.sub(engine.mul(prime,denominator),
                                                engine.mul(numerator,denominator_prime)),
                                     engine.square(denominator)))
        result = self._affine_world(engine,result,translate=False)
        scale = self.domain[1]-self.domain[0]
        return tuple(engine.mul(value,scale) for value in result)

    def _evaluate(self, parameters, derivative):
        from ._r4_curve_face import world_witness

        values = np.asarray(parameters)
        rows = []
        for parameter in values.flat:
            s = self._parameter(parameter)
            for level in range(L_MAX+1):
                engine = Canonical(level)
                try:
                    boxes = self._derivative(engine,s) if derivative else self._world(engine,s)
                    point,_ = world_witness(boxes,self.branch.tolerance)
                    rows.append(point)
                    break
                except _BudgetExhausted:
                    continue
            else:
                raise GeometryError("retained cylinder branch has an unresolved station")
        return np.asarray(rows,dtype=float).reshape(values.shape+(3,))

    def evaluate(self, parameters):
        return self._evaluate(parameters,derivative=False)

    def derivative(self, parameters):
        return self._evaluate(parameters,derivative=True)

    def bounds(self, lower=0, upper=1):
        from .nurbs import _float_down, _float_up
        from .r4_nonparallel_cylinders import _world

        if lower > upper:
            raise GeometryError("retained cylinder branch bound interval is reversed")
        a,b = sorted(self._parameter(value) for value in (lower,upper))
        lo,hi = (self.branch.coefficient_interval(self._chart_parameter(s)[0]) for s in (a,b))
        engine = Canonical(0)
        boxes = _world(engine,self.branch.start.chart,Box(lo.lo,hi.hi),self.branch.start.branch)
        world = self._affine_world(engine,boxes,translate=True)
        return (np.asarray([_float_down(x.lo) for x in world]),np.asarray([_float_up(x.hi) for x in world]))

    def subcurve(self, lower, upper):
        return replace(self,domain=(self._parameter(lower),self._parameter(upper)))

    def transformed(self, matrix):
        from .exact_curves import _affine

        matrix = tuple(tuple(exact(x) for x in row) for row in _affine(matrix)[:3])
        previous = (*self.affine,(Fraction(0),Fraction(0),Fraction(0),Fraction(1)))
        affine = tuple(tuple(sum(x*y for x,y in zip(row,column,strict=True))
                             for column in zip(*previous,strict=True)) for row in matrix)
        return replace(self,affine=affine)


def sum_box(engine, values):
    total = engine.box(0)
    for value in values:
        total = engine.add(total,value)
    return total


def _pack(values):
    return [str(x) for x in values]


def branch_document(curve):
    first,last = curve.branch.start,curve.branch.end
    chart = first.chart
    return {
        "type": "retained_cylinder_branch",
        "quarter": chart.quarter, "base": [_pack(row) for row in chart.base], "axis": _pack(chart.axis),
        "a": str(chart.a), "b": _pack(chart.b), "discriminant": _pack(chart.discriminant),
        "gates": [[_pack(gate.linear),str(gate.slope),_pack(gate.squared)] for gate in chart.gates],
        "endpoints": [{"root": _pack((item.root.lower,item.root.upper)),
                       "polynomial": _pack(item.polynomial), "fold": item.fold} for item in (first,last)],
        "side": first.branch, "tolerance": curve.branch.tolerance, "fold_orders": list(curve.fold_orders),
        "domain": _pack(curve.domain), "affine": [_pack(row) for row in curve.affine],
    }


def branch_from_document(raw):
    from .r4_nonparallel_cylinders import Branch, Chart, Gate, Station, _isolations

    def fields(value, names):
        if type(value) is not dict or set(value) != set(names.split()):
            raise GeometryError("retained cylinder branch has missing or unknown fields")
        return value

    def rational(value):
        if type(value) is not str or str(number := Fraction(value)) != value:
            raise GeometryError("retained cylinder branch requires canonical rational text")
        return number

    def vector(rows, minimum, maximum=None):
        if maximum is None:
            maximum = minimum
        if type(rows) is not list or not minimum <= len(rows) <= maximum:
            raise GeometryError("retained cylinder branch has invalid coefficient dimensions")
        return tuple(map(rational,rows))

    fields(raw,"type quarter base axis a b discriminant gates endpoints side tolerance fold_orders domain affine")
    if (type(raw["quarter"]) is not int or raw["quarter"] not in range(4)
            or type(raw["side"]) is not int or raw["side"] not in (-1,1)
            or type(raw["gates"]) is not list or len(raw["gates"]) != 8
            or type(raw["base"]) is not list or len(raw["base"]) != 3
            or type(raw["endpoints"]) is not list or len(raw["endpoints"]) != 2):
        raise GeometryError("retained cylinder branch has invalid chart structure")
    gates = tuple(Gate(vector(k,1,3),rational(l),vector(r,1,5)) for k,l,r in raw["gates"])
    chart = Chart(raw["quarter"],tuple(vector(row,3) for row in raw["base"]),vector(raw["axis"],3),
                  rational(raw["a"]),vector(raw["b"],1,3),vector(raw["discriminant"],1,5),gates)
    stations = []
    for endpoint in raw["endpoints"]:
        fields(endpoint,"root polynomial fold")
        lo,hi = vector(endpoint["root"],2)
        coefficients = vector(endpoint["polynomial"],2,57)
        if any(value.denominator != 1 for value in coefficients):
            raise GeometryError("retained cylinder source polynomial is not integral")
        poly = tuple(int(value) for value in coefficients)
        if not 0 <= lo <= hi <= 1 or not poly[-1]:
            raise GeometryError("retained cylinder branch has invalid source event")
        count = int(_value(poly,lo)==0) if lo == hi else len(_isolations(poly,(lo,hi),lambda: None))
        if count != 1:
            raise GeometryError("retained cylinder endpoint does not isolate one root")
        root = IsolatedRoot(lo,hi)
        # Use the defining polynomial to decide equality at the isolated root,
        # even when an unrelated discriminant root is close to the bracket.
        discriminant = chart.discriminant
        shared = _integer_gcd(poly,discriminant)
        zero = _value(discriminant,lo)==0 if lo == hi else (
            len(shared)>1 and bool(_isolations(shared,(lo,hi),lambda: None)))
        if type(endpoint["fold"]) is not bool or endpoint["fold"] != zero:
            raise GeometryError("retained cylinder endpoint fold identity disagrees with its source")
        stations.append(Station(chart,root,raw["side"],zero,poly))
    branch = Branch(*stations,float(raw["tolerance"]))
    fold_orders = tuple(raw["fold_orders"])
    if fold_orders != tuple(_endpoint_order(s) for s in stations):
        raise GeometryError("retained cylinder branch has invalid fold regularization")
    curve = RetainedCylinderBranch(branch,fold_orders,vector(raw["domain"],2),
                                   tuple(vector(row,4) for row in raw["affine"]))
    middle = (stations[0].root.upper+stations[1].root.lower)/2
    if _value(chart.discriminant,middle) <= 0:
        raise GeometryError("retained cylinder branch has no simple real interior")
    # A closed isolator can also return exact endpoint folds.
    lo,hi = stations[0].root.upper,stations[1].root.lower
    if any(lo < root.upper and root.lower < hi
           for root in _isolations(chart.discriminant,(lo,hi),lambda: None)):
        raise GeometryError("retained cylinder branch contains an unresolved interior fold")
    return curve
