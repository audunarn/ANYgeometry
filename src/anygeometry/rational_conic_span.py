"""Retained projective conic spans with exact rational endpoints."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import dist

import numpy as np

from .errors import GeometryError
from .exact_predicates import exact_cross, exact_dot


@dataclass(frozen=True, slots=True)
class RationalConicSpan:
    center: tuple
    radial: tuple
    tangent: tuple
    domain: tuple

    def __post_init__(self):
        try:
            for name, size in (("center", 3), ("radial", 3), ("tangent", 3), ("domain", 2)):
                values = tuple(map(Fraction, getattr(self, name)))
                if len(values) != size:
                    raise ValueError(name)
                object.__setattr__(self, name, values)
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
            raise GeometryError("conic span requires finite rational coefficients") from error
        if self.domain[0] == self.domain[1] or min(self.domain) < 0:
            raise GeometryError("conic span requires distinct nonnegative stereographic bounds")
        if not any(exact_cross(self.radial, self.tangent)):
            raise GeometryError("conic span carrier is degenerate")

    def _station(self, parameter):
        parameter = Fraction(parameter)
        if not 0 <= parameter <= 1:
            raise GeometryError("conic parameter must be in [0, 1]")
        start, end = self.domain
        return start + parameter*(end-start)

    def exact_point(self, parameter):
        t = self._station(parameter)
        denominator = 1+t*t
        return tuple(c+((1-t*t)*u+2*t*v)/denominator
                     for c,u,v in zip(self.center, self.radial, self.tangent, strict=True))

    def exact_jet(self, parameter):
        t = self._station(parameter)
        scale = self.domain[1]-self.domain[0]
        denominator = 1+t*t
        first = tuple(scale*(-4*t*u+2*(1-t*t)*v)/denominator**2
                      for u,v in zip(self.radial, self.tangent, strict=True))
        second = tuple(scale**2*((12*t*t-4)*u+4*t*(t*t-3)*v)/denominator**3
                       for u,v in zip(self.radial, self.tangent, strict=True))
        return self.exact_point(parameter), first, second

    def evaluate(self, parameters):
        values = np.asarray(parameters)
        rows = [tuple(map(float, self.exact_point(t))) for t in values.flat]
        return np.asarray(rows).reshape(values.shape+(3,))

    def derivative(self, parameters):
        values = np.asarray(parameters)
        rows = [tuple(map(float, self.exact_jet(t)[1])) for t in values.flat]
        return np.asarray(rows).reshape(values.shape+(3,))

    def second_derivative(self, parameters):
        values = np.asarray(parameters)
        rows = [tuple(map(float, self.exact_jet(t)[2])) for t in values.flat]
        return np.asarray(rows).reshape(values.shape+(3,))

    def _bezier_controls(self, lower, upper):
        a,b = self._station(lower), self._station(upper)
        # The restricted quadratic's middle homogeneous weight is positive,
        # so the two endpoints and this projected control enclose the span.
        middle = tuple(c+((1-a*b)*u+(a+b)*v)/(1+a*b)
                       for c,u,v in zip(self.center, self.radial, self.tangent, strict=True))
        return self.exact_point(lower), middle, self.exact_point(upper)

    def bounds(self, lower=0, upper=1):
        from .nurbs import _float_down, _float_up

        if lower > upper:
            raise GeometryError("conic bound interval is reversed")
        per_axis = tuple(zip(*self._bezier_controls(lower, upper), strict=True))
        return (np.asarray([_float_down(min(column)) for column in per_axis]),
                np.asarray([_float_up(max(column)) for column in per_axis]))

    def subcurve(self, lower, upper):
        return replace(self, domain=(self._station(lower), self._station(upper)))

    def transformed(self, matrix):
        from .exact_curves import _affine

        rows = tuple(tuple(map(Fraction, row)) for row in _affine(matrix)[:3])
        return replace(self, center=tuple(exact_dot(row[:3], self.center)+row[3] for row in rows),
                       radial=tuple(exact_dot(row[:3], self.radial) for row in rows),
                       tangent=tuple(exact_dot(row[:3], self.tangent) for row in rows))

    def _projected_parameter(self, point):
        offset = tuple(Fraction(x)-c for x,c in zip(point, self.center, strict=True))
        uu, uv, vv = (exact_dot(self.radial, self.radial), exact_dot(self.radial, self.tangent),
                      exact_dot(self.tangent, self.tangent))
        du, dv = exact_dot(offset, self.radial), exact_dot(offset, self.tangent)
        determinant = uu*vv-uv*uv
        x, y = (du*vv-dv*uv)/determinant, (dv*uu-du*uv)/determinant
        if x == -1:
            return None
        start, end = self.domain
        return (y/(1+x)-start)/(end-start)

    def parameters_of(self, point, *, tolerance):
        parameter = self._projected_parameter(point)
        if parameter is None:
            candidates = (0., 1.)
        else:
            candidates = (float(max(0, min(1, parameter))),)
        return tuple(t for t in candidates if dist(self.evaluate(t), point) <= tolerance)
