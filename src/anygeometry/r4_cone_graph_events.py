"""Polynomial events for a source curve on a graph-partitioned cone."""

from dataclasses import dataclass
from fractions import Fraction

from ._r4_curve_face import CurveFaceRootRefusal
from .errors import GeometryError
from .exact_predicates import exact, exact_vector
from .r4_nonparallel_cylinders import _add, _mul, _scale
from .r4_trim_membership import trim_membership_enabled


def _linear(polynomials, weights):
    result = (Fraction(0),)
    for polynomial, weight in zip(polynomials,weights,strict=True):
        result = _add(result,_scale(polynomial,weight))
    return result


def _dot(first, second):
    result = (Fraction(0),)
    for a,b in zip(first,second,strict=True):
        result = _add(result,_mul(a,b))
    return result


def ruling_side(leading, derivative, value, branch):
    """Determine the axial side of the retained regular ruling root."""
    if not leading:
        return derivative*value if derivative else None
    if derivative == branch:
        return branch*value
    # This is the other half of the quadratic across its vertex, including
    # a zero derivative at the vertex and a zero value at the other root.
    return -leading*branch


@dataclass(frozen=True, slots=True)
class _GraphEvents:
    weight: tuple
    radius: tuple
    value: tuple
    derivative: tuple
    leading: tuple
    branch: int
    lower: bool

    def polynomials(self):
        return self.weight,self.radius,self.value,self.derivative,self.leading

    def state(self, parent_state, sign):
        if sign(self.weight) <= 0:
            raise CurveFaceRootRefusal("cone graph source chart lacks positive homogeneous weight")
        if parent_state == "Exterior":
            return parent_state
        if sign(self.radius) <= 0:
            raise CurveFaceRootRefusal("cone graph source station lacks a positive finite cone radius")
        side = ruling_side(sign(self.leading),sign(self.derivative),sign(self.value),self.branch)
        if side is None:
            raise CurveFaceRootRefusal("cone graph station lacks a regular ruling root")
        if not side:
            return "Boundary"
        inside = side < 0 if self.lower else side > 0
        return parent_state if inside else "Exterior"


def graph_trim_events(trim, chart):
    """Bind the quadric and root selector to the original rational curve chart."""
    if not trim_membership_enabled():
        raise GeometryError("coincident cone graph events require active R4 trim membership")
    graph = trim.graph
    carrier = graph.path.curve.first
    axis = exact_vector(carrier.axis)
    slope = exact(carrier.slope)
    radius_start = exact(carrier.radius)
    weight = chart.denominator
    delta = tuple(_add(coordinates,_scale(weight,-origin))
                  for coordinates,origin in zip(zip(*chart.numerator,strict=True),trim.origin,strict=True))
    radius = _add(_scale(weight,radius_start),_scale(_linear(delta,axis),slope))

    # v is the ruling's derivative multiplied by its radius and by the
    # chart weight. The common factors are positive inside the source sector.
    direction = tuple(_add(_scale(weight,radius_start*a),_scale(row,slope))
                      for a,row in zip(axis,delta,strict=True))
    matrix,linear,constant = graph.quadric
    md = tuple(_linear(delta,row) for row in matrix)
    normals = tuple(_add(row,_scale(weight,k)) for row,k in zip(md,linear,strict=True))
    value = _add(_dot(delta,md),_mul(weight,_add(_scale(_linear(delta,linear),2),
                                                _scale(weight,constant))))
    derivative = _dot(direction,normals)
    leading = _dot(direction,tuple(_linear(direction,row) for row in matrix))
    return _GraphEvents(weight,radius,value,derivative,leading,
                        graph.path.curve.branch,trim.cap_index == 0)
