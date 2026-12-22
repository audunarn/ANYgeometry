"""Published numbers of the two-NURBS query: point, both (u, v), residual and enclosure width.

Every check here evaluates the ORIGINAL surfaces exactly at the published float64 numbers.  It never reads a
proof box to decide whether a published number is right.
"""
from fractions import Fraction as Q
import math

import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry.bow_example import bow_two_patch
from anygeometry.intersections import query_intersection
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve, intersection_curve_operation
from anygeometry.nurbs_surface_intersection import (NurbsIntersectionCurve,
                                                    query_nurbs_surface_intersection)
from anygeometry.nurbs_surface_intersection._source import NurbsSurfaceIntersectionRefused
from anygeometry.predicates import IntersectionKind
from anygeometry.tolerance import TolerancePolicy

LENGTH = TolerancePolicy().length


def knots(degree, spans=1):
    return (0.,)*(degree+1)+tuple(i/spans for i in range(1, spans))+(1.,)*(degree+1)


def ruled(p, q, r, s):
    return NurbsSurface(1, 1, knots(1), knots(1), ((p, q), (r, s)))


def sheet(height, spans=1, skew=.3):
    n = 3+spans
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            s, t = i/(n-1), j/(n-1)
            row.append((4.*(s+skew*s*(1-s)*(.5+t)), 4.*(t+skew*t*(1-t)*s), height(s, t)))
        rows.append(tuple(row))
    return NurbsSurface(3, 3, knots(3, spans), knots(3, spans), tuple(rows))


def deck(x0):
    return NurbsSurface(1, 2, knots(1), knots(2),
                        tuple(((x, -7., 2.4), (x, 0., 2.8000000000000003), (x, 7., 2.4)) for x in (x0, 21.)))


def bow_through_deck():
    return bow_two_patch()[0], deck(14.)


def bow_deck_ending_inside():
    return bow_two_patch()[0], deck(15.5)


def bow_bulkhead():
    return bow_two_patch()[0], NurbsSurface(2, 1, knots(2), knots(1), (
        ((16.5, -1., -1.), (16.5, -1., 4.)), ((17.5, 3., -1.), (17.5, 3., 4.)), ((16.5, 7., -1.), (16.5, 7., 4.))))


def dome():
    return (sheet(lambda s, t: 32*s*(1-s)*t*(1-t)),
            ruled((-1., -1., .45), (-1., 5., .55), (5., -1., .6), (5., 5., .4)))


def sheet_quarter_pipe():
    w = math.sqrt(.5)
    ring = ((2.7, 2.), (2.7, 2.7), (2., 2.7))
    pipe = NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -3.), (x, y, 3.)) for x, y in ring),
                        ((1., 1.), (w, w), (1., 1.)))
    return sheet(lambda s, t: .5*(math.sin(3*s)+math.cos(2.5*t)-1), spans=3), pipe


def paraboloids():
    """The special scalar route: both surfaces share one affine projection."""
    square, k, out = (1., -1., 1.), knots(2), []
    for scale, offset in ((1., 0.), (2., -.25)):
        out.append(NurbsSurface(2, 2, k, k, tuple(tuple(
            (float(i-1), float(j-1), scale*(square[i]+square[j])+offset) for j in range(3)) for i in range(3))))
    return tuple(out)


def long_strip():
    """Neighbouring float64 parameters of the 3e8 m strip are more than the tolerance apart."""
    return (ruled((-1e8, 0., 0.), (-1e8, 1., 0.), (2e8, 0., 0.), (2e8, 1., 0.)),
            ruled((0., .25, -1.), (0., .25, 1.), (0., .75, -1.), (0., .75, 1.)))


def owner(first, second, index=0):
    result = query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy())
    return NurbsIntersectionCurve.from_result(result, index)


def context(first, second):
    return owner(first, second).prepare(first=first, second=second, tolerances=TolerancePolicy())


def face(model, surface):
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    vertices = [model.add_point(*map(float, surface.exact_point(*c))) for c in corners]
    return model.add_face([model.add_curve(vertices[i], vertices[(i+1) % 4], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (corners[i], corners[(i+1) % 4])))) for i in range(4)],
        surface=surface)


def public(first, second):
    model = GeometryModel()
    return query_intersection(model, face(model, first), face(model, second))


def squared_gap(surface, uv, point):
    return sum((Q(a)-Q(b))**2 for a, b in zip(surface.exact_point(*map(float, uv)), map(float, point)))


def assert_published(result, first, second, count=1):
    assert result.kind is IntersectionKind.CROSS, result.diagnostics
    assert len(result.components) == count
    for component in result.components:
        trace = component.curve_traces[0]
        certificate = component.certificate
        gap = Q(0)
        for point, a, b in zip(trace.points, component.first_parameter_path, component.second_parameter_path):
            gap = max(gap, squared_gap(first, a, point), squared_gap(second, b, point))
        assert gap <= Q(LENGTH)**2
        assert gap <= Q(certificate.max_residual)**2, 'the stated residual must cover both parameter pairs'
        assert certificate.max_residual <= LENGTH and component.max_residual == certificate.max_residual
        curve = component.analytic_curve
        stations = (0., .25, .5, .75, 1.) if curve.owner.closed else (0., .5, 1.)
        with intersection_curve_operation():
            boxes = [curve.bounds(t, t) for t in stations]
        width = max(sum((Q(h)-Q(l))**2 for l, h in zip(low.tolist(), high.tolist())) for low, high in boxes)
        assert width <= Q(certificate.max_enclosure_width)**2, 'the width must cover the whole point box'
        assert certificate.max_enclosure_width <= LENGTH


@pytest.mark.parametrize('pair', [bow_through_deck, bow_bulkhead, bow_deck_ending_inside, dome,
                                  sheet_quarter_pipe, paraboloids])
def test_public_query_publishes_points_and_parameters_within_tolerance(pair):
    first, second = pair()
    assert_published(public(first, second), first, second)


@pytest.mark.parametrize('pair', [bow_bulkhead, sheet_quarter_pipe, paraboloids])
def test_swapped_operands_publish_correct_numbers(pair):
    second, first = pair()
    assert_published(public(first, second), first, second)


@pytest.mark.parametrize('swap', [False, True])
def test_parameters_that_float64_cannot_place_are_refused(swap):
    first, second = long_strip()[::-1] if swap else long_strip()
    result = public(first, second)
    assert result.kind is IntersectionKind.UNCLASSIFIED and not result.components
    assert 'float64' in result.diagnostics[0]
    with pytest.raises(NurbsSurfaceIntersectionRefused, match='float64'):
        context(first, second).evaluate(Q(1, 2))


@pytest.mark.parametrize('pair', [bow_through_deck, paraboloids])
def test_a_point_does_not_depend_on_the_other_points_in_the_call(pair):
    first, second = pair()
    source = owner(first, second)

    def fresh():
        return source.prepare(first=first, second=second, tolerances=TolerancePolicy())

    def record(point):
        return (point.native_box, point.first_chart, point.second_chart, point.world_lo, point.world_hi,
                point.witness, point.world_diameter, point.bisections)

    n = int(fresh().domain[1])
    stations = tuple(Q(n)*t for t in (Q(0), Q(1, 7), Q(1, 2), Q(5, 6), Q(1)))
    single = {t: record(fresh().evaluate(t)) for t in stations}
    for order in (stations, stations[::-1], stations[2:]+stations[:2]):
        assert {t: record(p) for t, p in zip(order, fresh().evaluate_many(order))} == single
    # stations on ONE arc share its two end roots, so one request can leave them more refined for the next
    for start in (0, n-1):
        dense = tuple(start+Q(k, 4) for k in range(5))
        alone = [record(fresh().evaluate(t)) for t in dense]
        assert [record(p) for p in fresh().evaluate_many(dense)] == alone
        assert [record(p) for p in fresh().evaluate_many(dense[::-1])] == alone[::-1]


def test_single_point_boxes_reach_the_tolerance_and_pieces_still_contain_them():
    first, second = bow_bulkhead()
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    for t in (0., .5, 1.):
        low, high = curve.bounds(t, t)
        assert float(np.linalg.norm(high-low)) <= LENGTH
        a, b = curve.bounds(max(0., t-.125), min(1., t+.125))
        assert (a <= high).all() and (low <= b).all()
