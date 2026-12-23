"""Published numbers of the two-NURBS query: point, both (u, v), residual and enclosure width.

Every check here evaluates the ORIGINAL surfaces exactly at the published float64 numbers.  It never reads a
proof box to decide whether a published number is right.
"""
from dataclasses import replace
from fractions import Fraction as Q
import math
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel
from anygeometry.batch_intersections import IntersectionBatchPolicy, plan_intersections
from anygeometry.bow_example import bow_two_patch
from anygeometry.intersections import IntersectionQualificationPolicy, query_intersection
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve, intersection_curve_operation
from anygeometry.nurbs_surface_intersection import (NurbsIntersectionCurve,
                                                    query_nurbs_surface_intersection)
from anygeometry.nurbs_surface_intersection import _evaluate as evaluation, _generic_evaluate as engine
from anygeometry.nurbs_surface_intersection._source import (Limits, NurbsSurfaceIntersectionCancelled,
                                                            NurbsSurfaceIntersectionRefused)
from anygeometry.nurbs_surface_intersection._structural_evaluate import _evaluate_validated_structural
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


def paraboloids(drop=.25):
    """The special scalar route: both surfaces share one affine projection."""
    square, k, out = (1., -1., 1.), knots(2), []
    for scale, offset in ((1., 0.), (2., -drop)):
        out.append(NurbsSurface(2, 2, k, k, tuple(tuple(
            (float(i-1), float(j-1), scale*(square[i]+square[j])+offset) for j in range(3)) for i in range(3))))
    return tuple(out)


def irrational_circle():
    """A scalar-route circle of radius sqrt(.3): its section roots need refinement."""
    return paraboloids(.3)


def long_strip(start=-1e8, end=2e8):
    """Neighbouring float64 parameters of the 3e8 m strip are more than the tolerance apart."""
    return (ruled((start, 0., 0.), (start, 1., 0.), (end, 0., 0.), (end, 1., 0.)),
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
        curve = component.analytic_curve
        stations = (0., .25, .5, .75, 1.) if curve.owner.closed else (0., .5, 1.)
        with intersection_curve_operation():
            boxes = [curve.bounds(t, t) for t in stations]
        gap = corner = Q(0)
        for point, a, b, (low, high) in zip(trace.points, component.first_parameter_path,
                                            component.second_parameter_path, boxes, strict=True):
            places = [tuple(map(Q, map(float, point))), first.exact_point(*a), second.exact_point(*b)]
            gap = max(gap, *(sum((x-y)**2 for x, y in zip(p, q)) for p in places for q in places))
            corner = max(corner, *(sum(max(abs(Q(l)-x), abs(Q(h)-x))**2 for l, h, x in zip(
                low.tolist(), high.tolist(), p)) for p in places))
        assert gap <= Q(LENGTH)**2, 'the point and both surface points must agree'
        assert max(gap, corner) <= Q(certificate.max_residual)**2, 'the stated residual must cover all of them'
        assert certificate.max_residual <= LENGTH and component.max_residual == certificate.max_residual
        width = max(sum((Q(h)-Q(l))**2 for l, h in zip(low.tolist(), high.tolist())) for low, high in boxes)
        assert width <= Q(certificate.max_enclosure_width)**2, 'the width must cover the whole point box'
        assert certificate.max_enclosure_width <= LENGTH
    assert result.certificate.max_enclosure_width == max(c.certificate.max_enclosure_width for c in result.components)
    assert result.certificate.max_residual == max(c.max_residual for c in result.components)


@pytest.mark.parametrize('pair', [bow_through_deck, bow_bulkhead, bow_deck_ending_inside, dome,
                                  sheet_quarter_pipe, paraboloids, irrational_circle])
def test_public_query_publishes_points_and_parameters_within_tolerance(pair):
    first, second = pair()
    assert_published(public(first, second), first, second)


@pytest.mark.parametrize('pair', [bow_bulkhead, sheet_quarter_pipe, irrational_circle])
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


@pytest.mark.parametrize('start, end', [
    (-9007199.2547, 18014398.5094),      # the exact gap is just below the tolerance, its rounded bound just above
    (-1e7, 2e7)])                        # the middle of the box misses, the float64 number next to it does not
def test_parameters_that_float64_can_place_are_not_refused(start, end):
    first, second = long_strip(start, end)
    assert_published(public(first, second), first, second)


def test_an_exact_station_is_not_rounded_before_use():
    first = ruled((-1., -137500000., 0.), (-1., 462500000., 0.), (1., -137500000., 0.), (1., 462500000., 0.))
    second = ruled((0., -1e8, -1.), (0., -1e8, 1.), (0., 2e8, -1.), (0., 2e8, 1.))
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    for t in (Q(1, 3), Decimal('0.333333333333333333333333333333')):
        for method in ('evaluate', 'chart'):
            outcome = []
            for shape, station in ((curve, t), (curve.subcurve(t, 1), 0)):
                try:
                    outcome.append(getattr(shape, method)(station).tolist())
                except NurbsSurfaceIntersectionRefused:
                    outcome.append('refused')
            assert outcome[0] == outcome[1]
    t = Q(1, 3)
    first, second = bow_bulkhead()
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    piece = curve.subcurve(t, 1)
    with intersection_curve_operation():
        for shape in (curve, curve.for_support(second)):
            part = shape.subcurve(t, 1)
            for method in ('evaluate', 'chart'):
                assert np.allclose(getattr(shape, method)(t), getattr(part, method)(0), rtol=1e-13, atol=0)
        assert curve.evaluate([[t, .5]]).shape == (1, 2, 3) and curve.evaluate(np.float64(.5)).shape == (3,)


@pytest.mark.parametrize('pair', [irrational_circle, bow_bulkhead])
def test_a_rational_station_agrees_with_its_rounded_value_on_ordinary_geometry(pair):
    """Rounding 1/3 moves the point by about 1e-16 of the curve's length, so only last digits may differ."""
    first, second = pair()
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    with intersection_curve_operation():
        for t in (Q(1, 3), Q(2, 3), Q(5, 7)):
            for shape in (curve, curve.for_support(second)):
                assert np.abs(shape.evaluate(t)-shape.evaluate(float(t))).max() <= 1e-14
                assert np.abs(shape.chart(t)-shape.chart(float(t))).max() <= 1e-14


@pytest.mark.parametrize('size, must_answer', [(1., False), (.5, True)])
def test_a_rational_station_far_from_the_origin(size, must_answer):
    """At 5e6 m neighbouring float64 numbers are 0.93e-9 apart: refusing is right, a wrong number is not."""
    first = ruled(*((0., y*size, z) for y in (4150000., 6700001.) for z in (-1., 1.)))
    second = ruled(*((x, y*size, 0.) for x in (-1., 1.) for y in (-25600002.5, 6800000.5)))
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    try:
        point = curve.evaluate(Q(1, 3)).tolist()
    except NurbsSurfaceIntersectionRefused as error:
        assert not must_answer and 'float64' in str(error)
        return
    low, high = curve.bounds(Q(1, 3), Q(1, 3))
    places = [tuple(map(Q, point))]+[surface.exact_point(*map(float, curve.for_support(surface).chart(Q(1, 3))))
                                     for surface in (first, second)]
    for place in places:
        assert sum(max(abs(Q(l)-x), abs(Q(h)-x))**2 for l, h, x in zip(low.tolist(), high.tolist(), place)) <= Q(LENGTH)**2


def test_both_surface_points_must_agree_with_each_other():
    """Each lies within 1e-9 of the published point here, but they are 1.02e-9 apart."""
    first = ruled((0., 4150000., -1.), (0., 4150000., 1.), (0., 6700000.000000001, -1.), (0., 6700000.000000001, 1.))
    second = ruled((-1., -25600000.5, 0.), (-1., 6800000.5, 0.), (1., -25600000.5, 0.), (1., 6800000.5, 0.))
    result = public(first, second)
    if result.kind is IntersectionKind.CROSS:
        assert_published(result, first, second)
    else:
        assert 'float64' in result.diagnostics[0]


def test_a_station_and_the_start_of_the_piece_from_there_are_the_same_request():
    """Both answer the same, or both refuse as here, whatever the rounded station does."""
    first = ruled((0., -3e6, -1.), (0., -3e6, 1.), (0., 9e6, -1.), (0., 9e6, 1.))
    second = ruled((-1., -25600002.5, 0.), (-1., 6800000.5, 0.), (1., -25600002.5, 0.), (1., 6800000.5, 0.))
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    outcome = []
    for shape, t in ((curve, Q(2, 3)), (curve.subcurve(Q(2, 3), 1), 0)):
        try:
            outcome.append(shape.evaluate(t).tolist())
        except NurbsSurfaceIntersectionRefused:
            outcome.append('refused')
    assert outcome[0] == outcome[1]


def test_an_exact_station_answers_where_the_rounded_one_does_not():
    first = ruled(*((0., y, z) for y in (10000000., 10000004.) for z in (-1., 1.)))
    second = ruled(*((x, y, 0.) for x in (-1., 1.) for y in (9999998., 10000006.)))
    curve = NurbsSurfaceIntersectionCurve(owner(first, second)).subcurve(0, Q(3, 4))
    with pytest.raises(NurbsSurfaceIntersectionRefused):
        curve.evaluate(1/3)
    assert curve.evaluate(Q(1, 3)).tolist() == [0., 10000001., 0.]
    assert curve.evaluate([Q(1, 3), 0, Q(1, 3)]).tolist()[::2] == [[0., 10000001., 0.]]*2
    assert curve.for_support(first).chart(Q(1, 3)).tolist() == [.25, .5]


@pytest.mark.parametrize('station', [Q(1, 3), .25])
def test_the_last_check_comes_after_every_record_is_made(station, monkeypatch):
    first, second = long_strip(-1., 1.)
    made, at_check, stop = [0], [], [None]

    class Counted(evaluation.ArcEvaluation):
        def __init__(self, *args):
            made[0] += 1
            super().__init__(*args)

    def check():
        at_check.append(made[0])
        return stop[0] is not None and len(at_check) >= stop[0]
    shape = owner(first, second).prepare(first=first, second=second, tolerances=TolerancePolicy(),
                                         cancellation_check=check).shape()
    shape.evaluate((station,))
    monkeypatch.setattr(evaluation, 'ArcEvaluation', Counted)
    for ask in (shape.evaluate, lambda t: shape.chart_many(first, t)):
        made[0], stop[0] = 0, None
        at_check.clear()
        ask((station,)*50)                                      # cached: only records are made
        assert made[0] == 50 and at_check[-1] == 50
        for stop[0] in (1, len(at_check)//2, len(at_check)):
            at_check.clear()
            with pytest.raises(NurbsSurfaceIntersectionCancelled):
                ask((station,)*50)


def test_a_callback_cannot_switch_the_chart_to_the_other_support():
    first, second = long_strip(-1., 1.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    armed = []

    def check():
        if armed:
            armed[0] -= 1
            if armed[0] == 0:
                object.__setattr__(curve, 'chart_support', 1)
        return False
    with intersection_curve_operation(check):
        expected = curve.chart(.25).tolist()
        for countdown in (1, 2, 3):
            object.__setattr__(curve, 'chart_support', 0)
            armed[:] = [countdown]
            assert curve.chart(.25).tolist() == expected
            armed.clear()


@pytest.mark.parametrize('method', ['evaluate', 'chart_many'])
def test_the_prepared_shape_reads_each_station_before_the_check_that_follows(method):
    first, second = long_strip(-1., 1.)
    numerator, count, changed = [1], [None], None

    class Station:
        def as_integer_ratio(self):
            return numerator[0], 4

    def check():
        if count[0] is not None:
            count[0] += 1
            numerator[0] = 3 if count[0] == changed else 1
        return False
    shape = owner(first, second).prepare(first=first, second=second, tolerances=TolerancePolicy(),
                                         cancellation_check=check).shape()

    def ask(t):
        return shape.evaluate(t) if method == 'evaluate' else shape.chart_many(first, t)
    expected = ask([.25])
    for changed in (1, 2, 3) if method == 'evaluate' else (2, 3):   # chart_many selects its support at check 1
        count[0] = 0
        assert ask([Station()]) == expected
        count[0], numerator[0] = None, 1


@pytest.mark.parametrize('method', ['evaluate', 'chart'])
def test_a_callback_cannot_change_the_requested_station(method):
    """The caller's array is read before the caller's check runs."""
    first, second = long_strip(-1., 1.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    ask = getattr(curve, method)
    stations = np.array([Q(1, 4)], dtype=object)
    count, changed = [None], None

    def check():
        if count[0] is not None:
            count[0] += 1
            stations[0] = Q(3, 4) if count[0] == changed else Q(1, 4)
        return False
    with intersection_curve_operation(check):
        expected = ask([.25]).tolist()
        for changed in (1, 2, 3):
            count[0] = 0
            assert ask(stations).tolist() == expected
            count[0], stations[0] = None, Q(1, 4)


def test_rational_stations_are_evaluated_in_one_batch():
    first, second = bow_bulkhead()
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    calls = []
    run = engine._evaluate_validated_generic

    def count(*args, **kwargs):
        calls.append(len(args[1]))
        return run(*args, **kwargs)
    with pytest.MonkeyPatch.context() as patch, intersection_curve_operation():
        patch.setattr(engine, '_evaluate_validated_generic', count)
        curve.bounds(0, 1)                     # prepares the shared context with the counting engine
        calls.clear()
        curve.evaluate(tuple(Q(i, 11) for i in range(1, 11)))
    assert calls == [10]


def test_advisory_derivatives_do_not_need_representable_parameters():
    first = ruled((-1e8, 0., 0.), (-112500000., 1., 0.), (1e8, 0., 0.), (87500000., 1., 0.))
    second = long_strip()[1]
    curve = NurbsSurfaceIntersectionCurve(owner(first, second)).for_support(first)
    with pytest.raises(NurbsSurfaceIntersectionRefused, match='float64'):
        curve.evaluate(.1)
    assert np.allclose(curve.chart_derivative_witness(.1), curve.chart_derivative(.1), rtol=1e-9)


def test_planning_an_ordinary_imprint_needs_no_more_checks_than_main():
    """Main needs 5041 checks here."""
    first, second = irrational_circle()
    model = GeometryModel()
    faces = [face(model, first), face(model, second)]
    plan_intersections(model, faces, policy=IntersectionBatchPolicy(max_predicates=5050))


def test_a_single_point_box_does_not_depend_on_representable_parameters():
    """Scaled up, float64 (u, v) cannot place the point, but its world box can still be certified."""
    first, second = (NurbsSurface(s.degree_u, s.degree_v, s.knots_u, s.knots_v, tuple(tuple(
        tuple((v-c)*2.**24 for v, c in zip(point, (16.75, .25, .25))) for point in row) for row in s.controls),
        s.weights) for s in bow_bulkhead())
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    # The bulkhead is x = 16.5+2v(1-v) with y = 8v-1, here shifted and scaled exactly.
    scale = Q(2)**24

    def off_bulkhead(x, y):
        v = (y/scale+Q(1, 4)+1)/8
        return x-scale*(Q(33, 2)+2*v*(1-v)-Q(67, 4))

    def off_bow(x, y, z, start):
        """Height above the bow at the same (x, y), by Newton's method in rational arithmetic."""
        net, uv, h = first.exact_net(), [Q(t) for t in start], Q(1, 10**12)
        for _ in range(6):
            here = first.exact_point(*uv, net)
            du = [(a-b)/h for a, b in zip(first.exact_point(uv[0]+h, uv[1], net), here)]
            dv = [(a-b)/h for a, b in zip(first.exact_point(uv[0], uv[1]+h, net), here)]
            ex, ey, det = x-here[0], y-here[1], du[0]*dv[1]-du[1]*dv[0]
            uv = [(uv[0]+(ex*dv[1]-ey*dv[0])/det).limit_denominator(10**30),
                  (uv[1]+(du[0]*ey-du[1]*ex)/det).limit_denominator(10**30)]
        return z-first.exact_point(*uv, net)[2]

    def holds_a_true_point(low, high):
        middle = [(a+b)/2 for a, b in zip(low, high)]
        off = max(abs(off_bulkhead(*middle[:2])), abs(off_bow(*middle, truth.first_parameters)))
        return off < Q(LENGTH)/8
    small = owner(*bow_bulkhead())
    assert len(small.segments) == len(curve.owner.segments)
    truth = small.prepare(first=bow_bulkhead()[0], second=bow_bulkhead()[1], tolerances=TolerancePolicy(length=1e-12)
                          ).evaluate(Q(len(small.segments), 10))
    with intersection_curve_operation():
        for shape, t in ((curve, Q(1, 10)), (curve.subcurve(Q(1, 2), 0), Q(4, 5))):
            low, high = shape.bounds(t, t)
            low, high = [Q(x) for x in low.tolist()], [Q(x) for x in high.tolist()]
            assert holds_a_true_point(low, high)
            for axis in range(3):                            # the check notices one tolerance along each axis
                for step in (Q(LENGTH), -Q(LENGTH)):
                    assert not holds_a_true_point(*([x+step*(k == axis) for k, x in enumerate(box)]
                                                    for box in (low, high)))
            # Along the curve: the same station of the unscaled pair, enclosed separately, must overlap.
            for l, h, a, b, c in zip(low, high, truth.world_lo, truth.world_hi, (16.75, .25, .25)):
                assert l <= (Q(b)-Q(c))*scale and (Q(a)-Q(c))*scale <= h
            assert sum((h-l)**2 for l, h in zip(low, high)) <= Q(LENGTH)**2
            with pytest.raises(NurbsSurfaceIntersectionRefused, match='float64'):
                shape.evaluate(t)


def test_an_oversized_batch_or_a_huge_exponent_costs_little():
    first, second = long_strip(-1., 1.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second), qualification_values=(('max_trace_segments', 1),))
    converted = []

    class Counting(Decimal):
        def as_integer_ratio(self):
            converted.append(self)
            return super().as_integer_ratio()
    for ask in (curve.evaluate, curve.chart):
        for stations in ([Counting('.5')]*256, np.broadcast_to(.25, (100000,))):
            converted.clear()
            with pytest.raises(NurbsSurfaceIntersectionRefused, match='batch'):
                ask(stations)
            assert len(converted) <= 2
        converted.clear()
        for huge, same in (('1e-500000', 0.), ('0.25'+'0'*5000, .25)):
            assert ask(Counting(huge)).tolist() == ask(same).tolist() and not converted
        assert ask(Q(10**5000, 4*10**5000+1)).tolist() == ask(.25).tolist()
        with pytest.raises(OverflowError):
            ask(Counting('1e500000'))
        assert not converted


@pytest.mark.parametrize('method', ['evaluate', 'chart'])
def test_a_large_broadcast_is_not_expanded_before_the_first_check(method):
    import tracemalloc
    first, second = long_strip(-1., 1.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second), qualification_values=(('max_trace_segments', 1),))
    peak, armed = [], []

    def check():
        if armed and not peak:
            peak.append(tracemalloc.get_traced_memory()[1])
        return False
    with intersection_curve_operation(check):
        getattr(curve, method)(.25)
        broadcast = [np.broadcast_to(np.array([0, 1], dtype=kind), (500000, 2)) for kind in (float, int, object)]
        for stations in (*broadcast, memoryview(broadcast[0])):
            peak.clear()
            armed[:] = [1]
            tracemalloc.start()
            try:
                with pytest.raises(NurbsSurfaceIntersectionRefused, match='batch'):
                    getattr(curve, method)(stations)
            finally:
                tracemalloc.stop()
                armed.clear()
            assert peak and peak[0] < 200000


@pytest.mark.parametrize('method', ['evaluate', 'chart'])
def test_a_conversion_cannot_change_the_other_requested_stations(method):
    """The stations are read once: a value whose conversion rewrites the list has no effect on this request."""
    first, second = long_strip(-1., 1.)
    ask = getattr(NurbsSurfaceIntersectionCurve(owner(first, second)), method)
    expected = ask([.25, .75, .5]).tolist()

    class Half:
        def __float__(self):
            stations[:2] = stations[1::-1]
            box[()] = .75
            return .5
    for first_station in (.25, np.array(.25)):
        box = first_station if isinstance(first_station, np.ndarray) else np.array(0.)
        stations = [first_station, Q(3, 4), Half()]
        assert ask(stations).tolist() == expected
    stations = np.array([.25, Q(3, 4), Half()], dtype=object)
    assert ask(stations).tolist() == expected


@pytest.mark.parametrize('method', ['evaluate', 'chart'])
def test_insignificant_digits_do_not_change_the_answer(method):
    """The curve is 2e8 m long: this station is 2e-9 m from the middle, and float64 has nothing between."""
    first = ruled((-1., -2e8, 0.), (-1., 2e8, 0.), (1., -2e8, 0.), (1., 2e8, 0.))
    second = ruled((0., -1e8, -1.), (0., -1e8, 1.), (0., 1e8, -1.), (0., 1e8, 1.))
    ask = getattr(NurbsSurfaceIntersectionCurve(owner(first, second)), method)
    text = '0.50000000000000001'
    for station in (Decimal(text), Decimal(text+'0'*384), Decimal(text+'0'*5000), Decimal(text+'0'*5000+'1'),
                    Q(Decimal(text)), Q(Decimal(text))+Q(1, 2**5000)):
        with pytest.raises(NurbsSurfaceIntersectionRefused):
            ask(station)
    assert ask(Decimal('.5'+'0'*5000)).tolist() == ask(.5).tolist()


@pytest.mark.parametrize('method', ['evaluate', 'chart'])
@pytest.mark.parametrize('kind', [list, tuple, np.array])
def test_two_exact_stations_with_one_float64_are_never_exchanged(method, kind):
    first = ruled((-1., -2.5e7, 0.), (-1., 2.5e7, 0.), (1., -2.5e7, 0.), (1., 2.5e7, 0.))
    second = ruled((0., -1.25e7, -1.), (0., -1.25e7, 1.), (0., 1.25e7, -1.), (0., 1.25e7, 1.))
    ask = getattr(NurbsSurfaceIntersectionCurve(owner(first, second)), method)
    t, u = Decimal('0.50000000000000003'), Decimal('0.499999999999999975')
    assert float(t) == float(u) == .5
    change = None

    class Half:
        def __float__(self):
            change()
            return .5

    def fill(target):
        target[0], target[1], target[2] = t, u, Half()
        return target

    def swap():
        stations[0], stations[1] = u, t
    expected = ask([t, u, .5]).tolist()
    if method == 'evaluate':
        assert expected[0][1] > 0 > expected[1][1]
    if kind is list:
        for change in (swap, lambda: stations.append(.75), lambda: stations.clear(), lambda: stations.reverse()):
            stations = fill([None]*3)
            assert ask(stations).tolist() == expected
    elif kind is tuple:
        stations = fill([None]*3)
        change = swap
        assert ask((stations,)).tolist() == [expected]             # the changing list inside a tuple
    else:
        change = swap
        stations = fill(np.empty(3, dtype=object))
        assert ask(stations).tolist() == expected


def test_numpy_decides_what_a_station_is_and_which_float64_it_has():
    """Masked values, units and odd containers: exactly the answer or refusal of a float64 conversion."""
    first, second = long_strip(-1., 1.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))

    class Percent(np.ndarray):
        def __float__(self):
            return float(self.view(np.ndarray))/100

    class OtherFloat(Q):
        def __float__(self):
            return .75

    class FloatOnly:
        def __array__(self, dtype=None, copy=None):
            if dtype != float:
                raise TypeError('float64 only')
            return np.array([.25, .5])
    masked = np.ma.array([.25, .5], mask=[False, True])
    own = [.5]
    own.append(own)
    for stations in (list(masked), (np.ma.masked,), [np.ma.array(.25, mask=True)], np.array([.25, None], dtype=object),
                     [np.ma.array(Q(1, 4), mask=True, dtype=object)], [own, own], [[.25], [.5, 1.]]):
        with pytest.raises((ValueError, TypeError)) as raised:
            np.asarray(stations, dtype=float)
            Q(float(np.asarray(stations, dtype=float).reshape(-1)[-1]))           # NaN has no exact value
        with pytest.raises(raised.type):
            curve.evaluate(stations)
    for stations in ([np.array(50.).view(Percent)], [OtherFloat(1, 4)], FloatOnly(), [FloatOnly()], masked,
                     [np.array([0, 1], dtype='m8[s]')], [np.array([(.25,), (.5,)], dtype=[('a', float)])]):
        floats = np.asarray(stations, dtype=float)
        assert np.array_equal(curve.evaluate(stations), curve.evaluate(floats))


def test_exact_stations_keep_their_place_in_every_container():
    """Between neighbours that must not move them; a float64 reading would be answered instead of refused."""
    from collections import deque
    first = ruled((-1., -2e8, 0.), (-1., 2e8, 0.), (1., -2e8, 0.), (1., 2e8, 0.))
    second = ruled((0., -1e8, -1.), (0., -1e8, 1.), (0., 1e8, -1.), (0., 1e8, 1.))
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    fine, middle = Decimal('0.50000000000000001'), Decimal('.5')

    def boxed(value):
        box = np.empty((), dtype=object)
        box[()] = value
        return box

    def fill(value):
        cells = np.empty((2, 2), dtype=object)
        cells[:] = [[0, 1], [.5, value]]
        return cells
    for wrap in (lambda x: x, lambda x: [x], lambda x: (0, x), lambda x: [range(2), [.5, x]], lambda x: deque([1, x]),
                 lambda x: [np.array([0., 1.]), (.5, x)], boxed, lambda x: [boxed(x)], fill, lambda x: [fill(x)],
                 lambda x: fill(x).T, lambda x: [[[1], [0]], [[x], [1]]]):
        assert np.array_equal(curve.evaluate(wrap(middle)), curve.evaluate(wrap(.5)))
        for station in (fine, Q(fine)):
            with pytest.raises(NurbsSurfaceIntersectionRefused, match='float64'):
                curve.evaluate(wrap(station))


def test_a_long_station_is_used_to_400_digits():
    first, second = long_strip(-1., 1.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    ask = curve.evaluate
    for tail in (1, 390):                            # just outside the curve, seen only with every digit
        with pytest.raises(GeometryError):
            ask(Decimal('1.'+'0'*tail+'1'))
        with pytest.raises(GeometryError):
            ask(1+Q(1, 10**tail))
    assert ask(Decimal('1.'+'0'*500+'1')).tolist() == ask(1.).tolist() == ask(1+Q(1, 10**2000)).tolist()


@pytest.mark.parametrize('method', ['evaluate', 'chart'])
def test_the_shape_is_read_with_the_stations(method):
    first, second = long_strip(-1., 1.)
    ask = getattr(NurbsSurfaceIntersectionCurve(owner(first, second)), method)
    expected = ask([.25, .5, .75])

    class Half:
        def __float__(self):
            stations.shape = (1, 3)
            return .5
    stations = np.empty(3, dtype=object)
    stations[:] = [.25, Half(), Q(3, 4)]
    assert np.array_equal(ask(stations), expected)


def test_every_interface_accepts_the_kinds_of_station_it_always_did():
    """The curve reads what float64 can be made from; the prepared shape, bounds and pieces read what Fraction can."""
    first, second = long_strip(-1., 1.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))

    class Floats:
        def __float__(self):
            return .25
    quarter = (.25, Q(1, 4), Decimal('.25'), '.25', np.float32(.25), np.longdouble(.25), Q(np.int64(1), np.int64(4)))
    numpy_only = (np.array(.25), np.array(Q(1, 4), dtype=object), Floats(), b'.25')
    refused = (None, float('nan'), float('inf'), Decimal('NaN'), 'x', 2., -1e-300, object())
    with intersection_curve_operation():
        shape = curve._shape()
        arrays = (curve.evaluate, curve.chart)
        exact = (lambda t: curve.bounds(t, t), lambda t: curve.subcurve(t, 1).domain, lambda t: curve.chart_box(t, t),
                 shape.evaluate, lambda t: shape.chart(first, t), shape.derivative)
        for ask in (*arrays, *exact):
            expected = np.asarray(ask(.25), dtype=float).tolist()
            for t in quarter:
                assert np.asarray(ask(t), dtype=float).tolist() == expected
            for t in refused:
                with pytest.raises((ValueError, TypeError, OverflowError)):
                    ask(t)
        for ask in arrays:
            one, half = ask(.25).tolist(), ask(.5).tolist()
            for t in numpy_only:
                assert ask(t).tolist() == one
            assert ask([np.array(.25), np.array(Q(1, 2), dtype=object)]).tolist() == [one, half]
            assert ask([[.25, .5]]).tolist() == [[one, half]] and ask([]).shape[0] == 0
        for ask in exact:
            for t in (np.array(.25), Floats(), b'.25'):
                with pytest.raises(TypeError):
                    ask(t)
        assert (curve.evaluate(Q(1, 3)) == shape.evaluate(Q(1, 3))).all()
        beyond = Decimal('1.00000000000000000001')                    # rounds to 1., but is not on the curve
        for ask in (*arrays, *exact):
            with pytest.raises(GeometryError):
                ask(beyond)


@pytest.mark.parametrize('limit', [4, 32, None])
def test_a_small_work_limit_still_answers(limit):
    """The nearest float64 numbers are tried before more work is spent."""
    first, second = long_strip(-6e6, 12e6)
    model = GeometryModel()
    policy = IntersectionQualificationPolicy()
    result = query_intersection(model, face(model, first), face(model, second),
                                qualification=policy if limit is None else replace(policy, max_boxes_per_pair=limit))
    assert result.kind is IntersectionKind.CROSS, result.diagnostics


@pytest.mark.parametrize('end', [12e6, 2e7])
def test_a_batch_under_a_small_work_limit_publishes_qualified_parameters(end):
    first, second = long_strip(-end/2, end)
    prepared = owner(first, second).prepare(first=first, second=second, tolerances=TolerancePolicy(),
                                            qualification=SimpleNamespace(max_boxes_per_pair=32))
    points = prepared.evaluate_many(tuple(Q(k, 16) for k in range(17)))
    assert len(points) == 17
    for p in points:
        for surface, name in ((first, 'first'), (second, 'second')):
            middle = tuple((a+b)/2 for a, b in getattr(p, name+'_chart'))        # what main published
            assert squared_gap(surface, getattr(p, name+'_parameters', middle), p.witness) <= Q(LENGTH)**2


def test_a_strict_curve_fit_policy_does_not_move_a_point():
    first, second = bow_through_deck()
    source = owner(first, second)
    points = [source.prepare(first=first, second=second, tolerances=policy).evaluate(6) for policy in (
        TolerancePolicy(), TolerancePolicy(curve_fit_residual=1.5e-11, relative_length=1e-16))]
    assert (points[0].witness, points[0].world_lo) == (points[1].witness, points[1].world_lo)


@pytest.mark.parametrize('ask', [lambda c, t: c.evaluate(t), lambda c, t: c._world_bounds(t, t)])
def test_a_refusal_raised_by_the_caller_is_never_swallowed(ask):
    """The caller's check may raise the same exception type as the engine, at any of its calls."""
    first, second = bow_bulkhead()
    armed, refusal = [], NurbsSurfaceIntersectionRefused('external work budget exhausted')

    def check():
        if armed:
            armed[0] -= 1
            if armed[0] == 0:
                raise refusal
        return False
    source, seen = owner(first, second), 0
    for countdown in range(1, 200, 5):          # the point behind a single-point box is asked at checks 22 to 43
        armed.clear()
        prepared = source.prepare(first=first, second=second, tolerances=TolerancePolicy(),
                                                cancellation_check=check)
        armed.append(countdown)
        try:
            ask(prepared, Q(1))
        except NurbsSurfaceIntersectionRefused as error:
            assert error is refusal
            seen += 1
        else:
            assert armed[0] > 0, 'the refusal was swallowed'
            break                                # the operation finished before the check refused
    assert 4 < seen < 40


def test_boxes_contain_the_known_true_point():
    """The intersection is the line x = z = 0, y = 1/4 + t/2, so the true point is known exactly."""
    first, second = long_strip(-1., 2.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    a, b = (Q(1, 4), Q(3, 4)) if curve.evaluate(0)[1] < .5 else (Q(3, 4), Q(1, 4))
    assert len(curve.owner.segments) == 1            # so the station is linear along the line
    with intersection_curve_operation():
        for t in (Q(0), Q(1, 3), Q(1, 2), Q(1)):
            true = (Q(0), a+(b-a)*t, Q(0))
            for low, high in (curve.bounds(t, t), curve.bounds(max(Q(0), t-Q(1, 16)), min(Q(1), t+Q(1, 16)))):
                assert all(Q(l) <= x <= Q(h) for l, x, h in zip(low.tolist(), true, high.tolist()))
            low, high = curve.bounds(t, t)                   # and a box one tolerance along the curve would not
            assert not Q(low[1])+Q(LENGTH) <= true[1] <= Q(high[1])+Q(LENGTH)


@pytest.mark.parametrize('pair', [bow_through_deck, irrational_circle])
def test_a_point_does_not_depend_on_the_other_points_in_the_call(pair):
    first, second = pair()
    source = owner(first, second)

    def fresh():
        return source.prepare(first=first, second=second, tolerances=TolerancePolicy())

    def record(point):
        # the parameters are published from these boxes; their own fields are compared where they exist
        return (point.native_box, point.first_chart, point.second_chart, point.world_lo, point.world_hi,
                point.witness, point.world_diameter, getattr(point, 'first_parameters', None),
                getattr(point, 'second_parameters', None))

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


def test_scalar_points_with_wide_root_intervals_do_not_depend_on_each_other():
    """The engine isolates scalar roots so tightly that refinement is rare; widen them to exercise it."""
    first, second = irrational_circle()
    result = query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy())
    wide = Q(1, 10**5)
    roots = tuple(r if r.lo == r.hi else replace(r, lo=max(r.edge[0], r.lo-wide), hi=min(r.edge[1], r.hi+wide))
                  for r in result.roots)
    result = replace(result, roots=roots)

    def evaluate(stations):
        return [(p.first_chart, p.second_chart, p.witness, p.world_lo, p.world_hi, p.bisections)
                for p in _evaluate_validated_structural(
                    result, [(0, 0, t) for t in stations], tolerances=TolerancePolicy(), limits=Limits.read(None),
                    tick=lambda: None, live=lambda: None, started=0.,
                    source_a=result.first_source, source_b=result.second_source)]

    stations = tuple(Q(k, 4) for k in range(5))
    alone = [evaluate((t,))[0] for t in stations]
    assert all(row[-1] for row in alone[1:-1]), 'the fixture must need refinement'
    assert evaluate(stations) == alone
    assert evaluate(stations[::-1]) == alone[::-1]


@pytest.mark.parametrize('pair, domain', [(bow_bulkhead, None), (bow_bulkhead, (Q(6, 7), Q(1, 7))),
                                          (irrational_circle, None)])
def test_single_point_boxes_reach_the_tolerance_at_joints_seams_and_reversed_pieces(pair, domain):
    first, second = pair()
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    if domain is not None:
        curve = curve.subcurve(*domain)
    a, b = curve.domain
    n = len(curve.owner.segments)
    joints = [t for t in ((Q(k, n)-a)/(b-a) for k in range(n+1)) if 0 <= t <= 1]        # exact arc joints
    stations = (Q(0), Q(1, 2), Q(1), *joints[:3], *joints[-2:])
    with intersection_curve_operation():
        for t, point in zip(stations, curve.evaluate(stations)):
            low, high = curve.bounds(t, t)
            assert float(np.linalg.norm(high-low)) <= LENGTH
            # The box holds the one true point; the published point is within one tolerance of it.
            assert (low-LENGTH <= point).all() and (point <= high+LENGTH).all()
            # A longer piece is enclosed independently. Both hold the true point, so they must overlap.
            lower, upper = curve.bounds(max(Q(0), t-Q(1, 16)), min(Q(1), t+Q(1, 16)))
            assert (lower <= high).all() and (low <= upper).all()
        if curve.owner.closed:
            assert np.linalg.norm(curve.evaluate(0.)-curve.evaluate(1.)) <= LENGTH
