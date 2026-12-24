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
from anygeometry.nurbs_surface_intersection import _generic_evaluate as engine
from anygeometry.nurbs_surface_intersection._source import Limits, NurbsSurfaceIntersectionRefused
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


def bow_half_deck():
    """Its aft edge and its centre edge meet the bow's own edges: the curve ends on two edges at both ends."""
    return bow_two_patch()[0], NurbsSurface(1, 2, knots(1), knots(2), tuple(
        ((x, 0., 2.6), (x, 3.5, 2.6), (x, 7., 2.4)) for x in (15., 21.)))


def bow_full_deck():
    """The deck has a knot line in the centre plane, where the bow ends."""
    return bow_two_patch()[0], NurbsSurface(1, 2, knots(1), (0., 0., 0., .5, 1., 1., 1.), tuple(
        ((x, -7., 2.4), (x, -3.5, 2.6), (x, 3.5, 2.6), (x, 7., 2.4)) for x in (15., 21.)))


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


@pytest.mark.parametrize('pair', [bow_through_deck, bow_bulkhead, bow_deck_ending_inside, bow_half_deck,
                                  bow_full_deck, dome, sheet_quarter_pipe, paraboloids, irrational_circle])
def test_public_query_publishes_points_and_parameters_within_tolerance(pair):
    first, second = pair()
    assert_published(public(first, second), first, second)


@pytest.mark.parametrize('pair', [bow_bulkhead, bow_half_deck, bow_full_deck, sheet_quarter_pipe, irrational_circle])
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


def prepared_shape(first, second):
    return context(first, second).shape()


def test_a_saved_curve_reads_float64_stations_and_its_prepared_shape_exact_ones():
    first = ruled((-1., -137500000., 0.), (-1., 462500000., 0.), (1., -137500000., 0.), (1., 462500000., 0.))
    second = ruled((0., -1e8, -1.), (0., -1e8, 1.), (0., 2e8, -1.), (0., 2e8, 1.))
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    for t in (Q(1, 3), Decimal('0.333333333333333333333333333333')):
        for ask in (curve.evaluate, curve.chart):
            assert ask(t).tolist() == ask(float(t)).tolist() == ask([[t, .5]]).tolist()[0][0]
        shape = prepared_shape(first, second)
        outcome = []
        for piece, station in ((shape, t), (shape.subcurve(t, 1), 0)):
            try:
                outcome.append(piece.evaluate([station]))
            except NurbsSurfaceIntersectionRefused:
                outcome.append('refused')
        assert outcome[0] == outcome[1]
    # Here the exact station answers and the rounded one refuses, so a path that rounds is noticed.
    first = ruled(*((0., y, z) for y in (10000000., 10000004.) for z in (-1., 1.)))
    second = ruled(*((x, y, 0.) for x in (-1., 1.) for y in (9999998., 10000006.)))
    shape = prepared_shape(first, second).subcurve(0, Q(5, 8))
    for t in (Decimal('.1'), Q(1, 10)):
        assert shape.evaluate([t]) == ((0., 10000000.25, 0.),) and shape.chart(first, t) == (.0625, .5)
    with pytest.raises(NurbsSurfaceIntersectionRefused):
        shape.evaluate([.1])
    first, second = bow_bulkhead()
    shape = prepared_shape(first, second)
    part = shape.subcurve(Q(1, 3), 1)
    assert np.allclose(shape.evaluate([Q(1, 3)]), part.evaluate([0]), rtol=1e-13, atol=0)
    for surface in (first, second):
        assert np.allclose(shape.chart(surface, Q(1, 3)), part.chart(surface, 0), rtol=1e-13, atol=0)


@pytest.mark.parametrize('pair', [irrational_circle, bow_bulkhead])
def test_a_rational_station_agrees_with_its_rounded_value_on_ordinary_geometry(pair):
    """Rounding 1/3 moves the point by about 1e-16 of the curve's length, so only last digits may differ."""
    first, second = pair()
    shape = prepared_shape(first, second)
    for t in (Q(1, 3), Q(2, 3), Q(5, 7)):
        assert np.abs(np.subtract(shape.evaluate([t]), shape.evaluate([float(t)]))).max() <= 1e-14
        for surface in (first, second):
            assert np.abs(np.subtract(shape.chart(surface, t), shape.chart(surface, float(t)))).max() <= 1e-14


@pytest.mark.parametrize('size, must_answer', [(1., False), (.5, True)])
def test_a_rational_station_far_from_the_origin(size, must_answer):
    """At 5e6 m neighbouring float64 numbers are 0.93e-9 apart: refusing is right, a wrong number is not."""
    first = ruled(*((0., y*size, z) for y in (4150000., 6700001.) for z in (-1., 1.)))
    second = ruled(*((x, y*size, 0.) for x in (-1., 1.) for y in (-25600002.5, 6800000.5)))
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    shape = prepared_shape(first, second)
    try:
        point, = shape.evaluate([Q(1, 3)])
    except NurbsSurfaceIntersectionRefused as error:
        assert not must_answer and 'float64' in str(error)
        return
    low, high = curve.bounds(Q(1, 3), Q(1, 3))
    places = [tuple(map(Q, point))]+[surface.exact_point(*shape.chart(surface, Q(1, 3)))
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
    curve = prepared_shape(first, second)
    outcome = []
    for shape, t in ((curve, Q(2, 3)), (curve.subcurve(Q(2, 3), 1), 0)):
        try:
            outcome.append(shape.evaluate([t]))
        except NurbsSurfaceIntersectionRefused:
            outcome.append('refused')
    assert outcome[0] == outcome[1]


def test_an_exact_station_answers_where_the_rounded_one_does_not():
    first = ruled(*((0., y, z) for y in (10000000., 10000004.) for z in (-1., 1.)))
    second = ruled(*((x, y, 0.) for x in (-1., 1.) for y in (9999998., 10000006.)))
    shape = prepared_shape(first, second).subcurve(0, Q(3, 4))
    with pytest.raises(NurbsSurfaceIntersectionRefused):
        shape.evaluate([1/3])
    assert shape.evaluate([Q(1, 3), 0, Q(1, 3)])[::2] == ((0., 10000001., 0.),)*2
    assert shape.chart(first, Q(1, 3)) == (.25, .5)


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


@pytest.mark.parametrize('kind', [float, object])
@pytest.mark.parametrize('method', ['evaluate', 'chart'])
def test_a_callback_cannot_change_the_requested_station(method, kind):
    """The caller's array is read before the caller's check runs."""
    first, second = long_strip(-1., 1.)
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    ask = getattr(curve, method)
    stations = np.array([Q(1, 4)], dtype=kind)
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
    # They do not pay for the search either: this limit is enough for the boxes of the whole batch.
    stations = np.linspace(.1, .9, 16)
    limited = NurbsSurfaceIntersectionCurve(curve.owner, qualification_values=(('max_boxes_per_pair', 32),))
    assert (limited.chart_derivative_witness(stations) == [[1/32, .5]]*16).all()     # the strip leans by 1/8
    with pytest.raises(NurbsSurfaceIntersectionRefused, match='limit'):
        limited.evaluate(stations)


def leaning_bow_through_deck():
    bow, plate = bow_through_deck()
    return replace(bow, controls=tuple(tuple((x+5e-7*z, y, z) for x, y, z in row) for row in bow.controls)), plate


@pytest.mark.parametrize('pair, domain', [
    (bow_through_deck, (0, 1)), (leaning_bow_through_deck, (0, 1)), (bow_bulkhead, (0, 1)), (irrational_circle, (0, 1)),
    (bow_through_deck, (1, Q(1, 3))), (bow_bulkhead, (Q(4, 5), Q(1, 10)))])     # reversed pieces; 1/10 is a joint
def test_requests_for_one_station_do_not_influence_each_other(pair, domain):
    """At one end of the deck the first certified box has no parameters yet, so a point needs a later box."""
    first, second = pair()
    source, stations = owner(first, second), (0., .37, 1.)

    def fresh():
        return NurbsSurfaceIntersectionCurve(source).subcurve(*domain)
    asks = {'derivative': lambda c: [c.for_support(s).chart_derivative_witness(stations).tolist()
                                     for s in (first, second)],
            'point': lambda c: [c.evaluate(stations).tolist(), c.chart(stations).tolist()],
            'box': lambda c: [np.asarray(c.bounds(t, t)).tolist() for t in stations]}
    alone = {}
    for name, ask in asks.items():
        with intersection_curve_operation():
            alone[name] = ask(fresh())
    for order in (('derivative', 'point', 'derivative', 'box'), ('point', 'derivative', 'box', 'point'),
                  ('box', 'point', 'derivative', 'box')):
        with intersection_curve_operation():
            curve = fresh()
            assert [asks[name](curve) for name in order] == [alone[name] for name in order]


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
                shape._shape().evaluate([t])                 # the exact station whose box was judged
            with pytest.raises(NurbsSurfaceIntersectionRefused, match='float64'):
                shape.evaluate(t)                            # and its float64 value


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
        assert (curve.evaluate(Q(1, 3)) == shape.evaluate(1/3)).all()
        beyond = Decimal('1.00000000000000000001')                    # rounds to 1., but lies just outside
        for ask in arrays:
            assert ask(beyond).tolist() == ask(1.).tolist()               # read as float64
        for ask in exact:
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


def test_the_refined_box_of_a_single_point_contains_the_known_true_point(monkeypatch):
    """The direct bounds stay wide here, so the box comes from the point evaluation.

    The bulkhead is x = 16.5+2u(1-u), y = 8u-1. Its u is the free coordinate of segment 1, so y is linear in the
    station there. The two ends are evaluated on their own, a thousand times finer.
    """
    first, second = bow_bulkhead()
    result = query_nurbs_surface_intersection(first, second, tolerances=TolerancePolicy())
    assert result.atlas.witnesses[result.components[0].arcs[1].witness].free_coordinate == 2
    curve = NurbsSurfaceIntersectionCurve(owner(first, second))
    n, fine = len(curve.owner.segments), TolerancePolicy(length=1e-12)
    a, b = (Q(p.witness[1]) for p in owner(first, second).prepare(first=first, second=second, tolerances=fine
                                                                  ).evaluate_many((1, 2)))
    refined, run = [], engine._evaluate_validated_generic

    def watched(*args, **kwargs):
        refined.append(kwargs['box_only'])
        return run(*args, **kwargs)
    monkeypatch.setattr(engine, '_evaluate_validated_generic', watched)
    for t in (Q(1, 4), Q(1, 2), Q(5, 7)):
        y = a+(b-a)*t
        x = Q(33, 2)+(y+1)/4*(1-(y+1)/8)
        for shape, station in ((curve, (1+t)/n), (curve.subcurve(1, 0), 1-(1+t)/n)):
            refined.clear()
            low, high = (tuple(map(Q, box.tolist())) for box in shape.bounds(station, station))
            assert refined == [True]
            assert sum((h-l)**2 for l, h in zip(low, high)) <= Q(LENGTH)**2
            for true, l, h in ((x, low[0], high[0]), (y, low[1], high[1])):
                assert l-Q(1, 10**12) <= true <= h+Q(1, 10**12)
            for step in (Q(LENGTH)/10, -Q(LENGTH)/10):               # a tenth of the tolerance along y is noticed
                assert not low[1]+step-Q(1, 10**12) <= y <= high[1]+step+Q(1, 10**12)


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
        # The prepared shape reads the exact station, the saved curve its float64 value; so does each box here.
        rounded = tuple(map(float, stations))
        for t, point in (*zip(stations, np.asarray(curve._shape().evaluate(stations))),
                         *zip(map(Q, rounded), curve.evaluate(rounded))):
            low, high = curve.bounds(t, t)
            assert float(np.linalg.norm(high-low)) <= LENGTH
            # The box holds the one true point; the published point is within one tolerance of it.
            assert (low-LENGTH <= point).all() and (point <= high+LENGTH).all()
            # A longer piece is enclosed independently. Both hold the true point, so they must overlap.
            lower, upper = curve.bounds(max(Q(0), t-Q(1, 16)), min(Q(1), t+Q(1, 16)))
            assert (lower <= high).all() and (low <= upper).all()
        if curve.owner.closed:
            assert np.linalg.norm(curve.evaluate(0.)-curve.evaluate(1.)) <= LENGTH
