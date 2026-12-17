"""L18: exact local bounds for world BezierPath trims (Spline edges) on planar faces.

The bounded curve is the exact polynomial of the stored binary64 controls, the
same convention as the NurbsCurve adapter. Sampled checks are tests only.
"""
from dataclasses import replace
from fractions import Fraction as Q

import numpy as np
import pytest

import anygeometry as owner
from anygeometry.arrangement_geometry import BezierPath, LinePath
from anygeometry.nurbs import NurbsCurve
from anygeometry.surfaces import Plane
from anygeometry.predicates import DEFAULT_INTERSECTION_QUALIFICATION_POLICY
from anygeometry._local_curvature import LocalApproximationNotCertified
from anygeometry._local_curve_geometry import bound_curve_geometry
from anygeometry._local_curve_stars import certify_curve_stars
from anygeometry.local_approximation_field import query_local_approximation_field


CUBIC = ((0., 0., 0.), (.3, .4, .1), (.7, -.2, .05), (1., .1, 0.))


def exact_point(controls, t):
    rows = [tuple(Q(x) for x in row) for row in controls]
    while len(rows) > 1:
        rows = [tuple((1-t)*a+t*b for a, b in zip(p, q)) for p, q in zip(rows, rows[1:])]
    return rows[0]


def covers(result):
    intervals = sorted(tuple(sorted(p.parameter_range)) for p in result.pieces)
    reach = min(result.parameter_range)
    for lo, hi in intervals:
        assert lo == reach and hi > lo
        reach = hi
    assert reach == max(result.parameter_range)


@pytest.mark.parametrize('interval', ((0, 1), (1, 0), (Q(1, 8), Q(5, 7)), (Q(5, 7), Q(1, 8))))
def test_bezier_bounds_equal_the_equivalent_nurbs_bounds(interval):
    bezier = bound_curve_geometry(BezierPath(CUBIC), *interval)
    nurbs = bound_curve_geometry(NurbsCurve(3, (0.,)*4+(1.,)*4, CUBIC), *interval)
    covers(bezier)
    fields = ('parameter_range', 'world_box', 'tangent', 'acceleration', 'curvature_upper',
              'radius_lower', 'tangent_norm_squared_lower', 'parameter_convention')
    assert [tuple(getattr(p, f) for f in fields) for p in bezier.pieces] == \
           [tuple(getattr(p, f) for f in fields) for p in nurbs.pieces]
    assert bezier.parameter_range == nurbs.parameter_range and bezier.anchors == nurbs.anchors


def test_bezier_boxes_enclose_exact_points_tangents_and_curvature():
    controls = CUBIC
    result = bound_curve_geometry(BezierPath(controls))
    first = [tuple(3*(b-a) for a, b in zip(map(Q, p), map(Q, q))) for p, q in zip(controls, controls[1:])]
    for piece in result.pieces:
        lo, hi = sorted(piece.parameter_range)
        for k in range(9):
            t = lo+(hi-lo)*Q(k, 8)
            point = exact_point(controls, t)
            assert all(a <= x <= b for x, (a, b) in zip(point, piece.world_box))
            tangent = exact_point(first, t)
            assert all(a <= x <= b for x, (a, b) in zip(tangent, piece.tangent))
            assert piece.tangent_norm_squared_lower <= sum(x*x for x in tangent)
        assert piece.curvature_upper > 0 and piece.radius_lower == 1/piece.curvature_upper


def test_straight_bezier_has_zero_curvature_and_numpy_controls_are_admitted():
    controls = tuple(tuple(np.float64(x) for x in row) for row in ((0., 0., 0.), (2., 1., 0.)))
    result = bound_curve_geometry(BezierPath(controls))
    covers(result)
    piece, = result.pieces
    assert piece.world_box == ((0, 2), (0, 1), (0, 0)) and piece.tangent == ((2, 2), (1, 1), (0, 0))
    assert piece.curvature_upper == 0 and piece.radius_lower is None


@pytest.mark.parametrize('controls', (
    ((0., 0., 0.), (0., 0., 0.), (1., 1., 0.), (2., 0., 0.)),   # zero end speed
    ((1., 1., 1.), (1., 1., 1.), (1., 1., 1.)),                 # point curve
    ((0., 0., 0.), (1., 0., 0.), (0., 0., 0.)),                 # interior speed zero (fold back)
))
def test_degenerate_speed_refuses_typed(controls):
    with pytest.raises(LocalApproximationNotCertified):
        bound_curve_geometry(BezierPath(controls))


@pytest.mark.parametrize('controls', (
    ((0., 0., 0.),),
    ((0., 0.), (1., 0.)),
    ((0., 0., 0.), (float('nan'), 0., 0.)),
    ((0., 0., 0.), (float('inf'), 0., 0.)),
    ((0., 0., 0.), (Q(1, 3), 0., 0.)),
    ((0., 0., 0.), (True, 0., 0.)),
    ((0., 0., 0.), ('1', 0., 0.)),
))
def test_malformed_controls_refuse_typed(controls):
    with pytest.raises(LocalApproximationNotCertified):
        bound_curve_geometry(BezierPath(controls))


def slab(gap):
    """Wide slab whose quadratic top edge dips to exactly ``gap`` above the bottom line."""
    top = BezierPath(((8., 1., 0.), (4., 2*gap-1, 0.), (0., 1., 0.)))
    return (LinePath((0., 0., 0.), (8., 0., 0.)), LinePath((8., 0., 0.), (8., 1., 0.)), top,
            LinePath((0., 1., 0.), (0., 0., 0.)))


@pytest.mark.parametrize('gap', (2.**-4, 2.**-12))
def test_near_touching_bezier_clearance_is_positive_and_below_the_true_gap(gap):
    stars = certify_curve_stars((slab(gap),))
    clearance = min(star.clearance_lower for star in stars)
    assert 0 < clearance <= Q(gap)
    for index in range(4):
        intervals = sorted(star.inner for star in stars if star.curve_index == index)
        assert intervals[0][0] == 0 and intervals[-1][1] == 1
        assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))


def test_touching_bezier_refuses_typed():
    policy = replace(DEFAULT_INTERSECTION_QUALIFICATION_POLICY, max_boxes_per_pair=4000)
    with pytest.raises(LocalApproximationNotCertified):
        certify_curve_stars((slab(0.),), policy=policy)


def spline_face():
    model = owner.GeometryModel()
    a, b, c, d, k = (model.add_point(*p) for p in
                     ((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (.5, -.3, 0.)))
    edges = (model.add_spline(a, (k,), b), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a))
    face = model.add_face(edges, surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    return model, face, edges


def test_planar_face_with_spline_trim_issues_a_local_field():
    # Regression for L18: on f239304 this refused 'curve family has no exact geometry adapter'.
    model, face, edges = spline_face()
    before = owner.to_dict(model)
    field = query_local_approximation_field(model, (face,), relative_accuracy=.01, scale_error=.02,
                                            policy_floor=1e-8)
    assert owner.to_dict(model) == before
    assert field.clearance_lower == Q(1, 16)  # same as the equivalent NURBS quadratic (stars test)
    spline = [row for row in field.boundary_tiles if row[3][0] == edges[0]]
    intervals = sorted(row[3][2] for row in spline)
    assert intervals[0][0] == 0 and intervals[-1][1] == 1
    assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
    controls = ((0., 0., 0.), (.5, -.3, 0.), (1., 0., 0.))
    for _, box, limit, (_, _, (lo, hi)) in spline:
        assert 0 < limit <= Q(.02)
        for k in range(5):
            x, y, _ = exact_point(controls, lo+(hi-lo)*Q(k, 4))
            assert box[0][0] <= x <= box[0][1] and box[1][0] <= y <= box[1][1]


def test_field_chart_box_is_exact_for_bezier_and_delegates_otherwise():
    from anygeometry.local_approximation_field import _field_uv_interval
    plane = Plane((1., 0., 0.), (2., 0., 0.), (0., 4., 0.))
    controls = ((1., 0., 0.), (2., -1.25, 0.), (3., .5, 0.))
    curve = BezierPath(controls)
    box = _field_uv_interval(plane, curve, Q(1, 4), Q(1, 2))
    p0, p1, p2 = (tuple(map(Q, row)) for row in controls)
    def blossom(s, t):
        w = ((1-s)*(1-t), (1-s)*t+s*(1-t), s*t)
        return tuple(w[0]*a+w[1]*b+w[2]*c for a, b, c in zip(p0, p1, p2))
    net = [blossom(Q(1, 4), Q(1, 4)), blossom(Q(1, 4), Q(1, 2)), blossom(Q(1, 2), Q(1, 2))]
    uv = [((x-1)/2, y/4) for x, y, _ in net]
    assert box == tuple((min(p[i] for p in uv), max(p[i] for p in uv)) for i in range(2))
    assert _field_uv_interval(plane, curve, Q(1, 2), Q(1, 4)) == box
    from anygeometry.prepared_material_curvilinear import _uv_interval
    line = LinePath((1., 0., 0.), (3., 4., 0.))
    assert _field_uv_interval(plane, line, Q(0), Q(1)) == _uv_interval(plane, line, Q(0), Q(1))
    with pytest.raises(LocalApproximationNotCertified):
        _field_uv_interval(plane, curve, Q(1, 2), Q(1, 2))
