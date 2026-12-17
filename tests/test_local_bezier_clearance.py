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


def test_touching_bezier_refuses_typed_where_the_separated_slab_certifies():
    policy = replace(DEFAULT_INTERSECTION_QUALIFICATION_POLICY, max_boxes_per_pair=30000)
    assert min(star.clearance_lower for star in certify_curve_stars((slab(2.**-4),), policy=policy)) > 0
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


# Codex round 1 (scalar admission class, subdivision jets, real boundary budget query).

def test_non_binary64_integer_endpoint_cannot_close_a_seam():
    big = 2**53
    bezier = BezierPath(((0, 0, 0), (big//2, 1, 0), (big+1, 0, 0)))
    with pytest.raises(LocalApproximationNotCertified, match='exactly binary64'):
        bound_curve_geometry(bezier)
    loop = (bezier, LinePath((big, 0, 0), (big, 4, 0)), LinePath((big, 4, 0), (0, 4, 0)),
            LinePath((0, 4, 0), (0, 0, 0)))
    with pytest.raises(LocalApproximationNotCertified):
        certify_curve_stars((loop,))
    exact = BezierPath(((0, 0, 0), (big//2, 1, 0), (big, 0, 0)))  # representable ints are admitted
    covers(bound_curve_geometry(exact))


class _Liar(float):
    def __float__(self):
        return 20.


def test_float_subclass_and_mid_operation_control_swap_refuse():
    with pytest.raises(LocalApproximationNotCertified):
        bound_curve_geometry(BezierPath(((0., 0., 0.), (_Liar(1.), 0., 0.))))
    curve = BezierPath(((0., 0., 0.), (1., 0., 0.), (2., 1., 0.)))
    def swap(phase):
        object.__setattr__(curve, 'controls', ((0., 0., 0.), (_Liar(1.), 0., 0.), (2., 1., 0.)))
        return False
    with pytest.raises(LocalApproximationNotCertified):
        bound_curve_geometry(curve, cancellation_check=swap)


@pytest.mark.parametrize('bad', (10**400, np.longdouble(1), float('nan'), float('inf')))
def test_malformed_controls_refuse_typed_at_star_entry(bad):
    bezier = BezierPath(((0., 0., 0.), (bad, 1., 0.), (2., 0., 0.)))
    loop = (bezier, LinePath((2., 0., 0.), (2., 3., 0.)), LinePath((2., 3., 0.), (0., 3., 0.)),
            LinePath((0., 3., 0.), (0., 0., 0.)))
    with pytest.raises(LocalApproximationNotCertified):
        certify_curve_stars((loop,))
    with pytest.raises(LocalApproximationNotCertified):
        bound_curve_geometry(bezier)


@pytest.mark.parametrize('interval', ((0, 1), (Q(7, 9), Q(1, 5)), (Q(1, 2), Q(0))))
def test_subdivided_jets_enclose_acceleration_and_exact_curvature(interval):
    # x'(t)=3(1-2t)^2 vanishes at t=1/2 while y'(t)=6t(1-t)>0 inside: on [0,1] both derivative hulls
    # contain 0, so certification must subdivide; every piece must still enclose the exact jet.
    controls = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (1., 1., 0.))
    result = bound_curve_geometry(BezierPath(controls), *interval)
    covers(result)
    if 0 in interval:  # both derivative hulls contain 0 there; [1/5,7/9] needs no split
        assert result.subdivisions > 0 and len(result.pieces) > 1
    sign = 1 if interval[1] > interval[0] else -1
    first = [tuple(3*(b-a) for a, b in zip(map(Q, p), map(Q, q))) for p, q in zip(controls, controls[1:])]
    second = [tuple(2*(b-a) for a, b in zip(p, q)) for p, q in zip(first, first[1:])]
    for piece in result.pieces:
        lo, hi = sorted(piece.parameter_range)
        for k in range(9):
            t = lo+(hi-lo)*Q(k, 8)
            v = tuple(sign*x for x in exact_point(first, t))
            a = exact_point(second, t)
            assert all(l <= x <= h for x, (l, h) in zip(v, piece.tangent))
            assert all(l <= x <= h for x, (l, h) in zip(a, piece.acceleration))
            cross = (v[1]*a[2]-v[2]*a[1], v[2]*a[0]-v[0]*a[2], v[0]*a[1]-v[1]*a[0])
            speed2 = sum(x*x for x in v)
            assert sum(x*x for x in cross) <= piece.curvature_upper**2*speed2**3  # kappa^2 = |vxa|^2/|v|^6


def test_boundary_budget_query_on_a_skew_chart_selects_the_issued_tile_minimum():
    from anygeometry.local_approximation_field import (bind_local_approximation_field,
        prepare_local_boundary_limit_query, prepare_local_cell_limit_query, _field_uv_interval)
    model = owner.GeometryModel()
    a, b, c, d, k = (model.add_point(*p) for p in
                     ((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (.5, .3, 0.)))
    edges = (model.add_spline(a, (k,), b), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a))
    plane = Plane((-.25, -.5, 0.), (2., .5, 0.), (.25, 1.5, 0.))
    face = model.add_face(edges, surface=plane)
    # Small relative accuracy: curvature (largest at the apex) binds the boundary limits, so they vary.
    field = query_local_approximation_field(model, (face,), relative_accuracy=.0005, scale_error=.02,
                                            policy_floor=1e-10)
    prepared = owner.clone_prepared_geometry(model, new_preparation_epoch=True)
    regions = owner.query_material_surface_regions(prepared, (face,))
    allocation = bind_local_approximation_field(model, prepared, field, regions)
    boundary = prepare_local_boundary_limit_query(prepared, allocation)
    whole = prepare_local_cell_limit_query(prepared, allocation, _boundary=True)
    support = next(c.support for r in owner.query_material_surface_regions(prepared, (face,)).regions
                   for c in r.sources if c.face.id == face)
    values = {}
    for lo, hi in ((Q(0), Q(1)), (Q(0), Q(1, 8)), (Q(7, 16), Q(9, 16)), (Q(7, 8), Q(1))):
        value, records = boundary(edges[0], lo, hi)
        (_, (kind, _)), = records
        assert kind == 'intersected_tiles'
        from anygeometry.arrangement_geometry import freeze_edge
        expected, _ = whole(face, (_field_uv_interval(support, freeze_edge(prepared, edges[0]), lo, hi),))
        assert value == expected
        tiles = [row[2] for row in field.boundary_tiles
                 if row[3][0] == edges[0] and row[3][2][0] < hi and lo < row[3][2][1]]
        assert value <= min(tiles)
        values[lo, hi] = value
    whole_face = whole(face, (((Q(0), Q(1)), (Q(0), Q(1))),))[0]
    assert values[Q(0), Q(1)] == values[Q(7, 16), Q(9, 16)] == whole_face
    assert values[Q(0), Q(1, 8)] > whole_face and values[Q(7, 8), Q(1)] > whole_face


class _EqualMeta(type):
    def __eq__(cls, other):
        return other is float or type.__eq__(cls, other)
    __hash__ = type.__hash__


class _Spoof(float, metaclass=_EqualMeta):
    def __float__(self):
        return 8.


def test_metaclass_spoofed_scalar_cannot_close_a_seam():
    bezier = BezierPath(((0., 0., 0.), (4., 2., 0.), (_Spoof(7.), 0., 0.)))
    loop = (bezier, LinePath((8., 0., 0.), (8., 4., 0.)), LinePath((8., 4., 0.), (0., 4., 0.)),
            LinePath((0., 4., 0.), (0., 0., 0.)))
    with pytest.raises(LocalApproximationNotCertified):
        certify_curve_stars((loop,))
    with pytest.raises(LocalApproximationNotCertified):
        bound_curve_geometry(bezier)


# _Liar(4.) serializes like the original 4. (same checksum) but converts to 20.
@pytest.mark.parametrize('bad', (_Liar(4.), float('nan'), np.longdouble(2)))
def test_control_swap_in_any_star_callback_refuses_typed(bad):
    curve = BezierPath(((8., 1., 0.), (4., -.5, 0.), (0., 1., 0.)))
    loop = (LinePath((0., 0., 0.), (8., 0., 0.)), LinePath((8., 0., 0.), (8., 1., 0.)), curve,
            LinePath((0., 1., 0.), (0., 0., 0.)))
    calls = [0]
    def last_callback():
        calls[0] += 1
    certify_curve_stars((loop,), check=last_callback)
    final = calls[0]
    for when in (1, final//2, final):
        object.__setattr__(curve, 'controls', ((8., 1., 0.), (4., -.5, 0.), (0., 1., 0.)))
        seen = [0]
        def swap():
            seen[0] += 1
            if seen[0] == when:
                object.__setattr__(curve, 'controls', ((8., 1., 0.), (bad, -.5, 0.), (0., 1., 0.)))
        with pytest.raises(LocalApproximationNotCertified):
            certify_curve_stars((loop,), check=swap)


@pytest.mark.parametrize('bad', (float('nan'), np.longdouble(1)))
def test_unserializable_swap_during_bound_callback_refuses_typed(bad):
    curve = BezierPath(((0., 0., 0.), (1., 0., 0.), (2., 1., 0.)))
    def swap(phase):
        object.__setattr__(curve, 'controls', ((0., 0., 0.), (bad, 0., 0.), (2., 1., 0.)))
        return False
    with pytest.raises(LocalApproximationNotCertified):
        bound_curve_geometry(curve, cancellation_check=swap)
