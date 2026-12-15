"""R4 E4: query-side trim membership on cylinder and cone faces is certified or refused."""

import math

import numpy as np
import pytest

from anygeometry import query_intersection
from anygeometry import curved_intersections as engine
from anygeometry.predicates import IntersectionKind
from anygeometry.r4_trim_membership import TrimMembershipRefusal

from test_r4_oblique_trim import _face as _oblique_face

# The oblique cap of the fixture is z = 1 + (65/512) cos(theta), sampled by the
# old route at 17 points over the quarter turn (chord sag about 1.5e-4 between
# samples, tolerance 1e-9).
_A = 65 / 512
_THETA = math.pi / 64
_CAP = 1 + _A * math.cos(_THETA)
_CHORD = 1 + _A * (1 + math.cos(math.pi / 32)) / 2


def _crossing_arc(model, height):
    c, s = math.cos(_THETA), math.sin(_THETA)
    points = [(60 * c - 3 * s, 60 * s + 3 * c, height), (65 * c, 65 * s, height), (70 * c - 3 * s, 70 * s + 3 * c, height)]
    return model.handle("edge", model.add_arc(*model.add_points(points)))


@pytest.mark.parametrize("height, expected", [
    ((_CAP + _CHORD) / 2, IntersectionKind.CROSS),   # inside the cap, outside its chord polygon
    (_CHORD - 1e-3, IntersectionKind.CROSS),
    (_CAP + 1e-3, IntersectionKind.DISJOINT),
])
def test_root_under_an_oblique_cap_is_not_vetoed_by_the_chord_polygon(height, expected):
    model, face, _cap = _oblique_face()
    result = query_intersection(model, _crossing_arc(model, height), model.handle("face", face))
    assert result.kind is expected


def test_cylinder_root_membership_does_not_read_the_sampled_polygon_or_the_projected_uv(monkeypatch):
    model, face, _cap = _oblique_face()
    edge = _crossing_arc(model, _CHORD - 1e-3)
    reference = query_intersection(model, edge, model.handle("face", face))
    assert reference.kind is IntersectionKind.CROSS
    # A wrong polygon and a projection seed that lands elsewhere in the chart
    # must not change the decision.
    monkeypatch.setattr(engine, "_support_trim_loops", lambda *_: (np.asarray([(5., 5.), (6., 5.), (6., 6.)]),))
    refine = engine._refine_curve_surface_root

    def shifted(*args, **kwargs):
        parameter, point, uv, residual = refine(*args, **kwargs)
        return parameter, point, np.asarray((uv[0] + 0.5, uv[1] + 0.5)), residual

    monkeypatch.setattr(engine, "_refine_curve_surface_root", shifted)
    result = query_intersection(model, edge, model.handle("face", face))
    assert result.kind is IntersectionKind.CROSS
    assert result.components[0].first_parameter == reference.components[0].first_parameter


def test_unbindable_face_is_a_typed_refusal_not_a_sampled_answer(monkeypatch):
    from anygeometry import r4_query_trim

    model, face, _cap = _oblique_face()

    def refuse(_model, face_id, **_kwargs):
        raise TrimMembershipRefusal(face_id, "test", "no certificate")

    def no_loops(_model, face_id):
        raise TrimMembershipRefusal(face_id, "test", "no angular chart")

    monkeypatch.setattr(r4_query_trim, "certificate_for", refuse)
    monkeypatch.setattr(r4_query_trim, "_angular_loops", no_loops)
    result = query_intersection(model, _crossing_arc(model, _CHORD - 1e-3), model.handle("face", face))
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert any(item.startswith("r4_query_trim_refused:") for item in result.diagnostics)


def test_query_trim_binds_once_per_face_and_reports_both_reasons(monkeypatch):
    from anygeometry import r4_query_trim

    model, face, _cap = _oblique_face()
    calls = []

    def refuse(_model, face_id, **_kwargs):
        calls.append(face_id)
        raise TrimMembershipRefusal(face_id, "first", "no certificate")

    monkeypatch.setattr(r4_query_trim, "certificate_for", refuse)
    monkeypatch.setattr(r4_query_trim, "_angular_loops",
                        lambda _m, face_id: (_ for _ in ()).throw(TrimMembershipRefusal(face_id, "second", "no chart")))
    trim = r4_query_trim.QueryTrim(model, face)
    for _ in range(3):
        with pytest.raises(TrimMembershipRefusal, match="first: no certificate; second: no chart"):
            trim.state((65., 0., .5), 1e-9)
    assert calls == [face]


def test_query_trim_states_on_the_default_route():
    from anygeometry import r4_query_trim

    model, face, _cap = _oblique_face()
    trim = r4_query_trim.QueryTrim(model, face)
    c, s = math.cos(_THETA), math.sin(_THETA)
    assert trim.state((65 * c, 65 * s, (_CAP + _CHORD) / 2), 1e-9) == "Interior"
    assert trim.state((65 * c, 65 * s, _CAP + 1e-3), 1e-9) == "Exterior"
    assert trim.state((65 * c, 65 * s, _CAP), 1e-9) == "Boundary"
    # Off the angular window of the quarter-turn face.
    assert trim.state((0., -65., .5), 1e-9) == "Exterior"


@pytest.mark.parametrize("use", range(4))
def test_every_own_boundary_edge_is_contained_in_the_closed_face(use):
    # Owner decision 2026-12-09 (A): a point within tolerance of a trim edge is
    # in the closed material. Float ray parity kept the bottom and left edges
    # and dropped the top and right ones.
    from anygeometry import GeometryModel
    from anygeometry.curved_intersections import qualified_curve_face
    from test_r4_curve_face import _face as _quarter_face

    model = GeometryModel()
    face = _quarter_face(model)
    edge = model.handle("edge", model.faces[face.id].loop[use].edge)
    result = qualified_curve_face(model, edge, face)
    assert result.kind is IntersectionKind.CONTAINED
    assert [(c.first_parameter_range.lower, c.first_parameter_range.upper) for c in result.components] == [(0.0, 1.0)]


@pytest.mark.parametrize("theta", [math.pi / 8, math.pi / 3])
def test_angular_fallback_counts_the_support_offset_in_the_boundary_band(theta):
    # The oblique face has no default-route certificate, so the angular loops
    # decide. P is offset radially and above the cap by the same amount; the
    # band applies to P, not to its patch point.
    from anygeometry import r4_query_trim

    model, face, _cap = _oblique_face()
    trim = r4_query_trim.QueryTrim(model, face)
    tol = 1e-6
    cap = 1 + _A * math.cos(theta)

    def point(offset, radial=None):
        radius = 65 + (offset if radial is None else radial)
        return (radius * math.cos(theta), radius * math.sin(theta), cap + offset)

    assert trim.state(point(0.3 * tol), tol) == "Boundary"      # |P - cap| ~ 0.42 tol
    with pytest.raises(TrimMembershipRefusal, match="query_trim_offset"):
        trim.state(point(0.8 * tol), tol)                       # |P - cap| ~ 1.13 tol: never Boundary
    assert trim.state(point(3 * tol, radial=0), tol) == "Exterior"
    with pytest.raises(TrimMembershipRefusal, match="query_trim_offset"):
        trim.state(point(3 * tol), tol)                         # offset beyond the band: no certified verdict
    assert trim.state((65 * math.cos(theta), 65 * math.sin(theta), 0.5), tol) == "Interior"


def test_trace_witness_is_the_support_inversion_of_the_world_midpoint_not_a_uv_average():
    # A uv average across a chart copy (u = 0 and u = 1 of a seam) can land
    # anywhere in the chart; the membership must follow the world midpoint.
    from anygeometry import r4_query_trim

    model, face, _cap = _oblique_face()
    trim = r4_query_trim.QueryTrim(model, face)
    loops = engine._support_trim_loops(model, face)
    inside = np.asarray((65 * math.cos(0.4), 65 * math.sin(0.4), 0.5))
    outside = np.asarray((65 * math.cos(0.4), 65 * math.sin(0.4), 1.5))
    for wrong_uv in (np.asarray((0.5, 0.25)), np.asarray((5.0, 0.95))):
        assert engine._inside_material_face(model, face, wrong_uv, loops, trim, inside, 1e-9, project=True)
        assert not engine._inside_material_face(model, face, wrong_uv, loops, trim, outside, 1e-9, project=True)


def _plane_across_full_turn_cylinder():
    from anygeometry import Cylinder, GeometryModel
    from anygeometry.entities import OrientedEdge
    from anygeometry.surfaces import Plane

    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, math.tau)
    a, b, c, d, e, f = model.add_points([(x, y, z) for z in (0, 1) for x, y in ((1, 0), (0, 1), (-1, 0))])
    loop = ((model.add_arc(a, b, c), True), (model.add_line(c, f), True),
            (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    cylinder = model.handle("face", model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=support))
    plane = Plane((0, .7, .5), (40, .1, 0), (-40, .1, 0))
    corners = model.add_points([plane.evaluate(u, v) for u, v in ((.25, .25), (.75, .25), (.75, .75), (.25, .75))])
    return model, cylinder, model.handle("face", model.add_face(model.add_polyline(corners, close=True), surface=plane))


def test_saddle_cells_check_only_the_cylinder_side():
    # Codex r2: the saddle branch must not add a sampled-polygon veto on the
    # Plane side; main (d3db2ac) reports these 30 trace components.
    model, cylinder, plane = _plane_across_full_turn_cylinder()
    result = engine.qualified_face_face(model, plane, cylinder)
    assert result.kind is IntersectionKind.CROSS
    assert len(result.components) == 30


def test_trace_witness_on_the_axis_has_no_unique_angle_and_is_refused():
    from anygeometry import r4_query_trim

    model, cylinder, _plane = _plane_across_full_turn_cylinder()
    trim = r4_query_trim.QueryTrim(model, cylinder.id)
    with pytest.raises(TrimMembershipRefusal, match="no unique radial projection"):
        engine._inside_material_face(model, cylinder.id, None, None, trim, np.asarray((0., 0., .5)), 1e-8, project=True)
    assert trim.contains_trace(np.asarray((0., .5, .5)), 1e-8)
    assert not trim.contains_trace(np.asarray((0., .5, 1.5)), 1e-8)


def test_band_gap_inside_is_certified_but_its_state_is_not():
    # S is inside, 0.8 tol below the cap; P is 0.5 tol off the support. P is in
    # the closed material, but Interior and Boundary are undecided.
    from anygeometry import r4_query_trim

    model, face, _cap = _oblique_face()
    trim = r4_query_trim.QueryTrim(model, face)
    tol, theta = 1e-6, math.pi / 5
    cap = 1 + _A * math.cos(theta)
    point = ((65 + .5 * tol) * math.cos(theta), (65 + .5 * tol) * math.sin(theta), cap - .8 * tol)
    assert trim.contains(point, tol)
    with pytest.raises(TrimMembershipRefusal, match="undecided"):
        trim.state(point, tol)


def test_offset_square_root_bounds_are_exact_for_underflowing_squares():
    from fractions import Fraction
    from anygeometry.r4_query_trim import _sqrt_bounds

    for value in (Fraction(2), Fraction(1, 4), Fraction(1e-170) ** 2, Fraction(10) ** 300 / 7):
        lo, hi = _sqrt_bounds(value)
        assert lo * lo <= value <= hi * hi
        assert hi - lo <= hi * Fraction(1, 2 ** 59)


@pytest.mark.parametrize("stored_start", ["reduced", "unreduced"])
def test_trace_witness_does_not_snap_an_exterior_point_onto_the_seam(stored_start):
    # Codex r3: a full-turn cylinder whose stored start angle is 2e6 (same ray
    # as its reduced value). A point 2e-8 before the trim's first ruling is
    # outside at tolerance 1e-8 on both representations.
    from math import atan2, cos, sin, tau
    from anygeometry import Cylinder, GeometryModel
    from anygeometry.entities import OrientedEdge
    from anygeometry import r4_query_trim

    start = atan2(sin(2e6), cos(2e6))
    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, start if stored_start == "reduced" else 2e6, tau)
    a, b, c, d, e, f = model.add_points([(cos(start + t), sin(start + t), z) for z in (0., 1.) for t in (0., .3, .6)])
    loop = ((model.add_arc(a, b, c), True), (model.add_line(c, f), True),
            (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    face = model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=support)
    trim = r4_query_trim.QueryTrim(model, face)
    theta = start - 2e-8
    if stored_start == "unreduced":
        # Decision 50, B5: a stored start angle of 2e6 is outside the supported input range.
        with pytest.raises(r4_query_trim.TrimMembershipRefusal, match="input_range: B5"):
            trim.contains_trace(np.asarray((cos(theta), sin(theta), .5)), 1e-8)
        return
    assert not trim.contains_trace(np.asarray((cos(theta), sin(theta), .5)), 1e-8)
    assert trim.contains_trace(np.asarray((.9 * cos(start + .3), .9 * sin(start + .3), .5)), 1e-8)


@pytest.mark.parametrize("slope, point", [(1, (6e-9, 0., -6e-9)), (8, (1.6e-8, 0., -2e-9))])
def test_trace_witness_beyond_a_cone_apex_stays_on_its_own_side(slope, point):
    # Codex r3: the midpoint already lies on the extended support beyond the
    # apex, within tolerance of the ruling; its own projection is itself.
    from math import pi
    from anygeometry import Cone, GeometryModel
    from anygeometry.entities import OrientedEdge
    from anygeometry import r4_query_trim

    model = GeometryModel()
    tip, a, b, c = model.add_points(((0, 0, 0), (slope, 0, 1), (.6 * slope, .8 * slope, 1), (0, slope, 1)))
    edges = (model.add_line(tip, a), model.add_arc(a, b, c), model.add_line(c, tip))
    face = model.add_face_from_loop(tuple(OrientedEdge(edge, True) for edge in edges),
                                    surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, slope, 1, 0, pi / 2))
    trim = r4_query_trim.QueryTrim(model, face)
    assert trim.state(point, 1e-8) == "Boundary"
    assert trim.contains_trace(np.asarray(point), 1e-8)
    assert engine._inside_material_face(model, face, None, None, trim, np.asarray(point), 1e-8, project=True)


def _full_turn_face_off_the_support(model, r):
    from math import tau
    from anygeometry import Cylinder
    from anygeometry.entities import OrientedEdge

    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, tau)
    a, b, c, d, e, f = model.add_points([(x, y, z) for z in (0, 1) for x, y in ((r, 0), (0, r), (-r, 0))])
    loop = ((model.add_arc(a, b, c), True), (model.add_line(c, f), True),
            (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    return model.handle("face", model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=support))


def test_band_is_measured_to_the_trim_projected_onto_the_support():
    # Owner decision 2026-12-09 (A, "projected trim"): the face material is a
    # region on the support, so the point 8e-9 past the projected ruling (1.13e-8
    # from the authored one, which sits 8e-9 off the support) is on the closed
    # boundary at tolerance 1e-8.
    from anygeometry import GeometryModel, r4_query_trim

    model = GeometryModel()
    face = _full_turn_face_off_the_support(model, 1 + 8e-9)
    assert r4_query_trim.QueryTrim(model, face.id).state((1., -8e-9, .5), 1e-8) == "Boundary"


def test_curve_on_support_band_is_the_trim_event_tolerance():
    # Owner decision 2026-12-09 (A, "trim-event tolerance"): on the curve-on-
    # support interval branch the band is the trim events' tolerance (1e-9
    # here), narrowed by exact bounds of how far the curve and the authored
    # trim lie off the support. This authored loop is 8e-9 off the support,
    # beyond that band, so the events cannot certify the projected trim and
    # the line (DISJOINT on main) is a typed refusal (Codex r5).
    from anygeometry import GeometryModel

    model = GeometryModel()
    face = _full_turn_face_off_the_support(model, 1 + 8e-9)
    edge = model.handle("edge", model.add_line(*model.add_points(((1., -8e-9, .2), (1., -8e-9, .8)))))
    result = query_intersection(model, edge, face)
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert any("curve_on_support_band" in item for item in result.diagnostics)


@pytest.mark.parametrize("low, high", [(-.5, 1.5), (.5, 2.5)])
def test_authored_trim_off_the_support_cannot_hide_a_projected_crossing(low, high):
    # Codex r5: the half-cylinder's authored loop is 8e-9 off the support, so
    # the line crosses the projected caps with no trim event at 1e-9.
    from anygeometry import GeometryModel

    model = GeometryModel()
    face = _full_turn_face_off_the_support(model, 1 + 8e-9)
    edge = model.handle("edge", model.add_line(*model.add_points(((.6, .8, low), (.6, .8, high)))))
    result = query_intersection(model, edge, face)
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert any("curve_on_support_band" in item for item in result.diagnostics)


@pytest.mark.parametrize("segments, half_angle", [(1, 1e-4), (3, 4.6e-5)])
def test_chord_off_the_support_between_samples_is_refused(segments, half_angle):
    # Codex r5: a chord whose sampled residuals are within the band but whose
    # midpoint sags ~5e-9 inside the support; its exact deviation bound
    # exceeds the 1e-9 event band.
    from anygeometry import GeometryModel
    from anygeometry.predicates import IntersectionQualificationPolicy
    from test_r4_curve_face import _face as _quarter_face

    model = GeometryModel()
    face = _quarter_face(model)
    a = .3
    ends = ((math.cos(a - half_angle), math.sin(a - half_angle), .5), (math.cos(a + half_angle), math.sin(a + half_angle), .5))
    edge = model.handle("edge", model.add_line(*model.add_points(ends)))
    result = query_intersection(model, edge, face, qualification=IntersectionQualificationPolicy(max_trace_segments=segments))
    assert result.kind is not IntersectionKind.CONTAINED


@pytest.mark.parametrize("surface_residual", [1e-8, 1e-4])
def test_trim_event_band_is_not_capped_at_the_query_tolerance(surface_residual):
    # Codex r5: events resolved at 1e-4 with a 1e-8 query band. A ruling 8e-5
    # outside the trim's first ruling is within the event band, follows no
    # trim edge, and so must refuse in both cases.
    from math import pi, tau, cos, sin
    from anygeometry import Cylinder, GeometryModel
    from anygeometry.entities import OrientedEdge
    from anygeometry.tolerance import TolerancePolicy

    model = GeometryModel(tolerance=TolerancePolicy(length=1e-4, surface_residual=surface_residual))
    theta = pi / 4
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, theta, tau)
    a, b, c, d, e, f = model.add_points([(cos(t), sin(t), z) for z in (0., 1.)
                                         for t in (theta, theta + 5 * pi / 6, theta + 5 * pi / 3)])
    loop = ((model.add_arc(a, b, c), True), (model.add_line(c, f), True),
            (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    face = model.handle("face", model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=support))
    angle = theta - 8e-5
    edge = model.handle("edge", model.add_line(*model.add_points(((cos(angle), sin(angle), .499), (cos(angle), sin(angle), .501)))))
    result = query_intersection(model, edge, face)
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert any("curve_on_support_band" in item for item in result.diagnostics)


def test_interval_midpoint_in_the_band_does_not_certify_the_whole_span():
    # Codex r4: quarter cylinder, line 8e-9 outside the first ruling running past
    # both caps. Its midpoint is within the query band of the ruling, its ends
    # are not, and no trim-edge event splits it: never CONTAINED [0, 1].
    from anygeometry import Cylinder, GeometryModel
    from anygeometry.entities import OrientedEdge

    model = GeometryModel()
    a, b, c, d, e, f = model.add_points([(x, y, z) for z in (0, 1) for x, y in ((1, 0), (.6, .8), (0, 1))])
    loop = ((model.add_arc(a, b, c), True), (model.add_line(c, f), True),
            (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    face = model.handle("face", model.add_face_from_loop(
        tuple(OrientedEdge(*use) for use in loop), surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, math.pi / 2)))
    edge = model.handle("edge", model.add_line(*model.add_points(((1., -8e-9, -.5), (1., -8e-9, 1.5)))))
    assert query_intersection(model, edge, face).kind is IntersectionKind.DISJOINT


def test_band_midpoint_without_a_followed_trim_edge_is_refused(monkeypatch):
    # A span whose midpoint is in the trim-event band must follow a trim edge
    # (an overlap event); with the events withheld it is a typed refusal.
    from anygeometry import GeometryModel
    from anygeometry.curved_intersections import qualified_curve_face
    from anygeometry.predicates import IntersectionResult
    from test_r4_curve_face import _face as _quarter_face

    model = GeometryModel()
    face = _quarter_face(model)
    ruling = model.faces[face.id].loop[1].edge
    start, end = model.edges[ruling].start, model.edges[ruling].end
    twin = model.handle("edge", model.add_line(start, end))
    monkeypatch.setattr(engine, "qualified_curve_curve",
                        lambda m, first, second, policy=None, **_: IntersectionResult(IntersectionKind.DISJOINT, tolerance_used=1e-9))
    result = qualified_curve_face(model, twin, face)
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert any("curve_on_support_band" in item for item in result.diagnostics)


def test_support_deviation_bound_covers_the_stored_patch_not_only_the_ideal_cylinder():
    # Codex r6 (high): the interval band subtracts the curve's and trim edges'
    # deviation from the support, but membership uses the stored affine patch.
    # With axis (0, 1, 1) the stored frame is orthonormal only to rounding, so a
    # line on the ideal cylinder (deviation < 5e-33) is ~1e-16 off the patch;
    # the bound must cover the patch displacement |rho_patch - R|.
    from fractions import Fraction
    from anygeometry import Cylinder, GeometryModel
    from anygeometry.r4_angular_patch import support_patch_coordinates
    from anygeometry.r4_query_trim import support_deviation_bound

    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 1, 1), (1, 0, 0), 1, 1, 0, math.pi)
    a, x = 0.7071067811865475, 1.3315491676371419e-8
    start, end = (x, a, -a), (x, a + .125, -a + .125)
    edge = model.add_line(*model.add_points((start, end)))
    bound = support_deviation_bound(model, edge, support)
    assert bound is not None
    for point in (start, end):
        u, v, _w = support_patch_coordinates(support, point)
        gap = abs(u * u + v * v - 1)          # |rho^2 - R^2| = |rho - R| (rho + R)
        assert gap > 0
        assert bound >= gap / Fraction(3)     # rho + R < 3 here


def test_cone_interval_scope_refusal_precedes_trim_relations():
    # Codex r6 (medium): a Cone face is outside the curve-on-support band before
    # any trim relation runs, so a relation budget failure cannot mask the
    # typed scope refusal.
    from anygeometry import Cone, GeometryModel
    from anygeometry.entities import OrientedEdge
    from anygeometry.predicates import IntersectionQualificationPolicy

    model = GeometryModel()
    support = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., .5, 1., 0., math.pi)
    a, b, c, d, e, f = model.add_points([(r * math.cos(t), r * math.sin(t), z) for r, z in ((1., 0.), (.5, 1.))
                                         for t in (0., math.pi / 2, math.pi)])
    cap = model.add_arc(a, b, c)
    loop = ((cap, True), (model.add_line(c, f), True), (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    face = model.handle("face", model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=support))
    result = query_intersection(model, model.handle("edge", cap), face,
                                qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert any("curve_on_support_band" in item for item in result.diagnostics), result.diagnostics

@pytest.mark.parametrize("sweep", [math.tau, math.pi])
def test_boundary_witness_short_cut_never_changes_the_angular_loop_answer(sweep, monkeypatch):
    # Speed (owner rule): a query within the band of the trim boundary is
    # certified Boundary by one exact station instead of the full walk. The
    # short cut must agree with AngularLoop.classify wherever classify answers,
    # and must not fire away from the boundary or beyond the sector window.
    from anygeometry import Cylinder, GeometryModel, r4_query_trim
    from anygeometry.entities import OrientedEdge

    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, sweep)
    half = sweep / 2 if sweep < math.tau else math.pi
    angles = (0., half / 2, half)
    a, b, c, d, e, f = model.add_points([(math.cos(t), math.sin(t), z) for z in (0., 1.) for t in angles])
    loop = ((model.add_arc(a, b, c), True), (model.add_line(c, f), True),
            (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    face = model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=support)

    def no_certificate(model, face_id, **_kwargs):
        raise TrimMembershipRefusal(face_id, "test", "angular-loop route")

    monkeypatch.setattr(r4_query_trim, "certificate_for", no_certificate)
    trim = r4_query_trim.QueryTrim(model, face)
    trim._bind()
    assert trim._loops is not None
    _chart, outer, _holes = trim._loops
    points = {
        (math.cos(.3), math.sin(.3), 0.): True, (math.cos(.3), math.sin(.3), 1. - 4e-9): True,
        (1., 3e-9, .5): True, (math.cos(half), math.sin(half), .25): True,
        (math.cos(.3), math.sin(.3), .5): False, (math.cos(half + .4), math.sin(half + .4), .5): False,
        (math.cos(.3), math.sin(.3), 1.5): False,
        # Full turn: 1e-12 past the ruling at pi. Sector: beyond the chart window
        # (Exterior before any metric check, owner decision 6), so no witness.
        (-1., -1e-12, .5): sweep == math.tau,
    }
    for point, on_boundary in points.items():
        try:
            uv, _offset = r4_query_trim._lift_point(outer.chart, point)
        except TrimMembershipRefusal:
            continue
        witnessed = r4_query_trim._boundary_witness(outer, uv, 1e-8, trim._memo)
        assert witnessed is on_boundary, point
        expected = outer.classify(uv, 1e-8)
        assert r4_query_trim._loop_state(outer, uv, 1e-8, trim._memo) == expected, point
        if witnessed:
            assert expected == "Boundary", point

def test_boundary_witness_float_setup_failure_falls_back_to_classify(monkeypatch):
    # Codex r7 (medium): the float guess is set up from the exact coefficients;
    # a conversion failure there (overflow on extreme inputs) must leave the
    # decision to AngularLoop.classify, never turn its answer into a refusal.
    from anygeometry import Cylinder, GeometryModel, r4_query_trim
    from anygeometry.entities import OrientedEdge

    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, math.pi)
    a, b, c, d, e, f = model.add_points([(math.cos(t), math.sin(t), z) for z in (0., 1.)
                                         for t in (0., math.pi / 4, math.pi / 2)])
    loop = ((model.add_arc(a, b, c), True), (model.add_line(c, f), True),
            (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    face = model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=support)

    def no_certificate(model, face_id, **_kwargs):
        raise TrimMembershipRefusal(face_id, "test", "angular-loop route")

    def overflow(_span):
        raise OverflowError("int too large to convert to float")

    monkeypatch.setattr(r4_query_trim, "certificate_for", no_certificate)
    monkeypatch.setattr(r4_query_trim, "_float_span", overflow)
    trim = r4_query_trim.QueryTrim(model, face)
    assert trim.state((1., 1e-12, .5), 1e-8) == "Boundary"

def _radius_25_arc():
    # Pythagorean vertices: the authored arc lies exactly on the radius-25
    # cylinder, but the stored EllipticArc axis u = fl(25 * fl(e1)) misses the
    # start vertex by 8.9e-16 (Codex r8 high: radius 25, stored start ~1e-16
    # off, trim-event tolerance 2e-16).
    from anygeometry import Cylinder, GeometryModel

    model = GeometryModel()
    a, b, c = model.add_points([(-7., 24., 0.), (-20., 15., 0.), (-24., 7., 0.)])
    edge = model.add_arc(a, b, c)
    return model, edge, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 25, 1, 0, math.tau)


def test_support_deviation_bound_covers_the_stored_rounded_arc():
    # Codex r8 (high): support_deviation_bound covered the exact authored arc,
    # but trim membership binds the stored, rounded EllipticArc (freeze_edge).
    from fractions import Fraction
    from anygeometry.arrangement_geometry import freeze_edge
    from anygeometry.r4_query_trim import support_deviation_bound

    model, edge, support = _radius_25_arc()
    stored = freeze_edge(model, edge)
    start = tuple(Fraction(c) + Fraction(u) for c, u in zip(stored.center, stored.u_vector))
    miss_sq = sum((p - Fraction(q)) ** 2 for p, q in zip(start, (-7., 24., 0.)))
    assert miss_sq > Fraction(1, 10**31)                     # the stored start is ~8.9e-16 off
    bound = support_deviation_bound(model, edge, support)
    assert bound is not None and bound * bound >= miss_sq


def test_stated_arc_and_line_evaluation_bounds_hold_on_this_platform(monkeypatch):
    # Owner decision 39: the stated ulp bounds of r4_query_trim (numpy cos/sin
    # within 1 ulp; sample_arc / sample_straight evaluation error) are checked
    # here against exact enclosures, and the exact stored-arc margin is checked
    # to cover the measured distance of stored and evaluated points from the
    # authored circle.
    import random
    from fractions import Fraction
    import dataclasses
    import numpy as np
    from anygeometry import GeometryModel, arrangement_geometry, r4_query_trim
    from anygeometry.arrangement_geometry import freeze_edge
    from anygeometry.curves import sample_arc, sample_straight
    from anygeometry.curved_intersections import _exact_circumcircle
    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_query_trim import _ARC_EVALUATION_BOUND, _LINE_EVALUATION_BOUND, _rounding_margin, _sqrt_bounds

    # The constants are the derivations stated at their definition (2 x 2^-48 and
    # 4 x 2^-51); the measured errors below must stay within the underived halves.
    arc_derived, line_derived = Fraction(1, 2**48), Fraction(1, 2**51)
    assert _ARC_EVALUATION_BOUND == 2 * arc_derived
    assert _LINE_EVALUATION_BOUND == 4 * line_derived

    rng = random.Random(20261209)
    engine = Canonical(1)
    ulp_limit = Fraction(1, 2**52)
    for _ in range(300):
        angle = rng.uniform(-2 * math.tau, 2 * math.tau)
        sine, cosine = engine.sincos(engine.box(angle))
        for value, box in ((float(np.sin(angle)), sine), (float(np.cos(angle)), cosine)):
            assert box.lo - ulp_limit <= Fraction(value) <= box.hi + ulp_limit

    def distance_to_circle_lo(point, circle):
        center, radial, circle_sq, normal, normal_sq = circle
        w = tuple(Fraction(x) - c for x, c in zip(point, center))
        along = sum(a * n for a, n in zip(w, normal))
        in_plane_sq = sum(a * a for a in w) - along * along / normal_sq
        rho_lo, rho_hi = _sqrt_bounds(in_plane_sq)
        r_lo, r_hi = _sqrt_bounds(circle_sq)
        gap = max(r_lo - rho_hi, rho_lo - r_hi, Fraction(0))
        return gap * gap + along * along / normal_sq          # squared distance lower bound

    checked = 0
    for _ in range(60):
        scale = 10.0 ** rng.uniform(-3, 4)
        offset = [rng.uniform(-1e3, 1e3) for _ in range(3)]
        points = [tuple(o + scale * rng.uniform(-1, 1) for o in offset) for _ in range(3)]
        model = GeometryModel()
        try:
            edge = model.add_arc(*model.add_points(points))
            frame = model.arc_frame(edge)
        except Exception:  # noqa: BLE001 - degenerate draw
            continue
        circle = _exact_circumcircle(points)
        margin = _rounding_margin(model, edge)
        assert margin is not None
        stored = freeze_edge(model, edge)
        for t in (0.0, rng.random(), 1.0):
            phi = t * frame.sweep
            evaluated = sample_arc(frame, np.array([t]))[0]
            stored_point = stored.evaluate(np.array([t]))[0]
            sine, cosine = engine.sincos(engine.box(phi))
            radius = Fraction(frame.radius)
            for i in range(3):
                parts = [Fraction(frame.center[i]) + radius * Fraction(frame.e1[i]) * c + radius * Fraction(frame.e2[i]) * s
                         for c in (cosine.lo, cosine.hi) for s in (sine.lo, sine.hi)]
                error = max(abs(Fraction(evaluated[i]) - p) for p in parts)
                assert error <= arc_derived * (radius + abs(Fraction(frame.center[i])))
            # query points are covered by the margin alone
            assert distance_to_circle_lo(evaluated, circle) <= margin ** 2
            # numpy evaluation of the stored arc adds its own rounding (at most the stated bound)
            slack = _ARC_EVALUATION_BOUND * sum(radius + abs(Fraction(x)) for x in frame.center)
            assert distance_to_circle_lo(stored_point, circle) <= (margin + slack) ** 2
            checked += 1
        a, b = points[0], points[1]
        for t in (rng.random(), 0.5):
            value = sample_straight(np.asarray(a), np.asarray(b), np.array([t]))[0]
            for i in range(3):
                exact_value = Fraction(a[i]) + Fraction(t) * (Fraction(b[i]) - Fraction(a[i]))
                assert abs(Fraction(value[i]) - exact_value) <= line_derived * (abs(Fraction(a[i])) + abs(Fraction(b[i])))
        line_model = GeometryModel()
        line = line_model.add_line(*line_model.add_points([a, b]))
        assert _rounding_margin(line_model, line) >= _LINE_EVALUATION_BOUND * sum(
            abs(Fraction(x)) + abs(Fraction(y)) for x, y in zip(a, b))
    assert checked >= 120

    # The arc margin takes both representations and the evaluation term: each
    # one, made large on its own, must show in the margin.
    model, edge, _support = _radius_25_arc()
    shift = Fraction(1, 1024)

    def shifted(value):
        return (value[0], value[1], value[2] + float(shift))

    stored, frame = freeze_edge(model, edge), model.arc_frame(edge)
    with monkeypatch.context() as patch:     # stored arc (trim membership) off the authored circle
        moved = dataclasses.replace(stored, center=shifted(stored.center))
        patch.setattr(arrangement_geometry, "freeze_edge", lambda *_: moved)
        assert _rounding_margin(model, edge) >= shift
    with monkeypatch.context() as patch:     # ArcFrame (query points) off the authored circle
        moved = dataclasses.replace(frame, center=np.asarray(shifted(frame.center)))
        patch.setattr(model, "arc_frame", lambda *_: moved)
        assert _rounding_margin(model, edge) >= shift
    with monkeypatch.context() as patch:     # sample_arc evaluation error
        patch.setattr(r4_query_trim, "_ARC_EVALUATION_BOUND", Fraction(1))
        assert _rounding_margin(model, edge) >= sum(
            Fraction(frame.radius) + abs(Fraction(float(x))) for x in frame.center)


def test_trim_event_boxes_cover_the_authored_arc_endpoint(monkeypatch):
    # Codex r9 (medium): the trim-event search prunes with boxes of rounded arc
    # samples; this radius-5 arc's box had y_min -2.9999999999999996 and so
    # excluded its authored endpoint (4, -3, 0) (owner decision 39).
    from anygeometry import Cylinder, GeometryModel
    from anygeometry.entities import OrientedEdge

    model = GeometryModel()
    support = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 5, 2, 0, math.tau)
    a, b, c, d, e, f = model.add_points([(x, y, z) for z in (-1, 1) for x, y in ((5, 0), (0, 5), (-5, 0))])
    loop = ((model.add_arc(a, b, c), True), (model.add_line(c, f), True),
            (model.add_arc(d, e, f), False), (model.add_line(a, d), False))
    face = model.handle("face", model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=support))
    arc = model.handle("edge", model.add_arc(*model.add_points(((-4., 3., 0.), (0., 5., 0.), (4., -3., 0.)))))
    lows, searching, distance, search = [], [], engine._Bounds.distance, engine.qualified_curve_curve

    def in_search(*args, **kwargs):
        searching.append(1)
        try:
            return search(*args, **kwargs)
        finally:
            searching.pop()

    def recording(self, other, *widen):
        if searching and abs(self.lower[1] + 3.0) < 1e-9:   # event boxes reaching the arc's endpoint
            lows.append(self.lower[1] - (widen[0] if widen else 0.0))
        return distance(self, other, *widen)

    monkeypatch.setattr(engine._Bounds, "distance", recording)
    monkeypatch.setattr(engine, "qualified_curve_curve", in_search)
    engine.qualified_curve_face(model, arc, face)
    assert lows and max(lows) <= -3.0
    # ... and the pruning distance uses the widening (Codex r10 low).
    below = engine._Bounds(np.array((0., -4., 0.)), np.array((0., -3., 0.)))
    above = engine._Bounds(np.array((0., -2.5, 0.)), np.array((0., -2., 0.)))
    assert distance(below, above) == 0.5 and distance(below, above, 0.5) == 0.0


def test_a_projected_point_query_forms_no_radial_error():
    """Codex r1 on decision 60 (MEDIUM): a projected point query formed the span ends' radial errors before
    dropping them. A line whose published end reaches past a cone's apex (by 2**-55) has a lift but no radial
    error, so the query at a loop vertex refused; the projected measure needs none and decides Boundary."""
    import math

    from anygeometry import Cone
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_query_trim import _lift_point
    from test_r4_published_span import StoredChart

    e = 2.0**-55
    cone = Cone((0., 0., -e), (0., 0., -1.), (1., 0., 0.), 0., 1., 1., -.5, 1.)
    chart = StoredChart.bind(1, cone)
    a, b, c = (1., 0., -1.), (.6*e, -.8*e, -2*e), (math.cos(2**-13), -math.sin(2**-13), -1.)
    loop = AngularLoop.bind(chart, tuple(ArrangementPath(LinePath(p, q)) for p, q in ((a, b), (b, c), (c, a))))
    uv, _offset = _lift_point(chart, c)
    assert loop.classify(uv, 1e-9, projected=True) == "Boundary"


def test_a_projected_point_query_measures_the_exact_trim_only():
    """Codex r2 on decision 60 (MEDIUM): the projected query still enclosed the evaluator's published output, whose
    line end reaches past the cone's apex, so a query well outside the projected trim refused. Point queries now
    measure to the exact authored trim projected onto the support (owner decisions 28, 60): Exterior."""
    import math

    from anygeometry import Cone
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_query_trim import _lift_point
    from test_r4_published_span import StoredChart

    e = 2.0**-55
    cone = Cone((0., 0., -e), (0., 0., -1.), (1., 0., 0.), 0., 1., 1., -.5, 1.)
    chart = StoredChart.bind(1, cone)
    a, b, c = (1., 0., -1.), (.6*e, -.8*e, -2*e), (math.cos(2**-13), -math.sin(2**-13), -1.)
    loop = AngularLoop.bind(chart, tuple(ArrangementPath(LinePath(p, q)) for p, q in ((a, b), (b, c), (c, a))))
    uv, _offset = _lift_point(chart, (0.477668244562803, -0.14776010333066977, -0.5))
    assert loop.classify(uv, 1e-9, projected=True) == "Exterior"


@pytest.mark.parametrize("r", [1., 1+2**-30])
def test_the_boundary_witness_searches_the_projected_trim(r):
    """Codex r2 on decision 60 (MEDIUM): the witness search scored the authored (off-support) span against the
    query's patch point, so a loop 2**-30 off the support lost the Boundary its projection has."""
    from anygeometry import Cylinder
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_query_trim import _lift_point, _loop_state
    from test_r4_published_span import StoredChart

    chart = StoredChart.bind(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2, -.3, 1))
    corners = ((r, 0., .1), (r, 0., 1.1), (r, r*2**-15, 1.1), (r, r*2**-15, .1))
    loop = AngularLoop.bind(chart, tuple(ArrangementPath(LinePath(p, q))
                                         for p, q in zip(corners, corners[1:]+corners[:1])))
    uv, _offset = _lift_point(chart, (1., 0., .6+2**-50))
    assert _loop_state(loop, uv, 2**-50, {}) == "Boundary"


def test_no_boundary_witness_beyond_a_cone_apex():
    """Codex r3 (HIGH, exposed by the projected witness search): a trim beyond a full-turn cone's apex lifts to
    its own angle, but its patch point lies across the axis, near this query; the witness certified Boundary
    where the actual trim is in the opposite quadrant. No witness at or beyond an apex: classify decides (it
    refuses here, as before the projected search)."""
    import math

    from anygeometry import Cone
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_query_trim import _lift_point, _loop_state
    from anygeometry.r4_trim_membership import TrimMembershipRefusal
    from test_r4_published_span import StoredChart

    r = 2.0**-35
    chart = StoredChart.bind(1, Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 1., 1., -math.pi, 2*math.pi))
    points = ((.6*r, .8*r, -r), (.3*r, .4*r, -r/2), (0., r/2, -r/2), (0., r, -r))
    loop = AngularLoop.bind(chart, tuple(ArrangementPath(LinePath(p, q)) for p, q in zip(points, points[1:]+points[:1])))
    uv, _offset = _lift_point(chart, (-.375*r, -.5*r, -.625*r))
    try:
        state = _loop_state(loop, uv, r/1024, {})
    except TrimMembershipRefusal:
        return
    assert state != "Boundary"
