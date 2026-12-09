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
