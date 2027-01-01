"""``editing.measure`` gives the normal of a face at a point of the face as trimmed, and says whether that is proved.

Every reference value here is derived by hand.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from anygeometry import EntityRef, GeometryError, GeometryModel, TolerancePolicy, measure
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import BezierDirectrix
from anygeometry.operations import punch_hole, trim_face
from anygeometry.nurbs import NurbsCurve, NurbsSurface, cylinder_to_nurbs
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface

from test_measure_distance import (FRAMES, frame, H, L_SHAPE, Q, RECTANGLE, _Built, _bow, _calculated, _cylinder_face, _quarter, _quarter_shell, _skew_cylinder,
                                   _tube, _warped)
from test_nurbs_section_faces import bow_below_deck, with_hole


def test_the_normal_of_a_part_of_a_full_turn_cylinder():
    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 3.)
    face = _cylinder_face(model, support, 2., 2., [(0., 0.), (Q, 0.), (Q, 3.), (0., 3.)])
    made = measure(model, EntityRef("face", face.id), quantity="normal")
    (point,) = made.witnesses
    angle = math.atan2(point[1], point[0])
    assert -1e-9 <= angle <= Q + 1e-9 and -1e-9 <= point[2] <= 3 + 1e-9
    assert math.hypot(point[0], point[1]) == pytest.approx(2., abs=1e-9)
    np.testing.assert_allclose(made.value, (math.cos(angle), math.sin(angle), 0.), atol=1e-6)


# ------------------------------------------------------------------ normals


def _normal(model, face, how="exact"):
    made = measure(model, face, quantity="normal")
    assert made.kind == "normal" and made.unit == "1" and len(made.witnesses) == 1
    assert made.accuracy == ("exact" if how == "exact" else "approximate") and bool(made.note) == (how != "exact"), made.note
    assert _calculated(made) == (how == "calculated"), made.note
    assert float(np.linalg.norm(made.value)) == pytest.approx(1.)
    return np.asarray(made.value), np.asarray(made.witnesses[0])


def _on(model, face, point):
    vertex = EntityRef("vertex", model.add_point(*map(float, point)))
    return measure(model, (vertex, face)).value


def test_the_normal_of_a_tube_without_a_seam():
    model, face = _tube()
    made = measure(model, face, quantity="normal")
    (point,) = made.witnesses
    assert 0. <= point[2] <= 1. and math.hypot(*point[:2]) == pytest.approx(1.)
    assert _calculated(made)
    np.testing.assert_allclose(made.value, (point[0], point[1], 0.), atol=1e-12)


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("holes", [(), ([(1.5, 1, 0), (2.5, 1, 0), (2.5, 2, 0), (1.5, 2, 0)],)])
def test_the_normal_of_a_flat_plate(stored, holes):
    made = _Built(FRAMES["turned"])
    face = made.plate(RECTANGLE, holes, stored=stored)
    before = made.model.face_normal(face.id, .5, .5)
    value, point = _normal(made.model, face)
    assert tuple(value) == tuple(before)
    assert _on(made.model, face, point) <= 1e-9


def test_the_normal_of_an_l_shaped_plate():
    made = _Built()
    face = made.plate(L_SHAPE, stored=True)
    punch_hole(made.model, face.id, (.5, .5, 0.), .25)
    value, point = _normal(made.model, face)
    np.testing.assert_allclose(value, (0, 0, 1), atol=1e-12)
    assert _on(made.model, face, point) <= 1e-9


def test_the_normal_of_a_cylinder_plate_that_holds_its_middle_is_taken_there():
    model, face = _quarter(sweep=Q)
    before = model.face_normal(face.id, .5, .5)
    value, point = _normal(model, face, "calculated")
    # The model reads its normal by a difference of 1e-6 of the sweep: exact here, and as near as that before.
    np.testing.assert_allclose(value, (math.cos(H), math.sin(H), 0.), atol=1e-12)
    np.testing.assert_allclose(value, before, atol=1e-6)
    np.testing.assert_array_equal(point, model.face_point(face.id, .5, .5))


def test_the_normal_of_a_cylinder_plate_with_a_hole_at_its_middle():
    model, face = _quarter([[(.3, .5), (1.1, .5), (1.1, 2.5), (.3, 2.5)]], sweep=Q)
    value, point = _normal(model, face, "calculated")
    angle = math.atan2(point[1], point[0])
    assert not (.3 <= angle <= 1.1 and .5 <= point[2] <= 2.5)
    assert -1e-9 <= angle <= Q + 1e-9 and -1e-9 <= point[2] <= 3 + 1e-9
    np.testing.assert_allclose(value, (math.cos(angle), math.sin(angle), 0.), atol=1e-6)


def test_the_normal_keeps_the_sign_of_the_surface():
    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 3., Q, -Q)          # runs backwards
    face = _cylinder_face(model, support, 2., 2., [(0., 0.), (H / 4, 0.), (H / 4, 3.), (0., 3.)])
    value, point = _normal(model, face, "calculated")
    np.testing.assert_allclose(value, -np.array((point[0], point[1], 0.)) / 2., atol=1e-6)


def test_the_normal_of_the_cut_bow():
    model, face = _bow()
    value, point = _normal(model, face, "approximate")
    np.testing.assert_allclose(value, model.face_normal(face.id, .5, .5))
    np.testing.assert_allclose(point, model.face_point(face.id, .5, .5))


def test_the_normal_of_the_cut_bow_with_a_hole_at_its_middle():
    surface, build, face = bow_below_deck()
    with_hole(surface, build, face, [(.4, .3), (.6, .3), (.6, .6), (.4, .6)])
    model = build.model
    face = EntityRef("face", face)
    value, point = _normal(model, face, "approximate")
    u = np.linspace(0, 1, 401)
    v = np.linspace(0, .75, 301)
    uv = np.column_stack((np.repeat(u, len(v)), np.tile(v, len(u))))
    at = uv[np.argmin(np.linalg.norm(surface.evaluate_many(uv) - point, axis=1))]
    assert not (.41 < at[0] < .59 and .31 < at[1] < .59) and at[1] < .75
    du, dv = surface.derivatives_many(at[None])
    n = np.cross(du, dv)[0]
    np.testing.assert_allclose(value, n / np.linalg.norm(n), atol=1e-2)


def test_the_normal_of_a_warped_plate_is_unchanged():
    model, face = _warped()
    before = model.face_normal(face.id, .5, .5)
    value, point = _normal(model, face, "approximate")
    assert tuple(value) == tuple(before)
    np.testing.assert_allclose(point, model.face_point(face.id, .5, .5))


def test_the_normal_of_a_warped_plate_with_a_hole_at_its_middle_is_beside_the_hole():
    model, face = _warped()
    support = RuledSurface(np.array(((0., 0., 0.), (4., 0., 0.))), np.array(((0., 3., 0.), (4., 3., 1.))))
    corners = []
    for u, v in ((.4, .4), (.6, .4), (.6, .6), (.4, .6)):
        corners.append(model.add_point(*map(float, support.evaluate(u, v))))
    hole = tuple(OrientedEdge(model.add_line(a, b), True) for a, b in zip(corners, corners[1:] + corners[:1]))
    model._put_entity("face", replace(model.faces[face.id], holes=(hole,)))
    value, point = _normal(model, face, "approximate")
    u, v = point[0] / 4., point[1] / 3.                 # S(u, v) = (4 u, 3 v, u v)
    assert 0. < u < 1. and 0. < v < 1. and not (.4 < u < .6 and .4 < v < .6)
    assert point[2] == pytest.approx(u * v)
    normal = np.array((-3. * v, -4. * u, 12.))
    np.testing.assert_allclose(value, normal / np.linalg.norm(normal), atol=1e-5)


def _in_chart(support, point):
    """The chart point of a point of the surface, by a fine search over the unit square."""

    u = np.linspace(0., 1., 201)
    uv = np.column_stack((np.repeat(u, len(u)), np.tile(u, len(u))))
    at = np.asarray([support.evaluate(*item) for item in uv])
    return uv[np.argmin(np.linalg.norm(at - point, axis=1))]


def test_the_normal_of_a_part_of_a_stored_ruled_surface_off_its_middle():
    model = GeometryModel()
    support = RuledSurface(np.array(((0., 0., 0.), (4., 0., 0.))), np.array(((0., 3., 0.), (4., 3., 1.))))
    ids = [model.add_point(*map(float, support.evaluate(u, v))) for u, v in ((0, 0), (.4, 0), (.4, 1), (0, 1))]
    face = EntityRef("face", model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                                            surface=support))
    value, point = _normal(model, face, "approximate")
    u, v = _in_chart(support, point)
    assert 0. < u < .4 and 0. < v < 1.
    # S(u, v) = (4 u, 3 v, u v), so S_u x S_v = (-3 v, -4 u, 12).
    normal = np.array((-3. * v, -4. * u, 12.))
    np.testing.assert_allclose(value, normal / np.linalg.norm(normal), atol=1e-2)


def test_the_normal_of_a_part_of_an_extruded_surface_off_its_middle():
    model = GeometryModel()
    support = ExtrudedSurface(BezierDirectrix(((0., 0., 0.), (1., 0., 2.), (2., 0., 0.))), (0., 1., 0.))
    a, b, c, d = (model.add_point(*p) for p in ((0, 0, 0), (2, 0, 0), (2, .4, 0), (0, .4, 0)))
    low, high = model.add_point(1, 0, 2), model.add_point(1, .4, 2)
    face = EntityRef("face", model.add_face(
        [model.add_spline(a, [low], b), model.add_line(b, c), model.add_spline(c, [high], d), model.add_line(d, a)],
        surface=support))
    value, point = _normal(model, face, "approximate")
    u = point[0] / 2.                               # x(t) = 2 t on this parabola
    assert 0. < u < 1. and 0. < point[1] < .4
    assert point[2] == pytest.approx(4. * u * (1. - u))
    normal = np.array((-(4. - 8. * u), 0., 2.))     # c'(t) x (0, 1, 0)
    np.testing.assert_allclose(value, normal / np.linalg.norm(normal), atol=1e-5)


# ------------------------------------------------------------------ the findings of the review of 632df750


def test_a_notch_between_the_samples_never_gives_an_exact_normal():
    """Finding 3: an extruded face with a notch that 129 samples of its edge do not see."""

    model = GeometryModel()
    support = ExtrudedSurface(BezierDirectrix(((0., 0., 0.), (.5, 0., 0.), (1., 0., 1.))), (0., 1., 0.))
    chart = [(0., 0.), (1., 0.), (1., .9), (0., .9)]

    def at(u, v):
        return u, v, u * u

    ids = [model.add_point(*at(*p)) for p in chart]

    def edge(i, j, via=()):
        path = [chart[i], *via, chart[j]]
        controls = [at(*path[0])]
        for (u, v), (w, y) in zip(path, path[1:]):
            controls.extend(((.5 * (u + w), .5 * (v + y), u * w), at(w, y)))
        inner = tuple(k for k in (.501, .502, .503, .504) for _ in range(2)) if via else ()
        return model.add_curve(ids[i], ids[j], NurbsCurve(2, (0.,) * 3 + inner + (1.,) * 3, tuple(controls)))

    face = EntityRef("face", model.add_face([
        edge(0, 1), edge(1, 2), edge(2, 3, ((.65, .9), (.65, .3), (.35, .3), (.35, .9))), edge(3, 0)],
        surface=support))
    try:
        made = measure(model, face, quantity="normal")
    except GeometryError as error:
        assert "cannot measure the normal" in str(error)
    else:
        assert made.accuracy == "approximate"


def test_the_witness_is_never_just_outside_the_trim():
    """Finding 7: the middle of the stored plane lies 5e-10 past the edge."""

    model = GeometryModel()
    x = .5 - 5e-10
    ids = [model.add_point(*p) for p in ((0, 0, 0), (x, 0, 0), (x, 1, 0), (0, 1, 0))]
    face = EntityRef("face", model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                                            surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))))
    value, point = _normal(model, face)
    assert tuple(value) == (0., 0., 1.) and point[0] < x


def test_no_normal_is_exact_at_an_apex():
    """The display map puts its middle on the apex, where a cone has no normal."""

    model = GeometryModel()
    arcs = [EllipticArc((0, 0, 1), (1, 0, 0), (0, 1, 0), k * math.tau / 3, math.tau / 3) for k in range(3)]
    ids = [model.add_point(*arc.evaluate(0.)) for arc in arcs]
    face = model.add_face([model.add_curve(ids[k], ids[(k + 1) % 3], arc) for k, arc in enumerate(arcs)],
                          surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0, 1, 1))
    model.set_face_parameterization(face, Plane((-.5, -.5, -.5), (0, 1, 0), (1, 0, 1)))
    try:
        made = measure(model, EntityRef("face", face), quantity="normal")
    except GeometryError as error:
        assert "cannot measure the normal" in str(error)
    else:
        assert np.linalg.norm(made.witnesses[0]) > 1e-3 or not (made.accuracy == "exact" or _calculated(made))


@pytest.mark.parametrize("far", [1e6, 1e9, 1e11])
@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("turn", [1., -1.])
def test_the_normal_of_a_plate_far_off(far, stored, turn):
    """The model's differences are rounded away there; the plate was refused."""

    model = GeometryModel()
    points = [(far, far, 0.), (far + 1, far, 0.), (far + 1, far + 1, 0.), (far, far + 1, 0.)]
    ids = [model.add_point(*p) for p in points]
    # A plate as narrow as the tolerance has no exact answer unless its plane is stored.
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                          surface=Plane((far, far, 0), (turn, 0, 0), (0, 1, 0)) if stored else None)
    made = measure(model, EntityRef("face", face), quantity="normal")
    np.testing.assert_allclose(made.value, (0, 0, turn if stored else 1.), atol=1e-6)


def test_a_narrow_face_that_is_not_quite_flat_has_no_exact_normal():
    """Its edges fix the direction no better than how far they are off a plane, over its width."""

    model = GeometryModel()
    w, off = 2e-8, 1e-10
    ids = [model.add_point(*p) for p in ((0, 0, 0), (1, 0, 0), (1, w, off), (0, w, -off))]
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])])
    assert measure(model, EntityRef("face", face), quantity="normal").accuracy == "approximate"


def _unit_square(model, surface=None, spline=False):
    ids = [model.add_point(*p) for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
    first = (model.add_curve(*ids[:2], NurbsCurve(1, (0, 0, 1, 1), ((0, 0, 0), (1, 0, 0)))) if spline
             else model.add_line(*ids[:2]))
    return model.add_face([first] + [model.add_line(ids[k], ids[(k + 1) % 4]) for k in (1, 2, 3)], surface=surface)


def test_a_stored_map_that_is_as_good_as_flat_leaves_no_exact_normal():
    """Such a map can have any slope and any crease between its data; the normal of its edges was called exact."""

    model = GeometryModel()
    face = EntityRef("face", _unit_square(model))
    for step, rise in ((1e-6, 1e-10), (1e-10, 1e-15), (1e-9, 2e-14), (.2, 0.)):
        xs, zs = (0, .5 - step, .5 + step, 1), (0, 0, rise, 0)
        model.set_face_parameterization(face.id, NurbsSurface(
            1, 2, (0, 0, .5 - .1 * min(1., 10 * step), .5 + .1 * min(1., 10 * step), 1, 1), (0, 0, 0, 1, 1, 1),
            tuple(((x, 0, 0), (x, .5, z), (x, 1, 0)) for x, z in zip(xs, zs))))
        made = measure(model, face, quantity="normal")
        assert made.accuracy == "approximate" and "display map with a normal that can vary" in made.note
        assert np.linalg.norm(made.value) == pytest.approx(1.) and made.value[2] > .99
    model = GeometryModel()
    sides = [tuple((x, y, z) for x, z in zip((0, .5 - 1e-6, .5, .75, 1), (0, 2e-11, 0, 0, 0))) for y in (0, 1)]
    face = EntityRef("face", _unit_square(model, RuledSurface(*sides)))
    made = measure(model, face, quantity="normal")
    assert made.accuracy == "approximate" and "as good as flat" in made.note


def test_the_exact_normal_agrees_with_the_display_map():
    model = GeometryModel()
    face = EntityRef("face", _unit_square(model, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))))
    assert measure(model, face, quantity="normal").accuracy == "exact"
    model.set_face_parameterization(face.id, RuledSurface(((0, 0, -.005), (1, 0, .005)), ((0, 1, -.005), (1, 1, .005))))
    made = measure(model, face, quantity="normal")
    assert made.accuracy == "approximate" and "display map" in made.note
    np.testing.assert_allclose(made.value, (0, 0, 1), atol=1e-12)


@pytest.mark.parametrize("shown", [
    Plane((0, 0, -.05), (1, 0, .1), (0, 1, 0)),             # the reviewer's: 0.1 rad off
    Plane((0, 0, 0), (1, 0, 3e-6), (0, 1, 0)),              # a little more than is promised
    Plane((0, 0, -1.5e-6), (1, 0, 3e-6), (0, 1, 0)),        # the same about the middle
    Plane((0, 0, .1), (1, 0, 0), (0, 1, 0)),                # beside it
])
def test_a_plane_for_display_that_is_not_the_stored_one_leaves_no_exact_normal(shown):
    model = GeometryModel()
    face = _unit_square(model, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    model.set_face_parameterization(face, shown)
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate" and "display map" in made.note and "does not follow its surface" in made.note
    np.testing.assert_allclose(made.value, (0, 0, 1), atol=1e-12)


@pytest.mark.parametrize("width, rise, same", [(1e-5, 3e-11, False), (1e-3, 9e-11, True), (1e-3, 9e-10, False), (1., 0., True)])
def test_a_plane_a_face_is_only_shown_on_is_not_the_face(width, rise, same):
    """The edges are the face where no surface is stored: 3e-6 rad off, and called exact."""

    model = GeometryModel()
    ids = model.add_points(((0, 0, 0), (1, 0, 0), (1, width, 0), (0, width, 0)))
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])])
    model.set_face_parameterization(face, Plane((0, 0, 0), (1, 0, 0), (0, width, rise)))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate" and _calculated(made) == same
    assert np.linalg.norm(np.cross(made.value, (0, 0, 1))) <= (1e-6 if same else 1e-12)      # that of the edges


@pytest.mark.parametrize("shown", [True, False])
def test_the_narrow_end_of_a_nearly_flat_face_is_steeper_than_the_rest(shown):
    """5.6e-6 rad off: a corner 1e-10 off the plane, beside an edge 1e-5 long."""

    w, dz, u, v = 1e-5, 1e-10, 1e-5, .5
    model = GeometryModel()
    ids = model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, w, dz)))
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])])
    if shown:                       # its middle is in the narrow end
        model.set_face_parameterization(face, Plane((0, 0, 0), (2 * u, 0, 0), (0, 2 * v * (w + (1 - w) * u), 0)))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate" and "not to rounding" in made.note


def test_a_squeezed_map_of_a_nearly_flat_face_leaves_no_exact_normal():
    """1e-5 rad off, a metre from every edge: the middle of the map is squeezed together to 1e-5."""

    model = GeometryModel()
    dx, dz = 1e-5, 1e-10
    low = [(0, 0, 0), (.5 - dx / 2, -.5, 0), (.5 + dx / 2, .5, dz), (1, 0, dz)]
    ids = model.add_points(low + [(x, y + 3, z) for x, y, z in reversed(low)])
    face = model.add_face_from_loop([OrientedEdge(model.add_line(a, b), True) for a, b in zip(ids, ids[1:] + ids[:1])],
                                    corners=(0, 3, 4, 7))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate" and "not to rounding" in made.note


def test_a_plane_that_was_rejected_is_not_sampled():
    """The normal 1e-4 off, and a point 5e-5 above the face at 3e-11 from it."""

    model = GeometryModel()
    ids = model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (.5, .5, 5e-5)))
    lines = [model.add_line(a, b) for a, b in zip(ids[:4], ids[1:4] + ids[:1])]
    face, above = EntityRef("face", model.add_face(lines)), EntityRef("vertex", ids[4])
    model.set_face_parameterization(face.id, Plane((0, 0, 0), (1, 0, 0), (0, 1, 1e-4)))
    made = measure(model, face, quantity="normal")
    assert made.accuracy == "approximate" and "display map" in made.note
    np.testing.assert_allclose((*made.value, made.witnesses[0][2]), (0, 0, 1, 0), atol=1e-12)
    away = measure(model, (above, face))
    assert away.value == pytest.approx(5e-5, abs=1e-12) and away.witnesses[1][2] == pytest.approx(0, abs=1e-12)
    bow = EntityRef("edge", model.add_spline(ids[4], [model.add_point(.6, .6, 1)], model.add_point(.7, .5, 1)))
    assert measure(model, (bow, face)).value == pytest.approx(5e-5, abs=1e-9)           # sampled: the same plane


def test_a_cylinder_for_display_with_a_skew_frame_is_not_the_stored_one():
    """3.7e-4 off the cylinder, with the same origin, axis, height and radius."""

    model = GeometryModel()
    stored = Cylinder((0, 0, 0), (1, 1, 1), (1, -1, 0), 1, 1, -.5, 1)
    arcs = [EllipticArc(tuple(v * stored.axis), tuple(stored.radial_direction), tuple(stored.circumferential_direction), -.5, 1)
            for v in (0, 1)]
    a, b, c, d = (model.add_point(*arc.evaluate(t)) for arc in arcs for t in (0, 1))
    face = model.add_face((model.add_curve(a, b, arcs[0]), model.add_line(b, d), model.add_curve(c, d, arcs[1]),
                           model.add_line(c, a)), surface=stored)
    assert _calculated(measure(model, EntityRef("face", face), quantity="normal"))
    model.set_face_parameterization(face, Cylinder(stored.origin, (1, 1, 1), (1 + 1e-14, 1 - 1e-14, 1), 1, 1, -.5, 1))
    try:
        made = measure(model, EntityRef("face", face), quantity="normal")
        assert made.accuracy == "approximate" and not _calculated(made)
    except GeometryError as error:
        assert "display map" in str(error) or "cannot measure the normal" in str(error)


@pytest.mark.parametrize("stored, shown", [
    (Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1e-6, 1, -.5, 1), Cylinder((0, 1e-10, 0), (0, 0, 1), (1, 0, 0), 1e-6, 1, -.5, 1)),
    (Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2, 1e-3, -.5, 1), Cone((0, 0, 0), (0, 1e-8, 1), (1, 0, 0), 1, 2, 1e-3, -.5, 1)),
])
def test_a_cylinder_or_cone_for_display_beside_the_stored_one_is_seen(stored, shown):
    """1e-4 rad off on the thin cylinder; the rim of the shallow cone 7.4e-9 off its surface."""

    model = GeometryModel()
    a, b, c, d, e, f = model.add_points(tuple(stored.evaluate(t, z)) for z in (0, 1) for t in (0, .5, 1))
    face = model.add_face((model.add_arc(a, b, c), model.add_line(c, f), model.add_arc(d, e, f), model.add_line(d, a)), surface=stored)
    ref = EntityRef("face", face)
    assert _calculated(measure(model, ref, quantity="normal"))
    model.set_face_parameterization(face, shown)
    try:
        made = measure(model, ref, quantity="normal")
    except GeometryError as error:
        assert "cannot measure the normal" in str(error)
    else:
        assert made.accuracy == "approximate" and not _calculated(made) and "display map" in made.note


def test_a_cylinder_that_only_touches_the_stored_one_at_the_samples_is_seen():
    """Four turns: every fourth of them, and so all 25 points, on the line the two have in common."""

    model = GeometryModel()
    a, b, c, d, e, g = model.add_points(((1, 0, 0), (.6, .8, 0), (0, 1, 0), (1, 0, 1), (.6, .8, 1), (0, 1, 1)))
    face = model.add_face((model.add_arc(a, b, c), model.add_line(c, g), model.add_arc(d, e, g), model.add_line(d, a)),
                          surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, Q))
    model.set_face_parameterization(face, Cylinder((.3, .4, 0), (0, 0, 1), (.6, .8, 0), .5, 1, 0, 8 * math.pi))
    with pytest.raises(GeometryError, match="cannot measure the normal"):
        measure(model, EntityRef("face", face), quantity="normal")


@pytest.mark.parametrize("shown, same", [
    (Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 0, 1, 0, Q), True),
    (Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, .2, .8, 0, Q), True),          # a part of it
    (Cone((0, 0, 1), (0, 0, -1), (1, 0, 0), 0, 1, 1, 0, -Q), True),          # from the tip down
    (Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1e-5, 1, 0, Q), False),
])
def test_the_normal_of_a_cone_with_its_tip_and_a_display_map(shown, same):
    model = GeometryModel()
    a, b, c, d = model.add_points(((1, 0, 0), (.6, .8, 0), (0, 1, 0), (0, 0, 1)))
    face = model.add_face((model.add_arc(a, b, c), model.add_line(c, d), model.add_line(d, a)),
                          surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 0, 1, 0, Q))
    ref = EntityRef("face", face)
    before = measure(model, ref, quantity="normal")
    np.testing.assert_allclose(before.value, (.5, .5, math.sqrt(.5)), atol=1e-12)
    model.set_face_parameterization(face, shown)
    try:
        made = measure(model, ref, quantity="normal")
    except GeometryError:
        assert not same
        return
    assert made.accuracy == "approximate" and _calculated(made) == same
    x, y, _z = made.witnesses[0]
    if same:
        turned = np.array((x, y, math.hypot(x, y))) / (math.hypot(x, y) * math.sqrt(2))
        assert min(np.linalg.norm(turned - made.value), np.linalg.norm(turned + made.value)) <= 1e-9


@pytest.mark.parametrize("radius, start, same", [(1., 0., True), (1., .1, True), (1. + 1e-6, 0., False)])
def test_a_cylinder_for_display_must_be_the_stored_one(radius, start, same):
    """A part of the same cylinder may stand in for it; another one touches it at most."""

    model = GeometryModel()
    face = _quarter_shell(model)
    model.set_face_parameterization(face.id, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), radius, 1, start, Q))
    if same:
        assert _calculated(measure(model, face, quantity="normal"))
    else:
        try:
            made = measure(model, face, quantity="normal")
            assert made.accuracy == "approximate" and not _calculated(made)
        except GeometryError as error:
            assert "display map" in str(error)


@pytest.mark.parametrize("far, radius", [(10, 8e-8), (1000, 8e-6), (1000, 1e-7)])
def test_a_slightly_skew_frame_does_not_turn_an_exact_normal(far, radius):
    """1.6e-6 rad off: a skew of 1.3e-14, over 10 m along the axis, beside a radius of 8e-8."""

    model = GeometryModel()
    axis = np.array((1., 1., 0.)) / math.sqrt(2)
    support = Cylinder(tuple(-far * axis), (1, 1, 0), (1, 1, .025), radius, 4 * far, 0, math.pi)
    rings = [EllipticArc(z * axis, (0, 0, radius), radius * support.circumferential_direction, 0, math.pi) for z in (-.01, .01)]
    a, b, c, d = (model.add_point(*arc.evaluate(t)) for arc in rings for t in (0, 1))
    face = model.add_face([model.add_curve(a, b, rings[0]), model.add_line(b, d), model.add_curve(c, d, rings[1]),
                           model.add_line(c, a)], surface=support)
    try:
        made = measure(model, EntityRef("face", face), quantity="normal")
    except GeometryError as error:
        assert "cannot measure the normal" in str(error)
        return
    point = np.array(made.witnesses[0])
    radial = point - (point @ axis) * axis
    error = np.linalg.norm(np.cross(radial / np.linalg.norm(radial), made.value))
    assert made.accuracy == "approximate" and (not _calculated(made) or error <= 1e-6)


def test_a_narrow_span_of_the_display_map_leaves_no_exact_normal():
    model = GeometryModel()
    face = _unit_square(model, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    d, w = 2**-30, 2**-26
    model.set_face_parameterization(face, NurbsSurface(
        1, 2, (0, 0, .5 - w, .5 + w, 1, 1), (0, 0, 0, 1, 1, 1),
        tuple(((x, 0, 0), (x, .5, z), (x, 1, 0)) for x, z in zip((0, .5 - d, .5 + d, 1), (0, -1e-14, 1e-14, 0)))))
    assert measure(model, EntityRef("face", face), quantity="normal").accuracy == "approximate"


def test_the_witness_of_a_normal_is_on_the_stored_plane():
    """0.1 mm off it, on the display map."""

    model = GeometryModel(tolerance=TolerancePolicy(length=1e-3))
    face = _unit_square(model, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    model.set_face_parameterization(face, Plane((0, 0, 1e-4), (1, 0, 0), (0, 1, 0)))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert _calculated(made) and made.witnesses[0][2] == 0. and made.value == (0., 0., 1.)


def test_a_cylinder_with_a_skew_frame_has_no_exact_normal():
    model, face, _support = _skew_cylinder()
    assert measure(model, face, quantity="normal").accuracy == "approximate"


def test_a_thin_cylinder_with_a_far_origin_has_no_exact_normal():
    """3.4e-6 off: the direction from the axis is lost in the distance to the stored origin."""

    model = GeometryModel()
    support = Cylinder((-50000, -50000, 0), (1, 1, 0), (0, 0, 1), 1e-6, 100000 * math.sqrt(2), 0, Q)
    u, v = support.radial_direction, support.circumferential_direction
    arcs = [EllipticArc(z * support.axis, 1e-6 * u, 1e-6 * v, 0, Q) for z in (-.01, .01)]
    a, b, c, d = (model.add_point(*arc.evaluate(t)) for arc in arcs for t in (0., 1.))
    face = model.add_face([model.add_curve(a, b, arcs[0]), model.add_line(b, d), model.add_curve(c, d, arcs[1]),
                           model.add_line(c, a)], surface=support)
    try:
        assert measure(model, EntityRef("face", face), quantity="normal").accuracy == "approximate"
    except GeometryError as error:
        assert "cannot measure the normal of face" in str(error)


def test_nearly_parallel_directions_leave_no_exact_normal():
    """1.7e-5 off: the cross product of the two directions of the plane cancels."""

    model = GeometryModel()
    u = np.array((.9, 1.1, 1.3))
    v = -u + 1e-12 * np.array((1, 2, 4))
    normal = np.cross(u, u + v)
    normal /= np.linalg.norm(normal)
    a = u / np.linalg.norm(u)
    b = np.cross(normal, a)
    ids = [model.add_point(*(4e-7 * (x * a + y * b))) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    face = model.add_face([model.add_line(p, q) for p, q in zip(ids, ids[1:] + ids[:1])],
                          surface=Plane(tuple(-(u + v) / 2), tuple(u), tuple(v)))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate" and "nearly parallel" in made.note


@pytest.mark.parametrize("size", [1e90, 1e150])
def test_a_normal_is_a_unit_vector_or_refused(size):
    """(0, 0, 0): the length of the cross product overflows."""

    model = GeometryModel()
    p = ((0, 0, 0), (size, 0, 0), (size, size, size / 4), (0, size, 0))
    ids = [model.add_point(*x) for x in p]
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                          surface=RuledSurface(p[:2], p[3:1:-1]))
    try:
        made = measure(model, EntityRef("face", face), quantity="normal")
    except GeometryError as error:
        assert "cannot measure the normal of face" in str(error)
    else:
        np.testing.assert_allclose(made.value, np.array((-1, -1, 8)) / math.sqrt(66), atol=1e-6)


def test_a_sampled_normal_is_that_of_the_stored_plane():
    """(1, 0, 0) for a horizontal plate, from a display map that stands on it."""

    model = GeometryModel()
    face = _unit_square(model, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), spline=True)
    assert measure(model, EntityRef("face", face), quantity="normal").value == (0., 0., 1.)
    model.set_face_parameterization(face, Plane((.5, 0, -.5), (0, 1, 0), (0, 0, 1)))
    made = measure(model, EntityRef("face", face), quantity="normal")      # the plate's, whose side such a map does not tell
    assert made.accuracy == "approximate" and "its side is uncertain" in made.note
    np.testing.assert_allclose(np.abs(made.value), (0., 0., 1.), atol=1e-12)
    model.set_face_parameterization(face, Plane((0, 0, 0), (0, 1, .1), (1, 0, 0)))
    np.testing.assert_allclose(measure(model, EntityRef("face", face), quantity="normal").value, (0., 0., -1.), atol=1e-12)


def test_other_quantities_state_no_accuracy():
    made = _Built()
    face = made.plate(RECTANGLE)
    edge = EntityRef("edge", min(made.model.edges))
    for reference, quantity in ((face, "area"), (face, "centroid"), (face, "perimeter"), (edge, "length")):
        result = measure(made.model, reference, quantity=quantity)
        assert result.accuracy is None and result.note == ""


@pytest.mark.parametrize("dz", [6e-10, 0.])
def test_the_normal_is_checked_at_the_point_it_is_given_at(dz):
    """7.5e-6 rad off: a hole at the middle, where the slope was looked at, and a steeper strip beside it."""

    model = GeometryModel()

    def loop(points):
        ids = model.add_points(points)
        return [OrientedEdge(model.add_line(a, b), True) for a, b in zip(ids, ids[1:] + ids[:1])]

    a, y, dx = .592923, 1e5, 8e-5
    low = [(0, y, 0), (.2, y - 1, 0), (a - dx / 2, y - .4, 0), (a + dx / 2, y + .4, dz), (1, y, dz)]
    face = model.add_face_from_loop(loop(low + [(x, b + 3, z) for x, b, z in reversed(low)]), corners=(0, 4, 5, 9))
    x, b, z = model.face_point(face, .5, .5)
    trim_face(model, face, [loop([(x - .06, b - .06, z), (x - .06, b + .06, z), (x + .06, b + .06, z), (x + .06, b - .06, z)])])
    made = measure(model, EntityRef("face", face), quantity="normal")
    (x, b, _z) = made.witnesses[0]
    slope = dz / dx if a - dx / 2 < x < a + dx / 2 else 0.
    off = np.linalg.norm(np.cross(made.value, np.array((-slope, 0, 1)) / math.hypot(slope, 1)))
    assert made.accuracy == "approximate" and (off <= 1e-6 or not _calculated(made))
    if dz == 0.:
        assert _calculated(made) and made.value == (0., 0., 1.)


@pytest.mark.parametrize("outline, hole, how", [
    (RECTANGLE, None, "exact"), (RECTANGLE, [(1.5, 1, 0), (2.5, 1, 0), (2.5, 2, 0), (1.5, 2, 0)], "exact"), (L_SHAPE, None, "calculated"),
    ([(0, 0, 0), (2, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)], None, "calculated"),
    ([(0, 0, 0), (9, 0, 0), (9, 5, 0), (8, 5, 0), (8, 1, 0), (1, 1, 0), (1, 5, 0), (0, 5, 0)], None, "calculated")])
def test_without_a_stored_surface_a_normal_is_exact_where_each_side_is_one_edge(outline, hole, how, frame):
    made = _Built(frame)
    face = made.plate(outline, surface=None) if hole is None else made.plate(outline, [hole], surface=None)
    if type(made.model.faces[face.id].surface) is Plane:
        made.model._put_entity("face", replace(made.model.faces[face.id], surface=CoonsSurface()))  # noqa: SLF001
    value, _point = _normal(made.model, face, how)
    assert abs(float(value @ made.turn[:, 2])) == pytest.approx(1., abs=1e-12)
    if how != "exact":
        assert "not one straight edge" in measure(made.model, face, quantity="normal").note


def test_without_a_stored_surface_a_side_that_is_an_arc_leaves_no_exact_normal():
    model = GeometryModel()
    a, b, c, d = model.add_points([(0, 0, 0), (2, 0, 0), (2, 3, 0), (0, 3, 0)])
    arc = EllipticArc((1, 0, 0), (-1, 0, 0), (0, -1, 0), 0., math.pi)
    face = model.add_face([model.add_curve(a, b, arc), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)])
    value, _point = _normal(model, EntityRef("face", face), "calculated")
    np.testing.assert_allclose(value, (0., 0., 1.), atol=1e-12)


def _around(model, points, corners):
    """A face without a stored surface, on straight edges round these points."""

    ids = model.add_points(points)
    edges = [OrientedEdge(model.add_line(a, b), True) for a, b in zip(ids, ids[1:] + ids[:1])]
    return model.add_face_from_loop(edges, corners=corners)


def test_the_point_of_an_exact_normal_is_the_one_the_normal_was_checked_at():
    """Its foot on the plane of the edges was given instead, 1.1e-9 beside the face's own map."""

    model, h = GeometryModel(), 8e-10
    face = _around(model, [(x, y + 1e5, z) for x, y, z in (
        (0, 0, 0), (.25, 0, h), (.75, 0, h), (1, 0, 0), (1, .25, h), (1, .75, h),
        (1, 1, 0), (.75, 1, h), (.25, 1, h), (0, 1, 0), (0, .75, h), (0, .25, h))], (0, 3, 6, 9))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert _calculated(made) and made.value == (0., 0., 1.)
    assert made.witnesses[0] == tuple(model.face_point(face, .5, .5).tolist())


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("h", [2e-10, 0.])
def test_a_normal_at_a_crease_from_a_joint_is_not_exact(h, turned):
    """1e-5 rad on either side of a crease from joint to joint, and level in the mean of the two."""

    model, y, d = GeometryModel(), 1e5, 2e-5
    low = [(0, y, 0), (.5 - d, y - .5, 0), (.5, y, h), (.5 + d, y + .5, 0), (1, y, 0)]
    points = low + [(x, b + 3, z) for x, b, z in reversed(low)]
    face = _around(model, *((points[4:] + points[:4], (0, 1, 5, 6)) if turned else (points, (0, 4, 5, 9))))
    made = measure(model, EntityRef("face", face), quantity="normal")
    np.testing.assert_allclose(made.value, (0., 0., 1.), atol=1.1e-5)
    assert made.accuracy == "approximate" and "not one straight edge" in made.note


def _short_edges():
    """130 edges on a side, and between the two shortest ones at the middle a slope of 1.5e-5 rad."""

    d, s = 2.**-32, 2.**-22
    left = [(0, 0, 0)] + [(i / 256, (-1)**i, 0) for i in range(1, 64)] + [(.5 - d, -s, 0)]
    return left + [(.5, 0, 2.**-48)] + [(1 - x, -y, z) for x, y, z in left[::-1]]


def _opposite_joints():
    """2.9e-6 rad between two joints that nearly meet across the face."""

    y, d = 1e5, 2e-5
    return [(0, y, 0), (.5 - d, y - .5, 0), (.5, y, 4.4e-11), (.5 + d, y + .5, 0), (1, y, 0)]


@pytest.mark.parametrize("low, top", [
    (_short_edges(), None), (_opposite_joints(), [(x, y - (1e-9 if x == .5 else 0), -z) for x, y, z in _opposite_joints()]),
    ([(0, 0, 0), (.75, 0, 0), (.6, .2, 0), (1, .5, 0)], None)])            # folded back: upside down on one side of the fold
def test_no_normal_is_exact_beside_a_crease_or_a_fold(low, top):
    model = GeometryModel()
    points = low + [(x, y + 3, z) for x, y, z in reversed(top or low)]
    with model.transaction():
        face = _around(model, points, (0, len(low) - 1, len(low), 2 * len(low) - 1))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate" and "not one straight edge" in made.note
    np.testing.assert_allclose(made.value, (0., 0., 1.), atol=1e-6)


@pytest.mark.parametrize("knot", [.1, .01, 1 / 3])
def test_the_side_of_a_face_is_read_where_its_normal_is_given(knot):
    """A folded strip: the middle of the display map is on another leg than the middle of the face's own map."""

    model, profile = GeometryModel(), [(0, 0), (4, 0), (4, 1), (2, 1)]
    face = _around(model, [(x, y, z) for y, row in ((0, profile), (1, profile[::-1])) for x, z in row], (0, 3, 4, 7))
    reference = EntityRef("face", face)
    plain = measure(model, reference, quantity="normal")
    model.set_face_parameterization(face, NurbsSurface(
        1, 1, (0, 0, knot, 2 * knot, 1, 1), (0, 0, 1, 1), tuple(((x, 0, z), (x, 1, z)) for x, z in profile)))
    made = measure(model, reference, quantity="normal")
    x, _y, z = made.witnesses[0]
    assert z == 0. and made.accuracy == "approximate"
    shown = model.face_normal_many(face, ((knot * x / 4, .5),))[0]
    np.testing.assert_allclose(made.value, shown, atol=1e-9)
    np.testing.assert_allclose(made.value, plain.value, atol=1e-9)


@pytest.mark.parametrize("lift", [5e-7, 0.])
def test_a_point_off_the_stored_plane_is_told(lift):
    """Edges too far off the plane to be sampled in it: the points are those of the display map, also for a plane."""

    model = GeometryModel(tolerance=TolerancePolicy(surface_residual=1e-5))
    ids = model.add_points([(0, 0, 2e-6), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                          surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    model.set_face_parameterization(face, Plane((0, 0, lift), (1, 0, 0), (0, 1, 0)))
    point = EntityRef("vertex", model.add_point(.5, .5, lift))
    reference = EntityRef("face", face)
    for made in (measure(model, (point, reference)), measure(model, reference, quantity="normal")):
        assert made.accuracy == "approximate" and "display map of face" in made.note


def test_a_point_on_the_stored_plane_is_not_said_to_be_off_it():
    model = GeometryModel()
    face = _unit_square(model, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), spline=True)
    model.set_face_parameterization(face, Plane((0, 0, 0), (0, 1, 0), (1, 0, 0)))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate" and "can be on the display map" not in made.note


@pytest.mark.parametrize("surface", [None, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))])
def test_the_side_of_a_flat_face_is_read_where_its_normal_is_given(surface):
    """The display map makes a loop above the plate and is upside down at its own middle, at the top of the loop."""

    model = GeometryModel()
    face = _unit_square(model, surface, spline=surface is not None)
    profile = [(0, 0), (.7, 0), (.7, .3), (.3, .3), (.3, .01), (1, .01), (1, 0)]
    ends = (0, 0, .4, .45, .55, .6, .9, 1, 1)
    model.set_face_parameterization(face, NurbsSurface(
        1, 1, ends, (0, 0, 1, 1), tuple(((x, 0, z), (x, 1, z)) for x, z in profile)))
    assert model.face_normal(face, .5, .5)[2] < -.9
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate"
    np.testing.assert_allclose(made.value, (0., 0., 1.), atol=1e-9)


def _shown_on_strips(knots, profile, surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))):
    model = GeometryModel()
    face = _unit_square(model, surface)
    model.set_face_parameterization(face, NurbsSurface(
        1, 1, knots, (0, 0, 1, 1), tuple(((x, 0, z), (x, 1, z)) for x, z in profile)))
    return model, face, measure(model, EntityRef("face", face), quantity="normal")


@pytest.mark.parametrize("width", [.0005, 1e-6])
def test_the_side_is_not_read_from_a_part_of_the_display_map_that_is_only_near(width):
    """The part on the plate is a narrow strip of the map; the rest comes back upside down 5e-7 above it."""

    model, face, made = _shown_on_strips((0, 0, width, 2 * width, 1, 1), [(0, 0), (1, 0), (1, 5e-7), (0, 5e-7)])
    assert "its side is uncertain" in made.note         # it turns over there
    np.testing.assert_allclose(np.abs(made.value), (0., 0., 1.), atol=1e-12)
    assert made.value[2] > 0. or width < 1e-5           # narrower than the search can follow
    assert model.face_normal_many(face, ((width * made.witnesses[0][0], .5),))[0][2] > .9


@pytest.mark.parametrize("ends", [(0, 1), (1, 0)])
@pytest.mark.parametrize("lift", [0., 5e-7, .1])
def test_a_side_is_that_of_a_display_map_that_does_not_turn_over(lift, ends):
    _model, _face, made = _shown_on_strips((0, 0, 1, 1), [(x, lift) for x in ends])
    assert made.accuracy == "approximate" and made.value == (0., 0., 1. if ends == (0, 1) else -1.)
    assert "its side is uncertain" not in made.note


@pytest.mark.parametrize("off", [0., 1e-13, 1e-11, 1e-9])
def test_a_notched_plate_is_not_measured_in_its_notch(off):
    """Its own map folds over the notch; a corner off the plane by more than rounding had the plate sampled by that map."""

    model = GeometryModel()
    outline = [(0, 0), (4, 0), (4, 3), (3, 3), (3, 1), (1, 1), (1, 3), (0, 3)]
    ids = model.add_points([(x, y, off * (k == 3)) for k, (x, y) in enumerate(outline)])
    face = EntityRef("face", model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])]))
    x, y, _z = measure(model, face, quantity="normal").witnesses[0]
    assert 0. <= x <= 4. and 0. <= y <= 3. and not (1. < x < 3. and y > 1.)
    assert _on(model, face, (2, 2.2, 0)) == pytest.approx(1., abs=1e-6)
    assert _on(model, face, (2, 2.2, .3)) == pytest.approx(math.hypot(1., .3), abs=1e-6)


def test_a_slightly_warped_plate_with_a_re_entrant_corner_is_not_flattened():
    """Its own map turns over beyond that corner, outside the plate: 3.5e-7 off for a point of the map."""

    model = GeometryModel()
    ids = model.add_points([(0, 0, 0), (2, 0, 0), (.5, .5, 2e-6), (0, 2, 0)])
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])])
    assert _on(model, EntityRef("face", face), model.face_point(face, .125, .125)) <= 1e-12
    made = measure(model, EntityRef("face", face), quantity="normal")
    x, y, _z = made.witnesses[0]
    assert x > 0. and y > 0. and (x + 3. * y < 2. or 3. * x + y < 2.) and made.value[2] == pytest.approx(1.)


@pytest.mark.parametrize("inner", [.99, .9, .5])
def test_a_nearly_flat_gusset_is_not_measured_beyond_its_re_entrant_corner(inner):
    """Its own map turns over only just beyond that corner."""

    model = GeometryModel()
    ids = model.add_points([(0, 0, 0), (2, 0, 0), (inner, inner, 2e-6), (0, 2, 0)])
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])])
    x, y, z = inner + .01, inner + .01, 2e-6
    assert _on(model, EntityRef("face", face), (x, y, z)) == pytest.approx(
        ((2 - inner) * (x - inner) + inner * (y - inner)) / math.hypot(2 - inner, inner), abs=1e-6)


@pytest.mark.parametrize("display", [True, False])
def test_a_map_without_a_normal_at_its_middle_does_not_refuse_the_normal(display):
    """A slightly warped plate with jogged ends; with a display map, that tells the side."""

    model = GeometryModel()
    low = [(-1.5, -4, 2e-6), (.5, -1, 0), (0, -2, 0), (0, -6, 0), (-.5, -7, 0), (1.5, -4, 2e-6)]
    face = _around(model, low + [(x, -y, z) for x, y, z in reversed(low)], (0, 5, 6, 11))
    if display:
        model.set_face_parameterization(face, Plane((-1.5, -4, 0), (3, 0, 0), (0, 8, 0)))
    made = measure(model, EntityRef("face", face), quantity="normal")
    np.testing.assert_allclose(np.abs(made.value), (0., 0., 1.), atol=1e-5)
    assert made.accuracy == "approximate" and (made.value[2] > 0. if display else "its side is uncertain" in made.note)


def test_a_side_is_uncertain_where_the_map_folds_at_its_middle():
    """Mirrored jogs with an arc in each: one side up on the left of the middle and the other on its right."""

    model = GeometryModel()
    low = [(-1.5, -4, 0), (.5, -1, 0), (0, -2, 0), (0, -6, 0), (-.5, -7, 0), (1.5, -4, 0)]
    ids = model.add_points(low + [(x, -y, z) for x, y, z in reversed(low)])
    edges = [OrientedEdge(model.add_arc(a, model.add_point(.25, -4 if k == 2 else 4, 0), b) if k in (2, 8) else model.add_line(a, b), True)
             for k, (a, b) in enumerate(zip(ids, ids[1:] + ids[:1]))]
    face = model.add_face_from_loop(edges, corners=(0, 5, 6, 11))
    left, right = model.face_normal_many(face, [(.499, .5), (.501, .5)])
    assert left[2] > .9 and right[2] < -.9
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.accuracy == "approximate" and abs(made.value[2]) > .9 and "its side is uncertain" in made.note


def test_a_part_of_the_display_map_that_crosses_the_point_upside_down_leaves_the_side_uncertain():
    _model, _face, made = _shown_on_strips((0, 0, .5, .65, .7, 1, 1), [(0, 0), (.45, 0), (1, 0), (1, .055), (0, -.045)])
    assert abs(made.value[2]) == 1. and "its side is uncertain" in made.note


def test_the_side_read_from_a_ruled_display_map_is_said_to_be_so():
    model, p = GeometryModel(), [(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)]
    ids = model.add_points(p)
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])], surface=RuledSurface(p[:2], p[3:1:-1]))
    assert "its side is" not in measure(model, EntityRef("face", face), quantity="normal").note
    model.set_face_parameterization(face, RuledSurface(p[3:1:-1], p[:2]))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert made.value[2] < 0. and "its side is that of the display map of face" in made.note


def test_a_side_read_from_a_display_map_is_never_said_to_be_more_than_sampled():
    """The part on the plate is a millionth of the map, and its weights leave it to one end of that: the search can miss it."""

    model, weight = GeometryModel(), .001
    face = _unit_square(model, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    model.set_face_parameterization(face, NurbsSurface(
        1, 1, (0, 0, 1e-6, 2e-6, 1, 1), (0, 0, 1, 1), tuple(((x, 0, z), (x, 1, z)) for x, z in ((0, 0), (1, 0), (1, 5e-7), (0, 5e-7))),
        ((weight, weight), (1, 1), (1, 1), (1, 1))))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert abs(made.value[2]) == pytest.approx(1.) and "its side is that of the display map of face" in made.note and "as far as that was sampled" in made.note


@pytest.mark.parametrize("radius, long", [(1., 10.), (.001, 2.)])
def test_a_bend_of_the_display_map_is_not_taken_for_a_turn(radius, long):
    """Three quarters of a long tube, shown on the same tube as a NURBS surface: a quarter turn on, it faces away from the point."""

    model, turn = GeometryModel(), 1.5 * math.pi
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), radius, long, 0., turn)

    def at(angle, z):
        return model.add_point(radius * math.cos(angle), radius * math.sin(angle), z)

    a, b, c, d = at(0, 0), at(turn, 0), at(turn, long), at(0, long)
    face = model.add_face([model.add_arc(a, at(turn / 2, 0), b), model.add_line(b, c), model.add_arc(c, at(turn / 2, long), d),
                           model.add_line(d, a)], surface=support)
    model.set_face_parameterization(face, cylinder_to_nurbs(support))
    made = measure(model, EntityRef("face", face), quantity="normal")
    x, y, _z = made.witnesses[0]
    np.testing.assert_allclose(made.value, (x / radius, y / radius, 0.), atol=1e-5)
    assert made.accuracy == "approximate" and "uncertain" not in made.note


def test_a_strip_that_turns_over_a_few_nanometres_above_the_face_leaves_the_side_uncertain():
    """At a northing of 1e6 the search takes the strip above for the one on the plate."""

    model, y = GeometryModel(), 1e6
    ids = model.add_points([(0, y, 0), (1, y, 0), (1, y + 1, 0), (0, y + 1, 0)])
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                          surface=Plane((0, y, 0), (1, 0, 0), (0, 1, 0)))
    profile = [(0, 0), (0, 0), (1, 0), (1, 5e-9), (.8, 5e-9), (0, 5e-9), (0, 5e-9)]
    model.set_face_parameterization(face, NurbsSurface(
        1, 1, (0, 0, .485, .49, .493, .495, .505, 1, 1), (0, 0, 1, 1), tuple(((x, y, z), (x, y + 1, z)) for x, z in profile)))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert abs(made.value[2]) == pytest.approx(1.) and "its side is uncertain" in made.note


def test_a_display_map_without_an_inverse_does_not_refuse_the_normal():
    """The same warped patch as a NURBS surface: the trim is read on the stored surface then."""

    model, p = GeometryModel(), [(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)]
    ids = model.add_points(p)
    face = EntityRef("face", model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                                            surface=RuledSurface(p[:2], p[3:1:-1])))
    ends = (0, 0, 1, 1)
    for turned, controls in ((1, ((p[0], p[3]), (p[1], p[2]))), (-1, ((p[0], p[1]), (p[3], p[2])))):
        model.set_face_parameterization(face.id, NurbsSurface(1, 1, ends, ends, controls))
        made = measure(model, face, quantity="normal")
        assert made.accuracy == "approximate" and "uncertain" not in made.note and "can be on the display" not in made.note
        np.testing.assert_allclose(made.value, turned * np.array((-1, -1, 2)) / math.sqrt(6), atol=1e-6)
        np.testing.assert_allclose(made.witnesses[0], (.5, .5, .25), atol=1e-9)
    apart = measure(model, (EntityRef("vertex", model.add_point(.5 - .1, .5 - .1, .25 + .2)), face))
    assert apart.accuracy == "approximate" and apart.value == pytest.approx(math.sqrt(.06), abs=1e-6)


def test_the_side_of_a_face_without_a_display_map_is_not_blamed_on_one():
    """Jogged sides, on which the face's own map stands nearly upright at its middle."""

    model = GeometryModel()
    low = [(0, 1e6, 0), (.5, 1e6 - .25, 0), (.5, 1e6 + .25, 1e-9), (1, 1e6, 1e-9)]
    face = _around(model, low + [(x, y + 3, z) for x, y, z in reversed(low)], (0, 3, 4, 7))
    made = measure(model, EntityRef("face", face), quantity="normal")
    assert "its side is uncertain" in made.note and "display" not in made.note


def test_a_point_on_an_edge_is_not_said_to_be_on_the_display_map():
    model = GeometryModel(tolerance=TolerancePolicy(surface_residual=1e-5))
    ids = model.add_points([(0, 0, 2e-6), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    face = model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                          surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    model.set_face_parameterization(face, Plane((0, 0, 5e-7), (1, 0, 0), (0, 1, 0)))
    made = measure(model, (EntityRef("vertex", ids[0]), EntityRef("face", face)))
    assert made.value == 0. and made.witnesses[1] == (0., 0., 2e-6) and "display map" not in made.note


def test_a_side_is_uncertain_where_the_display_map_lies_on_the_face_both_ways_up():
    _model, _face, made = _shown_on_strips((0, 0, .4, .6, 1, 1), [(0, 0), (1, 0), (1, 0), (0, 0)])
    assert made.accuracy == "approximate" and abs(made.value[2]) == 1. and "its side is uncertain" in made.note


@pytest.mark.parametrize("surface", [None, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))])
def test_a_degenerate_part_of_the_display_map_elsewhere_does_not_refuse_the_normal(surface):
    """The map ends in a line above the plate, where it has no normal; on the plate it has one."""

    model, face, made = _shown_on_strips((0, 0, .8, .84, .86, .91, 1, 1), [
        (0, 0), (.8, 0), (1, 0), (1, 1 / 128), (.5, 1 / 128), (.5, 1 / 128)], surface)
    assert model.face_normal(face, .5, .5).tolist() == [0., 0., 1.]
    assert made.accuracy == "approximate" and made.value == (0., 0., 1.)
    np.testing.assert_allclose(made.witnesses[0], (.5, .5, 0.), atol=1e-12)


def test_the_middle_of_a_display_map_that_stands_on_the_face_does_not_refuse_the_normal():
    """Upright at its own middle, and level where the face is."""

    _model, _face, made = _shown_on_strips((0, 0, .4, .6, 1, 1), [(0, 0), (1, 0), (1, 1), (0, 1)])
    assert made.accuracy == "approximate" and made.value == (0., 0., 1.) and "its side is uncertain" not in made.note


def test_a_point_on_a_flat_stored_map_is_not_said_to_be_off_it():
    """A flat ruled surface is sampled in its plane, and its display map 0.1 above it takes no part."""

    model = GeometryModel()
    p = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    v = model.add_points(p)
    edges = [model.add_curve(*v[:2], NurbsCurve(1, (0, 0, 1, 1), p[:2]))] + [model.add_line(v[i], v[(i + 1) % 4]) for i in (1, 2, 3)]
    face = EntityRef("face", model.add_face(edges, surface=RuledSurface(p[:2], p[3:1:-1])))
    model.set_face_parameterization(face.id, Plane((0, 0, .1), (1, 0, 0), (0, 1, 0)))
    point = EntityRef("vertex", model.add_point(.5, .5, .1))
    apart, normal = measure(model, (point, face)), measure(model, face, quantity="normal")
    assert apart.value == pytest.approx(.1, abs=1e-12) and normal.value == (0., 0., 1.)
    for made in (apart, normal):
        assert made.witnesses[-1][2] == 0. and "can be on the display map" not in made.note and "uncertain" not in made.note
