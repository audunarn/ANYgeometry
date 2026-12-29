"""The normal of a face on the side of its middle, also where the map of the face folds."""
import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from anygeometry.errors import GeometryError
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc
from anygeometry.model import GeometryModel
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry import oriented_normals
from anygeometry.oriented_normals import flat_face_normal, oriented_face_normal
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, Plane, RuledSurface

INWARD = ((0., 0., 0.), (4., 0., 0.), (1., 1., 0.), (0., 4., 0.))


def _turned(seed):
    return np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]


def _plate(corners, via=None, turn=None, shift=(0., 0., 0.), backwards=False):
    """A plate by its four corners; the first side is an arc through ``via`` if that is given."""
    g = GeometryModel()
    turn = np.eye(3) if turn is None else turn

    def point(at):
        return g.add_point(*map(float, turn @ np.asarray(at, dtype=float) + shift))

    a, b, c, d = map(point, corners)
    edges = [g.add_line(a, b) if via is None else g.add_arc(a, point(via), b), g.add_line(b, c), g.add_line(c, d), g.add_line(d, a)]
    return g, g.add_face(edges[::-1] if backwards else edges), edges


def _places(g, face, edges):
    """The local coordinates of points along the edges of a face."""
    return [g.face_local_uv(face, at) for edge in edges for at in g.sample_edge(edge, np.array((.1, .5, .9)))]


@pytest.mark.parametrize("place", range(4))
@pytest.mark.parametrize("backwards", (False, True))
@pytest.mark.parametrize("far", (0., 1000.))
def test_a_flat_plate_with_an_inward_corner_has_one_normal(place, backwards, far):
    corners = INWARD[place:] + INWARD[:place]
    turn = _turned(place)
    g, face, edges = _plate(corners, turn=turn, shift=(far, far, -far), backwards=backwards)
    middle = g.face_normal(face, .5, .5)
    assert abs(float(middle @ turn[:, 2])) == pytest.approx(1., abs=1e-6)
    for uv in [*_places(g, face, edges), *((u, v) for u in (0., .5, 1.) for v in (0., .5, 1.)), (.2, .9)]:
        np.testing.assert_array_equal(oriented_face_normal(g, face, *uv), middle)


def test_the_map_of_such_a_plate_turns_over():
    """The reason for this module: an ordinary flat plate, and a stiffener on its edge from (4, 0) to (1, 1)."""
    g, face, edges = _plate(INWARD, via=(2., -.2, 0.))
    uv = g.face_local_uv(face, (2.5, .5, 0.))
    np.testing.assert_allclose(g.face_normal(face, .5, .5), (0., 0., 1.), atol=1e-9)
    np.testing.assert_allclose(g.face_normal_many(face, [uv])[0], (0., 0., -1.), atol=1e-9)
    np.testing.assert_allclose(oriented_face_normal(g, face, *uv), (0., 0., 1.), atol=1e-9)


def test_an_arc_deep_into_a_flat_plate_or_far_out_of_it_changes_nothing():
    for depth in np.linspace(-1.5, 3.25, 20):
        g, face, edges = _plate(((0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.)), via=(2., depth, 0.) if depth else None)
        middle = g.face_normal(face, .5, .5)
        for uv in _places(g, face, edges):
            np.testing.assert_array_equal(oriented_face_normal(g, face, *uv), middle)


@pytest.mark.parametrize("bow, twist", ((0., 1e-6), (0., .001), (0., .1), (.1, 0.), (-.5, 0.), (.5, 0.)))
@pytest.mark.parametrize("far", (0., 1000.))
def test_gentle_plates_that_are_not_flat_stay_on_one_side(bow, twist, far):
    random = np.random.default_rng(5)
    for number in range(15):
        corner = (*random.uniform(.6, 4.5, 2), twist)
        turn = _turned(number)
        g, face, edges = _plate(((0., 0., 0.), (4., 0., 0.), corner, (0., 4., 0.)), None if twist else (2., random.uniform(-.6, .6), bow),
                                turn, (far, -far, far), backwards=bool(number % 2))
        middle = g.face_normal(face, .5, .5)
        for uv in _places(g, face, edges):
            given = oriented_face_normal(g, face, *uv)
            assert float(np.linalg.norm(given)) == pytest.approx(1., abs=1e-12)
            assert float(given @ middle) > .3
            local = g.face_normal_many(face, [uv])[0]
            if abs(float(local @ middle)) > .95:            # it is the normal of the map, up to its sign
                np.testing.assert_allclose(np.abs(given @ local), 1., atol=1e-12)


def test_beside_the_fold_of_a_gentle_plate_the_normal_is_that_of_the_middle():
    """There the map of a plate with a slightly lifted inward corner stands on edge, and turns over beyond it."""
    g, face, _edges = _plate(((0., 0., 0.), (4., 0., 0.), (1., 1., 1e-3), (0., 4., 0.)))
    middle = g.face_normal(face, .5, .5)
    ways = {"map": 0, "turned": 0, "steep": 0}
    for u in (*np.linspace(0., 1., 101), *(1. / 3. + np.linspace(-1e-3, 1e-3, 201))):
        given, local = oriented_face_normal(g, face, u, 1.), g.face_normal_many(face, [(u, 1.)])[0]
        if .69 < abs(float(local @ middle)) < .72:          # 45 degrees, but for the difference between the middle and the mean plane
            continue
        kind = "steep" if abs(float(local @ middle)) < .7 else "map" if float(local @ middle) > 0. else "turned"
        ways[kind] += 1
        if kind != "steep":
            np.testing.assert_array_equal(given, local if kind == "map" else -local)
        else:
            np.testing.assert_array_equal(given, middle)
    assert min(ways.values()) > 0, ways


def _wall(sweep, radius=3., start=0., centre=0.):
    """A plate between two arcs and two straight lines, given by its edges only."""
    g = GeometryModel()

    def at(angle, z):
        return g.add_point(centre + radius * math.cos(angle + start), centre + radius * math.sin(angle + start), z)

    a, b, c, d = at(0., 0.), at(sweep, 0.), at(sweep, 2.), at(0., 2.)
    return g, g.add_face([g.add_arc(a, at(sweep / 2, 0.), b), g.add_line(b, c), g.add_arc(c, at(sweep / 2, 2.), d), g.add_line(d, a)])


@pytest.mark.parametrize("degrees", (30., 90., 135., 180.))
def test_a_wall_between_arcs_has_its_own_normals_up_to_its_edges(degrees):
    g, face = _wall(math.radians(degrees))
    side = None
    for u in np.linspace(0., 1., 9):
        normal, point = oriented_face_normal(g, face, u, .3), g.face_point(face, u, .3)
        outwards = float(normal[:2] @ point[:2]) / 3.
        side = outwards if side is None else side
        assert outwards == pytest.approx(math.copysign(1., side), abs=1e-6)


def test_a_place_more_than_a_right_angle_from_the_middle_is_refused():
    g, face = _wall(math.radians(270.))
    with pytest.raises(GeometryError, match="not clear which side"):
        oriented_face_normal(g, face, 0., .3)
    assert abs(float(oriented_face_normal(g, face, .3, .3) @ g.face_normal(face, .3, .3))) == pytest.approx(1., abs=1e-6)


def test_sides_of_several_edges_are_followed():
    g, face = _several()
    middle = g.face_normal(face, .5, .5)
    assert all(float(oriented_face_normal(g, face, *uv) @ middle) > .9 for uv in _places(g, face, g.edges))


@pytest.mark.parametrize("kind", ("coons", "ruled"))
@pytest.mark.parametrize("corner", ((1., 1., 0.), (3., 3., .5)))
def test_stored_boundaries(kind, corner):
    """Flat with an inward corner, where the map folds, and twisted without a fold. (The model refuses a plate that is both.)"""
    a, b, c, d = np.array(((0., 0., 0.), (4., 0., 0.), corner, (0., 4., 0.)))
    surface = CoonsSurface(np.array((a, b)), np.array((b, c)), np.array((d, c)), np.array((a, d))) if kind == "coons" else RuledSurface(
        np.array((a, b)), np.array((d, c)))
    g = GeometryModel()
    points = [g.add_point(*at) for at in (a, b, c, d)]
    face = g.add_face([g.add_line(points[i], points[(i + 1) % 4]) for i in range(4)], surface=surface)
    middle, local = g.face_normal(face, .5, .5), g.face_normal_many(face, [(1., .8)])[0]
    assert (float(local @ middle) < 0.) == (corner[2] == 0.)
    np.testing.assert_array_equal(oriented_face_normal(g, face, 1., .8), middle if corner[2] == 0. else local)


def test_other_surfaces_keep_their_own_normals():
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 3., start_angle=0., sweep_angle=1.5 * math.pi)
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 1., 3., start_angle=0., sweep_angle=1.5 * math.pi)
    for surface in (cylinder, cone):
        g = GeometryModel()
        corners = [surface.evaluate(*uv) for uv in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))]
        points = [g.add_point(*at) for at in corners]

        def arc(v, start, end, first, sweep):
            centre = np.array((0., 0., 3. * v))
            reach = float(np.linalg.norm(surface.evaluate(0., v) - centre))
            return g.add_curve(start, end, EllipticArc(tuple(centre), (reach, 0., 0.), (0., reach, 0.), first, sweep))

        face = g.add_face([arc(0., points[0], points[1], 0., 1.5 * math.pi), g.add_line(points[1], points[2]),
                           arc(1., points[2], points[3], 1.5 * math.pi, -1.5 * math.pi), g.add_line(points[3], points[0])], surface=surface)
        for uv in ((0., .2), (.5, .5), (.9, 1.)):
            np.testing.assert_array_equal(oriented_face_normal(g, face, *uv), g.face_normal(face, *uv))


def test_the_tip_of_a_cone_is_refused_as_before():
    g = GeometryModel()
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 2., 2., start_angle=0., sweep_angle=math.pi / 2)
    tip, a, b = (g.add_point(*at) for at in ((0., 0., 0.), (2., 0., 2.), (0., 2., 2.)))
    face = g.add_face([g.add_line(tip, a), g.add_curve(a, b, EllipticArc((0., 0., 2.), (2., 0., 0.), (0., 2., 0.), 0., math.pi / 2)),
                       g.add_line(b, tip)], surface=cone)
    with pytest.raises(GeometryError, match="degenerate normal"):
        oriented_face_normal(g, face, .5, 0.)


@pytest.mark.parametrize("height", (0., .3))
def test_a_nurbs_plate(height):
    """Flat: one normal, also where its map folds. Not flat: the normal of its map, as it is."""
    a, b, c, d = (0., 0., 0.), (4., 0., 0.), (1., 1., height), (0., 4., 0.)
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), ((a, d), (b, c)))
    g = GeometryModel()
    chart = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    points = [g.add_point(*map(float, surface.exact_point(*at))) for at in chart]
    face = g.add_face([g.add_curve(points[i], points[(i + 1) % 4], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i], chart[(i + 1) % 4])))) for i in range(4)], surface=surface)
    given = oriented_face_normal(g, face, 1., .8)
    np.testing.assert_array_equal(given, g.face_normal(face, .5, .5) if height == 0. else g.face_normal(face, 1., .8))


def test_a_plane_has_one_normal():
    g = GeometryModel()
    points = [g.add_point(*at) for at in INWARD]
    face = g.add_face([g.add_line(points[i], points[(i + 1) % 4]) for i in range(4)], surface=Plane((0., 0., 0.), (4., 0., 0.), (0., 4., 0.)))
    for uv in ((0., 0.), (.3, .9), (1., 1.)):
        np.testing.assert_array_equal(oriented_face_normal(g, face, *uv), g.face_normal(face, .5, .5))


def test_only_flat_faces_have_a_flat_normal():
    for corners, via, flat in ((INWARD, None, True), (INWARD, (2., -.2, 0.), True), (INWARD, (2., -.2, 1e-4), False),
                               (((0., 0., 0.), (4., 0., 0.), (3., 3., 1e-4), (0., 4., 0.)), None, False)):
        g, face, _edges = _plate(corners, via, _turned(1), (50., 20., 10.))
        given = flat_face_normal(g, face)
        assert (given is not None) == flat
        if flat:
            np.testing.assert_array_equal(given, g.face_normal(face, .5, .5))
    g, face = _wall(1.)
    assert flat_face_normal(g, face) is None


def test_a_short_edge_between_the_points_that_are_looked_at():
    wall = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((.1, 0., -1.), (.1, 0., 1.)), ((.101, 0., -1.), (.101, 0., 1.))))
    g = GeometryModel()
    points = [g.add_point(*at) for at in ((0., 0., 0.), (.1, 0., 0.), (.101, 0., 0.), (4., 0., 0.), (1., 1., .01), (0., 4., 0.))]
    short = g.add_curve(points[1], points[2], CurveOnSurface(wall, NurbsCurve(1, (0., 0., 1., 1.), ((0., .5), (1., .5)))))
    edges = [g.add_line(points[0], points[1]), short, *(g.add_line(points[i], points[(i + 1) % 6]) for i in range(2, 6))]
    face = g.add_face(edges, corners=(0, 3, 4, 5))
    assert float(oriented_face_normal(g, face, 1., .8) @ g.face_normal(face, .5, .5)) > .9
    assert float(g.face_normal_many(face, [(1., .8)])[0] @ g.face_normal(face, .5, .5)) < -.9


def _with_first_side(curve):
    g = GeometryModel()
    a, b, c, d = (g.add_point(*at) for at in INWARD)
    return g, g.add_face([g.add_curve(a, b, curve), g.add_line(b, c), g.add_line(c, d), g.add_line(d, a)])


def test_a_part_of_a_nurbs_curve_is_judged_by_that_part():
    g, face = _with_first_side(NurbsCurve(1, (0., 0., .5, 1., 1.), ((0., 0., 1.), (0., 0., 0.), (4., 0., 0.)), domain=(.5, 1.)))
    np.testing.assert_array_equal(flat_face_normal(g, face), g.face_normal(face, .5, .5))


def test_a_small_bend_in_an_edge_is_seen_in_as_many_points_as_the_text_says():
    stations = ((0., 0.), (4. / 128., 0.), (4. / 64., .002), (4. * 3. / 128., 0.), (4., 0.))
    knots = (0., 0., 1. / 128., 1. / 64., 3. / 128., 1., 1.)
    wall = NurbsSurface(1, 1, knots, (0., 0., 1., 1.), tuple(((x, 0., z), (x, -1., z)) for x, z in stations))
    g, face = _with_first_side(CurveOnSurface(wall, NurbsCurve(1, (0., 0., 1., 1.), ((0., 0.), (1., 0.)))))
    assert flat_face_normal(g, face) is None


@pytest.mark.parametrize("via", ((4e-9, 0., 1e-9), (-5e-10, 0., 1e-9)))
def test_an_arc_is_judged_by_its_points_and_not_by_the_three_that_define_it(via):
    g, face, edges = _plate(((0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.)), via)
    assert np.max(np.abs(g.sample_edge(edges[0], np.linspace(0., 1., 9))[:, 2])) > .1
    assert flat_face_normal(g, face) is None


def test_a_half_cylinder_far_away_has_its_normals_up_to_its_edges():
    """The finite steps of the normal in the middle put the edge at 90.09 degrees from it."""
    g, face = _wall(math.pi, start=.4, centre=3e8)
    np.testing.assert_array_equal(oriented_face_normal(g, face, 0., .3), g.face_normal_many(face, [(0., .3)])[0])


def test_a_small_half_cylinder_at_map_coordinates_has_its_normals_up_to_its_edges():
    g, face = _wall(math.pi, radius=.05, start=.2, centre=5e6)
    for u in (0., 1.):
        np.testing.assert_array_equal(oriented_face_normal(g, face, u, .3), g.face_normal_many(face, [(u, .3)])[0])


def _beside():
    """The first side bends in its first 1e-12 m, and the next begins 7e-9 m beside its end: a side of the map stands steep there."""
    g = GeometryModel()
    a, b, c, d = (g.add_point(*at) for at in ((0., 0., 0.), (1., 0., 0.), (1., 1., 2.), (0., 1., 0.)))
    first = NurbsCurve(1, (0., 0., 1. / 64., 1., 1.), ((0., 0., 0.), (1e-12, 0., 0.), (1., 0., 0.)))
    second = NurbsCurve(1, (0., 0., 1., 1.), ((1. - 4e-9, -4e-9, 4e-9), (1., 1., 2.)))
    return g, g.add_face([g.add_curve(a, b, first), g.add_curve(b, c, second), g.add_line(c, d), g.add_line(d, a)])


def _several():
    g = GeometryModel()
    points = [g.add_point(*at) for at in ((0., 0., 0.), (1., 0., .2), (4., 0., 0.), (4., 3., .1), (1.5, 3.3, 0.), (0., 3., 0.))]
    edges = [g.add_line(points[i], points[(i + 1) % 6]) for i in range(6)]
    return g, g.add_face(edges, corners=(0, 2, 3, 5))


@pytest.mark.parametrize("kind", ("arcs", "beside", "several edges", "ruled"))
def test_the_sides_and_the_grid_have_the_points_of_the_map(kind, monkeypatch):
    """Those of the grid are made from the points on the sides."""
    if kind != "ruled":
        g, face = {"arcs": lambda: _wall(math.pi), "beside": _beside, "several edges": _several}[kind]()
    else:
        g, face, _edges = _plate(((0., 0., 0.), (4., 0., 0.), (4., 3., 5.), (0., 4., 0.)))
        ends = [g.vertices[g.edges[item.edge].start].position for item in g.faces[face].loop]
        g.set_face_parameterization(face, RuledSurface(np.array(ends[:2]), np.array(ends[:1:-1])))
    seen, cross = [], np.cross
    monkeypatch.setattr(oriented_normals.np, "cross", lambda a, b: (seen.append((a, b)), cross(a, b))[1])
    around = oriented_normals._around(g, face, g.faces[face], g.faces[face].parameterization)
    t = np.linspace(0., 1., 65)
    places = [(x, 0.) for x in t] + [(1., x) for x in t[1:]] + [(x, 1.) for x in t[-2::-1]] + [(0., x) for x in t[-2::-1]]
    np.testing.assert_allclose(around, g.evaluate_face_many(face, places), rtol=0., atol=2e-15)
    oriented_normals._does_not_fold(around, (0., 0.), np.array((0., 0., 1.)))
    steps = np.linspace(0., 1., 17)
    at = g.evaluate_face_many(face, [(u, v) for u in steps for v in steps]).reshape(17, 17, 3)
    np.testing.assert_allclose(seen[0][0], at[1:, 1:] - at[:-1, :-1], rtol=0., atol=1e-14)
    np.testing.assert_allclose(seen[0][1], at[:-1, 1:] - at[1:, :-1], rtol=0., atol=1e-14)


FOLDED = ((((.0625, .45, .5), (.5625, .45, .5), (2.1, .8, .45), (4.65, .45, .85)),
           ((.0625, 4.2, 1.2), (-1.4375, 4.2, 1.2), (-.1, 5.2, 1.9), (4.45, 4.1, 1.2)), (.1, .25)),
          (((0., 0., 0.), (.5, 0., 0.), (1.5, .1, .1), (4.625, .375, .375)),
           ((0., 3.75, .6875), (-1., 3.75, .6875), (1., 3.9, .8), (4.4375, 4.1875, 1.1875)), (.1, 1. / 3.)))


@pytest.mark.parametrize("bottom, top, uv", FOLDED)
@pytest.mark.parametrize("shift", ((0., 0., 0.), (500000.1, 500000.1, 40.1), (-7000000.3, 400000.7, 12.3)))
def test_exactly_on_a_fold_the_rounding_of_the_tangents_is_no_normal(bottom, top, uv, shift):
    bottom, top = (tuple(tuple(float(x + s) for x, s in zip(at, shift)) for at in side) for side in (bottom, top))
    g = GeometryModel()
    points = [g.add_point(*at) for at in bottom + top[::-1]]
    face = g.add_face([g.add_line(points[i], points[(i + 1) % 8]) for i in range(8)], corners=(0, 3, 4, 7))
    g.set_face_parameterization(face, CoonsSurface(*map(np.array, (bottom, (bottom[-1], top[-1]), top, (bottom[0], top[0])))))
    assert np.linalg.norm(g.face_derivatives_many(face, [uv])[0]) < 1e-14 * max(1., abs(shift[0]))
    np.testing.assert_array_equal(oriented_face_normal(g, face, *uv), g.face_normal(face, .5, .5))


def _coming_to_a_fold(length, shift):
    """A flat map in x and y that folds along u + v = 4/3, lifted a little."""
    w = np.linspace(0., 1., 5)
    height = np.array((0., .1, .2, 0., 0.))
    corners = ((shift, 0., 0.), (shift + length, 0., 0.), (shift + length / 4., 1., 0.), (shift, 4., 0.))
    rails = (np.column_stack((shift + length * w, 0. * w, height)), np.column_stack((shift + length / 4. * w, 4. - 3. * w, height)))
    return corners, RuledSurface(*rails)


@pytest.mark.parametrize("length, shift, before, turned", ((4., 7e6, 2e-8, False), (400., 0., 3.5e-13, False), (400., 0., 3.5e-13, True)))
def test_the_measure_for_no_normal_is_that_of_the_text(length, shift, before, turned):
    """The part of the shorter tangent across the longer, against the coordinates of all vertices however the edges are stored."""
    corners, surface = _coming_to_a_fold(length, shift)
    g = GeometryModel()
    points = [g.add_point(*at) for at in corners]
    ends = [(points[i], points[(i + 1) % 4]) for i in range(4)]
    if turned:
        ends[1] = ends[1][::-1]
    face = g.add_face([g.add_line(*pair) for pair in ends], corners=(0, 1, 2, 3))
    g.set_face_parameterization(face, surface)
    uv = (.85, 4. / 3. - .85 - before)
    du, dv = (tangent[0] for tangent in g.face_derivatives_many(face, [uv]))
    across = np.linalg.norm(np.cross(du, dv)) / max(np.linalg.norm(du), np.linalg.norm(dv))
    has_one = across > 32. * np.finfo(float).eps * (shift + length)
    answer, middle = oriented_face_normal(g, face, *uv), g.face_normal(face, .5, .5)
    local = g.face_normal_many(face, [uv])[0]
    assert abs(float(local @ middle)) < .9999
    np.testing.assert_array_equal(answer, (local if float(local @ middle) > 0. else -local) if has_one else middle)


def test_tangents_of_very_different_speed_are_no_fold():
    """Half of two sides lies in 2e-13 of the parameter."""
    s = 2. ** -42
    a, b, c, d = ((0., 0., 0.), (1., 0., 0.), (1., 1., 1.), (0., 1., 0.))
    lines = [NurbsCurve(1, (0., 0., s, 1., 1.), (p, tuple((np.array(p) + q) / 2.), q)) for p, q in ((a, b), (d, c))]
    g = GeometryModel()
    points = [g.add_point(*at) for at in (a, b, c, d)]
    face = g.add_face([g.add_curve(points[0], points[1], lines[0]), g.add_line(points[1], points[2]), g.add_curve(points[3], points[2], lines[1]),
                       g.add_line(points[3], points[0])], corners=(0, 1, 2, 3))
    np.testing.assert_array_equal(oriented_face_normal(g, face, s / 2., .25), g.face_normal_many(face, [(s / 2., .25)])[0])


def test_between_gentle_sides_a_steep_corner_has_the_normal_of_the_middle_also_without_a_fold():
    """z = 2xy: the corner stands at 55 degrees to the middle and to the mean plane, the sides at less than 45."""
    g, face, _edges = _plate(((0., 0., 0.), (1., 0., 0.), (1., 1., 2.), (0., 1., 0.)))
    middle = g.face_normal(face, .5, .5)
    assert float(g.face_normal_many(face, [(0., 0.)])[0] @ middle) == pytest.approx(1. / math.sqrt(3.), abs=1e-5)
    np.testing.assert_array_equal(oriented_face_normal(g, face, 0., 0.), middle)


def test_near_the_middles_normal_the_map_has_its_own_also_where_it_is_steep_on_a_gentle_plate():
    """z = h(x) + h(y): 52 degrees from the mean plane's normal, but 17 from that of the middle."""
    heights = (0., -.18, -.21, -.11, .07, 0.)
    knots = (0., 0., .2, .4, .6, .8, 1., 1.)
    lines = [NurbsCurve(1, knots, tuple((*at(i / 5.), h) for i, h in enumerate(heights)))
             for at in (lambda t: (t, 0.), lambda t: (1., t), lambda t: (t, 1.), lambda t: (0., t))]
    g = GeometryModel()
    a, b, c, d = (g.add_point(*at) for at in ((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)))
    face = g.add_face([g.add_curve(*ends, line) for ends, line in zip(((a, b), (b, c), (d, c), (a, d)), lines)], corners=(0, 1, 2, 3))
    local = g.face_normal_many(face, [(.7, .7)])[0]
    assert abs(float(local[2])) < .63 and float(local @ g.face_normal(face, .5, .5)) > .95
    np.testing.assert_array_equal(oriented_face_normal(g, face, .7, .7), local)


def _creased(profile, breaks, backwards, width=1.):
    """A plate of this width with this profile along v. The curves can be stored in the opposite direction."""
    g, ends, rails = GeometryModel(), [], []
    for y in (0., width):
        line = [(x, y, z) for x, z in profile]
        ends.append((g.add_point(*line[0]), g.add_point(*line[-1])))
        curve = NurbsCurve(1, breaks, tuple(line)) if not backwards else NurbsCurve(1, tuple(1. - t for t in breaks[::-1]), tuple(line[::-1]))
        rails.append(g.add_curve(*(ends[-1][::-1] if backwards else ends[-1]), curve))
    (a, b), (d, c) = ends
    face = g.add_face([g.add_line(d, a), rails[0], g.add_line(b, c), rails[1]], corners=(0, 1, 2, 3))
    return g, face


@pytest.mark.parametrize("backwards", (False, True))
def test_a_crease_through_the_middle_is_seen_from_the_side_that_face_normal_takes(backwards):
    """The other way to calculate it takes the other side of the crease if the curves are stored backwards."""
    g, face = _creased(((-2., 2.), (-1., .5), (0., 0.), (1., 1.)), (0., 0., .25, .5, 1., 1.), backwards)
    np.testing.assert_allclose(g.face_point(face, .5, .75), (.5, .5, .5), atol=1e-12)
    middle = g.face_normal(face, .5, .5)
    assert float(oriented_face_normal(g, face, .5, .75) @ middle) == pytest.approx(1.)
    with pytest.raises(GeometryError, match="which side"):
        oriented_face_normal(g, face, .5, .125)


def test_near_is_measured_from_the_normal_that_face_normal_gives_in_the_middle():
    heights = np.concatenate(((0.,), np.cumsum(np.tan(np.radians((-30., 43., 45., 81.))))))
    g, face = _creased([(float(x), float(z)) for x, z in enumerate(heights)], (0., 0., .25, .5, .75, 1., 1.), True)
    local = g.face_normal_many(face, [(.5, .875)])[0]
    assert float(local @ g.face_normal(face, .5, .5)) == pytest.approx(math.cos(math.radians(36.)), abs=1e-6)
    np.testing.assert_array_equal(oriented_face_normal(g, face, .5, .875), local)


def test_the_sides_are_those_of_the_map_where_curves_end_beside_each_other():
    g, face = _beside()
    np.testing.assert_array_equal(oriented_face_normal(g, face, .02, 0.), g.face_normal_many(face, [(.02, 0.)])[0])


def test_a_vertex_beside_the_end_of_its_curves_does_not_bend_a_flat_plate():
    """The model takes a vertex within its tolerance of the curves. The surface runs between the curves."""
    g = GeometryModel()
    points = [g.add_point(*at[:2], 8e-9 * (i == 2)) for i, at in enumerate(INWARD)]
    lines = [NurbsCurve(1, (0., 0., 1., 1.), (INWARD[i], INWARD[(i + 1) % 4])) for i in range(4)]
    face = g.add_face([g.add_curve(points[i], points[(i + 1) % 4], lines[i]) for i in range(4)])
    np.testing.assert_array_equal(flat_face_normal(g, face), g.face_normal(face, .5, .5))


def test_a_flat_plate_with_its_middle_on_a_fold_has_one_side():
    """The one that face_normal takes there."""
    left = np.array(((0., 0., 0.), (-.25, 1.25, 0.), (.25, .25, 0.), (0., 1., 0.)))
    knots, shift = (0., 0., 0., 0., 1., 1., 1., 1.), np.array((4., 0., 0.))
    g = GeometryModel()
    a, b, c, d = (g.add_point(*at) for at in (left[0], left[0] + shift, left[-1] + shift, left[-1]))
    right, back = (NurbsCurve(3, knots, tuple(map(tuple, at))) for at in (left + shift, left[::-1]))
    face = g.add_face([g.add_line(a, b), g.add_curve(b, c, right), g.add_line(c, d), g.add_curve(d, a, back)], corners=(0, 1, 2, 3))
    for uv in ((.5, .2), (.5, .5), (.5, .8)):
        np.testing.assert_array_equal(oriented_face_normal(g, face, *uv), g.face_normal(face, .5, .5))


def test_a_flat_plate_with_many_points_is_flat_also_far_away():
    """The mean of many large coordinates is off by more than the rounding of each."""
    x, t = 100000.1, tuple(np.linspace(0., 1., 1025))
    g = GeometryModel()
    face = g.add_plate(g.add_points(((x, 0., 0.), (x, 4., 0.), (x, 1., 1.), (x, 0., 4.))))
    controls = tuple(((x, 4. * u, 0.), (x, u, 4. - 3. * u)) for u in t)
    g.set_face_parameterization(face, NurbsSurface(1, 1, (0., *t, 1.), (0., 0., 1., 1.), controls))
    np.testing.assert_array_equal(flat_face_normal(g, face), g.face_normal(face, .5, .5))
    np.testing.assert_array_equal(oriented_face_normal(g, face, 1., .8), g.face_normal(face, .5, .5))


def test_a_face_whose_size_overflows_is_refused():
    g, face, _edges = _plate(((0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.)))
    g.set_face_parameterization(face, RuledSurface(*(np.array(((-1e308, y, 0.), (1e308, y, 0.))) for y in (0., 1.))))
    with np.errstate(over="raise"):
        assert flat_face_normal(g, face) is None
    with np.errstate(all="ignore"):
        with pytest.raises(GeometryError):
            oriented_face_normal(g, face, .2, .5)


def test_the_coordinates_on_a_plane_have_no_limits():
    g = GeometryModel()
    points = [g.add_point(*at) for at in ((0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.))]
    face = g.add_face([g.add_line(points[i], points[(i + 1) % 4]) for i in range(4)], surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    np.testing.assert_array_equal(oriented_face_normal(g, face, 2., 2.), g.face_normal(face, .5, .5))


def test_a_plate_that_is_not_flat_and_has_no_normal_in_its_middle():
    g = GeometryModel()
    points = [g.add_point(*at) for at in ((0., 0., 0.), (2., 0., 0.), (2., 1., 1.), (0., 1., 0.))]
    face = g.add_face([g.add_line(points[i], points[(i + 1) % 4]) for i in range(4)])
    g.set_face_parameterization(face, RuledSurface(
        np.array(((0., 0., 0.), (1., 0., 0.), (1., 0., 0.), (2., 0., 0.))), np.array(((0., 1., 0.), (1., 1., .5), (1., 1., .5), (2., 1., 1.)))))
    assert flat_face_normal(g, face) is None
    with pytest.raises(GeometryError):
        oriented_face_normal(g, face, .2, .5)


def test_a_normal_whose_length_overflows_is_refused():
    g, face, _edges = _plate(tuple(tuple(1e85 * x for x in at) for at in INWARD))
    with np.errstate(over="raise"):
        for call in (lambda: flat_face_normal(g, face), lambda: oriented_face_normal(g, face, .5, .5)):
            with pytest.raises(GeometryError):
                call()


def test_at_the_end_of_a_curve_without_a_tangent_a_gentle_plate_has_the_normal_of_the_middle():
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 4.)
    second = Cylinder((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 4.)
    curve = CylinderIntersectionCurve(first, second, math.asin(.5), -.15, 1)
    flat = np.diag((1., 1., 1e-4, 1.))
    away = flat.copy()
    away[2, 3] = 1.
    g = GeometryModel()
    ends = []
    for move in (flat, away):
        moved = replace(curve, transform=tuple(map(tuple, move.tolist())))
        ends.append([g.add_point(*map(float, at)) for at in np.reshape(moved.evaluate(np.array((0., 1.))), (2, 3))])
        ends[-1].append(g.add_curve(*ends[-1], moved))
    (a, b, low), (d, c, high) = ends
    face = g.add_face([low, g.add_line(b, c), high, g.add_line(d, a)], corners=(0, 1, 2, 3))
    with pytest.raises(GeometryError):
        g.face_normal_many(face, [(0., .25)])
    np.testing.assert_array_equal(oriented_face_normal(g, face, 0., .25), g.face_normal(face, .5, .5))


def test_a_steep_strip_whose_size_overflows_is_refused_also_under_strict_settings():
    points = np.vstack(((0., 0.), np.cumsum([(math.cos(a), math.sin(a)) for a in np.radians((-60., -25., 10., 45., 80.))], axis=0)))
    breaks = (0., 0., .2, .4, .6, .8, 1., 1.)
    g, face = _creased([(float(x), float(z)) for x, z in points], breaks, False)
    assert float(oriented_face_normal(g, face, .5, .04) @ g.face_normal(face, .5, .5)) < .5
    g, face = _creased([(1e78 * float(x), 1e78 * float(z)) for x, z in points], breaks, False, width=1e78)
    with np.errstate(over="raise"):
        with pytest.raises(GeometryError):
            oriented_face_normal(g, face, .5, .04)


def test_strict_settings_of_numpy_do_not_matter_where_the_local_normal_overflows():
    g, face, _edges = _plate(tuple(tuple(1e78 * x for x in at) for at in ((0., 0., 0.), (1., 0., 0.), (1., 1., .5), (0., 1., 0.))))
    with np.errstate(over="raise"):
        assert float(oriented_face_normal(g, face, .2, .25) @ g.face_normal(face, .5, .5)) > 0.


def test_faces_are_named_as_in_the_model():
    g, face = _wall(1.)
    np.testing.assert_array_equal(oriented_face_normal(g, np.array(face), .5, .5), oriented_face_normal(g, face, .5, .5))
    for wrong in (True, "1", None):
        with pytest.raises(GeometryError):
            g.face_normal(wrong, .5, .5)
        with pytest.raises(GeometryError):
            flat_face_normal(g, wrong)


def test_wrong_input_is_refused():
    g, face, _edges = _plate(INWARD)
    with pytest.raises(GeometryError, match="no face"):
        oriented_face_normal(g, face + 1, .5, .5)
    with pytest.raises(GeometryError, match="no face"):
        flat_face_normal(g, face + 1)
    triangle = GeometryModel()
    points = [triangle.add_point(*at) for at in ((0., 0., 0.), (4., 0., 0.), (0., 4., 0.))]
    three = triangle.add_face([triangle.add_line(points[i], points[(i + 1) % 3]) for i in range(3)])
    for call in (lambda: flat_face_normal(triangle, three), lambda: oriented_face_normal(triangle, three, .5, .5)):
        with pytest.raises(GeometryError):
            call()
    for uv in ((-.1, .5), (.5, 1.1), (float("nan"), .5), (None, .5), (.5, "x"), (10 ** 400, .5)):
        with pytest.raises(GeometryError, match="between 0 and 1|two finite numbers"):
            oriented_face_normal(g, face, *uv)


def test_the_package_does_not_load_the_module():
    code = "import sys, anygeometry; assert 'anygeometry.oriented_normals' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
