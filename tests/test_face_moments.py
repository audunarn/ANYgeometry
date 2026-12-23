"""Face moments in a frame, clipped below a plane (generality slice H1a)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from anygeometry import GeometryModel, Plane
from anygeometry.entities import OrientedEdge

QUADS = (((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
         ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
         ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)))  # outward


def rotation(yaw, pitch, roll):
    cz, sz, cy, sy, cx, sx = (f(a) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return rz @ ry @ rx


def box(dims=(2., 3., 4.), turn=np.eye(3), shift=(0., 0., 0.)):
    """A closed outward box ``[0, a] x [0, b] x [0, c]`` turned and shifted: ``(model, faces, corner)``."""
    model = GeometryModel()
    dims, shift = np.asarray(dims), np.asarray(shift)

    def place(ijk):
        return shift + turn @ (dims * np.asarray(ijk, dtype=float))
    p = {(i, j, k): model.add_point(*place((i, j, k))) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    lines, faces = {}, []
    for q in QUADS:
        loop = []
        for i in range(4):
            u, v = q[i], q[(i + 1) % 4]
            key = frozenset((u, v))
            if key not in lines:
                lines[key] = model.add_line(p[u], p[v])
            loop.append(OrientedEdge(lines[key], model.edges[lines[key]].start == p[u]))
        corner = place(q[0])
        faces.append(model.add_face_from_loop(loop, surface=Plane(corner, place(q[1]) - corner, place(q[3]) - corner)))
    return model, faces, place


def test_a_turned_box_has_its_exact_volume_and_centroid():
    from anygeometry.shell_volume import enclosed_volume
    turn = rotation(.3, -.7, 1.1)
    model, faces, place = box(turn=turn, shift=(10., -4., 7.))
    result = enclosed_volume(model, faces)
    assert result["volume"] == pytest.approx(24., rel=1e-12)
    assert result["centroid"] == pytest.approx(place((.5, .5, .5)), abs=1e-11)


def test_the_box_below_a_plane_has_its_exact_volume():
    from anygeometry.face_moments import Frame, shell_moments
    # an upright 2 x 3 x 4 box cut by the plane z = 1.5: volume 9, centroid (1, 1.5, 0.75)
    model, faces, _place = box()
    frame = Frame((0., 0., 1.5), (1., 0., 0.), (0., 1., 0.))
    moments = shell_moments(model, faces, frame, clip=True)
    assert moments[0] == pytest.approx(9., rel=1e-13)
    assert moments[1:] / moments[0] == pytest.approx([1., 1.5, -.75], abs=1e-13)   # frame coordinates


def test_a_tilted_cut_of_a_box_matches_the_closed_form():
    from anygeometry.face_moments import Frame, shell_moments
    # the unit cube below the plane z = 0.5 + 0.25 (x - 0.5) (it cuts x = 0 at 0.375, x = 1 at 0.625):
    # volume 0.5 (symmetric about the cube centre)
    model, faces, _place = box(dims=(1., 1., 1.))
    e1 = np.array([1., 0., .25])
    frame = Frame((.5, .5, .5), e1, (0., 1., 0.))
    moments = shell_moments(model, faces, frame, clip=True)
    assert moments[0] == pytest.approx(.5, rel=1e-13)


def test_a_plane_missing_the_shell_gives_none_or_all_of_it():
    from anygeometry.face_moments import Frame, shell_moments
    model, faces, _place = box()
    above = shell_moments(model, faces, Frame((0., 0., 10.), (1., 0., 0.), (0., 1., 0.)), clip=True)
    below = shell_moments(model, faces, Frame((0., 0., -1.), (1., 0., 0.), (0., 1., 0.)), clip=True)
    assert above[0] == pytest.approx(24., rel=1e-13)
    assert below[0] == pytest.approx(0., abs=1e-13)


# ------------------------------------------------------------------ holes stored in either direction (2026-12-23)

UNIT = [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)]


def polygon_face(points, surface, hole=None, *, along=False):
    """A straight plane face; ``hole`` listed anticlockwise about +z like ``points`` and stored in that
    direction (``along``) or against it."""
    model = GeometryModel()
    corners = [model.add_point(*p) for p in points]
    face = model.add_face([model.add_line(corners[i], corners[(i + 1) % len(corners)]) for i in range(len(corners))],
                          surface=surface)
    if hole is not None:
        store_hole(model, face, [model.add_point(*p) for p in hole], along=along)
    return model, face


def store_hole(model, face, corners, *, along, edge=None):
    from dataclasses import replace
    edges = [(edge or model.add_line)(corners[i], corners[(i + 1) % len(corners)]) for i in range(len(corners))]
    loop = tuple(OrientedEdge(e, along) for e in (edges if along else edges[::-1]))
    with model.transaction():
        model._put_entity("face", replace(model.faces[face], holes=(loop,)))
    assert not model.validate_topology()


def plane_moments(model, face, order=24, clip=False, frame=None):
    """Area and first and second area moments (``waterplane_fields``) about the world origin."""
    from anygeometry.face_moments import Frame, face_moments, waterplane_fields
    return face_moments(model, face, frame or Frame.world(), waterplane_fields, order, clip)


HOLE = [(.25, .25, 0.), (.75, .25, 0.), (.75, .75, 0.), (.25, .75, 0.)]


@pytest.mark.parametrize("surface", [Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)),
                                     Plane((0., 0., 0.), (0., 1., 0.), (1., 0., 0.))])
@pytest.mark.parametrize("clip", [False, True])
def test_a_hole_is_subtracted_whichever_way_it_is_stored(surface, clip):
    from anygeometry.face_moments import Frame
    frame = Frame((.5, 0., 0.), (0., 1., 0.), (-1., 0., 1.)) if clip else None        # below x = 1/2
    against, along = (plane_moments(*polygon_face(UNIT, surface, HOLE, along=way), clip=clip, frame=frame)
                      for way in (False, True))
    assert against[0] == pytest.approx(.375 / math.sqrt(2) if clip else .75, rel=1e-12)
    assert along == pytest.approx(against, rel=1e-13, abs=1e-15)                       # main: area 1.25


def test_a_hole_in_a_section_edged_face_is_subtracted_either_way():
    from test_section_faces import SCALE, deck, z
    values = []
    for along in (False, True):
        model, face = deck()
        corners = [model.add_point(x, y, z(x, y)) for x, y in [(-.5, .5), (.5, .5), (.5, 1.), (-.5, 1.)]]
        store_hole(model, face, corners, along=along)
        from anygeometry.face_moments import Frame
        values.append(plane_moments(model, face, frame=Frame((0., 0., 1.5), (1., 0., .3), (0., 1., .2))))
    assert abs(values[0][0]) == pytest.approx((2 * math.pi - .5) * SCALE, rel=1e-9)
    assert values[1] == pytest.approx(values[0], rel=1e-12, abs=1e-12)


def test_a_hole_in_a_nurbs_face_is_subtracted_either_way():
    from test_nurbs_section_faces import bow_below_deck, segment
    corners = [(.4, .3), (.6, .3), (.6, .5), (.4, .5)]
    values = []
    for along in (None, False, True):
        surface, build, face = bow_below_deck()
        if along is not None:
            charts = {build.vertex(c): c for c in corners}
            store_hole(build.model, face, [build.vertex(c) for c in corners], along=along,
                       edge=lambda a, b: build.model.add_curve(a, b, segment(surface, charts[a], charts[b])))
        from anygeometry.face_moments import Frame, face_moments
        values.append(face_moments(build.model, face, Frame.world()))
    whole, against, along = values
    assert 0 < against[0] / whole[0] < .99                                  # the hole takes a real part away
    assert along == pytest.approx(against, rel=1e-13)


def test_a_bored_box_whose_holes_are_stored_along_their_outer_loops():
    """The same material, only the caps' holes stored the other way: main refused it as inconsistent."""
    from dataclasses import replace
    from anygeometry.hydrostatics import hydrostatics
    from anygeometry.shell_volume import enclosed_volume
    from test_certified_hydrostatics_admission import bored_box
    model, faces = bored_box()
    expected = enclosed_volume(model, faces)
    assert expected["volume"] == pytest.approx(48., rel=1e-13)
    wet = hydrostatics(model, faces, (0., 0., 1.))
    for face_id in faces[:2]:
        face = model.faces[face_id]
        flipped = tuple(tuple(OrientedEdge(item.edge, not item.forward) for item in hole[::-1]) for hole in face.holes)
        with model.transaction():
            model._put_entity("face", replace(face, holes=flipped))
    result = enclosed_volume(model, faces)
    assert result["volume"] == pytest.approx(48., rel=1e-13)
    assert result["centroid"] == pytest.approx(expected["centroid"], abs=1e-12)
    turned = hydrostatics(model, faces, (0., 0., 1.))
    assert (turned["volume"], turned["waterplane_area"]) == pytest.approx((wet["volume"], wet["waterplane_area"]))
    assert wet["volume"] == pytest.approx(12., rel=1e-12)


def test_a_bored_box_with_its_bore_walls_reversed_is_refused():
    """Hole loops along their outer loops and the walls reversed to match: every edge is used both ways,
    but the walls face into the material (main: a volume of 80 for the 48 enclosed)."""
    from anygeometry import GeometryError
    from anygeometry.hydrostatics import hydrostatics
    from anygeometry.shell_volume import enclosed_volume
    from test_certified_hydrostatics_admission import bored_box
    model, faces = bored_box(wrong_winding=True)
    with pytest.raises(GeometryError, match="inconsistent orientation"):
        enclosed_volume(model, faces)
    with pytest.raises(GeometryError, match="inconsistent orientation"):
        hydrostatics(model, faces, (0., 0., 1.))


def test_a_hole_direction_does_not_outlive_a_rolled_back_edit():
    """Mirroring the hole's vertices inside a transaction turns it round without a new revision."""
    from test_section_faces import deck, z
    model, face = deck()
    corners = [(-.5, .5), (.5, .5), (.5, 1.), (-.5, 1.)]
    hole = [model.add_point(x, y, z(x, y)) for x, y in corners]
    store_hole(model, face, hole, along=False)
    from anygeometry.face_moments import winding_with_outer
    before = plane_moments(model, face)

    class Undo(Exception):
        pass
    stored = winding_with_outer(model, model.faces[face])
    with pytest.raises(Undo):
        with model.transaction():
            for vertex, (x, y) in zip(hole, corners):
                model.move_point(vertex, -x, y, z(-x, y))
            assert winding_with_outer(model, model.faces[face]) == (not stored[0],)
            assert plane_moments(model, face) == pytest.approx(before, rel=1e-12, abs=1e-12)
            raise Undo
    assert winding_with_outer(model, model.faces[face]) == stored
    assert np.array_equal(plane_moments(model, face), before)


def recurve(model, face, make):
    """Replace the curve of the outer loop's first edge."""
    from dataclasses import replace
    edge = model.edges[model.faces[face].loop[0].edge]
    ends = [model.vertices[v].position for v in (edge.start, edge.end)]
    with model.transaction():
        model._put_entity("edge", replace(edge, curve=make(model, *ends)))


def retained_line(_model, a, b):
    from anygeometry.line_ranges import LineRange
    return LineRange(tuple(a), tuple(b))


def straight_spline(model, a, b):
    from anygeometry.curves import Spline
    return Spline((model.add_point(*(.5 * (a + b))),))


def flip_holes(model, face_id):
    from dataclasses import replace
    face = model.faces[face_id]
    with model.transaction():
        model._put_entity("face", replace(face, holes=tuple(
            tuple(OrientedEdge(item.edge, not item.forward) for item in hole[::-1]) for hole in face.holes)))


@pytest.mark.parametrize("make", [straight_spline, retained_line])
@pytest.mark.parametrize("wrong", [False, True])
@pytest.mark.parametrize("flipped", [(), (0,), (1,), (0, 1)])
def test_a_shell_with_an_undecided_hole_is_read_as_stored(make, wrong, flipped):
    """A spline or a retained line on one cap: its hole has no certified direction, so no hole of the shell is turned. Turning only the others
    would make a reversed bore look consistent; as stored, every flipped cap disagrees with its four bore walls."""
    from anygeometry.shell_volume import closed_shell
    from test_certified_hydrostatics_admission import bored_box
    model, faces = bored_box(wrong_winding=wrong)
    recurve(model, faces[0], make)
    assert not model.validate_topology()
    for k in flipped:
        flip_holes(model, faces[k])
    assert len(closed_shell(model, faces)) == 4 * len(flipped)


def test_a_sliver_hole_keeps_its_answer():
    """The sign alone (validation refuses such a hole): area 2**-46, far below any rounding bound of the box."""
    from dataclasses import replace
    from anygeometry.face_moments import winding_with_outer
    d = 2. ** -47
    model, face = polygon_face([(0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.)],
                               Plane((0., 0., 0.), (4., 0., 0.), (0., 4., 0.)))
    corners = [model.add_point(*p, 0.) for p in [(1., 1.), (2., 2.), (3., 3. + d), (2., 2. + d)]]
    edges = [model.add_line(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    loop = tuple(OrientedEdge(e, True) for e in edges)
    turned = tuple(OrientedEdge(e, False) for e in edges[::-1])
    assert winding_with_outer(model, replace(model.faces[face], holes=(loop, turned))) == (True, False)


def test_a_narrow_ring_with_a_small_section_edged_hole():
    """Review round 6: the ring's frame followed a bevel at 45 degrees, in which the direction of a hole with a
    section edge was not certified (main answers)."""
    from dataclasses import replace
    from fractions import Fraction
    from anygeometry.nurbs import NurbsSurface
    outer = ([(k, 0.) for k in range(4)] + [(4., k) for k in range(3)] + [(4., 3.), (3., 4.)]
             + [(k, 4.) for k in (2., 1.)] + [(0., k) for k in (4., 3., 2., 1.)])
    shrink, low, high = 1. - 2. ** -16, 2. ** -17, 2. ** -16
    inner = [(2 + shrink * (x - 2), 2 + shrink * (y - 2)) for x, y in outer]
    model = GeometryModel()
    rings = [[model.add_point(x, y, 0.) for x, y in ring] for ring in (outer, inner, [(1., low), (2., low), (2., high), (1., high)])]
    plane = Plane((80., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    wall = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                        (((1., low, -1.), (1., low, 1.)), ((2., low, -1.), (2., low, 1.))))
    from anygeometry.support_curves import PlaneNurbsCurve
    section = PlaneNurbsCurve.from_plane(plane, wall, 0)
    if section.evaluate(0.)[0] > 1.5:
        section = section.subcurve(1., 0.)
    loops = []
    for ring in rings:
        lines = [model.add_curve(ring[0], ring[1], section) if ring is rings[2] and k == 0 else
                 model.add_line(ring[k], ring[(k + 1) % len(ring)]) for k in range(len(ring))]
        loops.append(lines)
    face = model.add_face(loops[0], surface=plane)
    holes = tuple(tuple(OrientedEdge(e, False) for e in loop[::-1]) for loop in loops[1:])
    with model.transaction():
        model._put_entity("face", replace(model.faces[face], holes=holes))
    assert not model.validate_topology()

    def shoelace(ring):
        points = [tuple(map(Fraction, p)) for p in ring]
        return sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(points, points[1:] + points[:1])) / 2
    exact = float(shoelace(outer) - shoelace(inner) - (Fraction(high) - Fraction(low)))
    for order in (24, 48):
        assert plane_moments(model, face, order)[0] == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize("origin", [(0., 0., 0.), (1024., 0., 1024.)])
def test_a_hole_certified_by_validation_has_a_direction_in_a_tilted_face(origin):
    """Review round 7: in the replaced frame the enclosure of the hole's section edge was too wide."""
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve
    plane = Plane(origin, (0., 1., 1.), (-1., 0., -1.))
    model = GeometryModel()
    points = [model.add_point(x, y, x + y) for x, y in [(0., 0.), (4., 0.), (4., 4.), (0., 4.)]]
    face = model.add_face([model.add_line(points[k], points[(k + 1) % 4]) for k in range(4)], surface=plane)
    x1, y1 = 11 / 8, 1 + 7 / 4096
    corners = [model.add_point(x, y, x + y) for x, y in [(1., 1.), (x1, 1.), (x1, y1), (1., y1)]]
    wall = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                        (((1., 1., 1.5), (1., 1., 3.)), ((x1, 1., 1.5), (x1, 1., 3.))))
    section = PlaneNurbsCurve.from_plane(plane, wall, 0)
    if section.evaluate(0.)[0] > 1.2:
        section = section.subcurve(1., 0.)

    def edge(a, b):
        return model.add_curve(a, b, section) if (a, b) == (corners[0], corners[1]) else model.add_line(a, b)
    store_hole(model, face, corners, along=False, edge=edge)
    for order in (24, 48):
        assert abs(plane_moments(model, face, order)[0]) == pytest.approx(16. - 3 / 8 * 7 / 4096, rel=1e-12)


@pytest.mark.parametrize("k, moved", [(8192., 0.), (1., 5e-9)])
def test_a_hole_that_is_a_complete_section(k, moved):
    """Validation certifies it by the enclosed area of the closed path; at an angle the other bounds are too wide."""
    from dataclasses import replace
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.plane_nurbs import plane_nurbs_section
    from anygeometry.support_curves import PlaneNurbsCurve
    xs, ys = (-2., 0., 2.), (-2. / k, 0., 2. / k)
    square = (4., -4., 4.)                                                                  # Bernstein net of (2 (2 t - 1))**2
    bowl = NurbsSurface(2, 2, (0., 0., 0., 1., 1., 1.), (0., 0., 0., 1., 1., 1.),
                        tuple(tuple((x, y, square[i] + square[j]) for j, y in enumerate(ys)) for i, x in enumerate(xs)))
    plane = Plane((0., 0., .5), (1., 1., 0.), (-1., 0., 0.))
    section = plane_nurbs_section(plane, bowl)
    path = next(i for i, p in enumerate(section.paths) if p.closed)
    model = GeometryModel()
    ids = [model.add_point(x, y, .5) for x, y in ((-2., -2.), (2., -2.), (2., 2.), (-2., 2.))]
    curve = PlaneNurbsCurve.from_plane(plane, bowl, path)
    quarters = [curve.subcurve(q / 4, (q + 1) / 4) for q in range(4)]
    corners = [list(map(float, piece.evaluate(0.))) for piece in quarters]
    corners[0][0] += moved                                      # within the tolerance of its curves
    points = [model.add_point(*corner) for corner in corners]
    ring = [model.add_curve(points[q], points[(q + 1) % 4], quarters[q]) for q in range(4)]
    face = model.add_face([model.add_line(ids[i], ids[(i + 1) % 4]) for i in range(4)], surface=plane)
    exact = 16. - math.pi * .5 / k
    for item in (tuple(OrientedEdge(e, True) for e in ring), tuple(OrientedEdge(e, False) for e in ring[::-1])):
        with model.transaction():
            model._put_entity("face", replace(model.faces[face], holes=(item,)))
        if not model.validate_topology():
            break
    else:
        pytest.fail("neither direction of the hole validates")
    for order in (24, 48):
        assert abs(plane_moments(model, face, order)[0]) == pytest.approx(exact, rel=1e-9)


def test_a_full_direction_cache_serves_threads_at_once(monkeypatch):
    """Two misses on a full cache must not evict the same entry twice. Threads are switched as often as possible; the overlap is
    not forced, but without the lock this failed in every run tried."""
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from anygeometry import face_moments as module
    from test_section_faces import deck, z
    models = []
    for _ in range(4):
        model, face = deck()
        store_hole(model, face, [model.add_point(x, y, z(x, y)) for x, y in [(-.5, .5), (.5, .5), (.5, 1.), (-.5, 1.)]],
                   along=True)
        models.append((model, model.faces[face]))
    expected = [module.winding_with_outer(*pair) for pair in models]
    monkeypatch.setattr(module, "_winding_with_outer", lambda model, face: (True,))
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(4) as pool:
            for _ in range(200):
                module._WINDINGS.clear()
                module._WINDINGS.update(dict.fromkeys(range(4096)))
                assert list(pool.map(lambda pair: module.winding_with_outer(*pair), models)) == expected
                assert len(module._WINDINGS) == 4096
    finally:
        sys.setswitchinterval(interval)
        module._WINDINGS.clear()


@pytest.mark.parametrize("walls_reversed", [False, True])
def test_retained_lines_of_a_narrow_slot_whose_vertices_are_exchanged(walls_reversed):
    """Review of the hole slice, round 2: a retained line has its own ends, which its vertices only approximate. Here the
    vertices of a 0.1 mm slot lie on the opposite sides, within the curve tolerance, so they wind the other way."""
    from dataclasses import replace
    from anygeometry.line_ranges import LineRange
    from anygeometry.shell_volume import closed_shell
    from anygeometry.tolerance import TolerancePolicy
    from test_certified_hydrostatics_admission import bored_box
    source, faces = bored_box()
    model = GeometryModel(tolerance=TolerancePolicy(curve_fit_residual=2e-4))
    ends, ids = {}, {}
    for i, vertex in source.vertices.items():
        x, y, z = map(float, vertex.position)
        slot = y in (1., 3.)
        ends[i] = (2 + (x - 2) * 5e-5 if slot else x, y, z)
        ids[i] = model.add_point(4 - ends[i][0] if slot else x, y, z)
    edges = {i: model.add_curve(ids[e.start], ids[e.end], LineRange(ends[e.start], ends[e.end]))
             if ends[e.start][1] in (1., 3.) else model.add_line(ids[e.start], ids[e.end]) for i, e in source.edges.items()}
    shell = []
    for i in faces:
        loops = [tuple(OrientedEdge(edges[item.edge], item.forward) for item in loop)
                 for loop in (source.faces[i].loop, *source.faces[i].holes)]
        if walls_reversed and i in faces[-4:]:
            loops[0] = tuple(OrientedEdge(item.edge, not item.forward) for item in loops[0][::-1])
        a, b, c = (np.array(ends[source.oriented_start_vertex(item)]) for item in source.faces[i].loop[:3])
        shell.append(model.add_face_from_loop(loops[0], surface=Plane(a, b - a, c - a)))
        with model.transaction():
            model._put_entity("face", replace(model.faces[shell[-1]], holes=tuple(loops[1:])))
    assert not model.validate_topology()
    assert len(closed_shell(model, shell)) == (8 if walls_reversed else 0)


@pytest.mark.parametrize("gap, width, tolerance", [(4e-4, 1e-4, 1e-3), (6e-9, 1.5e-9, None)])
def test_a_section_edge_that_ends_beside_its_vertex_keeps_the_direction(gap, width, tolerance):
    """Review of the hole slice, round 3: the stored loop is then open by ``gap``, and an area taken about its first point
    depended on which edge is first. The hole and an insert that fills it: a box again."""
    from dataclasses import replace
    from anygeometry.face_moments import winding_with_outer
    from anygeometry.hydrostatics import hydrostatics
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.shell_volume import closed_shell, enclosed_volume
    from anygeometry.support_curves import PlaneNurbsCurve
    from anygeometry.tolerance import TolerancePolicy
    from test_certified_hydrostatics_admission import unit_box
    model, faces = unit_box()
    if tolerance:
        model.set_document_settings(tolerance=TolerancePolicy(curve_fit_residual=tolerance))
    plane, k = Plane((.75, 0., 1.), (1., 0., 0.), (0., 1., 0.)), (0., 0., 1., 1.)
    wall = NurbsSurface(1, 1, k, k, (((.25, .25, 0.), (.25, .25, 2.)), ((.75, .25, 0.), (.75, .25, 2.))))
    curve = PlaneNurbsCurve.from_plane(plane, wall)
    if curve.evaluate(0.)[0] > .5:
        curve = curve.subcurve(1., 0.)
    a, b, d, e = [model.add_point(x, y, 1.) for x, y in
                  ((.25, .25), (.75, .25 + gap), (.75 - width / 10, .25 + width), (.25, .25 + width))]
    edges = (model.add_curve(a, b, curve), model.add_line(b, d), model.add_line(d, e), model.add_line(e, a))
    along, against = tuple(OrientedEdge(i, True) for i in edges), tuple(OrientedEdge(i, False) for i in edges[::-1])
    top = faces[1]
    for insert, problems in ((along, 0), (against, 4)):
        shell = [*faces, model.add_face_from_loop(insert, surface=plane)]
        for loop, with_outer in ((against, False), (along, True)):
            for start in range(4):
                hole = loop[start:] + loop[:start]
                with model.transaction():
                    model._put_entity("face", replace(model.faces[top], surface=plane, holes=(hole,)))
                assert not model.validate_topology()
                assert winding_with_outer(model, model.faces[top]) == (with_outer,)
                assert len(closed_shell(model, shell)) == problems
                if not problems:
                    assert enclosed_volume(model, shell)["volume"] == pytest.approx(1., abs=gap)
                    assert hydrostatics(model, shell, (0., 0., .5))["volume"] == pytest.approx(.5, abs=gap)


@pytest.mark.parametrize("sections", [0, 1])
@pytest.mark.parametrize("gap, width", [(4e-4, 1e-4), (0., 1e-4)])
def test_chart_curves_that_end_beside_each_other_keep_the_direction(sections, gap, width):
    """The same on a NURBS face: chart segments, or a section edge and chart segments, that miss each other by ``gap``. The
    function alone: validation accepts only far smaller gaps in the chart."""
    from dataclasses import replace
    from types import SimpleNamespace
    from anygeometry.face_moments import winding_with_outer
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve
    from anygeometry.tolerance import TolerancePolicy
    model = GeometryModel(tolerance=TolerancePolicy(curve_fit_residual=1e-3))
    k = (0., 0., 1., 1.)
    sheet = NurbsSurface(1, 1, k, k, (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.))))

    def segment(p, q):
        return CurveOnSurface(sheet, NurbsCurve(1, k, (p, q)))
    square = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    corners = [model.add_point(*p, 0.) for p in square]
    outer = [model.add_curve(corners[i], corners[(i + 1) % 4], segment(square[i], square[(i + 1) % 4])) for i in range(4)]
    points = [(.25, .25), (.75, .25 + gap), (.75 - width / 10, .25 + width), (.25, .25 + width)]
    first = segment(points[0], (.75, .25))
    if sections:
        first = PlaneNurbsCurve.from_plane(Plane((0., .25, 0.), (1., 0., 0.), (0., 0., 1.)), sheet)
        first = first.subcurve(*((.25, .75) if first.evaluate(0.)[0] < .5 else (.75, .25)))
        assert first.evaluate(0.)[:2] == pytest.approx((.25, .25))
    ids = [model.add_point(*p, 0.) for p in points]
    edges = [model.add_curve(ids[i], ids[(i + 1) % 4], first if i == 0 else segment(points[i], points[(i + 1) % 4]))
             for i in range(4)]
    face = SimpleNamespace(id=1, surface=sheet, loop=tuple(OrientedEdge(e, True) for e in outer))
    along, against = tuple(OrientedEdge(i, True) for i in edges), tuple(OrientedEdge(i, False) for i in edges[::-1])
    for loop, with_outer in ((against, False), (along, True)):
        for start in range(4):
            face.holes = (loop[start:] + loop[:start],)
            assert winding_with_outer(model, face) == (with_outer,)
