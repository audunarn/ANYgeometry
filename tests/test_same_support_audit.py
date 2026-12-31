"""Strict audit of the joints between flat plates and one NURBS shell.

The contract is the one of ``section_audit``: two faces are closer than the tolerance only within 8 tolerances of a shared vertex
or edge, and an edge leaves a face at a shared vertex within the same distance and stays away. The good models are cut by the
library; the bad ones are the same models with one thing wrong, or shapes whose distances are worked out by hand.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math

import numpy as np
import pytest

from anygeometry import GeometryModel, OrientedEdge, Plane, strict_audit
from anygeometry.joint_edges import declare_joint_edge
from anygeometry.line_ranges import LineRange
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.plane_nurbs import PlaneNurbsNotCertified
from anygeometry.section_audit import Work, _charging as charging, edge_face, face_face, plane_faces
from anygeometry.serialization import from_dict, to_dict
from anygeometry.support_curves import PlaneNurbsCurve
from test_several_plates import add_face, add_plate, cut, frames, is_plate, places, upright, valley

TOL = 1e-3                                                              # of the shapes worked out by hand


def problems(model):
    return sorted({(str(issue.code), tuple(entity.kind for entity in issue.entities))
                   for issue in strict_audit(model).issues if str(issue.severity) != 'AuditSeverity.INFO'})


def assert_clean(model):
    for each in (model, from_dict(json.loads(json.dumps(to_dict(model))))):
        report = strict_audit(each)
        assert report.clean, [(str(issue.code), issue.entities) for issue in report.issues][:8]


# ------------------------------------------------------------------------------------------------------- the good models
@pytest.mark.parametrize('count, knots, lean', [(1, (), 0.), (2, (.5,), .125), (6, (), 0.)])
def test_frames_across_a_shell_audit_clean_also_after_save_and_reload(count, knots, lean):
    model, _shell, _plates = frames(places(count), knots, lean)
    cut(model)
    assert_clean(model)


def test_a_plate_with_sloping_ends_audits_clean():
    """The plate's sloping sides are cut at points that are not doubles: its pieces keep exact parts of the authored lines."""
    model, _shell, _plates = frames(())
    model.add_sheet((add_plate(model, ((1., -1., .125), (1., 2., .25), (1., 2., .75), (1., -1., .875))),))
    cut(model)
    assert_clean(model)


def test_a_plate_cut_along_two_branches_audits_clean():
    """x = -1/16 meets the shell in z = -1/16 + (y - 1/2)**2: two branches between z = 1/4 and 7/16, and the plate piece between
    them shares an edge with the shell pieces of both sides."""
    model = GeometryModel()
    for face in add_face(model, valley()), add_plate(model, upright(-.0625, z=(.25, .4375))):
        model.add_sheet((face,))
    cut(model)
    assert_clean(model)
    plates, shells = ([i for i, face in model.faces.items() if is_plate(face) is kind] for kind in (True, False))
    paths = {i: {(edge.curve.path) for use in model.faces[i].loop if isinstance((edge := model.edges[use.edge]).curve, PlaneNurbsCurve)}
             for i in plates}
    assert sorted(map(len, paths.values())) == [1, 1, 2]                 # the piece between the branches has both
    middle = max(paths, key=lambda i: len(paths[i]))
    assert [face_face(model, middle, shell, 1e-9, Work()) for shell in shells] == [True]*3


def test_leaning_plates_close_together_audit_clean():
    """1 cm apart, leaning 1/8 over their height: each plate stands in the chart box of the shell piece beyond the other."""
    model, _shell, _plates = frames((1.0625, 1.0725), (), .125)
    cut(model)
    assert strict_audit(model).clean


# -------------------------------------------------------------------------------------------------------- the bad models
def copied(target, source, *groups):
    """Faces of another model with their common edges and vertices, each group in a sheet of its own."""
    vertices, edges = {}, {}
    for faces in groups:
        target.add_sheet(tuple(copied_face(target, source, face, vertices, edges) for face in faces))
    for edge in edges.values():                                          # a joint is declared where the edge is shared
        if len(target.faces_using_edge(edge)) > 2:
            declare_joint_edge(target, edge, 1e-9)


def copied_face(target, source, face, vertices, edges):
    old, loop = source.faces[face], []
    assert not old.holes
    for use in old.loop:
        edge = source.edges[use.edge]
        for vertex in (edge.start, edge.end):
            if vertex not in vertices:
                vertices[vertex] = target.add_point(*source.vertex_position(vertex))
        if use.edge not in edges:
            ends = vertices[edge.start], vertices[edge.end]
            edges[use.edge] = (target.add_line(*ends) if type(edge.curve).__name__ == 'Straight'
                               else target.add_curve(*ends, edge.curve))
        loop.append(OrientedEdge(edges[use.edge], use.forward))
    return target.add_face_from_loop(tuple(loop), surface=old.surface)


def one_frame(x):
    model, _shell, _plates = frames((x,))
    cut(model)
    plates = [i for i, face in model.faces.items() if is_plate(face)]
    return model, [i for i in model.faces if i not in plates], plates


def test_the_copied_joint_is_clean_when_its_edges_are_shared():
    source, shells, plates = one_frame(1.)
    model = GeometryModel()
    copied(model, source, shells, plates)
    assert_clean(model)


@pytest.mark.parametrize('kind', ('plate and shell apart', 'shell halves apart', 'plate halves apart', 'no sheets'))
def test_a_joint_that_is_not_declared_is_reported(kind):
    """Faces with vertices and edges of their own at the joint; or shared edges, but no sheets that say so."""
    if kind == 'no sheets':
        model, _shell, _plates = frames((1.,), sheets='none')
        cut(model)
    else:
        source, shells, plates = one_frame(1.)
        model = GeometryModel()
        for groups in {'plate and shell apart': ((shells,), (plates,)), 'shell halves apart': ((shells[:1], plates), (shells[1:],)),
                       'plate halves apart': ((plates[:1], shells), (plates[1:],))}[kind]:
            copied(model, source, *groups)
    assert problems(model)


def test_a_plate_moved_by_a_micrometre_is_reported():
    here, there = one_frame(1.), one_frame(1.+1e-6)
    model = GeometryModel()
    copied(model, here[0], here[1])
    copied(model, there[0], there[2])
    assert problems(model)


def test_a_cut_that_is_left_out_is_reported():
    model, shell, plates = frames(places(2))
    cut(model, faces=(shell, plates[0]))
    assert problems(model)


@pytest.mark.parametrize('gap, clean', [(.5e-9, False), (1e-3, True)])
def test_an_extra_contact_away_from_the_joint_is_reported(gap, clean):
    """The plate piece of one frame keeps its joint with the shell, and a corner of a second plate ends ``gap`` from the shell."""
    model, _shell, _plates = frames((1.,))
    cut(model)
    x, z = 3., .5
    y = z*z/8+x/4+gap
    model.add_sheet((add_plate(model, ((x, y, z), (x, y+.5, z-.25), (x, y+.5, z+.25))),))
    assert strict_audit(model).clean is clean


def test_a_plate_that_crosses_too_flatly_is_reported():
    """The shell y = x/32 + x**2/1024 leaves the plate y = 0 at 1.8 degrees: 16 tolerances from the joint it is 1/2 tolerance away."""
    model = GeometryModel()
    row = -1/32+1/1024, -1/1024, 1/32+1/1024
    shell = add_face(model, NurbsSurface(2, 1, (0.,)*3+(1.,)*3, (0., 0., 1., 1.), tuple(
        tuple((x, y, z) for z in (0., 1.)) for x, y in zip((-1., 0., 1.), row))))
    plate = add_plate(model, ((-.5, 0., .25), (.5, 0., .25), (.5, 0., .75), (-.5, 0., .75)))
    for face in (shell, plate):
        model.add_sheet((face,))
    cut(model)
    assert len(model.faces) > 2 and problems(model)
    faces = {kind: [i for i, face in model.faces.items() if is_plate(face) is kind] for kind in (True, False)}
    assert {face_face(model, a, b, 1e-9, Work()) for a in faces[True] for b in faces[False]} == {None}


# ------------------------------------------------------------------------------------------- shapes on one plane, by hand
def polygons(*rings):
    """Polygons in the plane z = 0, in tolerances; equal corners and sides are shared."""
    model, vertices, edges, faces = GeometryModel(), {}, {}, []
    for ring in rings:
        for point in ring:
            if point not in vertices:
                vertices[point] = model.add_point(point[0]*TOL, point[1]*TOL, 0.)
        loop = []
        for a, b in zip(ring, ring[1:]+ring[:1]):
            if (b, a) in edges:
                loop.append(OrientedEdge(edges[b, a], False))
            else:
                if (a, b) not in edges:
                    edges[a, b] = model.add_line(vertices[a], vertices[b])
                loop.append(OrientedEdge(edges[a, b], True))
        faces.append(model.add_face_from_loop(tuple(loop), surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))))
    return model, faces


def faces_apart(*rings, work=None):
    from anygeometry._same_support_audit import faces_clean
    model, (first, second) = polygons(*rings)
    answers = {faces_clean(model, model.faces[a], model.faces[b], TOL, work or Work())
               for a, b in ((first, second), (second, first))}
    assert len(answers) == 1
    return answers.pop()


LEFT = [(0, 0), (0, 100), (-100, 100), (-100, 0)]


def test_two_halves_of_a_plate():
    assert faces_apart(LEFT, [(0, 100), (0, 0), (100, 0), (100, 100)])
    assert faces_apart(LEFT, [(20, 0), (100, 0), (100, 100), (20, 100)])                    # nothing shared
    assert faces_apart(LEFT, [(0, 0), (0, -100), (100, -100), (100, 0)])                    # one corner


def test_faces_on_the_same_side_of_their_joint_are_refused():
    assert not faces_apart(LEFT, [(0, 100), (0, 0), (-50, 0), (-50, 100)])                  # sides along each other
    assert not faces_apart(LEFT, [(0, 100), (0, 0), (-50, 50)])                             # inside
    assert not faces_apart([(0, 0), (0, 100), (-100, 100), (-100, 0)], [(-60, 40), (-40, 40), (-40, 60), (-60, 60)])


def test_a_side_that_reaches_the_other_face_away_from_the_joint_is_refused():
    def hook(gap):
        """Shares the side from (0, 0) to (0, 100) and reaches round the left half to ``gap`` below its lower side."""
        return [(0, 100), (0, 0), (0, -50), (-60, -50), (-60, -gap), (-70, -gap), (-70, -80), (100, -80), (100, 100)]
    assert faces_apart(LEFT, hook(5))
    assert not faces_apart(LEFT, hook(.5))
    assert not faces_apart(LEFT, hook(0))
    assert not faces_apart(LEFT, hook(-5))


@pytest.mark.parametrize('degrees, clean', [(90, True), (30, True), (12, True), (8, False), (5, False)])
def test_the_angle_between_two_faces_that_share_a_corner(degrees, clean):
    """At 5 degrees the sides are within a tolerance until 11 tolerances from the corner. (8 degrees keeps the contract, at
    7.2 tolerances, and is refused: the certificate needs some room.)"""
    c, s = 100*math.cos(math.radians(degrees)), 100*math.sin(math.radians(degrees))
    assert faces_apart([(0, 0), (100, 0), (100, -100)], [(0, 0), (c, s), (-50, 100)]) is clean


def test_shared_corners_closer_than_two_joint_balls_are_refused():
    def pair(height):
        return LEFT[:1]+[(0, height), (-100, 100)], [(0, height), (0, 0), (100, 0), (100, 100)]
    assert faces_apart(*pair(17)) and not faces_apart(*pair(16))


def test_faces_in_parallel_planes_are_not_on_one_support():
    from anygeometry._same_support_audit import faces_clean
    model = GeometryModel()
    faces = [model.faces[add_plate(model, ((x, 0., z), (x+1., 0., z), (x+1., 1., z), (x, 1., z)))] for x, z in ((0., 0.), (2., 1e-12))]
    assert not faces_clean(model, *faces, 1e-9, Work())


def leaving(bend):
    """In tolerances: an edge leaves the corner (0, 0) of the lower half plane along z = t(17 - 8 bend t + bend t**2)/8. For
    ``bend`` 1 this is t((t - 4)**2 + 1)/8: 1.25 away at t = 2, and 1/2 away again at t = 4, within 8 tolerances of the corner."""
    def cubic(c0, c1, c2, c3):                                           # Bezier values on 0 <= t <= 12
        return c0, c0+c1*12/3, c0+2*c1*12/3+c2*144/3, c0+c1*12+c2*144+c3*1728
    xs, zs = cubic(0, 1, 0, 0), cubic(0, 17/8, -bend, bend/8)
    shell = NurbsSurface(3, 1, (0.,)*4+(1.,)*4, (0., 0., 1., 1.), tuple(
        tuple((x*TOL, y, z*TOL) for y in (-1., 1.)) for x, z in zip(xs, zs)))
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)), shell, 0)
    model = GeometryModel()
    ends = [model.add_point(*point) for point in curve.evaluate(np.array([0., 1.]))]
    edge = model.add_curve(*ends, curve)
    corner = min(ends, key=lambda v: float(np.linalg.norm(model.vertex_position(v))))
    others = [model.add_point(*point) for point in ((.1, 0., 0.), (.1, 0., -.1), (0., 0., -.1))]
    ring = [corner, *others]
    lines = tuple(OrientedEdge(model.add_line(a, b), True) for a, b in zip(ring, ring[1:]+ring[:1]))
    return model, edge, model.add_face_from_loop(lines, surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)))


@pytest.mark.parametrize('bend, clean', [(0, True), (1, False)])
def test_an_edge_that_comes_back_to_the_face_is_refused(bend, clean):
    from anygeometry._same_support_audit import edge_face_clean
    model, edge, face = leaving(bend)
    points = model.edges[edge].curve.evaluate(np.linspace(0., 1., 4001))/TOL
    points = points[np.argsort(points[:, 0])]
    assert np.interp((2., 4.), points[:, 0], points[:, 2]) == pytest.approx((1.25, .5) if bend else (4.25, 8.5), abs=1e-3)
    assert edge_face_clean(model, edge, model.faces[face], TOL, Work()) is clean
    assert (edge_face(model, edge, face, TOL, Work()) is True) is clean


@pytest.mark.parametrize('length', [20, 500, 100000])
@pytest.mark.parametrize('degrees, clean', [(5, False), (10, False), (14, False), (15, True), (30, True), (90, True)])
def test_the_least_angle_between_an_edge_and_a_side_is_that_of_two_edges(degrees, clean, length):
    """The stretches before the planes at one tolerance on either side of the best direction end within 8 tolerances from
    2 asin(1/8) = 14.4 degrees on, also where a flatter pair would come no closer than a tolerance outside the ball."""
    from anygeometry._same_support_audit import edge_face_clean
    from anygeometry.section_audit import edge_edge
    c, s = length*math.cos(math.radians(degrees)), length*math.sin(math.radians(degrees))
    model, (face,) = polygons([(0, 0), (1000, 0), (1000, -1000), (-1000, -1000)])
    corner = next(v for v in model.vertices if not any(model.vertex_position(v)))
    edge = model.add_line(corner, model.add_point(c*TOL, s*TOL, 0.))
    assert edge_face_clean(model, edge, model.faces[face], TOL, Work()) is clean
    side = next(i for i, other in model.edges.items() if (other.start, other.end) == (corner, 2))
    assert (edge_edge(model, side, edge, TOL, Work()) is True) is clean  # main's rule for the two edges


def test_a_refusal_names_the_joint_and_its_angle():
    """A deck whose straight side runs out along the shell at 14 and at 27 degrees; main's rule for two edges needs 14.4."""
    knots = (0.,)*3+(1.,)*3
    for slope, flat in ((.25, True), (.5, False)):
        surface = NurbsSurface(2, 2, knots, knots, tuple(tuple((x, 2-slope*x+.1*z, z) for z in (-1., 0., 1.)) for x in (0., 2., 4.)))
        model = GeometryModel()
        add_face(model, surface)
        model.add_plate([model.add_point(*p) for p in ((-1., 1.4, .1), (5., 1.4, .1), (5., 4., .1), (-1., 4., .1))])
        for face in list(model.faces):
            model.add_sheet([face])
        cut(model)
        if not flat:
            assert_clean(model)
            continue
        details = [dict(issue.details) for issue in strict_audit(model).issues]
        named = [each for each in details if 'joint_angle_degrees' in each]
        assert named and {each['joint_angle_degrees'] for each in named} == {'14.0'}
        corner, = {int(each['joint_vertex']) for each in named}
        assert model.vertex_position(corner) == pytest.approx((2.44, 1.4, .1), abs=1e-6)


def test_a_side_of_the_shell_beyond_the_end_of_a_deck():
    """The deck runs out along the shell; the cut goes on to the side of the shell, a metre from the deck but in its plane."""
    def model(end):                                                     # the shell's side x = 4 is beside the deck at z = 1 and meets its plane at y = .12
        knots = (0.,)*3+(1.,)*3
        surface = NurbsSurface(2, 2, knots, knots, tuple(tuple((x, y+1.2*z, z) for z in (-1., 0., 1.)) for x, y in ((0., 3.), (2., 1.), (4., 0.))))
        result = GeometryModel()
        add_face(result, surface)
        result.add_plate([result.add_point(*p) for p in ((-1., end, .1), (5., end, .1), (5., 4., .1), (-1., 4., .1))])
        for face in list(result.faces):
            result.add_sheet([face])
        cut(result)
        return result
    for end in (1., .5):
        assert_clean(model(end))


@pytest.mark.parametrize('gap, clean', [(-3, False), (0, False), (.5, False), (.9, False), (2.5, True), (50, True)])
def test_an_edge_that_crosses_the_plane_of_a_plate_beside_it(gap, clean):
    """A section edge through the plane ``gap`` tolerances beside the straight side of a plate, square to it."""
    model = GeometryModel()
    shell = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((gap*TOL, -1., -1.), (gap*TOL, 1., -1.)), ((gap*TOL, -1., 1.), (gap*TOL, 1., 1.))))
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)), shell, 0)
    edge = model.add_curve(*(model.add_point(*point) for point in curve.evaluate(np.array([0., 1.]))), curve)
    ring = [model.add_point(x, y, 0.) for x, y in ((0., -.5), (0., .5), (-1., .5), (-1., -.5))]
    face = model.add_plate(ring)
    assert (edge_face(model, edge, face, TOL, Work()) is True) is clean


def test_an_edge_that_crosses_the_plane_in_a_hole_of_the_plate():
    for x, clean in ((0., True), (.5, False), (.0995, False), (.09, True)):
        model, (face,) = polygons([(-1000, -1000), (1000, -1000), (1000, 1000), (-1000, 1000)])
        ring = [model.add_point(*point, 0.) for point in ((-.1, -.1), (-.1, .1), (.1, .1), (.1, -.1))]
        lines = [OrientedEdge(model.add_line(a, b), True) for a, b in zip(ring, ring[1:]+ring[:1])]
        model._put_entity('face', replace(model.faces[face], holes=(tuple(lines),)))
        shell = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((x, -1., -1.), (x, 1., -1.)), ((x, -1., 1.), (x, 1., 1.))))
        curve = PlaneNurbsCurve.from_plane(Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)), shell, 0)
        edge = model.add_curve(*(model.add_point(*point) for point in curve.evaluate(np.array([0., 1.]))), curve)
        assert (edge_face(model, edge, face, TOL, Work()) is True) is clean


def test_an_edge_in_a_corner_of_more_than_180_degrees_is_refused():
    """The edge leaves between the two sides of a notch: no single direction has the edge on one side and the face on the other."""
    from anygeometry._same_support_audit import edge_face_clean, faces_clean
    square = [(-128, -128), (0, -128), (0, 0), (128, 0), (128, 128), (-128, 128)]
    for ring, end, clean in ((square, (128, -128), False), (square[2:], (128, -128), True), (square[2:], (0, -128), True),
                             ([(0, 0), (128, 0), (128, 128), (-128, 128), (-128, 0)], (0, -128), False)):
        model, (face,) = polygons(ring)
        corner = next(v for v in model.vertices if not any(model.vertex_position(v)))
        edge = model.add_line(corner, model.add_point(end[0]*TOL, end[1]*TOL, 0.))
        assert edge_face_clean(model, edge, model.faces[face], TOL, Work()) is clean
        assert (edge_face(model, edge, face, TOL, Work()) is True) is clean
    # two faces may meet there: their contract has no direction, only the 8 tolerances about the corner
    model, faces = polygons(square, [(0, 0), (60, -128), (128, -60)])
    assert faces_clean(model, *(model.faces[i] for i in faces), TOL, Work())


def test_a_flat_crossing_at_a_shared_corner_is_refused():
    """In tolerances, the plate (0, 0), (128, 64), (128, 128) at z = 0 and the shell z = 5 y/32, y >= 0, share one corner. (9, 5, 0) and
    (9, 5, 25/32) are 25/32 apart and more than 10 from it. Where the shell is steep, the same pair is clean."""
    for slope, clean in ((5/32, False), (4., True)):
        model = GeometryModel()
        shell = add_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(tuple(
            (x*TOL, y*TOL, slope*y*TOL) for y in (-128., 128.)) for x in (0., 256.))), ((0., .5), (1., .5), (1., 1.), (0., 1.)))
        corner = next(v for v in model.vertices if float(np.linalg.norm(model.vertex_position(v))) < 1e-12)
        plate = model.add_plate([corner, model.add_point(128*TOL, 64*TOL, 0.), model.add_point(128*TOL, 128*TOL, 0.)])
        assert (face_face(model, plate, shell, TOL, Work()) is True) is clean


def test_an_edge_on_several_vertices_of_a_face():
    """Across a notch from corner to corner, out of a corner, out of the bottom of the notch, along a side, and through the face."""
    from anygeometry._same_support_audit import edge_face_clean
    notched = [(-100, -100), (100, -100), (100, 100), (40, 100), (0, 0), (-40, 100), (-100, 100)]
    for ring, a, b, clean in ((notched, (40, 100), (-40, 100), True), (notched, (100, 100), (200, 200), True),
                              (notched, (0, 0), (0, 200), False),
                              (notched, (40, 100), (-100, 100), False), (notched, (-100, -100), (100, 100), False)):
        model, (face,) = polygons(ring)
        at = {tuple(np.rint(model.vertex_position(v)/TOL).astype(int)[:2]): v for v in model.vertices}
        edge = model.add_line(at[a], at[b] if b in at else model.add_point(b[0]*TOL, b[1]*TOL, 0.))
        assert edge_face_clean(model, edge, model.faces[face], TOL, Work()) is clean


def test_two_faces_with_a_common_side_and_a_common_corner_elsewhere():
    left = [(0, 0), (0, 100), (100, 200), (-100, 200), (-100, 0)]
    for corner, clean in (((100, 200), True), ((60, 160), False)):     # the corner of both, and a corner on the other's side
        assert faces_apart(left, [(0, 100), (0, 0), (200, 0), (200, 100), corner, (100, 100)]) is clean


def test_a_section_that_crosses_its_own_joint_is_refused():
    """The section of the plane of the plate starts along the common side x = 0, turns, and comes back through it at y = 30 into the
    plate. The shell ends .06 above the plane there, far from the joint. The plate reaches 6 tolerances past the first turn, so
    that only the second route is asked. Lengths are with a tolerance of .1."""
    from anygeometry._same_support_audit import section_outside
    from anygeometry.section_audit import _paths, _plane_shell_apart, _plane_shell_clean
    from test_section_audit import Builder
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    for back, clean, retained in ((60., False, False), (-10., True, False), (60., False, True), (-10., True, True)):
        corners = (0., 0.), (0., 100.), (-60., 100.), (-60., 30.), (back, 30.)
        surface = NurbsSurface(1, 1, (0., 0., .25, .5, .75, 1., 1.), (0., 0., 1., 1.),
                               tuple(((x, y, -50.), (x, y, 50.)) for x, y in corners))
        path = PlaneNurbsCurve.from_plane(plane, surface, 0)
        if path.evaluate(0.)[1] != 0.:
            path = path.subcurve(1., 0.)
        side = path.subcurve(0., .25)
        builder = Builder(surface)
        model = builder.model
        a, z = map(tuple, side.chart(np.array([0., 1.])))
        joint = builder.section(side, a, z)
        ring = [builder.vertex(z), *(model.add_point(x, y, 0.) for x, y in (
            (0., 100.6), (-20., 100.6), (-20., 200.), (200., 200.), (200., -100.), (0., -100.))), builder.vertex(a)]
        if retained:                                                    # no overhang, and a retained side
            del ring[1:3]
        plate = model.add_face([joint, *(straight_or_retained(model, i, k, retained and n == 1)
                                         for n, (i, k) in enumerate(zip(ring, ring[1:])))], surface=plane)
        ring = [z, (.5, .25), (1., .25), (1., .4996), (.5, .75), (0., .75), a]
        shell = model.add_face([joint, *(builder.segment(i, k) for i, k in zip(ring, ring[1:]))], surface=surface)
        faces, corners = (model.faces[plate], model.faces[shell]), {builder.vertex(a), builder.vertex(z)}
        rest = path.subcurve(.25, 1.)
        arguments = model, *faces, [side], corners, .1
        assert not _plane_shell_clean(*arguments, Work(), _paths(plane, surface))
        assert _plane_shell_apart(*arguments, Work(), _paths(plane, surface)) is clean
        assert (face_face(model, plate, shell, .1, Work()) is True) is clean
        assert section_outside(model, rest, faces[0], 3, 5, corners, {joint}, .1, Work()) is clean


def straight_or_retained(model, a, b, retained):
    """A side of a plate: a line, or the same line as a retained part of an authored one."""
    if not retained:
        return model.add_line(a, b)
    return model.add_curve(a, b, LineRange(tuple(model.vertex_position(a)), tuple(model.vertex_position(b))))


@pytest.mark.parametrize('end, clean', [((128., -128.), False), ((128., 0.), True)])
def test_a_section_out_of_a_notch_of_a_plate_with_a_retained_side(end, clean):
    """The notch is the corner of 270 degrees at (0, 0). Out of a corner of 135 degrees the section may leave. In tolerances."""
    ring = [(-128, -128), (0, -128), (0, 0), *([] if clean else [(128, 0), (128, 128)]), (-128, 128)]
    model = GeometryModel()
    vertices = [model.add_point(x*TOL, y*TOL, 0.) for x, y in ring]
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    plate = model.add_face([straight_or_retained(model, a, b, i == 0) for i, (a, b) in
                            enumerate(zip(vertices, vertices[1:]+vertices[:1]))], surface=plane)
    x, y = (value*TOL for value in end)
    wall = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((0., 0., -1.), (0., 0., 1.)), ((x, y, -1.), (x, y, 1.))))
    section = PlaneNurbsCurve.from_plane(plane, wall, 0)
    corner = vertices[ring.index((0, 0))]
    ends = [corner if np.linalg.norm(point) < 1e-9 else model.add_point(*point) for point in section.evaluate(np.array([0., 1.]))]
    edge = model.add_curve(*ends, section)
    assert (edge_face(model, edge, plate, TOL, Work()) is True) is clean


def test_plates_with_a_retained_side_keep_to_the_joint_ball():
    """The plate has a retained side. Its sharp corner stands 5/32 of the slope beside the shell: (9, 5, 0) and (9, 5, 25/32) in
    tolerances are closer than 1 and more than 10 from the common side y = 0, x <= 0. A steep shell is clean."""
    from test_section_audit import Builder
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    for slope, clean in ((5/32, False), (4., True)):
        surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(tuple(
            (x, y, slope*y) for y in (-128., 128.)) for x in (-128., 128.)))
        path = PlaneNurbsCurve.from_plane(plane, surface, 0)
        if path.evaluate(0.)[0] > 0:
            path = path.subcurve(1., 0.)
        side = path.subcurve(0., .5)
        builder = Builder(surface)
        model = builder.model
        a, z = map(tuple, side.chart(np.array([0., 1.])))
        joint = builder.section(side, a, z)
        tip = model.add_point(128., 64., 0.)
        plate = model.add_face([joint, straight_or_retained(model, builder.vertex(z), tip, True),
                                model.add_line(tip, builder.vertex(a))], surface=plane)
        ring = [z, (1., .5), (1., 1.), (0., 1.), a]
        shell = model.add_face([joint, *(builder.segment(i, k) for i, k in zip(ring, ring[1:]))], surface=surface)
        assert (face_face(model, plate, shell, 1., Work()) is True) is clean


def test_a_plug_in_a_hole_of_a_plate():
    from anygeometry._same_support_audit import faces_clean
    outer, inner = [(-100, -100), (100, -100), (100, 100), (-100, 100)], [(-30, -30), (30, -30), (30, 30), (-30, 30)]
    for holes in (True, False):
        model, (plate, plug) = polygons(outer, inner)
        if holes:
            model._put_entity('face', replace(model.faces[plate], holes=(model.faces[plug].loop,)))
        assert faces_clean(model, model.faces[plate], model.faces[plug], TOL, Work()) is holes


# ---------------------------------------------------------------------------------------------------- pieces of one shell
def drop(gap):
    """A shell bent round to a drop: its two ends u = 0 and u = 1 are ``gap`` apart."""
    return NurbsSurface(3, 1, (0.,)*4+(1.,)*4, (0., 0., 1., 1.), tuple(
        tuple((x, y, z) for z in (0., 1.)) for x, y in ((0., 0.), (1., 1.), (-1., 1.), (-gap, 0.))))


def test_near_in_space_is_near_along_the_shell():
    from anygeometry._same_support_audit import _near_is_local
    whole = (0., 1.), (0., 1.)
    for surface, answer in ((valley(), True), (valley((.5,)), True), (drop(.1), True), (drop(1e-9), False)):
        work = Work()
        work.memory = {}
        assert _near_is_local(surface, whole, 16e-9, work) is answer
        first = work.boxes
        assert _near_is_local(surface, whole, 16e-9, work) is answer and work.boxes == 2*first > 0
    work = Work(max_boxes=1)
    work.memory = {}
    assert not _near_is_local(drop(.1), whole, 16e-9, work)


def test_an_edge_and_a_face_at_the_two_ends_of_a_bent_shell():
    """The shell is folded only as a whole: over the chart of the face alone, near in space is near along the shell."""
    from anygeometry._same_support_audit import edge_face_clean, faces_clean
    for gap, clean in ((.5e-9, False), (.1, True)):
        model, surface = GeometryModel(), drop(gap)
        first = add_face(model, surface, ((0., 0.), (.1, 0.), (.1, 1.), (0., 1.)))
        second = add_face(model, surface, ((.9, .25), (1., .25), (1., .75), (.9, .75)))
        edge = model.faces[second].loop[1].edge                         # u = 1
        assert edge_face_clean(model, edge, model.faces[first], 1e-9, Work()) is clean
        assert faces_clean(model, model.faces[first], model.faces[second], 1e-9, Work()) is clean


def test_pieces_of_a_shell_that_overlap_or_touch_are_reported():
    from anygeometry._same_support_audit import faces_clean
    surface = valley()
    for low, clean in ((.5, False), (.4, False), (.5+1e-10, False), (.5+1e-6, True)):
        model = GeometryModel()
        faces = [model.faces[add_face(model, surface, ring)] for ring in (
            ((0., 0.), (1., 0.), (1., .5), (0., .5)), ((0., low), (1., low), (1., 1.), (0., 1.)))]
        assert faces_clean(model, *faces, 1e-9, Work()) is clean


def test_the_verdict_and_the_work_do_not_depend_on_what_was_remembered():
    model, _shell, _plates = frames((1.,))
    cut(model)
    pairs = [(a, b) for a in model.faces for b in model.faces if a < b]
    memory, counts = {}, []
    for order in (pairs, pairs[::-1]):
        for pair in order:
            fresh, warm = Work(), Work()
            fresh.memory, warm.memory = {}, memory
            one, two = (model.faces[i].surface for i in pair)
            flat = [isinstance(surface, Plane) for surface in (one, two)]
            if flat[0] != flat[1]:
                answers = [face_face(model, *pair, 1e-9, work) for work in (fresh, warm)]
            elif all(flat):
                answers = [plane_faces(model, *pair, 1e-9, work) for work in (fresh, warm)]
            else:
                from anygeometry.section_audit import shell_faces
                answers = [shell_faces(model, *pair, 1e-9, work) for work in (fresh, warm)]
            assert answers == [True, True]
            counts.append((fresh.boxes, fresh.subdivisions) == (warm.boxes, warm.subdivisions))
    assert all(counts)


def test_curve_boxes_are_charged_as_if_nothing_were_remembered():
    """Also where the process has dropped the arcs of a section curve in between, so that they are built and charged again."""
    from anygeometry.section_audit import edge_edge
    from anygeometry.support_curves import _SECTIONS
    model, _shell, _plates = frames((1.,))
    cut(model)
    section = next(i for i, edge in model.edges.items() if isinstance(edge.curve, PlaneNurbsCurve))
    ends = {model.edges[section].start, model.edges[section].end}
    others = [i for i, edge in model.edges.items() if i != section and ends & {edge.start, edge.end}]
    memory = {}
    for dropped in (False, True, True):
        for other in others:
            works = [Work(), Work()]
            works[1].memory = memory
            for work in works:
                if dropped:
                    _SECTIONS.clear()
                assert edge_edge(model, section, other, 1e-9, work) is True
            assert len({(work.boxes, work.subdivisions) for work in works}) == 1
            tight = Work(max_boxes=works[0].boxes-1)
            tight.memory = memory
            if dropped:
                _SECTIONS.clear()
            assert edge_edge(model, section, other, 1e-9, tight) is None


@pytest.mark.parametrize('span', [(0., 1.), (.25, .5)])
def test_a_remembered_box_is_charged_with_the_arcs_the_process_has_dropped(span):
    from anygeometry.section_audit import _curve_of
    from anygeometry.support_curves import _SECTIONS
    model, _shell, _plates = frames((1.,))
    cut(model)
    piece = _curve_of(model, next(i for i, edge in model.edges.items() if isinstance(edge.curve, PlaneNurbsCurve)))
    piece.box(*span)                                                    # the arcs are held from here on
    memory, costs = {}, []
    for dropped in (False, True):
        for known in ({}, memory):
            work = Work()
            work.memory = known
            if dropped:
                _SECTIONS.clear()
            with charging(work):
                piece.box(*span)
            costs.append((work.boxes, work.subdivisions))
    assert memory and costs[0] == costs[1] and costs[2] == costs[3]
    assert costs[2][0] > costs[0][0]                                    # building the arcs costs something


def test_edges_apart_are_charged_as_if_nothing_were_remembered():
    from anygeometry._same_support_audit import _apart
    from anygeometry.support_curves import _SECTIONS
    from fractions import Fraction
    model, _shell, _plates = frames((1.,))
    cut(model)
    section = next(i for i, edge in model.edges.items() if isinstance(edge.curve, PlaneNurbsCurve))
    ends = {model.edges[section].start, model.edges[section].end}
    other = next(i for i, edge in model.edges.items() if i != section and not ends & {edge.start, edge.end}
                 and not isinstance(edge.curve, PlaneNurbsCurve))
    lengths = Fraction(13, 10**10), Fraction(67, 10**10)
    warm = {}
    for dropped in (False, True, False, True):
        counts = []
        for memory in ({}, warm):
            work = Work()
            work.memory = memory
            if dropped:
                _SECTIONS.clear()
            answer = _apart(model, section, other, *lengths, work)
            counts.append((answer, work.boxes, work.subdivisions))
        assert counts[0] == counts[1] and counts[0][0]
        for memory in ({}, warm):                                       # one box short
            work = Work(max_boxes=counts[0][1]-1)
            work.memory = memory
            if dropped:
                _SECTIONS.clear()
            with charging(work):
                try:
                    answer = _apart(model, section, other, *lengths, work)
                except PlaneNurbsNotCertified:
                    answer = False
            assert not (answer and work.boxes <= work.max_boxes)


def test_the_area_of_a_loop_includes_its_closures():
    """In the chart, three sides that end 1e-5 beside each other: the open sides have the opposite sign of the closed loop."""
    from anygeometry._same_support_audit import _Support
    from types import SimpleNamespace as Space
    surface, h = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.)))), 1e-5
    sides = ((0., 0.), (.9, 0.)), ((.9, 3*h), (.9-h, h)), ((.9-2*h, 4*h), (0., 0.))
    edges = {i: Space(curve=CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), side))) for i, side in enumerate(sides)}
    support = Space(flat=False, surface=surface, model=Space(edges=edges))
    for low, high in _Support.areas(support, tuple(OrientedEdge(i, True) for i in edges)):
        assert 0 < low <= 1.800005e-5*(1+1e-9) and high >= 1.800005e-5*(1-1e-9)


def test_the_area_of_retained_lines_is_exact():
    """Far from the origin, a triangle between exact points that no float holds: rounding its corners turns it over."""
    from fractions import Fraction as Q
    from types import SimpleNamespace as Space
    from anygeometry._same_support_audit import _Support
    x, u = 2.**10, 2.**-42
    model = GeometryModel()
    lines = (LineRange((x, 0., 0.), (x+80+11*u, 80., 0.), (Q(0), Q(1, 8))),
             LineRange((x+7+u, 7., 0.), (x+23+3*u, 23., 0.), (Q(3, 16), Q(13, 16))),
             LineRange((x, 0., 0.), (x+160+21*u, 160., 0.), (Q(1, 8), Q(0))))
    corners = [model.add_point(*(float(value) for value in line.exact_point(0))) for line in lines]
    loop = tuple(OrientedEdge(model.add_curve(a, b, line), True) for a, b, line in zip(corners, corners[1:]+corners[:1], lines))
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    points = [[Q(value) for value in line.exact_point(t)] for line in lines for t in (0, 1)]
    area = sum(p[0]*q[1]-p[1]*q[0] for p, q in zip(points, points[1:]+points[:1]))/2
    assert [low <= area <= high and low > 0 for low, high in
            _Support.areas(Space(flat=True, surface=plane, model=model), loop)] == [True]


def test_the_sides_of_a_face_follow_the_depth_limit():
    from anygeometry._same_support_audit import _Support
    model, _shell, _plates = frames((1.,))
    cut(model)
    for face in model.faces.values():
        counts = []
        for depth in (1, 2, 32):
            work = Work(max_depth=depth)
            with charging(work):
                support = _Support(model, face, 1e-9, work)
                before = work.subdivisions
                support.loop_signs(face)
            counts.append(work.subdivisions-before)
        assert counts == sorted(counts)
        if not support.flat:
            assert counts[0] == sum(isinstance(model.edges[item.edge].curve, PlaneNurbsCurve) for item in face.loop)


def test_the_depth_limit_holds_also_for_what_was_remembered():
    from anygeometry._same_support_audit import _near_is_local
    memory = {}
    for depth, answer in ((32, True), (1, False), (32, True)):
        work = Work(max_depth=depth)
        work.memory = memory
        assert _near_is_local(drop(.1), ((0., 1.), (0., 1.)), 16e-9, work) is answer and work.subdivisions > 0


def test_a_surface_with_very_small_weights_has_sound_hulls():
    from anygeometry._same_support_audit import _Cells
    for weight in (1., 5e-324, 1e300):
        surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((0., 0., 0.), (0., .5, 0.)), ((.5, 0., 0.), (.5, .5, 0.))),
                               ((weight,)*2,)*2)
        cells = _Cells(surface)
        low, high = cells.hull(((0., 1.), (0., 1.)))
        centre = [float(value) for value in cells.centre]
        assert all(a+c <= 0. and b+c >= top for a, b, c, top in zip(low, high, centre, (.5, .5, 0.)))
        assert cells.local(((0., 1.), (0., 1.)))


def test_a_budget_that_runs_out_refuses():
    model, _shell, _plates = frames((1.,))
    cut(model)
    from anygeometry.section_audit import shell_faces
    pair = [i for i, face in model.faces.items() if not is_plate(face)]
    full = Work()
    assert shell_faces(model, *pair, 1e-9, full)
    for share in (0, .3, .9):
        assert shell_faces(model, *pair, 1e-9, Work(max_boxes=int(share*full.boxes))) is None
    assert shell_faces(model, *pair, 1e-9, Work(max_boxes=full.boxes))


def test_the_box_of_a_patch_is_the_one_of_patch_bounds():
    from anygeometry._audit_memory import patch_box
    random = np.random.default_rng(20261230)
    for surface in (valley(), valley((.5,)), drop(.1)):
        net = surface.exact_net()
        for _ in range(20):
            box = tuple(tuple(sorted(map(float, random.random(2)))) for _axis in range(2))
            assert [list(map(float, side)) for side in patch_box(surface, box, net)] == [
                list(map(float, side)) for side in surface.patch_bounds(box, net)[:2]]


def test_a_part_of_the_chart_box_beyond_the_trim_is_told_apart():
    from anygeometry._trimmed_area import outside_face
    from anygeometry.section_audit import _charging
    model = GeometryModel()
    face = model.faces[add_face(model, valley(), ((0., 0.), (1., 0.), (0., 1.)), (((.1, .1), (.1, .4), (.4, .1)),))]
    work = Work()
    with _charging(work):
        def outside(u0, u1, v0, v1):
            return outside_face(model, face, ((u0, u1), (v0, v1)), 1e-9, work)
        shallow = Work(max_depth=1)
        assert not outside_face(model, face, ((.7, .72), (.32, .33)), 1e-9, shallow) and outside(.7, .72, .32, .33)
        assert work.subdivisions > 0
        assert outside(.6, .9, .6, .9) and outside(.15, .2, .15, .2)      # beyond the slope, in the hole
        assert not outside(.6, .9, .3, .9) and not outside(.02, .05, .02, .05) and not outside(.5, .9, .5, .9)
        assert not outside(.0, .9, .0, .9)
    assert work.boxes > 0
