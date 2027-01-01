"""Several flat plates that do not cross, cut against one NURBS shell in one call.

The expected answers come from the equation of the shell, from counts and tables made by hand, or from a bisection
written here; never from the code under test.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import permutations
import math

import pytest

from anygeometry import (ConnectionIntent, GeometryModel, IntersectionBatchPolicy, OrientedEdge, Plane,
                         apply_intersections, plan_intersections)
from anygeometry.entities import EntityRef
from anygeometry.errors import GeometryError
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.serialization import to_dict
from anygeometry.structural import SheetTopologyPolicy
from anygeometry.support_curves import PlaneNurbsCurve

CONNECT = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
CORNERS = (0., 0.), (1., 0.), (1., 1.), (0., 1.)


def valley(knots=(), width=2.):
    """The shell x = z - (y - 1/2)**2 for 0 <= z <= 1 and |y - 1/2| <= width/2; ``knots``: extra knots along z.

    The plane x = c cuts it in the parabola z = c + (y - 1/2)**2.
    """
    rows = 0., *knots, 1.
    half = width/2
    square = (half*half, -half*half, half*half)                                  # the square of y - 1/2 on [-half, half]
    return NurbsSurface(2, 1, (0.,)*3 + (1.,)*3, (0., 0., *knots, 1., 1.), tuple(
        tuple((z-square[i], .5+half*(i-1), z) for z in rows) for i in range(3)))


def add_face(model, surface, corners=CORNERS, holes=()):
    loops = []
    for ring in (corners, *holes):
        curves = [CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (a, ring[(i+1) % len(ring)])))
                  for i, a in enumerate(ring)]
        vertices = [model.add_point(*curve.exact_point(0)) for curve in curves]
        loops.append(tuple(OrientedEdge(model.add_curve(vertices[i], vertices[(i+1) % len(ring)], curve), True)
                           for i, curve in enumerate(curves)))
    face = model.add_face_from_loop(loops[0], surface=surface)
    if holes:
        model._put_entity('face', replace(model.faces[face], holes=tuple(loops[1:])))
    return face


def add_plate(model, points, holes=()):
    face = model.add_plate([model.add_point(*point) for point in points])
    loops = tuple(tuple(OrientedEdge(edge, True) for edge in model.add_polyline(
        [model.add_point(*point) for point in ring], close=True)) for ring in holes)
    if loops:
        model._put_entity('face', replace(model.faces[face], holes=loops))
    return face


def upright(x, y=(-.25, 1.25), z=(-1., .5), lean=0.):
    """A plate at x (x + lean at its upper edge)."""
    return (x, y[0], z[0]), (x, y[1], z[0]), (x+lean, y[1], z[1]), (x+lean, y[0], z[1])


def cut(model, policy=CONNECT, faces=None):
    faces = tuple(model.handle('face', i) for i in (faces or model.faces))
    return apply_intersections(model, plan_intersections(model, faces, policy=policy), policy=policy)


def counts(model):
    return len(model.faces), len(model.edges), len(model.vertices), sum(
        len(model.faces_using_edge(edge)) == 4 for edge in model.edges)


def is_plate(face):
    return isinstance(face.surface, Plane)


def corners(model, loop):
    return [tuple(map(float, model.vertex_position(model.oriented_start_vertex(use)))) for use in loop]


def refused_unchanged(model, match, policy=CONNECT):
    before, revision = to_dict(model), model.revision
    with pytest.raises(GeometryError, match=match):
        cut(model, policy)
    assert to_dict(model) == before and model.revision == revision


# --------------------------------------------------------------------------------- the table: frames across a shell
def frames(positions, knots=(), lean=0., sheets='each'):
    """The shell y = z**2/8 + x/4 on 0 <= x <= 4, 0 <= z <= 1 with frames across it: each plate is cut once.

    A frame at x has y from -1 to 2 and z from .125 to .875, so it ends inside the shell; ``lean`` moves its upper edge.
    """
    rows = 0., *knots, 1.
    # degree 2 along z; with a knot at 1/2 the same surface has four rows
    square = {(): (0., 0., .125), (.5,): (0., 0., .0625, .125)}[tuple(knots)]
    height = {(): (0., .5, 1.), (.5,): (0., .25, .75, 1.)}[tuple(knots)]
    surface = NurbsSurface(1, 2, (0., 0., 1., 1.), (0.,)*3 + tuple(knots) + (1.,)*3, tuple(
        tuple((x, y+x/4, z) for y, z in zip(square, height)) for x in (0., 4.)))
    model = GeometryModel()
    shell = add_face(model, surface)
    plates = [add_plate(model, upright(x, (-1., 2.), (.125, .875), lean)) for x in positions]
    if sheets == 'each':
        for face in (shell, *plates):
            model.add_sheet((face,))
    elif sheets == 'one':
        model.add_sheet((shell, *plates), policy=SheetTopologyPolicy(connectivity='allow_disconnected'))
    return model, shell, plates


def places(count):
    return [.25+3.5*i/max(1, count-1) for i in range(count)]


@pytest.mark.parametrize('lean', (0., .125))
@pytest.mark.parametrize('knots', ((), (.5,)))
@pytest.mark.parametrize('count', (1, 2, 6))
def test_the_table_of_counts(count, knots, lean):
    """1+3F faces, 4+11F+K edges, 4+8F+K vertices, F+K edges with four faces; K: knots on the joints."""
    model, _shell, _plates = frames(places(count), knots, lean)
    cut(model)
    stations = count*len(knots)
    assert counts(model) == (1+3*count, 4+11*count+stations, 4+8*count+stations, count+stations)
    assert model.validate_topology() == ()


def test_every_edge_has_its_faces_and_directions_and_every_piece_its_plate():
    """The table made by hand: shell strips 0..3 from x = 0; each plate has a part below (y small) and one above."""
    positions = places(3)
    model, shell, plates = frames(positions, (.5,))
    cut(model)
    strips = sorted((ref.id for ref in model.resolve_ref(EntityRef('face', shell))),
                    key=lambda face: max(p[0] for p in corners(model, model.faces[face].loop)))
    parts = []
    for plate, x in zip(plates, positions):
        children = sorted((ref.id for ref in model.resolve_ref(EntityRef('face', plate))),
                          key=lambda face: min(p[1] for p in corners(model, model.faces[face].loop)))
        assert len(children) == 2 and all(p[0] == x for face in children for p in corners(model, model.faces[face].loop))
        parts.append(children)
    assert len(strips) == 4 and {*strips, *sum(parts, [])} == set(model.faces)
    seen = Counter()
    for edge, item in model.edges.items():
        if not isinstance(item.curve, PlaneNurbsCurve):
            continue
        at = positions.index(min(positions, key=lambda x: abs(x-float(item.curve.evaluate(.5)[0]))))
        inside = .125 < float(item.curve.evaluate(.5)[2]) < .875
        users = [strips[at], strips[at+1], *(parts[at] if inside else ())]
        assert sorted(model.faces_using_edge(edge)) == sorted(users)
        ways = {face: use.forward for face in users for use in model.faces[face].loop if use.edge == edge}
        # neighbours on one side of the edge run it in opposite directions; the plates' normals agree with their parents
        assert ways[strips[at]] != ways[strips[at+1]] and (not inside or ways[parts[at][0]] != ways[parts[at][1]])
        seen[at, inside] += 1
    assert seen == {(at, inside): 2 for at in range(3) for inside in (True, False)}


def test_every_stored_crossing_is_where_a_bisection_finds_it():
    model, _shell, _plates = frames(places(2), (), .125)
    cut(model)
    expected = []
    for x in places(2):
        def surface(z):
            return z*z/8+(x+.125*(z-.125)/.75)/4                                 # y of the shell on the leaning plate
        for z in (.125, .875, 0., 1.):
            low, high = -1., 2.
            for _ in range(80):
                middle = (low+high)/2
                low, high = (middle, high) if middle < surface(z) else (low, middle)
            expected.append((x+.125*(z-.125)/.75, low, z))
    points = [tuple(map(float, model.vertex_position(vertex))) for vertex in model.vertices]
    for want in expected:
        assert sum(math.dist(want, point) <= 1e-9 for point in points) == 1
    assert len(points) == 4+2*4+len(expected)


def picture(model):
    """The whole result without its numbers: every face with its walks (points to the last bit, edge curve, direction,
    faces and joint of each edge), starting anywhere."""
    def at(vertex):
        return tuple(map(float, model.vertex_position(vertex)))

    def walk(loop):
        steps = [(at(model.oriented_start_vertex(use)), at(model.oriented_end_vertex(use)),
                  tuple(map(float, model.edges[use.edge].curve.evaluate(.5))) if isinstance(
                      model.edges[use.edge].curve, (PlaneNurbsCurve, CurveOnSurface)) else None,
                  len(model.faces_using_edge(use.edge))) for use in loop]
        turn = steps.index(min(steps, key=repr))
        return tuple(steps[turn:]+steps[:turn])
    return Counter((repr(face.surface), walk(face.loop), frozenset(map(walk, face.holes))) for face in model.faces.values())


def test_the_order_of_the_plates_does_not_matter():
    pictures = []
    for order in permutations(((1., 0.), (2., .125), (3.25, -.0625))):
        model, shell = GeometryModel(), next(iter(frames((), (.5,), sheets='none')[0].faces.values())).surface
        face = add_face(model, shell)
        for x, lean in order:
            add_plate(model, upright(x, (-1., 2.), (.125, .875), lean))
        for faces in (tuple(model.faces), tuple(reversed(model.faces)))[:1 if pictures else 2]:
            again = model.clone(preserve_identity=True)
            cut(again, faces=faces)
            assert counts(again)[0] == 10 and len(again.resolve_ref(EntityRef('face', face))) == 4
            pictures.append(picture(again))
    assert len(pictures) == 7 and all(other == pictures[0] for other in pictures)


@pytest.mark.parametrize('sheets', ('each', 'one', 'none'))
def test_joints_are_declared_as_for_one_plate(sheets):
    from anygeometry.joint_edges import query_joint_edge
    model, _shell, _plates = frames(places(2), (), 0., sheets)
    result = cut(model)
    joints = [edge for edge in model.edges if len(model.faces_using_edge(edge)) == 4]
    assert sorted(handle.id for handle in result.joint_edges) == sorted(joints) and len(joints) == 2
    assert len(model.junctions) == (2 if sheets == 'each' else 0)
    assert len(model.attachments) == (4 if sheets == 'each' else 0)
    if sheets == 'each':
        assert all(len(junction.attachment_ids) == 2 for junction in model.junctions.values())
    if sheets != 'none':
        for edge in joints:
            joint = query_joint_edge(model, edge)
            assert joint.declared and len(joint.sheets) == (2 if sheets == 'each' else 1)
    assert model.validate_topology() == ()


# ------------------------------------------------------------------------------------------------ plates close together
@pytest.mark.parametrize('gap', (1e-2, 1e-3, 1e-5, 1e-7, 1e-8))
@pytest.mark.parametrize('lean', (0., .125))
def test_plates_close_together_are_cut_with_the_same_counts_or_refused(gap, lean):
    model, _shell, _plates = frames((1.0625, 1.0625+gap), (), lean)
    if gap == 1e-2:
        cut(model)
    else:
        before = to_dict(model)
        try:
            cut(model)
        except GeometryError:
            assert to_dict(model) == before
            return
    assert counts(model) == (7, 26, 20, 2) and model.validate_topology() == ()


def test_plates_closer_than_the_tolerance_are_refused():
    model, _shell, _plates = frames((1.0625, 1.0625+.5e-9))
    refused_unchanged(model, 'touch or cross')


# -------------------------------------------------------------------------------- a section curve that nearly returns
def two_valley_plates(first, second=(.375, .5)):
    model = GeometryModel()
    shell = add_face(model, valley())
    plates = [add_plate(model, upright(x, z=(-1., top))) for x, top in (first, second)]
    for face in (shell, *plates):
        model.add_sheet((face,))
    return model


def test_a_piece_with_one_curved_side_and_one_side_on_the_plate_edge():
    """x = 1/4: the parabola leaves the plate at z = 1/2 for |y - 1/2| = 1/2; x = 3/8: at sqrt(1/8)."""
    model = two_valley_plates((.25, .5))
    cut(model)
    assert model.validate_topology() == ()
    # each plate: a cap and the rest; the cut inside the plate is split once, as a loop of a sheet needs three edges
    assert counts(model) == (7, 4+4+2*(4+2)+2*(2+2), 4+8+2*(2+1+2), 4)
    caps = [face for face in model.faces.values() if is_plate(face) and len(face.loop) == 3]
    assert len(caps) == 2
    for face in caps:
        x = corners(model, face.loop)[0][0]
        want = {(x, .5-math.sqrt(.5-x), .5), (x, .5+math.sqrt(.5-x), .5)}
        assert all(min(math.dist(point, w) for point in corners(model, face.loop)) < 1e-9 for w in want)


@pytest.mark.parametrize('half', (1e-3, 1e-6, 1e-8, 2e-9, 1e-10))
def test_two_branches_of_one_section_close_together_at_the_edge_of_a_plate(half):
    """The plate's edge at z = 1/4 + half**2 meets the parabola 2 half apart: two crossings, or a refusal."""
    model = two_valley_plates((.25, .25+half*half))
    before = to_dict(model)
    try:
        cut(model)
    except GeometryError:
        assert to_dict(model) == before
        return
    assert half > 1e-9 and model.validate_topology() == ()
    assert counts(model)[0] == 7


@pytest.mark.parametrize('half', (.25, 1e-3, 1e-6, 1e-8, 2e-9, 1e-10))
def test_two_branches_of_one_section_close_together_at_the_edge_of_the_shell(half):
    """x = -half**2: the parabola passes below the shell's edge z = 0 between y = 1/2 - half and 1/2 + half."""
    model = GeometryModel()
    faces = add_face(model, valley()), add_plate(model, upright(-half*half, z=(.25, .4375))), add_plate(model, upright(.375))
    for face in faces:
        model.add_sheet((face,))                                 # the cap of the second plate has two edges without sheets
    before = to_dict(model)
    try:
        cut(model)
    except GeometryError:
        assert to_dict(model) == before and half < .25
        return
    assert half > 1e-9 and model.validate_topology() == ()
    # shell: two cuts, each ending at z = 0 and at its side; first plate: three parts; second plate: a cap and the rest
    assert len(model.faces) == 4+3+2


# ------------------------------------------------------------------------------------------------------------ holes
RING = (.4, .4), (.4, .6), (.45, .6), (.45, .4)                                  # in the chart of the shell, clockwise


def test_a_shell_with_a_hole_that_no_cut_meets():
    model, _shell, _plates = frames((), ())
    surface = next(iter(model.faces.values())).surface
    model = GeometryModel()
    shell = add_face(model, surface, holes=(RING,))
    for x in (1., 3.):                                                           # the hole: x from 1.6 to 1.8
        add_plate(model, upright(x, (-1., 2.), (.125, .875)))
    cut(model)
    assert counts(model) == (7, 26+4, 20+4, 2) and model.validate_topology() == ()
    owner = [model.faces[ref.id] for ref in model.resolve_ref(EntityRef('face', shell)) if model.faces[ref.id].holes]
    assert len(owner) == 1 and len(owner[0].holes) == 1
    x = [point[0] for point in corners(model, owner[0].loop)]
    assert min(x) == pytest.approx(1.) and max(x) == pytest.approx(3.)


def test_a_cut_through_a_hole_of_the_shell():
    model, _shell, _plates = frames((), ())
    surface = next(iter(model.faces.values())).surface
    model = GeometryModel()
    add_face(model, surface, holes=(RING,))
    add_plate(model, upright(1.7, (-1., 2.), (.125, .875)))                      # through the hole: the plate stays whole
    add_plate(model, upright(3., (-1., 2.), (.125, .875)))
    refused_unchanged(model, 'reaches past an edge of the NURBS face')


@pytest.mark.parametrize('low, part', ((-.5, 0), (.75, 1)))
def test_a_hole_of_a_plate_goes_to_the_part_it_lies_in(low, part):
    model, _shell, _plates = frames((3.,))
    ring = tuple((1., y, z) for y, z in ((low, .3), (low+.1, .3), (low+.1, .6), (low, .6)))
    plate = add_plate(model, upright(1., (-1., 2.), (.125, .875)), holes=(ring,))
    cut(model)
    children = sorted((model.faces[ref.id] for ref in model.resolve_ref(EntityRef('face', plate))),
                      key=lambda face: min(p[1] for p in corners(model, face.loop)))
    assert [len(face.holes) for face in children] == [int(part == 0), int(part == 1)]
    assert model.validate_topology() == () and counts(model) == (7, 30, 24, 2)


def slanted(height=None):
    """The model of ``test_plate_hole_owner``, where a joint lies on a slanted side, with a second plate beside it."""
    from test_plate_hole_owner import K, SHELL, X
    model = GeometryModel()
    add_face(model, SHELL)
    side = tuple((K*X, K*y, K*z) for y, z in ((-1., .5), (2.6, .5), (3.2, 5.5), (-1., 5.5)))
    ring = () if height is None else (tuple((K*X, y, z) for y, z in (
        (.01, height), (.01, height+.01), (-.05, height+.01), (-.05, height))),)
    plate = add_plate(model, side, ring)
    add_plate(model, tuple((x+.3, y+(.4 if y > 0 else 0.), z) for x, y, z in side))
    cut(model)
    return model, plate


@pytest.fixture(scope='module')
def slanted_joint():
    model, _plate = slanted()
    joint = next(v for v, item in model.vertices.items() if .06 < item.position[2] < .54 and .3 < item.position[0] < .5
                 and .2 < item.position[1])
    ends = [float(item.curve.evaluate(0. if item.start == joint else 1.)[2]) for item in model.edges.values()
            if isinstance(item.curve, PlaneNurbsCurve) and joint in (item.start, item.end)]
    return [float(model.vertices[joint].position[2]), *ends]


@pytest.mark.parametrize('offset', (-1e-6, 0., 1e-6))
def test_a_hole_level_with_a_joint_is_in_the_part_it_lies_in(slanted_joint, offset):
    """The hole has y from -0.05 to 0.01 m; the cut runs at y > 0.2 m, so the hole is in the part from y = -0.1 m."""
    model, plate = slanted((min(slanted_joint)+max(slanted_joint))/2+offset)
    owners = [face for ref in model.resolve_ref(EntityRef('face', plate)) if (face := model.faces[ref.id]).holes]
    assert len(owners) == 1 and min(p[1] for p in corners(model, owners[0].loop)) == pytest.approx(-.1)


# ---------------------------------------------------------------------------------------------- very small pieces
@pytest.mark.parametrize('size', (1e-3, 1e-6, 1e-7, 1e-8, 3e-9, 1e-9))
def test_a_corner_that_just_passes_through_the_shell(size):
    """The corner at y = shell + size is a very small triangle: cut off, or refused; never a wrong direction."""
    model, _shell, _plates = frames((3.,))
    x, z = 1., .5
    y = z*z/8+x/4
    add_plate(model, ((x, y+size, z), (x, y-1., z+.25), (x, y-1., z-.25)))
    before = to_dict(model)
    try:
        cut(model)
    except GeometryError:
        assert to_dict(model) == before and size < 1e-3
        return
    assert model.validate_topology() == ()
    assert counts(model) == (7, 26-1, 20-1, 2)


def test_the_loops_at_the_joints_count_against_the_area_of_a_piece():
    """A piece whose stored edges enclose +1 stays undecided when the loops at its two joints can take that away."""
    from fractions import Fraction as Q
    from anygeometry.several_plates import loop_at_joint, with_joints
    point = ((Q(0), Q(0)), (Q(0), Q(0)))
    assert with_joints((Q(1), Q(1)), [(point, point)], [], (Q(0), Q(0))) == (1, 1)
    low, high = with_joints((Q(1), Q(1)), [(point, point)], [Q(1, 2), Q(1, 2)], (Q(0), Q(0)))
    assert low <= 0 < high
    # the straight piece from (1, 0) to (1, 1) adds the triangle with the origin
    one, two = ((Q(1), Q(1)), (Q(0), Q(0))), ((Q(1), Q(1)), (Q(1), Q(1)))
    assert with_joints((Q(0), Q(0)), [(one, two)], [], (Q(0), Q(0))) == (Q(1, 2), Q(1, 2))
    # curve box 2 x 1 and joint box 4 x 1
    assert loop_at_joint(((Q(0), Q(2)), (Q(0), Q(1))), ((Q(0), Q(4)), (Q(0), Q(1)))) == 4


# ------------------------------------------------------------------------------------------------ refused by name
def test_a_plate_that_meets_nothing_is_left_as_it_is():
    model, _shell, plates = frames((1., 3.))
    far = add_plate(model, upright(2., (4., 5.), (.125, .875)))
    face = model.faces[far]
    cut(model)
    assert counts(model) == (8, 30, 24, 2) and (model.faces[far].loop, model.faces[far].surface is not None) == (face.loop, True)


def test_a_second_plate_that_meets_nothing_does_not_change_the_first():
    """The first plate gets the same edges and points, to the last bit, as from the route for one plate."""
    results = []
    for extra in (False, True):
        model, _shell, _plates = frames((1.,), (.5,), .125)
        if extra:
            add_plate(model, upright(2., (4., 5.), (.125, .875)))
        cut(model)
        results.append((Counter(tuple(map(float, v.position)) for v in model.vertices.values()),
                        Counter(repr((e.curve.chart(0.), e.curve.chart(1.))) for e in model.edges.values()
                                if isinstance(e.curve, PlaneNurbsCurve))))
    extra = Counter({point: 1 for point in upright(2., (4., 5.), (.125, .875))})
    assert results[1][0]-results[0][0] == extra and not results[0][0]-results[1][0]
    assert results[0][1] == results[1][1]


def test_plates_that_all_miss_the_shell_change_nothing():
    model, _shell, _plates = frames(())
    for x in (1., 3.):
        add_plate(model, upright(x, (4., 5.), (.125, .875)))
    faces = dict(model.faces)
    cut(model)
    assert dict(model.faces) == faces and not model.junctions


def crossing_plates(model):
    add_plate(model, ((.5, -1., .5), (2., -1., .5), (2., 2., .5), (.5, 2., .5)))


def level_plate(model):
    add_plate(model, upright(1., (-1., 2.), (.9, .95)))


def past_the_edge(model):
    add_plate(model, upright(2., (-1., 2.), (-.5, .875)))


def second_shell(model):
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((0., 5., 0.), (0., 5., 1.)), ((4., 5., 0.), (4., 6., 1.))))
    add_face(model, surface)
    add_plate(model, upright(2., (-1., 2.), (.125, .875)))


def meeting_on_the_way(model):
    """Two plates apart from each other, whose planes meet on the shell below them, at x = 3 and z = 1/16."""
    for sign in (1, -1):
        a, b = (3.+sign*(z-1/16) for z in (.125, .875))
        add_plate(model, ((a, -1., .125), (a, 2., .125), (b, 2., .875), (b, -1., .875)))


def closed_section(model):
    """The plate x = 1/2 in the valley shell's place: a bowl whose section by the plate is a closed curve."""
    row = (.25, -.25, .25)
    bowl = NurbsSurface(2, 2, (0.,)*3 + (1.,)*3, (0.,)*3 + (1.,)*3, tuple(
        tuple((10.+row[i]+row[j], i/2, j/2) for j in range(3)) for i in range(3)))
    for face in list(model.faces):
        model._delete_entity('face', face)
    add_face(model, bowl)
    add_plate(model, upright(10.0625, (-1., 2.), (-1., 2.)))
    add_plate(model, upright(12., (-1., 2.), (-1., 2.)))


@pytest.mark.parametrize('add, text', [
    (crossing_plates, 'touch or cross each other'),
    (level_plate, 'two plates in one plane'),
    (past_the_edge, 'reaches past an edge of the NURBS face'),
    (second_shell, 'only against one NURBS face'),
    (meeting_on_the_way, 'cuts of two plates (that meet|are not certified apart) on the NURBS face'),
])
def test_what_belongs_to_a_later_slice_is_refused_by_name(add, text):
    model, _shell, _plates = frames((1.,), sheets='none')
    add(model)
    refused_unchanged(model, text)


def test_a_closed_section_is_left_to_the_closed_cuts():
    """This route still refuses it by name; since the closed cuts (test_closed_rings_20261231.py) the call then gives a plan."""
    model, _shell, _plates = frames((1.,), sheets='none')
    closed_section(model)
    handles = [model.handle('face', face) for face in model.faces]
    with pytest.raises(GeometryError, match='closed section inside it'):
        plan_intersections(model, handles, policy=CONNECT, _closed_cuts=False)
    cut(model)
    assert model.validate_topology() == ()
    # the bowl and the first plate in two pieces each, the second plate whole
    assert sorted((is_plate(face), len(face.holes)) for face in model.faces.values()) == [
        (False, 0), (False, 1), (True, 0), (True, 0), (True, 1)]


def test_a_shell_cut_before_is_refused_by_name():
    model, _shell, _plates = frames((1.,))
    cut(model)
    pieces = [face for face, item in model.faces.items() if not is_plate(item)]
    for x in (2., 3.):
        add_plate(model, upright(x, (-1., 2.), (.125, .875)))
    new = sorted(model.faces)[-2:]
    piece = max(pieces, key=lambda face: max(p[0] for p in corners(model, model.faces[face].loop)))
    before = to_dict(model)
    with pytest.raises(GeometryError):
        cut(model, faces=(piece, *new))
    assert to_dict(model) == before


def test_cancellation_a_small_work_limit_and_a_changed_model_leave_everything_as_it_was():
    model, _shell, _plates = frames((1., 3.))
    asked = [0]

    def count():
        asked[0] += 1
        return False
    plan_intersections(model, tuple(model.handle('face', i) for i in model.faces),
                       policy=IntersectionBatchPolicy(ConnectionIntent.CONNECT, cancellation_check=count))
    total = asked[0]
    assert total > 100
    for stop in (1, total//4, total//2, 3*total//4, total-1):
        left = [stop]

        def cancel():
            left[0] -= 1
            return left[0] < 0
        refused_unchanged(model, 'cancelled', IntersectionBatchPolicy(ConnectionIntent.CONNECT, cancellation_check=cancel))
    refused_unchanged(model, 'budget', IntersectionBatchPolicy(ConnectionIntent.CONNECT, max_predicates=50))
    plan = plan_intersections(model, tuple(model.handle('face', i) for i in model.faces), policy=CONNECT)
    model.add_point(9., 9., 9.)
    before = to_dict(model)
    with pytest.raises(GeometryError):
        apply_intersections(model, plan, policy=CONNECT)
    assert to_dict(model) == before


# ----------------------------------------------------------------------------------- certified on what is really stored
def kept_edge_plate(gap):
    """A plate in x = 1 with two edges kept from an earlier cut: the right one ends at y = 3 + gap, the upper one starts at
    y = 3 (both within the tolerance of their vertex). A second plate in y = 3 + 2/3 gap crosses the right edge near its
    upper end, but not the polygon through the start points. A third one cuts the shell."""
    from anygeometry.line_ranges import LineRange
    model, _shell, _plates = frames((), sheets='none')
    a, b, c, d = (model.add_point(*point) for point in
                  ((1., 2., .125), (1., 3., .125), (1., 3.+gap/2, .875), (1., 2., .875)))
    edges = (model.add_line(a, b), model.add_curve(b, c, LineRange((1., 3., .125), (1., 3.+gap, .875))),
             model.add_curve(c, d, LineRange((1., 3., .875), (1., 2., .875))), model.add_line(d, a))
    model.add_face_from_loop(tuple(OrientedEdge(edge, True) for edge in edges),
                             surface=Plane((1., 2., .125), (0., 1., 0.), (0., 0., .75)))
    return model


def test_plates_are_apart_with_their_edges_as_stored():
    gap = 1.8e-9
    for y, taken in ((3.+gap*2/3, False), (3.+1e-7, True)):
        model = kept_edge_plate(gap)
        add_plate(model, ((.9, y, .4), (1.1, y, .4), (1.1, y, .8), (.9, y, .8)))
        add_plate(model, upright(2., (-1., 2.), (.125, .875)))
        assert model.validate_topology() == ()
        if taken:
            cut(model)
            assert counts(model) == (6, 23, 20, 1)
        else:
            refused_unchanged(model, 'touch or cross each other')


def test_a_box_beside_the_polygon_is_not_clear_of_an_edge_that_is_kept():
    from fractions import Fraction as Q
    from anygeometry import several_plates
    from anygeometry.bounded_cut_graph import plane_equation
    from anygeometry.plane_section_plate import plate_loops
    model = kept_edge_plate(1.8e-9)
    face = next(face for face in model.faces.values() if is_plate(face))
    frame, loops = plate_loops(model, face)
    plate = several_plates._Plate(face.id, *plane_equation(face.surface), frame, loops,
                                  several_plates._slack(model, face, frame, loops, lambda: False), None, [])
    beside = tuple(Q(x) for x in (1., 3.+1.2e-9, .625))                       # on the kept edge
    away = tuple(Q(x) for x in (1., 3.+1e-8, .625))
    assert not several_plates._plate_clear(plate, beside, beside, lambda: False)
    assert several_plates._plate_clear(plate, away, away, lambda: False)


def test_the_area_of_a_thin_piece_of_the_shell_is_in_its_interval():
    """The shell (3u, 3u/4 + v**2/8, v); between x = 1 and x = 1 + 2**-20 its chart area is 2**-20/3 exactly."""
    from fractions import Fraction as Q
    from anygeometry.nurbs_section_faces import _Chart, _center, _ends
    from anygeometry.several_plates import _chart_area
    model = GeometryModel()
    surface = NurbsSurface(1, 2, (0., 0., 2., 3., 3.), (0., 0., 0., 1., 1., 1.), tuple(
        tuple((x, y+x/4, z) for y, z in zip((0., 0., .125), (0., .5, 1.))) for x in (0., 2., 3.)))
    shell = add_face(model, surface)
    for x in (1., 1.+2**-20):
        add_plate(model, upright(x, (-1., 2.), (.125, .875)))
    cut(model)
    chart, seen = _Chart(surface), []
    for ref in model.resolve_ref(EntityRef('face', shell)):
        loop = model.faces[ref.id].loop
        ends = []
        for use in loop:                                                      # by hand: the sections are u = x/3, straight
            curve = model.edges[use.edge].curve
            if isinstance(curve, PlaneNurbsCurve):
                pair = [_center(box) for box in _ends(model, use, chart)]
                ends.append([(Q(float(curve.plane.origin[0]))/3, v) for _u, v in pair])
            else:
                pair = [tuple(curve.pcurve.exact_point(t)) for t in (0, 1)]
                ends.append(pair if use.forward else pair[::-1])
        exact = sum(a[0]*b[1]-a[1]*b[0] for a, b in ends)/2
        for level in (0, 2, 4):
            low, high = _chart_area(model, chart, loop, level, {}, lambda: False)
            assert low <= exact <= high and high-low < 1e-12
        seen.append(abs(float(exact)))
    assert min(seen) == pytest.approx(2.**-20/3, rel=1e-6) and sum(seen) == pytest.approx(1.)


def test_the_area_of_straight_edges_counts_their_own_ends():
    from fractions import Fraction as Q
    from anygeometry.several_plates import _segments_area, with_joints
    square = [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((Q(1, 2), 1), (0, 1)), ((0, 1), (0, 0))]      # a gap from x = 1 to 1/2
    boxes = [tuple(tuple((Q(x), Q(x)) for x in point) for point in pair) for pair in square]
    alone = _segments_area([tuple(tuple(map(Q, point)) for point in pair) for pair in square])
    gaps = [(boxes[i-1][1], boxes[i][0]) for i in range(4)]
    assert alone == Q(3, 4) and with_joints((alone, alone), gaps, [], (Q(0), Q(0))) == (1, 1)


def test_a_ray_through_a_joint_gives_the_exact_side_and_a_point_in_a_joint_none():
    """The top of the hole is level with the upper edge of the shell along the first ray, at 2.5e-10 beside the crossing."""
    from fractions import Fraction as Q
    from anygeometry.several_plates import _outside_joints
    shell = next(iter(frames((), sheets='none')[0].faces.values())).surface
    for offset in (-1e-6, -2.5e-10, 0., 2.5e-10, 1e-6):
        model, height = GeometryModel(), 1.-377/4000+offset
        face = add_face(model, shell, holes=(((.24, height), (.26, height), (.26, height-.03), (.24, height-.03)),))
        for x in (2., 3.):
            add_plate(model, upright(x, (-1., 2.), (.125, .875)))
        cut(model)
        owner, = (model.faces[ref.id] for ref in model.resolve_ref(EntityRef('face', face)) if model.faces[ref.id].holes)
        assert max(point[0] for point in corners(model, owner.loop)) <= 2.+1e-9          # the piece 0 <= x <= 2
    box = (Q(0), Q(1)), (Q(0), Q(1))
    _outside_joints([box], ((Q(2), Q(2)), (Q(0), Q(0))), lambda: False)
    with pytest.raises(GeometryError, match='not certified clear of a joint'):
        _outside_joints([box], ((Q(1), Q(2)), (Q(0), Q(0))), lambda: False)


@pytest.mark.parametrize('gap', (0., 1.8e-9))
def test_a_plate_with_edges_from_an_earlier_cut(gap):
    """It is cut like any other. If a kept edge ends beside the start of the next one it is refused, for one plate by the check
    of the finished faces."""
    from anygeometry.line_ranges import LineRange
    for count in (1, 2):
        model, _shell, _plates = frames((), sheets='none')
        points = upright(1., (-1., 2.), (.125, .875))
        a, b, c, d = (model.add_point(*point) for point in (*points[:2], (1., 2.+gap/2, .875), points[3]))
        edges = (model.add_line(a, b), model.add_curve(b, c, LineRange(points[1], (1., 2.+gap, .875))),
                 model.add_curve(c, d, LineRange(points[2], points[3])), model.add_line(d, a))
        model.add_face_from_loop(tuple(OrientedEdge(edge, True) for edge in edges),
                                 surface=Plane(points[0], (0., 3., 0.), (0., 0., .75)))
        if count == 2:
            add_plate(model, upright(2., (-1., 2.), (.125, .875)))
        if gap:
            refused_unchanged(model, 'not certified disjoint' if count == 1 else 'do not join exactly')
        else:
            cut(model)
            assert counts(model) == (1+3*count, 4+11*count, 4+8*count, count)


@pytest.mark.parametrize('origin', (0., 1000.))
def test_a_section_between_the_stored_edge_and_the_polygon_is_not_missed(origin):
    """The shell crosses the plate in x = 1 in the strip of 1.8e-9 between its kept right edge and the polygon through the
    start points of its edges. Cutting only the other plate would leave out a crossing without a message."""
    from anygeometry.line_ranges import LineRange
    gap, y = 2.**-29, 3.+2.**-29*.625
    at = lambda *point: tuple(value+origin for value in point)                                        # noqa: E731
    model = GeometryModel()
    add_face(model, NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), tuple(
        tuple(at(x, y+(x-1.)/4, z) for z in (.6875, .8125)) for x in (0., 3.))))
    a, b, c, d = (model.add_point(*at(*point)) for point in
                  ((1., 2., .125), (1., 3., .125), (1., 3.+gap/2, .875), (1., 2., .875)))
    edges = (model.add_line(a, b), model.add_curve(b, c, LineRange(at(1., 3., .125), at(1., 3.+gap, .875))),
             model.add_curve(c, d, LineRange(at(1., 3., .875), at(1., 2., .875))), model.add_line(d, a))
    model.add_face_from_loop(tuple(OrientedEdge(edge, True) for edge in edges),
                             surface=Plane(at(1., 2., .125), (0., 1., 0.), (0., 0., .75)))
    add_plate(model, tuple(at(*point) for point in upright(1.5, (2., 4.), (.703125, .796875))))
    refused_unchanged(model, 'do not join exactly')


@pytest.mark.parametrize('stop', ('limit', 'cancelled'))
def test_every_comparison_of_two_plate_edges_is_counted_and_can_be_cancelled(monkeypatch, stop):
    """Two leaning plates with 32 edges each: 1024 pairs of edges, 64 comparisons of an edge with the other plate."""
    from anygeometry import several_plates
    model, _shell, _plates = frames((), sheets='none')
    for gap in (.5, 1.):
        ring = [(gap+y, y, z) for y, z in (
            *((-1.+3*i/8, .125) for i in range(8)), *((2., .125+.75*i/8) for i in range(8)),
            *((2.-3*i/8, .875) for i in range(8)), *((-1., .875-.75*i/8) for i in range(8)))]
        vertices = [model.add_point(*point) for point in ring]
        model.add_face_from_loop(tuple(OrientedEdge(model.add_line(a, b), True) for a, b in zip(
            vertices, vertices[1:]+vertices[:1])), surface=Plane((gap, 0., 0.), (1., 1., 0.), (0., 0., 1.)))
    done, asked, distance = [0], [0], several_plates._segments2

    def counted(*points):
        done[0] += 1
        return distance(*points)

    def cancelled():
        asked[0] = done[0]
        return done[0] >= 100
    monkeypatch.setattr(several_plates, '_segments2', counted)
    if stop == 'limit':
        refused_unchanged(model, 'predicate budget', replace(CONNECT, max_predicates=400))
        assert 0 < done[0] < 400
    else:
        refused_unchanged(model, 'cancelled', replace(CONNECT, cancellation_check=cancelled))
        assert done[0] == asked[0] == 100


@pytest.mark.parametrize('sides', (4, 5))
def test_every_question_about_one_edge_of_a_plate_is_asked_for(monkeypatch, sides):
    """No scan along the edges of a plate does two exact comparisons without a question in between: neither where an edge
    lies in the plane of the other plate, nor at the plate's own crossings, nor when a stretch is found inside or outside."""
    from anygeometry import several_plates
    from anygeometry import bounded_cut_graph, branch_predicates, nurbs_section_faces, plane_section_plate
    model, _shell, _plates = frames((), sheets='none')
    for x in (1., 2.):
        ring = [(x, -1.+3*i/sides, .125) for i in range(sides+1)]+[(x, 1.-2.5*i/sides, .875) for i in range(sides+1)]
        vertices = [model.add_point(*point) for point in ring]
        model.add_face_from_loop(tuple(OrientedEdge(model.add_line(a, b), True) for a, b in zip(
            vertices, vertices[1:]+vertices[:1])), surface=Plane((x, 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    first = next(face for face in model.faces.values() if is_plate(face))
    model._put_entity('face', replace(first, holes=(tuple(OrientedEdge(edge, True) for edge in model.add_polyline(
        [model.add_point(1., y, z) for y, z in ((-.5, .3), (-.4, .3), (-.4, .6), (-.5, .6))], close=True)),)))
    # its first edge lies in the plane x = 1, beyond the slanted side of the plate there but inside its box
    add_plate(model, ((1., 1.75, .75), (1.5, 1.75, .75), (1.5, 1.75, .875), (1., 1.75, .875)))
    since, most, cutting = [0], Counter(), []

    def asked():
        since[0] = 0
        return False
    clear, apart, polygon = plane_section_plate._line_box_clear, several_plates._segments2, plane_section_plate.in_polygon

    def counted(name, function):
        def call(*given):
            since[0] += 1
            if cutting:                                                       # not in the check of the finished faces
                most[name] = max(most[name], since[0])
            return function(*given)
        return call
    for module in (plane_section_plate, bounded_cut_graph):
        monkeypatch.setattr(module, '_line_box_clear', counted('box', clear))
    monkeypatch.setattr(several_plates, '_segments2', counted('edges', apart))
    # the point in the material of the shell: its edges and the pieces that close the loop
    monkeypatch.setattr(plane_section_plate, '_ray_segment_crossing',          # which piece of the plate holds its hole
                        counted('ray', plane_section_plate._ray_segment_crossing))
    monkeypatch.setattr(branch_predicates, 'joint_crossing', counted('closing', branch_predicates.joint_crossing))
    monkeypatch.setattr(nurbs_section_faces, '_segment_distance2',
                        counted('shell', nurbs_section_faces._segment_distance2))
    stage = several_plates.stage_several

    def staged(model, plates, parents, qualification, check, *drafts):
        def noted():
            asked()
            return check()
        cutting.append(True)
        try:
            return stage(model, plates, parents, qualification, noted, *drafts)
        finally:
            cutting.clear()
    monkeypatch.setattr(several_plates, 'stage_several', staged)
    plan_intersections(model, tuple(model.handle('face', i) for i in model.faces), policy=CONNECT)
    assert most == {'box': 1, 'edges': 1, 'shell': 1, 'ray': 1, 'closing': 1}
    questions = [0]

    def ask():
        questions[0] += 1
    square = ((0, 0), (4, 0), (4, 4), (0, 4)), ((1, 1), (2, 1), (2, 2), (1, 2))
    assert [polygon(point, square, ask) for point in ((3, 3), (1.5, 1.5), (5, 1), (.5, 1), (3, 1), (-1, 1), (2, 5))] == [
        True, False, False, True, True, False, False]
    assert questions[0] == 7*8


def test_an_edge_in_the_plane_of_the_other_plate():
    """Beside the plate it is apart from it; inside it or through its boundary the plates touch."""
    for y, refused in (((2.5, 3.), False), ((.5, 1.), True), ((1.5, 2.5), True), ((-2., 3.), True)):
        model, _shell, _plates = frames((), sheets='none')
        add_plate(model, upright(1., (-1., 2.), (.125, .875)))
        add_plate(model, ((1., y[0], .5), (1., y[1], .5), (1.5, y[1], .8125), (1.5, y[0], .8125)))
        add_plate(model, upright(3., (-1., 2.), (.125, .875)))
        if refused:
            refused_unchanged(model, 'touch or cross each other')
        else:
            cut(model)
            assert counts(model)[0] == 1+3*2+1


def test_a_limit_or_a_cancellation_while_a_hole_of_a_plate_is_placed(monkeypatch):
    from anygeometry import plane_section_plate
    model, _shell, _plates = frames((), sheets='none')
    ring = [(1., -1.+3*i/8, .125) for i in range(9)]+[(1., 2.-3*i/8, .875) for i in range(9)]
    vertices = [model.add_point(*point) for point in ring]
    plate = model.add_face_from_loop(tuple(OrientedEdge(model.add_line(a, b), True) for a, b in zip(
        vertices, vertices[1:]+vertices[:1])), surface=Plane((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    model._put_entity('face', replace(model.faces[plate], holes=(tuple(OrientedEdge(edge, True) for edge in model.add_polyline(
        [model.add_point(1., y, z) for y, z in ((-.5, .3), (-.4, .3), (-.4, .6), (-.5, .6))], close=True)),)))
    add_plate(model, upright(3., (-1., 2.), (.125, .875)))
    crossing, done, questions = plane_section_plate._ray_segment_crossing, [], []

    def counted(*given):
        done.append(len(questions))
        return crossing(*given)
    monkeypatch.setattr(plane_section_plate, '_ray_segment_crossing', counted)

    def cancelled():
        questions.append(0)
        return bool(done)
    refused_unchanged(model, 'cancelled', replace(CONNECT, cancellation_check=cancelled))
    assert len(done) == 1
    limit = done[0]
    done.clear()
    refused_unchanged(model, 'predicate budget', replace(CONNECT, max_predicates=limit-1))
    assert not done


def test_a_cut_whose_curve_closes_inside_the_shell_goes_round_as_for_one_plate():
    """The bowl x = 10 + (y - 1/2)**2 + (z - 1/2)**2 is cut by x = 10 1/16 in a circle of radius 1/4 around its middle.

    The plate covers y >= 9/16 only. The arc on it is the cut and the rest of the circle is a helper, so the shell
    falls into the disc and the ring around it, for the plate alone (as on main) and with a second one that misses."""
    squares, pictures = (.25, -.25, .25), []
    for second in (False, True):
        model = GeometryModel()
        face = add_face(model, NurbsSurface(2, 2, (0.,)*3+(1.,)*3, (0.,)*3+(1.,)*3, tuple(
            tuple((10.+squares[i]+squares[j], .5*i, .5*j) for j in range(3)) for i in range(3))))
        add_plate(model, ((10.0625, .5625, -1.), (10.0625, 2., -1.), (10.0625, 2., 2.), (10.0625, .5625, 2.)))
        if second:
            far = add_plate(model, upright(12., (-1., 2.), (-1., 2.)))
        cut(model)
        pieces = [model.faces[ref.id] for ref in model.resolve_ref(EntityRef('face', face))]
        disc, = (piece for piece in pieces if not piece.holes)
        ring, = (piece for piece in pieces if piece.holes)
        assert {use.edge for use in disc.loop} == {use.edge for use in ring.holes[0]} and len(ring.loop) == 4
        assert all(math.hypot(y-.5, z-.5) == pytest.approx(.25) for _x, y, z in corners(model, disc.loop))
        for use in disc.loop:                                                 # four faces on the plate, else a helper
            _x, y, _z = model.edges[use.edge].curve.evaluate(.5)
            assert len(model.faces_using_edge(use.edge)) == (4 if y > .5625 else 2)
        if second:
            model.remove_face(far)
        pictures.append(picture(model))
    assert pictures[0] == pictures[1]


@pytest.mark.parametrize('limit', ('cancelled', 'predicate budget'))
def test_a_limit_or_a_cancellation_while_the_parts_are_counted(monkeypatch, limit):
    """The check of Euler's formula follows every edge again: it stops at the next one, not after all of them."""
    from anygeometry import cut_walk
    model, _shell, _plates = frames((), sheets='none')
    for x in (.75, 1.5, 2.25, 3.):
        add_plate(model, upright(x, (-1., 2.), (.125, .875)))
    count, questions, entered, left = cut_walk._parts, [], [], []

    def noted(*given):
        entered.append(len(questions))
        result = count(*given)
        left.append(len(questions))
        return result
    monkeypatch.setattr(cut_walk, '_parts', noted)

    def asked():
        questions.append(0)
        return limit == 'cancelled' and bool(entered)
    policy = replace(CONNECT, cancellation_check=asked)
    if limit != 'cancelled':
        plan_intersections(model, tuple(model.handle('face', i) for i in model.faces), policy=policy)
        assert len(left) == 5 and left[0]-entered[0] > 20                     # the shell, then each plate
        policy = replace(CONNECT, max_predicates=entered[0]+3)
        entered.clear(), left.clear(), questions.clear()
    refused_unchanged(model, limit, policy)
    assert len(entered) == 1 and not left


def spans_and_plates(spans, plates):
    """The shell y = x/4 + z**2/8 written with ``spans`` knot spans each way, and upright plates across it."""
    knots = (0.,)*2+tuple(i/spans for i in range(spans+1))+(1.,)*2
    row = [((knots[i+1]+knots[i+2])/2, knots[i+1]*knots[i+2]) for i in range(spans+2)]       # controls of t and t**2
    model = GeometryModel()
    add_face(model, NurbsSurface(2, 2, knots, knots, tuple(tuple((4*a, a+c/8, b) for b, c in row) for a, _square in row)))
    for i in range(plates):
        add_plate(model, upright(.375+3.125*i/(plates-1), (-1., 2.), (.15625, .84375)))
    return model


@pytest.mark.parametrize('spans, plates', ((1, 2), (4, 2), (1, 5), (4, 5)))
def test_no_loop_over_curves_runs_without_a_question(monkeypatch, spans, plates):
    """A curve function goes through the arcs of the curve. Between two questions at most four are called, however many
    plates, edges, crossings and knot spans there are, so that no loop multiplies them."""
    from anygeometry import nurbs_section_faces, several_plates, support_curves
    since, most, stage = [0], [0], several_plates.stage_several

    def counted(owner, name):
        function = getattr(owner, name)

        def call(*given, **named):
            since[0] += 1
            return function(*given, **named)
        monkeypatch.setattr(owner, name, call)
    for name in ('bounds', 'chart_enclosure', 'evaluate', 'subcurve'):
        counted(support_curves.PlaneNurbsCurve, name)
    counted(nurbs_section_faces, '_piece_rect')

    def staged(model, flat, parents, qualification, check, *drafts):
        def noted():
            most[0], since[0] = max(most[0], since[0]), 0
            return check()
        since[0] = 0
        result = stage(model, flat, parents, qualification, noted, *drafts)
        most[0] = max(most[0], since[0])
        return result
    monkeypatch.setattr(several_plates, 'stage_several', staged)
    model = spans_and_plates(spans, plates)
    plan_intersections(model, tuple(model.handle('face', i) for i in model.faces), policy=CONNECT)
    assert 0 < most[0] <= 4


@pytest.mark.parametrize('limit', ('cancelled', 'predicate budget'))
@pytest.mark.parametrize('at', (1, 9))
def test_a_limit_or_a_cancellation_while_the_boxes_at_the_joints_are_made(monkeypatch, limit, at):
    """``at`` 1: the first of the eight crossings, all used on the shell. 9: the first of the four on the edges of the plates."""
    from anygeometry import several_plates
    model, made, questions, joint = spans_and_plates(4, 2), [], [], several_plates.loop_at_joint

    def noted(*given):
        made.append(len(questions))
        return joint(*given)
    monkeypatch.setattr(several_plates, 'loop_at_joint', noted)

    def asked():
        questions.append(0)
        return limit == 'cancelled' and len(made) >= at
    policy = replace(CONNECT, cancellation_check=asked)
    if limit != 'cancelled':
        plan_intersections(model, tuple(model.handle('face', i) for i in model.faces), policy=policy)
        assert len(made) == 12
        policy = replace(CONNECT, max_predicates=made[at-1])
        made.clear(), questions.clear()
    refused_unchanged(model, limit, policy)
    assert len(made) == at
