"""Flat plates in one plane that touch along their edges, in models turned out of the axes (docs/coplanar-boundary-contact.md).

The points of such plates are rounded, so edges that touch are some 1e-16 to 1e-13 m apart or over each other. The polygon overlay
has no tolerance: it gave a part of the contact, or a point, or nothing, and ``plan_intersections`` then connected a part of the
edge, or nothing, without a word. The expected lines and points are written here by hand, in the plane of the plates.
"""
from dataclasses import replace
import math
import sys

import numpy as np
import pytest

from anygeometry import (GeometryError, GeometryModel, IntersectionBatchPolicy, IntersectionDimension, IntersectionKind, OrientedEdge,
                         Plane, TolerancePolicy, apply_intersections, find_coplanar_overlaps, plan_intersections, query_intersection)
from anygeometry.intersection_survey import survey_intersections
from anygeometry.planar_exact import coplanar_contacts

T = 1e-9                                                                # the length tolerance of these models


def turned(seed, reach):
    """A turn about any axis and a shift of up to ``reach`` m each way; none for ``reach`` None."""
    if reach is None:
        return lambda x, y, z=0.: (float(x), float(y), float(z))
    rng = np.random.default_rng(seed)
    w, x, y, z = (lambda q: q / np.linalg.norm(q))(rng.normal(size=4))
    turn = np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
    shift = rng.uniform(-reach, reach, 3)
    return lambda a, b, c=0.: tuple(float(v) for v in turn @ (a, b, c) + shift)


def box(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


A = box(0, 4.3, 0, 2.7)                                                 # its side x = 4.3 carries the others
HOLED = box(-1, 6, -1, 5), A                                            # A is the hole
# name: plates (outline, holes...), then for each pair that touches its lines and its single points
CASES = {
    'end': ([[A], [box(4.3, 7, 0, 1.1)]], {(1, 2): ([((4.3, 0), (4.3, 1.1))], [])}),
    'middle': ([[A], [box(4.3, 7, .4, 1.1)]], {(1, 2): ([((4.3, .4), (4.3, 1.1))], [])}),
    'both longer': ([[A], [box(4.3, 7, .4, 3.9)]], {(1, 2): ([((4.3, .4), (4.3, 2.7))], [])}),
    'whole edge': ([[A], [box(4.3, 7, 0, 2.7)]], {(1, 2): ([((4.3, 0), (4.3, 2.7))], [])}),
    'three': ([[A], [box(4.3, 7, 0, 1.1)], [box(4.3, 8, 1.1, 2.7)]], {
        (1, 2): ([((4.3, 0), (4.3, 1.1))], []), (1, 3): ([((4.3, 1.1), (4.3, 2.7))], []), (2, 3): ([((4.3, 1.1), (7, 1.1))], [])}),
    'three with a slot': ([[A], [box(4.3, 7, -.3, .7)], [box(4.3, 8, 1.1, 3.1)]], {
        (1, 2): ([((4.3, 0), (4.3, .7))], []), (1, 3): ([((4.3, 1.1), (4.3, 2.7))], [])}),
    'two teeth': ([[A], [[(4.3, 0), (7, 0), (7, 2.7), (4.3, 2.7), (4.3, 1.9), (5.1, 1.9), (5.1, .6), (4.3, .6)]]], {
        (1, 2): ([((4.3, 0), (4.3, .6)), ((4.3, 1.9), (4.3, 2.7))], [])}),
    'side of a hole': ([[*HOLED], [box(1.1, 2.3, 0, 1.4)]], {(1, 2): ([((1.1, 0), (2.3, 0))], [])}),
    'corner of a hole': ([[*HOLED], [box(0, 2.3, 0, 1.4)]], {(1, 2): ([((0, 0), (2.3, 0)), ((0, 0), (0, 1.4))], [])}),
    'whole hole': ([[*HOLED], [A]], {(1, 2): ([((0, 0), (4.3, 0)), ((4.3, 0), (4.3, 2.7)), ((0, 2.7), (4.3, 2.7)), ((0, 0), (0, 2.7))], [])}),
    'notch': ([[[(0, 0), (4.3, 0), (4.3, 1.1), (2.1, 1.1), (2.1, 2.7), (0, 2.7)]], [box(2.1, 5.3, 1.1, 3.7)]], {
        (1, 2): ([((2.1, 1.1), (4.3, 1.1)), ((2.1, 1.1), (2.1, 2.7))], [])}),
    'slanted': ([[[(0, 0), (4.3, 0), (3.1, 2.4), (0, 2.4)]], [[(4., .6), (7, .6), (7, 1.8), (3.4, 1.8)]]], {
        (1, 2): ([((4., .6), (3.4, 1.8))], [])}),
    'corners': ([[A], [box(4.3, 7, 2.7, 3.9)]], {(1, 2): ([], [(4.3, 2.7)])}),
    'corner on edge': ([[A], [[(4.3, .8), (5.3, 0), (5.3, 1.9)]]], {(1, 2): ([], [(4.3, .8)])}),
    'line and point': ([[A], [[(4.3, 0), (7, 0), (7, 2.7), (4.3, 1.9), (5.1, 1.1), (4.3, .6)]]], {
        (1, 2): ([((4.3, 0), (4.3, .6))], [(4.3, 1.9)])}),
    'apart': ([[A], [box(4.300001, 7, 0, 1.1)]], {}),
}
PLACES = [(seed, reach) for reach in (0., 50., 1000.) for seed in range(3)]


def model_of(plates, place, sheet=False):
    """The plates with their own points and lines; for ``sheet``, points and lines are common and all are one sheet."""
    model, points, lines = GeometryModel(), {}, {}

    def corner(p):
        return points.setdefault(p, None) or points.__setitem__(p, model.add_point(*place(*p))) or points[p]

    def ring(outline):
        made = [corner(p) if sheet else model.add_point(*place(*p)) for p in outline]
        uses = []
        for a, b in zip(made, made[1:] + made[:1]):
            line = lines.get(frozenset((a, b)))
            if line is None:
                line = lines[frozenset((a, b))] = model.add_line(a, b)
            uses.append(OrientedEdge(line, model.edges[line].start == a))
        return tuple(uses)
    for outline, *holes in plates:
        uses = ring(outline)
        face = model.add_face_from_loop(uses) if sheet else model.add_face([use.edge for use in uses])
        if holes:
            model._put_entity('face', replace(model.faces[face], holes=tuple(ring(hole) for hole in holes)))
    assert model.validate_topology() == ()
    if sheet:
        model.add_sheet(sorted(model.faces))
    return model


def planned(model, step=plan_intersections):
    operands = [model.handle(kind, i) for kind in ('face', 'member') for i in getattr(model, kind + 's')]
    return step(model, operands, policy=IntersectionBatchPolicy())


def queried(model, first=1, second=2):
    return query_intersection(model, model.handle('face', first), model.handle('face', second))


def far(p, q):
    return float(np.linalg.norm(np.subtract(p, q)))


def same_lines(found, expected):
    """Whether these are the same lines, whatever their order and direction."""
    left = list(expected)
    for a, b in found:
        match = [line for line in left if min(max(far(a, p), far(b, q)) for p, q in (line, line[::-1])) <= 2*T]
        if len(match) != 1:
            return False
        left.remove(match[0])
    return not left


def common_lines(arrangement, other):
    return [(path.curve.evaluate(0.), path.curve.evaluate(1.)) for path in arrangement.paths if other in path.owners]


def covered(pieces, lines):
    """Whether the pieces lie on the lines and are as long together."""
    def on(p, a, b):
        along = np.subtract(b, a)
        return far(p, np.add(a, along*min(max(np.dot(np.subtract(p, a), along)/np.dot(along, along), 0.), 1.))) <= 2*T
    return all(any(on(p, *line) and on(q, *line) for line in lines) for p, q in pieces) and math.isclose(
        sum(far(*piece) for piece in pieces), sum(far(*line) for line in lines), rel_tol=0., abs_tol=1e-8)


def shared_lines(model):
    uses = {}
    for face in model.faces.values():
        for loop in (face.loop, *face.holes):
            for use in loop:
                uses[use.edge] = uses.get(use.edge, 0) + 1
    return [(model.vertex_position(model.edges[edge].start), model.vertex_position(model.edges[edge].end))
            for edge, count in uses.items() if count > 1]


@pytest.mark.parametrize('seed, reach', [(0, None), *PLACES])
@pytest.mark.parametrize('name', CASES)
def test_a_contact_is_whole_in_the_query_the_plan_and_the_model(name, seed, reach):
    plates, contacts = CASES[name]
    place = turned(seed, reach)
    world = {pair: ([(place(*p), place(*q)) for p, q in lines], [place(*p) for p in points]) for pair, (lines, points) in contacts.items()}
    model = model_of(plates, place)
    ids = sorted(model.faces)
    for first in ids:
        for second in ids:
            if first == second:
                continue
            lines, points = world.get(tuple(sorted((first, second))), ([], []))
            result = queried(model, first, second)
            kind = (IntersectionKind.OVERLAP_CURVE if lines else IntersectionKind.TOUCH_POINT if points else IntersectionKind.DISJOINT)
            assert result.kind is kind
            made = [(part.witnesses[0], part.witnesses[-1]) for part in result.components]
            assert same_lines([part for part in made if far(*part) > T], lines)
            single = [part[0] for part in made if far(*part) <= T]
            assert len(single) == len(points) and all(min(far(p, q) for q in points) <= 2*T for p in single)
    plan = planned(model)
    assert planned(model, survey_intersections).refused == ()
    found = {arrangement.face_id: arrangement for arrangement in plan.arrangements}
    for first in ids:
        for second in ids:
            if first != second:
                lines, _ = world.get(tuple(sorted((first, second))), ([], []))
                assert covered(common_lines(found[first], second) if first in found else [], lines)
    assert find_coplanar_overlaps(model) == ()
    apply_intersections(model, plan, policy=IntersectionBatchPolicy())
    assert model.validate_topology() == ()
    assert covered(shared_lines(model), [line for lines, _ in world.values() for line in lines])


@pytest.mark.parametrize('seed, reach', [(0, None), *PLACES])
def test_plates_of_one_sheet(seed, reach):
    """Two plates with a common line, and a third that has a line with one and lies along a part of the side of the other."""
    place = turned(seed, reach)
    plates = [[box(0, 4.3, 0, 2.7)], [box(0, 4.3, 2.7, 3.9)], [[(4.3, .4), (7, .4), (7, 3.9), (4.3, 3.9), (4.3, 2.7)]]]
    lines = {(1, 2): ((0, 2.7), (4.3, 2.7)), (1, 3): ((4.3, .4), (4.3, 2.7)), (2, 3): ((4.3, 2.7), (4.3, 3.9))}
    model = model_of(plates, place, sheet=True)
    plan = planned(model)
    found = {arrangement.face_id: arrangement for arrangement in plan.arrangements}
    for (first, second), line in lines.items():
        for one, other in ((first, second), (second, first)):
            assert covered(common_lines(found[one], other), [tuple(place(*p) for p in line)])
    apply_intersections(model, plan, policy=IntersectionBatchPolicy())
    assert covered(shared_lines(model), [tuple(place(*p) for p in line) for line in lines.values()])


@pytest.mark.parametrize('seed, reach', [(0, None), *PLACES])
def test_a_web_on_the_joint_is_connected_to_both_plates(seed, reach):
    place = turned(seed, reach)
    model = model_of([[A], [box(4.3, 7, .4, 1.1)]], place)
    model.add_plate([model.add_point(*place(*p)) for p in ((4.3, 0, 0), (4.3, 2.7, 0), (4.3, 2.7, 1.3), (4.3, 0, 1.3))])
    plan = planned(model)
    web = next(arrangement for arrangement in plan.arrangements if arrangement.face_id == 3)
    joint, side = [tuple(place(*p) for p in line) for line in (((4.3, .4), (4.3, 1.1)), ((4.3, 0), (4.3, 2.7)))]
    assert covered(common_lines(web, 2), [joint]) and covered(common_lines(web, 1), [side])
    apply_intersections(model, plan, policy=IntersectionBatchPolicy())
    uses = [edge for face in model.faces.values() for edge in {use.edge for use in face.loop}]
    ends = lambda edge: [(model.vertex_position(model.edges[edge].start), model.vertex_position(model.edges[edge].end))]
    assert covered([line for edge in set(uses) if uses.count(edge) == 3 for line in ends(edge)], [joint])


# --------------------------------------------------------------------------------------------------- the limit of a contact
def pair_with(gap=0., lift=0., slant=0., place=turned(0, None)):
    """A 4 x 2 plate and one beside it, ``gap`` away, ``lift`` over it, with the gap larger by ``slant`` at the far end."""
    model = GeometryModel()
    model.add_plate([model.add_point(*place(*p)) for p in box(0, 4, 0, 2)])
    model.add_plate([model.add_point(*place(*p, lift)) for p in ((4 + gap, 0), (7, 0), (7, 1), (4 + gap + slant, 1))])
    return model


@pytest.mark.parametrize('place', [turned(0, None), turned(1, 50.)])
@pytest.mark.parametrize('distances, kind', [
    ({}, IntersectionKind.OVERLAP_CURVE), ({'gap': .99*T}, IntersectionKind.OVERLAP_CURVE), ({'lift': .99*T}, IntersectionKind.OVERLAP_CURVE),
    ({'slant': .99*T}, IntersectionKind.OVERLAP_CURVE),
    ({'gap': 1.01*T}, IntersectionKind.DISJOINT), ({'gap': 1e-6}, IntersectionKind.DISJOINT), ({'lift': 1.01*T}, IntersectionKind.DISJOINT),
    ({'slant': 1.01*T}, IntersectionKind.TOUCH_POINT),                 # they part by more than the tolerance: only the corner touches
])
def test_edges_touch_within_the_length_tolerance_and_not_beyond(distances, kind, place):
    model = pair_with(**distances, place=place)
    assert queried(model).kind is queried(model, 2, 1).kind is kind
    plan = planned(model)
    lines = [line for arrangement in plan.arrangements for line in common_lines(arrangement, 3 - arrangement.face_id)]
    assert len(lines) == (2 if kind is IntersectionKind.OVERLAP_CURVE else 0)
    assert all(math.isclose(far(*line), 1., abs_tol=4*T) for line in lines)
    apply_intersections(model, plan, policy=IntersectionBatchPolicy())
    assert len(shared_lines(model)) == (kind is IntersectionKind.OVERLAP_CURVE)


@pytest.mark.parametrize('place', [turned(0, None), turned(1, 50.)])
@pytest.mark.parametrize('gap', [-.5*T, -2*T, -1e-6])
def test_an_overlap_is_refused_as_before(gap, place):
    model = pair_with(gap, place=place)
    assert queried(model).kind is IntersectionKind.OVERLAP_REGION
    with pytest.raises(GeometryError, match='positive-area overlap requires an explicit ownership policy'):
        planned(model)


@pytest.mark.parametrize('place', [turned(0, None), turned(1, 50.)])
@pytest.mark.parametrize('gap, lift, touches', [(.8, .8, False), (.6, .6, True)])
def test_the_distance_is_measured_in_space(gap, lift, touches, place):
    model = pair_with(gap*T, lift*T, place=place)                       # 1.13 T or .85 T apart
    kind = IntersectionKind.OVERLAP_CURVE if touches else IntersectionKind.DISJOINT
    assert queried(model).kind is queried(model, 2, 1).kind is kind
    assert planned(model, survey_intersections).refused == ()
    apply_intersections(model, planned(model), policy=IntersectionBatchPolicy())
    assert len(shared_lines(model)) == touches


# --------------------------------------------------------------------------------------------------- the function
FLAT = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))


def ring(points, z=0.):
    return [(float(x), float(y), z) for x, y in points]


def test_an_answer_that_has_the_whole_contact_is_kept():
    first, second = [ring(box(0, 4, 0, 2))], [ring(box(4, 7, 0, 1))]
    whole = ((4., 0., 0.), (4., 1., 0.))
    assert coplanar_contacts(first, second, FLAT, T, [whole]) is None
    assert coplanar_contacts(first, second, FLAT, T, [whole[::-1]]) is None
    assert coplanar_contacts(first, second, FLAT, T, [((4., .5*T, 0.), (4., 1., .5*T))]) is None
    assert coplanar_contacts(first, [ring(box(5, 7, 0, 1))], FLAT, T) is None
    for known in ([], [((4., 0., 0.),)], [((4., 0., 0.), (4., .99, 0.))], [((4., 2*T, 0.), (4., 1., 0.))],
                  [((4., 0., 0.), (4., .5, 0.)), ((4., .5, 0.), (4., 1., 0.))], [whole, ((4., 0., 0.), (4., 0., 0.))]):
        lines, points = coplanar_contacts(first, second, FLAT, T, known)
        assert points == [] and len(lines) == 1
        assert {first[loop][k] if side == 0 else second[loop][k] for side, loop, k in lines[0]} == {(4., 0., 0.), (4., 1., 0.)}


def test_an_answer_with_a_part_away_from_the_contact_is_refused():
    first, second = [ring(box(0, 4, 0, 2))], [ring(box(4, 7, 0, 1))]
    with pytest.raises(GeometryError, match='coplanar_contact_unresolved'):
        coplanar_contacts(first, second, FLAT, T, [((3., 1., 0.), (3., 1.5, 0.))])


def test_edges_with_both_regions_on_one_side_are_no_contact():
    first, second = [ring(box(0, 4, 0, 2))], [ring(box(1, 2, 0, 1))]
    with pytest.raises(GeometryError, match='coplanar_contact_unresolved'):
        coplanar_contacts(first, second, FLAT, T)
    hole = [ring(box(-1, 5, -1, 3)), ring(box(0, 4, 0, 2))]
    lines, points = coplanar_contacts(hole, second, FLAT, T)            # the same edge as the side of a hole
    assert len(lines) == 1 and points == []


@pytest.mark.parametrize('turn', [False, True])
@pytest.mark.parametrize('flip', [False, True])
def test_the_direction_of_the_loops_and_the_chart_of_the_plane_do_not_matter(turn, flip):
    plane = Plane((9., -5., 0.), (0., -1e7, 0.), (3e-7, 1., 0.)) if flip else FLAT
    first, second = ring(box(0, 4, 0, 2)), ring(box(4, 7, .5, 1))
    lines, points = coplanar_contacts([first[::-1] if turn else first], [second], plane, T)
    assert len(lines) == 1 and points == []


def test_a_plane_without_a_normal_and_points_that_are_not_finite_are_refused():
    class Flat:
        origin, u_vector, v_vector = (0., 0., 0.), (1., 0., 0.), (2., 0., 0.)
    square = [ring(box(0, 1, 0, 1))]
    with pytest.raises(GeometryError, match='independent'):
        coplanar_contacts(square, square, Flat, T)
    with pytest.raises(GeometryError, match='non-finite'):
        coplanar_contacts(square, [[(0., 0., 0.), (1., 0., 0.), (math.nan, 1., 0.)]], FLAT, T)


@pytest.mark.parametrize('flip', [False, True])
def test_a_line_is_not_complete_as_a_point(flip):
    pair = [ring(box(-2, .75*T, -1, 0))], [ring(box(-.75*T, 2, 0, 1))]
    lines, points = coplanar_contacts(*(pair[::-1] if flip else pair), FLAT, T, [((0., 0., 0.),)])
    assert len(lines) == 1 and points == []                             # 1.5 T long


def test_edges_that_only_follow_each_other_are_one_point():
    """The next corners are within the tolerance of the other's edge too, but the edges are side by side in one point only."""
    first = [ring([(-2, -1), (0, -1), (0, 0), (-.75*T, 0), (-2, 0)])]
    second = [ring([(0, 0), (.75*T, 0), (2, 0), (2, 1), (0, 1)])]
    lines, points = coplanar_contacts(first, second, FLAT, T)
    assert lines == [] and [(first, second)[side][loop][k] for side, loop, k in points] == [(0., 0., 0.)]
    assert coplanar_contacts(first, second, FLAT, T, [((0., 0., 0.),)]) is None


def test_a_plate_thinner_than_the_tolerance_is_refused():
    first, second = [ring(box(0, 2, -.75*T, 0))], [ring(box(.4, 4, .05*T, 1))]
    with pytest.raises(GeometryError, match='coplanar_contact_unresolved'):
        coplanar_contacts(first, second, FLAT, T)


def two_plates(first, second, v):
    model = GeometryModel()
    for outline in (first, second):
        points = model.add_points([(x, y, 0.) for x, y in outline])
        model.add_face([model.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])], surface=Plane((0., 0., 0.), (1., 0., 0.), v))
    return model


@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
def test_a_line_is_made_of_the_stored_points_also_with_a_skewed_chart(order):
    model = two_plates(box(0, 1, -1, 2), box(1 + .75*T, 3, .4, 1.1), (1., 1e-8, 0.))
    result = queried(model, *order)
    assert result.kind is IntersectionKind.OVERLAP_CURVE
    assert {point for part in result.components for point in part.witnesses} == {(1 + .75*T, .4, 0.), (1 + .75*T, 1.1, 0.)}
    apply_intersections(model, planned(model), policy=IntersectionBatchPolicy())
    assert all(max(abs(p[0] - 1), abs(q[0] - 1)) <= T for p, q in shared_lines(model)) and len(shared_lines(model)) == 1


@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
def test_a_line_across_a_gap_is_no_contact(order):
    """The chart is so skewed that the overlay sees no gap of 2 T."""
    model = two_plates(box(0, 1, .4, 1.1), box(1 + 2*T, 3, .4, 1.1), (1., 1e-8, 0.))
    assert queried(model, *order).kind is IntersectionKind.DISJOINT
    assert planned(model).arrangements == ()


@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
@pytest.mark.parametrize('skewed', [0, 1])
def test_a_part_of_an_edge_is_common_whichever_plate_has_the_skewed_chart(order, skewed):
    """The overlay in the skewed chart has a line that ends where nothing is; it is of other outlines than the stored ones."""
    model = GeometryModel()
    for k, outline in enumerate((box(0, 1, 0, 2), box(1, 3, .31, .89))):
        points = model.add_points([(x, y, 0.) for x, y in outline])
        model.add_face([model.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])],
                       surface=Plane((0., 0., 0.), (1., 0., 0.), (1., 1e-8, 0.) if k == skewed else (0., 1., 0.)))
    result = queried(model, *order)
    assert result.kind is IntersectionKind.OVERLAP_CURVE
    assert {point for part in result.components for point in part.witnesses} == {(1., .31, 0.), (1., .89, 0.)}


def test_a_gap_in_space_is_open_in_a_skewed_chart():
    model = GeometryModel()
    for outline, z in ((box(0, 1, .4, 1.1), 0.), (box(1 + .8*T, 3, .4, 1.1), .8*T)):
        points = model.add_points([(x, y, z) for x, y in outline])
        model.add_face([model.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])],
                       surface=Plane((0., 0., z), (1., 0., 0.), (1., 1e-8, 0.)))
    assert queried(model).kind is queried(model, 2, 1).kind is IntersectionKind.DISJOINT
    assert planned(model).arrangements == () and planned(model, survey_intersections).refused == ()


def looks(first, second):
    """How many calls the search makes: a measure of its work that does not depend on the computer."""
    made = [0]

    def seen(frame, event, argument):
        made[0] += event == 'call'
    before = sys.getprofile()
    sys.setprofile(seen)
    try:
        coplanar_contacts(first, second, FLAT, T)
    finally:
        sys.setprofile(before)
    return made[0]


def test_the_search_is_not_quadratic_in_points_along_one_side():
    """Only points that may touch are looked at, whatever axis the outlines are longest along."""
    pair = lambda n: [[ring([(0, y), (10, y), (10, y + 1)] + [(0, y + 1 - k/n) for k in range(n)])] for y in (0, 1 + .5*T)]
    assert looks(*pair(400)) < 5*looks(*pair(100))


def test_an_l_shaped_plate_beside_another_is_searched_fast():
    first = lambda n: ring([(0, 0), (10, 0), (10, 5), (9, 5), (9, 1)] + [(0, 1 - k/n) for k in range(n)])
    second = lambda n: ring([(0, 3), (8, 3), (8, 6)] + [(0, 6 - 3*k/n) for k in range(n)])
    assert looks([first(400)], [second(400)]) < 5*looks([first(100)], [second(100)])


@pytest.mark.parametrize('flip', [False, True])
def test_edges_that_part_slowly_touch_up_to_a_corner_that_is_within_the_tolerance(flip):
    """A plate whose side is one edge parts by more than T; if it is made of two, the first of them does not, and has both ends on
    the other plate."""
    first = [(-4, -1), (0, -1), (0, 0), (-1, 0), (-4, 0)]
    second = [(0, 0), (-1, .5*T), (-4, 2*T), (-4, 1), (0, 1)]
    for one, two, count in ((first, second, 1), (first[:3] + first[4:], second[:1] + second[2:], 0)):
        pair = [ring(one)], [ring(two)]
        lines, points = coplanar_contacts(*(pair[::-1] if flip else pair), FLAT, T)
        assert len(lines) == count and len(points) == 1 - count
        assert all(far(ends[0], ends[1]) <= 1 + T for ends in [[(pair[::-1] if flip else pair)[s][l][k] for s, l, k in x] for x in lines])


@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
def test_the_order_of_the_plates_does_not_matter(order):
    """One edge is slanted: side by side for less than T along it, and for more along the other."""
    model = GeometryModel()
    for outline in (box(-2, 0, -1, 0), [(-1.1*T, .05*T), (2, 1), (2, 2), (-1.1*T, 1 + .05*T)]):
        model.add_plate(model.add_points([(x, y, 0.) for x, y in outline]))
    assert queried(model, *order).kind is IntersectionKind.TOUCH_POINT
    assert not [line for part in planned(model).arrangements for line in common_lines(part, 3 - part.face_id)]


def test_a_complete_answer_with_another_line_across_a_gap_is_refused():
    first, second = [ring(box(0, 4, 0, 2))], [ring([(4, 0), (7, 0), (7, 2), (4 + 5*T, 2), (4 + 5*T, 1.5), (5, 1), (4, .5)])]
    known = [((4., 0., 0.), (4., .5, 0.)), ((4., 1.5, 0.), (4., 2., 0.))]
    with pytest.raises(GeometryError, match='coplanar_contact_unresolved'):
        coplanar_contacts(first, second, FLAT, T, known)
    assert coplanar_contacts(first, second, FLAT, T, known[:1]) is None
    assert coplanar_contacts(first, second, FLAT, T, known, True) is None       # there is a small overlap: left to the caller


@pytest.mark.parametrize('gap, touches', [(.9*T, True), (2*T, False)])
@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
def test_a_contact_is_within_the_tolerance_of_the_smaller_plate(gap, touches, order):
    """The tolerance of a plate of 4000 m is 4 T, but the other plate is divided with T: a line for one of them only is no joint."""
    model = GeometryModel()
    for outline in (box(-4000, 0, 0, 1), box(gap, 1, -1, 2)):
        model.add_plate(model.add_points([(x, y, 0.) for x, y in outline]))
    assert queried(model, *order).kind is (IntersectionKind.OVERLAP_CURVE if touches else IntersectionKind.DISJOINT)
    apply_intersections(model, planned(model), policy=IntersectionBatchPolicy())
    assert len(shared_lines(model)) == touches


def test_the_ends_of_a_line_do_not_depend_on_the_order_of_equal_edges():
    first = [ring([(0, 0), (1, -.25*T), (1, -1), (0, -1)])]
    second = [ring([(0, 0), (1, .25*T), (1, 1), (0, 1)])]
    made = []
    for pair in ((first, second), (second, first)):
        lines, points = coplanar_contacts(*pair, FLAT, T)
        assert points == [] and len(lines) == 1
        made.append({pair[side][loop][k] for side, loop, k in lines[0]})
    assert made[0] == made[1]


@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
def test_a_whole_edge_is_common_whichever_plate_has_the_skewed_chart(order):
    model = GeometryModel()
    for outline, v in ((box(0, 1, .4, 1.1), (0., 1., 0.)), (box(1, 3, .4, 1.1), (1., 1e-8, 0.))):
        points = model.add_points([(x, y, 0.) for x, y in outline])
        model.add_face([model.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])], surface=Plane((0., 0., 0.), (1., 0., 0.), v))
    result = queried(model, *order)
    assert result.kind is IntersectionKind.OVERLAP_CURVE
    assert {point for part in result.components for point in part.witnesses} == {(1., .4, 0.), (1., 1.1, 0.)}
    apply_intersections(model, planned(model), policy=IntersectionBatchPolicy())
    assert len(shared_lines(model)) == 1


@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
@pytest.mark.parametrize('length, kind', [(2*T, IntersectionKind.TOUCH_POINT), (6*T, IntersectionKind.OVERLAP_CURVE)])
def test_a_line_is_longer_than_the_tolerance_of_the_larger_plate(length, kind, order):
    model = GeometryModel()                                             # the tolerance of the first plate is 4 T
    for outline in (box(-4000, 0, -1, 0), box(.5*T, 1, -length, 1)):
        model.add_plate(model.add_points([(x, y, 0.) for x, y in outline]))
    assert queried(model, *order).kind is kind
    found = {part.face_id: len(common_lines(part, 3 - part.face_id)) for part in planned(model).arrangements}
    assert found == ({1: 1, 2: 1} if kind is IntersectionKind.OVERLAP_CURVE else {})


@pytest.mark.parametrize('gap, touches', [(2e-7, True), (5e-7, False)])
def test_a_plate_under_a_metre_has_the_tolerance_of_its_own_size(gap, touches):
    """1e-6 of .54 m and .22 m; the query of a pair counts both as 1 m."""
    model = GeometryModel(tolerance=TolerancePolicy(relative_length=1e-6))
    for outline in (box(-.8, 0, -.2, .3), box(gap, .2, 0, .1)):
        model.add_plate(model.add_points([(x, y, 0.) for x, y in outline]))
    assert queried(model).kind is queried(model, 2, 1).kind is (
        IntersectionKind.OVERLAP_CURVE if touches else IntersectionKind.DISJOINT)
    apply_intersections(model, planned(model), policy=IntersectionBatchPolicy())
    assert len(shared_lines(model)) == touches


def test_the_residual_of_the_answer_is_the_distance_of_its_parameters():
    model = pair_with(.6*T, .6*T)
    result = queried(model)
    part, = result.components
    planes = [model.faces[k].surface for k in (1, 2)]
    off = max(far(plane.evaluate(*uv), point) for plane, path in zip(planes, (part.first_parameter_path, part.second_parameter_path))
              for uv, point in zip(path, part.witnesses))
    assert .5*T < off <= part.max_residual <= result.tolerance_used


@pytest.mark.parametrize('order', [(1, 2), (2, 1)])
def test_a_short_joint_of_small_plates_is_kept(order):
    """Half a micrometre long, with a tolerance of 14 nm for plates of 14 mm; the query of a pair counts both as 1 m, and 1e-6 m."""
    model = GeometryModel(tolerance=TolerancePolicy(relative_length=1e-6))
    for outline in (box(-.01, 0, 0, .01), box(0, .01, .0099995, .02)):
        model.add_plate(model.add_points([(x, y, 0.) for x, y in outline]))
    assert queried(model, *order).kind is IntersectionKind.OVERLAP_CURVE
    apply_intersections(model, planned(model), policy=IntersectionBatchPolicy())
    assert len(shared_lines(model)) == 1
