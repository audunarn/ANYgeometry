"""The fields of plates between the lines where plates and members meet them (``anygeometry.plate_fields``)."""
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
import math
import subprocess
import sys

import numpy as np
import pytest

import anygeometry as ag
from anygeometry import GeometryError, GeometryModel, from_dict, plan_intersections, survey_intersections, to_dict
from anygeometry.batch_intersections import _InteriorContactPlan
from anygeometry.arrangement_geometry import BezierPath
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.plate_fields import CURVE_POINTS, PLACE_FACTOR, FieldDoubt, LinePlate, _Surface, plate_fields, same_places
from test_nurbs_curve_face_callers import add_face as curve_trimmed
from test_intersection_survey import POLICY, beam, operands, plate, ring, sagging

DECK = ((0, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0))


def outline(model, places):
    """A plate that shares the points and edges that are there."""
    known = {tuple(model.vertex_position(number)): number for number in model.vertices}
    corner = [known.get(tuple(map(float, place))) or model.add_point(*map(float, place)) for place in places]
    edges = {frozenset((edge.start, edge.end)): number for number, edge in model.edges.items()}
    return model.add_face([edges.get(frozenset(pair)) or model.add_line(*pair) for pair in zip(corner, corner[1:] + corner[:1])])


def fields(model, run=plan_intersections):
    source = run(model, operands(model), policy=POLICY)
    found = plate_fields(model, source)
    assert (found.model_id, found.revision) == (model.model_id, model.revision)
    assert sorted(face for field in found.fields for face in {face for face, _cell in field.cells}) or found.undivided
    return found


def opened(model, face, edges):
    ag.trim_face(model, face, [[ag.OrientedEdge(edge, True) for edge in edges]])


def of(found, face):
    return [field for field in found.fields if any(owner == face for owner, _cell in field.cells)]


def codes(field):
    return [doubt.code for doubt in field.undecided]


def area(field):
    """Of a flat field, from its loops."""
    def size(loop):
        points = np.array([point for line in loop for point in line.points[:-1]])
        return np.linalg.norm(np.cross(points - points[0], np.roll(points, -1, axis=0) - points[0]).sum(axis=0)) / 2
    return size(field.loops[0]) - sum(map(size, field.loops[1:]))


def walls(model, places=DECK):
    return [outline(model, (a, b, (*b[:2], b[2] - 1), (*a[:2], a[2] - 1))) for a, b in zip(places, places[1:] + places[:1])]


# ---------------------------------------------------------------------- flat plates
def test_a_plate_that_nothing_meets_is_one_field_in_its_outline():
    model = GeometryModel(); face = outline(model, DECK)
    found = fields(model); field, = found.fields; division, = found.plates
    assert (field.shape, field.length, field.width, field.radius, field.curved) == ("rectangle", 4., 2., None, False)
    assert field.proven and not (field.undecided or field.inside or field.contacts or found.undivided) and len(field.loops) == 1
    assert [line.kind for line in field.loops[0]] == ["boundary"] * 4 == [line.kind for line in division.lines]
    assert {line.edge for line in field.loops[0]} == set(model.edges) and {line.face for line in field.loops[0]} == {face}
    assert [side.length for side in field.sides] in ([4., 2., 4., 2.], [2., 4., 2., 4.]) and all(side.straight for side in field.sides)
    assert all(one.end == two.start and one.lines[0].ends[1] == two.lines[0].ends[0] for one, two in zip(field.sides, field.sides[1:]))
    assert division.normal((1, 1, 0)) in ((0., 0., 1.), (0., 0., -1.)) and division.tolerance == pytest.approx(1e-8, rel=.01)


def test_a_member_and_a_plate_divide_and_the_lines_say_who_is_there():
    model = GeometryModel(); face = outline(model, DECK); member = beam(model, (0, 1, 0), (4, 1, 0))
    wall = plate(model, (1, 0, 0), (0, 2, 0), (.5, 0, 1))
    found = of(fields(model), face)
    assert sorted((field.length, field.width) for field in found) == [(1., 1.)] * 2 + [(3., 1.)] * 2 and all(field.proven for field in found)
    joints = [line for field in found for line in field.loops[0] if line.kind == "joint"]
    assert len(joints) == 8 and {(line.members, tuple(item.face for item in line.plates)) for line in joints} == {((member,), ()), ((), (wall,))}
    met, = {item for line in joints for item in line.plates}
    assert met.relation == "angle" and min(met.angle, math.pi - met.angle) == pytest.approx(math.atan(2.))


def test_a_member_and_a_plate_on_an_edge_of_the_plate_are_on_its_line():
    model = GeometryModel(); face = outline(model, DECK); wall, *_others = walls(model)
    edge = next(use.edge for use in model.faces[face].loop if use.edge in {use.edge for use in model.faces[wall].loop})
    member = model.add_member([edge]); field, = of(fields(model), face)
    line, = (line for line in field.loops[0] if line.edge == edge)
    assert line.kind == "joint" and line.members == (member,) and [item.face for item in line.plates] == [wall]


def test_the_lines_of_one_side_are_together():
    model = GeometryModel(); face = outline(model, DECK); plate(model, (1, 0, -1), (0, 0, 1), (1, 0, 0))     # along a part of a side
    field, = of(fields(model), face)
    assert field.shape == "rectangle" and [len(side.lines) for side in field.sides].count(3) == 1
    side = next(side for side in field.sides if len(side.lines) == 3)
    assert sorted(line.kind for line in side.lines) == ["boundary", "boundary", "joint"] and side.length == pytest.approx(4.)
    assert sum(len(side.lines) for side in field.sides) == len(field.loops[0])


@pytest.mark.parametrize("start, end, shape", [((0, 0, 0), (4, 2, 0), "triangle"), ((0, .5, 0), (4, 1.5, 0), "quadrilateral"),
                                               ((0, 1, 0), (2, 2, 0), "polygon")])
def test_other_shapes_have_no_length_and_width(start, end, shape):
    model = GeometryModel(); face = outline(model, DECK); beam(model, start, end)
    found = of(fields(model), face)
    assert shape in [field.shape for field in found] and sum(map(area, found)) == pytest.approx(8.)
    assert all(field.length is None is field.width for field in found)


def test_what_ends_inside_does_not_divide_and_helper_cuts_are_no_lines():
    model = GeometryModel(); face = outline(model, DECK); member = beam(model, (1, 1, 0), (2.5, 1, 0))
    found = fields(model); field, = of(found, face); division, = found.plates
    assert "helper" in {line.kind for line in division.lines} and len(field.cells) == len(division.cells) > 1
    assert (field.length, field.width) == (4., 2.) and all(line.kind == "boundary" for line in field.loops[0])
    assert {line.members for line in field.inside} == {(member,)} and len(field.inside) == 2 * len(set(field.inside))      # both sides
    assert field.proven and not field.contacts


def test_a_contact_belongs_to_the_field_that_holds_it():
    model = GeometryModel(); face = outline(model, DECK); beam(model, (0, 1, 0), (4, 1, 0)); post = beam(model, (2, .5, 0), (2, .5, -1))
    beam(model, (1, 1, 0), (1, 1, -1))                                          # ends on a line
    tip = model.add_face([model.add_line(a, b) for a, b in zip(*(lambda p: (p, p[1:] + p[:1]))(
        model.add_points([(2, 1.5, 0), (2.5, 1.5, 1), (1.5, 1.5, 1)])))])
    found = of(fields(model), face)
    assert sorted((contact.members, contact.plates) for field in found for contact in field.contacts) == [((), (tip,)), ((post,), ())]
    assert all(len(field.contacts) == 1 for field in found)


# ---------------------------------------------------------------------- openings
def test_an_opening_is_a_loop_after_the_outline():
    model = GeometryModel(); face = outline(model, DECK)
    hole = model.add_points([(1, .5, 0), (3, .5, 0), (3, 1.5, 0), (1, 1.5, 0)])
    opened(model, face, [model.add_line(hole[index - 1], hole[index]) for index in range(4)])
    field, = of(fields(model), face)
    assert len(field.loops) == 2 and field.shape == "rectangle" and field.length == 4. and area(field) == pytest.approx(6.)
    beam(model, (0, 1, 0), (1, 1, 0)); beam(model, (3, 1, 0), (4, 1, 0))          # together these two divide it
    found = of(fields(model), face)
    assert [len(field.loops) for field in found] == [1, 1] and [field.shape for field in found] == ["polygon"] * 2
    assert sum(map(area, found)) == pytest.approx(6.)


def test_a_round_opening_has_curved_lines():
    model = GeometryModel(); face = plate(model, (-2, -1, 0), (4, 0, 0), (0, 2, 0))
    opened(model, face, ring(model, .5, 0.))
    field, = of(fields(model), face)
    assert [len(line.points) for line in field.loops[1]] == [CURVE_POINTS] * 4 and area(field) == pytest.approx(8 - math.pi / 4, rel=2e-3)


# ---------------------------------------------------------------------- plates in one plane
def test_plates_that_continue_each_other_are_one_field():
    model = GeometryModel(); first = outline(model, DECK); second = outline(model, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0)))
    found = fields(model); field, = found.fields
    assert field.cells == ((first, 0), (second, 0)) and (field.shape, field.length, field.width) == ("rectangle", 7., 2.) and field.proven
    assert [line.kind for plate in found.plates for line in plate.lines].count("seam") == 2 and "seam" not in {
        line.kind for loop in field.loops for line in loop}
    beam(model, (4, 0, 0), (4, 1.2, 0)); field, = fields(model).fields           # on a part of the seam
    assert {line.face for line in field.inside} == {first, second} and field.shape == "rectangle"
    beam(model, (4, 1.2, 0), (4, 2, 0)); assert len(fields(model).fields) == 2


def test_a_plate_beside_two_others_is_joined_with_both():
    model = GeometryModel(); outline(model, DECK)
    for low, high in ((0, 1), (1, 2)):
        plate(model, (4, low, 0), (3, 0, 0), (0, high - low, 0))                 # its own points and edges
    field, = fields(model).fields
    assert len(field.cells) == 3 and (field.shape, field.length) == ("rectangle", 7.) and area(field) == pytest.approx(14.)


def test_folds_that_add_up_are_undecided():
    model = GeometryModel(); x, z, slope, strips = 0., 0., 0., []
    for _ in range(4):                                                           # each is in one plane with the next
        ahead = x + 1, z + slope
        strips.append(outline(model, ((x, 0, z), (ahead[0], 0, ahead[1]), (ahead[0], 2, ahead[1]), (x, 2, z))))
        (x, z), slope = ahead, slope + 8e-8
    field, = fields(model).fields
    assert len(field.cells) == 4 and not field.proven
    assert field.undecided == (FieldDoubt("not_one_plane", None, tuple(("face", face) for face in strips)),)


def test_a_bowed_side_is_not_straight():
    y, slope, bowed = 0., 0., [(0., 0., 0.)]
    for index in range(5):
        y += 2 * slope; slope += 8e-8; bowed.append((2. * (index + 1), y, 0.))
    model = GeometryModel(); outline(model, (*bowed, (10., 4., 0.), (0., 4., 0.))); field, = fields(model).fields
    assert len(field.sides) == 4 and field.shape == "curved outline" and sum(not side.straight for side in field.sides) == 1


# ---------------------------------------------------------------------- curved plates
def test_a_pipe_through_a_plate():
    model = GeometryModel(); pipe = model.extrude(ring(model, 1., 0.), (0, 0, 2)); deck = plate(model, (-3, -3, 1), (6, 0, 0), (0, 6, 0))
    found = fields(model); bands = of(found, pipe[0])
    assert len(bands) == 2 and all(field.shape == "curved" and field.curved and field.radius == pytest.approx(1.) and field.proven for field in bands)
    assert all(len(field.cells) == 4 and len(field.loops) == 2 for field in bands)               # its seams are no lines
    inner, outer = sorted(of(found, deck), key=lambda field: len(field.loops))
    assert (inner.shape, outer.shape, len(outer.loops)) == ("curved outline", "rectangle", 2) and not inner.curved
    assert {item.relation for line in inner.loops[0] for item in line.plates} == {"angle"}
    assert {round(item.angle, 9) for line in inner.loops[0] for item in line.plates} == {round(math.pi / 2, 9)}


def test_a_flat_plate_can_go_on_as_a_curved_one():
    model = GeometryModel(); pipe = model.extrude(ring(model, 1., 0.), (0, 0, 2)); flat = plate(model, (1, 0, 0), (0, 3, 0), (0, 0, 2))
    found = fields(model); assert len(found.fields) == 2
    line, = (line for line in of(found, flat)[0].loops[0] if line.plates)
    assert line.kind == "joint" and {item.relation for item in line.plates} == {"tangent"} and {item.face for item in line.plates} <= set(pipe)
    named, = {item.face for item in line.plates}            # the planner names one of the two quarters that meet there
    assert {(line.face, item.relation) for field in of(found, named) for line in (*field.inside, *(line for loop in field.loops for line in loop))
            for item in line.plates if item.face == flat} == {(named, "tangent")}


@pytest.mark.parametrize("turned", [False, True])
def test_a_cone_is_curved_and_has_no_radius(turned):
    """Also when every other quarter states the same cone from its other end."""
    model = GeometryModel(); low, high = ring(model, 2., 0.), ring(model, 1., 1.)
    rulings = [model.add_line(model.edges[a].start, model.edges[b].start) for a, b in zip(low, high)]
    faces = [model.add_face_from_loop([ag.OrientedEdge(low[i], True), ag.OrientedEdge(rulings[(i + 1) % 4], True),
                                       ag.OrientedEdge(high[i], False), ag.OrientedEdge(rulings[i], False)],
                                      surface=ag.Cone((0, 0, 1), (0, 0, -1), (1, 0, 0), 1., 2., 1., -(i + 1) * math.pi / 2, math.pi / 2)
                                      if turned and i % 2 else ag.Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 1., 1., i * math.pi / 2, math.pi / 2))
             for i in range(4)]
    found = fields(model); field, = found.fields
    assert field.shape == "curved" and field.radius is None and field.proven and [face for face, _cell in field.cells] == faces
    assert np.allclose(np.abs(found.plates[0].normal((2., 0., 0.))), (.5 ** .5, 0., .5 ** .5)) and len(field.loops) == 2


def test_two_cones_of_one_slope_that_touch_along_a_line_are_not_one_surface():
    """The second is moved along a ruling of the first: the same normal there, but another radius."""
    one = ag.Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 1., 1.)
    moved, same = ag.Cone((-1, 0, 1), (0, 0, 1), (1, 0, 0), 2., 1., 1.), ag.Cone((0, 0, .5), (0, 0, 1), (1, 0, 0), 1.5, 1., .5)
    at = (1.25, 0., .75)
    assert _Surface(one).at(7, _Surface(moved), at, 1e-8) == LinePlate(7, "tangent", 0.)
    assert _Surface(one).at(7, _Surface(same), at, 1e-8) == LinePlate(7, "continues", 0.)


@pytest.mark.parametrize("with_member", [False, True])
def test_a_nurbs_plate_makes_a_plan_uncertain(with_member):
    model = GeometryModel(); patch = sagging(model); far = plate(model, (9, 0, 0), (1, 0, 0), (0, 1, 0))
    if with_member:
        beam(model, (20, 0, 0), (21, 0, 0))
    found = fields(model, survey_intersections); field, = of(found, far)
    assert not codes(field) and not field.proven                                # a survey names what it cannot calculate
    for field in of(found, patch):
        assert field.shape == "curved" and field.radius is None and ("members_at_freeform" in codes(field)) == with_member
    assert of(found, patch) or patch in found.undivided
    model = GeometryModel(); outline(model, DECK); patch = sagging(model, 5.)
    plan = plan_intersections(model, [model.handle("face", 1)], policy=POLICY)
    assert FieldDoubt("freeform_plates", 1, (("face", patch),)) in plate_fields(model, plan).fields[0].undecided


# ---------------------------------------------------------------------- what is not known
def test_a_refused_pair_concerns_its_two_plates():
    model = GeometryModel(); first = outline(model, DECK); lying = plate(model, (1, .5, 0), (1, 0, 0), (0, 1, 0))
    apart = plate(model, (20, 0, 0), (2, 0, 0), (0, 1, 0)); found = fields(model, survey_intersections)
    for field in found.fields:
        concerned, = {face for face, _cell in field.cells}
        assert not field.proven and field.undecided == (() if concerned == apart else (
            FieldDoubt("refused_crossing", concerned, (("face", first), ("face", lying))),))


def test_an_approximate_pair_concerns_its_two_plates():
    model = GeometryModel(); deck = outline(model, DECK); apart = plate(model, (20, 0, 0), (2, 0, 0), (0, 1, 0))
    corner = model.add_points([(1, .5, -1), (3, .5, 1), (3, 1.5, 2), (1, 1.5, 1)])
    warped = model.add_face([model.add_line(corner[index - 1], corner[index]) for index in range(4)])
    found = fields(model, survey_intersections)
    assert all(codes(field) == ["approximate_crossing"] for field in of(found, deck)) and of(found, deck)
    assert set(of(found, deck)[0].undecided[0].operands) == {("face", deck), ("face", warped)}
    assert found.undivided == (warped,) and [codes(field) for field in of(found, apart)] == [[]]


def test_an_operand_that_is_refused_alone_may_cross_any_plate():
    model = GeometryModel(); deck = outline(model, DECK); survey = survey_intersections(model, operands(model), policy=POLICY)
    alone = ag.RefusedIntersection((("member", 5),), "not qualified")
    field, = plate_fields(model, replace(survey, refused=(alone, replace(alone, operands=(("member", 6),))))).fields
    assert field.undecided == (FieldDoubt("not_compared", deck, (("member", 5), ("member", 6))),)
    # A plate whose division was refused afterwards had been compared with all others.
    own = replace(alone, operands=(("face", deck),))
    field, = plate_fields(model, replace(survey, refused=(own,), loose=((deck, ()),))).fields
    assert codes(field) == ["refused_crossing"]


def test_what_a_plan_leaves_out_makes_every_field_undecided():
    model = GeometryModel(); deck = outline(model, DECK); wall = plate(model, (2, 0, -1), (0, 2, 0), (0, 0, 2))
    member = beam(model, (0, 1, 0), (4, 1, 0)); found = plate_fields(model, plan_intersections(model, [model.handle("face", deck)], policy=POLICY))
    assert [field.undecided for field in found.fields] == [
        (FieldDoubt("not_compared", face, (("face", wall), ("member", member))),) for face in (deck, wall)]
    assert not any(field.proven for field in found.fields)


def test_a_sheet_stands_for_its_plates():
    model = GeometryModel(); deck = outline(model, DECK); outline(model, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0)))
    sheet = model.add_sheet(tuple(model.faces)); assert deck
    field, = plate_fields(model, plan_intersections(model, [model.handle("sheet", sheet)], policy=POLICY)).fields
    assert field.proven


def test_a_special_contact_concerns_only_its_own_plates():
    from anygeometry.r4_skew_incidence import SkewContact
    model = GeometryModel(); deck, other = outline(model, DECK), plate(model, (9, 0, 0), (4, 0, 0), (0, 2, 0))
    plan = plan_intersections(model, operands(model), policy=POLICY)
    plan = _InteriorContactPlan(**{name: getattr(plan, name) for name in plan.__dataclass_fields__},
                                skew_contacts=(SkewContact((other, 99), 0, (), (), (), ()),))
    found = plate_fields(model, plan)
    assert [codes(field) for field in of(found, deck) + of(found, other)] == [[], ["special_contact"]]
    assert of(found, other)[0].undecided[0].operands == (("face", other), ("face", 99))


@pytest.mark.parametrize("height, touches", [(0., True), (1e-3, False)])
def test_a_warped_plate_that_stands_on_one_corner_is_a_contact(height, touches):
    model = GeometryModel(); deck = outline(model, DECK)
    corner = model.add_points([(x, y, z + height) for x, y, z in ((1, .5, 0), (3, .5, 1), (3, 1.5, 2), (1, 1.5, 1.5))])
    warped = model.add_face([model.add_line(corner[index - 1], corner[index]) for index in range(4)])
    found = fields(model); field, = of(found, deck)
    assert [(contact.position, contact.plates) for contact in field.contacts] == ([((1., .5, 0.), (warped,))] if touches else [])
    assert found.undivided == (warped,)


def test_a_seam_that_differs_and_an_outline_that_does_not_close_are_said():
    model = GeometryModel(); first = outline(model, DECK); second = outline(model, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0)))
    survey = survey_intersections(model, operands(model), policy=POLICY)
    whole = plate_fields(model, plan_intersections(model, operands(model), policy=POLICY)); assert len(whole.fields) == 1
    beam(model, (4, 1, 0), (9, 1, 0)); survey = survey_intersections(model, operands(model), policy=POLICY)
    alone = tuple(item for item in survey.arrangements if item.face_id == second)          # the first is not divided at the beam
    found = plate_fields(model, replace(survey, arrangements=alone))
    assert "seam_mismatch" in codes(of(found, second)[0]) and all(not field.proven for field in found.fields)
    division, = alone; division = replace(division, cells=(replace(division.cells[0], outer=division.cells[0].outer[1:]),))
    field = of(plate_fields(model, replace(survey, arrangements=(division,))), second)[0]
    assert "open_outline" in codes(field) and (field.loops, field.sides, field.shape, field.length) == ((), (), "unknown", None) and first


def test_only_a_plan_or_survey_of_this_model_as_it_is_now():
    model = GeometryModel(); outline(model, DECK); other = GeometryModel(); outline(other, DECK)
    for run in (plan_intersections, survey_intersections):
        source = run(model, operands(model), policy=POLICY)
        with pytest.raises(ag.GeometryError, match="not of this model"):
            plate_fields(other, source)
    for wrong in (None, object(), (), source.arrangements):
        with pytest.raises(ag.GeometryError, match="need an intersection plan"):
            plate_fields(model, wrong)
    model.add_point(9., 9., 9.)
    with pytest.raises(ag.GeometryError, match="present revision"):
        plate_fields(model, source)


# ---------------------------------------------------------------------- the same answer however the model is written
def grid(place, order=1, start=0):
    """A deck of two plates with a girder line, two members, a wall and a member that ends inside; its corners in any order."""
    model = GeometryModel()
    for ring_ in (DECK, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0))):
        outline(model, [tuple(place(*point)) for point in (ring_[start:] + ring_[:start])[::order]])
    for a, b in (((0, 1, 0), (4, 1, 0)), ((4, 1, 0), (7, 1, 0)), ((5, .5, 0), (6, .5, 0))):
        beam(model, tuple(place(*a)), tuple(place(*b)))
    outline(model, [tuple(place(*point)) for point in ((2, 0, 0), (2, 2, 0), (2, 2, -1), (2, 0, -1))])
    return model


def summary(found, scale=1.):
    return sorted((field.shape, round(field.length / scale, 6), round(field.width / scale, 6), len(field.inside), field.proven,
                   tuple(sorted(tuple(sorted({line.kind for line in side.lines})) for side in field.sides))) for field in found.fields)


EXPECTED = summary(fields(grid(lambda *point: point)))


def test_the_grid_has_the_fields_that_one_sees():
    assert [(shape, length, width, inside) for shape, length, width, inside, *_rest in EXPECTED] == [
        ("rectangle", 2., 1., 0)] * 2 + [("rectangle", 2., 1., 0)] + [("rectangle", 5., 1., 0), ("rectangle", 5., 1., 2)]


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("start", range(4))
def test_the_order_of_the_corners_does_not_matter(order, start):
    assert summary(fields(grid(lambda *point: point, order, start))) == EXPECTED


@pytest.mark.parametrize("far", [1e3, 1e6, 8e6])
def test_far_from_the_origin(far):
    assert summary(fields(grid(lambda x, y, z: (x + far, y - far, z + far)))) == EXPECTED


@pytest.mark.parametrize("scale", [1e-3, 1e4])
def test_tiny_and_huge(scale):
    assert summary(fields(grid(lambda x, y, z: (x * scale, y * scale, z * scale))), scale) == EXPECTED


def test_turned_in_space():
    one, two, up = np.array((2., 2., 1.)) / 3, np.array((-2., 1., 2.)) / 3, np.array((1., -2., 2.)) / 3
    assert summary(fields(grid(lambda x, y, z: x * one + y * two + z * up))) == EXPECTED


def test_a_plan_and_its_survey_differ_only_in_proof():
    model = grid(lambda *point: point); plan, survey = fields(model), fields(model, survey_intersections)
    assert tuple(replace(field, proven=True) for field in survey.fields) == plan.fields and not any(field.proven for field in survey.fields)


# ---------------------------------------------------------------------- places, types and imports
def test_far_points_do_not_join_near_ones():
    near = [(0., 0., 0.), (4e-7, 0., 0.), (5e-8, 0., 0.)]
    bridge = [(index * 8e-8, 50., index * 8e-8) for index in range(6)]
    one, two, same, *_rest = same_places(near + bridge, 1e-7)
    assert one == same != two
    apart = [(x * 9e-8, y * 9e-8, 0.) for x, y in ((0, 1), (1, 3), (2, 0), (3, 2))]     # every two differ in x or y
    assert len(set(same_places(apart, 1e-7))) == 4 and same_places([], 1e-7) == []
    groups = np.array([0, 0, 1]); one, two, other = same_places([(0., 0., 0.)] * 3, [1e-7] * 3, groups)
    assert one == two != other and groups.tolist() == [0, 0, 1]


def test_the_result_is_read_only_and_the_model_is_untouched():
    model = grid(lambda *point: point); before, revision = ag.to_dict(model), model.revision
    found = fields(model); assert ag.to_dict(model) == before and model.revision == revision
    line = found.fields[0].loops[0][0]
    for item in (found, found.fields[0], found.plates[0], line, found.fields[0].sides[0]):
        assert not hasattr(item, "__dict__")
        with pytest.raises((FrozenInstanceError, AttributeError)):
            setattr(item, next(iter(item.__dataclass_fields__)), None)


def test_neither_the_package_nor_a_plan_loads_the_module():
    code = ("import sys, anygeometry as ag; m = ag.GeometryModel(); m.add_plate(m.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]));"
            "[run(m, [m.handle('face', 1)], policy=ag.IntersectionBatchPolicy()) for run in (ag.plan_intersections, ag.survey_intersections)];"
            "assert 'anygeometry.plate_fields' not in sys.modules and not hasattr(ag, 'plate_fields')")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


# ---------------------------------------------------------------------- what a source does not say
@pytest.mark.parametrize("off, missing", [("member_face_connections", "member"), ("face_connections", "face")])
def test_a_plan_with_a_kind_of_crossing_switched_off_proves_nothing(off, missing):
    model = GeometryModel(); outline(model, DECK); walls(model); beam(model, (2, 0, 0), (2, 2, 0))
    found = plate_fields(model, plan_intersections(model, operands(model), policy=replace(POLICY, **{off: False})))
    for field in found.fields:
        doubt, = (doubt for doubt in field.undecided if doubt.code == "not_compared")
        assert not field.proven and {kind for kind, _number in doubt.operands} == {missing}


def test_a_source_of_another_state_with_the_same_revision_is_refused():
    model = GeometryModel(); outline(model, DECK); beam(model, (2, 0, 1), (2, 2, 1))
    ends = [number for number in model.vertices if model.vertex_position(number)[2] == 1]
    twin = from_dict(to_dict(model)); model.move_point(ends[0], 2., 0., 1.5); twin.move_point(ends[0], 2., 0., 0.)
    assert (twin.model_id, twin.revision) == (model.model_id, model.revision)
    plan, survey = (run(model, operands(model), policy=POLICY) for run in (plan_intersections, survey_intersections))
    with pytest.raises(GeometryError, match="present"):                         # as after an undo and another edit
        plate_fields(twin, plan)
    with model.transaction():
        model.move_point(ends[1], 2., 2., 0.)
        for source in (plan, survey):
            with pytest.raises(GeometryError, match="transaction"):
                plate_fields(model, source)


def test_a_plate_beside_a_wall_at_an_unknown_angle_is_a_doubt():
    model = GeometryModel(); deck = outline(model, DECK); walls(model)
    corner = [next(number for number in model.vertices if tuple(model.vertex_position(number)) == place) for place in (DECK[0], DECK[1])]
    corner += model.add_points([(4, -1, 1), (0, -1, 2)])
    edge = next(number for number, item in model.edges.items() if {item.start, item.end} == set(corner[:2]))
    warped = model.add_face([edge, *(model.add_line(corner[index], corner[(index + 1) % 4]) for index in (1, 2, 3))])
    field, = of(fields(model), deck)
    assert field.undecided == (FieldDoubt("unknown_relation", deck, (("face", warped),)),) and not field.proven
    assert {item.relation for line in field.loops[0] for item in line.plates} == {"angle", "unknown"}


def test_a_contact_that_the_model_already_holds_is_still_a_doubt():
    from anygeometry import apply_intersections
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_trim_membership import experimental_trim_membership
    from test_r4_generated_event import model_pair
    model, flat, side = model_pair(start=0., sweep=math.pi / 2 - 2**-34)
    with experimental_angular_patch(), experimental_trim_membership():
        for _ in range(2):                          # as found, and as part of the model
            plan = plan_intersections(model, (flat, side), policy="connect"); found = plate_fields(model, plan)
            assert len(found.fields) == 2 and all(codes(field) == ["special_contact"] and not field.proven for field in found.fields)
            apply_intersections(model, plan, policy="connect")
    assert plan.existing_cap_edges and not plan.interior_contacts


@pytest.mark.parametrize("radius, holds", [(.995, True), (.9995, True), (1 - 1e-6, True), (1., False), (1 + 1e-6, False), (1.0005, False),
                                           (1.02, False)])
@pytest.mark.parametrize("ahead", [True, False])
def test_a_round_side_decides_about_a_contact_and_not_its_polyline(radius, holds, ahead):
    model = GeometryModel(); edges = ring(model, 1., 0.)
    disk = model.add_face_from_loop([ag.OrientedEdge(edge, ahead) for edge in edges[::1 if ahead else -1]],
                                    surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    at = (radius * math.cos(math.pi / 64), radius * math.sin(math.pi / 64), 0.)
    corner = model.add_points([at, (2, 0, 1), (2, 1, 2), (.5, 1, 1.25)])
    warped = model.add_face([model.add_line(corner[index - 1], corner[index]) for index in range(4)])
    field, = of(fields(model), disk)
    assert [(contact.position, contact.plates) for contact in field.contacts] == [(pytest.approx(at), (warped,))] * holds


def test_a_corner_names_only_the_plates_that_touch_there():
    model = GeometryModel(); deck = outline(model, DECK); outline(model, tuple((x + 100, y, z) for x, y, z in DECK))
    corner = model.add_points([(1, .5, 0), (2, .5, 1), (2, 1.5, 2), (1, 1.5, 1.25)])
    warped = model.add_face([model.add_line(corner[index - 1], corner[index]) for index in range(4)])
    found = fields(model)
    assert [(contact.face, contact.plates) for field in found.fields for contact in field.contacts] == [(deck, (warped,))]


def test_places_do_not_depend_on_the_order_of_the_points():
    from itertools import permutations
    chain = [(0., 0., 0.), (1., 0., 0.), (2., 0., 0.), (2.5, .5, 0.)]; splits = set()
    for order in permutations(range(4)):
        numbers = dict(zip(order, same_places([chain[index] for index in order], 1.)))
        splits.add(frozenset(frozenset(index for index in numbers if numbers[index] == number) for number in numbers.values()))
    assert splits == {frozenset({frozenset({0, 1}), frozenset({2, 3})})}


def tip(model, at):
    """A warped plate that stands on the point ``at``."""
    x, y, z = at; corner = model.add_points([at, (x + 1, y + .5, z + 1), (x + 1, y + 1.5, z + 2), (x - 1, y + 1.5, z + 1.5)])
    return model.add_face([model.add_line(corner[index - 1], corner[index]) for index in range(4)])


@pytest.mark.parametrize("at, there", [((2, 0, 0), False), ((1, 0, 0), False), ((2, 1e-6, 0), True), ((2, .3, 0), True)])
def test_a_contact_on_a_line_of_the_plate_is_no_point_inside_a_field(at, there):
    model = GeometryModel(); deck = outline(model, DECK); walls(model); warped = tip(model, at)
    assert [contact.plates for field in of(fields(model), deck) for contact in field.contacts] == [(warped,)] * there


@pytest.mark.parametrize("off", [0., 1.1e-8, 1.35e-8])
def test_a_member_that_ends_as_good_as_in_a_corner_leaves_the_outline_closed(off):
    model = GeometryModel(); deck = outline(model, DECK); walls(model); each = off / 2 ** .5
    beam(model, (each, each, 0), (each, each, 1))
    field, = of(fields(model), deck)
    short = [] if off < 1e-8 else ["short_line"]    # the cut from the member to the corner
    assert (field.shape, len(field.loops), len(field.sides), codes(field), field.contacts, field.proven) == ("rectangle", 1, 4, short, (), not short)
    assert (field.length, field.width) == pytest.approx((4., 2.), abs=2e-8)


def test_a_stored_contact_that_divides_its_plates_is_no_doubt():
    from anygeometry import apply_intersections
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_trim_membership import experimental_trim_membership
    from test_r4_generated_event import model_pair
    model, flat, side = model_pair(height=1.)
    with experimental_angular_patch(), experimental_trim_membership():
        apply_intersections(model, plan_intersections(model, (flat, side), policy="connect"), policy="connect")
        plan = plan_intersections(model, tuple(model.faces), policy="connect"); found = plate_fields(model, plan)
    assert plan.existing_cap_edges and len(found.fields) == 3 and not any(map(codes, found.fields))
    assert all({item.face for line in (*field.inside, *field.loops[0]) for item in line.plates} for field in found.fields)


def drawn(model, controls, knots, rest):
    """Edges: one curve of degree 1, and straight lines through ``rest`` back to its start."""
    ends = [model.add_point(*controls[0]), model.add_point(*controls[-1])]
    corner = [ends[1], *(model.add_point(*place) for place in rest), ends[0]]
    curve = NurbsCurve(1, (knots[0], *knots, knots[-1]), controls)
    return [model.add_curve(*ends, curve), *(model.add_line(*pair) for pair in zip(corner, corner[1:]))]


@pytest.mark.parametrize("peak, at, there", [(.01, .005, True), (.01, .011, False), (.01, .01, False), (-.01, -.01, False), (-.01, -.005, False),
                                             (-.01, -.011, True)])
def test_a_short_bend_of_a_side_between_its_points_counts(peak, at, there):
    model = GeometryModel()
    edges = drawn(model, ((0, 0, 0), (.501, 0, 0), (.5015, peak, 0), (.502, 0, 0), (1, 0, 0)), (0, .501, .5015, .502, 1), ((1, -1, 0), (0, -1, 0)))
    face = model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in edges], surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    warped = tip(model, (.5015, at, 0)); field, = of(fields(model), face)
    assert [contact.plates for contact in field.contacts] == [(warped,)] * there


def test_an_opening_whose_ends_and_middle_are_one_place_is_not_left_out():
    model = GeometryModel(); corner = model.add_points([(-2, 0, 0), (0, 0, 0), (2, 0, 0), (2, 3, 0), (-2, 3, 0)])
    face = model.add_face_from_loop([ag.OrientedEdge(model.add_line(corner[index], corner[(index + 1) % 5]), True) for index in range(5)],
                                    surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    opened(model, face, drawn(model, ((0, 4e-9, 0), (1, .3, 0), (1, .7, 0), (0, 8e-9, 0), (-1, .7, 0), (-1, .3, 0), (-4e-9, 4e-9, 0)),
                              (0, .16, .33, .5, .67, .84, 1), ((-2e-9, 1.1e-9, 0),)))
    field, = of(fields(model), face)
    assert not field.proven and "open_outline" in codes(field) and not field.loops


@pytest.mark.parametrize("off, there", [(8e-9, False), (1.2e-8, True)])
def test_a_contact_is_on_a_slanted_side_when_each_coordinate_agrees(off, there):
    model = GeometryModel(); deck = outline(model, ((0, 0, 0), (4, -4, 0), (8, 0, 0), (4, 4, 0)))
    warped = tip(model, (2 + off, -2 + off, 0)); field, = of(fields(model), deck)
    assert [contact.plates for contact in field.contacts] == [(warped,)] * there


def test_a_contact_on_the_seam_of_two_plates_is_inside_their_field():
    model = GeometryModel(); first, second = outline(model, DECK), outline(model, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0)))
    warped = tip(model, (4, 1, 0)); field, = of(fields(model), first)
    assert field.length == 7. and [(contact.face, contact.plates) for contact in field.contacts] == [(first, (warped,)), (second, (warped,))]


@pytest.mark.parametrize("opening, at, there", [
    (False, (1.2, 1.2), True), (False, (1.6, 1.6), False), (False, (2 ** .5, 2 ** .5), False),
    (True, (1.2, 1.2), False), (True, (1.6, 1.6), True), (True, (3., 3.), False), (True, (3., 1.), False)])
def test_a_corner_that_counts_as_touching_is_judged_in_the_plane_of_the_plate(opening, at, there):
    """The warped plate is so large that its tolerance takes a corner 1 mm above the plate as on it."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5))
    round_ = ring(model, 2., 0.)
    square = model.add_points([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)]) if opening else ()
    edges = [model.add_line(square[index], square[(index + 1) % 4]) for index in range(4)] if opening else round_
    face = model.add_face_from_loop([ag.OrientedEdge(edge, True) for edge in edges], surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    if opening:
        opened(model, face, round_)
    x, y = at; corner = model.add_points([(x, y, .001), (20, y, 1), (20, y + 2, 2), (x, y + 2, 1.25)])
    warped = model.add_face([model.add_line(corner[index - 1], corner[index]) for index in range(4)])
    field, = of(fields(model), face)
    assert [(contact.position, contact.plates) for contact in field.contacts] == [((x, y, .001), (warped,))] * there


@pytest.mark.parametrize("move", [(0., 0., 0.), (-72960000., 51200000., -60800000.)])
def test_a_tilted_plate_far_away_keeps_its_contact(move):
    model = GeometryModel(); axes = np.array(((2, 2, 1), (-2, 1, 2), (3, -6, 6)))                # two along the plate, and its normal
    places = lambda *local: [tuple(np.array(place) @ axes + move) for place in local]
    face = outline(model, places((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)))
    corner = model.add_points(places((.125, .25, 0), (.625, .5, .125), (.625, 1, .25), (-.375, 1, .1875)))
    warped = model.add_face([model.add_line(corner[index - 1], corner[index]) for index in range(4)])
    assert [contact.plates for field in of(fields(model), face) for contact in field.contacts] == [(warped,)]


@pytest.mark.parametrize("x, plates", [(1, (0,)), (6, (1,)), (4, (0, 1))])
def test_a_contact_in_a_joined_field_belongs_to_the_plate_that_it_touches(x, plates):
    model = GeometryModel(); two = outline(model, DECK), outline(model, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0)))
    warped = tip(model, (x, .5, 0)); found = fields(model); field, = found.fields[:1]
    assert len(field.cells) == 2 and [(contact.face, contact.plates) for contact in field.contacts] == [(two[index], (warped,)) for index in plates]


@pytest.mark.parametrize("off, there", [(5e-4, True), (1e-4, False)])
def test_a_large_plate_beside_it_does_not_hide_a_contact_on_a_small_one(off, there):
    model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5))
    small = outline(model, ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))); outline(model, ((1, 0, 0), (101, 0, 0), (101, 1, 0), (1, 1, 0)))
    warped = tip(model, (.5, off, 0)); field, = of(fields(model), small)
    assert field.length == 101. and [contact.plates for contact in field.contacts] == [(warped,)] * there


UNIT, LONG = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ((1, 0, 0), (101, 0, 0), (101, 1, 0), (1, 1, 0))


def coarse():
    """A model in which the places of a plate of 1 m are .14 mm large, and those of one of 100 m 10 mm."""
    return GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5))


@pytest.mark.parametrize("hole", [
    [(.5, .5), (.505, .5), (.505, .505), (.5, .505)], [(.5, .5), (.5002, .5), (.51, .53)],
    [(.5 + x * 1e-4, .5 + y * 1e-4) for x, y in ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (3, 4), (2, 4), (1, 4),
                                                 (0, 4), (0, 3), (0, 2), (0, 1))]])
def test_a_large_plate_beside_it_does_not_hide_an_opening_of_a_small_one(hole):
    model = coarse(); small = outline(model, UNIT); corner = model.add_points([(x, y, 0.) for x, y in hole])
    opened(model, small, [model.add_line(one, two) for one, two in zip(corner, corner[1:] + corner[:1])])
    alone, = of(fields(model), small); outline(model, LONG); field, = of(fields(model), small)
    assert len(alone.loops) == 2 or "open_outline" in codes(alone)
    assert len(field.cells) == 2 and codes(field) == ["open_outline", "short_line"] and not field.proven and not field.loops


def apart(model):
    """Two plates in planes that are one within the tolerance of the larger plate only: the planner refuses them, and no field has both."""
    with pytest.raises(GeometryError, match="coplanar_contact_unresolved"):
        fields(model)
    found = fields(model, survey_intersections).fields
    return [(len(field.cells), codes(field)) for field in found] == [(1, ["refused_crossing"])] * 2


def test_a_large_plate_is_not_one_surface_with_a_small_one_beside_its_plane():
    model = coarse(); outline(model, UNIT); outline(model, tuple((x, y, 5e-4) for x, y, _z in LONG)); assert apart(model)
    planes = [_Surface(ag.Plane((0, 0, z), (1, 0, 0), (0, 1, 0))) for z in (0, 5e-4)]
    assert [planes[0].at(7, planes[1], (1., .5, 0.), size).relation for size in (1.4e-4, 1e-2)] == ["tangent", "continues"]
    one, near = ag.Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 1., 1.), ag.Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 2.0001, 1.0001, 1.)
    assert [_Surface(one).at(7, _Surface(near), (1.5, 0., .5), size).relation for size in (1.4e-5, 1.4e-3)] == ["tangent", "continues"]


def test_a_small_warped_plate_does_not_touch_because_a_large_one_does():
    model = coarse(); deck = outline(model, tuple((3 * x, 3 * y, z) for x, y, z in UNIT)); tip_ = model.add_point(1, 1, .005)
    def warped(size):
        rest = model.add_points([(1 + size, 1 + size / 2, size), (1 + size, 1 + 1.5 * size, 2 * size), (1 - size / 9, 1 + 1.5 * size, 1.5 * size)])
        ring_ = [tip_, *rest]; return model.add_face([model.add_line(one, two) for one, two in zip(ring_, ring_[1:] + ring_[:1])])
    warped(.5); large = warped(300.); field, = of(fields(model, survey_intersections), deck)
    assert [contact.plates for contact in field.contacts] == [(large,)]


@pytest.mark.parametrize("far", [0., 8e6])
@pytest.mark.parametrize("gap, joined", [(0., True), (2e-8, False)])
def test_a_gap_between_two_planes_counts_the_same_far_away(far, gap, joined):
    model = GeometryModel(); at = lambda ring, z: tuple((far + x, y, z) for x, y, _z in ring)
    small = outline(model, at(UNIT, 0.)); outline(model, at(((1, 0, 0), (100001, 0, 0), (100001, 1, 0), (1, 1, 0)), gap))
    if joined:
        assert len(of(fields(model), small)[0].cells) == 2
    else:
        assert apart(model)
    planes = [_Surface(ag.Plane((far, 0, z), (1, 0, 0), (0, 1, 0))) for z in (0, gap)]
    assert (planes[0].at(7, planes[1], (far + 1., .5, 0.), 1.5e-8).relation == "continues") == joined


def test_a_seam_in_parts_is_judged_part_by_part():
    flat, tilted = ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 3e-8))
    one, two = _Surface(flat), _Surface(tilted)
    assert one.at(7, two, (0., .1, 0.), 1e-8).relation == "continues" and one.at(7, two, (0., .9, 0.), 1e-8).relation == "tangent"
    model = GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=1e-7))
    corner = model.add_points([(0, 0, 0), (1, 0, 0), (1, .5, 0), (1, 1, 0), (0, 1, 0), (2, 1, 3e-8), (2, 0, 0)])
    line = lambda *ends: model.add_line(*(corner[index] for index in ends)); parts = line(1, 2), line(2, 3)
    left = model.add_face([line(0, 1), *parts, line(3, 4), line(4, 0)], surface=flat)
    right = model.add_face([parts[1], parts[0], line(1, 6), line(6, 5), line(5, 3)], surface=tilted)
    found = fields(model, survey_intersections)      # a plan refuses outlines this far from their planes
    seen = [{line.edge: item.relation for line in plate.lines for item in line.plates} for plate in found.plates]
    assert seen[0] == seen[1] and not any("seam_mismatch" in codes(field) for field in found.fields) and left and right


def circle(model, x, y, radius, turn=0.):
    at = [(x + radius * math.cos(turn + index * math.pi / 4), y + radius * math.sin(turn + index * math.pi / 4), 0.) for index in range(8)]
    corner = model.add_points(at); return [model.add_arc(corner[index], corner[index + 1], corner[(index + 2) % 8]) for index in range(0, 8, 2)]


def test_opposite_sides_of_a_rectangle_are_equal():
    model = GeometryModel(); face = outline(model, ((0, 0, 0), (1e4, 0, 0), (1e4, .0108, 0), (0, .01, 0)))
    assert of(fields(model), face)[0].shape == "quadrilateral"


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_the_end_of_a_wall_at_a_seam_is_on_a_line_of_the_joined_field(run):
    model = GeometryModel(); left = outline(model, DECK); outline(model, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0)))
    wall = outline(model, ((2, 1, 0), (4, 1, 0), (4, 1, 1), (2, 1, 1))); field, = of(fields(model, run), left)
    assert len(field.cells) > 1 and {line.plates[0].face for line in field.inside} == {wall} and not field.contacts


def test_a_line_that_is_none_of_the_field_does_not_hide_a_contact():
    model = GeometryModel(tolerance=ag.TolerancePolicy(length=1e-4)); face = outline(model, UNIT)
    beam(model, (.5, .5, 0), (.5008, .5, 0)); post = beam(model, (.5004, .5004, -1), (.5004, .5004, 1)); field, = of(fields(model), face)
    assert not field.inside and [contact.members for contact in field.contacts] == [(post,)]


@pytest.mark.parametrize("off, there", [(1.03e-3, True), (.9e-3, False)])
def test_a_curve_just_outside_the_place_of_a_contact_does_not_hide_it(off, there):
    model = GeometryModel(tolerance=ag.TolerancePolicy(length=1e-4))
    face = model.add_face(circle(model, 0., 0., 2.), surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    at = [2 * math.cos(.5218) - off, 2 * math.sin(.5218) - off]                 # the whole place, 1 mm to each side, is inside the circle
    post = beam(model, (*at, -1), (*at, 1)); field, = of(fields(model), face)
    assert [contact.members for contact in field.contacts] == [(post,)] * there


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_a_member_with_a_point_at_a_seam_is_one_contact_for_each_plate(run):
    model = GeometryModel(); two = outline(model, DECK), outline(model, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0)))
    corner = model.add_points([(4, 1, -1), (4, 1, 0), (4, 1, 1)])
    post = model.add_member([model.add_line(*corner[:2]), model.add_line(*corner[1:])])
    field, = fields(model, run).fields; assert [(contact.face, contact.members) for contact in field.contacts] == [(face, (post,)) for face in two]


def test_the_tolerance_of_a_plate_that_nothing_meets_is_that_of_the_planner():
    model = GeometryModel(tolerance=ag.TolerancePolicy(relative_length=1e-5)); corner = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    bulge = NurbsCurve(3, (0, 0, 0, 0, .47, 1, 1, 1, 1), ((1, 1, 0), (.53, 1, 0), (.515, 3, 0), (.5, 1, 0), (0, 1, 0)))
    model.add_face([model.add_line(corner[0], corner[1]), model.add_line(corner[1], corner[2]),
                    model.add_curve(corner[2], corner[3], bulge), model.add_line(corner[3], corner[0])],
                   surface=ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    alone = fields(model).plates[0].tolerance; beam(model, (.2, .5, 0), (.8, .5, 0))
    assert alone == fields(model, survey_intersections).plates[0].tolerance


def test_a_plate_that_intersection_curves_trim_makes_the_others_undecided():
    model = GeometryModel(); trimmed = curve_trimmed(model, True)               # the model takes it, but answers little about it yet
    wall = outline(model, ((.5, -1, -1), (.5, 2, -1), (.5, 2, 1), (.5, -1, 1))); found = fields(model, survey_intersections)
    assert found.undivided == (trimmed,) and [codes(field) for field in of(found, wall)] == [["not_compared"]]
    with pytest.raises(GeometryError, match="not available yet"):
        fields(model)


FLAT = ag.Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))


@pytest.mark.parametrize("length, width", [(110., .1), (300., .1), (12., .01), (1e4, .02)])
@pytest.mark.parametrize("turn", [0., 30., 45., 91.])
def test_a_long_narrow_plate_has_an_outline_in_every_direction(length, width, turn):
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn)); model = GeometryModel()
    outline(model, [(x * c - y * s, x * s + y * c, 0.) for x, y in ((0, 0), (length, 0), (length, width), (0, width))])
    field, = fields(model).fields; assert field.shape == "rectangle" and field.proven


@pytest.mark.parametrize("width", [1., .003, 1e-5])
def test_a_strip_between_two_arcs_has_an_outline(width):
    model = GeometryModel(); at = lambda radius, angle: model.add_point(radius * math.cos(angle), radius * math.sin(angle), 0.)
    out, in_ = [at(10., angle) for angle in (0., .7, 1.4)], [at(10. - width, angle) for angle in (0., .7, 1.4)]
    model.add_face([model.add_arc(*out), model.add_line(out[2], in_[2]), model.add_arc(*in_[::-1]), model.add_line(in_[0], out[0])], surface=FLAT)
    field, = fields(model).fields; assert (codes(field), field.proven, len(field.sides)) == ([], True, 4)


def test_a_side_that_starts_with_a_double_control_point_has_an_outline():
    model = GeometryModel(); one, two, *corner = model.add_points([(0, 0, 0), (1, 0, 0), (1, -1, 0), (0, -1, 0)])
    curve = NurbsCurve(3, (0, 0, 0, 0, 1, 1, 1, 1), ((0, 0, 0), (0, 0, 0), (.55, .2, 0), (1, 0, 0)))
    model.add_face([model.add_curve(one, two, curve), model.add_line(two, corner[0]), model.add_line(*corner),
                    model.add_line(corner[1], one)], surface=FLAT)
    field, = fields(model).fields; assert (codes(field), field.proven) == ([], True)


@pytest.mark.parametrize("more, relation", [(0., "continues"), (5e-7, "tangent"), (1e-3, "tangent")])
def test_cylinders_of_two_radii_are_two_surfaces(more, relation):
    one, two = (_Surface(ag.Cylinder((1000. - radius, 0, 0), (0, 0, 1), (1, 0, 0), radius, 1.)) for radius in (1000., 1000. + more))
    assert one.at(7, two, (1000., 0., .5), 1.36e-8).relation == two.at(7, one, (1000., 0., .5), 1.36e-8).relation == relation


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_what_meets_a_plate_in_one_place_is_one_contact(run):
    model = GeometryModel(); two = outline(model, DECK), outline(model, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0)))
    low, middle, *high = model.add_points([(4, 1, -1), (4, 1, 0), (4.5, 1, 1), (3.5, 1, 1)]); shared = model.add_line(low, middle)
    posts = tuple(model.add_member([shared, model.add_line(middle, end)]) for end in high); field, = fields(model, run).fields
    assert [(contact.face, contact.members) for contact in field.contacts] == [(face, posts) for face in two]


def test_a_short_piece_of_a_curved_side_does_not_open_the_outline():
    model = GeometryModel(); face = model.add_face(circle(model, 0., 0., 2.), surface=FLAT)
    beam(model, (0, 0, 0), (round(2 * math.cos(.3), 8), round(2 * math.sin(.3), 8), 0)); field, = of(fields(model), face)
    assert "open_outline" not in codes(field) and len(field.loops) == 1


def placed(size):
    """A model in which places are of this size."""
    return GeometryModel(tolerance=ag.TolerancePolicy(length=size / PLACE_FACTOR))


def opening(model, face, places):
    corner = model.add_points([(*place, 0.) for place in places])
    opened(model, face, [model.add_line(*pair) for pair in zip(corner, corner[1:] + corner[:1])])


@pytest.mark.parametrize("turn", [False, True])
@pytest.mark.parametrize("apex", [1, -1])
def test_an_opening_wider_than_a_place_is_not_lost(apex, turn):
    model = placed(1e-3); face = outline(model, UNIT)
    opening(model, face, [(.5, .5), (.5015, .5), (.50075, .5 + .0008 * apex)][::-1 if turn else 1])
    field, = fields(model).fields; assert len(field.loops) == 2 or codes(field) == ["open_outline"] and not field.proven


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
def test_the_order_of_the_members_does_not_change_the_contacts(run):
    answers = []
    for order in ((0, 1, 2), (1, 0, 2), (2, 1, 0), (1, 2, 0)):
        model = placed(1e-3); outline(model, UNIT); names = {}
        for place in order:
            names[beam(model, (.5 + .00075 * place, .5, -1), (.5 + .00075 * place, .5, 1))] = place
        field, = fields(model, run).fields
        answers.append(sorted((contact.position, sorted(names[member] for member in contact.members)) for contact in field.contacts))
    assert all(answer == answers[0] for answer in answers) and sorted(sum((names for _at, names in answers[0]), [])) == [0, 1, 2]
    assert not any({0, 2} <= set(names) for _at, names in answers[0])


@pytest.mark.parametrize("more, shape", [(.00099, "rectangle"), (.00100005, "quadrilateral")])
def test_the_shape_does_not_depend_on_the_first_corner(more, shape):
    places = [(0., 0., 0.), (20000., -more / 2, 0.), (20000., 10. + more / 2, 0.), (0., 10., 0.)]
    for first in range(4):
        for ahead in (1, -1):
            model = GeometryModel(); outline(model, (places[first:] + places[:first])[::ahead]); field, = fields(model).fields
            assert (field.shape, field.proven) == (shape, True)


@pytest.mark.parametrize("member", [((.7, 0, 0), (.7, 1, 0)), ((1, 0, 0), (1, 1, 0))])
def test_a_large_plate_beside_a_small_one_leaves_its_other_fields(member):
    model = coarse(); small = outline(model, UNIT); opening(model, small, [(.3, .5), (.305, .5), (.305, .505), (.3, .505)])
    large = outline(model, LONG); beam(model, *member)
    found = fields(model); tolerance = {plate.face: plate.tolerance for plate in found.plates}
    assert tolerance[small] < 5e-4 and tolerance[large] > 5e-3 and len(found.fields) == 2
    assert all(field.proven for field in found.fields) and sorted(len(field.loops) for field in found.fields) == [1, 2]
    left = next(field for field in found.fields if len(field.loops) == 2)
    assert {face for face, _cell in left.cells} == {small} and [len(loop) for loop in left.loops] == [4, 4]


def test_an_opening_smaller_than_a_place_of_a_plate_of_the_field_is_not_known():
    model = coarse(); small = outline(model, UNIT); opening(model, small, [(.3, .5), (.305, .5), (.305, .505), (.3, .505)])
    outline(model, LONG); field, = fields(model).fields
    assert codes(field) == ["open_outline", "short_line"] and len({face for face, _cell in field.cells}) == 2


@pytest.mark.parametrize("height", [0., 8e6])
def test_a_tiny_rounding_of_a_corner_is_no_loop_wherever_the_plate_is(height):
    model = placed(1e-8); r = 8e-9; at = lambda x, y: model.add_point(x, y, height)
    a, b, c, d, e = at(0, 0), at(1 - r, 0), at(1, r), at(1, 1), at(0, 1)
    middle = at(1 - r + r * math.sin(math.pi / 4), r - r * math.cos(math.pi / 4))
    model.add_face([model.add_line(a, b), model.add_arc(b, middle, c), model.add_line(c, d), model.add_line(d, e), model.add_line(e, a)],
                   surface=ag.Plane((0, 0, height), (1, 0, 0), (0, 1, 0)))
    field, = fields(model).fields; assert (codes(field), len(field.loops), field.proven) == (["short_line"], 1, False)


def test_points_of_one_place_are_near_each_other():
    random = np.random.default_rng(3)
    for _ in range(200):
        points = random.integers(0, 5, (12, 3)) * .375; numbers = np.array(same_places(points, 1.)); order = random.permutation(12)
        assert all(np.all(np.ptp(points[numbers == number], axis=0) <= 1.) for number in set(numbers.tolist()))
        again = np.array(same_places(points[order], 1.)); assert np.array_equal(numbers[order][:, None] == numbers[order], again[:, None] == again)


@pytest.mark.parametrize("run", [plan_intersections, survey_intersections])
@pytest.mark.parametrize("deck", [((-3, -3, 1), (3, -3, 1), (3, 3, 1), (-3, 3, 1)), ((-3, -3, .7), (3, -3, 1.3), (3, 3, 1.3), (-3, 3, .7))])
def test_a_contact_on_a_pipe_is_in_the_field_that_it_touches(deck, run):
    model = GeometryModel(); pipe = model.extrude(ring(model, 1., 0.), (0, 0, 2)); outline(model, deck); at = {}
    for turn, height in ((45., .5), (45., 1.5), (130., .25), (0., 1.7), (.01, .3)):             # one of them on a seam of the pipe
        x, y = math.cos(math.radians(turn)), math.sin(math.radians(turn)); at[beam(model, (x / 2, y / 2, height), (x, y, height))] = height
    found = fields(model, run); bands = {id(field): field for face in pipe for field in of(found, face)}.values(); assert len(bands) == 2
    seen = []
    for field in bands:
        top = max(point[2] for loop in field.loops for line in loop for point in line.points) == 2.
        seen += [member for member in at if any(member in contact.members for contact in field.contacts)]
        assert all((at[member] > 1) == top for contact in field.contacts for member in contact.members) and "contact_field" not in codes(field)
    assert sorted(seen) == sorted(at)


def test_a_contact_on_a_pipe_that_the_plan_ties_to_no_cell_is_a_doubt():
    model = GeometryModel(); pipe = model.extrude(ring(model, 1., 0.), (0, 0, 2)); plate(model, (-3, -3, 1), (6, 0, 0), (0, 6, 0))
    beam(model, (.3, .4, .5), (.6, .8, .5)); source = plan_intersections(model, operands(model), policy=POLICY); contact, = source.contacts
    source = replace(source, contacts=(replace(contact, position=(.8, .6, .5)),)); found = plate_fields(model, source)
    bands = {id(field): field for face in pipe for field in of(found, face)}.values()
    assert [(codes(field), field.proven, len(field.contacts)) for field in bands] == [(["contact_field"], False, 1)] * 2


@pytest.mark.parametrize("member", [True, False])
def test_a_large_plate_does_not_make_one_place_of_two_small_plates_beside_it(member):
    """Openings 4 mm apart, on both sides of a seam; places are .14 mm on their plates, and 10 mm on the large one."""
    model = coarse(); box = lambda a, b, c, d: ((a, c, 0), (b, c, 0), (b, d, 0), (a, d, 0))
    large, one, two = outline(model, box(-100, 0, 0, 1)), outline(model, box(0, 1, 0, 1)), outline(model, box(1, 2, 0, 1))
    for face, (a, b) in ((one, (.95, .998)), (two, (1.002, 1.05))):
        opening(model, face, [(a, .4), (b, .4), (b, .6), (a, .6)])
    if member:
        beam(model, (.7, 0, 0), (.7, 1, 0))
    field, = of(fields(model), two)
    if member:
        assert (codes(field), field.proven, len(field.loops)) == ([], True, 3) and area(field) == pytest.approx(1.2808)
    else:
        assert {face for face, _cell in field.cells} == {large, one, two} and codes(field) == ["open_outline"]


def edge_of(kind, one, two, bow=0.):
    """A curve between two places that is a straight line, or has a bow in the middle."""
    one, two = np.array(one, dtype=float), np.array(two, dtype=float)
    at = lambda part, up=0.: tuple(one + part * (two - one) + (0, up, 0))
    if kind == "range":
        return ag.LineRange(at(0), at(1))
    if kind == "part":
        return ag.LineRange(at(-1), at(3), (Fraction(1, 4), Fraction(1, 2)))
    if kind == "part back":
        return ag.LineRange(at(3), at(-1), (Fraction(3, 4), Fraction(1, 2)))
    if kind == "degree 1":
        return NurbsCurve(1, (0, 0, 1, 1), (at(0), at(1)))
    return NurbsCurve(3, (0, 0, 0, 0, 1, 1, 1, 1), (at(0), at(.2, bow), at(.7, bow), at(1)), (1., 2., 1., 1.) if kind == "weights" else None)


@pytest.mark.parametrize("move", [0., 5e4])
@pytest.mark.parametrize("kind", ["range", "part", "part back", "degree 1", "cubic", "weights"])
def test_a_straight_edge_is_straight_however_it_is_stored(kind, move):
    model = GeometryModel(); places = [(move + x, y, z) for x, y, z in DECK]; a, b, c, d = model.add_points(places)
    side = model.add_curve(d, a, edge_of(kind, places[3], places[0]))
    face = model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_line(c, d), side], surface=ag.Plane(places[0], (1, 0, 0), (0, 1, 0)))
    field, = of(fields(model), face); assert (field.shape, field.length, field.width, codes(field), field.proven) == ("rectangle", 4., 2., [], True)
    assert all(side.straight and all(len(line.points) == 2 for line in side.lines) for side in field.sides)


@pytest.mark.parametrize("bow, straight", [(3e-9, True), (3e-7, False)])
def test_a_line_with_a_bow_is_straight_only_within_a_place(bow, straight):
    model = GeometryModel(tolerance=ag.TolerancePolicy(surface_residual=1e-6)); a, b, c, d = model.add_points(DECK)
    model.add_face([model.add_curve(a, b, edge_of("cubic", DECK[0], DECK[1], bow)), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)],
                   surface=FLAT)
    field, = fields(model).fields; assert (field.shape, field.proven) == ("rectangle" if straight else "curved outline", True)


@pytest.mark.parametrize("bow", [0., 1e-5, 1e-3])
def test_two_plates_at_a_seam_agree_whether_it_is_straight(bow):
    """A place is .14 mm on the small plate and 10 mm on the large one."""
    model = coarse(); a, b, c, d, e, f = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, -100, 0), (0, -100, 0)])
    seam = model.add_spline(a, model.add_points([(.2, bow, 0), (.7, bow, 0)]), b)         # the planner has no other curves on a seam
    model.add_face([seam, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)], surface=FLAT)
    model.add_face([seam, model.add_line(a, f), model.add_line(f, e), model.add_line(e, b)], surface=FLAT)
    field, = fields(model).fields; assert len(field.cells) == 2 and (field.shape, codes(field), field.length) == ("rectangle", [], 101.)


def with_side(curve, places=DECK, **settings):
    """The field of a plate with a curve as its last side."""
    model = GeometryModel(**settings); a, b, c, d = model.add_points(places); one, two, *_rest = (np.array(place, dtype=float) for place in places)
    model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_line(c, d), model.add_curve(d, a, curve)],
                   surface=ag.Plane(places[0], tuple(two - one), tuple(np.array(places[3], dtype=float) - one)))
    field, = fields(model).fields
    return field


def cubic(*along):
    return NurbsCurve(3, (0, 0, 0, 0, 1, 1, 1, 1), tuple((0., value, 0.) for value in along))


@pytest.mark.parametrize("along", [(2, -.25, 1, 0), (2, 2, 0, 0), (2, .1, 1.9, 0)])
def test_a_straight_cubic_is_straight_wherever_its_control_points_lie(along):
    field = with_side(cubic(*map(float, along))); assert (field.shape, field.length, field.width, field.proven) == ("rectangle", 4., 2., True)


@pytest.mark.parametrize("move", [(0., 0., 0.), (50000., 49997., 0.)])
@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize("kind", ["range", "part", "degree 1", "cubic"])
def test_a_turned_plate_far_away_with_a_very_small_tolerance(kind, back, move):
    c, s = math.cos(.7), math.sin(.7); places = [(move[0] + c * x - s * y, move[1] + s * x + c * y, 0.) for x, y in ((0, 0), (2, 0), (2, 1), (0, 1))]
    places = places[::-1] if back else places
    field = with_side(edge_of(kind, places[3], places[0]), places, tolerance=ag.TolerancePolicy(length=1e-13, relative_length=1e-15))
    assert (field.shape, codes(field), field.proven) == ("rectangle", [], True)


@pytest.mark.parametrize("bend, shape", [((-.0009, -.0009), "curved outline"), ((-.0011, 1.), "curved outline"), ((.0009, 1.), "rectangle")])
def test_a_side_is_straight_by_the_distance_from_the_line_between_its_ends(bend, shape):
    curve = NurbsCurve(1, (0, 0, .5, 1, 1), ((0, 2, 0), (*bend, 0), (0, 0, 0)))
    field = with_side(curve, tolerance=ag.TolerancePolicy(length=1e-4, surface_residual=1e-2)); assert (field.shape, field.proven) == (shape, True)


def test_a_side_that_cannot_be_decided_is_a_doubt():
    """A diagonal on a flat NURBS surface: its bounds are those of a part of the surface."""
    flat = NurbsSurface(1, 1, (0, 0, 1, 1), (0, 0, 1, 1), (((0, 0, 0), (0, 4, 0)), ((4, 0, 0), (4, 4, 0))))
    diagonal = CurveOnSurface(flat, NurbsCurve(1, (0, 0, 1, 1), ((.75, .75), (.25, .25))))
    model = GeometryModel(); a, b, c = model.add_points([(1, 1, 0), (3, 1, 0), (3, 3, 0)])
    model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_curve(c, a, diagonal)], surface=FLAT)
    field, = fields(model).fields; assert (field.shape, field.proven) == ("triangle", True) or codes(field) == ["straight_side"] and not field.proven


def test_a_short_bent_side_does_not_take_its_opening_away():
    model = placed(1e-3); corner = model.add_points(UNIT); a, b, c = model.add_points([(.5, .5, 0), (.5009, .5, 0), (.5004, .5016, 0)])
    face = model.add_face([model.add_line(one, two) for one, two in zip(corner, corner[1:] + corner[:1])], surface=FLAT)
    bent = NurbsCurve(1, (0, 0, .5, 1, 1), ((.5004, .5016, 0), (.4994, .5009, 0), (.5, .5, 0)))
    opened(model, face, [model.add_line(a, b), model.add_line(b, c), model.add_curve(c, a, bent)])
    field, = fields(model).fields; assert len(field.loops) == 2 or not field.proven


@pytest.mark.parametrize("member, width", [(False, .1), (True, .1), (True, 1e-3), (True, 1e-5)])       # the model takes no opening so near
@pytest.mark.parametrize("pieces", [(3, 8), (8, 3), (3, 3)])
def test_the_outline_of_a_round_plate_is_first_however_wide_its_opening(pieces, member, width):
    def round_(radius, count):
        at = lambda step: (radius * math.cos(math.pi * step / count), radius * math.sin(math.pi * step / count), 0.)
        corner = model.add_points([at(2 * step) for step in range(count)])
        return [model.add_arc(corner[step], model.add_point(*at(2 * step + 1)), corner[(step + 1) % count]) for step in range(count)]
    model = GeometryModel(); face = model.add_face(round_(1., pieces[0]), surface=FLAT); inner = round_(1. - width, pieces[1])
    if member:
        model.add_member(inner)
    else:
        opened(model, face, inner)
    field, = (field for field in fields(model).fields if len(field.loops) == 2); first, second = field.loops
    assert field.proven and all(math.hypot(*line.points[0]) == pytest.approx(1., abs=1e-12) for line in first)
    assert [line for side in field.sides for line in side.lines] == list(first) and len(first) == pieces[0]


@pytest.mark.parametrize("member", [False, True])
@pytest.mark.parametrize("cone", [False, True])
def test_the_outline_of_a_wide_patch_of_a_pipe_is_first(cone, member):
    model = GeometryModel(); sweep = math.radians(342.); wide = lambda z: 2. - .1 * z * cone
    at = lambda angle, z: (wide(z) * math.cos(angle), wide(z) * math.sin(angle), z)
    def box(a, b, low, high):
        corner = model.add_points([at(a, low), at(b, low), at(b, high), at(a, high)]); arc = lambda one, two, z: model.add_arc(
            corner[one], model.add_point(*at((a + b) / 2, z)), corner[two])
        return [arc(0, 1, low), model.add_line(corner[1], corner[2]), arc(2, 3, high), model.add_line(corner[3], corner[0])]
    frame = (0, 0, 0), (0, 0, 1), (1, 0, 0)
    surface = ag.Cone(*frame, 2., 1.6, 4., 0., sweep) if cone else ag.Cylinder(*frame, 2., 4., 0., sweep)
    face = model.add_face(box(0., sweep, 0., 4.), surface=surface)
    opened(model, face, box(1., 3., .5, 3.5))
    if member:
        beam(model, (0, 0, 2), at(5., 2.))
    field, = fields(model).fields
    heights = [{round(point[2], 9) for line in loop for point in (line.points[0], line.points[-1])} for loop in field.loops]
    assert heights == [{0., 4.}, {.5, 3.5}] and field.proven and {line.points for side in field.sides for line in side.lines} == {
        line.points for line in field.loops[0]}


def test_a_surface_of_a_derived_type_is_the_same_surface():
    class Deck(ag.Plane):
        pass
    model = GeometryModel(); a, b, c, d, e, f = model.add_points([(0, 0, 0), (4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0), (0, 2, 0)])
    seam = model.add_line(b, e); deck = Deck((0, 0, 0), (1, 0, 0), (0, 1, 0))
    model.add_face([model.add_line(a, b), seam, model.add_line(e, f), model.add_line(f, a)], surface=deck)
    model.add_face([model.add_line(b, c), model.add_line(c, d), model.add_line(d, e), seam], surface=FLAT)
    field, = fields(model).fields; assert (field.shape, field.length, field.curved, field.proven) == ("rectangle", 7., False, True)


@pytest.mark.parametrize("kind", ["cylinder", "cone", "extruded", "not round", "oblique"])
def test_a_cylinder_has_its_radius_however_it_is_stored(kind):
    model = GeometryModel(); lean = .5 if kind == "oblique" else 0.; other = 1.9 if kind == "not round" else 2.
    a, b, c, d = model.add_points([(2, 0, 0), (0, other, 0), (lean, other, 3), (2 + lean, 0, 3)])
    quarter = lambda x, z: ag.EllipticArc((x, 0, z), (2, 0, 0), (0, other, 0), 0., math.pi / 2); frame = (0, 0, 0), (0, 0, 1), (1, 0, 0)
    surface = (ag.Cylinder(*frame, 2., 3., 0., math.pi / 2) if kind == "cylinder" else ag.Cone(*frame, 2., 2., 3., 0., math.pi / 2) if kind == "cone"
               else ag.ExtrudedSurface(EllipseDirectrix((0, 0, 0), (2, 0, 0), (0, other, 0), 0., math.pi / 2), (lean, 0, 3)))
    model.add_face([model.add_curve(a, b, quarter(0, 0)), model.add_line(b, c), model.add_curve(d, c, quarter(lean, 3)), model.add_line(d, a)],
                   surface=surface)
    field, = fields(model).fields; assert field.curved and field.radius == (None if kind in ("not round", "oblique") else 2.)


@pytest.mark.parametrize("turn", [0., .3])
def test_a_wall_along_a_pipe_meets_it_in_straight_lines(turn):
    """The planner has them as conics, whose bounds alone would not say that they are straight."""
    c, s = math.cos(turn), math.sin(turn); at = lambda x, y, z: (c * x + s * z, y, c * z - s * x); r = 2 ** .5; model = GeometryModel()
    corner = [model.add_points([at(math.cos(a) * 2, math.sin(a) * 2, z) for a in (0., math.pi / 2, math.pi, 1.5 * math.pi)]) for z in (0., 9.)]
    middle = [[model.add_point(*at(math.cos(a) * 2, math.sin(a) * 2, z)) for a in np.arange(.25, 2., .5) * math.pi] for z in (0., 9.)]
    rings = [[model.add_arc(ring_[k], mid[k], ring_[(k + 1) % 4]) for k in range(4)] for ring_, mid in zip(corner, middle)]
    along = [model.add_line(low, high) for low, high in zip(*corner)]
    pipe = [model.add_face([rings[0][k], along[(k + 1) % 4], rings[1][k], along[k]], surface=ag.Cylinder(
        at(0, 0, 0), at(0, 0, 1), at(*((1, 0), (0, 1), (-1, 0), (0, -1))[k], 0), 2., 9., 0., math.pi / 2)) for k in range(4)]
    wall = outline(model, [at(x, r, z) for x, z in ((-3, -1), (3, -1), (3, 10), (-3, 10))]); found = fields(model)
    lines = [line for face in pipe for field in of(found, face) for loop in field.loops for line in loop
             if any(item.face == wall for item in line.plates)]
    assert lines and all(len(line.points) == 2 for line in lines) and all("straight_side" not in codes(field) for field in found.fields)


def test_rounding_does_not_decide_which_points_are_one_place():
    points = [(0., 0., 0.), (.88, 0., 0.), (1.16, 0., 0.), (1.16, -1e-17, 0.), (1.16, 1e-17, 0.)]
    for order in ((0, 1, 2, 3, 4), (3, 2, 1, 0, 4), (4, 0, 3, 1, 2)):
        numbers = dict(zip(order, same_places([points[index] for index in order], 1.)))
        assert numbers[0] == numbers[1] != numbers[2] == numbers[3] == numbers[4]


@pytest.mark.parametrize("move", [(0., 0., 0.), (0., 0., 5e4)])
@pytest.mark.parametrize("kind", ["cubic", "ellipse"])
def test_a_large_height_does_not_make_a_bow_in_the_plane_of_the_plate_straight(kind, move):
    up, places = 9e-12, [tuple(a + b for a, b in zip(place, move)) for place in DECK]
    curve = (NurbsCurve(3, (0, 0, 0, 0, 1, 1, 1, 1), ((0., 2., move[2]), (2e-11, 1.5, move[2]), (2e-11, .5, move[2]), (0., 0., move[2])))
             if kind == "cubic" else ag.EllipticArc((-up, 1., move[2]), (2 * up, 0., 0.), (0., 2 / 3 ** .5, 0.), math.pi / 3, -2 * math.pi / 3))
    field = with_side(curve, places, tolerance=ag.TolerancePolicy(length=1e-13, relative_length=1e-15))
    assert (field.shape, field.proven) == ("curved outline", True)


@pytest.mark.parametrize("stops", [(0., 1.), (0., .5, 1.), (0., .1, 1.)])
def test_two_parts_of_a_cone_are_one_field_however_flat_their_common_line_is(stops):
    model = placed(.01); lean = .12; cut = ag.EllipticArc((.9375, 0, .9375 * lean), (1.5625, 0, 1.5625 * lean), (0, 1.25, 0), math.pi - .1, .2)
    places = np.asarray(cut.evaluate(np.array(stops))); corner = model.add_points([tuple(place) for place in places])
    seam = [model.add_curve(one, two, cut.subcurve(low, high)) for one, two, low, high in zip(corner, corner[1:], stops, stops[1:])]
    ends = [math.atan2(y, x) % math.tau for x, y, _z in places[[0, -1]]]
    cone = ag.Cone((0, 0, -.15), (0, 0, 1), (1, 0, 0), .25, 1.75, .3, ends[0], ends[1] - ends[0])
    for z in (-.14, .14):
        at = lambda angle: model.add_point((1 + 5 * z) * math.cos(angle), (1 + 5 * z) * math.sin(angle), z)
        left, right = map(at, ends); rim = model.add_arc(left, at(math.pi), right)
        model.add_face([*seam, model.add_line(corner[-1], right), rim, model.add_line(left, corner[0])], surface=cone)
    field, = fields(model).fields; assert len(field.cells) == 2 and field.proven


@pytest.mark.parametrize("stops", [(0., 1.), (0., .5, 1.)])
@pytest.mark.parametrize("up, there", [(.00020, False), (.00055, True)])
def test_a_contact_is_measured_from_the_line_itself_and_not_from_the_straight_one(stops, up, there):
    """The side has a bow of .75 mm outwards, which is less than a place."""
    model = placed(1e-3); bow = 7.5e-4; a, b, c, d = model.add_points(DECK); radius = (4 + bow ** 2) / (2 * bow); half = math.asin(2 / radius)
    whole = ag.EllipticArc((2., radius - bow, 0.), (radius, 0., 0.), (0., radius, 0.), -math.pi / 2 - half, 2 * half)
    corner = [a, *(model.add_point(*whole.evaluate(stop)) for stop in stops[1:-1]), b]
    edges = [model.add_curve(one, two, whole.subcurve(low, high)) for one, two, low, high in zip(corner, corner[1:], stops, stops[1:])]
    face = model.add_face([*edges, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)], surface=FLAT); tip(model, (2., up, 0.))
    field, = of(fields(model), face); assert len(field.contacts) == there and field.proven


@pytest.mark.parametrize("width", [1e-1, 1e-3, 2e-7])
@pytest.mark.parametrize("stops", [(331,), (110, 220), (150, 300)])
def test_the_outline_of_a_field_of_two_plates_is_first(stops, width):
    model = GeometryModel(); at = lambda angle, radius=1.: (radius * math.cos(math.radians(angle)), radius * math.sin(math.radians(angle)), 0.)
    ends = model.add_points([at(0), at(332)]); seam = model.add_line(*ends)
    for first, last, turns in ((ends[0], ends[1], (0, *stops, 332)), (ends[1], ends[0], (332, 346, 360))):
        corner = [first, *model.add_points([at(turn) for turn in turns[1:-1]]), last]
        model.add_face([*(model.add_arc(one, model.add_point(*at((low + high) / 2)), two) for one, two, low, high in zip(
            corner, corner[1:], turns, turns[1:])), seam], surface=FLAT)
    model.add_member(circle(model, 0., 0., 1. - width))
    field, = (field for field in fields(model).fields if len(field.loops) == 2)
    assert len(field.cells) == 2 and field.proven and all(math.hypot(*line.points[0]) == pytest.approx(1., abs=1e-10) for line in field.loops[0])


def test_an_oblique_section_of_a_pipe_that_is_extruded_is_a_cylinder():
    model = GeometryModel(); u, v = (2., 0., 1.5), (0., 2., 0.); quarter = lambda z: ag.EllipticArc((0, 0, z), u, v, 0., math.pi / 2)
    a, b, c, d = model.add_points([(2, 0, 1.5), (0, 2, 0), (0, 2, 3), (2, 0, 4.5)])
    model.add_face([model.add_curve(a, b, quarter(0.)), model.add_line(b, c), model.add_curve(d, c, quarter(3.)), model.add_line(d, a)],
                   surface=ag.ExtrudedSurface(EllipseDirectrix((0, 0, 0), u, v, 0., math.pi / 2), (0, 0, 3)))
    field, = fields(model).fields; assert field.radius == pytest.approx(2., rel=1e-14) and field.proven


@pytest.mark.parametrize("below", [0., 2e-8])
@pytest.mark.parametrize("above, one", [(0., True), (5e-8, True), (2e-7, False)])
def test_a_cylinder_and_a_cone_continue_each_other_like_two_cones(below, above, one):
    model = GeometryModel(); frame = lambda z: ((0, 0, z), (0, 0, 1), (1, 0, 0))
    first, middle, last = ([model.add_point(size * math.cos(angle), size * math.sin(angle), z) for angle in (0., math.pi / 4, math.pi / 2)]
                           for size, z in ((2. - below, -1), (2., 0), (2. + above, 1)))
    rims = [model.add_arc(*points) for points in (first, middle, last)]
    model.add_face([rims[0], model.add_line(first[2], middle[2]), rims[1], model.add_line(middle[0], first[0])],
                   surface=ag.Cone(*frame(-1), 2. - below, 2., 1., 0., math.pi / 2) if below else ag.Cylinder(*frame(-1), 2., 1., 0., math.pi / 2))
    model.add_face([rims[1], model.add_line(middle[2], last[2]), rims[2], model.add_line(last[0], middle[0])],
                   surface=ag.Cone(*frame(0), 2., 2. + above, 1., 0., math.pi / 2) if above else ag.Cylinder(*frame(0), 2., 1., 0., math.pi / 2))
    found = fields(model).fields; assert len(found) == (1 if one else 2) and all(field.proven for field in found)
    assert {field.radius for field in found} == ({2.} if not below and not above else {None} if one or below else {2., None})


@pytest.mark.parametrize("turns", [(0., .5), (0., .245, .249, .5), (0., .245, .2454, .5), (0., .245, .24504, .5)])
def test_a_short_part_of_a_seam_between_a_small_and_a_large_plate(turns):
    """A place is .14 mm on the small plate and 10 mm on the large one."""
    model = coarse(); at = lambda angle, z: model.add_point(2 * math.cos(angle), 2 * math.sin(angle), z)
    def rim(stops, z):
        corner = [at(stop, z) for stop in stops]
        return corner, [model.add_arc(one, at((low + high) / 2, z), two) for one, two, low, high in zip(corner, corner[1:], stops, stops[1:])]
    corner, seam = rim(turns, 0.)
    for z in (-1., 100.):
        ends, edge = rim((0., .5), z)
        model.add_face([*seam, model.add_line(corner[-1], ends[-1]), *edge, model.add_line(ends[0], corner[0])],
                       surface=ag.Cylinder((0, 0, min(z, 0.)), (0, 0, 1), (1, 0, 0), 2., abs(z), 0., .5))
    field, = fields(model).fields; assert len(field.cells) == 2 and field.radius == 2.
    short = {"short_line"} if len(turns) > 2 else set()                 # 8, .8 and .08 mm
    if turns[-2] == .2454:                          # .8 mm: two places on the small plate and one on the large one, which has not this part
        assert set(codes(field)) == {"open_outline"} | short
    else:
        assert len(field.loops) == 1 and set(codes(field)) == short


@pytest.mark.parametrize("off", [0., 8e-7, -8e-7])
@pytest.mark.parametrize("gap", [0., 5e-7])
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_plates_that_meet_within_the_tolerance_are_the_rectangle_of_their_sides(order, gap, off):
    model = GeometryModel(tolerance=ag.TolerancePolicy(length=1e-6))
    for index in order:
        x, y = index * (1 + gap), index * off; outline(model, [(x + a, y + b, 0.) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))])
    field, = fields(model).fields; assert (field.shape, codes(field), field.proven) == ("rectangle", [], True)
    assert field.length == pytest.approx(3., abs=3e-6) and field.width == pytest.approx(1., abs=1e-12)


@pytest.mark.parametrize("angle, shape", [(0., "rectangle"), (5e-8, "rectangle"), (5e-7, "quadrilateral")])
def test_the_angles_of_a_rectangle_are_those_between_its_lines(angle, shape):
    model = GeometryModel(); outline(model, ((0, 0, 0), (4, 0, 0), (4 + 2 * angle, 2, 0), (2 * angle, 2, 0)))
    field, = fields(model).fields; assert (field.shape, field.proven) == (shape, True)


@pytest.mark.parametrize("knots", [(.201, .22, .241), (.25, .5, .75), None])
def test_the_openings_are_in_the_order_of_their_size_however_a_curve_is_divided(knots):
    model = GeometryModel(); outer = model.add_points([(0, 0, 0), (10, 0, 0), (10, 5, 0), (0, 5, 0)])
    face = model.add_face([model.add_line(*ends) for ends in zip(outer, outer[1:] + outer[:1])], surface=FLAT)
    a, b, c, d = model.add_points([(1, 1, 0), (3, 1, 0), (3, 2, 0), (1, 2, 0)]); top = ((3, 2, 0), (1.8, 2, 0), (1.6, 3, 0), (1.4, 2, 0), (1, 2, 0))
    if knots:
        roof = [model.add_curve(c, d, NurbsCurve(1, (0, 0, *(1 - knot for knot in knots[::-1]), 1, 1), top))]
    else:
        corner = [c, *model.add_points(top[1:-1]), d]; roof = [model.add_line(one, two) for one, two in zip(corner, corner[1:])]
    other = model.add_points([(6, 1, 0), (8.1, 1, 0), (8.1, 2, 0), (6, 2, 0)])
    rest = [model.add_line(*ends) for ends in zip(other, other[1:] + other[:1])]
    ag.trim_face(model, face, [[ag.OrientedEdge(edge, True) for edge in hole] for hole in (
        [model.add_line(a, b), model.add_line(b, c), *roof, model.add_line(d, a)], rest)])
    field, = fields(model).fields; assert [min(point[0] for line in loop for point in line.points) for loop in field.loops] == [0., 1., 6.]


@pytest.mark.parametrize("degree", [3, 5, 8])
@pytest.mark.parametrize("bow, small", [(1.98e-4, True), (2.05e-4, True), (3.5e-4, False)])
def test_whether_a_curve_is_within_a_place_does_not_depend_on_its_control_points(bow, small, degree):
    """The first two are smaller than a place, but the box round their control points is not when there are only a few of them."""
    model = placed(1e-3); end, along, across = np.full(3, 9.7e-4), np.ones(3), np.array((-2., 1., 1.))
    rows = np.array((0 * end, end / 3, 2 * end / 3 - bow * across, end))
    for count in range(4, degree + 1):
        rows = np.array([rows[0], *(k / count * rows[k - 1] + (1 - k / count) * rows[k] for k in range(1, count)), rows[-1]])
    assert (np.max(np.ptp(BezierPath(tuple(map(tuple, rows))).evaluate(np.linspace(0, 1, 4001)), axis=0)) < 1e-3) == small
    corner = model.add_points([tuple(place) for place in (end, 2 * along, 2 * along + across, across - along, -along, 0 * end)])
    edges = [model.add_line(*ends) for ends in zip(corner, corner[1:])]
    edges.append(model.add_spline(corner[-1], model.add_points([tuple(row) for row in rows[1:-1]]), corner[0]))
    model.add_face(edges, surface=ag.Plane((0, 0, 0), tuple(along), tuple(across)))
    field, = fields(model).fields; assert (field.shape, field.proven) == ("rectangle" if small else "unknown", False)
    assert ("short_line" in codes(field)) == small


@pytest.mark.parametrize("overlap, one", [(0., False), (.0005, False), (.0009, False), (.002, True), (.5, True)])
def test_plates_that_meet_in_one_place_only_are_two_fields(overlap, one):
    model = placed(1e-3); outline(model, ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)))
    outline(model, ((1, 1 - overlap, 0), (2, 1 - overlap, 0), (2, 2 - overlap, 0), (1, 2 - overlap, 0)))
    found = fields(model).fields; assert len(found) == (1 if one else 2)
    assert all(codes(field) == (["short_line"] if 0 < overlap < 1e-3 else []) for field in found)
    assert {field.shape for field in found} == ({"polygon"} if one else {"rectangle"})


@pytest.mark.parametrize("gap", [0., 4e-4, 8e-4])
def test_length_and_width_are_how_far_a_side_reaches_between_the_others(gap):
    """Two plates that meet in a gap that becomes wider."""
    model = placed(1e-2); outline(model, ((0, 0, 0), (1 - gap, 0, 0), (1, 1, 0), (0, 1, 0)))
    outline(model, ((1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0)))
    field, = fields(model).fields; assert (field.shape, field.proven) == ("rectangle", True)
    assert field.length == pytest.approx(2., abs=1e-12) and field.width == pytest.approx(1., abs=1e-12)


@pytest.mark.parametrize("cut", [0., 3.5e-4, 8e-4])
@pytest.mark.parametrize("corners", [(0,), (0, 1), (0, 2), (0, 1, 2, 3)])
def test_a_corner_that_is_cut_within_a_place_changes_no_dimension(corners, cut):
    model = placed(1e-3); places = [np.array(place, dtype=float) for place in ((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0))]; ring = []
    for index, place in enumerate(places):
        to = [(places[index + step - 4] - place) / np.linalg.norm(places[index + step - 4] - place) for step in (3, 1)]
        ring += [tuple(place + cut * item) for item in to] if index in corners and cut else [tuple(place)]
    outline(model, ring); field, = fields(model).fields; assert (field.shape, codes(field)) == ("rectangle", ["short_line"] if cut else [])
    assert field.length == pytest.approx(2., abs=1e-12) and field.width == pytest.approx(1., abs=1e-12)


@pytest.mark.parametrize("more", [(), (.0014,), (.0016,), (.0019,), (.0016, .0024, .0032)])
def test_a_corner_between_short_lines_is_a_doubt_or_the_same_shape(more):
    model = placed(1e-3); outline(model, ((.0008, 0, 0), *((x, 0, 0) for x in more), (2, 0, 0), (2, 1, 0), (0, 1, 0), (0, .0008, 0)))
    field, = fields(model).fields; assert codes(field) == ["short_line"] and field.loops


@pytest.mark.parametrize("stops", [(0, 32), (0, 8, 16, 24, 32), (0, 4, 8, 12, 32), tuple(range(0, 33, 4)), (0, 9), (0, 3, 6, 9), (0, 5, 11)])
def test_a_seam_joins_two_plates_unless_all_its_lines_are_short(stops):
    """A place is 10 mm; the plates have ``stops``, in mm, on their common line."""
    model = placed(1e-2); rows = [4. - stops[-1] / 1000 + stop / 1000 for stop in stops]
    outline(model, [(0, 0, 0), (1, 0, 0), *((1, row, 0) for row in rows[:-1]), (1, 4, 0), (0, 4, 0)])
    outline(model, [(1, rows[0], 0), (2, rows[0], 0), (2, 8, 0), (1, 8, 0), (1, 4, 0), *((1, row, 0) for row in rows[1:-1][::-1])])
    found = fields(model).fields; sizes = [high - low for low, high in zip(stops, stops[1:])]
    assert len(found) == (1 if max(sizes) > 10 else 2) and all(field.loops and not field.inside for field in found)
    assert all(set(codes(field)) == ({"short_line"} if min(sizes) < 10 else set()) for field in found)


@pytest.mark.parametrize("stops", [(0., 1.), (0., .5, 1.), (0., .3, .3008, 1.), (0., .3, .3008, .3016, 1.), (0., .3, .3004, .3012, .302, 1.)])
def test_a_seam_with_short_edges_is_no_line_inside_a_field(stops):
    model = placed(1e-3); outline(model, [(0, 0, 0), *((1, stop, 0) for stop in stops), (0, 1, 0)])
    outline(model, [(2, 1, 0), *((1, stop, 0) for stop in stops[::-1]), (2, 0, 0)])
    field, = fields(model).fields; assert (field.shape, field.length, field.inside) == ("rectangle", 2., ())
    assert set(codes(field)) == ({"short_line"} if len(stops) > 3 else set())


@pytest.mark.parametrize("size, stops", [(1.02, (45, 135, 225, 315)), (1.02, (0, 90, 180, 270)), (1.11, (45, 135, 225, 315)), (1.11, (67, 113, 270)),
                                         (1.5, (45, 135, 225, 315)), (1.5, (67, 113, 270)), (1.5, (0, 40, 80, 120, 160, 200, 240, 280, 320))])
def test_a_small_opening_with_short_lines_does_not_vanish_without_a_word(size, stops):
    """The size is that of the opening in places; the model refuses those within a place."""
    model = placed(1e-2); corner = model.add_points(DECK); radius = size * 5e-3
    face = model.add_face([model.add_line(one, two) for one, two in zip(corner, corner[1:] + corner[:1])], surface=FLAT)
    at = lambda turn: (2. + radius * math.cos(math.radians(turn)), 1. + radius * math.sin(math.radians(turn)), 0.)
    ends = model.add_points([at(stop) for stop in stops])
    opened(model, face, [model.add_arc(ends[index], model.add_point(*at((stop + (stops[1:] + (stops[0] + 360,))[index]) / 2)),
                                       ends[(index + 1) % len(ends)]) for index, stop in enumerate(stops)])
    field, = fields(model).fields; assert field.shape == "rectangle"
    if size == 1.5 and len(stops) == 4:             # each line is 10.6 mm, a place 10, and as straight lines they would be 10.6 mm apart
        assert len(field.loops) == 2 and codes(field) == ["straight_side"]
    else:
        assert "short_line" in codes(field)


@pytest.mark.parametrize("stops", [(0, 24), (0, 8, 16, 24), (0, 12, 24), (0, 6, 12, 18, 24), (0, 14, 24)])
def test_a_seam_that_is_short_for_a_large_plate_is_a_doubt_however_it_is_divided(stops):
    """A place is 10 mm on the small plate and 26 mm on the large one, so that the ends of the seam are one place there."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(length=1e-3, relative_length=3e-4)); rows = [.976 + stop / 1000 for stop in stops[:-1]] + [1.]
    outline(model, [(0, 0, 0), (1, 0, 0), *((1, row, 0) for row in rows), (0, 1, 0)])
    outline(model, [(1, rows[0], 0), (2, rows[0], 0), (2, 9.5, 0), (1, 9.5, 0), *((1, row, 0) for row in rows[1:][::-1])])
    found = fields(model).fields; assert sum(len(field.cells) for field in found) == 2 and all("short_line" in codes(field) for field in found)


@pytest.mark.parametrize("stops, pipe", [(stops, pipe) for stops in [(0, 40), (0, 8, 40), (0, 4, 8, 12, 40)] for pipe in (False, True)]
                         + [(stops, False) for stops in [(0, 8), (0, 4, 8), (0, 3, 6, 9)]])    # the planner refuses these on a pipe
def test_two_parts_of_a_seam_on_both_sides_of_a_notch(stops, pipe):
    """The plates meet for some mm above and below a notch, where a place is 10 mm. Where that is less than a place there is a doubt."""
    model, known = placed(1e-2), {}; rows = [stop / 1000 for stop in stops]; rows += [1. - row for row in rows[::-1]]; end = len(stops) - 1
    place = lambda x, y: (3 * math.cos(x / 3), 3 * math.sin(x / 3), y) if pipe else (x, y, 0.)
    def at(*where):
        if where not in known:
            known[where] = model.add_point(*place(*where))
        return known[where]
    def line(one, two):
        if pipe and one[1] == two[1]:
            return model.add_arc(at(*one), model.add_point(*place((one[0] + two[0]) / 2, one[1])), at(*two))
        return model.add_line(at(*one), at(*two))
    seam = [None if index == end else line((1., low), (1., high)) for index, (low, high) in enumerate(zip(rows, rows[1:]))]
    for x, notch in ((0., .5), (2., 1.5)):
        inner = [line((1., rows[end]), (notch, rows[end])), line((notch, rows[end]), (notch, rows[end + 1])),
                 line((notch, rows[end + 1]), (1., rows[end + 1]))]
        first = min(x, 1.) / 3; start = math.cos(first), math.sin(first), 0
        surface = ag.Cylinder((0, 0, 0), (0, 0, 1), start, 3., 1., 0., 1 / 3) if pipe else FLAT
        model.add_face([line((x, 0.), (1., 0.)), *seam[:end], *inner, *seam[end + 1:], line((1., 1.), (x, 1.)), line((x, 1.), (x, 0.))],
                       surface=surface)
    found = fields(model).fields; assert sum(len(field.cells) for field in found) == 2 and not any(field.inside for field in found)
    assert all(set(codes(field)) == ({"short_line"} if len(stops) > 2 or stops[-1] < 40 else set()) for field in found if field.loops)
    assert (len(found), len(found[0].loops)) == (1, 2) if stops[-1] == 40 else not any(field.proven for field in found)


@pytest.mark.parametrize("members", [(), (.2,), (1.8,), (.2, 1.8), (.2, .35, 1.8)])
@pytest.mark.parametrize("stops", [(0, 7), (0, 3.5, 7), (0, 40), (0, 8, 40)])
def test_a_seam_in_two_short_parts_is_a_doubt_also_with_cuts_at_members(stops, members):
    """A member that ends on a plate cuts it into cells that are still one plate; each part of the seam is at another cell. A place is 10 mm."""
    model = placed(1e-2); rows = [stop / 1000 for stop in stops]; end = rows[-1]; known = {}
    at = lambda x, y: known[x, y] if (x, y) in known else known.setdefault((x, y), model.add_point(x, y, 0.))
    for side in (lambda x: x, lambda x: 2. - x):
        ring = [(side(0.), 0.), *((1., row) for row in rows), (side(.5), end),
                (side(.5), 1. - end), *((1., 1. - row) for row in rows[::-1]), (side(0.), 1.)]
        model.add_face([model.add_line(at(*one), at(*two)) for one, two in zip(ring, ring[1:] + ring[:1])], surface=FLAT)
    for x in members:
        model.add_member([model.add_line(model.add_point(x, .42, -.3), model.add_point(x, .42, 0.))])
    found = fields(model).fields; assert all("short_line" in codes(field) for field in found) == (stops != (0, 40))
    if end == .04:
        field, = found; assert (len(field.loops), field.inside, field.proven) == (2, (), stops == (0, 40))


@pytest.mark.parametrize("divided", [(), (0,), (1,), (0, 1)])
@pytest.mark.parametrize("stops", [(0, 7), (0, 3.5, 7), (0, 40), (0, 8, 40)])
def test_a_seam_in_two_short_parts_is_a_doubt_also_when_a_side_is_drawn_as_two_plates(stops, divided):
    """As above, but instead of a member a joint of two plates in the middle divides one side or both."""
    model = placed(1e-2); rows = [stop / 1000 for stop in stops]; end = rows[-1]; known = {}
    at = lambda x, y: known[x, y] if (x, y) in known else known.setdefault((x, y), model.add_point(x, y, 0.))
    def plate(ring):
        model.add_face([model.add_line(at(*one), at(*two)) for one, two in zip(ring, ring[1:] + ring[:1])], surface=FLAT)
    for number, side in enumerate((lambda x: x, lambda x: 2. - x)):
        lower = [(side(0.), 0.), *((1., row) for row in rows), (side(.5), end), (side(.5), .5)]
        upper = [(x, 1. - y) for x, y in lower[::-1]][1:]
        if number in divided:
            plate([*lower, (side(0.), .5)]); plate([(side(.5), .5), *upper, (side(0.), .5)])
        else:
            plate(lower + upper)
    found = fields(model).fields
    if end == .04:
        field, = found; assert (len(field.loops), field.inside, field.proven) == (2, (), stops == (0, 40)) and len(field.cells) == 2 + len(divided)
    assert all("short_line" in codes(field) for field in found) == (stops != (0, 40))


@pytest.mark.parametrize("place, marked", [((.5, .008), {"below"}), ((.5, .012), set()), ((1.2, .5), set()),
                                           ((1.992, .5), {"below", "above", "wall"})])
def test_the_fields_at_a_short_line_are_a_doubt_and_no_others(place, marked):
    """Two plates in one surface with a wall across both, and a member that runs to a side from ``place``; a place is 10 mm.

    The planner continues the end of the member with cuts to the next lines, so that at the short side they divide the wall too."""
    model = placed(1e-2); x, y = place; end = (x, 0., 0.) if y < .1 else (0. if x < 1 else 2., y, 0.)
    plates = [outline(model, [(left, 0, 0), (left + 1, 0, 0), (left + 1, 1, 0), (left, 1, 0)]) for left in (0, 1)]
    wall = outline(model, [(0, .7, 0), (2, .7, 0), (2, .7, 1), (0, .7, 1)]); beam(model, (x, y, 0.), end)
    names = lambda field: "wall" if field.cells[0][0] == wall else "above" if max(
        point[1] for line in field.loops[0] for point in line.points) > .8 else "below"
    found = fields(model).fields; assert len(found) == 3 and len(plates) == 2
    assert {names(field) for field in found if "short_line" in codes(field)} == marked == {names(field) for field in found if not field.proven}


@pytest.mark.parametrize("members", [False, True])
@pytest.mark.parametrize("half", [.003, .025])
@pytest.mark.parametrize("bent, filled", [(False, False), (False, True), (True, False)])      # the planner refuses a filled one with arcs
def test_a_narrow_opening_is_not_taken_for_a_line_inside_the_field(half, bent, members, filled):
    """An opening 6 or 50 mm wide and 2 m long, where a place is 10 mm: opposite edges are lines of one plate, not two copies of one."""
    model = placed(1e-2); corner = model.add_points(DECK)
    deck = model.add_face([model.add_line(one, two) for one, two in zip(corner, corner[1:] + corner[:1])], surface=FLAT)
    left, right, top, low = model.add_points([(1, 1, 0), (3, 1, 0), (2, 1 + half, 0), (2, 1 - half, 0)])
    round_ = (1 + half ** 2) / (2 * half)           # the radius of the arcs
    aside = lambda x, side: model.add_point(x, 1 + side * (half - round_ + math.sqrt(round_ ** 2 - (x - 2) ** 2)), 0)
    hole = [model.add_arc(one, aside(x, side), two) if bent else model.add_line(one, two) for one, two, x, side in (
        (left, top, 1.5, 1), (top, right, 2.5, 1), (right, low, 2.5, -1), (low, left, 1.5, -1))]
    opened(model, deck, hole)
    if filled:
        model.add_face(hole, surface=FLAT)
    for edge in hole if members else ():
        model.add_member([edge])
    found = fields(model).fields; field = next(field for field in found if (deck, 0) in field.cells)
    if filled and not members:
        assert len(field.cells) == 2 or not field.proven
    elif half == .025:
        assert (len(field.loops), field.inside, field.shape, codes(field)) == (2, (), "rectangle", [])
    else:                                           # the corners in the middle of its sides are one place
        assert not field.proven and not field.inside


@pytest.mark.parametrize("members", [False, True])
@pytest.mark.parametrize("part, short", [(.02, True), (.03, False)])
def test_a_line_that_is_short_for_a_plate_of_the_next_field_is_a_doubt_here_too(part, short, members):
    """Two squares with places of 10 mm; the first is one field with a large plate, of which a place is 27 mm."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(length=1e-3, relative_length=3e-4)); rows = [0., .48, .48 + part, 1.]
    seam = model.add_points([(1, row, 0) for row in rows]); edges = [model.add_line(one, two) for one, two in zip(seam, seam[1:])]
    for x in (0, 2):
        low, high = model.add_points([(x, 0, 0), (x, 1, 0)])
        model.add_face([model.add_line(low, seam[0]), *edges, model.add_line(seam[-1], high), model.add_line(high, low)], surface=FLAT)
    outline(model, [(-9, 0, 0), (0, 0, 0), (0, 1, 0), (-9, 1, 0)])
    for edge in edges if members else ():
        model.add_member([edge])
    found = fields(model).fields; assert len(found) == (2 if members else 1)
    assert [field.proven for field in found] == [not short] * len(found) and all(("short_line" in codes(field)) == short for field in found)


@pytest.mark.parametrize("part, short", [(.02, True), (.03, False)])
@pytest.mark.parametrize("wall", [False, True])
def test_a_line_that_is_short_for_the_field_on_one_side_is_a_doubt_on_the_other_side_too(wall, part, short):
    """A member or a wall divides a square, with places of 10 mm, in two fields; the lower one goes on in a plate of which a place is 27 mm."""
    model = GeometryModel(tolerance=ag.TolerancePolicy(length=1e-3, relative_length=3e-4))
    square = outline(model, [(0, 0, 0), (1, 0, 0), (1, .5, 0), (1, 1, 0), (0, 1, 0), (0, .5, 0)])
    outline(model, [(1, 0, 0), (10, 0, 0), (10, .5, 0), (1, .5, 0)]); stops = [(x, .5, 0.) for x in (0., .48, .48 + part, 1.)]
    for one, two in zip(stops, stops[1:]):
        if wall:
            outline(model, [one, two, (two[0], .5, .3), (one[0], .5, .3)])
        else:
            beam(model, one, two)
    found = of(fields(model), square); assert sorted(len(field.cells) for field in found) == [1, 2]
    assert [("short_line" in codes(field), field.proven) for field in found] == [(short, not short)] * 2


def bow(model, one, two, by, at=.5):
    """An arc between two points that is ``by`` aside at ``at``."""
    place = [np.array(model.vertex_position(item)) for item in (one, two)]; along = place[1] - place[0]
    return model.add_arc(one, model.add_point(*(place[0] + at * along + by * np.array((0., 1., 0.)))), two)


@pytest.mark.parametrize("by, proven", [(.009, False), (.012, True), (.05, True)])
@pytest.mark.parametrize("member", [False, True])
def test_a_flat_loop_does_not_collapse_because_each_of_its_lines_is_straight(member, by, proven):
    """Two arcs that bow apart; a place is 10 mm, so that those of 9 mm are straight when judged alone."""
    model = placed(1e-2); corner = model.add_points(DECK); a, b, c = model.add_points([(1, 1, 0), (3, 1, 0), (1.4, 1, 0)])
    deck = model.add_face([model.add_line(one, two) for one, two in zip(corner, corner[1:] + corner[:1])], surface=FLAT)
    loop = [bow(model, a, b, by), bow(model, b, c, -by), model.add_line(c, a)]
    if member:
        model.add_member(loop)
    else:
        opened(model, deck, loop)
    found = fields(model).fields; assert len(found) == 1 + member and [field.proven for field in found] == [proven] * len(found)
    for field in found:
        assert proven or codes(field) == ["straight_side"]
        inner = np.array([point for line in field.loops[-1] for point in line.points[:-1]])[:, :2]; turned = np.roll(inner, -1, axis=0)
        assert abs(np.sum(inner[:, 0] * turned[:, 1] - inner[:, 1] * turned[:, 0])) / 2 > by      # about 2.4 times ``by``


@pytest.mark.parametrize("gap, proven", [(.0095, False), (.012, True), (.06, True)])
def test_a_narrow_strip_beside_an_opening_stays(gap, proven):
    """An opening bows towards the side of the plate; the side, and the arc for itself, are straight."""
    model = placed(1e-2); corner = model.add_points(DECK); a, b, c, d = model.add_points([(1, gap, 0), (3, gap, 0), (3, 1, 0), (1, 1, 0)])
    deck = model.add_face([model.add_line(one, two) for one, two in zip(corner, corner[1:] + corner[:1])], surface=FLAT)
    opened(model, deck, [bow(model, a, b, -.009), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)])
    field, = fields(model).fields; assert (len(field.loops), field.proven, codes(field)) == (2, proven, [] if proven else ["straight_side"])


@pytest.mark.parametrize("size, turn", [(.4, .5), (3., .02), (3., 1.5)])
def test_a_nearly_straight_line_with_a_corner_at_any_angle_is_straight(size, turn):
    """Lines that only meet in a corner are not near each other."""
    model = placed(1e-4); a, b, c = model.add_points([(0, 0, 0), (size, 0, 0), (size * math.cos(turn), size * math.sin(turn), 0)])
    model.add_face([bow(model, a, b, -5e-5), model.add_line(b, c), model.add_line(c, a)], surface=FLAT)
    field, = fields(model).fields; assert (field.shape, field.proven, codes(field)) == ("triangle", True, [])


@pytest.mark.parametrize("back, proven", [(-.003, False), (.06, True)])
def test_a_line_that_comes_back_to_a_nearly_straight_one_from_their_corner(back, proven):
    """The bow of the arc leaves room for a neighbour that a straight line in its place would cross; a place is 10 mm."""
    model = placed(1e-2); a, b, c, d = model.add_points([(0, 0, 0), (2, 0, 0), (2, .4, 0), (.8, .2, 0)])
    way = ((.8, .2, 0), (.75, .05, 0), (.65, back, 0), (.25, .03, 0), (0, 0, 0))
    side = model.add_curve(d, a, NurbsCurve(1, (0, 0, .25, .5, .75, 1, 1), way))
    model.add_face([bow(model, a, b, -.009), model.add_line(b, c), model.add_line(c, d), side], surface=FLAT)
    field, = fields(model).fields; assert (field.proven, codes(field)) == (proven, [] if proven else ["straight_side"])


def test_many_straight_splines_round_a_plate_are_compared_with_their_neighbours_only(monkeypatch):
    import anygeometry.plate_fields as module
    model = GeometryModel(); stops = np.linspace(0., 4., 49); corner = model.add_points([(x, 0, 0) for x in stops] + [(4, 2, 0), (0, 2, 0)])
    thirds = lambda one, two: model.add_points([((2 * one + two) / 3, 0, 0), ((one + 2 * two) / 3, 0, 0)])
    edges = [model.add_spline(one, thirds(*ends), two) for one, two, *ends in zip(corner, corner[1:49], stops, stops[1:])]
    model.add_face([*edges, *(model.add_line(one, two) for one, two in zip(corner[48:], corner[49:] + corner[:1]))], surface=FLAT)
    calls, real = [], module._near; monkeypatch.setattr(module, "_near", lambda *args: calls.append(1) or real(*args))
    field, = fields(model).fields; assert (field.shape, field.proven) == ("rectangle", True) and 0 < len(calls) <= 2 * 48
