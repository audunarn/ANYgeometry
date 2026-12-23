"""A straight member on a sheet WITHOUT a NURBS face: no crossing is left out of a complete answer (decision 243).

Before the change the faces straight-line clipping cannot take (curved trim, ruled, warped, cylinder) were refused
and the refusal dropped when another face gave a component. They are now answered from the stored numbers, and
what cannot be proved (a member running in a ruled face, a touch, a dip shallower than 16 tolerances) stays
visible. The sampled edge x face query answers those cases wrongly on its own.
"""
from dataclasses import replace
from math import cos, pi, sin

import pytest

from anygeometry import GeometryModel
from anygeometry.entities import OrientedEdge
from anygeometry.intersections import apply_imprint, plan_imprint, query_intersection
from anygeometry.structural import SheetTopologyPolicy
from anygeometry.surfaces import Cylinder, Plane, RuledSurface


def _quad(model, points, surface=None):
    vertices = [model.add_point(*point) for point in points]
    edges = [model.add_line(vertices[i], vertices[(i + 1) % 4]) for i in range(4)]
    return model.add_face(edges) if surface is None else model.add_face(edges, surface=surface)


def _plate(model):
    return _quad(model, ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), Plane((0, 0, 1), (1, 0, 0), (0, 1, 0)))


def _upright_plate(model, x):
    return _quad(model, ((x, 0, -.5), (x, 1, -.5), (x, 1, .6), (x, 0, .6)), Plane((x, 0, -.5), (0, 1, 0), (0, 0, 1)))


def _rounded(model):
    a, b, c, d = (model.add_point(x, y, 0) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)))
    edges = [model.add_line(a, b), model.add_arc(b, model.add_point(1.2, .5, 0), c),
             model.add_line(c, d), model.add_line(d, a)]
    return model.add_face(edges, surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))


def _ruled(model):
    points = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))
    return _quad(model, points, RuledSurface((points[0], points[1]), (points[3], points[2])))


def _warped(model):
    return _quad(model, ((0, 0, -.1), (1, 0, .1), (1, 1, -.1), (0, 1, .1)))


def _cylinder(model):
    """A quarter pipe of radius 1 about an axis along y through (0.5, *, -0.8); its top is at z = 0.2."""
    half = .7071067811865476
    surface = Cylinder((.5, 0, -.8), (0, 1, 0), (-half, 0, half), 1.0, 1.0, 0.0, 1.5707963267948966)
    a, b, c, d, ab, dc = (model.add_point(*map(float, surface.evaluate(u, v)))
                          for u, v in ((0, 0), (1, 0), (1, 1), (0, 1), (.5, 0), (.5, 1)))
    return model.add_face([model.add_arc(a, ab, b), model.add_line(b, c), model.add_arc(c, dc, d),
                           model.add_line(d, a)], surface=surface)


def _model(builders, ends):
    model = GeometryModel()
    faces = [build(model) for build in builders]
    sheet = model.add_sheet(faces, policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
    start, end = (model.add_point(*point) for point in ends)
    member = model.add_member([model.add_line(start, end)])
    return model, member, sheet


THROUGH = ((.4, .4, -.5), (.4, .4, 1.5))
CROSSINGS = {_rounded: 0.0, _ruled: 0.0, _warped: -0.004, _cylinder: 0.194987}


@pytest.mark.parametrize("second", CROSSINGS, ids=lambda build: build.__name__)
def test_both_crossings_are_answered(second):
    model, member, sheet = _model((_plate, second), THROUGH)
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified
    assert sorted(round(float(c.witnesses[0][2]), 6) for c in result.components) == [CROSSINGS[second], 1.0]


@pytest.mark.parametrize("second", CROSSINGS, ids=lambda build: build.__name__)
def test_connecting_attaches_both_crossings(second):
    model, member, sheet = _model((_plate, second), THROUGH)
    plan = plan_imprint(model, model.handle("member", member), model.handle("sheet", sheet), policy="connect")
    apply_imprint(model, plan, policy="connect")
    assert len(model.attachments) == 2


def _z(result):
    return sorted(round(float(c.witnesses[0][2]), 6) for c in result.components)


# The arc of the rounded plate has its centre at (0.475, 0.5) and radius 0.725.
def _beside_the_arc(y, inset):
    x = .475 + (.725 ** 2 - (y - .5) ** 2) ** .5 - inset
    return ((x, y, -.5), (x, y, 1.5))


@pytest.mark.parametrize("y", (.5, .53125, .45, .3, .07))
@pytest.mark.parametrize("inset", (3e-4, 1e-6, -1e-6, -3e-4))
def test_a_crossing_beside_a_curved_edge_is_on_the_right_side_of_it(y, inset):
    """Between the arc and a 16-piece polygon of it: the sampled route calls these crossings clear."""
    model, member, sheet = _model((_rounded,), _beside_the_arc(y, inset))
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified
    assert _z(result) == ([0.0] if inset > 0 else [])


@pytest.mark.parametrize("radius, inside", ((.2 - 1e-5, False), (.2 + 1e-5, True)))
def test_a_round_hole_is_cut_out_to_its_true_rim(radius, inside):
    def holed(model):
        face = _rounded(model)
        ring = [model.add_point(.5 + .2 * cos(a), .5 + .2 * sin(a), 0) for a in (0, pi / 2, pi, 3 * pi / 2)]
        arcs = [model.add_arc(ring[i], model.add_point(.5 + .2 * cos((2 * i + 1) * pi / 4),
                                                       .5 + .2 * sin((2 * i + 1) * pi / 4), 0),
                              ring[(i + 1) % 4]) for i in range(4)]
        loop = tuple(OrientedEdge(edge, True) for edge in arcs)
        model._put_entity("face", replace(model.faces[face], holes=(loop,)))
        return face

    angle = .3
    at = (.5 + radius * cos(angle), .5 + radius * sin(angle))
    model, member, sheet = _model((holed,), ((*at, -.5), (*at, .5)))
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified and len(result.components) == int(inside)


def _spline_edged(model):
    a, b, c, d = (model.add_point(x, y, 0) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)))
    controls = [model.add_point(1.4, .25, 0), model.add_point(1.4, .75, 0)]
    edges = [model.add_line(a, b), model.add_spline(b, controls, c), model.add_line(c, d), model.add_line(d, a)]
    return model.add_face(edges, surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))


@pytest.mark.parametrize("inset", (1e-5, -1e-5))
def test_a_crossing_beside_a_spline_edge(inset):
    x = 1.0 + .4 * 3 * .25  - inset          # the cubic's x at t = 0.5 is 1 + 0.4 * 3/4
    model, member, sheet = _model((_spline_edged,), ((x, .5, -.5), (x, .5, .5)))
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified and len(result.components) == int(inset > 0)


def test_a_member_in_a_rounded_plate_keeps_the_crossing_of_the_other_plate():
    model, member, sheet = _model((_rounded, lambda m: _upright_plate(m, .5)), ((-.5, .4, 0.0), (1.5, .4, 0.0)))
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified and result.kind.value == "overlap_curve"
    ranges = [c.first_parameter_range for c in result.components if c.first_parameter_range is not None]
    right = .475 + (.725 ** 2 - .1 ** 2) ** .5
    assert [(round(r.lower, 6), round(r.upper, 6)) for r in ranges] == [(.25, round((right + .5) / 2, 6))]
    points = [c for c in result.components if c.first_parameter_range is None]
    assert [round(float(c.witnesses[0][0]), 6) for c in points] == [.5]


def test_connecting_a_member_that_lies_in_a_rounded_plate_and_crosses_another():
    model, member, sheet = _model((_rounded, lambda m: _upright_plate(m, .5)), ((-.5, .4, 0.0), (1.5, .4, 0.0)))
    plan = plan_imprint(model, model.handle("member", member), model.handle("sheet", sheet), policy="connect")
    apply_imprint(model, plan, policy="connect")
    assert len(model.attachments) == 3          # as on main: the crossing and the two stretches in the plate


@pytest.mark.parametrize("ends, expected", (
    (((-.5, 0.0, 0.0), (1.5, 0.0, 0.0)), [(.25, .75)]),     # along a straight side
    (((-.5, -.1, 0.0), (1.5, -.1, 0.0)), []),               # beside the plate, in its plane
))
def test_members_in_the_plane_of_a_rounded_plate(ends, expected):
    model, member, sheet = _model((_rounded,), ends)
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified
    assert [(round(c.first_parameter_range.lower, 6), round(c.first_parameter_range.upper, 6))
            for c in result.components] == expected


def test_a_member_touching_the_arc_from_outside_reports_the_touch():
    model, member, sheet = _model((_rounded,), ((1.2, -.5, 0.0), (1.2, 1.5, 0.0)))
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified and [tuple(round(float(v), 4) for v in c.witnesses[0]) for c in result.components] == [
        (1.2, .5, 0.0)]


def _twisted(model):
    return _quad(model, ((0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)))


@pytest.mark.parametrize("ends", (
    ((-.5, 0.0, 0.0), (1.5, 0.0, 0.0)),                 # along an edge
    ((.5, -.5, -.25), (.5, 1.5, .75)),                  # along a ruling
    ((.5, -.5, -.25 + 1e-9), (.5, 1.5, .75 + 1e-9)),    # a nanometre off a ruling
), ids=("edge", "ruling", "beside_a_ruling"))
def test_a_member_running_in_a_twisted_face_stays_visible(ends):
    model, member, sheet = _model((lambda m: _upright_plate(m, .5), _twisted), ends)
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert not result.classified


def test_two_crossings_of_a_twisted_face_are_both_answered():
    # z = x * y on this patch. The first line, z = x - 0.5 along x = y, never reaches it.
    model, member, sheet = _model((_twisted,), ((-.5, -.5, -1.0), (1.5, 1.5, 1.0)))
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified
    assert not result.components
    model, member, sheet = _model((_twisted,), ((.1, .1, -.06), (.9, .9, .74)))
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified
    assert sorted(round(float(c.witnesses[0][0]), 6) for c in result.components) == [.2, .8]


def test_a_member_along_a_ruling_of_a_cylinder_covers_the_face():
    model, member, sheet = _model((_cylinder, lambda m: _upright_plate(m, 1.1)), ((.5, -.5, .2), (.5, 1.5, .2)))
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.classified
    (lying,) = [c for c in result.components if c.first_parameter_range is not None]
    assert (round(lying.first_parameter_range.lower, 6), round(lying.first_parameter_range.upper, 6)) == (.25, .75)


GUARDS = {
    "lies_in_a_flat_ruled_face": (_ruled, 1.25, ((-.5, .4, 0.0), (1.5, .4, 0.0))),
    "touches_the_cylinder": (_cylinder, 1.1, ((.013, .4, .2), (1.261, .4, .2))),
    "dips_a_tenth_of_a_micrometre": (_cylinder, 1.1, ((.013, .4, .2 - 1e-7), (1.261, .4, .2 - 1e-7))),
}


@pytest.mark.parametrize("case", GUARDS)
def test_what_the_curve_route_cannot_settle_stays_visible(case):
    build, x, ends = GUARDS[case]
    model, member, sheet = _model((lambda m: _upright_plate(m, x), build), ends)
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.certificate is None or not result.certificate.complete
    assert not result.classified
