"""A straight member on a sheet WITHOUT a NURBS face: no crossing is left out of a complete answer (decision 243).

Before the change the faces straight-line clipping cannot take (curved trim, ruled, warped, cylinder) were refused
and the refusal dropped when another face gave a component. The guard cases are the ones the edge x face curve
route answers wrongly on its own (a member lying in a face, a touch, a shallow dip), so they must not be certified.
"""
import pytest

from anygeometry import GeometryModel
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
