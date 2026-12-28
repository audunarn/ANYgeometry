"""The end of a member on a curved face is a contact by the tolerance of the pair, as it is on a plate."""
import math

import numpy as np
import pytest

from anygeometry import (Cone, Cylinder, GeometryModel, IntersectionBatchPolicy, OrientedEdge, apply_intersections,
                         plan_intersections)


def _patch(model, r0, r1, shift):
    at = lambda a, z: tuple(shift + np.array(((r0 + (r1 - r0) * z) * math.cos(a), (r0 + (r1 - r0) * z) * math.sin(a), z)))
    half = math.pi / 4
    p = model.add_points([at(0, 0), at(2 * half, 0), at(2 * half, 1), at(0, 1), at(half, 0), at(half, 1)])
    frame = (tuple(shift), (0., 0., 1.), (1., 0., 0.))
    surface = Cylinder(*frame, r0, 1., 0., 2 * half) if r0 == r1 else Cone(*frame, r0, r1, 1., 0., 2 * half)
    return model.add_face_from_loop([
        OrientedEdge(model.add_arc(p[0], p[4], p[1]), True), OrientedEdge(model.add_line(p[1], p[2]), True),
        OrientedEdge(model.add_arc(p[3], p[5], p[2]), False), OrientedEdge(model.add_line(p[0], p[3]), False)],
        surface=surface)


def _model(kind, gap, distance=0., angle=.7, arc=False, through=0.):
    """A member from 3 m outside radially in to ``gap`` outside the wall (or ``through`` metres past it)."""
    model = GeometryModel()
    shift = distance * np.array((.48, .6, .64))
    out = np.array((math.cos(angle), math.sin(angle), 0.))
    if kind == "plate":
        side = np.array((-math.sin(angle), math.cos(angle), 0.))
        model.add_plate(model.add_points([tuple(shift + 2 * out + x * side + z * np.array((0., 0., 1.)))
                                          for x, z in ((-1, 0), (1, 0), (1, 1), (-1, 1))]))
        normal, wall = out, 2.
    else:
        slope = 0. if kind == "pipe" else -.5
        _patch(model, 2., 2. + slope, shift)
        wall, normal = 2. + slope / 2, np.array((out[0], out[1], -slope)) / math.hypot(1., slope)
    foot = shift + wall * out + (0., 0., .5)
    end, start = foot + (gap - through) * normal, foot + 3. * out
    if arc:
        middle = (start + end) / 2 + (0., 0., .1)
        ids = model.add_points([tuple(start), tuple(middle), tuple(end)])
        edge = model.add_arc(*ids)
    else:
        edge = model.add_line(*model.add_points([tuple(start), tuple(end)]))
    model.add_member([edge])
    return model


def _plan(model):
    return plan_intersections(model, [model.handle("face", 1), model.handle("member", 1)], policy=IntersectionBatchPolicy())


KINDS = pytest.mark.parametrize("kind", ["pipe", "cone", "plate"])


@KINDS
@pytest.mark.parametrize("arc", [False, True])
@pytest.mark.parametrize("gap", [0., 1e-13, -1e-13, 1e-11, 5e-10])
def test_an_end_within_the_tolerance_is_one_contact(kind, arc, gap):
    plan = _plan(_model(kind, gap, arc=arc))
    contact, = plan.contacts
    (_edge, parameter), = contact.member_parameters
    assert parameter == pytest.approx(1., abs=1e-9)


@KINDS
@pytest.mark.parametrize("arc", [False, True])
@pytest.mark.parametrize("gap", [3e-9, 1e-6])
def test_an_end_clear_of_the_tolerance_is_none(kind, arc, gap):
    assert not _plan(_model(kind, gap, arc=arc)).contacts


@KINDS
@pytest.mark.parametrize("arc", [False, True])
@pytest.mark.parametrize("distance", [10., 100., 300., 1000.])
def test_an_end_on_the_face_far_from_the_origin(kind, arc, distance):
    for angle in np.linspace(.2, 1.4, 7):
        assert len(_plan(_model(kind, 0., distance, angle, arc)).contacts) == 1


@KINDS
@pytest.mark.parametrize("distance", [0., 1000.])
def test_a_member_through_the_wall_has_one_contact(kind, distance):
    for through in (1e-10, 5e-10, 2e-9, 1e-3, .5):               # the end beside a crossing is not a second contact
        assert len(_plan(_model(kind, 0., distance, through=through)).contacts) == 1


@pytest.mark.parametrize("kind", ["pipe", "cone"])
def test_the_plan_can_be_applied(kind):
    model = _model(kind, 1e-11, 1000.)
    apply_intersections(model, _plan(model), policy=IntersectionBatchPolicy())
    assert len(model.members) == 1
