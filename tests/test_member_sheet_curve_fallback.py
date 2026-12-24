"""A straight member on a sheet WITHOUT a NURBS face: no crossing is left out of a complete answer (decision 243).

Before the change the faces straight-line clipping cannot take (curved trim, ruled, warped, cylinder) were refused
and the refusal dropped when another face gave a component. They are now answered from the stored numbers, and
what cannot be proved (a member running in a ruled face, a touch, a dip shallower than 16 tolerances) stays
visible. The sampled edge x face query answers those cases wrongly on its own.
"""
from dataclasses import replace
from math import cos, pi, sin, sqrt

import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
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


# --- distances, not slack along the member ----------------------------------------------------------------------

def _twisted(model):
    return _quad(model, ((0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)))


SKEW = ((0, 0, 0), (1, 0, 0), (1.5, 1, 1), (0, 1, 0))


def _skew(model):
    return _quad(model, SKEW)


def _skew_frame(u, v):
    """Point, unit normal and unit v-tangent of the skew patch."""
    p00, p10, p11, p01 = (np.asarray(point, float) for point in SKEW)
    b, c, d = p10 - p00, p01 - p00, p11 - p10 - p01 + p00
    normal = np.cross(b + v * d, c + u * d)
    return (p00 + u * b + v * c + u * v * d, normal / np.linalg.norm(normal),
            (c + u * d) / np.linalg.norm(c + u * d))


def _one_face(build, ends):
    model, member, sheet = _model((build,), ends)
    return query_intersection(model, model.handle("member", member), model.handle("sheet", sheet))


def _nothing(result):
    assert result.classified and result.certificate.complete and not result.components, (
        result.kind, result.diagnostics, [item.witnesses for item in result.components])


@pytest.mark.parametrize("sine, gap", ((1.5e-6, 5e-4), (1e-5, 5e-5), (1e-4, 5e-6)))
def test_a_shallow_member_beside_a_plate_does_not_touch_it(sine, gap):
    beside = .475 + sqrt(.725 ** 2 - .2 ** 2) + gap                  # the arc's x at y = 0.3, and past it
    _nothing(_one_face(_rounded, ((beside, -.7, -sine), (beside, 1.3, sine))))


def test_a_shallow_member_beside_a_cylinder_does_not_touch_it():
    direction = np.asarray((1.0, 0, 2e-3)) / np.linalg.norm((1.0, 0, 2e-3))
    middle = np.asarray((.5, 1 + 5e-7, .2))
    _nothing(_one_face(_cylinder, (tuple(middle - .05 * direction), tuple(middle + .05 * direction))))


def test_a_shallow_member_beside_a_twisted_face_does_not_touch_it():
    point, normal, tangent = _skew_frame(1 + 2e-7, .5)
    direction = tangent + 2e-3 * normal
    direction /= np.linalg.norm(direction)
    _nothing(_one_face(_skew, (tuple(point - .2 * direction), tuple(point + .2 * direction))))


@pytest.mark.parametrize("gap", (5e-7, 2e-6))
def test_a_member_stopping_short_of_a_twisted_face_does_not_reach_it(gap):
    point, normal, _tangent = _skew_frame(.5, .5)
    _nothing(_one_face(_skew, (tuple(point + .3 * normal), tuple(point + gap * normal))))


def test_a_member_stopping_short_of_a_cylinder_does_not_reach_it():
    _nothing(_one_face(_cylinder, ((.5, .4, .5), (.5, .4, .2 + 1.2e-8))))


@pytest.mark.parametrize("sine", (.4, .05, 2e-3))
def test_a_member_ending_on_a_cylinder_at_a_slant_reaches_it(sine):
    direction = np.asarray((1.0, 0, -sine)) / np.linalg.norm((1.0, 0, -sine))
    end = np.asarray((.5, .4, .2)) - direction * (.9e-9 / abs(direction[2]))       # 0.9 tolerances above the wall
    result = _one_face(_cylinder, (tuple(end - .05 * direction), tuple(end)))
    assert result.classified and len(result.components) == 1, (result.kind, result.diagnostics)


# --- boundaries the flat chart can take -------------------------------------------------------------------------

@pytest.mark.parametrize("height", (5e-6, -5e-6, 1e-6))
def test_a_tilted_rim_arc_is_not_taken_for_a_circle_about_the_axis(height):
    def tilted(model):
        half = .7071067811865476
        surface = Cylinder((.5, 0, -.8), (0, 1, 0), (-half, 0, half), 1.0, 1.0, 0.0, 1.5707963267948966)
        points = [list(map(float, surface.evaluate(u, v)))
                  for u, v in ((0, 0), (1, 0), (1, 1), (0, 1), (.5, 0), (.5, 1))]
        points[4][1] += height                                       # still on the cylinder, off the parallel
        a, b, c, d, ab, dc = (model.add_point(*point) for point in points)
        return model.add_face([model.add_arc(a, ab, b), model.add_line(b, c), model.add_arc(c, dc, d),
                               model.add_line(d, a)], surface=surface)

    result = _one_face(tilted, ((.5, height / 2, .5), (.5, height / 2, 0)))
    assert not result.classified, (result.kind, [item.witnesses for item in result.components])


@pytest.mark.parametrize("delta", (8e-10, 0.0))
def test_an_elliptic_edge_that_misses_its_vertex_leaves_no_gap(delta):
    side = .1

    def plate(model):
        a, b, c, d = (model.add_point(x, y, 0) for x, y in ((0, 0), (side, 0), (side - delta, side), (0, side)))
        curve = EllipticArc((side, .5 * side, 0), (.3 * side, 0, 0), (0, .5 * side, 0), -pi / 2, pi)
        edges = [model.add_line(a, b), model.add_curve(b, c, curve), model.add_line(c, d), model.add_line(d, a)]
        return model.add_face(edges, surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))

    angle = .7390851332151607                                        # the first ray of the parity test
    gap = np.asarray((side - (delta / 2 if delta else 4e-10), side))
    inside = gap - .04 * np.asarray((cos(angle), sin(angle)))
    result = _one_face(plate, ((*inside, -.5), (*inside, .5)))
    assert result.classified and len(result.components) == 1, (result.kind, result.diagnostics)


def test_a_very_shallow_member_ending_on_a_twisted_face_is_not_lost():
    point, normal, tangent = _skew_frame(.5, .5)
    sine = 1e-5
    direction = tangent - sine * normal
    direction /= np.linalg.norm(direction)
    end = point - direction * (.3e-9 / sine)                         # 0.3 tolerances above the surface
    result = _one_face(_skew, (tuple(end - .3 * direction), tuple(end)))
    assert result.components or not result.classified, (result.kind, result.diagnostics)


def test_the_witness_of_a_contact_at_a_side_of_a_twisted_face_is_on_the_face():
    point, normal, _tangent = _skew_frame(1, .5)
    out = np.asarray((1.0, 0, 0)) - normal * normal[0]               # in the surface, away across the side u = 1
    out /= np.linalg.norm(out)
    aim = point + 3e-9 * out
    direction = -out + .05 * normal
    direction /= np.linalg.norm(direction)
    result = _one_face(_skew, (tuple(aim - .3 * direction), tuple(aim + .3 * direction)))
    assert result.classified and len(result.components) == 1, (result.kind, result.diagnostics)
    witness = np.asarray(result.components[0].witnesses[0])
    assert float((witness - point) @ out) <= 2.0e-9 and abs(float((witness - point) @ normal)) <= 2.0e-9


# --- a member on a twisted face, and members through its edges --------------------------------------------------

def _on_ruling(u_first, u_last, v, lift):
    """Ends of a member along the ruling ``v`` of the face z = x*y, lifted along the normal at its middle."""
    normal = np.asarray((-v, -.5 * (u_first + u_last), 1.0))
    normal *= lift / np.linalg.norm(normal)
    return tuple(tuple(np.asarray((u, v, u * v)) + normal) for u in (u_first, u_last))


@pytest.mark.parametrize("ends", ((.2, .8, .3, 1e-13), (.2, .8, .3, 5e-10), (0.0, .6, .3, 1e-13),
                                  (.4, 1.0, .7, 1e-15)), ids=("lift", "half_tolerance", "to_a_side", "rounding"))
def test_a_member_along_a_ruling_is_not_certified_clear_of_the_face(ends):
    result = _one_face(_twisted, _on_ruling(*ends))
    assert result.components or not result.classified, (result.kind, result.diagnostics)


@pytest.mark.parametrize("inclination", (20, 25, 30, 35, 45))
def test_a_member_through_an_edge_of_a_plate_is_answered(inclination):
    angle = np.radians(inclination)
    direction = np.asarray((0.0, cos(angle), sin(angle)))
    point = np.asarray((.5, 0.0, 0.0))                               # on the straight side y = 0
    result = _one_face(_rounded, (tuple(point - .3 * direction), tuple(point + .3 * direction)))
    assert result.classified and len(result.components) == 1, (result.kind, result.diagnostics)


def test_a_member_ending_just_past_an_edge_within_tolerance_of_it_is_found():
    direction = np.asarray((0.0, -sqrt(.75), -.5))                   # down over the plate, ending on its plane
    end = np.asarray((.5, -1.5e-9, 0.0))                             # 0.75 tolerances from the edge y = 0
    result = _one_face(_rounded, (tuple(end - .3 * direction), tuple(end)))
    assert result.components or not result.classified, (result.kind, result.diagnostics)


@pytest.mark.parametrize("sagitta", (1e-4, 3e-5))
def test_a_shallow_arc_on_a_rotated_plane_is_still_taken(sagitta):
    first, second = np.asarray((.8, .36, .48)), np.asarray((-.6, .48, .64))        # orthonormal, in general position
    for shift in (0.0, .137, .291, .463, .777):
        origin = np.asarray((shift, 2 * shift, -shift))

        def plate(model):
            at = lambda u, v: tuple(origin + u * first + v * second)
            a, b, c, d = (model.add_point(*at(u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)))
            edges = [model.add_line(a, b), model.add_arc(b, model.add_point(*at(1 + sagitta, .5)), c),
                     model.add_line(c, d), model.add_line(d, a)]
            return model.add_face(edges, surface=Plane(tuple(origin), tuple(first), tuple(second)))

        middle = origin + .5 * first + .5 * second
        normal = np.cross(first, second)
        result = _one_face(plate, (tuple(middle - .3 * normal), tuple(middle + .3 * normal)))
        assert result.classified and len(result.components) == 1, (shift, result.kind, result.diagnostics)


# --- only the member itself is tested against a twisted face -----------------------------------------------------

@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("reverse", (False, True))
def test_a_member_ending_on_a_twisted_face_is_answered_from_either_end(sign, reverse):
    point = np.asarray((.3, .4, .12))                                # on z = x*y; the line meets it again further on
    direction = np.asarray((1.0, 1.0, .2)) / np.linalg.norm((1.0, 1.0, .2))
    ends = [tuple(point + sign * .3 * direction), tuple(point)]
    result = _one_face(_twisted, tuple(ends[::-1] if reverse else ends))
    assert result.classified and len(result.components) == 1, (result.kind, result.diagnostics)


@pytest.mark.parametrize("gap", (.1, 1e-3, 1e-5))
@pytest.mark.parametrize("reverse", (False, True))
def test_a_member_stopping_short_of_a_twisted_face_is_clear_from_either_end(gap, reverse):
    point = np.asarray((.3, .4, .12))
    direction = np.asarray((1.0, -1.0, .3)) / np.linalg.norm((1.0, -1.0, .3))
    ends = [tuple(point + gap * direction), tuple(point + (gap + .4) * direction)]
    _nothing(_one_face(_twisted, tuple(ends[::-1] if reverse else ends)))
