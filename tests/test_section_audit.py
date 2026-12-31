"""Strict audit of plane and NURBS faces sharing plane x NURBS section edges (generality slice B1-P4d).

The B1 bow below the deck plane (z = 3 cuts it along v = 3/4) and the deck face share the
deck-edge section curve: every pair must be certified, no generic fallback. A plane that cuts the
bow without shared section edges, a line piercing the bow and a half-shared deck edge are reported.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from anygeometry import GeometryModel, Plane
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.support_curves import PlaneNurbsCurve

DECK = Plane((0., 0., 3.), (1., 0., 0.), (0., 1., 0.))


def bow_surface():
    w = math.cos(math.pi / 4)
    bottom = [(0., 6., 0.), (5.4, 6., 0.), (5.4, 0., 0.)]
    deck = [(0., 7.5, 4.), (6., 7.5, 4.), (6., 0., 4.)]
    return NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.),
                        tuple((b, d) for b, d in zip(bottom, deck)), ((1., 1.), (w, w), (1., 1.)))


class Builder:
    def __init__(self, surface):
        self.surface, self.model, self.vertices = surface, GeometryModel(), {}

    def vertex(self, chart):
        if chart not in self.vertices:
            self.vertices[chart] = self.model.add_point(*map(float, self.surface.exact_point(*chart)))
        return self.vertices[chart]

    def segment(self, start, end):
        curve = CurveOnSurface(self.surface, NurbsCurve(1, (0., 0., 1., 1.), (start, end)))
        return self.model.add_curve(self.vertex(start), self.vertex(end), curve)

    def section(self, curve, start, end):
        return self.model.add_curve(self.vertex(start), self.vertex(end), curve)


def deck_edge(surface):
    curve = PlaneNurbsCurve.from_plane(DECK, surface, 0)
    return curve if round(float(curve.chart(0.)[0])) == 1 else curve.subcurve(1., 0.)


def bow_and_deck():
    surface = bow_surface()
    build = Builder(surface)
    edges = [build.segment((0., 0.), (1., 0.)), build.segment((1., 0.), (1., .75)),
             build.section(deck_edge(surface), (1., .75), (0., .75)), build.segment((0., .75), (0., 0.))]
    model = build.model
    bow = model.add_face(edges, surface=surface)
    a, b = build.vertex((1., .75)), build.vertex((0., .75))
    centre = model.add_point(0., 0., 3.)
    deck = model.add_face([edges[2], model.add_line(b, centre), model.add_line(centre, a)], surface=DECK)
    return model, bow, deck


def reasons(report):
    return sorted({value for issue in report.issues for key, value in issue.details if key == "reason"})


def test_the_bow_and_the_deck_audit_clean():
    model, _bow, _deck = bow_and_deck()
    report = model.strict_audit()
    assert report.clean, [(issue.code, issue.details) for issue in report.issues]


def test_a_plane_face_cutting_the_bow_without_shared_edges_is_reported():
    model, _bow, _deck = bow_and_deck()
    level = Plane((0., 0., 2.), (1., 0., 0.), (0., 1., 0.))
    corners = [model.add_point(x, y, 2.) for x, y in ((1., 1.), (7., 1.), (7., 9.), (1., 9.))]
    model.add_face([model.add_line(corners[i], corners[(i + 1) % 4]) for i in range(4)], surface=level)
    report = model.strict_audit()
    assert not report.clean and '"plane_nurbs_faces_not_certified"' in reasons(report)


def test_a_line_piercing_the_bow_is_reported():
    model, _bow, _deck = bow_and_deck()
    a, b = model.add_point(3., -1., 1.5), model.add_point(3., 10., 1.5)
    model.add_line(a, b)
    report = model.strict_audit()
    assert not report.clean


def half_shared(surface):
    build = Builder(surface)
    full = deck_edge(surface)
    first, second = full.subcurve(0., .5), full.subcurve(.5, 1.)
    middle = tuple(float(value) for value in first.chart(1.))
    edges = [build.segment((0., 0.), (1., 0.)), build.segment((1., 0.), (1., .75)),
             build.section(first, (1., .75), middle), build.section(second, middle, (0., .75)),
             build.segment((0., .75), (0., 0.))]
    build.model.add_face(edges, surface=surface)
    return build, edges, middle


def test_a_half_shared_deck_edge_with_the_rest_outside_the_deck_audits_clean():
    # the deck face covers the first half of the deck edge; the second half lies beyond the deck face's
    # line from the middle to the centreline: their exact intersection is the shared half (B1-P5b; the
    # earlier rule refused any uncovered part of the section)
    build, edges, middle = half_shared(bow_surface())
    model = build.model
    a, m = build.vertex((1., .75)), build.vertex(middle)
    centre = model.add_point(model.vertices[m].position[0], 0., 3.)
    model.add_face([edges[2], model.add_line(m, centre), model.add_line(centre, a)], surface=DECK)
    report = model.strict_audit()
    assert report.clean, reasons(report)


def test_a_deck_spreading_over_the_unshared_half_is_reported():
    # the deck face's boundary bulges out past the hull: the unshared half of the deck edge lies inside it
    build, edges, middle = half_shared(bow_surface())
    model = build.model
    a, m, end = build.vertex((1., .75)), build.vertex(middle), build.vertex((0., .75))
    outside, origin = model.add_point(0., 9., 3.), model.add_point(0., 0., 3.)
    model.add_face([edges[2], model.add_line(m, outside), model.add_line(outside, end),
                    model.add_line(end, origin), model.add_line(origin, a)], surface=DECK)
    report = model.strict_audit()
    assert not report.clean and '"plane_nurbs_faces_not_certified"' in reasons(report)


# ------------------------------------------------------------------ review B1-P4d round 1


def bernstein(power):
    """Bernstein coefficients (degree len - 1) of a polynomial in u with power coefficients (low first)."""
    n = len(power) - 1
    return [sum(math.comb(j, i) / math.comb(n, i) * power[i] for i in range(j + 1)) for j in range(n + 1)]


def chart_face(model, surface, corners):
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    vertices = [model.add_point(*map(float, surface.exact_point(*c))) for c in corners]
    edges = [model.add_curve(vertices[i], vertices[(i + 1) % len(corners)],
                             CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (corners[i], corners[(i + 1) % len(corners)]))))
             for i in range(len(corners))]
    return model.add_face(edges, surface=surface)


def test_two_pieces_of_a_self_crossing_section_are_not_cleared():
    # S(u, v) = (9 t^2/8 - 1/32, 33 t^3/32 - 9 t/128, v), t = u - 1/2: the section v = 1/2 crosses itself
    t = np.polynomial.polynomial
    shift = [-.5, 1.]
    x = t.polyadd(t.polymul(t.polypow(shift, 2), [9 / 8]), [-1 / 32])
    y = t.polysub(t.polymul(t.polypow(shift, 3), [33 / 32]), t.polymul(shift, [9 / 128]))
    xs, ys = bernstein(list(x) + [0.] * (4 - len(x))), bernstein(list(y))
    surface = NurbsSurface(3, 1, (0.,) * 4 + (1.,) * 4, (0., 0., 1., 1.),
                           tuple(((xi, yi, 0.), (xi, yi, 1.)) for xi, yi in zip(xs, ys)))
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    model = GeometryModel()
    for lo, hi in ((7 / 32, 9 / 32), (23 / 32, 25 / 32)):
        piece = curve.subcurve(lo, hi)
        model.add_curve(model.add_point(*piece.evaluate(0.)), model.add_point(*piece.evaluate(1.)), piece)
    assert not model.strict_audit().clean


def test_a_plane_face_within_tolerance_of_a_bowl_is_reported():
    from anygeometry import TolerancePolicy
    b = bernstein([1., -4., 4.])                                      # (2u - 1)^2
    xs = bernstein([0., 1., 0.])
    surface = NurbsSurface(2, 2, (0., 0., 0., 1., 1., 1.), (0., 0., 0., 1., 1., 1.),
                           tuple(tuple((xs[i], xs[j], b[i] + b[j]) for j in range(3)) for i in range(3)))
    model = GeometryModel(tolerance=TolerancePolicy(length=1e-4))
    chart_face(model, surface, [(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
    level = Plane((0., 0., -5e-5), (1., 0., 0.), (0., 1., 0.))
    corners = [model.add_point(x, y, -5e-5) for x, y in ((-1., -1.), (2., -1.), (2., 2.), (-1., 2.))]
    model.add_face([model.add_line(corners[i], corners[(i + 1) % 4]) for i in range(4)], surface=level)
    assert not model.strict_audit().clean


def test_vertices_use_the_surface_residual_tolerance():
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                           (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 1.), (1., 1., 1.))))
    model = GeometryModel()
    chart_face(model, surface, [(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
    model.add_point(.5, .5, .5 + 5e-9)                                  # 3.5e-9 from the face: below 1e-8
    assert not model.strict_audit().clean


def test_section_work_follows_the_qualification_budget_and_is_reported():
    from anygeometry.predicates import IntersectionQualificationPolicy
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                           (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 1.), (1., 1., 1.))))
    model = GeometryModel()
    chart_face(model, surface, [(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
    model.add_point(.5, .5, .6)                                         # needs a few boxes to clear
    tight = model.strict_audit(qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1,
                                                                             max_subdivision_depth=1))
    assert not tight.clean
    loose = model.strict_audit()
    assert loose.clean and loose.metrics.boxes_examined > 0


# ------------------------------------------------------------------ review B1-P4d round 2 (strict contract, owner option a)


def folded_surface():
    t = np.polynomial.polynomial
    shift = [-.5, 1.]
    x = t.polyadd(t.polymul(t.polypow(shift, 2), [9 / 8]), [-1 / 32])
    y = t.polysub(t.polymul(t.polypow(shift, 3), [33 / 32]), t.polymul(shift, [9 / 128]))
    xs, ys = bernstein(list(x) + [0.] * (4 - len(x))), bernstein(list(y))
    return NurbsSurface(3, 1, (0.,) * 4 + (1.,) * 4, (0., 0., 1., 1.),
                        tuple(((xi, yi, 0.), (xi, yi, 1.)) for xi, yi in zip(xs, ys)))


def add_chart_segment(model, surface, start, end):
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    a = model.add_point(*map(float, surface.exact_point(*start)))
    b = model.add_point(*map(float, surface.exact_point(*end)))
    return model.add_curve(a, b, CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (start, end))))


def test_a_section_crossing_a_chart_segment_on_a_folded_surface_is_reported():
    surface = folded_surface()
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    model = GeometryModel()
    piece = curve.subcurve(7 / 32, 9 / 32)
    model.add_curve(model.add_point(*piece.evaluate(0.)), model.add_point(*piece.evaluate(1.)), piece)
    add_chart_segment(model, surface, (23 / 32, .5), (25 / 32, .5))
    assert not model.strict_audit().clean


def test_a_chart_segment_within_tolerance_of_a_section_is_reported():
    from anygeometry import TolerancePolicy
    # S(u, v) = (u, v, v - 1/2 + u - u^2): z = 0 is v = 1/2 - u + u^2 (lowest 1/4 at u = 1/2)
    zs = bernstein([0., 1., -1.])
    surface = NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.),
                           tuple(((bernstein([0., 1., 0.])[i], 0., zs[i] - .5), (bernstein([0., 1., 0.])[i], 1., zs[i] + .5))
                                 for i in range(3)))
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    model = GeometryModel(tolerance=TolerancePolicy(length=1e-4))
    model.add_curve(model.add_point(*curve.evaluate(0.)), model.add_point(*curve.evaluate(1.)), curve)
    add_chart_segment(model, surface, (0., .25 - 5e-5), (1., .25 - 5e-5))
    assert not model.strict_audit().clean


def test_a_remote_near_contact_of_a_pair_sharing_a_vertex_is_reported():
    from anygeometry import TolerancePolicy
    # C(u) = (u, u ((u - 1/2)^2 + 2^-14), 1/2) and the line (u, 0, 1/2) share (0, 0, 1/2); 3e-5 apart at u = 1/2
    t = np.polynomial.polynomial
    y = t.polymul([0., 1.], t.polyadd(t.polypow([-.5, 1.], 2), [2. ** -14]))
    xs, ys = bernstein([0., 1., 0., 0.]), bernstein(list(y))
    surface = NurbsSurface(3, 1, (0.,) * 4 + (1.,) * 4, (0., 0., 1., 1.),
                           tuple(((xi, yi, 0.), (xi, yi, 1.)) for xi, yi in zip(xs, ys)))
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    if round(float(curve.evaluate(0.)[0])) != 0:
        curve = curve.subcurve(1., 0.)
    model = GeometryModel(tolerance=TolerancePolicy(length=1e-4))
    origin = model.add_point(*curve.evaluate(0.))
    model.add_curve(origin, model.add_point(*curve.evaluate(1.)), curve)
    model.add_line(origin, model.add_point(1., 0., .5))
    assert not model.strict_audit().clean


def test_delegated_predicates_follow_the_qualification_budget():
    # a section edge and a line sharing a vertex: only delegated predicates (P4a engine) decide the pair
    from anygeometry import Cylinder
    from anygeometry.nurbs import cylinder_to_nurbs
    from anygeometry.predicates import IntersectionQualificationPolicy
    surface = cylinder_to_nurbs(Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 3., 0., math.pi))
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    model = GeometryModel()
    start, end = model.add_point(*curve.evaluate(0.)), model.add_point(*curve.evaluate(1.))
    model.add_curve(start, end, curve)
    model.add_line(start, end)
    tight = model.strict_audit(qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1,
                                                                             max_subdivision_depth=1))
    assert not tight.clean
    loose = model.strict_audit()
    assert loose.clean and loose.metrics.boxes_examined > 0 and loose.metrics.subdivisions > 0


# ------------------------------------------------------------------ review B1-P4d round 3 (owner option b)


def test_a_valid_perpendicular_joint_is_certified_over_its_departure_spans():
    from anygeometry import TolerancePolicy
    # C(u) = (2e-4 (0.01 u + 0.99 u^3), 0.5, 0) and L(t) = (0, 0.5 + 2e-4 t, 0) share their start vertex
    xs = bernstein([0., 2e-6, 0., 1.98e-4])
    surface = NurbsSurface(3, 1, (0.,) * 4 + (1.,) * 4, (0., 0., 1., 1.),
                           tuple(((x, 0., 0.), (x, 1., 0.)) for x in xs))
    curve = PlaneNurbsCurve.from_plane(Plane((0., .5, 0.), (1., 0., 0.), (0., 0., 1.)), surface, 0)
    if float(curve.evaluate(0.)[0]) > 1e-6:
        curve = curve.subcurve(1., 0.)
    model = GeometryModel(tolerance=TolerancePolicy(length=1e-4))
    origin = model.add_point(*curve.evaluate(0.))
    model.add_curve(origin, model.add_point(*curve.evaluate(1.)), curve)
    model.add_line(origin, model.add_point(0., .5 + 2e-4, 0.))
    report = model.strict_audit()
    assert report.clean, reasons(report)


def test_delegated_depths_follow_the_qualification_depth():
    from anygeometry.branch_predicates import projection_monotone
    from anygeometry.plane_nurbs import PlaneNurbsNotCertified, plane_nurbs_section
    from anygeometry.section_audit import Work, _charging
    import pytest
    # P1: S = (u, v, (u - 1/8)^2 + (v - 1/8)^2) cut at z = 0.09 needs quarter-width leaves (depth 2)
    b = bernstein([1 / 64, -1 / 4, 1.])
    xs = bernstein([0., 1., 0.])
    bowl = NurbsSurface(2, 2, (0., 0., 0., 1., 1., 1.), (0., 0., 0., 1., 1., 1.),
                        tuple(tuple((xs[i], xs[j], b[i] + b[j]) for j in range(3)) for i in range(3)))
    with _charging(Work(100, 1)):
        with pytest.raises(PlaneNurbsNotCertified):
            plane_nurbs_section(Plane((0., 0., .09), (1., 0., 0.), (0., 1., 0.)), bowl)
    # P4a: monotone projection needing two refinement levels
    ys = bernstein([0., .0635, -.25, 1 / 3])
    xs3 = bernstein([0., 1., 0., 0.])
    surface = NurbsSurface(3, 1, (0.,) * 4 + (1.,) * 4, (0., 0., 1., 1.),
                           tuple(((x, y, 0.), (x, y, 1.)) for x, y in zip(xs3, ys)))
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    with _charging(Work(100, 1)):
        assert projection_monotone(curve, (0, 1, 0)) is None
    assert projection_monotone(curve, (0, 1, 0)) is not None



def test_the_exclusion_descent_is_charged_to_the_qualification_budget():
    """Confirmation review of P4d: _tight_x's exclusion tree (48 splits here) was neither charged
    nor depth-capped, so a one-box budget certified; it now refuses, and a sufficient budget
    reports the work."""
    from anygeometry.branch_predicates import projection_monotone
    from anygeometry.section_audit import Work, _charging
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                           (((0., 0., 0.), (0., 0., 1.)), ((1., 0., 0.), (1., 0., 1.))))     # S = (u, 0, v)
    # a tilted plane: the axis-aligned x = constant section is now certified by an exact identity
    # without any exclusion descent, so it no longer exercises the charged tree
    curve = PlaneNurbsCurve.from_plane(Plane((0., 0., .3), (1., 0., .2), (0., 1., 0.)), surface, 0)
    with _charging(Work(1, 1)):
        assert projection_monotone(curve, (1, 0, 0)) is None
    work = Work(100, 32)
    with _charging(work):
        assert projection_monotone(curve, (1, 0, 0)) is not None
    assert work.boxes > 1 and work.subdivisions > 0
    assert projection_monotone(curve, (1, 0, 0)) is not None


def test_plane_and_nurbs_faces_sharing_section_edges_use_their_exact_intersection():
    # the documented option-b contract: the B1 bow and deck share the deck edge, exactly their intersection
    model, bow, deck = bow_and_deck()
    from anygeometry.section_audit import face_face
    assert face_face(model, deck, bow, 1e-9) is True


def upright_shell(points):
    """An upright shell over a polygon of straight walls in the plane z = 0, and its section, one curve from the first point."""
    last = len(points)-1
    surface = NurbsSurface(1, 1, (0., 0., *(i/last for i in range(1, last)), 1., 1.), (0., 0., 1., 1.),
                           tuple(((x, y, -50.), (x, y, 50.)) for x, y in points))
    section = PlaneNurbsCurve.from_plane(Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    if np.linalg.norm(section.evaluate(0.)[:2]-np.array(points[0])) > 1e-9:
        section = section.subcurve(1., 0.)
    return surface, section


def around(degrees, length=300.):
    return np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])*length


@pytest.mark.parametrize('corner', [90., 165., 167., 180., 270., 330.])
@pytest.mark.parametrize('side', [14.6, None, -14.6, 13.])
def test_a_section_leaving_a_plate_corner_touches_it_only_near_the_vertex(corner, side):
    """The contract at plate corners (owner decision 336): the plate is between the directions 0 and ``corner``, 180 is a
    T-joint and more a notch. The section leaves in between, or 14.6 or 13 degrees from a side. Lengths are in tolerances."""
    from anygeometry.section_audit import JOINT_BALL, Work, edge_face
    unit = 1e-9
    direction = .5*(corner+360.) if side is None else corner+side if side > 0. else 360.+side
    ring = [(0., 0.), *(around(corner*k/4, 600.) for k in range(5))]
    model = GeometryModel()
    vertices = [model.add_point(*(unit*np.array(p)), 0.) for p in ring]
    plate = model.add_plate(vertices)
    x, y = unit*around(direction)
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                           (((0., 0., -unit), (0., 0., unit)), ((x, y, -unit), (x, y, unit))))
    section = PlaneNurbsCurve.from_plane(Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), surface, 0)
    points = section.evaluate(np.array([0., 1.]))
    ends = [vertices[0] if np.linalg.norm(point) < unit else model.add_point(*point) for point in points]
    clean = edge_face(model, model.add_curve(*ends, section), plate, unit, Work()) is True
    assert clean is (side != 13.)
    if clean:                                                   # the distance to the plate is that to its two sides at the corner
        away = np.linspace(0., 300., 30001)
        turn = np.radians([360.-direction, direction-corner])
        apart = np.min([away if angle >= math.pi/2 else away*math.sin(angle) for angle in turn], axis=0)
        assert away[apart < 1.].max() < JOINT_BALL


def test_a_plate_on_one_wall_of_a_tube_whose_section_closes_is_clean():
    """The section goes round a square tube from the seam to the seam. Plate and shell share its first wall, which starts there,
    and the rest of the section ends there."""
    from anygeometry.section_audit import Work, face_face
    surface, section = upright_shell(((0., 0.), (100., 0.), (100., 100.), (0., 100.), (0., 0.)))
    builder = Builder(surface)
    model = builder.model
    joint = section.subcurve(0., .25)
    start, end = map(tuple, joint.chart([0., 1.]))
    edge = builder.section(joint, start, end)
    middle = model.add_point(50., 40., 0.)
    plate = model.add_face([edge, model.add_line(builder.vertex(end), middle), model.add_line(middle, builder.vertex(start))],
                           surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    chain = [end, (end[0], 1.), (start[0], 1.), start]
    shell = model.add_face([edge, *(builder.segment(i, k) for i, k in zip(chain, chain[1:]))], surface=surface)
    assert face_face(model, plate, shell, 1e-9, Work()) is True


@pytest.mark.parametrize('sharp', [10., 5., 2.])
def test_a_shell_folded_sharply_outside_the_plate_stays_clean(sharp):
    """The support goes back at a sharp angle to the shared wall, on the side away from the plate. The shell ends at the joint."""
    from anygeometry.section_audit import Work, face_face
    back = around(180. - sharp, 60.)
    surface, section = upright_shell(((0., 0.), (100., 0.), (100. + back[0], back[1])))
    builder = Builder(surface)
    model = builder.model
    joint = section.subcurve(0., .5)
    start, end = map(tuple, joint.chart([0., 1.]))
    edge = builder.section(joint, start, end)
    below = model.add_point(50., -80., 0.)
    plate = model.add_face([edge, model.add_line(builder.vertex(end), below), model.add_line(below, builder.vertex(start))],
                           surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    chain = [end, (end[0], 1.), (start[0], 1.), start]
    shell = model.add_face([edge, *(builder.segment(i, k) for i, k in zip(chain, chain[1:]))], surface=surface)
    assert face_face(model, plate, shell, 1e-9, Work()) is True


def test_a_joint_split_one_rounding_step_apart_stays_clean():
    """The deck edge in two edges with one vertex, whose places on the section are neighbouring numbers."""
    surface = bow_surface()
    build = Builder(surface)
    model = build.model
    whole = deck_edge(surface)
    ends = [(1., .75), tuple(map(float, whole.chart(.5))), (0., .75)]
    pieces = whole.subcurve(0., .5), whole.subcurve(np.nextafter(.5, 1.), 1.)
    edges = [build.section(piece, *pair) for piece, pair in zip(pieces, zip(ends, ends[1:]))]
    model.add_face([build.segment((0., 0.), (1., 0.)), build.segment((1., 0.), (1., .75)), *edges,
                    build.segment((0., .75), (0., 0.))], surface=surface)
    centre = model.add_point(0., 0., 3.)
    model.add_face([*edges, model.add_line(build.vertex((0., .75)), centre), model.add_line(centre, build.vertex((1., .75)))],
                   surface=DECK)
    report = model.strict_audit()
    assert report.clean, [(issue.code, issue.details) for issue in report.issues]


def test_the_place_on_the_path_decides_which_end_is_the_joint():
    """Along one straight wall: a piece up to 2 tolerances and an edge from there to 2.4, both of whose vertices are shared."""
    from anygeometry.section_audit import JOINT_BALL, Work, _own_path_clean
    surface, section = upright_shell(((0., 0.), (40., 0.)))
    model = GeometryModel()
    points = [model.add_point(*section.evaluate(t)) for t in (.5, .5 + 1e-3)]
    edge = model.add_curve(*points, section.subcurve(.5, .5 + 1e-3))
    assert _own_path_clean(model, section.subcurve(0., .5), edge, set(points), .1, JOINT_BALL, .1, Work())


@pytest.mark.parametrize('last, clean', [((-30., 30.), True), ((-10., 30.), True), ((-.05, 30.), True), ((.2, 30.), True),
                                         ((2., 30.), False), ((60., 30.), False)])
def test_a_shell_that_comes_back_through_its_own_joint_is_not_clean(last, clean):
    """The first wall is the joint, along x = 0. The others lead round to the height y = 30 and end before
    the joint, beside it, just through it (the contract allows contacts within 8 tolerances of the shared edge), or 2 or 60 inside
    the plate at x > 0. The tolerance is 0.1."""
    from anygeometry.section_audit import Work, face_face
    surface, section = upright_shell(((0., 0.), (0., 100.), (-60., 100.), (-60., 30.), last))
    joint = section.subcurve(0., .25)
    builder = Builder(surface)
    model = builder.model
    start, end = map(tuple, joint.chart([0., 1.]))
    edge = builder.section(joint, start, end)
    ring = [builder.vertex(end), *(model.add_point(*p, 0.) for p in ((0., 200.), (200., 200.), (200., -100.), (0., -100.))),
            builder.vertex(start)]
    plate = model.add_face([edge, *(model.add_line(i, k) for i, k in zip(ring, ring[1:]))],
                           surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    chain = [end, (end[0], .25), (1., .25), (1., .4996), (end[0], .75), (start[0], .75), start]
    shell = model.add_face([edge, *(builder.segment(i, k) for i, k in zip(chain, chain[1:]))], surface=surface)
    assert (face_face(model, plate, shell, .1, Work()) is True) is clean
