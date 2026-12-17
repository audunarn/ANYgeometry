"""Ordinary pipe, plate and cone joints keep the answers they had before R4 (owner decision 111 and 2026-12-17).

With both R4 contexts off, a joint the R4 certificates cannot confirm is answered by the pre-R4 route, not refused.
``EXPECTED`` holds (faces, edges, vertices) after planning and applying, recorded on a9698fc (the last main before R4).
"""
import math

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, GeometryError, apply_intersections, from_dict, plan_intersections,
                         query_trimmed_surface_charts, to_dict)
from anygeometry.generators import cone, cylinder

SEGMENTS = (4, 8, 12)


def _area(model):
    return sum(chart.material_area for chart in query_trimmed_surface_charts(model).charts)


def _plate(model, center, normal, half):
    n = np.array(normal, float)
    n /= np.linalg.norm(n)
    u = np.cross(n, [0., 0., 1.]) if abs(n[2]) < .9 else np.cross(n, [0., 1., 0.])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = np.array(center, float)
    model.add_plate(model.add_points([tuple(c+a*half*u+b*half*v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))


def _pipes(radius, offset, axis, segments):
    model = cylinder(1., 6., origin=(0., 0., -3.), circumferential_segments=segments)
    model.insert_model(cylinder(radius, 3., origin=(0., offset, 0.), axis=axis, radial_direction=(0., 1., 0.),
                                circumferential_segments=segments))
    return model


def _side_by_side(distance, segments):
    model = cylinder(1., 1., circumferential_segments=segments)
    model.insert_model(cylinder(1., 1., origin=(distance, 0., 0.), circumferential_segments=segments))
    return model


def _pipe_and_plate(distance, degrees, segments):
    model = cylinder(1., 4., origin=(0., 0., -2.), circumferential_segments=segments)
    t = math.radians(degrees)
    _plate(model, (distance, 0., 0.), (math.cos(t), 0., math.sin(t)), 1.5)
    return model


def _cone_and(other, value, segments):
    model = cone(1.5, .5, 3., origin=(0., 0., -1.5), circumferential_segments=segments)
    if other == "plate":
        _plate(model, (value, 0., 0.), (1., 0., 0.), 2.)
    else:
        model.insert_model(cylinder(value, 3., axis=(1., 0., 0.), radial_direction=(0., 1., 0.),
                                    circumferential_segments=segments))
    return model


def _cases():
    for n in SEGMENTS:
        for radius in (.3, .5, .8, 1.):
            yield f"pipes r={radius} exact 90deg n={n}", lambda r=radius, n=n: _pipes(r, 0., (1., 0., 0.), n)
            for degrees in (90, 60, 45, 30):
                a = math.radians(degrees)
                yield (f"pipes r={radius} {degrees}deg n={n}",
                       lambda r=radius, a=a, n=n: _pipes(r, 0., (math.sin(a), 0., math.cos(a)), n))
        for offset in (.2, .5):
            yield (f"pipes offset={offset} exact 90deg n={n}",
                   lambda o=offset, n=n: _pipes(.3, o, (1., 0., 0.), n))
        for distance in (0., .5, .9, .999, 1.):
            yield f"pipe and axial plate d={distance} n={n}", lambda d=distance, n=n: _pipe_and_plate(d, 0., n)
        for degrees in (90, 60, 30, 10):
            yield f"pipe and plate {degrees}deg n={n}", lambda t=degrees, n=n: _pipe_and_plate(0., t, n)
        for distance in (2., 1.5):
            yield f"parallel pipes distance={distance} n={n}", lambda d=distance, n=n: _side_by_side(d, n)
        for distance in (0., .4):
            yield f"cone and axial plate d={distance} n={n}", lambda d=distance, n=n: _cone_and("plate", d, n)
        yield f"pipe and cone n={n}", lambda n=n: _cone_and("pipe", .3, n)


CASES = dict(_cases())
EXPECTED = {
    "pipes r=0.3 exact 90deg n=4": (14, 34, 36),
    "pipes r=0.3 90deg n=4": (14, 34, 36),
    "pipes r=0.3 60deg n=4": (14, 34, 36),
    "pipes r=0.3 45deg n=4": (14, 34, 36),
    "pipes r=0.3 30deg n=4": (14, 34, 36),
    "pipes r=0.5 exact 90deg n=4": (14, 34, 36),
    "pipes r=0.5 90deg n=4": (14, 34, 36),
    "pipes r=0.5 60deg n=4": (14, 34, 36),
    "pipes r=0.5 45deg n=4": (14, 34, 36),
    "pipes r=0.5 30deg n=4": (14, 34, 36),
    "pipes r=0.8 exact 90deg n=4": (14, 38, 40),
    "pipes r=0.8 90deg n=4": (14, 38, 40),
    "pipes r=0.8 60deg n=4": (14, 38, 40),
    "pipes r=0.8 45deg n=4": (14, 38, 40),
    "pipes r=0.8 30deg n=4": (18, 52, 61),
    "pipes r=1.0 exact 90deg n=4": (16, 38, 38),
    "pipes r=1.0 90deg n=4": (16, 38, 38),
    "pipes r=1.0 60deg n=4": (16, 38, 38),
    "pipes r=1.0 45deg n=4": (16, 38, 38),
    "pipes r=1.0 30deg n=4": (16, 42, 49),
    # pre-R4: (18, 49, 56), the pipe face split around the branch; main since R4: one face with one hole
    "pipes offset=0.5 exact 90deg n=4": (13, 36, 40),
    "pipe and axial plate d=0.0 n=4": (7, 24, 24),
    "pipe and axial plate d=0.5 n=4": (9, 30, 36),
    "pipe and axial plate d=0.9 n=4": (9, 30, 36),
    "pipe and axial plate d=0.999 n=4": (9, 30, 36),
    "pipe and axial plate d=1.0 n=4": (6, 20, 22),
    "pipe and plate 90deg n=4": (10, 24, 28),
    "pipe and plate 60deg n=4": (10, 24, 24),
    "pipe and plate 30deg n=4": (15, 42, 50),
    "pipe and plate 10deg n=4": (15, 42, 50),
    "parallel pipes distance=2.0 n=4": (8, 24, 30),
    "parallel pipes distance=1.5 n=4": (12, 34, 52),
    "cone and axial plate d=0.0 n=4": (21, 50, 36),
    "cone and axial plate d=0.4 n=4": (23, 56, 48),
    "pipe and cone n=4": (14, 34, 36),
    "pipes r=0.3 exact 90deg n=8": (26, 66, 72),
    "pipes r=0.3 90deg n=8": (26, 66, 72),
    "pipes r=0.3 60deg n=8": (26, 66, 72),
    "pipes r=0.3 45deg n=8": (26, 66, 72),
    "pipes r=0.3 30deg n=8": (26, 66, 72),
    "pipes r=0.5 exact 90deg n=8": (26, 70, 76),
    "pipes r=0.5 90deg n=8": (26, 70, 76),
    "pipes r=0.5 60deg n=8": (26, 70, 76),
    "pipes r=0.5 45deg n=8": (26, 70, 76),
    "pipes r=0.5 30deg n=8": (26, 70, 76),
    "pipes r=0.8 exact 90deg n=8": (30, 78, 80),
    "pipes r=0.8 90deg n=8": (30, 78, 80),
    "pipes r=0.8 60deg n=8": (30, 78, 80),
    "pipes r=0.8 45deg n=8": (30, 78, 80),
    "pipes r=0.8 30deg n=8": (34, 90, 99),
    "pipes r=1.0 exact 90deg n=8": (32, 78, 78),
    "pipes r=1.0 90deg n=8": (32, 78, 78),
    "pipes r=1.0 60deg n=8": (32, 78, 78),
    "pipes r=1.0 45deg n=8": (32, 78, 78),
    "pipes r=1.0 30deg n=8": (32, 80, 87),
    "pipes offset=0.2 exact 90deg n=8": (26, 74, 80),
    "pipe and axial plate d=0.0 n=8": (11, 36, 40),
    "pipe and axial plate d=0.5 n=8": (13, 42, 52),
    "pipe and axial plate d=0.9 n=8": (13, 42, 52),
    "pipe and axial plate d=0.999 n=8": (13, 42, 52),
    "pipe and axial plate d=1.0 n=8": (10, 32, 38),
    "pipe and plate 90deg n=8": (18, 44, 52),
    "pipe and plate 60deg n=8": (18, 44, 44),
    "pipe and plate 30deg n=8": (23, 62, 70),
    "pipe and plate 10deg n=8": (19, 54, 66),
    "parallel pipes distance=2.0 n=8": (16, 48, 62),
    "parallel pipes distance=1.5 n=8": (20, 58, 84),
    "cone and axial plate d=0.0 n=8": (25, 62, 52),
    "cone and axial plate d=0.4 n=8": (29, 72, 66),
    "pipe and cone n=8": (26, 66, 72),
    "pipes r=0.3 exact 90deg n=12": (38, 102, 112),
    "pipes r=0.3 90deg n=12": (38, 102, 112),
    "pipes r=0.3 60deg n=12": (38, 102, 112),
    "pipes r=0.3 45deg n=12": (38, 102, 112),
    "pipes r=0.3 30deg n=12": (38, 102, 112),
    "pipes r=0.5 exact 90deg n=12": (40, 104, 112),
    "pipes r=0.5 90deg n=12": (40, 104, 112),
    "pipes r=0.5 60deg n=12": (40, 104, 112),
    "pipes r=0.5 45deg n=12": (40, 104, 112),
    "pipes r=0.5 30deg n=12": (40, 104, 112),
    "pipes r=0.8 exact 90deg n=12": (42, 114, 120),
    "pipes r=0.8 90deg n=12": (42, 114, 120),
    "pipes r=0.8 60deg n=12": (42, 114, 120),
    "pipes r=0.8 45deg n=12": (42, 114, 120),
    "pipes r=0.8 30deg n=12": (44, 122, 137),
    "pipes r=1.0 exact 90deg n=12": (48, 118, 118),
    "pipes r=1.0 90deg n=12": (48, 118, 118),
    "pipes r=1.0 60deg n=12": (48, 118, 118),
    "pipes r=1.0 45deg n=12": (48, 118, 118),
    "pipes r=1.0 30deg n=12": (44, 114, 125),
    "pipes offset=0.2 exact 90deg n=12": (39, 107, 116),
    "pipe and axial plate d=0.0 n=12": (15, 48, 56),
    "pipe and axial plate d=0.5 n=12": (15, 48, 56),
    "pipe and axial plate d=0.9 n=12": (17, 54, 68),
    "pipe and axial plate d=0.999 n=12": (17, 54, 68),
    "pipe and axial plate d=1.0 n=12": (14, 44, 54),
    "pipe and plate 90deg n=12": (26, 64, 76),
    "pipe and plate 60deg n=12": (26, 64, 64),
    "pipe and plate 30deg n=12": (27, 74, 86),
    "pipe and plate 10deg n=12": (23, 66, 82),
    "parallel pipes distance=2.0 n=12": (24, 72, 94),
    "parallel pipes distance=1.5 n=12": (28, 82, 116),
    "cone and axial plate d=0.0 n=12": (29, 74, 68),
    "cone and axial plate d=0.4 n=12": (33, 84, 82),
    "pipe and cone n=12": (38, 98, 108),
}


#: Open owner question (2026-12-17): the pre-R4 record of one pipe pair in each of these ends a curve at a fold about
#: 1e-16 rad beyond the stored window and leaves material of the other branch uncovered; it is not the exact answer of
#: any pair with windows widened by their rounding, so the default route still refuses it (cut_not_inside_a_piece).
ROUNDING_ONLY = {"pipes r=0.5 exact 90deg n=12", "pipes r=0.5 90deg n=12", "pipes r=0.5 60deg n=12",
                 "pipes r=0.5 45deg n=12", "pipes r=0.5 30deg n=12", "pipes offset=0.2 exact 90deg n=12"}


@pytest.mark.parametrize("name", [pytest.param(name, marks=pytest.mark.xfail(
    strict=True, raises=GeometryError,
    reason="known limit, owner decision 150 (2026-12-17): window-end rounding at a fold refuses"))
    if name in ROUNDING_ONLY else name for name in EXPECTED])
def test_an_ordinary_joint_keeps_its_answer(name):
    model = CASES[name]()
    before = _area(model)
    plan = plan_intersections(model, tuple(model.faces), policy=ConnectionIntent.CONNECT)
    apply_intersections(model, plan, policy=ConnectionIntent.CONNECT)
    assert (len(model.faces), len(model.edges), len(model.vertices)) == EXPECTED[name]
    assert model.validate_topology() == ()
    assert _area(model) == pytest.approx(before, rel=1e-6)
    assert from_dict(to_dict(model)).validate_topology() == ()


def _coaxial(radius):
    model = cylinder(1., 2., circumferential_segments=8)
    model.insert_model(cylinder(radius, 2., origin=(0., 0., 1.), circumferential_segments=8))
    return model


@pytest.mark.parametrize("gap", (1e-8, 1e-6))
def test_pipes_across_a_real_gap_do_not_join(gap):
    # The fallback publishes only a contact within the tolerance of both patches: a gap above it stays a gap.
    model = _side_by_side(2.+gap, 8)
    counts = (len(model.faces), len(model.edges), len(model.vertices))
    plan = plan_intersections(model, tuple(model.faces), policy=ConnectionIntent.CONNECT)
    apply_intersections(model, plan, policy=ConnectionIntent.CONNECT)
    assert (len(model.faces), len(model.edges), len(model.vertices)) == counts


@pytest.mark.parametrize("radius", (1.+1e-10, 1.+1e-12))
def test_coaxial_radii_equal_only_within_tolerance_still_refuse(radius):
    from anygeometry import GeometryError
    model = _coaxial(radius)
    with pytest.raises(GeometryError, match="parallel cylinder support coincidence is tolerance-only"):
        plan_intersections(model, tuple(model.faces), policy=ConnectionIntent.CONNECT)


def test_a_gap_at_large_scale_is_not_taken_for_a_tangent_plate():
    # Codex r1 High 1: at 2^50 the gap 1/32 vanishes in doubles; the fallback decides nearness exactly.
    from anygeometry.analytic_supports import plane_cylinder_support
    from anygeometry.r4_legacy_plane_cylinder import LegacyPlaneCylinderRefusal
    from anygeometry.surfaces import Cylinder, Plane
    plane = Plane((2.**50, 0., 0.), (0., 1., 0.), (0., 0., 1.))
    support = Cylinder((-1/32, 0., 0.), (0., 0., 1.), (1., 0., 0.), 2.**50, 1., 0., 1.)
    with pytest.raises(LegacyPlaneCylinderRefusal):
        plane_cylinder_support(plane, support, tolerance=1e-9)


@pytest.mark.parametrize("first, second", [
    # Codex r1 High 2: an interior cap event at angle zero, far from both window ends.
    (((0., 0., 2.**50), (0., 0., 1.), (1., 0., 0.), 1., 4., -.5, 1.),
     ((-1., .2, 2.**50+2), (1., 0., 0.), (0., 1., 0.), 1., 2.)),
    # Codex r1 Medium 3: runs between an interior cap and a fold.
    (((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 2., .2, 1.),
     ((math.sqrt(.75), 0., 0.), (1., 0., 0.), (0., 1., 0.), .5, 2.**-50)),
])
def test_a_defect_away_from_a_window_end_still_refuses(first, second):
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
    from anygeometry.surfaces import Cylinder
    with pytest.raises(NonparallelCylinderCertificateRefusal):
        cylinder_cylinder_support(Cylinder(*first), Cylinder(*second), tolerance=1e-9)


def test_touching_pipes_of_unequal_radii_answer_with_one_ruling():
    # Codex r1 Medium 4: the exact parallel verdict is an external gap within the tolerance; the pre-R4 ruling is
    # published when it lies within the tolerance of both patches.
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.surfaces import Cylinder
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .1, 1.)
    second = Cylinder((.1+.2, 0., 0.), (0., 0., 1.), (1., 0., 0.), .2, 1.)
    result = cylinder_cylinder_support(first, second, tolerance=1e-9)
    assert not result.curves and not result.coincident and len(result.points)+len(result.segments) == 1


def test_a_plane_gap_is_measured_on_the_exact_normal():
    # Codex r2 High 1: the stored unit normal is rounded; the exact u x v puts this ruling 7.9e-4 off the plane.
    from anygeometry.analytic_supports import plane_cylinder_support
    from anygeometry.r4_legacy_plane_cylinder import LegacyPlaneCylinderRefusal
    from anygeometry.surfaces import Cylinder, Plane
    plane = Plane((-2.**44-4, -3*2.**44, 0.), (1., 3., 0.), (0., 0., 1.))
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 3.7939453125000004, 1.)
    with pytest.raises(LegacyPlaneCylinderRefusal):
        plane_cylinder_support(plane, support, tolerance=0.00065)


def test_radial_and_axial_gaps_are_added():
    # Codex r2 High 2: each gap alone is below the tolerance, together they are not.
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.r4_support_events import R4SupportRefusal
    from anygeometry.surfaces import Cylinder
    t = 2.**-10
    d = 15*t/16
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1.)
    second = Cylinder((2.+d, 0., 1.+d), (0., 0., 1.), (1., 0., 0.), 1., 1.)
    with pytest.raises(R4SupportRefusal):
        cylinder_cylinder_support(first, second, tolerance=t)


def test_an_axial_gap_within_tolerance_answers_with_one_point():
    # Codex r2 Medium 4: the exact verdict is an axial gap within the tolerance; the pre-R4 point is near both.
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.surfaces import Cylinder
    t = 2.**-10
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1.)
    second = Cylinder((2., 0., 1.+15*t/16), (0., 0., 1.), (1., 0., 0.), 1., 1.)
    result = cylinder_cylinder_support(first, second, tolerance=t)
    assert not result.curves and not result.coincident and len(result.points)+len(result.segments) == 1


def test_the_sector_incidence_opt_in_keeps_main_refusals_in_the_batch_planner():
    # Codex r2 Medium 3: with the opt-in on, the batch planner behaves as on main (the refusal stands).
    from anygeometry import GeometryModel
    from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence
    model = cylinder(1., 2., origin=(-2.**-54, 0., -1.), radial_direction=(0., 1., 0.), circumferential_segments=5)
    model.add_plate(model.add_points([(1., -.5, -.5), (1., .5, -.5), (1., .5, .5), (1., -.5, .5)]))
    with experimental_sector_endpoint_incidence():
        with pytest.raises(GeometryError, match=r"ruling_count \(published 1, exact 0\)"):
            plan_intersections(model, tuple(model.faces), policy=ConnectionIntent.CONNECT)


@pytest.mark.parametrize("level, support, tolerance", [
    # Codex r3 High 1: the stored axis is not unit; the patch ends at height * |axis|, 0.011 from the ruling's end.
    (1., ((2.**46, 2.**46, -2.**-54), (1., 1., 0.), (0., 0., 1.), 1., 2.**44), .01),
    # Codex r3 High 2: the stored radial direction is not perpendicular to the exact axis; the azimuth is off by 0.07.
    (-1., ((0., 2.**50, 2.**-54), (1., 1., 0.), (1., 0., 0.), 1., 2.**48, 0., 1.6), .1),
])
def test_nearness_is_measured_on_the_round_support(level, support, tolerance):
    from anygeometry.analytic_supports import plane_cylinder_support
    from anygeometry.r4_legacy_plane_cylinder import LegacyPlaneCylinderRefusal
    from anygeometry.surfaces import Cylinder, Plane
    with pytest.raises(LegacyPlaneCylinderRefusal):
        plane_cylinder_support(Plane((0., 0., level), (1., 0., 0.), (0., 1., 0.)), Cylinder(*support),
                               tolerance=tolerance)


def test_the_sector_incidence_opt_in_keeps_the_strict_outgoing_order():
    # Codex r3 Medium: with the opt-in on, the undecided tangent order refuses, as on main.
    from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence
    model = CASES["pipe and cone n=4"]()
    with experimental_sector_endpoint_incidence():
        with pytest.raises(GeometryError, match="outgoing_order"):
            plan_intersections(model, tuple(model.faces), policy=ConnectionIntent.CONNECT)


@pytest.mark.parametrize("support, tolerance", [
    # Codex r4: theta = 0 has exact trig values; the ruling lies 5.6e-17 from the patch.
    (((0., 0., -2.**-54), (1., 0., 0.), (0., 0., 1.), 1., 1.), 4e-16),
    # Codex r4: the axial offset must not shift the chosen angle (stored radial not exactly perpendicular).
    (((0., 0., -2.**-54), (1., 1., 0.), (1., 0., 1.), 1., 2.**24), 1e-10),
])
def test_a_tangent_ruling_within_a_tiny_tolerance_answers(support, tolerance):
    from anygeometry.analytic_supports import plane_cylinder_support
    from anygeometry.surfaces import Cylinder, Plane
    result = plane_cylinder_support(Plane((0., 0., 1.), (1., 0., 0.), (0., 1., 0.)), Cylinder(*support),
                                    tolerance=tolerance)
    assert len(result.segments) == 1 and not result.curves and not result.points


def test_a_long_cylinder_touching_a_short_one_answers():
    # Codex r4: the axial level is chosen exactly (a float fraction of a long height displaced it by 9e-10).
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.surfaces import Cylinder
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 3*2.**25)
    second = Cylinder((2., 2.**-54, 2.**24), (0., 0., 1.), (1., 0., 0.), 1., 10.)
    result = cylinder_cylinder_support(first, second, tolerance=1e-10)
    assert not result.curves and len(result.points)+len(result.segments) == 1


def test_a_tangent_ruling_after_a_seam_rotation_answers():
    # Codex r5: a full cylinder needs no libm term (a rational point of the circle); the ruling lies 1.5e-11 off.
    from anygeometry.analytic_supports import plane_cylinder_support
    from anygeometry.surfaces import Cylinder, Plane
    result = plane_cylinder_support(Plane((0., 0., 2.**18), (1., 0., 0.), (0., 1., 0.)),
                                    Cylinder((0., 0., -2.**-36), (1., 0., 0.), (0., 0., -1.), 2.**18, 1.),
                                    tolerance=1e-10)
    assert len(result.segments) == 1 and not result.curves and not result.points


def test_a_ruling_of_zero_length_still_refuses():
    # Codex r5: the pre-R4 record collapses to one point; the certificate's refusal stands.
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.r4_support_events import R4SupportRefusal
    from anygeometry.surfaces import Cylinder
    first = Cylinder((0., 0., 2.**50), (0., 0., 1.), (1., 0., 0.), .1, 1/16)
    second = Cylinder((.1+.2, 0., 2.**50), (0., 0., 1.), (1., 0., 0.), .2, 1/16)
    with pytest.raises(R4SupportRefusal):
        cylinder_cylinder_support(first, second, tolerance=1e-9)


def test_a_contact_near_the_negative_radial_axis_does_not_overflow():
    # Codex r6: the half-angle of a direction near -radial overflowed; the ruling answers as at a9698fc.
    from anygeometry.analytic_supports import plane_cylinder_support
    from anygeometry.surfaces import Cylinder, Plane
    result = plane_cylinder_support(Plane((-1., 0., 0.), (-1e-310, 1., 0.), (0., 0., 1.)),
                                    Cylinder((2.**-55, 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1.))
    assert len(result.segments) == 1 and not result.curves and not result.points


def test_sector_incidence_keeps_mains_descending_full_turn_curves():
    # Codex r6: main's descending-full-turn fallback is strict only under an R4 context, not under the sector opt-in.
    import math
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence
    from anygeometry.surfaces import Cylinder
    first = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, 0, -math.tau)
    second = Cylinder((-2, 0, 0), (1, 0, 0), (0, 1, 0), 2, 4)
    with experimental_sector_endpoint_incidence():
        assert len(cylinder_cylinder_support(first, second, tolerance=1e-8).curves) == 4


def test_a_contact_on_a_huge_full_cylinder_does_not_overflow():
    # Codex r7: the half-angle denominator overflowed at radius 1.2e308; the ruling answers as at a9698fc.
    from anygeometry.analytic_supports import plane_cylinder_support
    from anygeometry.surfaces import Cylinder, Plane
    big = 1.2e308
    result = plane_cylinder_support(Plane((.8*big, .6*big, 0.), (-.6, .8, 0.), (0., 0., 1.)),
                                    Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), big, 1.), tolerance=1e294)
    assert len(result.segments) == 1 and not result.curves and not result.points
