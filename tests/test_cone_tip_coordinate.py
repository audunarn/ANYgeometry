"""The tip of a cone, stored a rounding off its axis, has coordinates: every azimuth names it."""
import math

import numpy as np
import pytest

from anygeometry.exact_curves import EllipticArc
from anygeometry.model import GeometryModel
from anygeometry.surfaces import AngularWindowRefusal, Cone, Cylinder

AXES = (((1, 2, 2), (0, 1, -1)), ((1, -1, 3), (1, 1, 0)), ((2, 1, 2), (1, 0, -1)))


def unit(vector):
    return np.array(vector, float) / np.linalg.norm(vector)


@pytest.mark.parametrize("sweep", (1., math.pi / 2., 3.))
@pytest.mark.parametrize("axis, radial", AXES)
def test_wedge_with_its_tip_as_a_corner(axis, radial, sweep):
    cone = Cone((0., 0., 0.), unit(axis), unit(radial), 2., 0., 2., 0., sweep)
    model = GeometryModel()
    tip, first, last = cone.evaluate(0., 1.), cone.evaluate(0., 0.), cone.evaluate(1., 0.)
    p, q, s = (model.add_point(*point) for point in (tip, first, last))
    rim = EllipticArc(tuple(cone.origin), tuple(first), tuple(2. * cone.circumferential_direction), 0., sweep)
    face = model.add_face([model.add_line(p, q), model.add_curve(q, s, rim), model.add_line(s, p)], surface=cone)
    for point in (tip, tip + .2 * cone.axis):
        foot, uv, distance = model.project_to_face(face, point)
        assert np.allclose(foot, tip, rtol=0., atol=1e-15)
        assert distance == pytest.approx(np.linalg.norm(point - tip), abs=1e-15)
        assert np.allclose(model.face_point(face, *uv), tip, rtol=0., atol=1e-14)


def test_stored_tips_of_many_cones_have_coordinates():
    rng = np.random.default_rng(20261230)
    for _ in range(600):
        axis = rng.integers(-3, 4, 3).astype(float)
        if not axis.any():
            continue
        origin = rng.normal(size=3) * rng.choice([0., 1., 50., 1e4])
        sweep = rng.choice([.3, math.pi / 2., math.pi, 5.5, math.tau]) * rng.choice([1., -1.])
        cone = Cone(origin, unit(axis), unit(np.cross(axis, rng.normal(size=3))), rng.choice([.1, 2., 20.]), 0.,
                    rng.choice([.3, 2., 30., -2.]), rng.choice([0., .7, math.pi]), sweep)
        tip = cone.evaluate(rng.random(), 1.)
        size = max(np.abs(origin).max(), np.abs(tip).max(), cone.radius_start)
        assert np.abs(cone.evaluate(*cone.local_uv(tip)) - tip).max() <= 1e-14 * size


def test_only_the_stored_tip_is_let_through():
    """A frustum however sharp, a cylinder, and other points of the axis are decided as before."""
    axis, radial = unit((1, 2, 2)), unit((0, 1, -1))
    tipped = Cone((0., 0., 0.), axis, radial, 2., 0., 2., 0., math.pi / 2.)
    tip = tipped.evaluate(0., 1.)
    assert tipped.local_uv(tip)[1] == pytest.approx(1.)
    for other in (Cone((0., 0., 0.), axis, radial, 2., 1e-300, 2., 0., math.pi / 2.),
                  Cylinder((0., 0., 0.), axis, radial, 2., 2., 0., math.pi / 2.)):
        with pytest.raises(AngularWindowRefusal, match="reported turn"):
            other.local_uv(tip)
    refused = 0
    for along in np.linspace(.1, 1.9, 181):
        try:
            tipped.local_uv(along * axis)
        except AngularWindowRefusal:
            refused += 1
    assert refused > 0


def test_tip_of_a_very_wide_cone_has_the_coordinate_of_the_tip():
    """A ``v`` rounded by its last bit is 2e-8 m off the axis on a cone with a radius of 1e8."""
    cone = Cone((10., -10., 20.), (.5984068542178664, -.7203124372270026, -.46451219843738206),
                (1.0117998284574092, 1.4675265491442175, -.9722234946320952), 1e8, 0., -2., math.pi, math.tau)
    tip = cone.evaluate(0., 1.)
    for point in (tip, np.nextafter(tip, math.inf)):
        assert np.abs(cone.evaluate(*cone.local_uv(point)) - point).max() <= 1e-14


def test_a_point_that_the_radial_screen_resolves_is_not_the_tip():
    """Code review, round 2: the rule is that of ``MaterialDomain.at_apex``, its radial screen included."""
    axis = (.5984068542178664, -.7203124372270026, -.46451219843738206)
    cone = Cone((1000., 0., 0.), axis, (1.0117998284574092, 1.4675265491442175, -.9722234946320952), 1e-5, 0., -2., math.pi, math.tau)
    tip = cone.origin + cone.height * cone.axis
    with pytest.raises(AngularWindowRefusal):
        cone.local_uv(tip + np.array((0., 1e-12, 0.)))


@pytest.mark.parametrize("origin, short", [((2e6, 0., 0.), 2e-15), ((2e6, 2e6, 2e6), 6e-15), ((0., 0., 2e6), 6e-15)])
def test_a_large_coordinate_does_not_hide_a_point_beside_the_tip(origin, short):
    """Code review, rounds 7 and 8: 2.7e-9 and 8.6e-9 m from the tip, across the axis, where the coordinates resolve that."""
    cone = Cone(origin, (3., 4., 0.), (0., 0., 1.), 1e6, 0., 1e6, 0., math.tau)
    with pytest.raises(AngularWindowRefusal):
        cone.local_uv(cone.evaluate(.125, 1. - short))
    assert cone.local_uv(cone.evaluate(.125, 1.))[1] == 1.


def test_the_far_end_of_a_cone_says_nothing_about_a_tip_at_its_origin():
    """Code review, round 9: 1e-7 m from a tip that is the stored origin itself."""
    cone = Cone((0., 0., 0.), (1., 2., 3.), (1., 1., -1.), 0., .01, 1e9, 0., math.tau)
    with pytest.raises(AngularWindowRefusal):
        cone.local_uv(cone.evaluate(.125, 1e-16))
    assert cone.local_uv(cone.evaluate(.125, 0.))[1] == 0.


def test_the_steps_of_a_far_origin_do_not_hide_a_point_beside_a_tip_at_zero():
    """Code review, round 10: the tip is exactly at zero, and the point 8.5e-8 m from it, across the axis and along it."""
    size = 2.**30
    frame = Cone((0., 0., 0.), (1., 2., 3.), (1., 1., -1.), size, 0., size, 0., math.tau)
    cone = Cone(tuple(-size * frame.axis), tuple(frame.axis), tuple(frame.radial_direction), size, 0., size, 0., math.tau)
    assert not np.any(cone.evaluate(0., 1.))
    with pytest.raises(AngularWindowRefusal):
        cone.local_uv(6e-8 * (cone.radial_direction - cone.axis))
    assert cone.local_uv((0., 0., 0.))[1] == 1.


@pytest.mark.parametrize("tip_first", (False, True))
def test_a_point_taken_as_the_tip_is_the_tip_to_the_tolerance_or_to_its_own_last_steps(tip_first):
    rng, taken, refused = np.random.default_rng(11), 0, 0
    for _ in range(3000):
        axis, height = unit(rng.normal(size=3)), 10.**rng.uniform(0., 10.)
        tip = rng.choice((0., 1.), 3) * rng.normal(size=3) * 10.**rng.uniform(-1., 9.)
        cone = Cone(tuple(tip if tip_first else tip - height * axis), tuple(axis), tuple(np.cross(axis, unit(rng.normal(size=3)))),
                    *((0., height) if tip_first else (height, 0.)), height, 0., math.tau)
        point = cone.evaluate(0., 0. if tip_first else 1.) + rng.normal(size=3) * 10.**rng.uniform(-18., -5.)
        try:
            uv = cone.local_uv(point)
        except AngularWindowRefusal:
            refused += 1
            continue
        if uv[1] == (0. if tip_first else 1.):
            taken += 1
            assert np.linalg.norm(cone.evaluate(*uv) - point) <= max(1e-9, np.linalg.norm(4. * np.spacing(np.abs(point))))
    assert taken > 100 and (tip_first or refused > 100)         # beside a tip that is the origin every azimuth is certified
