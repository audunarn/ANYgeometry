"""Ordinary pipe, plate and cone joints keep the answers they had before R4 (owner decision 111 and 2026-12-17).

With both R4 contexts off, a joint the R4 certificates cannot confirm is answered by the pre-R4 route, not refused.
``EXPECTED`` holds (faces, edges, vertices) after planning and applying, recorded on a9698fc (the last main before R4).
"""
import math

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, apply_intersections, from_dict, plan_intersections,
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


@pytest.mark.parametrize("name", EXPECTED)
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
