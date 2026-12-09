"""R4 E6 slice 3a: exact verdict for nonparallel round cylinder pairs (r4_legacy_nonparallel_cylinders).

The verdict is the reference the default-route certificate (slice 3b) proves the legacy records against. These cases
pin the exact event structure where float producers can decide wrongly (Codex class review findings 1, 2, 3, 7).
"""
import math

import pytest

from anygeometry.r4_legacy_nonparallel_cylinders import (NonparallelCylinderCertificateRefusal,
                                                         exact_nonparallel_verdict)
from anygeometry.surfaces import Cylinder


def _kinds(verdict):
    return [sorted(set().union(*event.tags.values())) for event in verdict.events]


def _material(verdict):
    return [(piece[1], piece[-1]) for piece in verdict.material]


def test_equal_radius_t_node_on_the_branch_cap_is_one_exact_event():
    # Branch cylinder (z axis) starts on the main axis: both nodes (0, +-1, 0) lie on its lower cap. The fold and the
    # cap event are the same point, decided by an exact gcd, not merged by tolerance.
    main = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6.)
    branch = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 3.)
    verdict = exact_nonparallel_verdict(branch, main)
    assert verdict.closed_turn
    assert _kinds(verdict) == [["window1_start"], ["cap1_lower", "fold"], ["cap1_lower", "fold"]]
    assert [float(event.angle.lo) for event in verdict.events[1:]] == pytest.approx([math.pi/2, 3*math.pi/2])
    assert all(event.angle.hi-event.angle.lo < 1e-15 for event in verdict.events[1:])
    assert _material(verdict) == [(True, False)]*3
    assert verdict.isolated == []


def test_unequal_t_has_one_material_branch_and_no_events():
    main = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6.)
    branch = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .5, 3.)
    verdict = exact_nonparallel_verdict(branch, main)
    assert _kinds(verdict) == [["window1_start"]]
    assert _material(verdict) == [(True, False)]


def test_isolated_cap_contact_away_from_the_folds_is_found():
    # Codex class review finding 3: unit z-cylinder from z = 2 up, radius-2 cylinder about x; windows around
    # (1, 0, 2). That point is an isolated cap contact (a double root of the cap equation), not a fold.
    first = Cylinder((0., 0., 2.), (0., 0., 1.), (1., 0., 0.), 1., 3., -.5, 1.)
    second = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 2., 6., -.5, 1.)
    verdict = exact_nonparallel_verdict(first, second)
    assert _kinds(verdict) == [["window1_start"], ["cap1_lower"], ["window1_end"]]
    assert _material(verdict) == [(False, False), (False, False)]
    assert verdict.isolated == [(1, 1)]
    contact = verdict.events[1].angle
    assert contact.lo <= 0 <= contact.hi and contact.hi-contact.lo < 1e-18


@pytest.mark.parametrize("offset, material", [
    (2.**-40, [(True, True), (False, False), (True, True)]),
    (-2.**-40, [(False, False), (True, True), (False, False)]),
])
def test_grazing_equal_radius_pair_decides_both_sides_of_the_node(offset, material):
    # Codex class review finding 1: axes offset by 2^-40 turn the node into two simple folds (one fold sign only,
    # decided exactly in Q(sqrt(mm))); the material pieces flip with the sign of the offset.
    first = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6.)
    second = Cylinder((0., -3., offset), (0., 1., 0.), (1., 0., 0.), 1., 6.)
    verdict = exact_nonparallel_verdict(first, second)
    assert _kinds(verdict) == [["window1_start"], ["fold"], ["fold"]]
    assert _material(verdict) == material
    first_fold, second_fold = (event.angle for event in verdict.events[1:])
    assert first_fold.hi < second_fold.lo


def test_second_window_half_plane_keeps_only_its_ray():
    # Codex class review finding 2: the seam plane of a quarter window also contains the opposite ray. Here the
    # legacy producer omits the material branch -1 piece before the half-plane event (main a9698fc, both thread
    # stages of test_audited_model_takes_both_thread_stages); a 60-digit reference agrees with the verdict.
    first = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 6., 0., math.pi/2)
    second = Cylinder((1.1, -1.9, -.7), (0., 0.9393727128473789, 0.34289780745545134), (1., 0., 0.), .4, 4.,
                      math.pi/2, math.pi/2)
    verdict = exact_nonparallel_verdict(first, second)
    assert verdict.events[1].tags.keys() == {-1}
    assert _material(verdict)[0] == (False, True)


def test_irrational_stored_frame_is_decided_in_the_biquadratic_field():
    # Owner decision 27 B: the round cylinder of a stored frame whose |p1| and |w| are irrational.
    first = Cylinder((0., 0., 0.), (1., 2., 3.), (3., 0., -1.), 1., 4.)
    second = Cylinder((-2., .3, .1), (1., -1., .5), (1., 1., 0.), .7, 5.)
    verdict = exact_nonparallel_verdict(first, second)
    assert verdict.closed_turn and len(verdict.material) == len(verdict.events)


def test_parallel_axes_are_refused():
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1.)
    second = Cylinder((1., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1.)
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="parallel_axes"):
        exact_nonparallel_verdict(first, second)
