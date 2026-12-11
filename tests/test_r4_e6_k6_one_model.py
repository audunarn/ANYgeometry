"""R4 E6 contract A slice 5 (R4-E6S3-DESIGN-20261210.md section 7.5): K6 on one model, one-sided decisions.

Codex review of slices 3c/3d: high 3 (an exact round double fold routed as a near miss), the 2^-30 tilt at the
classification floor, the stored-edge predicate at 2^-27 (applied after the repin) and the stored-edge candidate
snapping at 2^-46 (Codex r8 medium). The decision-43 pin (r2 = 1 + 2^-52) stays in
tests/test_r4_e6_k6_exact.py unchanged.
"""
import math
from fractions import Fraction
from types import SimpleNamespace

import pytest

from anygeometry.analytic_supports import cylinder_cylinder_support, undecidable_contact
from anygeometry.surfaces import Cylinder


def _round_double_pair():
    # Codex high 3: unnormalised stored frames; the exact round model has two double folds, the raw-frame K6
    # discriminant does not see them, so main's K3 nodes are empty and K6 offered an admitted mitre.
    return (Cylinder((0., 0., -2.), (0., 0., 1.), (1., 1., 0.), 1., 4.),
            Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 1.), 1., 4.))


@pytest.mark.parametrize("swap", [False, True])
def test_a_round_double_fold_is_never_offered_as_a_near_miss(swap):
    from anygeometry.r4_legacy_nonparallel_cylinders import (NonparallelCylinderCertificateRefusal,
                                                             exact_nonparallel_verdict)
    first, second = _round_double_pair()
    if swap:
        first, second = second, first
    assert exact_nonparallel_verdict(first, second).double_folds == 2
    assert undecidable_contact(first, second, tolerance=1e-10) is None
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="node_identity"):
        cylinder_cylinder_support(first, second, tolerance=1e-10)


def test_the_fold_classification_floor_is_decided_on_the_exact_cross():
    # Codex: second axis (nextafter(2^-30, 0), nextafter(2^-56, 0), 1); the exact |a1 x a2|^2 is below 2^-60 but its
    # float reads exactly 2^-60, so the pair was classified below the floor.
    from anygeometry.exact_curves import _FOLD_CROSS_FLOOR, _fold_undecidable
    # Externally tangent unit cylinders (origins 2 apart): on 5ff4495 both orders classify an undecidable fold.
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    axis = (math.nextafter(2.**-30, 0.), math.nextafter(2.**-56, 0.), 1.)
    second = Cylinder((0., 2., 0.), axis, (1., 0., 0.), 1., 4.)
    a1 = [Fraction(float(x)) for x in first.axis]
    a2 = [Fraction(float(x)) for x in second.axis]
    c = [a1[1]*a2[2]-a1[2]*a2[1], a1[2]*a2[0]-a1[0]*a2[2], a1[0]*a2[1]-a1[1]*a2[0]]
    assert sum(x*x for x in c) < Fraction(_FOLD_CROSS_FLOOR)
    assert _fold_undecidable(first, second) == {} and _fold_undecidable(second, first) == {}


@pytest.mark.parametrize("exponent", [27, 28])
def test_a_stored_edge_is_accepted_only_within_the_exact_distance(exponent):
    # Codex predicate probe: a straight shared edge at exact distance sqrt(1 + 2^-2e) > 1 from the origin; its float
    # norm rounds to 1.0, and the edge was accepted at tolerance 1.
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.batch_intersections import _stored_edge_through
    d = 2.**-exponent
    curve = LinePath((1., d, 0.), (1., d, 1.))
    q = SimpleNamespace(boundaries=((SimpleNamespace(curve=curve, source_edge="a"),),))
    assert not _stored_edge_through(q, q, (0., 0., 0.), 1.)
    assert _stored_edge_through(q, q, (0., 0., 0.), math.nextafter(1., 2.))


def _shared_line(start, end):
    from anygeometry.arrangement_geometry import LinePath
    curve = LinePath(start, end)
    return SimpleNamespace(boundaries=((SimpleNamespace(curve=curve, source_edge="a"),),))


@pytest.mark.parametrize("exponent", [46, 44])
def test_a_stored_edge_candidate_is_not_lost_to_endpoint_snapping(exponent):
    # Codex r8 medium: the edge reaches distance exactly 1 at t = d, but its end t = 0 (exact distance
    # sqrt(1 + d^2) > 1) passed the float norm, so t = d was snapped to 0 and the edge was rejected.
    from anygeometry.batch_intersections import _stored_edge_through
    d = 2.**-exponent
    q = _shared_line((1., d, 0.), (1., d-1., 0.))
    assert _stored_edge_through(q, q, (0., 0., 0.), 1.)


def test_a_stored_line_is_decided_on_its_exact_clamped_minimum():
    # The exact segment from (1, d, 0) to (1, d - 1, 0) passes at exact distance 1 from the origin; a ball just
    # under 1 misses it, and an edge that stops short of the foot (ends at distance sqrt(1 + d^2)) is rejected.
    from anygeometry.batch_intersections import _stored_edge_through
    d = 2.**-46
    q = _shared_line((1., d, 0.), (1., d-1., 0.))
    assert not _stored_edge_through(q, q, (0., 0., 0.), math.nextafter(1., 0.))
    short = _shared_line((1., d, 0.), (1., 2*d, 0.))
    assert not _stored_edge_through(short, short, (0., 0., 0.), 1.)


def test_a_rounded_evaluation_off_the_stored_segment_is_no_witness():
    # Codex r12 high: the unsnapped parameter of this line evaluates onto the unit ball by rounding, but the exact
    # minimum squared distance of the stored segment exceeds 1 (by about 6e-30).
    from anygeometry.batch_intersections import _stored_edge_through
    q = _shared_line((1., 8., 0.), (1.+2.**-52, 7., 0.))
    assert not _stored_edge_through(q, q, (0., 8.-2.**-46, 0.), 1.)


def test_a_non_finite_contact_point_has_no_stored_edge_witness():
    # Codex r12 medium: the ellipse inversion raised ValueError on a NaN query; no witness exists (the caller refuses
    # typed).
    from anygeometry.arrangement_geometry import EllipticArc
    from anygeometry.batch_intersections import _stored_edge_through
    arc = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., 1.)
    q = SimpleNamespace(boundaries=((SimpleNamespace(curve=arc, source_edge="a"),),))
    assert not _stored_edge_through(q, q, (math.nan, 0., 0.), 1.)


def _tilted_round_double_pair(swap):
    # Codex r8 high 1: radials tilted by 2^-100, windows (0, 0.4). Equal radii, axes meeting at a point: the exact round
    # model has two double folds, but the round verdict refuses before its fold check (root isolation).
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (2.**-100, 1., 0.), 1., 4., 0., .4)
    second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., -2.**-100), 1., 4., 0., .4)
    return (second, first) if swap else (first, second)


def _decision_43_pair(swap):
    import numpy as np
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (0., 1., 0.), 1., 4., -.2, .4)
    second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 0.), float(np.nextafter(1., 2.)), 4., -.2, .4)
    return (second, first) if swap else (first, second)


@pytest.mark.parametrize("swap", [False, True])
def test_a_round_double_fold_behind_a_refusing_verdict_takes_no_mitre(swap):
    # Owner decision 87: the double fold is decided exactly from the pair alone, even when the verdict refuses.
    from anygeometry.r4_legacy_nonparallel_cylinders import exact_nonparallel_verdict
    from anygeometry.r4_round_cylinder import RoundCylinderRefusal
    first, second = _tilted_round_double_pair(swap)
    with pytest.raises(RoundCylinderRefusal):
        exact_nonparallel_verdict(first, second)
    assert undecidable_contact(first, second, tolerance=1e-10) is None


@pytest.mark.parametrize("swap", [False, True])
def test_the_decision_43_mitre_is_offered_in_both_orders(swap):
    # Owner decisions 43 and 87: the verdict refuses here too, but the exact pair has no double fold (r2 = 1 + 2^-52),
    # so the stated mitre stays in both face orders.
    from anygeometry.r4_legacy_nonparallel_cylinders import exact_nonparallel_verdict
    from anygeometry.r4_round_cylinder import RoundCylinderRefusal
    first, second = _decision_43_pair(swap)
    with pytest.raises(RoundCylinderRefusal):
        exact_nonparallel_verdict(first, second)
    contact = undecidable_contact(first, second, tolerance=1e-10)
    assert contact.admitted and contact.support is not None and len(contact.support.curves) == 2
