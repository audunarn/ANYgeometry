"""R4 E6 slice 2: parallel cylinder pairs are proved against one exact round verdict, or refuse."""
import math

import pytest

from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.r4_legacy_parallel_cylinders import ParallelCylinderCertificateRefusal
from anygeometry.surfaces import Cylinder

# A rotated stored frame is not an exact rotation: such pairs take the legacy ``_parallel`` producer.
C, S = math.cos(.2), math.sin(.2)


def test_coaxial_radii_within_tolerance_are_not_coincident():
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 2.)
    second = Cylinder((0., 0., 0.), (0., 0., 1.), (C, S, 0.), 1.+4e-11, 2.)
    with pytest.raises(ParallelCylinderCertificateRefusal, match=r"coincidence \(published True, exact False\)"):
        cylinder_cylinder_support(first, second)


def test_axial_gap_below_tolerance_is_not_a_contact():
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 1.)
    second = Cylinder((1.5, 0., 1.+5e-11), (0., 0., 1.), (C, S, 0.), 1., 1.)
    with pytest.raises(ParallelCylinderCertificateRefusal, match=r"record_count \(published 2, exact 0\)"):
        cylinder_cylinder_support(first, second)


def test_r4_module_and_e6_verdict_must_agree():
    # Decision B consistency condition: exactly orthonormal frames take r4_parallel_cylinders, whose angular
    # station admits the tangent generator 1e-12 rad outside the first window; the exact round verdict excludes it.
    # Touching pipes, owner decision 2026-12-17: with an R4 context on the pair refuses; with both off the one
    # generator (1e-12 m outside the window, within the tolerance) is published unproved, as before R4.
    from anygeometry.r4_trim_membership import experimental_trim_membership
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 1e-12, 1.)
    second = Cylinder((2., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 3., 1.)
    with experimental_trim_membership():
        with pytest.raises(ParallelCylinderCertificateRefusal, match=r"record_count \(published 1, exact 0\)"):
            cylinder_cylinder_support(first, second)
    result = cylinder_cylinder_support(first, second)
    assert not result.curves and not result.coincident and len(result.points)+len(result.segments) == 1


def test_ordinary_parallel_pairs_keep_their_records():
    coaxial = cylinder_cylinder_support(Cylinder((0., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 2.),
                                        Cylinder((0., 0., 1.), (0., 0., 1.), (C, S, 0.), 1., 2.))
    assert coaxial.coincident
    secant = cylinder_cylinder_support(Cylinder((0., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 1.),
                                       Cylinder((1., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 1.))
    assert len(secant.segments) == 2 and not secant.points


@pytest.mark.parametrize("z", [0., 1.])
def test_distinct_generators_need_distinct_records(z):
    # Codex E6 r1 F4: at y = 2**53 two distinct secant generators (or contacts) round to identical records.
    first = Cylinder((0., 2.**53, 0.), (0., 0., 1.), (C, S, 0.), 5., 1., -3., 6.)
    second = Cylinder((math.nextafter(10., 0.), 2.**53, z), (0., 0., 1.), (C, S, 0.), 5., 1., -3., 6.)
    with pytest.raises(ParallelCylinderCertificateRefusal, match="published_records_collapse"):
        cylinder_cylinder_support(first, second, tolerance=1e-6)


def test_each_operand_patch_verdict_must_agree():
    # Codex E6 r2 F5: the first r4 patch test admits the tangent generator by slack, its exact window excludes it;
    # the second operand rejects it both ways, so only the per-operand comparison sees the disagreement.
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 2., -.2+1e-12, 1.)
    second = Cylinder((2., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 2., 0., 1.)
    with pytest.raises(ParallelCylinderCertificateRefusal, match="patch_verdict_disagrees"):
        cylinder_cylinder_support(first, second)


def test_closed_turn_admits_a_generator_just_past_the_float_end():
    # A generator about 1e-16 rad below 2 pi: outside the literal window [0, fl(2 pi)] (base refused), inside the
    # closed turn (|sweep| == fl(2 pi), R4 full-turn convention).
    centre = 2*math.cos(1.)
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2., 0., math.tau)
    second = Cylinder((centre*math.cos(-1.), centre*math.sin(-1.), 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.)
    assert len(cylinder_cylinder_support(first, second).segments) == 2
