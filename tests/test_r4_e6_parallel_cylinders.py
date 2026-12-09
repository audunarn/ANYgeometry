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
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 1e-12, 1.)
    second = Cylinder((2., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 3., 1.)
    with pytest.raises(ParallelCylinderCertificateRefusal, match=r"record_count \(published 1, exact 0\)"):
        cylinder_cylinder_support(first, second)


def test_ordinary_parallel_pairs_keep_their_records():
    coaxial = cylinder_cylinder_support(Cylinder((0., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 2.),
                                        Cylinder((0., 0., 1.), (0., 0., 1.), (C, S, 0.), 1., 2.))
    assert coaxial.coincident
    secant = cylinder_cylinder_support(Cylinder((0., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 1.),
                                       Cylinder((1., 0., 0.), (0., 0., 1.), (C, S, 0.), 1., 1.))
    assert len(secant.segments) == 2 and not secant.points
