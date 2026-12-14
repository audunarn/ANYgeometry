"""R4 final fix round 4 (decision 116): Codex round-3 finding on r4_legacy_member_support.

The first support's stored quadric is its nominal implicit equation; the branch lies on that support's
exact rulings (stored frame), which need not lie on the nominal equation.  So neither proportionality to
that equation nor equality with it is a proof of ``None``: the branch falls through to the distance proof.
Each test fails on 3d9de73 (``None`` was returned by the shortcut without a proof).
"""

import pytest

from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal
from anygeometry.surfaces import Cylinder, Plane

Z0 = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))


def _curve():
    # stored radial direction (.6, .8, 0) is not exactly unit: the exact ruling at angle 0 is ~2.22e-17
    # from the nominal cylinder x^2 + y^2 = 1
    return QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (.6, .8, 0), 1, 2), Z0, 0, 1e-19)


def test_quadric_proportional_to_the_nominal_first_support_is_not_identity():
    general = QuadricSupport("general", matrix=(2, 0, 0, 0, 2, 0, 0, 0, 0), linear=(0, 0, 0), constant=-2.)
    with pytest.raises(R4MemberSupportRefusal):
        _curve().roots_on(general, tolerance=1e-18)


def test_quadric_equal_to_the_nominal_first_support_is_not_identity():
    nominal = QuadricSupport("cylinder", (0, 0, 0), (0, 0, 1), 1.)
    with pytest.raises(R4MemberSupportRefusal):
        _curve().roots_on(nominal, tolerance=1e-18)


def test_ordinary_tolerance_still_answers_none_for_the_first_support():
    curve = _curve()
    general = QuadricSupport("general", matrix=(2, 0, 0, 0, 2, 0, 0, 0, 0), linear=(0, 0, 0), constant=-2.)
    assert curve.roots_on(general, tolerance=1e-9) is None
    assert curve.roots_on(QuadricSupport("cylinder", (0, 0, 0), (0, 0, 1), 1.), tolerance=1e-9) is None
    assert curve.roots_on(Z0, tolerance=1e-18) is None      # the exact second support stays identity
