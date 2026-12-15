"""R4 final fix round 3 (decision 115): Codex round-2 findings on r4_legacy_member_support.

Each test fails on a199ab4 (main's ``None`` or station was certified without a sound proof); the fixed
certifier refuses with the typed ``R4MemberSupportRefusal``.
"""

import pytest

from anygeometry.arrangement_geometry import LinePath
from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_legacy_member_support import (R4MemberSupportRefusal, certify_branch_support,
                                                  certify_cylinder_support)
from anygeometry.surfaces import Cylinder, Plane

Z0 = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))


def test_gradient_band_does_not_subtract_the_rounded_first_support_equation():
    # stored radial direction (.6, .8, 0) is not exactly unit: the exact rulings are off the nominal cylinder
    # x^2 + y^2 = 1, so subtracting it erased the frame error; exact |Q|/|grad Q| = 2.22e-17 > tol 1e-18
    curve = QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (.6, .8, 0), 1, 2), Z0, 0, 1e-19)
    sphere = QuadricSupport("general", matrix=(1, 0, 0, 0, 1, 0, 0, 0, 1), linear=(0, 0, 0), constant=-1.)
    with pytest.raises(R4MemberSupportRefusal, match="first-order tolerance band"):
        curve.roots_on(sphere, tolerance=1e-18)


def test_first_order_band_does_not_certify_a_remote_quadric():
    # every real point of x^2 + y^2 + 1e-12 - 1e-12 z^2 = 0 has |z| >= 1; the radius-1e-6 branch at z = 0 is
    # at least one unit away, yet |Q| = 2e-12 <= tol |grad Q| = 2.2e-12
    curve = QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1e-6, 2), Z0, 0, 1)
    remote = QuadricSupport("general", matrix=(1, 0, 0, 0, 1, 0, 0, 0, -1e-12), linear=(0, 0, 0),
                            constant=1e-12)
    with pytest.raises(R4MemberSupportRefusal, match="first-order tolerance band"):
        certify_branch_support(curve, remote, 1.1e-6, None, lambda: None)
    with pytest.raises(R4MemberSupportRefusal):
        curve.roots_on(remote, tolerance=1.1e-6)


def test_end_window_root_is_not_matched_by_an_interior_station():
    # the positive root t = 1/(1 - 2^-51) lies just past the end; the midpoint is half a unit off the cylinder,
    # while the 2^50 axial coordinate inflates the distance allowance
    line = LinePath((0., 0., 2.**50), (1-2.**-51, 0., 2.**50))
    cylinder = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2**51)
    with pytest.raises(R4MemberSupportRefusal, match="do not correspond"):
        certify_cylinder_support(line, cylinder, 1e-12, (.5,), lambda: None)
