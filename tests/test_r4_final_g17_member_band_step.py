"""R4 final fix round 5 (decision 116): Codex round-4 finding on r4_legacy_member_support.

The branch gradient-band proof took the full tolerance as its Taylor step, so its quadratic remainder
``tol^2 N`` outgrew the gradient term once ``tol > |grad Q|/(2N)``: exact first-support membership was
answered at a small tolerance and refused at a larger one.  The proof now takes the step actually needed
(the vertex of the convex bound), so a growing tolerance never turns a proved branch into a refusal, while
a remote quadric is still refused.  The first test fails on 53fd5fd.
"""

import pytest

from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal
from anygeometry.surfaces import Cylinder, Plane

Z0 = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))


def _curve(radius, sweep):
    return QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), radius, 2), Z0, 0, sweep)


@pytest.mark.parametrize("tolerance", [1e-12, 1e-8, 1e-3, 1.0])
def test_first_support_membership_is_monotone_in_the_tolerance(tolerance):
    curve = _curve(2.**-30, .1)
    assert curve.roots_on(curve.first.quadric(), tolerance=tolerance) is None


def test_remote_quadric_is_still_refused_beyond_the_vertex_step():
    # x^2 + y^2 + 1e-12 - 1e-12 z^2 has no real point near the radius-1e-6 circle at z = 0
    general = QuadricSupport("general", matrix=(1, 0, 0, 0, 1, 0, 0, 0, -1e-12), linear=(0, 0, 0),
                             constant=1e-12)
    with pytest.raises(R4MemberSupportRefusal):
        _curve(1e-6, 1).roots_on(general, tolerance=1.1e-6)
