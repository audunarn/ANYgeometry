"""R4 final fix round 7 (owner decision 119): GPT-6.3 Astra round-6 findings on the member-support path.

1. ``curve_quadric_roots`` remembered a contexts-off answer (owner decision 111 routes) under a key without the
   R4 context state, so a later context-on query read it instead of refusing.
2. The match's rounding allowance was scaled by the contact's largest coordinate, so a far axial coordinate paid
   for a radial error of a whole-segment-outside line (a false contact).
3. The descending-full-turn fallback of ``cylinder_cylinder_support`` caught a refusal raised by the caller's
   cancellation callback as if the producer had raised it.

Each test fails on b9e9852.
"""

import pytest

from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.arrangement_geometry import LinePath
from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.quadric_events import curve_quadric_roots
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal
from anygeometry.r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.surfaces import Cylinder, Plane

Z0 = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))


def _arc():
    return QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2), Z0, 0, .1)


@pytest.mark.parametrize("context", [experimental_angular_patch, experimental_trim_membership])
def test_contexts_off_answer_is_not_read_under_a_context(context):
    sphere = QuadricSupport.sphere((0, 0, 0), 1)
    with context(), pytest.raises(R4MemberSupportRefusal):
        curve_quadric_roots(_arc(), sphere, tolerance=1e-12)
    assert curve_quadric_roots(_arc(), sphere, tolerance=1e-12) is None        # contexts off: main's answer
    with context(), pytest.raises(R4MemberSupportRefusal):
        curve_quadric_roots(_arc(), sphere, tolerance=1e-12)


@pytest.mark.parametrize("height", [2.**45, 0.])
def test_far_axial_coordinate_does_not_pay_for_a_radial_error(height):
    # the whole segment lies outside the unit cylinder; main's station 1 - 2 ulp evaluates at radius 1.03125
    line = LinePath((111070000000000., 0., height), (1.001, 0., height))
    unit = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2)
    with pytest.raises(R4MemberSupportRefusal):
        curve_quadric_roots(line, unit, tolerance=1e-12)


def _perpendicular_pair():
    return (Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4),
            Cylinder((-2, 0, 0), (1, 0, 0), (0, 1, 0), .5, 4))


def test_caller_refusal_in_the_callback_is_not_the_producers_descending_turn():
    polls = [0]

    def callback():
        polls[0] += 1
        if polls[0] == 885:
            raise NonparallelCylinderCertificateRefusal("descending_full_turn")
        return False

    with pytest.raises(NonparallelCylinderCertificateRefusal) as raised:
        cylinder_cylinder_support(*_perpendicular_pair(), cancellation_check=callback)
    assert raised.value.reason == "descending_full_turn" and polls[0] == 885
