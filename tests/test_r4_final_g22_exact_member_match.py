"""R4 exact-rational redesign, Task S (owner decisions 120-123): GPT-6.3 Astra round-7 findings 3-5.

3. A rotated cylinder axis let the common axial translation of two coordinates pay for the radial error of an
   end-window station (no single coordinate was "inert"), so a whole-segment-outside line got a contact.
4. ``_match_branch`` charged ``64 u * magnitude`` on top of its reach, so a far translated coordinate paid for a
   5.12e-10 separation of a scaled branch (tolerance 1e-12).
5. ``curve_quadric_roots`` keyed its memo by the entry state while certification read the live state: a
   callback that closed an angular-patch context mid-solve stored an OFF answer under the ON key.

The accept rule is now rule S1-b: ``sum_i max(0, |P_i - C_i| - ulp(C_i)/2) <= tol`` in exact arithmetic, and one
snapshot of the R4 context state serves a whole solve.  The regression tests below fail on afde2e3; the control
tests (ordinary on-contact stations at ``tol > 0``) pass on both.
"""

from contextlib import ExitStack

import numpy as np
import pytest

from anygeometry.arrangement_geometry import BezierPath, EllipticArc, LinePath
from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.quadric_events import _legacy_curve_quadric_roots, curve_quadric_roots
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal
from anygeometry.surfaces import Cylinder, Plane

Z0 = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))
Y0 = Plane((0, 0, 0), (0, 0, 1), (1, 0, 0))
UNIT = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2)


# -- finding 3: rotated axis ------------------------------------------------------

def test_rotated_axis_translation_does_not_pay_for_a_radial_error():
    # the whole segment lies outside the unit cylinder about (0, 1, 1); afde2e3 returned (0.9999999999999998,),
    # whose point has radius 1.03125
    k = 2.**45
    line = LinePath((111070000000000., k, k), (1.001, k, k))
    rotated = Cylinder((0, 0, 0), (0, 1, 1), (1, 0, 0), 1, 2)
    with pytest.raises(R4MemberSupportRefusal):
        curve_quadric_roots(line, rotated, tolerance=1e-12)


# -- finding 4: _match_branch -----------------------------------------------------

def _scaled_branch(z_shift):
    arc = QuadricIntersectionCurve(UNIT, Z0, 5e-13, .1)
    return arc.transformed(((1, 0, 0, 0), (0, 1024, 0, 0), (0, 0, 1, z_shift), (0, 0, 0, 1)))


@pytest.mark.parametrize("z_shift", [2.**20, 0.])
def test_branch_far_coordinate_does_not_pay_for_a_separation(z_shift):
    # minimum separation from y = 0 is 5.12e-10 > tol; afde2e3 returned (0.0,) with the z translation
    with pytest.raises(R4MemberSupportRefusal):
        curve_quadric_roots(_scaled_branch(z_shift), Y0, tolerance=1e-12)


# -- finding 5: memo under a context toggled mid-solve ----------------------------

def _arc():
    return QuadricIntersectionCurve(UNIT, Z0, 0, .1)


def test_callback_toggling_a_context_does_not_poison_the_memo():
    sphere = QuadricSupport.sphere((0, 0, 0), 1)
    stack = ExitStack()
    stack.enter_context(experimental_angular_patch())

    def callback():
        stack.close()                   # the angular patch is switched off at the first poll
        return False

    try:
        with pytest.raises(R4MemberSupportRefusal):    # the solve keeps its entry (ON) state throughout
            curve_quadric_roots(_arc(), sphere, tolerance=1e-12, cancellation_check=callback)
    finally:
        stack.close()
    with experimental_angular_patch(), pytest.raises(R4MemberSupportRefusal):
        curve_quadric_roots(_arc(), sphere, tolerance=1e-12)    # afde2e3: the cached OFF answer None
    assert curve_quadric_roots(_arc(), sphere, tolerance=1e-12) is None     # contexts off: main's answer


# -- controls: ordinary on-contact stations at tol > 0 keep main's answer ----------

@pytest.mark.parametrize("curve", [
    LinePath((-2, .25, .5), (2, .25, .5)),
    LinePath((0, 0, -1), (3, 0, 4)),
    BezierPath(((-2, -.5, 0), (0, 2, .5), (2, -.5, 1))),
    EllipticArc((.5, 0, .25), (1, 0, 0), (0, 1, 0), 0., 6.),
])
@pytest.mark.parametrize("tolerance", [1e-12, 1e-9, 1e-6])
def test_ordinary_stations_are_still_published(curve, tolerance):
    main = _legacy_curve_quadric_roots(curve, QuadricSupport.from_surface(UNIT), tolerance, None)[0]
    assert main is not None and len(main) > 0
    assert curve_quadric_roots(curve, UNIT, tolerance=tolerance) == main


@pytest.mark.parametrize("tolerance", [1e-12, 1e-9])
def test_ordinary_rotated_axis_stations_are_still_published(tolerance):
    rotated = Cylinder((.25, -.5, .75), (0, 1, 1), (1, 0, 0), 1, 2)
    line = LinePath((-3, 0, 0), (3, .5, .25))
    main = _legacy_curve_quadric_roots(line, QuadricSupport.from_surface(rotated), tolerance, None)[0]
    assert main is not None and len(main) == 2
    assert curve_quadric_roots(line, rotated, tolerance=tolerance) == main


def test_ordinary_branch_station_is_still_published():
    plane = Plane((0, 0, 0), (0, 0, 1), (np.cos(.05), np.sin(.05), 0))     # cuts the arc at angle .05
    main = tuple(_legacy_curve_quadric_roots(_arc(), QuadricSupport.from_surface(plane), 1e-9, None))
    assert len(main) == 1 and 0 < main[0] < 1
    assert curve_quadric_roots(_arc(), plane, tolerance=1e-9) == main
