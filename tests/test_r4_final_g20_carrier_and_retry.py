"""R4 final fix G20 (owner decision 119, round 7, GPT-6.3 Astra findings on b9e9852): the contexts-off query-carrier
check of material_arrangement charges every world coordinate (G18's axial exclusion withdrawn), applies an on-face
evaluation check to every query curve type, and the arrangement's main-route retry never swallows an exception that
escaped the caller's own callback."""
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve, GeometryError
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Plane


def _sector(shift=(0., 0., 0.), start=0.):
    """A unit z-axis cylinder sector (angles [start, start+.8], heights [0, 1]) moved by ``shift``, bounded by its own
    arcs and rulings, without an admitted partial-trim certificate (both R4 contexts off)."""
    x, y, z = shift
    support = Cylinder((x, y, z), (0, 0, 1), (1, 0, 0), 1, 1, start, .8)
    lower = EllipticArc((x, y, z), (1, 0, 0), (0, 1, 0), start, .8)
    upper = EllipticArc((x, y, z+1), (1, 0, 0), (0, 1, 0), start+.8, -.8)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, support, loops, _default_partial_trim=(None, loops))


def test_axial_coordinate_cannot_round_an_exterior_station_onto_the_face():
    shift = (0., 0., 2.**30)
    domain = _sector(shift, start=-.4)
    other = Cylinder((0., 0., 2.**30+.5), (1, 0, 0), (0, 1, 0), .5+2.**-24, 1)
    branch = CylinderIntersectionCurve(domain.support, other, 0., .1, 1)
    # The exact station at angle 0 is at height .5 + .5 + 2**-24 above the sector base: 5.96e-8 above the upper
    # boundary (beyond the 1e-8 tolerance); its float evaluation rounds onto the boundary.
    assert float(branch.evaluate(0.)[2]) == 2.**30+1
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(branch, 0., 1e-8)                           # was (b9e9852): True


def test_large_axial_translation_limit_is_resolved():
    # G21 (decision 122c): the exact station check charges no axial coordinate, so this former documented
    # fail-closed limit (a refusal on afde2e3) now gets main's answer.
    shift = (0., 0., 2.**20)
    domain = _sector(shift, start=-.4)
    branch = CylinderIntersectionCurve(domain.support, Cylinder((0., 0., 2.**20+.5), (1, 0, 0), (0, 1, 0), .25, 1),
                                       0., .1, 1)
    assert tuple(branch.evaluate(0.)) == (1., 0., 2.**20+.75)
    assert domain.contains(branch, 0., 1e-8) is True


def _off_face_quadric():
    return QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 2, 1),
                                    Plane((0, 0, .5), (1, 0, 0), (0, 1, 0)), .35, .1)


@pytest.mark.parametrize("make", [_off_face_quadric,
                                  lambda: EllipticArc((0, 0, .5), (2, 0, 0), (0, 2, 0), .35, .1)],
                         ids=["quadric_intersection", "elliptic_arc"])
def test_off_face_trace_of_any_type_is_refused(make):
    domain, trace = _sector(), make()
    point = np.asarray(trace.evaluate(.5), dtype=float)
    assert abs(float(np.hypot(point[0], point[1]))-2.) < 1e-12      # one unit off the face
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(trace, .5, 1e-8)
    with pytest.raises(GeometryError):
        arrange_material(domain, (ArrangementPath(trace),), tolerance=1e-8)     # was (b9e9852): 3 cells


def test_on_face_trace_of_another_type_still_takes_the_main_route():
    domain = _sector()
    trace = EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), .35, .1)
    assert domain.contains(trace, .5, 1e-8) is True
    assert len(arrange_material(domain, (ArrangementPath(trace),), tolerance=1e-8).cells) >= 1


def test_retry_does_not_swallow_an_exception_from_the_callback():
    first, second = _sector(), replace(_sector(), face_id=2)
    calls = []

    def callback():
        if not calls:
            calls.append(1)
            with experimental_angular_patch():
                second.contains_uv((.5, .5), 1e-8)                  # refuses: contexts on, no admitted certificate
        return False
    with pytest.raises(TrimMembershipRefusal) as caught:
        arrange_material(first, (), tolerance=1e-8, cancellation_check=callback)     # was (b9e9852): one cell
    assert "face 2" in str(caught.value)
    assert len(arrange_material(first, (), tolerance=1e-8, cancellation_check=lambda: False).cells) == 1
