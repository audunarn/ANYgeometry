"""R4 final fix G18 (owner decision 116, Codex round-5 finding on 4b6ff08): the contexts-off query-carrier check of
material_arrangement charges its rounding allowance only for the world coordinates that enter the radial distance
to the face's cylinder; a translation along an exactly axis-aligned cylinder axis does not shrink the tolerance,
while a translation in the radial plane still does (G16, fail closed)."""
import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
from anygeometry.r4_trim_membership import TrimMembershipRefusal


def _sector(shift):
    """A unit z-axis cylinder sector (angles [0, .8], heights [0, 1]) moved by ``shift``, bounded by its own arcs and
    rulings, without an admitted partial-trim certificate (both R4 contexts off)."""
    x, y, z = shift
    support = Cylinder((x, y, z), (0, 0, 1), (1, 0, 0), 1, 1, 0, .8)
    lower = EllipticArc((x, y, z), (1, 0, 0), (0, 1, 0), 0, .8)
    upper = EllipticArc((x, y, z+1), (1, 0, 0), (0, 1, 0), .8, -.8)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, support, loops, _default_partial_trim=(None, loops))


def _branch(domain, shift):
    x, y, z = shift
    return CylinderIntersectionCurve(domain.support, Cylinder((x, y, z+.5), (1, 0, 0), (0, 1, 0), .5, 1),
                                     .35, .1, 1)


@pytest.mark.xfail(strict=True, raises=TrimMembershipRefusal, reason=(
    "G20 (Codex R7 on b9e9852): G18's axial exclusion was unsound (an axial coordinate near 2**30 rounds an "
    "exterior station onto the face boundary) and is withdrawn; the over-refusal of a 2**20 axial translation is a "
    "documented fail-closed limit (tests/test_r4_final_g20_carrier_and_retry.py)."))
def test_axial_translation_does_not_shrink_the_carrier_tolerance():
    shift = (0., 0., 2.**20)
    domain = _sector(shift)
    branch = _branch(domain, shift)
    point = np.asarray(branch.evaluate(.5), dtype=float)
    assert float(np.hypot(point[0], point[1])) == 1.          # the station is exactly on the face's cylinder
    assert domain.contains(branch, .5, 1e-8) is True           # was: partial_trim_source (64 eps 2**20 allowance)
    origin = (0., 0., 0.)
    near = _sector(origin)
    assert near.contains(_branch(near, origin), .5, 1e-8) is True


def test_radial_plane_translation_still_refuses():
    shift = (2.**40, 0., 0.)
    domain = _sector(shift)
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(_branch(domain, shift), .5, 1e-8)
