"""R4 final fix round 3 (Codex R2 Medium, quadric_supports._coaxial_rings): with a context on, main's legacy ring is
not constructed, so a section the exact route proves empty is published empty instead of raising while main's
discarded ellipse is built. Fails on a199ab4 (GeometryError from the legacy basis norm).
"""

import pytest

from anygeometry import GeometryError
from anygeometry.quadric_supports import cone_support
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.surfaces import Cone, Cylinder


def _pair():
    frame = ((0, 0, 0), (0, 0, 1), (1, 0, 0))
    return Cone(*frame, 0., 1., 1., 0., .25), Cylinder(*frame, 1e-90, 1., 1., .25)


@pytest.mark.parametrize("context", [experimental_trim_membership, experimental_angular_patch])
def test_context_on_empty_coaxial_section_does_not_build_main_ring(context):
    cone, cylinder = _pair()
    with context():
        result = cone_support(cone, cylinder, tolerance=0.)
    assert not (result.curves or result.points or result.segments or result.coincident)


def test_contexts_off_keeps_main_raise_on_the_underflowing_ring():
    # Main builds the same ellipse and raises; decision 111 keeps that with both contexts off.
    cone, cylinder = _pair()
    with pytest.raises(GeometryError):
        cone_support(cone, cylinder, tolerance=0.)
