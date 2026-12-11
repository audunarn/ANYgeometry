"""R4 E6 slice 3d: K6 ``undecidable_contact`` routing and decisions on exact data (owner decision 43)."""
import pytest

from anygeometry.analytic_supports import cylinder_cylinder_support, undecidable_contact
from anygeometry.errors import GeometryError
from anygeometry.surfaces import Cylinder


def _underflowing_tilt():
    first = Cylinder((0., 0., 0.), (2.**-600, 0., 1.), (0., 1., 0.), 1., 4., 0., 6.283185307179586)
    second = Cylinder((1., 0., 0.), (0., 0., 1.), (0., 1., 0.), 1., 4., 0., 6.283185307179586)
    return first, second


def test_an_exactly_nonparallel_pair_whose_float_cross_underflows_is_not_skipped():
    # Codex E6 class review item 11: a transverse tilt of 2^-600 has a float cross norm of zero. The support route
    # refuses it; K6 must not report "no undecidable fold" for it (exact cross routing).
    first, second = _underflowing_tilt()
    with pytest.raises(GeometryError):
        cylinder_cylinder_support(first, second)
    with pytest.raises(GeometryError):
        undecidable_contact(first, second)
    with pytest.raises(GeometryError):
        undecidable_contact(second, first)


def test_an_exact_near_miss_keeps_its_mitre_as_a_stated_approximation():
    # Owner decision 43. Perpendicular axes through one point, r2 = 1 + 2^-52: exactly a near miss (no double fold); the
    # branches pass 2 sqrt(2 * 2^-52) = 4.2e-8 apart at the contacts, where the mitre crosses. Main offers the mitre;
    # the disagreement lies inside every contact's reach ball (3.1e-5), where K6 requires a witness or refuses.
    import math

    import numpy as np
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (0., 1., 0.), 1., 4., -.2, .4)
    second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 0.), float(np.nextafter(1., 2.)), 4., -.2, .4)
    contact = undecidable_contact(first, second, tolerance=1e-10)
    assert contact.admitted and contact.support is not None and len(contact.support.curves) == 2
    gap = 2*math.sqrt(second.radius**2-1)
    assert 4.1e-8 < gap < 4.3e-8 and all(gap < reach for reach in contact.reaches)
