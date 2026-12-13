"""R4 final-fix G4/G5: crashes and a missed band violation (findings B5, C3, B2)."""
from fractions import Fraction as F
from math import pi

import pytest

from anygeometry import Cylinder, GeometryModel
from anygeometry.analytic_roots import _value
from anygeometry.arrangement_geometry import BezierPath, LinePath
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_support_events import _cone_band_polynomial, _violates_polynomial_band
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.surfaces import Cone


def _quarter_cylinder():
    model = GeometryModel()
    points = [(x, y, z) for z in (0, 2) for x, y in ((5, 0), (4, 3), (0, 5))]
    a, b, c, d, e, f = model.add_points(points)
    bottom, side, top = model.add_arc(a, b, c), model.add_line(c, f), model.add_arc(d, e, f)
    uses = tuple(OrientedEdge(edge, forward) for edge, forward in
                 ((bottom, True), (side, True), (top, False), (model.add_line(a, d), False)))
    face = model.add_face_from_loop(uses, surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5, 2, 0, 1.7))
    return model, face


@pytest.mark.parametrize("contexts", [False, True])
def test_b5_constant_bezier_is_a_station_not_an_index_error(contexts):
    # Main answers True with the contexts off; a1881d9 raised IndexError on both routes.
    model, face = _quarter_cylinder()
    with (experimental_trim_membership() if contexts else _null()):
        domain = MaterialDomain.from_model(model, face)
        assert domain.contains(BezierPath(((4., 3., 1.),)), .5, 1e-8) is True


def _oblique_face():
    model = GeometryModel()
    a, b, c, d, e = model.add_points([(65, 0, 0), (39, 52, 0), (0, 65, 0), (65, 0, 1+65/512), (0, 65, 1)])
    cap = model.add_curve(d, e, EllipticArc((0, 0, 1), (65, 0, 65/512), (0, 65, 0), 0, pi/2))
    uses = tuple(OrientedEdge(edge, forward) for edge, forward in
                 ((model.add_arc(a, b, c), True), (model.add_line(c, e), True), (cap, False),
                  (model.add_line(a, d), False)))
    face = model.add_face_from_loop(uses, surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 65, 2, 0, pi/2))
    return model, face


def test_c3_oblique_cap_candidates_with_a_vanishing_leading_coefficient():
    # The residual's quadratic coefficient is exactly 0 for this target, so the
    # derivative polynomial is shorter; a1881d9 raised ValueError from a strict zip.
    # The contexts-off route of this face is G1's (model.py); only the R4 route is checked here,
    # against main's contexts-off answer (the routes' foot points differ by about 2.6e-12).
    model, face = _oblique_face()
    with experimental_trim_membership(), experimental_angular_patch():
        on = model.project_to_face(face, (0, 65, 2))
    assert tuple(on[0]) == pytest.approx((0.0019531175459551284, 64.9999999706564, 1.000003814682707), abs=1e-9)
    assert on[2] == pytest.approx(0.9999980926568245, abs=1e-12)


def _frustum_band():
    model = GeometryModel()
    points = [(k*x, k*y, z) for k, z in ((1, 0), (2, 5)) for x, y in ((5, 0), (4, 3), (0, 5))]
    a, b, c, d, e, f = model.add_points(points)
    edges = model.add_arc(a, b, c), model.add_line(c, f), model.add_arc(d, e, f), model.add_line(a, d)
    uses = tuple(OrientedEdge(i, on) for i, on in zip(edges, (True, True, False, False)))
    support = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 5, 10, 5, 0, pi/2)
    face = model.add_face_from_loop(uses, surface=support)
    eps = 2.**-110
    with experimental_trim_membership(), experimental_angular_patch():
        domain = MaterialDomain.from_model(model, face)
        _, band = _cone_band_polynomial(((3.75, 0, 0), (0, 1, eps)), (1, 0), domain.support, .875)
    return model, face, band, eps


def test_b2_band_violation_between_an_exact_root_and_a_shared_enclosure_endpoint():
    from anygeometry.member_arrangements import _face_hits

    model, face, band, eps = _frustum_band()
    # Exact facts: the band is zero at 0 and negative at 2**-110, so the line
    # leaves the support band and must not be certified as a whole member.
    assert _value(band, F(0)) == 0 and _value(band, F(eps)) < 0
    assert _violates_polynomial_band(band, lambda: None) is True
    with experimental_trim_membership(), experimental_angular_patch():
        domain = MaterialDomain.from_model(model, face)
        hits = _face_hits(LinePath((3.75, 0., 0.), (3.75, 1., eps)), domain, .875, lambda: None)
    assert hits is not None


@pytest.mark.parametrize("coefficients, root, expected", [
    ((0, 0, 1), 0, False),        # x**2 touches zero from above
    ((0, 0, -1), 0, True),        # -x**2 is negative on both sides
    ((0, 0, 0, 1), 0, True),      # x**3 is negative on the left
    ((0, 0, 0, -1), 0, True),     # -x**3 is negative on the right
    ((0, 1), 0, True),            # x is negative on the left
])
def test_one_sided_sign_at_an_exact_interior_root(coefficients, root, expected):
    from anygeometry.r4_support_events import _negative_beside_root

    coefficients = tuple(map(F, coefficients))
    assert _negative_beside_root(coefficients, F(root), F(-1), F(1)) is expected


def test_one_sided_sign_ignores_the_side_outside_the_interval():
    from anygeometry.r4_support_events import _negative_beside_root

    x = (F(0), F(1))
    assert _negative_beside_root(x, F(0), F(0), F(1)) is False
    assert _negative_beside_root(tuple(-c for c in x), F(0), F(-1), F(0)) is False


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
