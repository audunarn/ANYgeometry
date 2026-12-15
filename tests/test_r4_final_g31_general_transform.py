"""R4 final fix G31 (owner decisions 127-129, final-fix round 16; findings rev/out_15.txt): with both R4 contexts off,
a linear QuadricIntersectionCurve trace keeps main's answer under ordinary affine transforms and supports. The
transform is read from its three affine rows only (the homogeneous row is no signed-permutation row); the face's
pulled-back function is compared with the plan's quadrics through exact candidate ratios (trace ratio, Frobenius
least squares, the transform's exact similarity scale ``s^2``), never only through a ratio of traces that cancels
(a Cone of slope near sqrt 2); and an EllipticRuledSupport carrier uses its own exact implicit cylinder."""
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import Cone, Cylinder
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry import material_arrangement as _ma
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _carrier_preserved, _clip_intervals
from anygeometry.quadric_algebra import EllipticRuledSupport, RuledSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal


def _domain(support):
    """A sector of ``support`` bounded by its own arcs and rulings, without an admitted partial-trim certificate."""
    o, a, r = (np.asarray(v, dtype=float) for v in (support.origin, support.axis, support.radial_direction))
    a, r = a/np.linalg.norm(a), r/np.linalg.norm(r)
    c = np.cross(a, r)
    if type(support) is Cylinder:
        r0 = r1 = float(support.radius)
    else:
        r0, r1 = float(support.radius_start), float(support.radius_end)
    h, start, sweep = float(support.height), float(support.start_angle), float(support.sweep_angle)
    lower = EllipticArc(tuple(o), tuple(r0*r), tuple(r0*c), start, sweep)
    upper = EllipticArc(tuple(o+h*a), tuple(r1*r), tuple(r1*c), start+sweep, -sweep)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, support, loops, _default_partial_trim=(None, loops))


def _affine(linear, offset):
    return tuple(tuple(float(v) for v in row)+(float(t),) for row, t in zip(linear, offset))+((0., 0., 0., 1.),)


_EYE = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_Z90 = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
_HEIGHT = 1.4142135
# out_15 findings 1 and 2: a z-cone of slope near sqrt 2 (its matrix trace 2 - slope^2 nearly cancels) cut by an
# x-cylinder through the origin.
_CONE = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 3, _HEIGHT, -.5, 3)
_XCYL = Cylinder((-3, 0, 0), (1, 0, 0), (0, 1, 0), 1.25, 6, -3.1, 6.2)


@pytest.mark.parametrize("tolerance", [1e-9, 1e-6])
@pytest.mark.parametrize("linear,offset", [
    (_Z90, (0, 0, 0)),                                     # finding 1: exact 90 degrees about the cone axis
    (((.5, 0, 0), (0, .5, 0), (0, 0, .5)), (0, 0, -_HEIGHT/4)),     # finding 2: homothety 1/2 about the apex
    (((.75, 0, 0), (0, .75, 0), (0, 0, .75)), (0, 0, -_HEIGHT/8)),  # homothety 3/4 about the apex
    (((-1, 0, 0), (0, -1, 0), (0, 0, 1)), (0, 0, 0))])     # 180 degrees about the axis
def test_cone_preserving_transform_keeps_mains_answer(linear, offset, tolerance):
    curve = QuadricIntersectionCurve(_CONE, _XCYL, 0, .25, 1, transform=_affine(linear, offset))
    face = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 3, _HEIGHT, -.05, 6.2)
    assert _clip_intervals(_domain(face), curve, tolerance, lambda: None) == ((0., 1.),)    # main; 50b394d refused


# out_15 finding 3: an EllipticRuledSupport with a tilted basis whose section is the circle of radius .5 (its
# ``radius`` property is the basis length sqrt .5), cut by a unit x-cylinder, on the radius-.5 z-cylinder face.
_TILTED = EllipticRuledSupport((0, 0, 0), (.5, 0, .5), (0, .5, 0), (0, 0, 1))
_UNIT_X = Cylinder((-3, 0, 0), (1, 0, 0), (0, 1, 0), 1, 6, -3.1, 6.2)
_FACE = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), .5, 2, -1, 2)


@pytest.mark.parametrize("tolerance", [1e-9, 1e-6])
@pytest.mark.parametrize("linear,offset", [(_EYE, (0, 0, .25)), (_EYE, (0, 0, 0)), (_Z90, (0, 0, .25))])
def test_elliptic_ruled_carrier_of_circular_section_keeps_mains_answer(linear, offset, tolerance):
    face = _FACE if linear == _EYE else Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), .5, 2, .5, 2)
    curve = QuadricIntersectionCurve(_TILTED, _UNIT_X, 0, .4, 1, transform=_affine(linear, offset))
    assert _clip_intervals(_domain(face), curve, tolerance, lambda: None) == ((0., 1.),)    # main; 50b394d refused


def test_elliptic_ruled_quadric_is_the_true_cylinder():
    m, l, c = _ma._ruled_quadric(_TILTED)
    # w = x u + y v + s a: x = 2 w_x, y = 2 w_y, so Q(w) = 4 (w_x^2 + w_y^2) - 1, zero on the radius-.5 circle
    assert m == [[4, 0, 0], [0, 4, 0], [0, 0, 0]] and l == [0, 0, 0] and c == -1


def test_carrier_check_reads_the_affine_rows_only():
    first = RuledSupport.from_surface(_CONE)
    exact = [[Fraction(v) for v in row] for row in _affine(_Z90, (0, 0, 0))]       # all four rows, as the caller has
    assert _carrier_preserved(exact, first, _CONE)
    shifted = [[Fraction(v) for v in row] for row in _affine(_Z90, (0, 0, .25))]
    assert not _carrier_preserved(shifted, first, _CONE)                          # moves the apex


def test_ratio_candidates_never_divide_by_a_cancelling_trace():
    slope = (Fraction(3)-1)/Fraction(_HEIGHT)
    cone = [[Fraction(int(i == j))-(i == j == 2)*(1+slope*slope) for j in range(3)] for i in range(3)]
    assert abs(sum(cone[i][i] for i in range(3))) < Fraction(1, 10**6)          # the trace nearly cancels
    pulled = [[v/4 for v in row] for row in cone]
    assert Fraction(1, 4) in _ma._ratio_candidates(pulled, cone)
    assert _ma._similarity_square([[Fraction(1, 2) if i == j else 0 for j in range(3)] for i in range(3)]) == Fraction(1, 4)
    assert _ma._similarity_square([[Fraction(1), 0, 0], [0, Fraction(1), 0], [0, 0, Fraction(2)]]) is None


def test_trace_off_the_face_still_refuses():
    """Fail-closed: a homothety about a point other than the apex moves the trace off the cone; it is refused."""
    curve = QuadricIntersectionCurve(_CONE, _XCYL, 0, .25, 1,
                                     transform=_affine(((.5, 0, 0), (0, .5, 0), (0, 0, .5)), (0, 0, 0)))
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(_domain(_CONE), curve, 1e-9, lambda: None)
    curve = QuadricIntersectionCurve(_TILTED, _UNIT_X, 0, .4, 1, transform=_affine(_EYE, (1e-6, 0, 0)))
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(_domain(_FACE), curve, 1e-9, lambda: None)
