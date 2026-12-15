"""R4 final fix G30 (owner decisions 127-129, final-fix round 15; finding rev/out_14.txt): with both R4 contexts off,
a transformed linear QuadricIntersectionCurve on its first support keeps main's answer when the transform maps that
ruling carrier onto the face. A transform that does so EXACTLY (decided on the stored binary64 data: a signed
permutation fixing the carrier, offsets only along a Cylinder's own axis) is the identity for the first-support rule;
any other transform is charged in the face frame against the carrier itself (the face pulled back through the
transform minus the carrier's own function), not against the second support."""
import math

import numpy as np
import pytest

from anygeometry import Cone, Cylinder
from anygeometry.material_arrangement import _clip_intervals
from anygeometry.quadric_algebra import RuledSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from test_r4_final_g23_exact_station_and_branch import _sector

_B = Cylinder((-2, 0, 0), (1, 0, 0), (0, 1, 0), 1, 4, -3.1, 6.2)


def _affine(linear, offset):
    return tuple(tuple(float(v) for v in row)+(float(t),) for row, t in zip(linear, offset))+((0., 0., 0., 1.),)


def _rotation_z(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return ((c, -s, 0), (s, c, 0), (0, 0, 1))


_EYE = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_Z90 = ((0, -1, 0), (1, 0, 0), (0, 0, 1))


# The finding: radius-0.5 z-cylinder A (angles [-1, 1], heights [0, 2]), unit x-cylinder B through the origin; the
# trace translated by (0, 0, .25) stays on A exactly.

@pytest.mark.parametrize("tolerance", [1e-9, 1e-12])
@pytest.mark.parametrize("shift", [.25, -.25])
def test_axial_translation_keeps_mains_answer(shift, tolerance):
    domain = _sector((0, 0, 0), (0, 0, 1), (1, 0, 0), .5, 2, -1, 2)
    curve = QuadricIntersectionCurve(domain.support, _B, 0, .4, 1, transform=_affine(_EYE, (0, 0, shift)))
    assert _clip_intervals(domain, curve, tolerance, lambda: None) == ((0., 1.),)     # main; 50629c1 refused


# The class: rotations about the face's own axis, exact (signed permutation) or rounded (30, 90 degrees), with and
# without an axial translation, on the UNtransformed face.

@pytest.mark.parametrize("tolerance", [1e-9, 1e-12])
@pytest.mark.parametrize("linear,shift", [(_Z90, 0), (_rotation_z(30), 0), (_rotation_z(90), 0), (_rotation_z(30), .25)])
def test_rotation_about_the_face_axis_keeps_mains_answer(linear, shift, tolerance):
    domain = _sector((0, 0, 0), (0, 0, 1), (1, 0, 0), .5, 2, -3.1, 6.2)
    curve = QuadricIntersectionCurve(domain.support, _B, 0, .4, 1, transform=_affine(linear, (0, 0, shift)))
    assert _clip_intervals(domain, curve, tolerance, lambda: None) == ((0., 1.),)     # main; 50629c1 refused


def test_exact_preservation_is_decided_on_the_stored_data():
    from anygeometry.material_arrangement import _carrier_preserved
    a = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), .5, 2, -1, 2)
    first = RuledSupport.from_surface(a)

    def rows(linear, offset):
        return [[v for v in row[:4]] for row in _affine(linear, offset)[:3]]

    from fractions import Fraction
    exact = lambda m: [[Fraction(v) for v in row] for row in m]
    assert _carrier_preserved(exact(rows(_EYE, (0, 0, .25))), first, a)
    assert _carrier_preserved(exact(rows(_Z90, (0, 0, -256))), first, a)
    assert not _carrier_preserved(exact(rows(_rotation_z(30), (0, 0, 0))), first, a)    # cos, sin rounded
    assert not _carrier_preserved(exact(rows(_EYE, (.25, 0, 0))), first, a)             # moves off A
    assert not _carrier_preserved(exact(rows(((2, 0, 0), (0, 2, 0), (0, 0, 2)), (0, 0, 0))), first, a)
    moved = Cylinder((1, 0, 0), (0, 0, 1), (1, 0, 0), .5, 2, -1, 2)                     # onto, but x + 1 rounds
    assert not _carrier_preserved(exact(rows(_EYE, (1, 0, 0))), first, moved)
    cone = Cone((0, 0, -1), (0, 0, 1), (1, 0, 0), .8, .4, 2, -3.1, 6.2)
    ruled = RuledSupport.from_surface(cone)
    assert _carrier_preserved(exact(rows(_Z90, (0, 0, 0))), ruled, cone)
    assert not _carrier_preserved(exact(rows(_EYE, (0, 0, .25))), ruled, cone)           # moves the apex


def test_translation_off_the_face_still_refuses():
    """Fail-closed: a trace moved off its face by the transform is charged and refused (main keeps it)."""
    domain = _sector((0, 0, 0), (0, 0, 1), (1, 0, 0), .5, 2, -1, 2)
    curve = QuadricIntersectionCurve(domain.support, _B, 0, .4, 1, transform=_affine(_EYE, (1e-6, 0, 0)))
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, curve, 1e-9, lambda: None)


# The class on a face that is the transform's image of the first support (battery class: rotations about the face
# axis by 0.3 rad, about other axes, with translations): the exact-branch certificate refuses (the transform takes
# the branch off the stored carrier), so the trace's published points are bounded in the face frame.

def _image(support, linear, offset):
    linear = np.asarray(linear, dtype=float)
    origin = linear @ np.asarray(support.origin, dtype=float)+np.asarray(offset, dtype=float)
    axis, radial = linear @ np.asarray(support.axis, dtype=float), linear @ np.asarray(support.radial_direction, float)
    return tuple(origin), tuple(axis), tuple(radial)


def _rotation(axis, radians):
    u = np.asarray(axis, dtype=float)/np.linalg.norm(axis)
    k = np.array(((0, -u[2], u[1]), (u[2], 0, -u[0]), (-u[1], u[0], 0)))
    return tuple(map(tuple, np.eye(3)+math.sin(radians)*k+(1-math.cos(radians))*k@k))


@pytest.mark.parametrize("tolerance", [1e-9, 1e-6])
@pytest.mark.parametrize("linear,offset", [
    (_rotation((0, 0, 1), .3), (0, 0, 0)), (_rotation((0, 0, 1), .3), (1, 2, 3)), (_rotation((0, 0, 1), .3), (256, 0, 0)),
    (_rotation((1, 0, 0), math.pi/2), (0, 0, 0)), (_rotation((1, 1, 1), math.pi/6), (.25, .25, .25)),
    (_rotation((0, 1, 0), math.pi/6), (0, 0, 256))])
def test_trace_on_the_image_of_its_first_support_keeps_mains_answer(linear, offset, tolerance):
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -3.1, 6.2)
    second = Cylinder((-2, 0, .3), (1, 0, 0), (0, 1, 0), .5, 4, -3.1, 6.2)
    alpha = math.asin(.5)
    curve = QuadricIntersectionCurve(first, second, -.9*alpha, 1.8*alpha, 1, transform=_affine(linear, offset))
    origin, axis, radial = _image(first, linear, offset)
    domain = _sector(origin, axis, radial, 1, 1, -3.1, 6.2)
    assert _clip_intervals(domain, curve, tolerance, lambda: None) == ((0., 1.),)     # main; 50629c1 refused


def test_published_points_off_the_face_still_refuse():
    """Fail-closed: the published-point proof bounds the actual points; a face slightly off the image refuses."""
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -3.1, 6.2)
    second = Cylinder((-2, 0, .3), (1, 0, 0), (0, 1, 0), .5, 4, -3.1, 6.2)
    alpha = math.asin(.5)
    linear = _rotation((0, 0, 1), .3)
    curve = QuadricIntersectionCurve(first, second, -.9*alpha, 1.8*alpha, 1, transform=_affine(linear, (0, 0, 0)))
    origin, axis, radial = _image(first, linear, (0, 0, 0))
    domain = _sector(origin, axis, radial, 1+1e-6, 1, -3.1, 6.2)
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, curve, 1e-9, lambda: None)
