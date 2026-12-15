"""R4 final fix G32 (owner decisions 127-129, final-fix round 17; finding rev/out_16.txt): with both R4 contexts off,
an UNTRANSFORMED linear QuadricIntersectionCurve/BezierQuadricCurve trace whose exact-branch certificate refuses is
still proved by its published points (``_clamped_radical_on_face(..., published=True)``), as a transformed one is
since G30: the identity transform no longer excludes the proof, and the published proof never takes the G27
first-support shortcut. A trace off the face still refuses."""
import numpy as np
import pytest

from anygeometry import Cylinder
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry import material_arrangement as _ma
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _clip_intervals
from anygeometry.quadric_algebra import EllipticRuledSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal


def _domain(support):
    """A sector of the Cylinder ``support`` bounded by its own arcs and rulings, no admitted partial-trim source."""
    o, a, r = (np.asarray(v, dtype=float) for v in (support.origin, support.axis, support.radial_direction))
    a, r = a/np.linalg.norm(a), r/np.linalg.norm(r)
    c = np.cross(a, r)
    r0 = float(support.radius)
    h, start, sweep = float(support.height), float(support.start_angle), float(support.sweep_angle)
    lower = EllipticArc(tuple(o), tuple(r0*r), tuple(r0*c), start, sweep)
    upper = EllipticArc(tuple(o+h*a), tuple(r0*r), tuple(r0*c), start+sweep, -sweep)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, support, loops, _default_partial_trim=(None, loops))


# out_16: an EllipticRuledSupport of orthonormal horizontal section (the unit z-cylinder, oblique basis) cut by an
# x-cylinder of radius 1.6 through the origin; the face is the unit z-cylinder, not admitted as a partial source.
_FACE = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2, -1, 2)
_MAIN = ((0.0, 0.181761954995969),)        # main 601baa9, both contexts off


def _curve(drop=0., shift=(0., 0., 0.)):
    first = EllipticRuledSupport((0, 0, -drop), (.6, .8, .5), (-.8, .6, 0), (0, 0, 1))
    second = Cylinder((-3, 0, -drop), (1, 0, 0), (0, 1, 0), 1.6, 6, -3.1, 6.2)
    if not drop and not any(shift):
        return QuadricIntersectionCurve(first, second, 0, .4, 1)
    transform = tuple((float(i == 0), float(i == 1), float(i == 2), float(shift[i]+(drop if i == 2 else 0)))
                      for i in range(3))+((0., 0., 0., 1.),)
    return QuadricIntersectionCurve(first, second, 0, .4, 1, transform=transform)


@pytest.mark.parametrize("tolerance", [1e-9, 1e-6])
def test_untransformed_trace_is_proved_by_its_published_points(tolerance):
    assert _clip_intervals(_domain(_FACE), _curve(), tolerance, lambda: None) == _MAIN     # dd8620d refused


def test_the_same_geometry_transformed_was_already_proved():
    result = _clip_intervals(_domain(_FACE), _curve(drop=.125), 1e-9, lambda: None)
    assert len(result) == 1 and result[0][0] == 0 and abs(result[0][1]-_MAIN[0][1]) < 1e-12


def test_published_proof_applies_to_untransformed_linear_traces():
    assert _ma._published_proof_applies(_curve(), _FACE)
    assert _ma._clamped_radical_on_face(_curve(), _FACE, 1e-9, published=True)


def test_untransformed_trace_off_the_face_still_refuses():
    """Fail-closed: the same trace against a face of radius 1 + 1e-6 is off it by 1e-6 > 1e-9."""
    face = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1+1e-6, 2, -1, 2)
    assert not _ma._clamped_radical_on_face(_curve(), face, 1e-9, published=True)
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(_domain(face), _curve(), 1e-9, lambda: None)
