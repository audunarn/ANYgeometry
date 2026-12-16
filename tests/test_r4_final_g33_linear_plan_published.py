"""R4 final fix G33 (final-fix round 18; finding rev/out_17.txt): with both R4 contexts off, a LINEAR-PLAN
QuadricIntersectionCurve trace (a plane cut, ``s = -C/B``) whose exact-branch certificate refuses (e.g. its
tangent-half-angle chart cannot cross ``u = pi``) is proved by its published points, as a quadric cut of the same
geometry is since G30/G32: the linear plan no longer excludes ``_clamped_radical_on_face(..., published=True)``, which
bounds the evaluator's float quotient ``-c/b`` and charges the published point against the ruling carrier. A trace off
the face still refuses."""
import numpy as np
import pytest

from anygeometry import Cylinder
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry import material_arrangement as _ma
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _clip_intervals
from anygeometry.quadric_algebra import EllipticRuledSupport, QuadricSupport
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


# out_17: an EllipticRuledSupport of orthonormal horizontal section (the unit z-cylinder, oblique basis) cut by the
# plane z = 1; the face is the unit z-cylinder, not admitted as a partial source. Main 601baa9, both contexts off.
_FACE = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2, -1, 2)
_FIRST = EllipticRuledSupport((0, 0, 0), (-.6, -.8, .5), (.8, -.6, 0), (0, 0, 1))
_PLANE = QuadricSupport("plane", (0., 0., 1.), (0., 0., 1.))
_MAIN = {3.: ((0.0, 0.5357435889704509),), -3.3: ((0.0, 0.5777803210214849),)}


def _curve(start, transform=None):
    if transform is None:
        return QuadricIntersectionCurve(_FIRST, _PLANE, start, .4, 1)
    return QuadricIntersectionCurve(_FIRST, _PLANE, start, .4, 1, transform=transform)


@pytest.mark.parametrize("start", [3., -3.3])
@pytest.mark.parametrize("tolerance", [1e-9, 1e-6])
def test_plane_cut_across_pi_is_proved_by_its_published_points(start, tolerance):
    assert _curve(start).plan().linear
    assert _clip_intervals(_domain(_FACE), _curve(start), tolerance, lambda: None) == _MAIN[start]   # 9937cc6 refused


def test_the_equivalent_quadric_cut_was_already_proved():
    """``z^2 - 1 = 0``, positive branch: the same points through a nonlinear plan (G30/G32)."""
    second = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., 0., 0.), constant=-1.)
    curve = QuadricIntersectionCurve(_FIRST, second, 3., .4, 1)
    assert not curve.plan().linear
    assert _clip_intervals(_domain(_FACE), curve, 1e-9, lambda: None) == _MAIN[3.]


def test_transformed_plane_cut_is_proved():
    """A quarter turn about the face axis (exact signed permutation) keeps the face; the face is rotated with it."""
    transform = ((0., -1., 0., 0.), (1., 0., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    face = Cylinder((0, 0, 0), (0, 0, 1), (0, 1, 0), 1, 2, -1, 2)
    assert _ma._clamped_radical_on_face(_curve(3., transform), face, 1e-9, published=True)


def test_published_proof_applies_to_linear_plans():
    assert _ma._published_proof_applies(_curve(3.), _FACE)
    assert _ma._clamped_radical_on_face(_curve(3.), _FACE, 1e-9, published=True)


def test_plane_cut_off_the_face_still_refuses():
    """Fail-closed: the same trace against a face of radius 1 + 1e-6 is off it by 1e-6 > 1e-9."""
    face = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1+1e-6, 2, -1, 2)
    assert not _ma._clamped_radical_on_face(_curve(3.), face, 1e-9, published=True)
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(_domain(face), _curve(3.), 1e-9, lambda: None)

