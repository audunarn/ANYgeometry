"""R4 final fix G34 (final-fix round 19; finding rev/out_18.txt): with both R4 contexts off, a LINEAR-PLAN
QuadricIntersectionCurve trace (a plane cut) whose ruling carrier is NOT the face but meets it exactly in the cut
(tilted rulings over a circular section: the face function is ``F = mu Q1 + L2 M`` with ``Q1`` the carrier and ``L2``
the plane) is proved by its published points. G33 bounded ``F - mu Q1`` by term magnitudes, which loses the
cancellation the plane imposes (its constant term alone exceeds 0.4), and refused with partial_trim_source where main
answers. The published proof now also splits the carrier remainder exactly along the plane: ``D(x) = D(y) + delta
dD/dx_k(y) + delta^2 D_kk`` with ``y`` the point moved onto the plane along ``e_k`` and ``delta = L2(x) / L2_k``
bounded from the published point's own plane residual. Traces off the face still refuse."""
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


# out_18: the unit z-cylinder sector (not admitted as a partial source) and oblique carriers whose horizontal sections
# are unit circles; the plane z = 1 cuts each carrier exactly in the face's circle. Main 601baa9, both contexts off.
_FACE = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2, -1, 2)
_PLANE = QuadricSupport("plane", (0., 0., 1.), (0., 0., 1.))
_CARRIERS = {"x": EllipticRuledSupport((-1, 0, 0), (-.6, -.8, 0), (.8, -.6, 0), (1, 0, 1)),
             "y": EllipticRuledSupport((0, .5, .5), (-.6, -.8, 0), (.8, -.6, 0), (0, -.5, .5))}
_MAIN = {3.: ((0.0, 0.535743588970452),), -3.3: ((0.0, 0.577780321021486),)}


def _curve(carrier, start, second=_PLANE, transform=None):
    if transform is None:
        return QuadricIntersectionCurve(_CARRIERS[carrier], second, start, .4, 1)
    return QuadricIntersectionCurve(_CARRIERS[carrier], second, start, .4, 1, transform=transform)


@pytest.mark.parametrize("carrier", sorted(_CARRIERS))
@pytest.mark.parametrize("start", [3., -3.3])
@pytest.mark.parametrize("tolerance", [1e-9, 1e-6])
def test_tilted_rulings_plane_cut_is_proved_by_its_published_points(carrier, start, tolerance):
    curve = _curve(carrier, start)
    assert curve.plan().linear
    assert _clip_intervals(_domain(_FACE), curve, tolerance, lambda: None) == _MAIN[start]   # bdfb23b refused


def test_published_proof_holds_for_the_out_18_trace():
    assert _ma._clamped_radical_on_face(_curve("x", 3.), _FACE, 1e-9, published=True)


def test_transformed_tilted_plane_cut_is_proved():
    """A quarter turn about the face axis (exact signed permutation) keeps the face; the face is rotated with it."""
    transform = ((0., -1., 0., 0.), (1., 0., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    face = Cylinder((0, 0, 0), (0, 0, 1), (0, 1, 0), 1, 2, -1, 2)
    assert _ma._clamped_radical_on_face(_curve("x", 3., transform=transform), face, 1e-9, published=True)


def test_tilted_plane_cut_off_the_face_still_refuses():
    """Fail-closed: against a face of radius 1 + 1e-6 the trace is off it by 1e-6 > 1e-9."""
    face = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1+1e-6, 2, -1, 2)
    assert not _ma._clamped_radical_on_face(_curve("x", 3.), face, 1e-9, published=True)
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(_domain(face), _curve("x", 3.), 1e-9, lambda: None)


def test_shifted_plane_is_not_in_the_ideal_and_refuses():
    """Fail-closed: the plane z = 1 + 2^-20 cuts the carrier in a unit circle centred 2^-20 off the face axis (the
    split's exact remainder ``D(y)`` is nonzero), so its points are up to about 1e-6 off the face: not proved at
    1e-9."""
    shifted = QuadricSupport("plane", (0., 0., 1.+2.**-20), (0., 0., 1.))
    assert not _ma._clamped_radical_on_face(_curve("x", 3., second=shifted), _FACE, 1e-9, published=True)
