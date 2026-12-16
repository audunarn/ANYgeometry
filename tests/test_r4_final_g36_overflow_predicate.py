"""R4 final fix G36 (final-fix round 21; finding rev/out_20.txt): the G35 overflow guard is a pure size PREDICATE.
G35 added the ruling parameter's magnitude to rounding charges, so a Bezier extrusion with a short direction
``(0, 1/512, 0)`` refused at ordinary scale where main answers (the spurious charge alone exceeded the tolerance); the
charges are back to their G34 values. The same guard now also covers accepts that bypass the published-point proof
(exact-branch certificate): an accepted QIC/BQC trace whose stored data or published points can overflow refuses
(``_published_scale_ok``): a cone of radius DBL_MAX publishing NaN, and the out_19 shear with sweep pi/2 publishing
inf."""
import math
import sys
import types

import numpy as np
import pytest

from anygeometry import Cone, Cylinder
from anygeometry.arrangement_geometry import LinePath
from anygeometry.branch_algebra import BezierRuledSupport
from anygeometry.branch_curves import BezierQuadricCurve
from anygeometry.exact_curves import EllipticArc
from anygeometry import material_arrangement as _ma
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _clip_intervals
from anygeometry.quadric_algebra import EllipticRuledSupport, QuadricSupport, RuledSupport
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


def _require(face, curve, tolerance):
    domain = types.SimpleNamespace(support=face, face_id=1, _default_partial_trim=(None, ()))
    with np.errstate(all="ignore"):
        _ma._require_trace_on_face(domain, curve, tolerance, lambda: None)


@pytest.mark.parametrize("direction", [(0, 1/512, 0), (0, 1, 0)])
def test_short_extrusion_direction_is_retained_as_on_main(direction):
    controls = ((.984375, -.5, .25), (.96875, -.5, .5), (.984375, -.5, .75))
    transform = ((64., 0, 0, 0), (0, 64., 0, 0), (0, 0, 1., 0), (0, 0, 0, 1.))
    curve = BezierQuadricCurve(BezierRuledSupport(controls, direction), Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1, 3,
                                                                                 -3.1, 6.2), 0., 1., 1,
                               transform=transform)
    domain = _domain(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 64, 1, -.4, .8))
    assert _clip_intervals(domain, curve, 1e-9, lambda: None) == ((0.0, 1.0),)        # 97ff151 refused (1/512)


def test_cone_of_radius_dbl_max_publishing_nan_refuses():
    cone = Cone((0, 0, 0), (0, 0, 1), (3, 3, 0), 1, sys.float_info.max, 1, -math.pi, 2*math.pi)
    curve = QuadricIntersectionCurve(RuledSupport.from_surface(cone), QuadricSupport("plane", (0., 0., 0.),
                                                                                       (0., 0., 1.)),
                                     0., math.pi, 1, transform=((1., 0, 0, 0), (0, 1., 0, 0), (0, 0, 2., 0),
                                                                (0, 0, 0, 1.)))
    with np.errstate(all="ignore"):
        assert np.isnan(curve.evaluate(.25)).all()
    with pytest.raises(TrimMembershipRefusal):
        _require(Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1, 2, -math.pi, 2*math.pi), curve, 1e-8)


def test_exact_branch_accept_publishing_inf_refuses():
    big = 1.4e308
    transform = ((big, big, -big, 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    curve = QuadricIntersectionCurve(EllipticRuledSupport((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
                                     QuadricSupport("plane", (0., 0., 0.), (1., 0., -1.)), 0., math.pi/2, 1,
                                     transform=transform)
    with np.errstate(all="ignore"):
        assert not np.isfinite(curve.evaluate(.5)).all()
    with pytest.raises(TrimMembershipRefusal):
        _require(Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1, 1.5e308, -math.pi, 2*math.pi), curve, 1e-8)
