"""R4 final fix G38 (final-fix round 23; finding rev/out_22.txt): the size guard ``_published_scale_ok`` dispatched
the BezierQuadricCurve first support by exact type, so valid SUBCLASSES of BezierRuledSupport/PlaneRuledSupport
(admitted by the curve's constructor, accepted by the proof before G37) refused; it now dispatches by ``isinstance``
on the parent's stored data. It also missed the binomial weights of the evaluator's Bernstein forms: a degree-1024
directrix with small coordinates overflows inside the Horner recurrence; the forms' weight sums are now bounded."""
import math
import types

import numpy as np
from fractions import Fraction

from anygeometry import Cylinder
from anygeometry.arrangement_geometry import LinePath
from anygeometry.branch_algebra import BezierRuledSupport
from anygeometry.branch_curves import BezierQuadricCurve
from anygeometry.exact_curves import EllipticArc
from anygeometry import material_arrangement as _ma
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _clip_intervals
from anygeometry.plane_ruled import PlaneRuledSupport

_CYL = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -3.1, 6.2)


class _SubBezier(BezierRuledSupport):
    pass


class _SubPlane(PlaneRuledSupport):
    pass


def _domain(support):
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


def test_bezier_support_subclass_trace_is_accepted():
    """out_22 repro: the trace is exactly (0, 1, t); accepted by bdfb23b/f62ab39, refused by db544e5."""
    curve = BezierQuadricCurve(_SubBezier(((0, 0, 0), (0, 0, .5), (0, 0, 1)), (0, 1, 0)), _CYL, 0., 1., 1)
    assert _ma._published_scale_ok(curve)
    domain = types.SimpleNamespace(support=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 1.2, .8), face_id=1,
                                   _default_partial_trim=(None, ()))
    _ma._require_trace_on_face(domain, curve, 1e-9, lambda: None)


def test_plane_support_subclass_keeps_main_answer():
    curve = BezierQuadricCurve(_SubPlane((0, -.25, .5), (0, 1, 0), (1, 0, 0), 0, .5), _CYL, 0., 1., 1)
    assert _ma._published_scale_ok(curve)
    face = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.4, .8)
    assert _clip_intervals(_domain(face), curve, 1e-9, lambda: None) == ((0.0, 1.0),)        # main 601baa9


def test_degree_8_directrix_keeps_main_answer():
    controls = tuple((0., .1*math.sin(k), k/8) for k in range(9))
    curve = BezierQuadricCurve(BezierRuledSupport(controls, (1, 0, 0)), _CYL, 0., 1., 1)
    assert _ma._published_scale_ok(curve)
    face = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.6, 1.2)
    assert _clip_intervals(_domain(face), curve, 1e-9, lambda: None) == ((0.0, 1.0),)        # main 601baa9


def test_degree_1024_directrix_whose_bernstein_weights_overflow_refuses():
    """Small coordinates, but the binomial-weighted Horner sum overflows at tau = 1025/2048 (finite on the k/1024
    grid the guard samples): the weight-sum bound refuses (f62ab39 accepted the trace)."""
    controls = tuple((0., 0., float(Fraction(513*i, 262144))) for i in range(1025))
    curve = BezierQuadricCurve(BezierRuledSupport(controls, (0, 1, 0)), _CYL, 1023/4096, .5, 1)
    with np.errstate(all="ignore"):
        assert np.isfinite(curve.evaluate(np.arange(1025)/1024.0)).all()
        assert not np.isfinite(curve.evaluate(1025/2048)).all()
    assert not _ma._published_scale_ok(curve)
