"""R4 final fix G37 (final-fix round 22; finding rev/out_21.txt): the G36 size guard ``_published_scale_ok`` read
``curve.first.controls`` for every BezierQuadricCurve and swallowed the AttributeError of a PlaneRuledSupport (which
has ``relative_controls()``), so a valid plane-cylinder trace refused with partial_trim_source where main answers.
The guard now selects its data groups per type explicitly and swallows no exception. One ordinary trace per support
type reaching it keeps main's answer; an unmodelled first-support type refuses; an unexpected error propagates."""
import dataclasses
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
from anygeometry.plane_ruled import PlaneRuledSupport
from anygeometry.quadric_algebra import EllipticRuledSupport, QuadricSupport, RuledSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal


def _domain(support):
    """A sector of the Cylinder/Cone ``support`` bounded by its own arcs and rulings, no admitted partial source."""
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


_Z90 = ((0., -1., 0., 0.), (1., 0., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
_CYL = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -3.1, 6.2)
_CONE = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, .5, 1, -3.1, 6.2)
_PLANE_RULED = PlaneRuledSupport((0, -.25, .5), (0, 1, 0), (1, 0, 0), 0, .5)


def _cases():
    """name -> (curve, face sector, main 601baa9 answer at 1e-9 (also f62ab39's))."""
    return {
        "qic_ruled": (QuadricIntersectionCurve(Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, -3.1, 6.2),
                                               QuadricSupport("plane", (0., 0., .25), (0., .3, 1.)), -.3, .6, 1),
                      Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 1, 4, -.4, .8), ((0.0, 1.0),)),
        "qic_elliptic": (QuadricIntersectionCurve(EllipticRuledSupport((-1, 0, 0), (-.6, -.8, 0), (.8, -.6, 0),
                                                                       (1, 0, 1)),
                                                  QuadricSupport("plane", (0., 0., 1.), (0., 0., 1.)), 3., .4, 1),
                         Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 2, -1, 2), ((0.0, 0.535743588970452),)),
        "qic_cone": (QuadricIntersectionCurve(_CONE, QuadricSupport("plane", (0., 0., .5), (0., 0., 1.)), -.3, .6, 1),
                     Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, .5, 1, -.4, .8), ((0.0, 1.0),)),
        "bqc_bezier": (BezierQuadricCurve(BezierRuledSupport(((.984375, -.5, .25), (.96875, -.5, .5),
                                                              (.984375, -.5, .75)), (0, 1, 0)), _CYL, 0., 1., 1),
                       Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.6, .8),
                       ((0.0, 0.16514108803895944), (0.8348589119610406, 1.0))),
        "bqc_plane_cyl": (BezierQuadricCurve(_PLANE_RULED, _CYL, 0., 1., 1),                     # out_21 repro
                          Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.4, .8), ((0.0, 1.0),)),
        "bqc_plane_cone": (BezierQuadricCurve(_PLANE_RULED, _CONE, 0., 1., 1),
                           Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, .5, 1, -.4, .8), ((0.0, 1.0),)),
        "bqc_plane_cyl_z90": (BezierQuadricCurve(_PLANE_RULED, _CYL, 0., 1., 1, transform=_Z90),
                              Cylinder((0, 0, 0), (0, 0, 1), (0, 1, 0), 1, 1, -.4, .8), ((0.0, 1.0),)),
    }


@pytest.mark.parametrize("name", sorted(_cases()))
def test_ordinary_trace_of_each_support_type_keeps_main_answer(name):
    curve, face, expected = _cases()[name]
    assert _ma._published_scale_ok(curve)                              # 4c5e9fc: False for the plane-ruled traces
    assert _clip_intervals(_domain(face), curve, 1e-9, lambda: None) == expected


def test_unmodelled_first_support_type_refuses():
    """A first support of no admitted base type has no modelled data groups: refuse. (G38, coordinator decision on
    rev/out_22.txt: a SUBCLASS of an admitted base is checked on its parent's data, see the G38 tests; this test
    used a PlaneRuledSupport subclass before G38.)"""
    curve = BezierQuadricCurve(_PLANE_RULED, _CYL, 0., 1., 1)
    object.__setattr__(curve, "first", types.SimpleNamespace(**{name: getattr(_PLANE_RULED, name) for name in (
        "base", "directrix_vector", "ruling", "t0", "length")}))
    assert not _ma._published_scale_ok(curve)


def test_unexpected_error_propagates(monkeypatch):
    """No exception is swallowed into a refusal or an accept."""
    curve = BezierQuadricCurve(_PLANE_RULED, _CYL, 0., 1., 1)

    def broken(self):
        raise AttributeError("broken plan")
    monkeypatch.setattr(BezierQuadricCurve, "plan", broken)
    with pytest.raises(AttributeError, match="broken plan"):
        _ma._published_scale_ok(curve)


def _require(face, curve, tolerance):
    domain = types.SimpleNamespace(support=face, face_id=1, _default_partial_trim=(None, ()))
    with np.errstate(all="ignore"):
        _ma._require_trace_on_face(domain, curve, tolerance, lambda: None)


@pytest.mark.parametrize("sweep", [math.pi, math.pi/2])
def test_overflowing_shear_still_refuses(sweep):
    big = 1.4e308
    transform = ((big, big, -big, 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    curve = QuadricIntersectionCurve(EllipticRuledSupport((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
                                     QuadricSupport("plane", (0., 0., 0.), (1., 0., -1.)), 0., sweep, 1,
                                     transform=transform)
    with pytest.raises(TrimMembershipRefusal):
        _require(Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1, 1.5e308, -math.pi, 2*math.pi), curve, 1e-8)


def test_dbl_max_cone_still_refuses():
    cone = Cone((0, 0, 0), (0, 0, 1), (3, 3, 0), 1, sys.float_info.max, 1, -math.pi, 2*math.pi)
    curve = QuadricIntersectionCurve(RuledSupport.from_surface(cone), QuadricSupport("plane", (0., 0., 0.),
                                                                                       (0., 0., 1.)),
                                     0., math.pi, 1, transform=((1., 0, 0, 0), (0, 1., 0, 0), (0, 0, 2., 0),
                                                                (0, 0, 0, 1.)))
    with pytest.raises(TrimMembershipRefusal):
        _require(Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1, 2, -math.pi, 2*math.pi), curve, 1e-8)
