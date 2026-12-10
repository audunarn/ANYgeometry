"""R4 fall-through guards: the float ray (D1) and atan2 order (D2) never decide on an angular chart.

Every Cylinder/Cone face routes membership through ``AngularLoop`` and vertex order through
``r4_default_ordering``; both select by exact type. A subclassed support used to drop through to
main's float ray parity and atan2/64-eps order. These pin the typed refusal instead.
"""
from math import pi

import pytest

from anygeometry import Cone, Cylinder
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.r4_trim_membership import TrimMembershipRefusal


class _SubCylinder(Cylinder):
    pass


class _SubCone(Cone):
    pass


def _rectangle(support, u0, u1, v0, v1):
    sweep, start = support.sweep_angle, support.start_angle

    def arc(v):
        return EllipticArc((0, 0, v), (1, 0, 0), (0, 1, 0), start+u0*sweep, (u1-u0)*sweep)

    a, b, c, d = (support.evaluate(u, v) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
    return tuple(ArrangementPath(curve) for curve in
                 (arc(v0), LinePath(b, c), arc(v1).subcurve(1, 0), LinePath(d, a)))


def test_subclassed_cylinder_membership_refuses_the_float_ray():
    support = _SubCylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, 1)
    loop = _rectangle(support, 0, 1, 0, 1)
    domain = MaterialDomain(1, support, (loop,))
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_support"):
        domain.contains_loop(loop, (.3, .4), 1e-9)


def test_subclassed_cone_membership_refuses_the_float_ray():
    support = _SubCone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, .5, 1, 0, 1)
    loop = (ArrangementPath(LinePath(support.evaluate(0, 0), support.evaluate(1, 0))),
            ArrangementPath(LinePath(support.evaluate(1, 0), support.evaluate(0, 1))),
            ArrangementPath(LinePath(support.evaluate(0, 1), support.evaluate(0, 0))))
    domain = MaterialDomain(1, support, (loop,))
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_support"):
        domain.contains_loop(loop, (.3, .4), 1e-9)


def test_exact_cylinder_membership_is_unchanged():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, 1)
    loop = _rectangle(support, 0, 1, 0, 1)
    domain = MaterialDomain(1, support, (loop,))
    assert domain.contains_loop(loop, (.3, .4), 1e-9)
    assert not domain.contains_loop(loop, (.3, 1.02), 1e-9)


def test_subclassed_cylinder_arrangement_refuses_the_float_routes():
    support = _SubCylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, pi/2)
    loop = _rectangle(support, 0, 1, 0, 1)
    domain = MaterialDomain(1, support, (loop,))
    trace = ArrangementPath(LinePath(support.evaluate(.5, 0), support.evaluate(.5, 1)))
    # The arrangement asks membership (D1) before it orders vertices: that guard refuses first.
    # (d3db2ac answers with main's float routes; the direct D2 check is the next test.)
    with pytest.raises(TrimMembershipRefusal, match="angular_loop_support"):
        arrange_material(domain, (trace,), tolerance=1e-9)


def test_subclassed_cylinder_half_edge_entries_refuse_the_atan2_order():
    from anygeometry.material_arrangement import _outgoing_entries

    support = _SubCylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, pi/2)
    loop = _rectangle(support, 0, 1, 0, 1)
    domain = MaterialDomain(1, support, (loop,))
    with pytest.raises(TrimMembershipRefusal, match="angular_order_support"):
        _outgoing_entries(domain, None, {}, 0, loop[0])
