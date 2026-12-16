"""R4 final fix G9 (owner decisions 111/112/114): with both R4 contexts off, a refusal of the default angular route
on a domain without an admitted partial-trim certificate runs main's float route; an unresolved bridge left by the
default angular outgoing order runs main's arrangement. Admitted-certificate refusals and contexts-on stay."""
import math

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve, GeometryError
from anygeometry import material_arrangement
from anygeometry.arrangement_geometry import LinePath
from anygeometry.generators import cylinder
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership


def _tip_domain():
    support = Cylinder((0, 0, -1.5), (0, 0, 1), (1, 0, 0), 1, 3, 7*math.pi/4, math.pi/4)
    second = Cylinder((0, -1.5, 0), (0, 1, 0), (1, 0, 0), 1, 3)
    lower = CylinderIntersectionCurve(support, second, 7*math.pi/4, math.pi/4, -1)
    upper = CylinderIntersectionCurve(support, second, 7*math.pi/4, math.pi/4, 1)
    boundary = (ArrangementPath(LinePath(tuple(upper.evaluate(0.)), tuple(lower.evaluate(0.)))),
                ArrangementPath(lower.subcurve(0., .5)), ArrangementPath(lower.subcurve(.5, 1.)),
                ArrangementPath(upper.subcurve(1., .5)), ArrangementPath(upper.subcurve(.5, 0.)))
    return MaterialDomain(1, support, (boundary,)), boundary


def test_contexts_off_unsupported_angular_source_runs_main_float_membership_and_arrangement():
    domain, boundary = _tip_domain()
    # The default angular loop refuses the CylinderIntersectionCurve span (angular_loop_source); main answers.
    assert domain.contains_loop(boundary, np.asarray((-.0001, .5)), 1e-9, boundary=False) is False
    assert domain.contains_loop(boundary, np.asarray((.5, .5)), 1e-9, boundary=False) is True
    assert domain.contains_uv(np.asarray((.5, .5)), 1e-9) is True
    arranged = arrange_material(domain, (), tolerance=1e-9, area_tolerance=1e-9)
    assert len(arranged.cells) == 1
    assert arranged.area*domain.area_jacobian == pytest.approx(2*(1-math.cos(math.pi/4)), abs=1e-10)
    assert material_arrangement._CONTEXTS_OFF_ROUTE.get() is None


def test_contexts_on_unsupported_angular_source_still_refuses():
    domain, boundary = _tip_domain()
    with experimental_trim_membership():
        with pytest.raises(TrimMembershipRefusal):
            domain.contains_loop(boundary, np.asarray((.5, .5)), 1e-9, boundary=False)


def test_admitted_partial_certificate_refusal_is_not_replaced():
    from test_cone_material_arrangement import _facet

    _model, _face, domain = _facet((.3, -.5, .8), (1, 0, 0))
    with pytest.raises(TrimMembershipRefusal, match="error exceeds the membership band"):
        domain.contains_loop(domain.boundaries[0], (0, .5), 0)


def _cylinder_domain():
    model = cylinder(1., 1., circumferential_segments=4)
    face = next(f for f, value in model.faces.items() if type(value.surface) is Cylinder)
    return MaterialDomain.from_model(model, face)


def test_contexts_off_bridge_of_default_angular_order_runs_main_arrangement(monkeypatch):
    domain = _cylinder_domain()
    expected = arrange_material(domain, (), tolerance=1e-9)
    calls = []

    def bridged(*args, **kwargs):
        calls.append(1)
        raise GeometryError("arrangement contains an unresolved bridge")
    monkeypatch.setattr(material_arrangement._r4_default_order, "order_outgoing", bridged)
    arranged = arrange_material(domain, (), tolerance=1e-9)
    assert calls == [1]
    assert len(arranged.cells) == len(expected.cells) == 1
    assert arranged.area == pytest.approx(expected.area, rel=1e-12)


def test_contexts_off_other_default_order_refusal_is_not_replaced(monkeypatch):
    domain = _cylinder_domain()

    def refused(*args, **kwargs):
        raise GeometryError("tangent junction needs a certified higher-order chart")
    monkeypatch.setattr(material_arrangement._r4_default_order, "order_outgoing", refused)
    with pytest.raises(GeometryError, match="tangent junction needs a certified higher-order chart"):
        arrange_material(domain, (), tolerance=1e-9)


@pytest.mark.parametrize("v_sign", (1, -1), ids=("template-semicircle", "opposite-semicircle"))
@pytest.mark.parametrize("reverse", (False, True), ids=("stored", "reversed-copy"))
@pytest.mark.parametrize("direction", (1, -1), ids=("loop-forward", "loop-backward"))
def test_native_rim_error_separates_the_two_semicircles(direction, reverse, v_sign):
    # Both semicircles share their end points; only the angular derivative against the template tells them apart.
    from math import pi
    from types import SimpleNamespace

    from anygeometry.exact_curves import EllipticArc
    from anygeometry.r4_native_partial_trim import Canonical, L_MAX, _edge_error, exact

    engine = Canonical(L_MAX)
    chart = SimpleNamespace(origin=(0., 0., 0.), frame=((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    start, sweep = (0., pi) if (direction == 1) != reverse else (pi, -pi)
    arc = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., float(v_sign), 0.), start, sweep)
    native = exact(1), engine.box(0), exact(0), exact(pi)
    error = _edge_error(engine, chart, arc, native, direction, reverse)
    if direction == -1:
        assert error is None  # not certified: the opposite semicircle would otherwise pass
    else:
        assert error < exact(1e-12) if v_sign == 1 else error > 1
