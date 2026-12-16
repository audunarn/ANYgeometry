"""G39 (Codex round 23): a subclass of QuadricIntersectionCurve/BezierQuadricCurve is not certified by the exact-type
dispatch of the proofs (as on main), and the size guard no longer waves it through unchecked: it refuses."""
from anygeometry.branch_curves import BezierQuadricCurve
from anygeometry.material_arrangement import QuadricIntersectionCurve, _published_scale_ok


class _SubQ(QuadricIntersectionCurve):
    pass


class _SubB(BezierQuadricCurve):
    pass


def test_curve_subclasses_fail_closed():
    for cls in (_SubQ, _SubB):
        assert _published_scale_ok(object.__new__(cls)) is False


def test_base_types_unchanged_for_other_curves():
    assert _published_scale_ok(object()) is True
