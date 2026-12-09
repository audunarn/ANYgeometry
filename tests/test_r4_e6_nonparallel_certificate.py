"""R4 E6 slice 3b: correspondence certificate of the legacy nonparallel cylinder records (default route).

``analytic_supports.cylinder_cylinder_support`` proves its nonparallel records against the exact round verdict of
slice 3a (``certify_nonparallel_pair``) or refuses with a typed refusal. Ordinary pairs keep their records unchanged.
"""
import dataclasses
from types import SimpleNamespace

import pytest

from anygeometry.analytic_supports import _certified_nodes, cylinder_cylinder_support
from anygeometry.r4_legacy_nonparallel_cylinders import (NonparallelCylinderCertificateRefusal,
                                                         certify_nonparallel_pair, exact_nonparallel_verdict)
from anygeometry.surfaces import Cylinder

HALF_PI = 1.5707963267948966


def _main():
    return Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 6., 0., HALF_PI)


def _quarter_branch(start):
    return Cylinder((-1.2, 0., -2.), (0., 0., 1.), (1., 0., 0.), .45, 4., start, HALF_PI)


def _certify(first, second, curves, points=(), tolerance=1e-9):
    result = SimpleNamespace(curves=tuple(curves), points=tuple(points))
    certify_nonparallel_pair(first, second, result, tolerance, lambda: None, nodes=_certified_nodes(first, second))


def _refusal(first, second, curves, points=(), tolerance=1e-9):
    with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
        _certify(first, second, curves, points, tolerance)
    return caught.value.reason


def test_fold_and_second_window_end_one_ulp_apart_are_one_published_cut():
    # The fold of the 0.45 branch lies on its second-window end at pi/2; the stored end fl(pi/2) is 6e-17 short of
    # it, so the exact verdict has two events 1e-16 apart with nothing material between them on the curve's branch.
    first, second = _main(), _quarter_branch(0.)
    result = cylinder_cylinder_support(first, second, tolerance=1e-9)
    assert [(c.branch, c.parameterization) for c in result.curves] == [(1, "left_square")]
    kinds = [sorted(set().union(*event.tags.values())) for event in exact_nonparallel_verdict(first, second).events]
    assert kinds == [["window1_start"], ["fold"], ["window2_end"], ["window1_end"]]


def test_a_material_sliver_the_legacy_record_omits_refuses():
    # Second window [fl(pi/2), fl(pi)]: both branches are material on the 1e-16 rad sliver between the stored start
    # and the fold; main publishes branch -1 only (audited_model's pair).
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="material_not_covered"):
        cylinder_cylinder_support(_main(), _quarter_branch(HALF_PI), tolerance=1e-9)


def test_an_isolated_cap_contact_main_never_publishes_refuses():
    # Codex 3: the unit z cylinder from z = 2 touches the radius-2 x cylinder at (1, 0, 2) on its lower cap only.
    first = Cylinder((0., 0., 2.), (0., 0., 1.), (1., 0., 0.), 1., 3., -.5, 1.)
    second = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 2., 6., -.5, 1.)
    assert exact_nonparallel_verdict(first, second).isolated
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="isolated_correspondence"):
        cylinder_cylinder_support(first, second, tolerance=1e-9)


def _tee():
    first = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6.)
    second = Cylinder((0., -3., 0.), (0., 1., 0.), (0., 0., 1.), .5, 6.)
    return first, second, cylinder_cylinder_support(first, second).curves


def test_ordinary_tee_records_are_certified_unchanged():
    first, second, curves = _tee()
    assert [(c.branch, c.parameterization) for c in curves] == [(-1, "both_sine"), (1, "both_sine")]*2
    _certify(first, second, curves, tolerance=1e-10)


def test_a_missing_curve_refuses():
    first, second, curves = _tee()
    assert _refusal(first, second, curves[1:], tolerance=1e-10) == "material_not_covered"


def test_a_duplicated_curve_refuses():
    first, second, curves = _tee()
    assert _refusal(first, second, (*curves, curves[0]), tolerance=1e-10) == "curves_overlap"


def test_a_shortened_curve_refuses():
    first, second, curves = _tee()
    curve = curves[0]
    short = dataclasses.replace(curve, start_angle=curve.start_angle+1e-3, sweep_angle=curve.sweep_angle-1e-3,
                                parameterization="right_square")
    assert _refusal(first, second, (short, *curves[1:]), tolerance=1e-10) == "material_not_covered"


def test_a_spurious_point_refuses():
    first, second, curves = _tee()
    assert _refusal(first, second, curves, [(0., 0., 1.)], tolerance=1e-10) == "isolated_correspondence"


def test_a_square_anchor_at_a_node_refuses(monkeypatch):
    # Beyond the node admission range (start 2e8 pi) main gives no node treatment and anchors square charts at the
    # exact double fold; the gated pair refuses (node identity). Without that check it still refuses: its float
    # angles (ulp 1.2e-7 rad) put the published node end beyond the reach of the exact node.
    import anygeometry.r4_legacy_nonparallel_cylinders as module
    first = Cylinder((-4., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 8., 628318530.6179585, .5)
    second = Cylinder((0., -4., 0.), (0., 1., 0.), (0., 0., 1.), 1., 8.)
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="node_identity"):
        cylinder_cylinder_support(first, second)
    monkeypatch.setattr(module, "certify_nonparallel_pair", lambda *args, **kwargs: None)
    curves = cylinder_cylinder_support(first, second).curves
    assert {c.parameterization for c in curves} == {"right_square", "left_square", "linear"}
    result = SimpleNamespace(curves=curves, points=())
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="cut_not_inside_a_piece"):
        certify_nonparallel_pair(first, second, result, 1e-10, lambda: None)
    # Within reach (a tolerance above the angle ulps) the node end matches and its square anchors refuse.
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="anchor_not_at_simple_fold"):
        certify_nonparallel_pair(first, second, result, 1e-5, lambda: None)


def test_a_curve_on_the_wrong_branch_refuses():
    first, second = _main(), _quarter_branch(0.)
    (curve,) = cylinder_cylinder_support(first, second, tolerance=1e-9).curves
    other = dataclasses.replace(curve, branch=-curve.branch)
    with pytest.raises(NonparallelCylinderCertificateRefusal):
        _certify(first, second, [other])


def test_legacy_node_treatment_must_match_exact_double_folds():
    first, second, curves = _tee()
    result = SimpleNamespace(curves=curves, points=())
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="node_identity"):
        certify_nonparallel_pair(first, second, result, 1e-10, lambda: None, nodes={1: object()})


def test_equal_radius_tee_folds_are_exact_nodes():
    main = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6.)
    branch = Cylinder((0., -3., 0.), (0., 1., 0.), (0., 0., 1.), 1., 6.)
    verdict = exact_nonparallel_verdict(main, branch)
    assert verdict.double_folds == 2
    assert [event.node for event in verdict.events if "fold" in event.kinds()] == [True, True]
    result = cylinder_cylinder_support(main, branch, tolerance=1e-10)
    assert len(result.curves) >= 4
