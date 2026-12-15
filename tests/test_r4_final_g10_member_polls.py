"""R4 final fix round 2 (G10): with both R4 contexts off the member-support proof adds no cancellation poll to
main's count when it ends within ``OFF_POLL_STRIDE`` internal checks (owner decision 111;
test_codex_findings_serial_20261110::test_f4_sibling_line_vs_branch_polls_like_original, 481 polls vs main 3).
With a context on every internal check still polls the caller. Each test fails on c62fc1c except the
contexts-on one, which pins the unchanged contexts-on behaviour.
"""

import pytest

from anygeometry.arrangement_geometry import LinePath, _junction_bounds_policy, curve_junctions
from anygeometry.branch_algebra import BezierRuledSupport
from anygeometry.branch_curves import BezierQuadricCurve
from anygeometry.errors import GeometryError
from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.r4_trim_membership import experimental_trim_membership


def _branch():
    first = BezierRuledSupport(((0., 0., 0.), (.5, 0., 0.), (1., 1., 0.)), (0., 0., 1.))
    return BezierQuadricCurve(first, QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), 0., 1.)


def _plane():
    return QuadricSupport("plane", (0., 50., 0.), (0., 1., 0.))


def _counted(call):
    count = [0]

    def check():
        count[0] += 1
        return False
    result = call(check)
    return result, count[0]


@pytest.mark.parametrize("tolerance", [1e-9, 1e-6])
def test_contexts_off_roots_on_polls_like_the_legacy_route(tolerance):
    curve, plane = _branch(), _plane()
    certified = _counted(lambda c: curve.roots_on(plane, tolerance=tolerance, cancellation_check=c))
    legacy = _counted(lambda c: curve._legacy_roots_on(plane, tolerance=tolerance, cancellation_check=c))
    assert certified == legacy


@pytest.mark.parametrize("tolerance", [1e-9, 1e-6])
def test_contexts_off_unfiltered_junctions_poll_three_times_like_main(tolerance):
    line = LinePath((0., 50., 0.), (1., 50., 0.))
    with _junction_bounds_policy(False):
        result = _counted(lambda c: curve_junctions(_branch(), line, tolerance=tolerance, cancellation_check=c))
    assert result == ((), 3)                                  # main's count (r4-fullreg/main, measured)


def test_contexts_on_proof_still_polls_every_check():
    curve, plane = _branch(), _plane()
    with experimental_trim_membership():
        _result, certified = _counted(lambda c: curve.roots_on(plane, tolerance=1e-9, cancellation_check=c))
    _result, legacy = _counted(lambda c: curve._legacy_roots_on(plane, tolerance=1e-9, cancellation_check=c))
    assert certified > legacy + 100                            # c62fc1c: 481 against 3


def test_contexts_off_stride_forwards_and_raises_the_cancellation():
    from anygeometry.r4_legacy_member_support import OFF_POLL_STRIDE, _contexts_off_check
    calls = [0]

    def check():
        calls[0] += 1
        raise GeometryError("cancelled")
    strided = _contexts_off_check(check)
    for _ in range(OFF_POLL_STRIDE - 1):
        strided()
    assert calls[0] == 0
    with pytest.raises(GeometryError, match="cancelled"):
        strided()
    assert calls[0] == 1


def test_contexts_on_check_is_the_callers_own():
    from anygeometry.r4_legacy_member_support import _contexts_off_check

    def check():
        return None
    with experimental_trim_membership():
        assert _contexts_off_check(check) is check
