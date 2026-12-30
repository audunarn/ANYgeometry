"""Contract C: checked evaluation of intersection curves (owner decisions 184, 185).

evaluate_checked(t, tol) returns evaluate(t) bit for bit after checking each returned point against
both supports (within tol) and its own branch piece (reach 4*sqrt(r_small*tol) on a fold chart,
tol on a linear chart), else raises CheckedEvaluationRefusal.
"""

import importlib.util
from fractions import Fraction
import math
from pathlib import Path
import warnings

import numpy as np
import pytest

from anygeometry import GeometryError
from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.branch_supports import bezier_quadric_support
from anygeometry.checked_evaluation import (CheckedEvaluationRefusal, _check_point, _data, checked_reach,
                                            evaluate_checked)
from anygeometry.extrusions import BezierDirectrix
from anygeometry.quadric_supports import charts_support
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface

PARAMS = [0.0, 1e-15, 1e-9, 1e-6, 1e-3, .125, .25, .5, .5 + 2 ** -52, .75, .875, 1 - 1e-3, 1 - 1e-6,
          1 - 1e-9, 1 - 1e-15, 1.0]
TOL = 1e-10


def _samples():
    path = Path(__file__).resolve().parents[1] / 'tools' / 'checked_evaluation_samples.py'
    spec = importlib.util.spec_from_file_location('checked_evaluation_samples', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cylinder_distance(cylinder, point):
    axis = np.asarray(cylinder.axis, float)
    axis = axis / np.linalg.norm(axis)
    d = np.asarray(point, float) - np.asarray(cylinder.origin, float)
    return abs(np.linalg.norm(d - (d @ axis) * axis) - cylinder.radius)


def _curves(first, second):
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if isinstance(first, ExtrudedSurface):
            out += list(bezier_quadric_support(first, second).curves)
        else:
            out += list(charts_support(first, second).curves)
            if type(first) is Cylinder and type(second) is Cylinder:
                out += list(cylinder_cylinder_support(first, second).curves)
    return [c for c in out if hasattr(c, 'evaluate_checked')]


def _assert_all_accepted(curves, tol=TOL):
    assert curves
    for curve in curves:
        for t in PARAMS:
            value = curve.evaluate(t)
            checked = curve.evaluate_checked(t, tol)
            assert checked.shape == value.shape and checked.tobytes() == value.tobytes()
        array = np.array(PARAMS)
        checked = curve.evaluate_checked(array, tol)
        assert checked.tobytes() == curve.evaluate(array).tobytes()


# ---------------------------------------------------------------- the 124-off case refuses

@pytest.fixture
def ratio_of_residues(monkeypatch):
    """``evaluate()`` as it was before ``fold_residue``: ``c/q`` also where both are only rounding.

    The points it hands out at some folds are far off the second support; the check has to refuse them. The
    evaluator itself no longer makes such points (``test_the_fold_ends_...`` below), so they are made here.
    """
    monkeypatch.setattr('anygeometry.quadric_curves.fold_residue', lambda fs, a, smaller=min: -1.)


def test_point_far_off_the_second_support_is_refused(ratio_of_residues):
    # two.py of the contract-C probe: rotated reference direction, a pipe through a large pipe.
    # evaluate() returned fold-end points about 124 units off the second cylinder; they are refused.
    first = Cylinder((0, 0, 0), (0, 0, 1), (math.cos(.3), math.sin(.3), 0.), 10.0, 20.0)
    second = Cylinder((-20., 0, 0), (1., 0, 0), (0, 1, 0), 2.5, 40.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        curves = [c for c in charts_support(first, second).curves if c.parameterization != 'linear']
    worst, refused, off = 0.0, 0, 0
    for curve in curves:
        for t in PARAMS:
            point = curve.evaluate(t)
            far = max(_cylinder_distance(first, point), _cylinder_distance(second, point))
            worst = max(worst, far)
            if far > 2 * TOL:
                off += 1
                with pytest.raises(CheckedEvaluationRefusal) as info:
                    curve.evaluate_checked(t, TOL)
                assert info.value.reason in ('first_support', 'second_support')
                assert info.value.parameter == t and info.value.point == tuple(point)
                refused += 1
            elif far < TOL / 2:
                assert curve.evaluate_checked(t, TOL).tobytes() == point.tobytes()
    assert worst > 100           # the points of the fault are really off
    assert off == refused and refused >= 2


def test_array_call_refuses_when_one_point_is_off(ratio_of_residues):
    first = Cylinder((0, 0, 0), (0, 0, 1), (math.cos(.3), math.sin(.3), 0.), 10.0, 20.0)
    second = Cylinder((-20., 0, 0), (1., 0, 0), (0, 1, 0), 2.5, 40.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        curves = [c for c in charts_support(first, second).curves if c.parameterization != 'linear']
    bad = [c for c in curves if any(_cylinder_distance(second, c.evaluate(t)) > 1 for t in (0., 1.))]
    assert bad
    for curve in bad:
        with pytest.raises(CheckedEvaluationRefusal):
            curve.evaluate_checked(np.array([.5, 0., 1.]), TOL)


def test_the_fold_ends_of_the_same_pair_are_on_both_supports():
    first = Cylinder((0, 0, 0), (0, 0, 1), (math.cos(.3), math.sin(.3), 0.), 10.0, 20.0)
    second = Cylinder((-20., 0, 0), (1., 0, 0), (0, 1, 0), 2.5, 40.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        curves = list(charts_support(first, second).curves)
    _assert_all_accepted(curves)
    assert max(max(_cylinder_distance(first, p), _cylinder_distance(second, p))
               for c in curves for p in c.evaluate(np.array(PARAMS))) < 1e-13


# ---------------------------------------------------------------- ordinary, placed, wall, cone joints accept

@pytest.mark.parametrize('ratio,angle,off', [(.5, 90, .3), (.8, 60, 0.), (.99, 45, .6), (.25, 30, 0.)])
def test_ordinary_cylinder_joints_accept(ratio, angle, off):
    a = math.radians(angle)
    d = (math.sin(a), 0., math.cos(a)) if angle != 90 else (1., 0., 0.)
    first = Cylinder((0, 0, -4), (0, 0, 1), (1, 0, 0), 1., 8.)
    second = Cylinder((-3 * d[0], off, -3 * d[2]), d, (0., 1., 0.), ratio, 6.)
    _assert_all_accepted(_curves(first, second))


def test_cone_joint_accepts():
    a = math.radians(30)
    d = (math.cos(a), 0., math.sin(a))
    first = Cone((0, 0, -2), (0, 0, 1), (1, 0, 0), 1., 1 + math.tan(math.radians(15)) * 4, 4.)
    second = Cylinder((-3 * d[0], .25, -3 * d[2]), d, (0, 1, 0), .4, 6.)
    _assert_all_accepted(_curves(first, second))


def test_placed_joint_far_from_the_origin_accepts():
    a = math.radians(22.5)
    m = (1000., 500., -250.)
    first = Cylinder((m[0], m[1], m[2] - 1), (0, 0, 1), (math.cos(a), math.sin(a), 0.), 1., 4.)
    d = (.6, 0., -.8)
    origin = (m[0] - 1.5 - 100 * d[0], m[1], m[2] + 2 - 100 * d[2])
    _assert_all_accepted(_curves(first, Cylinder(origin, d, (0, 1, 0), .4, 206.)))


@pytest.mark.parametrize('width', [1., 100.])
def test_bezier_wall_joint_accepts(width):
    x0 = -width / 2
    pts = ((x0, 0, -1), (x0 + width / 2, width * .3, -1), (x0 + width, 0, -1))
    wall = ExtrudedSurface(BezierDirectrix(pts), (0, 0, 2))
    pipe = Cylinder((0, -4 * max(1., width * .3), 0), (0, 1, 0), (1, 0, 0), .1, 8 * max(1., width * .3))
    _assert_all_accepted(_curves(wall, pipe))


def test_transformed_curve_accepts_and_keeps_values():
    first = Cylinder((0, 0, -4), (0, 0, 1), (1, 0, 0), 1., 8.)
    second = Cylinder((-3, .3, 0), (1., 0., 0.), (0., 1., 0.), .5, 6.)
    c, s = math.cos(.7), math.sin(.7)
    matrix = ((2 * c, -2 * s, 0., 5.), (2 * s, 2 * c, 0., -3.), (0., 0., 2., 1.), (0., 0., 0., 1.))
    curves = [curve.transformed(matrix) for curve in _curves(first, second)]
    _assert_all_accepted(curves)


# ---------------------------------------------------------------- wrong branch and nudged points refuse

def _ninety_degree_pair():
    first = Cylinder((0, 0, -4), (0, 0, 1), (1, 0, 0), 1., 8.)
    second = Cylinder((-3, .3, 0), (1., 0., 0.), (0., 1., 0.), .5, 6.)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return first, list(cylinder_cylinder_support(first, second).curves)


def test_point_of_the_other_branch_is_refused():
    _first, curves = _ninety_degree_pair()
    pairs = 0
    for curve in curves:
        for other in curves:
            if other.branch == curve.branch or (other.start_angle, other.sweep_angle) != (
                    curve.start_angle, curve.sweep_angle):
                continue
            point = other.evaluate(.5)
            with pytest.raises(CheckedEvaluationRefusal) as info:
                _check_point(_data(curve), .5, point, TOL, checked_reach(curve, TOL))
            assert info.value.reason == 'branch_piece'
            pairs += 1
    assert pairs >= 2


@pytest.mark.parametrize('factor', [3, 30])
def test_point_nudged_off_the_surfaces_is_refused(factor):
    first, curves = _ninety_degree_pair()
    for curve in curves:
        point = curve.evaluate(.5)
        normal = np.cross(curve.derivative(.5), first.axis)
        normal = normal / np.linalg.norm(normal)
        _check_point(_data(curve), .5, point, TOL, checked_reach(curve, TOL))        # the point itself passes
        with pytest.raises(CheckedEvaluationRefusal) as info:
            _check_point(_data(curve), .5, point + factor * TOL * normal, TOL, checked_reach(curve, TOL))
        assert info.value.reason in ('first_support', 'second_support', 'undecided_first_support',
                                     'undecided_second_support')


# ---------------------------------------------------------------- contract details

def test_refusal_is_a_geometry_error_and_tolerance_is_validated():
    assert issubclass(CheckedEvaluationRefusal, GeometryError)
    _first, curves = _ninety_degree_pair()
    for bad in (0., -1e-10, math.nan, math.inf, 'x'):
        with pytest.raises(GeometryError):
            curves[0].evaluate_checked(.5, bad)
    with pytest.raises(GeometryError):
        curves[0].evaluate_checked(1.5, TOL)            # evaluate()'s own refusal is kept


def test_reach_is_decision_185():
    _first, curves = _ninety_degree_pair()
    for curve in curves:
        reach = checked_reach(curve, TOL)
        if curve.parameterization == 'linear':
            assert reach == TOL
        else:                                   # 4*sqrt(r_small*tol), rounded down, never above
            exact_squared = 16 * Fraction(.5) * Fraction(TOL)
            assert Fraction(reach) ** 2 <= exact_squared and reach > 4 * math.sqrt(.5 * TOL) * (1 - 1e-14)


def test_fold_reach_is_not_floored_at_the_tolerance():
    # Codex r1 LOW: decision 185 says 4*sqrt(r_small*tol) past a fold, also where that is below tol.
    _first, curves = _ninety_degree_pair()
    fold = [c for c in curves if c.parameterization != 'linear']
    assert fold
    tol = 20.                                    # r_small .5: 4*sqrt(.5*20) = 12.6 < 20
    assert checked_reach(fold[0], tol) < 4 * math.sqrt(.5 * tol) * (1 + 1e-15) < tol


def test_module_function_matches_the_method():
    _first, curves = _ninety_degree_pair()
    assert evaluate_checked(curves[0], .25, TOL).tobytes() == curves[0].evaluate_checked(.25, TOL).tobytes()


# ---------------------------------------------------------------- sample sets (contract-c-probe/RESULT.md)

def test_adversarial_sample_counts_match_the_measurement(ratio_of_residues):
    # Refusals as measured (RESULT.md, on ad8583b).  Accepted counts are 768 higher since PR 86 (main
    # b76799c): its certified swapped retry builds 48 cylinder-pair curves (8 joints) that ad8583b refused
    # with NonparallelCylinderCertificateRefusal; all their 768 points are accepted.
    counts, refused, _times = _samples().run('adversarial')
    assert counts[(1e-10, 'accepted')] == 1765 + 768 and counts[(1e-10, 'refused second_support')] == 123
    assert counts[(1e-12, 'accepted')] == 1743 + 768 and counts[(1e-12, 'refused second_support')] == 145
    assert refused == {1e-10: 75, 1e-12: 76}
    assert not any('DIFFERS' in str(k) for k in counts)


def test_every_adversarial_sample_is_accepted():
    # The 123 points refused above were made by the evaluator; it now makes points on both supports.
    counts, refused, _times = _samples().run('adversarial')
    assert counts == {(1e-10, 'accepted'): 1888 + 768, (1e-12, 'accepted'): 1888 + 768}
    assert refused == {1e-10: 0, 1e-12: 0}


# ---------------------------------------------------------------- Codex review round 1 reproducers

def test_tiny_gradient_does_not_fool_the_float_support_filter(ratio_of_residues):
    # r1 HIGH 1: |grad Q|^2 is subnormal; the float filter accepted a point proved > tol away.
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    x, g = 2. ** 51, 1.5e-162
    first = Cylinder((x, 0, 0), (0, 0, 1), (1, 0, 0), 1000., 1.)
    second = QuadricSupport("general", matrix=(0.,) * 8 + (g / 4,), linear=(g / 2, 0., 0.),
                            constant=-math.nextafter(g * x, math.inf))
    curve = QuadricIntersectionCurve(first, second, 1.570425866994842, .5, 1, "left_square")
    with pytest.raises(CheckedEvaluationRefusal) as info:
        curve.evaluate_checked(.047, .011879069656291536)
    assert info.value.reason == 'second_support'


def test_branch_witness_outside_the_stored_chart_is_not_used():
    # r1 HIGH 2: a chart above the exact fold holds no branch point; an end nudge left the chart.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2.)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), .5, 2.)
    curve = CylinderIntersectionCurve(first, second, math.asin(.5), 2. ** -56, 1, "left_square")
    try:
        curve.evaluate(0.)
    except GeometryError:
        pytest.skip('evaluate() itself refuses this chart')
    with pytest.raises(CheckedEvaluationRefusal):
        curve.evaluate_checked(0., 1e-10)


def test_undecidable_branch_is_a_typed_refusal_not_overflow():
    # r1 MEDIUM 1: a huge start angle made the missing-witness sentinel (inf) reach Fraction.
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    plane = QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.))
    curve = QuadricIntersectionCurve(Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.), plane, 1e100, .1, 1)
    try:
        curve.evaluate(.5)
    except GeometryError:
        pytest.skip('evaluate() itself refuses this chart')
    with pytest.raises(GeometryError):
        curve.evaluate_checked(.5, 1e-10)


def test_concurrent_calls_agree():
    # r1 MEDIUM 2: cache eviction raced ("dictionary changed size during iteration"). The cache is gone
    # (decision 188); concurrent calls must still agree.
    import sys
    import threading
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    cylinder = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.)
    curves = [QuadricIntersectionCurve(cylinder, QuadricSupport("plane", (0., 0., z), (0., 0., 1.)), 0., .25, 1)
              for z in np.linspace(-.5, .5, 300)]
    errors = []

    def work(part):
        for curve in part:
            try:
                curve.evaluate_checked(0., 1e-10)
            except Exception as error:          # noqa: BLE001 - collected and asserted below
                errors.append(repr(error))
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=work, args=(curves[i::8],)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(old)
    assert errors == []


def test_transformed_refusal_does_not_claim_a_proof():
    # r1 MEDIUM 3: the pull-back test cannot prove a world distance above tol.
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    plane = QuadricSupport("plane", (0., 0., .3), (0., 0., 1.))
    curve = QuadricIntersectionCurve(Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.), plane, 0., .25, 1)
    image = curve.transformed(((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., .01, 2. ** 40), (0., 0., 0., 1.)))
    try:
        image.evaluate_checked(0., 1e-4)
    except CheckedEvaluationRefusal as refusal:
        assert refusal.reason not in ('first_support', 'second_support')


# ---------------------------------------------------------------- Codex review round 2 reproducers

def test_bezier_witness_stays_inside_the_directrix_domain():
    # r2 HIGH 1: start 2^-54, sweep 1 rounds to the end 1.0; the exact chart end 1 + 2^-54 lies off the wall.
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.branch_curves import BezierQuadricCurve
    from anygeometry.quadric_algebra import QuadricSupport
    z = 2.0 ** 52
    wall = BezierRuledSupport(((0., 1., z), (.5, 1., z), (1., 1., z)), (0., 0., 1.))
    plane = QuadricSupport("plane", (1., 0., 0.), (1., -2.0 ** -54, 2.0 ** -52))
    with pytest.raises(CheckedEvaluationRefusal):
        BezierQuadricCurve(wall, plane, 2.0 ** -54, 1.).evaluate_checked(1., 1e-15)


@pytest.mark.parametrize('scale', [1., 2.])
def test_nonsymmetric_support_matrix_is_refused(scale):
    # r2 HIGH 2: the stored plan expands a nonsymmetric matrix as if symmetric (another curve).
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    pipe = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2.)
    support = QuadricSupport("general", matrix=(0.,) * 6 + (2.0 ** 60, 0., scale),
                             linear=(0., -.5, 0.), constant=2.0 ** -42)
    with pytest.raises(CheckedEvaluationRefusal) as info:
        QuadricIntersectionCurve(pipe, support, 0., .25, 1, "left_square").evaluate_checked(0., 1e-29)
    assert info.value.reason == 'nonsymmetric_support'


def test_exhausted_budget_is_reported_as_undecidable():
    # r2 MEDIUM: a budget exhausted in the witness search was reported as 'branch_piece'.
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    plane = QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.))
    curve = QuadricIntersectionCurve(Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.), plane, 1e100, .1, 1)
    with pytest.raises(CheckedEvaluationRefusal) as info:
        curve.evaluate_checked(.5, 1e-10)
    assert info.value.reason == 'undecidable'


def test_subnormal_fold_reach_is_not_rounded_up():
    # r2 LOW: with subnormal r_small and tol the (1 - 8 eps) factor did not round down.
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    tiny = math.ulp(0.)

    class Stub:
        parameterization = 'left_square'
        first = type('S', (), {'radius': tiny})()
        second = type('S', (), {'radius': 1.})()
    reach = checked_reach(Stub(), 2 * tiny)
    assert Fraction(reach) ** 2 <= 16 * Fraction(tiny) * Fraction(2 * tiny)


def test_oversized_integer_tolerance_is_a_geometry_error():
    # r2 LOW: float(10**400) raised OverflowError past the validation.
    _first, curves = _ninety_degree_pair()
    with pytest.raises(GeometryError):
        curves[0].evaluate_checked(0., 10 ** 400)


# ---------------------------------------------------------------- Codex review round 3 reproducers
# (r3 HIGH, a module-level lock rejected by the planner's callable manifest, is covered by the existing
#  tests/test_planning_interior_compatibility.py::test_real_dormant_capture_and_context_drift.)

def test_module_holds_no_lock_or_cache_state():
    # The planner's callable manifest declines qualified planning on unsupported module state
    # (first a lock, then a cache holding curves); after checked calls the module holds none.
    import _thread
    import anygeometry.checked_evaluation as module
    _first, curves = _ninety_degree_pair()
    for curve in curves:
        curve.evaluate_checked(np.array(PARAMS), TOL)
    for name, value in vars(module).items():
        assert not isinstance(value, (_thread.LockType, _thread.RLock, dict, list, set)) or name.startswith('__'), name


def test_huge_affine_stretch_gives_a_typed_answer():
    # r3 MEDIUM: the stretch bound overflowed a float conversion and escaped as a plain GeometryError.
    from anygeometry.quadric_algebra import QuadricSupport
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    plane = QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.))
    curve = QuadricIntersectionCurve(Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.), plane, 0., .25, 1)
    image = curve.transformed(((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1e155, 0.), (0., 0., 0., 1.)))
    value = image.evaluate(0.)
    try:
        checked = image.evaluate_checked(0., 1e-10)
    except CheckedEvaluationRefusal:
        return
    assert checked.tobytes() == value.tobytes()


def test_subclass_of_a_supported_curve_is_a_typed_error():
    # r3 LOW: dispatch by class name sent a subclass down the wrong path (AttributeError).
    # r4b HIGH: subclass overrides could change the returned values after they were checked, so
    # subclasses are refused with a GeometryError.
    from anygeometry.exact_curves import CylinderIntersectionCurve

    class Sub(CylinderIntersectionCurve):
        __slots__ = ()
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2.)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1., 2.)
    curve = Sub(first, second, 0., .25, 1)
    with pytest.raises(GeometryError) as info:
        curve.evaluate_checked(0., 1e-10)
    assert 'not subclasses' in str(info.value)


def test_returned_array_is_an_owned_copy_of_the_checked_values(monkeypatch):
    # r4b HIGH: the returned object was evaluate()'s own result, so whoever else held its buffer could
    # change the handed-out values after the check.  Here evaluate() returns a view of a buffer the test
    # keeps; writing to that buffer afterwards must not change what evaluate_checked handed out.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    _first, curves = _ninety_degree_pair()
    params = np.array([.25, .75])
    original = CylinderIntersectionCurve.evaluate
    held = {}

    def evaluate(self, parameters):
        buffer = np.array(original(self, parameters), dtype=np.float64)
        held['buffer'] = buffer
        return buffer[...]                       # a view of the held buffer
    monkeypatch.setattr(CylinderIntersectionCurve, 'evaluate', evaluate)
    checked = curves[0].evaluate_checked(params, TOL)
    before = checked.copy()
    held['buffer'][0, 0] += 1.0                  # 1 unit off the first support
    assert checked.tobytes() == before.tobytes()
    assert checked.flags.owndata and not np.shares_memory(checked, held['buffer'])


# ---------------------------------------------------------------- Codex review round 4 reproducers

def test_values_handed_out_are_the_values_checked():
    # r4 HIGH: a subclass whose evaluate() returns int64 had its x rounded to 2^53 for the check
    # but handed out 2^53 + 1, one unit off the first support.
    from anygeometry.exact_curves import CylinderIntersectionCurve

    class Sub(CylinderIntersectionCurve):
        __slots__ = ()

        def evaluate(self, parameters):
            return np.array([2 ** 53 + 1, 0, 1], dtype=np.int64)
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2.)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1., 2.)
    shift = ((1., 0., 0., 2. ** 53 - 1), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    curve = Sub(first, second, 0., .25, 1, transform=shift)
    with pytest.raises(GeometryError):
        curve.evaluate_checked(0., 1e-10)


def test_unsupported_curve_is_a_geometry_error():
    # r4 LOW: an EllipticArc reached checked_reach (AttributeError) before the type guard.
    from anygeometry.exact_curves import EllipticArc
    arc = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., 1.)
    with pytest.raises(GeometryError):
        evaluate_checked(arc, 0., 1e-10)


def test_class_guard_uses_identity_not_equality():
    # r5 MEDIUM: dict lookup of type(curve) let a metaclass that compares equal to the library class
    # through the exact-class guard.
    from anygeometry.exact_curves import CylinderIntersectionCurve

    class EqualToLibraryClass(type):
        def __hash__(cls):
            return hash(CylinderIntersectionCurve)

        def __eq__(cls, other):
            return other is cls or other is CylinderIntersectionCurve

    class Derived(CylinderIntersectionCurve, metaclass=EqualToLibraryClass):
        pass
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2.)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1., 2.)
    with pytest.raises(GeometryError) as info:
        Derived(first, second, 0., .25, 1).evaluate_checked(0., 1e-10)
    assert 'not subclasses' in str(info.value)
