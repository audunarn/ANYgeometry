"""R4 E6 slice 3, contract A (R4-E6S3-DESIGN-20261210.md; owner decisions 69, 72, 73, 74).

Slice 1: the certificate's memo holds no module-level object, and the missing-event repair of the legacy
nonparallel producer (owner decision 72: main omits a certified 0.4058 curve on the planning_threads pair).
"""
import gc
import math
import sys
import types
from fractions import Fraction

import pytest

import anygeometry.r4_legacy_nonparallel_cylinders as certificate
from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.surfaces import Cylinder

HALF_PI = 1.5707963267948966


def _main():
    return Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 6., 0., HALF_PI)


def _threads_second(start=HALF_PI):
    # planning_threads pair (design 1a): the second window's end plane at fl(pi) is 1.2e-16 rad from parallel to the
    # first axis; main loses the event at 0.3439 there.
    return Cylinder((1.1, -1.9, -0.7), (0., 0.9393727128473789, 0.34289780745545134), (1., 0., 0.), .4, 4., start,
                    HALF_PI)


def _module_definitions():
    """Ids of the values bound at module level in the anygeometry package (the planning ledger's definitions)."""
    out = {}
    for name, module in list(sys.modules.items()):
        if not name.startswith('anygeometry') or not isinstance(module, types.ModuleType):
            continue
        for attribute, value in vars(module).items():
            if attribute == '_MEMO' or isinstance(value, (type, types.ModuleType, types.FunctionType, int, str, float,
                                                          bool, bytes, type(None))):
                continue
            out[id(value)] = name + '.' + attribute
            if isinstance(value, tuple):
                for i, item in enumerate(value):
                    if not isinstance(item, (int, str, float, bool, type(None))):
                        out[id(item)] = f'{name}.{attribute}[{i}]'
    return out


def test_the_certificate_memo_holds_no_module_level_object():
    # tests/test_planning_census_reserved_budgets_20261125.py::test_full_caches... declined the memo: an entry held
    # the module's own ``_ROTATIONS[0]`` (registered cache descendant aliases protected definition).
    certificate._MEMO.clear()
    for second in (_threads_second(), _threads_second(math.pi),
                   Cylinder((-1.2, 0., -2.), (0., 0., 1.), (1., 0., 0.), .45, 4., 0., HALF_PI)):
        try:
            cylinder_cylinder_support(_main(), second, tolerance=1e-9)
        except certificate.NonparallelCylinderCertificateRefusal:
            pass
    assert certificate._MEMO
    definitions = _module_definitions()
    seen, pending, aliased = set(), list(certificate._MEMO.values()), []
    while pending:
        value = pending.pop()
        if id(value) in seen or isinstance(value, (type, types.ModuleType, types.FunctionType)):
            continue
        seen.add(id(value))
        if id(value) in definitions and not isinstance(value, (int, str, float, bool, bytes, type(None))) \
                and value != ():
            aliased.append(definitions[id(value)])
        pending.extend(_children(value))
    assert aliased == []


def _children(value):
    if isinstance(value, dict):
        return [*value.keys(), *value.values()]
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    out = list(gc.get_referents(value))
    if hasattr(value, '__dict__'):
        out.extend(vars(value).values())
    for klass in type(value).__mro__:
        for slot in getattr(klass, '__slots__', ()):
            if hasattr(value, slot):
                out.append(getattr(value, slot))
    return out


def _on_both_round_supports(first, second, point, limit):
    """Exact residual check of a float point against both stored round supports: the distance to each axis line
    differs from the radius by at most ``limit`` (squared distances compared exactly)."""
    from anygeometry.exact_predicates import exact
    p = [exact(float(x)) for x in point]
    for cylinder in (first, second):
        o = [exact(float(x)) for x in cylinder.origin]
        a = [exact(float(x)) for x in cylinder.axis]
        d = [x-y for x, y in zip(p, o)]
        aa = sum(x*x for x in a)
        along = sum(x*y for x, y in zip(d, a))
        squared = sum(x*x for x in d) - along*along/aa
        r = exact(float(cylinder.radius))
        if not (r-limit)**2 <= squared <= (r+limit)**2:
            return False
    return True


def test_the_omitted_threads_curve_is_repaired():
    # Owner decision 72: main returns nothing on this pair; the exact branch -1 is material on [0, 0.343944898...].
    first, second = _main(), _threads_second()
    result = cylinder_cylinder_support(first, second, tolerance=1e-9)
    assert [(c.branch, c.parameterization, c.start_angle) for c in result.curves] == [(-1, 'linear', 0.)]
    (curve,) = result.curves
    assert abs(curve.sweep_angle - 0.3439448981712907) < 1e-15
    assert result.points == ()
    for k in range(33):
        assert _on_both_round_supports(first, second, curve.evaluate(k/32), Fraction(1, 10**12))


def test_the_companion_threads_curve_starts_at_the_exact_window_start():
    # Same cause: with the second window [fl(pi), 3 pi / 2] main publishes branch -1 over [0, 0.7549], of which
    # [0, 0.3439] is certified outside the second window.
    first, second = _main(), _threads_second(math.pi)
    result = cylinder_cylinder_support(first, second, tolerance=1e-9)
    assert [(c.branch, c.parameterization) for c in result.curves] == [(-1, 'right_square')]
    (curve,) = result.curves
    assert abs(curve.start_angle - 0.3439448981712907) < 1e-15
    assert abs(curve.start_angle + curve.sweep_angle - 0.7549196782340334) < 1e-12
    for k in range(33):
        assert _on_both_round_supports(first, second, curve.evaluate(k/32), Fraction(1, 10**12))


# --- slice 2: A2 (binding, directed lift) and A6 (pieces below resolution) ---------------------------------------

def _quadric_pair(start=0.):
    # quadric charts pair: a 4.6e-17 rad material sliver at the first window's start (design 1b).
    first = Cylinder((0., 0., -1.5), (0., 0., 1.), (1., 0., 0.), 1., 3., start, .7853981633974483-start)
    second = Cylinder((0., 0., 0.), (0.9848077530122081, 0., 0.17364817766693036), (0., 1., 0.), .75, 3.,
                      HALF_PI, .7853981633974483)
    return first, second


def _certify(first, second, result, tolerance):
    from anygeometry.analytic_supports import _certified_nodes
    return certificate.certify_nonparallel_pair(first, second, result, tolerance, lambda: None,
                                                nodes=_certified_nodes(first, second))


def _tee():
    second = Cylinder((-1.2, 0., -2.), (0., 0., 1.), (1., 0., 0.), .45, 4., 0., HALF_PI)
    result = cylinder_cylinder_support(_main(), second, tolerance=1e-9)
    assert len(result.curves) == 1
    return _main(), second, result


def test_a_sliver_below_resolution_is_accepted_and_counted():
    # Owner decision 73: diameter <= min(tol / 2, 16 ulp(L)); records as on main (empty), the sliver counted.
    first, second = _quadric_pair()
    result = cylinder_cylinder_support(first, second, tolerance=1e-10)
    assert result.curves == () and result.points == ()
    assert _certify(first, second, result, 1e-10).below_resolution == ((1, 0, 1),)


def test_a_constructed_piece_above_sixteen_ulps_refuses():
    # A 1e-14 rad material piece at tolerance 1e-9: inside the 64 eps event envelope, so the legacy chart still merges
    # its events (owner decision 84, residual), and above 16 ulp(L): not below resolution, so the certificate refuses.
    first, second = _quadric_pair(-1e-14)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="material_not_covered"):
        cylinder_cylinder_support(first, second, tolerance=1e-9)


def test_a_constructed_piece_beyond_the_event_envelope_refuses_the_merge():
    # Owner decision 88: the earlier 1e-13 rad piece lies beyond the envelope; its merge is refused first (decision 79).
    from anygeometry.analytic_supports import EventMergeRefusal
    first, second = _quadric_pair(-1e-13)
    with pytest.raises(EventMergeRefusal):
        cylinder_cylinder_support(first, second, tolerance=1e-9)


def test_a_record_with_an_affine_transform_refuses():
    # Codex high 2: a transform that fixes both published ends (a stretch about the chord's plane) moves the interior
    # by up to half its distance from that plane; the angles of such a record say nothing about the verdict.
    import dataclasses
    import numpy as np
    from types import SimpleNamespace
    first, second, result = _tee()
    (curve,) = result.curves
    p0, p1 = np.asarray(curve.evaluate(0.)), np.asarray(curve.evaluate(1.))
    d = (p1-p0)/np.linalg.norm(p1-p0)
    n = np.cross(d, (0., 0., 1.) if abs(d[2]) < .9 else (1., 0., 0.))
    n /= np.linalg.norm(n)
    matrix = np.eye(4)
    matrix[:3, :3] += .5*np.outer(n, n)
    matrix[:3, 3] = -.5*n*float(n @ p0)
    moved = dataclasses.replace(curve, transform=tuple(map(tuple, matrix)))
    assert np.linalg.norm(np.asarray(moved.evaluate(0.))-p0) < 1e-12
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, SimpleNamespace(curves=(moved,), points=()), 1e-9)


def test_a_record_of_other_supports_refuses():
    import dataclasses
    from types import SimpleNamespace
    first, second, result = _tee()
    (curve,) = result.curves
    other = Cylinder((-1.2, 0., -2.), (0., 0., 1.), (1., 0., 0.), .45, 4.5, 0., HALF_PI)
    moved = dataclasses.replace(curve, second=other)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, SimpleNamespace(curves=(moved,), points=()), 1e-9)


def test_an_end_a_turn_away_refuses():
    # A2: every end carries its turn; an end a whole turn outside the first window is not one of its events.
    import dataclasses
    from types import SimpleNamespace
    first, second, result = _tee()
    (curve,) = result.curves
    turned = dataclasses.replace(curve, start_angle=curve.start_angle+2*math.pi)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="end_outside_window"):
        _certify(first, second, SimpleNamespace(curves=(turned,), points=()), 1e-9)


# --- slice 2, Codex review round 1 ----------------------------------------------------------------------------------

def test_a6_encloses_a_run_across_the_closing_cut_once():
    # Codex r1 HIGH 1: the material run at the cut of a closed turn is one run; its halves are each below
    # 16 ulp(L) = 3.55e-15 but the joined chord is 4.6e-15, so the empty record refuses.
    from types import SimpleNamespace
    t = .287
    first = Cylinder((0., 0., 1.), (0., 0., 1.), (math.cos(t), -math.sin(t), 0.), 1e-12, 2e-13, t, math.tau)
    second = Cylinder((1e-12*math.cos(.0023), 0., 1.+1e-13), (1., 0., 0.), (0., 1., 0.), 1e-13, 3e-12, 0., math.tau)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="material_not_covered"):
        _certify(first, second, SimpleNamespace(curves=(), points=()), 8e-15)


def test_a_curve_subclass_or_extra_record_fields_refuse():
    # Codex r1 HIGH 2: a subclass can override the evaluator; segments or a coincident flag are not checked.
    from types import SimpleNamespace
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first, second, result = _tee()
    (curve,) = result.curves

    class Moved(CylinderIntersectionCurve):
        def evaluate(self, t):
            return super().evaluate(t)

    moved = Moved(curve.first, curve.second, curve.start_angle, curve.sweep_angle, curve.branch,
                  curve.parameterization)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, SimpleNamespace(curves=(moved,), points=()), 1e-9)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, SimpleNamespace(curves=(curve,), points=(), segments=(((0., 0., 0.), (1., 0., 0.)),)),
                 1e-9)


def test_a_descending_full_turn_with_curves_refuses():
    # Codex r1 MEDIUM 3: the verdict runs upward from the stored start; curves of a descending full turn lie a
    # signed turn away from it.
    import dataclasses
    from types import SimpleNamespace
    _, second, result = _tee()
    first = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 6., 0., -math.tau)
    curves = tuple(dataclasses.replace(curve, first=first) for curve in result.curves)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="descending_full_turn"):
        _certify(first, second, SimpleNamespace(curves=curves, points=()), 1e-9)


def test_a_run_the_curve_covers_is_not_counted():
    # Codex r1 MEDIUM 4: the window starts 2e-16 before the -1 branch's cap event; the +1 curve starts at the window
    # start, so its first piece is covered although its end is matched to the cluster.
    z0 = -math.nextafter(2, 0)
    first = Cylinder((0., 0., z0), (0., 0., 1.), (1., 0., 0.), 1., 4., 2.980232236104941e-08-2e-16, 1.)
    second = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 2., 6., 0., math.pi)
    result = cylinder_cylinder_support(first, second, tolerance=1e-9)
    assert [c.branch for c in result.curves] == [1, 1]
    assert _certify(first, second, result, 1e-9).below_resolution == ()


def test_a_cached_refusal_is_raised_fresh():
    # Codex r1 MEDIUM 5: the memo kept the exception, whose traceback grew on every hit and held caller frames.
    first = _main()
    second = Cylinder((-1.2, 0., -2.), (0., 0., 1.), (1., 0., 0.), .45, 4., 0., 7.)
    certificate._MEMO.clear()
    caught = []
    for _ in range(3):
        with pytest.raises(certificate.NonparallelCylinderCertificateRefusal) as error:
            certificate._prepared(first, second, lambda: None)
        caught.append(error.value)
    assert caught[0] is not caught[1] and str(caught[0]) == str(caught[2])
    assert all(not isinstance(value, BaseException) for value in certificate._MEMO.values())


# --- slice 2, Codex review round 2 ----------------------------------------------------------------------------------

def test_supports_that_only_compare_equal_refuse():
    # Codex r2 HIGH: an exact CylinderIntersectionCurve on support subclasses whose __eq__ is always True.
    import dataclasses
    from types import SimpleNamespace
    from anygeometry.exact_curves import _CylinderSupport

    class Agreeable(_CylinderSupport):
        def __eq__(self, other):
            return True

        __hash__ = _CylinderSupport.__hash__

    first, second, result = _tee()
    (curve,) = result.curves
    moved = [Agreeable(**{f.name: getattr(s, f.name) for f in dataclasses.fields(s)}) for s in (curve.first, curve.second)]
    moved = [dataclasses.replace(s, origin=tuple(x+100. for x in s.origin)) for s in moved]
    bad = dataclasses.replace(curve, first=moved[0], second=moved[1])
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, SimpleNamespace(curves=(bad,), points=()), 1e-9)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, SimpleNamespace(curves=(curve,), points=(), cap_source=object()), 1e-9)


def test_coverage_is_the_union_of_the_curves():
    # Codex r2 MEDIUM: one +1 curve counts nothing; the same curve split in two without a gap must not either.
    from types import SimpleNamespace
    first = Cylinder((0., 0., -math.nextafter(2, 0)), (0., 0., 1.), (1., 0., 0.), 1., 4., 0., .001)
    second = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 2., 6., 0., 3*math.pi/2+2.**-26)
    from anygeometry.exact_curves import CylinderIntersectionCurve
    whole = SimpleNamespace(curves=(CylinderIntersectionCurve(first, second, 0., .001, 1),), points=())
    assert _certify(first, second, whole, 1e-9).below_resolution == ()
    cut = 2.9802322203998295e-8
    split = SimpleNamespace(curves=(CylinderIntersectionCurve(first, second, 0., cut, 1),
                                    CylinderIntersectionCurve(first, second, cut, .001-cut, 1)), points=())
    assert _certify(first, second, split, 1e-9).below_resolution == ()


def test_a_callback_refusal_is_not_memoised():
    # Codex r2 LOW: a refusal raised by the caller's check is the caller's; it is re-raised, never cached.
    from anygeometry.r4_round_cylinder import RoundCylinderRefusal

    class Local(RoundCylinderRefusal):
        pass

    def check():
        raise Local("caller")

    certificate._MEMO.clear()
    for _ in range(2):
        with pytest.raises(Local):
            certificate._prepared(_main(), _threads_second(), check)
    assert certificate._MEMO == {}


# --- slice 2, Codex review round 3 (owner decision 76: fix the class) ------------------------------------------------

def _split_tee_with(origin_type):
    """The tee curve split at 1.25 and 1.375; the middle curve's support origins rebuilt as ``origin_type``."""
    import dataclasses
    from types import SimpleNamespace
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first, second, result = _tee()
    (curve,) = result.curves
    end = curve.start_angle+curve.sweep_angle
    supports = [dataclasses.replace(s, origin=origin_type(s.origin)) for s in (curve.first, curve.second)]
    pieces = (CylinderIntersectionCurve(curve.first, curve.second, curve.start_angle, 1.25-curve.start_angle,
                                        curve.branch, curve.parameterization),
              CylinderIntersectionCurve(supports[0], supports[1], 1.25, .125, curve.branch),
              CylinderIntersectionCurve(curve.first, curve.second, 1.375, end-1.375, curve.branch))
    return first, second, SimpleNamespace(curves=pieces, points=())


def test_a_support_origin_of_a_tuple_subclass_refuses():
    # Codex r3 HIGH: exact _CylinderSupport instances whose origin is a tuple subclass that iterates the stored
    # floats but adds 100 when NumPy reads it; the middle curve then lies near (99, 100, 101).
    import numpy as np

    class Shifted(tuple):
        def __array__(self, dtype=None, copy=None):
            return np.asarray(tuple(self), dtype=dtype or float)+100.

        def __add__(self, other):
            return np.asarray(self)+other

    first, second, record = _split_tee_with(Shifted)
    assert np.linalg.norm(np.asarray(record.curves[1].evaluate(.5))) > 100.
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, record, 1e-9)
    # The same split on exact tuples certifies.
    first, second, record = _split_tee_with(tuple)
    assert _certify(first, second, record, 1e-9).below_resolution == ()


def test_a_caller_round_refusal_is_not_memoised():
    # Codex r3 MEDIUM: an exception the caller's check raises is the caller's, whatever its type; never cached.
    from anygeometry.r4_round_cylinder import RoundCylinderRefusal
    first, second, _ = _tee()

    def check():
        raise RoundCylinderRefusal("caller")

    certificate._MEMO.clear()
    with pytest.raises(RoundCylinderRefusal, match="caller"):
        certificate._prepared(first, second, check)
    assert certificate._MEMO == {}
    assert certificate._prepared(first, second, lambda: None) is not None


def test_a_wrapped_run_covered_by_the_union_is_not_counted():
    # Codex r3 LOW: a run across the closing cut (j beyond the wrap) is covered when its suffix up to the wrap and
    # its prefix from the turn's start are each inside the union of the curves' spans.
    from types import SimpleNamespace as S
    angles = [S(lo=Fraction(k), hi=Fraction(k)) for k in range(6)]       # five pieces, wrap = angles[5]
    whole = [(Fraction(0), Fraction(5))]
    assert certificate._counted({(1, 1, 6)}, angles, {1: whole, -1: []}, 5) == []
    assert certificate._counted({(1, 1, 6)}, angles, {1: [(Fraction(1), Fraction(5))], -1: []}, 5) == [(1, 1, 6)]
    assert certificate._counted({(1, 1, 3)}, angles, {1: whole, -1: []}, 5) == []


# --- decision 76, Codex review round 4 (the same class: nothing the caller holds reaches the published record) --------

def test_a_float64_lookalike_scalar_refuses():
    # Codex r4 HIGH 1: a float64 subclass whose metaclass compares equal to numpy.float64 and whose __float__ gives the
    # stored value, while numpy computes with x + 100.
    import dataclasses
    import numpy as np
    from types import SimpleNamespace

    class Meta(type):
        def __eq__(cls, other):
            return other is np.float64 or type.__eq__(cls, other)

        __hash__ = type.__hash__

    class float64(np.float64, metaclass=Meta):
        def __new__(cls, x):
            value = super().__new__(cls, x+100.)
            value.stored = x
            return value

        def __float__(self):
            return self.stored

    first, second, result = _tee()
    (curve,) = result.curves
    supports = [dataclasses.replace(s, origin=(float64(float(s.origin[0])), *s.origin[1:])) for s in (curve.first, curve.second)]
    moved = dataclasses.replace(curve, first=supports[0], second=supports[1])
    assert abs(float(moved.evaluate(.5)[0]-curve.evaluate(.5)[0])-100.) < 1e-9
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, SimpleNamespace(curves=(moved,), points=()), 1e-9)


def _tangent_pair():
    # Perpendicular unit cylinders tangent at (0, 1, 0): one isolated contact.
    return (Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.),
            Cylinder((-2., 2., 0.), (1., 0., 0.), (0., 1., 0.), 1., 4.))


def test_only_the_certified_snapshot_is_published():
    # Codex r4 HIGH 2: the caller's point array moved by a late callback, and a nonempty segments tuple whose __bool__
    # is False.
    import numpy as np
    from types import SimpleNamespace
    first, second = _tangent_pair()
    point = np.array([0., 1., 0.])
    calls = []

    def check():
        calls.append(1)
        point[0] = 100.
    certificate._MEMO.clear()
    proved = certificate.certify_nonparallel_pair(first, second, SimpleNamespace(curves=(), points=(point,)), 1e-9,
                                                  check)
    assert calls and point[0] == 100.
    assert [tuple(map(float, p)) for p in proved.points] == [(0., 1., 0.)] and proved.curves == ()
    published = proved.published()
    assert published.points == proved.points and published.curves == ()

    class Hidden(tuple):
        def __bool__(self):
            return False
    _, second2, result = _tee()
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(_main(), second2, SimpleNamespace(curves=result.curves, points=(),
                                                   segments=Hidden((((0., 0., 0.), (1., 0., 0.)),))), 1e-9)


def test_a_callback_cannot_poison_the_memo_without_raising():
    # Codex r4 MEDIUM 1: the callback zeroes the pair's radial array during the first computation and restores it.
    first, second, _ = _tee()
    radial = first.radial_direction
    saved = radial.copy()
    done = []

    def check():
        if not done:
            done.append(1)
            radial.flags.writeable = True
            radial[:] = 0.
    certificate._MEMO.clear()
    try:
        certificate._prepared(first, second, check)
    except certificate.RoundCylinderRefusal:
        pass
    radial[:] = saved
    assert certificate._prepared(first, second, lambda: None) is not None


def test_a_callback_exception_keeps_its_identity():
    # Codex r4 MEDIUM 2: a callback _ChartBoundary was swallowed by the rotation retry (a later exception escaped), and a
    # callback refusal in the certification phase was swallowed by the decision-72 repair.
    import sys
    first, second, _ = _tee()
    raised = []

    def check():
        error = certificate._ChartBoundary() if not raised else RuntimeError("second")
        raised.append(error)
        raise error
    certificate._MEMO.clear()
    with pytest.raises(certificate._ChartBoundary) as caught:
        certificate._prepared(first, second, check)
    assert caught.value is raised[0] and certificate._MEMO == {}

    mine = certificate.NonparallelCylinderCertificateRefusal("caller")
    state = []

    def certifying():
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == "_certify" and frame.f_globals.get("__name__") == certificate.__name__:
                return True
            frame = frame.f_back
        return False

    def late():
        if not state and certifying():
            state.append(1)
            raise mine
        return False
    certificate._MEMO.clear()
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal) as caught:
        cylinder_cylinder_support(_main(), _threads_second(), tolerance=1e-9, cancellation_check=late)
    assert state and caught.value is mine


def test_a_malformed_point_refuses_typed():
    # Codex r4 LOW: a 0-d array point raised TypeError.
    import numpy as np
    from types import SimpleNamespace
    first, second, result = _tee()
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="record_not_bound"):
        _certify(first, second, SimpleNamespace(curves=result.curves, points=(np.array(0.),)), 1e-9)


# --- owner decision 81 (Codex r5): pair, tolerance and nodes read once at entry; memoised only after a clean return ---

def _record_bits(result):
    return ([(c.start_angle, c.sweep_angle, c.branch, c.parameterization, tuple(map(float, c.evaluate(0.))),
              tuple(map(float, c.evaluate(1.)))) for c in result.curves],
            [tuple(map(float, p)) for p in result.points])


def _in_frame(name):
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_name == name and frame.f_globals.get("__name__") == certificate.__name__:
            return True
        frame = frame.f_back
    return False


@pytest.mark.parametrize("pair", ["threads", "tee"])
def test_a_callback_cannot_move_the_pair_the_producer_reads(pair):
    # Codex r5 HIGH 1: the callback translates both caller origins by +8 at the producer's first poll; the proof used
    # the original pair while the decision-72 repair (threads) or publication (tee) read the moved one.
    def pair_of():
        return (_main(), _threads_second()) if pair == "threads" else (_main(), _tee()[1])
    certificate._MEMO.clear()
    clean = _record_bits(cylinder_cylinder_support(*pair_of(), tolerance=1e-9))
    first, second = pair_of()
    moved = []

    def poll():
        if not moved:
            moved.append(1)
            for cylinder in (first, second):
                cylinder.origin.flags.writeable = True
                cylinder.origin[0] += 8.
        return False
    certificate._MEMO.clear()
    result = cylinder_cylinder_support(first, second, tolerance=1e-9, cancellation_check=poll)
    assert moved and _record_bits(result) == clean


def test_a_tolerance_is_read_once():
    # Codex r5 HIGH 2: a float subclass whose __float__ relaxes from 1e-9 to 0.01 once the check has run.
    from types import SimpleNamespace
    first, second = _tangent_pair()
    flipped = []

    class Relaxing(float):
        def __float__(self):
            return .01 if flipped else 1e-9

    def check():
        flipped.append(1)
    record = SimpleNamespace(curves=(), points=((0.001, 1., 0.),))
    certificate._MEMO.clear()
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal):
        certificate.certify_nonparallel_pair(first, second, record, Relaxing(1e-9), check)
    flipped.clear()
    certificate._MEMO.clear()
    clean = _record_bits(cylinder_cylinder_support(*_tangent_pair(), tolerance=1e-9))
    certificate._MEMO.clear()
    assert _record_bits(cylinder_cylinder_support(first, second, tolerance=Relaxing(1e-9),
                                                  cancellation_check=lambda: bool(flipped.append(1)))) == clean


def test_a_late_callback_failure_leaves_no_memo_entry():
    # Codex r5 MEDIUM 1: a failure of the check after the verdict was prepared left a _Prepared entry in the memo.
    first, second, result = _tee()

    class Late(Exception):
        pass

    def check():
        if _in_frame("_certify") and not _in_frame("_prepared"):
            raise Late
    certificate._MEMO.clear()
    with pytest.raises(Late):
        certificate.certify_nonparallel_pair(first, second, result, 1e-9, check)
    assert certificate._MEMO == {}
    other = _tee()[1]
    certificate._MEMO.clear()
    with pytest.raises(Late):
        cylinder_cylinder_support(_main(), other, tolerance=1e-9, cancellation_check=lambda: check() or False)
    assert certificate._MEMO == {}
    # A clean return is memoised.
    certificate._MEMO.clear()
    certificate.certify_nonparallel_pair(first, second, result, 1e-9, lambda: None)
    assert len(certificate._MEMO) == 1


def test_nodes_are_read_once():
    # Codex r5 MEDIUM 2: a check that clears the caller's nodes dict suppressed node_identity.
    first, second, result = _tee()
    for check_of in (lambda nodes: (lambda: None), lambda nodes: nodes.clear):
        nodes = {42: object()}
        certificate._MEMO.clear()
        with pytest.raises(certificate.NonparallelCylinderCertificateRefusal, match="node_identity"):
            certificate.certify_nonparallel_pair(first, second, result, 1e-9, check_of(nodes), nodes=nodes)


def test_a_guard_passed_in_still_raises_the_original():
    # Codex r5 LOW 1: a _Guarded passed to the certificate leaked the private _CallerFailure.
    first, second, result = _tee()
    mine = certificate._ChartBoundary()

    def check():
        raise mine
    certificate._MEMO.clear()
    with pytest.raises(certificate._ChartBoundary) as caught:
        certificate.certify_nonparallel_pair(first, second, result, 1e-9, certificate._Guarded(check))
    assert caught.value is mine
    assert certificate._MEMO == {}


def test_a_reentrant_clean_call_is_not_memoised_before_the_outer_call_ends():
    # Codex r6 MEDIUM 2: a callback certifies the same pair with a no-op check, then raises.
    first, second, result = _tee()

    class Late(Exception):
        pass
    entered = []

    def check():
        if not entered:
            entered.append(1)
            certificate.certify_nonparallel_pair(first, second, result, 1e-9, lambda: None)
            raise Late
    certificate._MEMO.clear()
    with pytest.raises(Late):
        certificate.certify_nonparallel_pair(first, second, result, 1e-9, check)
    assert entered and certificate._MEMO == {}


def test_eviction_tolerates_a_concurrently_evicted_key(monkeypatch):
    # Codex r6 MEDIUM 1: another publisher evicted the oldest key between this one's choice and its pop.
    class Raced(dict):
        def __iter__(self):
            yield ("evicted elsewhere",)
    memo = Raced((("old", k), k) for k in range(certificate._MEMO_SIZE))
    monkeypatch.setattr(certificate, "_MEMO", memo)
    guard = certificate._Guarded(lambda: None)
    guard.pending[("new",)] = "hit"
    certificate._publish(guard, None)
    assert memo[("new",)] == "hit"


def test_a_saved_context_cannot_stage_into_a_finished_call():
    # Codex r7 MEDIUM 2: a callback saves its context and raises; a later clean call in that context staged its entry
    # into the finished guard instead of the memo.
    import contextvars
    first, second, result = _tee()
    saved = []

    class Late(Exception):
        pass

    def check():
        saved.append(contextvars.copy_context())
        raise Late
    certificate._MEMO.clear()
    with pytest.raises(Late):
        certificate.certify_nonparallel_pair(first, second, result, 1e-9, check)
    assert certificate._MEMO == {}
    saved[0].run(certificate.certify_nonparallel_pair, first, second, result, 1e-9, lambda: None)
    assert len(certificate._MEMO) == 1


# --- slice 3, Codex r15 (A3 clamp, A4 outward pieces, bridges, A5 samples, cell budget) ----------------------------

def _certify_records(first, second, curves, tolerance):
    return certificate.certify_nonparallel_pair(first, second, types.SimpleNamespace(curves=tuple(curves), points=()),
                                                tolerance, lambda: None)


def _refusal_of(first, second, curves, tolerance):
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal) as caught:
        _certify_records(first, second, curves, tolerance)
    return caught.value.reason


def test_a_clamped_point_outside_a_fold_is_not_a_zero_of_the_model():
    # Codex r15 high 1: two linear branches start 3.46e-13 rad outside the fold; the evaluator clamps the negative
    # model discriminant to the point zeta = eps, which A3 took for a zero of Fm (A3 0, A3 + A4 4.4e-15). The
    # radial chord alone exceeds tol / 4 at tol 1e-12.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (0., 1., 0.), 1+2.**-25, 4., 10*math.tau+1e-4, 9e-4)
    second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 4.)
    events = certificate._prepared(first, second, lambda: None).verdict.events
    assert [sorted(event.tags[1]) for event in events] == [["window1_start"], ["fold"], ["window1_end"]]
    end = float(events[2].angle.lo)
    for gap in (3.5e-13,):
        start = float(events[1].angle.lo)-gap
        curves = [CylinderIntersectionCurve(first, second, start, end-start, b, "linear") for b in (1, -1)]
        assert _refusal_of(first, second, curves, 1e-12) in ("a3_a4_budget", "a3_not_certified")


def test_an_end_outward_past_a_cluster_pays_for_every_outward_piece():
    # Codex r15 high 2: the positive cap event precedes the negative one by 1.6e-15 rad (material between them); a
    # positive record starting 3.5e-10 rad before its cap matched both, faced the later one and skipped A4 because
    # only the first outward piece was checked. Its start is 3.5e-10 from exact material (tol / 4 = 2.5e-10).
    from anygeometry.exact_curves import CylinderIntersectionCurve
    u = 1.9
    first = Cylinder((0., 0., -u), (0., 0., 1.), (1., 0., 0.), 1., 2*u+2.**-51, .55, .35)
    second = Cylinder((-2., 0., 0.), (1., 0., 0.), (0., 1., 0.), 2., 4.)
    verdict = certificate._prepared(first, second, lambda: None).verdict
    a, b = (float(event.angle.lo) for event in verdict.events[1:3])
    assert 0 < b-a < 1e-14 and [m[1] for m in verdict.material] == [False, True, True]

    def records(d):
        return [CylinderIntersectionCurve(first, second, x, .9-x, branch, "linear") for x, branch in ((a-d, 1), (b, -1))]
    _certify_records(first, second, records(0.), 1e-9)
    assert _refusal_of(first, second, records(3.5e-10), 1e-9) == "a3_a4_budget"


def test_a_curve_wholly_inside_a_bridged_gap_refuses():
    # Codex r15 medium (decision 93): the mitre's middle records split at +-5e-9 leave a record [-5e-9, 5e-9] wholly
    # inside the exact 3.05e-8 rad gap; a bridge joins material, a curve on no material piece is on an empty piece.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_r4_e6_nonparallel_certificate import _mitre
    first, second = _mitre()
    result = cylinder_cylinder_support(first, second, tolerance=1e-9)
    _certify_records(first, second, result.curves, 1e-9)
    cuts = [result.curves[1].start_angle, -5e-9, 5e-9, result.curves[2].sweep_angle]
    curves = [result.curves[0], *[CylinderIntersectionCurve(first, second, x, y-x, 1, "linear")
                                  for x, y in zip(cuts, cuts[1:])], result.curves[-1]]
    assert _refusal_of(first, second, curves, 1e-9) == "curve_on_empty_piece"


def test_an_interior_float_zero_root_is_not_taken_as_the_model_root():
    # Codex r15 medium: at t = 0.5 the float root cancels to zero, but the real-model axial error is 6.97e-9 > tol / 8
    # at tol 1e-9; only the evaluator's end snap (t = 0 or 1) is a decision of M_c.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    x = 1-5*2.**-29
    first = Cylinder((0., x, -2.), (0., 0., 1.), (0., 1., 0.), x, 4., -.125, .25)
    second = Cylinder((-2., 2.**-56, 0.), (1., 0., 0.), (0., 1., 0.), 2*x, 4.)
    curve = CylinderIntersectionCurve(first, second, -2.**-50, 2.**-49, 1, "linear")
    import numpy as np
    assert curve._root(np.asarray([.5]))[5][0] == 0
    prepared = certificate._prepared(first, second, lambda: None)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal) as caught:
        certificate._a5_samples(prepared, curve, 1e-9, lambda: None)
    assert caught.value.reason == "a5_sample"


def test_both_halves_of_a_both_sine_curve_share_one_cell_budget(monkeypatch):
    # Codex r15 medium: each half of a both_sine curve started a fresh 64-cell budget (up to 128 per curve).
    first = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 6.)
    second = Cylinder((0., -3., 0.), (0., 1., 0.), (0., 0., 1.), .5, 6.)
    curve = cylinder_cylinder_support(first, second).curves[0]
    assert curve.parameterization == "both_sine"
    prepared = certificate._prepared(first, second, lambda: None)
    model = certificate._CurveModel(certificate._FixedEngine(certificate._A3_LEVEL), prepared.src, curve)
    (lo1, hi1, anchor1), (lo2, hi2, anchor2) = model.pieces
    model.piece_bound(anchor1, lo1, hi1, lambda: None)
    one = model.cells
    model.piece_bound(anchor2, lo2, hi2, lambda: None)
    assert one >= 1 and model.cells > one
    monkeypatch.setattr(certificate, "_A3_CELLS", model.cells-1)
    fresh = certificate._CurveModel(certificate._FixedEngine(certificate._A3_LEVEL), prepared.src, curve)
    fresh.piece_bound(anchor1, lo1, hi1, lambda: None)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal):
        fresh.piece_bound(anchor2, lo2, hi2, lambda: None)


# --- slice 3, Codex r16 -----------------------------------------------------------------------------------------

def test_vertical_needs_a_same_angle_exact_partner():
    # Codex r16 high 1: the node method used |f1| |f2| without the factors' signs; at this end angle both the exact
    # and the model discriminant are negative (no exact point at that angle), yet a bound was returned.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (0., 1., 0.), 1., 4., .1, 1.)
    second = Cylinder((-3., .75, 0.), (1., 0., 0.), (0., 1., 0.), .25, 6.)
    prepared = certificate._prepared(first, second, lambda: None)
    end = math.pi/3+2*math.ulp(math.pi/3)
    curve = CylinderIntersectionCurve(first, second, .1, end-.1, 1)
    model = certificate._CurveModel(certificate._FixedEngine(2), prepared.src, curve)
    angle = Fraction(curve.start_angle)+Fraction(curve.sweep_angle)
    cs = certificate._trig_range(model.e, angle, angle)
    assert len(model.nodes) == 1 and certificate._tp_eval(model.e, model.D, *cs).hi < 0
    assert model.vertical(None, *cs) is None


def test_an_end_outward_past_the_window_end_pays_its_stretch():
    # Codex r16 high 2: an open window has no empty piece after its last event; a record starting 6 ulps before the
    # window start (its cap event 1e-16 inside) walked off the list of outward pieces with all of them material and
    # paid nothing (A3 + A4 = 0), although its start is 3.9e-8 from exact material (tol / 4 = 3.7e-8).
    from anygeometry.exact_curves import CylinderIntersectionCurve
    cut = math.pi/3
    start, record = cut+8*math.ulp(cut), cut+2*math.ulp(cut)
    untrimmed = certificate._prepared(Cylinder((0., 0., -2.), (0., 0., 1.), (0., 1., 0.), 2., 4., start, .125),
                                      Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 6.), lambda: None)
    cap = float(untrimmed.points[0][-1][2].lo)-1e-16
    first = Cylinder((0., 0., cap), (0., 0., 1.), (0., 1., 0.), 2., 4., start, .125)
    second = Cylinder((-3., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1., 6., 0., 1.)
    prepared = certificate._prepared(first, second, lambda: None)
    curve = CylinderIntersectionCurve(first, second, record, float(prepared.src.window1[1])-record, 1)
    gap = abs(curve.evaluate(0)[2]-float(prepared.points[0][1][2].lo))
    assert gap > 3.9e-8
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal):
        _certify_records(first, second, [curve], 3.75*gap)


def test_an_unsnapped_end_with_a_float_zero_root_is_sampled_against_the_model_root():
    # Codex r16 medium: at t = 0 the float root of this linear record is zero without the evaluator's end snap; the
    # real-model point is 8.08e-9 away (tol / 8 = 1.25e-9 at 1e-8).
    from anygeometry.exact_curves import CylinderIntersectionCurve
    import numpy as np
    radius, y = 1.3, -.45
    cut = math.acos((1+y)/radius)
    first = Cylinder((0., 0., -2.), (0., 0., 1.), (0., 1., 0.), radius, 4., cut-.01, .25)
    second = Cylinder((-3., y, 0.), (1., 0., 0.), (0., 1., 0.), 1., 6., 0., math.tau)
    curve = CylinderIntersectionCurve(first, second, 1.1339578772560397, .125, 1)
    assert curve._root(np.asarray([0.]))[5][0] == 0 and not certificate._evaluator_snaps(curve, np.asarray([0.]))[0]
    prepared = certificate._prepared(first, second, lambda: None)
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal) as caught:
        certificate._a5_samples(prepared, curve, 1e-8, lambda: None)
    assert caught.value.reason == "a5_sample"


def test_every_accepted_cell_counts_against_the_curve_budget():
    # Codex r16 medium: only subdivision checked the budget; 64 leaves in one half and one more in the other passed.
    model = object.__new__(certificate._CurveModel)
    model.cells, model.nodes, model.beta = 0, (), 1
    model.df = model.L = model.Lz = model.epsmax = 0
    model.cell = lambda anchor, a, b: (0, 0) if anchor or b-a <= Fraction(1, 64) else None
    model.piece_bound(False, Fraction(0), Fraction(1), lambda: None)
    assert model.cells == certificate._A3_CELLS
    with pytest.raises(certificate.NonparallelCylinderCertificateRefusal):
        model.piece_bound(True, Fraction(1), Fraction(2), lambda: None)


def test_a5_takes_the_evaluator_decisions_per_scalar_parameter(monkeypatch):
    # Codex r17 medium: a 33-point batch rounds b one ulp differently from the scalar evaluation the published points
    # use; the batch snapped t = 0 (root 0), the scalar evaluator did not (root 2.56e-7), and A5 compared the published
    # point with the wrong model root.
    from anygeometry.exact_curves import CylinderIntersectionCurve
    import numpy as np
    vec = (.6749560745552177, .9853743274800565, .8819450972730667)
    second = Cylinder((0., 0., 0.), vec, tuple(float(x) for x in np.cross(vec, (0., 0., 1.))), 1.0000000000000127, 8.)
    first = Cylinder((0., 0., -1.540976256992437), (0., 0., 1.), (1., 0., 0.), 1., 8.)
    curve = CylinderIntersectionCurve(first, second, 2.541022405398213, .125, 1)
    # Whether batch and scalar differ here depends on the NumPy backend (Codex r18); the decisions must be scalar.
    shapes, snaps = [], certificate._evaluator_snaps
    monkeypatch.setattr(certificate, "_evaluator_snaps", lambda c, t: (shapes.append(np.shape(t)), snaps(c, t))[1])
    prepared = certificate._prepared(first, second, lambda: None)
    certificate._a5_samples(prepared, curve, 1e-8, lambda: None)
    assert shapes and all(shape == () for shape in shapes)
