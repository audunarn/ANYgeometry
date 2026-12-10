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
