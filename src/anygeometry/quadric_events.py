"""Events of any exact arrangement curve against a quadric, and junctions with quadric branches.

``curve_quadric_roots`` is the one primitive: the chart parameters where a curve
lies on a quadric (Plane, Cylinder, Cone, ...). It is exact for every curve family
(quadratic for a line, a degree-two trigonometric polynomial for an ellipse, a
degree-``2n`` polynomial for a Bezier curve, resultant elimination for the branch
curves). A :class:`QuadricIntersectionCurve` is the common curve of two quadrics, so
every junction with one reduces to the roots of the *other* curve on those two
supports followed by a point inversion.
"""
from __future__ import annotations

from fractions import Fraction
import math
import threading

import numpy as np

from .analytic_roots import isolate_real_roots, trigonometric_roots
from .errors import GeometryError
from .quadric_algebra import QuadricSupport
from .branch_curves import BezierQuadricCurve
from .quadric_curves import QuadricIntersectionCurve

_EPS = float(np.finfo(float).eps)


def _clip_unit(parameters):
    return tuple(min(1.0, max(0.0, float(p))) for p in parameters)


def _distance(quadric, point):
    return abs(float(quadric.value(point))) / max(float(quadric.gradient_norm(point)), 1e-300)


def _polynomial_mul(p, q):
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i + j] += a * b
    return out


def _lies_on(curve, quadric, coefficients, tolerance):
    """The whole curve lies on the quadric: tiny implicit polynomial and every sample within tolerance."""
    total = sum(abs(float(c)) for c in coefficients)
    gradient = float(quadric.gradient_norm(curve.evaluate(.5)))
    if total > 16 * tolerance * (gradient + tolerance):
        return False
    return all(_distance(quadric, curve.evaluate(t)) <= tolerance for t in np.linspace(0.0, 1.0, 9))


def _quadratic_roots(c0, c1, c2):
    """Real roots in ``[0, 1]`` (as the engine clips them) of the exact quadratic ``c0 + c1 t + c2 t^2``."""
    if c2 == 0:
        found = [] if c1 == 0 else [float(-c0 / c1)]
    else:
        discriminant = c1 * c1 - 4 * c0 * c2                  # exact: only its sign and one rounding matter
        if discriminant < 0:
            return ()
        if discriminant == 0:
            found = [float(-c1 / (2 * c2))]
        else:
            radical = math.sqrt(float(discriminant))
            q = -.5 * (float(c1) + math.copysign(radical, float(c1)))     # no cancellation between c1 and the root
            found = sorted({q / float(c2), float(c0) / q}) if q != 0 else [0.0]
    return _clip_unit(r for r in found if -32 * _EPS <= r <= 1 + 32 * _EPS)


_MEMO = {}
_MEMO_SIZE = 8192
_MEMO_LOCK = threading.Lock()      # eviction and insertion are one step, so the size bound holds between threads


def curve_quadric_roots(curve, quadric, *, tolerance=1e-10, cancellation_check=None, certify_roots=True):
    """Parameters in ``[0, 1]`` where ``curve`` lies on ``quadric``; ``None`` if the whole curve does.

    The answer depends only on the curve and the support, and every facet that shares a boundary edge or
    a trace asks it again, so exact answers are remembered (a cancelled solve is not; curves that cannot
    be hashed are recomputed). ``certify_roots=False`` is for callers that only
    test for ``None``: a tuple is then main's float tuple, unproved and not
    remembered.
    """
    authored = _authored_cone(quadric)
    extra = {} if authored is None else {"authored": authored}      # the call is unchanged for other supports
    quadric = QuadricSupport.from_surface(quadric)
    # the proof's acceptance depends on the R4 contexts (owner decision 111: contexts-off-only routes), so an
    # answer is remembered per context state and never read under the other (Codex R7).  The state is
    # snapshotted ONCE here: the solve and its certification read only the snapshot, and an answer is stored
    # only when the live state still equals it at the end (a callback that toggles a context mid-solve must
    # not poison the memo, Codex round 7)
    from .r4_legacy_member_support import outside_solve, solve_contexts
    contexts = _r4_context_state()
    # the caller's check is not part of the solve: it runs without the snapshot, so a query it makes reads the
    # live state and a context it copies keeps no snapshot past the solve (Codex round 8)
    cancellation_check = outside_solve(cancellation_check)

    def solve(**options):
        with solve_contexts(contexts):
            return _curve_quadric_roots(curve, quadric, tolerance, cancellation_check, **options, **extra)

    def store(entry, result):
        with _MEMO_LOCK:
            if _live_r4_context_state() != contexts:
                return                                      # the state changed during the solve: keep nothing
            if len(_MEMO) >= _MEMO_SIZE:
                _MEMO.pop(next(iter(_MEMO)), None)          # oldest first: plans are local in time
            _MEMO[entry] = result

    from .arrangement_geometry import of_floats
    if not of_floats(curve) or type(tolerance) not in (float, np.float64):
        # equal numbers of another type give other points and roundings: remember nothing
        return solve(certify_roots=certify_roots)
    if not certify_roots:
        key = ((curve, quadric, tolerance, contexts) if authored is None
               else (curve, quadric, tolerance, authored, contexts))
        try:
            return _MEMO[key]
        except KeyError:
            try:
                return _MEMO[("unproved", key)]
            except KeyError:
                pass
        except TypeError:
            return solve(certify_roots=False)
        result = solve(certify_roots=False)
        # a proved None is the certified answer; main's unproved tuple is kept under
        # its own key, never read by a certified query
        store(key if result is None else ("unproved", key), result)
        return result
    try:
        key = ((curve, quadric, tolerance, contexts) if authored is None
               else (curve, quadric, tolerance, authored, contexts))
        hash(key)
    except TypeError:
        return solve()
    try:
        return _MEMO[key]
    except KeyError:
        pass
    result = solve()
    store(key, result)
    return result


def _r4_context_state():
    """``(angular patch, trim membership)`` switch state, part of every memo key: the active solve's snapshot
    when this query runs inside one, else the live state."""
    from .r4_legacy_member_support import r4_contexts
    return tuple(r4_contexts())


def _live_r4_context_state():
    """The live ``(angular patch, trim membership)`` switch state."""
    from .r4_legacy_member_support import live_r4_contexts
    return tuple(live_r4_contexts())


def _authored_cone(surface):
    """``(radius_start, radius_end, height)`` of an authored Cone with unequal radii, else ``None``.

    R4 decision 40: the cone's source of truth is its authored radii and height, not the rounded
    ``QuadricSupport`` slope; the proof builds its exact equation from these (the memo key carries them,
    since two cones with different authored slopes can share one rounded slope).
    """
    from .surfaces import Cone
    if isinstance(surface, Cone) and float(surface.radius_start) != float(surface.radius_end):
        return float(surface.radius_start), float(surface.radius_end), float(surface.height)
    return None


def _curve_quadric_roots(curve, quadric, tolerance, cancellation_check, *, certify_roots=True, authored=None):
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc
    if isinstance(curve, (LinePath, EllipticArc, BezierPath)):
        # R4 E2: main's float answer is kept and proved (or refused) against the exact equation.
        from .r4_legacy_member_support import certify_quadric_support

        def check():
            if cancellation_check is not None and cancellation_check():
                raise GeometryError("curve/quadric predicate cancelled")
        published, coefficients, origin = _legacy_curve_quadric_roots(curve, quadric, tolerance,
                                                                      cancellation_check)
        if published is not None and not certify_roots:
            return published
        return certify_quadric_support(curve, quadric, tolerance, published, coefficients, origin, check,
                                       authored=authored)
    if isinstance(curve, (QuadricIntersectionCurve, BezierQuadricCurve)):
        # R4 E2: main's branch answer is kept and proved (or refused) against the exact data.
        from .r4_legacy_member_support import certify_branch_support

        def check():
            if cancellation_check is not None and cancellation_check():
                raise GeometryError("curve/quadric predicate cancelled")
        published = _legacy_curve_quadric_roots(curve, quadric, tolerance, cancellation_check)
        if published is not None and not certify_roots:
            return published
        return certify_branch_support(curve, quadric, tolerance, published, check, authored=authored)
    return _legacy_curve_quadric_roots(curve, quadric, tolerance, cancellation_check)


def _legacy_curve_quadric_roots(curve, quadric, tolerance, cancellation_check):
    """Main's predicate; for a line, arc or Bezier also its exact equation and expansion point."""
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import CylinderIntersectionCurve, EllipticArc
    if isinstance(curve, (QuadricIntersectionCurve, BezierQuadricCurve)):
        return curve._legacy_roots_on(quadric, tolerance=tolerance, cancellation_check=cancellation_check)
    if isinstance(curve, CylinderIntersectionCurve):
        from .quadric_curve_events import quadric_roots
        matrix, linear, constant = quadric.general_float()
        return quadric_roots(curve, matrix, linear, constant, tolerance=tolerance,
                             cancellation_check=cancellation_check)
    if isinstance(curve, (LinePath, EllipticArc, BezierPath)):
        coefficients, origin = exact_curve_equation(curve, quadric.exact_relative)
        if all(v == 0 for v in coefficients) or _lies_on(curve, quadric, coefficients, tolerance):
            return None, coefficients, origin
        if isinstance(curve, LinePath):
            return _quadratic_roots(*coefficients), coefficients, origin
        if isinstance(curve, EllipticArc):
            angles = trigonometric_roots(coefficients, start=curve.start_angle, sweep=curve.sweep_angle,
                                         tolerance=4 * _EPS, cancellation_check=cancellation_check)
            return (_clip_unit((a - curve.start_angle) / curve.sweep_angle for a in angles), coefficients,
                    origin)
        roots = isolate_real_roots(coefficients, tolerance=4 * _EPS, cancellation_check=cancellation_check)
        return (_clip_unit(r.witness for r in roots if -32 * _EPS <= r.witness <= 1 + 32 * _EPS), coefficients,
                origin)
    raise GeometryError("curve/quadric predicate is unsupported for this curve family")


def exact_curve_equation(curve, exact_relative):
    """Main's exact support equation of a line, arc or Bezier path and the float point it expands about.

    ``exact_relative(origin)`` gives the quadric's exact ``(M, l, c)`` about ``origin``: the stored
    ``QuadricSupport`` for main's answer, the authored cone (R4 decision 40) for its proof.
    """
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc
    if isinstance(curve, LinePath):
        start = tuple(float(v) for v in curve.start)
        m, l, c = exact_relative(start)
        d = tuple(Fraction(float(e)) - Fraction(float(s)) for e, s in zip(curve.end, curve.start))
        md = [sum(m[i][j] * d[j] for j in range(3)) for i in range(3)]
        return (c, 2 * sum(l[i] * d[i] for i in range(3)), sum(d[i] * md[i] for i in range(3))), start
    if isinstance(curve, EllipticArc):
        center = tuple(float(v) for v in curve.center)
        m, l, c = exact_relative(center)
        u = tuple(Fraction(float(v)) for v in curve.u_vector)
        v = tuple(Fraction(float(w)) for w in curve.v_vector)

        def form(a, b):
            return sum(a[i] * sum(m[i][j] * b[j] for j in range(3)) for i in range(3))

        uu, vv, uv = form(u, u), form(v, v), form(u, v)
        return (c + (uu + vv) / 2, 2 * sum(l[i] * u[i] for i in range(3)),
                2 * sum(l[i] * v[i] for i in range(3)), (uu - vv) / 2, uv), center
    if isinstance(curve, BezierPath):
        controls = np.asarray(curve.controls, dtype=float)
        origin = tuple(float(v) for v in controls[0])
        m, l, c = exact_relative(origin)
        degree = len(controls) - 1
        powers = []
        for coordinate in range(3):
            row = []
            for k in range(degree + 1):
                row.append(sum(Fraction(float(controls[i, coordinate])) * ((-1) ** (k - i) * math.comb(degree, i)
                                                                          * math.comb(degree - i, k - i))
                               for i in range(k + 1)))
            row[0] -= Fraction(origin[coordinate])
            powers.append(row)
        total = [Fraction(0)] * (2 * degree + 1)
        total[0] += c
        for i in range(3):
            for j in range(3):
                if m[i][j]:
                    for index, value in enumerate(_polynomial_mul(powers[i], powers[j])):
                        total[index] += m[i][j] * value
            for index, value in enumerate(powers[i]):
                total[index] += 2 * l[i] * value
        return total, origin
    raise GeometryError("curve/quadric predicate is unsupported for this curve family")


def branch_supports(curve):
    """The two quadric supports of a branch curve, in world coordinates."""
    if isinstance(curve, QuadricIntersectionCurve):
        first, second = curve.first.quadric(), curve.second
    else:                                                  # a cylinder/cylinder branch
        first = QuadricSupport.from_surface(curve.first.surface())
        second = QuadricSupport.from_surface(curve.second.surface())
    if curve.transform != ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)):
        inverse = np.linalg.inv(np.asarray(curve.transform))
        first, second = first.pulled_back(inverse), second.pulled_back(inverse)
    return first, second


def quadric_pair_junctions(first, second, *, tolerance=1e-10, cancellation_check=None):
    """Every isolated shared point (or overlap endpoint) of two curves, at least one a quadric branch."""
    from .arrangement_geometry import point_parameters
    swapped = not isinstance(first, QuadricIntersectionCurve)       # the branch is the second argument
    branch, other = (second, first) if swapped else (first, second)
    supports = branch_supports(branch)
    constraints = [curve_quadric_roots(other, support, tolerance=tolerance, cancellation_check=cancellation_check)
                   for support in supports]
    if all(roots is None for roots in constraints):
        # the other curve lies on both supports: endpoints of the common stretch
        candidates = (0., 1., *point_parameters(other, branch.evaluate(0.), tolerance=tolerance),
                      *point_parameters(other, branch.evaluate(1.), tolerance=tolerance))
    else:
        # every root on either support is a candidate; point inversion on the branch qualifies it
        candidates = tuple(t for roots in constraints if roots is not None for t in roots)
    result = []
    for t in candidates:
        point = other.evaluate(t)
        for u in point_parameters(branch, point, tolerance=tolerance):
            pair = (t, u) if swapped else (u, t)                 # (first parameter, second parameter)
            if not any(max(abs(a - pair[0]), abs(b - pair[1])) <= 64 * _EPS for a, b in result):
                result.append(pair)
    return tuple(result)
