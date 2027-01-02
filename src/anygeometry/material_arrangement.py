"""Read-only half-edge arrangements of exact material-domain curves.

Original domains and all physical traces are inputs together. Construction
seams connect interior-ended traces without extending the physical joint.
Topology is returned only after every junction and material cycle is resolved.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
import functools
import heapq
import itertools
import math
from contextlib import nullcontext
from contextvars import ContextVar
import numpy as np
from ._fixed_sums import weighted_sum

from .arrangement_geometry import (LinePath, BezierPath, curve_junctions,
                                   plane_roots, point_parameters, freeze_edge, _junction_bounds_policy,
                                   _curve_pair_clear, _line_clear_of_branch)
from .exact_curves import EllipticArc, CylinderIntersectionCurve, authored_reading, reading
from .branch_curves import BezierQuadricCurve
from .quadric_curves import QuadricIntersectionCurve
from .errors import GeometryError
from .exact_predicates import _BudgetExhausted, correctly_rounded_sqrt, exact_dot, exact_vector
from .planar_exact import ExactPlane
from . import planar_stations as stations
from . import r3_source_stations as r3
from ._cross3 import _gauss_legendre
from .extruded_chart import area_density, chart_accelerations, chart_rates, density_bound, world_metric
from .extruded_supports import extruded_support
from .extrusions import EllipseDirectrix
from .surfaces import Cone, Cylinder, ExtrudedSurface, Plane, AngularWindowRefusal, AngularWindowFloatingPointRefusal, _angle_on_sweep, _angular_direction, _chart_scalar, _chart_vector, _l1, _LIFT_ARITHMETIC, _UNDERFLOW, point_turn_uncertified  # noqa: F401
from .nurbs import NurbsSurface
from . import nurbs_domain
from . import r4_trim_membership as _r4_trim
from . import r4_cylinder_ordering as _r4_order
from . import r4_default_ordering as _r4_default_order
from .r4_native_partial_trim import NativePartialLoop
from . import r4_angular_loop
from .r4_published_span import stored_geometry
from .r4_angular_patch import AngularPatchRefusal

_EPS = float(np.finfo(float).eps)

# Owner decision 111 (contexts-off = main): with both R4 contexts off, a refusal of the default angular route
# (stored-chart loops, probes and outgoing order on a Cylinder/Cone domain) on a domain without an admitted
# partial-trim certificate runs main's float route instead. "r4" marks a default-route attempt (nested calls
# propagate their refusal to the outermost entry point); "main" forces main's route for the retry. Refusals of
# an admitted certificate (NativePartialLoop, CylinderTrim, ConeTrim, AuthoredAngularLoops) and input-range
# refusals are never replaced (decision 112: pinned default routes stay).
# G16: the marker is a chain of per-domain frames, innermost first. Each frame names its domain and route and is
# closed (route None) when its attempt or retry ends, so a nested call for another domain keeps the outer domain's
# own frame, and a callback that captured the context (asyncio call_soon, copy_context) and runs after the call
# sees only closed frames, as a direct query does. The outermost-call rule is per domain (G14).
# Documented limits (G20, round 7): a context copied inside a call keeps its frames (and their domains and parent
# chain) reachable for the copy's lifetime, and a worker running under such a copy after the call returns sees the
# frame closed and takes the default route (which may refuse) instead of the retry.
_CONTEXTS_OFF_ROUTE = ContextVar("r4_contexts_off_route", default=None)
# G23: the (domain, curve) pairs whose membership ``MaterialDomain.contains`` answered with main's answer, recorded
# for the trace clipping that opened the list (``_clip_intervals``), whatever frame state the answer came from.
_MAIN_ANSWERS = ContextVar("r4_main_station_answers", default=None)


def _record_main_answer(domain, curve):
    answers = _MAIN_ANSWERS.get()
    if answers is not None:
        answers.append((domain, curve))


class _RouteFrame:
    __slots__ = ("domain", "route", "parent")

    def __init__(self, domain, route, parent):
        self.domain, self.route, self.parent = domain, route, parent


def _active_route(domain, *, callbacks_outside=True):
    """The route ("r4" attempt or "main" retry) of the innermost open frame for ``domain``; None outside one.

    G26: the caller's cancellation callback of ``arrange_material`` runs under a ``"callback"`` frame for the
    arranged domain: a query the callback makes about that domain is a standalone query (its own default attempt,
    fallback and agreement guard), not part of the arrangement's attempt or retry, so with ``callbacks_outside``
    (every routing decision) the walk stops there as outside any frame. ``callbacks_outside=False`` (the
    introspection ``_main_route``) skips the marker and reports the arrangement's own route."""
    frame = _CONTEXTS_OFF_ROUTE.get()
    while frame is not None:
        if frame.domain is domain and frame.route is not None:
            if frame.route != "callback":
                return frame.route
            if callbacks_outside:
                return None
        frame = frame.parent
    return None


def _run_in_frame(domain, route, call):
    frame = _RouteFrame(domain, route, _CONTEXTS_OFF_ROUTE.get())
    token = _CONTEXTS_OFF_ROUTE.set(frame)
    try:
        return call()
    finally:
        frame.route = None
        _CONTEXTS_OFF_ROUTE.reset(token)


def _contexts_off(domain) -> bool:
    """Both R4 contexts are off at call time and ``domain`` carries no authored R4 binding."""
    from .r4_angular_patch import angular_patch_enabled
    return (not _r4_trim.trim_membership_enabled() and not angular_patch_enabled()
            and getattr(domain, "_r4_binding", None) is None)


def _on_main_route(domain) -> bool:
    """Whether main's float route is forced for ``domain`` (the contexts-off fallback retry). The retry is bound to
    the domain it was taken for and holds only while both contexts are still off at call time (G11: a callback
    that enables a context, or queries another domain, must not inherit the retry; G26: nor does a callback that
    queries the same domain, ``_active_route``)."""
    return (_active_route(domain) == "main" and type(domain.support) in (Cylinder, Cone) and _contexts_off(domain))


def _main_route(domain) -> bool:
    """Introspection: whether a main retry of an arrangement of ``domain`` is open, also seen from inside that
    arrangement's cancellation callback (whose own queries still take the standalone route, G26)."""
    return (_active_route(domain, callbacks_outside=False) == "main" and type(domain.support) in (Cylinder, Cone)
            and _contexts_off(domain))


def _fallback_eligible(domain, *, admitted_too=False) -> bool:
    """Whether a default-route refusal on ``domain`` may fall back to main's route (outermost call per domain: a
    marker of another domain, e.g. a callback querying a second face during a retry, does not apply; G14)."""
    if _active_route(domain) is not None or type(domain.support) not in (Cylinder, Cone):
        return False
    if not _contexts_off(domain):
        return False
    partial = getattr(domain, "_default_partial_trim", None)
    return admitted_too or partial is None or partial[0] is None


def _with_main_fallback(domain, attempt, fallback, eligible_error):
    """``attempt()`` as a default-route attempt; ``fallback()`` on main's route for ``domain`` when it refuses with
    an error ``eligible_error`` accepts (the fallback runs outside the handler, so it is not chained to the
    refusal)."""
    try:
        return _run_in_frame(domain, "r4", attempt)
    except GeometryError as error:
        if not eligible_error(error):
            raise
    return _run_in_frame(domain, "main", fallback)


def _unsupported_default_refusal(error) -> bool:
    """An unsupported-source refusal of the default angular route: the stored-chart loop cannot bind a
    CylinderIntersectionCurve boundary span (``angular_loop_source``, no published-output bound) or a partial face
    has no admitted certificate. Only these exact refusals qualify (G11): a query whose own carrier does not
    match the face (``angular_loop_source`` on the query station), membership-band, closure, lift and
    input-range refusals of a bound default route are never replaced (decision 112)."""
    if not isinstance(error, _r4_trim.TrimMembershipRefusal):
        return False
    return (error.predicate == "angular_loop_source" and error.reason == _LOOP_SPAN_UNBOUND) or (
        error.predicate == "partial_trim_source" and error.reason == _PARTIAL_SOURCE_MISSING)


def _undecided_default_order(error) -> bool:
    """The default angular outgoing order could not separate a tangent junction's rays: main's atan2/curvature order
    decides it, as before R4 (owner decision 2026-12-17). A cone apex junction that mixes regular and collapsed
    endpoints still refuses (owner decision 2026-12-09, "accept refusal"). With an opt-in on it refuses, as on main."""
    from .r4_unproved_answer import opt_in_on
    return (isinstance(error, _r4_trim.TrimMembershipRefusal) and error.predicate == "outgoing_order"
            and not opt_in_on())


def _identical_carrier(support, source) -> bool:
    """``source`` is the face's own Cylinder field for field (radius, origin, axis, radial direction)."""
    from .exact_predicates import exact
    return (exact(source.radius) == exact(support.radius)
            and all(exact_vector(getattr(source, name)) == exact_vector(getattr(support, name))
                    for name in ("origin", "axis", "radial_direction")))


def _carrier_identical(domain, curve) -> bool:
    """A CylinderIntersectionCurve has the face's own Cylinder as an identical carrier (the default route's exact
    field test) and the identity transform (an affine image moves the branch off the stored carrier, G14). A
    precondition only: field identity does not put an anchored fold chart on its second carrier (G23,
    ``_branch_on_carrier``)."""
    support = domain.support
    if type(support) is not Cylinder:
        return False
    from .quadric_curves import IDENTITY
    if curve.transform != IDENTITY:
        return False
    return any(_identical_carrier(support, source) for source in (curve.first, curve.second))


_BRANCH_BOXES = 4096        # angle boxes one whole-sweep bound of |N| may use before it refuses


def _sinusoid_bounded(engine, normal, start, end, limit) -> bool:
    """Whether ``N(theta)^2 <= limit`` for every theta between ``start`` and ``end`` (exact rationals), with
    ``N = n0 + nc cos + ns sin``: proved by outward ``Canonical`` enclosures (the whole-turn extremum
    ``|n0| + sqrt(nc^2 + ns^2)``, then angle boxes: a box whose enclosure fits, or on which ``N`` is monotone and
    both ends fit, is proved). False when the box budget runs out (undecided: the caller refuses)."""
    from .exact_predicates import Box
    from .r4_cylinder_branch import _trig
    n0, nc, ns = normal
    amplitude = engine.sqrt(engine.box(nc*nc+ns*ns)).hi
    if (abs(n0)+amplitude)**2 <= limit:
        return True

    def value(sine, cosine):
        return engine.add(n0, engine.add(engine.mul(nc, cosine), engine.mul(ns, sine)))

    def fits(box):
        return max(box.lo*box.lo, box.hi*box.hi) <= limit

    def at(angle):
        return fits(value(*_trig(engine, Box(angle, angle))))
    lo, hi = min(start, end), max(start, end)
    pending, spent = [(lo, hi)], 0
    while pending:
        a, b = pending.pop()
        spent += 1
        if spent > _BRANCH_BOXES:
            return False
        sine, cosine = _trig(engine, Box(a, b))
        if fits(value(sine, cosine)):
            continue
        rate = engine.add(engine.mul(-nc, sine), engine.mul(ns, cosine))
        if (rate.lo > 0 or rate.hi < 0) and at(a) and at(b):
            continue
        if a == b:
            return False
        middle = (a+b)/2
        pending.extend(((a, middle), (middle, b)))
    return True


def _branch_on_carrier(curve, support, tolerance) -> bool:
    """G23 (decision 122): every point of the CylinderIntersectionCurve ``curve`` (its exact definition from the
    stored binary64 fields, every anchored half of a fold chart included) lies within ``tolerance`` of the Cylinder
    ``support``; False when that is not proved (the caller refuses). Field identity alone proves nothing for an
    anchored fold chart: its halves subtract different anchor discriminants and leave the second carrier.

    First carrier: the station is ``O + r (cos rho + sin tau) + z a`` with ``tau = a x rho`` (exact), so its
    squared distance from the axis line is ``r^2 (cos^2 alpha + sin^2 beta)``, ``alpha = |rho|^2 - (rho.a)^2/|a|^2``,
    ``beta = |tau|^2``: exact rationals for every angle. Second carrier: with ``C = a x b``, ``N(theta) = (P - O2).C``
    and ``reach = r2^2 C.C``, a point whose axial offset from the closest approach solves the quadratic with radicand
    ``K - N^2`` (``K = reach`` on the linear chart, ``N_a^2`` on a half anchored at ``a``; the evaluator clamps a
    negative radicand to 0) has squared distance ``max(K, N^2)/C.C`` from the second axis. So the curve is within
    ``tolerance`` iff ``(r2 - t)^2 C.C <= K`` (anchored halves), ``K <= (r2 + t)^2 C.C`` and ``N^2 <= (r2 + t)^2 C.C``
    over the whole sweep (proved by ``_sinusoid_bounded``), and every end the evaluator snaps to the closest
    approach (a published double transition) keeps ``N^2 >= (r2 - t)^2 C.C``. Charts with a double-node treatment,
    snapped free fold ends (``r4_fold_station._published``) and other parameterizations refuse."""
    from .exact_curves import _node_treatment
    from .exact_predicates import Box, Canonical, exact, exact_cross, exact_dot
    from .quadric_curves import IDENTITY
    from .r4_cylinder_branch import _trig, definition
    from .r4_fold_station import FOLD_PARAMETERIZATIONS, _LinearView, _published
    if type(support) is not Cylinder or curve.transform != IDENTITY:
        return False
    t, radius = exact(tolerance), exact(support.radius)
    if t < 0 or radius <= 0:
        return False
    lower = (radius-t)**2 if radius > t else 0
    upper = (radius+t)**2
    if _identical_carrier(support, curve.first):
        axis, radial = exact_vector(curve.first.axis), exact_vector(curve.first.radial_direction)
        a2, r2, ar = exact_dot(axis, axis), exact_dot(radial, radial), exact_dot(axis, radial)
        if not a2:
            return False
        alpha, beta = r2-ar*ar/a2, a2*r2-ar*ar
        return radius*radius*min(alpha, beta) >= lower and radius*radius*max(alpha, beta) <= upper
    if not _identical_carrier(support, curve.second):
        return False
    kind = curve.parameterization
    if kind not in ("linear", *FOLD_PARAMETERIZATIONS) or (kind != "linear" and _node_treatment(curve)):
        return False
    cross = exact_cross(exact_vector(curve.first.axis), exact_vector(curve.second.axis))
    cross2 = exact_dot(cross, cross)
    if not cross2:
        return False
    _frame, _center, normal, _reach, _factor = definition(_LinearView(curve))
    n0, nc, ns = normal
    start, sweep = exact(curve.start_angle), exact(curve.sweep_angle)
    end = start+sweep
    engine = Canonical(1)

    def squares(angle):
        sine, cosine = _trig(engine, Box(angle, angle))
        value = engine.add(n0, engine.add(engine.mul(nc, cosine), engine.mul(ns, sine)))
        least = 0 if value.lo <= 0 <= value.hi else min(value.lo*value.lo, value.hi*value.hi)
        return least, max(value.lo*value.lo, value.hi*value.hi)
    if not _sinusoid_bounded(engine, normal, start, end, cross2*upper):
        return False
    if kind == "linear":
        import numpy as np
        with np.errstate(all="ignore"):
            roots = curve._root(np.array([0.0, 1.0]))[5]
        # An end published at the closest approach (a double transition) is |N|/|C| from the second axis.
        return all(squares(angle)[0] >= cross2*lower for angle, root in zip((start, end), roots) if root == 0.0)
    _published(curve, 0, 1)
    anchors = {"left_square": (start,), "right_square": (end,), "both_sine": (start, end)}[kind]
    return all(cross2*lower <= least and most <= cross2*upper for least, most in map(squares, anchors))


_CLAMP_BOXES = 4096         # parameter boxes one clamped-radical proof may use before it refuses
_CLAMP_DEPTH = 80
_CLAMP_DOUBLES = 2048       # binary64 chart variables one undecided box may run through the evaluator itself
_CLAMP_EVALUATIONS = 32768  # binary64 chart variables one proof may run through the evaluator itself
# G27: rounding allowance of one binary64 evaluation of the evaluator's own formula (a sum of at most nine products
# of a stored coefficient and a libm sine/cosine of k*theta, or a Bernstein-Horner sum), relative to the sum of the
# absolute terms: the float result is within 2^-49 (1 + |theta|) of that sum's exact value (k*theta rounding, libm
# within 4 ulp, products and partial sums), so 2^-46 keeps an 8x margin.
_FLOAT_ALLOWANCE = Fraction(1, 2**46)


def _widened(box, slack):
    from .exact_predicates import Box
    return Box(box.lo-slack, box.hi+slack)


def _magnitude(box):
    return max(abs(box.lo), abs(box.hi))


def _float_window(start, sweep, lo, hi):
    """The exact hull ``(lo, hi)`` of every binary64 chart variable ``fl(start + fl(sweep*tau))`` the evaluator forms
    for a binary64 ``tau`` in the parameter box ``[lo, hi]`` (both roundings, half an ulp each, widened to a whole
    ulp of ``|start| + |sweep|``), clipped to the values ``tau`` in ``[0, 1]`` reaches (the map is monotone)."""
    start_q, sweep_q = Fraction(start), Fraction(sweep)
    first, last = sorted((start_q+sweep_q*lo, start_q+sweep_q*hi))
    pad = (abs(start_q)+abs(sweep_q))/2**52+Fraction(1, 2**1073)
    low, high = sorted((start_q, Fraction(start+sweep)))
    return max(first-pad, low), min(last+pad, high)


def _doubles(lo, hi, limit):
    """The binary64 values in the exact interval ``[lo, hi]`` (both zeros at 0), or None when more than ``limit``."""
    value = float(lo)
    if Fraction(value) < lo:
        value = math.nextafter(value, math.inf)
    found = []
    while math.isfinite(value) and Fraction(value) <= hi:
        found.append(value)
        if value == 0.0:
            found.append(-0.0)
        if len(found) > limit:
            return None
        value = math.nextafter(value, math.inf)
    return found


def _reached(start, sweep, value):
    """Whether some binary64 ``tau`` in ``[0, 1]`` gives the chart variable ``fl(start + fl(sweep*tau)) == value``
    (exact: a binary search over the ordered binary64 ``tau``, the map being monotone)."""
    import struct

    def variable(bits):
        return start+sweep*struct.unpack("<d", struct.pack("<q", bits))[0]
    lo, hi = 0, struct.unpack("<q", struct.pack("<d", 1.0))[0]
    increasing = sweep > 0
    while lo < hi:                      # the least tau whose variable is not before ``value``
        middle = (lo+hi)//2
        here = variable(middle)
        if (here < value) if increasing else (here > value):
            lo = middle+1
        else:
            hi = middle
    return variable(lo) == value


def _bernstein_range(power, lo, hi):
    """Exact ``(least, most)`` Bernstein bounds of the power polynomial ``power`` over ``[lo, hi]``."""
    from .r4_legacy_member_support import _bernstein, _padd, _pmul
    shifted = [Fraction(0)]
    for coefficient in reversed(power):
        shifted = _padd(_pmul(shifted, [lo, hi-lo]), [coefficient])
    values = _bernstein(shifted)
    return min(values), max(values)


def _bernstein_power(values):
    """Power coefficients of the Bernstein polynomial with the exact coefficients ``values``."""
    m = len(values)-1
    return [sum(values[j]*math.comb(m, j)*math.comb(m-j, k-j)*(-1)**(k-j) for j in range(k+1)) for k in range(m+1)]


def _mag(value):
    """``|value|`` of an exact rational, or the largest absolute value of a ``Box``."""
    return abs(value) if isinstance(value, (Fraction, int)) else _magnitude(value)


def _tp_exact(values, size):
    return [Fraction(v) for v in values]+[Fraction(0)]*(size-len(values))


def _tp_mul_exact(p, q):
    """Exact product of trigonometric polynomials ``(c0, a1, b1, ..., an, bn)`` (``quadric_algebra.tp_mul``)."""
    n, m = (len(p)-1)//2, (len(q)-1)//2
    cosine, sine = [Fraction(0)]*(n+m+1), [Fraction(0)]*(n+m+1)

    def harmonics(values, count):
        return [(values[0], Fraction(0))]+[(values[2*k-1], values[2*k]) for k in range(1, count+1)]
    for j, (aj, bj) in enumerate(harmonics(p, n)):
        for k, (ak, bk) in enumerate(harmonics(q, m)):
            cosine[j+k] += (aj*ak-bj*bk)/2
            cosine[abs(j-k)] += (aj*ak+bj*bk)/2
            sine[j+k] += (bj*ak+aj*bk)/2
            if j != k:
                sine[abs(j-k)] += ((1 if j > k else -1)*bj*ak+(1 if k > j else -1)*aj*bk)/2
    out = [cosine[0]]
    for k in range(1, n+m+1):
        out.extend((cosine[k], sine[k]))
    return out


def _tp_add_exact(*items):
    size = max(len(item) for item in items)
    return [sum((item[i] if i < len(item) else Fraction(0)) for item in items) for i in range(size)]


def _face_quadric(engine, support):
    """G28: the face's implicit function ``F(v) = v.M.v + 2 l.v + c`` about its origin, ``rho^2 - r(h)^2`` exactly
    (``rho`` the distance from the axis line, ``h`` the axial coordinate, ``r(h)`` the Cylinder radius or the Cone's
    linear radius): ``M`` and ``c`` exact rationals, ``l`` exact (Cylinder) or ``Box`` enclosures (Cone, ``1/|a|``)."""
    axis = exact_vector(support.axis)
    norm = exact_dot(axis, axis)
    if type(support) is Cylinder:
        r0, slope = Fraction(support.radius), Fraction(0)
        inverse = None
    else:
        r0 = Fraction(support.radius_start)
        slope = (Fraction(support.radius_end)-r0)/Fraction(support.height)
        inverse = engine.div(1, engine.sqrt(engine.box(norm)))
    matrix = [[Fraction(int(i == j))-(1+slope*slope)*axis[i]*axis[j]/norm for j in range(3)] for i in range(3)]
    if inverse is None or not slope:
        linear = [Fraction(0)]*3
    else:
        linear = [engine.mul(-r0*slope*axis[i], inverse) for i in range(3)]
    return matrix, linear, -r0*r0


def _quadric_value_bound(engine, matrix, linear, constant, box):
    """An upper bound of ``|x.M.x + 2 l.x + c|`` over the point box ``box`` (term magnitudes)."""
    size = [_mag(v) for v in box]
    return (sum(_mag(matrix[i][j])*size[i]*size[j] for i in range(3) for j in range(3))
            + 2*sum(_mag(linear[i])*size[i] for i in range(3))+_mag(constant))


def _quadric_gradient_bound(engine, matrix, linear, box, error):
    """An upper bound of ``|F(x + e) - F(x)|`` for ``x`` in ``box`` and ``|e_i| <= error[i]``."""
    total = Fraction(0)
    for i in range(3):
        gradient = engine.mul(2, engine.add(linear[i], engine.add(engine.mul(matrix[i][0], box[0]), engine.add(
            engine.mul(matrix[i][1], box[1]), engine.mul(matrix[i][2], box[2])))))
        total += _mag(gradient)*error[i]
    return total+sum(abs(matrix[i][j])*error[i]*error[j] for i in range(3) for j in range(3))


def _ruled_quadric(first):
    """G30: the exact implicit function ``x.M.x + 2 l.x + c`` of the RuledSupport ``first`` about its own origin
    (``|x_perp|^2 - (r + slope s)^2`` with ``s = x.a / |a|^2`` the ruling parameter), rationals only. G31: an
    EllipticRuledSupport (an oblique or elliptic base: its ``radius`` is no radius of the surface) uses its own exact
    implicit cylinder ``w.M.w - 1`` (``QuadricSupport('elliptic').exact_relative``) about its origin."""
    from .quadric_algebra import EllipticRuledSupport
    if type(first) is EllipticRuledSupport:
        m, l, c = first.quadric().exact_relative(first.origin)
        return [list(row) for row in m], list(l), c
    axis = [Fraction(v) for v in first.axis]
    norm = sum(v*v for v in axis)
    slope, radius = Fraction(first.slope), Fraction(first.radius)
    matrix = [[Fraction(int(i == j))-axis[i]*axis[j]/norm-slope*slope*axis[i]*axis[j]/(norm*norm) for j in range(3)]
              for i in range(3)]
    return matrix, [-radius*slope*axis[i]/norm for i in range(3)], -radius*radius


def _similarity_square(linear):
    """G31: ``s^2`` when the exact rational 3x3 ``linear`` satisfies ``L^T L = s^2 I`` exactly, else None."""
    gram = [[sum(linear[k][i]*linear[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    scale = gram[0][0]
    if scale and all(gram[i][j] == (scale if i == j else 0) for i in range(3) for j in range(3)):
        return scale
    return None


def _ratio_candidates(pulled, target, extra=()):
    """G31: nonzero exact ratios ``mu`` with ``pulled ~ mu target`` (3x3 rationals): the trace ratio, the Frobenius
    least-squares ratio ``<P, T> / <T, T>`` (no cancelling denominator: a sum of squares) and ``extra`` (e.g. a
    similarity's exact ``s^2``). Any ``mu`` is sound (``F' = mu Q + D`` with ``D`` the exact remainder); the
    candidates only make ``D`` small, and the caller takes the least bound."""
    found = []
    trace = sum(target[i][i] for i in range(3))
    if trace:
        found.append(sum(pulled[i][i] for i in range(3))/trace)
    norm = sum(target[i][j]*target[i][j] for i in range(3) for j in range(3))
    if norm:
        found.append(sum(pulled[i][j]*target[i][j] for i in range(3) for j in range(3))/norm)
    found.extend(extra)
    unique = []
    for value in found:
        if value and value not in unique:
            unique.append(value)
    return unique


def _carrier_preserved(matrix, first, support) -> bool:
    """G30: decided EXACTLY on the stored binary64 data, the curve transform ``matrix`` (rational rows, not None) maps
    the ruling carrier ``first`` onto the surface of the face ``support`` and its float application
    (``points @ L.T + t``) cannot move a published point's distance from that surface: ``L`` is a signed permutation
    (the only exactly orthogonal binary64 matrices), and
    - Cylinder: equal radius, ``L a1`` parallel to the face axis ``a``, ``M(o1) - o`` on the face axis line, and every
      row with a nonzero offset ``t_i`` is the face's axial coordinate (``a`` exactly along ``e_i``: its rounding
      moves the point along the face's own rulings);
    - Cone: ``first`` is the face's own carrier, ``L a = a``, ``M(o) = o`` and ``t = 0`` (a rotation about the axis).
    Anything else (rotations by angles whose sine/cosine round, scales, off-axis translations) is not preserved."""
    from .quadric_algebra import RuledSupport
    # G31: only the three affine rows (the homogeneous row ``(0, 0, 0, 1)`` is no signed-permutation row)
    linear = [row[:3] for row in matrix[:3]]
    offset = [row[3] for row in matrix[:3]]
    for row in linear:
        if sorted(abs(v) for v in row) != [0, 0, 1]:
            return False
    try:
        face = RuledSupport.from_surface(support)
    except GeometryError:
        return False
    a = [Fraction(v) for v in face.axis]
    o = [Fraction(v) for v in face.origin]
    a1 = [Fraction(v) for v in first.axis]
    o1 = [Fraction(v) for v in first.origin]
    mapped_axis = [sum(linear[i][j]*a1[j] for j in range(3)) for i in range(3)]
    mapped_origin = [sum(linear[i][j]*o1[j] for j in range(3))+offset[i] for i in range(3)]

    def parallel(u, v):
        return not any(u[(i+1) % 3]*v[(i+2) % 3]-u[(i+2) % 3]*v[(i+1) % 3] for i in range(3))

    if type(support) is Cylinder:
        if face.slope or first.slope or Fraction(face.radius) != Fraction(first.radius):
            return False
        if not parallel(mapped_axis, a) or not parallel([mapped_origin[i]-o[i] for i in range(3)], a):
            return False
        return all(not offset[i] or all(not a[j] for j in range(3) if j != i) for i in range(3))
    if type(support) is Cone:
        return (face == first and not any(offset) and mapped_axis == a1
                and mapped_origin == o1)
    return False


def _published_proof_applies(curve, support) -> bool:
    """G30: ``curve`` is a LINEAR QuadricIntersectionCurve/BezierQuadricCurve chart with a nonlinear ruling quadratic
    on a Cylinder/Cone face (``_clamped_radical_on_face(..., published=True)`` bounds all of its published points).
    G32: untransformed traces too (the proof is the same with the identity transform); the caller tries it only
    where the exact-branch certificate (or its clamped-radicand check) refused, so a proved answer is unchanged.
    G33: linear PLANS too (a plane cut, ``s = -C/B``): the proof bounds the evaluator's float quotient and charges the
    published point as for a radical (``linear_root``), e.g. where the certificate's tangent-half-angle chart cannot
    cross ``u = pi``. Anchored (fold) charts stay excluded (G25: no model of their anchored radical)."""
    if type(curve) not in (QuadricIntersectionCurve, BezierQuadricCurve) or type(support) not in (Cylinder, Cone):
        return False
    try:
        curve.plan()
        return curve.parameterization == "linear"
    except (GeometryError, *_ADMISSION_ERRORS, AttributeError):
        return False


def _clamped_radical_on_face(curve, support, tolerance, published=False) -> bool:
    """G26/G27: every point a LINEAR QuadricIntersectionCurve/BezierQuadricCurve chart PUBLISHES where its evaluator
    clamps the radicand of the second support's ruling quadratic lies within ``tolerance`` of the Cylinder/Cone
    ``support`` (True also when no such point exists); False when that is not proved (the caller refuses).

    The evaluator clamps a negative binary64 discriminant to 0 and publishes ``s = -B/(2A)`` (BezierQuadricCurve;
    QuadricIntersectionCurve ``q/A`` or ``C/q``, ``q = -B/2``, by the sign of ``B`` and the branch, and ``0`` where
    ``q`` is zero). Those points are off the second support, so neither its identity nor any proof about the real
    branch (``certify_branch_support``) covers them. G27: whether a point is clamped is decided by the evaluator's
    FLOAT discriminant, which can be negative where the exact one is positive, so the proof reads the evaluator's own
    stored coefficients (``plan().floats()``) on bisected parameter boxes, each widened to every binary64 chart
    variable the evaluator forms there (``_float_window``):
    - positive (G28): the float discriminant's enclosure (exact, plus ``_FLOAT_ALLOWANCE``) is positive and the
      published point's distance from the face, including every cancellation of the evaluator's float root, is
      proved within ``tolerance`` (``positive``); on the curve's first support (its ruling carrier) the G27 rule
      stands: the exact discriminant's Bernstein coefficients are nonnegative;
    - clamped: the float discriminant's enclosure is negative and every candidate the evaluator can publish (the
      evaluator's selection mirrored; its ``A, B, C``, the point and the transform enclosed from its own stored
      coefficients with the same allowance) is within ``tolerance`` of ``support``: its distance to the generator
      line in its axial half-plane, ``|rho - r(h)| |height| / sqrt(height^2 + (r1 - r0)^2)``;
    - otherwise, once the box holds at most ``_CLAMP_DOUBLES`` binary64 chart variables, the evaluator itself is run
      at each of them (scalar and array paths) and every published point reached by a binary64 ``tau`` must be
      proved within ``tolerance`` exactly; one that is not refuses.
    Fail-closed limits: chart variables in boxes too wide to enumerate near an undecided discriminant (e.g. a
    transition at angle 0, where binary64 values are dense) and budgets (``_CLAMP_BOXES``, ``_CLAMP_DEPTH``,
    ``_CLAMP_EVALUATIONS``) refuse; libm sine/cosine are taken within 4 ulp (decision 108). G28: a trace whose
    float root error bound exceeds the tolerance refuses (large coordinates against a small second radius or a
    tolerance near the coordinates' rounding, e.g. radius 1024 against 1/128 at 1e-9), and so does a face that is
    neither the curve's first support nor (up to a small quadric difference) its second one."""
    from fractions import Fraction as _F
    from .exact_predicates import Canonical, _BudgetExhausted, exact
    from .quadric_curves import IDENTITY
    from .r4_legacy_member_support import _Branch, _bernstein, _padd, _pmul, _pscale, _sincos_box
    if type(curve) not in (QuadricIntersectionCurve, BezierQuadricCurve):
        return True
    if curve.parameterization != "linear":
        return not published    # anchored charts refuse elsewhere (G25) and have no published-point proof
    linear_plan = curve.plan().linear
    if linear_plan and not published:
        return True         # a plane second support has s = -C/B, no radical to clamp
    t = exact(tolerance)
    if t < 0 or type(support) not in (Cylinder, Cone):
        return False
    origin, axis = exact_vector(support.origin), exact_vector(support.axis)
    if type(support) is Cylinder:
        r0 = r1 = exact(support.radius)
    else:
        r0, r1 = exact(support.radius_start), exact(support.radius_end)
    height = exact(support.height)
    if not height or not exact_dot(axis, axis):
        return False
    # (rho - r(h))^2 height^2 <= t^2 (height^2 + (r1 - r0)^2)
    limit = t*t*(height*height+(r1-r0)**2)/(height*height)
    data = _Branch(curve)
    a2, b2, c2 = data.abc_polynomials(data.second_form)
    disc = _padd(_pmul(b2, b2), _pscale(_pmul(a2, c2), -4))
    quadric = type(curve) is QuadricIntersectionCurve
    fs = curve.plan().floats()
    if quadric:
        start, sweep = curve.start_angle, curve.sweep_angle
    else:
        start, sweep = curve.start, curve.sweep
    matrix = None if curve.transform == IDENTITY else [[_F(v) for v in row] for row in curve.transform]
    # G35: every rounding model below is relative to the magnitudes of the terms the evaluator sums; it holds only
    # while no binary64 intermediate can overflow. A term-magnitude scale (an upper bound of every partial sum and
    # product the model charges) at or above ``2^1000`` is not modelled: the box refuses (``decide``), whichever
    # candidate would bound it (an intermediate ``inf`` can publish ``inf`` or cancel to ``nan``).
    scale_limit = _F(2**1000)

    class Overflow(Exception):
        pass

    def bounded(*scales):
        """G36: a pure size PREDICATE (it charges nothing): every given magnitude is below ``2^1000``."""
        if any(scale >= scale_limit for scale in scales):
            raise Overflow()

    def variable(engine, lo, hi):
        if not data.angular:
            return lo, hi
        _sine, cosine = _sincos_box(engine, engine.box(lo, hi))
        if engine.add(1, cosine).lo <= 0:
            raise _BudgetExhausted()            # x = tan(u/2) is monotonic only away from u = pi
        ends = []
        for angle in (lo, hi):
            sine, cosine = engine.sincos(engine.box(angle))
            ends.append(engine.div(sine, engine.add(1, cosine)))
        return ends[0].lo, ends[1].hi

    def clamp_free(engine, lo, hi):
        """The EXACT discriminant is nonnegative over the box (the published point is a real branch point)."""
        first, last = variable(engine, lo, hi)
        shifted = [_F(0)]
        for coefficient in reversed(disc):
            shifted = _padd(_pmul(shifted, [first, last-first]), [coefficient])
        return min(_bernstein(shifted)) >= 0

    def within(engine, point):
        """The world point box is within ``tolerance`` of ``support`` (generator-line distance)."""
        v = [engine.sub(point[i], origin[i]) for i in range(3)]
        cross = (engine.sub(engine.mul(v[1], axis[2]), engine.mul(v[2], axis[1])),
                 engine.sub(engine.mul(v[2], axis[0]), engine.mul(v[0], axis[2])),
                 engine.sub(engine.mul(v[0], axis[1]), engine.mul(v[1], axis[0])))
        norm = exact_dot(axis, axis)
        rho = engine.sqrt(engine.div(engine.add(engine.square(cross[0]), engine.add(
            engine.square(cross[1]), engine.square(cross[2]))), norm))
        along = engine.div(engine.add(engine.mul(v[0], axis[0]), engine.add(
            engine.mul(v[1], axis[1]), engine.mul(v[2], axis[2]))), engine.sqrt(engine.box(norm)))
        radius = engine.add(r0, engine.mul(engine.div(along, height), r1-r0))
        return engine.square(engine.sub(rho, radius)).hi <= limit

    def world(engine, local):
        """The evaluator's transform of a point box, with its rounding allowance."""
        if matrix is None:
            return local
        result = []
        for row in matrix:
            value = engine.add(row[3], engine.add(engine.mul(row[0], local[0]), engine.add(
                engine.mul(row[1], local[1]), engine.mul(row[2], local[2]))))
            scale = abs(row[3])+sum(abs(row[j])*_magnitude(local[j]) for j in range(3))
            bounded(scale, abs(row[3])+sum(abs(row[j]) for j in range(3)))
            result.append(_widened(value, 4*_FLOAT_ALLOWANCE*scale))
        return result

    if quadric:
        p_rows = [[_F(v) for v in row] for row in fs.p_rows]
        d_rows = [[_F(v) for v in row] for row in fs.d_rows]
        base = [_F(float(v)) for v in fs.origin]
        a_poly, b_poly, c_poly = ([_F(v) for v in poly] for poly in fs.abc[0])
        d_poly = [_F(v) for v in fs.disc[0]]
        b_zero = not any(b_poly)

        def exact_trig(engine, coefficients, lo, hi):
            """The exact value of the stored trigonometric polynomial over ``[lo, hi]`` (no rounding)."""
            value = engine.box(coefficients[0])
            for k in range(1, (len(coefficients)-1)//2+1):
                if coefficients[2*k-1] or coefficients[2*k]:
                    sine, cosine = _sincos_box(engine, engine.box(k*lo, k*hi))
                    value = engine.add(value, engine.add(engine.mul(coefficients[2*k-1], cosine),
                                                         engine.mul(coefficients[2*k], sine)))
            return value

        def trig_slack(coefficients, lo, hi):
            return _FLOAT_ALLOWANCE*(1+max(abs(lo), abs(hi)))*sum(abs(c) for c in coefficients)

        def trig(engine, coefficients, lo, hi):
            """The evaluator's trigonometric polynomial over ``[lo, hi]``, widened by the rounding allowance."""
            return _widened(exact_trig(engine, coefficients, lo, hi), trig_slack(coefficients, lo, hi))

        # G28: the exact quadratic of the plan's second quadric along the evaluator's own rulings (its stored rows
        # read as rationals) and its exact differences from the stored coefficients the evaluator rounds.
        m_q, l_q, c0_q = curve.plan().second.exact_relative(curve.first.origin)
        plan_quadric = (m_q, l_q, c0_q)
        rows_p = [[p_rows[k][i] for k in range(3)] for i in range(3)]
        rows_d = [[d_rows[k][i] for k in range(3)] for i in range(3)]
        md = [_tp_add_exact(*([m_q[i][j]*v for v in rows_d[j]] for j in range(3))) for i in range(3)]
        mp = [_tp_add_exact(*([m_q[i][j]*v for v in rows_p[j]] for j in range(3))) for i in range(3)]
        a_q = _tp_add_exact(*(_tp_mul_exact(rows_d[i], md[i]) for i in range(3)))
        b_q = [2*v for v in _tp_add_exact(*(_tp_mul_exact(rows_p[i], md[i]) for i in range(3)),
                                          *([l_q[i]*v for v in rows_d[i]] for i in range(3)))]
        c_q = _tp_add_exact(*(_tp_mul_exact(rows_p[i], mp[i]) for i in range(3)),
                            *([2*l_q[i]*v for v in rows_p[i]] for i in range(3)), [c0_q])
        # G30: the first support's own function ``Q1`` (the ruling carrier) along the same float rulings: it vanishes
        # on exact rulings, so ``Q1(P + s V) = a1 s^2 + b1 s + c1`` only carries the rows' own rounding (exact).
        m_1, l_1, c0_1 = _ruled_quadric(curve.first)
        md_1 = [_tp_add_exact(*([m_1[i][j]*v for v in rows_d[j]] for j in range(3))) for i in range(3)]
        mp_1 = [_tp_add_exact(*([m_1[i][j]*v for v in rows_p[j]] for j in range(3))) for i in range(3)]
        first_form = ((m_1, l_1, c0_1), [_tp_exact(poly, 5) for poly in (
            _tp_add_exact(*(_tp_mul_exact(rows_d[i], md_1[i]) for i in range(3))),
            [2*v for v in _tp_add_exact(*(_tp_mul_exact(rows_p[i], md_1[i]) for i in range(3)),
                                        *([l_1[i]*v for v in rows_d[i]] for i in range(3)))],
            _tp_add_exact(*(_tp_mul_exact(rows_p[i], mp_1[i]) for i in range(3)),
                          *([2*l_1[i]*v for v in rows_p[i]] for i in range(3)), [c0_1]))])
        stored = [_tp_exact(poly, 5) for poly in (a_poly, b_poly, c_poly)]
        coefficient_gaps = [sum(abs(x-y) for x, y in zip(_tp_exact(exact_poly, 5), poly))
                            for exact_poly, poly in zip((a_q, b_q, c_q), stored)]
        residual = _tp_add_exact(_tp_exact(d_poly, 9), [-v for v in _tp_mul_exact(stored[1], stored[1])],
                                 [4*v for v in _tp_mul_exact(stored[0], stored[2])])
        residual_bound = sum(abs(v) for v in residual)

        def evaluation_slack(coefficients_, lo, hi):
            """G28: a per-term bound of the evaluator's rounding of ``sum c_k trig_k(theta)`` for a binary64 theta in
            ``[lo, hi]`` (``FloatSystem.abc_scalar``, ``discriminant_scalar`` and ``tp_eval``): libm sine/cosine within
            4 ulp (decision 108; ``4u`` absolute, ``u = 2^-53``), ``fl(k theta)`` exact for ``k = 1, 2, 4`` and within
            ``3u|theta|`` for ``k = 3``, the scalar second harmonic ``c1^2 - s1^2``/``2 s1 c1`` within ``20u``; one
            rounding per nonzero product and per addition of the nonzero terms (a coefficient that is exactly zero adds
            an exact zero). The whole bound carries a ``1 + 2^-40`` margin for second-order terms."""
            u = _F(1, 2**53)
            reach = max(abs(lo), abs(hi))
            nonzero = [abs(v) for v in coefficients_ if v]
            total = sum(nonzero)
            own = _F(0)
            for k in range(1, (len(coefficients_)-1)//2+1):
                weight = abs(coefficients_[2*k-1])+abs(coefficients_[2*k])
                own += weight*((4*u if k == 1 else 20*u+3*u*reach)+u)
            worst = 1+20*u+3*u*reach
            return (own+max(len(nonzero)-1, 0)*u*total*worst)*(1+_F(1, 2**40))

        def coefficients(engine, lo, hi):
            """``(exact, slack)`` per evaluator quantity ``A, B, C, Delta`` over the chart window ``[lo, hi]``."""
            return [(exact_trig(engine, poly, lo, hi), evaluation_slack(poly, lo, hi))
                    for poly in (a_poly, b_poly, c_poly, d_poly)]

        def root_forms(b):
            """``(sigma, restricted b, form)`` the evaluator can select (``_quadratic_root``)."""
            forms = []
            if b.hi >= 0:
                forms.append((1, (max(b.lo, _F(0)), b.hi), "small" if curve.branch > 0 else "big"))
            if b.lo < 0:
                forms.append((-1, (b.lo, min(b.hi, _F(0))), "big" if curve.branch > 0 else "small"))
            return forms

        def local_point(engine, lo, hi, s):
            """``(X0, eta)``: the exact ruling point ``P(theta) + s V(theta)`` relative to the plan origin and the
            per-coordinate bound of the evaluator's rounding of the published point."""
            sine, cosine = _sincos_box(engine, engine.box(lo, hi))
            point, error = [], []
            for i in range(3):
                p = engine.add(p_rows[0][i], engine.add(engine.mul(p_rows[1][i], cosine),
                                                        engine.mul(p_rows[2][i], sine)))
                d = engine.add(d_rows[0][i], engine.add(engine.mul(d_rows[1][i], cosine),
                                                        engine.mul(d_rows[2][i], sine)))
                point.append(engine.add(p, engine.mul(s, d)))
                # G28: ``o + p0 + ct p1 + st p2 + s (d0 + ct d1 + st d2)`` (scalar; the array path associates
                # ``(o + P) + s D``): libm ``ct, st`` within 4u, one rounding per product, at most four additions
                # outside and two inside the ruling direction (per-term magnitudes, ``1 + 2^-40`` margin).
                u, size = _F(1, 2**53), _magnitude(s)
                trig_p = abs(p_rows[1][i])+abs(p_rows[2][i])
                trig_d = abs(d_rows[1][i])+abs(d_rows[2][i])
                inner = sum(abs(row[i]) for row in d_rows)
                terms = abs(base[i])+abs(p_rows[0][i])+trig_p+size*inner
                bounded(terms, size, inner, size*inner)
                error.append((5*u*trig_p+size*u*(5*trig_d+3*inner)+4*u*terms*(1+5*u))*(1+_F(1, 2**40)))
            return point, error

        def float_disc(engine, lo, hi):
            return trig(engine, d_poly, lo, hi)

        def near(engine, lo, hi):
            a, b, c = (trig(engine, poly, lo, hi) for poly in (a_poly, b_poly, c_poly))
            if b_zero:
                roots = [engine.box(0)]                 # b = 0.0 exactly: q = -0.0, so C/q -> 0 and q/A = -0.0
            else:
                tiny = _F(1, 2**1000)                   # q = -b/2 must not underflow to zero
                forms = set()
                if b.hi >= 0:
                    forms.add("small" if curve.branch > 0 else "big")
                if b.lo < 0:
                    forms.add("big" if curve.branch > 0 else "small")
                roots = []
                for form in forms:
                    if form == "big":
                        if a.lo <= 0 <= a.hi:
                            raise ZeroDivisionError
                        root = engine.div(engine.neg(b), engine.mul(2, a))
                    else:
                        if b.lo <= tiny and b.hi >= -tiny:
                            raise ZeroDivisionError
                        root = engine.div(engine.mul(-2, c), b)
                    roots.append(_widened(root, 4*_FLOAT_ALLOWANCE*_magnitude(root)))
            sine, cosine = _sincos_box(engine, engine.box(lo, hi))
            for s in roots:
                point = []
                for i in range(3):
                    p = engine.add(p_rows[0][i], engine.add(engine.mul(p_rows[1][i], cosine),
                                                            engine.mul(p_rows[2][i], sine)))
                    d = engine.add(d_rows[0][i], engine.add(engine.mul(d_rows[1][i], cosine),
                                                            engine.mul(d_rows[2][i], sine)))
                    value = engine.add(base[i], engine.add(p, engine.mul(s, d)))
                    inner = sum(abs(row[i]) for row in d_rows)
                    scale = (abs(base[i])+sum(abs(row[i]) for row in p_rows)
                             + _magnitude(s)*inner)
                    bounded(scale, _magnitude(s), inner)
                    point.append(_widened(value, 4*_FLOAT_ALLOWANCE*scale))
                if not within(engine, world(engine, point)):
                    return False
            return True
    else:
        plan = curve.plan()
        first_support = curve.first
        first_form = None          # G30: the first support is a Bezier extrusion, never a Cylinder/Cone face
        relative = getattr(first_support, "relative_controls", None)
        if relative is not None:
            controls = [[_F(point[axis_]) for point in relative()] for axis_ in range(3)]
        else:
            controls = [[_F(point[axis_])-_F(first_support.controls[0][axis_]) for point in first_support.controls]
                        for axis_ in range(3)]
        p_power = [_bernstein_power(values) for values in controls]
        p_slack = [_F(len(values)+1)*max(abs(v) for v in values) for values in controls]
        base = [_F(v) for v in fs.origin_tuple]
        direction = [_F(v) for v in fs.direction_tuple]
        a0 = _F(fs.a0)
        b_power, d_power = [_F(v) for v in plan.B], [_F(v) for v in plan.disc]

        def bernstein(engine, power, lo, hi):
            """The evaluator's Bernstein form of the exact ``power`` over ``[lo, hi]``, widened by its rounding."""
            least, most = _bernstein_range(power, lo, hi)
            whole = _bernstein(power) if len(power) > 1 else [power[0] if power else _F(0)]
            slack = _FLOAT_ALLOWANCE*(len(whole)+1)*max(abs(v) for v in whole)
            return engine.box(least-slack, most+slack)

        def float_disc(engine, lo, hi):
            return bernstein(engine, d_power, lo, hi)

        # G28: the exact quadratic of the plan's second quadric along the evaluator's own rulings: its point
        # ``origin + P(t) + s d`` relative to the plan's exact origin, and its exact differences from the plan's
        # polynomials (whose rounded Bernstein forms the evaluator evaluates, ``bernstein``) and from ``a0``.
        from .r4_legacy_member_support import _padd as _pa, _pmul as _pm
        c_power = [_F(v) for v in plan.C]
        m_q, l_q, c_q = plan.second.exact_relative(first_support.origin)
        shift = [base[i]-_F(first_support.origin[i]) for i in range(3)]
        rows_p = [_pa(list(p_power[i]), [shift[i]]) for i in range(3)]
        md = [sum(m_q[i][j]*direction[j] for j in range(3)) for i in range(3)]
        a_q = sum(direction[i]*md[i] for i in range(3))
        b_q = [_F(0)]
        for i in range(3):
            b_q = _pa(b_q, [2*v*md[i] for v in rows_p[i]])
        b_q = _pa(b_q, [2*sum(l_q[i]*direction[i] for i in range(3))])
        plan_quadric = (m_q, l_q, c_q)
        c_q = [c_q]
        for i in range(3):
            for j in range(3):
                if m_q[i][j]:
                    c_q = _pa(c_q, [m_q[i][j]*v for v in _pm(rows_p[i], rows_p[j])])
            c_q = _pa(c_q, [2*l_q[i]*v for v in rows_p[i]])
        coefficient_gaps = [abs(a_q-a0), sum(abs(v) for v in _pa(b_q, [-v for v in b_power])),
                            sum(abs(v) for v in _pa(c_q, [-v for v in c_power]))]
        a_exact = _F(plan.A[0]) if plan.A else _F(0)

        def bernstein_slack(power):
            whole = _bernstein(power) if len(power) > 1 else [power[0] if power else _F(0)]
            return _FLOAT_ALLOWANCE*(len(whole)+1)*max(abs(v) for v in whole)

        slacks = [bernstein_slack(poly) for poly in (b_power, c_power, d_power)]

        def coefficients(engine, lo, hi):
            """``(exact, slack)`` per evaluator quantity ``A, B, C, Delta`` over the chart window ``[lo, hi]``."""
            return [(engine.box(a0), _F(0))]+[(engine.box(*_bernstein_range(poly, lo, hi)), slack)
                                              for poly, slack in zip((b_power, c_power, d_power), slacks)]

        # Delta = B^2 - 4 A C exactly, so Delta - (B^2 - 4 a0 C) = -4 (A - a0) C.
        residual_bound = 4*abs(a_exact-a0)*sum(abs(v) for v in c_power)

        def root_forms(b):
            """``(sigma, restricted b, form)`` the evaluator can select (``_evaluate_scalar``: the quotient
            ``c / q`` is replaced by the direct formula on a float test, so both are taken)."""
            forms = []
            for sigma, part in ((1, (max(b.lo, _F(0)), b.hi)), (-1, (b.lo, min(b.hi, _F(0))))):
                if (sigma > 0 and b.hi < 0) or (sigma < 0 and b.lo >= 0):
                    continue
                if sigma*curve.branch < 0:
                    forms.append((sigma, part, "big"))
                else:
                    forms.extend(((sigma, part, "small"), (sigma, part, "direct")))
            return forms

        def local_point(engine, lo, hi, s):
            point, error = [], []
            for i in range(3):
                least, most = _bernstein_range(rows_p[i], lo, hi)
                point.append(engine.add(engine.box(least, most), engine.mul(s, direction[i])))
                scale = abs(base[i])+max(abs(least), abs(most))+_magnitude(s)*abs(direction[i])
                bounded(scale, _magnitude(s))
                error.append(_FLOAT_ALLOWANCE*p_slack[i]+4*_FLOAT_ALLOWANCE*(scale+_FLOAT_ALLOWANCE*p_slack[i]))
            return point, error

        def near(engine, lo, hi):
            if not a0:
                raise ZeroDivisionError
            s = engine.div(engine.neg(bernstein(engine, b_power, lo, hi)), engine.box(2*a0))    # direct: -b / (2a)
            s = _widened(s, 4*_FLOAT_ALLOWANCE*_magnitude(s))
            point = []
            for i in range(3):
                least, most = _bernstein_range(p_power[i], lo, hi)
                p = engine.box(least-_FLOAT_ALLOWANCE*p_slack[i], most+_FLOAT_ALLOWANCE*p_slack[i])
                value = engine.add(base[i], engine.add(p, engine.mul(s, direction[i])))
                scale = abs(base[i])+_magnitude(p)+_magnitude(s)*abs(direction[i])
                bounded(scale, _magnitude(s))
                point.append(_widened(value, 4*_FLOAT_ALLOWANCE*scale))
            return within(engine, world(engine, point))

    # G28: the face's own implicit function pulled back to the evaluator's frame (``x`` relative to the plan
    # origin, through the curve's transform), ``F'(x) = mu Q(x) + D(x)`` with ``Q`` the plan's second quadric and
    # ``mu`` the ratio of the traces of their matrices (1 for the face's own Cylinder, untransformed).
    on_first = False
    if quadric and matrix is None and not published:    # G32: the published proof never takes the G27 shortcut
        from .quadric_algebra import RuledSupport
        try:
            on_first = RuledSupport.from_surface(support) == curve.first
        except GeometryError:
            on_first = False
    elif quadric and not published:
        # G29/G30: a transformed trace keeps the first-support rule only when the transform maps the ruling carrier
        # onto the face exactly and applies exactly in every coordinate that moves the face distance (decided on
        # rationals, ``_carrier_preserved``); any other transform is charged in the face frame (``positive``).
        on_first = _carrier_preserved(matrix, curve.first, support)
    face_engine = Canonical(1)
    m_f, l_f, c_f = _face_quadric(face_engine, support)
    plan_origin = [_F(v) for v in (curve.first.origin if quadric else first_support.origin)]
    face_origin = exact_vector(support.origin)
    if matrix is None:
        linear_map = [[_F(int(i == j)) for j in range(3)] for i in range(3)]
        translation = [_F(0)]*3
    else:
        linear_map = [row[:3] for row in matrix]
        translation = [row[3] for row in matrix]
    u0 = [sum(linear_map[i][j]*plan_origin[j] for j in range(3))+translation[i]-face_origin[i] for i in range(3)]
    pulled = [[sum(linear_map[k][i]*m_f[k][l]*linear_map[l][j] for k in range(3) for l in range(3))
               for j in range(3)] for i in range(3)]
    mf_u0 = [sum(m_f[i][j]*u0[j] for j in range(3)) for i in range(3)]
    pulled_l = [face_engine.add(sum(linear_map[k][i]*mf_u0[k] for k in range(3)), face_engine.add(
        face_engine.mul(linear_map[0][i], l_f[0]), face_engine.add(face_engine.mul(linear_map[1][i], l_f[1]),
                                                                   face_engine.mul(linear_map[2][i], l_f[2]))))
                for i in range(3)]
    pulled_c = face_engine.add(sum(u0[i]*mf_u0[i] for i in range(3))+c_f, face_engine.mul(2, face_engine.add(
        face_engine.mul(l_f[0], u0[0]), face_engine.add(face_engine.mul(l_f[1], u0[1]), face_engine.mul(l_f[2], u0[2])))))
    m_q, l_q, c_q = plan_quadric

    def remainders(mu_, m_, l_, c_):
        """``(mu, D)``: the exact remainder ``D = F' - mu Q`` of the pull-back against ``Q = (m_, l_, c_)``."""
        return (mu_, [[pulled[i][j]-mu_*m_[i][j] for j in range(3)] for i in range(3)],
                [face_engine.sub(pulled_l[i], mu_*l_[i]) for i in range(3)], face_engine.sub(pulled_c, mu_*c_))
    # G31: ``mu`` is chosen among exact candidates (``_ratio_candidates``), never only as a ratio of traces that can
    # cancel (a Cone of slope near sqrt 2 has a trace near zero); each candidate gives a sound bound, the least wins.
    second_gaps = [remainders(mu_, m_q, l_q, c_q) for mu_ in _ratio_candidates(pulled, m_q)]
    # G30: the same pull-back against the first support (the ruling carrier): ``F'(x) = mu1 Q1(x) + D1(x)``. G31: also
    # untransformed (a face equal to the carrier in another representation, e.g. an EllipticRuledSupport of circular
    # section), and with the transform's exact similarity scale ``s^2`` (``L^T L = s^2 I``) as a candidate.
    first_gaps = []
    if first_form is not None:
        (m_1, l_1, c_1), _first_coefficients = first_form
        similarity = _similarity_square(linear_map)
        first_gaps = [remainders(mu_, m_1, l_1, c_1) for mu_ in _ratio_candidates(
            pulled, m_1, () if similarity is None else (similarity,))]
    # G34: a PLANE second support ``L2(x) = 2 l.x + c`` (zero matrix): the face may lie in the ideal of the carrier and
    # the plane (``F' = mu1 Q1 + L2 M``, e.g. tilted rulings over a circular section cut by a plane parallel to it), and
    # then the termwise bound of ``D1 = F' - mu1 Q1`` loses the cancellation the plane imposes. ``D1`` is split exactly
    # along the plane: with ``k`` the plane's largest normal coordinate and ``y = x - delta e_k`` on the plane
    # (``delta = L2(x) / (2 l_k)``), ``D1(x) = R(x) + delta dD1/dx_k(y) + delta^2 D1_kk`` where ``R(x) = D1(y)`` is the
    # exact restriction of ``D1`` to the plane (rationals, zero in the ideal case); ``mu1`` is also taken from the
    # restrictions of ``F'`` and ``Q1`` to the plane. ``|L2|`` at the published point is the second support's own
    # charged bound (``charged``).
    plane_gaps = []

    def sum_boxes(engine, items):
        total = items[0]
        for item in items[1:]:
            total = engine.add(total, item)
        return total
    if first_form is not None and linear_plan and not any(any(row) for row in m_q):
        k = max(range(3), key=lambda i: abs(l_q[i]))
        if l_q[k]:
            # x = P x + t on the plane (row k replaced by the solved coordinate, column k zero)
            beta = [_F(0) if j == k else -l_q[j]/l_q[k] for j in range(3)]
            project = [[beta[j] if i == k else _F(int(i == j and j != k)) for j in range(3)] for i in range(3)]
            shift = [-c_q/(2*l_q[k]) if i == k else _F(0) for i in range(3)]

            def restricted(m_):
                return [[sum(project[a][i]*m_[a][b]*project[b][j] for a in range(3) for b in range(3))
                         for j in range(3)] for i in range(3)]
            (m_1, l_1, c_1), _first_coefficients = first_form
            mus = [gap[0] for gap in first_gaps]
            for mu_ in _ratio_candidates(restricted(pulled), restricted(m_1)):
                if mu_ not in mus:
                    mus.append(mu_)
            for mu_ in mus:
                _mu, d_m, d_l, d_c = remainders(mu_, m_1, l_1, c_1)
                dm_t = [sum(d_m[i][j]*shift[j] for j in range(3)) for i in range(3)]
                r_l = [face_engine.add(sum(project[a][i]*dm_t[a] for a in range(3)), sum_boxes(
                    face_engine, [face_engine.mul(project[a][i], d_l[a]) for a in range(3)])) for i in range(3)]
                r_c = face_engine.add(sum(shift[i]*dm_t[i] for i in range(3)), face_engine.add(
                    d_c, face_engine.mul(2, sum_boxes(face_engine, [face_engine.mul(shift[i], d_l[i])
                                                                    for i in range(3)]))))
                plane_gaps.append((mu_, (restricted(d_m), r_l, r_c), (d_m, d_l), k, abs(2*l_q[k])))
    radius_start = r0

    def positive(engine, lo, hi):
        """G28: every point the evaluator PUBLISHES over the chart window ``[lo, hi]`` with a positive float
        radicand is proved within ``tolerance`` of the face, by an exact bound of its float computation including
        every cancellation (not by the exact branch, which the float root need not follow).

        With the evaluator's values ``a, b, c, Delta`` (enclosed: exact value of the stored coefficients plus the
        rounding allowance ``e``), ``E = Delta - (b^2 - 4ac)`` is the stored residual (exact) plus terms of the
        errors only, and the selected root ``s`` of the exact formula satisfies ``Q_f(s) = E / (4a)`` (``q/a`` and
        the direct root) or ``c E / (4 q^2)`` (``c/q``), ``2as + b = sigma R`` or ``sigma R + E/(2q)``; its rounding
        ``ds`` adds ``|2as + b| ds + |a| ds^2``. The exact quadric along the rulings differs from ``Q_f`` by the
        evaluation errors and the exact stored-coefficient gaps, the published point from the ruling point by its
        rounding (gradient bound), and the face's function from ``mu Q`` by ``D`` (term magnitudes). The face
        distance is at most ``|F| / r(h)`` (``F = rho^2 - r(h)^2``)."""
        # G29: F' = mu Q + D, |F'| <= |mu| |Q| + |D| for either sign (G31: over every candidate mu)
        if not second_gaps and not first_gaps:
            return False
        (a_e, ea), (b_e, eb), (c_e, ec), (d_e, ed) = coefficients(engine, lo, hi)
        a, b, c, radicand = (_widened(v, e) for v, e in ((a_e, ea), (b_e, eb), (c_e, ec), (d_e, ed)))
        if radicand.lo <= 0:
            return False
        root = engine.sqrt(radicand)
        r_max = root.hi
        residual = (residual_bound+ed+2*_magnitude(b_e)*eb+eb*eb
                    + 4*(_magnitude(a_e)*ec+_magnitude(c_e)*ea+ea*ec))
        a_low = min(abs(a.lo), abs(a.hi)) if not a.lo <= 0 <= a.hi else _F(0)
        unit = _F(1, 2**53)    # IEEE sqrt, one addition of like signs and one quotient: |ds| <= 4u|s| (+margin)
        for sigma, (b_lo, b_hi), form in root_forms(b):
            part = engine.box(b_lo, b_hi)
            q = engine.mul(_F(-1, 2), engine.add(part, engine.mul(sigma, root)))
            q_low = min(abs(q.lo), abs(q.hi))
            if q.lo <= 0 <= q.hi or not q_low:
                return False
            if form in ("big", "direct"):
                if not a_low:
                    return False
                if form == "big":
                    s = engine.div(q, a)
                    ds = 5*unit*_magnitude(s)
                else:
                    s = engine.div(engine.add(engine.neg(part), engine.mul(curve.branch, root)), engine.mul(2, a))
                    ds = 5*unit*(_magnitude(s)+(max(abs(b_lo), abs(b_hi))+r_max)/(2*a_low))
                value, slope = residual/(4*a_low), r_max
            else:
                s = engine.div(c, q)
                ds = 5*unit*_magnitude(s)
                value, slope = _magnitude(c)*residual/(4*q_low*q_low), r_max+residual/(2*q_low)
            if not charged(engine, lo, hi, s, ds, value, slope, a, ea, eb, ec):
                return False
        return True

    def charged(engine, lo, hi, s, ds, value, slope, a, ea, eb, ec):
        """One root candidate of ``positive``/``linear_root`` (G33: shared): the evaluator's exact-formula root
        ``s`` (enclosed) whose rounding is at most ``ds``, ``value`` a bound of the evaluator's quadratic at the
        exact-formula root and ``slope`` of its derivative there; True when its published points are proved within
        ``tolerance`` of the face."""
        gap_a, gap_b, gap_c_ = coefficient_gaps
        s = _widened(s, ds)
        size = _magnitude(s)
        point, error = local_point(engine, lo, hi, s)
        moved = [_widened(point[i], error[i]) for i in range(3)]
        bounds = []
        if second_gaps or plane_gaps:
            # ``|Q|`` at every published point of the box (``Q`` the plan's second quadric)
            second_bound = (value+slope*ds+_magnitude(a)*ds*ds+ea*size*size+eb*size+ec
                            + gap_a*size*size+gap_b*size+gap_c_)
            second_bound += _quadric_gradient_bound(engine, m_q, l_q, point, error)
            for mu, gap_m, gap_l, gap_c in second_gaps:
                bounds.append(abs(mu)*second_bound+_quadric_value_bound(engine, gap_m, gap_l, gap_c, moved))
        if first_gaps or plane_gaps:
            # G30: the published point against the ruling carrier: ``Q1`` along the float ruling at ``s`` (exact
            # stored-row residual, any ``s``), the point's rounding (gradient), and the transform's deviation
            # from mapping the carrier onto the face, ``D1`` (term magnitudes; zero for an exact preserver).
            (m_1, l_1, _c_1), first_coefficients = first_form
            a_1, b_1, c_1 = (exact_trig(engine, poly, lo, hi) for poly in first_coefficients)
            first_bound = (_magnitude(engine.add(engine.mul(a_1, engine.square(s)), engine.add(engine.mul(b_1, s),
                                                                                                c_1)))
                           + _quadric_gradient_bound(engine, m_1, l_1, point, error))
            for mu_1, gap_m1, gap_l1, gap_c1 in first_gaps:
                bounds.append(abs(mu_1)*first_bound+_quadric_value_bound(engine, gap_m1, gap_l1, gap_c1, moved))
        for mu_1, (r_m, r_l, r_c), (d_m, d_l), k, normal in plane_gaps:
            # G34: ``D1(x) = R(x) + delta dD1/dx_k(y) + delta^2 D1_kk``, ``|delta| <= |L2(x)| / |2 l_k|`` and ``y``
            # within ``|delta|`` of ``x`` along ``e_k``
            delta = second_bound/normal
            near_plane = [_widened(moved[i], delta) if i == k else moved[i] for i in range(3)]
            derivative = engine.mul(2, engine.add(d_l[k], engine.add(engine.mul(d_m[k][0], near_plane[0]), engine.add(
                engine.mul(d_m[k][1], near_plane[1]), engine.mul(d_m[k][2], near_plane[2])))))
            bounds.append(abs(mu_1)*first_bound+_quadric_value_bound(engine, r_m, r_l, r_c, moved)
                          + delta*_magnitude(derivative)+delta*delta*abs(d_m[k][k]))
        bound = min(bounds)
        absolute = [engine.add(plan_origin[i], moved[i]) for i in range(3)]
        world_point, world_error = [], []
        for i in range(3):
            value_ = engine.add(translation[i], engine.add(engine.mul(linear_map[i][0], absolute[0]), engine.add(
                engine.mul(linear_map[i][1], absolute[1]), engine.mul(linear_map[i][2], absolute[2]))))
            world_point.append(engine.sub(value_, face_origin[i]))
            world_scale = abs(translation[i])+sum(abs(linear_map[i][j])*_magnitude(absolute[j]) for j in range(3))
            bounded(world_scale)
            world_error.append(_F(0) if matrix is None else 4*_FLOAT_ALLOWANCE*world_scale)
        if matrix is not None:
            # G35: a Cylinder face's function does not depend on the axial coordinate, so its (finite, ``bounded``)
            # axial rounding has a zero gradient there; a Cone's is charged through ``radius_low`` below
            bound += _quadric_gradient_bound(engine, m_f, l_f, world_point, world_error)
        if type(support) is Cylinder:
            radius_low = radius_start
        else:
            axis_ = exact_vector(support.axis)
            height_ = engine.div(engine.add(engine.mul(axis_[0], world_point[0]), engine.add(
                engine.mul(axis_[1], world_point[1]), engine.mul(axis_[2], world_point[2]))),
                engine.sqrt(engine.box(exact_dot(axis_, axis_))))
            spread = [_widened(v, e) for v, e in ((height_, sum(world_error)),)][0]
            radius_low = engine.add(r0, engine.mul(engine.div(spread, height), r1-r0)).lo
        # F = (rho - r)(rho + r) and rho + r >= 2r - |rho - r|: |rho - r| <= |F| / (r + sqrt(r^2 - |F|)).
        if radius_low <= 0 or bound >= radius_low*radius_low:
            return False
        distance = bound/(radius_low+engine.sqrt(engine.box(radius_low*radius_low-bound)).lo)
        if distance*distance > limit:
            return False
        return True

    def linear_root(engine, lo, hi):
        """G33: every point a LINEAR-PLAN chart publishes over ``[lo, hi]`` is proved within ``tolerance``. The
        evaluator forms ``s = fl(-c / b)`` from its float ``b, c`` (enclosed as in ``positive``); at the exact quotient
        ``s* = -c/b`` its quadratic is ``a s*^2`` (``b s* + c = 0``; ``a`` is the stored leading coefficient, zero for
        a plane), with derivative ``2 a s* + b``, and the quotient's rounding is at most ``u |s*|`` (charged as
        ``5u``). A box where ``b`` may vanish is undecided (the caller bisects or runs the evaluator itself)."""
        if not second_gaps and not first_gaps and not plane_gaps:
            return False
        (a_e, ea), (b_e, eb), (c_e, ec), _radicand = coefficients(engine, lo, hi)
        a, b, c = (_widened(v, e) for v, e in ((a_e, ea), (b_e, eb), (c_e, ec)))
        tiny = _F(1, 2**1000)
        if b.lo <= tiny and b.hi >= -tiny:
            return False
        s = engine.neg(engine.div(c, b))
        root_size = _magnitude(s)
        value = _magnitude(a)*root_size*root_size
        slope = 2*_magnitude(a)*root_size+_magnitude(b)
        ds = 5*_F(1, 2**53)*root_size
        return charged(engine, lo, hi, s, ds, value, slope, a, ea, eb, ec)

    spent_evaluations = [0]

    def published_within(value):
        """Every point the evaluator itself publishes at the binary64 chart variable ``value`` (scalar and array
        paths) is proved within ``tolerance`` of ``support``."""
        probe = curve._derived(value, sweep, "linear")       # tau = 0 forms the chart variable ``value`` exactly
        try:
            with np.errstate(all="ignore"):
                points = [probe.evaluate(0.0), probe.evaluate(np.zeros(1))[0], probe.evaluate(np.zeros(9))[0]]
        except (GeometryError, ArithmeticError, ValueError):
            return False
        engine = Canonical(1)
        for point in points:
            coordinates = [float(v) for v in point]
            if len(coordinates) != 3 or not all(math.isfinite(v) for v in coordinates):
                return False
            if not within(engine, [engine.box(_F(v)) for v in coordinates]):
                return False
        return True

    def decide(lo, hi):
        """True: the box is proved; False: a reached published point is not within ``tolerance`` (refuse);
        None: undecided (bisect)."""
        first, last = _float_window(start, sweep, lo, hi)
        if first > last:
            return True
        try:
            engine = Canonical(1)
            if linear_plan:
                # G33: no radical; the published point is the float quotient ``-c/b`` (``linear_root``)
                if linear_root(engine, first, last):
                    return True
            else:
                radicand = float_disc(engine, first, last)
                # G28: a positive float radicand publishes a real root of the FLOAT quadratic; cancellation in its
                # evaluation can still move it off the face, so its distance is bounded (``positive``). On the
                # first support (the ruling carrier) the root only moves the point along a ruling (G27 rule kept).
                if radicand.lo > 0 and (clamp_free(engine, first, last) if on_first else positive(engine, first,
                                                                                                    last)):
                    return True
                if radicand.hi < 0 and near(engine, first, last):
                    return True
        except Overflow:
            return False        # G35: a reachable binary64 intermediate may overflow (not modelled): refuse
        except (_BudgetExhausted, ZeroDivisionError):
            pass
        values = _doubles(first, last, _CLAMP_DOUBLES)
        if values is None:
            return None
        spent_evaluations[0] += len(values)
        if spent_evaluations[0] > _CLAMP_EVALUATIONS:
            return False
        for value in values:
            if not published_within(value) and _reached(start, sweep, value):
                return False
        return True

    try:
        # G35: the evaluator's coefficient sums (and the quadratic-root terms they feed) must stay far from overflow
        if quadric:
            for poly in (a_poly, b_poly, c_poly, d_poly):
                bounded(2*sum(abs(v) for v in poly))
        else:
            bounded(2*abs(a0))
            for power in (b_power, c_power, d_power):
                bounded(2*max([abs(v) for v in (_bernstein(power) if len(power) > 1 else power)]+[_F(0)]))
    except Overflow:
        return False
    pending, spent = [(0, _F(0), _F(1))], 0
    while pending:
        depth, lo, hi = pending.pop()
        spent += 1
        if spent > _CLAMP_BOXES:
            return False
        verdict = decide(lo, hi)
        if verdict is True:
            continue
        if verdict is False or depth >= _CLAMP_DEPTH:
            return False
        middle = (lo+hi)/2
        pending.extend(((depth+1, middle, hi), (depth+1, lo, middle)))
    return True


_CIC_BOXES = 4096           # parameter boxes one CylinderIntersectionCurve span clearance may use before it refuses
_CIC_DEPTH = 60
# G27: rounding allowance of the CylinderIntersectionCurve evaluator's float formulas (``_root_at_angles``, its node
# discriminant ``_node_discriminant`` included), relative to the sum of their absolute terms: 2^-40 is over 8000 ulps
# for formulas of a few dozen operations, so it holds whatever their order.
_CIC_ALLOWANCE = Fraction(1, 2**40)


def _cic_span_state(chart, curve, target, band, outer, query=None):
    """G27: the chart point ``query`` (its exact patch point ``target``) against the PUBLISHED points of the linear
    CylinderIntersectionCurve span ``curve`` (identity transform): ``"Boundary"`` when a point the evaluator publishes
    at a binary64 parameter is proved within ``band`` of the patch point, ``"Clear"`` when every published point is
    proved beyond ``outer``, else ``None`` (undecided: the caller refuses).

    The published point at a binary64 parameter is ``base + z axis`` at the chart angle ``fl(start + fl(sweep t))``
    (``_float_window``), ``base`` on the first carrier, ``z = (-b + branch root)/(2a)`` with ``root`` the square root of
    the clamped float discriminant (or 0 at a snapped end). Each is enclosed on bisected parameter boxes from the
    evaluator's own constants (``_branch_constants``), the discriminant as ``4 (rem + m^2 S^2 - 2 n0 m C)`` (``C``,
    ``S`` the rotated cosine and sine; the node form ``-4 F(+1) F(-1)`` is the same polynomial) and every formula
    widened by ``_CIC_ALLOWANCE`` of its absolute terms; the world distance to the patch point is measured in the
    stored chart's frame (its metric error removed as ``_clear`` does). Fail-closed limits: anchored (fold) charts,
    other transforms, and a published point within ``outer`` but not proved within ``band``."""
    from .exact_curves import _branch_constants
    from .exact_predicates import Canonical, _BudgetExhausted
    from .quadric_curves import IDENTITY
    from .r4_legacy_member_support import _sincos_box
    from .r4_native_partial_trim import _squared
    from .r4_trim_membership import _local_point
    if curve.transform != IDENTITY or curve.parameterization != "linear":
        return None
    F = Fraction
    constants = _branch_constants(curve)
    o1, o2, axis = ([F(float(v)) for v in vector] for vector in (curve.first.origin, curve.second.origin,
                                                                 curve.first.axis))
    e1, e2, w, other = ([F(float(v)) for v in vector] for vector in (constants.e1, constants.e2, constants.w,
                                                                     constants.other_axis))
    r1, r2 = F(float(curve.first.radius)), F(float(curve.second.radius))
    a = F(float(constants.a))
    n0, nc, ns, m, rem = (F(float(v)) for v in (constants.n0, constants.nc, constants.ns, constants.magnitude,
                                                constants.remainder))
    cross = [F(float(v)) for v in constants.cross]
    if a <= 0 or m < 0:
        return None
    reach = abs(r2)*sum(abs(v) for v in cross)
    disc_slack = _CIC_ALLOWANCE*4*(abs(rem)+4*m*m+4*abs(n0)*m+(abs(n0)+reach+2*m)**2)
    base_scale = [abs(o1[i])+abs(r1)*(abs(e1[i])+abs(e2[i])) for i in range(3)]
    # G28: ``b = 2 w.q``, ``q = offset - (offset.other) other``, ``offset = base - o2``: the rounding of each quantity
    # is charged to the magnitudes of the terms that actually enter it (per coordinate), so a coordinate ``b``
    # does not read (a translation along ``other`` or off ``w``) charges nothing.
    offset_terms = [base_scale[i]+abs(o2[i]) for i in range(3)]
    along_terms = sum(abs(other[j])*offset_terms[j] for j in range(3))
    q_terms = [offset_terms[i]+abs(other[i])*along_terms for i in range(3)]
    b_slack = _CIC_ALLOWANCE*2*sum(abs(w[i])*q_terms[i] for i in range(3))
    error = r4_angular_loop._metric_error(chart.support)
    if error >= 1:
        return None
    start, sweep = curve.start_angle, curve.sweep_angle

    def enclosure(engine, first, last, snapped):
        sine, cosine = _sincos_box(engine, engine.box(first, last))
        base = [_widened(engine.add(o1[i], engine.mul(r1, engine.add(engine.mul(e1[i], cosine),
                                                                     engine.mul(e2[i], sine)))),
                         _CIC_ALLOWANCE*base_scale[i]) for i in range(3)]
        offset = [engine.sub(base[i], o2[i]) for i in range(3)]
        along = engine.add(engine.mul(other[0], offset[0]), engine.add(engine.mul(other[1], offset[1]),
                                                                        engine.mul(other[2], offset[2])))
        q = [engine.sub(offset[i], engine.mul(along, other[i])) for i in range(3)]
        b = _widened(engine.mul(2, engine.add(engine.mul(w[0], q[0]), engine.add(engine.mul(w[1], q[1]),
                                                                                  engine.mul(w[2], q[2])))), b_slack)
        if m:
            rotated_c = engine.div(engine.add(engine.mul(nc, cosine), engine.mul(ns, sine)), m)
            rotated_s = engine.div(engine.sub(engine.mul(nc, sine), engine.mul(ns, cosine)), m)
            radicand = engine.mul(4, engine.add(rem, engine.sub(engine.mul(m*m, engine.square(rotated_s)),
                                                                engine.mul(2*n0*m, rotated_c))))
        else:
            radicand = engine.box(4*rem)
        radicand = _widened(radicand, disc_slack)
        # an end is snapped to the closest approach (root 0) only where root^2 <= 64 eps (b^2 + a r2^2)
        envelope = 64*F(1, 2**52)*(_magnitude(b)**2+a*r2*r2)*(1+_CIC_ALLOWANCE)
        low = (F(0) if radicand.lo <= 0 or (snapped and radicand.lo <= envelope)
               else engine.sqrt(engine.box(radicand.lo)).lo)
        high = engine.sqrt(engine.box(max(radicand.hi, F(0)))).hi
        root = engine.box(low, high)
        z = engine.div(engine.add(engine.neg(b), engine.mul(curve.branch, root)), engine.box(2*a))
        z = _widened(z, _CIC_ALLOWANCE*_magnitude(z))
        return [_widened(engine.add(base[i], engine.mul(z, axis[i])),
                         _CIC_ALLOWANCE*(_magnitude(base[i])+_magnitude(z)*abs(axis[i]))) for i in range(3)]

    def witness(engine, parameter):
        """``"Boundary"`` when the evaluator's own point at the binary64 ``parameter`` is within ``band``."""
        for value in ((0.0, -0.0) if parameter == 0 else (float(parameter),)):
            with np.errstate(all="ignore"):
                point = [float(v) for v in curve.evaluate(np.asarray([value]))[0]]
            if not all(math.isfinite(v) for v in point):
                return None
            local = _local_point(chart, [engine.box(F(v)) for v in point])
            if _squared(engine, local, target).hi <= band*band*(1-error):
                return "Boundary"
        return None

    vertex_boxes = {}

    def vertex(engine, parameter):
        """G28: the chart (uv) box of every point the span stands for at ``parameter`` (published points at the
        binary64 chart variables of its window and the exact formula's point)."""
        if parameter not in vertex_boxes:
            low, high = _float_window(start, sweep, parameter, parameter)
            vertex_boxes[parameter] = r4_angular_loop._lift(
                engine, chart, _local_point(chart, enclosure(engine, low, high, parameter in (0, 1))))
        return vertex_boxes[parameter]

    def excluded(*boxes):
        hull = r4_angular_loop._hull(*boxes)
        return not all(hull[i].lo <= query[i] <= hull[i].hi for i in range(2))

    engine = Canonical(1)
    for parameter in (F(0), F(1)):
        try:
            if witness(engine, parameter):
                return "Boundary"
        except (GeometryError, ArithmeticError, ValueError):
            pass
    vertices = []
    if query is not None:
        try:
            vertices.append(tuple(r4_angular_loop._midpoint(b) for b in vertex(engine, F(0))))
        except (_BudgetExhausted, ZeroDivisionError):
            return None
    pending, spent = [(0, F(0), F(1))], 0
    while pending:
        depth, lo, hi = pending.pop()
        spent += 1
        if spent > _CIC_BOXES:
            return None
        if engine.operations > r4_angular_loop._RENEW_OPERATIONS:
            engine = Canonical(1)
        first, last = _float_window(start, sweep, lo, hi)
        if first > last:
            if query is not None:
                return None
            continue
        try:
            point = enclosure(engine, first, last, lo == 0 or hi == 1)
            local = _local_point(chart, point)
            if (1-error)*_squared(engine, local, target).lo > outer*outer:
                if query is None:
                    continue
                # G28: the piece's chart box, with both end boxes, must not hold the query (the chord between the
                # end boxes' midpoints then stands for the piece in the ray parity, as ``AngularLoop`` builds it).
                right = vertex(engine, hi)
                if excluded(r4_angular_loop._lift(engine, chart, local), vertex(engine, lo), right):
                    vertices.append(tuple(r4_angular_loop._midpoint(b) for b in right))
                    continue
        except (_BudgetExhausted, ZeroDivisionError):
            pass
        middle = (lo+hi)/2
        if Fraction(float(middle)) == middle:
            try:
                if witness(engine, middle):
                    return "Boundary"
            except (GeometryError, ArithmeticError, ValueError):
                pass
        if depth >= _CIC_DEPTH:
            return None
        pending.extend(((depth+1, middle, hi), (depth+1, lo, middle)))
    if query is None:
        return "Clear"
    return "Clear", (vertex(engine, F(0)), vertices, vertex(engine, F(1)))


def _exact_station(domain, curve, parameter):
    """``(chart, uv, error)``: the stored chart, a proved ``Canonical`` box of the chart point of the exact station of
    ``curve`` at ``parameter`` (the curve's stored binary64 data read as rationals) and an exact bound ``error`` on
    the world distance from that lift on the face's surface of every point the station stands for: the station's own
    radial distance plus the proved world distance between the point the evaluator PUBLISHES at ``parameter`` (its
    float cancellation, a snapped double-transition end of a CylinderIntersectionCurve, any anchored half) and the
    exact station (``r4_angular_loop._publication_error``, G25). Raises when it cannot be enclosed."""
    from .exact_predicates import Canonical, exact
    chart = domain._stored_angular_chart()
    engine = Canonical(1)
    parameter = exact(parameter)
    if type(curve) is CylinderIntersectionCurve:
        uv, radial = r4_angular_loop._Span.bind(chart, curve).cylinder_uv(
            engine, engine.box(parameter), measure_projection=True)
    else:
        uv = r4_angular_loop.station_uv(chart, curve, parameter)
        local = r4_angular_loop._station_point(engine, chart, curve, parameter)
        x, y, _z = local
        rho = engine.sqrt(engine.add(engine.square(x), engine.square(y)))
        radial = r4_angular_loop._radial_error(engine, chart, local, rho)
    publication, _published = r4_angular_loop._publication_error(engine, chart, curve, parameter)
    return chart, tuple(uv), exact(radial)+exact(publication)


def _exact_station_membership(domain, chart, uv, band, boundary, curve, tolerance=None):
    """Membership of every chart point in the box ``uv`` at the exact band ``band``, decided exactly against the
    stored boundary loops (``AngularLoop.classify`` on the stored chart, certified for each point of the box;
    the same combination of outer loop and holes as ``contains_uv``). A loop that has the query ``curve`` itself
    as a span holds the exact station on its boundary (distance 0, inside every band): Boundary without a walk.
    Raises when a loop is not decided. ``tolerance``: the requested tolerance (default ``band``), at which every
    loop must be closed (docs/PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md, C1-C3): the walk decides its closure there,
    and the curve-identity shortcut, which builds no walk, still requires its loop's both_sine folds (C1). The
    shortcut holds for the AUTHORED curve of a path only (a registered reversed copy is another exact curve, C4)."""
    requested = band if tolerance is None else tolerance

    def state(loop):
        if any(r4_angular_loop._authored(chart, path)[0] is curve for path in loop):
            _require_main_folds(domain, loop, requested, chart)
            return "Boundary"
        return r4_angular_loop.AngularLoop.bind(chart, loop).classify(uv, band, closure=requested)
    outer = state(domain.boundaries[0])
    if not (outer == "Interior" or (outer == "Boundary" and boundary)):
        return False
    for hole in domain.boundaries[1:]:
        inner = state(hole)
        if inner == "Interior" or (inner == "Boundary" and not boundary):
            return False
    return True


def _main_station_answer(domain, curve, parameter, tolerance, boundary):
    """Main's membership answer for the query station of ``curve`` at ``parameter`` once it is proved, else
    ``None`` (the caller's refusal stands); runs on main's route for ``domain`` (the contexts-off fallback).

    G23 (decision 122): main's answer (``contains_uv`` of its float chart point, float ray parity) is returned
    unchanged (main-identical) only when it equals the EXACT decision of the exact station (the curve's stored
    binary64 data read as rationals) against the exact stored boundary geometry: the station's chart box and its
    exact radial distance from the face's surface plus the proved distance of the PUBLISHED point from the exact
    station (G25: ``e``, ``_exact_station``; at most the tolerance, so the published point, e.g. an isolated contact,
    is within the tolerance of the face's surface) are classified by the stored-chart loop walk at
    ``tolerance -+ e`` (``_exact_station_membership``), which must agree. Agreement of main's float answer at nearby tolerances proves nothing (its own rounding can move a ray
    crossing across the station), so it is not used. No rounding allowance appears: a query curve off the face's
    surface, a station whose float chart point rounds across a boundary, and a station main misclassifies are
    refused. A CylinderIntersectionCurve query must also have the face's own Cylinder as an identical carrier
    with the identity transform (G14). Documented fail-closed limits: curve types without an exact station on
    the stored chart, and boundary loops the stored-chart walk does not bind (CylinderIntersectionCurve spans,
    decision 26) or decide, unless the query curve is itself a span of that loop."""
    from .exact_predicates import _BudgetExhausted, exact
    if type(domain.support) not in (Cylinder, Cone):
        return None
    try:
        if type(curve) is CylinderIntersectionCurve and not _carrier_identical(domain, curve):
            return None
        bound, station = exact(tolerance), exact(parameter)
        if bound < 0 or not 0 <= station <= 1:
            return None
        chart, uv, radial = _exact_station(domain, curve, parameter)
        if radial > bound:
            return None
        verdict = _exact_station_membership(domain, chart, uv, bound-radial, boundary, curve, bound)
        if radial and _exact_station_membership(domain, chart, uv, bound+radial, boundary, curve, bound) != verdict:
            return None
        answer = domain.contains_uv(domain.uv(curve, parameter), tolerance, boundary=boundary)   # main's route
    except (_BudgetExhausted, *_ADMISSION_ERRORS, AttributeError, GeometryError):
        return None
    return answer if answer == verdict else None


def _bindable_spans_state(domain, loop, uv, tolerance):
    """G26: the chart point ``uv`` (read as rationals) against every span of ``loop`` the stored-chart walk binds
    (all but its CylinderIntersectionCurve spans, which G27 decides by ``_cic_span_state``): ``"Boundary"`` when one of them is proved within the walk's
    boundary band (``tolerance`` less the station error), ``"Clear"`` when every one is proved beyond its clearance
    band (``tolerance`` plus the station error), else ``None`` (undecided: the caller refuses). Each span is
    bisected as ``AngularLoop._classify`` walks it (the same enclosures, ``_clear`` and ``_on_boundary``, the same
    witness rule and depth), without the loop's polygon or closure, which need every span.

    G28: "Clear" alone does not decide membership: main's horizontal-ray parity crosses the
    CylinderIntersectionCurve spans by float roots, which can miss or add a crossing (a ray through a span's
    tangent end). So a clear point is classified exactly: every span (the bound ones as ``AngularLoop._classify``
    walks them, the CylinderIntersectionCurve ones by ``_cic_span_state``) is cut into pieces whose chart box,
    with both end boxes, does not hold the point, and the connectors between consecutive spans likewise; the point
    is then on the same side of the loop as of the polygon of the end boxes' midpoints (each chord is homotopic to
    its piece in a box that avoids the point), decided by ``point_in_polygon``: ``"Interior"``/``"Exterior"``.
    A full-turn chart (seam copies) or an undecided polygon side returns ``None`` (fail-closed limit)."""
    from dataclasses import replace as _replace
    from .exact_predicates import Canonical, _BudgetExhausted, exact
    from .line_ranges import LineRange
    from .r4_published_span import stored_geometry
    loops = r4_angular_loop
    chart = domain._stored_angular_chart()
    error = loops._metric_error(chart.support)
    if error >= 1:
        return None
    engine = Canonical(1)
    scale = engine.sqrt(1+error).hi
    if abs(chart.sweep) >= exact(math.tau):
        return None                                     # G28: seam copies (full turn), no single polygon
    spans, branches, order = [], [], []
    for path in loop:
        # Design C4 / section 11: every path is decided on its authored curve (a reversed copy reads it backwards).
        authored, reverse = loops._authored(chart, path)
        if type(path.curve) is CylinderIntersectionCurve:
            branches.append((authored, reverse))
            order.append(("branch", len(branches)-1))
            continue
        order.append(("span", len(spans)))
        if type(path.curve) in (LinePath, LineRange, BezierPath, EllipticArc):
            stored_geometry(path.curve)                 # binary64 storage, as the bind requires
        span = loops._Span.bind(chart, authored)
        if authored is not path.curve:
            copy = _replace(loops._Span.bind(chart, path.curve), scale=scale).with_widths(engine)
            span = _replace(span, reverse=reverse, alias_span=copy)
        spans.append(_replace(span, scale=scale).with_widths(engine))
    walk = loops.AngularLoop(chart, tuple(spans), error)
    station = loops._station_error()
    band, outer = exact(tolerance)-station, exact(tolerance)+station
    if band < 0:
        return None
    query = tuple(engine.box(exact(value)) for value in uv)
    point_q = tuple(exact(value) for value in uv)
    target = loops._local_patch(engine, chart, query)
    undecided = False

    def excluded(*boxes):
        hull = loops._hull(*boxes)
        return not all(hull[i].lo <= point_q[i] <= hull[i].hi for i in range(2))
    pieces = {}
    for index, (curve, reverse) in enumerate(branches):
        # G27: the CylinderIntersectionCurve spans themselves, by their published points (``_cic_span_state``), on
        # the authored curve; a reversed path's piece runs backwards.
        state = _cic_span_state(chart, curve, target, band, outer, point_q)
        if state == "Boundary":
            return "Boundary"
        if state is None:
            undecided = True
        else:
            first, vertices, last = state[1]
            pieces[("branch", index)] = (last, vertices[::-1], first) if reverse else state[1]
    for position, span in enumerate(spans):
        engine = loops._renewed(engine)
        ((first, first_error), _), ((last, last_error), _) = walk._span_ends(engine, spans, position)
        if any(walk._on_boundary(engine, query, target, end, band, end_error)
               for end, end_error in ((first, first_error), (last, last_error))):
            return "Boundary"
        todo, visited = [(Fraction(0), Fraction(1), first, last, 0)], 0
        vertices = [tuple(loops._midpoint(b) for b in first)]
        while todo:
            visited += 1
            if visited > 4096:
                undecided = True
                break
            if engine.operations > loops._RENEW_OPERATIONS:
                engine = Canonical(engine.level)
            lower, upper, left, right, depth = todo.pop()
            try:
                box, _error, rho, extra = span.uv_rho(engine, engine.box(lower, upper), radial=False)
                if (walk._clear(engine, query, loops._hull(box, left, right), outer, extra, radii=rho)
                        and excluded(box, left, right)):
                    vertices.append(tuple(loops._midpoint(b) for b in right))
                    continue
            except _BudgetExhausted:
                pass
            middle = (lower+upper)/2
            point, point_error, point_rho, point_extra = span.uv_rho(engine, engine.box(middle))
            if span.witnessed(middle):
                if walk._on_boundary(engine, query, target, point, band, point_error):
                    return "Boundary"
                if not walk._clear(engine, query, point, outer,
                                   point_error if point_rho is None else point_extra, radii=point_rho):
                    undecided = True        # a published point neither within the band nor clear of it
                    break
            if depth == 54:
                undecided = True
                break
            todo.append((middle, upper, point, right, depth+1))
            todo.append((lower, middle, left, point, depth+1))
        pieces[("span", position)] = (first, vertices, last)
    if undecided:
        return None
    # G28: the exact side of the clear point (connectors between consecutive spans must avoid it too).
    from .exact_predicates import Outcome, point_in_polygon
    chain = [pieces[key] for key in order]
    polygon = []
    for index, (start_box, vertices, end_box) in enumerate(chain):
        if not excluded(end_box, chain[(index+1) % len(chain)][0]):
            return None
        polygon.extend(vertices)
    verdict = point_in_polygon(point_q, polygon)
    if verdict is Outcome.EQUAL:
        return None
    return "Interior" if verdict is Outcome.ABOVE else "Exterior"


def _main_loop_answer(domain, loop, uv, tolerance, boundary):
    """G25: main's float ray answer for the chart point ``uv`` against ``loop`` once it equals the exact decision of
    that point (``uv`` read as rationals) by the stored-chart loop walk (``AngularLoop.classify``: the exact nearest
    boundary distance against the exact tolerance), else ``None`` (the default route's refusal stands). Main tests
    the distance only at its horizontal ray crossings, so a point nearer to a boundary span elsewhere would be
    answered as strict interior. A loop the walk binds but does not decide refuses. A loop the walk cannot bind
    because it has a CylinderIntersectionCurve span (decision 26, no published-output bound): G26 decides the
    point against every OTHER span exactly (``_bindable_spans_state``): a span within the band makes it Boundary
    (main's answer must agree, so a strict-interior True refuses); main's answer is kept only when every such span
    is proved clear of the band. G27: the CylinderIntersectionCurve spans themselves are decided the same way from
    enclosures of their published points (``_cic_span_state``); one not proved clear (nor within the band) refuses.
    G28: clearance does not prove main's float ray parity (a ray through a span's tangent end); a clear point is
    classified exactly (``_bindable_spans_state``: Interior/Exterior by the polygon of span pieces that avoid it)
    and main's answer is kept only when it agrees (fail-closed limit: full-turn charts with such a span)."""
    from .exact_predicates import _BudgetExhausted, exact
    try:
        if exact(tolerance) < 0:
            return None
        try:
            walk = r4_angular_loop.AngularLoop.bind(domain._stored_angular_chart(), loop)
        except _r4_trim.TrimMembershipRefusal as error:
            if error.predicate == "angular_loop_source" and error.reason == _LOOP_SPAN_UNBOUND:
                # Design C1 (M2): the loop's both_sine folds hold at the requested tolerance on this route too (a
                # refusal is caught below: the caller's refusal stands). Its connector closure is a documented limit
                # (no polygon here); so that the limit fails closed, a loop holding a both_sine branch is answered
                # Boundary only.
                _require_main_folds(domain, loop, tolerance)
                state = _bindable_spans_state(domain, loop, uv, tolerance)
                if state is None:
                    return None
                if state != "Boundary" and any(type(path.curve) is CylinderIntersectionCurve
                                               and path.curve.parameterization == "both_sine" for path in loop):
                    return None
                answer = domain._contains_loop_main(loop, uv, tolerance, boundary=boundary)     # main's route
                verdict = state == "Interior" or (state == "Boundary" and boundary)
                return answer if answer == verdict else None
            raise
        state = walk.classify(uv, tolerance)
        verdict = state == "Interior" or (state == "Boundary" and boundary)
        answer = domain._contains_loop_main(loop, uv, tolerance, boundary=boundary)      # main's route
    except (_BudgetExhausted, *_ADMISSION_ERRORS, AttributeError, GeometryError):
        return None
    return answer if answer == verdict else None


def _require_trace_on_face(domain, curve, tolerance, check):
    """G21 (decision 122): a trace that main's route retains on a Cylinder/Cone face must lie on the face's surface
    within the tolerance over its WHOLE parameter interval, proved exactly from its stored data (not sampled):
    Cylinder: LinePath/BezierPath/EllipticArc by the exact radial band proof (``certify_cylinder_support``),
    QuadricIntersectionCurve/BezierQuadricCurve by ``certify_branch_support``, CylinderIntersectionCurve by
    ``_branch_on_carrier`` (identity transform and an identical carrier, then the exact distance of every point of
    every anchored half from that carrier, G23); Cone: ``curve_quadric_roots(...) is None`` (main's whole-curve
    answer, proved). Anything else, or an unproved curve, raises the typed refusal (documented fail-closed limits:
    traces only partly on the face's surface, and curve types without an exact proof). Exceptions escaping the
    caller's ``check`` pass through unchanged. G25: an anchored (``left_square``/``right_square``/``both_sine``)
    QuadricIntersectionCurve/BezierQuadricCurve trace refuses (its second-support identity is no proof)."""
    from .r4_legacy_member_support import certify_branch_support, certify_cylinder_support
    from .exact_predicates import _BudgetExhausted
    support = domain.support
    escaped = []

    def guarded():
        try:
            return check()
        except BaseException as error:
            escaped.append(error)
            raise
    cause = None
    try:
        if (type(curve) in (QuadricIntersectionCurve, BezierQuadricCurve)
                and getattr(curve, "parameterization", "linear") != "linear"):
            # G25: an anchored (fold) chart subtracts its anchor's discriminant, so its halves leave the second
            # support; ``certify_branch_support`` takes that support's identity as a proof (it models the linear
            # radical), so an anchored trace has no exact proof here (fail-closed limit).
            proved = False
        elif type(curve) is CylinderIntersectionCurve:
            proved = _branch_on_carrier(curve, support, tolerance)
        elif type(support) is Cylinder and type(curve) in (LinePath, BezierPath, EllipticArc):
            proved = certify_cylinder_support(curve, support, tolerance, None, guarded) is None
        elif type(support) is Cylinder and type(curve) in (QuadricIntersectionCurve, BezierQuadricCurve):
            proved = certify_branch_support(curve, support, tolerance, None, guarded) is None
        elif type(support) is Cone and type(curve) in (LinePath, BezierPath, EllipticArc, QuadricIntersectionCurve,
                                                        BezierQuadricCurve):
            from .quadric_events import curve_quadric_roots
            proved = curve_quadric_roots(curve, support, tolerance=tolerance,
                                         cancellation_check=lambda: (guarded() or False)) is None
        else:
            proved = False
        # G26: the points a linear chart publishes where its radicand is negative (clamped) are no branch points.
        proved = proved and _clamped_radical_on_face(curve, support, tolerance)
    except (_BudgetExhausted, *_ADMISSION_ERRORS, AttributeError, GeometryError) as error:
        if escaped:
            raise
        proved, cause = False, error
    if not proved and _published_proof_applies(curve, support):
        # G30: a linear trace whose exact-branch certificate refused (G32: transformed or not; e.g. a carrier the
        # certificate does not model) is proved by its PUBLISHED points instead: every point the
        # evaluator publishes at a binary64 parameter is bounded in the face frame (``_clamped_radical_on_face``
        # with the first-support shortcut off: ``positive``/``near``/the evaluator itself on every box).
        try:
            proved = _clamped_radical_on_face(curve, support, tolerance, published=True)
        except (_BudgetExhausted, *_ADMISSION_ERRORS, AttributeError, GeometryError):
            proved = False
    if proved and _published_scale_ok(curve):
        return
    partial = getattr(domain, "_default_partial_trim", None)
    if partial is not None and partial[0] is None:
        raise _r4_trim.TrimMembershipRefusal(domain.face_id, "partial_trim_source", _PARTIAL_SOURCE_MISSING) from cause
    raise _r4_trim.TrimMembershipRefusal(domain.face_id, "main_route_trace",
                                         "retained trace is not proved on the face's surface") from cause


def _published_scale_ok(curve) -> bool:
    """G36/G37: an accepted QuadricIntersectionCurve/BezierQuadricCurve trace is only kept when its evaluator cannot
    overflow: every proof above (exact-branch certificate or published-point bound) reasons about real or relatively
    rounded values, and an intermediate ``inf`` publishes ``inf`` or ``nan`` (e.g. a transform row summing terms near
    ``DBL_MAX``, or a ruling direction sum overflowing before a zero factor). A pure size predicate (it changes no
    bound): the exact absolute sum of each group of stored data the evaluator combines is below ``2^1000`` (and every
    stored double is finite), and the evaluator's published points at ``tau = k/1024`` (array path) and ``0, 1/2, 1``
    (scalar path) are finite.

    G37: the groups are chosen per type, explicitly (no attribute probing, no exception swallowed: an unexpected
    error propagates instead of turning into a refusal or an accept):
    - every QIC/BQC: the three affine rows of its transform (identity included);
    - QuadricIntersectionCurve (first support RuledSupport or EllipticRuledSupport, normalised by the curve): the
      plan's float ruling rows ``p_rows``/``d_rows``, its origin, ``A, B, C`` and the discriminant polynomial;
    - BezierQuadricCurve: the plan's float origin and direction, ``a0`` and the exact ``A, B, C``/discriminant power
      polynomials, and the directrix: BezierRuledSupport ``controls``; PlaneRuledSupport ``base``,
      ``directrix_vector``, ``ruling``, ``t0``, ``length`` and ``relative_controls()``;
    - G38: the first support is dispatched by ``isinstance`` (PlaneRuledSupport, then BezierRuledSupport, the only
      bases the curve admits): a subclass is checked on the data its parent stores, read through the parent's own
      accessors (a subclass overriding them is not modelled beyond that, as in the proof); any other type refuses;
    - G38: every BernsteinForm the BQC evaluator runs (B, C, discriminant and directrix forms and their derivative
      orders): the sums of its binomial-weighted ``forward`` and ``backward`` weights (the Horner partial sums are
      bounded by them, ratio at most 1), so a high-degree directrix whose weights overflow refuses.
    Other curve types reaching ``_require_trace_on_face`` (LinePath, BezierPath, EllipticArc,
    CylinderIntersectionCurve) are outside this guard and pass unchanged (their own exact certificates). Fail-closed
    limit: a trace finite at those stations whose root ``s`` alone overflows between them relies on the
    published-point proof's own size guard where that proof ran."""
    from .branch_algebra import BezierRuledSupport
    from .plane_ruled import PlaneRuledSupport
    if isinstance(curve, (QuadricIntersectionCurve, BezierQuadricCurve)) and type(curve) not in (
            QuadricIntersectionCurve, BezierQuadricCurve):
        return False            # G39: a curve subclass is uncertified by the exact-type dispatch; fail closed here too
    if type(curve) not in (QuadricIntersectionCurve, BezierQuadricCurve):
        return True
    limit = Fraction(2**1000)

    def values_of(value):
        if isinstance(value, (int, float, Fraction, np.floating, np.integer)):
            return [value]
        found = []
        for item in value:
            found.extend(values_of(item))
        return found

    def small(group):
        total = Fraction(0)
        for value in values_of(group):
            if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
                return False
            total += abs(Fraction(value))
        return total < limit

    if type(curve) is BezierQuadricCurve and not isinstance(curve.first, (PlaneRuledSupport, BezierRuledSupport)):
        return False            # G38: an unknown base type refuses before any of its data is read
    plan = curve.plan()
    fs = plan.floats()
    groups = [list(row) for row in curve.transform[:3]]
    if type(curve) is QuadricIntersectionCurve:
        groups.extend([fs.p_rows, fs.d_rows, fs.origin, *fs.abc[0], fs.disc[0]])
    else:
        groups.extend([fs.origin_tuple, fs.direction_tuple, [fs.a0], plan.A, plan.B, plan.C, plan.disc])
        first = curve.first
        # G38: subclasses are checked on the data their parent class stores (read through the parent's own
        # accessors, as the proof reads it); an unknown base type refuses
        if isinstance(first, PlaneRuledSupport):
            groups.extend([first.base, first.directrix_vector, first.ruling, [first.t0, first.length],
                           PlaneRuledSupport.relative_controls(first)])
        elif isinstance(first, BezierRuledSupport):
            groups.append(first.controls)
        else:
            return False
        # G38: the evaluator's Bernstein forms run a Horner recurrence on BINOMIAL-weighted coefficients with a ratio
        # of at most 1 before rescaling, so every partial sum is bounded by the sum of the stored weights of the side
        # it uses (``forward``/``backward``); each such sum (B, C, discriminant and directrix forms, every derivative
        # order) must be below ``2^1000`` (a high-degree directrix overflows there although its coordinates are small)
        for forms in (fs.B_forms, fs.C_forms, fs.D_forms, *fs.P_forms):
            for form in forms:
                groups.extend([form.forward, form.backward])
    if not all(small(group) for group in groups):
        return False
    with np.errstate(all="ignore"):
        points = [np.asarray(curve.evaluate(np.arange(1025)/1024.0), dtype=float)]
        points.extend(np.asarray(curve.evaluate(t), dtype=float) for t in (0.0, 0.5, 1.0))
    return all(bool(np.isfinite(point).all()) for point in points)


_PARTIAL_SOURCE_MISSING = "partial material loop lacks an admitted source certificate"
_LOOP_SPAN_UNBOUND = "CylinderIntersectionCurve span has no published-output bound"


# Domain of the T2-0 vertex-junction rule (contract decision, 2026-10-29).
#
# MaterialDomain.contains_loop (and its exact replicas) count a ray crossing at a boundary vertex that
# no start root owns (_unowned_junction_crossing). That rule is certified only in a narrow domain; in
# every other case contains_loop is the parent rule (2608332) bit for bit, with no new refusal:
#   (a) the loop's curves are LinePath or EllipticArc;
#   (b) the support is a Plane whose chart [u v] has condition number sigma_max / sigma_min <= 16, i.e.
#       |u|^2 + |v|^2 <= (16 + 1/16) |u x v| (sin(u, v) >= 1/8.03, |u| / |v| within [1/16, 16]), with
#       max |u_i|, max |v_i| in [2^-128, 2^128] (no overflow or underflow in the test or the chart); or a
#       Cylinder whose loop is seam-free (_cylinder_loop_admitted: every curve keeps half the radius from
#       the axis, every curve's angle path stays a margin away from the chart's cut and does not wrap,
#       and the full-turn endpoint period shift of MaterialDomain.uv is inert); and the scale (support
#       origin, curve coordinates, parametric speeds and angular phases, the Cylinder's angle arithmetic;
#       exact bounds for lines and arcs) satisfies scale * K * eps <= tol / M with K = 128, M = 16:
#       scale <= tol / (2048 eps), 2199 for tol = 1e-9 (tripod: largest scale 105, 20.9x inside), tol in [2^-128, 2^64];
#   (c) for the query: finite chart coordinates whose world reach (|u| |u_vector| + ..., on a Cylinder
#       |v| |height|) is at most 2^32 loop scales (so the level offset and root constraints stay finite), on a
#       Cylinder an angle the margin away from the cut, and
#       no curve has two roots in one 8-eps end window and no junction has roots strictly inside both its
#       8-eps windows (an apex/spike) (_window_roots_ambiguous).
# Why: roots within 128 eps of an in-band end are snapped and roots within 8 eps of an end are junction
# roots; a window of w eps moves a crossing by w eps times the parametric speed. Under (b) the widest
# window moves it by at most tol / 16 and chart rounding (a few eps times the condition number times the
# scale) stays below tol / 32, so a window root lies at an in-band vertex and the rule's crossing location
# is exact to the tolerance. Inside the domain the rule therefore keeps the parent's ray-crossing and
# containment semantics, and corrects them only where the parent loses a vertex crossing; it does NOT
# promise Euclidean tolerance-band membership: the boundary test (boundary=True) is the parent's
# ray-based one (review R7 P3, a known policy pinned in the tests). Clause (c) is decided by one predicate,
# MaterialDomain._junction_rule_applies_to, on every route (float, exact straight, exact curved, the
# arrangement's hole-owner test), so a query outside the reach takes the parent path on all of them. Outside (b) the reviews found wrong answers of the rule (L = 1e8, a sampled
# Bezier scale, an ill-conditioned chart, a seam-period mix, a 1e12 arc phase, an overflowing chart
# test); the parent rule's own limits there are kept and documented (tests/test_material_domain_vertex_ray.py,
# KNOWN LIMITS). The closure audit (every quantity feeding a decision and its bound) is
# redesign/T20-DOMAIN-AUDIT.md in the T2-0 work folder.
_FLOAT_RAY_BAND = 128
_FLOAT_RAY_MARGIN = 16
_CHART_CONDITION = 16
_MAGNITUDE_RANGE = (2.**-128, 2.**128)       # chart vectors, Cylinder radius and height
_TOLERANCE_RANGE = (2.**-128, 2.**64)
_QUERY_REACH = 2.**32                        # a query coordinate may lie this many loop scales from the origin
_ADMISSION_ERRORS = (ArithmeticError, ValueError, TypeError)     # any of these in the admission: outside the domain


def float_ray_scale_trusted(scale, tolerance) -> bool:
    """Whether ``scale`` is inside the junction rule's scale bound at this world tolerance (False on NaN)."""
    try:
        tolerance = float(tolerance)
        return bool(_TOLERANCE_RANGE[0] <= tolerance <= _TOLERANCE_RANGE[1]
                    and float(scale) * (_FLOAT_RAY_BAND * _FLOAT_RAY_MARGIN * _EPS) <= tolerance)
    except _ADMISSION_ERRORS:
        return False        # unrepresentable in a float: outside the domain, never an error (review R6 P2-1)


def _in_magnitude_range(value) -> bool:
    return _MAGNITUDE_RANGE[0] <= value <= _MAGNITUDE_RANGE[1]      # False on NaN and inf


def _plane_chart_conditioned(u_vector, v_vector) -> bool:
    """Whether the Plane chart [u v] has condition number <= _CHART_CONDITION (False on NaN or inf).

    The largest components of u and v must lie in [2^-128, 2^128]: then |u|^2 + |v|^2 and u x v neither
    overflow nor lose relative accuracy to underflow (review R5: an unscaled 1e100 chart overflowed the
    norm to inf and passed), and the test's own rounding (a few eps, relative) is immaterial to the bound.
    """
    u, v = np.asarray(u_vector, dtype=float), np.asarray(v_vector, dtype=float)
    if not (_in_magnitude_range(float(np.max(np.abs(u)))) and _in_magnitude_range(float(np.max(np.abs(v))))):
        return False
    bound = _CHART_CONDITION + 1 / _CHART_CONDITION        # kappa + 1/kappa = (|u|^2 + |v|^2) / |u x v|
    return float(u @ u + v @ v) <= bound * float(np.linalg.norm(np.cross(u, v)))


def _curve_float_scale(curve) -> float:
    """Bound on a line's or elliptic arc's coordinates, parametric speed and phase error; inf otherwise.

    A line: its largest absolute coordinate and its length. An arc ``c + u cos(s + w t) + v sin(s + w t)``
    with ``rho = |u| + |v|``: ``max|c| + rho`` bounds its coordinates and ``rho |w|`` its speed (the window
    term, weight K). Its phase ``s + w t`` is rounded by eps (|s| + |w|), its cos/sin by eps, and its
    trigonometric roots are mapped into the sweep with an error of a few eps (pi + |s| + |w|): together at
    most 4 eps rho (4 + |s| + |w|) in world units, a rounding term, so ``rho (4 + |s| + |w|) / 8`` keeps it
    below 32 eps scale <= tol / 64, inside the rounding budget (review R5: a start angle of 1e12 moved the
    arc by 1e-4 at scale 4).
    """
    if type(curve) is LinePath:
        start, end = [float(v) for v in curve.start], [float(v) for v in curve.end]
        return max(*map(abs, start), *map(abs, end), math.dist(start, end))
    if type(curve) is EllipticArc:
        radius = (math.hypot(*(float(v) for v in curve.u_vector))
                  + math.hypot(*(float(v) for v in curve.v_vector)))   # bounds |u cos + v sin| and its rate
        sweep = abs(float(curve.sweep_angle))
        phase = 4. + abs(float(curve.start_angle)) + sweep
        return max(max(abs(float(v)) for v in curve.center) + radius, sweep * radius, phase * radius / 8.)
    return math.inf


def _cylinder_frame_admitted(support) -> bool:
    """A Cylinder's radius, height and sweep in range and its frame orthonormal to 64 eps (False on NaN)."""
    sweep = abs(float(support.sweep_angle))
    if not (_in_magnitude_range(float(support.radius)) and _in_magnitude_range(abs(float(support.height)))
            and 2.**-64 <= sweep <= math.tau and math.isfinite(float(support.start_angle))):
        return False
    axis, radial = np.asarray(support.axis, dtype=float), np.asarray(support.radial_direction, dtype=float)
    circumferential = np.asarray(support.circumferential_direction, dtype=float)
    limit = 64 * _EPS
    return bool(abs(float(axis @ axis) - 1) <= limit and abs(float(radial @ radial) - 1) <= limit
                and abs(float(axis @ radial)) <= limit
                and float(np.max(np.abs(circumferential - np.cross(axis, radial)))) <= limit)


def _cylinder_angle_scale(support) -> float:
    """World effect bound of a Cylinder's angle arithmetic: ``R (4 + |start| + |sweep|)``.

    ``_angle_on_sweep`` rounds ``angle - start`` and its reduction by eps (pi + |start|) and snaps angles
    within 64 eps max(1, |angle|, |start|, |sweep|) of the start; an angle error delta moves a chart point by
    R delta in world units (``world_delta``).
    """
    return float(support.radius) * (4. + abs(float(support.start_angle)) + abs(float(support.sweep_angle)))


def _cylinder_cut_margin(support, scale) -> float:
    """The angular margin to the chart's cut, in chart u units, for a seam-free loop of this scale.

    The angle of a point at least R/2 from the axis is computed with an error of at most
    K eps (4 + |start| + |sweep| + 2 scale / R) (coordinate rounding over the radial distance, plus the
    angle arithmetic of ``_cylinder_angle_scale``); the margin is M times that, as the scale bound.
    """
    radius, sweep = float(support.radius), abs(float(support.sweep_angle))
    error = _FLOAT_RAY_BAND * _EPS * (4. + abs(float(support.start_angle)) + sweep + 2. * float(scale) / radius)
    return _FLOAT_RAY_MARGIN * error / sweep


def _cylinder_chart_window(support, margin):
    """The u interval of the Cylinder's chart that keeps ``margin`` from its cut.

    ``_angle_on_sweep`` cuts the circle at ``start + sweep / 2 + pi`` (for a full turn: at the start), so
    every chart value lies in [1/2 - pi / |sweep|, 1/2 + pi / |sweep|].
    """
    half = math.pi / abs(float(support.sweep_angle))
    return .5 - half + margin, .5 + half - margin


def _cylinder_loop_admitted(support, loop, scale, face_id=-1) -> bool:
    """Whether ``loop`` (lines and elliptic arcs) is seam-free on the Cylinder ``support`` (review R5).

    MaterialDomain.uv picks each point's angle period per curve: a loop that touches the chart's cut, or a
    curve that crosses it, mixes periods and the ray test is wrong (on the parent as well). Admitted only
    when, with ``margin`` = _cylinder_cut_margin:
    - every curve keeps at least R/2 from the axis (lines: max end distance minus projected length; arcs:
      the projected ellipse contains the axis with its inscribed-circle bound minus the centre's offset),
      so its angle is well conditioned and, for an arc, monotone along it;
    - the chart u of both ends and the middle (as MaterialDomain.uv evaluates them) lies in the cut-free
      window; a line's ends are less than pi - margin apart (its angle path, shorter than pi, is then the
      direct one); an arc's u advances by at least the margin in its own direction (its monotone path,
      shorter than a full turn, is then the direct one), so no point of the loop is near the cut;
    - for a full-turn chart, every end is within half a period minus the margin of the curve's middle, so
      the endpoint period shift of MaterialDomain.uv is zero.
    """
    origin = np.asarray(support.origin, dtype=float)
    axis = np.asarray(support.axis, dtype=float)
    radius, sweep = float(support.radius), float(support.sweep_angle)
    margin = _cylinder_cut_margin(support, scale)
    low, high = _cylinder_chart_window(support, margin)
    full = abs(abs(sweep) - math.tau) <= 1e-12                       # as MaterialDomain.uv
    half_period = .5 * math.tau / abs(sweep) - margin

    def perpendicular(vector):
        return vector - float(vector @ axis) * axis

    from .exact_predicates import exact
    from .r4_angular_loop import station_uv
    from .r4_default_ordering import StoredChart

    chart = StoredChart.bind(face_id, support)
    undecided = []

    def at_most(box, bound):
        """True/False when every/no value of ``box`` is <= ``bound`` (a float or Fraction); None if undecided."""
        bound = exact(bound)
        return True if box.hi <= bound else (False if box.lo > bound else None)

    def difference(first, second):
        from .exact_predicates import Box
        return Box(first.lo-second.hi, first.hi-second.lo)

    def magnitude(box):
        from .exact_predicates import Box
        return Box(0 if box.lo <= 0 <= box.hi else min(abs(box.lo), abs(box.hi)), max(abs(box.lo), abs(box.hi)))

    def verdict(value):
        """False ends the admission now; None is a comparison the exact chart does not decide."""
        if value is None:
            undecided.append(value)
        return value is not False

    # The chart u of the stations are the stored chart's exact boxes (certified lift), not the float
    # ``local_uv`` whose angle snaps within 64 eps: an undecided comparison is a typed refusal, never a silent
    # "not admitted".
    for path in loop:
        # Design section 13 (F1): a reversed path is admitted on its authored curve, read backwards (its stations at
        # the exact parameters 1, 1/2, 0, its direction reversed).
        curve, reverse = authored_reading(path.curve)
        us = [station_uv(chart, curve, t)[0] for t in ((1., .5, 0.) if reverse else (0., .5, 1.))]
        inside = []
        for box in us:
            top, bottom = at_most(box, high), at_most(type(box)(-box.hi, -box.lo), -exact(low))
            if top is False or bottom is False:
                inside.append(False)
            elif top is None or bottom is None:
                inside.append(None)
            else:
                inside.append(True)
        if not all(verdict(value) for value in inside):
            return False
        if full:
            near = [at_most(magnitude(difference(us[1], us[i])), half_period) for i in (0, 2)]
            if not all(verdict(value) for value in near):
                return False
        if type(curve) is LinePath:
            start = perpendicular(np.asarray(curve.start, dtype=float) - origin)
            end = perpendicular(np.asarray(curve.end, dtype=float) - origin)
            reach = max(float(np.linalg.norm(start)), float(np.linalg.norm(end))) - float(np.linalg.norm(end - start))
            if not reach >= .5 * radius:
                return False
            span = at_most(magnitude(difference(us[2], us[0])), exact(math.pi - margin * abs(sweep)) / exact(abs(sweep)))
            if not verdict(span):
                return False
        else:                                                         # EllipticArc (clause (a))
            centre = perpendicular(np.asarray(curve.center, dtype=float) - origin)
            u_vector = perpendicular(np.asarray(curve.u_vector, dtype=float))
            v_vector = perpendicular(np.asarray(curve.v_vector, dtype=float))
            normal = float(np.cross(u_vector, v_vector) @ axis)
            spread = math.sqrt(float(u_vector @ u_vector + v_vector @ v_vector))
            if not (spread > 0 and abs(normal) / spread - float(np.linalg.norm(centre)) >= .5 * radius):
                return False
            direction = math.copysign(1., normal) * math.copysign(1., float(curve.sweep_angle)) * math.copysign(1., sweep)
            if reverse:
                direction = -direction
            advance = difference(us[2], us[0])
            if direction < 0:
                advance = type(advance)(-advance.hi, -advance.lo)
            bound = exact(margin)
            if not verdict(True if advance.lo >= bound else (False if advance.hi < bound else None)):
                return False
    if undecided:
        from .r4_trim_membership import TrimMembershipRefusal
        raise TrimMembershipRefusal(face_id, "cylinder_loop_admission",
                                    "a seam-free window comparison is not decided by the exact station chart")
    return True


@dataclass(frozen=True, slots=True)
class ArrangementPath:
    curve: object
    source_edge: int | None = None
    owners: tuple[int, ...] = ()
    decomposition: bool = False
    member_ids: tuple[int, ...] = ()
    event: object | None = field(default=None, kw_only=True, hash=False, compare=False, repr=False,
                                 metadata={"definition": False})


@dataclass(frozen=True, slots=True)
class SourceStationPath(ArrangementPath):
    identity_curve: object = field(kw_only=True,repr=False,compare=False,metadata={"definition":False})
    endpoint_stations: tuple = field(kw_only=True)
    parameter_source: object = field(kw_only=True,default=None)
    cap_source: object = field(kw_only=True,default=None)


@dataclass(frozen=True, slots=True)
class ArrangementPoint:
    position: tuple[float, float, float]
    member_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ArrangementCell:
    outer: tuple[tuple[int, bool], ...]
    holes: tuple[tuple[tuple[int, bool], ...], ...] = ()


@dataclass(frozen=True, slots=True)
class MaterialArrangement:
    face_id: int
    paths: tuple[ArrangementPath, ...]
    cells: tuple[ArrangementCell, ...]
    area: float
    world_tolerance: float = 1e-9
    native_area_tolerance: float = 1e-12
    support: object = None
    orientation: int = 1                # -1 when the stored face loop runs clockwise in the support chart
    certified: bool = False             # cells decided on a closed planar embedding (T-b/D8 E2/E3)


class StoredPatchOf(int):
    """A face id that asks ``MaterialDomain.from_model`` for the stored patch, also of a face that goes on past it."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class MaterialDomain:
    face_id: int
    support: Plane | Cylinder | Cone | ExtrudedSurface | NurbsSurface
    boundaries: tuple[tuple[ArrangementPath, ...], ...]
    _r4_binding: tuple[_r4_trim.CylinderTrim | _r4_trim.ConeTrim, tuple, _r4_order.CylinderOrdering | None] | None = field(
        default=None, kw_only=True, hash=False, compare=False, repr=False, metadata={"definition": False})
    _default_partial_trim: tuple | None = field(
        default=None, kw_only=True, hash=False, compare=False, repr=False, metadata={"definition": False})
    # Reversals ``from_model`` made (docs/PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md, C4): ``(alias, authored)`` for each
    # reversed use (``alias = authored.subcurve(1., 0.)``). The provenance is on the curve (``reversal_of``, section
    # 13); this record gates the probe station and the arrangement's alias rule as before.
    _reversals: tuple | None = field(
        default=None, kw_only=True, hash=False, compare=False, repr=False, metadata={"definition": False})
    _angular_chart_cache: _r4_default_order.StoredChart | None = field(
        default=None, init=False, hash=False, compare=False, repr=False, metadata={"definition": False})
    # Instance-lifetime reuse of the support's exact chart (see _exact_chart).
    _exact_chart_cache: tuple | None = field(default=None, init=False, hash=False,
                                             compare=False, repr=False, metadata={"definition": False})
    _exact_boundary_cache: tuple | None = field(default=None, init=False, hash=False,
                                                compare=False, repr=False, metadata={"definition": False})
    # Instance-lifetime reuse of the junction rule's scale per boundary loop (_float_ray_scale).
    _float_scale_cache: tuple | None = field(default=None, init=False, hash=False,
                                             compare=False, repr=False, metadata={"definition": False})
    # The model's one-proof slot (``[None]`` or ``[proof]``) of a freshly built full-turn Cylinder domain whose
    # elliptic boundary the model does not keep a domain for (``GeometryModel._material_domain``): the setup of its
    # first angular walk is kept there for the next fresh domain (``r4_angular_loop._SetupProof``). Not a stored
    # domain and never part of the domain's definition: ``replace`` starts empty.
    _angular_setup_proof: list | None = field(default=None, init=False, hash=False, compare=False, repr=False,
                                              metadata={"definition": False})

    def _junction_rule_applies(self, loop, tolerance) -> bool:
        """Whether the T2-0 junction rule applies to ``loop`` (clauses (a) and (b) of its domain).

        Otherwise ``contains_loop`` is the parent rule for this loop. Clause (c) is per query.
        """
        return float_ray_scale_trusted(self._float_ray_scale(loop), tolerance)

    def _junction_rule_applies_to(self, loop, uv, tolerance) -> bool:
        """The rule's full domain for one query: the loop clauses (a), (b) and the query clause (c).

        Every route (float, exact straight, exact curved, the arrangement's hole-owner test) asks this
        one predicate, so a query outside the reach takes the parent path on all of them (review R7 P2).
        Any conversion error is outside the domain.
        """
        try:
            scale = self._float_ray_scale(loop)
            return float_ray_scale_trusted(scale, tolerance) and self._junction_query_admitted(uv, scale)
        except _ADMISSION_ERRORS:
            return False

    def _float_ray_scale(self, loop) -> float:
        """The scale of ``float_ray_scale_trusted`` for ``loop`` on this support (T2-0 contract).

        inf when clause (a) or the support part of clause (b) fails: a curve other than a LinePath or
        EllipticArc, a support other than a conditioned Plane or a Cylinder, or a Cylinder loop that is
        not seam-free. Cached only for this domain's own boundary loops when every input is immutable
        (``_float_ray_scale_cacheable``, as ``_prepared_exact_boundary``); otherwise measured on each call.
        """
        cacheable = self._float_ray_scale_cacheable(loop)
        index = next((i for i, item in enumerate(self.boundaries) if item is loop), None) if cacheable else None
        cache = self._float_scale_cache
        if index is not None and cache is not None and cache[0] is self.support and cache[1] is self.boundaries:
            scale = cache[2][index]
            if scale is not None:
                return scale
        scale = self._measure_float_ray_scale(loop)
        if index is not None:
            if cache is None or cache[0] is not self.support or cache[1] is not self.boundaries:
                cache = (self.support, self.boundaries, [None] * len(self.boundaries))
                object.__setattr__(self, "_float_scale_cache", cache)
            cache[2][index] = scale
        return scale

    def _float_ray_scale_cacheable(self, loop) -> bool:
        """Whether the scale of ``loop`` can be reused: every input it is measured from is immutable.

        Checked on every call, like ``_prepared_exact_boundary`` (review R5: a LinePath built on lists
        kept a stale scale after the lists were changed). Frozen records with tuple payloads of scalars
        and read-only support arrays cannot change; anything else is measured again. (A Cylinder's
        private derived ``_circumferential`` is never handed out: ``circumferential_direction`` copies.)
        """
        support = self.support
        if type(support) is Plane:
            arrays = (support.origin, support.u_vector, support.v_vector)
        elif type(support) is Cylinder:
            arrays = (support.origin, support.axis, support.radial_direction)
        else:
            return False
        if (type(self) is not MaterialDomain or type(self.boundaries) is not tuple or type(loop) is not tuple
                or any(type(array) is not np.ndarray or array.flags.writeable for array in arrays)):
            return False
        scalars = (float, int, np.float64, Fraction)
        for path in loop:
            if type(path) is not ArrangementPath:
                return False
            curve = path.curve
            if type(curve) is LinePath:
                if not (type(curve.start) is tuple and type(curve.end) is tuple
                        and all(type(value) in scalars for value in (*curve.start, *curve.end))):
                    return False
            elif type(curve) is EllipticArc:
                if not all(type(vector) is tuple and all(type(value) is float for value in vector)
                           for vector in (curve.center, curve.u_vector, curve.v_vector)):
                    return False
            else:
                return False
        return True

    def _measure_float_ray_scale(self, loop) -> float:
        """The loop's scale, inf outside the domain; any conversion, overflow or arithmetic error in the
        measurement (exact coordinates beyond float range, ...) also means outside, never an exception, except the typed
        R4 refusals (TrimMembershipRefusal, AngularPatchRefusal): an undecided exact chart is not 'outside'."""
        try:
            with np.errstate(all="ignore"):
                scale = self._measure_float_ray_scale_unguarded(loop)
            return scale if scale == scale else math.inf       # NaN: outside
        except _ADMISSION_ERRORS as error:
            if isinstance(error, (_r4_trim.TrimMembershipRefusal, AngularPatchRefusal)):
                raise                                           # an undecided exact chart is a refusal, not 'outside'
            return math.inf

    def _measure_float_ray_scale_unguarded(self, loop) -> float:
        support = self.support
        if type(support) is Plane:
            if not _plane_chart_conditioned(support.u_vector, support.v_vector):
                return math.inf
            extra = 0.
        elif type(support) is Cylinder:
            if not _cylinder_frame_admitted(support):
                return math.inf
            extra = _cylinder_angle_scale(support)
        else:
            return math.inf
        scale = max([float(np.max(np.abs(np.asarray(support.origin, dtype=float)))), extra,
                     *(_curve_float_scale(path.curve) for path in loop)])
        if type(support) is Cylinder and math.isfinite(scale) and not _cylinder_loop_admitted(support, loop, scale, self.face_id):
            return math.inf
        return scale

    def _junction_query_admitted(self, uv, scale) -> bool:
        """The query part of clause (c) of the junction rule's domain (before the window-root test).

        Finite chart coordinates; on a Cylinder the query's u lies in the cut-free window of the loop of
        this (finite) scale, so it is on the chart sheet of the seam-free loop: MaterialDomain.uv shifts a
        point of a curve that crosses the cut by a period.
        """
        try:
            with np.errstate(all="ignore"):
                u, v = float(uv[0]), float(uv[1])
                if not (math.isfinite(u) and math.isfinite(v) and math.isfinite(scale)):
                    return False
                support = self.support
                if type(support) is Cylinder:
                    reach = (0., abs(v) * abs(float(support.height)))      # u: the window below
                else:
                    reach = (abs(u) * float(np.max(np.abs(np.asarray(support.u_vector, dtype=float)))),
                             abs(v) * float(np.max(np.abs(np.asarray(support.v_vector, dtype=float)))))
                if not all(item <= _QUERY_REACH * scale for item in reach):
                    return False
                if type(support) is not Cylinder:
                    return True
                low, high = _cylinder_chart_window(support, _cylinder_cut_margin(support, scale))
                return bool(low <= u <= high)
        except _ADMISSION_ERRORS:
            return False

    def _prepared_exact_boundary(self, loop):
        """Lazy exact line data, retained only for this immutable domain's edges."""
        if (type(self) is not MaterialDomain or type(self.support) is not Plane
                or any(vector.flags.writeable for vector in (
                    self.support.origin, self.support.u_vector, self.support.v_vector))
                or type(self.boundaries) is not tuple
                or not any(loop is item for item in self.boundaries)
                or type(loop) is not tuple):
            return None
        # LinePath is frozen, but callers can construct it with mutable payloads.
        # Such records continue to use the uncached exact predicates.
        if not all(type(path) is ArrangementPath and type(path.curve) is LinePath
                   and type(path.curve.start) is tuple and type(path.curve.end) is tuple
                   and len(path.curve.start) == 3 and len(path.curve.end) == 3
                   and all(type(value) in (float, int, np.float64, Fraction)
                           for value in (*path.curve.start, *path.curve.end))
                   for path in loop):
            return None
        cache = self._exact_boundary_cache
        if cache is None or cache[0] is not self.support or cache[1] is not self.boundaries:
            cache = (self.support, self.boundaries, {})
            object.__setattr__(self, "_exact_boundary_cache", cache)
        return cache[2].setdefault(id(loop), {})

    def _exact_chart(self):
        """The support's exact chart, reused across this domain's queries.

        ``ExactPlane.from_plane`` is a pure function of the immutable support
        record, so the first query's chart serves every later query of the
        same domain. The cache is identity-checked: a domain copied with a
        different support (``replace``) never reuses the stale chart, and a
        failed construction is never cached.
        """
        # Only the exact immutable owner record carries the reuse guarantee.
        if type(self.support) is not Plane:
            return ExactPlane.from_plane(self.support)
        cache = self._exact_chart_cache
        if cache is not None and cache[0] is self.support:
            return cache[1]
        chart = ExactPlane.from_plane(self.support)
        object.__setattr__(self, '_exact_chart_cache', (self.support, chart))
        return chart

    @property
    def area_jacobian(self):
        if isinstance(self.support, NurbsSurface):        # upper bound sigma_max^2 (A1e-lite)
            return nurbs_domain.area_jacobian(self)
        if isinstance(self.support, Plane):
            return float(np.linalg.norm(np.cross(self.support.u_vector, self.support.v_vector)))
        if isinstance(self.support, ExtrudedSurface):
            return density_bound(self.support)            # an upper bound: the area element varies along the directrix
        if isinstance(self.support, Cone):
            # Upper bound: the cone's area element grows with its radius.
            slant = math.hypot(self.support.height, self.support.radius_end-self.support.radius_start)
            return abs(max(self.support.radius_start, self.support.radius_end)*self.support.sweep_angle*slant)
        return abs(self.support.radius*self.support.sweep_angle*self.support.height)

    def world_delta(self, delta, v=0., u=0.):
        if isinstance(self.support, NurbsSurface):
            return nurbs_domain.world_delta(self, delta, v, u)
        if isinstance(self.support, Plane):
            return delta[0]*self.support.u_vector+delta[1]*self.support.v_vector
        if isinstance(self.support, ExtrudedSurface):
            return world_metric(self.support, delta, u)   # the two chart directions are not orthogonal: a 3-vector
        if isinstance(self.support, Cone):
            radius = (1-v)*self.support.radius_start+v*self.support.radius_end
            slant = math.hypot(self.support.height, self.support.radius_end-self.support.radius_start)
            return np.asarray((delta[0]*radius*self.support.sweep_angle, delta[1]*slant))
        return np.asarray((delta[0]*self.support.radius*self.support.sweep_angle,
                           delta[1]*self.support.height))

    def world_area_loop(self, loop, tolerance):
        """Signed physical area of a closed loop (positive counterclockwise in the chart).

        A Cylinder or Plane has a constant area element, so this is the native area times
        :attr:`area_jacobian`. A Cone's element ``|sweep|*slant*r(v)`` grows with the
        radius, so ``-integral(F(v) du)`` with ``F`` the antiderivative of ``r`` is used; it
        reads no chart angle, so the seam does not change it, and a loop round the axis is
        not refused here (``area_loop`` and the arrangement refuse it).
        """
        if isinstance(self.support, NurbsSurface):        # oint G dv, G = int J du (A1e-lite)
            return nurbs_domain.world_area_loop(self, loop, tolerance)
        if isinstance(self.support, ExtrudedSurface):
            return self._extruded_world_area(loop, tolerance)
        if not isinstance(self.support, Cone):
            return self.area_loop(loop, tolerance/self.area_jacobian)*self.area_jacobian
        support = self.support
        slant = math.hypot(support.height, support.radius_end-support.radius_start)
        delta_radius = support.radius_end-support.radius_start

        if support.radius_end == 0. and support.radius_start > 0.:
            def antiderivative(v):                        # zero at the tip: the angle jumps there, or runs round it
                return -.5*support.radius_start*(1.-v)*(1.-v)
        else:
            def antiderivative(v):
                return support.radius_start*v+.5*delta_radius*v*v

        scale = abs(support.sweep_angle)*slant

        def integrand(curve, parameters):
            world = curve.evaluate(parameters)
            direction = curve.derivative(parameters)
            offset = world-support.origin
            v = offset @ support.axis/support.height                    # the axial fraction, as Cone.local_uv
            x, y = offset @ support.radial_direction, offset @ support.circumferential_direction
            dx, dy = direction @ support.radial_direction, direction @ support.circumferential_direction
            return -scale*antiderivative(v)*(x*dy-y*dx)/(x*x+y*y)/support.sweep_angle

        return _integrate_loop(loop, lambda curve: 0., integrand, tolerance)

    def _extruded_world_area(self, loop, tolerance):
        """``-integral(v |c'(t) x d| du)``: the area element of an extruded surface depends on ``u`` only."""
        support = self.support

        def integrand(curve, parameters):
            world = curve.evaluate(parameters)
            uv = support.local_uv_many(world)
            rates = chart_rates(support, world, curve.derivative(parameters))
            return -uv[:, 1]*area_density(support, uv[:, 0])*rates[:, 0]

        return _integrate_loop(loop, lambda curve: 0., integrand, tolerance)

    def original_world_area(self, tolerance):
        """Physical area of the stored face: outer loop minus its holes (never a native-area estimate)."""
        return (abs(self.world_area_loop(self.boundaries[0], tolerance))
                - sum(abs(self.world_area_loop(loop, tolerance)) for loop in self.boundaries[1:]))

    def material_world_area(self, arrangement):
        """Physical area of an arrangement's material cells."""
        if not isinstance(self.support, (Cone, ExtrudedSurface, NurbsSurface)):
            return arrangement.area*self.area_jacobian
        tolerance = arrangement.native_area_tolerance*self.area_jacobian*.05
        total = 0.
        for cell in arrangement.cells:
            def loop(chain):
                return tuple(ArrangementPath(arrangement.paths[e].curve if forward
                                             else arrangement.paths[e].curve.subcurve(1., 0.)) for e, forward in chain)
            total += abs(self.world_area_loop(loop(cell.outer), tolerance))
            total -= sum(abs(self.world_area_loop(loop(hole), tolerance)) for hole in cell.holes)
        return total

    def left_probe(self, point, tangent, tolerance):
        normal = np.asarray((-tangent[1], tangent[0]))/np.linalg.norm(tangent)
        return point+normal*(16*tolerance/np.linalg.norm(self.world_delta(normal, float(point[1]), float(point[0]))))

    @classmethod
    def from_model(cls, model, face_id):
        """The face's material; a ``StoredPatchOf`` id keeps a cylinder or cone on its stored patch, for places within it."""
        from .intersections import _qualified_face_plane
        from .entities import EntityRef
        face = model.faces[face_id]
        from .nurbs_intersection_faces import require_not_curve_trimmed
        require_not_curve_trimmed(model, face, "a material region")
        stored, face_id = type(face_id) is StoredPatchOf, int(face_id) if type(face_id) is StoredPatchOf else face_id
        if type(face.surface) in (Cylinder, Cone) and not stored:
            # The outline bounds the material, not the stored patch: past it the face is taken on a patch that holds it.
            # The candidate trim route decides on the outline itself and refuses what the stored patch does not reach.
            from ._covering_patch import covering_view
            from .r4_trim_membership import trim_membership_enabled
            covered = None if trim_membership_enabled() else covering_view(model, face_id, keep=True)
            if covered is not None:
                model = covered
                face = model.faces[face_id]
        from .nurbs_sweep_chart import has_sweep_chart, chart_model
        if has_sweep_chart(face):
            model = chart_model(model, face_id)
            face = model.faces[face_id]
        else:
            from .nurbs_sweep_chart import source_sweep_chart_model
            source_view = source_sweep_chart_model(model, face_id)
            if source_view is not None:
                model = source_view
                face = model.faces[face_id]
        support = face.surface
        if isinstance(support, NurbsSurface):              # the chart of the face's own support (A3b)
            extruded = None
        else:
            extruded = None if isinstance(support, (Cylinder, Cone)) else extruded_support(model, face_id)
        if extruded is not None:
            support = extruded
        elif not isinstance(support, (Cylinder, Cone, NurbsSurface)):
            support = _qualified_face_plane(model, face_id)
            if not isinstance(face.surface, Plane):
                # Prefer the authored boundary frame to arbitrary SVD axes
                # in a symmetric plate. Decomposition seams then follow the
                # existing plate directions and preserve its orientation.
                vertices=[model.vertex_position(model.oriented_start_vertex(use)) for use in face.loop]
                origin=vertices[0]
                first=next(point-origin for point in vertices[1:]
                           if np.linalg.norm(point-origin)>model.tolerance.length)
                for point in reversed(vertices[1:]):
                    second=point-origin
                    cross=np.cross(first,second)
                    if np.linalg.norm(cross)>model.tolerance.area:
                        # An authored quadrilateral's two adjacent directions
                        # provide the full affine frame, including scale/shear.
                        support=Plane(origin,first,second)
                        break
        # A full-turn support has no partial-chart binding below, so the range is checked for every quadric face.
        if type(face.surface) in (Cylinder, Cone):
            _r4_trim.require_supported_input(model, face_id)
        certificate = (_r4_trim.certificate_for(model, face_id, material_holes=True)
                       if _r4_trim.trim_membership_enabled() else None)
        ordering = (_r4_order.bind_ordering(model, face_id, certificate)
                    if type(certificate) in (
                        _r4_trim.CylinderTrim, _r4_trim.OrthogonalCylinderTrim, _r4_trim.RationalChildTrim,
                        _r4_trim.ConeTrim,
                    ) else None)
        boundaries = []
        reversals = []
        # Design C4 on every angular support (owner decision 2026-12-16, Codex gap1 r3 High): partial and full-turn
        # Cylinders and Cones; the routes that read a loop's authored curves exist for these supports only.
        provenance = type(support) in (Cylinder, Cone)
        for loop in (face.loop, *face.holes):
            paths = []
            for use in loop:
                curve = freeze_edge(model, use.edge)
                original_curve=curve
                if not use.forward:
                    if provenance and type(curve) is LinePath:
                        # Design section 11: the exact reversal (stored ends swapped), the authored segment itself;
                        # ``subcurve(1., 0.)`` re-evaluates the start and can move it (Codex gap1 r4 High).
                        curve = LinePath(curve.end, curve.start)
                    else:
                        curve = curve.subcurve(1., 0.)
                    if provenance and type(curve) in (CylinderIntersectionCurve, EllipticArc):
                        reversals.append((curve, original_curve))
                decomposition = "intersection_decomposition_seam" in model.tags_for(
                    EntityRef("edge", use.edge))
                path=ArrangementPath(curve,use.edge,decomposition=decomposition)
                if r3.enabled():
                    from .curves import Arc
                    parameter_source=(None if type(model.edges[use.edge].curve) is Arc else
                                      r3.ParameterSource(original_curve).restrict(
                                          0 if use.forward else 1,1 if use.forward else 0))
                    path=r3.bound_path(path,curve,*(
                        r3.Station.stored(model.vertex_position(v)) for v in
                        (model.oriented_start_vertex(use),model.oriented_end_vertex(use))),parameter_source=parameter_source)
                paths.append(path)
            boundaries.append(tuple(paths))
        boundaries = tuple(boundaries)
        binding = (certificate, boundaries, ordering) if certificate is not None else None
        partial = (None, boundaries) if type(support) in (Cylinder, Cone) and abs(support.sweep_angle) < math.tau else None
        if partial is not None and (face.parameterization is None or face.parameterization is support):
            candidate = certificate
            if not _r4_trim.trim_membership_enabled():
                try:
                    candidate = _r4_trim.certificate_for(model, face_id, material_holes=True)
                except _r4_trim.TrimMembershipRefusal as refusal:
                    if refusal.predicate == "input_range":
                        raise
                    candidate = None
            if isinstance(candidate, (_r4_trim.CylinderTrim, _r4_trim.ConeTrim)):
                partial = candidate, boundaries
            elif not face.holes:
                try:
                    chart = _r4_default_order.StoredChart.bind(face_id, support)
                    starts = tuple(model.oriented_start_vertex(use) for use in face.loop)
                    ends = tuple(model.oriented_end_vertex(use) for use in face.loop)
                    if ends != starts[1:]+starts[:1]:
                        chart.refuse("partial_trim_source", "native corner incidence is open")
                    positions = tuple(model.vertex_position(vertex) for vertex in starts)
                    partial = NativePartialLoop.bind(chart, boundaries[0], positions), boundaries
                except _r4_trim.TrimMembershipRefusal:
                    pass
            if partial[0] is None:
                chart = _r4_default_order.StoredChart.bind(face_id, support)
                try:
                    for loop in (face.loop, *face.holes):
                        if any(model.oriented_end_vertex(a) != model.oriented_start_vertex(b)
                               for a, b in zip(loop, loop[1:]+loop[:1], strict=True)):
                            chart.refuse("angular_loop_closure", "authored boundary does not close by vertex identity")
                    classifiers = tuple(r4_angular_loop.AngularLoop.bind(chart, loop) for loop in boundaries)
                    partial = r4_angular_loop.AuthoredAngularLoops(chart, boundaries, classifiers), boundaries
                except _r4_trim.TrimMembershipRefusal:
                    pass
        return cls(face_id, support, boundaries, _r4_binding=binding, _default_partial_trim=partial,
                   _reversals=tuple(reversals) or None)

    def _r4_trim_certificate(self, *, require_cylinder=False):
        if _r4_trim.trim_membership_enabled() and self._r4_binding is not None:
            certificate, boundaries, _ = self._r4_binding
            if certificate.support is not self.support or certificate.face_id != self.face_id or boundaries is not self.boundaries:
                raise _r4_trim.TrimMembershipRefusal(self.face_id, "domain_binding", "support, face or boundary identity changed")
            return certificate
        if _r4_trim.trim_membership_enabled():
            if isinstance(self.support, Cone):
                raise _r4_trim.TrimMembershipRefusal(self.face_id, "cone_source", "missing authored face binding")
            if require_cylinder and isinstance(self.support, Cylinder):
                predicate = "hole_source" if len(self.boundaries) > 1 else "cylinder_source"
                if predicate == "cylinder_source":
                    from .r4_angular_patch import require_trim_decision_frame

                    require_trim_decision_frame(self.support, self.face_id)
                raise _r4_trim.TrimMembershipRefusal(self.face_id, predicate, "missing authored cylinder loop binding")
        return None

    def _r4_cylinder_ordering(self, *, material_holes=False, authored_only=False):
        certificate = self._r4_trim_certificate()
        if certificate is None or type(certificate) is _r4_trim.ConeTrim or (isinstance(certificate, _r4_trim.CylinderTrim)
                                   and certificate.holes and not material_holes):
            return None
        if isinstance(certificate, _r4_trim.RationalChildTrim) and not authored_only:
            raise _r4_trim.TrimMembershipRefusal(self.face_id, "rational_child_ordering",
                                                "generated child topology lacks a certified ordering")
        if isinstance(certificate, _r4_trim.AlgebraicChildTrim):
            raise _r4_trim.TrimMembershipRefusal(self.face_id,"algebraic_child_ordering",
                                                "algebraic trim ports require source-bound topology ordering")
        if _r4_trim.oblique_trim_bound(certificate):
            raise _r4_trim.TrimMembershipRefusal(self.face_id,"oblique_ordering",
                                                "oblique cap topology requires certified junction ordering")
        return self._r4_binding[2]

    def at_apex(self, point):
        """Whether ``point`` is the apex of a Cone support: there the angular chart collapses to a point.

        Only a cone with an EXACTLY zero end radius has an apex, the stored point ``origin`` for
        ``radius_start == 0`` or ``origin + height axis`` (as ``evaluate`` forms it) for ``radius_end == 0``;
        a frustum, however strongly tapered, has none, so its stations keep their certified point azimuth.
        The stored apex itself is the apex. Otherwise only a point passing main's screen (radial distance
        at most ``1e-9`` of the cone's radius) can be: it is the apex within ``8 eps max(|origin|, |apex|)``
        (max norms; the rounding of the apex's own coordinates, not scaled by the height). Any other point
        passing the screen whose axial station is within ``1e-9 |height|`` of the apex is refused (it cannot be told from a rounded apex); a point passing the screen at another
        station is off the cone and is not the apex.
        """
        support = self.support
        if not isinstance(support, Cone):
            return False
        try:
            origin = _chart_vector(support.origin, "origin")     # float64, before any arithmetic
            axis = _chart_vector(support.axis, "axis")
            start, end = _chart_scalar(support.radius_start, "radius_start"), _chart_scalar(support.radius_end, "radius_end")
            if start != 0.0 and end != 0.0:
                return False                    # a frustum has no apex
            height = _chart_scalar(support.height, "height")
            apex = origin if start == 0.0 else origin+height*axis
            gap = np.asarray(point)-apex
            if not np.any(gap):
                return True                     # the stored apex itself
            offset = np.asarray(point)-origin
            radial = offset-float(offset @ axis)*axis
            if not float(np.linalg.norm(radial)) <= 1e-9*max(start, end):
                return False                    # main's screen: a resolved section is never the apex
            rounding = 8*_EPS*max(float(np.abs(origin).max()), float(np.abs(apex).max()))
            if float(np.abs(gap).max()) <= rounding:
                return True                     # the stored apex, to its coordinates' own rounding
            if abs(float(gap @ axis)) <= 1e-9*abs(height):
                raise AngularWindowRefusal("angular_window: a station within the apex screen is not the stored apex")
            return False
        except FloatingPointError as error:     # strict np.errstate settings: a typed refusal
            raise AngularWindowFloatingPointRefusal(f"angular_window: floating-point error in the apex test ({error})") from error

    def _extruded_uv(self, curve, parameter):
        support = self.support
        uv = np.asarray(support.local_uv(curve.evaluate(parameter)))
        directrix = support.directrix
        if isinstance(directrix, EllipseDirectrix) and abs(abs(directrix.sweep_angle)-math.tau) <= 1e-12:
            # A full-turn profile closes on itself: pick the endpoint's side by the curve's interior chart.
            middle = support.local_uv(curve.evaluate(.5))[0]
            period = 1./abs(support.u_range[1]-support.u_range[0])
            uv[0] += round((middle-uv[0])/period)*period
        return uv

    def _stored_angular_chart(self):
        bound = self._angular_chart_cache
        if bound is None:
            bound = _r4_default_order.StoredChart.bind(self.face_id, self.support)
            object.__setattr__(self, "_angular_chart_cache", bound)
        return bound

    def uv(self, curve, parameter):
        if _on_main_route(self):
            return self._uv_main(curve, parameter)
        return self._uv_default(curve, parameter)

    def _uv_main(self, curve, parameter):
        """Main's float chart point on a Cylinder/Cone support (the contexts-off fallback route)."""
        point = curve.evaluate(parameter)
        uv = np.asarray(self.support.local_uv(point))
        if self.at_apex(point):
            # The azimuth of the apex is the direction the curve reaches it along (the limit of the chart).
            direction = np.asarray(curve.derivative(parameter))*(-1. if parameter >= .5 else 1.)
            support = self.support
            angle = math.atan2(float(direction @ support.circumferential_direction),
                               float(direction @ support.radial_direction))
            uv[0] = _angle_on_sweep(angle, support.start_angle, support.sweep_angle)/support.sweep_angle
        # Native seam events split curves before arrangement. Select the endpoint's side using the interior
        # chart, not a display path.
        middle = np.asarray(self.support.local_uv(curve.evaluate(.5)))
        period = math.tau/self.support.sweep_angle
        if abs(abs(self.support.sweep_angle)-math.tau) <= 1e-12:
            uv[0] += round((middle[0]-uv[0])/period)*period
        return uv

    def _uv_default(self, curve, parameter):
        if _r4_trim.trim_membership_enabled() and (isinstance(self.support, Cone) or
                (self._r4_binding is not None and (
                    isinstance(self._r4_binding[0],(_r4_trim.RationalChildTrim,_r4_trim.AlgebraicChildTrim,
                                                     _r4_trim.OrthogonalCylinderTrim))
                    or _r4_trim.oblique_trim_bound(self._r4_binding[0])))):
            from .r4_cone_trim import station_uv
            return station_uv(self._r4_trim_certificate(), curve, parameter)
        ordering = self._r4_cylinder_ordering()
        if ordering is not None:
            return np.asarray([float((box.lo + box.hi) / 2)
                               for box in _r4_order.lifted_coordinates(ordering, curve, parameter)])
        if isinstance(self.support, NurbsSurface):        # the pcurve's chart point; never an inversion
            return nurbs_domain.uv(self, curve, parameter)
        if isinstance(self.support, ExtrudedSurface):
            return self._extruded_uv(curve, parameter)
        if isinstance(self.support, (Cylinder, Cone)) and abs(self.support.sweep_angle) == math.tau:
            boxes = _r4_default_order.periodic_coordinates(self._stored_angular_chart(), curve, parameter)
            return np.asarray([float((box.lo+box.hi)/2) for box in boxes])
        point = curve.evaluate(parameter)
        if not self.at_apex(point):
            return np.asarray(self.support.local_uv(point))
        # Main's point azimuth at the apex is replaced below, so it is not certified (also through a
        # subclass local_uv that delegates to Cone's); the call itself is main's. The coordinates
        # returned must be finite.
        with point_turn_uncertified(self.support):
            uv = np.asarray(self.support.local_uv(point))
        if uv.dtype != np.float64:       # the assignment below would round the certified azimuth
            raise AngularWindowRefusal(f"angular_window: local_uv did not return float64 coordinates ({uv.dtype})")
        # The azimuth of the apex is the direction the curve reaches it along (the limit of the chart).
        derivative = curve.derivative(parameter)
        if type(derivative) is np.ndarray and derivative.dtype.kind == "i":
            derivative = derivative.tolist()     # a curve on integer points: each must convert exactly
        direction = _chart_vector(derivative, "direction")*(-1. if parameter >= .5 else 1.)
        delta, sweep = _angular_direction(self.support, direction)
        uv[0] = delta/sweep
        if not np.all(np.isfinite(uv)):
            raise AngularWindowRefusal("angular_window: the apex chart coordinate is not finite")
        return uv

    def tangent(self, curve, parameter):
        if isinstance(self.support, NurbsSurface):
            return nurbs_domain.tangent(self, curve, parameter)
        derivative = curve.derivative(parameter)
        if isinstance(self.support, Plane):
            return np.linalg.lstsq(np.column_stack((self.support.u_vector, self.support.v_vector)), derivative, rcond=None)[0]
        if isinstance(self.support, ExtrudedSurface):
            return chart_rates(self.support, curve.evaluate(parameter), derivative)[0]
        origin, axis, e1, e2, sweep, height = _angular_frame(self.support)   # validated before any arithmetic
        derivative = _chart_rate(derivative, "derivative")
        evaluated = _chart_rate(curve.evaluate(parameter), "point")
        point = evaluated-origin
        x, y = float(point @ e1), float(point @ e2)
        dx, dy = float(derivative @ e1), float(derivative @ e2)
        if self.at_apex(evaluated):
            # 0/0: the azimuth rate at the apex is (x' y'' - y' x'') / (2 (x'^2 + y'^2)) by l'Hopital.
            second = _second_derivative(curve, parameter)
            if second is None or dx*dx+dy*dy == 0:
                rate = 0.
            else:
                second = _chart_rate(second, "second derivative")
                ddx, ddy = float(second @ e1), float(second @ e2)
                rate = (dx*ddy-dy*ddx)/(2*(dx*dx+dy*dy))
            return np.asarray((rate/sweep, float(derivative @ axis)/height))
        axial = float(derivative @ axis)
        tangent = np.asarray(((x*dy-y*dx)/(x*x+y*y)/sweep, axial/height))
        _certify_chart_tangent((evaluated, origin, derivative, axis, e1, e2, sweep, height),
                               x, y, dx, dy, axial, tangent)
        return tangent

    def curvature(self, curve, parameter, forward):
        if isinstance(self.support, NurbsSurface):
            return nurbs_domain.curvature(self, curve, parameter, forward)
        if self.at_apex(curve.evaluate(parameter)):
            return None                  # the chart is singular here; edges at an apex are ordered by azimuth
        second = _second_derivative(curve, parameter)
        if second is None:
            return None
        chart_tangent = None
        if isinstance(self.support, ExtrudedSurface):
            acceleration = chart_accelerations(self.support, curve.evaluate(parameter), curve.derivative(parameter), second)[0]
        elif isinstance(self.support, Plane):
            acceleration = np.linalg.lstsq(np.column_stack((self.support.u_vector, self.support.v_vector)), second, rcond=None)[0]
        else:
            origin, axis, e1, e2, sweep, height = _angular_frame(self.support)   # validated before any arithmetic
            first = _chart_rate(curve.derivative(parameter), "derivative")
            second = _chart_rate(second, "second derivative")
            evaluated = _chart_rate(curve.evaluate(parameter), "point")
            point = evaluated-origin
            x, y, dx, dy, ddx, ddy = (float(point @ e1), float(point @ e2),
                                     float(first @ e1), float(first @ e2),
                                     float(second @ e1), float(second @ e2))
            r2 = x*x+y*y
            axial = float(second @ axis)
            acceleration = np.asarray((((x*ddy-y*ddx)/r2-2*(x*dx+y*dy)*(x*dy-y*dx)/r2**2)/sweep,
                                       axial/height))
            # The tangent is certified first (main's own call); then the acceleration (decision 54).
            chart_tangent = self.tangent(curve, parameter)
            _certify_chart_acceleration((evaluated, origin, first, axis, e1, e2, sweep, height), second,
                                        (x, y, dx, dy, ddx, ddy), r2, axial, acceleration, chart_tangent)
        if chart_tangent is None:
            chart_tangent = self.tangent(curve, parameter)
        tangent = chart_tangent*(1 if forward else -1)
        return float(tangent[0]*acceleration[1]-tangent[1]*acceleration[0])/float(np.linalg.norm(tangent))**3

    def horizontal_roots(self, curve, value, tolerance):
        if isinstance(self.support, NurbsSurface):        # pcurve level roots (float route)
            return nurbs_domain.horizontal_roots(self, curve, value, tolerance)
        return self._horizontal_roots_and_ends(curve, value, tolerance)[0]

    def _horizontal_roots_and_ends(self, curve, value, tolerance):
        """``horizontal_roots`` and the curve ends (0., 1.) within the scalar tolerance of the level.

        The ends are the band test ``horizontal_roots`` already makes for its
        128-eps snapping; ``contains_loop`` uses them to find vertices on the ray.
        Not for NURBS supports (their containment has its own exact route).
        """
        if isinstance(self.support, ExtrudedSurface):
            # The extrusion coordinate is linear in position: a level of v is a plane parallel to the profile.
            support = self.support
            normal = support.profile_normal
            offset = float(normal @ support.profile_origin)+(support.v_range[0]+value*(
                support.v_range[1]-support.v_range[0]))*support.profile_rate
        elif isinstance(self.support, Plane):
            inverse = np.linalg.pinv(np.column_stack((self.support.u_vector, self.support.v_vector)))
            normal = inverse[1]
            offset = value+float(normal @ self.support.origin)
        else:
            normal = self.support.axis
            offset = float(normal @ self.support.origin)+value*self.support.height
        scalar_tolerance=tolerance*np.linalg.norm(normal)
        roots=plane_roots(curve,normal,offset,tolerance=scalar_tolerance)
        if roots is None:
            return None, ()
        endpoints=tuple(t for t in (0.,1.) if abs(float(normal @ curve.evaluate(t))-offset)<=scalar_tolerance)
        return tuple(dict.fromkeys(next((t for t in endpoints
            if abs(root-t)<=128*np.finfo(float).eps),root) for root in roots)), endpoints

    def _exact_planar(self, loops) -> bool:
        """Whether the exact planar route applies: a Plane support and straight loops only."""
        return isinstance(self.support, Plane) and all(
            type(path.curve) is LinePath for loop in loops for path in loop)

    def _exact_curved_planar(self, loops) -> bool:
        """Whether the exact line-and-arc route applies: a Plane support, lines and elliptic arcs (R1c)."""
        return isinstance(self.support, Plane) and all(
            type(path.curve) in (LinePath, EllipticArc) for loop in loops for path in loop)

    def _exact_station_uv(self, curve, parameter):
        """Exact chart point of a line/Bezier station, or None (other curves stay on the float route)."""
        from .exact_predicates import Station
        position = Station(curve, parameter).exact_position() if type(curve) in (LinePath, BezierPath) else None
        if position is None:
            return None
        return self._exact_chart().uv(position)

    def _partial_trim_certificate(self):
        if self._default_partial_trim is None:
            return None
        certificate, boundaries = self._default_partial_trim
        if certificate is None:
            raise _r4_trim.TrimMembershipRefusal(self.face_id, "partial_trim_source",
                                                _PARTIAL_SOURCE_MISSING)
        if certificate.support is not self.support or certificate.face_id != self.face_id or boundaries is not self.boundaries:
            raise _r4_trim.TrimMembershipRefusal(self.face_id, "domain_binding", "support, face or boundary identity changed")
        return certificate

    def contains_loop(self, loop, uv, tolerance, *, boundary=True):
        if _on_main_route(self):
            _require_main_folds(self, loop, tolerance)
            return self._contains_loop_main(loop, uv, tolerance, boundary=boundary)
        if _fallback_eligible(self):
            try:
                return _run_in_frame(
                    self, "r4", lambda: self._contains_loop_default(loop, uv, tolerance, boundary=boundary))
            except GeometryError as error:
                if not _unsupported_default_refusal(error):
                    raise
                refusal = error
            # G25: main's float ray answer is returned only when the exact stored-chart walk agrees.
            answer = _run_in_frame(self, "main", lambda: _main_loop_answer(self, loop, uv, tolerance, boundary))
            if answer is None:
                raise refusal
            return answer
        return self._contains_loop_default(loop, uv, tolerance, boundary=boundary)

    def _contains_loop_default(self, loop, uv, tolerance, *, boundary=True):
        certificate = self._r4_trim_certificate(require_cylinder=True)
        if certificate is None and any(loop is source for source in self.boundaries):
            certificate = self._partial_trim_certificate()
            if isinstance(certificate, _r4_trim.CylinderTrim):
                from .r4_cone_trim import _in_native_winding
                from .exact_predicates import exact

                swept_length = certificate.radius*abs(exact(self.support.sweep_angle))
                if not _in_native_winding(exact(uv[0]), swept_length, tolerance):
                    return False
        if isinstance(certificate, NativePartialLoop):
            return certificate.contains(tolerance, uv=uv, boundary=boundary)
        if isinstance(certificate, r4_angular_loop.AuthoredAngularLoops):
            result = certificate.classify(loop, uv, tolerance)
            return result == "Interior" or (result == "Boundary" and boundary)
        if type(certificate) is _r4_trim.CylinderTrim:
            from .r4_cone_trim import classify_chart

            outer = replace(certificate,holes=()) if certificate.holes else certificate
            for source,sector in zip(self.boundaries,(outer,*certificate.holes),strict=True):
                if loop is source:
                    result = classify_chart(sector,uv,tolerance)
                    return result.state=="Interior" or (result.state=="Boundary" and boundary)
            raise _r4_trim.TrimMembershipRefusal(self.face_id,"cylinder_loop","loop lacks an authored trim certificate")
        if isinstance(certificate, _r4_trim.OrthogonalCylinderTrim):
            from .r4_cone_trim import classify_chart
            for source,projected in zip(self.boundaries,certificate.projected_loops,strict=True):
                if loop is source:
                    result = classify_chart(replace(certificate,projected_loops=(projected,)),uv,tolerance)
                    return result.state == "Interior" or (result.state == "Boundary" and boundary)
            raise _r4_trim.TrimMembershipRefusal(self.face_id,"orthogonal_loop","generated loop lacks a bound source")
        if (isinstance(certificate, (_r4_trim.ConeTrim, _r4_trim.RationalChildTrim, _r4_trim.AlgebraicChildTrim))
                or _r4_trim.oblique_trim_bound(certificate)):
            from .r4_cone_trim import classify_chart
            if loop is not self.boundaries[0]:
                raise _r4_trim.TrimMembershipRefusal(self.face_id, "cone_loop", "generated loop lacks an authored certificate")
            result = classify_chart(certificate, uv, tolerance)
            return result.state == "Interior" or (result.state == "Boundary" and boundary)
        if type(self.support) in (Cylinder, Cone):
            bound = r4_angular_loop.AngularLoop.bind(self._stored_angular_chart(), loop)
            slot = self._angular_setup_proof
            if slot is not None:
                # The model's proof slot: a freshly bound loop may replay the setup of an earlier fresh walk.
                index = next((i for i, source in enumerate(self.boundaries) if source is loop), None)
                if index is not None:
                    r4_angular_loop.attach_setup_slot(bound, slot, index)
            result = bound.classify(uv, tolerance)
            return result == "Interior" or (result == "Boundary" and boundary)
        if isinstance(self.support, (Cylinder, Cone)):
            # D1: the float ray parity below is not a certified angular decision (a subclassed support).
            raise _r4_trim.TrimMembershipRefusal(self.face_id, "angular_loop_support",
                                                "float ray parity is not certified on an angular chart")
        return self._contains_loop_main(loop, uv, tolerance, boundary=boundary)

    def _contains_loop_main(self, loop, uv, tolerance, *, boundary=True):
        """Main's membership route (planar, NURBS and float ray parity)."""
        from .support_curves import PlaneNurbsCurve
        if isinstance(self.support, Plane) and any(isinstance(path.curve, PlaneNurbsCurve) for paths in self.boundaries for path in paths):
            if all(isinstance(path.curve, LinePath) for path in loop):
                return _contains_loop_exact(self._exact_chart(), loop, tuple(map(Fraction, uv)), tolerance,
                                            boundary=boundary, prepared=self._prepared_exact_boundary(loop),
                                            junctions=self._junction_rule_applies_to(loop, uv, tolerance))
            from .plane_source_reference import contains_section_loop
            return contains_section_loop(self.support, loop, uv, tolerance, boundary=boundary)
        # Exact route (robust-predicate R1b): only for an exact (rational) query
        # point on an all-straight Plane domain. A float query point is a
        # rounded chart output, so it keeps the float route unchanged.
        if len(uv) == 2 and all(type(v) is Fraction for v in uv):
            if self._exact_planar(self.boundaries) and self._exact_planar((loop,)):
                return _contains_loop_exact(self._exact_chart(), loop, tuple(uv), tolerance,
                                            boundary=boundary,
                                            prepared=self._prepared_exact_boundary(loop),
                                            junctions=self._junction_rule_applies_to(loop, uv, tolerance))
            if self._exact_curved_planar(self.boundaries) and self._exact_curved_planar((loop,)):
                # Lines and elliptic arcs (robust-predicate R1c, E4): certified replica.
                from .planar_arcs import contains_loop_exact_curved
                return contains_loop_exact_curved(self._exact_chart(), loop, tuple(uv),
                                                  tolerance, boundary=boundary,
                                                  junctions=self._junction_rule_applies_to(loop, uv, tolerance))
        if isinstance(self.support, NurbsSurface):        # exact level sets on the pcurves (A1e-lite)
            return nurbs_domain.contains_loop(self, loop, uv, tolerance, boundary=boundary)
        junctions = self._junction_rule_applies_to(loop, uv, tolerance)
        if type(self.support) in (Cylinder, Cone) and any(authored_reading(path.curve)[0] is not path.curve
                                                          for path in loop):
            # Design section 13 (F1): the float parity reads each reversed path on its authored curve, through a
            # backward view (roots, points and tangents of the authored geometry; no stored angle of the copy).
            loop = tuple(replace(path, curve=reading(path.curve)) for path in loop)
        winding = 0
        level = float(uv[1])
        window = 8*np.finfo(float).eps
        found = {}

        def roots_at(index):
            # One root computation per curve and query (the walk-back below reuses it).
            index %= len(loop)
            if index not in found:
                found[index] = self._horizontal_roots_and_ends(loop[index].curve, level, tolerance)
            return found[index]

        for index, path in enumerate(loop):
            curve = path.curve
            roots = roots_at(index)[0]
            if roots is None:
                # A horizontal curve can contain the query but contributes no
                # ray crossing. Exact point inversion handles its boundary.
                if isinstance(self.support, NurbsSurface):
                    if nurbs_domain.on_horizontal(self, curve, uv, tolerance):
                        return boundary
                    continue
                world = self.support.evaluate(*uv)
                if point_parameters(curve, world, tolerance=tolerance):
                    return boundary
                continue
            roots = sorted(set(min(1., max(0., float(t))) for t in roots))
            for position, t in enumerate(roots):
                point_uv = self.uv(curve, t)
                if np.linalg.norm(self.world_delta(point_uv-uv, float(uv[1]), float(uv[0]))) <= tolerance:
                    return boundary
                if point_uv[0] <= uv[0] or t >= 1-window:
                    continue
                if t <= window:
                    previous = loop[index-1].curve
                    previous_roots = roots_at(index-1)[0]
                    for distance in range(2, len(loop)+1):
                        if previous_roots is not None:
                            break
                        # A ray lying on one or several consecutive boundary
                        # edges must inspect the preceding non-horizontal
                        # branch. Zero alone is not a crossing sign.
                        previous = loop[index-distance].curve
                        previous_roots = roots_at(index-distance)[0]
                    previous_lower = max((r for r in (previous_roots or ()) if r < 1-window), default=0.)
                    before = self.uv(previous, .5*(previous_lower+1))[1]-uv[1]
                else:
                    previous_root = roots[position-1] if position else 0.
                    before = self.uv(curve, .5*(previous_root+t))[1]-uv[1]
                next_root = roots[position+1] if position+1 < len(roots) else 1.
                after = self.uv(curve, .5*(t+next_root))[1]-uv[1]
                if before <= 0 < after:
                    winding += 1
                elif after <= 0 < before:
                    winding -= 1
        # Vertex junctions (T2-0), only inside the rule's domain (see _FLOAT_RAY_BAND). Every junction
        # between a non-horizontal curve and the next one (across any horizontal run) is one event. Its
        # start root (t <= 8 eps) owns it above; without one, it is decided here.
        if junctions and not _window_roots_ambiguous(
                len(loop), roots_at, lambda i: sorted(set(min(1., max(0., float(t))) for t in roots_at(i)[0])),
                window, _compare_numbers):
            for index in range(len(loop)):
                winding += self._unowned_junction_crossing(loop, index, roots_at, uv, window)
        return winding != 0

    def _unowned_junction_crossing(self, loop, index, roots_at, uv, window):
        """The crossing (+1, -1 or 0) at the junction after ``loop[index]`` that no start root owns.

        ``contains_loop`` skips a root at a curve end (``t >= 1 - 8 eps``) and
        lets the start root of the next non-horizontal curve ``B`` (horizontal
        runs on the ray are walked over) count the junction: from the last
        branch before the junction (midpoint of the last root below
        ``1 - 8 eps`` and 1) to ``B``'s first branch. ``B`` can report no
        start root although the junction lies on the ray: an arc whose root
        lies just outside its sweep, a short line whose root lies outside its
        window. Then the same two branches are compared here, at ``B``'s
        start, so each junction is decided exactly once whatever the number
        of junctions, horizontal runs or the loop's first curve, and the side
        sequence telescopes.

        The crossing is located at the vertex only when the vertex lies on the
        ray (``_junction_on_ray``). Off the band, the crossing is the skipped
        end root itself and is located there (T2-0 fix 2): the vertex can lie
        up to 8 eps of the curve's length away from it, far more than the
        tolerance for a long curve. The sides stay the two branch midpoints:
        an off-band root within 8 eps of an end means the vertex is within a
        few ulps (of the curve's extent) of the ray, so samples between that
        root and the vertex carry no reliable sign (float rounding; in the
        exact replicas, an arc end and the next curve's start can differ by
        such a gap).

        Used only inside the rule's domain (``MaterialDomain._junction_rule_applies``
        and ``_window_roots_ambiguous``), where off-band end roots cannot occur
        (they need 8 eps times the curve's speed to exceed the tolerance).
        """
        roots = roots_at(index)[0]
        if roots is None:
            return 0
        count = len(loop)
        following = _following_index(count, index, roots_at)
        following_roots = roots_at(following)[0]
        first = min((min(1., max(0., float(t))) for t in following_roots), default=1.)
        if first <= window:
            return 0
        end_roots = [min(1., max(0., float(t))) for t in roots if t >= 1-window]
        on_ray = _junction_on_ray(count, index, roots_at)
        if not (on_ray or end_roots):
            return 0
        previous_lower = max((r for r in roots if r < 1-window), default=0.)
        before = self.uv(loop[index].curve, .5*(previous_lower+1))[1]-uv[1]
        after = self.uv(loop[following].curve, .5*first)[1]-uv[1]
        if not (before <= 0 < after or after <= 0 < before):
            return 0
        location = (self.uv(loop[following].curve, 0.) if on_ray
                    else self.uv(loop[index].curve, min(end_roots)))
        if location[0] <= uv[0]:
            return 0
        return 1 if before <= 0 else -1

    def contains(self, curve, parameter, tolerance, *, boundary=True):
        if _on_main_route(self):
            # The retry applies the first path's station proof too (G14): a station main's answer is not proved
            # for takes the default route, whose refusal stands.
            answer = _main_station_answer(self, curve, parameter, tolerance, boundary)
            if answer is not None:
                _record_main_answer(self, curve)
                return answer
            # The default route decides it in its own frame (Codex gap1 r4 M2): its interval chart point is never
            # handed to main's float parity; its refusal stands.
            return _run_in_frame(
                self, "r4", lambda: self._contains_default(curve, parameter, tolerance, boundary=boundary))
        if _fallback_eligible(self):
            try:
                return _run_in_frame(
                    self, "r4", lambda: self._contains_default(curve, parameter, tolerance, boundary=boundary))
            except GeometryError as error:
                if not _unsupported_default_refusal(error):
                    raise
                refusal = error
            # G21: main's answer is computed (once) on main's route and returned only when proved for the exact
            # station; otherwise the default route's refusal stands.
            answer = _run_in_frame(
                self, "main", lambda: _main_station_answer(self, curve, parameter, tolerance, boundary))
            if answer is None:
                raise refusal
            _record_main_answer(self, curve)
            return answer
        return self._contains_default(curve, parameter, tolerance, boundary=boundary)

    def _contains_default(self, curve, parameter, tolerance, *, boundary=True):
        certificate = self._r4_trim_certificate(require_cylinder=True)
        if certificate is None and isinstance(self.support, (Cylinder, Cone)):
            from .r4_angular_patch import require_trim_decision_frame

            require_trim_decision_frame(self.support, self.face_id)
            certificate = self._partial_trim_certificate()
        if isinstance(certificate, NativePartialLoop):
            return certificate.contains(tolerance, curve=curve, parameter=parameter, boundary=boundary)
        if certificate is not None and not isinstance(certificate, r4_angular_loop.AuthoredAngularLoops):
            return _r4_trim.contains_station(certificate, curve, parameter, tolerance, boundary=boundary)
        if type(self.support) is Cylinder and type(curve) is CylinderIntersectionCurve:
            return r4_angular_loop.contains_cylinder_station(self, curve, parameter, tolerance, boundary=boundary)
        uv = None
        if type(self.support) in (Cylinder, Cone):
            return r4_angular_loop.contains_station(self, curve, parameter, tolerance, boundary=boundary)
        elif self._exact_planar(self.boundaries) or self._exact_curved_planar(self.boundaries):
            uv = self._exact_station_uv(curve, parameter)          # exact station (robust-predicate R1b/R1c)
        if uv is None:
            uv = self.uv(curve, parameter)
        return self.contains_uv(uv, tolerance, boundary=boundary)

    def contains_uv(self, uv, tolerance, *, boundary=True):
        return (self.contains_loop(self.boundaries[0], uv, tolerance, boundary=boundary)
                and not any(self.contains_loop(loop, uv, tolerance, boundary=not boundary)
                            for loop in self.boundaries[1:]))

    def area_loop(self, loop, tolerance):
        if isinstance(self.support, NurbsSurface):        # chart area on the pcurves (A1e-lite)
            return nurbs_domain.area_loop(self, loop, tolerance)
        if isinstance(self.support,Plane):
            from .polynomial_green import polynomial_planar_loop_area
            exact = polynomial_planar_loop_area(self.support,loop,tolerance)
            if exact is not None:
                return exact
            from .planar_area import planar_loop_area
            analytic=planar_loop_area(self.support,loop,tolerance)
            if analytic is not None:
                return analytic
        support = self.support
        if isinstance(support, ExtrudedSurface):
            # Integrate in a common translated frame. Evaluating a Bezier boundary
            # at a large world origin and then inverting it loses chart precision;
            # split and unsplit boundaries can consequently disagree in area.
            matrix = np.eye(4)
            matrix[:3, 3] = -support.profile_origin
            support = support.transformed(matrix)
            local_domain = replace(self, support=support)
            def translated(curve):
                if isinstance(curve, LinePath):
                    return LinePath(tuple(np.asarray(curve.start)+matrix[:3, 3]),
                                    tuple(np.asarray(curve.end)+matrix[:3, 3]))
                return curve.transformed(matrix)
            loop = tuple(replace(path, curve=translated(path.curve)) for path in loop)
            constant_v = {}
            for path in loop:
                curve = path.curve
                controls = (curve.start, curve.end) if isinstance(curve, LinePath) else (
                    curve.controls if isinstance(curve, BezierPath) else None)
                if controls is not None:
                    s = support.extrusion_coordinate(controls)
                    normal = tuple(Fraction(float(n)) for n in support.profile_normal)
                    first = tuple(Fraction(float(c)) for c in controls[0])
                    exact_height = np.all(s == s[0]) and all(
                        sum((Fraction(float(c))-a)*n for c, a, n in zip(point, first, normal)) == 0
                        for point in controls[1:])
                    if exact_height:
                        constant_v[id(curve)] = (s[0]-support.v_range[0])/(support.v_range[1]-support.v_range[0])
            def integrand(curve, parameters):
                if id(curve) in constant_v:
                    return np.zeros_like(parameters)
                world = curve.evaluate(parameters)
                return -support.local_uv_many(world)[:, 1]*chart_rates(support, world, curve.derivative(parameters))[:, 0]

            def boundary(curve):
                first, last = local_domain.uv(curve, 0.), local_domain.uv(curve, 1.)
                value = .5*(last[0]*last[1]-first[0]*first[1])
                if id(curve) in constant_v:
                    # Polynomial control heights certify constant v; integrate
                    # -v du by its antiderivative, without recovering noisy rates.
                    value -= constant_v[id(curve)]*(last[0]-first[0])
                return value
        elif isinstance(support, (Cylinder, Cone)):
            certified_cylinder = type(support) is Cylinder and _r4_trim.trim_membership_enabled()
            trim = self._r4_trim_certificate() if certified_cylinder else None
            hole_ordering = (self._r4_cylinder_ordering(material_holes=True)
                             if type(trim) is _r4_trim.CylinderTrim and trim.holes else None)

            # Heights are measured from the tip of a cone where the chart collapses: the angle jumps there.
            base = 1. if self._tip_at_end(loop) else 0.

            def integrand(curve, parameters):
                world = curve.evaluate(parameters)
                direction = curve.derivative(parameters)
                offset = world-support.origin
                if isinstance(support, Cone):
                    v = offset @ support.axis/support.height              # the axial fraction, as Cone.local_uv
                    if base:
                        v = v-base
                elif certified_cylinder:
                    v = np.asarray([float(point @ support.axis)/support.height for point in offset])
                else:
                    v = np.asarray([support.local_uv(point)[1] for point in world])
                x, y = offset @ support.radial_direction, offset @ support.circumferential_direction
                dx, dy = direction @ support.radial_direction, direction @ support.circumferential_direction
                # Green's theorem after integration by parts:
                # .5*integral(u dv-v du) = .5*[uv] - integral(v du).
                # In the native cylinder chart axial v can approach a
                # quadratic branch transition. Its value is well conditioned
                # while computing dv divides by a vanishing discriminant.
                # Avoid that unnecessary division in the area integral.
                return -v*((x*dy-y*dx)/(x*x+y*y)/support.sweep_angle)

            def ends(curve):
                if hole_ordering is None:
                    return self.uv(curve, 0.), self.uv(curve, 1.)
                return tuple(tuple(float((box.lo+box.hi)/2)
                                   for box in _r4_order.lifted_coordinates(hole_ordering, curve, t)) for t in (0, 1))

            lifted = {}
            seam = self._seam_area(loop, ends, lifted, base)

            def boundary(curve):
                first, last = lifted[id(curve)]
                if base:
                    return .5*(last[0]*(last[1]-base)-first[0]*(first[1]-base))
                return .5*(last[0]*last[1]-first[0]*first[1])
            # Design section 13 (F3): on an angular support a reversed path contributes the negated integral of its
            # authored curve.
            area = _integrate_loop(loop, boundary, integrand, tolerance, orient=authored_reading)
            return area+seam if seam else area
        else:
            def integrand(curve, parameters):
                world = curve.evaluate(parameters)
                direction = curve.derivative(parameters)
                positions = np.asarray([support.local_uv(point) for point in world])
                derivatives = np.linalg.lstsq(np.column_stack((support.u_vector, support.v_vector)),
                                              direction.T, rcond=None)[0].T
                return .5*(positions[:, 0]*derivatives[:, 1]-positions[:, 1]*derivatives[:, 0])

            def boundary(curve):
                return 0.
        return _integrate_loop(loop, boundary, integrand, tolerance)

    def _tip_at_end(self, loop):
        """Whether ``loop`` has a corner in the tip of a cone stored with the tip at its end (``v = 1``)."""
        support = self.support
        return (isinstance(support, Cone) and support.radius_end == 0. and support.radius_start > 0.
                and any(self.at_apex(path.curve.evaluate(t)) for path in loop for t in (0., 1.)))

    def _seam_area(self, loop, ends, lifted, base=0.):
        """What ``area_loop`` must add for a loop across the seam of its chart: 0. when no joint changes chart copy.

        ``ends(curve)``: the chart points of a curve's two ends, kept in ``lifted`` by the curve's identity. Every
        edge is lifted to the copy of its own middle, so at a joint the next edge can start whole turns away from the
        end of this one. The boundary terms ``.5*[uv]`` of a loop lifted continuously cancel at its joints; a joint at
        height ``v`` that is ``n`` turns out leaves ``-.5*n*turn*v`` instead. The loop closes on one lift only when the
        turns sum to zero; it winds round the axis otherwise. At the tip of a cone the angle is free, so a joint there
        takes up the turns of the others, unless the edges together run more than once round. The refusals are worded as those of ``AngularLoop``."""
        edges = []
        for path in loop:
            curve, negated = authored_reading(path.curve)
            if id(curve) not in lifted:
                lifted[id(curve)] = ends(curve)
            first, last = lifted[id(curve)]
            edges.append((curve, last, first, negated) if negated else (curve, first, last, negated))
        turn = math.tau/abs(self.support.sweep_angle)
        turns, heights = [], []
        for (_, _, last, _), (_, first, _, _) in zip(edges, edges[1:]+edges[:1], strict=True):
            gap = float(first[0]-last[0])
            count = round(gap/turn) if math.isfinite(gap) else math.nan
            turns.append(count if abs(gap-count*turn) < .25*turn else None)
            heights.append(float(last[1])-base)
        if not any(count != 0 for count in turns):
            return 0.
        free = None
        for index, (curve, _, _, negated) in enumerate(edges):
            if self.at_apex(curve.evaluate(0. if negated else 1.)):
                turns[index], free = 0, index
        if None in turns:
            raise _r4_trim.TrimMembershipRefusal(self.face_id, "angular_loop_closure",
                                                 "declared consecutive endpoints cannot close within the band")
        if sum(turns):
            around = abs(math.fsum(float(last[0]-first[0]) for _, first, last, _ in edges))
            if free is None or not around <= (1.+2.**-20)*turn:
                raise _r4_trim.TrimMembershipRefusal(self.face_id, "angular_loop_closure",
                                                     "authored loop winds around the full-turn chart")
            turns[free] = -sum(turns)
        return .5*turn*math.fsum(count*height for count, height in zip(turns, heights, strict=True))


def _integrate_loop(loop, boundary, integrand, tolerance, *, orient=None):
    """Green-theorem loop area from Gauss rules of doubling size; adaptive when those do not settle.

    ``integrand(curve, parameters)`` returns the samples of one path's integrand over the
    unit parameter interval and ``boundary(curve)`` its closed-form boundary term. Two
    successive rules cannot agree below the rounding noise of their own sums, so that
    floor bounds the requested tolerance. ``orient(curve)``: ``(curve read, negated)``, the
    curve whose integral is taken for a path and whether it enters negated (default: the
    path's curve as it is).
    """
    paths = [(path.curve, False) if orient is None else orient(path.curve) for path in loop]
    previous = None
    for count in (16, 32, 64, 128, 256, 512):
        nodes, weights = _gauss_legendre(count)
        value = magnitude = 0.
        for curve, negated in paths:
            samples = integrand(curve, .5*(nodes+1))
            edge = boundary(curve)
            term = edge+.5*weighted_sum(weights, samples)                    # [-1, 1] rule on [0, 1]
            value += -term if negated else term
            magnitude += abs(edge)+.5*weighted_sum(weights, np.abs(samples))
        if previous is not None and abs(value-previous) <= max(tolerance, 64*_EPS*magnitude):
            return value
        previous = value
    # A branch point just outside a path (a fold of the exact curve) converges slowly
    # in a global rule; bisection toward it resolves the same integral locally.
    value = 0.
    for curve, negated in paths:
        term = boundary(curve)+_adaptive_gauss(
            lambda parameters, curve=curve: integrand(curve, parameters), tolerance/len(loop))
        value += -term if negated else term
    return value


def _adaptive_gauss(function, tolerance):
    """Integral of ``function`` over ``[0, 1]``: a 24-point Gauss rule, always bisecting the worst interval.

    An interval's error is the disagreement between its own rule and its two halves'.
    Refinement stops once the total error is below ``tolerance`` or below the noise floor
    of the evaluation itself (near a fold the exact curves' derivative carries a few
    hundred ulp of cancellation noise that no refinement removes); if the work budget
    ends first the integral is refused.
    """
    nodes, weights = _gauss_legendre(24)

    def rule(a, b):
        samples = function(.5*(a+b)+.5*(b-a)*nodes)
        return .5*(b-a)*weighted_sum(weights, samples), .5*(b-a)*weighted_sum(weights, np.abs(samples))

    def refine(a, b, whole):
        middle = .5*(a+b)
        left, left_mass = rule(a, middle)
        right, right_mass = rule(middle, b)
        return (abs(left+right-whole), a, b, middle, left, right, left_mass+right_mass)

    first = refine(0., 1., rule(0., 1.)[0])
    heap = [(-first[0], first)]
    settled = []                                    # intervals too small to refine: their error is accepted
    for _ in range(400):
        error = sum(item[0] for _key, item in heap)
        mass = sum(item[6] for _key, item in heap)+sum(item[6] for item in settled)
        if error <= max(tolerance, 2.**-40*mass):
            break
        _key, item = heapq.heappop(heap)
        _error, a, b, middle, left, right, _size = item
        if b-a < 1e-13:
            settled.append(item)
            continue
        for lo, hi, value in ((a, middle, left), (middle, b, right)):
            child = refine(lo, hi, value)
            heapq.heappush(heap, (-child[0], child))
    leaves = [item for _key, item in heap]+settled
    error = sum(item[0] for item in leaves)
    if error > max(tolerance, 2.**-36*sum(item[6] for item in leaves)):
        raise GeometryError("material area integral did not resolve to the requested tolerance")
    return sum(item[4]+item[5] for item in leaves)


def _angular_frame(support):
    """``(origin, axis, radial_direction, circumferential_direction, sweep_angle, height)`` of a Cylinder or
    Cone chart, each read once and checked float64 (``_chart_vector`` / ``_chart_scalar``) before any
    arithmetic reads it (owner decision 46); the stored float64 values themselves, so results are main's."""
    return (_chart_vector(support.origin, "origin"), _chart_vector(support.axis, "axis"),
            _chart_vector(support.radial_direction, "radial_direction"),
            _chart_vector(support.circumferential_direction, "circumferential_direction"),
            _chart_scalar(support.sweep_angle, "sweep_angle"), _chart_scalar(support.height, "height"))


_RATE_ACCURACY = _LIFT_ARITHMETIC   # 2**-20 (owner decision 55): proved accuracy of a chart tangent / acceleration
_DOT = 2.0**-50                      # a NumPy 3-term dot (any order, FMA or not): gamma_3 < 2**-51.4, with slack
_SLACK = 1.0 + 2.0**-20              # covers the rounding of the bound arithmetic itself (fewer than 2**10 u)


def _filter_accepts(bounds, limit) -> bool:
    """The float filter: every bound and the limit finite, and the largest bound (with slack) within it.

    Anything else (overflow, NaN: ``inf <= inf`` holds and ``max`` drops a NaN) is left to the exact check.
    ``limit`` is a function of the error.
    """
    if not all(map(math.isfinite, bounds)):
        return False
    error = _SLACK*max(bounds)
    allowed = limit(error)
    return math.isfinite(error) and math.isfinite(allowed) and error <= allowed


def _exact_chart_data(evaluated, origin, derivative, axis, e1, e2, sweep, height):
    """Exact ``X, Y`` (offset . e1, e2), ``DX, DY``, the axial rate and ``sweep, height`` of the stored doubles."""
    from .exact_predicates import exact
    from .surfaces import _exact_dot

    offset = [exact(p) - exact(o) for p, o in zip(evaluated.tolist(), origin.tolist(), strict=True)]
    rate = [exact(value) for value in derivative.tolist()]
    frame = [[exact(value) for value in vector.tolist()] for vector in (e1, e2, axis)]
    return (_exact_dot(offset, frame[0]), _exact_dot(offset, frame[1]), _exact_dot(rate, frame[0]),
            _exact_dot(rate, frame[1]), _exact_dot(rate, frame[2]), exact(sweep), exact(height), frame)


def _exact_chart_tangent(data):
    X, Y, DX, DY, H, sweep, height, _frame = data
    Q = X*X+Y*Y
    if not Q:
        return None
    return ((X*DY-Y*DX)/Q/sweep, H/height)


def _rates_within(computed, exact_values, scale) -> bool:
    from fractions import Fraction

    bound = Fraction(_RATE_ACCURACY)*scale
    return all(abs(Fraction(value)-truth) <= bound for value, truth in zip(computed, exact_values, strict=True))


def _certify_chart_tangent(frame, x, y, dx, dy, axial, tangent) -> None:
    """Prove main's off-apex chart tangent ``(N/Q/sweep, H/height)`` or refuse (owner decision 54).

    ``N = x dy - y dx``, ``Q = x^2 + y^2`` with ``x, y`` (``dx, dy``) the rounded projections of the
    point's offset (the derivative) on the radial frame. Near the axis of a chart far from its origin
    the projections cancel, and ``N / Q`` amplifies their rounding (a straight generator of a skew cone
    reported an angular rate of -12.9 where the exact value is 0). The accuracy limit ``2**-20`` is owner
    decision 55. Accepted when each component is proved within ``2**-20 max|t*|`` of the exact tangent
    ``t*`` of the same stored doubles: a float
    filter with a stated forward bound (standard model: offset ``u``, each 3-term dot ``gamma_3``,
    each operation ``u`` plus ``_UNDERFLOW`` for a gradual underflow), else the exact rational values.
    Otherwise refused (``AngularWindowRefusal``). The value returned stays main's.
    """
    evaluated, origin, derivative, axis, e1, e2, sweep, height = frame
    t0, t1 = float(tangent[0]), float(tangent[1])
    if math.isfinite(t0) and math.isfinite(t1):
        scale = max(1.0, _l1(e1), _l1(e2), _l1(axis))
        ep = _DOT*(_l1(evaluated)+_l1(origin))*scale+_UNDERFLOW      # x, y: offset (u) then a dot
        ed = _DOT*_l1(derivative)*scale+_UNDERFLOW                    # dx, dy, axial: a dot
        ax, ay, adx, ady = abs(x), abs(y), abs(dx), abs(dy)
        q = x*x+y*y
        e_n = (ax+ay)*ed+(ady+adx+2*ed)*ep+2.0**-51*(ax*ady+ay*adx)+_UNDERFLOW
        e_q = (2*ax+ep)*ep+(2*ay+ep)*ep+2.0**-51*q+_UNDERFLOW
        if q > 2*e_q:
            ratio = abs(x*dy-y*dx)/q
            e_ratio = (e_n+ratio*e_q)/(q-e_q)
            e_t0 = (e_ratio+2.0**-51*ratio+_UNDERFLOW)/abs(sweep)+_UNDERFLOW
            e_t1 = (ed+2.0**-52*abs(axial))/abs(height)+_UNDERFLOW
            if _filter_accepts((e_t0, e_t1), lambda error: _RATE_ACCURACY*(max(abs(t0), abs(t1))-error)):
                return
    truth = _exact_chart_tangent(_exact_chart_data(*frame)) if math.isfinite(t0) and math.isfinite(t1) else None
    if truth is None or not _rates_within((t0, t1), truth, max(abs(truth[0]), abs(truth[1]))):
        raise AngularWindowRefusal("angular_window: the chart tangent's precision cannot be proved "
                                   "(the radial projection cancels near the axis)")


def _certify_chart_acceleration(frame, second, rounded, r2, axial, acceleration, tangent) -> None:
    """Prove main's off-apex chart acceleration or refuse (owner decision 54).

    ``a = ((x ddy - y ddx)/Q - 2 (x dx + y dy) N / Q^2) / sweep, (second . axis) / height`` as
    ``curvature`` forms it. Accepted when each component is proved within
    ``2**-20 max(max|a*|, max|t*|^2)`` of the exact ``a*`` of the same stored doubles (``t*`` the exact
    tangent, already proved within ``2**-20 max|t*|`` by ``_certify_chart_tangent``): the curvature then
    has a relative error of order ``2**-20`` on the scale ``1 + |a|/|t|^2``. The accuracy limit
    ``2**-20`` is owner decision 55. Float filter (standard model,
    as ``_certify_chart_tangent``; ``Q**2`` is used only when it equals ``Q*Q``), else exact; otherwise
    refused (``AngularWindowRefusal``).
    """
    evaluated, origin, derivative, axis, e1, e2, sweep, height = frame
    x, y, dx, dy, ddx, ddy = rounded
    a0, a1 = float(acceleration[0]), float(acceleration[1])
    t = max(abs(float(tangent[0])), abs(float(tangent[1])))
    if math.isfinite(a0) and math.isfinite(a1) and math.isfinite(t):
        scale = max(1.0, _l1(e1), _l1(e2), _l1(axis))
        ep = _DOT*(_l1(evaluated)+_l1(origin))*scale+_UNDERFLOW
        ed = _DOT*_l1(derivative)*scale+_UNDERFLOW
        es = _DOT*_l1(second)*scale+_UNDERFLOW
        ax, ay, adx, ady, addx, addy = abs(x), abs(y), abs(dx), abs(dy), abs(ddx), abs(ddy)
        q = r2
        e_q = (2*ax+ep)*ep+(2*ay+ep)*ep+2.0**-51*q+_UNDERFLOW
        n, m, s = x*dy-y*dx, x*ddy-y*ddx, x*dx+y*dy
        e_n = (ax+ay)*ed+(ady+adx+2*ed)*ep+2.0**-51*(ax*ady+ay*adx)+_UNDERFLOW
        e_m = (ax+ay)*es+(addy+addx+2*es)*ep+2.0**-51*(ax*addy+ay*addx)+_UNDERFLOW
        e_s = (ax+ay)*ed+(adx+ady+2*ed)*ep+2.0**-51*(ax*adx+ay*ady)+_UNDERFLOW
        w = q**2
        e_w = 2.0**-51*w+(2*q+e_q)*e_q+_UNDERFLOW
        if q > 2*e_q and w == q*q and w > 2*e_w:
            alpha = abs(m)/q
            e_first = (e_m+alpha*e_q)/(q-e_q)+2.0**-52*alpha+_UNDERFLOW
            num = abs(2*s*n)
            e_num = 2*(abs(s)*e_n+(abs(n)+e_n)*e_s)+2.0**-52*num+_UNDERFLOW
            beta = num/w
            e_second = (e_num+beta*e_w)/(w-e_w)+2.0**-52*beta+_UNDERFLOW
            e_a0 = (e_first+e_second+2.0**-52*(alpha+beta))/abs(sweep)+2.0**-52*abs(a0)+_UNDERFLOW/abs(sweep)+_UNDERFLOW
            e_a1 = (es+2.0**-52*abs(axial))/abs(height)+_UNDERFLOW
            floor = t*(1.0-2.0**-19)
            if _filter_accepts((e_a0, e_a1),
                               lambda error: _RATE_ACCURACY*max(max(abs(a0), abs(a1))-error, floor*floor)):
                return
    if math.isfinite(a0) and math.isfinite(a1):
        from .exact_predicates import exact
        from .surfaces import _exact_dot

        data = _exact_chart_data(*frame)
        X, Y, DX, DY, _H, exact_sweep, exact_height, exact_frame = data
        rate = [exact(value) for value in second.tolist()]
        DDX, DDY, DDH = (_exact_dot(rate, vector) for vector in exact_frame)
        Q = X*X+Y*Y
        tangent_truth = _exact_chart_tangent(data)
        if Q and tangent_truth is not None:
            truth = (((X*DDY-Y*DDX)/Q-2*(X*DX+Y*DY)*(X*DY-Y*DX)/(Q*Q))/exact_sweep, DDH/exact_height)
            scale = max(abs(truth[0]), abs(truth[1]), max(abs(tangent_truth[0]), abs(tangent_truth[1]))**2)
            if _rates_within((a0, a1), truth, scale):
                return
    raise AngularWindowRefusal("angular_window: the chart acceleration's precision cannot be proved "
                               "(the radial projection cancels near the axis)")


def _chart_rate(value, name):
    """A curve rate (derivative) as a float64 3-vector: an integer array converts value by value (each
    exactly, else refused), anything else must pass ``_chart_vector``."""
    if type(value) is np.ndarray and value.dtype.kind == "i":
        value = value.tolist()
    return _chart_vector(value, name)


def _second_derivative(curve, parameter):
    """Second derivative of an arrangement curve in world coordinates.

    ``None`` for an unknown family or where the exact curve has no finite second derivative (an end at a
    cone's apex): the caller then has no curvature to break a tangent tie.
    """
    with np.errstate(all="ignore"):
        second = _second_derivative_raw(curve, parameter)
    if second is not None and not np.all(np.isfinite(second)):
        return None
    return second


def _second_derivative_raw(curve, parameter):
    if isinstance(curve, LinePath):
        return np.zeros(3)
    if isinstance(curve, EllipticArc):
        angle = curve.start_angle+parameter*curve.sweep_angle
        return -curve.sweep_angle**2*(math.cos(angle)*np.asarray(curve.u_vector)
                                       + math.sin(angle)*np.asarray(curve.v_vector))
    if isinstance(curve, BezierPath):
        controls = np.asarray(curve.controls)
        return (np.zeros(3) if len(controls) <= 2 else BezierPath(tuple(map(tuple,
            (len(controls)-1)*(len(controls)-2)*np.diff(controls, n=2, axis=0)))).evaluate(parameter))
    if isinstance(curve, (CylinderIntersectionCurve, QuadricIntersectionCurve, BezierQuadricCurve)):
        return curve.second_derivative(parameter)
    return None


def _clip(domain, curve, tolerance, check):
    return tuple(curve.subcurve(a,b) for a,b in _clip_intervals(domain,curve,tolerance,check))


def _clip_intervals(domain,curve,tolerance,check,*,isolated_contacts=None):
    """Keep exact source parameter intervals alongside clipped definitions."""
    parameters = [0., 1.]
    for loop in domain.boundaries:
        for boundary in loop:
            check()
            parameters.extend(a for a, _b in curve_junctions(curve, boundary.curve, tolerance=tolerance,
                              cancellation_check=lambda:(check() or False)))
    parameters = _parameters(parameters, tolerance, curve)
    answers = []
    token = _MAIN_ANSWERS.set(answers)
    try:
        intervals=tuple((a,b) for a, b in zip(parameters, parameters[1:])
                        if domain.contains(curve, .5*(a+b), tolerance))
    finally:
        _MAIN_ANSWERS.reset(token)
    if intervals and (_on_main_route(domain) or any(d is domain and c is curve for d, c in answers)):
        # G21: main's route keeps a trace only once it is proved on the face's surface over its whole interval.
        # G23: also when this call is not inside a main-route frame but a station was answered by main's route
        # (a standalone clipping: the fallback frame of ``contains`` closes before this test).
        _require_trace_on_face(domain, curve, tolerance, check)
    if isolated_contacts is not None:
        for parameter in parameters:
            check()
            if not any(a<=parameter<=b for a,b in intervals) and domain.contains(curve,parameter,tolerance):
                isolated_contacts.append(tuple(curve.evaluate(parameter)))
    return intervals


def _contains_point_exact(domain, point, tolerance):
    """Material containment of an exact world point on an all-straight Plane domain (R1b)."""
    uv = domain._exact_chart().uv(point)
    return (domain.contains_loop(domain.boundaries[0], uv, tolerance)
            and not any(domain.contains_loop(loop, uv, tolerance, boundary=False) for loop in domain.boundaries[1:]))


def _clip_line_exact(domain, curve, tolerance, check, segment=None, *, deferred=True):
    """Exact stations of ``_clip`` for a straight curve on a Plane support (R1b step 2a).

    The same rule as ``_clip_intervals``: split at every junction with the
    domain boundary, merge numerical duplicates, keep the pieces whose
    midpoint is material. Junctions with straight boundaries and the
    midpoint test (on all-straight domains) are exact; junctions with curved
    boundaries keep the float predicate (their parameters enter as exact
    values of the returned doubles).
    """
    segment = stations.segment_of(curve) if segment is None else segment
    parameters = [Fraction(0), Fraction(1)]
    for loop in domain.boundaries:
        for boundary in loop:
            check()
            if type(boundary.curve) is LinePath:
                parameters.extend(a for a, _b in stations.junctions(
                    segment, stations.segment_of(boundary.curve), tolerance))
            else:
                parameters.extend(Fraction(float(a)) for a, _b in curve_junctions(
                    curve, boundary.curve, tolerance=tolerance, cancellation_check=lambda: (check() or False)))
    parameters = stations.merge_parameters(parameters, tolerance, segment, deferred=deferred)
    exact_domain = domain._exact_planar(domain.boundaries)
    pieces = []
    for a, b in zip(parameters, parameters[1:]):
        middle = (a + b) / 2
        inside = (_contains_point_exact(domain, stations.at(segment, middle), tolerance) if exact_domain
                  else domain.contains(curve, float(middle), tolerance))
        if inside:
            pieces.append(stations.sub(segment, a, b))
    return pieces


def _same_ray(first, second) -> bool:
    """Main's ray dedupe ``norm(unit_a - unit_b) <= 64 eps``; exactly for two exact directions.

    ``|u_a - u_b|^2 = 2 - 2 cos``, so the test is ``a . b >= k |a| |b|`` with
    ``k = 1 - (64 eps)^2 / 2``, decided through squares. Otherwise (a curved
    piece's tangent) main's float rule on the float units.
    """
    (exact_a, unit_a), (exact_b, unit_b) = first, second
    if exact_a is not None and exact_b is not None:
        dot = exact_dot(exact_a, exact_b)
        k = 1 - (64 * _EPS_EXACT) ** 2 / 2
        return dot >= 0 and dot * dot >= k * k * exact_dot(exact_a, exact_a) * exact_dot(exact_b, exact_b)
    return bool(np.linalg.norm(unit_a - unit_b) <= 64 * _EPS)


def _add_exact_planar_seams(domain, boundaries, paths, segments, points, tolerance, check, *, deferred=True,
                            rotation=None, seam_policy=None, record=None, sources=None, trace_vertices=()):
    """Decomposition seams on a Plane support through exact stations (R1b step 2b, D6/D7).

    Returns the number of seam ends. ``rotation`` (cosine, sine) turns both seam directions in the
    support plane; ``None`` (every first attempt) keeps main's directions. It is used only by the
    refusal-only retry of :func:`_arrange_material`.

    Main's rules: an interior trace end (on no boundary) with at most one ray
    gets two seams, along the authored ``u`` direction and its in-plane
    perpendicular, unless an earlier end lies within ``tol``. Straight pieces
    decide on their exact stations: boundary membership and incidence through
    the exact point parameters, rays as exact directions (dedupe through
    squares), end dedupe by exact distance; a seam is the exact segment through
    the station with exact rational directions ``u`` and ``(u x v) x u``. Points
    of curved pieces keep main's float rules.
    A point whose index is in ``trace_vertices`` starts no seam, unless a closed trace starts and ends there
    (that trace needs the seam's cut to have two vertices).
    """
    tol2 = Fraction(tolerance) ** 2

    def on_boundary(exact_point, float_point):
        for index, boundary in enumerate(boundaries):
            if exact_point is not None and index in segments:
                hit = stations.point_parameters(segments[index], exact_point, tolerance)
            else:
                hit = point_parameters(boundary.curve, float_point, tolerance=tolerance)
            if hit:
                return True
        return False

    def near(first, second):
        if first[0] is not None and second[0] is not None:
            return stations.distance2(first[0], second[0]) <= tol2
        return bool(np.linalg.norm(first[1] - second[1]) <= tolerance)

    endpoints = []                                    # (exact station or None, float position)
    closed = []
    if trace_vertices:
        for path in paths[len(boundaries):]:
            ends = [(None, path.curve.evaluate(t)) for t in (0., 1.)]
            if near(*ends):
                closed.extend(ends)
    for ordinal, point in enumerate(points):
        item = (exact_vector(point.position), np.asarray(point.position))
        if ordinal in trace_vertices and not any(near(item, end) for end in closed):
            continue
        if not on_boundary(*item):
            endpoints.append(item)
    point_ends = len(endpoints)                       # ring_split: the first ends are arrangement points
    traces = range(len(boundaries), len(paths))
    for index in traces:
        for t in (0, 1):
            if index in segments:
                station = segments[index][t]
                item = (station, np.asarray(stations.rounded(station)))
            else:
                item = (None, paths[index].curve.evaluate(float(t)))
            if on_boundary(*item):
                continue
            rays = []
            for other in traces:
                exact_other = item[0] is not None and other in segments
                parameters = (stations.point_parameters(segments[other], item[0], tolerance) if exact_other
                              else point_parameters(paths[other].curve, item[1], tolerance=tolerance))
                for parameter in parameters:
                    if exact_other:
                        start, end = segments[other]
                        direction = tuple(b - a for a, b in zip(start, end))
                        if not any(direction):
                            raise GeometryError("interior junction needs a regular chart")
                        # Exact non-zero direction; its float unit (for comparisons with curved
                        # pieces only) from the direction scaled to unit max-norm, so no underflow.
                        largest = max(abs(value) for value in direction)
                        tangent = np.asarray(stations.rounded(tuple(value / largest for value in direction)))
                        unit = tangent/np.linalg.norm(tangent)
                    else:
                        direction, tangent = None, paths[other].curve.derivative(parameter)
                        length = np.linalg.norm(tangent)
                        if length == 0:
                            raise GeometryError("interior junction needs a regular chart")
                        unit = tangent/length
                    for sign in ((-1,) if parameter == 1 else (1,) if parameter == 0 else (-1, 1)):
                        ray = (None if direction is None else tuple(sign*value for value in direction), sign*unit)
                        if not any(_same_ray(ray, old) for old in rays):
                            rays.append(ray)
            if len(rays) > 1:
                continue
            if not any(near(item, old) for old in endpoints):
                endpoints.append(item)

    support = domain.support
    boxes = [path.curve.bounds() for path in boundaries]
    lower = np.min([box[0] for box in boxes], axis=0)
    upper = np.max([box[1] for box in boxes], axis=0)
    extent = max(float(np.linalg.norm(upper-lower)), 1.)
    normal = np.cross(support.u_vector, support.v_vector)
    normal /= np.linalg.norm(normal)
    authored = np.asarray(support.u_vector)/np.linalg.norm(support.u_vector)
    if rotation is not None:
        cosine, sine = rotation
        authored = cosine*authored + sine*np.cross(normal, authored)
        authored /= np.linalg.norm(authored)
    # Main's seam: through the end point along the authored direction and its
    # physical perpendicular, as float unit vectors scaled by ``extent``. The
    # same parameterization is kept (clipping's 32-eps parameter windows depend
    # on it); the seam passes exactly through the station.
    offsets = [exact_vector(extent*direction) for direction in (authored, np.cross(normal, authored))]
    if seam_policy == "ring_split" and endpoints:
        # RING-SPLIT: selection only; a decline (or any non-cancellation GeometryError of the selection, which
        # mutates nothing before its last step) leaves paths/segments untouched and main's seams follow.
        from .runtime_diagnostics import _increment
        try:
            _ring_split_seams(domain, boundaries, paths, segments, endpoints, tolerance, check, deferred=deferred,
                              sources=sources, record=record, point_ends=point_ends, extent=extent)
        except _RingSplitDecline as decline:
            _increment(f"ring_split_declined:{decline.reason}")
        except GeometryError as error:
            if str(error).endswith("cancelled"):
                raise
            _increment("ring_split_declined:selection_error")
        else:
            return len(endpoints)
    for station, position in sorted(endpoints, key=lambda item: tuple(item[1])):   # main's (stable) order
        point = station if station is not None else exact_vector(position)
        for offset in offsets:
            seam = stations.Segment(tuple(p - d for p, d in zip(point, offset)),
                                    tuple(p + d for p, d in zip(point, offset)), derived=True)
            for piece in _clip_line_exact(domain, stations.to_line(seam), tolerance, check, segment=seam,
                                          deferred=deferred):
                segments[len(paths)] = piece
                paths.append(ArrangementPath(stations.to_line(piece), decomposition=True))
    return len(endpoints)


class _RingSplitDecline(Exception):
    """The ring_split policy declines a face (a precondition or certificate failed); not a GeometryError, so it
    can never be confused with (or swallow) a cancellation. ``reason`` names the rule."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


#: Half-width (in tol) of the certified clearance box around a ring_split seam (see ``_RingSplitGeometry.clear``).
_RING_SPLIT_BOX = 2
#: Length (in tol) along a seam at a shared end that the clearance box leaves to the shared vertex.
_RING_SPLIT_END = 4
#: Relative float error bound of the arc prefilter (far above the few-ulp evaluation error it covers).
_RING_SPLIT_FLOAT = 1e-12


def _rational_lower_sqrt(value: Fraction) -> Fraction:
    """A positive rational ``r <= sqrt(value)`` (``value > 0``), certified by exact squaring."""
    root = Fraction(math.sqrt(float(value))) * (1 - Fraction(1, 10 ** 9))
    while root * root > value:
        root /= 2
    return root


def _rational_upper_sqrt(value: Fraction) -> Fraction:
    root = Fraction(math.sqrt(float(value))) * (1 + Fraction(1, 10 ** 9)) + Fraction(1, 2 ** 60)
    while root * root < value:
        root *= 2
    return root


class _RingSplitGeometry:
    """Certified predicates of one ring_split face (RING-SPLIT production brief section 2).

    Exact for straight pieces (the arrangement's own exact station predicates); line/arc by the CAP-1 certified
    first-harmonic roots (``_chart_segment_arc_clear``); containment by the exact ``contains_loop`` route.
    Floats only skip work where their error bound is proven far below the margin (``arc_far``).
    """

    def __init__(self, domain, paths, segments, limit, ends, tolerance, check):
        self.domain, self.paths, self.segments, self.limit = domain, paths, segments, limit
        self.ends, self.tolerance, self.check = ends, tolerance, check
        self.tol = Fraction(tolerance)
        self.tol2 = self.tol * self.tol
        self.chart = ExactPlane.from_plane(domain.support)
        self.normal = self.chart.normal
        self.normal2 = exact_dot(self.normal, self.normal)

    # --- incidence -------------------------------------------------------------------------------------------
    def near(self, index, point, segment=None):
        """``point`` (exact) within tol of path ``index`` (or of ``segment``): the arrangement's own rule."""
        self.check()
        if segment is not None or index in self.segments:
            return bool(stations.point_parameters(segment if segment is not None else self.segments[index], point,
                                                  self.tolerance))
        return bool(point_parameters(self.paths[index].curve, stations.rounded(point), tolerance=self.tolerance))

    def arc_end_at(self, index, point):
        """An end of the arc ``index`` lies within tol of ``point`` (exact distance to its evaluated end)."""
        curve = self.paths[index].curve
        return any(stations.distance2(exact_vector(curve.evaluate(t)), point) <= self.tol2 for t in (0., 1.))

    # --- clearance -------------------------------------------------------------------------------------------
    def _guard(self, call):
        """Run a certified test; an undecidable case (GeometryError, overflow) is not clear. A cancellation
        propagates."""
        try:
            return bool(call())
        except GeometryError as error:
            if str(error).endswith("cancelled"):
                raise
            return False
        except (OverflowError, ZeroDivisionError, ValueError):
            return False

    def _frame(self, a, b):
        """In-plane seam frame: projected direction d', perpendicular n = N x d, and rational lower bounds of
        their lengths."""
        d = tuple(q - p for p, q in zip(a, b))
        dn = exact_dot(d, self.normal)
        dp = tuple(x - dn * y / self.normal2 for x, y in zip(d, self.normal))
        n = stations._cross(self.normal, d)
        dp2, n2 = exact_dot(dp, dp), exact_dot(n, n)
        if dp2 == 0 or n2 == 0:
            return None
        return dp, n, dp2, n2, _rational_lower_sqrt(dp2), _rational_lower_sqrt(n2)

    def arc_far(self, curve, a, frame, s_lo, s_hi, t_h):
        """Float prefilter, valid by its error bound: the arc's sweep range along each seam-frame axis lies
        outside the clearance box by more than tol plus ``_RING_SPLIT_FLOAT`` times the magnitudes involved (the
        float evaluation errs by a few ulps of them). Only then True: the arc misses the box, no certified test
        is needed. Otherwise (including any non-finite value) False and the certified test decides."""
        dp, n, _dp2, _n2, _dl, _nl = frame
        with np.errstate(all="ignore"):
            origin = np.asarray(stations.rounded(a))
            centre = np.asarray(curve.center, dtype=float) - origin
            u, v = np.asarray(curve.u_vector, dtype=float), np.asarray(curve.v_vector, dtype=float)
            magnitude = float(np.max(np.abs(origin)) + np.max(np.abs(np.asarray(curve.center, dtype=float)))
                              + np.max(np.abs(u)) + np.max(np.abs(v)))
            start, sweep = float(curve.start_angle), float(curve.sweep_angle)
            lo, hi = min(start, start + sweep), max(start, start + sweep)
            if not (math.isfinite(lo) and math.isfinite(hi)) or max(abs(lo), abs(hi)) > _FLOAT_ANGLE_WINDOW:
                return False                    # Codex RS R1 P2: no float shortcut outside the angle window
            # Angle error of every float angle below (sums, peak + k pi, the cos/sin arguments): a few ulps of the
            # largest angle involved; its effect on a value is at most amplitude * (delta + delta^2 / 2).
            delta = 16 * np.finfo(float).eps * (max(abs(lo), abs(hi)) + 4 * math.pi)
            for axis, low, high in ((n, -t_h, t_h), (dp, s_lo, s_hi)):
                vector = np.asarray(stations.rounded(axis))
                length = float(np.linalg.norm(vector))
                if not (math.isfinite(length) and length > 0 and math.isfinite(magnitude)):
                    return False
                unit = vector / length
                c0, c1, c2 = float(unit @ centre), float(unit @ u), float(unit @ v)
                peak = math.atan2(c2, c1)
                angles = [lo, hi]
                for k in range(math.floor((lo - peak) / math.pi), math.ceil((hi - peak) / math.pi) + 1):
                    if lo < peak + k * math.pi < hi:
                        angles.append(peak + k * math.pi)
                values = [c0 + c1 * math.cos(t) + c2 * math.sin(t) for t in angles]
                world_low, world_high = float(low) * length, float(high) * length
                amplitude = abs(c1) + abs(c2)
                margin = (float(self.tol) + _RING_SPLIT_FLOAT * (magnitude + abs(world_low) + abs(world_high))
                          + 2 * amplitude * (delta + delta * delta))
                if not all(math.isfinite(x) for x in (*values, world_low, world_high, margin)):
                    return False
                if min(values) > world_high + margin or max(values) < world_low - margin:
                    return True
        return False

    def arc_clear(self, index, a, b, at_a, at_b):
        """Certified: the arc ``index`` stays more than ``_RING_SPLIT_BOX`` tol (in the support plane) from the seam
        ``a``-``b``, except within ``_RING_SPLIT_END`` tol of an end it is incident to (``at_a``/``at_b``), where it
        meets the seam at most within 2 tol of that end. The box {s in [s_lo, s_hi], |t| <= t_h} in the seam frame
        (s along d', t along n) contains the tube; the arc meets none of its four sides (certified roots), an arc
        end lies certainly outside it, so the connected arc lies outside the box."""
        path = self.paths[index]
        curve = path.curve
        frame = self._frame(a, b)
        if frame is None:
            return False
        dp, n, dp2, n2, dl, nl = frame
        h, e = _RING_SPLIT_BOX * self.tol, _RING_SPLIT_END * self.tol
        t_h = h / nl
        s_lo = e / dl if at_a else -h / dl
        s_hi = 1 - e / dl if at_b else 1 + h / dl
        # s is measured in units of |d'|^2: s = (X - a) . d' / |d'|^2; the box parameter range is [s_lo, s_hi].
        if not s_lo < s_hi:
            return False
        shared = [point for point, flag in ((a, at_a), (b, at_b)) if flag]
        if shared:
            # The box leaves the first _RING_SPLIT_END tol at a shared end to the shared vertex; contacts there are
            # decided by the certified roots on the seam itself, always (Codex RS R1 P2: never skipped by the
            # prefilter, which only knows the box).
            seam = stations.Segment(a, b, derived=True)
            if not self._guard(lambda: _chart_segment_arc_clear(self.chart, seam, path, shared,
                                                                (2 * self.tol) ** 2, self.check)):
                return False
        if self.arc_far(curve, a, frame, s_lo, s_hi, t_h):
            return True

        def corner(s, t):
            return tuple(p + s * x + t * y for p, x, y in zip(a, dp, n))
        corners = (corner(s_lo, -t_h), corner(s_hi, -t_h), corner(s_hi, t_h), corner(s_lo, t_h))
        for k in range(4):
            side = stations.Segment(corners[k], corners[(k + 1) % 4], derived=True)
            if not self._guard(lambda: _chart_segment_arc_clear(self.chart, side, path, (), Fraction(0), self.check)):
                return False
        magnitude = Fraction(float(np.max(np.abs(curve.center)) + np.max(np.abs(curve.u_vector))
                                   + np.max(np.abs(curve.v_vector))))
        margin = 64 * _EPS_EXACT * magnitude + Fraction(2) ** -1070
        for t in (0., 1.):
            x = exact_vector(curve.evaluate(t))
            offset = tuple(p - q for p, q in zip(x, a))
            s_x, t_x = exact_dot(offset, dp) / dp2, exact_dot(offset, n) / n2
            if (s_x < s_lo - margin / dl or s_x > s_hi + margin / dl
                    or t_x > t_h + margin / nl or t_x < -t_h - margin / nl):
                return True
        return False

    def clear(self, a, b, excused_a, excused_b, extra=(), skip_ends=()):
        """Certified visibility of the seam ``a``-``b`` (exact points): longer than the excused end lengths; no
        junction with a boundary, trace or ``extra`` segment except, within tol of an end, with the paths
        incident there (``excused_*``: path indices, or ``("extra", k)``); every arc certified clear
        (``arc_clear``); no free end other than ``skip_ends`` within tol of it; its midpoint in the material
        (exact ``contains_loop``)."""
        seam = stations.Segment(a, b, derived=True)
        length2 = seam.length2()
        if length2 <= (2 * (_RING_SPLIT_END + _RING_SPLIT_BOX) * self.tol) ** 2:
            return False

        def excused(a_param, key):
            return ((a_param * a_param * length2 <= self.tol2 and key in excused_a)
                    or ((1 - a_param) ** 2 * length2 <= self.tol2 and key in excused_b))
        items = [(index, self.segments.get(index)) for index in range(self.limit)]
        items += [(("extra", k), segment) for k, segment in enumerate(extra)]
        for key, segment in items:
            self.check()
            if segment is not None:
                if stations.boxes_separated(seam, segment, self.tolerance):
                    continue
                for a_param, _b in stations.junctions(seam, segment, self.tolerance):
                    if not excused(a_param, key):
                        return False
            elif not self.arc_clear(key, a, b, key in excused_a, key in excused_b):
                return False
        for k, end in enumerate(self.ends):
            self.check()
            if k in skip_ends:
                continue
            if stations.point_parameters(seam, end["point"], self.tolerance):
                return False
        middle = stations.at(seam, Fraction(1, 2))
        uv = self.domain._exact_chart().uv(middle)
        return self._guard(lambda: self.domain.contains_loop(self.domain.boundaries[0], uv, self.tolerance))

    # --- junctions between pieces (components) -----------------------------------------------------------------
    def meets(self, first, second):
        """The arrangement's own junction rule between two pieces: exact for straight pairs, main's float rule
        with a straight piece or arcs. ``first``/``second`` are (segment or None, curve)."""
        (s1, c1), (s2, c2) = first, second
        self.check()
        if s1 is not None and s2 is not None:
            return (not stations.boxes_separated(s1, s2, self.tolerance)
                    and bool(stations.junctions(s1, s2, self.tolerance)))
        lo1, hi1 = c1.bounds()
        lo2, hi2 = c2.bounds()
        if np.any(hi1 < lo2 - self.tolerance) or np.any(hi2 < lo1 - self.tolerance):
            return False
        for short, other in ((s1, c2), (s2, c1)):
            if short is not None and short.length2() <= self.tol2:
                return any(point_parameters(other, stations.rounded(point), tolerance=self.tolerance)
                           for point in short)
        return bool(curve_junctions(c1, c2, tolerance=self.tolerance, cancellation_check=lambda: (self.check() or False)))


def _ring_split_seams(domain, boundaries, paths, segments, endpoints, tolerance, check, *, deferred, sources,
                      record, point_ends, extent):
    """The ring_split seams of a Plane face (RING-SPLIT production brief section 2, owner YES 2026-10-30).

    Free ends (``endpoints``, main's collection: interior trace ends and interior arrangement points) are joined
    by straight chords: the union over all ends of each end's 2 nearest certified-visible candidates (exact
    squared distances; never the two ends of one input trace or of one path). Every trace+chord component that
    reaches no boundary is split by 2 seams from existing straight-trace vertices of degree >= 2, outward along
    the trace to the first boundary hit. Declines (``_RingSplitDecline``, the face then runs main's seams
    unchanged) on: inner domain loops, other curve kinds, an exact tie between ranks 2 and 3, an end without a
    chord, crossing seams, fewer than 2 split candidates, a seam that does not clip to itself. Only
    seam endpoints are selected here; every seam is an exact segment clipped by ``_clip_line_exact`` and marked
    ``decomposition=True``, and every downstream check is unchanged. Mutates ``paths``/``segments`` only after
    every decision succeeded.
    """
    decline = _RingSplitDecline
    boundary_count, limit = len(boundaries), len(paths)
    if len(domain.boundaries) != 1:
        raise decline("domain_holes")
    if not domain._exact_curved_planar(domain.boundaries):
        raise decline("boundary_kind")
    for index in range(limit):
        kind = type(paths[index].curve)
        if (kind is LinePath and index not in segments) or kind not in (LinePath, EllipticArc):
            raise decline("curve_kind")
    tol2 = Fraction(tolerance) ** 2
    ends = []
    for k, (station, position) in enumerate(endpoints):
        point = station if station is not None else exact_vector(position)
        kind = "point" if k < point_ends else ("straight" if station is not None else "curved")
        ends.append({"point": point, "kind": kind})
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            check()
            if stations.distance2(ends[i]["point"], ends[j]["point"]) <= tol2:
                raise decline("ends_within_tolerance")
    geometry = _RingSplitGeometry(domain, paths, segments, limit, ends, tolerance, check)
    traces = range(boundary_count, limit)
    for end in ends:
        end["incident"] = [index for index in traces if geometry.near(index, end["point"])]
        end["sources"] = {sources.get(index, -1 - index) for index in end["incident"]}

    # 1. ranking with the same-trace rule; 2. certified visibility; 3. order-free selection
    visible = {}

    def is_visible(i, j):
        key = (min(i, j), max(i, j))
        if key not in visible:
            a, b = ends[key[0]], ends[key[1]]
            visible[key] = geometry.clear(a["point"], b["point"], set(a["incident"]), set(b["incident"]),
                                          skip_ends=key)
        return visible[key]

    chords = set()
    for i, end in enumerate(ends):
        candidates = []
        for j, other in enumerate(ends):
            check()
            if j == i or end["sources"] & other["sources"]:
                continue                                 # same input trace or one path: never chorded
            candidates.append((stations.distance2(end["point"], other["point"]), j))
        candidates.sort()
        chosen = []
        for distance2, j in candidates:
            check()
            if len(chosen) == 2 and distance2 > chosen[1][0]:
                break
            if not is_visible(i, j):
                continue
            if len(chosen) == 2:
                raise decline("tie")                     # an exact tie between ranks 2 and 3
            chosen.append((distance2, j))
        if not chosen:
            raise decline("end_without_chord")
        chords.update((min(i, j), max(i, j)) for _d, j in chosen)
    chords = sorted(chords)
    chord_segments = [stations.Segment(ends[i]["point"], ends[j]["point"], derived=True) for i, j in chords]
    for x in range(len(chords)):
        for y in range(x + 1, len(chords)):
            check()
            if not _seams_meet_only_at_shared_ends(chord_segments[x], chord_segments[y],
                                                   set(chords[x]) & set(chords[y]), tolerance):
                raise decline("chord_crossing")

    # 4. crossing-aware components (boundary, clipped traces, chords; the arrangement's own junctions)
    pieces = [(segments.get(index), paths[index].curve) for index in traces]
    pieces += [(segment, stations.to_line(segment)) for segment in chord_segments]
    parent = list(range(len(pieces)))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    boundary_pieces = [(segments.get(index), paths[index].curve) for index in range(boundary_count)]
    touching = [False] * len(pieces)
    try:
        for x in range(len(pieces)):
            touching[x] = any(geometry.meets(pieces[x], boundary) for boundary in boundary_pieces)
            for y in range(x + 1, len(pieces)):
                if find(x) != find(y) and geometry.meets(pieces[x], pieces[y]):
                    parent[max(find(x), find(y))] = min(find(x), find(y))
    except GeometryError as error:
        if str(error).endswith("cancelled"):
            raise
        raise decline("component_junction") from None
    roots = sorted({find(k) for k in range(len(pieces))})
    reaching = {find(k) for k in range(len(pieces)) if touching[k]}

    # 5. split every component that reaches no boundary with exactly 2 seams
    point_stations = [end["point"] for end in ends if end["kind"] == "point"]
    extensions = []
    for root in roots:
        if root in reaching:
            continue
        members = [k for k in range(len(pieces)) if find(k) == root]
        candidates = []
        for k in members:
            if k >= len(traces) or pieces[k][0] is None:
                continue                                 # chords and curved traces are never sources
            index = boundary_count + k
            segment = segments[index]
            for t in (0, 1):
                check()
                vertex, other = segment[t], segment[1 - t]
                if any(stations.distance2(vertex, point) <= tol2 for point in point_stations):
                    continue
                degree = sum(1 for m in members if (geometry.near(boundary_count + m, vertex) if m < len(traces)
                                                    else geometry.near(None, vertex, pieces[m][0])))
                if degree < 2:
                    continue
                hit = _ring_split_extension(geometry, boundaries, segments, vertex, other, members, traces,
                                            boundary_count, chord_segments, extent)
                if hit is not None:
                    candidates.append((stations.distance2(vertex, hit), len(candidates), vertex, hit))
        if not candidates:
            raise decline("split_candidates")
        first = min(candidates, key=lambda item: (item[0], item[1]))
        others = [item for item in candidates if stations.distance2(item[2], first[2]) > tol2]
        if not others:
            raise decline("split_candidates")
        second = min(others, key=lambda item: (-stations.distance2(item[2], first[2]), item[1]))
        extensions.extend((first, second))
    extension_segments = [stations.Segment(vertex, hit, derived=True) for _d, _o, vertex, hit in extensions]
    for x in range(len(extension_segments)):
        for y in range(x + 1, len(extension_segments)):
            check()
            if not _seams_meet_only_at_shared_ends(extension_segments[x], extension_segments[y], set(), tolerance):
                raise decline("extension_crossing")

    # 6. clip every seam (exactly one piece, itself) before any mutation
    made = []
    for seam in (*chord_segments, *extension_segments):
        clipped = _clip_line_exact(domain, stations.to_line(seam), tolerance, check, segment=seam, deferred=deferred)
        if (len(clipped) != 1 or clipped[0][0] != seam[0]
                or stations.distance2(clipped[0][1], seam[1]) > tol2):
            raise decline("clip")
        made.append(clipped[0])
    for piece in made:
        segments[len(paths)] = piece
        paths.append(ArrangementPath(stations.to_line(piece), decomposition=True))
    from .runtime_diagnostics import _increment
    _increment("ring_split_applied")
    _increment("ring_split_chords", len(chord_segments))
    _increment("ring_split_extensions", len(extension_segments))
    shortest = min(piece.length2() for piece in made)
    if record is not None:
        record["ring_split"] = True
        record["ring_split_stats"] = {"face_id": domain.face_id, "free_ends": len(ends),
                                      "chords": len(chord_segments),
                                      "split_components": len(extension_segments) // 2,
                                      "shortest_seam": math.sqrt(float(shortest))}


def _ring_split_new_boundary_vertices(domain, arrangement, tolerance, cancellation_check):
    """Count accepted boundary vertices absent from the input boundary, with main's vertex rule."""
    boundary = [path.curve for loop in domain.boundaries for path in loop]
    seen = [exact_vector(curve.evaluate(t)) for curve in boundary for t in (0., 1.)]
    straight = {i: stations.segment_of(curve) for i, curve in enumerate(boundary) if type(curve) is LinePath}
    tol2 = Fraction(tolerance) ** 2
    count = 0
    for path in arrangement.paths:
        for t in (0., 1.):
            if cancellation_check is not None and cancellation_check():
                raise GeometryError("intersection arrangement cancelled")
            point = exact_vector(path.curve.evaluate(t))
            if any(stations.distance2(point, old) <= tol2 for old in seen):
                continue
            if any(stations.point_parameters(straight[i], point, tolerance) if i in straight
                   else point_parameters(curve, stations.rounded(point), tolerance=tolerance)
                   for i, curve in enumerate(boundary)):
                seen.append(point)
                count += 1
    return count


def _seams_meet_only_at_shared_ends(first, second, shared, tolerance):
    """Exact: two seams have no junction except, when they share an end (``shared`` non-empty), within tol of it on
    both."""
    if stations.boxes_separated(first, second, tolerance):
        return True
    tol2 = Fraction(tolerance) ** 2
    l1, l2 = first.length2(), second.length2()
    common = [(s, t) for s in (0, 1) for t in (0, 1) if shared and first[s] == second[t]]
    for a, b in stations.junctions(first, second, tolerance):
        if not any((a - s) ** 2 * l1 <= tol2 and (b - t) ** 2 * l2 <= tol2 for s, t in common):
            return False
    return True


def _ring_split_extension(geometry, boundaries, segments, vertex, other, members, traces, boundary_count,
                          chord_segments, extent):
    """The seam from ``vertex`` outward along its straight trace (away from ``other``) to the first straight
    boundary hit, if that seam is certified clear (``clear``: every path, every chord, every arc; incident
    pieces excused at ``vertex``, the hit boundary paths at the hit). None otherwise."""
    tolerance, tol2 = geometry.tolerance, geometry.tol2
    direction = tuple(p - q for p, q in zip(vertex, other))
    length2 = exact_dot(direction, direction)
    if length2 == 0:
        return None
    scale = 2 * Fraction(extent) / _rational_lower_sqrt(length2)
    ray = stations.Segment(vertex, tuple(p + scale * d for p, d in zip(vertex, direction)), derived=True)
    ray_length2 = ray.length2()
    best = None
    for index in range(len(boundaries)):
        geometry.check()
        segment = segments.get(index)
        if segment is None or stations.boxes_separated(ray, segment, tolerance):
            continue
        for a, _b in stations.junctions(ray, segment, tolerance):
            if a * a * ray_length2 > tol2 and (best is None or a < best):
                best = a
    if best is None:
        return None
    hit = stations.at(ray, best)
    excused_vertex = {boundary_count + m for m in members if m < len(traces)
                      and geometry.near(boundary_count + m, vertex)}
    excused_vertex |= {("extra", k) for k, segment in enumerate(chord_segments)
                       if geometry.near(None, vertex, segment)}
    excused_hit = {index for index in range(len(boundaries)) if geometry.near(index, hit)}
    if not geometry.clear(vertex, hit, excused_vertex, excused_hit, extra=chord_segments):
        return None
    return hit


def _exact_outgoing_direction(chart, edge_segments, item):
    start, end = edge_segments[item[2]]
    vector = tuple(b - a for a, b in zip(start, end)) if item[3] else tuple(a - b for a, b in zip(start, end))
    return chart.uv_direction(vector)


def _compare_outgoing(chart, edge_segments, first, second) -> int:
    """Counterclockwise order of two straight outgoing edges from the chart's +u axis, exactly.

    Directions with ``v > 0`` or (``v == 0`` and ``u > 0``) come first (angles
    in ``[0, pi)``), then by the sign of the cross product; exactly equal
    directions fall back to main's tie key ``(curvature, index, forward)``.
    """
    (ua, va), (ub, vb) = (_exact_outgoing_direction(chart, edge_segments, item) for item in (first, second))
    half_a = 0 if va > 0 or (va == 0 and ua > 0) else 1
    half_b = 0 if vb > 0 or (vb == 0 and ub > 0) else 1
    if half_a != half_b:
        return half_a - half_b
    cross = ua * vb - va * ub
    if cross != 0:
        return -1 if cross > 0 else 1
    key_a, key_b = ((0. if item[1] is None else item[1], item[2:]) for item in (first, second))
    return (key_a > key_b) - (key_a < key_b)


def _exact_loop_area(chart, pieces) -> Fraction:
    """Main's ``planar_loop_area`` for straight pieces, on exact stations.

    The sum over the pieces of ``cross(p(start), p(end)) / 2`` with ``p`` the
    chart coordinates relative to the first piece's start -- main's formula
    (it does not assume that consecutive pieces share their stations exactly;
    tolerance-merged vertices keep their own stations).
    """
    anchor = pieces[0][0]
    total = Fraction(0)
    for start, end in pieces:
        a = chart.uv_direction(tuple(x - y for x, y in zip(start, anchor)))
        b = chart.uv_direction(tuple(x - y for x, y in zip(end, anchor)))
        total += a[0] * b[1] - a[1] * b[0]
    return total / 2


def _exact_planar_cells(domain, chains, edges, edge_segments, tolerance, native_area_tolerance, check, *,
                        boundary_uses=None):
    """Main's cell phase on exact stations for an all-straight planar arrangement (R1b step 2d, D3/D5).

    An exact replica of main's rules, so that no decision depends on the
    rounding of evaluations or charts: cycle areas by main's formula on the
    pieces' exact stations, the ``|area| <= tol^2`` drop, main's probe
    (``32 tol`` physical along the chart left normal at the first piece's
    midpoint; the physical length is the correctly rounded norm of the exact
    world normal), main's tolerance-based material test and hole ownership
    (exact containment on the exact loops) and the conservation check, all
    in exact arithmetic. The probe is *not* certified to lie in its cell (main
    does not certify it either; a certificate needs an exactly closed planar
    embedding, which tolerance-merged vertices do not provide -- open item T-b).
    """
    chart = ExactPlane.from_plane(domain.support)
    u_vector, v_vector = exact_vector(domain.support.u_vector), exact_vector(domain.support.v_vector)

    def pieces(chain):
        return [edge_segments[e] if forward else edge_segments[e][::-1] for e, forward in chain]

    def probe_of(chain):
        start, end = pieces(chain)[0]
        middle = chart.uv(tuple((a + b) / 2 for a, b in zip(start, end)))
        du, dv = chart.uv_direction(tuple(b - a for a, b in zip(start, end)))
        normal = (-dv, du)
        world = tuple(normal[0] * a + normal[1] * b for a, b in zip(u_vector, v_vector))
        length = Fraction(correctly_rounded_sqrt(exact_dot(world, world)))
        if length == 0:
            raise GeometryError("arrangement endpoint needs a regular curve chart")
        scale = 32 * Fraction(tolerance) / length                 # left_probe(middle, tangent, 2 tol)
        return (middle[0] + scale * normal[0], middle[1] + scale * normal[1])

    def straight_loop(chain):
        return tuple(ArrangementPath(LinePath(*piece)) for piece in pieces(chain))

    tol4 = Fraction(tolerance) ** 4
    cycles = []
    for chain in chains:
        check()
        area = _exact_loop_area(chart, pieces(chain))
        if area * area <= tol4:                                  # |area| <= tol^2
            continue
        probe = probe_of(chain)
        material = (domain.contains_loop(domain.boundaries[0], probe, tolerance, boundary=False)
                    and not any(domain.contains_loop(hole, probe, tolerance, boundary=True)
                                for hole in domain.boundaries[1:]))
        if material:
            cycles.append((chain, area, probe))
    positive = [item for item in cycles if item[1] > 0]
    holes = [[] for _ in positive]
    for chain, area, probe in cycles:
        if area >= 0:
            continue
        def contains(outer):
            loop = straight_loop(outer)
            return _contains_loop_exact(chart, loop, probe, tolerance, boundary=False,
                                        junctions=domain._junction_rule_applies_to(loop, probe, tolerance))

        containers = [i for i, (outer, _area, _probe) in enumerate(positive) if contains(outer)]
        if not containers:
            raise GeometryError("arrangement hole has no material owner")
        owner = min(containers, key=lambda i: positive[i][1])
        holes[owner].append(chain)
    cells = tuple(ArrangementCell(chain, tuple(holes[index])) for index, (chain, _area, _probe) in enumerate(positive))

    def boundary_area(loop):
        return _exact_loop_area(chart, [stations.segment_of(path.curve) for path in loop])
    outer_area = boundary_area(domain.boundaries[0])
    original = abs(outer_area) - sum(abs(boundary_area(loop)) for loop in domain.boundaries[1:])
    if boundary_uses is not None:
        # E2 (S9): the cells partition the re-anchored domain, so conservation compares with the
        # re-anchored loops' exact areas; their deformation from the stored loops is bounded by
        # 2 tol * perimeter (owner Q-b), refused otherwise.
        loop_of, first = [], 0
        for loop in domain.boundaries:
            loop_of.append(range(first, first + len(loop)))
            first += len(loop)
        anchored = []
        for paths_range in loop_of:
            pieces = [edge_segments[index] if same else edge_segments[index][::-1]
                      for path_index, index, same in boundary_uses if path_index in paths_range]
            anchored.append(_exact_loop_area(chart, pieces) if pieces else Fraction(0))
        perimeter = sum(math.sqrt(float(stations.segment_of(path.curve).length2()))
                        for loop in domain.boundaries for path in loop)
        stored_areas = [outer_area] + [boundary_area(loop) for loop in domain.boundaries[1:]]
        if any(abs(float(a - b)) > 2 * tolerance * perimeter * (1 + 1e-9) + 1e-300
               for a, b in zip(anchored, stored_areas)):
            raise GeometryError("arrangement deformation exceeds the tolerance contract")
        original = abs(anchored[0]) - sum(abs(value) for value in anchored[1:])
    retained = sum((item[1] for item in cycles), Fraction(0))
    if not cells or abs(original - retained) > Fraction(native_area_tolerance):
        raise GeometryError("arrangement failed material conservation")
    return cells, float(retained), outer_area

def _segments_meet(p, q, r, t) -> bool:
    """Closed 2-D segments ``[p, q]`` and ``[r, t]`` share a point (exact)."""
    def orient(a, b, c):
        value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (value > 0) - (value < 0)

    def on(a, b, c):                                   # c on [a, b], given collinear
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
    o1, o2, o3, o4 = orient(p, q, r), orient(p, q, t), orient(r, t, p), orient(r, t, q)
    if o1 != o2 and o3 != o4 and 0 not in (o1, o2, o3, o4):
        return True
    return ((o1 == 0 and on(p, q, r)) or (o2 == 0 and on(p, q, t))
            or (o3 == 0 and on(r, t, p)) or (o4 == 0 and on(r, t, q)))


def _edges_conflict(first, second, first_vertices, second_vertices) -> bool:
    """Whether two re-anchored straight edges (chart points) violate a planar embedding.

    Edges may meet only at shared vertices. Sharing one vertex, they conflict
    when collinear and pointing the same way (overlap, or one containing the
    other's far end); sharing none, when their closed segments meet at all
    (proper crossing, T-junction, collinear overlap).
    """
    shared = set(first_vertices) & set(second_vertices)
    if len(shared) == 2:
        return True                                    # duplicates are merged before; a second copy conflicts
    if len(shared) == 1:
        (vertex,) = shared
        p = first[first_vertices.index(vertex)]
        q = first[1 - first_vertices.index(vertex)]
        r = second[1 - second_vertices.index(vertex)]
        cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        dot = (q[0] - p[0]) * (r[0] - p[0]) + (q[1] - p[1]) * (r[1] - p[1])
        return cross == 0 and dot > 0
    return _segments_meet(first[0], first[1], second[0], second[1])


def _close_embedding(domain, vertices, lookup, stored_of, edges, edge_segments, endpoints_by_edge, check):
    """Representatives, re-anchoring and the conservative closure check (T-b/D8 slice E2: S5, S6, S9).

    Every vertex gets one exact position: the stored face vertex in its
    cluster when there is one (owner Q-a), else its first station; two stored
    vertices in one cluster refuse. Every straight edge becomes the segment
    between its vertices' positions (stored coordinates = their correct
    rounding). Distinct vertices must keep distinct exact and stored
    positions. The re-anchored edges must form a planar embedding: any
    crossing, T-junction or overlap refuses ("arrangement not closable within
    tolerance") -- the conservative policy (owner Q-g). Inputs must lie on the
    support within tol (S9).
    """
    chart = ExactPlane.from_plane(domain.support)
    normal = chart.normal
    bound2 = Fraction(lookup.tolerance) ** 2 * exact_dot(normal, normal)
    offset = exact_dot(normal, chart.origin)
    representatives = []
    for index in range(len(vertices)):
        stored = stored_of.get(index, {})
        loops_seen = [corner[0] for corner in stored]
        if len(set(loops_seen)) != len(loops_seen):
            # two corners of one loop in one cluster would collapse its edge (main: start == end)
            raise GeometryError("two stored face vertices within one tolerance cluster")
        # corners of different loops may touch (touching holes): the earliest loop's corner
        point = stored[min(stored)] if stored else lookup.exact[index]
        residual = exact_dot(normal, point) - offset
        if residual * residual > bound2:
            raise GeometryError("material domain input off its support")
        representatives.append(point)
    exact_seen, rounded_seen = {}, {}
    for index, point in enumerate(representatives):
        rounded = stations.rounded(point)
        if point in exact_seen or rounded in rounded_seen:
            raise GeometryError("arrangement not closable within tolerance")
        exact_seen[point] = rounded_seen[rounded] = index
        vertices[index] = np.asarray(rounded)
    for index, (start, end) in enumerate(endpoints_by_edge):
        if index in edge_segments:
            segment = stations.Segment(representatives[start], representatives[end], derived=True)
            edge_segments[index] = segment
            edges[index] = replace(edges[index], curve=stations.to_line(segment))
    uv = [chart.uv(point) for point in representatives]
    straight = sorted(edge_segments)
    if len(straight) < 2:
        return
    ends = np.array([[[float(c) for c in uv[endpoints_by_edge[index][k]]] for k in (0, 1)] for index in straight])
    lo, hi = ends.min(axis=1), ends.max(axis=1)
    pad = 4 * _EPS * np.maximum(np.abs(lo), np.abs(hi)) + 1e-300
    lo, hi = lo - pad, hi + pad
    for i, first in enumerate(straight):
        check()
        candidates = np.flatnonzero(np.all((lo[i + 1:] <= hi[i]) & (hi[i + 1:] >= lo[i]), axis=1)) + i + 1
        first_vertices = endpoints_by_edge[first]
        first_points = (uv[first_vertices[0]], uv[first_vertices[1]])
        for j in candidates:
            second = straight[j]
            second_vertices = endpoints_by_edge[second]
            if _edges_conflict(first_points, (uv[second_vertices[0]], uv[second_vertices[1]]),
                               first_vertices, second_vertices):
                raise GeometryError("arrangement not closable within tolerance")


def _shoelace(points) -> Fraction:
    """Exact signed area of a closed polygon of exact chart points."""
    return sum((a[0] * b[1] - a[1] * b[0] for a, b in zip(points, points[1:] + points[:1])), Fraction(0)) / 2


def _certified_planar_cells(domain, chains, edges, edge_segments, endpoints_by_edge, boundary_uses,
                            tolerance, native_area_tolerance, check):
    """Cells of a closed planar embedding, decided combinatorially (T-b/D8 slice E3: S8, S9).

    The embedding is closed and planar (E2), so faces are exact regions:
    * validity (typed "invalid material domain"): every loop simple on its
      stored stations and after re-anchoring (no vertex visited twice),
      non-zero area, no coincident loop occurrences (owner Q-c), and open-edge
      containment (hole-edge midpoints strictly inside the outer loop and
      outside other holes; outer-edge midpoints strictly outside every hole);
    * hole ownership: the open horizontal segment leaving a negative cycle's
      leftmost vertex toward -U lies in the face on its left; the nearest
      hit (an edge interior: the half-edge with the vertex on its left; a
      vertex: the cycle of the wedge containing +U there) names that face;
    * material by parity over the faces: the unbounded face is not material,
      crossing an edge flips the state iff its boundary multiplicity is odd;
    * exact areas, main's |area| <= tol^2 sliver drop (owner Q-d), the exact
      partition identity and main's conservation check.
    Main's probe is not used.
    """
    from .exact_predicates import Outcome, point_in_polygon
    from .planar_exact import region_is_simple
    chart = ExactPlane.from_plane(domain.support)
    vertex_count = 1 + max(max(pair) for pair in endpoints_by_edge) if endpoints_by_edge else 0
    vertex_uv = [None] * vertex_count
    for index, (start, end) in enumerate(endpoints_by_edge):
        a, b = edge_segments[index]
        vertex_uv[start], vertex_uv[end] = chart.uv(a), chart.uv(b)

    def invalid():
        return GeometryError("invalid material domain")

    # -- validity
    multiplicity = {}
    for _path, index, _same in boundary_uses:
        multiplicity[index] = multiplicity.get(index, 0) + 1
    if any(count > 1 for count in multiplicity.values()):
        raise invalid()
    loops_uv, first = [], 0
    for loop in domain.boundaries:
        stored = [chart.uv(stations.segment_of(path.curve)[0]) for path in loop]
        if not region_is_simple([stored]):
            raise invalid()
        uses = [(index, same) for path, index, same in boundary_uses if first <= path < first + len(loop)]
        sequence = [endpoints_by_edge[index][0 if same else 1] for index, same in uses]
        if len(set(sequence)) != len(sequence) or len(sequence) < 3:
            raise invalid()
        polygon = [vertex_uv[v] for v in sequence]
        if _shoelace(polygon) == 0:
            raise invalid()
        loops_uv.append((polygon, uses))
        first += len(loop)

    def midpoint(index):
        a, b = (vertex_uv[v] for v in endpoints_by_edge[index])
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    outer_polygon, outer_uses = loops_uv[0]
    # S9 (ii): the re-anchored loops deform the stored ones by at most 2 tol x perimeter (owner Q-b).
    perimeter = sum(math.sqrt(float(stations.segment_of(path.curve).length2()))
                    for loop in domain.boundaries for path in loop)
    bound = Fraction(2 * tolerance * perimeter * (1 + 1e-9))
    jacobian2 = exact_dot(chart.normal, chart.normal)          # world area = chart area * |u x v|
    for (polygon, _uses), loop in zip(loops_uv, domain.boundaries):
        stored_area = _exact_loop_area(chart, [stations.segment_of(path.curve) for path in loop])
        difference = abs(_shoelace(polygon)) - abs(stored_area)
        if difference * difference * jacobian2 > bound * bound:
            raise GeometryError("arrangement deformation exceeds the tolerance contract")
    for k, (polygon, uses) in enumerate(loops_uv[1:], start=1):
        for index, _same in uses:
            point = midpoint(index)
            if point_in_polygon(point, outer_polygon) is not Outcome.ABOVE:
                raise invalid()
            if any(point_in_polygon(point, other) is not Outcome.BELOW
                   for j, (other, _uses) in enumerate(loops_uv[1:], start=1) if j != k):
                raise invalid()
    for index, _same in outer_uses:
        point = midpoint(index)
        if any(point_in_polygon(point, hole) is not Outcome.BELOW for hole, _uses in loops_uv[1:]):
            raise invalid()

    # -- cycles and the half-edge -> cycle map
    cycle_of = {}
    areas, polygons = [], []
    for c, chain in enumerate(chains):
        for item in chain:
            cycle_of[item] = c
        polygon = [vertex_uv[endpoints_by_edge[e][0 if forward else 1]] for e, forward in chain]
        polygons.append(polygon)
        areas.append(_shoelace(polygon))

    outgoing = {}
    for index, (start, end) in enumerate(endpoints_by_edge):
        outgoing.setdefault(start, []).append((index, True))
        outgoing.setdefault(end, []).append((index, False))

    def direction(half):
        index, forward = half
        a, b = (vertex_uv[v] for v in endpoints_by_edge[index])
        return (b[0] - a[0], b[1] - a[1]) if forward else (a[0] - b[0], a[1] - b[1])

    def angle_key(half):
        du, dv = direction(half)
        return 0 if dv > 0 or (dv == 0 and du > 0) else 1

    def ccw(first, second):
        (ua, va), (ub, vb) = direction(first), direction(second)
        ha, hb = angle_key(first), angle_key(second)
        if ha != hb:
            return ha - hb
        cross = ua * vb - va * ub
        return -1 if cross > 0 else 1 if cross < 0 else 0

    def wedge_cycle(w):
        # The face in the wedge at w containing +U: left of the outgoing half-edge pointing exactly
        # +U if there is one (the wedge above it), else left of the last outgoing half-edge.
        halves = sorted(outgoing.get(w, ()), key=functools.cmp_to_key(ccw))
        if not halves:
            raise GeometryError("arrangement ownership ray met an isolated vertex")
        du, dv = direction(halves[0])
        chosen = halves[0] if (dv == 0 and du > 0) else halves[-1]
        return cycle_of[chosen]

    owner_cache = {}

    def owner(c):
        """The positive cycle bounding the face on the left of negative cycle ``c`` (None: unbounded)."""
        if c in owner_cache:
            return owner_cache[c]
        chain = chains[c]
        start_vertices = [endpoints_by_edge[e][0 if forward else 1] for e, forward in chain]
        v = min(start_vertices, key=lambda w: (vertex_uv[w][0], vertex_uv[w][1]))
        uv_v, vv = vertex_uv[v], vertex_uv[v][1]
        best = None                                   # (U of the hit, kind, payload)
        for w in range(vertex_count):
            if w == v or vertex_uv[w] is None:
                continue
            if vertex_uv[w][1] == vv and vertex_uv[w][0] < uv_v[0] and (best is None or vertex_uv[w][0] > best[0]):
                best = (vertex_uv[w][0], "vertex", w)
        for index, (a_id, b_id) in enumerate(endpoints_by_edge):
            check()
            if v in (a_id, b_id):
                continue
            a, b = vertex_uv[a_id], vertex_uv[b_id]
            if not (min(a[1], b[1]) < vv < max(a[1], b[1])):
                continue
            u = a[0] + (vv - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if u < uv_v[0] and (best is None or u > best[0]):
                best = (u, "edge", index)
        if best is None:
            result = None
        else:
            _u, kind, payload = best
            if kind == "vertex":
                hit = wedge_cycle(payload)
            else:
                a, b = (vertex_uv[x] for x in endpoints_by_edge[payload])
                left = (b[0] - a[0]) * (uv_v[1] - a[1]) - (b[1] - a[1]) * (uv_v[0] - a[0])
                hit = cycle_of[(payload, left > 0)]
            result = hit if areas[hit] > 0 else owner(hit)
        owner_cache[c] = result
        return result

    # -- faces and parity
    face_of_cycle = {c: (c if areas[c] > 0 else owner(c)) for c in range(len(chains))}
    material = {None: False}
    pending = [None]
    neighbours = {}
    for index in range(len(edges)):
        f1, f2 = face_of_cycle[cycle_of[(index, True)]], face_of_cycle[cycle_of[(index, False)]]
        flip = multiplicity.get(index, 0) % 2 == 1
        if f1 == f2 and flip:
            raise invalid()
        neighbours.setdefault(f1, []).append((f2, flip))
        neighbours.setdefault(f2, []).append((f1, flip))
    while pending:
        face = pending.pop()
        for other, flip in neighbours.get(face, ()):
            state = material[face] != flip
            if other in material:
                if material[other] != state:
                    raise invalid()
                continue
            material[other] = state
            pending.append(other)

    # -- cells, areas, conservation
    tol4 = Fraction(tolerance) ** 4
    positive = [c for c in range(len(chains)) if areas[c] > 0 and material.get(c, False)
                and areas[c] * areas[c] > tol4]
    index_of = {c: k for k, c in enumerate(positive)}
    holes = [[] for _ in positive]
    retained = sum((areas[c] for c in positive), Fraction(0))
    for c in range(len(chains)):
        if areas[c] < 0 and areas[c] * areas[c] > tol4:
            face = face_of_cycle[c]
            if face is not None and face in index_of:
                holes[index_of[face]].append(chains[c])
                retained += areas[c]
    cells = tuple(ArrangementCell(chains[c], tuple(holes[index_of[c]])) for c in positive)
    outer_area = _shoelace(outer_polygon)
    original = abs(outer_area) - sum(abs(_shoelace(polygon)) for polygon, _uses in loops_uv[1:])
    partition = sum((areas[c] for c in range(len(chains))
                     if material.get(face_of_cycle[c], False) and (areas[c] > 0 or face_of_cycle[c] is not None)),
                    Fraction(0))
    if partition != original:
        raise GeometryError("arrangement failed material conservation")
    stored_outer = _exact_loop_area(chart, [stations.segment_of(path.curve) for path in domain.boundaries[0]])
    if not cells or abs(original - retained) > Fraction(native_area_tolerance):
        raise GeometryError("arrangement failed material conservation")
    return cells, float(retained), stored_outer if stored_outer != 0 else outer_area


def _check_support(domain, points, tolerance):
    chart = ExactPlane.from_plane(domain.support)
    bound2 = Fraction(tolerance) ** 2 * exact_dot(chart.normal, chart.normal)
    offset = exact_dot(chart.normal, chart.origin)
    for point in points:
        residual = exact_dot(chart.normal, point) - offset
        if residual * residual > bound2:
            raise GeometryError("material domain input off its support")


def loop_lobes(sequence, coordinate):
    """Split a closed vertex walk into simple lobes at repeated vertices; their signed areas.

    ``sequence`` lists the walk's vertices (any hashable identity), ``coordinate``
    maps a vertex to exact chart coordinates. A weakly simple walk (E3 absorbs a
    touching hole into the outer walk) splits into its outer and hole lobes.
    """
    stack, lobes = [], []
    for vertex in list(sequence) + [sequence[0]]:
        if vertex in stack:
            start = stack.index(vertex)
            lobe = stack[start:]
            if len(lobe) >= 3:
                lobes.append(_shoelace([coordinate(v) for v in lobe]))
            del stack[start + 1:]
        else:
            stack.append(vertex)
    return lobes


def expected_cell_signatures(arrangement):
    """Each cell loop's (winding, lobe signs) from the arrangement's own geometry, as walked.

    Compared with the persisted loops recorded before application reverses the
    loops of a clockwise stored face, so no orientation flip applies here.
    """
    chart = ExactPlane.from_plane(arrangement.support)

    def walk(loop):
        starts = []
        for index, forward in loop:
            curve = arrangement.paths[index].curve
            starts.append(tuple(curve.start) if forward else tuple(curve.end))
        coordinate = lambda key: chart.uv(exact_vector(key))
        area = _shoelace([coordinate(key) for key in starts])
        return (area > 0, sorted(lobe > 0 for lobe in loop_lobes(starts, coordinate)))
    return [tuple(walk(list(loop)) for loop in (cell.outer, *cell.holes)) for cell in arrangement.cells]


class _CellBoxIndex:
    """Conservative ordered candidates for the existing closed-box predicate.

    This only indexes the already padded float boxes. Leaves may return extra
    indices; the caller still applies its original comparisons and exact tests.
    Non-finite data and small collections retain the original scan. No chart,
    rounding, padding, narrow-phase predicate or inter-cell order changes.
    """

    def __init__(self, boxes):
        self.count = len(boxes)
        self.root = None
        if not 32 <= self.count <= 100000:
            return
        try:
            bounds = [tuple(float(value) for point in box for value in point) for box in boxes]
            if any(len(row) != 4 or not all(math.isfinite(value) for value in row)
                   or row[0] > row[2] or row[1] > row[3] for row in bounds):
                return

            def build(indices, axis):
                low_x = min(bounds[i][0] for i in indices)
                low_y = min(bounds[i][1] for i in indices)
                high_x = max(bounds[i][2] for i in indices)
                high_y = max(bounds[i][3] for i in indices)
                if len(indices) <= 8:
                    return (low_x, low_y, high_x, high_y, None, None, indices)
                indices.sort(key=lambda i: bounds[i][axis])
                middle = len(indices) // 2
                return (low_x, low_y, high_x, high_y,
                        build(indices[:middle], 1 - axis), build(indices[middle:], 1 - axis), None)

            self.root = build(list(range(self.count)), 0)
        except MemoryError:
            # The optional acceleration must not require an extra allocation
            # to succeed where the existing scan could proceed.
            self.root = None

    def candidates(self, x, y):
        if self.root is None or not (math.isfinite(x) and math.isfinite(y)):
            return range(self.count)
        try:
            found = []
            stack = [self.root]
            while stack:
                node = stack.pop()
                if not (node[0] <= x <= node[2] and node[1] <= y <= node[3]):
                    continue
                if node[6] is not None:
                    found.extend(node[6])
                else:
                    stack.extend((node[4], node[5]))
            found.sort()
            return found
        except MemoryError:
            return range(self.count)


def certify_persisted_cells(support, loops, edge_ends, position, check=lambda: None, expected=None):
    """Re-certify the persisted cells of a certified arrangement (T-b/D8 slice E2a, S10).

    ``loops`` are the applied cells as ``(outer, holes)`` lists of
    ``(edge id, forward)``; ``edge_ends(edge)`` gives the current model vertex
    ids of a straight edge; ``position(vertex)`` its stored doubles. Called after
    the whole batch's vertex mapping. On the exact chart of the stored
    coordinates the cells must form a planar subdivision:
    * no collapsed edge; the edges form a planar embedding (no crossing,
      T-junction or overlap);
    * each oriented edge is used at most once (adjacent cells traverse a
      shared edge in opposite directions; equal use means overlapping cells);
    * every loop has non-zero area; outer loops share one sign, holes have
      the opposite one (loops may touch themselves at a vertex, as E3's walk
      produces for touching holes);
    * nesting: the midpoint of every edge of a cell's loops that is not an
      edge of another cell lies outside that other cell's region (outer loop
      minus holes); every hole lies inside its own outer loop and outside the
      cell's other holes.
    Raises ``GeometryError("certified embedding not preserved on application (...)")``.
    """
    from .exact_predicates import Outcome, point_in_polygon
    chart = ExactPlane.from_plane(support)

    def failure(reason):
        return GeometryError(f"certified embedding not preserved on application ({reason})")
    uv = {}

    def point(vertex):
        if vertex not in uv:
            uv[vertex] = chart.uv(exact_vector(position(vertex)))
        return uv[vertex]

    edges = sorted({edge for outer, holes in loops for loop in (outer, *holes) for edge, _ in loop})
    try:
        ends = {edge: tuple(edge_ends(edge)) for edge in edges}
    except KeyError:
        raise failure("edge removed") from None
    if any(a == b or point(a) == point(b) for a, b in ends.values()):
        raise failure("collapsed edge")
    floats = {edge: np.array([[float(c) for c in point(v)] for v in ends[edge]]) for edge in edges}
    if len(edges) > 1:
        boxes = np.array([floats[edge] for edge in edges])
        lo, hi = boxes.min(axis=1), boxes.max(axis=1)
        pad = 4 * _EPS * np.maximum(np.abs(lo), np.abs(hi)) + 1e-300
        lo, hi = lo - pad, hi + pad
        for i, first in enumerate(edges):
            check()
            for j in np.flatnonzero(np.all((lo[i + 1:] <= hi[i]) & (hi[i + 1:] >= lo[i]), axis=1)) + i + 1:
                second = edges[j]
                if _edges_conflict(tuple(point(v) for v in ends[first]), tuple(point(v) for v in ends[second]),
                                   ends[first], ends[second]):
                    raise failure("edges cross or overlap")
    used = set()
    for outer, holes in loops:
        in_cell = set()
        for loop in (outer, *holes):
            for edge, forward in loop:
                if (edge, forward) in used:
                    raise failure("overlapping cells")
                if edge in in_cell:
                    raise failure("slit in a cell")        # one edge both ways in one cell
                used.add((edge, forward))
                in_cell.add(edge)

    def start_of(item):
        edge, forward = item
        return ends[edge][0 if forward else 1]

    def polygon(loop):
        if len(loop) < 3:
            raise failure("degenerate loop")
        return [point(start_of(item)) for item in loop]

    cells = []
    for outer, holes in loops:
        outer_polygon = polygon(outer)
        hole_polygons = [polygon(hole) for hole in holes]
        cells.append((outer, holes, outer_polygon, hole_polygons))
    if expected is not None:
        # The classification must be the certified one: each loop's winding and its lobes (signs of
        # the simple lobes of a weakly simple walk) as certified before application.
        for (outer, holes), wanted in zip(loops, expected):
            for loop, want in zip((outer, *holes), wanted):
                lobes = loop_lobes([start_of(item) for item in loop], point)
                signature = (_shoelace(polygon(loop)) > 0, sorted(lobe > 0 for lobe in lobes))
                if signature != want:
                    raise failure("winding or lobes changed")
    touching_holes = {}
    hole_lobes = {}                     # compound hole walk -> its simple lobes of the walk's sense
    for outer, holes in loops:
        for loop in (outer, *holes):
            lobes = []
            sequence = [start_of(item) for item in loop]
            stack = []
            for vertex in sequence + [sequence[0]]:
                if vertex in stack:
                    start = stack.index(vertex)
                    lobe = stack[start:]
                    if len(lobe) >= 3:
                        lobes.append([point(v) for v in lobe])
                    del stack[start + 1:]
                else:
                    stack.append(vertex)
            if len(lobes) > 1:
                total = _shoelace(polygon(loop)) > 0
                main_lobes = [lobe for lobe in lobes if (_shoelace(lobe) > 0) == total]
                for lobe in lobes:
                    if (_shoelace(lobe) > 0) != total:
                        # an opposite lobe is a hole touching its loop: inside a same-sense lobe
                        probe = ((lobe[0][0] + lobe[1][0]) / 2, (lobe[0][1] + lobe[1][1]) / 2)
                        if not any(point_in_polygon(probe, other) is Outcome.ABOVE for other in main_lobes):
                            raise failure("touching lobe outside its loop")
                        touching_holes.setdefault(id(outer), []).append(lobe)
                if loop is not outer:
                    hole_lobes[id(loop)] = main_lobes
    areas = [(_shoelace(op), [_shoelace(hp) for hp in hps]) for _o, _h, op, hps in cells]
    if any(a == 0 for outer_area, hole_areas in areas for a in (outer_area, *hole_areas)):
        raise failure("zero-area loop")
    signs = {outer_area > 0 for outer_area, _ in areas}
    if len(signs) != 1:
        raise failure("area signs")
    outer_sign = signs.pop()
    if any((a > 0) == outer_sign for _, hole_areas in areas for a in hole_areas):
        raise failure("hole winding")

    def midpoint(edge):
        a, b = (point(v) for v in ends[edge])
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)

    cell_edges = [{edge for loop in (outer, *holes) for edge, _ in loop} for outer, holes, _op, _hp in cells]
    cell_boxes = []
    for _o, _h, outer_polygon, _hp in cells:
        coordinates = np.array([[float(c) for c in p] for p in outer_polygon])
        pad = 4 * _EPS * float(np.max(np.abs(coordinates))) + 1e-300
        cell_boxes.append((coordinates.min(axis=0) - pad, coordinates.max(axis=0) + pad))

    def inside_region(index, probe):
        _o, _h, outer_polygon, hole_polygons = cells[index]
        if point_in_polygon(probe, outer_polygon) is not Outcome.ABOVE:
            return False
        return not any(point_in_polygon(probe, hole) is not Outcome.BELOW for hole in hole_polygons)

    for k, (outer, holes, outer_polygon, hole_polygons) in enumerate(cells):
        for h, hole in enumerate(holes):
            free = [edge for edge, _ in hole if edge not in {e for e, _ in outer}]
            if not free:
                raise failure("hole on its outer loop")
            probe = midpoint(free[0])
            if point_in_polygon(probe, outer_polygon) is not Outcome.ABOVE:
                raise failure("hole outside its outer loop")
            if any(point_in_polygon(probe, other) is Outcome.ABOVE
                   for g, other in enumerate(hole_polygons) if g != h):
                raise failure("hole inside another hole")
    for outer, holes, _outer_polygon, hole_polygons in cells:
        # Hole regions of a cell -- its hole loops (the simple lobes of a compound hole walk), and
        # the touching-hole lobes of its outer walk -- never lie inside one another (they may share
        # vertices only).
        regions = [region for hole, hole_polygon in zip(holes, hole_polygons)
                   for region in hole_lobes.get(id(hole), [hole_polygon])]
        regions += touching_holes.get(id(outer), [])
        for a, region in enumerate(regions):
            probe = ((region[0][0] + region[1][0]) / 2, (region[0][1] + region[1][1]) / 2)
            if any(point_in_polygon(probe, other) is Outcome.ABOVE for b, other in enumerate(regions) if b != a):
                raise failure("hole inside another hole")
    box_index = _CellBoxIndex(cell_boxes)
    for j, (outer, holes, _op, _hp) in enumerate(cells):
        for edge in sorted(cell_edges[j]):
            check()
            probe = midpoint(edge)
            fx, fy = float(probe[0]), float(probe[1])
            for i in box_index.candidates(fx, fy):
                low, high = cell_boxes[i]
                if i == j or edge in cell_edges[i]:
                    continue
                if not (low[0] <= fx <= high[0] and low[1] <= fy <= high[1]):
                    continue
                if inside_region(i, probe):
                    raise failure("cells overlap")


_NEIGHBOUR_OFFSETS = tuple(itertools.product((-1, 0, 1), repeat=3))


class _VertexLookup:
    """Lowest index ``i`` with ``norm(point - vertices[i]) <= tolerance``, or None.

    Equivalent to scanning every vertex in order, including NumPy
    floating-point error handling. Vertices within the tolerance lie in
    neighbouring cells of a grid with twice that cell size, so only those are
    tested. The grid is used only where no skipped norm could underflow or
    overflow (moderate tolerance, finite float64 3-points below 1e150, NumPy underflow
    ignored); any other input switches the lookup permanently to the scan,
    which then decides every query exactly as before.
    """

    def __init__(self, vertices, tolerance):
        self.vertices, self.tolerance = vertices, tolerance
        self.grid = {} if 1e-100 < tolerance < 1e100 else None

    def _key(self, point):
        # Only where skipping far vertices cannot hide a NumPy floating-point
        # error or warning the scan would raise: underflow ignored (the default)
        # and coordinates small enough that no squared distance overflows.
        if (type(point) is not np.ndarray or point.shape != (3,) or point.dtype != np.float64
                or np.geterr()["under"] != "ignore"):
            return None
        values = [float(value) for value in point]
        if not all(math.isfinite(value) and abs(value) < 1e150 for value in values):
            return None
        return tuple(math.floor(value/(2.*self.tolerance)) for value in values)

    def find(self, point):
        key = self._key(point) if self.grid is not None else None
        if key is None:
            self.grid = None
            for index, candidate in enumerate(self.vertices):
                if np.linalg.norm(point-candidate) <= self.tolerance:
                    return index
            return None
        found = None
        for offset in _NEIGHBOUR_OFFSETS:
            for index in self.grid.get((key[0]+offset[0], key[1]+offset[1], key[2]+offset[2]), ()):
                if (found is None or index < found) and np.linalg.norm(point-self.vertices[index]) <= self.tolerance:
                    found = index
        return found

    def add(self, point):
        """Register ``point`` as the next vertex (call after a failed ``find``)."""
        if self.grid is not None:
            self.grid.setdefault(self._key(point), []).append(len(self.vertices))


def _point_clear_of_curve(curve, tolerance):
    """Pure prefilter of the points-by-paths split loop: ``None`` (no filter) or ``far(position)``.

    ``far`` is True only when ``point_parameters(curve, position, tolerance=tolerance)`` certainly
    returns ``()``. Only for a :class:`BezierQuadricCurve` with the identity transform: every parameter
    that route returns (its exact ends, the cached or polished inversion) passed ``norm(evaluate - point)
    <= tolerance`` on the world points, and ``bounds()`` is an outward enclosure of the curve. A point
    with a coordinate outside that enclosure widened by ``2 tol + 1e-6 max(1, |bounds|)`` (far beyond
    the evaluation rounding, also near a square-root end) is farther than ``tol`` from every evaluated
    point. The caller makes one unfiltered call per path first, so the curve-only refusals of that route
    (inverse/dual/directrix set-up, end evaluations) are raised as before; the rest of the route has no
    refusal for a finite point (chart parameters are clamped into ``[0, 1]``). Non-finite coordinates,
    other curve types, a non-finite enclosure or a failing ``bounds()`` keep the unfiltered route.
    """
    if type(curve) is not BezierQuadricCurve or not curve._identity:
        return None
    if not (0.0 < tolerance < math.inf):
        return None
    from .arrangement_geometry import _inputs_moderate
    if not _inputs_moderate(curve):                 # the shared allow-list guard of the junction shortcuts
        return None
    try:
        lo, hi = curve.bounds()
    except Exception:                               # no filter: the unfiltered route decides, as before
        return None
    lo, hi = tuple(float(value) for value in lo), tuple(float(value) for value in hi)
    if len(lo) != 3 or len(hi) != 3 or not all(math.isfinite(value) and abs(value) <= 1e100 for value in (*lo, *hi)):
        return None
    margin = 2.0*tolerance + 1e-6*max(1.0, *(abs(value) for value in (*lo, *hi)))
    lo = tuple(value - margin for value in lo)
    hi = tuple(value + margin for value in hi)

    def far(position):
        # Ordinary positions only: a plain tuple of three float / np.float64, or a float64 ndarray of shape (3,).
        # Anything else (0-d or 2-D arrays, other lengths, lists, scalars, subclasses, integers ...) keeps the original route.
        try:
            if type(position) is np.ndarray:
                if position.dtype != np.float64 or position.shape != (3,):
                    return False
                values = position.tolist()
            elif type(position) is tuple:
                if len(position) != 3 or not all(type(value) is float or type(value) is np.float64 for value in position):
                    return False
                values = [float(value) for value in position]
            else:
                return False
            if not all(math.isfinite(value) and abs(value) <= 1e50 for value in values):
                return False                        # non-finite or huge: such a point keeps the unfiltered route
            for value, low, high in zip(values, lo, hi):
                if value < low or value > high:
                    return True
            return False
        except Exception:                           # the filter never raises
            return False
    return far


def _parameters(values, tolerance, curve=None):
    values = sorted(values)
    result = []
    # Merge only numerical duplicates. Material-space tolerance is applied to
    # canonical vertices, never as an artificial parameter-feature count cap.
    for value in values:
        duplicate = bool(result and value-result[-1] <= 32*np.finfo(float).eps)
        if result and not duplicate and curve is not None:
            lo, hi = curve.subcurve(result[-1],value).bounds()
            duplicate = np.linalg.norm(hi-lo) <= tolerance
        if not result or not duplicate:
            result.append(value)
        elif value == 1.:
            result[-1] = value
    return result


#: Seam policies of :func:`arrange_material` (RING-SPLIT RS-0). ``None`` and ``"baseline"`` are main's seams.
ARRANGEMENT_SEAM_POLICIES = (None, "baseline", "ring_split")


_UNRESOLVED_BRIDGE = "arrangement contains an unresolved bridge"
# The predicate count of one arrange_material call with an explicit budget across its default-route attempt and
# main-route retry (G14); None outside such a call.
_PREDICATE_LEDGER = ContextVar("arrangement_predicate_ledger", default=None)


def arrange_material(domain, traces, *, tolerance, cancellation_check=None,
                     max_predicates=None, area_tolerance=None, points=(), seam_policy=None, trace_seams=False,
                     trace_vertices=(), corners=()):
    """Return complete cells, preserving explicit predicate-budget semantics.

    ``seam_policy`` (RING-SPLIT, opt-in): ``None``/``"baseline"`` keeps main's decomposition seams;
    ``"ring_split"`` asks for the ring_split seams on an exact planar face (see
    :func:`_arrange_material`); an explicit ``max_predicates`` budget keeps baseline. No environment
    variable is read here: the planner resolves the policy once per planning call.
    ``trace_seams`` is set by plans only (:func:`plan_trace_seams`, :func:`_steep_trace_seam`).
    ``trace_vertices`` is set by plans with the seam policy ``"shared_vertex"`` only: the indices of the ``points``
    that are the end of a trace by their common source vertex (see ``shared_vertex_seams``). On a plane they
    start no seam where the result keeps every vertex; baseline seams only, and none of it under a budget.
    ``corners`` are then further places that need a vertex: the stored corners of the face.
    """
    if not any(seam_policy is value or (type(seam_policy) is str and seam_policy == value)
               for value in ARRANGEMENT_SEAM_POLICIES):
        raise GeometryError(f"arrangement seam_policy must be one of {ARRANGEMENT_SEAM_POLICIES}")
    options = {} if seam_policy in (None, "baseline") else {"seam_policy": seam_policy}
    if trace_seams:
        options["trace_seams"] = True
    if trace_vertices:
        if "seam_policy" in options:
            raise GeometryError("arrangement trace_vertices need baseline seams")
        options.update(trace_vertices=frozenset(trace_vertices), corners=tuple(corners))
    traces = tuple(traces)

    def run():
        # A fresh policy per attempt: the generator context manager cannot be re-entered by the retry (G11).
        with _junction_bounds_policy(False) if max_predicates is not None else nullcontext():
            return _arrange_material(domain, traces, tolerance=tolerance,
                                     cancellation_check=cancellation_check, max_predicates=max_predicates,
                                     area_tolerance=area_tolerance, points=points, **options)
    retry = _fallback_eligible(domain, admitted_too=True)
    # G14: the retry reads ``points`` again, so a one-shot iterable is read once here; an explicit predicate budget
    # bounds both attempts together (one ledger per call, not a renewed limit per attempt; a nested call has its own).
    escaped = []
    if retry:
        points = tuple(points)
        if cancellation_check is not None:
            # G20: an exception escaping the caller's callback (e.g. another domain's refusal raised inside it) is
            # the caller's, never this call's own default-route refusal, so it is never retried.
            caller_check = cancellation_check

            def cancellation_check():
                try:
                    # G26: the callback's own queries of ``domain`` are standalone queries (``_active_route``).
                    return _run_in_frame(domain, "callback", caller_check)
                except BaseException as error:
                    escaped.append(error)
                    raise

    def own_refusal(error):
        seen, link = set(), error
        while link is not None and id(link) not in seen:
            if any(link is item for item in escaped):
                return False
            seen.add(id(link))
            link = link.__cause__ or link.__context__
        return True
    ledger = _PREDICATE_LEDGER.set([0] if retry and max_predicates is not None else None)
    try:
        if not retry:
            return run()
        # Decision 111: with both R4 contexts off, an unsupported-source refusal of the default angular route (no
        # admitted partial certificate), or an unresolved bridge left by the default angular outgoing order (main's
        # atan2/curvature order resolves tangent junctions), runs main's float arrangement instead.
        unadmitted = _fallback_eligible(domain)
        return _with_main_fallback(domain, run, run, lambda error: own_refusal(error) and (
            (unadmitted and _unsupported_default_refusal(error))
            or _undecided_default_order(error)
            or (type(error) is GeometryError and str(error) == _UNRESOLVED_BRIDGE)))
    finally:
        _PREDICATE_LEDGER.reset(ledger)


#: OPT-S refusal-only retry: (cosine, sine) of the seam-direction rotation, the nearest doubles to the
#: rational angle (3/5, 4/5) (about 53.13 degrees: not a multiple of 90, so neither seam family maps onto
#: an authored one).
_SEAM_RETRY_ROTATION = (0.6, 0.8)
#: The refusals that may stem from the seam directions (decomposition seams made tangent to a trace at its
#: own end, two seams collinear within tol whose boundary hits are not, seam-carried conservation gaps).
_SEAM_RETRY_REFUSALS = (_UNRESOLVED_BRIDGE, "arrangement failed material conservation")
#: Module-level switch of the OPT-S retry (default on). CAP-1's snap fallback runs inside each attempt, so it
#: decides first and the retry is the second chance; tests set this to False to observe CAP-1's own refusals.
_SEAM_RETRY_ENABLED = True


def segment_on_support(support, start, end, tolerance):
    """Whether a segment is proved to lie within ``tolerance`` of a Plane, Cylinder or Cone all the way.

    Decided from the stored numbers in rational arithmetic. With the radial distance ``rho``, the radius ``r`` at the
    same height and the band ``w = tolerance / cos(half angle)``, both ``(r + w)^2 - rho^2`` and ``rho^2 - (r - w)^2``
    are quadratic along the segment: their ends and their lowest point decide. The second one only counts where
    ``r > w``; nearer to the apex every point below the first bound is close enough.
    """
    points = [exact_vector(tuple(map(float, point))) for point in (start, end)]
    origin, band = exact_vector(support.origin), Fraction(tolerance)
    offsets = [tuple(a - b for a, b in zip(point, origin)) for point in points]
    if type(support) is Plane:
        normal = exact_vector(support.normal)
        return all(exact_dot(normal, offset) ** 2 <= band ** 2 * exact_dot(normal, normal) for offset in offsets)
    if type(support) not in (Cylinder, Cone):
        return False
    first, last = ((support.radius, support.radius) if type(support) is Cylinder
                   else (support.radius_start, support.radius_end))
    slope = (Fraction(last) - Fraction(first)) / Fraction(support.height)
    if slope:
        band *= Fraction(math.hypot(1.0, float(slope)) * (1 - 1e-15))
    axis = exact_vector(support.axis)
    norm = exact_dot(axis, axis)
    heights = [exact_dot(offset, axis) / norm for offset in offsets]
    first_radius = Fraction(first)
    radii = [first_radius + slope * height for height in heights]
    apex = tuple(-first_radius / slope * a for a in axis) if slope else None
    for offset, height, radius in zip(offsets, heights, radii):
        # beyond the height of the apex: near the apex itself, or beside a ruling with its foot on the cone
        out = exact_dot(offset, offset) - height ** 2 * norm
        if (radius < 0 and sum((a - b) ** 2 for a, b in zip(offset, apex)) > Fraction(tolerance) ** 2
                and not (radius + band >= 0 and radius ** 2 <= out * slope ** 4 and out <= (radius + band) ** 2)):
            return False
    if max(radii) < 0:
        return True
    delta = tuple(b - a for a, b in zip(*offsets))
    rise, growth = heights[1] - heights[0], radii[1] - radii[0]
    # rho^2 = square + 2 cross t + grow t^2
    square = exact_dot(offsets[0], offsets[0]) - heights[0] ** 2 * norm
    cross = exact_dot(offsets[0], delta) - heights[0] * rise * norm
    grow = exact_dot(delta, delta) - rise ** 2 * norm
    # Between an end beyond the apex and the height of the apex the distance to the cone is convex: those two decide.
    begin = -radii[0] / growth if radii[0] < 0 else Fraction(0)
    finish = -radii[0] / growth if radii[1] < 0 else Fraction(1)
    for sign in (1, -1):
        edge, low, high = radii[0] + sign * band, begin, finish
        if sign < 0 and min(edge, edge + growth) < 0:
            if max(edge, edge + growth) <= 0:
                continue
            if growth > 0:
                low = max(low, -edge / growth)
            else:
                high = min(high, -edge / growth)
        a, b, c = (sign * (growth ** 2 - grow), sign * (edge * growth - cross), sign * (edge ** 2 - square))
        stops = [low, high] + ([-b / a] if a > 0 and low < -b / a < high else [])
        if any((a * t + 2 * b) * t + c < 0 for t in stops):
            return False
    return True


def on_face(domain, point, tolerance):
    """Whether ``point`` is proved to lie within ``tolerance`` of a trimmed Plane, Cylinder or Cone: one distance in space.

    That is so within the tolerance of an edge, or of the support where the nearest point of the support is inside the
    edges. ``domain.contains`` allows its tolerance beyond an edge, next to the distance from the support. So it gets less
    than the distance of that point from every edge. A cone's nearest point is taken on its ruling."""
    support, point = domain.support, np.asarray(point, dtype=float)
    curves = [path.curve for loop in domain.boundaries for path in loop]
    if any(np.linalg.norm(_nearest_on(curve, point) - point) <= tolerance for curve in curves):
        return True
    if not segment_on_support(support, point, point, tolerance):
        return False
    return _inside_edges(domain, _foot(support, point), tolerance)


def _inside_edges(domain, foot, tolerance):
    """Whether a point of the support is inside the edges of a trimmed face, and not on one."""
    away = min(_closest(path.curve, foot)[1] for loop in domain.boundaries for path in loop)   # proved, not only seen
    if away <= 1e-14 * float(np.abs(foot).max()) + tolerance / 1024:                       # then an edge is as near as the foot
        return False
    return domain.contains(LinePath(tuple(foot), tuple(foot)), 0., min(tolerance, away / 4))


def _foot(support, point):
    """The nearest point of a Plane, Cylinder or Cone, to the rounding of the coordinates."""
    away = point - np.asarray(support.origin)
    if type(support) is Plane:
        normal = np.asarray(support.normal)
        return point - float(away @ normal) / float(normal @ normal) * normal
    axis = np.asarray(support.axis)
    first, last = ((support.radius, support.radius) if type(support) is Cylinder
                   else (support.radius_start, support.radius_end))
    slope, height = (float(last) - float(first)) / float(support.height), float(away @ axis)
    out = away - height * axis
    radial = float(np.linalg.norm(out))
    if not radial:
        return point
    gap = (radial - float(first) - slope * height) / (1 + slope * slope)
    return point - gap * (out / radial - slope * axis)


def _slope_step(u, v, offset, angle):
    """Newton's step to where the distance from ``offset`` to an ellipse is least; none where that is not a minimum."""
    c, s = math.cos(angle), math.sin(angle)
    away, along = u * c + v * s - offset, v * c - u * s
    bend = float(along @ along - away @ (u * c + v * s))
    return min(.1, max(-.1, float(away @ along) / bend)) if bend > 0 else 0.


def _nearest_on(curve, point):
    """The point of a boundary curve nearest to ``point``: a point of the curve always, the nearest to rounding."""
    if type(curve) is LinePath:
        return _nearest_on_line(np.asarray(curve.start), np.asarray(curve.end), point)[0]
    return np.asarray(curve.evaluate(_closest(curve, point)[0]))


def _nearest_on_line(start, end, point):
    """The point of a segment nearest to ``point`` and its parameter; the segment may be a point."""
    along = end - start
    size = float(along @ along)
    t = min(1., max(0., float((point - start) @ along) / size)) if size else 0.
    return start + t * along, t


def _chord_bound(curve, lower, upper):
    """Two points and a length: a curve between two parameters lies within that length of the segment between them.

    A line is its segment. An arc and a Bezier curve leave theirs by at most an eighth of the largest second derivative
    times the square of the step. Any other curve lies in the box that it gives for itself, taken as a ball."""
    if type(curve) in (LinePath, EllipticArc, BezierPath):
        a, b = np.asarray(curve.evaluate(np.array([lower, upper])), dtype=float)
        bend, rounding = _bend(curve)
        return a, b, bend * (upper - lower) ** 2 / 8 + rounding
    low, high = (np.asarray(end, dtype=float) for end in curve.bounds(lower, upper))
    middle = (low + high) / 2
    return middle, middle, float(np.linalg.norm(high - low)) / 2 * (1 + 1e-12)


def _bend(curve):
    """The largest second derivative of a line, an arc or a Bezier curve, rounded up, and the rounding of its points."""
    if type(curve) is LinePath:
        return 0., 0.
    if type(curve) is EllipticArc:
        u, v = np.asarray(curve.u_vector), np.asarray(curve.v_vector)
        size = float(np.abs(curve.center).max() + np.abs(u).max() + np.abs(v).max())
        bend, terms = math.sqrt(float(u @ u + v @ v)) * float(curve.sweep_angle) ** 2, 4
    else:
        controls = np.asarray(curve.controls, dtype=float)
        terms, size = len(controls), float(np.abs(controls).max())
        turns = controls[2:] - 2 * controls[1:-1] + controls[:-2]
        bend = (terms - 1) * (terms - 2) * float(np.linalg.norm(turns, axis=1).max(initial=0.))
    return bend * (1 + 1e-12), 4 * terms * np.finfo(float).eps * size


def _closest(curve, point):
    """The parameter where a boundary curve is nearest to ``point``, and a length that it is proved to stay away.

    That length is the distance itself for a line and a circle. For a Bezier curve it is within a thousandth of the
    distance, or its rounding: the curve is halved, and only what cannot be nearer than the nearest point found is left
    out, however sharp a turn it makes. For an ellipse, whose nearest point has a formula, and for any other curve it is
    at least half of the distance, or less where that needs too many pieces."""
    point = np.asarray(point, dtype=float)
    if type(curve) is LinePath:
        near, t = _nearest_on_line(np.asarray(curve.start), np.asarray(curve.end), point)
        return t, float(np.linalg.norm(near - point))
    far = lambda t: float(np.linalg.norm(np.asarray(curve.evaluate(t)) - point))
    enough = 1 - 2 ** -10
    if type(curve) is EllipticArc:
        u, v = np.asarray(curve.u_vector), np.asarray(curve.v_vector)
        size = float(u @ u)
        offset = point - np.asarray(curve.center)
        circle = abs(float(v @ v) - size) <= 1e-13 * size and abs(float(u @ v)) <= 1e-13 * size
        if circle:
            angles = [math.atan2(float(offset @ v), float(offset @ u))]
        else:                                                # the slope of the distance is a quartic in exp(i angle)
            first, second = complex(-offset @ v, -offset @ u), complex(u @ v, -(v @ v - u @ u) / 2)
            angles = [float(np.angle(root)) for root in np.roots([second, first, 0., first.conjugate(), second.conjugate()])]
            for _ in range(3):                               # rounding, by steps on the slope itself
                angles = [a - _slope_step(u, v, offset, a) for a in angles]
        turns = [(angle - curve.start_angle) / curve.sweep_angle % (math.tau / abs(curve.sweep_angle)) for angle in angles]
        best, found = min((far(t), t) for t in (0., 1., *(t for t in turns if t < 1.)))
        if circle:
            return found, best
        enough = .5
    elif type(curve) is BezierPath:
        best, found = min((far(t), t) for t in (0., 1.))
    else:
        best, found = _seen_nearest(curve, point)
        enough = .5

    known = _bend(curve) if type(curve) in (EllipticArc, BezierPath) else None

    def piece(lower, upper, a=None, b=None):
        a, b, off = (_chord_bound(curve, lower, upper) if known is None or a is None
                     else (a, b, known[0] * (upper - lower) ** 2 / 8 + known[1]))
        near, t = _nearest_on_line(a, b, point)
        return max(0., math.dist(near, point) - off), lower, upper, lower + t * (upper - lower), a, b

    noise = 64 * np.finfo(float).eps * float(np.abs(point).max() + best)
    todo = [piece(0., 1.)]
    for _ in range(1024):
        least, lower, upper, guess, a, b = todo[0]
        if least >= best * enough or best <= noise:
            break
        middle = (lower + upper) / 2
        if not lower < middle < upper:
            break
        m, other = np.asarray(curve.evaluate(np.array([middle, guess])), dtype=float)
        best, found = min((best, found), (math.dist(m, point), middle), (math.dist(other, point), guess))
        heapq.heapreplace(todo, piece(lower, middle, a, m))
        heapq.heappush(todo, piece(middle, upper, m, b))
    return found, min(best, todo[0][0])


def _seen_nearest(curve, point):
    """The distance and the parameter of the nearest point of a curve, by samples and bisection beside each low one."""
    stations, found = np.linspace(0., 1., 65), [0., 1.]
    points = np.asarray(curve.evaluate(stations))
    away, longest = np.linalg.norm(points - point, axis=1), float(np.linalg.norm(np.diff(points, axis=0), axis=1).max())
    # each sample that is nearer than its neighbours, if the curve beside it can be the nearest
    for best in np.flatnonzero((away <= np.append(np.inf, away[:-1])) & (away <= np.append(away[1:], np.inf))
                               & (away <= away.min() + 2 * longest)):
        low, high = stations[max(0, best - 1)], stations[min(64, best + 1)]
        # the squared distance is flat to its rounding at the nearest point: the slope of it is not
        for _ in range(60):
            middle = (low + high) / 2
            step = max(1e-7 * (high - low), 1e-9)
            a, b = (np.asarray(curve.evaluate(min(1., max(0., middle + sign * step)))) for sign in (-1, 1))
            if float((a + b - 2 * point) @ (b - a)) > 0:
                high = middle
            else:
                low = middle
        found.append(float(low))
    return min((float(np.linalg.norm(np.asarray(curve.evaluate(t)) - point)), t) for t in found)


def _clear_of(chord, edge, reach):
    """Whether a boundary curve is certified to stay further than ``reach`` from a chord.

    For two segments: between the planes square to the line that joins their nearest points. That is proof for any
    direction, so the nearest points need not be exact. A curve is halved until its pieces are clear, or one is not."""
    if type(edge) is not LinePath:
        middle, half = np.asarray(chord.evaluate(.5)), math.dist(chord.start, chord.end) / 2
        if type(edge) is EllipticArc:                        # a ball around the chord, where that is enough
            if _closest(edge, middle)[1] > (reach + half) * (1 + 1e-9) + 1e-12 * np.abs(middle).max():
                return True
        if _curve_pair_clear(chord, edge, reach) or _line_clear_of_branch(chord, edge, reach):
            return True
        return type(edge) is not EllipticArc and _pieces_clear(chord, edge, reach)
    p, q = np.asarray(chord.start), np.asarray(edge.start)
    u, v, w = np.asarray(chord.end) - p, np.asarray(edge.end) - q, p - q
    a, b, c, d, e = (float(x @ y) for x, y in ((u, u), (u, v), (v, v), (u, w), (v, w)))
    if not a or not c:
        return False
    # The distance is convex in both parameters: its least value over the square is inside it or on one of its sides.
    det = a * c - b * b
    pairs = [(s, min(max((b * s + e) / c, 0.), 1.)) for s in (0., 1.)]
    pairs += [(min(max((b * t - d) / a, 0.), 1.), t) for t in (0., 1.)]
    if det > 0 and 0 <= b * e - c * d <= det and 0 <= a * e - b * d <= det:
        pairs.append(((b * e - c * d) / det, (a * e - b * d) / det))
    across = min((w + s * u - t * v for s, t in pairs), key=np.linalg.norm)
    need = reach * (1 + 1e-9) + 1e-12 * max(map(abs, (*chord.start, *chord.end, *edge.start, *edge.end)))
    gaps = (w, w + u, w - v, w + u - v)
    # The rounding of a short distance turns it too much for a long segment: so also square to the one or the other.
    for square in (across, across - v * float(across @ v) / c, across - u * float(across @ u) / a):
        length = float(np.linalg.norm(square))
        if length > 0 and min(float(square @ gap) for gap in gaps) / length > need:
            return True
    return False


def _pieces_clear(chord, edge, reach):
    """:func:`_clear_of` for a curve by the :func:`_chord_bound` of its pieces, at most 128 of them, the nearer first."""
    start, end = np.asarray(chord.start), np.asarray(chord.end)
    known = _bend(edge) if type(edge) in (EllipticArc, BezierPath) else None
    gap = lambda point: math.dist(_nearest_on_line(start, end, point)[0], point)

    def piece(lower, upper, a=None, b=None):
        a, b, off = (_chord_bound(edge, lower, upper) if known is None or a is None
                     else (a, b, known[0] * (upper - lower) ** 2 / 8 + known[1]))
        middle, half = (a + b) / 2, math.dist(a, b) / 2
        need = (reach + off) * (1 + 1e-9) + 1e-12 * float(max(np.abs(middle).max() + half, np.abs(start).max(), np.abs(end).max()))
        far = gap(middle)
        if far - half <= need and not (half and far > need and _clear_of(chord, LinePath(tuple(a), tuple(b)), reach + off)):
            todo.append((far, lower, upper, a, b))
        return far + half + off > reach

    todo = []
    going = piece(0., 1.)
    if known is not None and todo and min(gap(todo[0][3]), gap(todo[0][4])) <= reach:
        return False
    for _ in range(64):
        if not todo or not going:
            break
        _, lower, upper, a, b = todo.pop()
        middle = (lower + upper) / 2
        if not lower < middle < upper:
            return False
        m = None if known is None else np.asarray(edge.evaluate(middle), dtype=float)
        if m is not None and gap(m) <= reach:
            return False
        before = len(todo)
        going = piece(lower, middle, a if known else None, m) and piece(middle, upper, m, b if known else None)
        todo[before:] = sorted(todo[before:], key=lambda item: -item[0])
    return going and not todo


def _beside(curve, lower, upper, edge, limit):
    """Whether a curve between two parameters is proved to stay within ``limit`` of a boundary curve.

    Two segments: their distance is convex, so the ends decide. Two arcs, compared at angles that run alike: the
    difference is a sinusoid, so the ends and its size decide. Two Bezier curves: the distances of their controls. Else
    both are compared by their chords."""
    a, b = (np.asarray(curve.evaluate(t), dtype=float) for t in (lower, upper))
    ends = [_closest(edge, point)[0] for point in (a, b)]
    off = max(float(np.linalg.norm(np.asarray(edge.evaluate(t)) - point)) for t, point in zip(ends, (a, b)))
    if off > limit:
        return False
    if type(curve) is type(edge) is LinePath:
        return True
    if ends[0] != ends[1] and type(curve) is type(edge) is EllipticArc:
        angles = [curve.start_angle + t * curve.sweep_angle for t in (lower, upper)]
        begin = edge.start_angle + ends[0] * edge.sweep_angle
        turn = angles[1] - angles[0]
        sign = math.copysign(1., (ends[1] - ends[0]) * edge.sweep_angle * turn)
        last = (begin + sign * turn - edge.start_angle) / edge.sweep_angle
        if -1e-9 <= last <= 1 + 1e-9:
            beyond, last = last, min(1., max(0., last))
            u, v = np.asarray(edge.u_vector), np.asarray(edge.v_vector)
            # so far the point that runs alike is beyond the end of the edge: to it, and from it back to the edge
            beyond = 2 * abs(beyond - last) * abs(edge.sweep_angle) * math.hypot(*u, *v)
            apart = float(np.linalg.norm(np.asarray(edge.evaluate(last)) - b))
            ahead = begin - sign * angles[0]                 # the angle on the edge is ``ahead + sign * angle``
            c, s = math.cos(ahead), math.sin(ahead)
            size = math.hypot(*(np.asarray(curve.u_vector) - u * c - v * s), *(np.asarray(curve.v_vector) - sign * (v * c - u * s)))
            if max(off, apart) + beyond + size * turn * turn / 8 <= limit:
                return True
    if ends[0] != ends[1] and type(curve) is type(edge) is BezierPath and len(curve.controls) == len(edge.controls):
        own, other = (np.asarray(path.subcurve(*pair).controls) for path, pair in ((curve, (lower, upper)), (edge, ends)))
        if float(np.linalg.norm(own - other, axis=1).max()) <= limit:
            return True
    away = _chord_bound(curve, lower, upper)[2]              # from its chord, or from the middle of the box that holds it:
    if type(curve) not in (LinePath, EllipticArc, BezierPath):                    # then twice that from the ends
        away *= 2
    return off + away + _chord_bound(edge, *sorted(ends))[2] <= limit


def plan_trace_seams(domain):
    """The option of a plan's arrangement: every straight trace of two faces on a cone comes from a plane that cuts it."""
    return {"trace_seams": True} if type(domain.support) is Cone else {}


def _steep_trace_seam(cone, seam, point, paths, tolerance):
    """The decomposition seam at the interior end ``point`` of a trace on a frustum: the ruling ``seam``, or the trace's
    own line where that line is not a ruling but lies on the cone within ``tolerance`` from rim to rim.

    Such a trace comes from a plane that just misses the apex (``quadric_supports``). The ruling through its end would
    follow it at a distance far below any edge length and cut a sliver off; its own extension cuts none.
    """
    origin, axis = np.asarray(cone.origin), np.asarray(cone.axis)
    height = float(cone.height)
    base, ruling = np.asarray(seam.start), np.subtract(seam.end, seam.start)
    ruling = ruling / np.linalg.norm(ruling)
    rounding = 64 * np.finfo(float).eps * max(1.0, float(np.abs(base).max()), float(np.abs(point).max()))
    for path in paths:
        # a crossing of two faces; a member along the wall keeps the ruling
        if (path.decomposition or path.source_edge is not None or path.member_ids or len(path.owners) < 2
                or type(path.curve) is not LinePath):
            continue
        ends = np.asarray(path.curve.start), np.asarray(path.curve.end)
        if not any(np.linalg.norm(end - point) <= tolerance for end in ends):
            continue
        if all(np.linalg.norm(np.cross(end - base, ruling)) <= rounding for end in ends):
            continue                                                # the trace is the ruling
        stations = [float((end - origin) @ axis) for end in ends]
        if abs(stations[1] - stations[0]) <= tolerance:
            continue
        rate = (ends[1] - ends[0]) / (stations[1] - stations[0])

        def at(station):
            return ends[0] + (station - stations[0]) * rate

        if segment_on_support(cone, at(0.0), at(height), tolerance):
            return LinePath(tuple(at(-height)), tuple(at(2 * height)))
    return seam


def _arrange_material(domain, traces, *, tolerance, cancellation_check=None,
                      max_predicates=None, area_tolerance=None, points=(), seam_policy=None, trace_seams=False,
                      trace_vertices=(), corners=()):
    """Return the complete arrangement, or raise without returning partial cells.

    ``max_predicates`` is an explicit optional resource budget; default planning
    has no model/intersection-count limit. The caller owns atomic application.

    OPT-S: when a Plane face with decomposition seams refuses with an unresolved bridge or failed
    material conservation, the arrangement is rebuilt once with both seam directions rotated by
    :data:`_SEAM_RETRY_ROTATION`; every check and tolerance is unchanged. If the retry fails too, the
    original error is raised (a cancellation during the retry propagates). Accepted first attempts are
    returned unchanged. No retry under an explicit ``max_predicates`` budget.

    RING-SPLIT (``seam_policy="ring_split"``, never under a budget): one attempt with the ring_split
    seams first (:func:`_ring_split_attempt`). It returns only an arrangement whose ring_split layout
    passed every unchanged check and the postconditions; otherwise (the policy declined, or a check
    refused its layout) this face runs the unchanged baseline chain below from the start, so a
    declined or refused face is bit-identical to baseline. A cancellation always propagates.
    """
    traces = tuple(traces)
    options = dict(tolerance=tolerance, cancellation_check=cancellation_check, max_predicates=max_predicates,
                   area_tolerance=area_tolerance, points=points, **({"trace_seams": True} if trace_seams else {}))
    if seam_policy == "ring_split" and max_predicates is None:
        arrangement = _ring_split_attempt(domain, traces, options)
        if arrangement is not None:
            return arrangement
    if trace_vertices and max_predicates is None and isinstance(domain.support, Plane):
        from importlib import import_module         # loaded for this opt-in only
        options["points"] = points = tuple(points)
        arrangement = import_module(".shared_vertex_seams", __package__).attempt(
            lambda **changes: _scoped_arrangement(domain, traces, **{**options, **changes}),
            domain, points, trace_vertices, corners, tolerance, cancellation_check)
        if arrangement is not None:
            return arrangement
    record = {}
    try:
        return _scoped_arrangement(domain, traces, record=record, **options)
    except GeometryError as error:
        if (not _SEAM_RETRY_ENABLED or str(error) not in _SEAM_RETRY_REFUSALS or not record.get("seams")
                or max_predicates is not None):
            raise
        original = error
    from .runtime_diagnostics import _increment, _timed_phase
    _increment("arrangement_seam_rotation_retries")
    if cancellation_check is not None and cancellation_check():
        raise GeometryError("intersection arrangement cancelled")
    outcome = None                                  # None: accepted; else the error to raise
    with _timed_phase("arrangement_seam_rotation"):
        try:
            arrangement = _scoped_arrangement(domain, traces, seam_rotation=_SEAM_RETRY_ROTATION, **options)
        except Exception as error:
            if isinstance(error, _r4_trim.TrimMembershipRefusal):
                raise
            if isinstance(error, GeometryError) and str(error).endswith("cancelled"):
                raise                               # a cancellation from within the retry, as raised
            # Any other retry failure: a cancellation requested meanwhile wins, else the original refusal
            # (raised outside this handler, so it is not chained to the retry's error).
            cancelled = cancellation_check is not None and cancellation_check()
            outcome = GeometryError("intersection arrangement cancelled") if cancelled else original
    if outcome is not None:
        raise outcome
    _increment("arrangement_seam_rotation_accepted")
    return arrangement


def _ring_split_attempt(domain, traces, options):
    """The ring_split attempt of :func:`_arrange_material`: its arrangement, or None for the baseline chain.

    Where the policy declined (or the face has no free end, or is not an exact planar face) no layout
    change was made, so this attempt IS the baseline chain's first attempt: an accepted one is returned
    as is (bit-identical), a refused one gives None and the chain repeats it from the start (including
    the OPT-S retry decision). Where the ring_split seams were used, None when an unchanged downstream
    check refused that layout (``ring_split_refused``) or a postcondition failed. A cancellation --
    raised by a check, or requested while a check refused -- propagates as the cancellation error.
    """
    from .runtime_diagnostics import _increment
    cancellation_check = options["cancellation_check"]
    record = {}
    try:
        arrangement = _scoped_arrangement(domain, traces, seam_policy="ring_split", record=record, **options)
    except GeometryError as error:
        if isinstance(error, _r4_trim.TrimMembershipRefusal):
            raise
        if str(error).endswith("cancelled"):
            raise
        if cancellation_check is not None and cancellation_check():
            raise GeometryError("intersection arrangement cancelled") from None
        if not record.get("ring_split"):
            # Declined before any layout change: this attempt WAS the baseline first attempt; the chain
            # repeats it from the start (bit-identical, including the OPT-S retry decision).
            return None
        _increment("ring_split_refused")
        return None
    if not record.get("ring_split"):
        return arrangement                           # no layout change: the baseline first attempt itself
    if any(cell.holes for cell in arrangement.cells):
        _increment("ring_split_declined:postcondition_holed_cell")
        return None
    stats = dict(record["ring_split_stats"])
    stats["new_boundary_vertices"] = _ring_split_new_boundary_vertices(
        domain, arrangement, options["tolerance"], cancellation_check)
    from .runtime_diagnostics import _record
    _record("ring_split", stats)
    _increment("ring_split_accepted")
    return arrangement


def _scoped_arrangement(domain, traces, **options):
    """One :func:`_arrange_material_once` call in a band-walk scope of its own (every option, seam, record and
    exception exactly as given).  The scope lets the member support proofs of THIS attempt replay a branch band walk
    they completed earlier in it; a ring_split attempt, its baseline repeat and a seam-rotation retry each have their
    own.  An explicit ``max_predicates`` keeps its own accounting: such a call has no store and masks an enclosing
    one.  The caller's ``cancellation_check`` runs outside the store only (its solve snapshot is untouched)."""
    from .r4_legacy_member_support import _arrangement_band_scope, _outside_band_walks
    budgeted = options.get("max_predicates") is not None
    if not budgeted and options.get("cancellation_check") is not None:
        options["cancellation_check"] = _outside_band_walks(options["cancellation_check"])
    with _arrangement_band_scope(not budgeted):
        return _arrange_material_once(domain, traces, **options)


def _arrange_material_once(domain, traces, *, tolerance, cancellation_check=None,
                           max_predicates=None, area_tolerance=None, points=(), seam_rotation=None, record=None,
                           seam_policy=None, trace_seams=False, trace_vertices=()):
    """One arrangement attempt; ``seam_rotation`` and ``record`` (receives ``seams``, the number of
    Plane seam ends) serve the retry of :func:`_arrange_material`. ``seam_policy="ring_split"`` asks
    :func:`_add_exact_planar_seams` for the ring_split seams (``record["ring_split"]`` is then True
    only when they replaced the baseline seams). With ``trace_vertices`` (see :func:`arrange_material`)
    ``record["ends"]`` receives the edges with their vertices and the vertex positions."""
    native_area_tolerance = (tolerance if area_tolerance is None else area_tolerance/domain.area_jacobian)
    examined = 0
    ledger = _PREDICATE_LEDGER.get() if max_predicates is not None else None
    def check():
        nonlocal examined
        examined += 1
        total = examined
        if ledger is not None:                  # the arrangement's main-route retry: one budget for both attempts
            ledger[0] += 1
            total = ledger[0]
        if cancellation_check is not None and cancellation_check():
            raise GeometryError("intersection arrangement cancelled")
        if max_predicates is not None and total > max_predicates:
            raise GeometryError("intersection arrangement predicate budget exhausted")

    if _r4_trim.trim_membership_enabled() and isinstance(domain.support, Cone):
        from .r4_cone_cell_ordering import arrange_cone_graphs

        return arrange_cone_graphs(domain,tuple(traces),points,tolerance,native_area_tolerance,check)
    traces = tuple(traces)                      # read more than once (E1 gate, clipping)
    if _r4_trim.oblique_trim_bound(domain._r4_trim_certificate(require_cylinder=True)):
        from .r4_oblique_trim import arrange_authored_cell
        return arrange_authored_cell(domain,traces,points,tolerance,native_area_tolerance,check)
    boundaries = [path for loop in domain.boundaries for path in loop]
    paths = list(boundaries)
    ordering = (domain._r4_cylinder_ordering(material_holes=True, authored_only=not traces and not points)
                if _r4_trim.trim_membership_enabled() else None)
    if ordering is not None:
        check()
        _r4_order.certify_lift(ordering,tolerance)
        if isinstance(ordering.trim,_r4_trim.OrthogonalCylinderTrim):
            if points:
                ordering.refuse("junction_incidence","retained orthogonal cuts require source-bound cap curves")
            from .r4_orthogonal_cuts import arrange_cuts
            return arrange_cuts(domain,ordering,boundaries,traces,tolerance,native_area_tolerance,check)[0]
        periodic = _r4_order.full_turn_sector(ordering.trim)
        if not traces and not points:
            if not periodic:
                from .exact_predicates import exact
                from .r4_coincident_curve import _native_extent

                _native_extent(ordering.trim, exact(tolerance))
            outer, holes, area, orientation = _r4_order.authored_sector_cell(
                ordering, paths, tolerance, native_area_tolerance, check,
            )
            return MaterialArrangement(domain.face_id, tuple(paths), (ArrangementCell(outer, holes),), area,
                                       tolerance, native_area_tolerance, domain.support, orientation)
        if points:
            if ordering.trim.holes or periodic:
                ordering.refuse("junction_incidence", "generated holed-cylinder incidence requires source events")
            from .r4_member_decomposition import member_junction_arrangement

            return member_junction_arrangement(
                domain, ordering, boundaries, traces, points, tolerance, native_area_tolerance, check
            )
        return _generated_cylinder_arrangement(domain, ordering, boundaries, traces, tolerance,
                                               native_area_tolerance, check)
    # Station model (robust-predicate R1b step 2a): on a Plane support every
    # straight piece keeps its exact end positions (``segments[index]``); its
    # splits, junctions and vertex identities are decided on them, and its
    # float LinePath has correctly rounded ends.
    exact = isinstance(domain.support, Plane)
    # T-b/D8 slice E1 (deferred removal S2, drop rule S4) applies where the whole arrangement is
    # straight, so the certified route covers it end to end; arrangements with curved paths keep
    # main's per-path merge until slice E4.
    deferred = (exact and domain._exact_planar(domain.boundaries)
                and all(type(trace.curve) is LinePath for trace in traces))
    segments = {index: stations.segment_of(path.curve) for index, path in enumerate(paths)
                if exact and type(path.curve) is LinePath}

    if r3.enabled():
        for index in segments:
            path=paths[index]
            if isinstance(path,SourceStationPath) and path.identity_curve is path.curve:
                start,end=path.endpoint_stations
                if start.point and end.point:
                    segments[index]=stations.Segment(start.point,end.point)

    def add_clipped(path, curve):
        if exact and type(curve) is LinePath:
            for segment in _clip_line_exact(domain, curve, tolerance, check, deferred=deferred):
                segments[len(paths)] = segment
                paths.append(replace(path, curve=stations.to_line(segment)))
        else:
            if r3.enabled() and isinstance(path,SourceStationPath):
                for lo,hi in _clip_intervals(domain,curve,tolerance,check):
                    piece=curve.subcurve(lo,hi)
                    paths.append(r3.bound_path(path,piece,r3.path_station(path,lo),
                                              r3.path_station(path,hi),span=(lo,hi)))
            else:
                paths.extend(replace(path, curve=piece) for piece in _clip(domain, curve, tolerance, check))

    # RING-SPLIT: the input trace of every clipped piece (its same-trace rule); only in that mode.
    sources = {} if seam_policy == "ring_split" else None
    if deferred:
        # S9: every input station -- boundary and trace ends as given, arrangement points -- lies on
        # the support within tol, checked before clipping or identification can drop or absorb it.
        _check_support(domain, [point for loop in domain.boundaries for path in loop
                                for point in stations.segment_of(path.curve)]
                       + [point for trace in traces for point in stations.segment_of(trace.curve)]
                       + [exact_vector(item.position) for item in points], tolerance)
    for ordinal, trace in enumerate(traces):
        first_piece = len(paths)
        add_clipped(trace, trace.curve)
        if sources is not None:
            sources.update((index, ordinal) for index in range(first_piece, len(paths)))

    if exact:
        policy_options = ({} if seam_policy is None else
                          {"seam_policy": seam_policy, "record": record, "sources": sources})
        if trace_vertices:
            policy_options["trace_vertices"] = trace_vertices
        seams = _add_exact_planar_seams(domain, boundaries, paths, segments, points, tolerance, check,
                                        deferred=deferred, rotation=seam_rotation, **policy_options)
        if record is not None:
            record["seams"] = seams
    elif ordering is None:
        # Interior-ended traces need material decomposition seams. Their physical
        # directions must not inherit scale/shear from an affine support chart.
        endpoints = [np.asarray(point.position) for point in points
                     if not any(point_parameters(boundary.curve, point.position, tolerance=tolerance)
                                for boundary in boundaries)]
        for path in paths[len(boundaries):]:
            for t in (0., 1.):
                point = path.curve.evaluate(t)
                if any(point_parameters(boundary.curve, point, tolerance=tolerance) for boundary in boundaries):
                    continue
                rays = []
                for other in paths[len(boundaries):]:
                    for parameter in point_parameters(other.curve, point, tolerance=tolerance):
                        tangent = other.curve.derivative(parameter)
                        length = np.linalg.norm(tangent)
                        if length == 0:
                            raise GeometryError("interior junction needs a regular chart")
                        tangent = tangent/length
                        for sign in ((-1,) if parameter == 1 else (1,) if parameter == 0 else (-1, 1)):
                            ray = sign*tangent
                            if not any(np.linalg.norm(ray-old) <= 64*np.finfo(float).eps for old in rays):
                                rays.append(ray)
                if len(rays) > 1:
                    continue
                if not any(np.linalg.norm(point-old) <= tolerance for old in endpoints):
                    endpoints.append(point)
        if endpoints:
            support = domain.support
            for point in sorted(endpoints, key=lambda value: tuple(value)):
                u, _v = support.local_uv(point)
                # A pointed cone's ruling ends at its apex: start the seam there
                # exactly instead of clipping a rounded point out of the far nappe.
                # The apex is the line's start (parameter 0) so that clipping, which
                # re-evaluates the kept interval's ends, returns it unchanged.
                low = 0 if type(support) is Cone and support.radius_start == 0 else -1
                high = 1 if type(support) is Cone and support.radius_end == 0 else 2
                seam = LinePath(tuple(support.evaluate(u, low)), tuple(support.evaluate(u, high)))
                if high == 1:
                    seam = LinePath(seam.end, seam.start)
                if trace_seams and support.radius_start and support.radius_end:
                    seam = _steep_trace_seam(support, seam, point, paths[len(boundaries):], tolerance)
                paths.extend(ArrangementPath(curve, decomposition=True)
                             for curve in _clip(domain, seam, tolerance, check))

    splits = [[0., 1.] for _ in paths]
    for index, path in enumerate(paths):
        # Points far outside a branch curve's enclosure certainly add no split (_point_clear_of_curve);
        # the first point of every path still takes the unfiltered route, which raises any curve-only refusal.
        far = _point_clear_of_curve(path.curve, tolerance) if points and index not in segments else None
        probed = False
        for point in points:
            if index in segments:
                splits[index].extend(stations.point_parameters(
                    segments[index], exact_vector(point.position), tolerance))
            else:
                if probed and far is not None and far(point.position):
                    continue
                splits[index].extend(point_parameters(path.curve, point.position, tolerance=tolerance))
                probed = True
    proven_cuts=r3.recover_ruling_splits(paths,domain.face_id,tolerance) if r3.enabled() else {}
    source_cuts={}
    for first in range(len(paths)):
        for second in range(first+1, len(paths)):
            check()
            if ordering is not None:
                # The proved authored cap/ruling rectangle already supplies
                # exactly these incidences; frozen arcs may round their joins.
                continue
            if first in segments and second in segments:
                # Main's pair skip (some box gap > tol), decided on the exact boxes.
                if stations.boxes_separated(segments[first], segments[second], tolerance):
                    continue
                for a, b in stations.junctions(segments[first], segments[second], tolerance):
                    splits[first].append(a); splits[second].append(b)
                continue
            lo1, hi1 = paths[first].curve.bounds()
            lo2, hi2 = paths[second].curve.bounds()
            if np.any(hi1 < lo2-tolerance) or np.any(hi2 < lo1-tolerance):
                continue
            short = next((index for index in (first, second)
                          if index in segments and segments[index].length2() <= Fraction(tolerance) ** 2), None)
            if short is not None:
                # S1c for a straight piece no longer than tol against a curve (deferred removal keeps
                # such pieces): main's line-curve step refuses short lines; the candidates are the
                # endpoint tests -- exact on the piece, main's float rule on the curve.
                other = second if short == first else first
                pairs = []
                for t in (Fraction(0), Fraction(1)):
                    station = segments[short][int(t)]
                    pairs.extend((t, s) for s in point_parameters(paths[other].curve, stations.rounded(station),
                                                                   tolerance=tolerance))
                    end = exact_vector(paths[other].curve.evaluate(float(t)))
                    pairs.extend((s, float(t)) for s in stations.point_parameters(segments[short], end, tolerance))
                for a, b in dict.fromkeys(pairs):
                    splits[short].append(Fraction(a))
                    splits[other].append(b)
                continue
            for a, b in curve_junctions(paths[first].curve, paths[second].curve, tolerance=tolerance,
                                       cancellation_check=lambda:(check() or False)):
                if proven_cuts:
                    r3.bind_reported_junction(proven_cuts,source_cuts,first,second,a,b,paths,tolerance)
                splits[first].append(Fraction(float(a)) if first in segments else a)
                splits[second].append(Fraction(float(b)) if second in segments else b)

    vertices, edges, incidence = [], [], []
    # Straight stations are compared exactly; curved pieces' points keep main's
    # float rule (their evaluation is their position). Without straight
    # pieces the lookup is main's.
    lookup = stations.ExactVertexLookup(tolerance) if segments else _VertexLookup(vertices, tolerance)
    # E2 (S5): stored face vertices found in each vertex cluster. A loop corner is the end of one
    # boundary path and the start of the next (frozen curves can differ there by rounding); its
    # stored position is the start of the next path.
    stored_corners = {}
    if deferred:
        first = 0
        for loop in domain.boundaries:
            for k in range(len(loop)):
                corner = (first, k)
                stored_corners.setdefault(segments[first + k][0], (corner, segments[first + k][0]))
                previous = first + (k - 1) % len(loop)
                stored_corners.setdefault(segments[previous][1], (corner, segments[first + k][0]))
            first += len(loop)
    stored_of = {}
    support_chart = ExactPlane.from_plane(domain.support) if deferred else None
    chart_index = {}
    source_vertices = []
    exact_identity = r3.enabled()
    def vertex(point, station=None, proof=None):
        if exact_identity or segments:
            floats = np.asarray(stations.rounded(station)) if station is not None else point
            # S3: stations with equal exact chart coordinates are one vertex (inputs may lie up to
            # tol off the support); otherwise main's lowest-index world-distance identity.
            key = support_chart.uv(station) if (deferred and station is not None) else None
            index = chart_index.get(key) if key is not None else None
            if index is None:
                if exact_identity:
                    proof=r3.Station.stored(station) if station is not None else proof
                    if proof is None:
                        raise r3.StationRefusal("arrangement vertex lacks a certified source station")
                    index=r3.first_fit(source_vertices,proof,tolerance)
                else:
                    index = lookup.find(station, floats)
            if index is None:
                if exact_identity:
                    floats=np.asarray(r3.output(proof,tolerance))
                    if any(np.array_equal(floats,old) for old in vertices):
                        raise r3.StationRefusal("distinct arrangement stations have identical output coordinates")
                    source_vertices.append(proof)
                else:
                    lookup.add(station, floats)
                vertices.append(floats.copy()); incidence.append([])
                index = len(vertices)-1
            if key is not None:
                chart_index.setdefault(key, index)
            if station is not None and station in stored_corners:
                corner, position = stored_corners[station]
                stored_of.setdefault(index, {})[corner] = position
            return index
        index = lookup.find(point)
        if index is not None:
            return index
        lookup.add(point)
        vertices.append(point.copy()); incidence.append([])
        return len(vertices)-1

    if deferred:
        # S9 also for derived stations (seams, clipped pieces) before identification.
        _check_support(domain, [p for segment in segments.values() for p in segment], tolerance)
    endpoints_by_edge, edge_segments = [], {}
    cylinder_entries = []
    boundary_uses = []                              # (path index, edge index, same direction)
    for path_index, (path, parameters) in enumerate(zip(paths, splits)):
        segment = segments.get(path_index)
        if segment is not None:
            parameters = stations.merge_parameters(parameters, tolerance, segment, deferred=deferred)
        else:
            parameters = _parameters(parameters, tolerance, path.curve)
        for a, b in zip(parameters, parameters[1:]):
            if segment is not None:
                piece = stations.sub(segment, a, b)
                curve = stations.to_line(piece)
                start, end = vertex(None, piece[0]), vertex(None, piece[1])
            else:
                # An unsplit registered reversed copy keeps its object, so its provenance stays (Codex gap1 r1 M4).
                curve = (path.curve if ordering is not None or ((a, b) == (0, 1) and _registered_alias(domain, path.curve))
                         else path.curve.subcurve(a, b))
                if exact_identity:
                    resolved=tuple(source_cuts.get((path_index,Fraction(t))) for t in (a,b))
                    source_pair=tuple(value[0] if value is not None else r3.path_station(path,t)
                                      for t,value in zip((a,b),resolved,strict=True))
                    source_span=tuple(value[1] if value is not None else Fraction(t)
                                      for t,value in zip((a,b),resolved,strict=True))
                    start,end=(vertex(None,proof=proof) for proof in source_pair)
                else:
                    start, end = vertex(curve.evaluate(0.)), vertex(curve.evaluate(1.))
            if start == end:
                if segment is not None and deferred:
                    # S4 (T-b/D8 design, slice E1): the one place a split sub-piece is
                    # removed, on the shared vertex identity -- dropped when no longer
                    # than tol, refused when longer (main merged parameters per path).
                    if piece.length2() <= Fraction(tolerance) ** 2:
                        continue
                    raise GeometryError("arrangement piece longer than the tolerance collapses to one vertex")
                raise GeometryError("unresolved closed or degenerate arrangement edge")
            if segment is not None and stations.rounded(piece[0]) == stations.rounded(piece[1]):
                # A kept edge (two vertices, length > 0) whose correctly rounded stations -- its stored
                # coordinates -- coincide cannot be persisted: refused, decided on the exact stations'
                # canonical rounding (not on evaluated or chart-rounded values).
                raise GeometryError("arrangement edge collapses at its stored coordinates")
            duplicate = None
            for index in incidence[start]:
                old_start, old_end = endpoints_by_edge[index]
                if {start, end} != {old_start, old_end}:
                    continue
                old = edges[index].curve
                if isinstance(curve, LinePath) and isinstance(old, LinePath):
                    # Affine segments with the same canonical endpoints have
                    # the same complete image; no scalar-plane root test is
                    # needed (its nearly-zero normal can amplify roundoff).
                    duplicate = index; break
                if isinstance(curve,BezierPath) and isinstance(old,BezierPath):
                    first_controls=np.asarray(curve.controls)
                    second_controls=np.asarray(old.controls)
                    if first_controls.shape==second_controls.shape and any(
                            np.max(np.linalg.norm(first_controls-values,axis=1))<=tolerance
                            for values in (second_controls,second_controls[::-1])):
                        # Bernstein weights are nonnegative and sum to one:
                        # the control-difference hull bounds the whole image.
                        duplicate=index;break
                # Candidate coincidence is established by the analytic
                # predicate returning both interval endpoints, not midpoints.
                hits = curve_junctions(curve, old, tolerance=tolerance,cancellation_check=lambda:(check() or False))
                if any(abs(x) <= 1e-12 for x, _ in hits) and any(abs(x-1) <= 1e-12 for x, _ in hits):
                    if isinstance(curve,(CylinderIntersectionCurve,QuadricIntersectionCurve,BezierQuadricCurve)) or isinstance(
                            old,(CylinderIntersectionCurve,QuadricIntersectionCurve,BezierQuadricCurve)):
                        from .batch_intersections import _coincident
                        if _coincident(curve,old,tolerance):
                            duplicate=index; break
                    if isinstance(curve, EllipticArc) and isinstance(old, EllipticArc):
                        # Two isolated crossings are not coincident arcs.
                        n = np.cross(old.u_vector, old.v_vector)
                        inv = np.linalg.pinv(np.column_stack((old.u_vector, old.v_vector)))
                        q0 = inv @ (np.asarray(curve.center)-old.center)
                        qc, qs = inv @ curve.u_vector, inv @ curve.v_vector
                        if (abs(float(n @ (np.asarray(curve.center)-old.center))) <= tolerance
                                and np.linalg.norm(q0) <= tolerance
                                and abs(float(qc @ qc)-1) <= tolerance
                                and abs(float(qs @ qs)-1) <= tolerance
                                and abs(float(qc @ qs)) <= tolerance
                                and np.linalg.norm(curve.evaluate(.5)-old.evaluate(.5)) <= tolerance):
                            duplicate = index; break
            if duplicate is not None:
                if ordering is not None:
                    ordering.refuse("junction_incidence", "coincident cylinder edges need exact overlap ownership")
                if deferred and path_index < len(boundaries):
                    boundary_uses.append((path_index, duplicate, endpoints_by_edge[duplicate][0] == start))
                old = edges[duplicate]
                combined = ArrangementPath(old.curve, old.source_edge or path.source_edge,
                    tuple(sorted(set((*old.owners, *path.owners)))), old.decomposition and path.decomposition,
                    tuple(sorted(set((*old.member_ids, *path.member_ids)))))
                edges[duplicate]=(r3.bound_path(combined,old.curve,*old.endpoint_stations,parameter_source=old.parameter_source)
                                  if exact_identity else combined)
                continue
            index = len(edges)
            if exact_identity:
                if segment is not None:
                    source_pair=tuple(r3.Station.stored(x) for x in piece)
                    edge_path=r3.bound_path(path,curve,*source_pair,
                        parameter_source=r3.ParameterSource(LinePath(*piece)))
                else:
                    edge_path=r3.bound_path(path,curve,*source_pair,span=source_span)
                edges.append(edge_path)
            else:
                edges.append(replace(path, curve=curve))
            if ordering is not None:
                native = ordering.native[path_index]
                first = _r4_order.Endpoint(ordering, path.curve, Fraction(0), 1, native)
                last = _r4_order.Endpoint(ordering, path.curve, Fraction(1), -1, native)
                cylinder_entries.append(((first, None, index, True), (last, None, index, False)))
            if segment is not None:
                edge_segments[index] = piece
            if deferred and path_index < len(boundaries):
                boundary_uses.append((path_index, index, True))
            endpoints_by_edge.append((start, end))
            incidence[start].append(index); incidence[end].append(index)

    if deferred:
        _close_embedding(domain, vertices, lookup, stored_of, edges, edge_segments, endpoints_by_edge, check)
    if trace_vertices and record is not None:
        record["ends"] = tuple(edges), tuple(endpoints_by_edge), tuple(vertices)

    chart_exact = ExactPlane.from_plane(domain.support) if exact else None
    default_angular_order = ordering is None and type(domain.support) in (Cylinder, Cone) and not _on_main_route(domain)
    if ordering is not None:
        entries = cylinder_entries
    elif default_angular_order:
        entries = [((None, None, i, True), (None, None, i, False)) for i in range(len(edges))]
    else:
        entries = [_outgoing_entries(domain, chart_exact, edge_segments, index, path)
                   for index, path in enumerate(edges)]
    outgoing = [[] for _ in vertices]
    for (start, end), (first_entry, second_entry) in zip(endpoints_by_edge, entries):
        outgoing[start].append(first_entry); outgoing[end].append(second_entry)
    chart = ExactPlane.from_plane(domain.support) if exact else None
    if ordering is not None:
        _r4_order.order_outgoing(ordering, outgoing, check)
    elif default_angular_order:
        _r4_default_order.order_outgoing(domain._stored_angular_chart(), edges, outgoing, check)
    else:
        for values in outgoing:
            _order_outgoing(values, exact, chart, edge_segments)

    # D3/D5 on planes (robust-predicate R1b step 2d): when the domain and every
    # edge are straight, main's cell phase (areas, drop threshold, probes,
    # material, hole ownership, conservation) runs on the exact stations.
    exact_cells = (exact and domain._exact_planar(domain.boundaries) and len(edge_segments) == len(edges))
    exact_chains, cycles, evaluated = [], [], {}

    def visit(chain):
        if exact_cells:
            exact_chains.append(chain)
            return
        item = evaluated[chain] = _float_cycle(domain, edges, chain, tolerance, native_area_tolerance,
                                               boundaries=probe_bounds, check=check, uncut=uncut,
                                               by_sign=max_predicates is None)
        if item is not None:
            cycles.append(item)
    # Every half-edge cycle is walked before any is classified: the certified left probe of a stored-chart cycle
    # must clear every arrangement edge (_float_cycle), bound once and only when that route is taken.
    walked = []
    _walk_cycles(edges, endpoints_by_edge, outgoing, check, walked.append)
    probe_bounds = _ArrangementProbeBounds(domain, edges, walked, check)
    uncut = [] if _uncut_boundary(domain, edges, walked, tolerance) else None
    for chain in walked:
        visit(chain)

    if exact_cells and deferred:
        cells, retained, outer_area = _certified_planar_cells(
            domain, exact_chains, edges, edge_segments, endpoints_by_edge, boundary_uses,
            tolerance, native_area_tolerance, check)
        return MaterialArrangement(domain.face_id, tuple(edges), cells, retained, tolerance,
                                   native_area_tolerance, domain.support, -1 if outer_area < 0 else 1,
                                   certified=True)
    if exact_cells:
        cells, retained, outer_area = _exact_planar_cells(domain, exact_chains, edges, edge_segments,
                                                          tolerance, native_area_tolerance, check)
        return MaterialArrangement(domain.face_id, tuple(edges), cells, retained, tolerance,
                                   native_area_tolerance, domain.support, -1 if outer_area < 0 else 1)
    cells, retained, outer_area, original = _float_material_cells(
        domain, cycles, tolerance, native_area_tolerance, (uncut[0], uncut[0]) if uncut else None, check=check)
    if not cells or not abs(original-retained) <= native_area_tolerance:     # a NaN area refuses
        failure = GeometryError("arrangement failed material conservation")
        if exact and not deferred and edge_segments and max_predicates is None:
            # CAP-1: refusal-only snap fallback (see _snap_fallback). It returns None, and this original
            # error is raised unchanged, unless the closed loops pass every acceptance check.
            snapped = _snap_fallback(domain, vertices, lookup, edges, edge_segments, endpoints_by_edge, entries,
                                     outgoing, evaluated, cells, (outer_area, original), retained, tolerance,
                                     native_area_tolerance, cancellation_check, chart_exact, chart)
            if snapped is not None:
                return snapped
        raise failure
    return MaterialArrangement(domain.face_id, tuple(edges), cells, retained, tolerance,
                               native_area_tolerance, domain.support, -1 if outer_area < 0 else 1)


def _generated_cylinder_arrangement(domain, ordering, boundaries, traces, tolerance, area_tolerance, check):
    """Arrange source-qualified transverse cap strips without rounded split discovery."""
    # Only a cap with both authored incidences can partition this chart into
    # boundary loops. The source-qualified embedding refuses native free ends
    # before splitting rulings, ordering cycles or producing persisted paths.
    outer_count = len(ordering.native)
    if ordering.trim.holes and any(path.event is None for path in traces):
        ordering.refuse("junction_incidence", "generated holed-cylinder incidence requires source events")
    if ordering.trim.holes and any(set(path.event.rays)!=set(ordering.trim.sides) for path in traces):
        from .r4_orthogonal_cuts import arrange_cuts
        return arrange_cuts(domain,ordering,boundaries,traces,tolerance,area_tolerance,check)[0]
    paths, ends, outgoing, keys, levels = _r4_order.generated_embedding(
        ordering, boundaries[:outer_count], traces, tolerance, check,
    )
    if r3.enabled():
        radial = {ray:point[:2] for edge in ordering.native
                  for (ray,_),point in zip(edge.keys(),edge.endpoints,strict=True)}
        node_stations=[r3.Station.stored(_r4_order._world_for_local(ordering,(*radial[ray],height)))
                       for ray,height in keys]
        paths=tuple(r3.bound_path(path,path.curve,node_stations[i],node_stations[j])
                    for path,(i,j) in zip(paths,ends,strict=True))
    chains = []
    _walk_cycles(paths, ends, outgoing, check, chains.append)
    cells, area, orientation = _r4_order.generated_cells(ordering, chains, ends, keys, levels, tolerance,
                                                         area_tolerance, check)
    paths += tuple(boundaries[outer_count:])
    return MaterialArrangement(domain.face_id, paths, tuple(ArrangementCell(chain, holes) for chain, holes in cells), area,
                               tolerance, area_tolerance, domain.support, orientation)


def _outgoing_entries(domain, chart_exact, edge_segments, index, path):
    """The outgoing-order entries ``(angle, curvature, edge, forward)`` of edge ``index`` at its start and end."""
    if isinstance(domain.support, (Cylinder, Cone)) and not _on_main_route(domain):
        # D2: the atan2 / 64-eps order is not a certified angular decision (a subclassed support).
        raise _r4_trim.TrimMembershipRefusal(domain.face_id, "angular_order_support",
                                            "atan2 ordering is not certified on an angular chart")
    result = []
    for forward in (True, False):
        end_parameter = 0. if forward else 1.
        if domain.at_apex(path.curve.evaluate(end_parameter)):
            # Every edge leaves the collapsed apex edge upward; the plane embedding around it is the
            # order of the azimuths (counterclockwise in the chart: decreasing u).
            u = float(domain.uv(path.curve, end_parameter)[0])
            result.append((.5*math.pi+.25*math.pi*(1-2*u), None, index, forward) if domain.support.radius_start == 0.
                          else (1.5*math.pi-.25*math.pi*(1-2*u), None, index, forward))
            continue
        if index in edge_segments:
            # A straight edge's chart direction is its exact station difference (non-zero: its
            # vertices are distinct); its float image only serves the float order at vertices
            # that also carry a curved edge, and a line has zero curvature.
            du, dv = chart_exact.uv_direction(tuple(b - a for a, b in zip(*edge_segments[index])))
            angle = math.atan2(float(dv if forward else -dv), float(du if forward else -du)) % math.tau
            if min(angle, math.tau-angle) < 64*np.finfo(float).eps:
                angle = 0.
            result.append((angle, 0., index, forward))
            continue
        tangent = domain.tangent(path.curve, end_parameter)*(1 if forward else -1)
        if np.linalg.norm(tangent) == 0:
            raise GeometryError("arrangement endpoint needs a regular curve chart")
        angle = math.atan2(tangent[1], tangent[0]) % math.tau
        if min(angle, math.tau-angle) < 64*np.finfo(float).eps:
            angle = 0.
        curvature = domain.curvature(path.curve, end_parameter, forward)
        result.append((angle, curvature, index, forward))
    return tuple(result)


def _order_outgoing(values, exact, chart, edge_segments):
    """Sort one vertex's outgoing entries in place (the embedding order of the half-edge walk)."""
    if exact and values and all(item[2] in edge_segments for item in values):
        # D2 on planes (robust-predicate R1b step 2c): a vertex whose edges
        # are all straight is ordered by the exact chart directions of its
        # stations; exactly equal directions keep main's tie order. Main's
        # atan2 order of least-squares chart tangents can differ wherever
        # the projection error exceeds the angular gaps (inside its 64-eps
        # grouping/snap window, and beyond it on ill-conditioned charts);
        # the exact order is the true one for the stored data.
        values.sort(key=functools.cmp_to_key(lambda a, b: _compare_outgoing(chart, edge_segments, a, b)))
        return
    values.sort(key=lambda item: item[0])
    groups = []
    for value in values:
        if not groups or value[0]-groups[-1][0][0] > 64*np.finfo(float).eps:
            groups.append([])
        groups[-1].append(value)
    values.clear()
    for group in groups:
        if len(group) > 1 and any(value[1] is None for value in group):
            raise GeometryError("tangent junction needs a certified higher-order chart")
        values.extend(sorted(group, key=lambda item: (0. if item[1] is None else item[1], item[2:])))


def _walk_cycles(edges, endpoints_by_edge, outgoing, check, visit):
    """Walk every half-edge cycle of the embedding once; ``visit`` receives each cycle that is not a bridge."""
    seen = set()
    for index in range(len(edges)):
        for forward in (True, False):
            start = (index, forward)
            if start in seen:
                continue
            chain, current = [], start
            while current not in seen:
                check()
                seen.add(current); chain.append(current)
                edge_id, direction = current
                vertex_id = endpoints_by_edge[edge_id][1 if direction else 0]
                values = outgoing[vertex_id]
                position = next(i for i, (_angle, _curvature, candidate, orientation) in enumerate(values)
                                if candidate == edge_id and orientation != direction)
                _angle, _curvature, candidate, orientation = values[(position-1) % len(values)]
                current = (candidate, orientation)
            if current != start:
                raise GeometryError("arrangement half-edge cycle is inconsistent")
            if len(chain) < 2 or len({edge_id for edge_id, _ in chain}) != len(chain):
                # Bridges indicate an unresolved interior endpoint; returning
                # an accepted face with a retraced boundary is prohibited,
                # and so is a face without a trace that joins nothing.
                if len(chain) > 1:
                    raise GeometryError(_UNRESOLVED_BRIDGE)
                continue
            visit(tuple(chain))


class _ArrangementProbeBounds:
    """Clearance pieces of every arrangement edge for ``certified_left_probe``, bound on first use: the spans and
    connectors of every walked half-edge cycle, and the spans of edges in no walked cycle."""

    def __init__(self, domain, edges, chains, check=None):
        self.domain, self.edges, self.chains, self.check, self.pieces = domain, edges, tuple(chains), check, None

    def __call__(self):
        if self.pieces is None:
            chart = self.domain._stored_angular_chart()
            loops = [(tuple(e for e, _ in chain), _chain_loop(self.edges, chain, chart)) for chain in self.chains]
            pieces = list(r4_angular_loop.probe_boundaries(chart, loops, check=self.check))
            seen = {e for chain in self.chains for e, _ in chain}
            for index in range(len(self.edges)):
                if index not in seen:
                    if self.check is not None:
                        self.check()
                    pieces.extend((index, span) for span in r4_angular_loop._curve_spans(
                        chart, *r4_angular_loop._authored(chart, self.edges[index].curve)))
            self.pieces = r4_angular_loop.ProbePieces(pieces)
            self.pieces.__dict__["_curves"] = tuple((index, edge.curve) for index, edge in enumerate(self.edges)
                                                    ) if isinstance(self.edges, (list, tuple)) else ()
        return self.pieces


def _require_main_folds(domain, loop, tolerance, chart=None):
    """Design C1-C3 on main's route and on the routes without a bound walk (Codex gap1 r1 High, r2 High 1-2, r3; owner
    decision 2026-12-16): a loop holding a both_sine CylinderIntersectionCurve, on any angular support, is answered
    only when it is closed at the requested tolerance: by its bound walk on the stored chart (``require_closed``), or,
    when the walk does not bind it (no published-output bound), by the world measure of its folds and connectors
    (``require_world_closure``). ``chart``: the stored chart (default the domain's)."""
    if not any(type(path.curve) is CylinderIntersectionCurve and path.curve.parameterization == "both_sine"
               for path in loop):
        return
    chart = domain._stored_angular_chart() if chart is None else chart
    try:
        walk = r4_angular_loop.AngularLoop.bind(chart, loop)
    except _r4_trim.TrimMembershipRefusal as error:
        if error.predicate != "angular_loop_source" or error.reason != _LOOP_SPAN_UNBOUND:
            raise
        r4_angular_loop.require_world_closure(chart, loop, tolerance)
        return
    walk.require_closed(tolerance)


def _probe_station(domain, path):
    """Midpoint and tangent of the float left probe on ``path``: those of its authored curve (t -> 1 - t, tangent
    negated) when it is a reversed copy on a face with reversed boundaries (design C4, section 13; Codex gap1 r2 M3),
    otherwise of its curve as before."""
    curve = path.curve
    chart = domain._stored_angular_chart() if domain._reversals else None
    if chart is not None and r4_angular_loop._registered(chart, curve) is not None:  # a copy or a double reversal
        authored, reverse = r4_angular_loop._authored(chart, path)
        if authored is not curve:
            tangent = domain.tangent(authored, .5)
            return domain.uv(authored, .5), (-tangent if reverse else tangent)
    return domain.uv(curve, .5), domain.tangent(curve, .5)


def _registered_alias(domain, curve):
    """Whether ``curve`` is a reversed copy the domain made (design C4)."""
    return type(curve) is CylinderIntersectionCurve and any(alias is curve for alias, _ in domain._reversals or ())


def _chain_loop(edges, chain, chart=None):
    """The loop of an arrangement cycle. An edge traversed backwards is its curve's reversal, which names the curve
    it reads backwards (``reversal_of``; a double reversal reads the authored curve forwards, design section 13).
    ``chart`` is not used."""
    return tuple(ArrangementPath(edges[e].curve if direction else edges[e].curve.subcurve(1., 0.))
                 for e, direction in chain)


def _cycle_curves(chain, loop):
    """``(edge id, curve)`` of a walked cycle."""
    return [(edge, path.curve) for (edge, _), path in zip(chain, loop, strict=True)]


#: A copied edge may differ from its stored boundary path by the rounding of its end points only: ``_COPY_ULPS`` units
#: of the largest coordinate, and never more than this part of the tolerance.
_COPY_ULPS = 4*float(np.finfo(float).eps)
_COPY_PART = 1./1024


def _same_path(copy, stored, tolerance):
    """Whether an arrangement edge's curve is the stored boundary curve: the same storage (with that of the curve it
    reads backwards, if any: ``stored_geometry``), or for a straight path the same end points to rounding (``LinePath.subcurve(0, 1)`` evaluates them). Then every point of one path lies that
    close to the point of equal parameter on the other."""
    if type(copy) is not type(stored):
        return False
    if type(stored) is LinePath:
        first, second = (np.array((path.start, path.end), dtype=float) for path in (copy, stored))
        return bool(np.abs(first-second).max() <= min(_COPY_ULPS*np.abs(second).max(), _COPY_PART*tolerance))
    if type(stored) not in (EllipticArc, CylinderIntersectionCurve):
        return False
    try:
        return stored_geometry(copy) == stored_geometry(stored)
    except _BudgetExhausted:
        return False


def _uncut_boundary(domain, edges, chains, tolerance):
    """Whether the arrangement is the face's only stored loop, uncut: one edge per boundary path, in order, each the
    stored path to rounding (``_same_path``), walked once forwards and once backwards. Every question about either
    walk is then one about the stored loop, which has the same points."""
    if type(domain.support) not in (Cylinder, Cone) or len(domain.boundaries) != 1:
        return False
    loop, count = domain.boundaries[0], len(edges)
    if len(loop) != count or len(chains) != 2:
        return False
    walks = {tuple((k, True) for k in range(count)), tuple((k, False) for k in (0, *range(count-1, 0, -1)))}
    return set(chains) == walks and all(_same_path(edge.curve, path.curve, tolerance)
                                        for edge, path in zip(edges, loop, strict=True))


def _sign_decides(domain, loop, area, tolerance, native_area_tolerance):
    """Whether the sign of ``area`` (``area_loop`` of the uncut ``loop``) tells the material side, once the loop is closed.

    - No two edges of an uncut loop meet except in the shared ends, else they were split there. An edge is not compared
      with itself, so only edges that cannot meet themselves are taken: lines and elliptic arcs (at most one turn).
    - The area is that of the loop (``_one_lift``) and too large for its sign to come from the integral's error (a
      twentieth of the native tolerance, or 2**-36 of each edge's integrated height in ``_adaptive_gauss``) or from
      crossings merged into a shared end, at most a square of the tolerance each."""
    if not all(type(path.curve) in (LinePath, EllipticArc) for path in loop):
        return False
    least = len(loop)*max(_SIGN_AREA, tolerance*tolerance/domain.area_jacobian)
    return abs(area) > max(native_area_tolerance, least) and _one_lift(domain, loop)


def _one_lift(domain, loop):
    """Whether every edge of the closed ``loop``, lifted to the chart copy of its own middle, starts at the angle where the
    one before it ends. Only then is the sign taken without a probe; a loop across the seam of a full turn, whose area
    ``area_loop`` corrects (``_seam_area``), is probed."""
    period = math.tau/abs(domain.support.sweep_angle)
    ends = []
    for path in loop:
        first, last = (float(domain.uv(path.curve, t)[0]) for t in (0., 1.))
        middle = float(domain.support.local_uv(path.curve.evaluate(.5))[0])
        if not max(abs(first-middle), abs(last-middle)) < .49*period:      # the copy of an end is not certain
            return False
        ends.append((first, last))
    return all(abs(last-first) < .25*period for (_, last), (first, _) in zip(ends, ends[1:]+ends[:1], strict=True))


# Least chart area (of the unit chart) per edge whose sign alone tells the material side of an uncut loop.
_SIGN_AREA = 2.**-32


def _float_cycle(domain, edges, chain, tolerance, native_area_tolerance, *, boundaries=None, check=None,
                 uncut=None, by_sign=True):
    """``(chain, loop, area)`` of a material cycle on the float route, or None (negligible or not material).

    ``boundaries`` (``_ArrangementProbeBounds``) are the clearance pieces of every arrangement edge; without them
    only this cycle's pieces and the other edges' spans are used. ``check`` (cancellation and predicate budget) is
    polled by the probe's clearance walk and classifiers. ``uncut``: a list when the arrangement is the stored loop
    itself (``_uncut_boundary``), else None. The sign of its area then decides without a probe (``by_sign``; off under
    an explicit predicate budget), see below. The positive forward walk leaves its area in the list for the backward
    one, and True behind it once the sign was shown to decide."""
    loop = _chain_loop(edges, chain, domain._stored_angular_chart()
                       if type(domain.support) in (Cylinder, Cone) and domain._reversals else None)
    if uncut:
        area = -uncut[0]
    else:
        area = domain.area_loop(loop, native_area_tolerance*.05)
        if uncut is not None and chain[0][1] and area > 0:
            uncut.append(area)
    if abs(area) <= tolerance*tolerance:
        return None
    curve = loop[0].curve
    certificate = domain._r4_trim_certificate() if _r4_trim.trim_membership_enabled() else None
    if certificate is not None:
        result = _r4_trim.classify_left_probe(certificate, curve, .5, tolerance, 2*tolerance)
        return (chain, loop, area) if result.state == "Interior" else None
    if type(domain.support) in (Cylinder, Cone):
        # Design C3 for generated cycles (owner decision 2026-12-16; Codex gap1 r3 Medium, r4 M1): a cycle the
        # arrangement made (a both_sine trace across a fold-free face) is closed at the requested tolerance before
        # it is kept, on main's route and on the default routes (admitted partial faces included); the contexts-on
        # R4-certificate route above is the documented exclusion.
        _require_main_folds(domain, loop, tolerance)
    if (type(domain.support) in (Cylinder, Cone) and not _on_main_route(domain)
            and domain._r4_trim_certificate(require_cylinder=True) is None
            and domain._partial_trim_certificate() is None):
        # The left probe is an exact station box classified by the exact angular loops; the float chart tangent
        # and midpoint are not decisions of this route. Owner decision 15 (probe session, open item 1): the step
        # is proved clear of every arrangement edge except the source edge (certified_left_probe: 32 tolerances,
        # then halved), so the probe lies in this cycle's face or across the source edge. Crossing the source
        # edge (a domain boundary piece) can flip materialness, so the probe must also lie on the cycle's own side:
        # inside its own loop for a positive cycle, outside it for a negative one; otherwise the step does not
        # decide. A cleared probe within a boundary's tolerance band (Boundary) does not decide either: the next,
        # shorter step is tried (Codex task-4 round 1).
        chart = domain._stored_angular_chart()
        bind = r4_angular_loop.AngularLoop.bind
        own = None if uncut is not None else bind(chart, loop)
        outer, holes = bind(chart, domain.boundaries[0]), [bind(chart, hole) for hole in domain.boundaries[1:]]
        own_side = "Interior" if area > 0 else "Exterior"
        shown = uncut is not None and len(uncut) == 2                      # by the forward walk of the same loop
        if shown or (uncut is not None and by_sign
                     and _sign_decides(domain, domain.boundaries[0], area, tolerance, native_area_tolerance)):
            # The stored loop uncut: closed and not round the axis (``require_closed``, as every walk of the probe requires
            # it) it is one simple loop (``_sign_decides``), whose left side is its inside exactly when its area is
            # positive. ``decide`` below could only say the same or not decide: True needs a positive area, False a
            # negative one.
            if not shown:
                outer.require_closed(tolerance, check)
                if uncut:
                    uncut.append(True)
            return (chain, loop, area) if area > 0 else None

        def decide(point):
            if own is None:                  # the cycle's own loop is the domain's only one: one question, not two
                state = outer.classify(point, tolerance, check=check, far_runs=True)
                return state == "Interior" if state == own_side else None
            if own.classify(point, tolerance, check=check, far_runs=True) != own_side:
                return None
            states = [outer.classify(point, tolerance, check=check)]
            states.extend(hole.classify(point, tolerance, check=check) for hole in holes)
            if states[0] == "Exterior" or "Interior" in states[1:]:
                return False
            if states[0] == "Interior" and all(state == "Exterior" for state in states[1:]):
                return True
            return None
        if boundaries is None:
            boundaries = _ArrangementProbeBounds(domain, edges, [chain], check)
        material = r4_angular_loop.certified_left_probe(chart, curve, boundaries(), chain[0][0], tolerance, decide,
                                                        check=check, cycle=_cycle_curves(chain, loop))
        return (chain, loop, area) if material else None
    probe = domain.left_probe(*_probe_station(domain, loop[0]), 2*tolerance)
    material = (domain.contains_loop(domain.boundaries[0], probe, tolerance, boundary=False)
                and not any(domain.contains_loop(hole, probe, tolerance, boundary=True)
                            for hole in domain.boundaries[1:]))
    return (chain, loop, area) if material else None


def _float_material_cells(domain, cycles, tolerance, native_area_tolerance, areas=None, *, check=None):
    """Cells (hole ownership), retained and original area of the float route; ``areas`` reuses the domain's."""
    positive = [item for item in cycles if item[2] > 0]
    holes = [[] for _ in positive]
    angular_chart = (domain._stored_angular_chart()
                     if type(domain.support) in (Cylinder, Cone) and not _on_main_route(domain) else None)
    bounds = None
    for chain, loop, area in cycles:
        if area >= 0:
            continue
        curve = loop[0].curve
        if angular_chart is not None:
            # Decision 15: the step must be proved clear of every other boundary of the material cycles.
            if bounds is None:
                bounds = r4_angular_loop.probe_boundaries(angular_chart, [(tuple(e for e, _ in c), p) for c, p, _ in cycles],
                                                          check=check)

            def unique_owner(point):
                states = [r4_angular_loop.AngularLoop.bind(angular_chart, outer).classify(point, tolerance, check=check)
                          for _, outer, _ in positive]
                return states.index("Interior") if states.count("Interior") == 1 and "Boundary" not in states else None
            owner = r4_angular_loop.certified_left_probe(angular_chart, curve, bounds, chain[0][0], tolerance,
                                                         unique_owner, check=check, cycle=_cycle_curves(chain, loop))
        else:
            point = domain.left_probe(*_probe_station(domain, loop[0]), 2*tolerance)
            containers = [i for i, (_chain, outer, _area) in enumerate(positive)
                          if domain.contains_loop(outer, point, tolerance, boundary=False)]
            if not containers:
                raise GeometryError("arrangement hole has no material owner")
            owner = min(containers, key=lambda i: positive[i][2])
        holes[owner].append(chain)
    cells = tuple(ArrangementCell(chain, tuple(holes[index]))
                  for index, (chain, _loop, _area) in enumerate(positive))
    if areas is None:
        outer_area = domain.area_loop(domain.boundaries[0], native_area_tolerance*.05)
        original = abs(outer_area)-sum(
            abs(domain.area_loop(loop, native_area_tolerance*.05)) for loop in domain.boundaries[1:])
    else:
        outer_area, original = areas
    retained = sum(item[2] for item in cycles)
    return cells, retained, outer_area, original


#: Residual closure bound of the snap fallback, as a fraction of the vertex-merge tolerance: after snapping,
#: every cell loop must close within ``tolerance * _SNAP_RESIDUAL_GAP`` (about 9.8e-13 m at 1e-9). Only curved
#: ends (which never move) can still differ; measured on tripod cap 1082: 1.6e-14 m. The bound is below the
#: largest loop gap the unchanged float route accepts on ordinary faces (1.1e-12 m on cap 1083).
_SNAP_RESIDUAL_GAP = Fraction(1, 1024)


def _snap_open_vertices(edges, edge_segments, endpoints_by_edge, representatives, *, tolerance):
    """Close the cell loops at their identified vertices by moving straight edge ends; None if not allowed.

    A vertex is open when the exact end points of its incident edges differ (straight ends: their stations;
    curved ends: their float evaluation, which is their position). Its canonical point is the end of its
    first incident curved edge (curved pieces cannot move), else the vertex's representative (the station
    every member was identified against). Every straight end at an open vertex moves to it. Returns None
    when any end would move farther than ``tolerance`` (the vertex-merge tolerance; exact comparison), when
    the curved ends of a vertex differ from its canonical point by more than the residual bound
    ``tolerance * _SNAP_RESIDUAL_GAP`` (they cannot be closed by moving straight ends), or when a moved edge
    would collapse (equal stations, or equal correctly rounded stations).
    Returns ``(edges, edge_segments, moved edge indices, max squared move, snapped vertices, vertices
    whose curved ends differ, max squared curved disagreement)``; the inputs are not modified.
    """
    ends = [[] for _ in representatives]
    for index, (start, end) in enumerate(endpoints_by_edge):
        segment = edge_segments.get(index)
        for k, vertex_id in ((0, start), (1, end)):
            point = segment[k] if segment is not None else exact_vector(edges[index].curve.evaluate(float(k)))
            ends[vertex_id].append((index, k, point))
    tol2 = Fraction(tolerance) ** 2
    residual2 = (Fraction(tolerance) * _SNAP_RESIDUAL_GAP) ** 2
    replaced, max_move2, max_curved2, snapped_vertices, open_curved = {}, Fraction(0), Fraction(0), 0, 0
    for vertex_id, items in enumerate(ends):
        if len({point for _index, _k, point in items}) <= 1:
            continue
        curved = [point for index, _k, point in items if index not in edge_segments]
        canonical = curved[0] if curved else representatives[vertex_id]
        if len(set(curved)) > 1:
            open_curved += 1
            for point in curved[1:]:
                gap2 = stations.distance2(point, canonical)
                if gap2 > residual2:
                    return None
                max_curved2 = max(max_curved2, gap2)
        straight = [(index, k, point) for index, k, point in items if index in edge_segments and point != canonical]
        if not straight:
            continue
        snapped_vertices += 1
        for index, k, point in straight:
            move2 = stations.distance2(point, canonical)
            if move2 > tol2:
                return None
            max_move2 = max(max_move2, move2)
            replaced.setdefault(index, list(edge_segments[index]))[k] = canonical
    new_edges, new_segments = list(edges), dict(edge_segments)
    for index, (a, b) in replaced.items():
        if a == b or stations.rounded(a) == stations.rounded(b):
            return None
        piece = stations.Segment(a, b, derived=True)
        new_segments[index] = piece
        new_edges[index] = replace(edges[index], curve=stations.to_line(piece))
    return new_edges, new_segments, set(replaced), max_move2, snapped_vertices, open_curved, max_curved2


def _orient(a, b, c) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _chart_segments_clear(first, second, shared) -> bool:
    """Exact: the chart segments ``first`` and ``second`` meet at most in their shared end point.

    ``shared`` is True when the two edges share a vertex; then their ends at it must be the same exact
    point (the snap makes them so) and the segments may not overlap from it. Otherwise they may not meet.
    """
    p, q = first
    r, s = second
    if shared:
        common = next(((a, b) for a in (p, q) for b in (r, s) if a == b), None)
        if common is None:
            return False
        x = common[0]
        a = q if p == x else p
        b = s if r == x else r
        if _orient(x, a, b) != 0:
            return True
        # Collinear from the common point: they overlap unless they leave it in opposite directions.
        return (a[0] - x[0]) * (b[0] - x[0]) + (a[1] - x[1]) * (b[1] - x[1]) < 0
    d1, d2 = _orient(r, s, p), _orient(r, s, q)
    d3, d4 = _orient(p, q, r), _orient(p, q, s)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return False

    def on(a, b, c):                                            # c on the closed segment ab (collinear given)
        return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0])) and (min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))
    return not ((d1 == 0 and on(r, s, p)) or (d2 == 0 and on(r, s, q))
                or (d3 == 0 and on(p, q, r)) or (d4 == 0 and on(p, q, s)))


#: No shallow-touch excuse (CAP-1 contract decision, 2026-10-29). Fix rounds 1 and 2 excused a contact of a
#: snapped straight edge with an incident arc away from the shared vertex when it looked like a tolerance-deep
#: tangential touch (fix 1: depth <= tol; fix 2: plus tangency at the shared vertex and confinement to a
#: 1024 tol disc). Codex R2 and R3 broke both with transversal crossings that pass every such condition (a
#: flat ellipse crossed at ~90 deg 2 m away; a thin ellipse turning sharply inside the disc, 96 variants; a
#: major arc whose tip is 1 cm from the vertex and 1000 tol off the tangent line): a condition at the vertex
#: does not certify the arc between the vertex and the contact. The fallback now fails closed: any contact
#: beyond the closure bound of a shared vertex refuses (tripod cap 1082 with the single wall-449 trace needed
#: the excuse and now refuses with the original conservation error; the 121-face 1082 subset never used it).


#: Float shortcuts of the snap-fallback validators (CAP-1 R5 class rule, after Codex R4 found a subnormal
#: discriminant). A float quantity may let a validator skip work, or feed an acceptance decision, only where its
#: error is proven smaller than the margin it is compared with; wherever that cannot be guaranteed the shortcut
#: is declined and the exact/certified test decides (or the fallback refuses with the original error):
#: - a square root is enclosed by exact rational squaring of a float proposal made on an exactly normalised value
#:   (``_root_angle_enclosures``): the enclosure holds whatever the conversion and rounding errors were;
#: - float angles feed the turn skip only within ``|angle| <= _FLOAT_ANGLE_WINDOW`` rad (errors < 1e-12 there,
#:   against the 1e-9 margin);
#: - the world-box prefilter skips pairs only when every float in it is finite and its error bound is within the
#:   tolerance each box is widened by (``_snapped_edges_clear``);
#: - a rational converted to a float for a decision must convert faithfully (``_float_faithful``: zero or a
#:   normal double, relative error <= 2**-53); a conversion that overflows (``OverflowError``) refuses;
#: - the final conservation comparison is written so that NaN fails it.
_FLOAT_ANGLE_WINDOW = 1024
#: Error factor of the world-box prefilter (in units of eps * magnitude / sin(chart angle)); see
#: ``_snapped_edges_clear``. The analysed bound is below 64; 256 leaves slack.
_PREFILTER_ERROR_FACTOR = 256
_FLOAT_NORMAL_MIN = Fraction(2) ** -1022
_FLOAT_MAX = Fraction(np.finfo(float).max)


def _float_faithful(value: Fraction) -> bool:
    """``float(value)`` is finite with relative error <= 2**-53: ``value`` is zero or in the normal double range."""
    magnitude = abs(value)
    return magnitude == 0 or _FLOAT_NORMAL_MIN <= magnitude <= _FLOAT_MAX


def _chart_segment_arc_clear(chart, segment, arc, shared, radius2, check=None) -> bool:
    """Certified: the chart image of the straight ``segment`` meets the arc's chart image only within
    ``sqrt(radius2)`` (world) of a shared vertex. ``shared`` lists the segment's exact end point at every
    vertex the two edges share (empty for a non-incident pair, which may not meet at all). Any other
    contact, however shallow or nearly tangential, makes the pair not clear (no touch excuse; see the
    comment above).

    The segment's chart line is ``n . uv(X) = n . uv(a)``; on the arc ``X = C + U cos + V sin`` this is
    ``c0 + c1 cos + c2 sin = 0`` with exact rational coefficients. Its roots (exact tan-half-angle
    quadratic irrationals, ``planar_arcs.first_harmonic_angles``) are tested against the stored sweep and the
    segment's parameter range by certified comparisons; an undecidable tie raises (the caller refuses).
    """
    from .exact_predicates import exact
    from .planar_arcs import Num, _dot, _end_angle, _turn_range, _turned, arc_point, compare, first_harmonic_angles
    if type(arc.curve) is not EllipticArc:
        return False                                             # no certified test for other curve kinds
    curve = arc.curve
    a, b = segment
    ua, ub = chart.uv(a), chart.uv(b)
    du, dv = ub[0] - ua[0], ub[1] - ua[1]
    n = (-dv, du)
    # uv(X) = ((X - O) . Du, (X - O) . Dv) / scale, so n . uv(X) = w . X - w . O.
    w = tuple((n[0] * x + n[1] * y) / chart._scale for x, y in zip(chart._dual_u, chart._dual_v))
    offset = exact_dot(w, chart.origin) + n[0] * ua[0] + n[1] * ua[1]
    c0 = exact_dot(w, exact_vector(curve.center)) - offset
    c1 = exact_dot(w, exact_vector(curve.u_vector))
    c2 = exact_dot(w, exact_vector(curve.v_vector))
    if c1 * c1 + c2 * c2 < c0 * c0:
        return True                                              # the line misses the whole ellipse

    def within(point, centres, bound2):
        return any(compare(_dot(delta, delta), bound2) <= 0
                   for x in centres for delta in [tuple(p - Num(c) for p, c in zip(point, x))])
    length2 = du * du + dv * dv
    du_w = tuple((du * x + dv * y) / chart._scale for x, y in zip(chart._dual_u, chart._dual_v))
    start, end = exact(curve.start_angle), _end_angle(curve)
    lower, upper = min(start, end), max(start, end)
    turns = _turn_range(lower, upper, Fraction(0))
    angles = first_harmonic_angles(c0, c1, c2)
    # Float turn skip only inside the angle window (see _FLOAT_ANGLE_WINDOW): there |turn| < 170, and float(lower),
    # float(upper) (exact: stored doubles), 2 pi turn in float (|math.pi - pi| 2 |turn| + one rounding) and the
    # two float sums err by less than 1e-12 rad in all, far inside the 1e-9 margin.
    enclosures = (_root_angle_enclosures(c0, c1, c2, len(angles))
                  if max(abs(lower), abs(upper)) <= _FLOAT_ANGLE_WINDOW else None)
    lower_f, upper_f = float(lower), float(upper)
    for number, angle in enumerate(angles):
        for turn in turns:
            if check is not None:
                check()
            if enclosures is not None:
                # Outward float enclosure of theta + 2 pi turn: a turn certainly outside the sweep (by more
                # than 1e-9 rad) skips the certified comparisons; anything closer is decided by them.
                lo, hi = enclosures[number]
                shift = 2 * math.pi * turn
                if hi + shift + 1e-9 < lower_f or lo + shift - 1e-9 > upper_f:
                    continue
            candidate = _turned(angle, turn)
            if compare(candidate.theta, lower) < 0 or compare(candidate.theta, upper) > 0:
                continue
            point = arc_point(curve, candidate)
            # Segment parameter of the root: ((uv(X) - uv(a)) . d) / |d|^2.
            along = (_dot(du_w, point) - exact_dot(du_w, chart.origin) - du * ua[0] - dv * ua[1]) / Num(length2)
            if compare(along, 0) < 0 or compare(along, 1) > 0:
                continue
            if within(point, shared, radius2):
                continue                                         # the shared vertex itself
            return False                                         # any other contact refuses (fail closed)
    return True


def _root_angle_enclosures(c0, c1, c2, count):
    """Float enclosures ``(lo, hi)`` (widened by 1e-12 rad) of the root angles of ``c0 + c1 cos + c2 sin``, in
    ``planar_arcs.first_harmonic_angles`` order, or None (then every root is decided by certified comparisons).

    The roots are ``2 atan(x)`` with ``x = (-b +- sqrt(D)) / (2 a)`` (``a = c0 - c1``, ``b = 2 c2``,
    ``c = c0 + c1``, ``D = b^2 - 4 a c``). ``sqrt(D)`` is enclosed in ``[lo, hi]``, its float proposal widened by
    a relative 1e-12, and the enclosure is used only when exact rational squaring certifies
    ``lo^2 <= D <= hi^2`` (no float error is assumed; REVIEW-CAP1-R4: ``float(D)`` of a subnormal ``D`` lost
    all relative precision). The proposal is made on ``D / 4^k`` in ``(1/2, 4)`` (exact), so it is a normal
    double at every scale and, wherever ``float(D)`` is normal, bit-identical to ``sqrt(float(D))``. ``x`` is
    enclosed by exact rational arithmetic on ``[lo, hi]`` (monotone in ``sqrt(D)``); ``float(x)`` errs by at most
    ``2^-53 |x| + 2^-1075`` and ``atan`` is 1-Lipschitz, so with ``atan``'s rounding (a few 1e-16) this stays far
    inside the 1e-12 widening; an ``x`` beyond the double range declines (None).
    """
    a, b, c = c0 - c1, 2 * c2, c0 + c1
    discriminant = b * b - 4 * a * c
    if a == 0 or discriminant <= 0 or count != 2:
        return None
    k = (discriminant.numerator.bit_length() - discriminant.denominator.bit_length()) // 2
    power = Fraction(2) ** k
    root = Fraction(math.sqrt(float(discriminant / (power * power)))) * power
    lo_root, hi_root = root * (1 - Fraction(1, 10 ** 12)), root * (1 + Fraction(1, 10 ** 12))
    if not lo_root * lo_root <= discriminant <= hi_root * hi_root:
        return None                                              # the proposal is not certified
    result = []
    for sign in (1, -1):
        ends = sorted(((-b + sign * value) / (2 * a)) for value in (lo_root, hi_root))
        if not all(abs(end) <= _FLOAT_MAX for end in ends):
            return None
        result.append((2 * math.atan(float(ends[0])) - 1e-12, 2 * math.atan(float(ends[1])) + 1e-12))
    return result


def _snapped_edges_clear(chart, edges, segments, endpoints_by_edge, moved, tolerance, check=None) -> bool:
    """Every moved straight edge meets every other edge only at a shared vertex (chart image).

    Straight pairs are decided exactly (``_chart_segments_clear``); straight/arc pairs by the certified root
    test (``_chart_segment_arc_clear``: only intersections within twice the residual closure bound of a
    shared vertex are excused; no touch excuse); any other curved partner refuses. Pairs whose
    world boxes, each widened by its height bound above the support plane plus tol, are separated cannot
    meet in the chart and are skipped, provided the float prefilter is trustworthy: every float in it is finite
    and its error bound ``_PREFILTER_ERROR_FACTOR * eps * M / sin(u, v)`` is within ``tol`` (``M`` the largest
    magnitude among the origin, the boxes, the heights and each arc's ``(|C| + |U| + |V|) (2 + |end angles|)``;
    ``sin(u, v)`` the chart basis angle). The bound covers the arc boxes' float evaluation (``bounds`` widens
    by 16 eps (|C| + |U| + |V|); its angles err by eps |angle|), the float normal (error ~4 eps / sin(u, v)) times
    the lever ``|X - O| <= 2 M``, and the float sums of the expansion and comparison; segment boxes are outward
    by construction. Each box carries ``tol`` of margin, two per pair against the errors of two. Otherwise
    (overflow, nan from a degenerate float normal, huge coordinates against a small tol) no pair is skipped.
    ``check`` (cancellation) is polled for every pair and root.
    """
    count = len(edges)
    lo, hi, height = np.empty((count, 3)), np.empty((count, 3)), np.empty(count)
    extent, unbounded = np.zeros(count), np.zeros(count, dtype=bool)   # unbounded: no height bound (never skipped)
    with np.errstate(all="ignore"):                    # overflow / nan are detected below, not warned about
        origin = np.asarray(stations.rounded(chart.origin))
        u_float, v_float = np.asarray(stations.rounded(chart.u_vector)), np.asarray(stations.rounded(chart.v_vector))
        normal = np.cross(u_float, v_float)
        sine = np.linalg.norm(normal) / (np.linalg.norm(u_float) * np.linalg.norm(v_float))
        normal = normal / np.linalg.norm(normal)
        for index, path in enumerate(edges):
            if index in segments:
                lo[index], hi[index] = segments[index].lo, segments[index].hi
                height[index] = max(abs(float(normal @ (np.asarray(stations.rounded(point)) - origin)))
                                    for point in segments[index])
            else:
                lo[index], hi[index] = path.curve.bounds()
                curve = path.curve
                height[index] = (abs(float(normal @ (np.asarray(curve.center, dtype=float) - origin)))
                                 + abs(float(normal @ np.asarray(curve.u_vector, dtype=float)))
                                 + abs(float(normal @ np.asarray(curve.v_vector, dtype=float)))
                                 if type(curve) is EllipticArc else math.inf)
                if type(curve) is EllipticArc:
                    extent[index] = (float(np.max(np.abs(curve.center) + np.abs(curve.u_vector)
                                                  + np.abs(curve.v_vector)))
                                     * (2 + max(abs(curve.start_angle), abs(curve.start_angle + curve.sweep_angle))))
                else:
                    unbounded[index] = True
        # Chart images meet only where the world points are within both edges' heights above the support.
        expand = (height + tolerance)[:, None]
        bounded = ~unbounded
        magnitude = max(float(np.max(np.abs(origin))), float(np.max(np.abs(lo[bounded]), initial=0.)),
                        float(np.max(np.abs(hi[bounded]), initial=0.)), float(np.max(height[bounded], initial=0.)),
                        float(np.max(extent, initial=0.)))
        trusted = bool(np.isfinite(sine) and sine > 0 and np.all(np.isfinite(normal)) and math.isfinite(magnitude)
                       and np.all(np.isfinite(lo[bounded])) and np.all(np.isfinite(hi[bounded]))
                       and np.all(np.isfinite(height[bounded]))
                       and _PREFILTER_ERROR_FACTOR * np.finfo(float).eps * magnitude / sine <= tolerance)
        lo, hi = lo - expand, hi + expand
    radius2 = (2 * Fraction(tolerance) * _SNAP_RESIDUAL_GAP) ** 2
    uv = {}

    def chart_segment(index):
        if index not in uv:
            uv[index] = tuple(chart.uv(point) for point in segments[index])
        return uv[index]
    for index in sorted(moved):
        near = (np.flatnonzero(np.all(lo <= hi[index], axis=1) & np.all(hi >= lo[index], axis=1)) if trusted
                else range(count))
        for other in near:
            if check is not None:
                check()
            other = int(other)
            if other == index:
                continue
            shared = set(endpoints_by_edge[index]) & set(endpoints_by_edge[other])
            if other in segments:
                if not _chart_segments_clear(chart_segment(index), chart_segment(other), bool(shared)):
                    return False
                continue
            # the segment's end at every vertex it shares with the arc
            excused = [segments[index][k] for k in (0, 1) if endpoints_by_edge[index][k] in shared]
            if not _chart_segment_arc_clear(chart, segments[index], edges[other], excused, radius2, check):
                return False
    return True


def _cycle_ends(edges, segments, chain):
    """``(entry, exit)`` exact points of each piece of a cycle, in walking order."""
    result = []
    for index, forward in chain:
        if index in segments:
            first, last = segments[index]
        else:
            curve = edges[index].curve
            first, last = exact_vector(curve.evaluate(0.)), exact_vector(curve.evaluate(1.))
        result.append((first, last) if forward else (last, first))
    return result


def _snap_fallback(domain, vertices, lookup, edges, edge_segments, endpoints_by_edge, entries, outgoing,
                   evaluated, first_cells, areas, refused_retained, tolerance, native_area_tolerance,
                   cancellation_check, chart_exact, chart):
    """CAP-1 refusal-only fallback of the float cell route on a Plane support; None means refuse as before.

    Called only after the unchanged conservation check refused, so every accepted arrangement is
    untouched. The per-path parameter merge can keep different parameters of one exact crossing on
    different paths; vertex identity joins them, but each straight edge keeps its own end station, so cell
    loops stay open by up to the merge tolerance and their Green areas miss the check. Here the loops are
    closed at the identified vertices (``_snap_open_vertices``: straight ends only, each move at most the
    vertex-merge tolerance, curved ends within the residual bound). The result is accepted only if all of
    these hold, else None:
    - no moved edge meets another edge except at a shared vertex (``_snapped_edges_clear``);
    - the embedding walk yields exactly the first pass's cycles, each with the same negligible/material
      decision and area sign, and the same cells and hole ownership (snapping moved geometry only);
    - every cycle closes within ``tolerance * _SNAP_RESIDUAL_GAP`` (exact distances);
    - the unchanged conservation check with the unchanged tolerance.
    Cycles without a moved edge reuse their first-pass loop, area and material decision. Any GeometryError
    on the way returns None; a cancellation propagates.
    """
    from time import perf_counter
    from .runtime_diagnostics import _increment, _record
    started = perf_counter()
    _increment("arrangement_snap_fallback_attempts")
    cancelled = []

    def check():
        if cancellation_check is not None and cancellation_check():
            cancelled.append(True)
            raise GeometryError("intersection arrangement cancelled")

    outer_area, original = areas
    accepted = False
    try:
        representatives = [station if station is not None else exact_vector(vertices[vertex_id])
                           for vertex_id, station in enumerate(lookup.exact)]
        check()
        snapped = _snap_open_vertices(edges, edge_segments, endpoints_by_edge, representatives, tolerance=tolerance)
        check()
        if snapped is not None:
            new_edges, new_segments, moved, max_move2, snapped_vertices, open_curved, max_curved2 = snapped
            if moved and _snapped_edges_clear(chart, new_edges, new_segments, endpoints_by_edge, moved, tolerance,
                                              check):
                new_entries = list(entries)
                for index in sorted(moved):
                    check()
                    # The float order at a vertex with a curved edge uses atan2 of this direction's floats: they
                    # must convert faithfully (see _FLOAT_ANGLE_WINDOW's comment), else refuse.
                    direction = chart_exact.uv_direction(tuple(b - a for a, b in zip(*new_segments[index])))
                    if not all(_float_faithful(value) for value in direction):
                        raise GeometryError("snapped edge direction is outside the float range")
                    new_entries[index] = _outgoing_entries(domain, chart_exact, new_segments, index, new_edges[index])
                touched = {vertex_id: [] for index in sorted(moved) for vertex_id in endpoints_by_edge[index]}
                for (start, end), (first_entry, second_entry) in zip(endpoints_by_edge, new_entries):
                    if start in touched:
                        touched[start].append(first_entry)
                    if end in touched:
                        touched[end].append(second_entry)
                new_outgoing = list(outgoing)
                for vertex_id, values in touched.items():
                    check()
                    _order_outgoing(values, True, chart, new_segments)
                    new_outgoing[vertex_id] = values
                cycles, walked, same = [], set(), [True]
                gap_bound2 = (Fraction(tolerance) * _SNAP_RESIDUAL_GAP) ** 2
                max_gap2 = [Fraction(0)]

                def visit(chain):
                    walked.add(chain)
                    if chain not in evaluated:
                        same[0] = False
                        return
                    old = evaluated[chain]
                    ends = _cycle_ends(new_edges, new_segments, chain)
                    for k, (_entry, exit_point) in enumerate(ends):
                        following = ends[(k + 1) % len(ends)][0]
                        if following != exit_point:
                            max_gap2[0] = max(max_gap2[0], stations.distance2(exit_point, following))
                    if not any(index in moved for index, _direction in chain):
                        item = old
                    else:
                        item = _float_cycle(domain, new_edges, chain, tolerance, native_area_tolerance,
                                            check=check)
                        if (item is None) != (old is None) or (item is not None and (item[2] > 0) != (old[2] > 0)):
                            same[0] = False
                    if item is not None:
                        cycles.append(item)
                _walk_cycles(new_edges, endpoints_by_edge, new_outgoing, check, visit)
                if same[0] and walked == set(evaluated) and max_gap2[0] <= gap_bound2:
                    check()
                    cells, retained, _outer, _original = _float_material_cells(domain, cycles, tolerance,
                                                                               native_area_tolerance, areas)
                    # The unchanged conservation inequality and tolerance, written so that NaN fails it.
                    accepted = (cells == first_cells and bool(cells)
                                and abs(original-retained) <= native_area_tolerance)
    except _r4_trim.TrimMembershipRefusal:
        raise
    except (GeometryError, OverflowError):            # OverflowError: a rational beyond the double range
        if cancelled:
            raise
        accepted = False
    # A cancellation requested while a validator was refusing (validators may not poll) or during the final
    # material-cell computation is still a cancellation: polled before committing either outcome.
    check()
    if not accepted:
        _increment("arrangement_snap_fallback_refusals")
        return None
    _increment("arrangement_snap_fallbacks")
    _increment("arrangement_snap_moved_edges", len(moved))
    _record("arrangement_snap_fallback", {
        "face_id": domain.face_id, "moved_edges": len(moved), "snapped_vertices": snapped_vertices,
        "open_curved_vertices": open_curved, "max_move": math.sqrt(max_move2),
        "max_curved_disagreement": math.sqrt(max_curved2), "max_cycle_gap": math.sqrt(max_gap2[0]),
        "refused_ratio": float(abs(original-refused_retained)/native_area_tolerance),
        "accepted_ratio": float(abs(original-retained)/native_area_tolerance),
        "seconds": perf_counter()-started})
    return MaterialArrangement(domain.face_id, tuple(new_edges), cells, retained, tolerance,
                               native_area_tolerance, domain.support, -1 if outer_area < 0 else 1)


# ----------------------------------------------------------------------------------- exact planar containment (R1b)

_EPS_EXACT = Fraction(np.finfo(float).eps)


def _within(value: Fraction, bound_squared: Fraction) -> bool:
    """``|value| <= sqrt(bound_squared)`` exactly."""
    return value * value <= bound_squared


@dataclass(frozen=True, slots=True)
class _ExactBoundaryLine:
    start: tuple
    direction: tuple
    length2: Fraction
    uv_start: tuple
    uv_direction: tuple
    start_level: Fraction
    delta_level: Fraction
    normal2: Fraction


def _prepare_exact_boundary_line(chart, curve):
    start, end = exact_vector(curve.start), exact_vector(curve.end)
    direction = tuple(b - a for a, b in zip(start, end))
    normal = tuple(value / chart._scale for value in chart._dual_v)
    return _ExactBoundaryLine(
        start, direction, exact_dot(direction, direction),
        chart.uv(start), chart.uv_direction(direction),
        exact_dot(normal, start) - exact_dot(normal, chart.origin),
        exact_dot(normal, direction), exact_dot(normal, normal),
    )


def _following_index(count, index, roots_at):
    """Index of the next curve after ``index`` with roots (horizontal curves, None roots, walked over)."""
    return next((index + distance) % count for distance in range(1, count + 1)
                if roots_at((index + distance) % count)[0] is not None)


def _junction_on_ray(count, index, roots_at):
    """Whether the junction after the non-horizontal curve ``index`` lies on the ray (T2-0 fix 2).

    ``roots_at(i)`` is (roots, ends) of curve ``i``: its ray roots (None when it lies
    on the ray) and its ends (0, 1) within the tolerance band of the level. The
    junction's vertex lies on the ray when either band test accepts it or a
    horizontal run (curves within the band) joins the two curves. Only then may a
    junction crossing be located at the vertex; off the band it is located at the
    skipped end root, up to 8 eps of the curve's length away from the vertex
    (``MaterialDomain._unowned_junction_crossing``). Shared by the float and both
    exact routes.
    """
    if 1 in roots_at(index)[1]:
        return True
    following = _following_index(count, index, roots_at)
    return 0 in roots_at(following)[1] or following != (index + 1) % count


def _compare_numbers(a, b) -> int:
    return int(a > b) - int(a < b)


def _window_roots_ambiguous(count, roots_at, parameters, window, compare) -> bool:
    """Clause (c) of the junction rule's domain: whether this query's roots leave it.

    True when a curve has two roots within 8 eps of the same end, or a curve's root strictly inside its
    end window (``1 - 8 eps <= t < 1``) meets the following non-horizontal curve's root strictly inside
    its start window (``0 < t <= 8 eps``): two crossings at one junction (an apex/spike). The parent
    rule then decides the query. ``parameters(i)`` are curve ``i``'s roots clamped to [0, 1] and
    deduplicated; ``compare(a, b)`` is their sign comparison. Shared by the float and both exact routes.
    """
    for index in range(count):
        if roots_at(index)[0] is None:
            continue
        ts = parameters(index)
        ends = [t for t in ts if compare(t, 1 - window) >= 0]
        if sum(compare(t, window) <= 0 for t in ts) > 1 or len(ends) > 1:
            return True
        if any(compare(t, 1) < 0 for t in ends) and any(
                compare(t, 0) > 0 and compare(t, window) <= 0
                for t in parameters(_following_index(count, index, roots_at))):
            return True
    return False


def _exact_horizontal_roots(chart, curve, level, tolerance, *, prepared=None, ends=False):
    """Exact replica of ``MaterialDomain.horizontal_roots`` for a LinePath on a Plane.

    The chart's v-level ``level`` is the world plane ``n . x = level + n . origin``
    with ``n`` the exact dual row of ``v`` (the pseudo-inverse row ``horizontal_roots``
    uses). The scalar tolerance ``tolerance * |n|`` is compared through squares.
    Returns None (coincident), or the sorted roots in [0, 1] with the 128-eps
    endpoint snapping of the float route. With ``ends``, the pair (that result,
    the curve ends within the band of the level), as ``_horizontal_roots_and_ends``.
    """
    roots, endpoints = _exact_horizontal_roots_and_ends(chart, curve, level, tolerance, prepared=prepared)
    return (roots, endpoints) if ends else roots


def _exact_horizontal_roots_and_ends(chart, curve, level, tolerance, *, prepared=None):
    if prepared is None:
        normal = tuple(value / chart._scale for value in chart._dual_v)
        offset = level + exact_dot(normal, chart.origin)
        bound2 = Fraction(tolerance) ** 2 * exact_dot(normal, normal)
        start_point, end_point = exact_vector(curve.start), exact_vector(curve.end)
        start = exact_dot(normal, start_point) - offset
        delta = exact_dot(normal, tuple(b - a for a, b in zip(start_point, end_point)))
    else:
        bound2 = Fraction(tolerance) ** 2 * prepared.normal2
        start = prepared.start_level - level
        delta = prepared.delta_level
    if _within(start, bound2) and _within(start + delta, bound2):
        return None, ()
    if delta == 0:
        return (), ()
    root = -start / delta
    below = root < 0 and not _within(root, bound2)
    above = root > 1 and not _within(root - 1, bound2)
    roots = () if (below or above) else (min(Fraction(1), max(Fraction(0), root)),)
    endpoints = tuple(t for t, value in ((Fraction(0), start), (Fraction(1), start + delta)) if _within(value, bound2))
    snapped = []
    length2 = (exact_dot(tuple(b - a for a, b in zip(start_point, end_point)),
                        tuple(b - a for a, b in zip(start_point, end_point)))
               if prepared is None else prepared.length2)
    tol2 = Fraction(tolerance) ** 2
    for root in roots:
        # S1a: snap to an accepted endpoint when the sub-piece is no longer than tol.
        root = next((t for t in endpoints if (root - t) ** 2 * length2 <= tol2), root)
        if root not in snapped:
            snapped.append(root)
    return tuple(snapped), endpoints


def _exact_point_on_segment(curve, world, tolerance) -> bool:
    """Exact replica of ``point_parameters(LinePath, world, tolerance=...)`` being non-empty."""
    start, end = exact_vector(curve.start), exact_vector(curve.end)
    tol2 = Fraction(tolerance) ** 2
    direction = tuple(b - a for a, b in zip(start, end))
    length2 = exact_dot(direction, direction)
    # Refused before the endpoint test, on the float route's own condition (its
    # float squared length, a function of the stored doubles only). A segment of
    # exact stations (a derived piece, T-b/D8 E1) is refused only when exactly degenerate.
    derived = any(type(value) is Fraction for value in (*curve.start, *curve.end))
    float_direction = None if derived else np.asarray(curve.end, dtype=float) - np.asarray(curve.start, dtype=float)
    if length2 == 0 or (float_direction is not None and float(float_direction @ float_direction) == 0):
        raise GeometryError("degenerate arrangement line")
    if any(sum((a - b) ** 2 for a, b in zip(end_point, world)) <= tol2 for end_point in (start, end)):
        return True
    parameter = exact_dot(tuple(p - a for p, a in zip(world, start)), direction) / length2
    tolerance_exact = Fraction(tolerance)
    if not (-tolerance_exact <= parameter <= 1 + tolerance_exact):
        return False
    point = tuple(a + parameter * d for a, d in zip(start, direction))
    return sum((a - b) ** 2 for a, b in zip(point, world)) <= tol2


def _contains_loop_exact(chart, loop, uv, tolerance, *, boundary=True, prepared=None, junctions=False):
    """Exact replica of ``MaterialDomain.contains_loop`` for straight loops on a Plane.

    The same rules as the float route (horizontal-ray roots, the world-distance
    boundary test at each crossing, horizontal edges by point membership, the
    8-eps endpoint windows and the half-open parity bookkeeping), evaluated in
    exact rational arithmetic on the stored doubles (robust-predicate R1b).
    ``junctions``: the T2-0 junction rule applies (``MaterialDomain._junction_rule_applies``).
    """
    u_query, v_query = uv
    tol2 = Fraction(tolerance) ** 2
    window = 8 * _EPS_EXACT

    def line_data(curve):
        key = id(curve)
        entry = prepared.get(key)
        if entry is None or entry[0] is not curve:
            # Lazy construction preserves the predicate's edge visitation and
            # refusal order; a failed construction is never retained.
            entry = (curve, _prepare_exact_boundary_line(chart, curve))
            prepared[key] = entry
        return entry[1]

    def station_uv(curve, t):
        if prepared is not None:
            data = line_data(curve)
            # Exact affine interpolation: the same rational coordinates as
            # projecting the exact world station, without repeated chart work.
            return tuple(a + t * d for a, d in zip(data.uv_start, data.uv_direction))
        start, end = exact_vector(curve.start), exact_vector(curve.end)
        return chart.uv(tuple(a + t * (b - a) for a, b in zip(start, end)))

    root_cache = {}

    def roots_and_ends(curve):
        if prepared is None:
            return _exact_horizontal_roots(chart, curve, v_query, tolerance, ends=True)
        key = id(curve)
        if key not in root_cache:
            root_cache[key] = _exact_horizontal_roots(
                chart, curve, v_query, tolerance, prepared=line_data(curve), ends=True)
        return root_cache[key]

    def world_distance2(du, dv):
        vector = tuple(du * a + dv * b for a, b in zip(chart.u_vector, chart.v_vector))
        return exact_dot(vector, vector)

    count = len(loop)
    found = {}

    def roots_at(index):
        index %= count
        if index not in found:
            found[index] = roots_and_ends(loop[index].curve)
        return found[index]

    winding = 0
    for index, path in enumerate(loop):
        curve = path.curve
        roots = roots_at(index)[0]
        if roots is None:
            if _exact_point_on_segment(curve, chart.world(u_query, v_query), tolerance):
                return boundary
            continue
        roots = sorted(set(roots))
        for position, t in enumerate(roots):
            point_u, point_v = station_uv(curve, t)
            if world_distance2(point_u - u_query, point_v - v_query) <= tol2:
                return boundary
            if point_u <= u_query or t >= 1 - window:
                continue
            if t <= window:
                previous = loop[index - 1].curve
                previous_roots = roots_at(index - 1)[0]
                for distance in range(2, count + 1):
                    if previous_roots is not None:
                        break
                    previous = loop[index - distance].curve
                    previous_roots = roots_at(index - distance)[0]
                previous_lower = max((r for r in (previous_roots or ()) if r < 1 - window), default=Fraction(0))
                before = station_uv(previous, (previous_lower + 1) / 2)[1] - v_query
            else:
                previous_root = roots[position - 1] if position else Fraction(0)
                before = station_uv(curve, (previous_root + t) / 2)[1] - v_query
            next_root = roots[position + 1] if position + 1 < len(roots) else Fraction(1)
            after = station_uv(curve, (t + next_root) / 2)[1] - v_query
            if before <= 0 < after:
                winding += 1
            elif after <= 0 < before:
                winding -= 1
    # Vertex junctions no start root owns (T2-0; MaterialDomain._unowned_junction_crossing), only
    # inside the rule's domain.
    if not junctions or _window_roots_ambiguous(count, roots_at, lambda i: sorted(set(roots_at(i)[0])),
                                                window, _compare_numbers):
        return winding != 0
    for index in range(count):
        roots = roots_at(index)[0]
        if roots is None:
            continue
        following = _following_index(count, index, roots_at)
        following_roots = roots_at(following)[0]
        first = min(following_roots, default=Fraction(1))
        if first <= window:
            continue
        end_roots = [t for t in roots if t >= 1 - window]
        on_ray = _junction_on_ray(count, index, roots_at)
        if not (on_ray or end_roots):
            continue
        previous_lower = max((r for r in roots if r < 1 - window), default=Fraction(0))
        before = station_uv(loop[index].curve, (previous_lower + 1) / 2)[1] - v_query
        after = station_uv(loop[following].curve, first / 2)[1] - v_query
        if not (before <= 0 < after or after <= 0 < before):
            continue
        # T2-0 fix 2: off the band the crossing is the end root itself, not the vertex.
        location = (station_uv(loop[following].curve, Fraction(0)) if on_ray
                    else station_uv(loop[index].curve, min(end_roots)))
        if location[0] <= u_query:
            continue
        winding += 1 if before <= 0 else -1
    return winding != 0
