"""Face moments in a frame, optionally clipped below a plane (generality slice H1a).

A face contributes ``int phi(P) (n . N) dA`` over the face (or its part below the frame's plane
``zeta = 0``), where ``(xi, eta, zeta)`` are coordinates in an orthonormal frame with unit normal
``n`` (third axis), ``N`` is the face's area normal oriented by its loop, and ``phi`` is a vector of
fields of the frame coordinates. With ``phi = (zeta, xi zeta, eta zeta, zeta^2 / 2)`` over a closed
outward shell this is the volume and its first moments (divergence theorem, ``F = phi n``); clipped
below ``zeta = 0`` it is the submerged volume, because ``F`` vanishes on the waterplane. With
``phi = (1, xi, eta, xi^2, xi eta, eta^2)`` (divergence-free fields) the clipped sums are minus the
waterplane area and its moments (H1b).

Every face is a chart: a NURBS face its own chart; a plane face the plane's own ``(u, v)`` frame,
in any orientation. Green's theorem in the chart, with an inner coordinate ``s`` and an outer ``w``
(``(u, v)`` or, swapped, ``(v, u)``), gives ``int int g ds dw = oint G dw`` with ``g = phi(S) (n .
(S_s x S_w))`` and ``G(s, w) = int_0^s g(r, w) H(-zeta) dr``. The inner Gauss-Legendre rule is split
at the chart's knots in ``s`` and, clipped, at the iso-line's roots of ``zeta`` (plane: the linear
root; NURBS: the roots of the polynomial ``zeta W`` per knot span). Clipped, ``G`` is only piecewise
smooth along the boundary, so the boundary rule is split at knots, arc pieces, the edges' crossings
of the plane and the levels ``w*`` where the waterline crosses the base line ``s = 0`` (there the
iso-line's root leaves ``[0, s]``). The inner coordinate is the one along which ``zeta`` varies most
over the face (the waterline then crosses the iso-lines transversally; a waterline turning back in
``w`` inside the face leaves a square-root kink that the order-doubling estimate reports).
Values are quadratures (the caller compares two orders), not rigorous bounds.

Orientation: ``N`` follows the outer loop. A hole counts against its outer loop whichever way it is
stored: validation prescribes its traversal only for complete section loops (``winding_with_outer``).

Boundaries: straight lines and plane x NURBS section edges on plane faces, or straight lines and curves of NURBS
surfaces lying exactly in the plane (``in_plane_curves``: the certified closed boundary, piece by piece); section edges and
straight chart segments on NURBS faces. Anything else refuses (``GeometryError``).
"""
from __future__ import annotations

from fractions import Fraction
import math
import threading

import numpy as np
from ._fixed_sums import weighted_columns

from .curves import Straight
from .errors import GeometryError
from .support_curves import PlaneNurbsCurve


class Frame:
    """An orthonormal frame: ``origin``, longitudinal ``e1``, transverse ``e2`` and normal ``n``
    (``e1 x e2 = n``); ``local(points)`` gives ``(xi, eta, zeta)``."""

    def __init__(self, origin, e1, e2, normal=None):
        e1 = np.asarray(e1, dtype=float)
        e2 = np.asarray(e2, dtype=float)
        e1 = e1 / np.linalg.norm(e1)
        e2 = e2 - (e2 @ e1) * e1
        norm = float(np.linalg.norm(e2))
        if not norm > 0 or not np.all(np.isfinite(e1)):
            raise GeometryError("a frame needs two independent directions")
        e2 = e2 / norm
        self.origin = np.asarray(origin, dtype=float)
        # an explicit unit normal (orthogonal to e1, e2 by construction) is kept as given, so the plane's
        # offset is computed with the caller's normal (review H1 round 2: a recomputed cross product
        # moved a plane given by a far point)
        n = np.cross(e1, e2) if normal is None else np.asarray(normal, dtype=float)
        self.axes = np.stack((e1, e2, n))
        self._given = None

    def give_plane(self, normal, offset) -> None:
        """The plane ``zeta = 0`` as the caller gave it, exactly; it holds as long as the frame is not changed."""
        self._given = (normal, offset), (self.origin.tolist(), self.normal.tolist())

    def exact_plane(self) -> tuple:
        """``(normal, offset)`` in fractions: the plane ``normal . X = offset`` is ``zeta = 0``, before any unit normal or foot
        point was rounded where the caller's own data are known (``give_plane``)."""
        from fractions import Fraction
        if self._given is not None and self._given[1] == (self.origin.tolist(), self.normal.tolist()):
            return self._given[0]
        normal, origin = (tuple(Fraction(float(x)) for x in np.ravel(vector)) for vector in (self.normal, self.origin))
        return normal, sum(a * b for a, b in zip(normal, origin))

    @classmethod
    def world(cls, origin=(0., 0., 0.)) -> "Frame":
        return cls(origin, (1., 0., 0.), (0., 1., 0.))

    @property
    def normal(self) -> np.ndarray:
        return self.axes[2]

    def local(self, points) -> np.ndarray:
        return (np.asarray(points, dtype=float) - self.origin) @ self.axes.T

    def zeta(self, points) -> np.ndarray:
        return (np.asarray(points, dtype=float) - self.origin) @ self.axes[2]


def volume_fields(local) -> np.ndarray:
    """``zeta, xi zeta, eta zeta, zeta^2 / 2``: volume and its first moments (``xi, eta, zeta``)."""
    xi, eta, zeta = local[:, 0], local[:, 1], local[:, 2]
    return np.stack((zeta, xi * zeta, eta * zeta, .5 * zeta * zeta), axis=1)


def waterplane_fields(local) -> np.ndarray:
    """``1, xi, eta, xi^2, xi eta, eta^2``: minus the waterplane area and its moments when clipped."""
    xi, eta = local[:, 0], local[:, 1]
    return np.stack((np.ones_like(xi), xi, eta, xi * xi, xi * eta, eta * eta), axis=1)


# ------------------------------------------------------------------ charts (in (u, v))


def _exact_unit_roots(bernstein) -> list:
    """Roots in ``(0, 1)`` of a polynomial given by exact Bernstein coefficients on ``[0, 1]``: exact
    isolation (``exact_levels``, Sturm) and exact bisection to ``2**-56``; a polynomial of one strict
    sign has none (review H1 round 4: float Chebyshev roots of ill-conditioned polynomials were off by
    1e-7)."""
    from fractions import Fraction
    from .exact_levels import _bernstein_to_power, _roots_in_unit, _trim, _value
    if all(c > 0 for c in bernstein) or all(c < 0 for c in bernstein):
        return []
    if all(c == 0 for c in bernstein):
        return []                                               # identically zero: no isolated root
    power = _bernstein_to_power(list(bernstein))
    if len(_trim(power)) == 1:
        return []
    found = []
    for lo, hi, g in _roots_in_unit(power):
        if lo == hi:
            root = lo
        else:
            low_sign = _value(g, lo) > 0
            while hi - lo > Fraction(1, 2 ** 56):
                middle = (lo + hi) / 2
                value = _value(g, middle)
                if value == 0:
                    lo = hi = middle
                    break
                if (value > 0) == low_sign:
                    lo = middle
                else:
                    hi = middle
            root = (lo + hi) / 2
        if 0 < root < 1:
            found.append(root)
    return found


def _casteljau(values, fraction):
    work = list(values)
    for _ in range(len(work) - 1):
        work = [(1 - fraction) * a + fraction * b for a, b in zip(work, work[1:])]
    return work[0]


def _exact_power_on_unit(samples) -> list:
    """Exact Bernstein coefficients on ``[0, 1]`` of the polynomial of degree ``len(samples) - 1``
    through the values at ``k / degree`` (Newton interpolation, then power -> Bernstein)."""
    from fractions import Fraction
    from math import comb
    degree = len(samples) - 1
    xs = [Fraction(k, degree) for k in range(degree + 1)]
    table = list(samples)
    coefficients = [table[0]]
    for level in range(1, degree + 1):
        table = [(table[i + 1] - table[i]) / (xs[i + level] - xs[i]) for i in range(len(table) - 1)]
        coefficients.append(table[0])
    power = [Fraction(0)] * (degree + 1)                    # expand the Newton form
    basis = [Fraction(1)]
    for k, c in enumerate(coefficients):
        for i, b in enumerate(basis):
            power[i] += c * b
        basis = [Fraction(0)] + basis
        for i in range(len(basis) - 1):
            basis[i] -= xs[k] * basis[i + 1]
    # power a_i x^i -> Bernstein b_j = sum_{i <= j} C(j, i) / C(n, i) a_i
    return [sum(Fraction(comb(j, i), comb(degree, i)) * power[i] for i in range(j + 1)) for j in range(degree + 1)]


class _PlaneChart:
    def __init__(self, plane, frame):
        self.origin = np.asarray(plane.origin, dtype=float)
        self.u = np.asarray(plane.u_vector, dtype=float)
        self.v = np.asarray(plane.v_vector, dtype=float)
        self.inverse = np.linalg.pinv(np.stack((self.u, self.v), axis=1))      # 2 x 3
        n = frame.normal
        self.depth = (float(frame.zeta(self.origin[None])[0]), float(n @ self.u), float(n @ self.v))
        self.knots = ((), ())

    def to_chart(self, points, rates):
        return (np.asarray(points) - self.origin) @ self.inverse.T, np.asarray(rates) @ self.inverse.T

    def evaluate(self, uv):
        return self.origin + uv[:, :1] * self.u + uv[:, 1:] * self.v

    def jacobian(self, uv, n):
        return np.full(len(uv), float(n @ np.cross(self.u, self.v)))

    def gradient_scale(self, axis):
        return abs(self.depth[1 + axis])

    def roots(self, axis, fixed, lo, hi):
        """Roots of zeta along the line where coordinate ``axis`` runs and the other is ``fixed``."""
        c0, *c = self.depth
        slope, other = c[axis], c[1 - axis]
        if slope == 0.0:
            return []
        root = -(c0 + other * fixed) / slope
        return [root] if lo < root < hi else []


class _NurbsChart:
    def __init__(self, surface, frame):
        from .nurbs import NurbsSurface
        self.surface = surface
        knots = []
        for values, (r0, r1) in ((surface.knots_u, surface.u_range), (surface.knots_v, surface.v_range)):
            knots.append(tuple(sorted({(k - r0) / (r1 - r0) for k in values if 0 < (k - r0) / (r1 - r0) < 1})))
        self.knots = tuple(knots)
        self.degrees = (surface.degree_u, surface.degree_v)
        # zeta W as a polynomial B-spline surface: controls w (n . P - n . o), unweighted
        n, d = frame.normal, float(frame.normal @ frame.origin)
        weights = surface.weights or tuple((1.,) * len(row) for row in surface.controls)
        heights = tuple(tuple((w * (float(n @ np.asarray(p)) - d), 0., 0.) for p, w in zip(row, wrow))
                        for row, wrow in zip(surface.controls, weights))
        self.height = NurbsSurface(surface.degree_u, surface.degree_v, surface.knots_u, surface.knots_v, heights,
                                   None, surface.u_range, surface.v_range)
        self.frame = frame
        self._patches = None

    def patches(self):
        """Exact Bezier sub-patches of ``G = n . (W P) - d W`` for the frame's plane (exact n, d)."""
        if self._patches is None:
            from fractions import Fraction
            from .plane_nurbs import sub_patches_of
            n = tuple(Fraction(float(x)) for x in self.frame.normal)
            d = sum(a * Fraction(float(b)) for a, b in zip(n, self.frame.origin))
            self._patches = sub_patches_of(n, d, self.surface)
        return self._patches

    def to_knot(self, axis, chart_value):
        from fractions import Fraction
        r0, r1 = (Fraction(x) for x in (self.surface.u_range if axis == 0 else self.surface.v_range))
        return r0 + Fraction(float(chart_value)) * (r1 - r0), r0, r1

    def value_exact(self, knot_u, knot_v):
        """Exact ``G`` at a knot point (its sub-patch's Bernstein form)."""
        for patch in self.patches():
            (u0, u1), (v0, v1) = patch.u_range, patch.v_range
            if u0 <= knot_u <= u1 and v0 <= knot_v <= v1:
                column = [_casteljau(row, (knot_v - v0) / (v1 - v0)) for row in patch.coefficients]
                return _casteljau(column, (knot_u - u0) / (u1 - u0))
        raise GeometryError("a chart point outside the surface's sub-patches")

    def evaluate(self, uv):
        return self.surface.evaluate_many(uv)

    def jacobian(self, uv, n):
        s_u, s_v = self.surface.derivatives_many(uv)
        return np.cross(s_u, s_v) @ n

    def gradient_scale(self, axis):
        grid = np.linspace(0., 1., 9)
        uv = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        h = self.height.evaluate_many(uv)[:, 0]
        rates = self.height.derivatives_many(uv)[axis][:, 0]
        # weight by nearness to the waterline: where |zeta W| is small relative to its range
        span = float(np.max(np.abs(h))) or 1.0
        near = np.exp(-(h / (.1 * span)) ** 2)
        return float(np.sum(near * np.abs(rates)) / max(float(np.sum(near)), 1e-300))

    def roots(self, axis, fixed, lo, hi):
        """Roots of zeta along the chart line where coordinate ``axis`` runs and the other is ``fixed``:
        per sub-patch the exact Bernstein restriction, isolated and bisected exactly."""
        other = 1 - axis
        level, q0, q1 = self.to_knot(other, fixed)
        r0, r1 = (self.surface.u_range if axis == 0 else self.surface.v_range)
        found = set()
        for patch in self.patches():
            line = patch.v_range if other == 1 else patch.u_range
            if not line[0] <= level <= line[1]:
                continue
            fraction = (level - line[0]) / (line[1] - line[0])
            c = patch.coefficients
            if axis == 0:
                bernstein = [_casteljau(row, fraction) for row in c]
                s0, s1 = patch.u_range
            else:
                bernstein = [_casteljau([row[j] for row in c], fraction) for j in range(len(c[0]))]
                s0, s1 = patch.v_range
            for root in _exact_unit_roots(bernstein):
                chart = float((s0 + root * (s1 - s0) - r0) / (r1 - r0))
                if lo < chart < hi:
                    found.add(chart)
        return sorted(found)


def _waterline_turns(surface, frame, axis, box=None) -> list:
    """The levels of the outer coordinate (``1 - axis``) where the waterline on a NURBS surface may turn
    back (where it is tangent to the inner coordinate's iso-lines: ``G = 0`` and ``G_inner = 0``), by exact
    Bernstein subdivision of ``G = n . (W P) - d W`` on the surface's Bezier sub-patches: a box is dropped
    once ``G`` or ``G_inner`` has one strict sign on it (no turn there); boxes left at the depth limit give
    their mid-level (review H1 round 3: a sampled search could miss a narrow excursion). Closed waterline
    loops need no path topology here (H1-F1: P1 refuses cycles; their two extreme levels are turns like any
    other). A surface lying in the waterplane refuses. ``box`` (the face's outward chart box) restricts the
    search to the face's part of the support (review H1 round 2)."""
    from fractions import Fraction
    from .plane_nurbs import PlaneNurbsNotCertified, _all_sign, _split_u, _split_v, sub_patches_of
    (r0, r1), (q0, q1) = surface.u_range, surface.v_range
    sub = surface
    if box is not None:
        from .nurbs import NurbsSurface
        (u0, u1), (v0, v1) = box
        sub = NurbsSurface(surface.degree_u, surface.degree_v, surface.knots_u, surface.knots_v,
                           surface.controls, surface.weights, (r0 + u0 * (r1 - r0), r0 + u1 * (r1 - r0)),
                           (q0 + v0 * (q1 - q0), q0 + v1 * (q1 - q0)))
    n = tuple(Fraction(float(x)) for x in frame.normal)
    d = sum(a * Fraction(float(b)) for a, b in zip(n, frame.origin))
    try:
        patches = sub_patches_of(n, d, sub)
    except PlaneNurbsNotCertified as error:
        raise GeometryError(f"the waterline on a NURBS face is not certified: {error}") from None
    if all(c == 0 for patch in patches for row in patch.coefficients for c in row):
        raise GeometryError("a NURBS face lies in the waterplane")
    other = 1 - axis
    low, width = (r0, r1 - r0) if other == 0 else (q0, q1 - q0)
    levels, examined = [], 0
    # a waterline may turn exactly on a knot line of the inner coordinate (a C0 crease: the inner
    # derivative has one sign on each side, review H1-F round 1): every crossing of the waterline with
    # a sub-patch's inner-coordinate edge is taken as a level (an extra split where it is no turn)
    for patch in patches:
        c = patch.coefficients
        line = patch.v_range if other == 1 else patch.u_range
        for edge in ((c[0], c[-1]) if axis == 0 else ([row[0] for row in c], [row[-1] for row in c])):
            for root in _exact_unit_roots(list(edge)):
                levels.append((float(line[0] + root * (line[1] - line[0])) - low) / width)
            if edge[0] == 0:
                levels.append((float(line[0]) - low) / width)
            if edge[-1] == 0:
                levels.append((float(line[1]) - low) / width)
    for patch in patches:
        pending = [(patch.u_range, patch.v_range, patch.coefficients, 0)]
        while pending:
            u_range, v_range, c, depth = pending.pop()
            examined += 1
            if examined > 200000:
                raise GeometryError("the waterline's turning points are not resolved (budget)")
            if _all_sign([x for row in c for x in row]):
                continue                                        # no waterline in this box
            if all(x == 0 for row in c for x in row):
                raise GeometryError("a NURBS face lies partly in the waterplane")
            if axis == 0:
                rates = [c[i + 1][j] - c[i][j] for i in range(len(c) - 1) for j in range(len(c[0]))]
            else:
                rates = [c[i][j + 1] - c[i][j] for i in range(len(c)) for j in range(len(c[0]) - 1)]
            if _all_sign(rates):
                continue                                        # G_inner has one sign: no turn here
            if depth >= 40:
                rng = v_range if other == 1 else u_range
                levels.append((float((rng[0] + rng[1]) / 2) - low) / width)
                continue
            um, vm = (u_range[0] + u_range[1]) / 2, (v_range[0] + v_range[1]) / 2
            left, right = _split_u(c)
            for (ua, ub), half in (((u_range[0], um), left), ((um, u_range[1]), right)):
                lower, upper = _split_v(half)
                pending.append(((ua, ub), (v_range[0], vm), lower, depth + 1))
                pending.append(((ua, ub), (vm, v_range[1]), upper, depth + 1))
    # distinct levels are all kept (a few per turn from its depth-limit boxes, each only an extra split):
    # merging nearby ones averaged two genuine turns 1e-9 apart in a compressed rational chart away
    # (review H1-F round 3)
    return sorted(set(levels))


def _chart_box(model, face):
    """An outward chart box of a NURBS face: section edges by their certified chart bounds, straight
    chart segments by their ends; clamped to the chart and widened by a little."""
    from .nurbs import CurveOnSurface
    lows, highs = [], []
    for loop in (face.loop,) + tuple(face.holes):
        for item in loop:
            curve = model.edges[item.edge].curve
            if isinstance(curve, PlaneNurbsCurve):
                low, high = curve.chart_bounds()
            elif isinstance(curve, CurveOnSurface):
                ends = np.array([[float(v) for v in curve.pcurve.exact_point(s)] for s in (0, 1)])
                low, high = ends.min(axis=0), ends.max(axis=0)
            else:
                return None
            lows.append(low)
            highs.append(high)
    low, high = np.min(lows, axis=0), np.max(highs, axis=0)
    pad = 1e-9 + 1e-9 * (high - low)
    low, high = np.clip(low - pad, 0.0, 1.0), np.clip(high + pad, 0.0, 1.0)
    if np.any(high <= low):
        return None
    return (float(low[0]), float(high[0])), (float(low[1]), float(high[1]))


def _chart(face, frame):
    from .nurbs import NurbsSurface
    from .surfaces import Plane
    if isinstance(face.surface, Plane):
        return _PlaneChart(face.surface, frame)
    if isinstance(face.surface, NurbsSurface):
        if _knots_shifted(face.surface):
            # float surface evaluation remaps the chart to far-shifted knots and moves points (review H1
            # round 5: a wet interval was classified dry): refused, not approximated
            raise GeometryError(f"face {face.id}: the NURBS knot domain lies too far from the origin for "
                                "face moments")
        return _NurbsChart(face.surface, frame)
    raise GeometryError(f"face {face.id}: only plane and NURBS faces have face moments")


# ------------------------------------------------------------------ boundaries


def _knots_shifted(surface) -> bool:
    """Whether float chart-to-knot maps lose more than about 20 bits on this surface (knot domains far
    from the origin relative to their width, review H1 round 1): then the exact evaluation is used."""
    for low, high in (surface.u_range, surface.v_range):
        if max(abs(low), abs(high)) > 2.0 ** 20 * abs(high - low):
            return True
    return False


def _section_float(curve, t):
    """Float points of a plane x NURBS section edge for quadrature: ``(chart, chart rates, world, world
    rates)`` at parameters ``t``. The same arcs as the exact definition (slicing coordinate affine in
    ``t``); the dependent knot coordinate by a vectorised float bisection of the plane function over
    the arc's box, polished by Newton. Points whose box shows no sign change (inside an end root's
    interval) fall back to the exact evaluation."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    if _knots_shifted(curve.surface):
        return (curve.chart(t), curve.chart_derivative(t), curve.evaluate(t), curve.derivative(t))
    arcs = curve._arcs()
    count = len(arcs)
    a, b = (float(value) for value in curve.domain)
    scaled = (a + t * (b - a)) * count
    index = np.clip(np.floor(scaled).astype(int), 0, count - 1)
    tau = np.clip(scaled - index, 0.0, 1.0)
    m, d, *_rest = curve._plane_slab()
    m, d = np.array([float(x) for x in m]), float(d)
    (r0, r1), (q0, q1) = (tuple(map(float, item)) for item in curve._chart_ranges())
    surface = curve.surface
    knots = np.empty((len(t), 2))
    rates_knot = np.empty((len(t), 2))
    exact = np.zeros(len(t), dtype=bool)
    for k in np.unique(index):
        arc = arcs[k]
        rows = np.flatnonzero(index == k)
        s0, s1 = float(arc.s0), float(arc.s1)
        s = s0 + tau[rows] * (s1 - s0)
        box = arc.box
        x0, x1 = (float(box.v_range[0]), float(box.v_range[1])) if arc.slicing == 0 else             (float(box.u_range[0]), float(box.u_range[1]))

        def plane(x, s=s, arc=arc, rows=rows):
            knot = np.stack((s, x), axis=1) if arc.slicing == 0 else np.stack((x, s), axis=1)
            chart = np.stack(((knot[:, 0] - r0) / (r1 - r0), (knot[:, 1] - q0) / (q1 - q0)), axis=1)
            return surface.evaluate_many(np.clip(chart, 0.0, 1.0)) @ m - d
        lo, hi = np.full(len(rows), x0), np.full(len(rows), x1)
        f_lo, f_hi = plane(lo), plane(hi)
        bad = (f_lo > 0) == (f_hi > 0)
        bad &= (f_lo != 0) & (f_hi != 0)
        for _ in range(12):
            middle = .5 * (lo + hi)
            f_mid = plane(middle)
            left = (f_mid > 0) == (f_lo > 0)
            lo, f_lo = np.where(left, middle, lo), np.where(left, f_mid, f_lo)
            hi = np.where(left, hi, middle)
        x = .5 * (lo + hi)
        axis = 1 if arc.slicing == 0 else 0
        scale = (q1 - q0) if axis == 1 else (r1 - r0)
        # safeguarded Newton keeping the bracket (bisection when a step leaves it); unconverged points
        # use the exact definition (review H1 round 2: a flat root stopped far from the section)
        converged = np.zeros(len(rows), dtype=bool)
        for _ in range(100):
            knot = np.stack((s, x), axis=1) if arc.slicing == 0 else np.stack((x, s), axis=1)
            chart = np.stack(((knot[:, 0] - r0) / (r1 - r0), (knot[:, 1] - q0) / (q1 - q0)), axis=1)
            chart = np.clip(chart, 0.0, 1.0)
            value = surface.evaluate_many(chart) @ m - d
            slope = (surface.derivatives_many(chart)[axis] @ m) / scale
            same = (value > 0) == (f_lo > 0)
            moved = value != 0
            lo, f_lo = np.where(same & moved, x, lo), np.where(same & moved, value, f_lo)
            hi = np.where(~same & moved, x, hi)
            step = np.divide(value, slope, out=np.zeros_like(value), where=slope != 0)
            candidate = x - step
            low_end, high_end = np.minimum(lo, hi), np.maximum(lo, hi)
            inside = (slope != 0) & (candidate > low_end) & (candidate < high_end)
            new = np.where(inside, candidate, .5 * (lo + hi))
            # relative to the box's own coordinates (review H1 round 3: max(1, |x|) let a 1e-12 knot
            # domain stop far from the root)
            tiny = 4 * np.finfo(float).eps * np.maximum(np.abs(x), max(abs(x0), abs(x1)))
            done = (value == 0) | (np.abs(high_end - low_end) <= tiny) | (inside & (np.abs(step) <= tiny))
            x = np.where(converged | (value == 0), x, new)
            converged |= done
            if converged.all():
                break
        knot = np.stack((s, x), axis=1) if arc.slicing == 0 else np.stack((x, s), axis=1)
        chart = np.stack(((knot[:, 0] - r0) / (r1 - r0), (knot[:, 1] - q0) / (q1 - q0)), axis=1)
        s_u, s_v = surface.derivatives_many(np.clip(chart, 0.0, 1.0))
        g_u, g_v = (s_u @ m) / (r1 - r0), (s_v @ m) / (q1 - q0)          # knot-coordinate partials
        g_s, g_x = (g_u, g_v) if arc.slicing == 0 else (g_v, g_u)
        ds = (s1 - s0) * count * (b - a)
        dx = -g_s / np.where(g_x == 0, np.inf, g_x) * ds
        du, dv = (np.full(len(rows), ds), dx) if arc.slicing == 0 else (dx, np.full(len(rows), ds))
        knots[rows] = knot
        rates_knot[rows] = np.stack((du, dv), axis=1)
        exact[rows] = bad | (g_x == 0) | ~converged
    chart = np.clip(np.stack(((knots[:, 0] - r0) / (r1 - r0), (knots[:, 1] - q0) / (q1 - q0)), axis=1), 0.0, 1.0)
    chart_rates = np.stack((rates_knot[:, 0] / (r1 - r0), rates_knot[:, 1] / (q1 - q0)), axis=1)
    world = surface.evaluate_many(chart)
    s_u, s_v = surface.derivatives_many(chart)
    world_rates = s_u * chart_rates[:, :1] + s_v * chart_rates[:, 1:]
    for i in np.flatnonzero(exact):
        chart[i], chart_rates[i] = curve.chart(t[i]), curve.chart_derivative(t[i])
        world[i], world_rates[i] = curve.evaluate(t[i]), curve.derivative(t[i])
    return chart, chart_rates, world, world_rates


def _edge_map(model, item, chart, frame):
    """``(function, breakpoints, events)``: ``function(t)`` gives the chart points ``(u, v)``, chart rates
    and world points along the oriented edge for ``t`` in ``[0, 1]`` (loop direction); breakpoints in t;
    ``events(None)`` the edge's crossings of the waterplane and ``events((k, level))`` of the chart line
    ``coordinate k = level``, exact or certified per edge kind (review H1 round 3: sampled searches
    missed crossing pairs)."""
    from .nurbs import CurveOnSurface
    edge = model.edges[item.edge]
    curve = edge.curve
    flip = not item.forward

    def oriented(raw, breaks, raw_events):
        def function(t):
            t = np.asarray(t, dtype=float)
            points, rates, world = raw(1.0 - t if flip else t)
            return points, (-rates if flip else rates), world

        def events(query):
            return sorted({1.0 - x if flip else x for x in raw_events(query) if 0.0 < x < 1.0})
        return function, sorted({1.0 - b if flip else b for b in breaks if 0.0 < b < 1.0}), events

    def linear(f0, f1):
        return [f0 / (f0 - f1)] if (f0 < 0 < f1 or f1 < 0 < f0) else []

    if isinstance(chart, _PlaneChart):
        if isinstance(curve, Straight):
            a, b = model.vertices[edge.start].position, model.vertices[edge.end].position

            def raw(t):
                world = a + t[:, None] * (b - a)
                points, rates = chart.to_chart(world, np.tile(b - a, (len(t), 1)))
                return points, rates, world

            def raw_events(query):
                if query is None:
                    za, zb = frame.zeta(np.stack((a, b)))
                    return linear(za, zb)
                k, level = query
                ca, cb = chart.to_chart(np.stack((a, b)), np.zeros((2, 3)))[0][:, k]
                return linear(ca - level, cb - level)
            return oriented(raw, [], raw_events)
        if isinstance(curve, PlaneNurbsCurve):
            def raw(t):
                _c, _r, world, rates = _section_float(curve, t)
                points, chart_rates = chart.to_chart(world, rates)
                return points, chart_rates, world

            def raw_events(query):
                if query is None:
                    return _section_plane_roots(curve, frame.normal, _exact_offset(frame.normal, frame.origin))
                k, level = query
                # the chart line coordinate k = level is a world line in the face's plane: the plane through
                # it normal to the face
                along = chart.v if k == 0 else chart.u
                through = chart.origin + level * (chart.u if k == 0 else chart.v)
                normal = np.cross(np.cross(chart.u, chart.v), along)
                return _section_plane_roots(curve, normal, _exact_offset(normal, through))
            return oriented(raw, curve.breakpoints(), raw_events)
        raise GeometryError(f"edge {item.edge}: only straight and section edges bound plane faces here")
    if isinstance(curve, PlaneNurbsCurve):
        def raw(t):
            points, rates, world, _w = _section_float(curve, t)
            return points, rates, world

        def raw_events(query):
            if query is None:
                return _section_plane_roots(curve, frame.normal, _exact_offset(frame.normal, frame.origin))
            return _section_level_roots(curve, *query)
        return oriented(raw, curve.breakpoints(), raw_events)
    if isinstance(curve, CurveOnSurface) and curve.pcurve.degree == 1 and len(curve.pcurve.controls) == 2:
        p0, p1 = (np.asarray([float(v) for v in curve.pcurve.exact_point(s)]) for s in (0, 1))
        surface = chart.surface
        cuts = set()
        for axis in (0, 1):
            if p1[axis] != p0[axis]:
                cuts.update(c for c in ((k - p0[axis]) / (p1[axis] - p0[axis]) for k in chart.knots[axis])
                            if 0.0 < c < 1.0)

        def raw(t):
            points = p0 + t[:, None] * (p1 - p0)
            return points, np.tile(p1 - p0, (len(t), 1)), surface.evaluate_many(points)

        def raw_events(query):
            if query is None:
                # zeta W along the segment: a polynomial of degree p + q between its knot-line crossings,
                # interpolated exactly from exact values (exact sub-patch evaluation), roots exact
                from fractions import Fraction
                degree = sum(chart.degrees)
                e0 = [Fraction(float(x)) for x in p0]
                e1 = [Fraction(float(x)) for x in p1]
                found = []
                pieces = sorted({0.0, 1.0, *cuts})
                for ta, tb in zip(pieces, pieces[1:]):
                    ta, tb = Fraction(ta), Fraction(tb)
                    samples = []
                    for k in range(degree + 1):
                        tk = ta + Fraction(k, degree) * (tb - ta)
                        cu, cv = (a0 + tk * (a1 - a0) for a0, a1 in zip(e0, e1))
                        ku = chart.to_knot(0, 0.0)[1] + cu * (chart.to_knot(0, 0.0)[2] - chart.to_knot(0, 0.0)[1])
                        kv = chart.to_knot(1, 0.0)[1] + cv * (chart.to_knot(1, 0.0)[2] - chart.to_knot(1, 0.0)[1])
                        samples.append(chart.value_exact(ku, kv))
                    for root in _exact_unit_roots(_exact_power_on_unit(samples)):
                        found.append(float(ta + root * (tb - ta)))
                return found
            k, level = query
            return linear(p0[k] - level, p1[k] - level)
        return oriented(raw, cuts, raw_events)
    raise GeometryError(f"edge {item.edge}: only section edges and straight chart segments bound NURBS faces here")


_ROOTS: dict = {}


def _section_plane_roots(curve, normal, offset) -> list:
    """Parameters of a section edge's crossings of the plane ``normal . X = offset`` (exact floats in),
    by the certified ``section_roots`` (isolated roots refined; others by their interval midpoint). A
    curve lying in the plane has none; tangencies the certificate cannot resolve refuse."""
    from .branch_predicates import section_roots
    from .plane_nurbs import PlaneNurbsNotCertified
    n = tuple(float(x) for x in normal)
    key = (curve.plane_record, curve.surface.support_key(), curve.surface.u_range, curve.surface.v_range,
           curve.path, curve.domain, n, offset)
    if key in _ROOTS:
        return _ROOTS[key]
    try:
        roots = section_roots(curve, n, offset)
    except PlaneNurbsNotCertified as error:
        if "coincident" in str(error):
            roots = ()
        else:
            raise GeometryError(f"a section edge's waterplane crossings are not certified: {error}") from None
    result = [.5 * (root.t_lo + root.t_hi) for root in roots]
    if len(_ROOTS) >= 512:
        _ROOTS.clear()
    _ROOTS[key] = result
    return result


def _exact_offset(normal, point):
    from fractions import Fraction
    return sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(normal, point))


def _section_level_roots(curve, coordinate: int, level: float) -> list:
    """Parameters where a section edge's chart coordinate ``coordinate`` equals ``level`` (on its own
    surface's chart): per arc, an affine solve when that coordinate is the arc's slicing coordinate,
    else the roots of the arc box's Bernstein polynomial ``G(s, level)`` in ``s`` (the box is regular in
    ``x``, so each root is the arc's point there)."""
    from fractions import Fraction
    from .plane_nurbs import _de_casteljau
    arcs = curve._arcs()
    count = len(arcs)
    a, b = (Fraction(x) for x in curve.domain)
    ranges = (curve.surface.u_range, curve.surface.v_range)
    r0, r1 = (Fraction(x) for x in ranges[coordinate])
    target = r0 + Fraction(float(level)) * (r1 - r0)
    found = []
    for k, arc in enumerate(arcs):
        s0, s1 = arc.s0, arc.s1
        if s1 == s0:
            continue
        box = arc.box
        taus = []
        if arc.slicing == coordinate:
            taus.append((target - s0) / (s1 - s0))
        else:
            x_range = box.v_range if arc.slicing == 0 else box.u_range
            if not min(x_range) <= target <= max(x_range):
                continue
            c = box.coefficients
            fraction = (target - x_range[0]) / (x_range[1] - x_range[0])
            if arc.slicing == 0:                                # s = u, x = v: G(u, target) per u row
                values = [_de_casteljau(list(row), fraction) for row in c]
                s_range = box.u_range
            else:                                               # s = v, x = u: per v column
                values = [_de_casteljau([row[j] for row in c], fraction) for j in range(len(c[0]))]
                s_range = box.v_range
            if len(values) < 2:
                continue
            for root in _exact_unit_roots(values):
                s = s_range[0] + root * (s_range[1] - s_range[0])
                taus.append((s - s0) / (s1 - s0))
        for tau in taus:
            if 0 <= tau <= 1:
                t = ((k + tau) / count - a) / (b - a)
                if 0 < t < 1:
                    found.append(float(t))
    return found


def _boundary_pieces(model, face, chart, frame):
    """``(function, cuts, events, hull, against)`` per edge; ``hull``: chart points containing the piece in their box, where
    known (else empty); ``against``: the edge belongs to a hole stored in the outer loop's direction, so its contribution is
    subtracted."""
    from .curves import has_certified_boundary
    if has_certified_boundary(model, face):
        from .in_plane_curves import moment_boundary, moment_pieces
        loops = moment_pieces(moment_boundary(model, face), chart, frame)
        return [(*piece, against) for loop, against in zip(loops, (False,) + winding_with_outer(model, face)) for piece in loop]
    pieces = []
    loops = (face.loop,) + tuple(face.holes)
    for index, loop in enumerate(loops):
        for item in loop:
            function, breaks, events = _edge_map(model, item, chart, frame)
            pieces.append((index, function, sorted({0.0, 1.0, *breaks}), events))
    against = (False,) + winding_with_outer(model, face)
    return [(function, cuts, events, np.empty((0, 2)), against[index]) for index, function, cuts, events in pieces]


def has_moment_edge(surface, curve) -> bool:
    """Whether ``_edge_map`` integrates this edge kind on this kind of face."""
    from .nurbs import CurveOnSurface, NurbsSurface
    from .surfaces import Plane
    if isinstance(curve, PlaneNurbsCurve):
        return isinstance(surface, (Plane, NurbsSurface))
    if isinstance(surface, Plane):
        return isinstance(curve, Straight)
    return (isinstance(surface, NurbsSurface) and isinstance(curve, CurveOnSurface)
            and curve.pcurve.degree == 1 and len(curve.pcurve.controls) == 2)


def has_hole_directions(model, face) -> bool:
    """Whether ``winding_with_outer`` decides the face's holes: it has only edges with moments, or a boundary that
    ``in_plane_curves`` certifies."""
    from .curves import has_certified_boundary
    return has_certified_boundary(model, face) or all(
        has_moment_edge(face.surface, model.edges[item.edge].curve) for loop in (face.loop,) + tuple(face.holes) for item in loop)


_WINDINGS: dict = {}          # everything the answer depends on -> (the keyed objects, answer)
_WINDINGS_LOCK = threading.Lock()


def winding_with_outer(model, face) -> tuple:
    """Per hole of a face with moments: whether it is stored in the same direction as the outer loop.

    By the signs of the loops' chart areas, each loop closed by straight pieces where its curves end beside each other.
    Straight loops exactly in rationals; a loop with section edges by the bounds validation uses, refused (``GeometryError``)
    when the sign is not certified; faces with in-plane curves by their certified boundary. A straight hole of exactly zero area counts as
    against the outer loop. Certificates with section edges are cached (they take about a second, and a
    stability sweep evaluates many waterplanes of one shell) under the geometry itself: a model's revision
    does not change inside a transaction or on its rollback."""
    from .curves import has_certified_boundary
    from .surfaces import Plane
    if not face.holes:
        return ()
    loops = (face.loop,) + tuple(face.holes)
    edges = [model.edges[item.edge] for loop in loops for item in loop]
    if not has_hole_directions(model, face):
        raise GeometryError(f"face {face.id}: only faces with moments have certified hole directions")
    if has_certified_boundary(model, face):
        from .in_plane_curves import loops_with_outer
        return loops_with_outer(model, face)
    if not any(isinstance(edge.curve, PlaneNurbsCurve) for edge in edges):
        return _winding_with_outer(model, face)
    held = [face.surface] + [edge.curve for edge in edges]
    surface = (tuple(np.concatenate((face.surface.origin, face.surface.u_vector, face.surface.v_vector)).tolist())
               if isinstance(face.surface, Plane) else ())
    key = (surface, tuple(map(id, held)), tuple(tuple((item.edge, item.forward) for item in loop) for loop in loops),
           tuple((edge.start, edge.end, *model.vertices[edge.start].position.tolist(),
                  *model.vertices[edge.end].position.tolist()) for edge in edges), model.tolerance)
    with _WINDINGS_LOCK:
        entry = _WINDINGS.pop(key, None)
        if entry is not None:
            _WINDINGS[key] = entry                                # now the most recently used
            return entry[1]
    entry = (held, _winding_with_outer(model, face))              # held: the ids stay theirs while cached
    with _WINDINGS_LOCK:
        while len(_WINDINGS) >= 4096 and key not in _WINDINGS:
            del _WINDINGS[next(iter(_WINDINGS))]                 # the least recently used
        _WINDINGS[key] = entry
    return entry[1]


def _straight_area(model, face, loop):
    """The exact signed area (up to one positive factor per face) of a loop of straight edges, else None."""
    from .surfaces import Plane

    def exact(vector):
        return [Fraction(float(x)) for x in vector]
    curves = [model.edges[item.edge].curve for item in loop]
    if any(isinstance(curve, PlaneNurbsCurve) for curve in curves):
        return None
    if not isinstance(face.surface, Plane):
        ends = [[curve.pcurve.exact_point(k) for k in ((0, 1) if item.forward else (1, 0))]
                for item, curve in zip(loop, curves)]
        joints = [(p[1], q[0]) for p, q in zip(ends, ends[1:] + ends[:1])]        # segments may end beside each other
        return sum(a[0] * b[1] - a[1] * b[0] for a, b in ends + joints)
    u, v = exact(face.surface.u_vector), exact(face.surface.v_vector)
    normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    points = [exact(model.vertices[model.oriented_start_vertex(item)].position) for item in loop]
    return sum(normal[0] * (a[1] * b[2] - a[2] * b[1]) + normal[1] * (a[2] * b[0] - a[0] * b[2])
               + normal[2] * (a[0] * b[1] - a[1] * b[0]) for a, b in zip(points, points[1:] + points[:1]))


def _winding_with_outer(model, face) -> tuple:
    from .surfaces import Plane
    loops = (face.loop,) + tuple(face.holes)
    areas = [_straight_area(model, face, loop) for loop in loops]
    if None not in areas:
        return tuple(area * areas[0] > 0 for area in areas[1:])
    if isinstance(face.surface, Plane):
        boxes = [np.array([model.vertices[model.oriented_start_vertex(item)].position for loop in loops
                           for item in loop], dtype=float)]
        boxes += [np.asarray(model.edges[item.edge].curve.bounds()) for loop in loops for item in loop
                  if isinstance(model.edges[item.edge].curve, PlaneNurbsCurve)]
        tolerance = model.tolerance.effective_length(float(np.linalg.norm(np.ptp(np.vstack(boxes), axis=0))))

    from .branch_predicates import second_try
    from .section_faces import decide_with_pieces

    def directions(loose, area_pieces, final):
        signs = []
        for index, (loop, exact) in enumerate(zip(loops, areas)):
            if exact is not None:
                signs.append((exact > 0) - (exact < 0))
                continue
            enclosures = (_chart_enclosures(model, face, loop) if not isinstance(face.surface, Plane) else
                          _plane_enclosures(model, face, loop, None if loose else area_pieces, final))
            try:
                sign = next((1 if low > 0 else -1 for low, high in enclosures if low > 0 or high < 0), None)
            except GeometryError as error:
                if final or not second_try(error):
                    raise
                sign = None
            if sign is None:
                if not final:
                    return False, None
                raise GeometryError(f"face {face.id}: the direction of loop {index} is not certified")
            signs.append(sign)
        return True, tuple(sign * signs[0] > 0 for sign in signs[1:])
    if isinstance(face.surface, Plane):
        return decide_with_pieces(model, loops, tolerance, directions)
    return directions(None, None, True)[1]


def _closing_area(ends) -> tuple:
    """Bounds of the area between a loop's curves and the straight pieces that close it. Curves end beside their vertices within
    the tolerance, and the area integral of the open path depends on the point it is taken about. ``ends``: per edge its
    start and end in loop direction, each two intervals of coordinates about that same point."""
    low = high = Fraction(0)
    for (_start, p), (q, _end) in zip(ends, ends[1:] + ends[:1]):
        for sign, a, b in ((1, p[0], q[1]), (-1, q[0], p[1])):
            products = [sign * Fraction(x) * Fraction(y) / 2 for x in a for y in b]
            low += min(products)
            high += max(products)
    return low, high


def _chart_enclosures(model, face, loop):
    """Ever narrower bounds of a loop's area in the chart of a NURBS face: validation's, with the loop closed."""
    from .nurbs_section_faces import _center, _Chart, _ends, chart_loop_area
    chart = _Chart(face.surface)
    ends = [_ends(model, item, chart) for item in loop]
    about = _center(ends[0][0])
    low, high = _closing_area([[tuple((a - c, b - c) for (a, b), c in zip(rect, about)) for rect in pair] for pair in ends])
    for level in (3, 5, 7):
        value, bound = chart_loop_area(model, loop, face.surface, level)
        yield Fraction(value) - Fraction(bound) + low, Fraction(value) + Fraction(bound) + high


def _plane_enclosures(model, face, loop, area_pieces, final=True):
    """The same for a plane face, by the two certificates of validation: ``section_faces.loop_area`` on the monotone pieces
    (``area_pieces``, None where it has none) and that of complete section loops (``final`` only). A valid face has one of
    them."""
    from .planar_exact import ExactPlane
    from .plane_section_plate import _project_interval, loop_area as enclosed_area
    from .section_faces import _Frame, loop_area
    from .surfaces import Plane
    world = []                                                  # per edge: its ends in loop direction, and their error
    for item in loop:
        edge = model.edges[item.edge]
        if isinstance(edge.curve, PlaneNurbsCurve):
            ends, error = edge.curve.evaluate(np.array([0., 1.])), math.sqrt(float(edge.curve._world_bound()[3]))
        else:
            ends, error = np.array([model.vertices[v].position for v in (edge.start, edge.end)]), 0.
        world.append((ends if item.forward else ends[::-1], error))
    about = model.vertices[model.oriented_start_vertex(loop[0])].position
    if area_pieces is not None:
        frame = _Frame(face.surface, about)
        ends = []
        for points, error in world:
            points = frame.xy(points)
            error = 2 * error + 16 * np.finfo(float).eps * float(np.max(np.abs(points)))
            ends.append([tuple((float(x) - error, float(x) + error) for x in point) for point in points])
        low, high = _closing_area(ends)
        for pieces in area_pieces():
            value, bound = loop_area(model, loop, face.surface, pieces)
            yield Fraction(value) - Fraction(bound) + low, Fraction(value) + Fraction(bound) + high
    if not final:
        return
    exact = ExactPlane.from_plane(Plane(about, face.surface.u_vector, face.surface.v_vector))
    low, high = _closing_area([[_project_interval(exact, tuple((Fraction(float(x)) - Fraction(error), Fraction(float(x)) + Fraction(error))
                                                               for x in point)) for point in points] for points, error in world])
    bounds = enclosed_area(model, loop, exact, lambda: None)
    yield bounds[0] + low, bounds[1] + high


# ------------------------------------------------------------------ moments


def face_moments(model, face_id: int, frame: Frame, fields=volume_fields, order: int = 24,
                 clip: bool = False) -> np.ndarray:
    """``int phi (n . N) dA`` over the face (``clip``: its part with ``zeta < 0``), ``phi = fields``."""
    face = model.faces[face_id]
    from .curves import has_certified_boundary
    from .nurbs_intersection_faces import require_not_curve_trimmed
    require_not_curve_trimmed(model, face, "a moment")
    in_plane = has_certified_boundary(model, face)
    if in_plane:
        from .in_plane_curves import clip_side, moment_boundary, moment_chart
        side = clip_side(moment_boundary(model, face), frame) if clip else "below"
        if side == "above":
            return np.zeros(fields(np.zeros((1, 3))).shape[1])
        chart = moment_chart(model, face, frame)
        clip = side == "across"                                 # below: nothing is clipped off
    else:
        chart = _chart(face, frame)
    n = frame.normal
    nodes, weights = np.polynomial.legendre.leggauss(order)
    pieces = _boundary_pieces(model, face, chart, frame)
    # the inner coordinate s (axis) and the outer w: zeta varies most along s
    axis = 0
    if clip:
        sample = np.vstack([function(np.linspace(0., 1., 17))[0] for function, _b, _e, _h, _a in pieces] + [piece[3] for piece in pieces])
        extent = np.ptp(sample, axis=0)
        scores = [chart.gradient_scale(k) * float(extent[k]) for k in (0, 1)]
        axis = 0 if scores[0] >= scores[1] else 1
    other = 1 - axis
    # boundary cuts: knots/arcs; clipped also the plane crossings and the base-line levels w*
    nodes_out, rates_out, ws_out = [], [], []
    levels, turns = [], []
    if clip:
        sample = np.vstack([function(np.linspace(0., 1., 17))[0] for function, _b, _e, _h, _a in pieces] + [piece[3] for piece in pieces])
        w_lo, w_hi = float(np.min(sample[:, other])), float(np.max(sample[:, other]))
        margin = 1e-9 * max(1.0, w_hi - w_lo)
        levels = chart.roots(other, 0.0, w_lo - margin, w_hi + margin)
        if isinstance(chart, _NurbsChart):
            turns = [level for level in _waterline_turns(chart.surface, frame, axis, _chart_box(model, face))
                     if w_lo - margin < level < w_hi + margin]
    for function, cuts, events, _hull, against in pieces:
        singular = set()
        if clip:
            extra = list(events(None))
            for level in levels:
                extra += events((other, level))
            for level in turns:
                found = events((other, level))
                extra += found
                singular.update(found)
            cuts = sorted(set(cuts) | set(extra))
        pairs = []
        for lo, hi in zip(cuts, cuts[1:]):
            if hi <= lo:
                continue
            if lo in singular and hi in singular:
                middle = .5 * (lo + hi)
                pairs += [(lo, middle, "low"), (middle, hi, "high")]
            else:
                pairs.append((lo, hi, "low" if lo in singular else "high" if hi in singular else None))
        for lo, hi, end in pairs:
            if end is None:
                t, wt = .5 * (hi - lo) * (nodes + 1.) + lo, .5 * (hi - lo) * weights
            else:
                # G ~ |w - w_turn|^(3/2) at a turning level: t = end + (other - end) tau^2 is smooth in tau
                tau, wtau = .5 * (nodes + 1.), .5 * weights
                if end == "low":
                    t, wt = lo + (hi - lo) * tau * tau, wtau * 2 * tau * (hi - lo)
                else:
                    t, wt = hi - (hi - lo) * tau * tau, wtau * 2 * tau * (hi - lo)
            p, r, _w = function(t)
            nodes_out.append(p)
            rates_out.append(r)
            ws_out.append(-wt if against else wt)
    points, rates, ws = np.vstack(nodes_out), np.vstack(rates_out), np.concatenate(ws_out)
    # Green: oint G dw with G = int_0^s g dr along the inner coordinate; swapping (u, v) reverses the
    # orientation, so the outer integral changes sign (int int g du dv = -oint G_v du)
    width = fields(np.zeros((1, 3))).shape[1]
    inner = np.zeros((len(points), width))
    knots = chart.knots[axis]
    for k, point in enumerate(points):
        s, w = float(point[axis]), float(point[other])
        low, high = min(0.0, s), max(0.0, s)
        cuts = {low, high, *(c for c in knots if low < c < high)}
        if clip:
            cuts.update(chart.roots(axis, w, low, high))
        cuts = sorted(cuts)
        value = np.zeros(width)
        for lo, hi in zip(cuts, cuts[1:]):
            if hi <= lo:
                continue
            r = .5 * (hi - lo) * (nodes + 1.) + lo
            uv = np.empty((order, 2))
            uv[:, axis], uv[:, other] = r, w
            if clip:
                middle = np.empty((1, 2))
                middle[0, axis], middle[0, other] = .5 * (lo + hi), w
                depth = (chart.depth[0] + float(middle[0] @ chart.depth[1:]) if in_plane     # as exact as the cuts
                         else frame.zeta(chart.evaluate(middle))[0])
                if depth >= 0:
                    continue
            local = chart.local(uv) if in_plane else frame.local(chart.evaluate(uv))
            g = fields(local) * chart.jacobian(uv, n)[:, None]
            value += weighted_columns(.5 * (hi - lo) * weights, g)
        inner[k] = value if s >= 0 else -value
    total = weighted_columns(ws, inner * rates[:, other][:, None])
    return total if axis == 0 else -total


def shell_moments(model, faces, frame: Frame, fields=volume_fields, order: int = 24, clip: bool = False):
    total = None
    for face_id in faces:
        value = face_moments(model, face_id, frame, fields, order, clip)
        total = value if total is None else total + value
    return total
