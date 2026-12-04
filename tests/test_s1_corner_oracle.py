"""Independent ``mpmath.iv`` oracle for the S1 corner witness (acceptance test 7).

It uses only the public result of the certificate (the numbers under test) and the stored doubles of the two domains;
every bound is an ``mpmath.iv`` enclosure.

(a) Wedge containment: boxes in (ln rho, phi) over the annulus ``rho0 < rho < R`` outside the certified arc are lifted
    to the face's support and proven outside the face (box image disjoint from every gnomonic loop image, winding
    numbers by an interval ray-crossing count).
(b) Separation on the world-distance shell. With ``x_i = P + y_i1 f1 + y_i2 f2 + s_i nh`` and (f1, f2, nh)
    orthonormal: ``|x1-x2|^2 = |y1-y2|^2 + (s1-s2)^2`` and ``|x_i-P|^2 = rho_i^2 + s_i^2``.  The phi extent of every
    box is the whole certified arc, so ``cos(phi1-phi2)`` is bounded over it exactly and only (rho1, rho2) are split.
    ``(s1-s2)^2 >= 0`` is dropped (conservative).
(c) The returned corner point and its error bound.
"""
from __future__ import annotations

from fractions import Fraction
import math
import time

import numpy as np
import pytest
from mpmath import iv, mp
from mpmath.libmp import mpf_gt, mpf_lt, mpf_sub
from mpmath.libmp.libmpi import mpi_add, mpi_mul

from anygeometry._corner_contact_certificate import corner_contact_certificate, corner_witness
from anygeometry.analytic_supports import _REACH_MARGIN, undecidable_contact
from anygeometry.arrangement_geometry import LinePath

from test_fold_contact_corner_witness import _P, _R, _TOL, _convex_face, _fixture
from test_s1_corner_witness import _standard_pair

PREC = 300                      # bits: rho0 of the synthetic line pair is about 1.6e-58
A_DEPTH, A_CURVE_DEPTH, B_DEPTH = 24, 260, 80
A_BOXES, B_BOXES = 60_000, 200_000      # deterministic work budgets (max seen in (a): 11944 boxes)


@pytest.fixture(autouse=True)
def _precision():
    old = iv.prec, mp.prec
    iv.prec, mp.prec = PREC, PREC
    yield
    iv.prec, mp.prec = old


# ---------------------------------------------------------------------------------------------------- arithmetic

def _lo(x):
    return mp.make_mpf(x._mpi_[0])


def _hi(x):
    return mp.make_mpf(x._mpi_[1])


def _mid(x):
    return (_lo(x) + _hi(x)) / 2


def _span(a, b):
    return iv.mpf([a, b])


def _frac(q):
    return mp.mpf(q.numerator) / q.denominator


def _ifrac(q):
    return iv.mpf(q.numerator) / q.denominator


def _vec(values):
    return [iv.mpf(float(v)) for v in values]


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _mul(k, a):
    return [k * x for x in a]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _normal_part(v, a):
    return _sub(v, _mul(_dot(v, a) / _dot(a, a), a))


def _sq(x):
    lo, hi = _lo(x), _hi(x)
    low = mp.zero if lo <= 0 <= hi else min(lo * lo, hi * hi)
    square = x * x
    return _span(low, _hi(square))


# ---------------------------------------------------------------------------------------------------- geometry

def _key(domain):
    s = domain.support
    return (float(s.radius), *map(float, s.origin), *map(float, s.axis), *map(float, s.radial_direction),
            domain.face_id)


class _Frame:
    def __init__(self, canonical_first, point):
        s = canonical_first.support
        self.P = _vec(point)
        axis = _vec(s.axis)
        n = _normal_part(_sub(self.P, _vec(s.origin)), axis)
        self.nh = _mul(1 / iv.sqrt(_dot(n, n)), n)
        self.f1 = _mul(1 / iv.sqrt(_dot(axis, axis)), axis)
        self.f2 = _cross(self.nh, self.f1)


class _Support:
    """One face's support: the lift along nh and the gnomonic chart relative to G(P)."""

    def __init__(self, domain, frame):
        s = domain.support
        self.frame = frame
        a = _vec(s.axis)
        p = _sub(frame.P, _vec(s.origin))
        n0 = _normal_part(p, a)
        t0 = _cross(a, n0)
        self.a, self.n0, self.t0 = a, n0, t0
        self.D0 = _dot(p, n0)
        pn = _normal_part(frame.nh, a)
        p1, p2 = _normal_part(frame.f1, a), _normal_part(frame.f2, a)
        r = iv.mpf(float(s.radius))
        self.qa = _dot(pn, pn)
        self.c0 = _dot(n0, n0) - r * r
        self.k = (_dot(n0, p1), _dot(n0, p2))
        self.m = (_dot(p1, p1), _dot(p1, p2), _dot(p2, p2))
        self.b0 = _dot(n0, pn)
        self.b = (_dot(p1, pn), _dot(p2, pn))
        self.t = (_dot(frame.f1, t0), _dot(frame.f2, t0), _dot(frame.nh, t0))
        self.n = (_dot(frame.f1, n0), _dot(frame.f2, n0), _dot(frame.nh, n0))
        self.z = (_dot(frame.f1, a), _dot(frame.f2, a), _dot(frame.nh, a))
        # Preconditioner only (any invertible linear map is sound): exact doubles of the inverse chart derivative at P.
        J = np.array([[float(_mid(self.t[0] / self.D0)), float(_mid(self.t[1] / self.D0))],
                      [float(_mid(self.z[0])), float(_mid(self.z[1]))]])
        self.M = np.linalg.inv(J)

    def height(self, y1, y2):
        m11, m12, m22 = self.m
        c = self.c0 + 2 * (y1 * self.k[0] + y2 * self.k[1]) + m11 * _sq(y1) + 2 * m12 * y1 * y2 + m22 * _sq(y2)
        b = self.b0 + y1 * self.b[0] + y2 * self.b[1]
        disc = b * b - self.qa * c
        assert _lo(b) > 0 and _lo(disc) > 0, "lift not certified"
        return -c / (b + iv.sqrt(disc))

    def chart_parts(self, y1, y2):
        """(numerator1, denominator, g2) of G(lift(y)) - G(P) and the height s."""
        s = self.height(y1, y2)
        num = y1 * self.t[0] + y2 * self.t[1] + s * self.t[2]
        den = self.D0 + y1 * self.n[0] + y2 * self.n[1] + s * self.n[2]
        g2 = y1 * self.z[0] + y2 * self.z[1] + s * self.z[2]
        assert _lo(den) > 0, "lifted box leaves the open half cylinder"
        return num, den, g2, s


class _Piece:
    """A parameter sub-interval of one loop segment with the enclosure of its chart image (cached tree)."""
    __slots__ = ("segment", "s0", "s1", "g1", "g2", "_children", "_ends")

    def __init__(self, segment, s0, s1):
        self.segment, self.s0, self.s1 = segment, s0, s1
        self.g1, self.g2 = segment(_span(s0, s1))
        self._children = None
        self._ends = None

    def children(self):
        if self._children is None:
            middle = (self.s0 + self.s1) / 2
            self._children = (_Piece(self.segment, self.s0, middle), _Piece(self.segment, middle, self.s1))
        return self._children

    def ends(self):
        if self._ends is None:
            self._ends = (self.segment(iv.mpf(self.s0))[1], self.segment(iv.mpf(self.s1))[1])
        return self._ends


def _segment(support, kind, data):
    """s in [0, 1] -> enclosure of G(curve(s)) - G(P); coefficients are precomputed to avoid wrapping."""
    P = support.frame.P
    vectors = (support.t0, support.n0, support.a)
    if kind == "line":
        a, b = data
        base = [_dot(_sub(a, P), v) for v in vectors]
        slope = [_dot(_sub(b, a), v) for v in vectors]

        def values(s):
            return [w + s * d for w, d in zip(base, slope)]
    else:
        center, u, v, start, sweep = data
        base = [_dot(_sub(center, P), w) for w in vectors]
        cu = [_dot(u, w) for w in vectors]
        cv = [_dot(v, w) for w in vectors]

        def values(s):
            th = start + s * sweep
            c, sn = iv.cos(th), iv.sin(th)
            return [w + c * x + sn * y for w, x, y in zip(base, cu, cv)]

    def evaluate(s):
        num, along_n, g2 = values(s)
        den = along_n + support.D0
        assert _lo(den) > 0, "a loop leaves the open half cylinder"
        return num / den, g2

    return evaluate


def _loops(domain, support):
    result = []
    for loop in domain.boundaries:
        specs, ends = [], []
        for path in loop:
            curve = path.curve
            if type(curve) is LinePath:
                a, b = _vec(curve.start), _vec(curve.end)
                specs.append(("line", (a, b)))
                ends.append((a, b))
            else:
                data = (_vec(curve.center), _vec(curve.u_vector), _vec(curve.v_vector),
                        iv.mpf(float(curve.start_angle)), iv.mpf(float(curve.sweep_angle)))
                center, u, v, start, sweep = data

                def at(th, center=center, u=u, v=v):
                    return _add(center, _add(_mul(iv.cos(th), u), _mul(iv.sin(th), v)))

                specs.append(("arc", data))
                ends.append((at(start), at(start + sweep)))
        pieces = []
        for k, (kind, data) in enumerate(specs):
            pieces.append(_Piece(_segment(support, kind, data), mp.zero, mp.one))
            joint = (ends[k][1], ends[(k + 1) % len(specs)][0])
            pieces.append(_Piece(_segment(support, "line", joint), mp.zero, mp.one))
        result.append(pieces)
    return result


# ---------------------------------------------------------------------------------------------- (a) containment

def _meets(pieces, A, box):
    """False iff certified that no loop point lies in ``box`` (coordinates A (G - G(P)))."""
    (u0, u1), (v0, v1) = ((x._mpf_, y._mpf_) for x, y in box)
    small = (min(box[0][1] - box[0][0], box[1][1] - box[1][0]) / 4)._mpf_
    (a11, a12), (a21, a22) = ((x._mpi_, y._mpi_) for x, y in A)
    # mpmath's own interval kernels (the arithmetic behind ``iv``) without the context wrapper, for speed.
    stack = [(piece, 0) for piece in pieces]
    while stack:
        piece, depth = stack.pop()
        g1, g2 = piece.g1._mpi_, piece.g2._mpi_
        u = mpi_add(mpi_mul(a11, g1, PREC), mpi_mul(a12, g2, PREC), PREC)
        if mpf_gt(u[0], u1) or mpf_lt(u[1], u0):
            continue
        v = mpi_add(mpi_mul(a21, g1, PREC), mpi_mul(a22, g2, PREC), PREC)
        if mpf_gt(v[0], v1) or mpf_lt(v[1], v0):
            continue
        if depth >= A_CURVE_DEPTH or (mpf_lt(mpf_sub(u[1], u[0], PREC), small)
                                      and mpf_lt(mpf_sub(v[1], v[0], PREC), small)):
            return True
        stack.extend((child, depth + 1) for child in piece.children())
    return False


def _winding(pieces, p1, p2):
    """Signed crossings of the ray {g2 = p2, g1 > p1}; ``None`` if it cannot be decided."""

    def above(value):
        if _lo(value) > p2:
            return 1
        if _hi(value) < p2:
            return 0
        return None

    total = 0
    stack = [(piece, 0) for piece in pieces]
    while stack:
        piece, depth = stack.pop()
        if _hi(piece.g1) < p1 or _lo(piece.g2) > p2 or _hi(piece.g2) < p2:
            continue
        if _lo(piece.g1) > p1:
            start, end = (above(v) for v in piece.ends())
            if start is not None and end is not None:
                total += end - start
                continue
        if depth >= A_CURVE_DEPTH:
            return None
        stack.extend((child, depth + 1) for child in piece.children())
    return total


def _classify(support, loops, t0, t1, ph0, ph1):
    """'outside', 'inside' or 'unknown' for the box ln rho in [t0, t1], phi in [ph0, ph1]."""
    centre = (ph0 + ph1) / 2
    c, s = iv.cos(iv.mpf(centre)), iv.sin(iv.mpf(centre))
    rho = iv.exp(_span(t0, t1))
    half = (ph1 - ph0) / 2
    delta = _span(-half, half)
    w1, w2 = rho * iv.cos(delta), rho * iv.sin(delta)
    y1, y2 = c * w1 - s * w2, s * w1 + c * w2
    _num, den, _g2, height = support.chart_parts(y1, y2)
    M = [[iv.mpf(float(support.M[i][j])) for j in range(2)] for i in range(2)]
    A = [[c * M[0][0] + s * M[1][0], c * M[0][1] + s * M[1][1]],
         [-s * M[0][0] + c * M[1][0], -s * M[0][1] + c * M[1][1]]]
    # Chart image as a linear map of (w1, w2) plus the height term, so the radial direction stays thin.
    rows = ((support.t[0] / den, support.t[1] / den, support.t[2] / den),
            (support.z[0], support.z[1], support.z[2]))
    image = []
    for i in range(2):
        q1 = A[i][0] * rows[0][0] + A[i][1] * rows[1][0]
        q2 = A[i][0] * rows[0][1] + A[i][1] * rows[1][1]
        qs = A[i][0] * rows[0][2] + A[i][1] * rows[1][2]
        value = (q1 * c + q2 * s) * w1 + (q2 * c - q1 * s) * w2 + qs * height
        image.append((_lo(value), _hi(value)))
    if any(_meets(pieces, A, image) for pieces in loops):
        return "unknown"
    middle = iv.exp(iv.mpf((t0 + t1) / 2))
    num, den, g2, _s = support.chart_parts(middle * c, middle * s)
    p1, p2 = _mid(num / den), _mid(g2)
    windings = [_winding(pieces, p1, p2) for pieces in loops]
    if windings[0] == 0 or any(w not in (0, None) for w in windings[1:]):
        return "outside"
    if windings[0] is not None and all(w == 0 for w in windings[1:]):
        return "inside"
    return "unknown"


def _containment(support, loops, arc, inner, radius):
    """Cover (inner, radius) x (complement of ``arc``) by boxes; stop at the first box not certified outside."""
    start = time.monotonic()
    t_lo, t_hi = _lo(iv.log(iv.mpf(inner))), _hi(iv.log(iv.mpf(radius)))
    ph_lo, ph_hi = arc[1], arc[0] + 2 * mp.pi
    assert ph_hi > ph_lo
    nt = int(mp.ceil((t_hi - t_lo) / mp.mpf("0.75")))
    nph = int(mp.ceil((ph_hi - ph_lo) / mp.mpf("0.5")))
    ts = [t_lo + (t_hi - t_lo) * k / nt for k in range(nt)] + [t_hi]
    phs = [ph_lo + (ph_hi - ph_lo) * k / nph for k in range(nph)] + [ph_hi]
    stack = [(ts[i], ts[i + 1], phs[j], phs[j + 1], 0) for i in range(nt) for j in range(nph)]
    stats = {"boxes": 0, "outside": 0, "depth": 0, "bad": None}
    while stack:
        t0, t1, a, b, depth = stack.pop()
        stats["boxes"] += 1
        stats["depth"] = max(stats["depth"], depth)
        verdict = _classify(support, loops, t0, t1, a, b)
        if verdict == "outside":
            stats["outside"] += 1
            continue
        where = (float(mp.exp(t0)), float(mp.exp(t1)), float(a), float(b), depth)
        if verdict == "inside":
            stats["bad"] = ("inside",) + where
            break
        if depth >= A_DEPTH or stats["boxes"] >= A_BOXES:
            stats["bad"] = ("unresolved" if depth >= A_DEPTH else "box budget",) + where
            break
        if t1 - t0 > 2 * (b - a):
            m = (t0 + t1) / 2
            stack += [(t0, m, a, b, depth + 1), (m, t1, a, b, depth + 1)]
        else:
            m = (a + b) / 2
            stack += [(t0, t1, a, m, depth + 1), (t0, t1, m, b, depth + 1)]
    stats["seconds"] = round(time.monotonic() - start, 2)
    return stats


# ---------------------------------------------------------------------------------------------- (b) separation

def _separation(supports, arcs, inner, radius, delta, tolerance):
    """Certify |x1 - x2| > t wherever max |x_i - P| >= delta; returns counts and the first failure."""
    start = time.monotonic()
    tol2 = _sq(tolerance)
    full = _span(-mp.pi - mp.mpf("0.01"), mp.pi + mp.mpf("0.01"))
    arc_boxes = [_span(a, b) for a, b in arcs]
    stats = {"boxes": 0, "certified": 0, "depth": 0, "bad": None}
    inner_hi, radius_hi = _hi(inner), _hi(radius)

    def phi(i, r0, r1):
        return arc_boxes[i] if r0 >= inner_hi else full

    def height_bound(i, r1):
        # |s| over the whole disc sector reachable up to planar radius r1.
        angle = full if inner_hi > 0 else arc_boxes[i]
        r = _span(0, r1)
        s = supports[i].height(r * iv.cos(angle), r * iv.sin(angle))
        return max(abs(_lo(s)), abs(_hi(s)))

    def counterexample(r1, r2, first_in_arc, second_in_arc):
        """A point proven admissible with max |x_i - P| >= delta and |x1 - x2| <= t, or ``None``."""
        angles = _closest_angles(arcs, first_in_arc, second_in_arc)
        radii = [iv.mpf(r1), iv.mpf(r2)]
        y = [(m * iv.cos(iv.mpf(f)), m * iv.sin(iv.mpf(f))) for m, f in zip(radii, angles)]
        s = [supports[i].height(*y[i]) for i in (0, 1)]
        distance2 = _sq(y[0][0] - y[1][0]) + _sq(y[0][1] - y[1][1]) + _sq(s[0] - s[1])
        world = [iv.sqrt(_sq(m) + _sq(h)) for m, h in zip(radii, s)]
        if (_hi(distance2) <= _lo(tol2) and max(_lo(w) for w in world) >= _hi(delta)
                and all(_hi(w) <= _lo(radius) for w in world)):
            return ("counterexample", float(r1), float(angles[0]), float(r2), float(angles[1]),
                    float(mp.sqrt(_hi(distance2))))
        return None

    # The extremal configuration first: one point just outside the shell radius, the other at its foot on the
    # nearest admissible ray (it must not be a counterexample for the certified radius).
    near = delta_up = _hi(delta) * (1 + mp.mpf("1e-20"))
    foot = delta_up * max(mp.zero, mp.cos(_closest_angles(arcs, True, True)[0] - _closest_angles(arcs, True, True)[1]))
    for r1, r2 in ((near, foot), (foot, near)):
        found = counterexample(r1, r2, r1 >= inner_hi, r2 >= inner_hi)
        if found:
            stats["bad"] = found
            stats["seconds"] = round(time.monotonic() - start, 2)
            return stats

    # max |x_i - P| >= delta: case i has rho_i >= sqrt(delta^2 - sbar^2), sbar the height bound near delta.
    for big in (0, 1):
        sbar = height_bound(big, 2 * _hi(delta))
        floor = _lo(iv.sqrt(_sq(delta) - _sq(iv.mpf(sbar))))
        assert 0 < floor <= radius_hi
        # Beyond 2 delta the rho >= floor condition holds trivially, so sbar is only needed below it.
        big_cells = [(floor, radius_hi)] if floor >= inner_hi else [(floor, inner_hi), (inner_hi, radius_hi)]
        other_cells = [(mp.zero, inner_hi), (inner_hi, radius_hi)]
        stack = [(b, o, 0) for b in big_cells for o in other_cells]
        while stack:
            (a0, a1), (b0, b1), depth = stack.pop()
            stats["boxes"] += 1
            stats["depth"] = max(stats["depth"], depth)
            ranges = [None, None]
            ranges[big], ranges[1 - big] = (a0, a1), (b0, b1)
            (p0, p1), (q0, q1) = ranges
            difference = phi(0, p0, p1) - phi(1, q0, q1)
            cmax = iv.cos(difference)
            C = iv.mpf(min(_hi(cmax), mp.one))
            r1, r2 = _span(p0, p1), _span(q0, q1)
            # rho1^2 + rho2^2 - 2 rho1 rho2 C, two exact rewritings; each is a valid lower bound.
            rest = 1 - _sq(C)
            lower = max(_lo(_sq(r1 - C * r2) + rest * _sq(r2)), _lo(_sq(r2 - C * r1) + rest * _sq(r1)))
            if lower > _hi(tol2):
                stats["certified"] += 1
                continue
            found = counterexample((p0 + p1) / 2, (q0 + q1) / 2, p0 >= inner_hi, q0 >= inner_hi)
            if found:
                stats["bad"] = found
                break
            if depth >= B_DEPTH or stats["boxes"] >= B_BOXES:
                stats["bad"] = ("unresolved", float(p0), float(p1), float(q0), float(q1), depth)
                break

            def width(lo, hi):
                return (hi - lo) / hi

            if width(a0, a1) >= width(b0, b1):
                m = mp.sqrt(a0 * a1) if a1 > 2 * a0 else (a0 + a1) / 2
                stack += [((a0, m), (b0, b1), depth + 1), ((m, a1), (b0, b1), depth + 1)]
            else:
                if b0 == 0:
                    m = b1 / 2
                else:
                    m = mp.sqrt(b0 * b1) if b1 > 2 * b0 else (b0 + b1) / 2
                stack += [((a0, a1), (b0, m), depth + 1), ((a0, a1), (m, b1), depth + 1)]
        if stats["bad"]:
            break
    stats["seconds"] = round(time.monotonic() - start, 2)
    return stats


def _closest_angles(arcs, first_in_arc, second_in_arc):
    """A pair of admissible angles of smallest circular distance (candidates: the arc ends)."""
    if not first_in_arc and not second_in_arc:
        return mp.zero, mp.zero
    if not first_in_arc:
        return arcs[1][0], arcs[1][0]
    if not second_in_arc:
        return arcs[0][0], arcs[0][0]
    return max(((a, b) for a in arcs[0] for b in arcs[1]), key=lambda p: mp.cos(p[0] - p[1]))


# ------------------------------------------------------------------------------------------------------- cases

def _tripod_contacts():
    first, second, tolerance = _fixture()
    contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    assert contact.admitted and contact.support is not None
    corner = np.asarray(first.boundaries[0][1].curve.evaluate(1.))
    found = [(tuple(float(v) for v in p), max(_REACH_MARGIN * r, tolerance))
             for p, r in zip(contact.points, contact.reaches) if np.linalg.norm(np.asarray(p) - corner) < 1e-9]
    assert len(found) == 2
    return [(first, second, p, r, tolerance) for p, r in found]


def _case(name):
    if name.startswith("tripod"):
        return _tripod_contacts()[int(name[-1])] + (True,)
    if name == "standard":
        a, b = _standard_pair()
        return a, b, _P, _R, _TOL, True
    a = _convex_face(1, math.radians(-100), math.radians(-20))
    b = _convex_face(2, math.radians(40), math.radians(120))
    return a, b, _P, _R, _TOL, False


CASES = ["tripod0", "tripod1", "standard", "convex"]


def _prepare(name):
    first, second, point, radius, tolerance, with_corner = _case(name)
    witness = None
    if with_corner:
        witness, reason = corner_witness(first, second, point, radius, tolerance)
        assert witness is not None, reason
        certificate = witness.certificate
    else:
        certificate = corner_contact_certificate(first, second, point, radius, tolerance)
    assert certificate is not None
    domains = sorted((first, second), key=_key)
    frame = _Frame(domains[0], point)
    supports = [_Support(d, frame) for d in domains]
    arcs = [(_frac(w[0]), _frac(w[1]) + _frac(w[3])) for w in certificate.wedges]
    return domains, supports, arcs, certificate, witness, point, radius, tolerance


# ------------------------------------------------------------------------------------------------------- tests

@pytest.mark.parametrize("face", [0, 1])
@pytest.mark.parametrize("name", CASES)
def test_face_material_lies_in_the_certified_arc(name, face):
    domains, supports, arcs, certificate, _w, _point, radius, _t = _prepare(name)
    loops = _loops(domains[face], supports[face])
    stats = _containment(supports[face], loops, arcs[face], _frac(certificate.inner_radius), mp.mpf(radius))
    print(f"\n(a) {name} face {domains[face].face_id}: {stats}")
    assert stats["bad"] is None and stats["outside"] > 0


@pytest.mark.parametrize("face", [0, 1])
@pytest.mark.parametrize("name", CASES)
def test_control_a_shrunk_arc_is_detected(name, face):
    domains, supports, arcs, certificate, _w, _point, radius, _t = _prepare(name)
    loops = _loops(domains[face], supports[face])
    start, end = arcs[face]
    shrunk = (start, end - (end - start) / 5)
    stats = _containment(supports[face], loops, shrunk, _frac(certificate.inner_radius), mp.mpf(radius))
    print(f"\n(a control) {name} face {domains[face].face_id}: {stats}")
    assert stats["bad"] is not None and stats["bad"][0] in ("inside", "unresolved")
    # Stronger: a small box in the middle of the removed strip is certified INSIDE the face.
    middle, tiny = end - (end - start) / 10, mp.mpf("1e-6")
    log_r = _mid(iv.log(iv.mpf(radius) / 2))
    assert _classify(supports[face], loops, log_r, log_r + tiny, middle, middle + tiny) == "inside"


@pytest.mark.parametrize("name", CASES)
def test_two_radius_separation_on_the_world_distance_shell(name):
    _d, supports, arcs, certificate, _w, _point, radius, tolerance = _prepare(name)
    stats = _separation(supports, arcs, _ifrac(certificate.inner_radius), iv.mpf(radius),
                        _ifrac(certificate.tolerance_meet_radius), iv.mpf(tolerance))
    print(f"\n(b) {name}: {stats}")
    assert stats["bad"] is None and stats["certified"] > 0


@pytest.mark.parametrize("name", CASES)
def test_control_half_the_meet_radius_is_detected(name):
    _d, supports, arcs, certificate, _w, _point, radius, tolerance = _prepare(name)
    stats = _separation(supports, arcs, _ifrac(certificate.inner_radius), iv.mpf(radius),
                        _ifrac(certificate.tolerance_meet_radius) / 2, iv.mpf(tolerance))
    print(f"\n(b control) {name}: {stats}")
    assert stats["bad"] is not None and stats["bad"][0] == "counterexample" and stats["bad"][-1] <= tolerance


@pytest.mark.parametrize("name", [n for n in CASES if n != "convex"])
def test_the_corner_point_and_its_error(name):
    domains, _s, _a, certificate, witness, point, _radius, tolerance = _prepare(name)
    old = mp.dps
    mp.dps = 60
    try:
        distance = mp.sqrt(sum((mp.mpf(float(c)) - mp.mpf(float(p))) ** 2 for c, p in zip(witness.corner, point)))
        error = _frac(witness.corner_error)
        reach = _frac(certificate.tolerance_meet_radius) + distance
        print(f"\n(c) {name}: |C-P| = {mp.nstr(distance, 20)}, e = {mp.nstr(error, 20)}, "
              f"delta_t + |C-P| = {mp.nstr(reach, 20)}")
        assert distance <= error
        assert reach <= 4 * mp.mpf(float(tolerance))
    finally:
        mp.dps = old
    bits = tuple(float(x).hex() for x in witness.corner)
    ends = [tuple(float(x).hex() for x in end) for d in domains for loop in d.boundaries for path in loop
            if type(path.curve) is LinePath for end in (path.curve.start, path.curve.end)]
    assert bits in ends
    assert math.dist(witness.corner, point) <= tolerance
