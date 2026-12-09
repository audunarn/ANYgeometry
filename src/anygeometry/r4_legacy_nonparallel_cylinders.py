"""Exact verdict for two nonparallel ROUND cylinders on the default route (R4 inventory E6, slice 3a).

Source (owner decision 2026-12-09, option B): each stored Cylinder is its round support
(:class:`r4_round_cylinder.RoundCylinder`): the axis line ``o + h a`` and the radius ``r`` are the stored doubles read
exactly, the stored frame only fixes the angle origin. The intersection is parameterised by the first cylinder's
angle ``t`` and the axial parameter ``z`` of its ruling ``Y = X(t) + z a1``, ``X(t) = o1 + r1 (cos t P + sin t W)``
with ``P = p1 / sqrt(pp)``, ``W = w / sqrt(aa pp)``. With ``m = a1 x a2`` the second cylinder reads

    mm z^2 + B z + C = 0,   B = 2 ((X - o2) x a2) . m,   C = |(X - o2) x a2|^2 - r2^2 a2.a2,

with discriminant ``D / 4 = a2.a2 (r2^2 mm - n^2)``, ``n = (X - o2) . m`` (Lagrange). Branch ``beta`` is
``z = (-B + beta sqrt(D)) / (2 mm)``; ``2 mm z + B = beta sqrt(D)`` tags a point by its branch.

Charts. Four quarter charts rotated by a rational rotation ``theta0 = 2 atan(tau0)``:
``t = theta0 + q pi / 2 + 2 atan(tau)``, ``tau`` in ``[0, 1)``. Every event function times a power of
``S = 1 + tau^2`` is a polynomial of degree <= 4 in ``tau`` whose coefficients lie in the field
``Q(sqrt(pp), sqrt(aa pp))`` (exact arithmetic, :class:`_Ext`), except the half-planes of the second window at a
nonzero stored angle, whose coefficients contain ``cos``/``sin`` of that angle (interval enclosures). ``tau0`` is
chosen so that no event lies on a chart boundary (decided exactly for field polynomials).

Events, tagged per branch by their constraint:

* ``fold``: zeros of ``n^2 - r2^2 mm S^2`` (both branches); multiplicity from the exact square-free decomposition,
  cross-checked against the exact count from ``alpha + beta sqrt(mm)`` (``n(t) = c + r1 |m| cos(t - phi)``);
* ``cap1_lower``/``cap1_upper`` (``z = 0, h1``), ``cap2_lower``/``cap2_upper`` and ``window2_start``/``window2_end``
  (the stored ends read exactly; none for a closed turn ``|sweep| == fl(2 pi)``) after eliminating ``z``; a
  half-plane keeps only its ray side; ``window1_start``/``window1_end`` (only the harmless start cut for a closed
  turn).

Roots of square-free field polynomials are isolated by subdivision (zero excluded, or a sign change with the
derivative excluding zero). Two events of field polynomials are the same point exactly when the gcd of their
polynomials has the root (exact); otherwise their boxes are refined apart. A transcendental half-plane never meets
an algebraic event exactly (Lindemann-Weierstrass), so its events are only refined apart. A branch tag that vanishes
exactly (the gcd test) puts the event on both branches (it is at a fold). Anything not decided at the last canonical
level is a typed refusal; the tolerance is never used.

Classification: between consecutive positions each branch is material or not, decided strictly at a rational
station (discriminant sign, both height ranges, the second window). An event point is an isolated contact when it
lies in every closed constraint (its own constraints hold with equality, the others strictly) and neither adjacent
piece of its branch is material.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, floor, isqrt, tau as _TAU

from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot
from .r4_round_cylinder import RoundCylinder, RoundCylinderRefusal, _Undecided, _atan2, _sincos, _sub


class NonparallelCylinderCertificateRefusal(RoundCylinderRefusal):
    """A nonparallel cylinder pair could not be certified against the exact round supports."""

    subject = "nonparallel cylinder certificate"


#: Rational chart rotations tried in order (``theta0 = 2 atan(tau0)``).
_ROTATIONS = (Fraction(1, 7), Fraction(-1, 5), Fraction(0), Fraction(1, 3), Fraction(2, 9), Fraction(-3, 11))
#: Bisection depth budget per isolation.
_DEPTH = 96
_ZERO, _ONE = Fraction(0), Fraction(1)


class _ChartBoundary(Exception):
    """An event lies (or is not proved off) a chart boundary of this rotation: try the next rotation."""


# --- exact fields Q, Q(s), Q(s)(t) ---------------------------------------------------------------------------------

def _rational_sqrt(value):
    if value < 0:
        return None
    n, d = value.numerator, value.denominator
    rn, rd = isqrt(n), isqrt(d)
    return Fraction(rn, rd) if rn*rn == n and rd*rd == d else None


class _Q:
    """The rationals."""

    def lift(self, q):
        return Fraction(q)

    def add(self, x, y):
        return x+y

    def sub(self, x, y):
        return x-y

    def neg(self, x):
        return -x

    def mul(self, x, y):
        return x*y

    def scale(self, x, q):
        return x*q

    def inv(self, x):
        return 1/x

    def zero(self, x):
        return not x

    def magnitude(self, x):
        return abs(x)

    def box(self, engine, x):
        return Box(x, x)


class _Ext:
    """``base(sqrt(g))``, ``g`` rational and not a square in ``base`` (so a field); elements ``(a, b) = a + b sqrt g``."""

    def __init__(self, base, g):
        self.base, self.g = base, g
        self._root = None

    def lift(self, q):
        return (self.base.lift(q), self.base.lift(0))

    def add(self, x, y):
        return (self.base.add(x[0], y[0]), self.base.add(x[1], y[1]))

    def sub(self, x, y):
        return (self.base.sub(x[0], y[0]), self.base.sub(x[1], y[1]))

    def neg(self, x):
        return (self.base.neg(x[0]), self.base.neg(x[1]))

    def mul(self, x, y):
        b = self.base
        return (b.add(b.mul(x[0], y[0]), b.scale(b.mul(x[1], y[1]), self.g)),
                b.add(b.mul(x[0], y[1]), b.mul(x[1], y[0])))

    def scale(self, x, q):
        return (self.base.scale(x[0], q), self.base.scale(x[1], q))

    def inv(self, x):
        b = self.base
        norm = b.sub(b.mul(x[0], x[0]), b.scale(b.mul(x[1], x[1]), self.g))
        inverse = b.inv(norm)
        return (b.mul(x[0], inverse), b.neg(b.mul(x[1], inverse)))

    def zero(self, x):
        return self.base.zero(x[0]) and self.base.zero(x[1])

    def magnitude(self, x):
        return max(self.base.magnitude(x[0]), self.base.magnitude(x[1]))

    def box(self, engine, x):
        if self._root is None or self._root[0] is not engine:
            self._root = (engine, engine.sqrt(self.g))
        return engine.add(self.base.box(engine, x[0]), engine.mul(self.base.box(engine, x[1]), self._root[1]))


def _tower(g1, g2):
    """``(field, s, t)`` with ``s = sqrt(g1)``, ``t = sqrt(g2)`` as field elements (degenerate cases collapsed)."""
    q = _Q()
    r1 = _rational_sqrt(g1)
    if r1 is not None:
        k1, s = q, r1
    else:
        k1 = _Ext(q, g1)
        s = (Fraction(0), Fraction(1))
    r2 = _rational_sqrt(g2)
    if r2 is not None:
        return k1, s, k1.lift(r2)
    if r1 is None:
        r12 = _rational_sqrt(g1*g2)
        if r12 is not None:
            return k1, s, k1.scale(s, r12/g1)
    k2 = _Ext(k1, g2)
    return k2, (s, k1.lift(0)), (k1.lift(0), k1.lift(1))


# --- polynomials over a field --------------------------------------------------------------------------------------

def _trim(F, p):
    p = list(p)
    while p and F.zero(p[-1]):
        p.pop()
    return p


def _padd(F, p, q):
    n = max(len(p), len(q))
    z = F.lift(0)
    return _trim(F, [F.add(p[i] if i < len(p) else z, q[i] if i < len(q) else z) for i in range(n)])


def _pscale(F, p, c):
    """``c p`` for a rational ``c``."""
    return _trim(F, [F.scale(x, Fraction(c)) for x in p])


def _pmul(F, p, q):
    if not p or not q:
        return []
    out = [F.lift(0)]*(len(p)+len(q)-1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            out[i+j] = F.add(out[i+j], F.mul(x, y))
    return _trim(F, out)


def _pderiv(F, p):
    return _trim(F, [F.scale(c, k) for k, c in enumerate(p)][1:])


def _pdivmod(F, p, d):
    p = list(p)
    lead = F.inv(d[-1])
    quotient = [F.lift(0)]*max(len(p)-len(d)+1, 0)
    while len(p) >= len(d) and p:
        c = F.mul(p[-1], lead)
        shift = len(p)-len(d)
        quotient[shift] = c
        for i, x in enumerate(d):
            p[shift+i] = F.sub(p[shift+i], F.mul(c, x))
        p = _trim(F, p[:-1])
    return _trim(F, quotient), p


def _pgcd(F, p, q):
    p, q = _trim(F, p), _trim(F, q)
    while q:
        p, q = q, _pdivmod(F, p, q)[1]
    if not p:
        return p
    inverse = F.inv(p[-1])
    return [F.mul(x, inverse) for x in p]


def _squarefree(F, p):
    g = _pgcd(F, p, _pderiv(F, p))
    return _pdivmod(F, p, g)[0] if len(g) > 1 else p


def _peval(F, p, x):
    acc = F.lift(0)
    for c in reversed(p):
        acc = F.add(F.scale(acc, x), c)
    return acc


def _normalised(F, p):
    """``p`` scaled by a power of two so that its largest rational component is about 1."""
    big = max(F.magnitude(c) for c in p)
    if not big:
        return p
    e = big.numerator.bit_length()-big.denominator.bit_length()
    return _pscale(F, p, Fraction(2)**(-e))


def _pboxes(engine, F, p):
    return [F.box(engine, c) for c in p]


# --- interval polynomials ------------------------------------------------------------------------------------------

def _badd(engine, p, q):
    n = max(len(p), len(q))
    z = Box(_ZERO, _ZERO)
    return [engine.add(p[i] if i < len(p) else z, q[i] if i < len(q) else z) for i in range(n)]


def _bscale(engine, p, c):
    return [engine.mul(x, c) for x in p]


def _bmul(engine, p, q):
    out = [Box(_ZERO, _ZERO)]*(len(p)+len(q)-1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            out[i+j] = engine.add(out[i+j], engine.mul(x, y))
    return out


def _horner(engine, p, x):
    if not p:
        return Box(_ZERO, _ZERO)
    acc = p[-1]
    for c in reversed(p[:-1]):
        acc = engine.add(engine.mul(acc, x), c)
    return acc


def _bderiv(engine, p):
    return [engine.mul(c, k) for k, c in enumerate(p)][1:] or [Box(_ZERO, _ZERO)]


def _range(engine, p, dp, lo, hi):
    mid = (lo+hi)/2
    slope = _horner(engine, dp, Box(lo, hi))
    return engine.add(_horner(engine, p, mid), engine.mul(slope, Box(lo-mid, hi-mid)))


def _sign(box):
    return 1 if box.lo > 0 else -1 if box.hi < 0 else 0


class _Fixed:
    """An interval polynomial in fixed point: coefficients ``[lo, hi] / 2^B`` as integer pairs (outward rounded), for
    fast isolation. Products are rescaled with floor (lower) and ceiling (upper) shifts, so every value is a valid
    enclosure of the exact polynomial at the (grid) point or box."""

    def __init__(self, boxes, bits):
        self.B = bits
        scale = 1 << bits
        self.c = [((b.lo.numerator*scale)//b.lo.denominator, -((-b.hi.numerator*scale)//b.hi.denominator))
                  for b in boxes]
        self.d = [(k*lo, k*hi) for k, (lo, hi) in enumerate(self.c)][1:] or [(0, 0)]
        self.dd = [(k*lo, k*hi) for k, (lo, hi) in enumerate(self.d)][1:] or [(0, 0)]

    def _mul(self, a, b):
        p = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
        return min(p) >> self.B, -((-max(p)) >> self.B)

    def at(self, coefficients, x):
        """Enclosure at a grid point or interval ``x`` (integer pair)."""
        acc = coefficients[-1]
        for c in reversed(coefficients[:-1]):
            m = self._mul(acc, x)
            acc = (m[0]+c[0], m[1]+c[1])
        return acc

    def range(self, coefficients, derivative, a, b):
        mid = (a+b) >> 1
        slope = self.at(derivative, (a, b))
        value = self.at(coefficients, (mid, mid))
        m = self._mul(slope, (a-mid, b-mid))
        return value[0]+m[0], value[1]+m[1]


def _isign(pair):
    return 1 if pair[0] > 0 else -1 if pair[1] < 0 else 0


def _isolate(engine, p, check, lo=_ZERO, hi=_ONE):
    """Disjoint boxes in ``(lo, hi)`` each with exactly one simple root of the interval polynomial ``p`` (a list of
    coefficient boxes) and no root elsewhere in ``[lo, hi]``; the values at ``lo``, ``hi`` must be proved nonzero.
    Raises :class:`_Undecided` when not decided at this level's precision."""
    f = _Fixed(p, engine.bits)
    scale = 1 << f.B
    if (lo.numerator*scale) % lo.denominator or (hi.numerator*scale) % hi.denominator:
        raise _Undecided("isolation bounds off the level grid")      # callers pass grid points of this level
    a0, b0 = lo.numerator*scale//lo.denominator, hi.numerator*scale//hi.denominator
    if not (_isign(f.at(f.c, (a0, a0))) and _isign(f.at(f.c, (b0, b0)))):
        raise _Undecided("root at an isolation end")
    roots = []
    stack = [(a0, b0, 0)]
    floor_width = 1 << 24
    while stack:
        check()
        a, b, depth = stack.pop()
        if _isign(f.range(f.c, f.d, a, b)):
            continue
        if _isign(f.range(f.d, f.dd, a, b)):
            left, right = _isign(f.at(f.c, (a, a))), _isign(f.at(f.c, (b, b)))
            if left and right:
                if left != right:
                    roots.append((a, b))
                continue
        if depth >= _DEPTH or b-a <= floor_width:
            raise _Undecided("root isolation")
        mid = _split(f, a, b)
        stack.append((mid, b, depth+1))
        stack.append((a, mid, depth+1))
    roots.sort()
    out = []
    for a, b in roots:
        a, b = _refine(f, a, b, check)
        out.append((Fraction(a, scale), Fraction(b, scale)))
    return out


def _split(f, a, b):
    width = b-a
    for k in (8, 7, 9, 6, 10, 5, 11):
        mid = a+(width*k >> 4)
        if a < mid < b and _isign(f.at(f.c, (mid, mid))):
            return mid
    raise _Undecided("split point")


def _refine(f, a, b, check):
    """Narrow a simple-root box (endpoint signs decided and opposite) while a split sign is decided."""
    left = _isign(f.at(f.c, (a, a)))
    while b-a > 1 << 16:
        check()
        for k in (8, 7, 9, 5, 11, 3, 13):         # off-centre splits when the root sits on the midpoint
            mid = a+((b-a)*k >> 4)
            s = _isign(f.at(f.c, (mid, mid)))
            if s:
                break
        else:
            break
        if s == left:
            a = mid
        else:
            b = mid
    return a, b


# --- verdict records -----------------------------------------------------------------------------------------------

@dataclass
class Event:
    """One exact cut on the first cylinder's window.

    ``tags``: ``{branch: frozenset of constraint kinds}`` of the branch points at this angle that are events
    (``fold``, ``cap1_lower``, ``cap1_upper``, ``cap2_lower``, ``cap2_upper``, ``window2_start``, ``window2_end``,
    ``window1_start``, ``window1_end``). ``angle``: enclosure of the lifted first-cylinder angle; window ends are
    exact. ``chart``: ``(q, tau box)``.
    """
    tags: dict
    angle: Box
    chart: tuple

    def kinds(self):
        return frozenset().union(*self.tags.values())


@dataclass
class Verdict:
    """The exact intersection along the first cylinder's window.

    ``events`` ordered along the window from its start (a closed turn starts at the stored start, a harmless cut);
    ``material[i]``: ``{branch: bool}`` on the open piece after ``events[i]`` (for a closed turn the last piece wraps to
    ``events[0]``); ``isolated``: ``(event index, branch)`` of isolated contacts; ``closed_turn``; ``level``;
    ``descending``: the stored sweep is negative (events stay in ascending angle; the stored start is then the upper
    end, tagged ``window1_start``). Windows of more than one turn are refused; ``|sweep| == fl(2 pi)`` is a closed
    turn (the R4 full-turn convention), cut at the stored start.
    """
    events: list
    material: list
    isolated: list
    closed_turn: bool
    level: int = field(default=0)
    descending: bool = field(default=False)


def _closed_turn(cylinder):
    return abs(cylinder.sweep) == exact(_TAU)


# --- the exact source ----------------------------------------------------------------------------------------------

class _Source:
    """Exact data of the pair (no engine)."""

    def __init__(self, first, second):
        self.c1, self.c2 = first, second
        self.d = _sub(first.o, second.o)
        self.m = exact_cross(first.a, second.a)
        self.mm = exact_dot(self.m, self.m)
        if not self.mm:
            raise NonparallelCylinderCertificateRefusal("parallel_axes")
        self.k = exact_dot(first.a, second.a)
        self.aa2 = second.aa
        self.c = exact_dot(self.d, self.m)
        self.F, s, t = _tower(first.pp, first.aa*first.pp)
        F = self.F
        self.P = tuple(F.scale(s, x/first.pp) if not isinstance(s, Fraction) else F.lift(s*x/first.pp)
                       for x in first.p1)
        self.W = tuple(F.scale(t, x/(first.aa*first.pp)) if not isinstance(t, Fraction)
                       else F.lift(t*x/(first.aa*first.pp)) for x in first.w)
        turn = exact(_TAU)
        if abs(first.sweep) > turn or abs(second.sweep) > turn:
            # A window of more than one turn (every double above fl(2 pi) exceeds 2 pi) is not one arc.
            raise NonparallelCylinderCertificateRefusal("multi_turn_window")
        self.window2 = None if _closed_turn(second) else (second.start, second.start+second.sweep)
        self.closed = _closed_turn(first)
        self.descending = first.sweep < 0
        # Ascending order along the window; a closed turn is cut at its stored start (a harmless cut on that ray).
        self.window1 = ((first.start, first.start) if self.closed
                        else tuple(sorted((first.start, first.start+first.sweep))))
        self.lower_kind = "window1_end" if self.descending and not self.closed else "window1_start"

    def chart(self, tau0, q):
        """Exact chart polynomials of quarter ``q``."""
        F = self.F
        c0, s0 = (1-tau0*tau0)/(1+tau0*tau0), 2*tau0/(1+tau0*tau0)
        u = tuple(F.add(F.scale(p, c0), F.scale(w, s0)) for p, w in zip(self.P, self.W))
        v = tuple(F.sub(F.scale(w, c0), F.scale(p, s0)) for p, w in zip(self.P, self.W))
        for _ in range(q):
            u, v = v, tuple(F.neg(x) for x in u)
        r1 = self.c1.r
        num = [[F.add(F.lift(d), F.scale(uu, r1)), F.scale(vv, 2*r1), F.sub(F.lift(d), F.scale(uu, r1))]
               for d, uu, vv in zip(self.d, u, v)]
        return _ExactChart(self, q, num)


def _vdot(F, vp, v):
    out = []
    for p, c in zip(vp, v, strict=True):
        out = _padd(F, out, _pscale(F, p, c))
    return out


class _ExactChart:
    """Exact polynomials of one chart and their event functions."""

    def __init__(self, src, q, num):
        F = src.F
        self.src, self.q, self.num = src, q, num
        self.S = [F.lift(1), F.lift(0), F.lift(1)]
        self.n1 = _vdot(F, num, src.c1.a)
        self.n2 = _vdot(F, num, src.c2.a)
        self.nm = _vdot(F, num, src.m)
        nn = []
        for p in num:
            nn = _padd(F, nn, _pmul(F, p, p))
        self.b = _pscale(F, _padd(F, _pscale(F, self.n1, src.aa2), _pscale(F, self.n2, -src.k)), 2)
        r2 = src.c2.r
        self.ss = _pmul(F, self.S, self.S)
        self.c = _padd(F, _padd(F, _pscale(F, nn, src.aa2), _pscale(F, _pmul(F, self.n2, self.n2), -1)),
                       _pscale(F, self.ss, -r2*r2*src.aa2))
        self.fold = _padd(F, _pmul(F, self.nm, self.nm), _pscale(F, self.ss, -r2*r2*src.mm))

    def plane(self, numerator, denominator):
        """Event polynomial and branch-tag polynomial of ``z S = numerator / denominator`` (rational denominator)."""
        F, A = self.src.F, self.src.mm
        poly = _padd(F, _padd(F, _pscale(F, _pmul(F, numerator, numerator), A),
                              _pscale(F, _pmul(F, self.b, numerator), denominator)),
                     _pscale(F, self.c, denominator*denominator))
        tag = _padd(F, _pscale(F, numerator, 2*A), _pscale(F, self.b, denominator))
        return poly, tag, (denominator > 0)-(denominator < 0)

    def functions(self):
        """``[(kind, polynomial, tag polynomial or None, tag sign, ray)]`` of the field event functions."""
        src, F = self.src, self.src.F
        c1, c2 = src.c1, src.c2
        A = src.mm
        out = [("fold", self.fold, None, 0, None)]
        for kind, h in (("cap1_lower", c1.lower), ("cap1_upper", c1.upper)):
            poly = _padd(F, _padd(F, _pscale(F, self.ss, A*h*h), _pscale(F, _pmul(F, self.b, self.S), h)), self.c)
            tag = _padd(F, _pscale(F, self.S, 2*A*h), self.b)
            out.append((kind, poly, tag, 1, None))
        for kind, H in (("cap2_lower", c2.lower), ("cap2_upper", c2.upper)):
            numerator = _padd(F, _pscale(F, self.S, H*src.aa2), _pscale(F, self.n2, -1))
            if src.k:
                out.append((kind, *self.plane(numerator, src.k), None))
            else:
                out.append((kind, numerator, None, 0, None))
        if src.window2 is not None:
            for kind, angle in zip(("window2_start", "window2_end"), src.window2):
                if angle:
                    continue
                # Angle 0: the half-plane spanned by a2 and p1_2 (rational normal w2, ray p1_2).
                ns = _vdot(F, self.num, c2.w)
                axial, axial_ray = exact_dot(c1.a, c2.w), exact_dot(c1.a, c2.p1)
                ray_base = _vdot(F, self.num, c2.p1)
                if axial:
                    numerator = _pscale(F, ns, -1)
                    poly, tag, sign = self.plane(numerator, axial)
                    # (Y - o2) . p1_2 S axial = ray_base axial + numerator (a1 . p1_2)
                    ray = ("exact", _padd(F, _pscale(F, ray_base, axial), _pscale(F, numerator, axial_ray)), sign)
                    out.append((kind, poly, tag, sign, ray))
                else:
                    out.append((kind, ns, None, 0, ("interval", c2.p1, axial_ray)))
        return out


class _Boxes:
    """Interval enclosures of one chart's polynomials at one level."""

    def __init__(self, engine, chart):
        F = chart.src.F
        b = lambda p: _pboxes(engine, F, p)
        self.num = [b(p) for p in chart.num]
        self.S, self.nm, self.b, self.c = b(chart.S), b(chart.nm), b(chart.b), b(chart.c)


def _transcendental_planes(engine, src, boxes):
    """Interval event functions of second-window half-planes at nonzero stored angles."""
    e = engine
    out = []
    if src.window2 is None:
        return out
    c2 = src.c2
    s1, s2 = e.sqrt(c2.pp), e.sqrt(c2.aa*c2.pp)
    P = tuple(e.div(x, s1) for x in c2.p1)
    W = tuple(e.div(x, s2) for x in c2.w)
    A = src.mm
    for kind, angle in zip(("window2_start", "window2_end"), src.window2):
        if not angle:
            continue
        sine, cosine = _sincos(e, angle)
        normal = tuple(e.sub(e.mul(cosine, w), e.mul(sine, p)) for p, w in zip(P, W))
        ray = tuple(e.add(e.mul(cosine, p), e.mul(sine, w)) for p, w in zip(P, W))
        axial = e.dot(src.c1.a, normal)
        if not _sign(axial):
            # a1 . N(s) = 0 at a nonzero rational s would make exp(i s) algebraic (Lindemann-Weierstrass).
            raise _Undecided("second window axial component")
        ns = [Box(_ZERO, _ZERO)]
        for p, n in zip(boxes.num, normal):
            ns = _badd(e, ns, _bscale(e, p, n))
        numerator = _bscale(e, ns, -1)
        poly = _badd(e, _badd(e, _bscale(e, _bmul(e, numerator, numerator), A),
                              _bscale(e, _bmul(e, boxes.b, numerator), axial)),
                     _bscale(e, boxes.c, e.mul(axial, axial)))
        tag = _badd(e, _bscale(e, numerator, 2*A), _bscale(e, boxes.b, axial))
        out.append((kind, poly, tag, _sign(axial), ("box", ray, e.dot(src.c1.a, ray))))
    return out


@dataclass
class _Root:
    """A root position in one chart: ``box`` (tau), per-branch tags, and for field roots the exact square-free
    polynomials (each with exactly one root in a box containing ``box``)."""
    q: int
    box: Box
    tags: dict
    exact: list


def _gcd_root_in(engine, F, p, q, inside, check):
    """Whether the common root of two square-free field polynomials lies in the box ``inside`` (each has exactly one
    root in a box containing ``inside``): the gcd's roots in ``inside`` are isolated with proof."""
    g = _pgcd(F, p, q)
    if len(g) < 2:
        return False
    return bool(_isolate(engine, _pboxes(engine, F, _normalised(F, g)), check, inside.lo, inside.hi))


def _branch_tag(engine, F, exact_tag, box_tag, tag_sign, root_poly, box, check):
    """Branch of a root from its tag polynomial: one branch, or both when the tag vanishes there exactly."""
    s = _sign(_horner(engine, box_tag, box))
    if s:
        return frozenset((s*tag_sign,))
    if _gcd_root_in(engine, F, root_poly, _squarefree(F, exact_tag), box, check):
        return frozenset((1, -1))
    raise _Undecided("branch tag")


def _chart_roots(engine, src, chart, boxes, check):
    """All roots in one chart as merged :class:`_Root` records, sorted and pairwise disjoint."""
    e, F = engine, src.F
    roots = []
    for kind, poly, tag, tag_sign, ray in chart.functions():
        if not poly:
            raise NonparallelCylinderCertificateRefusal("identically_zero_event_function", kind)
        free = _normalised(F, _squarefree(F, poly))
        if len(free) < 2:
            continue
        if F.zero(_peval(F, free, _ZERO)) or F.zero(_peval(F, free, _ONE)):
            raise _ChartBoundary()
        fb = _pboxes(e, F, free)
        tag_boxes = _pboxes(e, F, tag) if tag is not None else None
        for lo, hi in _isolate(e, fb, check):
            box = Box(lo, hi)
            if kind == "fold":
                branches = frozenset((1, -1))
            elif tag is None:
                # A ruling in the plane: both branch points cross it where the branches exist.
                branches = frozenset((1, -1)) if _branches_exist(e, src, chart, boxes, box, free, check) else frozenset()
            else:
                branches = _branch_tag(e, F, tag, tag_boxes, tag_sign, free, box, check)
            if ray is not None:
                branches = frozenset(b for b in branches if _ray_side(e, src, boxes, box, b, ray, F))
            if branches:
                roots.append(_Root(chart.q, box, {b: frozenset((kind,)) for b in branches}, [free]))
    for kind, poly, tag, tag_sign, ray in _transcendental_planes(e, src, boxes):
        if not (_sign(_horner(e, poly, _ZERO)) and _sign(_horner(e, poly, _ONE))):
            raise _ChartBoundary()
        for lo, hi in _isolate(e, poly, check):
            box = Box(lo, hi)
            s = _sign(_horner(e, tag, box))
            if not s:
                raise _Undecided(f"{kind} meets a fold")
            branch = s*tag_sign
            if _ray_side(e, src, boxes, box, branch, ray, F):
                roots.append(_Root(chart.q, box, {branch: frozenset((kind,))}, []))
    return _merge(e, F, sorted(roots, key=lambda r: r.box.lo), check)


def _branches_exist(engine, src, chart, boxes, box, free, check):
    """Whether the branches exist at a root (discriminant >= 0); a root at a fold is decided by the exact gcd."""
    S = _horner(engine, boxes.S, box)
    nm = _horner(engine, boxes.nm, box)
    s = _sign(engine.sub(engine.mul(src.c2.r*src.c2.r*src.mm, engine.mul(S, S)), engine.mul(nm, nm)))
    if s:
        return s > 0
    if _gcd_root_in(engine, src.F, free, _squarefree(src.F, chart.fold), box, check):
        return True
    raise _Undecided("discriminant at a ruling event")


def _merge(engine, F, roots, check):
    """Merge roots that are the same point exactly; distinct overlapping roots -> :class:`_Undecided`."""
    out = []
    for root in roots:
        if out and out[-1].box.hi >= root.box.lo:
            last = out[-1]
            inside = Box(max(last.box.lo, root.box.lo), min(last.box.hi, root.box.hi))
            if not (last.exact and root.exact) or inside.lo >= inside.hi:
                raise _Undecided("events not separated")
            if not _gcd_root_in(engine, F, last.exact[0], root.exact[0], inside, check):
                raise _Undecided("events not separated")
            tags = dict(last.tags)
            for b, kinds in root.tags.items():
                tags[b] = tags.get(b, frozenset()) | kinds
            out[-1] = _Root(last.q, inside, tags, last.exact+root.exact)
        else:
            out.append(root)
    return out


def _ray_side(engine, src, boxes, box, branch, ray, F):
    """Whether the branch point of a half-plane event lies on the ray side (``(Y - o2) . ray > 0``)."""
    e = engine
    if ray[0] == "exact":
        _, poly, sign = ray
        s = _sign(_horner(e, _pboxes(e, F, poly), box))
        if not s:
            raise _Undecided("half-plane ray side")
        return s*sign > 0
    _, direction, axial_ray = ray
    zs, S = _branch_z(e, src, boxes, box, branch)
    value = e.add(e.dot([_horner(e, p, box) for p in boxes.num], direction), e.mul(zs, axial_ray))
    s = _sign(value)
    if not s:
        raise _Undecided("half-plane ray side")
    return s > 0


def _branch_z(engine, src, boxes, box, branch):
    """Enclosure of ``z S`` on a branch over a ``tau`` box (``D`` clipped at zero inside the box), and ``S``."""
    e = engine
    S = _horner(e, boxes.S, box)
    nm = _horner(e, boxes.nm, box)
    r2 = src.c2.r
    q = e.sub(e.mul(r2*r2*src.mm, e.mul(S, S)), e.mul(nm, nm))
    if q.hi < 0:
        raise _Undecided("no branch")
    q = Box(max(q.lo, _ZERO), q.hi)
    root = e.mul(2, e.mul(e.sqrt(src.aa2), e.sqrt(q)))
    b = _horner(e, boxes.b, box)
    return e.div(e.add(e.neg(b), e.mul(branch, root)), 2*src.mm), S


# --- positions, lifting and classification -------------------------------------------------------------------------

def _theta0(engine, tau0):
    return engine.mul(2, engine.atan(tau0)) if tau0 else Box(_ZERO, _ZERO)


def _position(engine, tau0, angle):
    """``(q, tau box)`` of a stored first-cylinder angle; exact for angle 0."""
    e = engine
    if angle == 0:
        # 0 = theta0 + q pi/2 + 2 atan(tau): q = 0, tau = -tau0 (tau0 < 0); q = 3, tau = (1 - tau0) / (1 + tau0).
        if tau0 < 0:
            return 0, Box(-tau0, -tau0)
        if tau0 > 0:
            value = (1-tau0)/(1+tau0)
            return 3, Box(value, value)
        raise _ChartBoundary()
    half_pi = e.div(e.pi(), 2)
    rel = e.sub(angle, _theta0(e, tau0))
    quotient = e.div(rel, half_pi)
    turns = floor(quotient.lo)
    if floor(quotient.hi) != turns or quotient.lo == turns:
        raise _ChartBoundary()
    local = e.sub(rel, e.mul(turns, half_pi))
    sine, cosine = _sincos(e, local)
    box = e.div(sine, e.add(1, cosine))
    if box.lo < 0 or box.hi >= 1:
        # Codex 3a round 2: a wide enclosure (large stored angle at a low level) must not leave its chart, or the
        # gap stations built from it could fall past the next event.
        raise _Undecided("window end position")
    return turns % 4, box


def _angle_of(engine, tau0, q, box):
    e = engine
    local = Box(e.mul(2, e.atan(box.lo)).lo, e.mul(2, e.atan(box.hi)).hi)
    return e.add(e.add(_theta0(e, tau0), e.mul(q, e.div(e.pi(), 2))), local)


def _in_window(engine, cylinder, y, x):
    """Whether the azimuth ``atan2(y, x |a|)`` lies strictly inside the stored window; :class:`_Undecided` at an end."""
    e = engine
    angle = _atan2(e, y, e.mul(x, e.sqrt(cylinder.aa)))
    lower, upper = sorted((cylinder.start, cylinder.start+cylinder.sweep))
    full = e.mul(e.pi(), 2)
    first = floor(e.div(e.sub(lower, angle), full).lo)
    last = ceil(e.div(e.sub(upper, angle), full).hi)
    if last-first > 8:
        raise NonparallelCylinderCertificateRefusal("azimuth_lift_budget")
    inside = False
    for turn in range(first, last+1):
        lifted = e.add(angle, e.mul(turn, full))
        if lifted.hi <= lower or lifted.lo >= upper:
            continue
        if lifted.lo <= lower or lifted.hi >= upper:
            raise _Undecided("azimuth at a window end")
        inside = True
    return inside


def _between(box, lower, upper, at_lower=False, at_upper=False):
    """Strict ``lower < box < upper``; a side whose equality holds by an event tag is accepted as closed."""
    if (box.hi < lower and not at_lower) or (box.lo > upper and not at_upper):
        return False
    low_ok = at_lower or box.lo > lower
    high_ok = at_upper or box.hi < upper
    if low_ok and high_ok:
        return True
    raise _Undecided("height range")


def _membership(engine, src, boxes, box, branch, kinds=frozenset()):
    """Whether the branch point over ``box`` lies in both patches: strict for every constraint not in ``kinds``
    (constraints in ``kinds`` hold with equality at an event); False when the branch does not exist there."""
    e = engine
    S = _horner(e, boxes.S, box)
    nm = _horner(e, boxes.nm, box)
    r2 = src.c2.r
    if "fold" not in kinds:
        s = _sign(e.sub(e.mul(r2*r2*src.mm, e.mul(S, S)), e.mul(nm, nm)))
        if not s:
            raise _Undecided("discriminant")
        if s < 0:
            return False
    zs, S = _branch_z(e, src, boxes, box, branch)
    z = e.div(zs, S)
    c1, c2 = src.c1, src.c2
    if not _between(z, c1.lower, c1.upper, "cap1_lower" in kinds, "cap1_upper" in kinds):
        return False
    num = [_horner(e, p, box) for p in boxes.num]
    offset = tuple(e.add(e.div(x, S), e.mul(z, a)) for x, a in zip(num, c1.a))     # Y - o2
    height = e.div(e.dot(offset, c2.a), src.aa2)
    if not _between(height, c2.lower, c2.upper, "cap2_lower" in kinds, "cap2_upper" in kinds):
        return False
    if src.window2 is None or kinds & {"window2_start", "window2_end"}:
        return True
    return _in_window(e, c2, e.dot(offset, c2.w), e.dot(offset, c2.p1))


def _assemble(engine, src, tau0, check):
    e, F = engine, src.F
    charts = [src.chart(tau0, q) for q in range(4)]
    boxes = [_Boxes(e, chart) for chart in charts]
    roots = []
    for chart, box in zip(charts, boxes):
        roots.extend(_chart_roots(e, src, chart, box, check))
    _check_folds(src, roots)
    # First-window ends (a closed turn keeps its stored start as a harmless cut).
    lower, upper = src.window1
    upper_kind = "window1_start" if src.lower_kind == "window1_end" else "window1_end"
    ends = [("window1_start", lower)] if src.closed else [(src.lower_kind, lower), (upper_kind, upper)]
    for kind, angle in ends:
        q, box = _position(e, tau0, angle)
        hit = [i for i, r in enumerate(roots) if r.q == q and not (box.hi < r.box.lo or box.lo > r.box.hi)]
        if not hit:
            roots.append(_Root(q, box, {1: frozenset((kind,)), -1: frozenset((kind,))}, []))
            continue
        root = roots[hit[0]]
        # Only angle 0 can carry an exact event (its chart position is rational); any other overlap is unresolved.
        if len(hit) > 1 or angle != 0 or not root.exact or not F.zero(_peval(F, root.exact[0], box.lo)):
            raise _Undecided("event at a window end")
        merged = dict(root.tags)
        for b in (1, -1):
            merged[b] = merged.get(b, frozenset()) | frozenset((kind,))
        roots[hit[0]] = _Root(q, box, merged, root.exact)
    roots.sort(key=lambda r: (r.q, r.box.lo))
    is_start = lambda r: any(src.lower_kind in kinds for kinds in r.tags.values())
    is_end = lambda r: (not src.closed) and any(upper_kind in kinds for kinds in r.tags.values())
    start = next(i for i, r in enumerate(roots) if is_start(r))
    cyclic = roots[start:]+roots[:start]
    if not src.closed:
        cyclic = cyclic[:next(i for i, r in enumerate(cyclic) if is_end(r))+1]
    # Lift: positions after the start in chart order keep the start's turn, earlier ones the next turn.
    full = e.mul(e.pi(), 2)
    first = cyclic[0]
    turns = floor(e.div(e.sub(lower, _angle_of(e, tau0, first.q, first.box)), full).lo+Fraction(1, 2))
    events = []
    for r in cyclic:
        if is_start(r):
            angle = Box(lower, lower)
        elif is_end(r):
            angle = Box(upper, upper)
        else:
            k = turns if (r.q, r.box.lo) >= (first.q, first.box.lo) else turns+1
            angle = e.add(_angle_of(e, tau0, r.q, r.box), e.mul(k, full))
        events.append(Event(dict(r.tags), angle, (r.q, r.box)))
    gaps = list(zip(cyclic, cyclic[1:]))
    if src.closed:
        gaps.append((cyclic[-1], cyclic[0]))
    material = []
    for a, b in gaps:
        check()
        if a.q == b.q and a.box.hi < b.box.lo:
            q, station = a.q, (a.box.hi+b.box.lo)/2
        else:
            q, station = a.q, (a.box.hi+1)/2
        # The station lies strictly between the two positions (chart order, cyclic for a closed turn).
        if not (0 <= station < 1) or not _strictly_between(a, (q, station), b, cyclic[0], src.closed and b is cyclic[0]):
            raise _Undecided("gap station")
        point = Box(station, station)
        material.append({branch: _membership(e, src, boxes[q], point, branch) for branch in (1, -1)})
    isolated = []
    for index, event in enumerate(events):
        before = material[index-1] if (index or src.closed) else None
        after = material[index] if index < len(material) else None
        for branch in (1, -1):
            kinds = event.tags.get(branch, frozenset())
            # A fold point is the common point of both branches: material on either side of either branch covers it.
            sharing = (1, -1) if "fold" in kinds else (branch,)
            if any(side is not None and side[b] for side in (before, after) for b in sharing):
                continue
            if "fold" in kinds and branch == -1:
                continue                                  # one record per fold point
            if not kinds-{"window1_start", "window1_end"}:
                continue
            q, box = event.chart
            if "fold" not in kinds and _branch_absent(e, src, boxes[q], box):
                continue
            if _membership(e, src, boxes[q], box, branch, kinds):
                isolated.append((index, branch))
    return Verdict(events, material, isolated, src.closed, level=e.level, descending=src.descending)


def _strictly_between(a, station, b, origin, wraps):
    """Whether a chart position lies strictly after root ``a`` and strictly before root ``b`` in the cyclic order that
    starts at ``origin`` (the first root of the window); ``wraps``: ``b`` is ``origin`` reached after a revolution."""
    q0, t0 = origin.q, origin.box.lo

    def key(q, tau, end=False):
        turn = (q-q0) % 4
        if q == q0 and (tau < t0 or end):
            turn += 4
        return turn, tau

    q, tau = station
    return key(a.q, a.box.hi) < key(q, tau) < key(b.q, b.box.lo, wraps)


def _branch_absent(engine, src, boxes, box):
    """Whether no branch exists over the box (negative discriminant), for a non-fold event."""
    S = _horner(engine, boxes.S, box)
    nm = _horner(engine, boxes.nm, box)
    s = _sign(engine.sub(engine.mul(src.c2.r*src.c2.r*src.mm, engine.mul(S, S)), engine.mul(nm, nm)))
    if not s:
        raise _Undecided("event discriminant")
    return s < 0


def _check_folds(src, roots):
    """Cross-check the fold positions against the exact count from ``alpha + beta sqrt(mm)``."""
    from .r4_legacy_parallel_cylinders import _signed_root_sign
    r1, r2, c, mm = src.c1.r, src.c2.r, src.c, src.mm
    expected = 0
    for sigma in (1, -1):
        s = _signed_root_sign((r2*r2-r1*r1)*mm+c*c, -2*sigma*r2*c, mm)
        expected += 2 if s < 0 else 1 if s == 0 else 0
    found = sum(1 for r in roots if any("fold" in kinds for kinds in r.tags.values()))
    if found != expected:
        raise NonparallelCylinderCertificateRefusal("fold_count_mismatch", f"{found} != {expected}")


def exact_nonparallel_verdict(first, second, check=lambda: None):
    """:class:`Verdict` of two stored nonparallel Cylinders (round supports), or a typed refusal."""
    src = _Source(RoundCylinder(first), RoundCylinder(second))
    reason = ""
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            for tau0 in _ROTATIONS:
                try:
                    return _assemble(engine, src, tau0, check)
                except _ChartBoundary:
                    continue
            raise _Undecided("no chart rotation")
        except (_Undecided, _BudgetExhausted) as error:
            reason = str(error) or type(error).__name__
    raise NonparallelCylinderCertificateRefusal("undecided_at_every_level", reason)
