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
an algebraic event exactly (Lindemann-Weierstrass), so its events are only refined apart; it can meet a first-window
end at a nonzero stored angle exactly, which is decided by an exact identity (``_window_ends_coincide``, slice 3b,
coordinator row "E6s3 mitre end vs window end"). A branch tag that vanishes
exactly (the gcd test) puts the event on both branches (it is at a fold). Anything not decided at the last canonical
level is a typed refusal; the tolerance is never used.

Classification: between consecutive positions each branch is material or not, decided strictly at a rational
station (discriminant sign, both height ranges, the second window). An event point is an isolated contact when it
lies in every closed constraint (its own constraints hold with equality, the others strictly) and neither adjacent
piece of its branch is material.
"""
from __future__ import annotations

from contextvars import ContextVar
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
    node: bool = field(default=False)

    def kinds(self):
        return frozenset().union(*self.tags.values())


@dataclass
class Verdict:
    """The exact intersection along the first cylinder's window.

    ``Event.node``: the event is a double (or higher) root of the fold function, a tangential contact of the two
    branches (exact gcd with its derivative); ``rotation``: the chart rotation ``tau0`` the boxes refer to;
    ``double_folds``: the number of fold signs with an exact double fold on the full circle (``_check_folds``).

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
    rotation: Fraction = field(default=_ZERO)
    double_folds: int = field(default=0)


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
    node: bool = False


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
    multiple = None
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
            node = False
            if kind == "fold":
                branches = frozenset((1, -1))
                if multiple is None:
                    multiple = _pgcd(F, poly, _pderiv(F, poly))
                # A root shared with the derivative is a double fold (tangential contact, a node), decided exactly.
                node = len(multiple) >= 2 and _gcd_root_in(e, F, free, multiple, box, check)
            elif tag is None:
                # A ruling in the plane: both branch points cross it where the branches exist.
                branches = frozenset((1, -1)) if _branches_exist(e, src, chart, boxes, box, free, check) else frozenset()
            else:
                branches = _branch_tag(e, F, tag, tag_boxes, tag_sign, free, box, check)
            if ray is not None:
                branches = frozenset(b for b in branches if _ray_side(e, src, boxes, box, b, ray, F))
            if branches:
                roots.append(_Root(chart.q, box, {b: frozenset((kind,)) for b in branches}, [free], node))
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
            out[-1] = _Root(last.q, inside, tags, last.exact+root.exact, last.node or root.node)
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
    k, box = _lift(engine, tau0, angle)
    return k % 4, box


def _lift(engine, tau0, angle):
    """``(k, tau box)`` of an exact first-cylinder angle: ``k`` is the unwrapped chart index (``q = k % 4``, turn
    ``k // 4``; slice 3 A2, Codex high 2: a stretch between two angles is the directed interval, never reduced
    modulo a turn)."""
    e = engine
    if angle == 0:
        # 0 = theta0 + q pi/2 + 2 atan(tau): q = 0, tau = -tau0 (tau0 < 0); q = 3, tau = (1 - tau0) / (1 + tau0).
        if tau0 < 0:
            return 0, Box(-tau0, -tau0)
        if tau0 > 0:
            value = (1-tau0)/(1+tau0)
            return -1, Box(value, value)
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
    return turns, box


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
    double_folds = _check_folds(src, roots)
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
        # Angle 0 carries an exact field event (its chart position is rational); a nonzero stored angle can carry
        # only a second-window half-plane event, decided exactly by _window_ends_coincide. Anything else is
        # unresolved.
        if len(hit) == 1 and angle != 0 and not root.exact:
            if not _window_ends_coincide(e, src, boxes[q], root, box, angle):
                raise _Undecided("event at a window end")
        elif len(hit) > 1 or angle != 0 or not root.exact or not F.zero(_peval(F, root.exact[0], box.lo)):
            raise _Undecided("event at a window end")
        merged = dict(root.tags)
        for b in (1, -1):
            merged[b] = merged.get(b, frozenset()) | frozenset((kind,))
        roots[hit[0]] = _Root(q, box, merged, root.exact, root.node)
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
        events.append(Event(dict(r.tags), angle, (r.q, r.box), r.node))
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
    return Verdict(events, material, isolated, src.closed, level=e.level, descending=src.descending, rotation=tau0,
                   double_folds=double_folds)


def _same_over_root(x1, n1, x2, n2):
    """``x1 / sqrt(n1) == x2 / sqrt(n2)`` exactly (rational ``x``, positive rational ``n``)."""
    return (x1 > 0)-(x1 < 0) == (x2 > 0)-(x2 < 0) and x1*x1*n2 == x2*x2*n1


def _window_ends_coincide(engine, src, boxes, root, box, angle):
    """Whether a second-window half-plane event ``root`` IS the first-window end at the nonzero stored ``angle``
    (whose chart position box ``box`` overlaps ``root.box``), decided exactly; False when it is not, or when the
    identity cannot be tied to this root at this level (the caller refines or refuses).

    The ruling of the first cylinder at ``angle`` (``t1``) and the second cylinder's ruling at its stored end ``t2``
    meet iff (rulings are not parallel: ``mm != 0``)

        alpha + beta cos t1 + gamma sin t1 + delta cos t2 + eps sin t2 = 0,

    ``alpha = (o1 - o2) . m``, ``beta = r1 P1 . m``, ``gamma = r1 W1 . m``, ``delta = -r2 P2 . m``,
    ``eps = -r2 W2 . m`` (real algebraic). ``t1``, ``t2`` are nonzero rationals, so ``t1 = j g``, ``t2 = k g`` for a
    rational ``g`` and nonzero integers ``j``, ``k``; ``x = exp(i g)`` is transcendental (Lindemann), so the identity
    (a Laurent polynomial in ``x`` with algebraic coefficients and exponents ``0, +-j, +-k``) holds iff every
    exponent's coefficient vanishes: ``t2 = t1``: ``alpha = beta + delta = gamma + eps = 0``; ``t2 = -t1``:
    ``alpha = beta + delta = gamma - eps = 0``; otherwise all five vanish. Where the rulings meet, their common point
    lies on both cylinders at first-cylinder angle ``t1`` and on the half-plane, so ``tau(t1)`` is a root of the
    half-plane's event polynomial; the polynomial is strictly monotone on the hull of ``box`` and ``root.box``, so it is
    the root's unique root (``_isolate`` proved exactly one in ``root.box``)."""
    e = engine
    kinds = frozenset().union(*root.tags.values())
    if src.window2 is None or len(kinds) != 1 or not kinds <= {"window2_start", "window2_end"}:
        return False
    (kind,) = kinds
    other = src.window2[0 if kind == "window2_start" else 1]
    if not other:
        return False
    c1, c2, m = src.c1, src.c2, src.m
    if exact_dot(src.d, m):
        return False
    beta = (c1.r*exact_dot(c1.p1, m), c1.pp)
    gamma = (c1.r*exact_dot(c1.w, m), c1.aa*c1.pp)
    delta = (c2.r*exact_dot(c2.p1, m), c2.pp)                 # -delta, as x / sqrt(n)
    eps = (c2.r*exact_dot(c2.w, m), c2.aa*c2.pp)              # -eps
    if other == angle:
        same = _same_over_root(*beta, *delta) and _same_over_root(*gamma, *eps)
    elif other == -angle:
        same = _same_over_root(*beta, *delta) and _same_over_root(*gamma, -eps[0], eps[1])
    else:
        same = not (beta[0] or gamma[0] or delta[0] or eps[0])
    if not same:
        return False
    poly = next(p for k, p, *_ in _transcendental_planes(e, src, boxes) if k == kind)
    hull = Box(min(box.lo, root.box.lo), max(box.hi, root.box.hi))
    return bool(_sign(_horner(e, _bderiv(e, poly), hull)))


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


def _fold_signs(r1, r2, c, mm):
    """Per fold sign ``sigma = 1, -1``, the exact sign of ``alpha + beta sqrt(mm)`` with
    ``alpha = (r2^2 - r1^2) mm + c^2``, ``beta = -2 sigma r2 c``: negative, two simple folds of that sign; zero, one
    exact double fold; positive, none (``c = (o1 - o2) . m``, ``m = a1 x a2``, ``mm = |m|^2 > 0``)."""
    from .r4_legacy_parallel_cylinders import _signed_root_sign
    return tuple(_signed_root_sign((r2*r2-r1*r1)*mm+c*c, -2*sigma*r2*c, mm) for sigma in (1, -1))


def exact_double_folds(first, second):
    """Number of fold signs with an exact double fold of the round model of two stored Cylinders: the verdict's
    ``double_folds``, decided from the exact pair data alone (no chart, root isolation or window check). A verdict
    that refuses at one of those later checks therefore still has its double folds decided (owner decision 87).
    :class:`RoundCylinderRefusal` when the round model is refused or its axes are exactly parallel."""
    c1, c2 = RoundCylinder(first), RoundCylinder(second)
    m = exact_cross(c1.a, c2.a)
    mm = exact_dot(m, m)
    if not mm:
        raise NonparallelCylinderCertificateRefusal("parallel_axes")
    return sum(s == 0 for s in _fold_signs(c1.r, c2.r, exact_dot(_sub(c1.o, c2.o), m), mm))


def _check_folds(src, roots):
    """Cross-check the fold positions against the exact count from ``alpha + beta sqrt(mm)``."""
    expected = doubles = 0
    for s in _fold_signs(src.c1.r, src.c2.r, src.c, src.mm):
        expected += 2 if s < 0 else 1 if s == 0 else 0
        doubles += s == 0
    found = sum(1 for r in roots if any("fold" in kinds for kinds in r.tags.values()))
    if found != expected:
        raise NonparallelCylinderCertificateRefusal("fold_count_mismatch", f"{found} != {expected}")
    nodes = sum(1 for r in roots if r.node)
    if nodes != doubles:
        raise NonparallelCylinderCertificateRefusal("node_count_mismatch", f"{nodes} != {doubles}")
    return doubles


def exact_nonparallel_verdict(first, second, check=lambda: None):
    """:class:`Verdict` of two stored nonparallel Cylinders (round supports), or a typed refusal. A failure of the
    caller's ``check`` is re-raised as itself, never retried (:func:`_with_caller`)."""
    return _with_caller(check, lambda guard: _verdict(first, second, guard))


def _verdict(first, second, check):
    src = _Source(RoundCylinder(first), RoundCylinder(second))
    reason = ""
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            for rotation in _ROTATIONS:
                # A fresh value: the verdict is memoised (``_MEMO``), and a memo entry holding the module's own
                # ``_ROTATIONS`` element is declined by the planning ledger (registered cache aliases a definition).
                tau0 = Fraction(rotation.numerator, rotation.denominator)
                try:
                    return _assemble(engine, src, tau0, check)
                except _ChartBoundary:
                    continue
            raise _Undecided("no chart rotation")
        except (_Undecided, _BudgetExhausted) as error:
            reason = str(error) or type(error).__name__
    raise NonparallelCylinderCertificateRefusal("undecided_at_every_level", reason)


# --- slice 3b: correspondence certificate of the legacy records -----------------------------------------------------

#: Ulp-scale seam between two published arcs that share one legacy cut (coordinator row "E6 Q2": accepted as
#: publication error with a stated bound): the second arc starts at the legacy cut ``e``, the first ends at
#: ``start + fl(e - start)``; both are within a few ulps of ``e``.
_SEAM_ULPS = 16
#: Parts of an empty piece's chart hull bisected by :func:`_overshoot_within_reach` (decision 51) before it refuses.
_OVERSHOOT_PARTS = 512
_EPS = Fraction(1, 1 << 52)


def _stored_key(cylinder):
    """The stored doubles the round support, its frame check and the legacy producer read (memo key)."""
    vectors = (cylinder.origin, cylinder.axis, cylinder.radial_direction, cylinder.circumferential_direction)
    return (tuple(tuple(map(float, v)) for v in vectors)
            + (float(cylinder.radius), float(cylinder.height), float(cylinder.start_angle), float(cylinder.sweep_angle)))


@dataclass
class _Prepared:
    """A verdict with each event's branch point enclosures (``points[i][branch]``: three Boxes, or None where the
    branch does not exist; ``uncertain[i]``: branches whose existence at a non-fold event is not decided) and the
    window's upper end for a closed turn (``lower + 2 pi``)."""
    verdict: Verdict
    points: list
    uncertain: list
    wrap: Box | None
    src: _Source | None = None
    charts: dict = field(default_factory=dict)


_MEMO = {}
_MEMO_SIZE = 512


class _CallerFailure(BaseException):
    """Carries an exception the caller's ``check`` raised past every internal handler (owner decision 76, Codex r4):
    internal code catches only its own exception types, all ``Exception`` subclasses, so a callback failure can
    neither be retried, repaired, converted nor memoised; the boundary that guarded ``check`` re-raises the original."""

    def __init__(self, error):
        super().__init__()
        self.error = error


class _Guarded:
    """The caller's ``check`` as seen inside the certificate: its first failure is kept and re-raised on every later
    call as :class:`_CallerFailure`. ``pending``: memo entries computed under this guard, published to ``_MEMO`` only
    when the outermost boundary ends cleanly (owner decision 81)."""

    __slots__ = ("check", "failed", "pending", "closed")

    def __init__(self, check):
        self.check, self.failed, self.pending, self.closed = check, None, {}, False

    def __call__(self):
        if self.failed is None:
            try:
                self.check()
                return
            except _CallerFailure as error:         # a guard passed in from outside (Codex r5 LOW 1): its original
                self.failed = error.error
            except BaseException as error:
                self.failed = error
        raise _CallerFailure(self.failed)


# The guard of the outermost boundary now running (owner decision 81): a ``_Guarded`` the caller passes in is not it,
# so it is wrapped like any other callback.
_ACTIVE = ContextVar("anygeometry_nonparallel_guard", default=None)


def _with_caller(check, body):
    """Run ``body(guarded check)``. The outermost boundary (the one that wrapped ``check``) re-raises the caller's
    original exception once ``check`` has failed, whatever ``body`` did with it; nested boundaries pass it on.

    The callback is trusted to cancel, not to mutate (owner decision 81): ``check`` cancels by raising (its return
    value is ignored here; the producer's ``cancellation_check`` returning true is turned into a raise by the
    producer), and its exception is the caller's; everything the certificate reads from the caller (pair, record, tolerance, node count)
    is read once before the first call of ``check``, so a callback that mutates the caller's objects cannot change
    what is proved or published. Memo entries are published only when a boundary ends without a callback failure and
    with a result or a typed refusal (``RoundCylinderRefusal``); a boundary entered from inside another one's callback
    hands them to that outer boundary, so nothing is memoised before the outermost call ends cleanly (Codex r6); a
    boundary that has ended takes nothing more: a call in a context a callback saved publishes as an outermost call
    (Codex r7). Stated limit (owner decision 89): a callback that runs the certificate itself in another context
    (``contextvars.copy_context().run``, another thread) is outside the trusted-callback contract: such a call is
    independent, and its clean result is memoised like any other."""
    outer = _ACTIVE.get()
    if check is not None and check is outer:
        return body(check)
    guard = _Guarded(check)
    token = _ACTIVE.set(guard)
    clean = False
    try:
        out = body(guard)
        clean = guard.failed is None
    except RoundCylinderRefusal:
        if guard.failed is not None:
            raise guard.failed from None
        clean = True
        raise
    except BaseException:
        if guard.failed is not None:
            raise guard.failed from None
        raise
    finally:
        _ACTIVE.reset(token)
        if clean:
            _publish(guard, outer)
        guard.pending.clear()
        guard.closed = True
    if guard.failed is not None:
        raise guard.failed
    return out


def _publish(guard, outer):
    if outer is not None and not outer.closed:
        outer.pending.update(guard.pending)
        return
    for key, hit in guard.pending.items():
        if key not in _MEMO and len(_MEMO) >= _MEMO_SIZE:
            try:
                _MEMO.pop(next(iter(_MEMO)), None)  # concurrent calls may evict the same oldest key (Codex r6)
            except (RuntimeError, StopIteration):
                pass
        _MEMO[key] = hit


def _snapshot(cylinder):
    """A private, bit-identical copy of a stored Cylinder with read-only arrays (owner decision 76, Codex r4): the key,
    the verdict, the event enclosures and the binding all read one immutable pair the caller cannot reach. Anything
    that is not a plain Cylinder of float64 3-vectors and floats refuses."""
    import numpy as np

    from .surfaces import Cylinder
    if type(cylinder) is not Cylinder:
        raise NonparallelCylinderCertificateRefusal("pair_not_plain", "type")
    copy = object.__new__(Cylinder)
    for name in ("origin", "axis", "radial_direction", "_circumferential"):
        value = cylinder.__dict__.get(name)
        if type(value) is not np.ndarray or value.dtype != np.float64 or value.shape != (3,):
            raise NonparallelCylinderCertificateRefusal("pair_not_plain", name)
        value = np.array(value, dtype=np.float64, copy=True)
        value.flags.writeable = False
        object.__setattr__(copy, name, value)
    for name in ("radius", "height", "start_angle", "sweep_angle"):
        value = cylinder.__dict__.get(name)
        if type(value) is not float:
            raise NonparallelCylinderCertificateRefusal("pair_not_plain", name)
        object.__setattr__(copy, name, value)
    return copy


def _prepared(first, second, check):
    """Verdict and event points of a stored pair, memoised on the stored doubles (pure in them); typed refusals are
    memoised too, cancellations are not.

    Owner decision 76 (Codex r3, r4): the key, the verdict and the event points come from one private snapshot of the
    pair; an exception the caller's ``check`` raises is the caller's whatever its type: it is carried past every
    internal handler (:func:`_with_caller`), nothing of that call is memoised, and the original is re-raised."""
    return _with_caller(check, lambda guard: _prepared_snapshot(_snapshot(first), _snapshot(second), guard))


def _prepared_snapshot(first, second, check):
    key = (_stored_key(first), _stored_key(second))
    hit = _MEMO.get(key)
    if hit is None and not check.closed:
        hit = check.pending.get(key)
    if hit is None:
        try:
            hit = _prepare(first, second, check)
        except RoundCylinderRefusal as refusal:
            import sys
            kind = type(refusal)
            if (not kind.__module__.startswith("anygeometry.") or type(refusal.reason) is not str
                    or getattr(sys.modules.get(kind.__module__), kind.__qualname__, None) is not kind):
                raise                               # not one this module can rebuild: not memoised
            # Plain data, not the exception: a cached exception keeps its traceback, and so the caller frames (and
            # module objects they hold), reachable from the memo (Codex slice-2 review).
            hit = (type(refusal).__module__, type(refusal).__qualname__, refusal.reason, str(refusal))
        except (_Undecided, _BudgetExhausted) as error:
            hit = (__name__, "NonparallelCylinderCertificateRefusal", "event_points_undecided",
                   str(NonparallelCylinderCertificateRefusal("event_points_undecided",
                                                            str(error) or type(error).__name__)))
        if check.failed is not None:
            raise _CallerFailure(check.failed)      # never memoise a call the caller's check took part in failing
        if not check.closed:
            check.pending[key] = hit                # memoised when the outermost boundary returns cleanly (d81)
    if isinstance(hit, tuple):
        import sys
        module, name, reason, message = hit
        fresh = getattr(sys.modules[module], name)(reason)
        fresh.args = (message,)
        raise fresh
    return hit


def _prepare(first, second, check):
    verdict = exact_nonparallel_verdict(first, second, check)
    src = _Source(RoundCylinder(first), RoundCylinder(second))
    e = Canonical(verdict.level)
    charts = {}
    points, uncertain = [], []
    for event in verdict.events:
        q, box = event.chart
        if q not in charts:
            charts[q] = _Boxes(e, src.chart(verdict.rotation, q))
        boxes = charts[q]
        at, unsure = {}, set()
        fold = "fold" in event.kinds()
        for branch in (1, -1):
            if fold:
                # At a fold D = 0 exactly: z S = -B / (2 mm), no square root of a box straddling zero.
                zs = e.div(e.neg(_horner(e, boxes.b, box)), 2*src.mm)
            else:
                S = _horner(e, boxes.S, box)
                nm = _horner(e, boxes.nm, box)
                s = _sign(e.sub(e.mul(src.c2.r*src.c2.r*src.mm, e.mul(S, S)), e.mul(nm, nm)))
                if s < 0:
                    at[branch] = None
                    continue
                if not s:
                    unsure.add(branch)
                zs, _ = _branch_z(e, src, boxes, box, branch)
            at[branch] = _point(e, src, boxes, box, zs)
        points.append(at)
        uncertain.append(unsure)
    wrap = e.add(src.window1[0], e.mul(e.pi(), 2)) if verdict.closed_turn else None
    return _Prepared(verdict, points, uncertain, wrap, src, charts)


def missing_exact_events(first, second, events, angle_tolerance, check):
    """``(angles, fold angles)``: exact events of the round verdict the legacy event list misses (owner decision 72).

    Additive only: an exact event is returned when it bounds a change of material on a branch (or is an isolated
    contact), its angle enclosure is narrower than ``angle_tolerance / 4``, and no legacy event (and no event already
    returned) lies within ``angle_tolerance`` of its float angle, so the legacy merge of near events keeps every
    existing event and every record that already has all its events stays bit-identical. A verdict that refuses adds
    nothing (the certificate then refuses the pair). Each returned angle is the float nearest the enclosure's
    midpoint; the certificate proves the resulting records like any other.
    """
    return _with_caller(check, lambda guard: _missing(first, second, events, angle_tolerance, guard))


def _missing(first, second, events, angle_tolerance, check):
    try:
        prepared = _prepared(first, second, check)
    except RoundCylinderRefusal:
        return [], []
    verdict = prepared.verdict
    material, pieces = verdict.material, len(verdict.material)
    isolated = {index for index, _ in verdict.isolated}
    width = exact(angle_tolerance)/4
    added, folds = [], []
    for index, event in enumerate(verdict.events):
        before = material[index-1] if index > 0 or verdict.closed_turn else {1: False, -1: False}
        after = material[index] if index < pieces else {1: False, -1: False}
        if before == after and index not in isolated:
            continue
        if event.angle.hi-event.angle.lo > width:
            continue
        angle = float((event.angle.lo+event.angle.hi)/2)
        if any(abs(angle-other) <= angle_tolerance for other in (*events, *added)):
            continue
        added.append(angle)
        if "fold" in event.kinds():
            folds.append(angle)
    return added, folds


def certified_support(first, second, records, events, transition, tolerance, angle_tolerance, check, nodes):
    """The legacy nonparallel records proved (slice 3b), or repaired once and proved (owner decision 72), or a typed
    refusal. ``records(events, transition)`` builds a legacy :class:`SupportIntersection`.

    Owner decision 76 (Codex r4): one boundary for the whole route, so a failure of the caller's ``check`` is re-raised
    as itself (never taken for a refusal and repaired), and the result is the proved record itself
    (:meth:`NonparallelCertificate.published`), never the caller's objects. Records that certify unchanged are
    published bit-identical; a repair that does not certify refuses with the original reason."""
    def body(guard):
        try:
            return certify_nonparallel_pair(first, second, records(events, transition), tolerance, guard,
                                            nodes=nodes).published()
        except NonparallelCylinderCertificateRefusal:
            # Exact events of the round verdict with no float event within angle_tolerance (a window-end plane within
            # 1e-16 rad of parallel to the first axis, whose float denominator is not zero) are added and the
            # records rebuilt and proved again.
            added, added_folds = missing_exact_events(first, second, events, angle_tolerance, guard)
            if not added:
                raise
            repaired = records([*events, *added], [*transition, *added_folds])
            try:
                proved = certify_nonparallel_pair(first, second, repaired, tolerance, guard, nodes=nodes)
            except NonparallelCylinderCertificateRefusal:
                pass
            else:
                return proved.published()
            raise
    return _with_caller(check, body)


def _point(engine, src, boxes, box, zs):
    """Enclosure of ``Y = o2 + num / S + z a1`` over a ``tau`` box (``zs = z S``)."""
    e = engine
    S = _horner(e, boxes.S, box)
    z = e.div(zs, S)
    return tuple(e.add(e.add(o, e.div(_horner(e, p, box), S)), e.mul(z, a))
                 for o, p, a in zip(src.c2.o, boxes.num, src.c1.a, strict=True))


def _distance_squared(point, box):
    """Exact ``(lower, upper)`` bounds of the squared distance from a float point to a 3D box."""
    lower = upper = Fraction(0)
    for value, side in zip(point, box, strict=True):
        x = exact(float(value))
        near = max(Fraction(0), side.lo-x, x-side.hi)
        far = max(abs(x-side.lo), abs(x-side.hi))
        lower += near*near
        upper += far*far
    return lower, upper


def _matches(point, candidates, limit):
    """Indices of ``candidates`` (``(index, box, unsure)``) within ``sqrt(limit)`` of ``point``, decided; refusal when
    a distance is not decided or a candidate's existence is not."""
    out = []
    for index, box, unsure in candidates:
        lower, upper = _distance_squared(point, box)
        if lower > limit:
            continue
        if upper > limit or unsure:
            raise NonparallelCylinderCertificateRefusal("end_match_undecided", f"event {index}")
        out.append(index)
    return out


def certify_nonparallel_pair(first, second, result, tolerance, check, *, nodes=None):
    """Prove the legacy nonparallel :class:`SupportIntersection` against the exact round verdict (slice 3b), or
    refuse with :class:`NonparallelCylinderCertificateRefusal`.

    Proved, per branch of the exact verdict (owner decision B: round supports; the tolerance bounds publication
    error only):

    1. every published curve end is within ``tolerance / 2`` of exactly one exact event point of its branch
       (matched), or lies at an angle strictly inside one exact piece (a harmless subdivision); two exact features
       within reach of one end refuse (decision 42);
    2. each curve covers only pieces where its branch is material, or empty pieces between two material pieces of the
       branch where the branch leaves a cap by at most ``tolerance / 2`` (owner decision 51: a stated
       approximation, :func:`_overshoot_within_reach`), and
       crosses no fold; curves of one branch do not
       overlap; consecutive curves meet at one matched event or at one shared subdivision (ulp seam, coordinator row
       E6 Q2); every material piece is covered and uncovered stretches are bounded by matched events, except a
       material run wholly within reach (diameter <= ``tolerance / 2``, owner decision 48: a stated omission);
    3. published points correspond one to one to the exact isolated contacts (within ``tolerance / 2``); legacy
       omissions refuse (owner Q2: no ordinary main-passing test reaches one);
    4. square/sine anchors lie at exact simple folds; legacy node treatment exists exactly when the exact verdict
       has double folds (``nodes``: the legacy ``_certified_nodes``).

    Contract A (R4-E6S3-DESIGN-20261210.md, owner decisions 73, 74), slice 2:

    - A2: every curve is bound to the pair (its supports are the pair's own stored supports, its transform the
      identity) and each end's angle lies in the first window's turn; stretches are directed and split at chart
      boundaries (``_lift``), never reduced modulo a turn;
    - A6: a material run with no curve whose certified diameter is at most ``min(tolerance / 2, 16 ulp(L))`` (``L``
      the largest stored coordinate or radius of the pair) is accepted and counted, not published (decision 73).

    Returns :class:`NonparallelCertificate`. The interior positional bound of each curve is slice 3c.
    """
    # Owner decision 81: the tolerance (one exact double) and the node count are read once, before the first call of
    # the caller's check; the pair and the record are snapshotted in ``_certify`` before it too.
    tolerance = float(tolerance)
    nodes = None if nodes is None else len(nodes)
    return _with_caller(check, lambda guard: _certify(first, second, result, tolerance, guard, nodes))


def _certify(first, second, result, tolerance, check, nodes):
    # Owner decision 76 (Codex r4): the pair and the record are snapshotted before the caller's check first runs; the
    # certificate carries the record it proved, and only that record is published (``NonparallelCertificate.published``).
    first, second = _snapshot(first), _snapshot(second)
    record = _record_snapshot(first, second, result)
    prepared = _prepared(first, second, check)
    verdict = prepared.verdict
    limit = (exact(tolerance)/2)**2
    if verdict.closed_turn and prepared.src.descending and record.curves:
        # A2: the verdict cuts a closed turn at its stored start and runs upward; a descending full turn's curves
        # lie a signed turn away (no ordinary test reaches one: 0 of 739 full turns in the corpus are descending).
        raise NonparallelCylinderCertificateRefusal("descending_full_turn")
    resolution = min(exact(tolerance)/2, _SLIVER_ULPS*_ulp(_largest(first, second)))**2
    below = set()
    uncovered_wrap = {}

    def omissible(i, j, b, count=True):
        """A run from event ``i`` to event ``j`` may be left uncovered: A6 (counted when it holds material and
        ``count``), else decision 53. A6 is a diameter bound, so a material run at the closing cut of a closed turn
        is enclosed together with its continuation across the cut (Codex slice-2 review)."""
        lo, hi = i, j
        if verdict.closed_turn and b in uncovered_wrap:
            # Only the continuation that is itself uncovered (Codex r2): back to the last curve's end, forward to
            # the first curve's start.
            back, forward = uncovered_wrap[b]
            m = len(verdict.material)
            if lo == 0 and verdict.material[0][b]:
                while hi-lo < m and lo-1 >= back-m and verdict.material[(lo-1) % m][b]:
                    lo -= 1
            if hi == m and verdict.material[m-1][b]:
                while hi-lo < m and hi+1 <= m+forward and verdict.material[hi % m][b]:
                    hi += 1
            if lo < 0:
                lo, hi = lo+m, hi+m
        parts = _run_parts(prepared, lo, hi)
        if parts is not None and _parts_diameter_within(prepared, b, parts, resolution):
            if count and any(verdict.material[k % len(verdict.material)][b] for k in range(lo, hi)):
                below.add((b, lo, hi))
            return True
        return _run_in_reach(prepared, b, i, j, published, limit)
    if nodes is not None and nodes != verdict.double_folds:
        raise NonparallelCylinderCertificateRefusal("node_identity", f"legacy {nodes}, exact {verdict.double_folds}")
    events, material = verdict.events, verdict.material
    n, pieces = len(events), len(material)
    closed = verdict.closed_turn
    angles = [event.angle for event in events]+([prepared.wrap] if closed else [])
    half_turn = (angles[0].lo+prepared.wrap.lo)/2 if closed else None
    window_lo, window_hi = (angles[0].lo, prepared.wrap.hi) if closed else prepared.src.window1
    published = _Published(record)
    by_branch = {1: [], -1: []}
    spans_of = {1: [], -1: []}
    for curve in record.curves:
        by_branch[curve.branch].append(curve)
    for branch, curves in by_branch.items():
        check()
        # A branch whose discriminant sign is not decided at an event exists there when a piece next to the event is
        # material on it (the material set's closure lies in D >= 0); otherwise a match to it refuses.
        adjacent = [any(material[k % pieces][branch] for k in (i-1, i) if 0 <= k < pieces or closed)
                    for i in range(n)]
        candidates = [(i, prepared.points[i][branch], branch in prepared.uncertain[i] and not adjacent[i])
                      for i in range(n) if prepared.points[i][branch] is not None]
        # Owner decision 53: every stretch of the exact branch the record leaves uncovered (an omitted run, a cluster's
        # inner stretch, an end inward of its event, a seam gap) lies within tolerance / 2 of the record's own points.
        omissible_run = lambda i, j, b=branch: omissible(i, j, b)
        arc_ok = lambda x, y, b=branch: _arc_in_reach(prepared, b, x, y, published, limit)
        spans = []
        for curve in curves:
            start = exact(curve.start_angle)
            ends = []
            for t, angle in ((0., start), (1., start+exact(curve.sweep_angle))):
                if not window_lo-_SEAM_ULPS*_EPS*max(1, abs(angle)) <= angle <= window_hi+_SEAM_ULPS*_EPS*max(1, abs(angle)):
                    # A2 (Codex high 2): an end outside the first window's turn (a lost or added winding).
                    raise NonparallelCylinderCertificateRefusal("end_outside_window", f"branch {branch}")
                ends.append((angle, t, _locate(curve.evaluate(t), angle, candidates, limit, angles, pieces)))
            ends.sort(key=lambda item: item[0])
            spans_of[branch].append((ends[0][0], ends[1][0]))
            (lo_angle, lo_t, lo), (hi_angle, hi_t, hi) = ends
            clusters = {}
            anchors = {"left_square": (0.,), "right_square": (1.,), "both_sine": (0., 1.)}.get(curve.parameterization, ())
            for side, angle, position, t_end in (("lo", lo_angle, lo, lo_t), ("hi", hi_angle, hi, hi_t)):
                if position[1] == 0:
                    found = position[0]
                    if closed and angle > half_turn:
                        # Codex 3b r1: the stored start after the turn only for an end half a turn or more past the
                        # start (a match within reach pins the angle to within reach of the start or of the wrap).
                        found = sorted(pieces if i == 0 else i for i in found)
                    clusters[side] = _cluster(found, material, branch,
                                              lambda i, j, b=branch: omissible(i, j, b, count=False))
                    if not _end_side_ok(prepared, branch, side, angle, clusters[side], angles, limit, published):
                        # Codex 3b r2: a 3D match says nothing about the end's own angle; the stretch from it to the
                        # matched events must lie within reach, or the curve may cross pieces it never shows.
                        raise NonparallelCylinderCertificateRefusal("end_angle_not_at_event", f"branch {branch}")
            if "lo" in clusters:
                lo = (clusters["lo"][-1], 0, Fraction(0))       # the cluster's side facing the curve
            if "hi" in clusters:
                hi = (clusters["hi"][0], 0, Fraction(0))
            if not lo < hi:
                raise NonparallelCylinderCertificateRefusal("curve_order", f"branch {branch}")
            first_piece, last_piece = lo[0], hi[0]-1 if hi[1] == 0 else hi[0]
            # Decision 51 bridges an empty piece only between two material pieces of the branch (Codex 3b r3: not
            # next to a window end, where it would compound with the end allowance, nor without material at all).
            bridged = lambda k: ((closed or 0 < k < pieces-1) and material[(k-1) % pieces][branch]
                                 and material[(k+1) % pieces][branch] and _overshoot_within_reach(prepared, branch, k, limit))
            if not all(material[k][branch] or bridged(k) for k in range(first_piece, last_piece+1)):
                raise NonparallelCylinderCertificateRefusal("curve_on_empty_piece", f"branch {branch}")
            if any("fold" in events[i % n].tags.get(branch, ()) for i in range(first_piece+1, last_piece+1)):
                raise NonparallelCylinderCertificateRefusal("curve_crosses_fold", f"branch {branch}")
            for t, side in ((lo_t, "lo"), (hi_t, "hi")):
                if t in anchors:
                    near = [events[i % n] for i in clusters.get(side, ())]
                    if not any("fold" in event.tags.get(branch, ()) for event in near) or any(e.node for e in near):
                        raise NonparallelCylinderCertificateRefusal("anchor_not_at_simple_fold", curve.parameterization)
            spans.append((lo, hi))
        spans.sort()
        # Event bounds of the uncovered stretch across a closed turn's cut: after the last curve's end (an end inside
        # piece k: from event k+1) and before the first curve's start (inside piece k: up to event k).
        uncovered_wrap[branch] = ((spans[-1][1][0]+spans[-1][1][1], spans[0][0][0]) if spans
                                  else (-pieces, 2*pieces))
        cursor = (0, 0, Fraction(0))
        for lo, hi in spans:
            _joint(cursor, lo, material, branch, omissible_run, arc_ok)
            cursor = hi
        _joint(cursor, (pieces, 0, Fraction(0)), material, branch, omissible_run, arc_ok)
    _isolated(prepared, record.points, limit)
    # Codex slice-2 review: a run the record's own curve covers by its angles (an end matched to a cluster of events
    # but lying at or beyond the run) is not an omission; only runs uncovered by every curve are counted.
    return NonparallelCertificate(tuple(_counted(below, angles, spans_of, pieces if closed else None)),
                                  record.curves, record.points)


def _counted(below, angles, spans_of, wrap):
    """The A6 runs ``(branch, i, j)`` of ``below`` that no curve covers by its angles (Codex slice-2 review).

    ``wrap``: the number of pieces of a closed turn (``angles[wrap]`` is the wrap), None for a window. A run across a
    closed turn's cut (``j > wrap``) is covered when its suffix up to the wrap and its prefix from the turn's start (up
    to event ``j - wrap``) are each inside the union of the branch's curve spans (Codex r3: such runs skipped the
    filter). A run of a window ending beyond the last event is counted, as before."""
    def covered(b, lo, hi):
        return any(x <= lo and hi <= y for x, y in _union(spans_of[b]))
    out = []
    for b, i, j in sorted(below):
        if j < len(angles):
            inside = covered(b, angles[i].lo, angles[j].hi)
        elif wrap is not None and j-wrap < len(angles):
            inside = covered(b, angles[i].lo, angles[wrap].hi) and covered(b, angles[0].lo, angles[j-wrap].hi)
        else:
            inside = False
        if not inside:
            out.append((b, i, j))
    return out


#: A6 (owner decision 73): a material run with no curve is accepted below ``min(tol / 2, 16 ulp(L))``.
_SLIVER_ULPS = 16


@dataclass(frozen=True)
class _Record:
    """The snapshot of a legacy record that is certified (curves and points read once)."""
    curves: tuple
    points: tuple


@dataclass(frozen=True)
class NonparallelCertificate:
    """Result of :func:`certify_nonparallel_pair`. ``below_resolution``: ``(branch, first event, last event)`` of each
    material run accepted unpublished under A6 (owner decision 73), counted, not published. ``curves`` and ``points``:
    the record that was proved (rebuilt from the pair's own supports, bit-equal to the caller's when it was read)."""
    below_resolution: tuple = ()
    curves: tuple = ()
    points: tuple = ()

    def published(self):
        """The proved record as the producer publishes it (owner decision 76: never the caller's own objects)."""
        from .analytic_supports import SupportIntersection
        return SupportIntersection(curves=self.curves, points=self.points)


def _record_snapshot(first, second, result):
    """The record read once, in the legacy shape only (exact tuples; no segments, coincident region or cap source)."""
    curves, points = getattr(result, "curves", None), getattr(result, "points", None)
    segments = getattr(result, "segments", ())
    coincident = getattr(result, "coincident", False)
    if (type(curves) is not tuple or type(points) is not tuple or type(segments) is not tuple or len(segments)
            or coincident is not False or getattr(result, "cap_source", None) is not None):
        raise NonparallelCylinderCertificateRefusal("record_not_bound", "record shape")
    return _Record(_require_bound(first, second, curves), _plain_points(points))


def _largest(first, second):
    """``L`` of A6: the largest stored coordinate or radius of the pair."""
    return max(abs(float(x)) for cylinder in (first, second) for x in (*cylinder.origin, cylinder.radius))


def _ulp(value):
    """``ulp(value)`` of a positive double, exact."""
    from math import ulp
    return exact(ulp(value))


def _require_bound(first, second, curves):
    """A2 (Codex high 2; owner decision 76): each curve is rebuilt from the pair's own stored supports and the
    record's own scalars (start, sweep, branch, parameterization; identity transform), and the caller's curve must be
    bit-equal to the rebuilt one in every stored field, each value of exactly the rebuilt value's type. Returns the
    rebuilt curves, which the certificate evaluates; the caller's objects are never evaluated.

    Fixes the class of the slice-2 reviews (a subclass of the curve, of a support, of a support's tuple or of a float
    may override the evaluator, ``__eq__``, ``__float__`` or ``__array__``): nothing the caller supplies is trusted
    beyond the bits of its plain scalars, and a record that is not exactly the rebuilt one refuses."""
    from .errors import GeometryError
    from .exact_curves import CylinderIntersectionCurve, _CylinderSupport
    own = (_CylinderSupport.from_surface(first), _CylinderSupport.from_surface(second))
    rebuilt = []
    for curve in curves:
        if type(curve) is not CylinderIntersectionCurve:
            raise NonparallelCylinderCertificateRefusal("record_not_bound", "curve type")
        start, sweep, branch, form = curve.start_angle, curve.sweep_angle, curve.branch, curve.parameterization
        if type(start) is not float or type(sweep) is not float or type(branch) is not int or type(form) is not str:
            raise NonparallelCylinderCertificateRefusal("record_not_bound", "fields")
        try:
            fresh = CylinderIntersectionCurve(own[0], own[1], float(start), float(sweep), int(branch), str(form))
        except GeometryError:
            raise NonparallelCylinderCertificateRefusal("record_not_bound", "not a chart of the pair") from None
        if _bits(curve) != _bits(fresh):
            raise NonparallelCylinderCertificateRefusal("record_not_bound", "not the pair's own record")
        rebuilt.append(fresh)
    return tuple(rebuilt)


def _plain_points(points):
    """The record's isolated points as exact float triples (owner decision 76: a caller's sequence or scalar type is
    not trusted); any other shape or scalar type refuses."""
    out = []
    for point in points:
        if type(point) is tuple:
            items = point
        elif type(point) is _NDARRAY and point.dtype == _F64 and point.shape == (3,):
            items = tuple(point)            # fresh float64 scalars: later writes to the array do not reach them
        else:
            raise NonparallelCylinderCertificateRefusal("record_not_bound", "points")
        if len(items) != 3 or not all(_is_float(x) for x in items):
            raise NonparallelCylinderCertificateRefusal("record_not_bound", "points")
        out.append(items)
    return tuple(out)


def _bits(value):
    """Exact-type bit image of a record value (owner decision 76): plain scalars by type and bits, exact tuples item
    by item, the two slotted record classes field by field; any other type gives a unique sentinel (never equal)."""
    from .exact_curves import CylinderIntersectionCurve, _CylinderSupport
    kind = type(value)
    if kind is float or kind is _F64:
        return (kind.__name__, float.hex(value))
    if kind is int or kind is str or kind is bool:
        return (kind.__name__, value)
    if kind is tuple:
        return ("tuple",)+tuple(_bits(item) for item in value)
    if kind is CylinderIntersectionCurve or kind is _CylinderSupport:
        return (kind.__name__,)+tuple(_bits(getattr(value, name)) for name in kind.__slots__)
    return (object(),)


def _union(spans):
    """Closed angle intervals merged where they meet or overlap (Codex r2: coverage by the union of curves)."""
    out = []
    for x, y in sorted(spans):
        if out and x <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], y))
        else:
            out.append((x, y))
    return out


#: Exact scalar types a record's transform may hold (``CylinderIntersectionCurve`` stores NumPy doubles).
_F64 = __import__("numpy").float64
_NDARRAY = __import__("numpy").ndarray


def _is_float(value):
    """Exactly a Python or NumPy double, by type identity (Codex r4: a metaclass can make a subclass compare equal)."""
    return type(value) is float or type(value) is _F64


def _overshoot_within_reach(prepared, branch, piece, limit):
    """Whether a published span may cross the empty piece ``piece`` of ``branch`` (owner decision 51, E6s3).

    Stated approximation, the commission counterpart of decision 48: the legacy record may publish across a piece
    where the exact branch leaves a cap by at most ``tolerance / 2`` (for example the mitre pair of t2b cc_cross,
    whose exact curve rises ``4.3e-17`` above the first cap ``1 + tan(beta)`` over a ``3.05e-8`` rad gap at angle 0).
    Accepted only when, over the whole piece:

    - the branch exists (the discriminant is positive at the piece's station; no fold lies inside a piece);
    - the point lies strictly inside the second window (its status is constant on the open piece: window ends are
      events), so only the cap (height) constraints may be violated;
    - an enclosure of both axial parameters over the hull of the two events' chart boxes exceeds each cap by at most
      ``tolerance / 2`` in space (``overshoot^2 |a|^2 <= limit``): every point of the exact branch over the piece is
      within ``tolerance / 2`` of both patches (the nearest patch point is the rim point on the same ruling).

    A piece across a chart boundary, an undecided sign or an enclosure that is too wide refuses (False). The
    published curve's own interior position is slice 3c."""
    verdict = prepared.verdict
    events, src = verdict.events, prepared.src
    after = piece+1
    if after >= len(events):
        if not verdict.closed_turn:
            return False
        after = 0
    (q, a), (q2, b) = events[piece].chart, events[after].chart
    if q != q2 or not a.hi < b.lo:
        return False
    station = Box((a.hi+b.lo)/2, (a.hi+b.lo)/2)
    e = Canonical(verdict.level)
    try:
        boxes = _Boxes(e, src.chart(verdict.rotation, q))
        S = _horner(e, boxes.S, station)
        nm = _horner(e, boxes.nm, station)
        if _sign(e.sub(e.mul(src.c2.r*src.c2.r*src.mm, e.mul(S, S)), e.mul(nm, nm))) <= 0:
            return False
        if src.window2 is not None:
            zs, S = _branch_z(e, src, boxes, station, branch)
            z = e.div(zs, S)
            offset = tuple(e.add(e.div(_horner(e, p, station), S), e.mul(z, x))
                           for p, x in zip(boxes.num, src.c1.a, strict=True))
            if not _in_window(e, src.c2, e.dot(offset, src.c2.w), e.dot(offset, src.c2.p1)):
                return False
    except (_Undecided, _BudgetExhausted):
        return False
    chart = src.chart(verdict.rotation, q)
    c1, c2 = src.c1, src.c2
    # The plain interval form of the axial parameters cancels (two terms of size O(1) per unit of tau): bisect the
    # hull until every part's enclosure meets the bound, within a fixed budget of parts.
    try:
        e = Canonical(verdict.level)
        boxes = _Boxes(e, chart)
        fold = _pboxes(e, src.F, chart.fold)
        work, budget = [Box(a.lo, b.hi)], _OVERSHOOT_PARTS
        while work:
            hull = work.pop()
            z, height = _axial_enclosure(e, src, boxes, fold, hull, branch)
            over1 = max(_ZERO, z.hi-c1.upper, c1.lower-z.lo)
            over2 = max(_ZERO, height.hi-c2.upper, c2.lower-height.lo)
            if over1*over1*c1.aa <= limit and over2*over2*c2.aa <= limit:
                continue
            budget -= 2
            if budget < 0:
                return False
            mid = (hull.lo+hull.hi)/2
            work += [Box(hull.lo, mid), Box(mid, hull.hi)]
    except (_Undecided, _BudgetExhausted):
        return False
    return True


def _axial_enclosure(engine, src, boxes, fold, hull, branch):
    """Enclosures ``(z, height)`` of the first and second axial parameters of the branch point over the ``tau`` box
    ``hull``: the plain interval form intersected with the mean-value form at the midpoint (the plain form cancels;
    the mean-value form needs a discriminant bounded away from zero on ``hull``, otherwise only the plain form)."""
    e = engine
    c1, c2 = src.c1, src.c2

    def axial(box, zs):
        S = _horner(e, boxes.S, box)
        z = e.div(zs, S)
        offset = tuple(e.add(e.div(_horner(e, p, box), S), e.mul(z, x)) for p, x in zip(boxes.num, c1.a, strict=True))
        return z, e.div(e.dot(offset, c2.a), src.aa2)

    z, height = axial(hull, _branch_z_taylor(e, src, boxes, fold, hull, branch))
    Q = e.neg(_horner(e, fold, hull))
    if Q.lo <= 0:
        return z, height
    mid = Box((hull.lo+hull.hi)/2, (hull.lo+hull.hi)/2)
    d = Box(hull.lo-mid.lo, hull.hi-mid.lo)
    z0, h0 = axial(mid, _branch_z_taylor(e, src, boxes, fold, mid, branch))
    # Derivatives over the hull: zs = (-b + branch 2 sqrt(aa2) sqrt(Q)) / (2 mm), z = zs / S, offset = num / S + z a1.
    root = e.sqrt(Q)
    zs = e.div(e.add(e.neg(_horner(e, boxes.b, hull)), e.mul(branch, e.mul(2, e.mul(e.sqrt(src.aa2), root)))),
               2*src.mm)
    dQ = e.neg(_horner(e, _bderiv(e, fold), hull))
    dzs = e.div(e.add(e.neg(_horner(e, _bderiv(e, boxes.b), hull)),
                      e.mul(branch, e.div(e.mul(e.sqrt(src.aa2), dQ), root))), 2*src.mm)
    S, dS = _horner(e, boxes.S, hull), _horner(e, _bderiv(e, boxes.S), hull)
    SS = e.mul(S, S)
    dz = e.div(e.sub(e.mul(dzs, S), e.mul(zs, dS)), SS)
    doffset = tuple(e.add(e.div(e.sub(e.mul(_horner(e, _bderiv(e, p), hull), S), e.mul(_horner(e, p, hull), dS)), SS),
                          e.mul(dz, x)) for p, x in zip(boxes.num, c1.a, strict=True))
    dheight = e.div(e.dot(doffset, c2.a), src.aa2)
    meet = lambda u, v: Box(max(u.lo, v.lo), min(u.hi, v.hi))
    return meet(z, e.add(z0, e.mul(dz, d))), meet(height, e.add(h0, e.mul(dheight, d)))


def _end_side_ok(prepared, branch, side, angle, found, angles, limit, published):
    """Whether a matched published end's own angle is consistent with its matched events (Codex 3b r2).

    An end at or on the curve's side of the facing event (inward) leaves the stretch from its angle to the matched
    events uncovered: owner decision 53, every exact point of it lies within ``tolerance / 2`` of the record's own
    points (:func:`_stretch_in_reach`; square/sine anchors included: near a fold the branch moves like the square root
    of the angle, so an angular stretch says nothing in space). An end outward of it (``lo`` before, ``hi`` after) makes the curve cover the stretch from its angle
    to the event too: it must not reach past the next event (that piece would escape every check), and the stretch
    must lie on a piece material on the branch, or past a simple fold of the branch (the branch does not exist
    there: the fold's other side carries the covered material piece), or within reach in space."""
    events = prepared.verdict.events
    n = len(events)
    if side == "lo":
        facing, outer = found[-1], found[0]
        if not angle < angles[facing].lo:
            # Codex 3b r3: an end inward of its facing event leaves the stretch between them uncovered; it must lie
            # within reach in space (as an omission, decision 48).
            return _end_stretch_in_reach(prepared, branch, angle, found, published, limit)
        outside, piece = outer == 0, outer-1
        if not outside and not angles[outer-1].hi < angle:
            return False
    else:
        facing, outer = found[0], found[-1]
        if not angle > angles[facing].hi:
            return _end_stretch_in_reach(prepared, branch, angle, found, published, limit)
        outside, piece = outer+1 >= len(angles), outer
        if not outside and not angle < angles[outer+1].lo:
            return False
    if not outside and prepared.verdict.material[piece % len(prepared.verdict.material)][branch]:
        return True                                     # the stretch lies on material of the branch
    if not outside and any("fold" in events[i % n].tags.get(branch, ()) and not events[i % n].node for i in found):
        return True
    return _end_within_reach(prepared, branch, angle, found, limit)


def _end_within_reach(prepared, branch, angle, found, limit):
    """Whether the branch arc from a published end's angle to every matched event (``found``; ``n`` is the stored
    start after a closed turn) lies within reach: the directed stretch (A2), enclosure diameter <= ``sqrt(limit)``."""
    parts = _end_parts(prepared, angle, found)
    return parts is not None and _parts_diameter_within(prepared, branch, parts, limit)


def _parts_diameter_within(prepared, branch, parts, limit):
    """Whether the branch points over the chart parts ``[(q, tau box), ...]`` have one enclosure (the union of the
    parts' enclosures) of diameter at most ``sqrt(limit)``."""
    union = None
    for q, hull in parts:
        point = _hull_enclosure(prepared, branch, q, hull, limit)
        if point is None:
            return False
        union = point if union is None else tuple(Box(min(u.lo, v.lo), max(u.hi, v.hi)) for u, v in zip(union, point))
    return union is not None and sum((side.hi-side.lo)**2 for side in union) <= limit


def _hull_enclosure(prepared, branch, q, hull, limit):
    """Enclosure (three Boxes) of the branch points over the ``tau`` box ``hull`` of chart ``q`` at the first level
    whose diameter is at most ``sqrt(limit)``, else None (the discriminant is clipped at zero: real branch points are
    enclosed; an empty branch gives None). A fresh engine per call (Codex 3b r1: a cached engine's budget is spent
    by repeated calls); higher levels are tried when the enclosure is too wide (near a fold or node the square root
    amplifies the interval error)."""
    src = prepared.src
    chart = src.chart(prepared.verdict.rotation, q)
    for level in range(prepared.verdict.level, L_MAX+1):
        e = Canonical(level)
        try:
            boxes = _Boxes(e, chart)
            zs = _branch_z_taylor(e, src, boxes, _pboxes(e, src.F, chart.fold), hull, branch)
            point = _point(e, src, boxes, hull, zs)
        except (_Undecided, _BudgetExhausted):
            continue
        if sum((side.hi-side.lo)**2 for side in point) <= limit:
            return point
    return None


#: Most chart quarters one directed stretch may cross (A2): more than a turn is never one stretch of a window.
_MAX_PARTS = 5


def _event_lift(prepared, index):
    """``(k, tau box)`` of event ``index`` (``index >= n``: the same event one turn on, the closing cut of a closed
    turn): the unwrapped chart index decided from the event's exact angle enclosure, else :class:`_Undecided`."""
    verdict = prepared.verdict
    n = len(verdict.events)
    event = verdict.events[index % n]
    q, box = event.chart
    e = Canonical(verdict.level)
    quotient = e.div(e.sub(event.angle, _theta0(e, verdict.rotation)), e.div(e.pi(), 2))
    k = floor(quotient.lo)
    if floor(quotient.hi) != k or k % 4 != q:
        raise _Undecided("event chart index")
    return k+4*(index // n), box


def _parts(lifted):
    """Chart parts ``[(q, tau box), ...]`` of the directed stretch spanned by the lifted positions ``[(k, tau box),
    ...]`` (from the lowest to the highest, split at chart boundaries), or None when it crosses more than
    ``_MAX_PARTS`` charts."""
    lo = min((k, box.lo) for k, box in lifted)
    hi = max((k, box.hi) for k, box in lifted)
    if hi[0]-lo[0] >= _MAX_PARTS:
        return None
    return [(k % 4, Box(lo[1] if k == lo[0] else _ZERO, hi[1] if k == hi[0] else _ONE))
            for k in range(lo[0], hi[0]+1)]


def _end_parts(prepared, angle, found):
    """Chart parts of the directed stretch from a published end's angle to its matched events, or None."""
    e = Canonical(prepared.verdict.level)
    try:
        lifted = [_lift(e, prepared.verdict.rotation, angle)]+[_event_lift(prepared, i) for i in found]
    except (_Undecided, _ChartBoundary, _BudgetExhausted):
        return None
    return _parts(lifted)


class _Published:
    """The record's own points (owner decision 53): published isolated points and curve points at single binary64
    parameters, each the evaluator's own scalar output as :func:`r4_published_span.cylinder_published_range` gives it.
    Candidate parameters are found in floats (a batch evaluation on a grid dense toward both ends, where square and
    sine charts move like the square root of the parameter); only the exact distance check decides."""

    def __init__(self, result):
        self.curves = tuple(result.curves)
        self.points = [tuple(Box(exact(float(v)), exact(float(v))) for v in point) for point in result.points]
        self.ends = None
        self.grids = None

    def _end_points(self):
        if self.ends is None:
            self.ends = [box for index in range(len(self.curves)) for t in (0., 1.)
                         if (box := self._at(index, t)) is not None]
        return self.ends

    def _at(self, index, t):
        from .r4_published_span import cylinder_published_range
        try:
            boxes = cylinder_published_range(Canonical(1), self.curves[index], Box(exact(t), exact(t)))
        except (_BudgetExhausted, ArithmeticError, ValueError):
            return None
        return None if boxes is None else tuple(boxes)

    def _grid(self):
        import numpy as np
        if self.grids is None:
            near = np.exp2(-np.arange(1, 60*_GRID_STEPS)/_GRID_STEPS)
            ts = np.unique(np.concatenate([near, 1-near, np.linspace(0., 1., _GRID_UNIFORM+1)]))
            self.grids = []
            for index, curve in enumerate(self.curves):
                try:
                    with np.errstate(all="ignore"):
                        xyz = np.asarray(curve.evaluate(ts), dtype=float)
                except (ValueError, ArithmeticError):
                    xyz = np.full((len(ts), 3), np.nan)
                    for k, t in enumerate(ts):
                        try:
                            xyz[k] = curve.evaluate(float(t))
                        except (ValueError, ArithmeticError):
                            pass
                self.grids.append((index, ts, xyz))
        return self.grids

    def covers(self, box, limit):
        """Whether one published point lies within ``sqrt(limit)`` of every point of the 3D ``box`` (decided exactly)."""
        if any(_far_squared(p, box) <= limit for p in self.points+self._end_points()):
            return True
        import numpy as np
        centre = np.array([float((side.lo+side.hi)/2) for side in box])
        best = []
        for index, ts, xyz in self._grid():
            with np.errstate(all="ignore"):
                distance = np.linalg.norm(xyz-centre, axis=1)
            if np.isfinite(distance).any():
                k = int(np.nanargmin(distance))
                best.append((float(distance[k]), index, k))
        for _, index, k in sorted(best)[:2]:
            for t in self._candidates(index, k, centre):
                point = self._at(index, t)
                if point is not None and _far_squared(point, box) <= limit:
                    return True
        return False

    def _candidates(self, index, k, centre):
        """The grid parameter nearest ``centre`` and its secant projection toward each grid neighbour (square and sine
        charts are close to linear in the parameter near their anchors), with one ulp either side."""
        import math

        import numpy as np
        _, ts, xyz = self.grids[index]
        out = [float(ts[k])]
        for j in (k-1, k+1):
            if 0 <= j < len(ts) and np.isfinite(xyz[j]).all() and np.isfinite(xyz[k]).all():
                step = xyz[j]-xyz[k]
                norm = float(step @ step)
                if norm > 0:
                    ratio = min(max(float((centre-xyz[k]) @ step)/norm, 0.), 1.)
                    t = float(ts[k]+ratio*(ts[j]-ts[k]))
                    out += [t, math.nextafter(t, 0.), math.nextafter(t, 1.)]
        return [t for t in out if 0. <= t <= 1.]


#: Candidate grid of :class:`_Published`: steps per halving toward each end, uniform parts.
_GRID_STEPS = 32
_GRID_UNIFORM = 1024
#: Parts a stretch's chart hull is bisected into by :func:`_stretch_in_reach` (decision 53) before it refuses.
_STRETCH_PARTS = 4096
#: A part narrower than this (in ``tau``) is enclosed at higher levels instead of bisected.
_NARROW = Fraction(1, 2**120)


def _far_squared(point, box):
    """Exact upper bound of the squared distance between two 3D boxes (every pair of their points)."""
    total = Fraction(0)
    for p, side in zip(point, box, strict=True):
        far = max(abs(p.hi-side.lo), abs(side.hi-p.lo))
        total += far*far
    return total


def _stretch_in_reach(prepared, branch, q, hull, published, limit):
    """Owner decision 53 (E6s3 3c): every point of the exact branch over the ``tau`` box ``hull`` of chart ``q`` lies
    within ``tolerance / 2`` (``limit`` is its square) of one point the record publishes (:class:`_Published`).

    The hull is bisected (at most ``_STRETCH_PARTS`` parts) until each part's branch enclosure is within reach of one
    published point; a part where the branch provably does not exist (discriminant below zero) holds no point. This
    replaces the angular allowances of decision 48 and the inward-end checks, which each spent ``tolerance / 2`` on
    top of an end's own match and so could add up (Codex 3b r4)."""
    src = prepared.src
    chart = src.chart(prepared.verdict.rotation, q)
    forms = {}
    work, budget = [hull], _STRETCH_PARTS
    while work:
        box = work.pop()
        enclosure = _branch_enclosure(prepared, chart, box, branch, forms)
        if enclosure == _NO_BRANCH or (enclosure is not None and published.covers(enclosure, limit)):
            continue
        if box.hi-box.lo < _NARROW:
            # A (near) point part: its width is interval error, not the branch's extent; enclose at higher levels.
            if any(item == _NO_BRANCH or (item is not None and published.covers(item, limit))
                   for item in (_branch_enclosure(prepared, chart, box, branch, forms, level)
                                for level in range(prepared.verdict.level+1, L_MAX+1))):
                continue
            return False
        budget -= 2
        if budget < 0:
            return False
        mid = (box.lo+box.hi)/2
        work += [Box(mid, box.hi), Box(box.lo, mid)]
    return True


_NO_BRANCH = "no_branch"


def _branch_enclosure(prepared, chart, box, branch, forms, level=None):
    """Enclosure (three Boxes) of the branch points over a ``tau`` box at the verdict's level (or the first higher
    level that encloses it; only ``level`` when given), ``_NO_BRANCH`` when the discriminant is below zero on all of
    it, None when not enclosed."""
    src = prepared.src
    for level in (range(prepared.verdict.level, L_MAX+1) if level is None else (level,)):
        try:
            if level not in forms:
                e = Canonical(level)
                forms[level] = (e, _Boxes(e, chart), _pboxes(e, src.F, chart.fold))
            e, boxes, fold = forms[level]
            zs = _branch_z_taylor(e, src, boxes, fold, box, branch)
            return _point(e, src, boxes, box, zs)
        except _Undecided as error:
            if str(error) == "no branch":
                return _NO_BRANCH
        except _BudgetExhausted:
            pass
    return None


def _run_in_reach(prepared, branch, first, last, published, limit):
    """Decision 53 for the stretch between events ``first`` and ``last`` (``last >= n``: past the closing cut of a
    closed turn), split at chart boundaries (A2)."""
    parts = _run_parts(prepared, first, last)
    return parts is not None and all(_stretch_in_reach(prepared, branch, q, hull, published, limit)
                                     for q, hull in parts)


def _run_parts(prepared, first, last):
    """Chart parts of the directed stretch from event ``first`` to event ``last``, or None."""
    if last < first or last-first > len(prepared.verdict.events):
        return None
    try:
        return _parts([_event_lift(prepared, first), _event_lift(prepared, last)])
    except (_Undecided, _BudgetExhausted):
        return None


def _end_stretch_in_reach(prepared, branch, angle, found, published, limit):
    """Decision 53 for the directed stretch from a published end's angle to its matched events (``found``)."""
    parts = _end_parts(prepared, angle, found)
    return parts is not None and all(_stretch_in_reach(prepared, branch, q, hull, published, limit)
                                     for q, hull in parts)


def _arc_in_reach(prepared, branch, x, y, published, limit):
    """Decision 53 for the branch arc between the first-cylinder angles ``x`` and ``y`` (either order): a seam gap."""
    e = Canonical(prepared.verdict.level)
    try:
        parts = _parts([_lift(e, prepared.verdict.rotation, angle) for angle in (x, y)])
    except (_Undecided, _ChartBoundary, _BudgetExhausted):
        return False
    return parts is not None and all(_stretch_in_reach(prepared, branch, q, hull, published, limit)
                                     for q, hull in parts)


def _branch_z_taylor(engine, src, boxes, fold, hull, branch):
    """Enclosure of ``z S`` on a branch over a narrow ``tau`` box, with the discriminant ``q = -fold`` enclosed by its
    second-order Taylor form at the midpoint (the plain form cancels: ``r2^2 mm S^2`` and ``nm^2`` are each O(1));
    ``q`` is clipped at zero (real branch points only)."""
    e = engine
    mid = Box((hull.lo+hull.hi)/2, (hull.lo+hull.hi)/2)
    d = Box(hull.lo-mid.lo, hull.hi-mid.lo)
    d1 = _bderiv(e, fold)
    taylor = e.add(e.add(_horner(e, fold, mid), e.mul(_horner(e, d1, mid), d)),
                   e.mul(e.mul(_horner(e, _bderiv(e, d1), hull), e.mul(d, d)), Fraction(1, 2)))
    plain = _horner(e, fold, hull)
    upper, lower = min(-taylor.lo, -plain.lo), max(-taylor.hi, -plain.hi)      # q = -fold, both forms enclose it
    if upper < 0:
        raise _Undecided("no branch")
    root = e.mul(2, e.mul(e.sqrt(src.aa2), e.sqrt(Box(max(lower, _ZERO), upper))))
    b = _horner(e, boxes.b, hull)
    return e.div(e.add(e.neg(b), e.mul(branch, root)), 2*src.mm)


def _locate(point, angle, candidates, limit, angles, pieces):
    """Position of a curve end: ``(matched event indices, 0, 0)``, or ``(piece, 1, angle)`` strictly inside a piece."""
    found = sorted(set(_matches(point, candidates, limit)))
    if found:
        return tuple(found), 0, Fraction(0)
    for k in range(pieces):
        if angles[k].hi < angle < angles[k+1].lo:
            return k, 1, angle
    raise NonparallelCylinderCertificateRefusal("cut_not_inside_a_piece")


def _cluster(found, material, branch, omissible):
    """Matched events of one curve end: consecutive events whose inner pieces are empty on the branch, or material
    only on runs wholly within reach (``omissible``, decision 48).

    Distinct exact features within reach of one published end (for example a fold and a second-window end at the
    stored ``fl(pi / 2)``, apart by ``1e-16``) are one cut of the published record when the whole stretch between
    them on its branch, material or not, lies within reach (``omissible``): then no material is omitted and no
    published point leaves the patches beyond the reach, whichever side of the stretch the curve takes (Codex 3b r1:
    an empty inner piece may rise far out of a patch). Otherwise the features are not separated (decision 42) and
    refuse."""
    if any(b-a != 1 for a, b in zip(found, found[1:])) or (len(found) > 1 and not omissible(found[0], found[-1])):
        raise NonparallelCylinderCertificateRefusal("features_not_separated", f"events {list(found)}")
    return found


def _joint(previous, following, material, branch, omissible, arc_ok):
    """Check the stretch between one span's end and the next span's start (or a window end); a run of material
    pieces between two matched events may be left uncovered only when ``omissible`` (decision 48)."""
    if previous == following:
        return
    if previous[1] == following[1] == 1 and previous[0] == following[0]:
        seam = _SEAM_ULPS*_EPS*max(1, abs(previous[2]), abs(following[2]))
        # Codex 3b r1: the ulp seam (coordinator row E6 Q2) must also be small in space: the branch arc over the
        # gap (or overlap) lies within reach.
        if abs(previous[2]-following[2]) <= seam and arc_ok(previous[2], following[2]):
            return
        raise NonparallelCylinderCertificateRefusal("seam", f"branch {branch}")
    if previous > following:
        raise NonparallelCylinderCertificateRefusal("curves_overlap", f"branch {branch}")
    if previous[1] or following[1]:
        raise NonparallelCylinderCertificateRefusal("material_not_covered", f"branch {branch}")
    k = previous[0]
    while k < following[0]:
        if not material[k][branch]:
            k += 1
            continue
        end = k
        while end < following[0] and material[end][branch]:
            end += 1
        if not omissible(k, end):
            raise NonparallelCylinderCertificateRefusal("material_not_covered", f"branch {branch}")
        k = end


def _isolated(prepared, published, limit):
    """Published points <-> exact isolated contacts, one to one within reach."""
    # The verdict proved each isolated contact a point of its branch (membership), so it exists.
    exact_points = [(k, prepared.points[i][branch], False) for k, (i, branch) in enumerate(prepared.verdict.isolated)]
    if any(box is None for _, box, _ in exact_points):
        raise NonparallelCylinderCertificateRefusal("isolated_contact_point")
    if len(published) != len(exact_points):
        raise NonparallelCylinderCertificateRefusal(
            "isolated_correspondence", f"published {len(published)}, exact {len(exact_points)}")
    used = set()
    for point in published:
        found = _matches(point, exact_points, limit)
        if len(found) != 1 or found[0] in used:
            raise NonparallelCylinderCertificateRefusal("isolated_correspondence")
        used.add(found[0])
