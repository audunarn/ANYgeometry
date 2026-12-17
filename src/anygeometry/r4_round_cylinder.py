"""Exact round support of a stored Cylinder for the E6 legacy certificates (owner decision 2026-12-09, option B).

The axis line ``o + h a`` and the radius ``r`` are the stored doubles read exactly. The stored frame only fixes the
angle origin and orientation: ``p1 = e1 - (e1.a / a.a) a`` and ``w = a x p1`` give

    X(t, h) = o + h a + r (cos t p1 / |p1| + sin t w / |w|),   t in [start, start + sweep],  h in [0, height].

The stored frame's deviation from orthonormal is proved, not assumed (:func:`certified_support_patch_frame`: unit
lengths and orthogonality within seven unit roundoffs, the stored transverse direction agreeing with ``a x e1``),
so records built with the stored frame differ from ``X`` by a publication error that the callers' positional
bounds absorb.
"""
from __future__ import annotations

from fractions import Fraction
import math

from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, _NotEvaluable, exact, exact_cross, exact_dot, exact_vector
from .r4_angular_patch import certified_support_patch_frame
from .r4_support_events import R4SupportRefusal


_TAU = 2*math.pi


class RoundCylinderRefusal(R4SupportRefusal):
    """An E6 legacy record could not be certified against the exact round supports."""

    subject = "round cylinder support certificate"

    def __init__(self, reason, detail=""):
        self.reason, self.detail = reason, detail
        #: The defect lies within the rounding of a window end's angle (see ``r4_unproved_answer``).
        self.rounding_only = False
        #: With ``rounding_only``: the angle rounding allowance the defect lies within, in radians (exact rational).
        self.rounding_angle = None
        super().__init__(f"{self.subject} refused: {reason}" + (f" ({detail})" if detail else ""))


class _Undecided(Exception):
    """Not decided at this canonical level."""


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


class RoundCylinder:
    """Exact round support of a stored Cylinder (axis line, radius; the frame fixes only the angle origin)."""

    def __init__(self, cylinder):
        try:
            certified_support_patch_frame(cylinder)
        except Exception as error:      # AngularPatchRefusal and malformed frames
            raise RoundCylinderRefusal("uncertified_stored_frame", str(error)) from None
        self.o = exact_vector(cylinder.origin)
        self.a = exact_vector(cylinder.axis)
        self.aa = exact_dot(self.a, self.a)
        e1 = exact_vector(cylinder.radial_direction)
        self.p1 = tuple(x-exact_dot(e1, self.a)/self.aa*y for x, y in zip(e1, self.a, strict=True))
        self.pp = exact_dot(self.p1, self.p1)
        if not self.aa or not self.pp:
            raise RoundCylinderRefusal("degenerate_stored_frame")
        self.w = exact_cross(self.a, self.p1)
        self.r = exact(cylinder.radius)
        if self.r <= 0:
            raise RoundCylinderRefusal("nonpositive_radius")
        self.start, self.sweep = exact(cylinder.start_angle), exact(cylinder.sweep_angle)
        if not self.sweep:
            raise RoundCylinderRefusal("zero_angular_span")
        self.lower, self.upper = sorted((Fraction(0), exact(cylinder.height)))
        self.height = exact(cylinder.height)
        # R4 full-turn convention (periodic lift P = 2 pi / |sweep|, as in A5 and the seam modules): a stored sweep of
        # exactly fl(2 pi) is the CLOSED turn, the whole circle; owner decision A (window ends read exactly) concerns
        # the end points of partial sweeps only.
        self.closed = abs(self.sweep) == exact(_TAU)

    def window(self, engine):
        """``(lower, upper)`` angle bounds of the window: rationals for a partial sweep; for a closed turn the stored
        start (rational) and ``start +- 2 pi`` (a box)."""
        if not self.closed:
            return tuple(sorted((self.start, self.start+self.sweep)))
        tau = engine.mul(engine.pi(), 2)
        if self.sweep > 0:
            return self.start, engine.add(self.start, tau)
        return engine.sub(self.start, tau), self.start

    def harmonic(self, n):
        """``(rho^2, y, x)`` of ``n . (X - o - h a) = rho cos(t - phi)``: ``phi = atan2(y, x |a|)`` (x, y rational)."""
        x, y = exact_dot(n, self.p1), exact_dot(n, self.w)
        return self.r*self.r*(x*x/self.pp+y*y/(self.aa*self.pp)), y, x

    def point(self, engine, angle, h):
        sine, cosine = _sincos(engine, angle)
        s1 = engine.sqrt(self.pp)
        s2 = engine.sqrt(self.aa*self.pp)
        cu, sv = engine.div(engine.mul(self.r, cosine), s1), engine.div(engine.mul(self.r, sine), s2)
        return tuple(engine.add(engine.add(o, engine.mul(h, a)), engine.add(engine.mul(cu, p), engine.mul(sv, q)))
                     for o, a, p, q in zip(self.o, self.a, self.p1, self.w, strict=True))

    def parameter(self, box):
        """Normalised window parameter box of an angle box."""
        lo, hi = sorted(((box.lo-self.start)/self.sweep, (box.hi-self.start)/self.sweep))
        return Box(lo, hi)


def _sincos(engine, angle):
    """``(sin, cos)``; a box on an odd multiple of pi/4 (ambiguous reduction at every level) via the half angle."""
    try:
        return engine.sincos(angle)
    except _BudgetExhausted:
        sine, cosine = engine.sincos(engine.div(angle, 2))
        return (engine.mul(2, engine.mul(sine, cosine)),
                engine.sub(engine.mul(cosine, cosine), engine.mul(sine, sine)))


def _atan2(engine, y, x):
    """An enclosure of atan2(y, x) MODULO 2 pi (callers enumerate period lifts): the principal value, or across the
    negative x axis a continuous lift around +pi (through the opposite vector)."""
    try:
        return engine.atan2(y, x)
    except _NotEvaluable:
        y, x = engine.box(y), engine.box(x)
        if x.hi < 0:
            return engine.add(engine.atan2(engine.neg(y), engine.neg(x)), engine.pi())
        raise


def distance_squared(published, enclosure):
    """Upper bound of the squared distance from a published float point to every point of an exact enclosure."""
    return sum(max(abs(exact(v)-box.lo), abs(exact(v)-box.hi))**2
               for v, box in zip(published, enclosure, strict=True))


def levels(attempt, refusal):
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            return attempt(engine)
        except (_Undecided, _BudgetExhausted):
            continue
    raise refusal
