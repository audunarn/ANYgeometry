"""Certified corner witness of an undecidable cylinder fold contact (K6; owner 2026-12-04: "make it certified first").

Every decision below is taken on exact rationals (the stored doubles) or on outward-rounded ``Fraction``
intervals (:class:`anygeometry.exact_predicates.Canonical`); no float is compared. Whatever is not proven
returns ``None`` and the caller refuses exactly as main (``UNDECIDABLE_CONTACT``).

Claim
-----
Input: two faces F1, F2 (``MaterialDomain`` on ``Cylinder`` supports S1, S2 whose boundary paths are
``LinePath`` / ``EllipticArc`` records), a contact point P, a radius R > 0 (the K6 reach ball) and the tolerance
t. A returned :class:`CornerContactCertificate` proves

    (C1)  F1 n F2 n B(P, R)  is contained in  B(P, delta0),  delta0 <= t;
    (C2)  x1 in F1, x2 in F2, both in B(P, R), |x1 - x2| <= t   imply   |xi - P| <= delta_t.

C1 and C2 are proven for the exact MODEL of the faces below. They only bound WHERE the faces can meet inside the
ball; they do not assert that they meet (two concentric cylinders a ULP apart pass, vacuously), nor that the
pair has no trace there: a trace may exist, but every point of it lies within delta0 (exact meeting) or delta_t
(meeting within the tolerance) of P, e.g. a generator segment of length 2^-42 shared by opposed wedges. So
whatever the undecidable fold of S1 n S2 is, no intersection branch of the supports (stored, double-contact or
exact) carries a trace of the pair inside the ball farther than delta_t from P.

Admitted class (everything else refuses exactly as main)
--------------------------------------------------------
* Both supports are ``Cylinder`` records inside main's own T2-0 junction-rule domain for every loop
  (``MaterialDomain._junction_rule_applies``: finite orthonormal frame, 2^-64 <= |sweep| <= 2 pi, seam-free
  loops keeping main's cut margin, the loop's float scale within the tolerance); the chart frame is also checked
  orthonormal to 2^-40 here, |start| <= 64 and 0 < |sweep| <= the stored 2 pi.
* Main's chart cut (start + sweep/2 + pi) lies at least asin(1/16) beyond the half cylinder around P.
* Boundary records are ``LinePath`` / ``EllipticArc``; every loop lies in the open half cylinder around P.
* No stored junction except the corner, no horizontal line and no height extremum of an arc lies at a height
  a ray from the ball can have (|h - h(P)| <= R3 + t); the corner gap is within main's float band
  (128 eps times the loop's scale).
* Steps (1)-(6) below hold, in particular the corner is the unique junction within t of P and the wedge gap
  passes the mitre gate.
Step 0 (``_main_rays_are_the_model``) is a set of conservative GUARDS kept from the fold branch (S1, R4 design
rev. 3, 3.2): each only refuses more. Nothing is claimed or inferred about main's float membership rule; the
claims C1/C2 are about the exact model below and nothing else.

S1 additions (``corner_witness``, ``far_behind_half_cylinder``; each only refuses more): the emitted point is a
stored ``LinePath`` end at the corner, the four corner ends are pairwise within the tolerance, and
delta_t + |C - P| <= 4 t, delta_t <= R / 16. Two tolerances are separate arguments: the corner-selection
tolerance (``tolerance``, also every guard) and the C2 separation tolerance (``separation_tolerance``); S1 passes
the pair tolerance for both.

Model of a face (what the proof is about)
-----------------------------------------
A boundary record is evaluated exactly: a ``LinePath`` is the rational segment of its stored ends, an
``EllipticArc`` is ``C + U cos th + V sin th`` on the exact parameter interval ``[th0, th0 + dth]`` of its
stored doubles. A loop is closed by the straight segments joining the end of each path to the start of the
next (stored gaps). The face boundary on S_i is the radial projection pi_i of the loops onto S_i (main's chart
reads a point by its azimuth and axial height, i.e. by pi_i), and membership is main's rule
(``contains_loop``): nonzero winding number of the outer loop and zero winding of every hole; no loop
simplicity is assumed. The winding is taken in the gnomonic chart G(x) = ((x - o).t0 / (x - o).n0, (x - o).a)
of the open half cylinder (x - o).n0 > 0 around P (n0 the projection of P - o normal to the axis, t0 = a x n0):
G is an orientation-preserving homeomorphism of that half cylinder onto the plane and G(pi_i(x)) = G(x).
Main's own chart is continuous there only away from its cut at azimuth start + sweep/2 + pi
(``_angle_on_sweep``): the cut is certified at least asin(1/16) beyond the half cylinder, so both charts agree
on every loop and probe. Faces whose loops leave the half cylinder, supports whose chart frame is not finite and
orthonormal (to 2^-40) or whose chart angles are not finite and moderate, are refused.

Proof
-----
Notation: n = projection of P - o1 normal to a1 (S1 the first support in the canonical order of
``undecidable_contact``), nh = n / |n|, T the plane normal to nh with orthonormal frame f1 = a1 / |a1|,
f2 = nh x f1; y(x) = the T-coordinates of x - P, rho(x) = |y(x)|, phi(x) its angle.

(1) Graph lemma (replaces "the supports are tangent at P"; tangency is not assumed, only measured).
    For S_i put m = proj_i(nh), mu = nh.ah_i, w0 = proj_i(P - o_i), u0 = w0.m/|m|, w_perp = |w0 - u0 m/|m||.
    A line Y + s nh (Y = P + y, |y| <= rho) meets S_i where (u + s|m|)^2 + |w'|^2 = r^2 (u, w' the parts of
    proj_i(Y - o_i) along and across m) with |u - u0| <= |mu| rho / |m| and |w'| <= w_perp + rho. If w_perp + R < r and u0 - |mu| R/|m| > R |m| it
    has exactly one root with |s| < R, continuous in y, and
        |s| <= H0(rho) = ((w_perp + rho)^2 / r + |r - u0| + |mu| rho / |m|) / |m|;
    we require H0(R) < R. Hence with N = {rho < R, |(x - P).nh| < R}: B(P, R) is inside N, S_i n N is the
    graph of a continuous function over the disc rho < R (a disc), and lies in B(P, R3_i),
    R3_i = sqrt(R^2 + H0(R)^2).
(2) Corner uniqueness. Every boundary path except two is certified farther than R3_i + eta from P (eta its
    certified radial residual, an upper bound of |pi_i(x) - x|; lines: exact quadratic of the squared axis
    distance, ellipses: the trigonometric-polynomial bound of ``_ellipse_cylinder_residual`` in exact
    arithmetic); every stored gap except one likewise (exact distance to the segment joining its end boxes'
    lower corners, less the box diagonals, against that segment's exact residual). The remaining gap joins the
    end E_in of the incoming
    path to the start E_out of the outgoing path, both within t of P (e0 = their largest certified distance).
    So inside N the boundary of F_i is the projection of the two corner paths near the corner plus the
    corner gap (within 2 e0 + zeta of P, zeta = |dist(P, axis_i) - r_i|).
(3) Band lemma (curvature deviation). A corner path, by arclength s from its corner end E with unit tangent
    d there and curvature at most kappa (0 for lines; sigma_max / sigma_min^2 for an ellipse, the singular
    values of [U V] from the exact Gram matrix), satisfies |c(s) - E - s d| <= kappa s^2 / 2. Ellipses are
    split at dth_1 = 3 (R3 + e0 + eta) / sigma_min: the far part is certified beyond R3 + eta (2) and the near
    part has s <= s1 = sigma_max dth_1; lines are near over their whole length. So a boundary point of the
    near part has y = s P(d) + err, |err| <= e_c + kappa s^2 / 2, e_c = 2 e0 + eta + zeta (+ 2^-200). With
    rho0 = 256 max e_c, every such point with rho > rho0 has s >= s_lo = (rho0 - e_c) / (|Pd| + kappa s1 / 2)
    and its angle phi lies within eps = asin(x) <= x / sqrt(1 - x^2) of phi(Pd),
    x = e_c / (s_lo |Pd|) + kappa s1 / (2 |Pd|) < 1. Together with (2): the boundary of F_i inside N with
    rho > rho0 lies in two angular bands [phi_in +- eps_in], [phi_out +- eps_out].
(4) Convexity and interior side. The rays' counter-clockwise sweep is certified below pi on one side (else
    refused: straight or undecided corner) and both bands leave a non-empty open sector on each side. The
    open sectors Q_conv and Q_reflex (rho in (rho0, R), outside the bands) are graphs over planar annular
    sectors, hence connected, and miss the boundary, so membership is constant on each. A rational probe p in
    each (its projection pi_i(p) certified inside the sector, |pi_i(p) - p| = |dist(p, axis_i) - r_i|) is
    classified by its exact winding numbers (signed ray crossings: rational with lines; for ellipses at the two
    certified roots of a + b cos th + c sin th = h, transversal since the discriminant is exactly positive, with
    the slope sign of each root times the arc's direction; a gap that may meet the ray, any root on a path end,
    a probe on the ray or an undecided comparison refuses that ray). Required:
    Q_conv inside, Q_reflex outside. So F_i n N n {rho > rho0} lies in the widened convex wedge
    W_i = [start_i - eps_s, start_i + width_i + eps_e].
(5) Separation. The two widened wedges are certified disjoint on the circle (the modular gaps g12, g21 sum
    with both widths to 2 pi, not 4 pi) with gap g = min(g12, g21) and sin(min(g, pi/2)) >= 1/16 (the mitre
    conditioning gate of ``_MITRE_CONDITION_LIMIT``).
(6) Conclusion. x in F1 n F2 n B(P, R) has rho(x) <= rho0 (else its angle is in both wedges), so by (1)
    |x - P| <= delta0 = rho0 + max_i H0_i(rho0); delta0 <= t is required (C1). For (C2), two points in
    sectors g apart at planar radii rho1 >= rho2 are at least rho1 sin(min(g, pi/2)) apart, so both planar
    radii are at most rho_t = max(t / sin g', rho0 + t) and delta_t = rho_t + max_i H0_i(rho_t).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
import math

from .arrangement_geometry import LinePath
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import L_MAX, Box, Canonical, _BudgetExhausted
from .surfaces import Cylinder

#: rho0 = _INNER_FACTOR * e_c: the inner disc absorbing the corner's own float scatter.
_INNER_FACTOR = 256
#: The mitre conditioning gate (sin of the wedge gap at least 1/16, about 3.6 degrees).
_GAP_SINE = Q(1, 16)
#: Interval evaluations per subdivided curve test; exhausting it refuses.
_SUBDIVISION_BUDGET = 4096
_RENEW_OPERATIONS = 100_000


@dataclass(frozen=True)
class CornerContactCertificate:
    """A proven corner contact (claims C1, C2 of the module docstring); all values are exact bounds."""
    radius: Q                 # R, the ball radius
    gap: Q                    # lower bound of the angular gap between the widened wedges (radians)
    inner_radius: Q           # rho0
    meet_radius: Q            # delta0 >= every point of F1 n F2 n B(P, R)
    tolerance_meet_radius: Q  # delta_t of claim C2
    graph_height: Q           # max_i H0_i(R): the supports' separation from the common tangent plane in the ball
    # Per face in the canonical order: the widened wedge W_i of step 4 as exact enclosures
    # (start_lo, start_hi, width_lo, width_hi), angles in the frame of the proof (f1, f2 at P). Reported for the
    # independent oracle; nothing in this module reads them back.
    wedges: tuple = ()


@dataclass(frozen=True)
class CornerWitness:
    """S1 (R4 design rev. 3, section 3.2): a certified corner contact with the point the pair return emits.

    ``corner`` is three stored doubles: the stored end of the incoming corner ``LinePath`` (or the stored start of
    the outgoing one) of the canonically first face that has one; ``corner_error`` >= |corner - P| exactly;
    ``certificate.tolerance_meet_radius + corner_error <= 4 t`` and ``tolerance_meet_radius <= R / 16`` hold, and
    the four corner-junction ends of both faces are pairwise within the corner-selection tolerance."""
    certificate: CornerContactCertificate
    corner: tuple
    corner_error: Q
    source: tuple             # (face_id, loop index, path index, "end" | "start") of the emitted stored point


class _Refuse(Exception):
    """Not proven: the caller refuses as main."""


def _q(value) -> Q:
    value = float(value)
    if not math.isfinite(value):
        raise _Refuse("non-finite input")
    return Q(*value.as_integer_ratio())


def _qv(values):
    return tuple(_q(value) for value in values)


class _Arith:
    """Outward-rounded interval arithmetic (Canonical level 0), renewed before the operation budget runs out."""

    def __init__(self):
        self.e = Canonical(0)
        self.fine = Canonical(L_MAX)

    def renew(self):
        if self.e.operations > _RENEW_OPERATIONS:
            self.e = Canonical(0)

    def b(self, x):
        return x if isinstance(x, Box) else self.e.box(x)

    def add(self, x, y):
        return self.e.add(x, y)

    def sub(self, x, y):
        return self.e.sub(x, y)

    def mul(self, x, y):
        return self.e.mul(x, y)

    def div(self, x, y):
        return self.e.div(x, y)

    def sqrt(self, x):
        return self.e.sqrt(x)

    def neg(self, x):
        return self.e.neg(self.b(x))

    def dot(self, u, v):
        total = self.b(0)
        for x, y in zip(u, v, strict=True):
            total = self.add(total, self.mul(x, y))
        return total

    def vsub(self, u, v):
        return tuple(self.sub(x, y) for x, y in zip(u, v, strict=True))

    def vadd(self, u, v):
        return tuple(self.add(x, y) for x, y in zip(u, v, strict=True))

    def vscale(self, s, u):
        return tuple(self.mul(s, x) for x in u)

    def vdiv(self, u, s):
        return tuple(self.div(x, s) for x in u)

    def cross(self, u, v):
        return (self.sub(self.mul(u[1], v[2]), self.mul(u[2], v[1])),
                self.sub(self.mul(u[2], v[0]), self.mul(u[0], v[2])),
                self.sub(self.mul(u[0], v[1]), self.mul(u[1], v[0])))

    def norm(self, u):
        """|u| from the exact sums of the squared box ends, rooted on the finest canonical grid (rounding the squares
        to the level-0 grid would cost 2^-40 on a vector of length 1e-14)."""
        boxes = [self.b(x) for x in u]
        high = sum((max(abs(x.lo), abs(x.hi))**2 for x in boxes), Q(0))
        low = sum((Q(0) if x.lo <= 0 <= x.hi else min(abs(x.lo), abs(x.hi))**2 for x in boxes), Q(0))
        if self.fine.operations > _RENEW_OPERATIONS:
            self.fine = Canonical(L_MAX)
        return Box(self.fine.sqrt(Box(low, low)).lo, self.fine.sqrt(Box(high, high)).hi)

    def two_pi(self):
        return self.mul(2, self.e.pi())

    def angle(self, y, x):
        """atan2 away from its branch cut (rotated by pi when the cut is touched)."""
        y, x = self.b(y), self.b(x)
        if x.lo > 0 or y.lo > 0 or y.hi < 0:
            return self.e.atan2(y, x)
        if x.hi < 0:
            return self.add(self.e.atan2(self.neg(y), self.neg(x)), self.e.pi())
        raise _Refuse("angle of a vector enclosing zero")

    def mod2pi(self, x):
        x, period = self.b(x), self.two_pi()
        quotient = self.div(x, period)
        k = math.floor(quotient.lo)
        if math.floor(quotient.hi) != k:
            raise _Refuse("angle undecided modulo 2 pi")
        return self.sub(x, self.mul(k, period))


def _abs_hi(box):
    return max(abs(box.lo), abs(box.hi))


# --------------------------------------------------------------------------------------------- supports, curves


class _Support:
    def __init__(self, cylinder):
        if type(cylinder) is not Cylinder:
            raise _Refuse("support is not a Cylinder")
        self.o, self.a, self.r = _qv(cylinder.origin), _qv(cylinder.axis), _q(cylinder.radius)
        self.a2 = sum(x*x for x in self.a)
        if self.a2 == 0 or self.r <= 0:
            raise _Refuse("degenerate cylinder")
        # Main's chart (Cylinder.local_uv): azimuth atan2(q.c, q.r) mapped onto the stored sweep. Its frame must be
        # finite and orthonormal to 2^-40 (an overflowed radial direction normalizes to zero) and its angles
        # finite and moderate; otherwise the whole case is refused.
        self.radial = _qv(cylinder.radial_direction)
        self.circ = _qv(cylinder.circumferential_direction)
        self.start, self.sweep = _q(cylinder.start_angle), _q(cylinder.sweep_angle)
        dot = lambda x, y: sum(p*q for p, q in zip(x, y))
        small = Q(1, 1 << 40)
        if not (abs(self.a2 - 1) <= small and abs(dot(self.radial, self.radial) - 1) <= small
                and abs(dot(self.circ, self.circ) - 1) <= small and abs(dot(self.radial, self.a)) <= small
                and abs(dot(self.circ, self.a)) <= small and abs(dot(self.radial, self.circ)) <= small):
            raise _Refuse("support chart frame is not orthonormal")
        if not (self.sweep != 0 and abs(self.sweep) <= Q(math.tau) and abs(self.start) <= 64):
            raise _Refuse("support chart angles outside the certificate")

    def cut_clear(self, ar, n0):
        """Whether main's chart cut is certified at least asin(1/16) beyond the half cylinder around n0.

        ``_angle_on_sweep`` is continuous in the azimuth except at start + sweep / 2 + pi (mod 2 pi): the start
        itself for a full turn, the middle of the uncovered arc for a partial chart (its 64 eps snap moves the cut
        by at most 2^-40 here). Every boundary point and probe of the certificate lies in (x - o).n0 > 0, so main's
        (azimuth, height) chart is then a continuous bijection there and agrees with the gnomonic chart."""
        pi_error = ar.e.pi().hi - ar.e.pi().lo
        # (The snap of _angle_on_sweep at the start, 64 eps max(1, |angle|, |start|, |sweep|), is inside main's
        # angle scale R (4 + |start| + |sweep|), which main's junction-rule domain keeps within the tolerance.)
        for angle in (self.start + self.sweep/2 + ar.e.pi().lo,):
            sine, cosine = ar.e.sincos(ar.b(angle))
            direction = tuple(ar.add(ar.mul(cosine, r), ar.mul(sine, c)) for r, c in zip(self.radial, self.circ))
            cosine_to_n0 = ar.div(ar.dot(direction, n0), ar.norm(n0))
            if not cosine_to_n0.hi + 2*pi_error + Q(1, 1 << 30) <= -_GAP_SINE:
                return False
        return True

    def proj(self, v):
        """Exact projection of a rational vector normal to the axis."""
        k = sum(x*y for x, y in zip(v, self.a))/self.a2
        return tuple(x - k*y for x, y in zip(v, self.a))


class _Curve:
    def __init__(self, curve):
        self.raw = curve                # the stored record (its doubles are emitted bit for bit, signed zero kept)
        if type(curve) is LinePath:
            self.line = True
            self.A, self.B = _qv(curve.start), _qv(curve.end)
        elif type(curve) is EllipticArc:
            self.line = False
            self.C, self.U, self.V = _qv(curve.center), _qv(curve.u_vector), _qv(curve.v_vector)
            self.th0, self.dth = _q(curve.start_angle), _q(curve.sweep_angle)
            if self.dth == 0:
                raise _Refuse("empty arc")
            self.speed = None
        else:
            raise _Refuse("boundary curve type outside the certificate")

    def point(self, ar, theta):
        s, c = ar.e.sincos(ar.b(theta))
        return tuple(ar.add(ar.add(self.C[k], ar.mul(self.U[k], c)), ar.mul(self.V[k], s)) for k in range(3))

    def velocity(self, ar, theta):
        s, c = ar.e.sincos(ar.b(theta))
        return tuple(ar.sub(ar.mul(self.V[k], c), ar.mul(self.U[k], s)) for k in range(3))

    def start(self, ar):
        return tuple(ar.b(x) for x in self.A) if self.line else self.point(ar, self.th0)

    def end(self, ar):
        return tuple(ar.b(x) for x in self.B) if self.line else self.point(ar, self.th0 + self.dth)

    def speed_bounds(self, ar):
        """(sigma_min lower, sigma_max upper): the singular values of [U V] from the exact Gram matrix."""
        uu = sum(x*x for x in self.U)
        vv = sum(x*x for x in self.V)
        uv = sum(x*y for x, y in zip(self.U, self.V))
        trace, det = uu + vv, uu*vv - uv*uv
        root = ar.sqrt(trace*trace - 4*det)
        low = (trace - root.hi)/2
        if low <= 0:
            raise _Refuse("degenerate ellipse")
        return ar.sqrt(low).lo, ar.sqrt((trace + root.hi)/2).hi

    def residual(self, ar, support):
        """Upper bound of | dist(x, axis) - r | over the curve: the radial projection moves a point at most this."""
        r = support.r
        if self.line:
            return _segment_residual(ar, support, self.A, self.B)
        q0 = support.proj(tuple(x - y for x, y in zip(self.C, support.o)))
        qu, qv = support.proj(self.U), support.proj(self.V)
        dot = lambda x, y: sum(p*q for p, q in zip(x, y))
        uu, vv, uv = dot(qu, qu), dot(qv, qv), dot(qu, qv)
        k0, k1, k2 = dot(q0, q0) + (uu + vv)/2 - r*r, 2*dot(q0, qu), 2*dot(q0, qv)
        k3, k4 = (uu - vv)/2, uv
        bound = abs(k0) + ar.sqrt(k1*k1 + k2*k2).hi + ar.sqrt(k3*k3 + k4*k4).hi
        return bound/r


def _main_rays_are_the_model(ar, domain, support, loops, junctions, corner, P, R3, tolerance):
    """Step 0: conservative guards (they only refuse; no claim about main's float rule is made or used).

    Kept whole from the fold branch's round 3. The certificate admits only:
    (a) every loop inside main's own T2-0 junction-rule domain (``MaterialDomain._junction_rule_applies``:
        orthonormal frame, 2^-64 <= |sweep| <= 2 pi, seam-free loops keeping main's cut margin, float scale within
        the tolerance), where main decides each junction of float-noise size exactly once;
    (b) no junction other than the corner, and no horizontal curve or height extremum of an arc, at any height
        a ray from the ball can have (|h - h(P)| <= R3, widened by the tolerance): rays of the ball meet the other
        curves only transversally, away from their ends;
    (c) the corner gap within main's float band (128 eps times the loop's scale), where the T2-0 rule closes it.
    Main's float root finding of a transversal crossing away from curve ends is main's own and is not re-proven.
    """
    from .material_arrangement import _EPS, _FLOAT_RAY_BAND
    for loop in domain.boundaries:
        if not domain._junction_rule_applies(loop, float(tolerance)):
            raise _Refuse("a loop is outside main's junction-rule domain")
    a, o = support.a, support.o
    height = lambda X: ar.dot(ar.vsub(X, o), a)
    level = sum((p - q)*c for p, q, c in zip(P, o, a))
    band = R3*(1 + Q(1, 1 << 20)) + tolerance
    low, high = level - band, level + band
    outside = lambda box: box.hi < low or box.lo > high
    for jj, loop in enumerate(junctions):
        for kk, (end, start) in enumerate(loop):
            if (jj, kk) == corner:
                gap = ar.norm(ar.vsub(end, start)).hi
                scale = domain._float_ray_scale(domain.boundaries[jj])
                if not gap <= Q(_FLOAT_RAY_BAND*_EPS*scale):
                    raise _Refuse("the corner gap exceeds main's junction band")
                continue
            if not (outside(height(end)) and outside(height(start))):
                raise _Refuse("a stored junction lies on a ray level of the ball")
    for loop in loops:
        for curve in loop:
            if curve.line:
                ha, hb = (sum((x - q)*c for x, q, c in zip(X, o, a)) for X in (curve.A, curve.B))
                if ha == hb and low <= ha <= high:
                    raise _Refuse("a horizontal boundary line on a ray level of the ball")
                continue
            h0 = sum((x - q)*c for x, q, c in zip(curve.C, o, a))
            h1, h2 = sum(x*c for x, c in zip(curve.U, a)), sum(x*c for x, c in zip(curve.V, a))
            rho = ar.sqrt(h1*h1 + h2*h2)
            for extremum in (ar.add(h0, rho), ar.sub(h0, rho)):
                if not outside(extremum):
                    raise _Refuse("a boundary arc is horizontal or tangent to a ray level of the ball")


def _segment_residual(ar, support, A, B):
    """Upper bound of | dist(x, axis) - r | over the rational segment A-B (the squared axis distance is an exact
    quadratic in the segment parameter)."""
    qa = support.proj(tuple(x - y for x, y in zip(A, support.o)))
    qb = support.proj(tuple(x - y for x, y in zip(B, support.o)))
    d = tuple(x - y for x, y in zip(qb, qa))
    f = lambda t: sum((x + t*y)**2 for x, y in zip(qa, d))
    dd = sum(x*x for x in d)
    t = Q(0) if dd == 0 else min(Q(1), max(Q(0), -sum(x*y for x, y in zip(qa, d))/dd))
    high, low = max(f(Q(0)), f(Q(1))), f(t)
    return max(ar.sqrt(high).hi - support.r, support.r - ar.sqrt(low).lo, Q(0))


def _segment_distance_squared(point, start, end):
    d = [p - s for p, s in zip(point, start)]
    s = [e - a for e, a in zip(end, start)]
    length = sum(x*x for x in s)
    t = Q(0) if length == 0 else min(max(sum(x*y for x, y in zip(d, s))/length, Q(0)), Q(1))
    return sum((x - t*y)**2 for x, y in zip(d, s))


def _arc_far(ar, curve, P, low, high, threshold):
    """Whether every point of the arc on [low, high] is farther than ``threshold`` from P (subdivision with the
    Lipschitz bound |c'| <= sqrt(|U|^2 + |V|^2)); undecided within the budget counts as not far."""
    speed = ar.sqrt(sum(x*x for x in curve.U) + sum(x*x for x in curve.V)).hi
    stack, budget = [(low, high)], _SUBDIVISION_BUDGET
    while stack:
        budget -= 1
        if budget < 0:
            return False
        ar.renew()
        a, b = stack.pop()
        middle = (a + b)/2
        distance = ar.norm(ar.vsub(curve.point(ar, middle), P))
        if distance.lo - speed*(b - a)/2 > threshold:
            continue
        if distance.hi <= threshold:
            return False
        stack.extend(((a, middle), (middle, b)))
    return True


def _far(ar, curve, P, threshold, low=None, high=None):
    """Whether the curve (or its parameter range, line parameters in [0, 1]) is certified farther than
    ``threshold`` from P."""
    if curve.line:
        low, high = (Q(0), Q(1)) if low is None else (low, high)
        start = tuple(a + low*(b - a) for a, b in zip(curve.A, curve.B))
        end = tuple(a + high*(b - a) for a, b in zip(curve.A, curve.B))
        return _segment_distance_squared(P, start, end) > threshold*threshold
    if low is None:
        low, high = sorted((curve.th0, curve.th0 + curve.dth))
    return _arc_far(ar, curve, P, low, high, threshold)


# ------------------------------------------------------------------------------------------------ the proof


class _Frame:
    """The common tangent plane T at P (steps 1, 3-6)."""

    def __init__(self, ar, support, P):
        n = support.proj(tuple(p - o for p, o in zip(P, support.o)))
        if all(x == 0 for x in n):
            raise _Refuse("contact point on the axis")
        size = ar.norm(n)
        self.nh = ar.vdiv(n, size)
        axis = ar.norm(support.a)
        self.f1 = ar.vdiv(support.a, axis)
        self.f2 = ar.cross(self.nh, self.f1)

    def plane(self, ar, vector):
        return ar.dot(vector, self.f1), ar.dot(vector, self.f2)


class _Graph:
    """Step 1 for one support: H0(rho) and zeta."""

    def __init__(self, ar, support, frame, P, R):
        self.r = support.r
        axis = ar.norm(support.a)
        ah = ar.vdiv(support.a, axis)
        mu = ar.dot(frame.nh, ah)
        m = ar.vsub(frame.nh, ar.vscale(mu, ah))
        size = ar.norm(m)
        if size.lo <= 0:
            raise _Refuse("common normal along the axis")
        mh = ar.vdiv(m, size)
        w0 = support.proj(tuple(p - o for p, o in zip(P, support.o)))
        u0 = ar.dot(w0, mh)
        perp = ar.norm(ar.vsub(w0, ar.vscale(u0, mh))).hi
        self.mu, self.m_lo, self.m_hi, self.perp = _abs_hi(mu), size.lo, size.hi, perp
        self.offset = max(abs(self.r - u0.lo), abs(self.r - u0.hi))
        self.zeta = max(abs(ar.norm(w0).hi - self.r), abs(self.r - ar.norm(w0).lo))
        self.dn0 = ar.norm(w0).lo       # |n0| for the half-cylinder check
        if not (perp + R < self.r and u0.lo - self.mu*R/self.m_lo > R*self.m_hi and self.height(R) < R):
            raise _Refuse("support is not a graph over the common tangent plane in the ball")

    def height(self, rho):
        return ((self.perp + rho)**2/self.r + self.offset + self.mu*rho/self.m_lo)/self.m_lo


def _junctions(ar, curves):
    """Per loop and path k: (end of k, start of k+1) as box vectors."""
    out = []
    for loop in curves:
        ends = [(c.end(ar), loop[(k + 1) % len(loop)].start(ar)) for k, c in enumerate(loop)]
        out.append(ends)
    return out


class _Face:
    """Steps 2-4 for one face."""

    def __init__(self, ar, domain, support, frame, graph, P, R, tolerance):
        self.support, self.graph = support, graph
        loops = tuple(tuple(_Curve(path.curve) for path in loop) for loop in domain.boundaries)
        if not loops or any(not loop for loop in loops):
            raise _Refuse("empty boundary")
        self.loops = loops
        R3 = ar.sqrt(R*R + graph.height(R)**2).hi
        if R3 >= graph.dn0:
            raise _Refuse("ball reaches the axis plane")
        if not support.cut_clear(ar, support.proj(tuple(p - o for p, o in zip(P, support.o)))):
            raise _Refuse("main's chart cut is not certified away from the face's half cylinder")
        residual = {(j, k): c.residual(ar, support) for j, loop in enumerate(loops) for k, c in enumerate(loop)}
        junctions = _junctions(ar, loops)
        corner = []
        for j, loop in enumerate(junctions):
            for k, (end, start) in enumerate(loop):
                ar.renew()
                de, ds = ar.norm(ar.vsub(end, P)), ar.norm(ar.vsub(start, P))
                if de.hi <= tolerance and ds.hi <= tolerance:
                    corner.append((j, k, max(de.hi, ds.hi)))
                    continue
                # The stored gap lies within ``slack`` (the boxes' diagonals) of the exact segment joining the
                # boxes' lower corners, so its projection moves it at most that segment's residual plus slack.
                lows = [tuple(x.lo for x in end), tuple(x.lo for x in start)]
                slack = max(ar.norm([x.hi - x.lo for x in box]).hi for box in (end, start))
                clearance = ar.sqrt(_segment_distance_squared(P, *lows)).lo - slack
                if not clearance > R3 + _segment_residual(ar, support, *lows) + slack:
                    raise _Refuse("a boundary vertex or gap other than the certified corner lies in the ball")
        if len(corner) != 1:
            raise _Refuse("no unique stored corner at the contact point")
        j, k_in, e0 = corner[0]
        if len(loops[j]) < 2:
            raise _Refuse("single-path loop")
        k_out = (k_in + 1) % len(loops[j])
        self.corner = (j, k_in, k_out)
        self.e0 = e0
        _main_rays_are_the_model(ar, domain, support, loops, junctions, (j, k_in), P, R3, tolerance)
        for jj, loop in enumerate(loops):
            for kk, curve in enumerate(loop):
                if (jj, kk) in ((j, k_in), (j, k_out)):
                    continue
                ar.renew()
                if not _far(ar, curve, P, R3 + residual[(jj, kk)]):
                    raise _Refuse("another boundary path enters the ball")
        self.eta = max(residual[(j, k_in)], residual[(j, k_out)])
        # A positive floor keeps rho0 > 0 when every scatter term happens to be exactly zero.
        self.e_c = 2*e0 + self.eta + graph.zeta + Q(1, 1 << 200)
        self.rays = [self._ray(ar, loops[j][k_in], False, P, R3, residual[(j, k_in)]),
                     self._ray(ar, loops[j][k_out], True, P, R3, residual[(j, k_out)])]

    def _ray(self, ar, curve, outgoing, P, R3, eta):
        """(direction away from the corner, kappa, s1) of a corner path; the far part of an arc is certified."""
        if curve.line:
            direction = tuple(b - a for a, b in zip(curve.A, curve.B))
            if not outgoing:
                direction = tuple(-x for x in direction)
            length = ar.norm(direction).hi
            return direction, Q(0), length
        sign = 1 if curve.dth > 0 else -1
        theta = curve.th0 if outgoing else curve.th0 + curve.dth
        velocity = curve.velocity(ar, theta)
        direction = velocity if sign == (1 if outgoing else -1) else tuple(ar.neg(x) for x in velocity)
        sigma_min, sigma_max = curve.speed_bounds(ar)
        kappa = sigma_max/(sigma_min*sigma_min)
        split = _q(float(3*(R3 + self.e0 + eta)/sigma_min)*1.001)
        span = abs(curve.dth)
        if split < span:
            step = sign if outgoing else -sign
            a, b = sorted((theta + step*split, theta + step*span))
            if not _far(ar, curve, P, R3 + eta, a, b):
                raise _Refuse("a corner arc returns into the ball")
        return direction, kappa, sigma_max*min(split, span)

    def bands(self, ar, frame, rho0):
        """Step 3: (angle, eps) per ray."""
        out = []
        for direction, kappa, s1 in self.rays:
            ar.renew()
            px, py = frame.plane(ar, direction)
            ratio = ar.div(ar.sqrt(ar.add(ar.mul(px, px), ar.mul(py, py))), ar.norm(direction))
            if ratio.lo <= 0:
                raise _Refuse("corner ray along the common normal")
            s_lo = (rho0 - self.e_c)/(ratio.hi + kappa*s1/2)
            x = self.e_c/(s_lo*ratio.lo) + kappa*s1/(2*ratio.lo)
            if not x < Q(1, 2):
                raise _Refuse("corner band too wide")
            eps = x/ar.sqrt(1 - x*x).lo
            out.append((ar.angle(py, px), eps))
        return out


def _inside_arc(ar, angle, start, width):
    """Whether ``angle`` is certified strictly inside (start, start + width) on the circle."""
    m = ar.mod2pi(ar.sub(angle, start))
    return m.lo > 0 and m.hi < ar.b(width).lo


class _Winding:
    """Step 4: main's membership rule (nonzero winding of the outer loop, zero winding of every hole), decided
    exactly for a rational probe by signed ray crossings in the gnomonic chart of the half cylinder."""

    def __init__(self, ar, face, P):
        self.ar, self.face, self.s = ar, face, face.support
        s = self.s
        self.n0 = s.proj(tuple(p - o for p, o in zip(P, s.o)))
        a, n = s.a, self.n0
        self.t0 = (a[1]*n[2] - a[2]*n[1], a[2]*n[0] - a[0]*n[2], a[0]*n[1] - a[1]*n[0])

    def _lin(self, X, w):
        """(X - o).w for a rational or box point."""
        ar = self.ar
        if all(not isinstance(x, Box) for x in X):
            return ar.b(sum((x - o)*c for x, o, c in zip(X, self.s.o, w)))
        return ar.dot(ar.vsub(X, self.s.o), w)

    def inside(self, probe):
        """Main's membership rule (``contains_loop``: winding != 0; holes excluded). A ray towards either end of the
        chart's x axis decides it (the winding number is the signed crossing count of either, up to its sign); the
        second is tried only when the first meets a stored vertex or is undecided. No loop simplicity is assumed."""
        for sign in (1, -1):
            try:
                windings = [self._winding(loop, probe, sign) for loop in self.face.loops]
            except _Refuse:
                continue
            return windings[0] != 0 and all(w == 0 for w in windings[1:])
        raise _Refuse("no winding ray is decided")

    def _winding(self, loop, probe, sign):
        ar, s = self.ar, self.s
        dp, hp = self._lin(probe, self.n0).lo, self._lin(probe, s.a).lo
        if dp <= 0:
            raise _Refuse("probe outside the half cylinder")
        xp = self._lin(probe, self.t0).lo/dp
        right = tuple(sign*(t - xp*n) for t, n in zip(self.t0, self.n0))
        count = 0
        for k, curve in enumerate(loop):
            ar.renew()
            count += self._line(curve, hp, right) if curve.line else self._arc(curve, hp, right)
            end, start = curve.end(ar), loop[(k + 1) % len(loop)].start(ar)
            if all(x.lo == x.hi == y.lo == y.hi for x, y in zip(end, start)):
                continue
            # Stored gap: a segment inside the hull of its two end boxes (linear tests are decided on the boxes).
            values = lambda w: [self._lin(end, w), self._lin(start, w)]
            if min(v.lo for v in values(self.n0)) <= 0:
                raise _Refuse("gap outside the half cylinder")
            heights = values(s.a)
            if max(v.hi for v in heights) < hp or min(v.lo for v in heights) > hp:
                continue
            if max(v.hi for v in values(right)) < 0:
                continue
            raise _Refuse("winding ray through a stored vertex")
        return count

    def _line(self, curve, hp, right):
        s = self.s
        A, B = curve.A, curve.B
        lin = lambda X, w: sum((x - o)*c for x, o, c in zip(X, s.o, w))
        if lin(A, self.n0) <= 0 or lin(B, self.n0) <= 0:
            raise _Refuse("boundary outside the half cylinder")
        ha, hb = lin(A, s.a), lin(B, s.a)
        if ha == hb:
            if ha == hp:
                raise _Refuse("winding ray along a boundary line")
            return 0
        t = (hp - ha)/(hb - ha)
        if t < 0 or t > 1:
            return 0
        if t == 0 or t == 1:
            raise _Refuse("winding ray through a line end")
        X = tuple(a + t*(b - a) for a, b in zip(A, B))
        side = lin(X, right)
        if side == 0:
            raise _Refuse("probe on a boundary line")
        return (1 if hb > ha else -1) if side > 0 else 0

    def _arc(self, curve, hp, right):
        ar, s = self.ar, self.s
        low, high = sorted((curve.th0, curve.th0 + curve.dth))
        period = ar.two_pi()
        if high - low > period.lo:
            raise _Refuse("arc longer than one turn")
        # The arc stays in the half cylinder: (x - o).n0 = d0 + d1 cos + d2 sin > 0 on [low, high].
        dot = lambda x, y: sum(p*q for p, q in zip(x, y))
        centre = tuple(c - o for c, o in zip(curve.C, s.o))
        d0, d1, d2 = dot(centre, self.n0), dot(curve.U, self.n0), dot(curve.V, self.n0)
        lipschitz = ar.sqrt(d1*d1 + d2*d2).hi
        stack, budget = [(low, high)], _SUBDIVISION_BUDGET
        while stack:
            budget -= 1
            if budget < 0:
                raise _Refuse("half-cylinder test undecided")
            ar.renew()
            a, b = stack.pop()
            m = (a + b)/2
            sin, cos = ar.e.sincos(ar.b(m))
            value = ar.add(ar.add(d0, ar.mul(d1, cos)), ar.mul(d2, sin))
            if value.lo - lipschitz*(b - a)/2 > 0:
                continue
            if value.hi <= 0:
                raise _Refuse("boundary outside the half cylinder")
            stack.extend(((a, m), (m, b)))
        h0, h1, h2 = dot(centre, s.a), dot(curve.U, s.a), dot(curve.V, s.a)
        c = hp - h0
        rho2 = h1*h1 + h2*h2
        if rho2 == 0:
            if c == 0:
                raise _Refuse("winding ray along a boundary arc")
            return 0
        if c*c > rho2:
            return 0
        if c*c == rho2:
            raise _Refuse("winding ray tangent to a boundary arc")
        phi = ar.angle(h2, h1)
        alpha = ar.angle(ar.sqrt(rho2 - c*c), c)
        count = 0
        # h = h0 + rho cos(th - phi): at phi + alpha the height decreases with th, at phi - alpha it increases;
        # a crossing counts that slope's sign times the traversal direction of the arc.
        direction = 1 if curve.dth > 0 else -1
        for root, slope in ((ar.add(phi, alpha), -1), (ar.sub(phi, alpha), 1)):
            first = math.floor((low - root.hi)/period.lo) - 1
            last = math.ceil((high - root.lo)/period.lo) + 1
            for k in range(first, last + 1):
                theta = ar.add(root, ar.mul(k, period))
                if theta.hi < low or theta.lo > high:
                    continue
                if not (theta.lo > low and theta.hi < high):
                    raise _Refuse("winding ray through an arc end")
                side = self._lin(curve.point(ar, theta), right)
                if side.lo > 0:
                    count += slope*direction
                elif side.hi >= 0:
                    raise _Refuse("probe undecided against a boundary arc")
        return count


def _wedge(ar, face, bands):
    """Step 4: the convex sector (start, width, eps_start, eps_end) of the corner rays."""
    (a_in, e_in), (a_out, e_out) = bands
    sweep = ar.mod2pi(ar.sub(a_in, a_out))          # counter-clockwise from the outgoing ray to the incoming one
    pi = ar.e.pi()
    if sweep.hi < pi.lo:
        start, width, e_start, e_end = a_out, sweep, e_out, e_in
    elif sweep.lo > pi.hi:
        start, width, e_start, e_end = a_in, ar.sub(ar.two_pi(), sweep), e_in, e_out
    else:
        raise _Refuse("corner not certified convex or reflex")
    if not (width.lo - e_start - e_end > 0 and ar.two_pi().lo - width.hi - e_start - e_end > 0):
        raise _Refuse("corner bands overlap")
    return start, width, e_start, e_end


def _probe(ar, frame, face, P, R, rho0, start, width, e_start, e_end, convex):
    """A rational point whose projection onto the support is certified in Q_conv (or Q_reflex)."""
    middle = float(ar.add(start, ar.div(width, 2)).lo) + (0. if convex else math.pi)
    rho = R/2
    f1 = [float(x.lo) for x in frame.f1]
    f2 = [float(x.lo) for x in frame.f2]
    point = _qv(float(p) + float(rho)*(math.cos(middle)*u + math.sin(middle)*v) for p, u, v in zip(P, f1, f2))
    vector = tuple(x - p for x, p in zip(point, P))
    px, py = frame.plane(ar, vector)
    radius = ar.sqrt(ar.add(ar.mul(px, px), ar.mul(py, py)))
    offset = _abs_hi(ar.dot(vector, frame.nh))
    s = face.support
    q = s.proj(tuple(x - o for x, o in zip(point, s.o)))
    distance = ar.sqrt(sum(x*x for x in q))
    zeta = max(distance.hi - s.r, s.r - distance.lo)
    if not (radius.lo - zeta > rho0 and radius.hi + zeta < R and offset + zeta < R):
        raise _Refuse("probe not certified in the sector")
    deviation = zeta/ar.sqrt((radius.lo - zeta)**2 - zeta*zeta).lo if zeta > 0 else Q(0)
    angle = ar.angle(py, px)
    if convex:
        ok = _inside_arc(ar, angle, ar.add(start, e_start + deviation),
                         ar.sub(width, e_start + e_end + 2*deviation))
    else:
        reflex_start = ar.add(ar.add(start, width), e_end + deviation)
        ok = _inside_arc(ar, angle, reflex_start,
                         ar.sub(ar.sub(ar.two_pi(), width), e_start + e_end + 2*deviation))
    if not ok:
        raise _Refuse("probe not certified in the sector")
    return point


def _canonical(first, second):
    def key(domain):
        support = domain.support
        return (float(support.radius), *map(float, support.origin), *map(float, support.axis),
                *map(float, support.radial_direction), domain.face_id)
    return sorted((first, second), key=key)


_NOT_PROVEN = (_Refuse, _BudgetExhausted, ArithmeticError, GeometryError, ValueError, OverflowError)


def corner_contact_certificate(first, second, point, radius, tolerance, *, separation_tolerance=None):
    """The certificate of claims C1/C2 (module docstring) for the pair at ``point`` within ``radius``, or None
    when anything is not proven (the caller then refuses exactly as main). ``tolerance`` selects the corner (and
    every guard); ``separation_tolerance`` (default: the same value) is the t of claim C2."""
    try:
        return _certify(first, second, point, radius, tolerance, separation_tolerance)
    except _NOT_PROVEN:
        return None


def corner_contact_refusal(first, second, point, radius, tolerance, *, separation_tolerance=None):
    """``(certificate, None)``, or ``(None, reason)`` with the ``_Refuse`` message (or the exception type name)
    of the first step that is not proven. Diagnostic only: the decision is :func:`corner_contact_certificate`'s."""
    try:
        return _certify(first, second, point, radius, tolerance, separation_tolerance), None
    except _Refuse as error:
        return None, str(error)
    except _NOT_PROVEN as error:
        return None, type(error).__name__


def corner_witness(first, second, point, radius, tolerance, separation_tolerance=None):
    """S1 additions 1-3 on top of the certificate (R4 design rev. 3, section 3.2): ``(CornerWitness, None)`` or
    ``(None, reason)``. Every addition only refuses more; the certificate's own steps (0)-(6) are unchanged.

    1. Emitted point: the stored ``end`` of the incoming corner path or the stored ``start`` of the outgoing corner
       path of the canonically first face, whichever is a ``LinePath``, incoming first; else the same on the other
       face; else no witness. Three stored doubles, no ``evaluate``.
    2. The four corner-junction ends (two per face; exact for lines, enclosed for arcs) are certified pairwise
       within the corner-selection tolerance ``tolerance``; ``e`` = certified upper bound of |C - P|.
    3. ``delta_t + e <= 4 t`` and ``delta_t <= R / 16`` (``delta_t`` the certificate's C2 radius, t the
       separation tolerance)."""
    try:
        return _witness(first, second, point, radius, tolerance,
                        tolerance if separation_tolerance is None else separation_tolerance), None
    except _Refuse as error:
        return None, str(error)
    except _NOT_PROVEN as error:
        return None, type(error).__name__


def _end_box(ar, curve, which):
    """A corner end as a box vector: the stored rationals of a line (degenerate boxes), an enclosure for an arc."""
    if curve.line:
        return tuple(Box(x, x) for x in (curve.B if which == "end" else curve.A))
    return curve.end(ar) if which == "end" else curve.start(ar)


def _box_distance_hi(ar, first, second):
    """Upper bound of the distance between any point of one box vector and any point of the other."""
    reach = sum((max(abs(a.hi - b.lo), abs(b.hi - a.lo))**2 for a, b in zip(first, second, strict=True)), Q(0))
    return ar.sqrt(reach).hi


def _witness(first, second, point, radius, tolerance, separation):
    ar, P, R, t, ts, domains, faces, certificate = _prove(first, second, point, radius, tolerance, separation)
    corner = stored = source = None
    for domain, face in zip(domains, faces):                       # canonical order
        j, k_in, k_out = face.corner
        incoming, outgoing = face.loops[j][k_in], face.loops[j][k_out]
        if incoming.line:
            corner, stored, source = incoming.B, incoming.raw.end, (domain.face_id, j, k_in, "end")
            break
        if outgoing.line:
            corner, stored, source = outgoing.A, outgoing.raw.start, (domain.face_id, j, k_out, "start")
            break
    if corner is None:
        raise _Refuse("no stored line end at the corner")
    ends = []
    for face in faces:
        j, k_in, k_out = face.corner
        ends += [_end_box(ar, face.loops[j][k_in], "end"), _end_box(ar, face.loops[j][k_out], "start")]
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            if not _box_distance_hi(ar, ends[a], ends[b]) <= t:
                raise _Refuse("the corner ends of the two faces are not within tolerance of each other")
    error = ar.sqrt(sum(((c - p)**2 for c, p in zip(corner, P)), Q(0))).hi
    delta_t = certificate.tolerance_meet_radius
    if not delta_t + error <= 4*ts:
        raise _Refuse("the emitted corner and the tolerance meeting radius exceed 4 t")
    if not delta_t <= R/16:
        raise _Refuse("the tolerance meeting radius exceeds R / 16")
    return CornerWitness(certificate=certificate, corner=tuple(float(x) for x in stored), corner_error=error,
                         source=source)


def far_behind_half_cylinder(cylinder, corner_point, point, radius):
    """S1 FAR test (R4 design rev. 3, 3.3 step 4, with the round-3 fix): whether ``point`` lies more than
    ``radius`` behind the boundary plane of the open half cylinder {(x - o).n0 > 0} of ``cylinder``, n0 the exact
    perpendicular projection of ``corner_point - o`` (the half cylinder in which a passing certificate at
    ``corner_point`` has proven every loop of the face on this support to lie). With w the exact projection of
    ``point - o``: ``w.n0 < 0`` and ``(w.n0)^2 > R^2 |n0|^2``. The projections are the actual perpendicular ones
    (``_Support.proj`` divides by |a|^2), so no power of |a| enters. Exact rationals; anything not decided is not
    FAR."""
    try:
        support = _Support(cylinder)
        Pj, Pk, R = _qv(corner_point), _qv(point), _q(radius)
    except _NOT_PROVEN:
        return False
    if R <= 0:
        return False
    n0 = support.proj(tuple(p - o for p, o in zip(Pj, support.o)))
    w = support.proj(tuple(p - o for p, o in zip(Pk, support.o)))
    n2 = sum(x*x for x in n0)
    if n2 == 0:
        return False
    d = sum(x*y for x, y in zip(w, n0))
    return d < 0 and d*d > R*R*n2


def _certify(first, second, point, radius, tolerance, separation=None):
    return _prove(first, second, point, radius, tolerance, separation)[7]


def _prove(first, second, point, radius, tolerance, separation=None):
    ar = _Arith()
    P, R, t = _qv(point), _q(radius), _q(tolerance)
    ts = t if separation is None else _q(separation)
    if R <= 0 or t <= 0 or ts <= 0:
        raise _Refuse("radius and tolerance must be positive")
    domains = _canonical(first, second)
    supports = [_Support(domain.support) for domain in domains]
    frame = _Frame(ar, supports[0], P)
    graphs = [_Graph(ar, support, frame, P, R) for support in supports]
    faces = [_Face(ar, domain, support, frame, graph, P, R, t)
             for domain, support, graph in zip(domains, supports, graphs)]
    rho0 = _INNER_FACTOR*max(face.e_c for face in faces)
    wedges = []
    for face in faces:
        start, width, e_start, e_end = _wedge(ar, face, face.bands(ar, frame, rho0))
        membership = _Winding(ar, face, P)
        if not membership.inside(_probe(ar, frame, face, P, R, rho0, start, width, e_start, e_end, True)):
            raise _Refuse("the convex side of the corner is not material")
        if membership.inside(_probe(ar, frame, face, P, R, rho0, start, width, e_start, e_end, False)):
            raise _Refuse("the reflex side of the corner is material")
        wedges.append((ar.sub(start, e_start), ar.add(width, e_start + e_end)))
    reported = tuple((a.lo, a.hi, w.lo, w.hi) for a, w in wedges)
    (a1, w1), (a2, w2) = wedges
    g12 = ar.mod2pi(ar.sub(a2, ar.add(a1, w1)))
    g21 = ar.mod2pi(ar.sub(a1, ar.add(a2, w2)))
    total = ar.add(ar.add(g12, g21), ar.add(w1, w2))
    pi = ar.e.pi()
    if not total.hi < 3*pi.lo:
        raise _Refuse("the corner wedges overlap")
    gap = min(g12.lo, g21.lo)
    if gap <= 0:
        raise _Refuse("the corner wedges touch")
    sine = ar.e.sin(ar.b(min(gap, Q(157, 100)))).lo
    if sine < _GAP_SINE:
        raise _Refuse("wedge gap under the mitre gate")
    meet = rho0 + max(graph.height(rho0) for graph in graphs)
    if meet > t:
        raise _Refuse("the meeting set is not within tolerance of the corner")
    rho_t = max(ts/sine, rho0 + ts)
    certificate = CornerContactCertificate(radius=R, gap=gap, inner_radius=rho0, meet_radius=meet,
                                           tolerance_meet_radius=rho_t + max(graph.height(rho_t) for graph in graphs),
                                           graph_height=max(graph.height(R) for graph in graphs), wedges=reported)
    return ar, P, R, t, ts, domains, faces, certificate
