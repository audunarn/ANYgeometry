"""Certified query-side trim membership on cylinder and cone faces (R4 E4).

The default query fallback in ``curved_intersections`` used to decide whether a
root, interval midpoint or trace midpoint lies in a cylinder or cone face by
float ray parity on a sampled uv polygon (17 samples per curved trim edge). The
chord sag of a curved trim, the seam wrap of a projected u and the projection
seed could all change that decision. This module decides it from the world
point instead, with no uv projection:

1. the authored trim certificate (``r4_trim_membership.certificate_for`` and
   ``classify_point``), when the face binds one; else
2. the closed angular loops of the face's stored chart
   (``r4_angular_loop.AngularLoop``), with the world point lifted by interval
   arithmetic; else
3. a typed refusal (``TrimMembershipRefusal``).

States are ``Interior``, ``Exterior`` and ``Boundary`` (within the tolerance of
a trim boundary). Owner decisions 2026-12-09: Boundary is inside the closed
material (A, "edge = inside"); the band is measured to the trim projected onto
the support, not to the authored 3D edges (A, "projected trim": the face
material is a region on the support, as in AngularLoop and MaterialDomain).
"""

from __future__ import annotations

import math
from fractions import Fraction

from .errors import GeometryError
from .exact_predicates import Box, Canonical, _BudgetExhausted, exact
from .r4_trim_membership import TrimMembershipRefusal, certificate_for, classify_point
from .surfaces import Cone, Cylinder


def applies(model, face_id) -> bool:
    return type(model.faces[face_id].surface) in (Cylinder, Cone)


class QueryTrim:
    """Per-query binding of one face; the binding is computed at most once."""

    __slots__ = ("model", "face_id", "_bound", "_certificate", "_loops", "_refusal", "_memo", "_revision")

    def __init__(self, model, face_id):
        self.model, self.face_id = model, face_id
        self._bound = False
        self._certificate = self._loops = self._refusal = None
        self._memo = {}
        self._revision = None

    def _bind(self):
        if self._bound and self._revision == self.model.revision:
            return
        # A changed model (e.g. its tolerance) is bound afresh: range check included (decision 99).
        self._certificate = self._loops = self._refusal = None
        self._memo = {}
        self._bound, self._revision = True, self.model.revision
        reasons = []
        try:
            self._certificate = certificate_for(self.model, self.face_id, material_holes=True)
        except TrimMembershipRefusal as error:
            reasons.append(f"{error.predicate}: {error.reason}")
            if error.predicate == "input_range":
                self._refusal = TrimMembershipRefusal(self.face_id, "query_trim", reasons[0])
                return
        if self._certificate is not None:
            return
        try:
            self._loops = _angular_loops(self.model, self.face_id)
        except TrimMembershipRefusal as error:
            reasons.append(f"{error.predicate}: {error.reason}")
        except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
            reasons.append(f"angular_loop_binding: {error}")
        if self._loops is None:
            self._refusal = TrimMembershipRefusal(self.face_id, "query_trim", "; ".join(reasons) or "no binding")

    def certify(self, tolerance):
        """Refuse a face whose sides cannot be bound, or do not close at ``tolerance``; no point is asked."""
        self._bind()
        if self._refusal is not None:
            raise self._refusal
        if self._certificate is None:
            _chart, outer, holes = self._loops
            try:
                _require_closed((outer, holes), exact(tolerance))
            except TrimMembershipRefusal:
                raise
            except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
                raise TrimMembershipRefusal(self.face_id, "query_trim", str(error)) from error

    def state(self, point, tolerance):
        """Certified state of the world ``point`` (three floats) or a TrimMembershipRefusal.

        Refuses where the point is certainly in the closed material but
        Interior and Boundary cannot be told apart (see ``contains``).
        """
        state, decided = self.verdict(point, tolerance)
        if not decided:
            raise TrimMembershipRefusal(self.face_id, "query_trim_offset",
                                        "Interior and Boundary are undecided within the support offset")
        return state

    def contains(self, point, tolerance):
        """Certified closed-material membership (Boundary is inside, owner decision 2026-12-09)."""
        return self.verdict(point, tolerance)[0] != "Exterior"

    def contains_trace(self, point, tolerance):
        """Closed-material membership of the radial projection S of a world ``point``.

        Used for a trace chord midpoint, which lies off the support by the
        chord sag: the witness is S itself (the support point at the point's
        angle and height, on its side of a collapsed apex), built exactly as a
        rational box, never by a float inversion or a uv average. A point with
        no unique radial projection (on the axis) is refused.
        """
        try:
            return self._contains_trace(point, tolerance)
        except TrimMembershipRefusal:
            raise
        except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
            raise TrimMembershipRefusal(self.face_id, "query_trim_witness", str(error)) from error

    def _contains_trace(self, point, tolerance):
        from .r4_angular_loop import _radii
        from .r4_default_ordering import StoredChart
        from .r4_trim_membership import _linear, _local_point

        self._bind()
        if self._refusal is not None:
            raise self._refusal
        support = self.model.faces[self.face_id].surface
        chart = self._loops[0] if self._loops is not None else StoredChart.bind(self.face_id, support)
        boxes = tuple(Box(exact(float(x)), exact(float(x))) for x in point)
        local = _local_point(chart, boxes)
        if any(box.lo != box.hi for box in local):
            chart.refuse("query_trim_witness", "trace witness has no exact local coordinates")
        x, y, z = (box.lo for box in local)
        if x == 0 and y == 0:
            chart.refuse("query_trim_witness", "trace witness on the axis has no unique radial projection")
        if self._certificate is None:
            # The angular loops classify the patch point at the lifted angle
            # and height: S itself, with no offset.
            from .r4_angular_loop import _beyond_apex, _lift

            engine = Canonical(1)
            try:
                uv = _beyond_apex(engine, chart, _lift(engine, chart, local))
            except _BudgetExhausted:
                chart.refuse("angular_loop_station", "trace witness has no unique angular lift")
            _outer_chart, outer, holes = self._loops
            return _combine(outer, holes, uv, exact(tolerance), self._memo) != "Exterior"
        r0, r1 = _radii(support)
        radius = abs(r0 + (r1 - r0) * z / chart.height)
        rho_lo, rho_hi = _sqrt_bounds(x * x + y * y)
        scale = Box(radius / rho_hi, radius / rho_lo)
        local_s = (_scaled(x, scale), _scaled(y, scale), Box(z, z))
        radial, transverse, axis = _frame_columns(chart, all_columns=True)
        world = []
        for i in range(3):
            # P - origin = x radial + y transverse + z axis (stored frame columns).
            part = _linear(local_s, (radial[i], transverse[i], axis[i]))
            world.append(Box(chart.origin[i] + part.lo, chart.origin[i] + part.hi))
        return classify_point(self._certificate, tuple(world), tolerance).state != "Exterior"

    def verdict(self, point, tolerance):
        """(state, decided): decided False means certainly in the closed material,
        Interior or Boundary undecided. Refusals are TrimMembershipRefusal."""
        try:
            return self._verdict(point, tolerance)
        except TrimMembershipRefusal:
            raise
        except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
            raise TrimMembershipRefusal(self.face_id, "query_trim", str(error)) from error

    def _verdict(self, point, tolerance):
        """(state, decided); decided False means certainly inside, Interior or Boundary."""
        self._bind()
        if self._refusal is not None:
            raise self._refusal
        if self._certificate is not None:
            return classify_point(self._certificate, tuple(float(x) for x in point), tolerance).state, True
        chart, outer, holes = self._loops
        tolerance = exact(tolerance)
        uv, offset = _lift_point(chart, point)
        # The loops classify the patch point S at the lifted chart coordinates
        # against the trim projected onto the support (owner decision: the band
        # is measured to the projected trim); the query point P is
        # |P - S| <= offset from it. Interior/Exterior with
        # the band widened by the offset, or Boundary with it narrowed, hold
        # for P itself (closed material, owner decision 2026-12-09).
        # Design C3: each loop is closed at the REQUESTED tolerance (fold continuity and connector closure), decided
        # once; the wide and the narrow walk get that tolerance as their closure, whatever their own band.
        _require_closed((outer, holes), tolerance)
        wide = _combine(outer, holes, uv, tolerance + offset, self._memo, tolerance)
        if wide != "Boundary" or offset == 0:
            return wide, True
        if tolerance < offset:
            raise TrimMembershipRefusal(self.face_id, "query_trim_offset",
                                        "query point lies farther from the support than the boundary band")
        narrow = _combine(outer, holes, uv, tolerance - offset, self._memo, tolerance)
        if narrow == "Exterior":
            raise TrimMembershipRefusal(self.face_id, "query_trim_offset",
                                        "support offset leaves the boundary band undecided")
        # Narrow Interior: S is inside, so P is in the closed material, but
        # |P - boundary| may lie on either side of the tolerance.
        return narrow, narrow == "Boundary"


def _require_closed(loops, tolerance):
    """Each loop closed at the requested tolerance (design C3; projected measure), before any walk."""
    outer, holes = loops
    for loop in (outer, *holes):
        loop.require_closed(tolerance, projected=True)


def _combine(outer, holes, uv, band, memo, closure=None):
    states = [_loop_state(outer, uv, band, memo, closure)] + [_loop_state(hole, uv, band, memo, closure)
                                                              for hole in holes]
    if states[0] == "Exterior" or any(state == "Interior" for state in states[1:]):
        return "Exterior"
    if any(state == "Boundary" for state in states):
        return "Boundary"
    return "Interior"


# Span kinds whose bound coefficients are exact rationals only (no curve
# object), so a closure measure cached on the loop is a pure function of the
# frozen AngularLoop, and a float estimate of the nearest parameter is cheap.
_WITNESS_KINDS = frozenset({"polynomial", "ellipse"})
_WITNESS_OPERATIONS = 150_000


def _loop_state(loop, uv, band, memo, closure=None):
    """``loop.classify(uv, band)``, short-circuited by an exact Boundary witness.

    The short cut returns Boundary only when (a) the chart-window check that
    ``AngularLoop._classify`` runs before any metric test would not return
    Exterior, (b) its query-independent closure check (``require_closed`` at
    the REQUESTED tolerance, design C3, projected as the point query is: owner
    decisions 28 and 60) would not refuse, and (c) one boundary station at a
    binary64 parameter (the walk's witnessed stations, owner decisions 13 and
    26) is certified on the boundary by the loop's own ``_on_boundary`` with
    the walk's band, measured to the projected trim (same enclosures, same
    metric factor). Its points then lie within the band of the query's patch point,
    and every walk box over that parameter holds them, so the walk cannot
    clear such a box (its clearance band is at least the band): classify
    cannot answer Interior or Exterior; it returns Boundary or refuses (visit
    cap, undecided depth, an undecided published point). The short cut
    therefore never changes an answer; it can only answer Boundary where the
    walk would have refused.
    """
    if _boundary_witness(loop, uv, band, memo, closure):
        return "Boundary"
    return loop.classify(uv, band, projected=True, closure=closure)


def _memoized(memo, key, loop, compute):
    """``compute()`` once per (key, loop object) in a QueryTrim's ``memo``.

    The memo belongs to one QueryTrim, whose loops are bound once from the
    model and then frozen; the witness kinds hold exact rational coefficients
    copied at bind time (no curve object), so a cached value is a function of
    the bound loop alone and later model edits cannot make it stale. The loop
    object is kept in the entry and compared by identity, so a recycled id()
    cannot alias another loop.
    """
    cached = memo.get((key, id(loop)))
    if cached is not None and cached[0] is loop:
        return cached[1]
    value = compute()
    memo[(key, id(loop))] = (loop, value)
    return value


def _float_spans(loop):
    if not all(span.kind in _WITNESS_KINDS for span in loop.spans):
        return None
    try:
        return tuple(_float_span(span) for span in loop.spans)
    except Exception:  # noqa: BLE001 - e.g. overflow: no short cut; classify decides as before (Codex r7)
        return None

def _float_span(span):
    # A span read backwards (design section 11: a reversed EllipticArc) guesses on its authored curve backwards;
    # the witness is certified at the span parameter (Opus section 11 review F2).
    reverse = getattr(span, "reverse", False)
    if span.kind == "ellipse":
        center, u, v, angle, sweep = span.coefficients
        angle, sweep = (angle+sweep, -sweep) if reverse else (angle, sweep)
        return ("ellipse", tuple(map(float, center)), tuple(map(float, u)), tuple(map(float, v)),
                float(angle), float(sweep))
    controls = span.coefficients[::-1] if reverse else span.coefficients
    return ("polynomial", tuple(tuple(map(float, control)) for control in controls))


def _float_point(shape, t):
    if shape[0] == "ellipse":
        _kind, center, u, v, angle, sweep = shape
        a = angle + t * sweep
        c, s = math.cos(a), math.sin(a)
        return tuple(p + c * x + s * y for p, x, y in zip(center, u, v, strict=True))
    nets = shape[1]
    while len(nets) > 1:
        nets = tuple(tuple(x + t * (y - x) for x, y in zip(a, b, strict=True)) for a, b in zip(nets, nets[1:]))
    return nets[0]


def _nearest_parameter(shape, target, reach, project=None):
    """Float estimate of the span parameter nearest ``target`` (a guess only:
    the station it names is certified exactly or the short cut is not taken).
    ``project`` maps a span point onto the support (the projected trim, owner
    decisions 28 and 60)."""
    def at(t):
        point = _float_point(shape, t)
        return point if project is None else project(point)

    def distance(t):
        return sum((a - b) ** 2 for a, b in zip(at(t), target, strict=True))

    count = 32
    points = [at(i / count) for i in range(count + 1)]
    samples = [sum((a - b) ** 2 for a, b in zip(p, target, strict=True)) for p in points]
    best = min(range(count + 1), key=samples.__getitem__)
    step = max(math.dist(p, q) for p, q in zip(points, points[1:]))
    if math.sqrt(samples[best]) > reach + step:
        return None, samples[best]      # no sample near enough to refine (a guess; classify decides)
    lower, upper = max(0, best - 1) / count, min(count, best + 1) / count
    ratio = (math.sqrt(5) - 1) / 2
    left, right = upper - ratio * (upper - lower), lower + ratio * (upper - lower)
    first, second = distance(left), distance(right)
    for _ in range(90):
        if upper - lower <= 1e-17:
            break
        if first <= second:
            upper, right, second = right, left, first
            left = upper - ratio * (upper - lower)
            first = distance(left)
        else:
            lower, left, first = left, right, second
            right = lower + ratio * (upper - lower)
            second = distance(right)
    t = min(max((lower + upper) / 2, 0.0), 1.0)
    return t, distance(t)


def _boundary_witness(loop, uv, band, memo, closure=None):
    from . import r4_cylinder_ordering as interval
    from .r4_angular_loop import _local_patch, _radii, _station_error

    band = exact(band)
    shapes = _memoized(memo, "float", loop, lambda: _float_spans(loop))
    if band < 0 or shapes is None:
        return False
    chart = loop.chart
    try:
        # Float guess of the query's patch point and of the nearest boundary
        # parameters; only used to choose stations, each certified below.
        u, v = (float((box.lo + box.hi) / 2) for box in uv)
        r0, r1 = (float(r) for r in _radii(chart.support))
        angle = float(chart.support.start_angle) + u * float(chart.sweep)
        radius = r0 + v * (r1 - r0)
        point = (radius * math.cos(angle), radius * math.sin(angle), v * float(chart.height))
        reach = 2 * float(band)
        height = float(chart.height)

        def project(local):
            # Radially onto the support at the point's own height (the projected trim).
            scale = r0 + local[2] / height * (r1 - r0)
            norm = math.hypot(local[0], local[1])
            return local if norm == 0 else (local[0] * scale / norm, local[1] * scale / norm, local[2])
        guesses = sorted((guess[1], index, guess[0]) for index, guess in
                         ((index, _nearest_parameter(shape, point, reach, project))
                          for index, shape in enumerate(shapes)))
        if guesses[0][2] is None or guesses[0][0] > reach * reach:
            return False
        # The walk's band: ``AngularLoop.classify`` decides Boundary within the band less
        # the query station's error (``_STATION_ERROR``).
        inner = band - _station_error()
        if inner < 0:
            return False
        loop._require_bound_storage()           # noqa: SLF001 - spans describe the bound storage
        engine = Canonical(1)
        full_turn = abs(chart.sweep) >= exact(math.tau)
        spans, _partitions, _connectors = loop._loop_ends(engine, full_turn, projected=True)  # noqa: SLF001
        # classify would refuse here: the loop's closure at the requested tolerance (design C3).
        loop.require_closed(band if closure is None else closure, projected=True)
        if engine.operations >= _WITNESS_OPERATIONS:
            return False
        uv = tuple(engine.box(value) for value in uv)
        if abs(chart.sweep) < exact(math.tau):
            relative = interval._scale(interval._sub(uv[0], engine.box(Fraction(1, 2))), chart.sweep)
            pi = engine.pi()
            if relative.lo > pi.hi or relative.hi < -pi.hi:
                return False      # classify: Exterior before any metric check (owner decision 6)
        target = _local_patch(engine, chart, uv)
        for squared, index, t in guesses[:2]:
            if t is None or squared > reach * reach:
                break
            t = float(t)                          # a binary64 station, as the walk's witnessed ones
            station = spans[index].uv_rho(engine, engine.box(t), radial=False)[0]
            rho0, rho1 = _radii(chart.support)
            if min(rho0 + (rho1 - rho0) * value for value in (station[1].lo, station[1].hi)) <= 0:
                # At or beyond a cone apex the lift keeps the point's angle but its patch point
                # lies across the axis: no witness there (Codex r3 HIGH); classify decides.
                return False
            if loop._on_boundary(engine, uv, target, station, inner):  # noqa: SLF001
                return True
    except Exception:  # noqa: BLE001 - no short cut; classify decides (and raises) as before
        return False
    return False

def _angular_loops(model, face_id):
    from . import r4_angular_loop
    from .material_arrangement import MaterialDomain

    face = model.faces[face_id]
    if face.parameterization is not None and face.parameterization is not face.surface:
        raise TrimMembershipRefusal(face_id, "query_trim", "separate face parameterization has no angular chart")
    for loop in (face.loop, *face.holes):
        if any(model.oriented_end_vertex(a) != model.oriented_start_vertex(b)
               for a, b in zip(loop, loop[1:] + loop[:1], strict=True)):
            raise TrimMembershipRefusal(face_id, "angular_loop_closure", "authored boundary does not close by vertex identity")
    domain = MaterialDomain.from_model(model, face_id)
    if domain.support is not face.surface:
        raise TrimMembershipRefusal(face_id, "query_trim", "material domain does not bind the authored support")
    chart = domain._stored_angular_chart()  # noqa: SLF001
    outer, *holes = (r4_angular_loop.AngularLoop.bind(chart, loop) for loop in domain.boundaries)
    return chart, outer, tuple(holes)


def _lift_point(chart, point):
    """Chart coordinates of the patch point S at the query point's angle and
    height, and an exact upper bound of the world distance |P - S|."""
    from .r4_angular_loop import _beyond_apex, _lift, _radii
    from .r4_trim_membership import _local_point

    engine = Canonical(1)
    boxes = tuple(Box(exact(float(x)), exact(float(x))) for x in point)
    local = _local_point(chart, boxes)
    try:
        uv = _beyond_apex(engine, chart, _lift(engine, chart, local))
    except _BudgetExhausted:
        chart.refuse("angular_loop_station", "query point has no unique angular lift")
    return uv, _offset_bound(chart, local, _radii(chart.support))


def _offset_bound(chart, local, radii):
    # In stored local coordinates P = (rho cos t, rho sin t, z) and
    # S = (|r(z)| cos t, |r(z)| sin t, z). The stored frame F maps
    # local to world: |F (c, s, 0)|^2 <= max(a.a, b.b) + |a.b| for the
    # radial and transverse columns a, b, so |P - S| <= |rho - r(z)| * k.
    x, y, z = local
    if any(box.lo != box.hi for box in local):
        chart.refuse("query_trim_offset", "query point has no exact local coordinates")
    x, y, z = x.lo, y.lo, z.lo
    r0, r1 = radii
    radius = r0 + (r1 - r0) * z / chart.height
    squared = x * x + y * y
    rho_lo, rho_hi = _sqrt_bounds(squared)
    # Beyond a collapsed apex (r(z) < 0) _beyond_apex turns the lift by pi, so
    # S lies on P's side of the axis at |r(z)|.
    radius = abs(radius)
    gap = max(abs(rho_lo - radius), abs(rho_hi - radius))
    a, b = _frame_columns(chart)
    dot = lambda p, q: sum((i * j for i, j in zip(p, q, strict=True)), Fraction(0))
    k_squared = max(dot(a, a), dot(b, b)) + abs(dot(a, b))
    return _sqrt_bounds(gap * gap * k_squared)[1]


def _frame_columns(chart, *, all_columns=False):
    from .r4_angular_patch import certified_support_patch_frame

    frame, _inverse = certified_support_patch_frame(chart.support, entities=(chart.face_id,))
    return tuple(frame) if all_columns else (frame[0], frame[1])


def _scaled(value, scale):
    ends = sorted((value * scale.lo, value * scale.hi))
    return Box(ends[0], ends[1])


def _sqrt_bounds(value):
    """Exact rationals lo, hi with lo*lo <= value <= hi*hi, hi - lo about 2^-60 relative."""
    value = Fraction(value)
    if value <= 0:
        return Fraction(0), Fraction(0)
    product = value.numerator * value.denominator
    shift = max(0, (122 - product.bit_length()) // 2 + 1)
    root = math.isqrt(product << (2 * shift))
    scale = value.denominator << shift
    return Fraction(root, scale), Fraction(root + 1, scale)


def support_deviation_bound(model, edge_id, support, margins=None):
    """Exact upper bound of |P - S(P)| over a whole Arc or Straight edge on a Cylinder.

    S(P) is the stored support patch point at P's patch angle and height: the
    radial projection in the patch's own affine coordinates (x^2 + y^2 = R^2,
    ``certified_support_patch_frame``), which is the point trim membership
    classifies against the projected trim. None where no bound is available
    (another curve type or support, or an uncertified stored frame). Used to
    make the curve-on-support interval branch's trim events complete.

    The ideal cylinder (axis line and radius) gives rho_i = |Pi w| for
    w = P - origin; the patch gives rho_p = |M w| with M the first two rows of
    the frame inverse. rho_p^2 - rho_i^2 = w^T (M^T M - Pi) w, bounded by the
    exact Frobenius norm of that rational matrix times |w|^2, so the patch
    radius range follows from the ideal one; |P - S| <= |rho_p - R| k with k
    the frame factor of ``_offset_bound``. An exactly orthonormal stored frame
    gives a zero matrix and k = 1: the ideal bound, unchanged.

    Rounding margin (owner decision 39, stated ulp margin as in decisions
    19/25): membership does not see the authored edge itself. A trim Arc is
    bound as its stored, rounded ``EllipticArc`` (``freeze_edge``), and the
    interval branch classifies the query curve at float evaluations
    (``sample_arc`` / ``sample_straight``). ``_rounding_margin`` bounds how far
    either lies from the authored edge; the radial range is widened by it and
    the bound grows by the patch projection's Lipschitz constant times it.

    ``margins``: an optional dict the caller keeps for one query (``_rounding_margin_of``).
    """
    from .r4_angular_patch import AngularPatchRefusal, certified_support_patch_frame

    ideal = _ideal_radial_range(model, edge_id, support)
    if ideal is None:
        return None
    rho_lo, rho_hi, reach_sq, radius = ideal
    margin = _rounding_margin_of(model, edge_id, margins)
    if margin is None:
        return None
    if margin:
        # Every point within ``margin`` of the authored edge: the ideal radius
        # is 1-Lipschitz in world distance, |w| grows by at most the margin.
        rho_lo, rho_hi = max(rho_lo - margin, Fraction(0)), rho_hi + margin
        reach_sq = (_sqrt_bounds(reach_sq)[1] + margin) ** 2
    try:
        frame, inverse = certified_support_patch_frame(support, entities=(edge_id,))
    except AngularPatchRefusal:
        return None
    axis = tuple(exact(float(v)) for v in support.axis)
    axis_sq = _dot(axis, axis)
    rows = (tuple(inverse[0]), tuple(inverse[1]))
    spread_sq = Fraction(0)
    for i in range(3):
        for j in range(3):
            patch = sum((row[i] * row[j] for row in rows), Fraction(0))
            ideal_entry = (i == j) - axis[i] * axis[j] / axis_sq
            spread_sq += (patch - ideal_entry) ** 2
    if spread_sq:
        spread = _sqrt_bounds(spread_sq)[1] * reach_sq      # bound of |rho_p^2 - rho_i^2|
        rho_lo = _sqrt_bounds(max(rho_lo * rho_lo - spread, Fraction(0)))[0]
        rho_hi = _sqrt_bounds(rho_hi * rho_hi + spread)[1]
    gap = max(rho_hi - radius, radius - rho_lo, Fraction(0))
    a, b = frame[0], frame[1]
    k_squared = max(_dot(a, a), _dot(b, b)) + abs(_dot(a, b))
    bound = gap if k_squared == 1 else _sqrt_bounds(gap * gap * k_squared)[1]
    if not margin:
        return bound
    # The patch projection S(P) = origin + F phi(G (P - origin)), with
    # phi(x, y, z) = (R x / rho, R y / rho, z), is Lipschitz with constant
    # |F| |G| max(1, R / rho_min) on the margin neighbourhood (Frobenius
    # norms bound the spectral ones), so a stored or evaluated point within
    # the margin of the authored edge has its projection within
    # lipschitz * margin of the authored edge's projection.
    if rho_lo <= 0:
        return None
    f_sq = sum((_dot(column, column) for column in frame), Fraction(0))
    g_sq = sum((_dot(row, row) for row in inverse), Fraction(0))
    lipschitz = _sqrt_bounds(f_sq * g_sq)[1] * max(Fraction(1), radius / rho_lo)
    return bound + lipschitz * margin


def _ideal_radial_range(model, edge_id, support):
    """(rho_lo, rho_hi, |w|^2 upper bound, R) of an Arc or Straight edge about a
    Cylinder's ideal axis line, in exact rationals; None where unavailable."""
    from .curves import Arc, Straight

    if type(support) is not Cylinder:
        return None
    edge = model.edges[edge_id]
    origin = tuple(exact(float(v)) for v in support.origin)
    axis = tuple(exact(float(v)) for v in support.axis)
    axis_sq = _dot(axis, axis)
    radius = exact(float(support.radius))
    if axis_sq == 0 or radius <= 0:
        return None

    def radial_sq(vector):
        along = _dot(vector, axis)
        return _dot(vector, vector) - along * along / axis_sq

    if type(edge.curve) is Straight:
        p0, p1 = (tuple(exact(float(v)) - o for v, o in zip(model.vertex_position(vertex), origin, strict=True))
                  for vertex in (edge.start, edge.end))
        d = tuple(q - p for p, q in zip(p0, p1, strict=True))
        a, b, c = radial_sq(d), 2 * (_dot(p0, d) - _dot(p0, axis) * _dot(d, axis) / axis_sq), radial_sq(p0)
        values = [c, a + b + c]
        if a > 0 and 0 < -b / (2 * a) < 1:
            t = -b / (2 * a)
            values.append(a * t * t + b * t + c)
        low, high = min(values), max(values)
        rho_lo, rho_hi = _sqrt_bounds(max(low, Fraction(0)))[0], _sqrt_bounds(max(high, Fraction(0)))[1]
        return rho_lo, rho_hi, max(_dot(p0, p0), _dot(p1, p1)), radius
    if type(edge.curve) is Arc:
        from .curved_intersections import _exact_circumcircle

        points = tuple(model.vertex_position(v) for v in (edge.start, edge.curve.via_vertex, edge.end))
        circle = _exact_circumcircle(points)
        if circle is None:
            return None
        center, _radial, circle_sq, normal, normal_sq = circle
        shift = tuple(c - o for c, o in zip(center, origin, strict=True))
        offset_sq = radial_sq(shift)
        tilt_sq = _dot(normal, axis) ** 2 / (normal_sq * axis_sq)   # (n.a)^2 for unit n, a
        offset = _sqrt_bounds(max(offset_sq, Fraction(0)))[1]
        circle_hi = _sqrt_bounds(circle_sq)[1]
        reach_lo = _sqrt_bounds(circle_sq * tilt_sq)[0]
        rho_lo, rho_hi = max(Fraction(0), reach_lo - offset), circle_hi + offset
        far = _sqrt_bounds(_dot(shift, shift))[1] + circle_hi
        return rho_lo, rho_hi, far * far, radius
    return None

#: Stated float-evaluation bounds (owner decision 39; platform-tested in
#: tests/test_r4_query_trim.py). ``sample_arc`` computes
#: c + R (cos(phi) e1 + sin(phi) e2) in binary64 with numpy's cos and sin,
#: which are assumed within 1 ulp (|error| <= 2^-52 for |value| <= 1); with
#: |e1_i|, |e2_i| <= 1 + 2^-50 the products, sum, scaling and centre addition
#: then give |error_i| <= 2^-48 (R + |c_i|). The stated bound doubles it.
#: ``sample_straight`` computes a + t (b - a), |error_i| <= 2^-51 (|a_i| + |b_i|)
#: with correctly rounded operations only; stated with a factor 4.
_ARC_EVALUATION_BOUND = Fraction(1, 2**47)
_LINE_EVALUATION_BOUND = Fraction(1, 2**49)


def _rounding_margin_of(model, edge_id, margins=None):
    """``_rounding_margin`` (None on failure), kept per edge in ``margins``, a dict the caller passes
    for one query (no module-level store: the planning capture refuses a weak cache of models, see
    tests/test_r4_planning_module_state.py). The key holds the curve object and the exact stored
    vertex positions it is a function of, so a moved vertex or replaced curve misses."""
    edge = model.edges[edge_id]
    vertices = (edge.start, edge.end) + ((edge.curve.via_vertex,) if hasattr(edge.curve, "via_vertex") else ())
    key = (edge.curve, tuple(tuple(float(x) for x in model.vertex_position(v)) for v in vertices))
    cache = {} if margins is None else margins
    cached = cache.get(edge_id)
    if cached is not None and cached[0] == key:
        return cached[1]
    try:
        margin = _rounding_margin(model, edge_id)
    except (GeometryError, ValueError, ZeroDivisionError, OverflowError, _BudgetExhausted):  # _NotEvaluable is a _BudgetExhausted
        margin = None
    cache[edge_id] = (key, margin)
    return margin


def event_box_margin(model, first_edge_id, second_edge_id, margins=None):
    """Float upper bound of the two edges' rounding margins summed, for the
    trim-event box pruning. Only called where ``support_deviation_bound`` held
    for both edges, so both margins exist (``margins`` as there)."""
    total = _rounding_margin_of(model, first_edge_id, margins) + _rounding_margin_of(model, second_edge_id, margins)
    return math.nextafter(float(total), math.inf)


def _rounding_margin(model, edge_id):
    """Exact upper bound of the distance from the authored edge of every point
    membership may use in its place; None where no bound is available.

    Straight: the trim is bound from the exact vertices (no rounding); a query
    point is ``sample_straight`` at a float parameter (stated bound above).

    Arc: the authored arc is the exact circle through the three stored
    vertices (``_exact_circumcircle``), centre h, U = a - h,
    V = n x U / |n|, swept counter-clockwise about n = ab x ac from a through
    the via point to the end, angle s in (0, 2 pi). A stored arc
    c' + cos(phi) u' + sin(phi) v', phi = alpha' + tau s', tau in [0, 1],
    lies within |c' - h| + sqrt(|u' - U|^2 + |v' - V|^2) + R (|alpha'| + |s' - s|)
    of the authored point at tau s (Cauchy-Schwarz on the axes; the arc is
    R-Lipschitz in its angle), and that pairing is symmetric. It is applied,
    in exact rationals, to the stored ``EllipticArc`` of ``freeze_edge`` (trim
    membership; its reversed use has the same point set) and to the exact
    ``ArcFrame`` (centre, R e1, R e2, sweep) plus the stated ``sample_arc``
    evaluation bound (query points). |v' - V|^2 = X - 2 w / |n| with
    X = |v'|^2 + R^2 and w = v'.(n x U) is evaluated as
    (X^2 - 4 w^2 / |n|^2) / (X + 2 w / |n|) so it does not cancel; s comes from
    an exact atan2 enclosure (no platform assumption). A float sweep on the
    other branch or an end angle within the enclosure of the cut gives a large
    margin or None, never a smaller one.
    """
    from .arrangement_geometry import freeze_edge
    from .curves import Arc, Straight

    edge = model.edges[edge_id]
    if type(edge.curve) is Straight:
        ends = (model.vertex_position(edge.start), model.vertex_position(edge.end))
        return _LINE_EVALUATION_BOUND * sum((abs(exact(float(a))) + abs(exact(float(b))) for a, b in zip(*ends, strict=True)),
                                            Fraction(0))
    if type(edge.curve) is not Arc:
        return None
    from .curved_intersections import _exact_circumcircle

    points = tuple(model.vertex_position(v) for v in (edge.start, edge.curve.via_vertex, edge.end))
    circle = _exact_circumcircle(points)
    if circle is None:
        return None
    center, radial, circle_sq, normal, normal_sq = circle
    end = tuple(exact(float(x)) - c for x, c in zip(points[2], center, strict=True))
    turned = _cross(normal, radial)                   # |n| V, exact
    engine = Canonical(1)
    norm = engine.sqrt(engine.box(normal_sq))
    angle = engine.atan2(engine.box(_dot(end, turned)), engine.mul(engine.box(_dot(end, radial)), norm))
    if angle.hi <= 0:
        angle = engine.add(angle, engine.mul(engine.pi(), engine.box(2)))
    if angle.lo <= 0:
        return None
    radius_hi = _sqrt_bounds(circle_sq)[1]
    norm_lo, norm_hi = _sqrt_bounds(normal_sq)

    def margin(c, u, v, alpha, sweep):
        """The bound above for exact rational c, u, v, alpha, sweep."""
        dc = tuple(p - q for p, q in zip(c, center, strict=True))
        shift = _sqrt_bounds(_dot(dc, dc))[1]
        du = tuple(p - q for p, q in zip(u, radial, strict=True))
        squared = _dot(v, v) + circle_sq
        w = _dot(v, turned)
        if w > 0:
            dv = (squared * squared - 4 * w * w / normal_sq) / (squared + 2 * w / norm_hi)
        else:
            dv = squared - 2 * w / norm_lo
        axes = _sqrt_bounds(_dot(du, du) + max(dv, Fraction(0)))[1]
        turn = max(abs(sweep - angle.lo), abs(sweep - angle.hi))
        return shift + axes + radius_hi * (abs(alpha) + turn)

    def rational(vector):
        return tuple(exact(float(x)) for x in vector)

    stored = freeze_edge(model, edge_id)
    kept = margin(rational(stored.center), rational(stored.u_vector), rational(stored.v_vector),
                  exact(float(stored.start_angle)), exact(float(stored.sweep_angle)))
    frame = model.arc_frame(edge_id)
    radius, center_f = exact(float(frame.radius)), rational(frame.center)
    # sample_arc scales the unit axes after the cos/sin combination: the exact
    # frame uses the exact products R e1, R e2, the rounding is in the stated bound.
    e1, e2 = (tuple(radius * x for x in rational(vector)) for vector in (frame.e1, frame.e2))
    evaluated = margin(center_f, e1, e2, Fraction(0), exact(float(frame.sweep))) + _ARC_EVALUATION_BOUND * sum(
        (radius + abs(c) for c in center_f), Fraction(0))
    return max(kept, evaluated)


def _cross(first, second):
    return (first[1] * second[2] - first[2] * second[1], first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0])


def _dot(first, second):
    return sum((a * b for a, b in zip(first, second, strict=True)), Fraction(0))
