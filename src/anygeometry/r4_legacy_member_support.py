"""Certify main's published member/cylinder support answers (R4 item E2).

The default member route keeps main's floating-point answers bit-identical and
proves them here against the exact stored data (binary64 curve and cylinder
values read as rationals); where the proof fails the answer becomes a typed
refusal instead of a different number.

Contract of the two answers of ``member_arrangements._support_roots`` on a
cylinder:

* ``None`` ("the curve lies on the support within the tolerance") is a
  whole-curve certificate: the exact radial distance of every curve point lies
  in the length band ``[R - tol, R + tol]``.  This is the band as a length,
  not main's symmetric band of the squared distance, which admitted radial
  errors above ``tol`` on the inner side.
* A tuple of strictly increasing stations is in order-preserving one-to-one
  correspondence with runs of consecutive exact distinct roots of the support
  equation, covering every root not certainly outside ``[0, 1]`` (a run of
  several roots is a contact cluster that main rounded into one station, such
  as a line passing 1e-16 from a cone apex; the bound below then holds for every
  curve point from the run's first to its last root, so no excursion is
  hidden); a root whose enclosure reaches below 0 (above 1) may only be matched
  by the station 0 (1), which is main's clamp to the end.  Each published station ``p`` and its root
  ``rho`` satisfy, for every root of the station's run, the rounding-cell rule
  (owner decisions 120-123, rule S1-b)
  ``sum_i max(0, |C_i(p)_published - C_i(rho)| - ulp(C_i(rho))/2) <= tol``,
  evaluated exactly (``Fraction``; the contact ``C(rho)`` by a proved
  enclosure, each coordinate's half ulp taken at the enclosure's smallest
  magnitude), where ``C(p)_published`` is the float evaluation of the curve at
  ``p`` (the world point the member route publishes) read as a rational: the
  published point lies within ``tol`` (L1) of the binary64 rounding cell of the
  exact contact.  Each coordinate forgives only its own half ulp; there is no
  scale-wide rounding allowance, so no coordinate (axial or otherwise) pays for
  another's error.  The branch matcher uses the same rule with its reach
  (``scale*tol``, the fold/grazing window ``FOLD_GRAZING_BOUND_SCALE*tol``).
  Consequence (owner decision 123): at ``tol == 0`` a station that main
  rounded off the exact contact's rounding cell is refused, not published.
  The same snapshot of the R4 context state (``solve_contexts``) is read by a
  whole solve and its certification; it ends with the solve (also in contexts
  copied during it), and the caller's callbacks run without it.

Publication approximation of the quadric route (``curve_quadric_roots``): there
``None`` is proved against main's first-order band ``|Q(C)| <= tol*|grad Q(C)|``,
not the length band.  For a cylinder-kind support (radius ``r``, radial distance
``rho``, ``Q = rho^2 - r^2``) that band is exactly ``sqrt(r^2+tol^2) - tol <= rho
<= sqrt(r^2+tol^2) + tol``: its inner edge is inside ``[r-tol, r+tol]``, its outer
edge is beyond it by ``sqrt(r^2+tol^2) - r < tol^2/(2r)``, which is at most
``tol/16`` inside the supported input range ``r >= 8*tol`` (owner decisions 70 and
75).  Outside that range the excess is not bounded by ``tol/16``.  This statement is about cylinder-kind
supports only.

Any failure inside a proof (overflow, an unseparated root, a budget) is the
typed refusal; a cancellation raised by the caller's ``check`` passes through
unchanged.

No float midpoint of a root bracket is published: the published stations are
main's floats, only checked here.

Scope (contract C, owner decision 184): where the member curve is an
intersection-curve branch, "curve point" and "this branch" above mean the exact
curve (the exact branch over the stored chart), not the float points its
``evaluate()`` returns, which may lie off the supports on some fold charts.  A
numerical promise about points handed out is made only by
``evaluate_checked`` (``anygeometry.checked_evaluation``), point by point.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from fractions import Fraction
from itertools import combinations
from math import comb, inf, isfinite, nextafter, sqrt

from . import exact_predicates as _predicates
from .analytic_roots import isolate_real_roots
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, _pi_cache_key, exact_vector
from .r4_support_events import (R4SupportRefusal, _harmonic_coefficients, _power_coefficients, bezier_power,
                                _radial_data, _radial_point)

UNIT_ROUNDOFF = Fraction(1, 2**53)
ROUNDING_ULPS = 64
ROOT_WIDTH = Fraction(1, 2**90)
BAND_DEPTH = 12
#: Main's end window of the member roots (32 eps): a root this close beyond an end was main's to publish.
END_WINDOW = Fraction(32, 2**52)
#: Chart boxes the branch band proof (decision 61) may examine before it refuses (the 16 pieces included).
BAND_BOXES = 4096


class R4MemberSupportRefusal(R4SupportRefusal):
    """Main's member/cylinder support answer could not be proved."""


class _NoCorrespondence(R4MemberSupportRefusal):
    """Main's branch stations do not correspond to the exact roots: the one refusal exact stations may replace."""


def _refuse(reason):
    raise R4MemberSupportRefusal(f"member support: {reason}")


#: ``(angular patch, trim membership)`` state snapshotted once at the entry of a solve (``solve_contexts``).
#: Every context read of the solve and of its certification uses it, so a cancellation callback that toggles
#: a context mid-solve cannot mix the two states' acceptance rules (Codex round 7).  A ContextVar: per thread.
#: The variable holds a per-solve ``_SolveSnapshot`` object, never a bare state: the solve marks it finished on
#: exit, and a finished snapshot is ignored, so a context copied during the solve (``copy_context``) does not
#: carry the solve's state past its end (Codex round 8).  The caller's callbacks (``outside_solve``) run with no
#: snapshot at all: a query the callback makes is a new solve that reads the live state.
_SOLVE_CONTEXTS = ContextVar("r4_member_solve_contexts", default=None)


class _SolveSnapshot:
    """One solve's ``(angular patch, trim membership)`` state; ``finished`` once the solve has returned."""
    __slots__ = ("state", "finished")

    def __init__(self, state):
        self.state, self.finished = tuple(state), False


def live_r4_contexts():
    """The live ``(angular patch, trim membership)`` switch state (no snapshot)."""
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled
    return bool(angular_patch_enabled()), bool(trim_membership_enabled())


def _active_snapshot():
    snapshot = _SOLVE_CONTEXTS.get()
    return None if snapshot is None or snapshot.finished else snapshot


def r4_contexts():
    """The running solve's snapshot when one is active, else the live state."""
    snapshot = _active_snapshot()
    return live_r4_contexts() if snapshot is None else snapshot.state


@contextmanager
def solve_contexts(state=None):
    """Snapshot the R4 context state for one solve (``state`` or the live one); an active snapshot is kept."""
    active = _active_snapshot()
    if active is not None:
        yield active.state
        return
    snapshot = _SolveSnapshot(live_r4_contexts() if state is None else state)
    token = _SOLVE_CONTEXTS.set(snapshot)
    try:
        yield snapshot.state
    finally:
        snapshot.finished = True                    # copies of this context made during the solve drop it too
        _SOLVE_CONTEXTS.reset(token)


def outside_solve(callback):
    """``callback`` run with no solve snapshot: a caller's cancellation check is not part of the solve, so a
    query it makes (reentrant) reads the live state, and a context it copies holds no snapshot.  It runs without
    the attempt's band walks (``_arrangement_band_scope``) too: a query it makes reuses nothing of the attempt."""
    if callback is None:
        return None

    def unsnapshotted(*args, **kwargs):
        if _SOLVE_CONTEXTS.get() is None and _BAND_WALKS.get() is None:
            return callback(*args, **kwargs)
        tokens = ((_SOLVE_CONTEXTS, _SOLVE_CONTEXTS.set(None)), (_BAND_WALKS, _BAND_WALKS.set(None)))
        try:
            return callback(*args, **kwargs)
        finally:
            for variable, token in reversed(tokens):
                variable.reset(token)
    return unsnapshotted


#: The completed band walks of one arrangement attempt (``_arrangement_band_scope``): a per-attempt ``_BandWalks``
#: store, or ``None`` (the default, and every standalone query).  Like the solve snapshot it is a ContextVar holding
#: an object that is marked finished (and emptied) on exit, so a context copied during the attempt keeps nothing
#: past its end, and the caller's callbacks (``outside_solve``) run without it.
_BAND_WALKS = ContextVar("r4_member_band_walks", default=None)
#: Most whole band walks one attempt keeps (each is at most ``BAND_BOXES`` small integers).
_BAND_WALKS_LIMIT = 16


class _BandWalks:
    """One attempt's completed band walks: ``{fingerprint: per-box decided level}``; ``finished`` after the attempt."""
    __slots__ = ("traces", "pins", "finished")

    def __init__(self):
        # ``pins`` keep alive the objects whose ``id`` is part of a stored key (see ``_band_fingerprint``)
        self.traces, self.pins, self.finished = {}, [], False


def _active_band_walks():
    store = _BAND_WALKS.get()
    return None if store is None or store.finished else store


@contextmanager
def _arrangement_band_scope(reuse=True):
    """Isolate the completed proofs of one arrangement attempt, including from any enclosing attempt.

    An explicit predicate budget masks the parent store without opening a new one. Clear the store on exit
    so a copied context cannot retain the proofs when the attempt ends or is cancelled.
    """
    store = _BandWalks() if reuse else None
    token = _BAND_WALKS.set(store)
    try:
        yield store
    finally:
        if store is not None:
            store.finished = True
            store.traces.clear()
            store.pins.clear()
        _BAND_WALKS.reset(token)


def _outside_band_walks(callback):
    """``callback`` run without the band-walk store only: the solve snapshot stays as the caller has it (unlike
    ``outside_solve``, which serves the member proofs' callbacks).  Reentrant; exceptions pass through unchanged."""
    if callback is None:
        return None

    def without_walks(*args, **kwargs):
        if _BAND_WALKS.get() is None:
            return callback(*args, **kwargs)
        token = _BAND_WALKS.set(None)
        try:
            return callback(*args, **kwargs)
        finally:
            _BAND_WALKS.reset(token)
    return without_walks


def _r4_contexts_off():
    """Both opt-in R4 contexts (angular patch, trim membership) are off: owner decision 111 scope (read from
    the solve's snapshot when one is active)."""
    return not any(r4_contexts())


def _poll(check):
    check()
    return False


def _l1(vector):
    return sum(abs(value) for value in vector)


def _band(support, tolerance):
    radius = Fraction(support.radius)
    tol = _scalar(tolerance)
    if tol < 0:
        _refuse("negative tolerance")
    upper = tol*(2*radius+tol)
    lower = None if tol >= radius else tol*tol-2*radius*tol
    return lower, upper


def _outside(value, lower, upper):
    return (upper is not None and value > upper) or (lower is not None and value < lower)


# -- polynomial curves (lines and Bezier paths) ---------------------------------

def _bernstein(coefficients):
    degree = len(coefficients)-1
    return tuple(sum(coefficients[k]*Fraction(comb(i, k), comb(degree, k)) for k in range(i+1))
                 for i in range(degree+1))


def _prove_polynomial_band(coefficients, lower, upper, check):
    if not any(coefficients):
        return
    pending = [(0, _bernstein(coefficients))]
    while pending:
        depth, values = pending.pop()
        check()
        if (upper is None or max(values) <= upper) and (lower is None or min(values) >= lower):
            continue
        if _outside(values[0], lower, upper) or _outside(values[-1], lower, upper):
            _refuse("the curve leaves the tolerance band of the support, not on support within tolerance")
        if depth == BAND_DEPTH:
            _refuse("the whole-curve support band is not decided")
        levels = [values]
        while len(levels[-1]) > 1:
            levels.append(tuple((x+y)/2 for x, y in zip(levels[-1], levels[-1][1:])))
        pending.append((depth+1, tuple(row[-1] for row in reversed(levels))))
        pending.append((depth+1, tuple(row[0] for row in levels)))


def _polynomial_roots(coefficients, check):
    if not any(coefficients):
        _refuse("the curve lies exactly on the support but finite stations were published")
    boxes = _separated(Box(root.lower, root.upper) for root in isolate_real_roots(
        coefficients, interval=(-1, 2), tolerance=ROOT_WIDTH,
        cancellation_check=lambda: _poll(check)))

    def sign(parameter):
        value = _value(coefficients, parameter)
        return (value > 0)-(value < 0)
    return _split_at_ends(boxes, sign)


def _value(coefficients, parameter):
    total = Fraction(0)
    for coefficient in reversed(coefficients):
        total = total*parameter+coefficient
    return total


def _split_at_ends(boxes, sign):
    """Decide on which side of the curve end 0 or 1 a straddling root box lies.

    ``sign(t)`` is the exactly decided sign of the support equation at ``t``, or
    None when undecided; an undecided box stays straddling (matched only by the
    clamp station). Each box holds exactly one distinct root.
    """
    result = []
    for box in boxes:
        for end in (0, 1):
            if box.lo < end < box.hi:
                at_end = sign(Fraction(end))
                if at_end == 0:
                    box = Box(Fraction(end), Fraction(end))
                elif at_end is not None:
                    low, high = sign(box.lo), sign(box.hi)
                    if low is not None and low != 0 and low != at_end:
                        box = Box(box.lo, Fraction(end))
                    elif high is not None and high != 0 and high != at_end:
                        box = Box(Fraction(end), box.hi)
        result.append(box)
    return tuple(result)


def _separated(boxes):
    boxes = tuple(sorted(boxes, key=lambda box: (box.lo, box.hi)))
    if any(not a.hi < b.lo for a, b in zip(boxes, boxes[1:])):
        _refuse("exact root enclosures are not separated")
    return boxes


# -- elliptic arcs ----------------------------------------------------------------

def _harmonic_value(engine, coefficients, angle):
    c0, c1, s1, c2, s2 = coefficients
    sine, cosine = engine.sincos(angle)
    sine2, cosine2 = engine.sincos(2*angle)
    return engine.add(c0, engine.add(
        engine.add(engine.mul(c1, cosine), engine.mul(s1, sine)),
        engine.add(engine.mul(c2, cosine2), engine.mul(s2, sine2))))


def _prove_harmonic_band(coefficients, start, end, lower, upper, check):
    if not any(coefficients):
        return
    total = sum(map(abs, coefficients))
    if total <= upper and (lower is None or -total >= lower):
        return
    c0, c1, s1, c2, s2 = coefficients
    derivative = abs(c1)+abs(s1)+2*(abs(c2)+abs(s2))
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            for count in (16, 32, 64, 128):
                step = (end-start)/count
                high, low = None, None
                for i in range(count+1):
                    check()
                    value = _harmonic_value(engine, coefficients, start+i*step)
                    if value.lo > upper or (lower is not None and value.hi < lower):
                        _refuse("the arc leaves the tolerance band of the support, not on support within tolerance")
                    high = value.hi if high is None else max(high, value.hi)
                    low = value.lo if low is None else min(low, value.lo)
                slack = derivative*step/2
                if high+slack <= upper and (lower is None or low-slack >= lower):
                    return
        except _BudgetExhausted:
            continue
    _refuse("the whole-arc support band is not decided")


def _arc_roots(coefficients, start, sweep, check):
    from .r4_support_events import lifted_harmonic_roots

    if not any(coefficients):
        _refuse("the arc lies exactly on the support but finite stations were published")
    # Fail-closed limit: roots are sought only 1/8 of the sweep beyond each end. On a very short
    # arc (sweep far below tol/speed) a contact that main clamps onto an end can lie further out,
    # so its station has no root to match and the answer is a typed refusal.
    extension = Fraction(1, 8)
    boxes = lifted_harmonic_roots(coefficients, start-extension*sweep, sweep*(1+2*extension), check)
    scale = 1+2*extension
    boxes = _separated(Box(box.lo*scale-extension, box.hi*scale-extension) for box in boxes)

    def sign(parameter):
        for level in range(L_MAX+1):
            try:
                value = _harmonic_value(Canonical(level), coefficients, start+sweep*parameter)
            except _BudgetExhausted:
                continue
            if value.lo > 0 or value.hi < 0:
                return 1 if value.lo > 0 else -1
        return None
    return _split_at_ends(boxes, sign)


def _arc_point_boxes(center, u, v, angle, hi=None):
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            sine, cosine = engine.sincos(engine.box(angle, hi))
            return tuple(engine.add(c, engine.add(engine.mul(a, cosine), engine.mul(b, sine)))
                         for c, a, b in zip(center, u, v, strict=True))
        except _BudgetExhausted:
            continue
    _refuse("an arc point has no enclosure")


# -- correspondence ---------------------------------------------------------------

def _half_ulp(magnitude):
    """Exactly half the binary64 ulp at the magnitude ``magnitude >= 0`` (subnormal spacing below 2^-1022)."""
    m = Fraction(magnitude)
    if m < Fraction(1, 2**1022):
        return Fraction(1, 2**1075)
    exponent = m.numerator.bit_length()-m.denominator.bit_length()
    if Fraction(2)**exponent > m:
        exponent -= 1                                   # floor(log2 m)
    return Fraction(2)**(min(exponent, 1023)-53)


class _Residual:
    """A station's residual to an exact contact (enclosure): per world coordinate an upper bound ``errors[i]``
    of ``|P_i - C_i|`` and a lower bound ``magnitudes[i]`` of ``|C_i|`` over the enclosure, plus an L1
    ``slack`` the enclosure adds on top of the coordinates (e.g. the curve's motion across a root bracket).
    A plain slotted class without annotations: the planning ledger admits no annotation closures."""
    __slots__ = ("slack", "errors", "magnitudes")

    def __init__(self, slack, errors, magnitudes):
        self.slack, self.errors, self.magnitudes = slack, tuple(errors), tuple(magnitudes)

    def distance(self):
        """Upper bound of the L1 distance ``|P - C|_1``."""
        return self.slack+sum(self.errors)

    def excess(self):
        """Upper bound of ``sum_i max(0, |P_i - C_i| - ulp(C_i)/2)``: how far (L1) ``P`` lies beyond the
        binary64 rounding cell of the exact contact.  Each coordinate forgives only its own half ulp, taken
        at the smallest magnitude of the enclosure (fail closed)."""
        return self.slack+sum(max(Fraction(0), e-_half_ulp(m)) for e, m in zip(self.errors, self.magnitudes))


def _excess(bound):
    """``_Residual.excess``; a plain ``(distance, ...)`` residual has no per-coordinate data: its distance."""
    return bound.excess() if isinstance(bound, _Residual) else Fraction(bound[0])


def _match(published, roots, tolerance, radius, residual, check):
    """Order-preserving one-to-one correspondence of main's stations and exact roots.

    ``residual(station, root)`` returns a ``_Residual`` of the published world point
    at ``station`` against the exact contact (or a plain ``(distance, ...)`` tuple,
    then read without rounding forgiveness).  A pairing is accepted iff
    ``_Residual.excess() <= tolerance`` exactly (owner decision 122a, rule S1-b).
    ``radius`` is unused (kept for the call signature).
    """
    published = tuple(published)
    if any(not 0 <= station <= 1 for station in published):
        _refuse("published station lies outside the curve")
    if any(not a < b for a, b in zip(published, published[1:])):
        _refuse("published stations are not strictly increasing")

    def optional(root):
        return root.hi < 0 or root.lo > 1

    cache = {}

    def within(station, box):
        try:
            bound = residual(station, box)
        except R4MemberSupportRefusal:
            return False  # no enclosure for this pairing: another pairing may still prove the answer
        # rule S1-b: the published point lies within ``tol`` (L1) of the binary64 rounding cell of the exact
        # contact; no scale-wide allowance, so no coordinate (axial or not) pays for another's error
        return _excess(bound) <= tolerance

    def fits(i, j):
        if (i, j) not in cache:
            check()
            station, root = published[i], roots[j]
            # a root that may lie beyond an end is only matched by main's clamp station
            if (root.lo < 0 and station != 0) or (root.hi > 1 and station != 1):
                # Owner decision 111: with both R4 contexts off, a contact wholly beyond an end but inside main's
                # own 32 eps end window (no station is owed to it) may also stand behind any station within the
                # bound: main's float root of a contact 5e-18 past the end lands at 1 - 2 ulp, its point 2e-16
                # from the exact contact.  Farther exterior roots keep the clamp rule (Codex r1).
                # The station itself must lie in the same end window (Codex R2): a coordinate-scaled distance
                # allowance alone would let an interior station stand for the exterior root.
                beyond = (-END_WINDOW <= root.lo and root.hi < 0 and station <= END_WINDOW
                          or 1 < root.lo and root.hi <= 1+END_WINDOW and station >= 1-END_WINDOW)
                cache[i, j] = beyond and _r4_contexts_off() and within(station, root)
            else:
                cache[i, j] = within(station, root)
        return cache[i, j]

    def run_fits(i, j, k):
        # the whole curve between the first and last root of a run stays within the bound
        if k == j:
            return True
        check()
        return within(published[i], Box(roots[j].lo, roots[k].hi))

    reachable = {(len(published), len(roots))}
    for j in range(len(roots)-1, -1, -1):
        if optional(roots[j]) and (len(published), j+1) in reachable:
            reachable.add((len(published), j))
    for i in range(len(published)-1, -1, -1):
        for j in range(len(roots)-1, -1, -1):
            if (i, j+1) in reachable and optional(roots[j]):
                reachable.add((i, j))
                continue
            # one station may stand for a run of consecutive roots: every curve point from
            # the first to the last root of the run lies within the station's bound
            k = j
            while k < len(roots) and fits(i, k):
                if (i+1, k+1) in reachable and run_fits(i, j, k):
                    reachable.add((i, j))
                    break
                k += 1
    if (0, 0) not in reachable:
        _refuse("published stations do not correspond to the exact roots within the bound")


BRANCH_BOUND_SCALE = 4
"""Decision 49: a branch station is main's publication of an exact contact when its point lies within
``BRANCH_BOUND_SCALE * tolerance`` (L1, plus rounding) of the contact.  Main accepts a station whose
first-order implicit distance to ``other`` is at most ``tolerance`` (Euclidean); along a curve that
crosses ``other`` at an angle ``theta`` that is ``tolerance / sin(theta)`` from the contact, and L1 is
at most ``sqrt(3)`` times Euclidean, so 4 covers every crossing steeper than ``asin(sqrt(3)/4)``
(about 26 degrees).  Beyond it the answer is the typed refusal, except for the stations of decision 67
(``FOLD_GRAZING_BOUND_SCALE``)."""


FOLD_GRAZING_BOUND_SCALE = 16
"""Decision 67 (amends 62 and 65): a fold-end or grazing station is published when its point is proved
within ``FOLD_GRAZING_BOUND_SCALE * tolerance`` (L1, plus rounding) of the one exact contact it stands
for (the distance bound, proved from the contact's enclosure).

Eligibility, not part of that bound: fold-end is station 0 or 1 at a chart end declared a fold by the
parameterization (the contact may then be a ghost of decision 62); grazing is a station whose point
satisfies ``Q^2 <= (tolerance + rounding)^2 |grad Q|^2`` exactly, in world space, for the other support's
stored (or authored cone) equation.  That is not main's float test in the reference frame: a station of a
transformed curve inside main's band but outside this one keeps ``BRANCH_BOUND_SCALE``.

The wider bound serves one station for one contact (a run of contacts and a contact published twice keep
``BRANCH_BOUND_SCALE``), and only the station's nearest one: every other common point of the two
equations on the first support's rulings, anywhere on them (either branch, inside the chart or not; a
complex pair by its real part), is proved farther from the station than ``NEAREST_SLACK`` times the
distance bound to the paired contact.  So a station main made for a nearer neighbour is not counted for a
contact main missed.  The limit of that statement is the slack: of two contacts equally far to 1 part in
1024 (main's one station midway, e.g. either side of a chart end), the station may stand for either."""


NEAREST_SLACK = Fraction(1023, 1024)


FOLD_REACH = Fraction(1, 2**20)
"""Decision 62: how close (in the normalized chart) to a chart end a no-contact root (sibling branch or
complex point, see ``_certify_branch``) must lie for that end's station to stand for it."""


def _match_branch(published, roots, tolerance, residual, check, scale=None, ghosts=frozenset(),
                  fold_end=None, grazing=None, nearest=None, retry=True, bind=None, isolated=None):
    """``_match`` for branch stations (decision 49): one root may be published by consecutive stations
    (main keeps polished candidates of both branches that land within its 64 eps dedupe of each other
    only when they differ), a root beyond a chart end may be published by any station within the
    bound, and the bound is ``scale * tolerance``.

    ``ghosts`` holds the ids of roots that are no contact of this branch (decision 62: the common root
    is on the sibling branch, or a complex point of this branch's ruling, at a chart-end fold): they
    need no station, and only the station at the chart end within ``FOLD_REACH`` of the root may stand
    for one, when its published point lies within the same bound of the (complex) contact.

    ``fold_end(station)`` and ``grazing(station)`` name the stations of decision 67, which may stand for
    one contact (a ghost: fold-end only) within ``FOLD_GRAZING_BOUND_SCALE * tolerance``, when
    ``nearest(station, root)`` proves no other contact is materially nearer (``NEAREST_SLACK``).

    Returns the stations to publish: ``published`` itself (the same object) when it corresponds, else, on
    the refusal path only and when ``isolated`` is given (decision 195), main's tuple less one station of
    decision 192 (see the retry below)."""
    original = published
    scale = BRANCH_BOUND_SCALE if scale is None else scale
    published = tuple(published)
    if any(not 0 <= station <= 1 for station in published):
        _refuse("published station lies outside the curve")
    if any(not a < b for a, b in zip(published, published[1:])):
        _refuse("published stations are not strictly increasing")
    bound = scale*Fraction(tolerance)

    if bind is None:
        def optional(root):
            return root.hi < 0 or root.lo > 1 or id(root) in ghosts
    else:
        # decision 192 re-match: the kept station alone covers every contact of the dropped one, all required
        kept, held = bind[0], frozenset(bind[1])
        held_ids = frozenset(id(roots[m]) for m in held)

        def optional(root):
            return id(root) not in held_ids and (root.hi < 0 or root.lo > 1 or id(root) in ghosts)

        def holds(i, j, k):
            # station i covers roots j..k: the kept station must cover all held roots, any other station none
            inside = sum(1 for m in held if j <= m <= k)
            return inside == len(held) if i == kept else inside == 0

    def at_end(station, root):
        end = Fraction(station)
        return end in (0, 1) and end-FOLD_REACH <= root.lo and root.hi <= end+FOLD_REACH

    cache, memo = {}, {}

    def within(station, box, reach=bound):
        try:
            excess = _excess(residual(station, box))
        except R4MemberSupportRefusal:
            return False
        return excess <= reach              # rule S1-b with the branch reach, as in ``_match``

    def fits_wide(i, j):
        if (i, j, "wide") not in cache:
            check()
            station, ghost = published[i], id(roots[j]) in ghosts
            named = fold_end is not None and fold_end(station) and (not ghost or at_end(station, roots[j]))
            if not named and not ghost:
                named = grazing is not None and grazing(station)
            cache[i, j, "wide"] = (named and within(station, roots[j], FOLD_GRAZING_BOUND_SCALE*Fraction(tolerance))
                                   and nearest is not None and nearest(station, roots[j]))
        return cache[i, j, "wide"]

    def fits(i, j):
        if (i, j) not in cache:
            check()
            if id(roots[j]) in ghosts and not at_end(published[i], roots[j]):
                cache[i, j] = False
            else:
                cache[i, j] = within(published[i], roots[j])
        return cache[i, j]

    def run_fits(i, j, k):
        # the span bound holds for every branch point from the run's first to its last root, so a ghost
        # inside a run is covered by it without being published (it needs no station)
        return k == j or within(published[i], Box(roots[j].lo, roots[k].hi))

    def ok(i, j, covered):
        key = (i, j, covered)
        if key in memo:
            return memo[key]
        if i == len(published):
            result = all(optional(roots[m]) or (m == j and covered) for m in range(j, len(roots)))
        elif j == len(roots):
            result = False
        else:
            result = (optional(roots[j]) or covered) and ok(i, j+1, False)
            if not result and not covered and fits_wide(i, j) and (bind is None or holds(i, j, j)):
                result = ok(i+1, j+1, False)        # decision 67: one station for one contact
            k = j
            while not result and k < len(roots) and (fits(i, k) or (k > j and id(roots[k]) in ghosts)):
                if run_fits(i, j, k) and (bind is None or holds(i, j, k)):
                    result = ok(i+1, k+1, False) or ok(i+1, k, True)
                k += 1
        memo[key] = result
        return result
    if ok(0, 0, False):
        return original
    if retry and isolated is not None:
        # decision 192: main may publish one simple contact twice (a no-contact seed polished towards it and
        # stopped short).  A station of a consecutive pair is dropped only when its whole contact neighbourhood
        # is already published by its neighbour: every non-ghost root within the wide bound of the dropped
        # station (inside the chart or not; the tripod's face 51 contact lies at 1 + 1.6e-17) lies within the
        # branch bound of the kept one, and the dropped one is a decision-67 station of one of them (fold-end
        # or grazing, within the wide bound, proved nearest).  The rest must then correspond as main's own
        # answer would, with all those roots required (never skipped as beyond a chart end) and covered by
        # the kept station and no other, so no contact loses its publication.  Decision 195: the scanned roots
        # need not hold every root main seeds from (its float windows and witnesses), so ``isolated`` must also
        # prove every other exact common point anywhere farther than the wide bound from the dropped station.
        # Exactly one such answer is published, else the refusal stands.
        # Documented limit (decision 196): "no contact loses its publication" is geometric.  A station main
        # seeded from a contact beyond the chart end (optional for every answer) and clipped or polished more
        # than the wide bound away from it may be dropped as a duplicate of a held contact; the contact a float
        # seed came from is not tracked (test_documented_limit_decision_196_...).
        wide = FOLD_GRAZING_BOUND_SCALE*Fraction(tolerance)
        answers = set()
        for i in range(len(published)-1):
            for drop, keep in ((i, i+1), (i+1, i)):
                near = [j for j in range(len(roots))
                        if id(roots[j]) not in ghosts and within(published[drop], roots[j], wide)]
                if not near or not all(fits(keep, j) for j in near) or not any(fits_wide(drop, j) for j in near):
                    continue
                if not isolated(published[drop], [roots[j] for j in near]):
                    continue
                reduced = published[:drop]+published[drop+1:]
                try:
                    _match_branch(reduced, roots, tolerance, residual, check, scale=scale, ghosts=ghosts,
                                  fold_end=fold_end, grazing=grazing, nearest=nearest, retry=False,
                                  bind=(keep if keep < drop else keep-1, near))
                except R4MemberSupportRefusal:
                    continue
                answers.add(reduced)
        if len(answers) == 1:
            return answers.pop()
    raise _NoCorrespondence("member support: published stations do not correspond to the exact roots within the bound")


# -- exact stations where main's do not correspond (decision 207 item 3) -------------

STATION_MERGE = 64*2.0**-52
"""Main's own dedupe of branch stations (64 eps in the chart parameter)."""


def _inverse_affine(transform):
    """The exact inverse of a stored affine matrix, as rational rows."""
    m = [[_scalar(v) for v in row] for row in transform]
    if m[3] != [0, 0, 0, 1]:
        _refuse("a branch transform must be affine")
    def cofactor(i, j):
        a, b = [k for k in range(3) if k != i], [k for k in range(3) if k != j]
        return (-1)**(i+j)*(m[a[0]][b[0]]*m[a[1]][b[1]]-m[a[0]][b[1]]*m[a[1]][b[0]])
    determinant = sum(m[0][j]*cofactor(0, j) for j in range(3))
    if not determinant:
        _refuse("a branch transform must be regular")
    inverse = [[cofactor(j, i)/determinant for j in range(3)] for i in range(3)]
    return [row+[-sum(row[j]*m[j][3] for j in range(3))] for row in inverse]+[[Fraction(0)]*3+[Fraction(1)]]


def _ruled_form(first, transform):
    """Exact world ``(M, l, c)`` of the quadric that holds the stored rulings of a ``RuledSupport``.

    A point is ``base + x e1 + y e2 + s axis`` with ``x^2 + y^2 = radius^2`` (cylinder) or ``(slope s)^2`` (cone
    about its apex), in the stored directions as they are: rounded ones are not unit, so the nominal radius
    belongs to a slightly different surface."""
    e1, e2 = exact_vector(first.radial_direction), exact_vector(first.circumferential_direction)
    (base, _p1, _p2), (axis, _d1, _d2), _reach = first.exact_rows()
    base = [a+b for a, b in zip(exact_vector(first.origin), base)]
    rows = [[_scalar(v) for v in row] for row in transform]
    columns = (e1, e2, axis, base)
    frame = [[sum(rows[i][k]*column[k] for k in range(3))+(rows[i][3] if j == 3 else 0)
              for j, column in enumerate(columns)] for i in range(3)]+[rows[3]]
    slope, radius, zero = _scalar(first.slope), _scalar(first.radius), Fraction(0)
    local = (((Fraction(1), zero, zero), (zero, Fraction(1), zero), (zero, zero, -slope*slope)), (zero,)*3,
             zero if first.is_cone else -radius*radius)
    return _reference_form(None, _inverse_affine(frame), (zero,)*3, world=local)


def _sqrt_below(value):
    """A rational lower bound of ``sqrt(value)``, relative error below 2**-60."""
    from math import isqrt
    if value <= 0:
        return Fraction(0)
    scale = max(0, 128-value.numerator.bit_length()+value.denominator.bit_length())
    scale += scale % 2
    return Fraction(isqrt((value.numerator << scale)//value.denominator), 1 << (scale//2))


def _on_directrix_wall(data, chart, point, inverse, tolerance):
    """Prove ``point`` within ``tolerance`` of the exact ruling at chart position ``chart`` of a ruled wall."""
    u = data.start+data.sweep*chart
    y = [sum(inverse[i][j]*point[j] for j in range(3))+inverse[i][3]-data.origin[i] for i in range(3)]
    base = [sum(vector[i]*u**k for k, vector in enumerate(data.power)) for i in range(3)]
    gap, d = [a-b for a, b in zip(y, base)], data.direction
    gap, d = ([sum(_scalar(data.transform[i][j])*v[j] for j in range(3)) for i in range(3)] for v in (gap, d))
    along = sum(a*b for a, b in zip(gap, d))/sum(b*b for b in d)        # the foot on the ruling's world image
    return sum((a-along*b)**2 for a, b in zip(gap, d)) <= tolerance*tolerance


def _chart_position(curve, station):
    """The rational chart position (normalized ``t`` or angle) main's evaluator uses at a float ``station``."""
    from math import cos, pi, sin
    mode, x = curve.parameterization, float(station)
    if mode == "linear":
        return Fraction(x)
    if mode == "left_square":
        return Fraction(x)**2
    if mode == "right_square":
        return 1-Fraction(1.0-x)**2
    return Fraction(sin(.5*pi*x))**2 if x <= .5 else 1-Fraction(cos(.5*pi*x))**2


def _chart_station(curve, position):
    """The float station of a rational chart position in ``[0, 1]`` (``_chart_position`` inverted once)."""
    from math import asin, pi, sqrt
    mode = curve.parameterization
    if mode == "linear":
        return float(position)
    if mode == "left_square":
        return sqrt(float(position))
    if mode == "right_square":
        return 1.0-sqrt(float(1-position))
    if position <= Fraction(1, 2):
        return 2/pi*asin(sqrt(float(position)))
    return 1.0-2/pi*asin(sqrt(float(1-position)))


def _segment_near_quadric(form, first, last, tolerance):
    """Prove a zero of the quadric ``form`` within ``tolerance`` (Euclidean) of every point of ``first``-``last``.

    On the unit normal line through a point, towards the surface, ``Q`` runs as ``|q| - s |g| + s^2 k``; it changes
    sign on ``[0, s]`` when ``|q| + s^2 max(k, 0) <= s |g|``, for any ``s <= tolerance``.  Over each piece ``Q`` is
    quadratic (bounded by its ends' values and ``|v'Mv|/4``), its gradient linear (the least norm is exact) and
    the curvature at most the largest row sum of ``M``; ``s`` is the best one for these bounds."""
    m, l, c = form
    rows = max(sum(abs(m[i][j]) for j in range(3)) for i in range(3))

    def value(x):
        return sum(x[i]*(sum(m[i][j]*x[j] for j in range(3))+2*l[i]) for i in range(3))+c

    def gradient(x):
        return [2*(sum(m[i][j]*x[j] for j in range(3))+l[i]) for i in range(3)]
    for pieces in (1, 16):
        points = [[a+(b-a)*Fraction(k, pieces) for a, b in zip(first, last)] for k in range(pieces+1)]
        for x, y in zip(points, points[1:]):
            v = [b-a for a, b in zip(x, y)]
            bend = abs(sum(v[i]*m[i][j]*v[j] for i in range(3) for j in range(3)))/4
            g, h = gradient(x), gradient(y)
            step = [b-a for a, b in zip(g, h)]
            square = sum(d*d for d in step)
            at = min(max(-sum(a*d for a, d in zip(g, step))/square, Fraction(0)), Fraction(1)) if square else 0
            least = sum((a+at*d)**2 for a, d in zip(g, step))
            size, slope = max(abs(value(x)), abs(value(y)))+bend, _sqrt_below(least)
            reach = min(tolerance, slope/(2*rows)) if rows else tolerance
            if size and size+reach*reach*rows > reach*slope:
                break
        else:
            return True
    return False


def _exact_branch_stations(data, other, other_form, world_form, published, roots, ghosts, contact, tol, check,
                           chart_side):
    """The exact contacts as stations, where main's list does not correspond to them (decision 207 item 3).

    A published point stands for a contact when it is proved within ``tol`` of the curve's second support, of its
    first support (the exact ruled wall, or the quadric of the stored rulings) and of ``other``, and so is the whole segment from
    it to the exact contact: one connected tolerance contact.  No distance limit applies along it (decision 207
    lifts those of decisions 63, 65 and 67 here): near a fold it can be long against ``tol``.

    * A contact lies on the exact intersection of the stored supports, also near a fold, where the evaluated curve
      can follow a slightly different anchor (decision 213).
    * Every contact of this branch in the closed chart has a station, at the float parameter of its exact root.
      Stations within main's dedupe (``STATION_MERGE``) are one only when the one kept stands for both contacts.
    * A contact outside the chart never makes a station, however near (decision 213).  Its side is exact: a box that
      straddles an end is decided by ``chart_side``, and an undecided one refuses.  An end main itself published is
      kept, as ``_match_branch`` allows, when it stands for a scanned contact beyond it or for a root of the
      sibling branch (or a complex one, then only on its own proof) at that fold.
    * No station of main is lost silently: each one is published again, or its own point is joined to a published
      one by a segment proved the same way: the same tolerance contact.

    Anything unproved is the refusal of ``_match_branch``."""
    from math import nextafter
    from .quadric_algebra import QuadricSupport
    curve = data.curve
    inverse = _inverse_affine(curve.transform)
    zero = (Fraction(0),)*3
    forms = [_symmetric_form(world_form or other.exact_relative((0., 0., 0.))),
             _reference_form(QuadricSupport.from_surface(curve.second), inverse, zero)]
    if data.angular:
        forms.append(_ruled_form(curve.first, curve.transform))
    points, exact_contacts = {}, {}

    def point(station):
        if station not in points:
            check()
            points[station] = exact_vector(tuple(float(v) for v in curve.evaluate(station)))
        return points[station]

    def exact_contact(root):
        """``(point, width)``: a rational point within ``width`` (at most ``tol/8``) of the exact contact, or ``None``."""
        if id(root) not in exact_contacts:
            boxes = contact(root, tol/2**20, tol/8)
            exact_contacts[id(root)] = None if boxes is None else (
                [(box.lo+box.hi)/2 for box in boxes], sum(box.hi-box.lo for box in boxes))
        return exact_contacts[id(root)]

    def bow(first, last):
        """Bound of the distance between the wall's curve and its chord between two chart positions."""
        low, high = sorted((data.start+data.sweep*first, data.start+data.sweep*last))
        reach = max(abs(low), abs(high), Fraction(1))
        second = sum(k*(k-1)*sum(abs(v) for v in vector)*reach**(k-2)
                     for k, vector in enumerate(data.power) if k >= 2)
        size = sum(abs(_scalar(data.transform[i][j])) for i in range(3) for j in range(3))
        return size*second*(high-low)**2/8

    def together(first, first_chart, last, last_chart, band=tol):
        if not all(_segment_near_quadric(form, first, last, band) for form in forms):
            return False
        if data.angular:
            return True
        room = band-bow(first_chart, last_chart)
        return (room >= 0 and _on_directrix_wall(data, first_chart, first, inverse, room)
                and _on_directrix_wall(data, last_chart, last, inverse, room))

    def stands_for(station, root):
        found = exact_contact(root)
        if found is None:
            return False
        target, width = found           # the segment to the contact itself is within ``width`` of the one proved
        return together(point(station), _chart_position(curve, station), target, (root.lo+root.hi)/2, tol-width)

    def fold_end(end, root):
        """``_match_branch``'s ghost rule: an end main published may stand for a root of the sibling branch, or a
        complex one, at that fold (a regular end never).  The sibling's contact is joined as any other; a complex one has no point."""
        if (end not in published or not curve._is_fold_end(int(end))
                or not (end-FOLD_REACH <= root.lo and root.hi <= end+FOLD_REACH)):
            return False
        if ghosts[id(root)] == "sibling":
            return stands_for(end, root)
        chart = _chart_position(curve, end)
        return together(point(end), chart, point(end), chart)

    def station_of(root, end=None):
        """The float station of a contact: the inverted chart position (``end`` for a box that reaches past it), else,
        where its point is not proved to stand for the contact, 1/2 beside it (a both_sine chart changes its fold
        anchor there), a float next to it, or a station main proposed or a chart end, nearest first."""
        station = _chart_station(curve, (root.lo+root.hi)/2) if end is None else end
        beside = [station]
        for direction in (0., 1.):
            step = nextafter(station, direction)
            beside += [step, nextafter(step, direction)]
        if curve.parameterization == "both_sine" and abs(station-.5) <= STATION_MERGE:
            beside.insert(1, .5)
        beside += sorted({*published, 0., 1.}, key=lambda item: (abs(item-station), item))
        return next((item for item in beside if stands_for(item, root)), station)

    window = Fraction(curve._angle_tolerance() if data.angular else 1e-12)/abs(data.sweep)
    if 16*window > 1:
        # the exact scan reaches an eighth of the chart past its ends: on a chart this short an end main proposed
        # may stand for a contact the scan never saw
        return None
    owed = []                                   # (station, its contacts)
    kept_ends = {end for end in (0., 1.) for root in roots if id(root) in ghosts and fold_end(end, root)}
    for root in roots:
        if id(root) in ghosts:
            continue
        inside = root.lo >= 0 and root.hi <= 1
        where = 0 if inside else -1 if root.hi < 0 else 1 if root.lo > 1 else chart_side(root)
        if where is None:
            return None                         # inside or outside the chart is not decided: refuse
        if where:                               # proved beyond an end: never a new station
            end = 0. if where < 0 else 1.
            if end in published and stands_for(end, root):
                owed.append((end, root))
        elif inside:
            owed.append((station_of(root), root))
        else:
            owed.append((station_of(root, 0. if root.lo <= 0 else 1.), root))       # at, or within its box of, the end
    held_ends = {station for station, _root in owed}
    owed.extend((end, None) for end in kept_ends-held_ends)
    result = []
    for station, root in sorted(owed, key=lambda item: item[0]):
        if root is None:
            result.append((station, []))
            continue
        if result and station-result[-1][0] <= STATION_MERGE:
            kept, held = result[-1]
            if station == kept or stands_for(kept, root) and station != 1.:
                held.append(root)
                continue
            if station == 1. and all(stands_for(station, item) for item in held):     # the chart end is the one kept
                result[-1] = station, held+[root]
                continue
        result.append((station, [root]))
    if not all(stands_for(station, root) for station, held in result for root in held):
        return None

    def joined(first, last):
        return together(point(first), _chart_position(curve, first), point(last), _chart_position(curve, last))
    stations = tuple(station for station, _held in result)
    for station in published:
        near = sorted(stations, key=lambda kept: abs(kept-station))[:2]
        if station not in stations and not any(joined(station, kept) for kept in near):
            return None
    return stations


# -- general harmonics (for the quadric band of an arc) ------------------------------

def _harmonic_product(first, second):
    """Product of trigonometric polynomials {k: (cos coefficient, sin coefficient)}."""
    result = {}

    def add(k, a, b):
        if k < 0:
            k, b = -k, -b
        old = result.get(k, (Fraction(0), Fraction(0)))
        result[k] = (old[0]+a, old[1]+(0 if k == 0 else b))
    for j, (a1, b1) in first.items():
        for k, (a2, b2) in second.items():
            add(j-k, (a1*a2+b1*b2)/2, (b1*a2-a1*b2)/2)
            add(j+k, (a1*a2-b1*b2)/2, (a1*b2+b1*a2)/2)
    return result


def _harmonic_sum(*terms):
    result = {}
    for factor, term in terms:
        for k, (a, b) in term.items():
            old = result.get(k, (Fraction(0), Fraction(0)))
            result[k] = (old[0]+factor*a, old[1]+factor*b)
    return result


def _prove_nonnegative_harmonic(harmonic, start, end, check):
    """Prove sum a_k cos(k x)+b_k sin(k x) >= 0 on [start, end] by enclosures and a Lipschitz bound."""
    if not any(a or b for a, b in harmonic.values()):
        return
    constant = harmonic.get(0, (Fraction(0), Fraction(0)))[0]
    if constant >= sum(abs(a)+abs(b) for k, (a, b) in harmonic.items() if k):
        return
    derivative = sum(k*(abs(a)+abs(b)) for k, (a, b) in harmonic.items())
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            for count in (16, 32, 64, 128):
                step = (end-start)/count
                low = None
                for i in range(count+1):
                    check()
                    angle = start+i*step
                    value = Box(Fraction(0), Fraction(0))
                    for k, (a, b) in harmonic.items():
                        if k == 0:
                            value = engine.add(value, a)
                            continue
                        sine, cosine = engine.sincos(k*angle)
                        value = engine.add(value, engine.add(engine.mul(a, cosine), engine.mul(b, sine)))
                    if value.hi < 0:
                        _refuse("the arc leaves the tolerance band of the support, not on support within tolerance")
                    low = value.lo if low is None else min(low, value.lo)
                if low-derivative*step/2 >= 0:
                    return
        except _BudgetExhausted:
            continue
    _refuse("the whole-arc support band is not decided")


def _polynomial_product(p, q):
    result = [Fraction(0)]*(len(p)+len(q)-1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i+j] += a*b
    return result


def _polynomial_sum(length, *terms):
    result = [Fraction(0)]*length
    for factor, term in terms:
        for i, value in enumerate(term):
            result[i] += factor*value
    return result


def certify_quadric_support(curve, quadric, tolerance, published, coefficients, origin, check, *, authored=None):
    with solve_contexts():
        return _proved(lambda guarded: _certify_quadric(curve, quadric, tolerance, published, coefficients,
                                                        origin, guarded, authored),
                       _contexts_off_check(outside_solve(check)))


def authored_cone_relative(quadric, authored, frame_origin):
    """Exact ``(M, l, c)`` about ``frame_origin`` of the authored cone (R4 decision 40).

    ``authored`` is ``(radius_start, radius_end, height)``: the slope is the
    exact ``(r1 - r0)/h`` of the stored doubles, not main's rounded
    ``fl((r1 - r0)/h)``. Origin and axis are the stored ones, the axis read
    as unit exactly as main's cone form reads it (``Q(w) = w.w - (1 + k^2)
    (a.w)^2 - 2 r0 k a.w - r0^2``).
    """
    r0, r1, height = (Fraction(value) for value in authored)
    if height == 0:
        _refuse("a cone needs a nonzero height")      # a signed height is valid: slope (r1-r0)/h
    k = (r1-r0)/height
    a = exact_vector(quadric.axis)
    d = tuple(Fraction(f)-Fraction(o) for f, o in zip(frame_origin, quadric.origin, strict=True))
    m = tuple(tuple(Fraction(int(i == j))-(1+k*k)*a[i]*a[j] for j in range(3)) for i in range(3))
    l_own = tuple(-r0*k*c for c in a)
    md = tuple(sum(m[i][j]*d[j] for j in range(3)) for i in range(3))
    linear = tuple(md[i]+l_own[i] for i in range(3))
    constant = sum(d[i]*md[i] for i in range(3))+2*sum(l_own[i]*d[i] for i in range(3))-r0*r0
    return m, linear, constant


def _certify_quadric(curve, quadric, tolerance, published, coefficients, origin, check, authored=None):
    """Prove main's ``curve_quadric_roots`` answer for a line, Bezier path or elliptic arc.

    ``coefficients`` is main's exact support equation of the curve (power basis
    in t, or the harmonic tuple (c0, c1, s1, c2, s2) of an arc), ``origin`` the
    float point main expanded the quadric about. ``None`` is proved as main's
    first-order band ``|Q(C)| <= tol*|grad Q(C)|`` at every curve point (main
    tested nine samples); stations as in ``certify_cylinder_support``.
    On a cylinder-kind support this is a publication approximation: the radial
    distance may exceed ``r + tol`` by less than ``tol^2/(2r)`` (at most
    ``tol/16`` for ``r >= 8*tol``); see the module header.
    With ``authored`` cone data the proof is against the authored cone, not
    the rounded ``quadric`` main computed with (R4 decision 40).
    """
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc

    check()
    tol = _scalar(tolerance)
    if tol < 0:
        _refuse("negative tolerance")
    if authored is not None:
        from .quadric_events import exact_curve_equation

        def exact_relative(frame_origin):
            return authored_cone_relative(quadric, authored, frame_origin)
        coefficients, origin = exact_curve_equation(curve, exact_relative)
        matrix, linear, _constant = exact_relative(origin)
    else:
        matrix, linear, _constant = quadric.exact_relative(origin)
    if any(matrix[i][j] != matrix[j][i] for i in range(3) for j in range(i)):
        _refuse("a quadric with a nonsymmetric matrix has no certified expansion")
    if isinstance(curve, EllipticArc):
        start, sweep = _scalar(curve.start_angle), _scalar(curve.sweep_angle)
        if sweep == 0:
            _refuse("zero arc sweep")
        center, u, v = (exact_vector(curve.center), exact_vector(curve.u_vector),
                        exact_vector(curve.v_vector))
        if published is None:
            o = exact_vector(origin)
            offset = [{0: (c-q, Fraction(0)), 1: (a, b)} for c, q, a, b in zip(center, o, u, v)]
            c0, c1, s1, c2, s2 = coefficients
            value = {0: (c0, Fraction(0)), 1: (c1, s1), 2: (c2, s2)}
            gradient = [_harmonic_sum((1, {0: (linear[i], Fraction(0))}),
                                      *((matrix[i][j], offset[j]) for j in range(3))) for i in range(3)]
            band = _harmonic_sum((4*tol*tol, _harmonic_sum(*((1, _harmonic_product(g, g)) for g in gradient))),
                                 (-1, _harmonic_product(value, value)))
            _prove_nonnegative_harmonic(band, *sorted((start, start+sweep)), check)
            return None
        _certify_arc_roots(curve, tuple(coefficients), center, u, v, start, sweep, tol, published, check)
        return published
    # Owner decision 79 part 2 (stated, not fixed): the first-order band below is not a
    # length band.  On a cone it can accept a line up to 1.0165*tol off (measured).
    if isinstance(curve, (LinePath, BezierPath)):
        points = (curve.start, curve.end) if isinstance(curve, LinePath) else curve.controls
        controls = tuple(exact_vector(point) for point in points)
        if published is None:
            o = exact_vector(origin)
            power = bezier_power(tuple(tuple(x-q for x, q in zip(point, o)) for point in controls))
            coordinates = [[power[k][i] for k in range(len(power))] for i in range(3)]
            gradient = [_polynomial_sum(len(power), (1, [linear[i]]),
                                        *((matrix[i][j], coordinates[j]) for j in range(3))) for i in range(3)]
            value = list(coefficients)
            length = 2*len(value)-1
            band = _polynomial_sum(length,
                                   *((4*tol*tol, _polynomial_product(g, g)) for g in gradient),
                                   (-1, _polynomial_product(value, value)))
            _prove_polynomial_band(band, Fraction(0), None, check)
            return None
        _certify_polynomial_roots(controls, tuple(coefficients), tol, curve, published, check)
        return published
    _refuse("the member curve type has no certified quadric support proof")


def _box_residual(position, boxes, slack=Fraction(0)):
    """``_Residual`` of the exact point ``position`` against per-coordinate contact enclosures ``boxes``."""
    errors = tuple(max(abs(value-box.lo), abs(value-box.hi)) for value, box in zip(position, boxes, strict=True))
    magnitudes = tuple(min(abs(box.lo), abs(box.hi)) if box.lo > 0 or box.hi < 0 else Fraction(0)
                       for box in boxes)
    return _Residual(slack, errors, magnitudes)


def _certify_arc_roots(curve, coefficients, center, u, v, start, sweep, tol, published, check):
    roots = _arc_roots(coefficients, start, sweep, check)

    def residual(station, root):
        position = exact_vector(tuple(float(value) for value in curve.evaluate(station)))
        low, high = sorted((start+sweep*root.lo, start+sweep*root.hi))
        return _box_residual(position, _arc_point_boxes(center, u, v, low, high))
    _match(published, roots, tol, Fraction(0), residual, check)


def _certify_polynomial_roots(controls, coefficients, tol, curve, published, check):
    roots = _polynomial_roots(coefficients, check)
    power = bezier_power(controls)

    def point(parameter):
        total = (Fraction(0),)*3
        for vector in reversed(power):
            total = tuple(t*parameter+a for t, a in zip(total, vector, strict=True))
        return total

    def residual(station, root):
        position = exact_vector(tuple(float(value) for value in curve.evaluate(station)))
        reach = max(abs(root.lo), abs(root.hi))
        speed = sum(k*_l1(vector)*reach**(k-1) for k, vector in enumerate(power) if k)
        slack = speed*(root.hi-root.lo)
        contact = point(root.lo)
        # every contact of the bracket lies within ``slack`` (L1) of ``contact``: its coordinates are charged
        # in full, and each coordinate's half ulp is read at the bracket's smallest magnitude
        return _Residual(slack, tuple(abs(a-b) for a, b in zip(position, contact, strict=True)),
                         tuple(max(Fraction(0), abs(c)-slack) for c in contact))
    _match(published, roots, tol, Fraction(0), residual, check)


class _CheckRaised(Exception):
    def __init__(self, error):
        super().__init__()
        self.error = error


def _proved(body, check):
    """Run a proof; caller cancellations pass through, every other failure is the typed refusal."""
    def guarded():
        try:
            check()
        except BaseException as error:
            raise _CheckRaised(error) from None
    try:
        return body(guarded)
    except _CheckRaised as raised:
        error = raised.error
        context = error.__context__
        try:
            raise error
        finally:
            error.__context__ = context
    except R4MemberSupportRefusal:
        raise
    except Exception as error:
        raise R4MemberSupportRefusal(
            f"member support: proof failed ({type(error).__name__}: {error})") from error


def certify_cylinder_support(curve, support, tolerance, published, check, *, certify_roots=True):
    """Return main's ``published`` answer unchanged once it is proved; refuse otherwise.

    ``certify_roots=False`` is for callers that only read whether the answer
    is the whole-curve certificate ``None``: a tuple is then returned
    unchecked, because those callers reject it as they did on main.
    """
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc

    if published is not None and not certify_roots:
        return published
    with solve_contexts():
        return _proved(lambda guarded: _certify_cylinder(curve, support, tolerance, published, guarded),
                       _contexts_off_check(outside_solve(check)))


def certified_cylinder_stations(curve, support, tolerance, published, check, *, certify_roots=True,
                                replace=False, takes_up=None):
    """``certify_cylinder_support``; a straight member's refused stations may be replaced by exact ones.

    Main's float finder is inaccurate where the line touches the support (a double root: two stations
    for one contact).  The replacement is the exact roots rounded to binary64.  Each refused station lies
    within the tolerance of one of them or of an end on the support, and each replacement is an exact
    contact of the member or lies within the tolerance of a refused station: no contact is moved farther
    than the tolerance, and only exact contacts of the member are added.  It is
    returned only when the unchanged proof accepts it; else the refusal stands.
    ``replace`` is the caller's reading, taken before the float finder ran, that both R4 contexts were off:
    only there does the caller itself take up an end that lies on the face.  A station that only an end
    stands for is dropped only if ``takes_up(station, end)`` says the caller loses no contact by it.
    """
    raised = []

    def polled():
        try:
            check()
        except BaseException as error:
            raised.append(error)
            raise

    try:
        return certify_cylinder_support(curve, support, tolerance, published, polled,
                                        certify_roots=certify_roots)
    except R4MemberSupportRefusal:
        # a caller's cancellation is never taken for a refusal of the proof, whatever its class
        stations = None
        if not raised and replace and _r4_contexts_off():
            stations = _line_replacement(curve, support, tolerance, published, polled, takes_up)
        if raised or stations is None:
            raise
        return stations


def _line_replacement(curve, support, tolerance, published, check, takes_up):
    """The proved replacement of ``published`` for a straight member, or ``None``."""
    from .arrangement_geometry import LinePath

    if type(curve) is not LinePath or published is None:
        return None
    failed = []

    def polled():
        try:
            check()
        except BaseException as error:
            failed.append(error)
            raise

    try:
        with solve_contexts():
            found = _proved(lambda guarded: _same_contacts(curve, support, tolerance, published, guarded),
                            _contexts_off_check(outside_solve(polled)))
        stations = None
        if found is not None:
            stations, ends_only = found
            for station, ends in ends_only:
                if takes_up is None or not any(takes_up(station, end) for end in ends):
                    return None
        if stations is not None:
            certify_cylinder_support(curve, support, tolerance, stations, polled)
    except R4MemberSupportRefusal:
        if failed:
            raise
        return None
    return stations


def _same_contacts(curve, support, tolerance, published, check):
    """The exact contacts of the line, rounded, if they tidy ``published`` within the tolerance.

    Every ``published`` station lies within the tolerance of a contact of the member, or of an end on the
    support that has no contact of the member on it (none at all, or one just past it), and every
    replacement station is a contact of the member or lies within the tolerance of a ``published`` one.  A contact within 32 eps of an
    end is that end.  ``None`` also when one contact would be two points: two different replacement
    stations, or a station and an end, with the whole line between them in the band.  All decided exactly.
    """
    check()
    origin, axis, norm, radius = _radial_data(support)
    lower, upper = _band(support, tolerance)
    radial = tuple(_radial_point(point, origin, axis, norm) for point in (curve.start, curve.end))
    coefficients = _power_coefficients(radial, radius)
    stations, on_member, exact_ones = set(), set(), set()
    for root in _polynomial_roots(coefficients, check):
        if root.hi < -END_WINDOW or root.lo > 1+END_WINDOW:
            continue
        if root.hi <= END_WINDOW:
            station = 0.0
        elif root.lo >= 1-END_WINDOW:
            station = 1.0
        else:
            station = float((root.lo+root.hi)/2)
        stations.add(station)
        if 0 <= root.lo and root.hi <= 1:  # fail closed: a contact past an end is no point of the member
            on_member.add(station)
            # a contact rounded onto an end it is not exactly at is not added unless the finder had it
            if station not in (0.0, 1.0) or root.lo == root.hi == station:
                exact_ones.add(station)

    def within(first, last):
        # a quadratic is in the band over the interval iff it is at both ends and at an interior vertex
        parameters = [first, last]
        if coefficients[2]:
            vertex = -coefficients[1]/(2*coefficients[2])
            if min(first, last) < vertex < max(first, last):
                parameters.append(vertex)
        return not any(_outside(_value(coefficients, parameter), lower, upper) for parameter in parameters)

    roots = {Fraction(station) for station in on_member}
    ends = {Fraction(end) for end in (0, 1) if within(Fraction(end), Fraction(end))}
    length = sum((b-a)**2 for a, b in zip(exact_vector(curve.start), exact_vector(curve.end), strict=True))
    near = _scalar(tolerance)**2
    def close(first, second):
        return (first-second)**2*length <= near

    refused = [_scalar(station) for station in published]
    for station in stations:
        check()
        if station not in exact_ones and not any(close(Fraction(station), exact) for exact in refused):
            return None
    ends_only = []
    for station, exact in zip(published, refused, strict=True):
        check()
        if any(close(exact, root) for root in roots):
            continue
        taken = tuple(float(end) for end in ends if close(exact, end))
        if not taken:
            return None
        ends_only.append((float(station), taken))
    # one contact must be one point, or a stub of the member (or a double point) is left between the two
    for first, second in combinations(roots | ends, 2):
        check()
        if within(first, second):
            return None
    return tuple(sorted(stations)), tuple(ends_only)


#: The farthest that the end of a member may be from a contact it stands for, in metres: 0.1 mm.
END_REACH = Fraction(1, 10**4)


def metres_per_unit(units):
    """A unit of the automation protocol in metres, exact; ``None`` for any other, in which no end stands for a contact.

    No table of the module: the planning ledger admits no store there."""
    return {"m": Fraction(1), "mm": Fraction(1, 1000), "cm": Fraction(1, 100), "in": Fraction(254, 10000),
            "ft": Fraction(3048, 10000)}.get(units)


def distance_in_metres(distance, units):
    """A distance in the units of the model in metres, rounded up."""
    exact = Fraction(distance)*metres_per_unit(units)
    metres = float(exact)
    return metres if Fraction(metres) >= exact else nextafter(metres, inf)


def end_for_contacts(curve, support, tolerance, published, check, *, units="m"):
    """``(end, stations, distances)`` when an end of a straight member stands for all its contacts; else ``None``.

    For a line whose stations the proof refused, replacement included: a beam that ends where it touches the
    cylinder, and whose stored line has its exact contact a little short of that end.  Publishing the contact
    would leave a stub.  All of the following is decided in exact numbers from the stored data:

    * the line, also continued past its ends, is nowhere deeper in the cylinder than the tolerance: it touches the
      wall.  A line that goes through it is never taken here, however close to the end it does so;
    * exactly one end lies in the tolerance band of the support (the band of the ``None`` certificate);
    * every exact contact and every station of ``published`` lies in the band and at most
      ``2*sqrt(2*R*tolerance)`` of the member's length from that end, and never more than 0.1 mm (``END_REACH``,
      with the ``units`` of the model).  The first is the length of a touch inside the tolerance: the chord of a
      circle of radius ``R`` at that depth.  It grows with the root of a tolerance that a user sets, and the second
      stops it.  A contact farther away, so also one in mid-span, refuses the whole member.

    The squared distance to the axis is convex along the line, so the whole line from each of them to the end is in
    the band.  An undecided distance counts as the larger one.  ``stations`` are the exact contacts, rounded, and
    ``distances`` how far each of them is from the end, in the units of the model and rounded up; the farthest is first
    in both.  Only with both R4 contexts off.
    """
    from .arrangement_geometry import LinePath

    metres = metres_per_unit(units)
    if type(curve) is not LinePath or published is None or metres is None or not _r4_contexts_off():
        return None
    failed = []

    def polled():
        try:
            check()
        except BaseException as error:
            failed.append(error)
            raise

    try:
        with solve_contexts():
            return _proved(lambda guarded: _end_for_contacts(curve, support, tolerance, published, END_REACH/metres, guarded),
                           _contexts_off_check(outside_solve(polled)))
    except R4MemberSupportRefusal:
        if failed:
            raise
        return None


def _end_for_contacts(curve, support, tolerance, published, reach, check):
    check()
    origin, axis, norm, radius = _radial_data(support)
    lower, upper = _band(support, tolerance)
    radial = tuple(_radial_point(point, origin, axis, norm) for point in (curve.start, curve.end))
    coefficients = _power_coefficients(radial, radius)
    constant, slope, bend = coefficients
    if lower is None or not bend or constant-slope*slope/(4*bend) < lower:
        return None
    ends = [end for end in (0, 1) if not _outside(_value(coefficients, Fraction(end)), lower, upper)]
    if len(ends) != 1:
        return None
    end, = ends
    contacts = [root for root in _polynomial_roots(coefficients, check)
                if root.lo >= 0 and root.hi <= 1]  # a root past an end is no contact of the member
    if not contacts:
        return None
    length = sum((b-a)**2 for a, b in zip(exact_vector(curve.start), exact_vector(curve.end), strict=True))
    limit = min(8*radius*_scalar(tolerance), reach**2)                    # (2*sqrt(2*R*tolerance))**2, or the cap
    marks = [mark for root in contacts for mark in (root.lo, root.hi)]
    for mark in (*marks, *map(_scalar, published)):
        check()
        if (mark-end)**2*length > limit or _outside(_value(coefficients, mark), lower, upper):
            return None
    distances = []
    for root in contacts:
        square = max((mark-end)**2 for mark in (root.lo, root.hi))*length
        distance = sqrt(square)
        while Fraction(distance)**2 < square:
            distance = nextafter(distance, inf)
        distances.append((distance, min(1.0, max(0.0, float((root.lo+root.hi)/2)))))
    distances.sort(key=lambda item: -item[0])
    return end, tuple(station for _, station in distances), tuple(distance for distance, _ in distances)


#: Owner decision 111 (both R4 contexts off): the caller's cancellation callback is polled once per this many
#: internal proof checks, so a proof that ends within the stride adds no poll to main's count (main ran no proof;
#: Codex finding 4 pins the poll count); a long proof is still cancelled at every stride-th check.  With a
#: context on the callback is polled at every check, as before.
OFF_POLL_STRIDE = 1024


def _contexts_off_check(check):
    """``check`` itself with a context on; with both contexts off every ``OFF_POLL_STRIDE``-th call of it."""
    if not _r4_contexts_off():
        return check
    calls = [0]

    def strided():
        calls[0] += 1
        if calls[0] % OFF_POLL_STRIDE == 0:
            check()
    return strided


def _certify_cylinder(curve, support, tolerance, published, check):
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc

    check()
    origin, axis, norm, radius = _radial_data(support)
    lower, upper = _band(support, tolerance)
    if isinstance(curve, EllipticArc):
        coefficients = _harmonic_coefficients(curve, origin, axis, norm, radius)
        start, sweep = _scalar(curve.start_angle), _scalar(curve.sweep_angle)
        if sweep == 0:
            _refuse("zero arc sweep")
        if published is None:
            _prove_harmonic_band(coefficients, *sorted((start, start+sweep)), lower, upper, check)
            return None
        center, u, v = (exact_vector(curve.center), exact_vector(curve.u_vector),
                        exact_vector(curve.v_vector))
        _certify_arc_roots(curve, coefficients, center, u, v, start, sweep, _scalar(tolerance),
                           published, check)
        return published
    if isinstance(curve, (LinePath, BezierPath)):
        points = (curve.start, curve.end) if isinstance(curve, LinePath) else curve.controls
        controls = tuple(exact_vector(point) for point in points)
        radial = tuple(_radial_point(point, origin, axis, norm) for point in points)
        coefficients = _power_coefficients(radial, radius)
        if published is None:
            _prove_polynomial_band(coefficients, lower, upper, check)
            return None
        _certify_polynomial_roots(controls, coefficients, _scalar(tolerance), curve, published, check)
        return published
    _refuse("the member curve type has no certified cylinder support proof")


# -- branch curves (QuadricIntersectionCurve, BezierQuadricCurve) ------------------------------
#
# A branch is one root ``s = (-B + branch*sqrt(B^2 - 4AC))/(2A)`` of ``Q2(P(u) + s D(u)) = 0`` over
# the rulings ``P(u) + s D(u)`` of its first support (``u`` an angle, or the Bezier parameter t).
# The curve is the curve's own stored data read as rationals: the first support's exact rows and the
# plan's second quadric.  Main's ``roots_on`` answer is proved here against ``other`` exactly
# (the world quadric pulled back through the exact transform):
#
# * ``None`` only by declared identity: ``other`` is one of the curve's two parent supports
#   (equal stored data, or an exactly proportional equation in the reference frame).  Nine samples
#   are not evidence; anything else is the typed refusal.
# * A tuple as in ``certify_cylinder_support``: the exact contacts are the roots of the resultant
#   of the two ruling quadratics whose common ruling point lies on this branch (the sign of
#   ``2 A s + B`` decided by interval arithmetic); an undecided membership is the typed refusal.

def _padd(*polys):
    size = max(len(p) for p in polys)
    return [sum((p[i] for p in polys if i < len(p)), Fraction(0)) for i in range(size)]


def _pscale(p, k):
    return [k*v for v in p]


def _pmul(p, q):
    return _polynomial_product(p, q)


def _pzero(p):
    return not any(p)


def _ptrim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _identity_transform(transform):
    return tuple(tuple(float(v) for v in row) for row in transform) == (
        (1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))


def _reference_form(other, transform, origin, world=None):
    """Exact ``(M, l, c)`` of the world quadric ``other`` in the curve's reference frame about ``origin``.

    ``world`` is the quadric's exact world form about the world origin when it is not ``other``'s
    stored equation (the authored cone of R4 decision 40)."""
    m, l, c = _symmetric_form(other.exact_relative((0., 0., 0.)) if world is None else world)
    rows = [[_scalar(v) for v in row] for row in transform]
    if rows[3] != [0, 0, 0, 1]:
        _refuse("a branch transform must be affine")
    r = [row[:3] for row in rows[:3]]
    p = [sum(r[i][j]*origin[j] for j in range(3))+rows[i][3] for i in range(3)]       # world image of origin
    mr = [[sum(m[i][k]*r[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    matrix = tuple(tuple(sum(r[k][i]*mr[k][j] for k in range(3)) for j in range(3)) for i in range(3))
    mp = [sum(m[i][j]*p[j] for j in range(3))+l[i] for i in range(3)]
    linear = tuple(sum(r[k][i]*mp[k] for k in range(3)) for i in range(3))
    constant = sum(p[i]*sum(m[i][j]*p[j] for j in range(3)) for i in range(3))+2*sum(l[i]*p[i] for i in range(3))+c
    return matrix, linear, constant


def _proportional(first, second):
    a = [v for row in first[0] for v in row]+list(first[1])+[first[2]]
    b = [v for row in second[0] for v in row]+list(second[1])+[second[2]]
    pivot = next((i for i, v in enumerate(a) if v), None)
    if pivot is None or not b[pivot]:
        return False
    k = b[pivot]/a[pivot]
    return all(k*x == y for x, y in zip(a, b, strict=True))


def _scalar(value):
    """A stored scalar exactly, also from a 0-d array (unwrapped, never rounded)."""
    if getattr(value, "shape", None) == ():
        value = value.item()
    return Fraction(value)


def _symmetric_form(form, origin=None):
    """``(M, l, c)`` with ``M`` replaced by its exact symmetric part (``x.Mx`` is unchanged, while the
    ruling expansion ``2 P.M D`` and every shift assume symmetry), shifted to ``origin``."""
    m, l, c = form
    m = tuple(tuple((m[i][j]+m[j][i])/2 for j in range(3)) for i in range(3))
    if origin is None:
        return m, tuple(l), c
    f = tuple(Fraction(v) for v in origin)
    mf = tuple(sum(m[i][j]*f[j] for j in range(3)) for i in range(3))
    return (m, tuple(l[i]+mf[i] for i in range(3)),
            sum(f[i]*mf[i] for i in range(3))+2*sum(l[i]*f[i] for i in range(3))+c)


def _nonsymmetric(support):
    m = support.exact_relative((0., 0., 0.))[0]
    return any(m[i][j] != m[j][i] for i in range(3) for j in range(i))


def _support_form(support, origin):
    """Exact symmetric ``(M, l, c)`` of a stored support about ``origin`` (read about the world origin, where
    no shift touches the stored coefficients, then shifted symmetrically)."""
    return _symmetric_form(support.exact_relative((0., 0., 0.)), origin)


def _sincos_box(engine, angle):
    """``engine.sincos`` over a box, also where the box straddles a quadrant boundary ``k pi/2``.

    A box narrower than ``pi/2`` holds at most one such boundary.  There one of sin and cos is a
    zero (crossed monotonically: the hull of the end values encloses it) and the other an extremum
    +-1 (its end values have that sign: the hull is extended to it)."""
    try:
        return engine.sincos(angle)
    except _BudgetExhausted:
        angle = engine.box(angle)
        if angle.hi-angle.lo >= Fraction(3, 2):
            raise
    first, second = engine.sincos(engine.box(angle.lo)), engine.sincos(engine.box(angle.hi))
    result = []
    for a, b in zip(first, second):
        lo, hi = min(a.lo, b.lo), max(a.hi, b.hi)
        if a.lo > 0 and b.lo > 0:
            hi = Fraction(1)
        elif a.hi < 0 and b.hi < 0:
            lo = Fraction(-1)
        elif not (a.hi < 0 < b.lo or b.hi < 0 < a.lo):
            lo, hi = Fraction(-1), Fraction(1)      # an end value of undecided sign: no claim
        result.append(Box(lo, hi))
    return tuple(result)


# Integer-grid kernel of ``_Branch.abc_boxes``.
#
# Proof of identity with the original formula. Let g = 2**bits be the grid of a native engine and let every end
# of ``p`` and ``d`` be a multiple of 1/g (``_grid_multiples``; the integer s stands for s/g). Then
# * ``mul(u_i, v_j)`` is ``(floor(min P / g), ceil(max P / g))`` of the four end products P of the scaled ends
#   (``_grid_mul``), whether or not the ends are ordered: the same ``min``/``max`` rounding the generic
#   ``Canonical.mul`` takes (the sign-directed fast path of ``mul`` equals it);
# * its result has grid multiples as ends, so ``mul(m_ij, X)`` with m_ij = n/e (n != 0, e > 0) and an ordered X
#   is (floor(n lo / e), ceil(n hi / e)) for n > 0 and (floor(n hi / e), ceil(n lo / e)) for n < 0: floor and
#   ceiling of the extreme of the products on the grid, which is the one rounding the original takes;
# * ``add`` of two grid-multiple boxes rounds nothing (its sum is a multiple of 1/g, ``_round`` is the identity),
#   so it is the integer sum of the scaled ends and is ordered whenever its operands are;
# * ``mul(2, X)`` of an ordered grid box is the doubled ends (exact);
# * the last ``add`` of the integer-ended box with ``c = n/e`` rounds once: lo + floor(n g / e) and
#   hi + ceil(n g / e), because floor(lo + c g) = lo + floor(c g) for an integer lo.
# The kernel charges ``engine._charge`` for every ``mul`` and ``add`` of the original, in the original order
# (``mul``, ``mul``, ``add`` per bilinear term; ``mul``, ``add`` per linear term, then the combining operations),
# before any value is formed, so counters, the operation at which a budget is exhausted and nested series
# records equal the original. Skipped coefficients (zero numerator) charge nothing, as ``if m[i][j]`` skipped
# them; a sum without any term is the original's initial ``engine.box(Fraction(0))`` itself. Anything that is not
# plain (``_grid_form``) runs the original statements, which stay in ``abc_boxes`` unchanged.
def _plain_triple(value):
    kind = type(value)
    return (kind is list or kind is tuple) and len(value) == 3


def _plain_coefficient(value):
    """``(numerator, denominator)`` of an ``int`` or plain ``Fraction`` with ``int`` parts, else None."""
    kind = type(value)
    if kind is int:
        return value, 1
    if kind is _predicates._NATIVE_FRACTION:
        numerator, denominator = value.numerator, value.denominator
        if type(numerator) is int and type(denominator) is int and denominator > 0:
            return numerator, denominator
    return None


def _grid_form(engine, form, p, d):
    """``(scaled ends of p and d, m parts, l parts, c part)`` when the grid kernel applies, else None.

    Decided by type identity and the exact-predicates gates only: no caller code runs and nothing is charged.
    """
    if not (_plain_triple(form) and _plain_triple(p) and _plain_triple(d)):
        return None
    m, l, c = form
    if not (_plain_triple(m) and _plain_triple(l) and all(_plain_triple(row) for row in m)):
        return None
    scaled = _predicates._grid_multiples(engine, *p, *d)         # native engine and values, ordered grid boxes
    if scaled is None:
        return None
    parts = [_plain_coefficient(value) for row in m for value in row]
    parts += [_plain_coefficient(value) for value in l] + [_plain_coefficient(c)]
    if any(part is None for part in parts):
        return None
    return scaled, parts[:9], parts[9:12], parts[12]


def _abc_on_grid(engine, scaled, m, l, c):
    charge, bits, g, grid_mul = engine._charge, engine.bits, engine.grid, _predicates._grid_mul
    p, d = scaled[:6], scaled[6:]                                 # (lo0, hi0, lo1, hi1, lo2, hi2) in units of 1/g

    def scale(n, e, lo, hi):
        return ((n*lo)//e, -((-n*hi)//e)) if n > 0 else ((n*hi)//e, -((-n*lo)//e))

    def bilinear(u, v):
        lo = hi = 0
        added = False
        for i in range(3):
            for j in range(3):
                n, e = m[3*i+j]
                if n:
                    charge()                                      # mul(u_i, v_j)
                    x = grid_mul(u[2*i], u[2*i+1], v[2*j], v[2*j+1], bits)
                    charge()                                      # mul(m_ij, .)
                    x = scale(n, e, *x)
                    charge()                                      # add
                    lo, hi, added = lo+x[0], hi+x[1], True
        return lo, hi, added

    def linear(u):
        lo = hi = 0
        for i in range(3):
            n, e = l[i]
            if n:
                charge()                                          # mul(l_i, u_i)
                x = scale(n, e, u[2*i], u[2*i+1])
                charge()                                          # add
                lo, hi = lo+x[0], hi+x[1]
        return lo, hi

    def box(lo, hi):
        return Box(Fraction(lo, g), Fraction(hi, g))
    lo, hi, added = bilinear(d, d)
    a = box(lo, hi) if added else engine.box(Fraction(0))
    (lo, hi, _), (s_lo, s_hi) = bilinear(p, d), linear(d)
    charge()                                                      # add
    charge()                                                      # mul(2, .)
    b = box(2*(lo+s_lo), 2*(hi+s_hi))
    (lo, hi, _), (s_lo, s_hi) = bilinear(p, p), linear(p)
    charge()                                                      # mul(2, linear(p))
    charge()                                                      # add
    charge()                                                      # add of c
    n, e = c
    return a, b, box(lo+2*s_lo+(n*g)//e, hi+2*s_hi-((-n*g)//e))


class _Branch:
    """Exact data of a branch curve in its reference frame."""

    def __init__(self, curve):
        from .quadric_curves import QuadricIntersectionCurve
        plan = curve.plan()
        self.curve, self.branch = curve, curve.branch
        self.angular = isinstance(curve, QuadricIntersectionCurve)
        first = curve.first
        if self.angular:
            self.origin = exact_vector(first.origin)
            p_rows, d_rows, _reach = first.exact_rows()
            self.p_rows, self.d_rows = p_rows, d_rows
            self.start, self.sweep = _scalar(curve.start_angle), _scalar(curve.sweep_angle)
        else:
            self.origin = exact_vector(first.origin)       # a plane ruled support's origin is exact rational
            self.power = first.exact_power()
            self.direction = exact_vector(first.direction)
            self.start, self.sweep = _scalar(curve.start), _scalar(curve.sweep)
        if self.sweep == 0:
            _refuse("zero branch chart")
        from .quadric_algebra import QuadricSupport
        parents = [plan.second]+([QuadricSupport.from_surface(first.quadric())] if self.angular else [])
        if any(_nonsymmetric(support) for support in parents):
            # main's plan and rows expand the stored nonsymmetric matrix as if symmetric: the curve is not
            # the exact intersection of its supports, so nothing about it is certified
            _refuse("a branch of a support with a nonsymmetric matrix is not certified")
        self.second_form = _support_form(plan.second, self.origin)
        self.transform = curve.transform

    # polynomial rulings (angular: times w = 1 + x^2, x = tan(u/2))
    def ruling_polynomials(self):
        if self.angular:
            w, cos_w, sin_w = [1, 0, 1], [1, 0, -1], [0, 2]
            def row(rows):
                return [_padd(_pscale(w, rows[0][i]), _pscale(cos_w, rows[1][i]), _pscale(sin_w, rows[2][i]))
                        for i in range(3)]
            return row(self.p_rows), row(self.d_rows), [Fraction(1), Fraction(0), Fraction(1)]
        p = [[vector[i] for vector in self.power] for i in range(3)]
        return p, [[value] for value in self.direction], [Fraction(1)]

    def abc_polynomials(self, form):
        m, l, c = form
        p, d, w = self.ruling_polynomials()

        def bilinear(u, v):
            return _padd(*(_pscale(_pmul(u[i], v[j]), m[i][j]) for i in range(3) for j in range(3) if m[i][j]),
                         [Fraction(0)])

        def linear(u):
            return _padd(*(_pscale(u[i], l[i]) for i in range(3)), [Fraction(0)])
        a = bilinear(d, d)
        b = _pscale(_padd(bilinear(p, d), _pmul(w, linear(d))), 2)
        cc = _padd(bilinear(p, p), _pscale(_pmul(w, linear(p)), 2), _pscale(_pmul(w, w), c))
        return a, b, cc

    # interval rulings at a parameter box
    def ruling_boxes(self, engine, box):
        if self.angular:
            sine, cosine = _sincos_box(engine, box)
            def row(rows):
                return [engine.add(rows[0][i], engine.add(engine.mul(rows[1][i], cosine), engine.mul(rows[2][i], sine)))
                        for i in range(3)]
            return row(self.p_rows), row(self.d_rows)
        p = []
        for i in range(3):
            total = engine.box(Fraction(0))
            for vector in reversed(self.power):
                total = engine.add(engine.mul(total, box), vector[i])
            p.append(total)
        return p, [engine.box(value) for value in self.direction]

    def abc_boxes(self, engine, form, p, d):
        grid = _grid_form(engine, form, p, d)       # plain ordered grid boxes on a native engine: integer kernel
        if grid is not None:
            return _abc_on_grid(engine, *grid)
        m, l, c = form

        def bilinear(u, v):
            total = engine.box(Fraction(0))
            for i in range(3):
                for j in range(3):
                    if m[i][j]:
                        total = engine.add(total, engine.mul(m[i][j], engine.mul(u[i], v[j])))
            return total

        def linear(u):
            total = engine.box(Fraction(0))
            for i in range(3):
                if l[i]:
                    total = engine.add(total, engine.mul(l[i], u[i]))
            return total
        return (bilinear(d, d), engine.mul(2, engine.add(bilinear(p, d), linear(d))),
                engine.add(engine.add(bilinear(p, p), engine.mul(2, linear(p))), c))

    def world(self, engine, y):
        rows = [[_scalar(v) for v in row] for row in self.transform]
        x = [engine.add(self.origin[i], y[i]) for i in range(3)]
        return tuple(engine.add(rows[i][3], engine.add(engine.mul(rows[i][0], x[0]), engine.add(
            engine.mul(rows[i][1], x[1]), engine.mul(rows[i][2], x[2])))) for i in range(3))


def _resultant_polynomial(a2, b2, c2, a3, b3, c3):
    """The common-root condition of two quadratics in s and its formal degree factor count."""
    zero2, zero3 = _pzero(a2), _pzero(a3)
    if zero2 and zero3:
        return _padd(_pmul(b2, c3), _pscale(_pmul(b3, c2), -1)), 2
    if zero3:
        return _padd(_pmul(a2, _pmul(c3, c3)), _pscale(_pmul(b2, _pmul(b3, c3)), -1), _pmul(c2, _pmul(b3, b3))), 3
    if zero2:
        return _padd(_pmul(a3, _pmul(c2, c2)), _pscale(_pmul(b3, _pmul(b2, c2)), -1), _pmul(c3, _pmul(b2, b2))), 3
    m = _padd(_pmul(a2, c3), _pscale(_pmul(a3, c2), -1))
    ab = _padd(_pmul(a2, b3), _pscale(_pmul(a3, b2), -1))
    bc = _padd(_pmul(b2, c3), _pscale(_pmul(b3, c2), -1))
    return _padd(_pmul(m, m), _pscale(_pmul(ab, bc), -1)), 4


class _BranchRoot(Box):
    """A chart box of one resultant root; ``source`` is its isolating interval in the resultant's
    variable (``t``, or ``x = tan(u/2)``), or ``None`` for the root at ``u = pi`` (``x`` infinite)."""

    def __init__(self, lo, hi, source=None):
        super().__init__(lo, hi)
        object.__setattr__(self, "source", source)


def _vanishes_at(polynomial, factor, root, formal, check):
    """Whether ``factor`` vanishes exactly at the resultant root of ``polynomial`` isolated by ``root``.

    The common roots of the two are the roots of their exact gcd; the isolating interval holds one
    root of ``polynomial``, so a gcd root inside it is that root.  At ``u = pi`` (``x`` infinite) a
    factor of formal degree ``formal`` vanishes when its ``x^formal`` coefficient is zero.
    """
    from .exact_levels import _gcd
    factor = _ptrim(factor)
    if root.source is None:
        return len(factor)-1 < formal
    if _pzero(factor):
        return True
    lower, upper = root.source
    if lower == upper:
        return _value(factor, lower) == 0       # an exactly isolated rational root: evaluate exactly
    common = _gcd(_ptrim(polynomial), factor)
    if len(common) == 1:
        return False
    return bool(isolate_real_roots(common, tolerance=Fraction(1, 2**112), interval=root.source,
                                   cancellation_check=lambda: _poll(check)))


def _sign_at(polynomial, factor, root, formal, check):
    """Sign of ``factor`` at the resultant root isolated by ``root``, where it does not vanish.

    At ``u = pi`` it is the sign of the ``x^formal`` coefficient (the factor times the positive
    ``w^(formal/2)``); otherwise ``factor`` has no root in the closed isolating interval (or the
    sign is refused), so its sign there is its sign at an endpoint.
    """
    factor = _ptrim(factor)
    if root.source is None:
        value = factor[formal] if len(factor) > formal else Fraction(0)
    else:
        lower, upper = root.source
        if lower != upper and isolate_real_roots(factor, tolerance=Fraction(1, 2**112), interval=(lower, upper),
                                                 cancellation_check=lambda: _poll(check)):
            _refuse("the sign of a factor at a contact is not separated")
        value = _value(factor, lower)
    if value == 0:
        _refuse("the sign of a factor at a contact is not separated")
    return 1 if value > 0 else -1


def _branch_parameter_roots(data, polynomial, factors, check):
    """Normalized chart boxes of every resultant root within an eighth of the chart beyond its ends."""
    from math import ceil, floor
    extension = Fraction(1, 8)
    lower, upper = sorted((data.start-extension*data.sweep, data.start+(1+extension)*data.sweep))
    roots = isolate_real_roots(_ptrim(polynomial), tolerance=Fraction(1, 2**112),
                               cancellation_check=lambda: _poll(check))
    if not data.angular:
        boxes = [(Fraction(root.lower), Fraction(root.upper)) for root in roots]
        boxes = [box for box in boxes if not (box[1] < lower or box[0] > upper)]
        return _separated(_BranchRoot(*sorted(((lo-data.start)/data.sweep, (hi-data.start)/data.sweep)),
                                      source=(lo, hi)) for lo, hi in boxes)
    formal = 4*factors                      # each of A, B, C carries w^2, a degree-4 numerator
    at_pi = len(_ptrim(polynomial))-1 < formal
    for level in range(L_MAX+1):
        check()
        engine = Canonical(level)
        try:
            pi = engine.pi()
            tau = engine.mul(pi, 2)
            principal = [(Box(Fraction(0), Fraction(0)) if root.lower == root.upper == 0 else
                          engine.mul(engine.atan(Box(Fraction(root.lower), Fraction(root.upper))), 2),
                          (Fraction(root.lower), Fraction(root.upper))) for root in roots]
            if at_pi:
                principal.append((pi, None))
            found = []
            for angle, source in principal:
                first = floor(engine.div(engine.sub(lower, angle.hi), tau).lo)
                last = ceil(engine.div(engine.sub(upper, angle.lo), tau).hi)
                if last-first > 16:
                    _refuse("branch event lift exceeds the finite turn budget")
                for turn in range(first, last+1):
                    check()
                    event = engine.add(angle, engine.mul(turn, tau))
                    if event.hi < lower or event.lo > upper:
                        continue
                    found.append(_BranchRoot(*sorted(((event.lo-data.start)/data.sweep,
                                                      (event.hi-data.start)/data.sweep)), source=source))
            return _separated(found)
        except (_BudgetExhausted, R4MemberSupportRefusal) as error:
            if isinstance(error, R4MemberSupportRefusal) and level == L_MAX:
                raise
            continue
    _refuse("branch event angles are not separated")


def _contact(data, engine, root, other_form):
    """Reference ruling point and membership (+1/-1 on which branch) of the common root at ``root``."""
    lo, hi = sorted((data.start+data.sweep*root.lo, data.start+data.sweep*root.hi))
    p, d = data.ruling_boxes(engine, engine.box(lo, hi))
    a2, b2, c2 = data.abc_boxes(engine, data.second_form, p, d)
    a3, b3, c3 = data.abc_boxes(engine, other_form, p, d)
    linear2, linear3 = data.linear2, data.linear3

    def quotient(numerator, divisor):
        if divisor.lo <= 0 <= divisor.hi:
            raise _BudgetExhausted()            # undecided here; decided exactly by the caller
        return engine.neg(engine.div(numerator, divisor))
    if linear2:
        s = quotient(c2, b2)
        side = data.branch
    else:
        if linear3:
            s = quotient(c3, b3)
        else:
            s = quotient(engine.sub(engine.mul(a2, c3), engine.mul(a3, c2)),
                         engine.sub(engine.mul(a2, b3), engine.mul(a3, b2)))
        g = engine.add(engine.mul(engine.mul(2, a2), s), b2)
        if g.lo <= 0 <= g.hi:
            raise _BudgetExhausted()
        side = 1 if g.lo > 0 else -1
    return tuple(engine.add(p[i], engine.mul(s, d[i])) for i in range(3)), side


def _branch_points(data, engine, box, share=None):
    """Reference points of the branch itself over a parameter box (for a cluster's whole span)."""
    _u, p, d, s = _branch_ruling(data, engine, box, *(() if share is None else (share,)))
    return tuple(engine.add(p[i], engine.mul(s, d[i])) for i in range(3))


class _BandRuling:
    """The ruling and ``Q2`` enclosures of one chart box on one fresh engine of a non-angular branch, formed once
    for the several readers of one ``_prove_branch_band`` iteration (see ``_ruling_enclosures``)."""
    __slots__ = ("data", "engine", "box", "found", "charges")

    def __init__(self, data, engine, box):
        self.data, self.engine, self.box, self.found, self.charges = data, engine, box, None, 0

    def admits(self, data, engine, box):
        """Whether ``data`` (this branch or its sibling copy), ``engine`` and ``box`` are the very ones shared."""
        own = self.data
        return (engine is self.engine and box is self.box and type(data) is type(own) and not data.angular
                and data.start is own.start and data.sweep is own.sweep and data.power is own.power
                and data.direction is own.direction and data.second_form is own.second_form)


def _band_ruling(data, engine, box):
    """A ``_BandRuling`` for this iteration, or ``None`` (the readers then form everything themselves) unless the
    branch is non-angular and ``engine`` is a plain ``Canonical`` (no subclass, hook or replaced primitive)."""
    if (data.angular or type(data) is not _Branch or _pi_cache_key(engine) is None
            or type(engine.operations) is not int):
        return None
    return _BandRuling(data, engine, box)


def _ruling_enclosures(data, engine, box, share=None):
    """``(u, p, d, (a2, b2, c2))``: the ruling parameter box, the ruling boxes and the ``Q2`` coefficient boxes
    over a chart box.  With the iteration's ``share`` the first reader forms them and records the charges it made;
    a later reader of the same box on the same engine gets them back after the same charges, replayed through
    ``engine._charge`` (so the operation count, and the operation at which the budget is exhausted, are those of
    forming them again).  Only a completed formation is kept: a ``_BudgetExhausted`` leaves nothing behind."""
    if share is not None and share.admits(data, engine, box):
        if share.found is not None:
            for _ in range(share.charges):
                engine._charge()
            return share.found
        before = engine.operations
        found = _ruling_enclosures(data, engine, box)
        share.found, share.charges = found, engine.operations-before
        return found
    lo, hi = sorted((data.start+data.sweep*box.lo, data.start+data.sweep*box.hi))
    u = engine.box(lo, hi)
    p, d = data.ruling_boxes(engine, u)
    return u, p, d, data.abc_boxes(engine, data.second_form, p, d)


def _branch_ruling(data, engine, box, share=None):
    """The ruling parameter box, ruling boxes ``p``, ``d`` and the branch's ``s`` over a chart box."""
    u, p, d, (a2, b2, c2) = _ruling_enclosures(data, engine, box, share)
    if data.linear2:
        s = engine.neg(engine.div(c2, b2))
    else:
        radicand = engine.sub(engine.square(b2), engine.mul(4, engine.mul(a2, c2)))
        if radicand.lo < 0 <= radicand.hi:
            # a box reaching a fold: the branch is real only where B^2 - 4AC >= 0 (at a contact, and on the
            # chart up to the rounding of its fold end), so the enclosure is of the real part
            radicand = engine.box(Fraction(0), radicand.hi)
        radical = engine.sqrt(radicand)
        s = engine.div(engine.add(engine.neg(b2), engine.mul(data.branch, radical)), engine.mul(2, a2))
    return u, p, d, s


def _form_value(engine, form, y):
    m, l, c = form
    total = engine.box(Fraction(c))
    for i in range(3):
        if l[i]:
            total = engine.add(total, engine.mul(2*l[i], y[i]))
        for j in range(3):
            if m[i][j]:
                total = engine.add(total, engine.mul(m[i][j], engine.mul(y[i], y[j])))
    return total


def _real_over_chart(data, check):
    """Whether ``B2^2 - 4 A2 C2 >= 0`` is proved on the whole chart of a non-angular branch."""
    a2, b2, c2 = data.abc_polynomials(data.second_form)
    shifted = [Fraction(0)]
    for coefficient in reversed(_padd(_pmul(b2, b2), _pscale(_pmul(a2, c2), -4))):
        shifted = _padd(_pmul(shifted, [data.start, data.sweep]), [coefficient])
    try:
        _prove_polynomial_band(shifted, Fraction(0), None, check)
    except R4MemberSupportRefusal:
        return False
    return True


def _plane_band_proved(data, slope, coefficients, limit):
    """Whether ``Q3^2 <= limit`` is proved at once on the whole linear chart of an affine ruled branch, where
    ``Q3 = slope*s + c(u)`` is a plane's exact value (``coefficients``: those of ``c``, of degree at most 1).

    The branch is ``s = (-B2 + branch*sqrt(D))/(2 A2)`` with ``D = B2^2 - 4 A2 C2``, ``A2`` a constant, ``B2`` of degree
    at most 1 and ``C2`` at most 2. So ``Q3 = L(u) + k*sqrt(D(u))``, ``L`` of degree at most 1 and ``k`` a constant: with
    ``L`` between its values at the chart's ends and ``sqrt(D)`` in a rational bracket of its range, ``|Q3|`` is at most
    its largest value at the four corners. The range of the quadratic ``D`` is exact (the ends and the vertex); ``D >= 0``
    on it proves every ruling real. Exact rational arithmetic; ``False`` only leaves the proof to the walk."""
    a2, b2, c2 = (_ptrim(polynomial) for polynomial in data.abc_polynomials(data.second_form))
    coefficients = _ptrim(coefficients)
    if not a2[0] or len(a2) > 1 or len(b2) > 2 or len(c2) > 3 or len(coefficients) > 2:
        return False
    half = slope/(2*a2[0])
    line = _padd(coefficients, _pscale(b2, -half), [Fraction(0), Fraction(0)])
    d0, d1, d2 = _padd(_pmul(b2, b2), _pscale(c2, -4*a2[0]), [Fraction(0)]*3)
    ends = data.start, data.start+data.sweep
    values = [d0+u*(d1+u*d2) for u in ends]
    if d2 and min(ends) < -d1/(2*d2) < max(ends):
        values.append(d0-d1*d1/(4*d2))
    if min(values) < 0:
        return False
    # ``_sqrt_below`` is within 2**-60 of the root, relative: so the root is below the second bound.
    roots = _sqrt_below(min(values)), _sqrt_below(max(values))*(1+Fraction(1, 1 << 50))
    return all((line[0]+u*line[1]+data.branch*half*root)**2 <= limit for u in ends for root in roots)


def _prove_branch_band(data, other, other_form, tol, check, pieces=16, references=None):
    """``None`` without declared identity (slice 1's contract): the exact branch lies within ``tol``
    of ``other`` over the whole chart.

    The branch lies exactly on its second support ``Q2 = 0``, so ``Q3 = Q3 - lambda Q2`` on it for
    any rational ``lambda``; with ``lambda`` the ratio of the largest coefficients the difference is
    small and its enclosure over the branch's own enclosure is sharp.  ``Q3`` is the exact pullback of
    ``other``'s stored equation: a plane ``a.(x-o)`` (distance ``|Q3|/|a|``) or a cylinder
    ``radial^2 - r^2`` (``|radial - r| = |Q3|/(radial + r) <= |Q3|/r``).  Other kinds are refused.

    Owner decision 111 (C7): with both R4 contexts off, another kind (a cone without authored data, a
    sphere or any general quadric) is proved against main's own ``None`` test, the first-order band
    ``|Q| <= tol*|grad Q|`` of ``other``'s stored world equation at every branch point
    (:func:`_prove_branch_gradient_band`, as decision 64 and the quadric route of lines and arcs).

    A plane against a linear chart of an affine (non-angular) ruled branch is also read on the exact identity
    ``Q3 = b s + c(u)`` over the same boxes, where the point enclosure fails; only for a chart whose
    rulings are all proved real.  That identity is first tried once over the whole chart (:func:`_plane_band_proved`):
    a straight cut, or a cut by the plane of the rulings, needs no walk.

    Where that enclosure is not sharp (``other`` is not near the second support, e.g. a boundary plane
    through a ruling-line branch), R4 decision 61: the resultant quotient (:class:`_BandQuotient`) on
    bisected chart boxes, at most ``BAND_DEPTH`` deep and ``BAND_BOXES`` boxes; a box whose lower
    bound exceeds the band is a proved refusal.  The 16-piece proof above is tried first, unchanged.
    """
    if other.kind == "plane":
        limit = tol*tol*sum(Fraction(v)**2 for v in other.axis)       # bound of Q3^2
    elif other.kind == "cylinder" and Fraction(other.radius) > 0:
        limit = (tol*Fraction(other.radius))**2
    elif references is not None and _r4_contexts_off():
        world = _symmetric_form(other.exact_relative((0., 0., 0.)))
        _prove_branch_gradient_band(data, world, other_form, references, tol, check)
        return
    else:
        _refuse("a branch lies on a support only by declared identity, or within a proved plane/cylinder band")
    flat2 = [v for row in data.second_form[0] for v in row]+list(data.second_form[1])+[data.second_form[2]]
    flat3 = [v for row in other_form[0] for v in row]+list(other_form[1])+[other_form[2]]
    pivot = max(range(len(flat2)), key=lambda k: abs(flat2[k]))
    ratio = flat3[pivot]/flat2[pivot] if flat2[pivot] else Fraction(0)
    difference = (tuple(tuple(other_form[0][i][j]-ratio*data.second_form[0][i][j] for j in range(3))
                        for i in range(3)),
                  tuple(other_form[1][i]-ratio*data.second_form[1][i] for i in range(3)),
                  other_form[2]-ratio*data.second_form[2])
    # An affine ruling against a plane: Q3 = b s + c(u) exactly, contracted before boxing. Boxing the
    # point coordinates separately loses the cancellation on an oblique plane, and the quotient below has
    # a zero divisor when the sibling root lies in the plane too. Linear charts only: a fold chart stores
    # sqrt(Delta - Delta(anchor)), which the root boxed here is not.  And only where every ruling of the
    # chart is proved real: elsewhere the evaluator clamps the radical and the loop below skips the box.
    plane = None
    affine = (other.kind == "plane" and not data.angular and data.curve.parameterization == "linear"
              and len(data.power) == 2)
    if affine:
        a, b, c = data.abc_polynomials(other_form)
        if _pzero(a) and len(b) == 1:
            if _plane_band_proved(data, b[0], c, limit):
                check()
                return
            if _real_over_chart(data, check):
                plane = b[0], c
    quotient = _BandQuotient(data, other_form)
    # Within one arrangement attempt a whole walk completed earlier on identical exact inputs is replayed (its
    # polls at their own positions, its per-box outcomes taken from the record) instead of recomputed.
    walk = _band_walk(data, other_form, limit, plane, pieces) if affine else None
    pending = [(0, Box(Fraction(k, pieces), Fraction(k+1, pieces))) for k in reversed(range(pieces))]
    budget = BAND_BOXES
    while pending:
        depth, box = pending.pop()
        budget -= 1
        if budget < 0:
            _refuse("the branch is not proved within the tolerance band of the support (box budget)")
        decided = False
        for index, level in enumerate(range(L_MAX+1) if depth == 0 else (0, L_MAX)):
            check()
            engine = Canonical(level)
            share = _band_ruling(data, engine, box)
            if share is None:
                # Recheck the actual engine after each poll. Neither replay nor record a mixed walk.
                walk = None
            if walk is not None:
                known = walk.step(index)            # None: not replayed here, compute below
                if known is not None:
                    if known:
                        decided = True
                        break
                    continue
            extra = () if share is None else (share,)
            try:
                if depth and quotient.complex(engine, box, *extra):
                    decided = True      # no real branch point on this box (a sliver past a fold end)
                    break
                u, p, d, root = _branch_ruling(data, engine, box, *extra)
                value = _form_value(engine, difference,
                                    tuple(engine.add(p[i], engine.mul(root, d[i])) for i in range(3)))
                if max(value.lo*value.lo, value.hi*value.hi) <= limit:
                    decided = True
                    break
                if plane is not None:       # only after the point test failed: its acceptances are unchanged
                    slope, coefficients = plane
                    residual = engine.box(Fraction(0))
                    for coefficient in reversed(coefficients):
                        residual = engine.add(engine.mul(residual, u), coefficient)
                    value = engine.add(residual, engine.mul(slope, root))
                    if max(value.lo*value.lo, value.hi*value.hi) <= limit:
                        decided = True
                        break
            except _BudgetExhausted:
                pass
            if depth == 0 and level < L_MAX:
                continue        # the original 16-piece proof first, at every level (its outcomes unchanged)
            try:
                lower, upper, real = quotient.bounds(engine, box, *extra)
            except _BudgetExhausted:
                continue
            if upper <= limit:
                decided = True
                break
            if real and lower > limit:
                # every ruling of the box has a real branch point (B^2 - 4AC > 0 proved), all outside
                _refuse("the branch is proved outside the residual tolerance band |Q|/scale <= tol of the support")
        if walk is not None:
            walk.box_done(index if decided else -1)
        if decided:
            continue
        if depth == BAND_DEPTH:
            _refuse("the branch is not proved within the tolerance band of the support")
        middle = (box.lo+box.hi)/2
        pending.append((depth+1, Box(middle, box.hi)))
        pending.append((depth+1, Box(box.lo, middle)))
    if walk is not None:
        walk.finish()


def _frozen_exact(value):
    """The exact content of ``value`` (numbers, ``None``, tuples and lists of them) as an immutable, lossless,
    type-tagged tuple; anything else is not admitted."""
    kind = type(value)
    if kind is Fraction:
        return "q", value.numerator, value.denominator
    if kind is int or kind is bool:
        return kind.__name__, value
    if kind is float:
        return ("f",)+value.as_integer_ratio() if isfinite(value) else _unfrozen()
    if value is None:
        return ("n",)
    if kind is tuple or kind is list:
        return kind.__name__, tuple(_frozen_exact(item) for item in value)
    return _unfrozen()


def _unfrozen():
    raise TypeError("not plain exact content")


def _band_fingerprint(data, other_form, limit, plane, pieces):
    """``(key, anchors)`` of everything one band walk of a non-angular affine branch against a plane reads, or ``None``
    when any of it cannot be read as plain content (the walk is then never reused).  Read live, so a change made at a
    poll shows.  The key holds only ints, strings and tuples of them: the integer settings the walk runs under (each
    must be a plain ``int``), the ``id`` of every object its arithmetic is made of (``anchors``: the canonical engine
    class, the grid function, the proof's own functions), and the exact content of its inputs.  No member of the key
    is a caller's object, so no equality or hash of a caller's runs; the walk holds the anchors alive (and the store
    pins those of a stored key), so an ``id`` in a key cannot be another object's."""
    try:
        values = (BAND_DEPTH, BAND_BOXES, L_MAX, _predicates.L_MAX, _predicates._MAX_OPERATIONS,
                  _predicates._BASE_BITS, _predicates._LEVEL_BITS)
        if any(type(value) is not int for value in values):
            return None
        anchors = (_predicates.grid_bits, Canonical, _Branch.ruling_boxes, _Branch.abc_boxes, _branch_ruling,
                   _branch_points, _form_value, _ruling_enclosures, _BandQuotient.complex, _BandQuotient.bounds)
        return ((values, tuple(id(anchor) for anchor in anchors),
                 _frozen_exact((data.start, data.sweep, data.branch, data.linear2, data.power, data.direction,
                                data.second_form, other_form, limit, plane, pieces))),
                anchors)
    except Exception:
        return None


class _BandWalk:
    """The reuse of whole band walks inside one arrangement attempt (``_arrangement_band_scope``).

    A walk is a deterministic function of its fingerprint (``_band_fingerprint``): the exact inputs and settings.
    The first complete, successful walk of a fingerprint records, per popped box in order, the index of the level
    that decided it (``-1``: split).  A later walk of the same fingerprint replays that record: the loop, its
    polls and its budget and depth refusals are the original ones; only the per-level arithmetic is skipped.  The
    fingerprint is read again after every poll (the only place caller code runs): at any difference the walk
    computes from there on, as the original does, and nothing of it is recorded.  Refusals, cancellations and every
    other exception end a walk without a record.  A walk whose store has been closed (a context copied during the
    attempt outliving it) neither replays nor records from then on."""
    __slots__ = ("store", "key", "anchors", "current", "trace", "recorded", "position")

    def __init__(self, store, key, anchors, current):
        self.store, self.key, self.anchors, self.current = store, key, anchors, current
        self.trace = store.traces.get(key)
        self.recorded = [] if self.trace is None else None
        self.position = 0

    def step(self, index):
        """After the poll at level ``index`` of a box: whether the record decides (``True``) or defers (``False``)
        that level, or ``None`` where the level is to be computed."""
        if self.trace is None and self.recorded is None:
            return None
        if (self.store.finished or self.current() != self.key
                or (self.trace is not None and self.position >= len(self.trace))):
            self.trace = self.recorded = None
            return None
        return None if self.trace is None else index == self.trace[self.position]

    def box_done(self, index):
        if self.recorded is not None:
            self.recorded.append(index)
        elif self.trace is not None:
            self.position += 1

    def finish(self):
        """The walk completed: keep its record (bounded, and only if nothing changed under it)."""
        store = self.store
        if (self.recorded is not None and not store.finished and len(store.traces) < _BAND_WALKS_LIMIT
                and self.key not in store.traces
                and self.current() == self.key):
            store.traces[self.key] = tuple(self.recorded)
            store.pins.append(self.anchors)


def _band_walk(data, other_form, limit, plane, pieces):
    """Start a candidate walk only for ordinary inputs inside an attempt with both R4 contexts off.

    The live engine still has to pass the same admission test as a shared ruling after each check.
    """
    store = _active_band_walks()
    if (store is None or type(data) is not _Branch or not _r4_contexts_off()
            or Canonical is not _predicates.Canonical):
        return None

    def current():
        found = _band_fingerprint(data, other_form, limit, plane, pieces)
        return None if found is None else found[0]
    found = _band_fingerprint(data, other_form, limit, plane, pieces)
    if found is None:
        return None
    return _BandWalk(store, found[0], found[1], current)


class _BandQuotient:
    """A sharp enclosure of ``Q3`` on the exact branch (R4 decision 61): the resultant identity.

    With ``s+`` this branch's and ``s-`` the sibling's root of the ruling quadratic ``Q2`` (all
    polynomial in the resultant variable ``v``, ``t`` or ``x = tan(u/2)`` times the weight ``w``),
    ``Res(Q2, Q3)(v) = w^(2 deg) A2^2 Q3(s+) Q3(s-)``  (``A2 Q3(s+) Q3(s-)`` when ``Q3`` is linear in
    ``s``; ``B2^2 Q3(s)`` or ``B2 Q3(s)`` for a linear ``Q2``), so
    ``Q3(s+) = Res / (w^(2 deg) A2^k Q3(s-))``.  ``Res`` is an exact polynomial, bounded on a box by
    its exact Bernstein coefficients; the denominator is enclosed by interval arithmetic and must not
    contain zero.  Where the branch lies near ``other`` the exact ``Res`` is small with it, while the
    direct enclosure of ``Q3`` at the branch points loses the dependence of ``s`` on ``v``.
    """

    def __init__(self, data, other_form):
        self.data, self.other_form = data, other_form
        a2, b2, c2 = data.abc_polynomials(data.second_form)
        a3, b3, c3 = data.abc_polynomials(other_form)
        self.zero3 = _pzero(a3)
        self.resultant = _ptrim(_resultant_polynomial(a2, b2, c2, a3, b3, c3)[0])
        degree = (2 if self.zero3 else 3) if data.linear2 else (3 if self.zero3 else 4)
        self.weight_power = 2*degree        # Res(v) = w^weight_power * Res of the true coefficients
        self.sibling = copy(data)
        self.sibling.branch = -data.branch

    def _variable(self, engine, lo, hi):
        """Exact rational ends of a box of the resultant variable over the ruling-parameter box."""
        if not self.data.angular:
            return lo, hi
        ends = []
        for angle in (lo, hi):
            sine, cosine = engine.sincos(engine.box(angle))
            ends.append(engine.div(sine, engine.add(1, cosine)))
        _sine, cosine = _sincos_box(engine, engine.box(lo, hi))
        if engine.add(1, cosine).lo <= 0:
            raise _BudgetExhausted()            # x = tan(u/2) is monotonic only away from u = pi
        return ends[0].lo, ends[1].hi

    def complex(self, engine, box, share=None):
        """Whether ``B2^2 - 4 A2 C2 < 0`` is proved on the whole box: the branch has no real point there."""
        data = self.data
        if data.linear2:
            return False
        _u, _p, _d, (a2, b2, c2) = _ruling_enclosures(data, engine, box, share)
        return engine.sub(engine.square(b2), engine.mul(4, engine.mul(a2, c2))).hi < 0

    def bounds(self, engine, box, share=None):
        """Bounds ``(lower, upper)`` of ``Q3^2`` at the real branch points over the chart box, and whether
        every ruling of the box is proved to have a real branch point (only then is ``lower`` a witness)."""
        data = self.data
        lo, hi = sorted((data.start+data.sweep*box.lo, data.start+data.sweep*box.hi))
        first, last = self._variable(engine, lo, hi)
        shifted = [Fraction(0)]
        for coefficient in reversed(self.resultant):        # Res(first + (last - first) t), t in [0, 1]
            shifted = _padd(_pmul(shifted, [first, last-first]), [coefficient])
        values = _bernstein(shifted)
        top = max(abs(v) for v in values)
        bottom = min(abs(v) for v in values) if min(values) > 0 or max(values) < 0 else Fraction(0)
        _u, _p, _d, (a2, b2, c2) = _ruling_enclosures(data, engine, box, share)
        if data.linear2:
            factor = b2 if self.zero3 else engine.square(b2)
            real = True                         # s = -C2/B2 with B2 != 0 (the factor excludes zero)
        else:
            real = engine.sub(engine.square(b2), engine.mul(4, engine.mul(a2, c2))).lo > 0
            # the sibling's own root and sign are formed afresh; only its ruling and Q2 enclosures are shared
            sibling = _form_value(engine, self.other_form,
                                  _branch_points(self.sibling, engine, box, *(() if share is None else (share,))))
            factor = engine.mul(a2 if self.zero3 else engine.square(a2), sibling)
        if data.angular:
            x = engine.box(first, last)
            weight = engine.add(1, engine.square(x))
            for _ in range(self.weight_power):
                factor = engine.mul(factor, weight)
        if factor.lo <= 0 <= factor.hi:
            raise _BudgetExhausted()
        small, large = min(abs(factor.lo), abs(factor.hi)), max(abs(factor.lo), abs(factor.hi))
        return (bottom/large)**2, (top/small)**2, real


def _complex_contact(data, engine, root):
    """Real part (reference point boxes) and the world L1 size of the imaginary part of this branch's
    complex ruling point at ``root``, where ``B2^2 - 4 A2 C2 < 0`` is proved (decision 62).  The station's
    distance to the complex contact is at most the real distance plus that size."""
    lo, hi = sorted((data.start+data.sweep*root.lo, data.start+data.sweep*root.hi))
    p, d = data.ruling_boxes(engine, engine.box(lo, hi))
    a2, b2, c2 = data.abc_boxes(engine, data.second_form, p, d)
    if a2.lo <= 0 <= a2.hi:
        raise _BudgetExhausted()
    twice = engine.mul(2, a2)
    real = engine.neg(engine.div(b2, twice))
    radicand = engine.sub(engine.mul(4, engine.mul(a2, c2)), engine.square(b2))
    if radicand.hi < 0:
        raise _BudgetExhausted()
    # the exact radicand is positive at the root (proved), so its enclosure's lower end may be raised to 0
    imaginary = engine.div(engine.sqrt(engine.box(max(radicand.lo, Fraction(0)), radicand.hi)), twice)
    rows = [[_scalar(v) for v in row] for row in data.transform]
    size = max(abs(imaginary.lo), abs(imaginary.hi))
    spread = Fraction(0)
    for i in range(3):
        image = engine.box(Fraction(0))
        for j in range(3):
            if rows[i][j]:
                image = engine.add(image, engine.mul(rows[i][j], d[j]))
        spread += size*max(abs(image.lo), abs(image.hi))
    return tuple(engine.add(p[i], engine.mul(real, d[i])) for i in range(3)), spread


def _ruling_harmonics(data, form):
    """``Q(P(u) + s D(u)) = A s^2 + B s + C`` on the angular rulings: ``A``, ``B``, ``C`` as exact
    trigonometric polynomials ({k: (cos, sin)}) of the ruling angle."""
    m, l, c = form
    zero = (Fraction(0), Fraction(0))
    p = [{0: (data.p_rows[0][i], Fraction(0)), 1: (data.p_rows[1][i], data.p_rows[2][i])} for i in range(3)]
    d = [{0: (data.d_rows[0][i], Fraction(0)), 1: (data.d_rows[1][i], data.d_rows[2][i])} for i in range(3)]

    def bilinear(u, v):
        return _harmonic_sum((1, {0: zero}), *((m[i][j], _harmonic_product(u[i], v[j]))
                                                for i in range(3) for j in range(3) if m[i][j]))

    def linear(u):
        return _harmonic_sum((1, {0: zero}), *((l[i], u[i]) for i in range(3) if l[i]))
    return (bilinear(d, d), _harmonic_sum((2, bilinear(p, d)), (2, linear(d))),
            _harmonic_sum((1, bilinear(p, p)), (2, linear(p)), (1, {0: (Fraction(c), Fraction(0))})))


def _harmonic_box(engine, harmonic, angle):
    total = engine.box(Fraction(0))
    for k, (a, b) in harmonic.items():
        if k == 0:
            total = engine.add(total, a)
            continue
        sine, cosine = _sincos_box(engine, engine.mul(k, angle))
        total = engine.add(total, engine.add(engine.mul(a, cosine), engine.mul(b, sine)))
    return total


def _prove_branch_gradient_band(data, world_form, other_form, references, tol, check):
    """Decision 64: ``None`` against an authored cone is main's first-order band
    ``|Q(x)| <= tol*|grad Q(x)|`` at every point ``x`` of the exact branch, with ``Q`` the authored
    cone's exact world equation.

    The value enclosure is made sharp in one of two exact ways: ``Q = Q - lambda Q2`` at a branch point,
    which lies exactly on its second support ``Q2`` (``references``, reference frame; small when the cone
    is that support), or ``Q = A s^2 + B s + C`` on the exact rulings of an angular first support, whose
    trigonometric coefficients are small when the cone is that support.  The gradient ``2 (M x + l)``
    is enclosed at the world branch point.  The chart is bisected (to ``2^-BAND_DEPTH``) where an
    enclosure is too wide; an undecided piece is the typed refusal.

    The first-order band alone is no distance bound (Codex R2: a remote quadric passes it), so the proved
    test carries the exact second-order remainder: along the unit gradient direction ``n`` from ``x``,
    ``Q(x - sign(Q) t n) = Q(x) - t |grad Q| + t^2 n.M n`` with ``|n.M n| <= N``, ``N`` the largest absolute
    row sum of the symmetric ``M`` (a bound of its spectral norm).  So ``|Q| + tol^2 N <= tol |grad Q|``
    puts a real point of the quadric within Euclidean ``tol`` of ``x``; a branch point where that is not
    proved is the typed refusal.

    The step is the one needed, not ``tol`` itself (Codex R4): ``h(t) = |Q| - t |grad Q| + t^2 N`` bounds
    the moved value, ``h(0) >= 0``, and any ``t`` in ``[0, tol]`` with ``h(t) <= 0`` gives a root within
    ``t``.  The convex ``h`` is least on ``[0, tol]`` at ``t* = min(tol, |grad Q|/(2N))``: with
    ``tol <= |grad Q|/(2N)`` the test is the one above; otherwise ``h(t*) <= 0`` is
    ``4 N |Q| <= |grad Q|^2``, which proves a root within ``t* < tol``.  So a branch with a near-zero
    residual is not refused because the tolerance grew, and a remote quadric is still refused."""
    m_world, l_world, _c = world_form
    curvature = max(sum(abs(Fraction(v)) for v in row) for row in m_world)
    remainder = tol*tol*curvature
    flat3 = [v for row in other_form[0] for v in row]+list(other_form[1])+[other_form[2]]
    differences = []
    for form in references:
        flat = [v for row in form[0] for v in row]+list(form[1])+[form[2]]
        pivot = max(range(len(flat)), key=lambda k: abs(flat[k]))
        ratio = flat3[pivot]/flat[pivot] if flat[pivot] else Fraction(0)
        differences.append((tuple(tuple(other_form[0][i][j]-ratio*form[0][i][j] for j in range(3))
                                  for i in range(3)),
                            tuple(other_form[1][i]-ratio*form[1][i] for i in range(3)),
                            other_form[2]-ratio*form[2]))
    harmonics = _ruling_harmonics(data, other_form) if data.angular else None

    def proved(engine, box):
        u, p, d, s = _branch_ruling(data, engine, box)
        y = tuple(engine.add(p[i], engine.mul(s, d[i])) for i in range(3))
        x = data.world(engine, y)
        gradient = Fraction(0)
        for i in range(3):
            g = engine.box(Fraction(l_world[i]))
            for j in range(3):
                if m_world[i][j]:
                    g = engine.add(g, engine.mul(m_world[i][j], x[j]))
            gradient += 0 if g.lo <= 0 <= g.hi else min(g.lo*g.lo, g.hi*g.hi)
        # ``gradient`` is a lower bound of ``|grad Q|^2 / 4``; the least of h on [0, tol] (see above)
        limit = 4*tol*tol*gradient
        short = tol*tol*curvature*curvature > gradient      # |grad Q|/(2N) < tol: the vertex step
        values = [_form_value(engine, difference, y) for difference in differences]
        if harmonics is not None:
            a, b, c = (_harmonic_box(engine, h, u) for h in harmonics)
            values.append(engine.add(engine.mul(engine.add(engine.mul(a, s), b), s), c))
        bounds = [max(abs(value.lo), abs(value.hi)) for value in values]
        if short:
            return any(curvature*bound <= gradient for bound in bounds)
        return any((bound+remainder)**2 <= limit for bound in bounds)
    pending = [(0, Fraction(0), Fraction(1))]
    while pending:
        depth, lo, hi = pending.pop()
        done = False
        for level in range(L_MAX+1 if depth == BAND_DEPTH else 1):
            check()
            try:
                done = proved(Canonical(level), Box(lo, hi))
            except _BudgetExhausted:
                continue
            if done:
                break
        if done:
            continue
        if depth == BAND_DEPTH:
            _refuse("the branch is not proved within the first-order tolerance band of the authored cone")
        middle = (lo+hi)/2
        pending.append((depth+1, middle, hi))
        pending.append((depth+1, lo, middle))


def _apart(data, position, source, other_form, reach, check, *, paired=False):
    """Prove every common point at the resultant root ``source`` (see ``_BranchRoot``) farther than
    ``reach`` (L1, plus rounding) from ``position``; ``False`` when that is not proved.  With ``paired``
    the root is the station's own: only a second common point on its ruling is a competitor."""
    for level in range(L_MAX+1):
        check()
        engine = Canonical(level)
        try:
            if not data.angular:
                angle = Box(*source)
            else:
                angle = engine.pi() if source is None else engine.mul(engine.atan(Box(*source)), 2)
            box = Box(*sorted(((angle.lo-data.start)/data.sweep, (angle.hi-data.start)/data.sweep)))
            try:
                contact = _contact(data, engine, box, other_form)[0]
                points = () if paired else (contact,)       # the one common point of this ruling
            except _BudgetExhausted:
                # a fold, or both roots of the ruling quadratic are common
                p, d = data.ruling_boxes(engine, engine.box(angle.lo, angle.hi))
                a2, b2, c2 = data.abc_boxes(engine, data.second_form, p, d)
                if data.linear2:
                    points = () if paired else (_branch_points(data, engine, box),)
                elif engine.sub(engine.square(b2), engine.mul(4, engine.mul(a2, c2))).hi < 0:
                    # a complex pair: the paired one's conjugate is as far as itself
                    points = () if paired else (_complex_contact(data, engine, box)[0],)
                else:
                    sibling = copy(data)
                    sibling.branch = -data.branch
                    points = tuple(_branch_points(side, engine, box)
                                   for side in ((sibling,) if paired else (data, sibling)))
            worlds = [data.world(engine, point) for point in points]
        except _BudgetExhausted:
            continue
        for world in worlds:
            gap = sum(max(Fraction(0), b.lo-value, value-b.hi) for value, b in zip(position, world))
            magnitude = max(max(abs(b.lo), abs(b.hi)) for b in world)
            if not gap > reach+ROUNDING_ULPS*UNIT_ROUNDOFF*magnitude:
                break
        else:
            return True
    return False


def certify_branch_support(curve, other, tolerance, published, check, *, authored=None):
    """Return main's ``roots_on`` answer for a branch curve once proved; refuse otherwise.

    ``authored`` is the ``(radius_start, radius_end, height)`` of an authored cone ``other``
    (R4 decisions 40, 64); a ``Cone`` surface passed as ``other`` supplies it itself."""
    def body(guarded):
        cone = authored
        if cone is None:
            from .quadric_events import _authored_cone
            cone = _authored_cone(other)
        return _certify_branch(curve, other, tolerance, published, guarded, cone)
    with solve_contexts():
        return _proved(body, _contexts_off_check(outside_solve(check)))


def _certify_branch(curve, other, tolerance, published, check, authored=None):
    from .quadric_algebra import QuadricSupport
    check()
    tol = _scalar(tolerance)
    if tol < 0:
        _refuse("negative tolerance")
    other = QuadricSupport.from_surface(other)
    data = _Branch(curve)
    world_form = None if authored is None else authored_cone_relative(other, authored, (0., 0., 0.))
    other_form = _reference_form(other, curve.transform, data.origin, world_form)
    a2, b2, c2 = data.abc_polynomials(data.second_form)
    data.linear2 = _pzero(a2)
    if published is None and authored is not None:
        # decision 64: the authored cone is not the rounded parent support, so identity is no proof.  The
        # branch lies exactly on its second support and on its first support's exact rulings (not on the
        # first support's rounded quadric form), so only those give an exact sharp value.
        _prove_branch_gradient_band(data, world_form, other_form, [data.second_form], tol, check)
        return None
    if published is None:
        # Identity and proportionality are proofs only for the second support, on which the branch lies
        # exactly.  The first support's stored quadric is its nominal equation, which need not vanish on its
        # exact rulings (a rounded frame, Codex R2/R3): equality with it or a multiple of it falls through to
        # the distance proof below, as any other quadric.
        if _identity_transform(curve.transform) and other == curve.second:
            return None
        if _proportional(data.second_form, other_form):
            return None
        if data.angular:
            first = _support_form(QuadricSupport.from_surface(curve.first.quadric()), data.origin)
            if other == curve.first.quadric() or _proportional(first, other_form):
                # the first support's nominal equation: its exact values on the branch are the ruling
                # harmonics (small up to the frame rounding), so the second-order distance proof is sharp
                world = _symmetric_form(other.exact_relative((0., 0., 0.)))
                _prove_branch_gradient_band(data, world, other_form, [data.second_form], tol, check)
                return None
        # only the second support is exact on the branch: the first support's stored quadric form need not
        # vanish on its exact rulings (a rounded frame, Codex R2), whose own values are the harmonics
        _prove_branch_band(data, other, other_form, tol, check,    # nine samples are not a certificate
                           references=[data.second_form])
        return None
    a3, b3, c3 = data.abc_polynomials(other_form)
    data.linear3 = _pzero(a3)
    polynomial, factors = _resultant_polynomial(a2, b2, c2, a3, b3, c3)
    if _pzero(polynomial):
        _refuse("the branch and the support share a ruling point everywhere; stations are not certified")
    candidates = _branch_parameter_roots(data, polynomial, factors, check)
    disc = _padd(_pmul(b2, b2), _pscale(_pmul(a2, c2), -4))
    if data.linear2:
        divisor, divisor_degree = b2, 4
    elif data.linear3:
        divisor, divisor_degree = b3, 4
    else:
        divisor, divisor_degree = _padd(_pmul(a2, b3), _pscale(_pmul(a3, b2), -1)), 8
    roots, contacts, ghosts = [], {}, {}
    for root in candidates:
        for level in range(L_MAX+1):
            check()
            engine = Canonical(level)
            try:
                point, side = _contact(data, engine, root, other_form)
                break
            except _BudgetExhausted:
                continue
        else:
            # Undecided at every level: decide exactly.  The fold and divisor arguments below are claims
            # about the finite roots of the branch's ruling quadratic, so they need A2 != 0 at the root.
            def vanishes(factor, formal):
                return _vanishes_at(polynomial, factor, root, formal if data.angular else None, check)
            if data.linear2:
                # the branch is s = -C2/B2; with B2 = 0 and C2 != 0 its ruling has no finite point there
                if vanishes(b2, 4) and not vanishes(c2, 4):
                    continue
                _refuse("a contact where the branch's leading coefficient vanishes is not certified")
            if vanishes(a2, 4):
                # Q2 = B2 s + C2 on this ruling.  With B2 = 0 (C2 != 0) the ruling has no finite point on
                # the second support; with A3 = 0 as well and B2 C3 - B3 C2 != 0 the two linear equations
                # have no finite common root: either way the resultant vanishes only for the common root at
                # infinity, which is no contact of the (bounded) branch.
                if vanishes(b2, 4):
                    if vanishes(c2, 4):
                        _refuse("a ruling lies on the branch's second support at a contact")
                    continue
                if vanishes(a3, 4) and not vanishes(_padd(_pmul(b2, c3), _pscale(_pmul(b3, c2), -1)), 8):
                    continue
                _refuse("a contact where the branch's leading coefficient vanishes is not certified")
            if vanishes(disc, 8):
                pass                            # a fold: the double root is on both branches
            elif vanishes(divisor, divisor_degree):
                # R = 0 with A2 B3 - A3 B2 = 0 and A2 != 0 gives A2 C3 = A3 C2: Q3 is a multiple of Q2 on
                # the ruling, so both roots of Q2 are common; this branch's root is a point only if real
                if _sign_at(polynomial, disc, root, 8 if data.angular else None, check) < 0:
                    # B2^2 - 4 A2 C2 < 0: the branch has no real point at this root (decision 62 ghost)
                    roots.append(root)
                    ghosts[id(root)] = "complex"
                    continue
            else:
                _refuse("branch membership of a contact is undecided")
            point, side = None, data.branch     # the contact is this branch's own point at the root
        roots.append(root)
        contacts[id(root)] = point
        if side != data.branch:
            ghosts[id(root)] = "sibling"        # the contact is the sibling branch's point (decision 62)

    def residual(station, box):
        # every level gives an upper bound of the distance; a coarse level's enclosure may be too wide,
        # so finer levels are tried until the distance is within ``tol`` (the smallest bound is kept)
        position = exact_vector(tuple(float(v) for v in curve.evaluate(float(station))))
        best = None
        for level in range(L_MAX+1):
            check()
            engine = Canonical(level)
            spread = Fraction(0)
            try:
                reference = None
                kind = ghosts.get(id(box))
                if kind == "complex":
                    reference, spread = _complex_contact(data, engine, box)
                elif id(box) in contacts:
                    try:
                        reference = _contact(data, engine, box, other_form)[0]
                    except _BudgetExhausted:
                        if kind == "sibling":
                            raise               # the sibling's contact, never this branch's own point
                if reference is None:
                    reference = _branch_points(data, engine, box)
                world = data.world(engine, reference)
            except _BudgetExhausted:
                continue
            bound = _box_residual(position, world, spread)
            distance = bound.distance()
            if best is None or distance < best.distance():
                best = bound
            if distance <= tol:
                break
        if best is None:
            _refuse("a branch contact has no enclosure")
        return best
    def fold_end(station):
        return station in (0, 1) and curve._is_fold_end(int(station))

    def grazing(station):
        matrix, linear, constant = world_form or other.exact_relative((0., 0., 0.))
        x = exact_vector(tuple(float(v) for v in curve.evaluate(float(station))))
        value = sum(matrix[i][j]*x[i]*x[j] for i in range(3) for j in range(3))
        value += 2*sum(linear[i]*x[i] for i in range(3))+constant
        gradient = [sum((matrix[i][j]+matrix[j][i])*x[j] for j in range(3))+2*linear[i] for i in range(3)]
        # eligibility only (the bound is proved by ``within``): exact first-order band at ``tol``, no allowance
        return value*value <= tol*tol*sum(g*g for g in gradient)
    everywhere = []                             # every resultant root, not only those near the chart

    def isolate_everywhere():
        if not everywhere:
            found = isolate_real_roots(_ptrim(polynomial), tolerance=Fraction(1, 2**112),
                                       cancellation_check=lambda: _poll(check))
            everywhere.extend((Fraction(r.lower), Fraction(r.upper)) for r in found)
            if data.angular and len(_ptrim(polynomial))-1 < 4*factors:
                everywhere.append(None)         # u = pi

    def nearest(station, root):
        isolate_everywhere()
        position = exact_vector(tuple(float(v) for v in curve.evaluate(float(station))))
        reach = NEAREST_SLACK*residual(station, root).distance()
        return all(_apart(data, position, source, other_form, reach, check, paired=source == root.source)
                   for source in everywhere
                   if not (one_point(source) if source == root.source else infinite(source)))

    def one_point(source):
        """The paired ruling is a fold, exactly: its two roots are one point, so it has no competitor."""
        return not data.linear2 and _vanishes_at(polynomial, disc, _BranchRoot(Fraction(0), Fraction(0), source=source),
                                                 8 if data.angular else None, check)

    def infinite(source):
        """The resultant root is only the common root at infinity (the exact tests used for ``roots``)."""
        root = _BranchRoot(Fraction(0), Fraction(0), source=source)

        def vanishes(factor, formal):
            return _vanishes_at(polynomial, factor, root, formal if data.angular else None, check)
        if data.linear2:
            return vanishes(b2, 4) and not vanishes(c2, 4)
        if not vanishes(a2, 4):
            return False
        if vanishes(b2, 4):
            return not vanishes(c2, 4)
        return vanishes(a3, 4) and not vanishes(_padd(_pmul(b2, c3), _pscale(_pmul(b3, c2), -1)), 8)
    def isolated(station, held):
        """Decision 195: every exact common point anywhere on the rulings (every real resultant root, not only
        the chart scan), other than the ``held`` contacts, is proved farther than the wide bound from the
        station's point.  A held contact's own ruling is checked for a second common point (as ``nearest``
        does).  No window or float witness of main's enters: whatever root main seeded the station from,
        its common point is held or proved out of the station's reach."""
        isolate_everywhere()
        position = exact_vector(tuple(float(v) for v in curve.evaluate(float(station))))
        sources = [root.source for root in held]
        reach = FOLD_GRAZING_BOUND_SCALE*Fraction(tol)
        return all(_apart(data, position, source, other_form, reach, check, paired=source in sources)
                   for source in everywhere
                   if not (one_point(source) if source in sources else infinite(source)))

    def contact_boxes(root, width, limit):
        """World boxes holding the exact contact at ``root`` (a sibling ghost's: the sibling's), the summed widths at
        most ``width`` where a level reaches it, else the narrowest at most ``limit``; or ``None``."""
        best = None
        for level in range(L_MAX+1):
            check()
            engine = Canonical(level)
            try:
                reference = contacts.get(id(root))
                if reference is not None:
                    try:
                        reference = _contact(data, engine, root, other_form)[0]
                    except _BudgetExhausted:
                        if id(root) in ghosts:
                            raise
                        reference = None
                if reference is None:
                    if id(root) in ghosts:
                        return None
                    reference = _branch_points(data, engine, root)
                world = data.world(engine, reference)
            except _BudgetExhausted:
                continue
            size = sum(box.hi-box.lo for box in world)
            if best is None or size < best[0]:
                best = size, world
            if size <= width:
                break
        return None if best is None or best[0] > limit else best[1]

    def chart_side(root):
        """Exact side of a root whose box straddles a chart end: the sign of (root - end) in the resultant's
        variable, 0 for a root in the closed chart, ``None`` where it is not decided.  Bezier: the variable is t and
        the end a rational, so it always is.  Angular: a rational end angle is the angle of an algebraic
        u = tan(angle/2) only for angle 0 at u = 0 (Lindemann); any other straddling box stays undecided."""
        for end in (0, 1):
            if not root.lo <= end <= root.hi:
                continue
            if data.angular:
                if (data.start+end*data.sweep == 0 and root.source is not None
                        and _vanishes_at(polynomial, [Fraction(0), Fraction(1)], root, None, check)):
                    return 0
                return None
            t = data.start+end*data.sweep
            lower, upper = root.source
            if _vanishes_at(polynomial, [-t, Fraction(1)], root, None, check):
                return 0
            if t <= lower:
                above = True
            elif t >= upper:
                above = False
            else:                               # one root in (lower, upper), not t: which side of t
                below = isolate_real_roots(_ptrim(polynomial), tolerance=Fraction(1, 2**112), interval=(lower, t),
                                           cancellation_check=lambda: _poll(check))
                above = not below
            outward = above if (data.sweep > 0) == (end == 1) else not above
            return (1 if end else -1) if outward else 0
        return None

    try:
        return _match_branch(published, tuple(roots), tol, residual, check, ghosts=frozenset(ghosts),
                             fold_end=fold_end, grazing=grazing, nearest=nearest, isolated=isolated)
    except _NoCorrespondence as refusal:
        stations = _exact_branch_stations(data, other, other_form, world_form, tuple(published), roots,
                                          ghosts, contact_boxes, tol, check, chart_side)
        if stations is None:
            raise R4MemberSupportRefusal(*refusal.args) from None
        return stations
