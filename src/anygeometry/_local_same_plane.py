"""L18 S1 (decision 153): same-plane faces sharing trim edges are not spatial competitors.

Admission is exact and fails closed: a pair that does not meet every condition stays an
ordinary spatial competitor, exactly as before. Conditions (l18-review/S1-CONDITIONS.md):

1. The caller used the decision-144 trim-graph route, so every shared edge was proven to be one
   curve and every other pair of trim curves of the selection was certified apart.
2. Both supports are ``Plane`` and are the same plane exactly; every trim control point of both
   faces lies exactly on it.
3. All trims of both faces are ``LinePath`` or ``BezierPath``.
4. The faces share at least one edge; each shared edge occurs once in each face, with exact
   control nets equal or reversed; every curve end common to both faces is an end of one of
   their shared edges (no extra corner contact, also not one joined through a third face).
5. Along every shared edge the faces lie on opposite sides (exact loop areas give each face's
   orientation; loops of one face must alternate in sign with the largest loop).
6. The exact parameter-1/2 point of every non-shared curve of each face is strictly outside the
   other face (exact even-odd ray test).

With 1, 5 and 6 the open faces are disjoint: a component of their common interior would have its
boundary in the finite vertex set.
"""
from fractions import Fraction as Q
from math import comb

from .arrangement_geometry import BezierPath, LinePath
from .surfaces import Plane
from ._local_curvature import LocalApproximationNotCertified

_DEPTH = 48
_HALF = Q(1, 2)


class _NotAdmitted(Exception):
    pass


class _Interrupted(Exception):
    """Carries an error raised by the caller's ``check`` past the non-admission handler."""

    def __init__(self, error):
        super().__init__(error)
        self.error = error


def _world_net(curve):
    from ._local_curve_geometry import _bezier_points
    if type(curve) is LinePath:
        if len(curve.start) != 3 or len(curve.end) != 3:
            raise _NotAdmitted
        return (tuple(Q(x) for x in curve.start), tuple(Q(x) for x in curve.end))
    if type(curve) is BezierPath:
        return _bezier_points(curve)
    raise _NotAdmitted


def _power(values):
    n = len(values)-1
    return [comb(n, k)*sum((-1)**(k-i)*comb(k, i)*values[i] for i in range(k+1)) for k in range(n+1)]


def _area_twice(net):
    """Exact integral of (u dv - v du) over a polynomial Bezier in the chart."""
    u, v = _power([p[0] for p in net]), _power([p[1] for p in net])
    total = Q(0)
    for a, ua in enumerate(u):
        for b, vb in enumerate(v):
            if b:
                total += ua*vb*Q(b, a+b)
            if a:
                total -= vb*ua*Q(a, a+b)
    return total


def _split(net, t):
    rows, left, right = list(net), [], []
    while rows:
        left.append(rows[0]); right.append(rows[-1])
        rows = [tuple(a+(b-a)*t for a, b in zip(p, q)) for p, q in zip(rows, rows[1:])]
    return tuple(left), tuple(reversed(right))


def _crossings(net, point, step):
    """Parity of half-open crossings of the ray {v = pv, u > pu} by an exact chart Bezier."""
    pu, pv = point
    parity, stack = 0, [(net, 0)]
    while stack:
        net, depth = stack.pop(); step()
        if net[0] == point or net[-1] == point:
            raise _NotAdmitted   # the point is on the curve
        us, vs = [p[0] for p in net], [p[1] for p in net]
        if len(net) > 2 and min(us) <= pu <= max(us) and min(vs) <= pv <= max(vs):
            # The point is in the piece's box: no shortcut may skip a possible boundary point.
            if depth >= _DEPTH:
                raise _NotAdmitted
            left, right = _split(net, _HALF)
            stack.extend(((left, depth+1), (right, depth+1)))
            continue
        if len(net) == 2:
            (u0, v0), (u1, v1) = net
            if ((u1-u0)*(pv-v0) == (v1-v0)*(pu-u0) and min(u0, u1) <= pu <= max(u0, u1)
                    and min(v0, v1) <= pv <= max(v0, v1)):
                raise _NotAdmitted   # the point is on the segment
        below = (net[0][1] > pv) != (net[-1][1] > pv)
        if min(vs) > pv or max(vs) <= pv or max(us) < pu:
            continue          # whole piece above, below (half-open) or left of the ray start
        if min(us) > pu:
            parity ^= below   # whole piece right of the start: parity is the endpoint change
            continue
        if len(net) == 2:
            if not below:
                continue
            x = u0+(pv-v0)*(u1-u0)/(v1-v0)
            if x == pu:
                raise _NotAdmitted   # the point is on the curve
            parity ^= x > pu
            continue
        if depth >= _DEPTH:
            raise _NotAdmitted
        left, right = _split(net, _HALF)
        stack.extend(((left, depth+1), (right, depth+1)))
    return parity


def _strictly_outside(point, loops, step):
    parity = 0
    for loop in loops:
        for net in loop:
            parity ^= _crossings(net, point, step)
    return not parity


def _orientation(loops):
    areas = [sum(_area_twice(net) for net in loop) for loop in loops]
    if any(area == 0 for area in areas):
        raise _NotAdmitted
    largest = max(range(len(areas)), key=lambda i: abs(areas[i]))
    sign = 1 if areas[largest] > 0 else -1
    if any((area > 0) == (sign > 0) for i, area in enumerate(areas) if i != largest):
        raise _NotAdmitted
    return sign


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _admit(frames, face, other, worlds, edges, step):
    frame = frames[face]
    offset = frame.offset()
    second = frames[other]
    if any(_cross(frame.normal, second.normal)) or \
            sum(n*x for n, x in zip(frame.normal, second.origin)) != offset:
        raise _NotAdmitted   # not the same plane, exactly
    for f in (face, other):
        for loop in worlds[f]:
            for net in loop:
                for p in net:
                    step()
                    if sum(n*x for n, x in zip(frame.normal, p)) != offset:
                        raise _NotAdmitted
    charts = {f: tuple(tuple(tuple(frame.uv(p) for p in net) for net in loop) for loop in worlds[f])
              for f in (face, other)}
    ids = {f: [e for loop in edges[f] for e in loop] for f in (face, other)}
    shared = set(ids[face]) & set(ids[other])
    if not shared or any(ids[f].count(e) != 1 for f in (face, other) for e in shared):
        raise _NotAdmitted
    # The trim graph lets A and B meet only at common curve ends or along shared edges. Every
    # common end must be an end of one of THEIR shared edges: a corner joined only through a
    # third face is a contact outside this joint.
    joint = {p for loop, ids_ in ((charts[face], edges[face]),) for row, e in zip((n for l in loop for n in l),
             (e for l in ids_ for e in l)) if e in shared for p in (row[0], row[-1])}
    common = ({n[0] for l in charts[face] for n in l} | {n[-1] for l in charts[face] for n in l}) & \
             ({n[0] for l in charts[other] for n in l} | {n[-1] for l in charts[other] for n in l})
    if not common <= joint:
        raise _NotAdmitted
    sign = {f: _orientation(charts[f]) for f in (face, other)}
    flat = {f: dict(zip(ids[f], (net for loop in charts[f] for net in loop))) for f in (face, other)}
    for e in shared:
        a, b = flat[face][e], flat[other][e]
        direction = 1 if a == b else -1 if a == b[::-1] else 0
        if not direction or sign[face] != -direction*sign[other]:
            raise _NotAdmitted
    for f, g in ((face, other), (other, face)):
        for e, net in flat[f].items():
            if e in shared:
                continue
            middle = _split(net, _HALF)[0][-1]
            if not _strictly_outside(middle, charts[g], step):
                raise _NotAdmitted


def _reraise(error):
    """Raise ``error`` keeping its own ``__context__`` even when called inside an outer handler."""
    context = error.__context__
    try:
        raise error
    finally:
        error.__context__ = context


def same_plane_pairs(supports, face_loops, *, check, budget=1 << 20):
    """Exact admission of S1 pairs; returns a frozenset of frozenset({face, other}).

    ``face_loops`` maps each selected face to its trim loops, each a tuple of
    ``(curve, source_edge)``. Any unproven condition leaves the pair out.
    """
    from .planar_exact import ExactPlane
    used = 0

    def step():
        nonlocal used
        used += 1
        if used > budget:
            raise LocalApproximationNotCertified('same-plane admission budget exhausted')
        if used % 256 == 0:
            try:
                check()
            except BaseException as error:
                raise _Interrupted(error) from None

    worlds, edges, frames = {}, {}, {}
    for face, loops in face_loops.items():
        check()
        if type(supports.get(face)) is not Plane:
            continue
        try:
            frames[face] = ExactPlane.from_plane(supports[face])
            worlds[face] = tuple(tuple(_world_net(curve) for curve, edge in loop) for loop in loops)
            edges[face] = tuple(tuple(edge for curve, edge in loop) for loop in loops)
        except (_NotAdmitted, TypeError, ValueError, OverflowError, ZeroDivisionError, LocalApproximationNotCertified):
            frames.pop(face, None); worlds.pop(face, None); edges.pop(face, None)
    admitted = set()
    faces = tuple(worlds)
    for i, face in enumerate(faces):
        for other in faces[i+1:]:
            check()
            if not set(e for loop in edges[face] for e in loop) & set(e for loop in edges[other] for e in loop):
                continue
            try:
                _admit(frames, face, other, worlds, edges, step)
            except _Interrupted as interrupted:
                # A caller's error (cancellation, refusal, anything else) is never a
                # non-admission. Re-raised outside this handler: its own cause is kept.
                pending = interrupted.error
            except (_NotAdmitted, ZeroDivisionError):
                continue
            else:
                pending = None
            if pending is not None:
                _reraise(pending)
            admitted.add(frozenset((face, other)))
    check()
    return frozenset(admitted)
