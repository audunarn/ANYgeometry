"""L18 S2a (decision 157): a plane meeting a polynomial patch at an angle along one shared edge.

Opt-in, default off (decision 163, after ANYmesher L41): the field admits joint wedges only
inside ``experimental_joint_wedge()``, and every issued ``JointWedge`` record carries that
acknowledgement. With the opt-in off the field never calls this admission, so its answers are
those of main plus the same-plane rule (decision 153).

Admission is exact and fails closed: a pair that does not meet every condition stays an
ordinary spatial competitor, exactly as before (and then refuses, since the faces touch).
Design: l18-review/L18-S2-DESIGN-NOTE.md sections 2, 3 and 7.

Conditions for a pair (patch face A, plane face B):

1. The caller used the decision-144 trim-graph route without sweep unions, so every shared edge
   was proven to be one curve and every other pair of trim curves was certified apart.
2. A's support is exactly ``NurbsSurface``: one clamped Bezier span in each direction over its
   whole knot range, with all weights exactly equal and positive (a polynomial patch).
   B's support is exactly ``Plane``.
3. A and B share exactly one edge E, used once by each. The exact world control net of E's
   occurrence on A equals (in either direction) exactly one boundary row of A's control net,
   and E's occurrence on B has the same net: E is a full boundary iso-curve of the patch.
4. With the patch oriented so that E is v = 0 and the plane N.x = c, the signed height
   h(u, v) = N.A(u, v) - c has Bernstein coefficients h[i][0] = 0 (E lies on the plane), so
   h = v*g exactly with g[i][j-1] = n*h[i][j]/j. The Bernstein coefficients of g, subdivided
   under the spatial box budget, have one strict sign: |g| >= g_min > 0 on the whole patch.

Then for every point a = A(u, v): dist(a, plane) = |h|/|N| >= g_min*v/|N|, and
dist(a, E) <= |A(u, v) - A(u, 0)| <= L_v*v, with L_v the largest length in the v-derivative
net. So dist(a, B) >= dist(a, plane) >= s*dist(a, E) with s = g_min/(|N|*L_v), on the whole
patch and with no band limit. In particular A meets B's plane only along E. ``slope_lower``
is an exact rational lower bound of s. What the field then promises is stated once, in
``JointWedge``.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction as Q

from .nurbs import NurbsSurface, _sqrt_down
from .surfaces import Plane
from ._local_curvature import LocalApproximationNotCertified

JOINT_WEDGE = 'joint_wedge'
#: Recorded in every issued ``JointWedge``: the consumer opted in to the joint-wedge exception.
JOINT_WEDGE_ACKNOWLEDGEMENT = 'experimental_joint_wedge'
# None (off) when idle, as for the other opt-ins.
_OPT_IN = ContextVar('anygeometry_experimental_joint_wedge', default=None)


@contextmanager
def experimental_joint_wedge():
    """Opt in to the joint-wedge exception (decisions 157, 163), default off.

    Inside, ``query_local_approximation_field`` may admit a plane and a polynomial patch that
    meet at an angle along one shared edge and record a ``JointWedge`` for the pair. The
    consumer must then honour the whole promise stated in ``JointWedge``, in particular refuse
    any other contact inside ``reach_upper``. The setting is read once, when the query starts.
    """
    token = _OPT_IN.set(True)
    try:
        yield
    finally:
        _OPT_IN.reset(token)


def joint_wedge_enabled():
    return _OPT_IN.get() is True
_CHECK_PERIOD = 256   # box visits between caller checks
_HALF = Q(1, 2)


class _NotAdmitted(Exception):
    pass


class _Interrupted(Exception):
    """Carries a caller check or budget refusal past the non-admission handler unchanged."""
    def __init__(self, error):
        super().__init__(error)
        self.error = error


@dataclass(frozen=True)
class WedgeCertificate:
    """The exact slope of one admitted joint, before the field's tile limits are known."""
    patch_face: int
    plane_face: int
    edge: int
    slope_lower: Q


@dataclass(frozen=True)
class JointWedge:
    """The local field's promise for an angled joint (W3). This docstring is the one place
    where the promise is stated. Issued only under ``experimental_joint_wedge()``; ANYmesher
    accepts it conditionally (L41) and no certification may rely on it without that opt-in,
    which ``acknowledgement`` records (always ``JOINT_WEDGE_ACKNOWLEDGEMENT``).

    Let E be source edge ``edge``, shared by ``patch_face`` (A) and ``plane_face`` (B), and
    s = ``slope_lower``: every point a of A satisfies dist(a, B) >= s*dist(a, E). Let dA =
    ``patch_limit_upper`` and dB = ``plane_limit_upper`` be the largest face-tile limits of A and
    B. Every limit the field's cell, boundary and planning queries return for a face is a minimum
    that includes one of that face's tiles, so it is at most dA (for A) or dB (for B). Then for
    any approximations A' of A and B' of B within the limits the field returns:

    - a source point of A within dA + dB of B lies within ``band_upper`` = (dA + dB)/s of E;
    - every common point of A' and B', and every source point of A or B within dA + dB of the
      other face, lies within ``reach_upper`` = band_upper + dA + dB of E.

    Outside that reach the two approximations are proven apart. Inside it the field makes no
    clearance claim between A and B: the positive tile clearance in the ledger must not be read
    as "no contact" there. Contact inside the reach is the joint itself, to be connected by
    shared nodes on E; any other contact there is the consumer's refusal. The field refuses
    (typed) unless ``reach_upper`` is strictly below ``edge_clearance_lower``, the least trim-graph
    clearance of E's occurrences. That clearance bounds the distance from E to the trim curves
    NOT incident to E, so the reach reaches none of them. Curves that end at E's vertices (the
    patch's side edges, the plane face's neighbouring edges) do enter the reach near those
    vertices: the reach makes no claim about them, and the pairs they belong to keep their own
    certificates.
    """
    patch_face: int
    plane_face: int
    edge: int
    slope_lower: Q
    patch_limit_upper: Q
    plane_limit_upper: Q
    band_upper: Q
    reach_upper: Q
    edge_clearance_lower: Q
    acknowledgement: str


def _dot(a, b):
    return sum((x*y for x, y in zip(a, b)), Q(0))


def _patch_points(support):
    """Exact polynomial Bezier control points P[i][j] (i along u, j along v), or not admitted."""
    from ._local_trim_graph_stars import _single_span
    if type(support) is not NurbsSurface:
        raise _NotAdmitted
    if not (_single_span(support.knots_u, support.degree_u) and _single_span(support.knots_v, support.degree_v)):
        raise _NotAdmitted
    if tuple(map(Q, support.u_range)) != (Q(support.knots_u[0]), Q(support.knots_u[-1])) or \
            tuple(map(Q, support.v_range)) != (Q(support.knots_v[0]), Q(support.knots_v[-1])):
        raise _NotAdmitted
    net = support.exact_net()
    if len(net) != support.degree_u+1 or any(len(row) != support.degree_v+1 for row in net):
        raise _NotAdmitted
    weights = {h[3] for row in net for h in row}
    if len(weights) != 1:
        raise _NotAdmitted   # only exactly constant weights are a polynomial patch
    weight = weights.pop()
    if weight <= 0:
        raise _NotAdmitted
    return tuple(tuple(tuple(x/weight for x in h[:3]) for h in row) for row in net)


def _rim_oriented(points, rim):
    """The net re-indexed so that the rim is column j = 0; exactly one side must match."""
    sides = []
    for name, row in (('v0', tuple(r[0] for r in points)), ('v1', tuple(r[-1] for r in points)),
                      ('u0', points[0]), ('u1', points[-1])):
        if row == rim or row == rim[::-1]:
            sides.append(name)
    if len(sides) != 1:
        raise _NotAdmitted
    side = sides[0]
    if side == 'v0':
        return points
    if side == 'v1':
        return tuple(row[::-1] for row in points)
    rows = points if side == 'u0' else points[::-1]
    return tuple(tuple(row[j] for row in rows) for j in range(len(rows[0])))


def _split_u(net, t):
    out_l, out_r = [], []
    for column in zip(*net):
        rows, lo, hi = list(column), [], []
        while rows:
            lo.append(rows[0]); hi.append(rows[-1])
            rows = [a+(b-a)*t for a, b in zip(rows, rows[1:])]
        out_l.append(lo); out_r.append(hi[::-1])
    return tuple(zip(*out_l)), tuple(zip(*out_r))


def _split_v(net, t):
    left, right = [], []
    for row in net:
        values, lo, hi = list(row), [], []
        while values:
            lo.append(values[0]); hi.append(values[-1])
            values = [a+(b-a)*t for a, b in zip(values, values[1:])]
        left.append(tuple(lo)); right.append(tuple(hi[::-1]))
    return tuple(left), tuple(right)


def _one_sign_lower(g, step, depth_limit, split=None, at_depth_limit=None):
    """g_min > 0 with |g| >= g_min on [0,1]^2 and g of one strict sign, or not admitted.

    ``split`` charges one subdivision; ``at_depth_limit`` is called where an unresolved box
    reaches ``depth_limit`` (it may raise a refusal; returning means non-admission).
    """
    if split is None:
        from .plane_nurbs import charge_split as split
    stack, sign, lower = [(tuple(map(tuple, g)), 0)], 0, None
    while stack:
        net, depth = stack.pop(); step()
        corners = (net[0][0], net[0][-1], net[-1][0], net[-1][-1])
        if any(c == 0 for c in corners) or (sign and any((c > 0) != (sign > 0) for c in corners)):
            raise _NotAdmitted   # corner values are exact values of g: a zero or a sign change
        if any(c > 0 for c in corners) and any(c < 0 for c in corners):
            raise _NotAdmitted   # g changes sign inside this box: a proven second contact
        values = [x for row in net for x in row]
        low, high = min(values), max(values)
        if low > 0 or high < 0:
            here = 1 if low > 0 else -1
            if sign and here != sign:
                raise _NotAdmitted   # g changes sign: a second contact with the plane
            sign = here
            bound = low if here > 0 else -high
            lower = bound if lower is None else min(lower, bound)
            continue
        if depth >= depth_limit:
            if at_depth_limit is not None:
                at_depth_limit()
            raise _NotAdmitted   # g reaches zero (tangent joint) or is not resolved
        children = [net]
        if len(net) > 1:
            children = [half for piece in children for half in _split_u(piece, _HALF)]
        if len(net[0]) > 1:
            children = [half for piece in children for half in _split_v(piece, _HALF)]
        if len(children) == 1:
            raise _NotAdmitted   # constant coefficient that is not of one strict sign
        split()
        stack.extend((child, depth+1) for child in children)
    if lower is None or lower <= 0:
        raise _NotAdmitted
    return lower


def _slope(patch, plane, rim, step, depth_limit, split=None, at_depth_limit=None):
    from .planar_exact import ExactPlane
    points = _rim_oriented(_patch_points(patch), rim)
    frame = ExactPlane.from_plane(plane)
    normal, offset = frame.normal, frame.offset()
    h = tuple(tuple(_dot(normal, p)-offset for p in row) for row in points)
    if any(row[0] != 0 for row in h):
        raise _NotAdmitted   # the rim is not exactly on the plane
    n = len(points[0])-1
    if n < 1:
        raise _NotAdmitted
    g = tuple(tuple(n*row[j]/j for j in range(1, n+1)) for row in h)
    g_min = _one_sign_lower(g, step, depth_limit, split, at_depth_limit)
    speed2 = max(sum(((n*(b-a))**2 for a, b in zip(p, q)), Q(0))
                 for row in points for p, q in zip(row, row[1:]))
    normal2 = _dot(normal, normal)
    if speed2 <= 0 or normal2 <= 0:
        raise _NotAdmitted
    slope = _sqrt_down(g_min*g_min/(normal2*speed2))
    if slope <= 0:
        raise _NotAdmitted
    return slope


def plane_patch_wedges(supports, face_loops, *, check, exclude=frozenset()):
    """Exact S2a admission; returns {frozenset({patch, plane}): WedgeCertificate}.

    ``face_loops`` maps each selected face to its trim loops, each a tuple of
    ``(curve, source_edge)``. Pairs in ``exclude`` (S1 pairs) are skipped. Any unproven
    condition leaves the pair out: it stays an ordinary spatial competitor.
    """
    from ._local_trim_graph_stars import _exact_net
    from .predicates import DEFAULT_INTERSECTION_QUALIFICATION_POLICY
    from .plane_nurbs import PlaneNurbsNotCertified, charge_box, charge_split, depth_limit
    policy = DEFAULT_INTERSECTION_QUALIFICATION_POLICY
    depth = depth_limit(policy.max_subdivision_depth)
    # An active qualification budget whose depth cap is below this helper's own limit: an
    # unresolved box at that cap is the budget's refusal, as in plane_nurbs, not a non-admission.
    capped = depth < policy.max_subdivision_depth

    def split():
        try:
            charge_split()   # a work guard may refuse here; that is never a non-admission
        except BaseException as error:
            raise _Interrupted(error) from None

    def at_depth_limit():
        if capped:
            raise _Interrupted(PlaneNurbsNotCertified(
                f'joint wedge sign not resolved within the active depth cap {depth}'))
    occurrences = {}
    for face, loops in face_loops.items():
        rows = {}
        for loop in loops:
            for curve, edge in loop:
                rows.setdefault(edge, []).append(curve)
        occurrences[face] = rows
    admitted = {}
    patches = tuple(face for face in face_loops if type(supports.get(face)) is NurbsSurface)
    planes = tuple(face for face in face_loops if type(supports.get(face)) is Plane)
    for patch in patches:
        for plane in planes:
            check()
            pair = frozenset((patch, plane))
            if pair in exclude:
                continue
            shared = set(occurrences[patch]) & set(occurrences[plane])
            if len(shared) != 1:
                continue   # no joint, or several shared edges: not S2a
            edge = next(iter(shared))
            if len(occurrences[patch][edge]) != 1 or len(occurrences[plane][edge]) != 1:
                continue
            used = 0

            def step():
                nonlocal used
                used += 1
                try:
                    charge_box()   # every visit counts against an active qualification budget
                    if used % _CHECK_PERIOD == 0:
                        check()
                except BaseException as error:
                    raise _Interrupted(error) from None
                if used > policy.max_boxes_per_pair:
                    raise _NotAdmitted
            try:
                rim = _exact_net(occurrences[patch][edge][0])
                other = _exact_net(occurrences[plane][edge][0])
                if rim is None or other is None or (other != rim and other != rim[::-1]):
                    continue
                slope = _slope(supports[patch], supports[plane], rim, step, depth, split, at_depth_limit)
            except _Interrupted as interrupted:
                # Cancellation, a caller refusal, a work-guard refusal or an exhausted
                # qualification budget (boxes or depth) is a refusal, never a non-admission.
                # Re-raised below, outside this handler, so its own cause and context are kept.
                pending = interrupted.error
            except (_NotAdmitted, TypeError, ValueError, OverflowError, ZeroDivisionError, IndexError):
                continue
            else:
                pending = None
            if pending is not None:
                raise pending
            admitted[pair] = WedgeCertificate(patch, plane, edge, slope)
    check()
    return admitted


def finish_joint_wedges(certificates, face_limits, edge_clearances):
    """The issued promise per pair, or a typed refusal when a reach is not below its edge clearance.

    ``face_limits`` maps a face to its largest face-tile limit, which bounds every limit the
    field's queries return for it;
    ``edge_clearances`` maps a source edge to the least trim-graph clearance of its occurrences.
    """
    records = {}
    for pair, cert in certificates.items():
        patch_limit, plane_limit = face_limits[cert.patch_face], face_limits[cert.plane_face]
        band = (patch_limit+plane_limit)/cert.slope_lower
        reach = band+patch_limit+plane_limit
        clearance = edge_clearances.get(cert.edge)
        if clearance is None or not reach < clearance:
            raise LocalApproximationNotCertified('joint wedge reach is not below the trim clearance at its edge')
        records[pair] = JointWedge(cert.patch_face, cert.plane_face, cert.edge, cert.slope_lower,
                                   patch_limit, plane_limit, band, reach, clearance,
                                   JOINT_WEDGE_ACKNOWLEDGEMENT)
    return records
