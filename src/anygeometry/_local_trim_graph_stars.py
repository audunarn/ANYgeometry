"""Trim-graph branch stars for selections whose faces share trim edges (decision 144).

Used only when one source edge occurs more than once among the selected trim
loops; every other selection keeps ``certify_curve_stars`` unchanged.

* Occurrences of one source edge are one feature: they never compete with
  each other. Each occurrence still competes with its own complement, as in
  ``certify_curve_stars``. The exclusion needs the occurrences to be one
  curve: all must have the same exact endpoint anchors AND either identical
  definitions or the same exact Bezier control net up to reversal (lines,
  Bezier paths, single-span polynomial NURBS curves, and full boundary
  iso-curves of single-span polynomial tensor patches). Anything else
  refuses typed; the source edge id alone is never trusted.
* Vertices are source junctions: curve ends that coincide must be joined through loop
  adjacency or through occurrences of one shared edge (each join preserves the source vertex);
  ends that merely coincide in position refuse. Within a junction, positions are exact anchors. A star that reaches past an endpoint
  takes the near part of EVERY other branch meeting there into its outer
  domain, and each (own, branch) pair must pass the same monotone projection
  test a loop corner passes. A degree-two vertex is the loop corner; a vertex
  where three or more branches meet is certified pairwise. Undecided cases
  subdivide and refuse at the existing depth and work limits.
* Geometrically coincident edges with different source ids are NOT shared:
  they stay competitors and refuse (distance zero).

This private producer grants no contact or material-side exclusion authority.
"""
from fractions import Fraction as Q
from dataclasses import replace
from ._local_curve_geometry import bound_curve_geometry, _bezier_points
from ._local_curve_stars import CurveStar, _anchor, _dot_lower
from ._local_curvature import LocalApproximationNotCertified
from .arrangement_geometry import BezierPath, LinePath
from .nurbs import NurbsCurve, NurbsSurface, CurveOnSurface
from .definition_binding import definition_checksum
from .nurbs import _sqrt_down
from .predicates import DEFAULT_INTERSECTION_QUALIFICATION_POLICY
from .plane_nurbs import charge_split


def _direction(tangents):
    midpoints = [tuple((x+y)/2 for x, y in t) for t in tangents]
    return tuple(sum((m[axis]/sum(map(abs, m)) for m in midpoints if any(m)), Q(0)) for axis in range(3))


def _monotone(own, branch=()):
    """Exact test that one direction q has a positive lower dot on every tangent box.

    Candidates: the L1-averaged direction of the loop-corner test and, for a
    (own, branch) pair, the direction with equal unit dot on both averaged
    directions (as the straight-corner route uses). Only the exact check
    decides; the candidates are proposals.
    """
    tangents = [*own, *branch]
    candidates = [_direction(tangents)]
    if branch:
        u, v = _direction(branch), _direction(own)
        a = sum(x*x for x in u); b = sum(x*y for x, y in zip(u, v)); c = sum(y*y for y in v)
        det = a*c-b*b
        if det > 0:
            candidates.append(tuple((c-b)*x/det+(a-b)*y/det for x, y in zip(u, v)))
    return any(any(q) and all(_dot_lower(q, t) > 0 for t in tangents) for q in candidates)


def _negated(tangent):
    return tuple((-hi, -lo) for lo, hi in tangent)


def _single_span(knots, degree):
    knots = tuple(map(Q, knots))
    return (len(knots) == 2*(degree+1) and len(set(knots[:degree+1])) == 1
            and len(set(knots[degree+1:])) == 1 and knots[0] < knots[-1])


def _polynomial(weights):
    if weights is None:
        return True
    flat = [w for row in weights for w in row] if weights and isinstance(weights[0], (tuple, list)) else list(weights)
    values = {Q(w) for w in flat}
    return len(values) == 1 and next(iter(values)) > 0


def _clamped(knots, degree):
    knots = tuple(map(Q, knots))
    return (len(knots) > 2*degree+1 and len(set(knots[:degree+1])) == 1
            and len(set(knots[-(degree+1):])) == 1 and knots[0] < knots[-1])


def _boundary_index(normalized, chart_range, knots, degree):
    """Net row/column index of the exact boundary iso-curve at a normalized chart coordinate, else None.

    The coordinate is mapped through the support range first; only an exact clamped end knot
    selects the first or last row (an interior iso-curve or a reversed range never matches blindly).
    """
    if not _clamped(knots, degree):
        return None
    low, high = map(Q, chart_range)
    value = low+normalized*(high-low)
    if value == Q(knots[0]):
        return 0
    if value == Q(knots[-1]):
        return -1
    return None


def _exact_net(curve):
    """Exact world Bezier control net of the whole curve in its own direction, or None."""
    try:
        kind = type(curve)
        if kind is LinePath:
            if len(curve.start) != 3 or len(curve.end) != 3:
                return None
            return (tuple(Q(x) for x in curve.start), tuple(Q(x) for x in curve.end))
        if kind is BezierPath:
            return _bezier_points(curve)
        if kind is NurbsCurve:
            if (curve.dimension != 3 or not _polynomial(curve.weights)
                    or not _single_span(curve.knots, curve.degree)):
                return None
            a, b = map(Q, curve.domain)
            ends = (Q(curve.knots[0]), Q(curve.knots[-1]))
            net = tuple(tuple(Q(x) for x in row) for row in curve.controls)
            return net if (a, b) == ends else net[::-1] if (b, a) == ends else None
        if kind is CurveOnSurface and type(curve.support) is NurbsSurface:
            from ._local_curve_geometry import _affine_uv_map
            surface, affine = curve.support, _affine_uv_map(curve.pcurve)
            if affine is None or not _polynomial(surface.weights):
                return None
            (u0, v0), (du, dv) = affine
            rows = surface.controls
            if dv == 0 and abs(du) == 1 and v0 in (0, 1) and u0 == (0 if du > 0 else 1):
                index = _boundary_index(v0, surface.v_range, surface.knots_v, surface.degree_v)
                if index is None or not _single_span(surface.knots_u, surface.degree_u) or \
                        tuple(map(Q, surface.u_range)) != (Q(surface.knots_u[0]), Q(surface.knots_u[-1])):
                    return None
                net = [row[index] for row in rows]
            elif du == 0 and abs(dv) == 1 and u0 in (0, 1) and v0 == (0 if dv > 0 else 1):
                index = _boundary_index(u0, surface.u_range, surface.knots_u, surface.degree_u)
                if index is None or not _single_span(surface.knots_v, surface.degree_v) or \
                        tuple(map(Q, surface.v_range)) != (Q(surface.knots_v[0]), Q(surface.knots_v[-1])):
                    return None
                net = list(rows[index])
            else:
                return None
            if du < 0 or dv < 0:
                net = net[::-1]
            matrix = tuple(tuple(map(Q, row)) for row in curve.transform)
            if len(matrix) < 3 or any(len(row) != 4 for row in matrix[:3]):
                return None
            if len(matrix) == 4 and matrix[3] != (0, 0, 0, 1):
                return None
            return tuple(tuple(sum((matrix[i][j]*Q(p[j]) for j in range(3)), matrix[i][3]) for i in range(3))
                         for p in net)
    except (TypeError, ValueError, OverflowError, AttributeError, IndexError, LocalApproximationNotCertified):
        return None
    return None


def _one_curve(members, curves, signatures):
    if len({signatures[m] for m in members}) == 1:
        return True
    nets = [_exact_net(curves[m]) for m in members]
    if any(net is None for net in nets):
        return False
    first = nets[0]
    return all(net == first or net == first[::-1] for net in nets[1:])


def certify_trim_graph_stars(loops, edges, *, check=lambda: None, policy=None, faces=None):
    from ._local_clearance_bvh import (CompetitorPiece, ClearanceBudget, ClearanceBVHRefused,
        build_clearance_bvh, query_clearance_bvh)
    policy = policy or DEFAULT_INTERSECTION_QUALIFICATION_POLICY
    curves = tuple(c for loop in loops for c in loop)
    edges = tuple(edges)
    if not curves:
        raise LocalApproximationNotCertified('empty curve star source')
    if len(edges) != len(curves):
        raise LocalApproximationNotCertified('trim graph edge identities do not match occurrences')
    beziers = {i: _bezier_points(c) for i, c in enumerate(curves) if type(c) is BezierPath}
    signatures = tuple(definition_checksum(c) for c in curves)
    used = 0
    budget = None

    def guarded():
        check()
        if any(_bezier_points(curves[i]) != points for i, points in beziers.items()):
            raise LocalApproximationNotCertified('trim graph Bezier controls changed')
        if budget is not None and used+budget.counters.operations > policy.max_boxes_per_pair:
            raise LocalApproximationNotCertified('combined curve-star work budget exhausted')
        if tuple(definition_checksum(c) for c in curves) != signatures:
            raise LocalApproximationNotCertified('curve star source changed')
    budget = ClearanceBudget(policy.max_boxes_per_pair, max_depth=policy.max_subdivision_depth,
        cancellation_check=lambda phase: (guarded() or False))

    def bounds(index, a, b):
        nonlocal used
        guarded()
        remaining = policy.max_boxes_per_pair-used-budget.counters.operations
        if remaining < 1:
            raise LocalApproximationNotCertified('curve star box budget exhausted')
        result = bound_curve_geometry(curves[index], a, b,
            policy=replace(policy, max_boxes_per_pair=remaining),
            cancellation_check=lambda phase: (guarded() or False))
        used += result.boxes
        return result.pieces

    ends = []
    for curve in curves:
        guarded()
        ends.append((_anchor(curve, 0), _anchor(curve, 1)))
    offset = 0
    for loop in loops:
        if not loop:
            raise LocalApproximationNotCertified('empty trim loop')
        for k in range(len(loop)):
            if ends[offset+k][1] != ends[offset+(k+1) % len(loop)][0]:
                raise LocalApproximationNotCertified('trim corner or closed seam lacks exact owner anchor')
        offset += len(loop)
    groups = {}
    for index, edge in enumerate(edges):
        groups.setdefault(edge, []).append(index)
    for members in groups.values():
        guarded()
        pair = sorted(ends[members[0]], key=repr)
        for member in members[1:]:
            if sorted(ends[member], key=repr) != pair:
                raise LocalApproximationNotCertified('shared source edge occurrences disagree at an endpoint')
        if len(members) > 1 and not _one_curve(members, curves, signatures):
            raise LocalApproximationNotCertified('shared source edge occurrences are not proven to be one curve')
    incidences = {}
    for index, pair in enumerate(ends):
        for end in (0, 1):
            incidences.setdefault(pair[end], []).append((index, end))
    # Junctions are topological, never positional alone: curve ends that coincide must be one
    # source vertex, joined through loop adjacency or through occurrences of one shared edge.
    # Ends of unrelated curves meeting at a point (a point contact, a pinch) refuse.
    # Face membership: loops that share a face are one face group (``faces`` must give each
    # loop the faces it belongs to; loops of unrelated faces must not share a member). Without
    # ``faces`` every loop is its own face.
    adjacency, loop_of, offset = [], [], 0
    for number, loop in enumerate(loops):
        for k in range(len(loop)):
            adjacency.append(((offset+k, 1), (offset+(k+1) % len(loop), 0)))
            loop_of.append(number)
        offset += len(loop)
    owner = list(range(len(loops)))

    def top(number):
        while owner[number] != number:
            number = owner[number]
        return number
    if faces is not None:
        if len(faces) != len(loops):
            raise LocalApproximationNotCertified('trim graph face membership does not match its loops')
        seen = {}
        for number, members in enumerate(faces):
            for face in members:
                if face in seen:
                    here, previous = top(number), top(seen[face])
                    owner[max(here, previous)] = min(here, previous)
                else:
                    seen[face] = number
    faced = [top(loop_of[index]) for index in range(len(curves))]

    def correspondence(first, member):
        """Endpoint pairs of two occurrences of one shared edge (each preserves the source vertex)."""
        if ends[first][0] != ends[first][1]:
            # Distinct end positions: position fixes the endpoint correspondence.
            return [((member, end), (first, 0 if ends[member][end] == ends[first][0] else 1)) for end in (0, 1)]
        # Both ends at one position: the correspondence needs the occurrences' direction.
        # Identical definitions run the same way; otherwise exact nets decide; a net equal to its
        # own reverse leaves it ambiguous (refuse rather than merge vertices).
        if signatures[member] == signatures[first]:
            direction = 1
        else:
            a, b = _exact_net(curves[first]), _exact_net(curves[member])
            if a is None or b is None or a == a[::-1]:
                raise LocalApproximationNotCertified('shared source edge endpoint correspondence is ambiguous')
            direction = 1 if a == b else -1 if a == b[::-1] else 0
            if not direction:
                raise LocalApproximationNotCertified('shared source edge endpoint correspondence is ambiguous')
        return [((member, end), (first, end if direction > 0 else 1-end)) for end in (0, 1)]

    links, face_links = [], []
    for members in groups.values():
        for member in members[1:]:
            links.extend(correspondence(members[0], member))
        # Within a face, link to that face's own first occurrence, so the result does not depend
        # on which loop holds the selection's first occurrence.
        representative = {}
        for member in members:
            first = representative.setdefault(faced[member], member)
            if first != member:
                face_links.extend(correspondence(first, member))

    def union_root(pairs):
        parent = {}

        def root(node):
            while parent.get(node, node) != node:
                parent[node] = parent.get(parent[node], parent[node])   # path halving
                node = parent[node]
            return node
        for x, y in pairs:
            x, y = root(x), root(y)
            if x != y:
                parent[x] = y
        return root

    # (1) Across the selection: curve ends that coincide must be one source vertex.
    root = union_root(adjacency+links)
    for vertex, nodes in incidences.items():
        if len({root(node) for node in nodes}) != 1:
            raise LocalApproximationNotCertified('trim graph curves meet at a point that is not one source vertex')
    # (2) Within each face: a face may pass through a source vertex more than once only when its
    # OWN topology joins the visits (loop adjacency, or two occurrences of one of its own edges,
    # as along a seam). Visits joined only through other faces' edges are a pinch of the face.
    # Faces are disjoint, so one union-find over face-internal joins gives every face's classes.
    # (A valid model cannot produce such a pinch: face validation rejects a repeated edge or a
    # reused end point within a loop or across a face's loops; direct callers can.)
    local_root = union_root(adjacency+face_links)
    for vertex, nodes in incidences.items():
        seen_roots = {}
        for node in nodes:
            if seen_roots.setdefault(faced[node[0]], local_root(node)) != local_root(node):
                raise LocalApproximationNotCertified('a trim face passes through one source vertex more than once')
    guarded()   # the junction check runs no callback; one live check covers it

    pending = [(k, Q(j, 8), Q(j+1, 8), 0) for k in range(len(curves)) for j in range(8)]
    stars = []
    while pending:
        k, a, b, depth = pending.pop()
        width = b-a
        left, right = a-width/2, b+width/2
        own = (max(left, Q(0)), min(right, Q(1)))
        own_pieces = bounds(k, *own)
        domains = [(k, *own)]
        outer = list(own_pieces)
        tests = []
        for end, overflow in ((0, -left), (1, right-1)):
            if overflow <= 0:
                continue
            if overflow >= 1:
                raise LocalApproximationNotCertified('trim graph star overflows a whole branch')
            vertex = ends[k][end]
            branches = [(j, e) for j, e in incidences[vertex]
                        if (j, e) != (k, end) and (j == k or edges[j] != edges[k])]
            if not branches:
                raise LocalApproximationNotCertified('trim graph vertex has no continuation')
            for j, e in branches:
                lo, hi = (Q(0), overflow) if e == 0 else (1-overflow, Q(1))
                pieces = bounds(j, lo, hi)
                domains.append((j, lo, hi))
                outer.extend(pieces)
                # Path through the vertex: branch -> vertex -> own at the start, own -> vertex -> branch at the end.
                forward = (e == 1) if end == 0 else (e == 0)
                branch = [p.tangent if forward else _negated(p.tangent) for p in pieces]
                tests.append(([p.tangent for p in own_pieces], branch))
        if not tests:
            tests = [([p.tangent for p in own_pieces], [])]
        if not all(_monotone(own_tangents, branch) for own_tangents, branch in tests):
            if depth >= policy.max_subdivision_depth:
                raise LocalApproximationNotCertified('trim graph branch star projection unresolved')
            charge_split()
            mid = (a+b)/2
            pending.extend(((k, a, mid, depth+1), (k, mid, b, depth+1)))
            continue
        inners = [(*sorted(p.parameter_range), p.world_box) for p in bounds(k, a, b)]
        excluded = {}
        for other, lo, hi in domains:
            excluded.setdefault(other, []).append((lo, hi))
        competitors = []
        for other in range(len(curves)):
            if other != k and edges[other] == edges[k]:   # another occurrence of the same edge
                continue
            intervals = sorted(excluded.get(other, ()))
            cursor = Q(0)
            for lo, hi in (*intervals, (Q(1), Q(1))):
                if cursor < lo:
                    for piece in bounds(other, cursor, lo):
                        u, v = sorted(piece.parameter_range)
                        competitors.append((other, u, v, piece.world_box))
                cursor = max(cursor, hi)
        if not competitors:
            raise LocalApproximationNotCertified('empty curve competitor domain needs separate proof')
        for refinement in range(policy.max_subdivision_depth+1):
            guarded()
            try:
                tree = build_clearance_bvh(tuple(CompetitorPiece((other, lo, hi), box)
                    for other, lo, hi, box in competitors), budget=budget)
                results = [query_clearance_bvh(tree, box, budget=budget) for lo, hi, box in inners]
            except ClearanceBVHRefused as error:
                raise LocalApproximationNotCertified(str(error)) from error
            if all(result.status == 'positive' for result in results):
                distance = _sqrt_down(min(result.minimum_squared for result in results))
                break
            if refinement == policy.max_subdivision_depth:
                raise LocalApproximationNotCertified('nonlocal curve clearance unresolved')
            keys = {key for result in results if result.status == 'zero' for key in result.limiting_keys}
            refined = []
            for other, lo, hi, box in competitors:
                if (other, lo, hi) not in keys:
                    refined.append((other, lo, hi, box))
                    continue
                charge_split()
                mid = (lo+hi)/2
                for u, v in ((lo, mid), (mid, hi)):
                    for piece in bounds(other, u, v):
                        x, y = sorted(piece.parameter_range)
                        refined.append((other, x, y, piece.world_box))
            competitors = refined
            refined = []
            for lo, hi, box in inners:
                charge_split()
                mid = (lo+hi)/2
                for u, v in ((lo, mid), (mid, hi)):
                    for piece in bounds(k, u, v):
                        x, y = sorted(piece.parameter_range)
                        refined.append((x, y, piece.world_box))
            inners = refined
        stars.append(CurveStar(k, (a, b), tuple(domains), tuple(box for lo, hi, box in inners),
            max(piece.curvature_upper for piece in outer), distance))
    guarded()
    return tuple(sorted(stars, key=lambda star: (star.curve_index, star.inner)))
