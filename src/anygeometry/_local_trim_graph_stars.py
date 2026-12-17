"""Trim-graph branch stars for selections whose faces share trim edges (decision 144).

Used only when one source edge occurs more than once among the selected trim
loops; every other selection keeps ``certify_curve_stars`` unchanged.

* Occurrences of one source edge are one feature: they never compete with
  each other. Each occurrence still competes with its own complement, as in
  ``certify_curve_stars``. All occurrences of an edge must have the same pair
  of exact endpoint anchors, else the selection refuses.
* Vertices are exact endpoint anchors. A star that reaches past an endpoint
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
from .arrangement_geometry import BezierPath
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


def certify_trim_graph_stars(loops, edges, *, check=lambda: None, policy=None):
    from ._local_clearance_bvh import (CompetitorPiece, ClearanceBudget,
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
    same = {}
    for members in groups.values():
        pair = sorted(ends[members[0]], key=repr)
        for member in members[1:]:
            if sorted(ends[member], key=repr) != pair:
                raise LocalApproximationNotCertified('shared source edge occurrences disagree at an endpoint')
        for member in members:
            same[member] = frozenset(members)-{member}
    incidences = {}
    for index, pair in enumerate(ends):
        for end in (0, 1):
            incidences.setdefault(pair[end], []).append((index, end))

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
            branches = [(j, e) for j, e in incidences[vertex] if (j, e) != (k, end) and j not in same[k]]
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
            if other in same[k]:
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
            tree = build_clearance_bvh(tuple(CompetitorPiece((other, lo, hi), box)
                for other, lo, hi, box in competitors), budget=budget)
            results = [query_clearance_bvh(tree, box, budget=budget) for lo, hi, box in inners]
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
