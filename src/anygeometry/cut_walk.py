"""The pieces of one face, read off from finished facts about the cuts on it.

The caller has split every curve at its events. This module gets edges, end vertices, the order of the edges around a
vertex, certified areas and a certified containment test, and nothing else: it knows no surface, no plane and no
coordinate. Whatever is not decided by these facts is refused.
"""
from collections import Counter

from .entities import OrientedEdge
from .errors import GeometryError


class CutWalkRefused(GeometryError):
    """The cuts do not divide the face into pieces that the given facts certify."""


def closed_walks(boundary, cuts, order=None, check=lambda: None):
    """The closed walks along the pieces, each with its piece to the left.

    ``boundary``: ``(use, start, end)`` of every boundary edge, material to the left. ``cuts``: ``(edge, start, end)``;
    a cut has material on both sides and is walked once in each direction. ``order``: for a vertex, its outgoing
    ``(edge, forward)`` anticlockwise, certified by the caller. It may be left out where nothing has to be decided: at
    a vertex with two edges, and where one cut enters the material at a boundary vertex.
    """
    half, leaving, arriving, inner = {}, {}, {}, {}
    for use, start, end in boundary:
        if (use.edge, True) in half or (use.edge, False) in half:
            raise CutWalkRefused('a boundary edge is used more than once')
        if start in leaving or end in arriving:
            raise CutWalkRefused('the boundary passes a vertex more than once')
        half[use.edge, use.forward] = start, end
        leaving[start], arriving[end] = (use.edge, use.forward), (use.edge, not use.forward)
    if leaving.keys() != arriving.keys():
        raise CutWalkRefused('the boundary is not closed')
    for edge, start, end in cuts:
        if (edge, True) in half or (edge, False) in half or start == end:
            raise CutWalkRefused('a cut is repeated, lies on the boundary or closes on one vertex')
        half[edge, True], half[edge, False] = (start, end), (end, start)
        inner.setdefault(start, []).append((edge, True))
        inner.setdefault(end, []).append((edge, False))
    around = {}
    for vertex in leaving.keys() | inner.keys():
        rays = inner.get(vertex, [])
        if order is not None and vertex in order:
            around[vertex] = tuple(order[vertex])
            expected = Counter(rays + ([leaving[vertex], arriving[vertex]] if vertex in leaving else []))
            if Counter(around[vertex]) != expected:
                raise CutWalkRefused('the order at a vertex does not name its edges')
        elif vertex in leaving and len(rays) <= 1:
            around[vertex] = leaving[vertex], *rays, arriving[vertex]       # anticlockwise through the material
        elif vertex not in leaving and len(rays) == 2:
            around[vertex] = tuple(rays)
        elif len(rays) == 1:
            raise CutWalkRefused('a cut has a loose end inside the face')
        else:
            raise CutWalkRefused('the order of the cuts at a vertex is not certified')
    before = {ray: rays[i-1] for rays in around.values() for i, ray in enumerate(rays)}     # a ray leaves one vertex only
    following = {(edge, forward): before[edge, not forward] for edge, forward in half}
    if set(following.values()) != set(half):
        raise CutWalkRefused('a walk leaves the material of the face')
    walks, walked = [], set()
    for seed in half:
        if seed in walked:
            continue
        item, walk = seed, []
        while item not in walked:
            check()
            walked.add(item)
            walk.append(item)
            item = following[item]
        if item != seed or len({edge for edge, _forward in walk}) != len(walk):
            raise CutWalkRefused('a piece would use an edge on both sides (a cut hanging on one end)')
        if len({half[step][0] for step in walk}) != len(walk):
            raise CutWalkRefused('a piece would pass a vertex more than once')
        walks.append(tuple(OrientedEdge(edge, forward) for edge, forward in walk))
    return walks


def _parts(boundary, cuts, check):
    """``(edges, vertices, connected parts)`` of the picture. ``check()`` is asked at each end of an edge."""
    beside, seen, parts = {}, set(), 0
    for _edge, start, end in (*boundary, *cuts):
        beside.setdefault(start, []).append(end)
        beside.setdefault(end, []).append(start)
    for first in beside:
        if first in seen:
            continue
        parts += 1
        seen.add(first)
        waiting = [first]
        while waiting:
            for vertex in beside[waiting.pop()]:
                check()
                if vertex not in seen:
                    seen.add(vertex)
                    waiting.append(vertex)
    return len(boundary)+len(cuts), len(beside), parts


def pieces(boundary, cuts, holes, source_area, area, contains, check, order=None):
    """``[(outer walk, [hole walks])]`` of a face.

    ``holes``: how many holes the face has. ``area(walk)``: an interval that holds the signed area of the walk, joints
    included (see ``several_plates``). ``source_area``: the same of the whole face. ``contains(outer, walk)``: whether
    the walk lies inside the other; it raises when that is not certified. ``check()`` is asked at every half edge as it is
    walked, and before two walks are compared.
    """
    walks = closed_walks(boundary, cuts, order, check)
    outer, inner, low, high = [], [], 0, 0
    for walk in walks:
        least, most = area(walk)
        if not least <= most or least <= 0 <= most:
            raise CutWalkRefused('the direction of a piece is not certified by its area')
        (outer if least > 0 else inner).append(walk)
        low, high = low+least, high+most
    edges, vertices, parts = _parts(boundary, cuts, check)
    if len(outer) != edges-vertices+parts-holes or len(inner) != parts-1:
        raise CutWalkRefused("the number of pieces does not agree with Euler's formula")
    if low > source_area[1] or high < source_area[0]:
        raise CutWalkRefused('the areas of the pieces do not add up to the face')
    owned, used = [[] for _ in outer], [frozenset(use.edge for use in walk) for walk in outer]
    for walk in inner:
        edges, around = frozenset(use.edge for use in walk), []
        for i, other in enumerate(outer):
            check()
            if used[i] != edges and contains(other, walk):
                around.append(i)
        if len(around) > 1:
            around = [i for i in around if all(i == j or contains(outer[j], outer[i]) for j in around)]
        if len(around) != 1:
            raise CutWalkRefused('the piece around a hole is not uniquely certified')
        owned[around[0]].append(walk)
    return list(zip(outer, owned))
