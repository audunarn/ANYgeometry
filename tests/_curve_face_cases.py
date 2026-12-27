"""Hand-built faces trimmed by surface intersection curves, and exact answers for those on a flat sheet.

On the sheet S(u, v) = (u, v, 0) two curves are known exactly: the parabola v = 3/8 - u/2 + u^2/2 from side to side, and the
circle of radius 1/4 round (1/2, 1/2). Whether a straight trim meets them is a question about a quadratic equation with
rational coefficients, which this file answers by itself. Nothing here asks the kernel what is right.
"""
from dataclasses import replace
from fractions import Fraction as Q
from functools import cache
import math
from types import SimpleNamespace

from anygeometry import GeometryModel
from anygeometry.entities import OrientedEdge
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
from anygeometry.tolerance import TolerancePolicy
from test_nurbs_pair_publication import knots, owner, ruled

SHEET = ruled((0., 0., 0.), (0., 1., 0.), (1., 0., 0.), (1., 1., 0.))
SHEET2 = NurbsSurface(2, 2, knots(2), knots(2), tuple(tuple((i/2, j/2, 0.) for j in range(3)) for i in range(3)))


def height(u):
    return Q(3, 8)-u/2+u*u/2


def wall(points):
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y, -.25), (x, y, .75)) for x, y in points))


@cache
def curve(first, second):
    return NurbsSurfaceIntersectionCurve(owner(first, second))


def parabola():
    """General route, five segments."""
    return curve(SHEET, wall(((0., .375), (.5, .125), (1., .375))))


def opposite_parabola():
    """v = 3/8 + u/2 - u^2/2: the same ends."""
    return curve(SHEET, wall(((0., .375), (.5, .625), (1., .375))))


def scalar_parabola():
    """The same parabola from the scalar route: z = v - height(u)."""
    return curve(SHEET2, NurbsSurface(2, 2, knots(2), knots(2), tuple(
        tuple((i/2, j/2, j/2-c) for j in range(3)) for i, c in enumerate((.375, .125, .375)))))


def scalar_circle():
    """Closed: z = (u - 1/2)^2 + (v - 1/2)^2 - 1/16."""
    square = (.25, -.25, .25)
    return curve(SHEET2, NurbsSurface(2, 2, knots(2), knots(2), tuple(
        tuple((i/2, j/2, square[i]+square[j]-.0625) for j in range(3)) for i in range(3))))


def segment(surface, p, q, weights=None):
    return CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (tuple(map(float, p)), tuple(map(float, q))), weights))


class Builder:
    """Vertices by chart point; ``edge`` returns the edge with its direction from the first to the second point."""

    def __init__(self, surface, model=None):
        self.surface, self.model, self.vertices = surface, model or GeometryModel(), {}

    def vertex(self, p):
        p = tuple(map(float, p))
        if p not in self.vertices:
            self.vertices[p] = self.model.add_point(*map(float, self.surface.exact_point(*map(Q, p))))
        return self.vertices[p]

    def edge(self, p, q):
        return self.model.add_curve(self.vertex(p), self.vertex(q), segment(self.surface, p, q)), True

    def curve(self, curve, p, q):
        """The curve as an edge between two vertices at (or within the tolerance of) its ends, run through from p to q."""
        ends = curve.for_support(self.surface).chart([0., 1.])
        forward = math.dist(ends[0], tuple(map(float, p))) < math.dist(ends[1], tuple(map(float, p)))
        a, b = (p, q) if forward else (q, p)
        return self.model.add_curve(self.vertex(a), self.vertex(b), curve), forward

    def chain(self, *points):
        return [self.edge(p, q) for p, q in zip(points, points[1:])]

    def loop(self, *points):
        return self.chain(*points, points[0])

    def face(self, loop, *holes):
        def uses(edges):
            return tuple(OrientedEdge(edge, forward) for edge, forward in edges)
        with self.model.transaction():
            made = self.model.add_face_from_loop(uses(loop), surface=self.surface)
            if holes:
                self.model._put_entity('face', replace(self.model.faces[made], holes=tuple(map(uses, holes))))
        return made


class Trims:
    """The part of a model that the check reads, without the transactions that prove each curve again.

    A loop is a list of (curve, start, end, forward) with chart points as exact numbers.
    """
    _transaction_journal = None

    def __init__(self, surface, *loops):
        self.vertices, self.edges, self.tolerance = {}, {}, TolerancePolicy()
        known, made = {}, []

        def vertex(p):
            key = tuple(map(Q, p))
            if key not in known:
                known[key] = len(known)+1
                self.vertices[known[key]] = SimpleNamespace(
                    position=tuple(float(x) for x in surface.exact_point(*key)))
            return known[key]
        for loop in loops:
            uses = []
            for shape, p, q, forward in loop:
                number = len(self.edges)+1
                self.edges[number] = SimpleNamespace(id=number, curve=shape, start=vertex(p), end=vertex(q))
                uses.append(OrientedEdge(number, forward))
            made.append(tuple(uses))
        self.faces = {1: SimpleNamespace(id=1, surface=surface, loop=made[0], holes=tuple(made[1:]), parameterization=None)}

    def oriented_start_vertex(self, use):
        edge = self.edges[use.edge]
        return edge.start if use.forward else edge.end

    def oriented_end_vertex(self, use):
        edge = self.edges[use.edge]
        return edge.end if use.forward else edge.start


def straight(surface, *points):
    return [(segment(surface, p, q), p, q, True) for p, q in zip(points, points[1:])]


def polygon(surface, *points):
    return straight(surface, *points, points[0])


def turned(loop):
    return [(shape, p, q, not forward) for shape, p, q, forward in loop[::-1]]


LEFT, RIGHT = (Q(0), Q(3, 8)), (Q(1), Q(3, 8))


# ------------------------------------------------------------------ exact answers on the flat sheet


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _distance2(p, a, b):
    e, d = (b[0]-a[0], b[1]-a[1]), (p[0]-a[0], p[1]-a[1])
    t = min(Q(1), max(Q(0), (d[0]*e[0]+d[1]*e[1])/(e[0]**2+e[1]**2)))
    return (d[0]-t*e[0])**2+(d[1]-t*e[1])**2


def segments_gap2(s, t):
    """Squared distance of two segments, 0 when they meet."""
    (a, b), (c, d) = s, t
    if _cross(a, b, c)*_cross(a, b, d) < 0 and _cross(c, d, a)*_cross(c, d, b) < 0:
        return Q(0)
    return min(_distance2(a, c, d), _distance2(b, c, d), _distance2(c, a, b), _distance2(d, a, b))


def parabola_gap(p, q):
    """How a segment lies to the parabola: 0 when they meet away from an end of the segment that is an end of the parabola,
    else the smallest |v - height(u)| on it; with such an end the smallest slope towards it instead."""
    e = q[0]-p[0], q[1]-p[1]
    # v - height(u) along the segment = c0 + c1 t + c2 t^2
    c = p[1]-height(p[0]), e[1]+e[0]/2-p[0]*e[0], -e[0]**2/2
    if p in (LEFT, RIGHT):
        at_ends = c[1], c[1]+c[2]                       # what is left after the root t = 0
    elif q in (LEFT, RIGHT):
        at_ends = c[1]+c[2], c[1]+2*c[2]                # after the root t = 1: c2 (1 + t) + c1
    else:
        at_ends = c[0], sum(c)
        if c[2] != 0 and 0 < -c[1]/(2*c[2]) < 1:
            at_ends += (c[0]-c[1]**2/(4*c[2]),)
    if min(at_ends) <= 0 <= max(at_ends):
        return Q(0)
    return min(map(abs, at_ends))


def too_close(outer, holes, tau):
    """Whether the rules forbid the face: a corner within 4 tau of an edge that does not end there, or two edges without a
    common corner within tau. Never true by rounding; the distance to the parabola is taken along v, which is at least it."""
    loops = [list(zip(outer, outer[1:])), *(list(zip(hole, hole[1:]+hole[:1])) for hole in holes)]
    edges = [edge for loop in loops for edge in loop]
    corners = {corner for edge in edges for corner in edge}
    room = Q(39, 10)*tau                    # a little less than 4 tau, because the kernel rounds tau
    return (any(abs(p[1]-height(p[0])) < room for p in corners-{LEFT, RIGHT} if 0 <= p[0] <= 1)
            or any(_distance2(p, *edge) < room**2 for p in corners for edge in edges if p not in edge)
            or any(parabola_gap(*edge) < tau*Q(39, 40) for edge in edges if LEFT not in edge and RIGHT not in edge)
            or any(segments_gap2(a, b) < (tau*Q(39, 40))**2 for i, a in enumerate(edges) for b in edges[i+1:]
                   if not set(a) & set(b)))


def judge(outer, holes):
    """(valid, clearance) of a face below or above the parabola: ``outer`` are its corners from one end of it to the other.

    The clearance is 0 for a wrong face, and otherwise says how near the closest call is. See also ``too_close``.
    """
    loops = [list(zip(outer, outer[1:])), *(list(zip(hole, hole[1:]+hole[:1])) for hole in holes)]
    near = [Q(1)]
    for i, loop in enumerate(loops):
        for k, one in enumerate(loop):
            near.append(parabola_gap(*one))
            for j, other_loop in enumerate(loops[i:], i):
                for m, other in enumerate(other_loop):
                    if (j, m) <= (i, k):
                        continue
                    common = set(one) & set(other)
                    if not common:
                        near.append(Q(math.sqrt(segments_gap2(one, other))))
                    else:                                   # neighbours: they must not fold back on each other
                        joint, = common
                        a, = set(one)-common
                        b, = set(other)-common
                        near.append(Q(math.sqrt(min(_distance2(a, joint, b), _distance2(b, joint, a)))))
    if min(near) == 0:
        return False, Q(0)
    area = sum(a[0]*b[1]-b[0]*a[1] for a, b in loops[0])/2
    # the parabola from the last corner back to the first: 1/2 the integral of u dv - v du = 1/2 of (u^2/2 - 3/8) du
    way = Q(1, 2)*(Q(1, 6)-Q(3, 8))
    area += way if outer[-1] == LEFT else -way
    for i, hole in enumerate(holes):
        if (sum(a[0]*b[1]-b[0]*a[1] for a, b in loops[i+1]) > 0) == (area > 0):
            return False, Q(0)

        def crossings(edges, z, with_parabola):
            count = sum((min(a[0], b[0]) <= z[0] < max(a[0], b[0]))
                        and a[1]+(z[0]-a[0])*(b[1]-a[1])/(b[0]-a[0]) > z[1] for a, b in edges)
            return count+(with_parabola and 0 <= z[0] < 1 and height(z[0]) > z[1])
        if crossings(loops[0], hole[0], True) % 2 == 0 or any(
                crossings(loops[j+1], hole[0], False) % 2 for j in range(len(holes)) if j != i):
            return False, Q(0)
    return True, min(near)
