"""True implicit boundary images in an affine Plane chart.

No closest-point inversion or polygon substitution establishes material.
These maps feed the existing oriented source-cell complex proof.

Planar polynomial splines (owner decisions 164 and 165): a ``Spline`` boundary edge of a Plane face is
qualified exactly, on by default, when every control point lies exactly in the face's plane (any tilt), its
only companions are straight edges, its lineage records no split, and its loops pass the exact embedding
certificate of ``_planar_spline_embedding``. Callback contract (decision 165, option A): a caller's
cancellation callback is trusted not to rebind module code or write private state (monkeypatching is not
defended, as in the solver; no calculator tripwire is kept, decision 170).
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from types import SimpleNamespace

import numpy as np

from .errors import GeometryError
from .surfaces import Plane
from .curves import Straight, LineRange, Spline
from .support_curves import PlaneNurbsCurve
from .regular_source_reference import SourceNode, SourceSide, source_node, source_side, parameter_transport_bound
from .planar_exact import ExactPlane
from .exact_predicates import exact
from .line_ranges import own_integers
from .nurbs_metric import add, mul, derivative_intervals, _trace_derivative_intervals
from .plane_nurbs import charge_box, charge_split, depth_limit
from .definition_binding import definition_checksum


def project(frame, box, direction=False):
    points = [(frame.uv_direction(p) if direction else frame.uv(p)) for p in product(*box)]
    return tuple((min(p[i] for p in points), max(p[i] for p in points)) for i in (0, 1))


@dataclass(frozen=True)
class PlaneSide:
    frame: object
    native: object
    start: object
    end: object

    @property
    def curve(self):
        return self.native.curve

    def box(self, lo, hi):
        if lo == hi == 0:
            return self.start.box
        if lo == hi == 1:
            return self.end.box
        from .curvilinear_reference_maps import _source_box
        return project(self.frame, _source_box(self.native.curve.surface, self.native.box(lo, hi)))

    def derivative(self, lo, hi):
        chart = self.native.box(lo, hi)
        rates = self.native.derivative(lo, hi)
        # A true section's closed trace/point can have a singleton chart axis.
        # Differentiate before restricting it; this enclosure is not an
        # immersion certificate. Positive-area queries retain their API.
        if any(a == b for a, b in chart):
            du, dv = _trace_derivative_intervals(self.native.curve.surface, chart)
        else:
            du, dv = derivative_intervals(self.native.curve.surface, chart)
        world = tuple(add(mul(a, rates[0]), mul(b, rates[1])) for a, b in zip(du, dv))
        return project(self.frame, world, direction=True)

    def transport_bound(self):
        # Projection onto the SAME generating plane is identity on the true
        # image; the existing world parameter-transport bound still applies.
        return parameter_transport_bound(self.native)


def _blossom(points, parameters):
    """Exact blossom of a Bezier control net at ``parameters`` (one per degree)."""
    rows = list(points)
    for t in parameters:
        rows = [tuple((1-t)*x+t*y for x, y in zip(u, v)) for u, v in zip(rows, rows[1:])]
    return rows[0]


def _bezier_piece(points, lo, hi):
    """Exact control net of the restriction of a Bezier to ``[lo, hi]``."""
    n = len(points)-1
    return tuple(_blossom(points, (lo,)*(n-i)+(hi,)*i) for i in range(n+1))


def _hull(points):
    return tuple((min(p[i] for p in points), max(p[i] for p in points)) for i in range(len(points[0])))


# Highest qualified planar spline degree (owner decision 166): the kernel's NURBS degree limit. Measured on the
# worst path (a nearly parallel spline running the certificate to its work budget), the longest stretch between
# two cancellation polls was 20 ms at degree 4, 26 ms at degree 6 and 33 ms at degree 8 (75 ms at degree 12).
from .nurbs import MAX_DEGREE as PLANAR_SPLINE_MAX_DEGREE


def check_planar_spline_degree(edge):
    """Refuse a spline above the qualified degree before any work that is not polled for cancellation."""
    degree = len(edge.curve.control_vertices)+1
    if degree > PLANAR_SPLINE_MAX_DEGREE:
        raise GeometryError(f'planar spline degree {degree} is above the qualified cap {PLANAR_SPLINE_MAX_DEGREE} '
                            '(the cap keeps every stretch between cancellation checks to tens of milliseconds)')


def planar_spline_controls(model, edge, frame):
    """Exact chart Bernstein controls of a polynomial ``Spline`` edge lying EXACTLY in ``frame``'s plane.

    Refuses above the qualified degree first. The world net is the same one sampling freezes (``source_tensor_chart._edge_curve``: the stored
    binary64 vertex positions, read exactly). Every control must satisfy the exact plane equation
    ``N . X = N . origin``; then the curve is a convex combination of in-plane points, so its chart image
    is the uv Bezier of the projected controls and ``frame.world(uv)`` is the exact world point. No
    tolerance is applied: a control off the plane by any amount refuses.
    """
    check_planar_spline_degree(edge)
    from .curves import Spline
    from .planar_exact import exact_vector, exact_dot
    curve = edge.curve
    if type(curve) is not Spline:
        raise GeometryError('planar spline curve family is not qualified')
    world = tuple(exact_vector(model.vertex_position(v)) for v in (edge.start, *curve.control_vertices, edge.end))
    offset = frame.offset()
    if any(exact_dot(frame.normal, point) != offset for point in world):
        raise GeometryError('planar spline control points are not exactly in the face plane')
    return tuple(frame.uv(point) for point in world)


def bezier_signed_area(controls):
    """Exact ``1/2 * integral_0^1 (u v' - v u') dt`` of a polynomial Bezier in the plane chart.

    Uses ``integral B_i^n B_j^(n-1) = C(n,i) C(n-1,j) / (C(2n-1,i+j) 2n)``; degree 1 gives the shoelace term.
    """
    from math import comb
    n = len(controls)-1
    total = Q(0)
    for i, p in enumerate(controls):
        for j in range(n):
            du, dv = (y-x for x, y in zip(controls[j], controls[j+1]))
            weight = Q(n*comb(n, i)*comb(n-1, j), comb(2*n-1, i+j)*2*n)
            total += weight*(p[0]*dv-p[1]*du)
    return total/2


@dataclass(frozen=True, slots=True)
class PlaneSplineSide:
    """Side map ``s -> B(a+(b-a)s)`` of an exactly coplanar polynomial spline in the plane chart.

    Value and derivative enclosures are the exact hulls of the restricted Bezier net and of its
    hodograph net (Fractions only, no float). The endpoint nodes are the exact points at ``a`` and ``b``.
    """
    start: SourceNode
    end: SourceNode
    controls: tuple
    parameters: tuple

    def _range(self, lo, hi):
        lo, hi = Q(lo), Q(hi)
        if not 0 <= lo <= hi <= 1:
            raise GeometryError('planar spline side range outside side')
        a, b = self.parameters
        return tuple(sorted((a+(b-a)*lo, a+(b-a)*hi)))

    def box(self, lo, hi):
        if lo == hi == 0:
            return self.start.box
        if lo == hi == 1:
            return self.end.box
        return _hull(_bezier_piece(self.controls, *self._range(lo, hi)))

    def derivative(self, lo, hi):
        n = len(self.controls)-1
        a, b = self.parameters
        hodograph = tuple(tuple(n*(y-x) for x, y in zip(u, v)) for u, v in zip(self.controls, self.controls[1:]))
        rows = _bezier_piece(hodograph, *self._range(lo, hi))
        return tuple(tuple(sorted((low*(b-a), high*(b-a)))) for low, high in _hull(rows))

    def transport_bound(self):
        # exact true stations, exact parameter map: no proxy transport
        return Q(0)


class PlaneReference:
    def __init__(self, model, face, check=None):
        self.model, self.face = model, face
        self.frame = ExactPlane.from_plane(face.surface)
        self.key = definition_checksum(face.surface)
        self.vertices, self.joints, self.splines = {}, {}, {}
        uses = [use for loop in (face.loop, *face.holes) for use in loop]
        families = {type(model.edges[use.edge].curve) for use in uses}
        if not families <= {Straight, LineRange, PlaneNurbsCurve, Spline}:
            raise GeometryError('planar source curve family is not qualified')
        if Spline in families and PlaneNurbsCurve in families:
            raise GeometryError('planar spline joined with a section curve is not qualified')
        if Spline in families:
            self._admit_splines(model, face, uses, families, check)
        # A vertex where a straight piece and a section block meet is a MIXED joint: it is the canonical true
        # root of the section against the plate line (recomputed from complete definitions, the same symbol and
        # enclosure the NURBS protocol consumes); anything else mixed refuses.
        kinds_at = {}
        for use in uses:
            edge = model.edges[use.edge]
            for vertex in (edge.start, edge.end):
                kinds_at.setdefault(vertex, set()).add(type(edge.curve))
        from ._canonical_plate_joint import source_joint
        for use in uses:
            edge = model.edges[use.edge]
            for t, vertex in ((Q(0), edge.start), (Q(1), edge.end)):
                if PlaneNurbsCurve in kinds_at[vertex] and kinds_at[vertex] & {Straight, LineRange}:
                    section = next(u.edge for u in uses if type(model.edges[u.edge].curve) is PlaneNurbsCurve
                                   and vertex in (model.edges[u.edge].start, model.edges[u.edge].end))
                    joint = source_joint(model, vertex, section)
                    if joint is None:
                        raise GeometryError('mixed planar boundary true-joint reconstruction is not qualified')
                    self.joints[vertex] = joint
                    box = project(self.frame, tuple(zip(joint.lower, joint.upper)))
                    node = SourceNode(('plane_root', self.key, joint.identity), box, (joint.isolator[0] + joint.isolator[1])/2,
                                      joint.isolator)
                else:
                    node = self._node(edge, t, vertex)
                old = self.vertices.get(vertex)
                if old is not None and old.identity != node.identity:
                    raise GeometryError('planar source vertex has incompatible true root identities')
                self.vertices[vertex] = node

    def _admit_splines(self, model, face, uses, families, check=None):
        """Exact admission of a face with spline boundary pieces (decision 164).

        Only straight pieces may accompany a spline (a retained ``LineRange`` joint could give one vertex two
        exact positions); no spline may descend from a recorded edge split; every control lies exactly in the
        plane; and the loops carry the exact embedding, regularity and nesting certificate.
        """
        from ._planar_spline_embedding import certify_planar_loops, face_nets
        for use in uses:
            if type(model.edges[use.edge].curve) is Spline:
                check_planar_spline_degree(model.edges[use.edge])
        if families - {Straight, Spline}:
            raise GeometryError('planar spline face with a non-straight companion edge is not qualified')
        spline_edges = {use.edge for use in uses if type(model.edges[use.edge].curve) is Spline}
        history = getattr(model, 'replacement_history', None)
        if not callable(history):
            raise GeometryError('planar spline edge lineage is unknown')
        from .entities import EntityRef
        records = history()
        descendants, pending = set(), [new for old, news in records.items()
                                       if old.kind == 'edge' and len(news) > 1 for new in news]
        while pending:
            if check is not None and len(descendants) % 256 == 0:
                check()
            reference = pending.pop()
            if reference in descendants:
                continue
            descendants.add(reference)
            pending.extend(records.get(reference, ()))
        if any(EntityRef('edge', edge) in descendants for edge in spline_edges):
            raise GeometryError('split planar spline is not qualified')
        for edge in sorted(spline_edges):
            self.splines[edge] = planar_spline_controls(model, model.edges[edge], self.frame)
        certify_planar_loops(face_nets(model, face, self.frame), check=check)

    def _node(self, edge, t, vertex):
        curve = edge.curve
        if type(curve) in (Straight, LineRange):
            if type(curve) is LineRange:
                curve.certify_plane(self.frame, min(1.e-8, self.model.tolerance.effective_curve_fit_residual(1.)))
                points = (curve.exact_point(0), curve.exact_point(1))
            else:
                points = [tuple(map(Q, self.model.vertex_position(v))) for v in (edge.start, edge.end)]
            world = tuple(a+t*(b-a) for a, b in zip(*points))
            uv = self.frame.uv(world)
            key = ('plane_vertex', self.key, self.face.id, vertex) if vertex is not None else ('plane_line_station', self.key, edge.id, t)
            return SourceNode(key, tuple((x, x) for x in uv))
        if type(curve) is Spline:
            # exact in-plane point B(t); a spline end IS its stored vertex position, so the vertex node is
            # the same ('plane_vertex', ...) node a straight piece at that vertex gives
            # (the chart map is affine and every control is in the plane, so uv(B(t)) is the uv Bezier at t)
            controls = self.splines.get(edge.id)
            if controls is None:
                raise GeometryError('planar spline edge is not a boundary of this face')
            uv = _blossom(controls, (Q(t),)*(len(controls)-1))
            key = ('plane_vertex', self.key, self.face.id, vertex) if vertex is not None else ('plane_spline_station', self.key, edge.id, t)
            return SourceNode(key, tuple((x, x) for x in uv))
        if not isinstance(curve, PlaneNurbsCurve):
            raise GeometryError('planar source curve family is not qualified')
        original = source_node(curve, t, vertex=vertex)
        from .curvilinear_reference_maps import _source_box
        box = project(self.frame, _source_box(curve.surface, original.box))
        key = ('plane_root', self.key, original.identity)
        # At a declared transverse tensor-profile joint, derive the SAME
        # exact algebraic world point on every incident strip. Vertex IDs
        # select correspondence; coordinate equality only verifies it.
        s = curve.surface
        if (vertex is not None and s.degree_v == 1 and s.knots_v == (0., 0., 1., 1.)
                and s.v_range == (0., 1.) and all(len(r) == 2 for r in s.controls)):
            u = original.box[0]
            if u in ((Q(0), Q(0)), (Q(1), Q(1))):
                d = tuple(Q(b)-Q(a) for a, b in zip(s.controls[0][0], s.controls[0][1]))
                if (all(tuple(Q(b)-Q(a) for a, b in zip(r[0], r[1])) == d for r in s.controls)
                        and (s.weights is None or all(w[0] == w[1] for w in s.weights))):
                    denominator = sum(a*b for a, b in zip(self.frame.normal, d))
                    if denominator:
                        p = s.exact_point(u[0], Q(0))
                        v = (self.frame.offset()-sum(a*b for a, b in zip(self.frame.normal, p)))/denominator
                        if not original.box[1][0] <= v <= original.box[1][1]:
                            raise GeometryError('transverse true joint lies outside its certified source root')
                        world = tuple(a+v*b for a, b in zip(p, d))
                        uv = self.frame.uv(world)
                        box = tuple((x, x) for x in uv)
                        key = ('plane_vertex', self.key, self.face.id, vertex, world)
        return SourceNode(key, box)

    def node(self, edge_id, t, vertex=None):
        if vertex is not None:
            return self.vertices[vertex]
        return self._node(self.model.edges[edge_id], Q(t), None)

    def side(self, edge_id, parameters, first, last):
        edge = self.model.edges[edge_id]
        if type(edge.curve) in (Straight, LineRange):
            # the stored segment ends at the station vertex q while the TRUE source joint is the root: charge the
            # L1 diameter of the union of q and the root's world enclosure at every joint end (exact, no new slack)
            from ._canonical_plate_joint import joint_endpoint_distance
            transport = sum((joint_endpoint_distance(self.model, vertex, self.joints[vertex])
                             for vertex in (edge.start, edge.end) if vertex in self.joints), Q(0))
            if type(edge.curve) is LineRange:
                transport = Q(0)
                for parameter, vertex in ((0, edge.start), (1, edge.end)):
                    raw = edge.curve.exact_point(parameter)
                    projected = tuple(self.frame.world(*self.frame.uv(raw)))
                    proxy = tuple(map(Q, self.model.vertex_position(vertex)))
                    joint = self.joints.get(vertex)
                    low = joint.lower if joint is not None else projected
                    high = joint.upper if joint is not None else projected
                    transport += sum(max(hi, r, s, q)-min(lo, r, s, q)
                                     for lo, hi, r, s, q in zip(low, high, raw, projected, proxy))
            return SourceSide(first, last, endpoint_transport=transport)
        if type(edge.curve) is Spline:
            controls = self.splines.get(edge_id)
            if controls is None:
                raise GeometryError('planar spline edge is not a boundary of this face')
            a, b = map(Q, parameters)
            if a == b or not (0 <= a <= 1 and 0 <= b <= 1):
                raise GeometryError('planar spline side parameters are invalid')
            for node, t in ((first, a), (last, b)):
                point = _blossom(controls, (t,)*(len(controls)-1))
                if node.box != tuple((x, x) for x in point):
                    raise GeometryError('planar spline side endpoint is not its exact station')
            return PlaneSplineSide(first, last, controls, (a, b))
        original = []
        for t in parameters:
            vertex = edge.start if t == 0 else edge.end if t == 1 else None
            node = source_node(edge.curve, t, vertex=vertex)
            if vertex is not None:
                # The native chart-coordinate side must start/end at the SAME true joint the plane node uses,
                # so its interior map and derivatives are transported from the canonical isolator's chart
                # enclosure (not merely its endpoint box overridden afterwards). Regenerated, never trusted.
                from ._canonical_plate_joint import source_joint
                from .regular_source_reference import _joint_source_node
                joint = source_joint(self.model, vertex, edge_id)
                if joint is not None:
                    node = _joint_source_node(edge.curve, joint)
            original.append(node)
        return PlaneSide(self.frame, source_side(edge.curve, parameters, *original), first, last)


def _segment_distance2(a, b, point):
    """The exact squared distance of ``point`` from the segment ``a .. b``."""
    along, away = ([y-x for x, y in zip(a, p)] for p in (b, point))
    length2 = sum(x*x for x in along)
    t = min(Q(1), max(Q(0), sum(x*y for x, y in zip(along, away))/length2)) if length2 else Q(0)
    return sum((y-t*x)**2 for x, y in zip(along, away))


def _exact(number):
    """The value of a double, an integer or a fraction, not rounded; any other kind of number is refused."""
    if isinstance(number, np.longdouble) and float(number) != number:
        raise GeometryError('a number longer than a double is not an exact geometric quantity here')
    return own_integers(exact(number))


def contains_section_loop(plane, loop, point, tolerance, *, boundary=True):
    """Certified contact followed by exact branch-root parity, for loops of section edges and straight pieces.

    A straight piece is the segment between its ends' exact projections on the plane, as in ``_line_endpoints``.
    In such a mixed outline the straight pieces that close it between edge ends that do not meet (``_contains``) are
    boundary too. An outline of section edges alone uses them for the parity only.
    A mixed outline is decided for an exact ``point`` only: one that was rounded can lie on the other side of the limit."""
    from .arrangement_geometry import LinePath
    from .nurbs_domain import ChartContainmentUndecided
    from .plane_section_plate import _contains
    from .entities import OrientedEdge
    frame = ExactPlane.from_plane(plane)
    curves = [p.curve for p in loop]
    if not all(isinstance(c, PlaneNurbsCurve) or type(c) in (LinePath, LineRange) for c in curves):
        raise GeometryError('mixed planar implicit containment is not qualified')
    mixed = not all(isinstance(c, PlaneNurbsCurve) for c in curves)
    if mixed and not all(type(x) is Q for x in point):
        raise GeometryError('mixed planar implicit containment is not qualified for a rounded point')
    if mixed:
        point = tuple(_exact(x) for x in point)
    world = frame.world(*point)
    reach = _exact(tolerance) if mixed else Q(float(tolerance))                 # a limit given exactly must not be rounded up
    if mixed and reach < 0:
        raise GeometryError('a limit below zero is not qualified for mixed planar implicit containment')
    tol2 = reach**2
    places, edges, true_ends = {}, {}, {}
    contact = False
    for i, curve in enumerate(curves):
        edges[i] = SimpleNamespace(id=i, curve=curve, start=(i, 0), end=(i, 1))
        if not isinstance(curve, PlaneNurbsCurve):
            charge_box()
            if type(curve) is LineRange:
                curve.certify_plane(frame, 1.e-8)
                ends = curve.exact_point(0), curve.exact_point(1)
            else:
                ends = tuple(tuple(_exact(x) for x in p) for p in (curve.start, curve.end))
            a, b = (tuple(frame.world(*frame.uv(p))) for p in ends)
            edges[i].curve = Straight()
            places[i, 0], places[i, 1] = a, b
            true_ends[i] = (a, a), (b, b)
            contact = _segment_distance2(a, b, world) <= tol2 or contact
    if contact:                                                                 # after all straight edges are read
        return boundary
    # the ends of the section edges after all straight edges: these cost work, which may run out
    if mixed:
        true_ends = {i: true_ends[i] if i in true_ends else tuple(
            tuple(tuple(Q(float(x)) for x in corner) for corner in curve.end_box(end)) for end in (0, 1))
            for i, curve in enumerate(curves)}
    # the straight pieces first: they are decided exactly, a section edge can stay undecided near its own end
    undecided = False
    for i, (first, _last) in true_ends.items():
        last = true_ends[(i-1) % len(curves)][1]
        if first == last:
            continue
        # the closing piece between two ends, each known within a box: the piece between the middles is off by the slack
        middles = [tuple((a+b)/2 for a, b in zip(*box)) for box in (last, first)]
        slack = max(sum(b-a for a, b in zip(*box)) for box in (last, first))/2
        away2 = _segment_distance2(*middles, world)
        if away2 > (reach+slack)**2:
            continue
        if slack <= reach and away2 <= (reach-slack)**2:
            return boundary
        undecided = True
    for curve in curves:
        if not isinstance(curve, PlaneNurbsCurve):
            continue
        pending = [(Q(0), Q(1), 0)]
        while pending:
            lo, hi, depth = pending.pop()
            charge_box()
            lower, upper = curve.bounds(float(lo), float(hi))
            box = tuple((Q(float(a)), Q(float(b))) for a, b in zip(lower, upper))
            gap = sum(max(a-x, x-b, Q(0))**2 for (a, b), x in zip(box, world))
            if gap > tol2:
                continue
            radius = sum(max(abs(a-x), abs(b-x))**2 for (a, b), x in zip(box, world))
            if radius <= tol2:
                return boundary
            if depth >= depth_limit(32):
                raise ChartContainmentUndecided('planar implicit boundary contact is undecided')
            charge_split()
            mid = (lo+hi)/2
            pending.extend(((lo, mid, depth+1), (mid, hi, depth+1)))
    if undecided:
        raise ChartContainmentUndecided('planar implicit boundary contact is undecided')
    proxy = SimpleNamespace(edges=edges, vertex_position=places.__getitem__,
                            oriented_start_vertex=lambda use: (use.edge, 0 if use.forward else 1),
                            oriented_end_vertex=lambda use: (use.edge, 1 if use.forward else 0))
    return _contains(proxy, tuple(OrientedEdge(i, True) for i in range(len(curves))), tuple(map(Q, point)), frame, lambda: None)
