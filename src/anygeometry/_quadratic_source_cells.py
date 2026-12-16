"""Whole-element proofs for literal quadratic (T6 / serendipity Q8) source cells.

Exact ``Fraction`` polynomial algebra and outward-exact interval evaluation; no sampling. The reference map
``F`` (uv) and the physical map ``X`` (xyz) are the isoparametric quadratic interpolants of the literal rows,
including the serendipity cross terms and the quadratic triangle basis. See
``docs/QUADRATIC_MATERIAL_CONTRACT_DESIGN.md``.
"""
from fractions import Fraction as Q

from .errors import GeometryError

_ONE = Q(1)


def ring_storage(count, position):
    """Storage index of ring position ``position`` (c0, m0, c1, m1, ...) of a literal cell row.

    Linear cells (3/4 ids) are their own ring. Quadratic cells store corners first, then midsides.
    """
    if count in (3, 4):
        return position
    corners = count//2
    return position//2 if position % 2 == 0 else corners+position//2


def exact_world_point(support, uv):
    """Exact world point (Fractions) of rational ``uv`` on a Plane or NurbsSurface support; ``None`` for any other
    support. An evaluation failure on a supported support raises (never falls back to floats)."""
    from .nurbs import NurbsSurface
    from .planar_exact import ExactPlane
    from .surfaces import Plane
    if isinstance(support, Plane):
        return tuple(ExactPlane.from_plane(support).world(*uv))
    if isinstance(support, NurbsSurface):
        return tuple(support.exact_point(*uv))
    return None


def is_nearest_binary64(true, literal):
    """The ONE rounding rule: ``literal`` is the nearest binary64 of the exact ``true`` value (Fractions, exact).

    Change this predicate to change the rule (owner decision 136: strict nearest, publisher rounds once).
    """
    return Q(literal) == Q(float(Q(true)))


def global_node_checks(cells):
    """Submission-wide node roles and one midside per corner pair (shared by certification and transfer).

    ``cells`` need only ``node_ids``. Linear cells contribute corner roles only.
    """
    roles, pair_mid, mid_pair = {}, {}, {}
    for cell in cells:
        ids = cell.node_ids
        quadratic = len(ids) > 4
        corners = len(ids)//2 if quadratic else len(ids)
        for position, node in enumerate(ids):
            if roles.setdefault(node, position >= corners) != (position >= corners):
                raise GeometryError('a quadratic source node is both a corner and a midside')
        if quadratic:
            for k in range(corners):
                key = frozenset((ids[k], ids[(k+1) % corners]))
                mid = ids[corners+k]
                if pair_mid.setdefault(key, mid) != mid or mid_pair.setdefault(mid, key) != key:
                    raise GeometryError('quadratic source cells disagree on the shared midside of a side')
    return roles


def partition_conformity(records):
    """Every face incident to an owner edge that carries a quadratic cell uses the same station partition.

    ``records``: ``(edge_key, face_key, quadratic, (a, b))`` per covered boundary interval.
    """
    per_edge = {}
    for edge, face, quadratic, (a, b) in records:
        entry = per_edge.setdefault(edge, [False, {}])
        entry[0] = entry[0] or quadratic
        entry[1].setdefault(face, set()).update((a, b))
    for quadratic, faces in per_edge.values():
        if quadratic and len({tuple(sorted(stations)) for stations in faces.values()}) > 1:
            raise GeometryError('faces sharing an owner edge with quadratic cells use different station partitions')


def _padd(*polys):
    out = {}
    for poly in polys:
        for key, value in poly.items():
            out[key] = out.get(key, Q(0)) + value
    return {k: v for k, v in out.items() if v}


def _pmul(a, b):
    out = {}
    for (i, j), x in a.items():
        for (k, l), y in b.items():
            key = (i+k, j+l)
            out[key] = out.get(key, Q(0)) + x*y
    return {k: v for k, v in out.items() if v}


def _pscale(a, c):
    return {k: v*c for k, v in a.items()} if c else {}


def _const(c):
    return {(0, 0): Q(c)} if c else {}





def shape_functions(count):
    """Polynomials (in reference ``(x, y)``) for the canonical corner-first T6 (6) or Q8 (8) node order."""
    x_, y_ = {(1, 0): _ONE}, {(0, 1): _ONE}     # local: a module-level dict declines planning qualification
    if count == 6:
        l = (_padd(_const(1), _pscale(x_, -1), _pscale(y_, -1)), x_, y_)
        corner = [_pmul(li, _padd(_pscale(li, 2), _const(-1))) for li in l]
        mid = [_pscale(_pmul(l[a], l[b]), 4) for a, b in ((0, 1), (1, 2), (2, 0))]
        return tuple(corner + mid)
    if count == 8:
        corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        out = []
        for sx, sy in corners:
            a, b = _padd(_const(1), _pscale(x_, sx)), _padd(_const(1), _pscale(y_, sy))
            c = _padd(_pscale(x_, sx), _pscale(y_, sy), _const(-1))
            out.append(_pscale(_pmul(_pmul(a, b), c), Q(1, 4)))
        xx, yy = _pmul(x_, x_), _pmul(y_, y_)
        for sx, sy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            if sx == 0:
                out.append(_pscale(_pmul(_padd(_const(1), _pscale(xx, -1)), _padd(_const(1), _pscale(y_, sy))), Q(1, 2)))
            else:
                out.append(_pscale(_pmul(_padd(_const(1), _pscale(x_, sx)), _padd(_const(1), _pscale(yy, -1))), Q(1, 2)))
        return tuple(out)
    raise GeometryError('quadratic source cell has an unsupported node count')


def component_polynomials(count, rows):
    """One polynomial per coordinate of the isoparametric map through the literal ``rows``."""
    shapes = shape_functions(count)
    dim = len(rows[0])
    return tuple(_padd(*[_pscale(shape, Q(row[k])) for shape, row in zip(shapes, rows)]) for k in range(dim))


def derivative(poly, axis):
    out = {}
    for (i, j), v in poly.items():
        e = (i, j)[axis]
        if e:
            key = (i-1, j) if axis == 0 else (i, j-1)
            out[key] = out.get(key, Q(0)) + v*e
    return out


def evaluate(poly, point):
    return sum((v*point[0]**i*point[1]**j for (i, j), v in poly.items()), Q(0))


def _imul(a, b):
    p = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return min(p), max(p)


def _ipow(a, k):
    if k == 0:
        return _ONE, _ONE
    if k == 1:
        return a
    if k == 2:
        lo, hi = a
        if lo >= 0:
            return lo*lo, hi*hi
        if hi <= 0:
            return hi*hi, lo*lo
        return Q(0), max(lo*lo, hi*hi)
    out = _ONE, _ONE
    for _ in range(k):
        out = _imul(out, a)
    return out


def interval_evaluate(poly, box):
    lo = hi = Q(0)
    powers = {}
    def power(axis, k):
        key = (axis, k)
        if key not in powers:
            powers[key] = _ipow(box[axis], k)
        return powers[key]
    for (i, j), v in poly.items():
        m = _imul(power(0, i), power(1, j))
        a, b = v*m[0], v*m[1]
        lo += min(a, b)
        hi += max(a, b)
    return lo, hi


def _icross(a, b):
    return (_isub(_imul(a[1], b[2]), _imul(a[2], b[1])), _isub(_imul(a[2], b[0]), _imul(a[0], b[2])),
            _isub(_imul(a[0], b[1]), _imul(a[1], b[0])))


def _idot(a, b):
    total = (Q(0), Q(0))
    for x, y in zip(a, b):
        total = _iadd(total, _imul(x, y))
    return total


def _isub(a, b):
    return a[0]-b[1], a[1]-b[0]


def _iadd(a, b):
    return a[0]+b[0], a[1]+b[1]


class Element:
    """Reference geometry, pieces and polynomial maps of one literal quadratic cell."""

    def __init__(self, uv_rows, xyz_rows):
        self.count = len(uv_rows)
        self.triangle = self.count == 6
        self.u, self.v = component_polynomials(self.count, uv_rows)
        self.x = component_polynomials(self.count, xyz_rows)
        self.du = tuple(derivative(p, a) for p in (self.u, self.v) for a in (0, 1))   # u_x u_y v_x v_y
        self.dx = tuple(tuple(derivative(p, a) for a in (0, 1)) for p in self.x)
        self.root = ((Q(0), Q(0)), (Q(1), Q(0)), (Q(0), Q(1))) if self.triangle else ((Q(-1), Q(-1)), (Q(1), Q(1)))

    def centroid(self):
        if self.triangle:
            return Q(1, 3), Q(1, 3)
        return Q(0), Q(0)

    @staticmethod
    def box(piece):
        xs, ys = [p[0] for p in piece], [p[1] for p in piece]
        return (min(xs), max(xs)), (min(ys), max(ys))

    def centre(self, piece):
        if self.triangle:
            return tuple(sum(p[k] for p in piece)/3 for k in (0, 1))
        return tuple(sum(p[k] for p in piece)/2 for k in (0, 1))

    def pieces(self, piece):
        if self.triangle:
            a, b, c = piece
            ab, bc, ca = ((a[k]+b[k])/2 for k in (0, 1)), ((b[k]+c[k])/2 for k in (0, 1)), ((c[k]+a[k])/2 for k in (0, 1))
            ab, bc, ca = tuple(ab), tuple(bc), tuple(ca)
            return ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        (x0, y0), (x1, y1) = piece
        if x1-x0 >= y1-y0:
            m = (x0+x1)/2
            return (((x0, y0), (m, y1)), ((m, y0), (x1, y1)))
        m = (y0+y1)/2
        return (((x0, y0), (x1, m)), ((x0, m), (x1, y1)))

    def jacobian_interval(self, box):
        ux, uy, vx, vy = (interval_evaluate(p, box) for p in self.du)
        return _isub(_imul(ux, vy), _imul(uy, vx))

    def uv_box(self, box):
        return interval_evaluate(self.u, box), interval_evaluate(self.v, box)


def certify_orientation(element, orientation, charge_box, charge_split, check, depth_limit):
    """Strict ``orientation * det dF > 0`` over the whole closed element (exact interval polynomial proof)."""
    pending = [(element.root, 0)]
    examined = 0
    while pending:
        check()
        piece, depth = pending.pop()
        charge_box()
        examined += 1
        if examined > 65536:
            raise GeometryError('quadratic cell reference-map proof box budget exhausted')
        lo, hi = element.jacobian_interval(element.box(piece))
        if (lo > 0) if orientation > 0 else (hi < 0):
            continue
        if depth >= depth_limit:
            raise GeometryError('quadratic cell reference map is folded or its Jacobian is not certified')
        charge_split()
        pending.extend((child, depth+1) for child in element.pieces(piece))
    return examined


def reference_footprint(element, chart_clamp, depth=3, uv_rows=None):
    """Clamped uv enclosure of the element image.

    T6: the exact quadratic Bezier hull (corners and ``2*mid - (a+b)/2`` edge points, all convex-hull points of the
    image). Q8: union of the uv enclosures of the reference pieces at ``depth``.
    """
    if element.triangle and uv_rows is not None:
        c = uv_rows[:3]
        pts = list(c)
        for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
            m = uv_rows[3+k]
            pts.append(tuple(2*m[a]-(c[i][a]+c[j][a])/2 for a in (0, 1)))
        return chart_clamp(tuple((min(p[a] for p in pts), max(p[a] for p in pts)) for a in (0, 1)))
    boxes, pending = [], [(element.root, 0)]
    while pending:
        piece, level = pending.pop()
        raw = element.uv_box(element.box(piece))
        clamped = chart_clamp(raw)
        # refine while the enclosure is cut by the chart clamp (looseness, not geometry, usually causes that)
        if level < depth or (clamped != raw and level < depth+5):
            pending.extend((child, level+1) for child in element.pieces(piece))
        else:
            boxes.append(clamped)
    return tuple((min(b[k][0] for b in boxes), max(b[k][1] for b in boxes)) for k in (0, 1))


def displacement_bounds(element, deltas):
    """Exact sup bounds ``(d_u, d_v)`` of ``F_lit - F*`` over the reference element (per uv coordinate)."""
    du_poly, dv_poly = component_polynomials(len(deltas), deltas)
    root = element.box(element.root)
    return tuple(max(abs(a), abs(b)) for a, b in (interval_evaluate(du_poly, root), interval_evaluate(dv_poly, root)))


def certify_error(element, support, surface_error, check, charge_box, charge_split, depth_limit, norm_upper,
                  source_box, derivative_intervals, clamp):
    """Certified upper bound of sup |X - S(F)| over the element, or a refusal."""
    maximum = Q(0)
    pending = [(element.root, 0)]
    examined = 0
    while pending:
        check()
        piece, depth = pending.pop()
        charge_box()
        examined += 1
        if examined > 32768:
            raise GeometryError('quadratic cell proof box budget exhausted')
        box = element.box(piece)
        centre = element.centre(piece)
        half = tuple(max(centre[k]-box[k][0], box[k][1]-centre[k]) for k in (0, 1))
        fc = (evaluate(element.u, centre), evaluate(element.v, centre))
        xc = tuple(evaluate(p, centre) for p in element.x)
        world = source_box(support, tuple((c, c) for c in fc))
        value = norm_upper(max(abs(a-c), abs(b-c)) for (a, b), c in zip(world, xc))
        r = clamp(element.uv_box(box))
        du, dv = derivative_intervals(support, r)
        ux, uy, vx, vy = (interval_evaluate(p, box) for p in element.du)
        total = value
        sources, differences = [], []
        for axis, (fu, fv) in enumerate(((ux, vx), (uy, vy))):
            parts, source_axis = [], []
            for i in range(3):
                source = _iadd(_imul(du[i], fu), _imul(dv[i], fv))
                source_axis.append(source)
                parts.append(_isub(interval_evaluate(element.dx[i][axis], box), source))
            sources.append(tuple(source_axis))
            differences.append(tuple(parts))
            total += norm_upper(max(abs(a), abs(b)) for a, b in parts)*half[axis]
        # Physical regularity: X_x x X_y must point with the source normal (S_x x S_y), strictly, so the
        # quadratic physical map is neither folded nor singular relative to the source surface.
        normal = _icross(sources[0], sources[1])
        physical = _icross(tuple(interval_evaluate(element.dx[i][0], box) for i in range(3)),
                           tuple(interval_evaluate(element.dx[i][1], box) for i in range(3)))
        oriented = _idot(physical, normal)[0] > 0
        if oriented and total <= surface_error:
            maximum = max(maximum, total)
            continue
        if depth >= depth_limit:
            if total <= surface_error:
                raise GeometryError('quadratic cell physical map is folded or not certified regular')
            raise GeometryError('quadratic cell source approximation is not certified within the error ceiling')
        charge_split()
        pending.extend((child, depth+1) for child in element.pieces(piece))
    return maximum
