"""Exact embedding certificate for planar boundary loops that contain polynomial splines (L46).

A Plane face whose loops contain a ``Spline`` is qualified only when, in exact rational arithmetic on the
stored binary64 control positions:

* every piece is regular: it is subdivided into sub-pieces whose hodograph net is strictly sign-definite
  in one chart coordinate, so each sub-piece is strictly monotone in that coordinate (hence injective and
  with no zero derivative);
* the only common points of two sub-pieces are the joints of consecutive sub-pieces of one loop: such a
  pair passes the exact cone test at its joint (the difference vectors of one net and the negated
  difference vectors of the other lie in one open half-plane), and every other pair has disjoint
  control-hull boxes after bounded subdivision;
* every hole's first vertex lies strictly inside the outer loop and strictly outside every other hole
  (exact crossing parity of the horizontal ray, decided by bounded subdivision).

Nothing is tolerance-based. Anything not decided within the depth limit or the finite work budget refuses with a typed error.
The operation's cancellation check is polled at the start and every ``POLL_EVERY`` examined boxes.

Callback contract (owner decision 165, option A): a caller's cancellation callback is trusted not to rebind
module code (functions, classes, aliases, default values) or write private state; as in the solver,
monkeypatching is not defended. The pins in
``prepared_material_curvilinear._planar_spline_calculator_pins`` are a tripwire for the bindings they list,
not a defence against every rebinding.
"""
from fractions import Fraction as Q

from .errors import GeometryError
from .plane_nurbs import charge_box, charge_split, depth_limit


POLL_EVERY = 256     # examined boxes between two polls of the operation's cancellation check


class _Budget:
    """Finite work meter of one certificate: every examined box counts; exhaustion refuses. The
    operation's cancellation ``check`` (if any) is polled every ``POLL_EVERY`` boxes."""
    __slots__ = ('left', 'check')

    def __init__(self, boxes, check=None):
        self.left, self.check = boxes, check

    def spend(self):
        charge_box()
        self.left -= 1
        if self.left < 0:
            raise GeometryError('planar spline boundary certificate exceeds its work budget')
        if self.check is not None and self.left % POLL_EVERY == 0:
            self.check()


def _split(net, t=Q(1, 2)):
    rows, left, right = list(net), [net[0]], [net[-1]]
    while len(rows) > 1:
        rows = [tuple((1-t)*x+t*y for x, y in zip(u, v)) for u, v in zip(rows, rows[1:])]
        left.append(rows[0])
        right.append(rows[-1])
    return tuple(left), tuple(right[::-1])


def _box(net):
    return tuple((min(p[i] for p in net), max(p[i] for p in net)) for i in (0, 1))


def _disjoint(a, b):
    return any(x[1] < y[0] or y[1] < x[0] for x, y in zip(a, b))


def _monotone_axis(net):
    """Chart axis (0 or 1) along which the net's hodograph is strictly sign-definite, else ``None``."""
    differences = [tuple(y-x for x, y in zip(u, v)) for u, v in zip(net, net[1:])]
    for axis in (0, 1):
        values = [d[axis] for d in differences]
        if all(v > 0 for v in values) or all(v < 0 for v in values):
            return axis
    return None


def _cross(a, b):
    return a[0]*b[1]-a[1]*b[0]


def _open_half_plane(vectors):
    """Whether the nonzero 2-D ``vectors`` lie in one open half-plane through the origin (exact)."""
    if not vectors or any(v == (0, 0) for v in vectors):
        return False
    e = vectors[0]
    left = right = None
    for v in vectors[1:]:
        side = _cross(e, v)
        if side == 0:
            if e[0]*v[0]+e[1]*v[1] < 0:
                return False
        elif side > 0:
            if left is None or _cross(left, v) > 0:
                left = v
        elif right is None or _cross(right, v) < 0:
            right = v
    if left is None or right is None:
        return True
    return _cross(right, left) > 0


def _cone_separated(a, b, joint):
    """``a`` and ``b`` (exact nets) meet only at ``joint``: their nets lie in opposite open cones."""
    vectors = [tuple(x-j for x, j in zip(p, joint)) for p in a if p != joint]
    vectors += [tuple(j-x for x, j in zip(p, joint)) for p in b if p != joint]
    return _open_half_plane(vectors)


def _monotone_pieces(net, limit, budget):
    pending, pieces = [(net, 0)], []
    while pending:
        current, depth = pending.pop()
        budget.spend()
        if _monotone_axis(current) is not None:
            pieces.append(current)
            continue
        if depth >= limit:
            raise GeometryError('planar spline boundary regularity is not certified')
        charge_split()
        left, right = _split(current)
        pending.extend(((right, depth+1), (left, depth+1)))
    # pending is LIFO with right pushed first: pieces come out in curve order
    return pieces


def _pair(a, b, joint, limit, budget):
    """Certify that ``a`` and ``b`` meet nowhere, or only at ``joint`` when it is given."""
    pending = [(a, b, joint, 0)]
    while pending:
        a, b, joint, depth = pending.pop()
        budget.spend()
        if _disjoint(_box(a), _box(b)):
            continue
        if joint is not None and _cone_separated(a, b, joint):
            continue
        if depth >= limit:
            raise GeometryError('planar spline boundary embedding is not certified')
        charge_split()
        a0, a1 = _split(a)
        b0, b1 = _split(b)
        for x in (a0, a1):
            for y in (b0, b1):
                shared = joint if joint is not None and joint in (x[0], x[-1]) and joint in (y[0], y[-1]) else None
                pending.append((x, y, shared, depth+1))


def _crossings(net, point, limit, budget):
    """Parity contribution of ``net`` to the ray ``{(x, point.y): x > point.x}`` (half-open rule)."""
    px, py = point
    pending, count = [(net, 0)], 0
    while pending:
        current, depth = pending.pop()
        budget.spend()
        (xlo, xhi), (ylo, yhi) = _box(current)
        if yhi < py or ylo > py or xhi < px or ylo == yhi:
            # a net on the ray's line has both ends at py: no crossing under the half-open rule
            continue
        if xlo > px:
            # wholly right of the witness: the piece's crossings of the line y = py have the parity of
            # its endpoint sign change (half-open rule); tangencies contribute an even number
            count += (current[0][1] > py) != (current[-1][1] > py)
            continue
        if depth >= limit:
            raise GeometryError('planar spline loop containment is not certified')
        charge_split()
        pending.extend((piece, depth+1) for piece in _split(current))
    return count


def certify_planar_loops(loops, *, nesting=True, check=None):
    """``loops``: exact uv nets per loop, each a tuple of oriented piece nets (consecutive pieces share
    their exact end/start point and the last piece ends at the first piece's start)."""
    limit = depth_limit(24)
    if check is not None:
        check()
    budget = _Budget(1 << 16, check)
    pieces = []        # (loop index, position in loop, net)
    for index, loop in enumerate(loops):
        if len(loop) < 2 or any(a[-1] != b[0] for a, b in zip(loop, loop[1:]+loop[:1])):
            raise GeometryError('planar spline boundary loop is not closed exactly')
        sequence = [piece for net in loop for piece in _monotone_pieces(net, limit, budget)]
        pieces.extend((index, k, net) for k, net in enumerate(sequence))
    sizes = {}
    for index, k, _net in pieces:
        sizes[index] = max(sizes.get(index, 0), k+1)
    for i, (li, ki, a) in enumerate(pieces):
        for lj, kj, b in pieces[i+1:]:
            joint = None
            if li == lj:
                if kj == ki+1:
                    joint = a[-1]
                elif ki == 0 and kj == sizes[li]-1:
                    joint = a[0]
            _pair(a, b, joint, limit, budget)
    if not nesting or len(loops) == 1:
        return
    for hole in range(1, len(loops)):
        point = loops[hole][0][0]
        for other in range(len(loops)):
            if other == hole:
                continue
            parity = sum(_crossings(net, point, limit, budget) for net in loops[other]) % 2
            if parity != (1 if other == 0 else 0):
                raise GeometryError('planar spline hole is not strictly nested in its face')


def face_nets(model, face, frame):
    """Exact oriented uv nets of every loop of ``face`` (straight pieces and coplanar splines only)."""
    from .curves import Straight, Spline
    from .plane_source_reference import planar_spline_controls
    loops = []
    for loop in (face.loop, *face.holes):
        nets = []
        for use in loop:
            edge = model.edges[use.edge]
            if type(edge.curve) is Spline:
                net = planar_spline_controls(model, edge, frame)
            elif type(edge.curve) is Straight:
                net = tuple(frame.uv(tuple(Q(float(x)) for x in model.vertex_position(v))) for v in (edge.start, edge.end))
            else:
                raise GeometryError('planar spline loop has an unsupported boundary family')
            nets.append(net if use.forward else net[::-1])
        loops.append(tuple(nets))
    return tuple(loops)
