"""Integer evaluation of the exact NURBS cell enclosures: the values, types and refusals of the rational original.

``old_*`` are the algorithms before the integer versions, copied verbatim: the
reference. Every comparison is exact, down to numerators and denominators.
"""
from fractions import Fraction
from fractions import Fraction as Q
import inspect
import math
import random
import sys
import textwrap

import pytest

from anygeometry import GeometryError, nurbs, surface_capabilities as caps
from anygeometry import _source_box_hull as enclosure, curvilinear_reference_maps as maps, nurbs_metric as metric
from anygeometry.branch_predicates import _derivative_ranges, _range, _rect
from anygeometry.curvilinear_reference_maps import constant, interval
from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_metric import add, mul, scale, sub
from anygeometry.regular_source_reference import SourceNode, SourceSide


# ---------------------------------------------------------------- the original algorithms


def old_hull(self, u_interval, v_interval, net=None) -> list:
    """Exact projected controls bounding the exact surface over a knot box (no widening; B1-P2)."""
    net = self.exact_net() if net is None else net
    s0, s1 = sorted(Fraction(value) for value in u_interval)
    t0, t1 = sorted(Fraction(value) for value in v_interval)
    p, q, count_v = self.degree_u, self.degree_v, len(net[0])
    rows = [sum(row, ()) for row in net]
    _knots_u, rows, active_u = nurbs._exact_refine(p, [Fraction(k) for k in self.knots_u], rows, s0, s1)
    columns = [sum((rows[i][4 * j: 4 * j + 4] for i in active_u), ()) for j in range(count_v)]
    _knots_v, columns, active_v = nurbs._exact_refine(q, [Fraction(k) for k in self.knots_v], columns, t0, t1)
    points = []
    for j in active_v:
        column = columns[j]
        for a in range(len(active_u)):
            x, y, z, w = column[4 * a: 4 * a + 4]
            points.append((x / w, y / w, z / w))
    return points


def old_derivatives(surface, box):
    """Exact chart-derivative component intervals over the complete box."""
    from anygeometry.surfaces import Plane
    if isinstance(surface, Plane):
        return tuple(tuple((Q(float(x)), Q(float(x))) for x in vector) for vector in (surface.u_vector, surface.v_vector))
    if not isinstance(surface, NurbsSurface):
        raise GeometryError('exact metric intervals require a NURBS support')
    rows = metric._homogeneous(surface)
    chart_u, chart_v = (tuple(map(Q, r)) for r in (surface.u_range, surface.v_range))
    urange = sorted(chart_u[0]+Q(t)*(chart_u[1]-chart_u[0]) for t in box[0])
    vrange = sorted(chart_v[0]+Q(t)*(chart_v[1]-chart_v[0]) for t in box[1])
    collected = [[], []]
    for index, patch in enumerate(rows[3]):
        u = max(urange[0], patch.u_range[0]), min(urange[1], patch.u_range[1])
        v = max(vrange[0], patch.v_range[0]), min(vrange[1], patch.v_range[1])
        if u[0] >= u[1] or v[0] >= v[1]:
            continue
        values, derivatives = [], []
        for component in rows:
            coefficients = _rect(component[index].coefficients, patch.u_range, patch.v_range, u, v)
            values.append(_range(coefficients))
            derivatives.append(_derivative_ranges(coefficients, u[1]-u[0], v[1]-v[0]))
        w = values[3]
        if w[0] <= 0:
            raise GeometryError('NURBS metric denominator is not positive')
        inverse_w2 = Q(1)/(w[1]*w[1]), Q(1)/(w[0]*w[0])
        for axis in range(2):
            span = (chart_u, chart_v)[axis]
            factor = span[1]-span[0]
            collected[axis].append(tuple(scale(mul(sub(mul(derivatives[i][axis], w),
                mul(values[i], derivatives[3][axis])), inverse_w2), factor) for i in range(3)))
    if not collected[0]:
        raise GeometryError('NURBS derivative box has no positive area')
    return tuple(tuple((min(row[i][0] for row in pieces), max(row[i][1] for row in pieces))
                       for i in range(3)) for pieces in collected)


def old_quad_fan(xyz, side, s, t):
    """Literal bilinear4-node FE map and its derivatives on a centre fan."""
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    first, last = corners[side], corners[(side+1)%4]
    edge = tuple(interval(t, Q(a), Q(b)) for a, b in zip(first, last))
    reference = tuple(mul((1-s[1], 1-s[0]), x) for x in edge)
    ds = tuple(scale(x, -1) for x in edge)
    dt = tuple(scale((1-s[1], 1-s[0]), Q(b-a)) for a, b in zip(first, last))
    output, derivative_s, derivative_t = [], [], []
    for values in zip(*xyz):
        a, b, c, d = map(Q, values)
        c0, cx, cy, cxy = (a+b+c+d)/4, (-a+b+c-d)/4, (-a-b+c+d)/4, (a-b+c-d)/4
        x, y = reference
        output.append(add(add(constant(c0), scale(x, cx)), add(scale(y, cy), scale(mul(x, y), cxy))))
        fx, fy = add(constant(cx), scale(y, cxy)), add(constant(cy), scale(x, cxy))
        derivative_s.append(add(mul(fx, ds[0]), mul(fy, ds[1])))
        derivative_t.append(add(mul(fx, dt[0]), mul(fy, dt[1])))
    return tuple(output), tuple(derivative_s), tuple(derivative_t)


def old_source_quad_fan(uv_boxes, boundary, side, s, t, *, corner_hull=False):
    """True bilinear corner map plus its true curved-side correction.

    The t derivative is returned AFTER removing the known (1-s) apex
    factor. Shared true endpoint symbols make correction endpoints exactly
    zero, so adjacent proof fans have identical bilinear radial maps.
    """
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    first, last = corners[side], corners[(side+1)%4]
    edge = tuple(interval(t, Q(a), Q(b)) for a, b in zip(first, last))
    one_minus_s = (1-s[1], 1-s[0])
    reference = tuple(mul(one_minus_s, x) for x in edge)
    derivative_s = tuple(scale(x, -1) for x in edge)
    edge_t = tuple(Q(b-a) for a, b in zip(first, last))
    base, base_s, base_reduced_t = [], [], []
    for a, b, c, d in zip(*uv_boxes):
        c0 = scale(add(add(a, b), add(c, d)), Q(1, 4))
        cx = scale(add(sub(b, a), sub(c, d)), Q(1, 4))
        cy = scale(add(sub(c, b), sub(d, a)), Q(1, 4))
        cxy = scale(sub(add(a, c), add(b, d)), Q(1, 4))
        x, y = reference
        base.append(add(add(c0, mul(cx, x)), add(mul(cy, y), mul(cxy, mul(x, y)))))
        fx, fy = add(cx, mul(cxy, y)), add(cy, mul(cxy, x))
        base_s.append(add(mul(fx, derivative_s[0]), mul(fy, derivative_s[1])))
        base_reduced_t.append(add(scale(fx, edge_t[0]), scale(fy, edge_t[1])))
    # Bilinear shape weights are nonnegative on this reference square.
    # Intersect the algebraic enclosure with its exact corner convex hull.
    base = [((max(value[0], min(p[axis][0] for p in uv_boxes))),
             (min(value[1], max(p[axis][1] for p in uv_boxes)))) for axis, value in enumerate(base)]
    from anygeometry.plane_source_reference import PlaneSplineSide
    if type(boundary) is not PlaneSplineSide and boundary.curve is None:
        correction = derivative_correction = (constant(Q(0)),)*2
    else:
        from anygeometry.regular_source_reference import SourceSide
        line = SourceSide(boundary.start, boundary.end)
        correction = tuple(sub(q, l) for q, l in zip(boundary.box(*t), line.box(*t)))
        if t[0] == t[1] and t[0] in (0, 1):
            correction = (constant(Q(0)),)*2
        derivative_correction = tuple(sub(q, l) for q, l in zip(boundary.derivative(*t), line.derivative(*t)))
    r = tuple(add(b, mul(one_minus_s, e)) for b, e in zip(base, correction))
    if corner_hull:
        # The SAME endpoint symbols make L(t) the quad's own side. Writing
        # u=s/2+(1-s)t, the remaining four corner weights (cyclic from side)
        # are sÂ²/4+s(1-s)t/2, sÂ²/4+s(1-s)(1-t)/2,
        # (s/2)u, (s/2)(1-u). They are nonnegative and sum to s;
        # Q(t) has weight 1-s. Intersect with that true convex hull, never
        # with an arbitrary global chart clamp. The map/derivatives stay fixed.
        q = boundary.box(*t)
        hull = tuple((min(q[axis][0],*(p[axis][0] for p in uv_boxes)),
                      max(q[axis][1],*(p[axis][1] for p in uv_boxes))) for axis in (0,1))
        r = tuple((max(a,c),min(b,d)) for (a,b),(c,d) in zip(r,hull))
    rs = tuple(sub(b, e) for b, e in zip(base_s, correction))
    reduced_t = tuple(add(b, e) for b, e in zip(base_reduced_t, derivative_correction))
    return r, rs, reduced_t


# ---------------------------------------------------------------- operands


def literal(value):
    """Exact comparison key: type, numerator and denominator of every number."""
    if type(value) in (tuple, list):
        return type(value).__name__, tuple(map(literal, value))
    return (type(value).__name__, value.numerator, value.denominator) if type(value) is Q else repr(value)


def outcome(function, *args, **kwargs):
    try:
        return literal(function(*args, **kwargs))
    except Exception as error:
        return type(error), str(error)


KNOT_RANGES = ((0., 1.), (1e6, 3.), (-7.3, .1), (2.**40, 5.), (0., 1/3), (-2.**99, 2.**98))


def random_surface(rng, rational, spans, chart=(0., 1.), top=4):
    def axis():
        degree, (origin, length), inner = rng.randint(1, top), chart, []
        for _ in range(spans):
            # Far from zero the double spacing asks for coarser knots.
            free = rng.randint(1, 31)/32 if origin == 2.**40 else rng.random()
            inner += [rng.choice((free, rng.randint(1, 7)/8))]*rng.choice((1, 1, 1, degree))
        kept = []
        for x in sorted(inner):
            if 0 < x < 1 and kept.count(x) < degree:
                kept.append(x)
        knots = tuple(origin+length*x for x in [0.]*(degree+1)+kept+[1.]*(degree+1))
        low, high = knots[0], knots[-1]
        return degree, knots, rng.choice((None, (high, low), (low+.25*(high-low), high)))
    (p, ku, ru), (q, kv, rv) = axis(), axis()
    n, m = len(ku)-p-1, len(kv)-q-1
    value = lambda size: rng.choice((round(rng.uniform(-size, size), 1), rng.uniform(-size, size)))
    controls = tuple(tuple((2.*i+value(.5), 2.*j+value(.5), value(1.)) for j in range(m)) for i in range(n))
    weights = tuple(tuple(rng.choice((1., .5, rng.uniform(.5, 2.))) for _ in range(m))
                    for _ in range(n)) if rational else None
    return NurbsSurface(p, q, ku, kv, controls, weights, ru, rv)


def random_interval(rng, knots, kind):
    low, high = Q(knots[0]), Q(knots[-1])
    inside = lambda: low+(high-low)*rng.choice((Q(rng.random()), Q(rng.randint(0, 9), 9)))
    if kind == 'point':
        first = last = inside()
    elif kind == 'knots':
        first, last = Q(rng.choice(knots)), Q(rng.choice(knots))
    elif kind == 'small':
        first = inside()
        last = min(high, first+(high-low)/10**6)
    else:
        first, last = inside(), rng.choice((inside(), high))
    return first, last                                  # either order


def differences(function, rng, boxes=4, surfaces=3):
    """Number of boxes on which ``function`` is not the original hull, over every kind of box and surface."""
    different = compared = 0
    for chart in KNOT_RANGES:
        for rational in (False, True):
            for spans in (0, 1, 3):
                for _ in range(surfaces):
                    surface = random_surface(rng, rational, spans, chart)
                    net = surface.exact_net()
                    for kind in ('point', 'knots', 'small', 'wide'):
                        for _ in range(boxes):
                            u, v = (random_interval(rng, knots, kind) for knots in (surface.knots_u, surface.knots_v))
                            compared += 1
                            different += (outcome(function, surface, u, v, net) != outcome(old_hull, surface, u, v, net))
    return different, compared


# ---------------------------------------------------------------- hull


@pytest.mark.parametrize('seed', range(4))
def test_hull_points_are_the_original_ones_in_the_original_order(seed):
    different, compared = differences(NurbsSurface.knot_patch_hull, random.Random(seed))
    assert different == 0 and compared == 1728


def test_regular_boxes_do_not_use_the_general_refinement():
    rng, used = random.Random(11), []

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is nurbs._exact_refine.__code__:
            used.append(frame)

    for chart in KNOT_RANGES:
        surface = random_surface(rng, True, 3, chart)
        for kind in ('point', 'knots', 'small', 'wide'):
            u, v = (random_interval(rng, knots, kind) for knots in (surface.knots_u, surface.knots_v))
            previous = sys.getprofile()
            try:
                sys.setprofile(profile)
                actual = surface.knot_patch_hull(u, v)
            finally:
                sys.setprofile(previous)
            assert not used and literal(actual) == literal(old_hull(surface, u, v))


@pytest.mark.parametrize('old,new', (
    ('full[i] < b and', 'full[i] <= b and'),                                     # one control too many
    ('full[i + degree + 1] > a]', 'full[i + degree + 1] > a][1:]'),              # one control lost
    ('value, first = full[i + r], span - r + 1', 'value, first = full[i], span - r + 1'),
    ('factor *= scale // lengths[k]', 'factor *= 1'),
    ('for k, factors in over_v:', 'for k, factors in over_v[::-1]:'),            # same points, wrong order
    ('Fraction(x, w), Fraction(y, w)', 'Fraction(x + 1, w), Fraction(y, w)')))   # one unit of the scale
def test_the_comparison_catches_a_wrong_hull(old, new):
    source = textwrap.dedent(inspect.getsource(NurbsSurface.knot_patch_hull))
    assert source.count(old) == 1
    namespace = dict(vars(nurbs))
    exec(source.replace(old, new), namespace)
    different, _compared = differences(namespace['knot_patch_hull'], random.Random(5), boxes=2, surfaces=1)
    assert different


def test_other_nets_keep_the_original_route_and_refusals():
    surface = random_surface(random.Random(3), True, 1, top=2)
    net = surface.exact_net()
    u, v = ((Q(1, 5), Q(3, 5)) for _ in range(2))
    replaced = lambda change: tuple(tuple(map(change, row)) for row in net)
    nets = (replaced(lambda e: tuple(map(float, e))), [list(row) for row in net], replaced(lambda e: e[:3]),
            replaced(lambda e: (*e[:3], Q(0))), replaced(lambda e: tuple(-x for x in e)), net[:-1],
            tuple(row[:-1] for row in net), (net[0], *(row[:-1] for row in net[1:])), replaced(lambda e: (1, 2, 3, 4)))
    results = [outcome(surface.knot_patch_hull, u, v, other) for other in nets]
    assert results == [outcome(old_hull, surface, u, v, other) for other in nets]
    assert (ZeroDivisionError in {result[0] for result in results})


# ---------------------------------------------------------------- derivative intervals


@pytest.mark.parametrize('seed', range(3))
def test_derivative_intervals_are_the_original_ones(seed):
    rng = random.Random(100+seed)
    refused = 0
    for chart in KNOT_RANGES:
        for rational in (False, True):
            for spans in (0, 2):
                surface = random_surface(rng, rational, spans, chart, top=3)
                for _ in range(5):
                    cut = lambda: rng.choice((Q(0), Q(1), Q(rng.random()), Q(rng.randint(0, 7), 7)))
                    box = tuple((cut(), cut()) for _ in range(2))
                    expected = outcome(old_derivatives, surface, box)
                    assert outcome(metric.derivative_intervals, surface, box) == expected
                    refused += expected[0] is GeometryError
    assert refused                                      # zero-area boxes refuse as before


def test_derivative_refusal_for_a_nonpositive_weight_is_kept():
    surface = random_surface(random.Random(2), True, 1, top=2)
    object.__setattr__(surface, 'weights', tuple(tuple(-w for w in row) for row in surface.weights))
    box = ((Q(0), Q(1)), (Q(0), Q(1)))
    expected = outcome(old_derivatives, surface, box)
    assert expected == (GeometryError, 'NURBS metric denominator is not positive')
    assert outcome(metric.derivative_intervals, surface, box) == expected


# ---------------------------------------------------------------- enclosure and the cached net


def test_enclosures_are_the_original_ones():
    rng = random.Random(21)
    for chart in KNOT_RANGES:
        for rational in (False, True):
            surface = random_surface(rng, rational, 2, chart, top=3)
            for _ in range(6):
                cut = lambda: rng.choice((0., 1., .5, rng.random()))
                box = tuple((cut(), cut()) for _ in range(2))
                assert enclosure.source_enclosure(surface, box) == caps.capabilities(surface).enclosure(box)


@pytest.mark.parametrize('rational', (False, True))
def test_every_change_of_the_cached_net_takes_the_original_route(monkeypatch, rational):
    """As decided before by ``net != surface.exact_net()``; a changed entry far from the box counts too."""
    rng = random.Random(8)
    surface = random_surface(rng, rational, 0, top=2)
    while not enclosure._canonical_literals(surface):
        surface = random_surface(rng, rational, 0, top=2)
    net = surface.exact_net()
    calls = []
    capability = caps.capabilities
    # The observer below would itself make the context unknown; with the context
    # accepted, only the comparison of the net can enter ``capabilities``.
    monkeypatch.setattr(enclosure, '_context', lambda item: True)
    monkeypatch.setattr(caps, 'capabilities', lambda item: calls.append(1) or capability(item))
    box = ((.25, .25), (.25, .25))

    def route(changed):
        calls.clear()
        monkeypatch.setitem(caps._NETS, surface, changed)
        enclosure.source_enclosure(surface, box)
        return bool(calls)

    def entry(i, j, k, value):
        return tuple(tuple(tuple(value(x) if (a, b, c) == (i, j, k) else x for c, x in enumerate(point))
                           for b, point in enumerate(row)) for a, row in enumerate(net))

    def unreduced(x):
        value = Q(x)
        value._numerator, value._denominator = 3*x.numerator, 3*x.denominator
        return value

    assert not route(net) and not route(surface.exact_net())
    for i in range(len(net)):
        for j in range(len(net[0])):
            for k in range(4):
                for value in (lambda x: x+Q(1, 2**200), lambda x: x+Q(1, 3), lambda x: 2*x+1, unreduced):
                    changed = entry(i, j, k, value)
                    assert changed != surface.exact_net() and route(changed)
    assert route((*net, net[0])) and route(tuple((*row, row[0]) for row in net))


def test_a_changed_surface_is_read_fresh(monkeypatch):
    # The net memo is keyed by the surface, and a dict matches the same object before its hash: after a change in
    # place it may still give the old net, depending on what else it holds. Every reading starts with an empty memo.
    def read(function, *args):
        monkeypatch.setattr(caps, '_NETS', {})
        return function(*args)
    surface = random_surface(random.Random(4), True, 1, top=3)
    box = ((.2, .4), (.3, .6))
    exact = tuple(tuple(map(Q, pair)) for pair in box)
    before = read(enclosure.source_enclosure, surface, box), metric.derivative_intervals(surface, exact)
    for name, change in (('controls', lambda p: (p[0], p[1]*1.5, p[2]+1.)), ('weights', lambda w: w*w+.125)):
        object.__setattr__(surface, name, tuple(tuple(map(change, row)) for row in getattr(surface, name)))
        after = read(enclosure.source_enclosure, surface, box), metric.derivative_intervals(surface, exact)
        assert after == (read(caps.capabilities(surface).enclosure, box), old_derivatives(surface, exact))
        assert after[0] != before[0] and after[1] != before[1]
        before = after


# ---------------------------------------------------------------- fan maps and whole fan proofs


def panel(rational):
    """The 12 x 6 m cubic panel of the speed report (7 x 5 controls), optionally with weights."""
    knots = lambda n: (0.,)*4+tuple(i/(n-3) for i in range(1, n-3))+(1.,)*4
    height = lambda u, v: .4*(1.8*(1-u)**2+.9*v*v*(.3+u))
    controls = tuple(tuple((2.*i, 3.*height(i/6, j/4), 1.5*j) for j in range(5)) for i in range(7))
    weights = tuple(tuple(1.+((i+2*j) % 3)/32 for j in range(5)) for i in range(7)) if rational else None
    return NurbsSurface(3, 3, knots(7), knots(5), controls, weights)


def tube():
    """A closed conical tube: full rational circle in u, quadratic in v."""
    half = math.sqrt(.5)
    circle = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0))
    controls = tuple(tuple((r*x, r*y, z) for r, z in ((2., 0.), (2.2, 2.), (2.3, 4.))) for x, y in circle)
    weights = tuple(((1., half)[i % 2],)*3 for i in range(9))
    return NurbsSurface(2, 2, (0.,)*3+(.25, .25, .5, .5, .75, .75)+(1.,)*3, (0.,)*3+(1.,)*3, controls, weights)


def fans(surface, origins, size, kinds=(3, 4)):
    """Fan operands of literal cells with exact chart corners, as the cell complex passes them."""
    for u, v in origins:
        for count in kinds:
            corners = ((u, v), (u+size[0], v+.1*size[1]), (u+.9*size[0], v+size[1]), (u-.1*size[0], v+.9*size[1]))
            corners = corners[:count]
            nodes = tuple(SourceNode(('cell', u, v, k), tuple((Q(x), Q(x)) for x in corner))
                          for k, corner in enumerate(corners))
            xyz = tuple(tuple(map(float, surface.evaluate(*corner))) for corner in corners)
            mean = lambda rows: tuple(sum(map(Q, column))/count for column in zip(*rows))
            for side in range(count):
                extra = dict(quad_xyz=xyz, quad_side=side, quad_uv=tuple(node.box for node in nodes),
                             quad_nodes=nodes) if count == 4 else {}
                yield ((surface, SourceSide(nodes[side], nodes[(side+1) % count]), mean(corners),
                        (xyz[side], xyz[(side+1) % count]), mean(xyz)), extra)


CELLS = {'panel': (panel(False), ((.2, .2), (.45, .55)), (.05, .1)),
         'rational panel': (panel(True), ((.2, .2), (.7, .45)), (.05, .1)),
         'closed tube': (tube(), ((.03, .2), (.24, .5), (.96, .7)), (.03, .15))}


@pytest.mark.parametrize('name', CELLS)
@pytest.mark.parametrize('error', (Q(1, 25), Q(1, 100000)))
def test_fan_proofs_and_refusals_are_the_original_ones(monkeypatch, name, error):
    operands = list(fans(*CELLS[name]))
    if error < Q(1, 1000):
        # A refusal examines boxes down to the depth limit: one triangle and one quadrilateral fan.
        monkeypatch.setattr(maps, 'depth_limit', lambda value: min(value, 5))
        operands = [operands[0], operands[-1]]

    def results():
        rows = []
        for args, extra in operands:
            try:
                rows.append(literal(maps.certify_fan_subtriangle(*args, orientation=1, surface_error=error, **extra)))
            except GeometryError as refusal:
                rows.append((type(refusal), str(refusal), literal(sorted(vars(refusal).items()))))
        return rows

    actual = results()
    for owner, attribute, old in ((maps, '_quad_fan', old_quad_fan), (maps, '_source_quad_fan', old_source_quad_fan),
                                  (maps, 'derivative_intervals', old_derivatives),
                                  (NurbsSurface, 'knot_patch_hull', old_hull)):
        monkeypatch.setattr(owner, attribute, old)
    assert actual == results()
    refused = [row for row in actual if isinstance(row[0], type)]
    assert len(refused) == (len(operands) if error < Q(1, 1000) else 0)


@pytest.mark.parametrize('corner_hull', (False, True))
def test_fan_maps_are_the_original_ones(corner_hull):
    rng = random.Random(31)
    number = lambda: rng.choice((Q(rng.random()), Q(rng.randint(-9, 9), 7), Q(0)))
    for trial in range(60):
        pair = lambda: tuple(sorted((number(), number())))
        chart = lambda: tuple(sorted((Q(rng.randint(0, 16), 16), Q(rng.randint(0, 9), 9))))
        boxes = tuple((pair(), pair()) for _ in range(4))
        nodes = tuple(SourceNode(('node', k), box) for k, box in enumerate(boxes))
        xyz = tuple(tuple(rng.choice((float, Q))(number()) for _ in range(3)) for _ in range(4))
        s, t = (rng.choice((chart(), (Q(1, 2),)*2, (Q(0),)*2, (Q(1),)*2)) for _ in range(2))
        for side in range(4):
            assert literal(maps._quad_fan(xyz, side, s, t)) == literal(old_quad_fan(xyz, side, s, t))
            boundary = SourceSide(nodes[side], nodes[(side+1) % 4])
            args = boxes, boundary, side, s, t
            assert (literal(maps._source_quad_fan(*args, corner_hull=corner_hull))
                    == literal(old_source_quad_fan(*args, corner_hull=corner_hull)))


# ---------------------------------------------------------------- irregular operands (review round 1)


def raw(numerator, denominator):
    """A Fraction whose slots are set directly, as an in-place edit of a cached value would leave them."""
    value = Q(1)
    value._numerator, value._denominator = numerator, denominator
    return value


def slots(value):
    if type(value) in (tuple, list):
        return type(value).__name__, tuple(map(slots, value))
    return (repr(value._numerator), repr(value._denominator)) if type(value) is Q else repr(value)


def grid_surface():
    controls = tuple(tuple((float(i), j/2., (i+j)/8.) for j in range(3)) for i in range(2))
    return NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., .5, 1., 1.), controls, ((1.,)*3,)*2)


def with_entry(net, i, j, k, value):
    return tuple(tuple(tuple(value if (a, b, c) == (i, j, k) else x for c, x in enumerate(point))
                       for b, point in enumerate(row)) for a, row in enumerate(net))


def test_an_irregular_net_entry_outside_the_active_spans_refuses_as_before():
    surface = grid_surface()
    part = (Q(0), Q(1, 4)), (Q(0), Q(1, 4))
    for value in ('x', None, 1.5, raw(2, 2), raw(1, -1), raw(1., 1), raw(3, 0)):
        for place in ((0, 2, 0), (0, 0, 0), (1, 1, 2)):
            net = with_entry(surface.exact_net(), *place, value)
            for box in (part, ((Q(0),)*2,)*2):
                results = []
                for function in (NurbsSurface.knot_patch_hull, old_hull):
                    try:
                        results.append(slots(function(surface, *box, net)))
                    except Exception as error:
                        results.append((type(error), str(error)))
                assert results[0] == results[1]


@pytest.mark.parametrize('weights', (None, ((1.,)*3,)*2, ((1., .5, 3.),)*2))
def test_edited_slots_of_the_cached_net_never_raise_in_the_comparison(monkeypatch, weights):
    surface = grid_surface()
    object.__setattr__(surface, 'weights', weights)
    box = ((0., 1.), (0., .25))
    for value in (raw(1, 2.), raw(1., 1), raw(3, 3), raw(1, 0), raw(-1, -1)):
        for place in ((0, 2, 0), (0, 2, 3), (0, 0, 1)):
            with monkeypatch.context() as patch:
                patch.setitem(caps._NETS, surface, with_entry(surface.exact_net(), *place, value))
                assert outcome(enclosure.source_enclosure, surface, box) == \
                    outcome(caps.capabilities(surface).enclosure, box)


def test_an_edited_homogeneous_net_is_read_on_the_next_call():
    metric._homogeneous.cache_clear()
    surface, box = grid_surface(), ((Q(0), Q(1)), (Q(0), Q(1)))
    try:
        metric.derivative_intervals(surface, box)
        metric._homogeneous(surface)[3][0].coefficients[0][0]._numerator = -1
        expected = outcome(old_derivatives, surface, box)
        assert expected == (GeometryError, 'NURBS metric denominator is not positive')
        assert outcome(metric.derivative_intervals, surface, box) == expected
        metric._homogeneous(surface)[3][0].coefficients[0][0]._numerator = 1
        weight = metric._homogeneous(surface)[3][0].coefficients[0][0]
        weight._numerator = weight._denominator = 3                          # not normalized
        assert slots(metric.derivative_intervals(surface, box)) == slots(old_derivatives(surface, box))
    finally:
        metric._homogeneous.cache_clear()


def test_the_live_edge_interval_is_used_exactly(monkeypatch):
    original = maps.interval
    shifted = lambda value, lo, hi: tuple(x+Q(1, 8) for x in original(value, lo, hi))
    square = ((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.))
    nodes = tuple(SourceNode(('n', k), tuple((Q(x), Q(x)) for x in p[:2])) for k, p in enumerate(square))
    boxes, boundary = tuple(node.box for node in nodes), SourceSide(nodes[0], nodes[1])
    zero = (Q(0), Q(0))
    for changed in (shifted, lambda *args: tuple(map(float, original(*args)))):
        monkeypatch.setattr(maps, 'interval', changed)
        monkeypatch.setitem(old_quad_fan.__globals__, 'interval', changed)
        assert literal(maps._quad_fan(square, 0, zero, zero)) == literal(old_quad_fan(square, 0, zero, zero))
        args = boxes, boundary, 0, zero, zero
        assert literal(maps._source_quad_fan(*args)) == literal(old_source_quad_fan(*args))


def test_float_chart_boxes_keep_their_acceptance(monkeypatch):
    args, extra = next(fans(panel(False), ((.2, .2),), (.05, .1), kinds=(4,)))
    extra = {key: value for key, value in extra.items() if key != 'quad_nodes'}
    extra['quad_uv'] = tuple(tuple(tuple(map(float, x)) for x in point) for point in extra['quad_uv'])
    run = lambda: outcome(maps.certify_fan_subtriangle, *args, orientation=1, surface_error=Q(1, 25), **extra)
    actual = run()
    monkeypatch.setattr(maps, '_quad_fan', old_quad_fan)
    monkeypatch.setattr(maps, '_source_quad_fan', old_source_quad_fan)
    assert actual == run() and actual[0] == 'tuple'


def test_the_integer_route_calls_no_new_module_level_calculator():
    """The routes add no replaceable helper: their own steps are nested functions."""
    def names(code):
        return set(code.co_names).union(*(names(c) for c in code.co_consts if hasattr(c, 'co_names')))
    for function, old in ((metric.derivative_intervals, old_derivatives), (maps._quad_fan, old_quad_fan),
                          (maps._source_quad_fan, old_source_quad_fan)):
        module = vars(inspect.getmodule(function))
        new = {name for name in names(function.__code__) if name in module}-names(old.__code__)
        # Only the class whose exact instances it reads.
        assert new == ({'SubPatch'} if function is metric.derivative_intervals else set())
    module = vars(nurbs)
    assert ({name for name in names(NurbsSurface.knot_patch_hull.__code__) if name in module}
            == {'Fraction', 'NurbsSurface', '_exact_refine'})


@pytest.mark.parametrize('rational', (False, True))
def test_a_whole_cell_receipt_is_the_original_one(monkeypatch, rational):
    from anygeometry import GeometryModel, query_material_surface_regions
    from anygeometry.definition_binding import definition_checksum
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    from anygeometry.prepared_material_curvilinear import (CurvilinearMaterialCell,
        query_prepared_material_boundary_chords, validate_prepared_material_curvilinear_cells)
    model, support = GeometryModel(), panel(rational)
    support = NurbsSurface(3, 3, support.knots_u, support.knots_v,
        tuple(tuple((x/6, y/6, z/6) for x, y, z in row) for row in support.controls), support.weights)
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    vertices = model.add_points(tuple(tuple(support.evaluate(*p)) for p in corners))
    edges = [model.add_curve(vertices[i], vertices[(i+1) % 4], CurveOnSurface(support,
        NurbsCurve(1, (0., 0., 1., 1.), (p, corners[(i+1) % 4])))) for i, p in enumerate(corners)]
    face = model.add_face(edges, surface=support)
    regions = query_material_surface_regions(model, [face])
    chords = query_prepared_material_boundary_chords(model, regions, tuple(
        (model.handle('edge', edge), a, b) for edge in edges for a, b in ((0., .5), (.5, 1.))), chord_error=.2)
    uv = ((0., 0.), (.5, 0.), (1., 0.), (0., .5), (.52, .47), (1., .5), (0., 1.), (.5, 1.), (1., 1.))
    xyz = tuple(tuple(map(float, support.evaluate(*p))) for p in uv)
    cells = tuple(CurvilinearMaterialCell(model.handle('face', face), ids, tuple(uv[i] for i in ids),
        tuple(xyz[i] for i in ids), boundary) for ids, boundary in (
            ((0, 1, 4, 3), ((0, 0, True), (3, 7, True))), ((1, 2, 5, 4), ((0, 1, True), (1, 2, True))),
            ((3, 4, 7, 6), ((2, 5, True), (3, 6, True))), ((4, 5, 8, 7), ((1, 3, True), (2, 4, True)))))
    query = lambda: validate_prepared_material_curvilinear_cells(model, regions, chords, cells, surface_error=.3)
    actual = query()
    for owner, attribute, old in ((maps, '_quad_fan', old_quad_fan), (maps, '_source_quad_fan', old_source_quad_fan),
                                  (maps, 'derivative_intervals', old_derivatives),
                                  (NurbsSurface, 'knot_patch_hull', old_hull)):
        monkeypatch.setattr(owner, attribute, old)
    expected = query()
    assert vars(actual) == vars(expected) and definition_checksum(actual) == definition_checksum(expected)
    assert len(actual.source_map_bounds) and any(bound[-1] > 0 for bound in actual.source_map_bounds)


# ---------------------------------------------------------------- admission of the integer routes (review round 2)


def outcomes(function, old, *args, **kwargs):
    results = []
    for route in (function, old):
        try:
            results.append(slots(route(*args, **kwargs)))
        except Exception as error:
            results.append((type(error), str(error)))
    return results


def test_a_reshaped_homogeneous_weight_grid_refuses_as_before():
    metric._homogeneous.cache_clear()
    knots = (0., 0., 1., 1.)
    surface = NurbsSurface(1, 1, knots, knots, (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.))))
    box = ((Q(0), Q(1, 8)), (Q(3, 8), Q(7, 16)))
    patch = metric._homogeneous(surface)[3][0]
    try:
        for grid in (((Q(1), Q(-1), Q(-1), Q(1)),), ((Q(1),)*2,)*3, ((Q(1),)*3,)*2, [[Q(1)]*2]*2, ((Q(1),)*2, (Q(1),)*3)):
            object.__setattr__(patch, 'coefficients', grid)
            new, old = outcomes(metric.derivative_intervals, old_derivatives, surface, box)
            assert new == old
        object.__setattr__(patch, 'coefficients', ((Q(1),)*2,)*2)
        for ranges in ((Q(0), Q(1), Q(2)), [Q(0), Q(1)], (Q(0),)):
            object.__setattr__(patch, 'u_range', ranges)
            new, old = outcomes(metric.derivative_intervals, old_derivatives, surface, box)
            assert new == old
    finally:
        metric._homogeneous.cache_clear()


def test_a_comparison_that_raised_still_raises(monkeypatch):
    import numpy as np
    knots = (0., 0., .5, 1., 1.)
    surface = NurbsSurface(1, 1, knots, knots,
                           tuple(tuple((i/2., j/2., 0.) for j in range(3)) for i in range(3)))
    changed = with_entry(surface.exact_net(), 2, 2, 0, raw(np.array([2, 2]), 1))
    with pytest.raises(ValueError) as original:
        changed != surface.exact_net()
    monkeypatch.setitem(caps._NETS, surface, changed)
    with pytest.raises(ValueError) as actual:
        enclosure.source_enclosure(surface, ((0., 0.), (0., 0.)))
    assert str(actual.value) == str(original.value)


def test_unreduced_interval_ends_keep_the_original_parts():
    surface = grid_surface()
    for u in ((raw(2, 4),)*2, (raw(2, 4), Q(1)), (raw(3, 9), raw(6, 9)), (raw(-1, -3), Q(1))):
        for axes in ((u, (Q(0), Q(1))), ((Q(0), Q(1)), u)):
            new, old = outcomes(NurbsSurface.knot_patch_hull, old_hull, surface, *axes, surface.exact_net())
            assert new == old
        box = tuple(tuple(axis) for axis in axes)
        new, old = outcomes(metric.derivative_intervals, old_derivatives, surface, box)
        assert new == old


class Posing(Fraction):
    """A Fraction subclass that reports the class ``Fraction`` and refuses arithmetic."""
    __class__ = Fraction

    def __add__(self, other):
        raise ValueError('custom Fraction addition')


def test_other_fan_operands_keep_the_original_algebra():
    unit = lambda x: (Q(x), Q(x))
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    boxes = tuple((unit(x), unit(y)) for x, y in corners)
    square = tuple((float(x), float(y), 0.) for x, y in corners)
    boundary = SourceSide(*(SourceNode(('n', k), boxes[k]) for k in range(2)))
    swap = lambda box: (((box[0], box[1]),)+boxes[1:])
    others = (swap(((Q(1, 100), Q(-1, 100)), unit(0))),                      # reversed
              swap(((Posing(-1), Q(0)), unit(0))), swap(((raw(2, 4), raw(2, 4)), unit(0))),
              swap(((Q(0), Q(0), Q(5)), unit(0))), swap(([Q(0), Q(0)], unit(0))),
              swap(((0, 0), unit(0))), boxes[:3], (*boxes, boxes[0]), tuple((*point, unit(0)) for point in boxes))
    half, wide = (Q(1, 2),)*2, (Q(1, 4), Q(3, 4))
    for uv in others:
        for s, t in ((half, half), (wide, wide)):
            new, old = outcomes(maps._source_quad_fan, old_source_quad_fan, uv, boundary, 0, s, t)
            assert new == old
    for s, t in ((wide[::-1], wide), (wide, wide[::-1]), ((raw(2, 4),)*2, half), (half, (.25, .75)), ((0, 1), (0, 1)),
                 ((Posing(1, 2),)*2, wide)):
        for function, old_function, args in ((maps._source_quad_fan, old_source_quad_fan, (boxes, boundary)),
                                             (maps._quad_fan, old_quad_fan, (square,))):
            new, old = outcomes(function, old_function, *args, 0, s, t)
            assert new == old
    for xyz in (square[:3], (*square, square[0]), tuple(tuple(map(Posing, p)) for p in square)):
        new, old = outcomes(maps._quad_fan, old_quad_fan, xyz, 0, wide, wide)
        assert new == old


def test_a_longer_live_interval_result_is_used_as_before(monkeypatch):
    original = maps.interval
    longer = lambda *args: (*original(*args), Q(3))
    monkeypatch.setattr(maps, 'interval', longer)
    monkeypatch.setitem(old_quad_fan.__globals__, 'interval', longer)
    square = ((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.))
    nodes = tuple(SourceNode(('n', k), tuple((Q(x), Q(x)) for x in p[:2])) for k, p in enumerate(square))
    zero = (Q(0), Q(0))
    new, old = outcomes(maps._quad_fan, old_quad_fan, square, 0, zero, zero)
    assert new == old
    args = tuple(node.box for node in nodes), SourceSide(nodes[0], nodes[1]), 0, zero, zero
    new, old = outcomes(maps._source_quad_fan, old_source_quad_fan, *args)
    assert new == old


def test_operands_are_not_read_twice_before_the_original_route():
    class Changing(float):
        calls = 0

        def as_integer_ratio(self):
            self.calls += 1
            return (2, 2) if self.calls == 1 else (2, 1)

    unit, half = (lambda x: (Q(x), Q(x))), (Q(1, 2),)*2
    square = ((1., 0., 0.), (1., 1., 0.), (0., 1., 0.))
    for s, t in ((half, half), ((Q(0),)*2,)*2):
        results = [slots(route(((Changing(1.), 0., 0.), *square), 0, s, t)) for route in (maps._quad_fan, old_quad_fan)]
        assert results[0] == results[1]
        corners = tuple((unit(x), unit(y)) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)))
        boundary = SourceSide(*(SourceNode(('n', k), corners[k]) for k in range(2)))
        results = []
        for route in (maps._source_quad_fan, old_source_quad_fan):
            for first in (lambda: iter((list(unit(0)), unit(0))), lambda: iter(corners[0]), lambda: list(corners[0])):
                results.append(outcomes(route, route, (first(), *corners[1:]), boundary, 0, s, t)[0])
        assert results[:3] == results[3:]


def test_an_entry_without_its_slot_is_only_read_where_it_was(monkeypatch):
    surface, part = grid_surface(), (Q(0), Q(1, 4))
    broken = Q(5)
    del broken._denominator
    net = with_entry(surface.exact_net(), 0, 2, 0, broken)
    new, old = outcomes(NurbsSurface.knot_patch_hull, old_hull, surface, (Q(0), Q(1)), part, net)
    assert new == old and new[0] == 'list' and len(new[1]) == 4
    monkeypatch.setitem(caps._NETS, surface, with_entry(net, 0, 0, 0, Q(-1)))
    box = ((0., 1.), (0., .25))
    assert enclosure.source_enclosure(surface, box) == caps.capabilities(surface).enclosure(box)


# ---------------------------------------------------------------- read order


def test_edited_patches_are_read_in_the_original_order():
    metric._homogeneous.cache_clear()
    surface, box = grid_surface(), ((Q(0), Q(1)), (Q(0), Q(1)))
    try:
        rows = metric._homogeneous(surface)
        object.__setattr__(rows[0][0], 'coefficients', ())
        object.__delattr__(rows[1][0], 'coefficients')
        new, old = outcomes(metric.derivative_intervals, old_derivatives, surface, box)
        assert new == old and new[0] is IndexError
    finally:
        metric._homogeneous.cache_clear()


def test_a_subclass_with_live_knots_is_read_once():
    class Live(NurbsSurface):
        def __getattribute__(self, name):
            if name == 'knots_u' and 'reads' in object.__getattribute__(self, '__dict__'):
                self.reads.append(1)
                return [0., 0., .5, 1., 1.] if len(self.reads) == 1 else (0., 0., .75, 1., 1.)
            return object.__getattribute__(self, name)
    results = []
    for route in (NurbsSurface.knot_patch_hull, old_hull):
        surface = Live(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.),
                       tuple(tuple((i/2., float(j), 0.) for j in range(2)) for i in range(3)))
        net = surface.exact_net()
        object.__setattr__(surface, 'reads', [])
        results.append(slots(route(surface, (Q(1, 4), Q(1, 4)), (Q(0), Q(1)), net)))
    assert results[0] == results[1]


# ---------------------------------------------------------------- plain edits of the stored surface (review round 7)


def test_a_stored_negative_degree_keeps_the_original_result():
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                           (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.))))
    object.__setattr__(surface, 'degree_u', -1)
    object.__setattr__(surface, 'knots_u', (.25, 1.))
    new, old = outcomes(NurbsSurface.knot_patch_hull, old_hull, surface, (0, 1), (0, 1))
    assert new == old and new[0] == 'list'


@pytest.mark.parametrize('seed', range(4))
def test_plain_edits_of_degrees_and_knots_keep_every_result_and_refusal(seed):
    rng, kinds = random.Random(seed), set()
    for _ in range(400):
        surface = random_surface(rng, rng.random() < .3, rng.randint(1, 3), rng.choice(KNOT_RANGES))
        net = surface.exact_net()
        for side, count in (('u', len(net)), ('v', len(net[0]))):
            if rng.random() < .3:
                continue
            degree = rng.randint(-4, 5)
            length = max(0, count+degree+1) if rng.random() < .8 else rng.randint(0, 9)
            knots = [rng.choice((0., .25, .5, 1., rng.random())) for _ in range(length)]
            object.__setattr__(surface, 'degree_'+side, degree)
            object.__setattr__(surface, 'knots_'+side, tuple(sorted(knots) if rng.random() < .8 else knots))
        u, v = (tuple(rng.choice((Q(0), Q(1), Q(rng.randint(0, 8), 8), Q(rng.random()))) for _ in 'ab') for _ in 'uv')
        new, old = outcomes(NurbsSurface.knot_patch_hull, old_hull, surface, u, v, net)
        assert new == old
        kinds.add(old[0])
    assert {'list', IndexError} <= kinds
