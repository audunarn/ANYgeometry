"""The floating-point look at the boxes of a cell proof: never another answer than the exact bound, and never in its place."""
import collections
from fractions import Fraction as Q
import math
import random

import numpy as np
import pytest

from anygeometry import GeometryError
from anygeometry import _cell_box_filter as boxes, _source_box_hull as hull, surface_capabilities as caps
import anygeometry.curvilinear_reference_maps as maps
from anygeometry.curvilinear_reference_maps import (_cross, _norm_upper, _quad_fan, _source_box, _source_quad_fan, add,
                                                    constant, interval, mul, scale, sub)
from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_metric import derivative_intervals
from anygeometry.plane_nurbs import CURRENT_WORK
from anygeometry.regular_source_reference import SourceNode, SourceSide
from anygeometry.section_audit import Work


def _surface(rng, kind):
    p, q = (rng.choice((1, 2, 3)) for _ in 'uv')
    spans = 2 if kind in ('spans', 'all') else 0
    n, m = p+1+spans, q+1+spans
    size = 1e120 if kind == 'large' else 1e-120 if kind == 'small' else 1.
    controls = tuple(tuple((size*(i/(n-1)), size*(j/(m-1)), size*.15*rng.uniform(-1, 1)) for j in range(m)) for i in range(n))
    weights = tuple(tuple(rng.uniform(.3, 3.) for _ in range(m)) for _ in range(n)) if kind in ('weights', 'all') else None
    knots = [(0.,)*(d+1)+(.3125, .6)[:spans]+(1.,)*(d+1) for d in (p, q)]
    ranges = ((.875, .0625), (.125, 1.)) if kind in ('cropped', 'all') else (None, None)
    return NurbsSurface(p, q, *knots, controls, weights, u_range=ranges[0], v_range=ranges[1]), size


def _fan(rng, kind):
    """One fan of a quad or a triangle on such a surface, as the arguments of its proof."""
    support, size = _surface(rng, kind)
    h = Q(1, rng.choice((1, 2, 4, 8)))
    u, v = (Q(rng.random())*(1-h) for _ in 'uv')
    move = lambda x: min(max(x+h*Q(rng.randint(-15, 15), 100), Q(0)), Q(1))
    uv = [(move(a), move(b)) for a, b in ((u, v), (u+h, v), (u+h, v+h), (u, v+h))]
    wide = Q(1, 2**rng.choice((99, 30, 9))) if kind == 'intervals' else Q(0)
    corners = tuple(tuple((x, min(x+wide*rng.randint(0, 1), Q(1))) for x in p) for p in uv)
    nodes = tuple(SourceNode(('n', k), p) for k, p in enumerate(corners))
    off = Q(size)*rng.choice((0, 0, Q(1, 1000)))
    xyz = tuple(tuple(Q(float(x))+off*rng.randint(-1, 1) for x in support.exact_point(*p)) for p in uv)
    side = rng.randrange(4)
    rest = dict(orientation=rng.choice((1, 1, 1, -1)), surface_error=rng.choice((Q, float))(size*10**rng.uniform(-3.5, -.5)))
    if rng.random() < .3:
        return (support, SourceSide(nodes[0], nodes[1]), uv[2], xyz[:2], xyz[2]), rest
    centre = tuple(sum(p[i] for p in uv)/4 for i in (0, 1)), tuple(sum(p[i] for p in xyz)/4 for i in range(3))
    rest.update(quad_xyz=xyz, quad_uv=corners, quad_side=side, quad_nodes=nodes)
    return (support, SourceSide(nodes[side], nodes[(side+1) % 4]), centre[0], (xyz[side], xyz[(side+1) % 4]), centre[1]), rest


def _look(arguments, rest):
    support, boundary, centre_uv, xyz_side, centre_xyz = arguments
    return boxes.box_filter(support, boundary, centre_uv, xyz_side, centre_xyz, rest['orientation'], rest['surface_error'],
                            rest.get('quad_uv'), rest.get('quad_xyz'), rest.get('quad_side'))


def _exact(arguments, rest, s, t):
    """The bound of one box by the formulas of the proof in exact numbers; ``None`` without a positive wedge."""
    support, boundary, centre_uv, xyz_side, centre_xyz = arguments
    uv, xyz, side = (rest.get(k) for k in ('quad_uv', 'quad_xyz', 'quad_side'))
    size = lambda rows: _norm_upper(max(abs(a), abs(b)) for a, b in rows)
    sm, tm = sum(s)/2, sum(t)/2
    if uv is not None:
        r, rs, rt = _source_quad_fan(uv, boundary, side, s, t, corner_hull=True)
        rm = _source_quad_fan(uv, boundary, side, (sm, sm), (tm, tm), corner_hull=True)[0]
        _fe, fs, ft = _quad_fan(xyz, side, s, t)
        fm = [a for a, _b in _quad_fan(xyz, side, (sm, sm), (tm, tm))[0]]
    else:
        q, rt = boundary.box(*t), boundary.derivative(*t)
        rs = tuple(sub(constant(c), x) for c, x in zip(centre_uv, q))
        r = [add(mul((1-s[1], 1-s[0]), x), scale(s, c)) for x, c in zip(q, centre_uv)]
        r = tuple((max(a, min(x[0], c)), min(b, max(x[1], c))) for (a, b), x, c in zip(r, q, centre_uv))
        rm = tuple(add(scale(x, 1-sm), constant(sm*c)) for x, c in zip(boundary.box(tm, tm), centre_uv))
        fs = [sub(constant(c), interval(t, a, b)) for a, b, c in zip(*xyz_side, centre_xyz)]
        ft = [scale((1-s[1], 1-s[0]), b-a) for a, b in zip(*xyz_side)]
        fm = [(1-sm)*(a+(b-a)*tm)+sm*c for a, b, c in zip(*xyz_side, centre_xyz)]
    if not scale(_cross(rt, rs), Q(rest['orientation']))[0] > 0:
        return None
    du, dv = derivative_intervals(support, r)
    bound = size([(a-c, b-c) for (a, b), c in zip(_source_box(support, rm), fm)])
    for by, literal, (a, b) in ((rs, fs, s), ([mul((1-s[1], 1-s[0]), x) for x in rt], ft, t)):
        bound += size([sub(add(mul(du[i], by[0]), mul(dv[i], by[1])), literal[i]) for i in range(3)])*(b-a)/2
    return bound


def _nodes(node, s, t):
    """The boxes the filter looked at below this one, with verdict and upper bound."""
    pending = [(node, s, t)]
    while pending:
        node, s, t = pending.pop()
        yield s, t, node[0][0][node[1]], node[0][1][node[1]]
        axis = 0 if s[1]-s[0] >= t[1]-t[0] else 1
        low, high = (s, t)[axis]
        for half, part in zip(boxes.halves(node), ((low, (low+high)/2), ((low+high)/2, high))):
            if half is not None:
                pending.append((half, part, t) if axis == 0 else (half, s, part))


KINDS = ('plain', 'weights', 'spans', 'cropped', 'intervals', 'all')
UNIT = Q(0), Q(1)


@pytest.mark.parametrize('kind', (*KINDS, 'large', 'small'))
def test_no_verdict_differs_from_the_exact_bound(kind):
    rng, seen = random.Random(kind), collections.Counter()
    while seen['boxes'] < 160:
        arguments, rest = _fan(rng, kind)
        look = _look(arguments, rest)
        if look is None:
            continue
        found = list(_nodes(look.look(UNIT, UNIT, 0, limit=5), UNIT, UNIT))
        for s, t, verdict, upper in rng.sample(found, min(len(found), 8)):
            bound = _exact(arguments, rest, s, t)
            fits = bound is not None and bound <= rest['surface_error']
            assert verdict == boxes.UNDECIDED or fits is (verdict == boxes.ACCEPT)
            assert not fits or not math.isfinite(upper) or bound <= Q(upper)
            seen['boxes'] += 1
            seen[verdict] += 1
    if kind != 'small':                                         # there the root of the exact norm is coarser than the size
        assert seen[boxes.ACCEPT] and seen[boxes.SPLIT] > seen[boxes.UNDECIDED]


@pytest.mark.parametrize('beyond', (Q(1, 2**60), Q(1, 2**80), Q(0)))
def test_a_sliver_beyond_a_knot_is_not_overlooked(beyond):
    """The surface has a fold at the knot. A cell reaching over it by less than a double can tell has the steep rates too."""
    knot, z = Q(5, 16), (0., 0., .5)
    support = NurbsSurface(1, 1, (0., 0., float(knot), 1., 1.), (0., 0., 1., 1.),
                           tuple(tuple((x, float(y), z[i]) for y in (0, 1)) for i, x in enumerate((0., float(knot), 1.))))
    def fan(u1):
        uv = ((Q(1, 5), Q(1, 4)), (u1, Q(1, 4)), (u1, Q(3, 8)), (Q(1, 5), Q(3, 8)))
        nodes = tuple(SourceNode(('n', k), tuple((x, x) for x in p)) for k, p in enumerate(uv))
        xyz = tuple(tuple(map(Q, support.exact_point(*p))) for p in uv)
        return ([support, SourceSide(nodes[0], nodes[1]), tuple(sum(p[i] for p in uv)/4 for i in (0, 1)), xyz[:2],
                 tuple(sum(p[i] for p in xyz)/4 for i in range(3))], dict(orientation=1, surface_error=Q(1), quad_xyz=xyz,
                 quad_uv=tuple(n.box for n in nodes), quad_side=0))
    flat, (arguments, rest) = _exact(*fan(knot), UNIT, UNIT), fan(knot+beyond)
    bound = _exact(arguments, rest, UNIT, UNIT)
    assert (bound > flat+Q(1, 100)) is (beyond > 0)
    rest['surface_error'] = flat+Q(1, 200)
    # a cell that ends at the knot is in one piece, by exact numbers
    verdict = _look(arguments, rest).look(UNIT, UNIT, 12)[0][0][0]
    assert verdict in ((boxes.UNDECIDED, boxes.SPLIT) if beyond else (boxes.ACCEPT,))


def _outcome(arguments, rest, budget, stop, act=lambda time: None):
    asked = []
    work = Work(*budget)

    def check():
        asked.append(1)
        act(len(asked))
        return len(asked) == stop
    token = CURRENT_WORK.set(work)
    try:
        result = maps._certify_fan_subtriangle(*arguments, **rest, cancellation_check=check)
    except Exception as error:
        result = type(error), str(error), {k: v for k, v in vars(error).items() if not k.startswith('__')}
    finally:
        CURRENT_WORK.reset(token)
    return result, tuple(map(type, result)), work.boxes, work.subdivisions, len(asked)


@pytest.mark.parametrize('kind', KINDS)
def test_the_proof_is_the_same_with_and_without_the_filter(kind, monkeypatch):
    """Value, refusal with its reported box and bound, charged boxes and splits, and the number of callbacks."""
    rng, kinds, exact, original = random.Random('proof '+kind), collections.Counter(), [0, 0], maps.derivative_intervals
    for _ in range(24):
        arguments, rest = _fan(rng, kind)
        budget, stop = (rng.choice((300, 300, 40)), rng.choice((12, 12, 3))), rng.choice((None, None, None, 6))
        outcomes = []
        for k, build in enumerate((boxes.box_filter, lambda *_: None)):
            def counted(*a, k=k):
                exact[k] += 1
                return original(*a)
            with monkeypatch.context() as patch:
                patch.setattr(boxes, 'box_filter', build)
                patch.setattr(maps, 'derivative_intervals', counted)
                outcomes.append(_outcome(arguments, rest, budget, stop))
        assert outcomes[0] == outcomes[1]
        kinds[outcomes[0][1][0]] += 1
    assert kinds[Q] and kinds[type]                             # accepted cells and refusals
    assert exact[0]*(2 if kind in ('spans', 'all', 'intervals') else 8) < exact[1]


def _ordinary():
    controls = tuple(tuple((i/3, j/3, .1*((i*i-2*j) % 5)) for j in range(4)) for i in range(4))
    support = NurbsSurface(3, 3, (0.,)*4+(1.,)*4, (0.,)*4+(1.,)*4, controls)
    uv = ((Q(1, 4), Q(1, 4)), (Q(1, 2), Q(1, 4)), (Q(1, 2), Q(1, 2)), (Q(1, 4), Q(1, 2)))
    nodes = tuple(SourceNode(('n', k), tuple((x, x) for x in p)) for k, p in enumerate(uv))
    xyz = tuple(tuple(support.exact_point(*p)) for p in uv)
    centre = (Q(3, 8), Q(3, 8)), tuple(sum(p[i] for p in xyz)/4 for i in range(3))
    return [support, SourceSide(nodes[0], nodes[1]), centre[0], xyz[:2], centre[1]], dict(
        orientation=1, surface_error=Q(1, 500), quad_xyz=xyz, quad_uv=tuple(n.box for n in nodes), quad_side=0, quad_nodes=nodes)


def _both(monkeypatch, arguments, rest, budget=(400, 12), stop=None, act=lambda time: None):
    """The outcomes with and without the filter, which must be the same."""
    outcomes = []
    for build in (boxes.box_filter, lambda *_: None):
        with monkeypatch.context() as patch, np.errstate():
            patch.setattr(boxes, 'box_filter', build)
            outcomes.append(_outcome(arguments, rest, budget, stop, act))
    assert outcomes[0] == outcomes[1]
    return outcomes[0][0]


@pytest.mark.parametrize('knots', (True, False))
def test_a_range_of_a_few_units_is_widened_by_whole_units(knots, monkeypatch):
    """The proof widens a point by units in the last place, which are not small against a subnormal range."""
    arguments, rest = _ordinary()
    support, tiny = arguments[0], 2.**-1070
    if knots:
        object.__setattr__(support, 'knots_u', (0.,)*4+(tiny,)*4)
        object.__setattr__(support, 'knots_v', (0.,)*4+(tiny,)*4)
        object.__setattr__(support, 'u_range', (0., tiny))
        object.__setattr__(support, 'v_range', (0., tiny))
    else:
        arguments[0] = NurbsSurface(3, 3, support.knots_u, support.knots_v, support.controls, u_range=(0., tiny))
    rest['surface_error'] = Q(9, 20)
    look = _look(arguments, rest)
    for s, t, verdict, upper in _nodes(look.look(UNIT, UNIT, 9), UNIT, UNIT) if look else ():
        bound = _exact(arguments, rest, s, t)
        fits = bound is not None and bound <= rest['surface_error']
        assert verdict == boxes.UNDECIDED or fits is (verdict == boxes.ACCEPT)
    _both(monkeypatch, arguments, rest)


def _with_parts(value, kind):
    value = Q(value)
    value._numerator, value._denominator = kind(value._numerator), kind(value._denominator)
    return value


@pytest.mark.filterwarnings('ignore:overflow encountered')              # the whole numbers of NumPy in the exact way
@pytest.mark.parametrize('place', ('limit', 'unreduced', 'corner', 'point', 'centre', 'side'))
def test_fractions_with_other_parts_go_the_exact_way(place, monkeypatch):
    arguments, rest = _ordinary()
    other = lambda value: _with_parts(value, np.int64)
    if place == 'limit':
        rest['surface_error'] = other(Q(1, 3))
    elif place == 'unreduced':
        rest['surface_error'] = _with_parts(Q(1, 3), lambda part: 2*part)
    elif place == 'corner':
        uv = ((tuple(map(other, rest['quad_uv'][0][0])), rest['quad_uv'][0][1]), *rest['quad_uv'][1:])
        nodes = tuple(SourceNode(('n', k), p) for k, p in enumerate(uv))
        arguments[1] = SourceSide(nodes[0], nodes[1])
        rest.update(quad_uv=uv, quad_nodes=nodes)
    elif place == 'point':
        rest['quad_xyz'] = ((other(Q(1, 4)), *rest['quad_xyz'][0][1:]), *rest['quad_xyz'][1:])
    elif place == 'centre':
        arguments[2] = other(Q(3, 8)), Q(3, 8)
    else:
        arguments[3] = ((other(Q(1, 4)), *arguments[3][0][1:]), arguments[3][1])
    assert _look(arguments, rest) is None
    _both(monkeypatch, arguments, rest)


def test_a_surface_over_the_budget_of_pieces_refuses_where_it_did(monkeypatch):
    n = 143
    line = tuple(k/(n-1) for k in range(n))
    arguments, rest = _ordinary()
    arguments[0] = NurbsSurface(1, 1, (0., *line, 1.), (0., *line, 1.), tuple(tuple((x, y, 0.) for y in line) for x in line))
    rest['orientation'] = -1
    assert _both(monkeypatch, arguments, rest, stop=2)[1] == 'source-curved reference map proof cancelled'
    assert _both(monkeypatch, arguments, rest, budget=(400, 0))[1] == 'source-curved cell Jacobian or approximation is not certified'


class _NoRatio:
    def as_integer_ratio(self):
        raise RuntimeError('asked')


@pytest.mark.parametrize('value', (math.nan, math.inf, _NoRatio(), np.float64(.25)))
def test_a_coordinate_the_proof_does_not_reach_is_not_asked(value, monkeypatch):
    arguments, rest = _ordinary()
    rest['orientation'] = -1
    rest['quad_xyz'] = (rest['quad_xyz'][0], rest['quad_xyz'][1], (value, *rest['quad_xyz'][2][1:]), rest['quad_xyz'][3])
    assert _look(arguments, rest) is None
    assert _both(monkeypatch, arguments, rest, budget=(400, 0))[1] == 'source-curved cell Jacobian or approximation is not certified'


@pytest.mark.parametrize('time', (2, 3, 6))
@pytest.mark.parametrize('stop', (None, 7))
def test_the_error_state_of_numpy_counts_when_a_box_is_looked_at(time, stop, monkeypatch):
    """A callback that lets NumPy raise at underflow gets the error at the box where the exact bound meets it."""
    arguments, rest = _ordinary()
    support = arguments[0]
    arguments[0] = NurbsSurface(3, 3, support.knots_u, support.knots_v, tuple(tuple((x, y, 0.) for x, y, z in row) for row in support.controls),
                                tuple(tuple(1.+(i == j) for j in range(4)) for i in range(4)))
    rest['surface_error'] = Q(1, 20)
    found = _both(monkeypatch, arguments, rest, stop=stop, act=lambda k: k == time and np.seterr(under='raise'))
    assert found[0] is FloatingPointError
    _both(monkeypatch, arguments, rest, stop=stop, act=lambda k: np.seterr(under='ignore' if k % 3 else 'raise'))


@pytest.mark.parametrize('depth, orientation', ((0, -1), (12, -1), (2, 1)))
def test_no_boxes_far_beyond_those_of_the_proof(depth, orientation, monkeypatch):
    """At most a fixed number of boxes and a multiple of those the proof has asked for are looked at ahead."""
    line = (0.,)*4+(.3125, .4375)+(1.,)*4
    net = tuple(tuple((i/5, j/5, .1*((i*i-2*j) % 5)) for j in range(6)) for i in range(6))
    arguments, rest = _ordinary()
    arguments[0] = NurbsSurface(3, 3, line, line, net)
    rest['orientation'], looked, level = orientation, [], boxes.BoxFilter._level
    monkeypatch.setattr(boxes.BoxFilter, '_level', lambda self, s, t: looked.append(s.shape[1]) or level(self, s, t))
    outcome = _outcome(arguments, rest, (4000, depth), None)
    assert outcome[0][1] == 'source-curved cell Jacobian or approximation is not certified' or outcome[0][0] is not Q
    assert 1 <= sum(looked) <= min(2**(depth+1)-1, 1024+8*outcome[2])


class _Limit(Q):
    pass


@pytest.mark.parametrize('case', ('curve', 'subclass', 'limit', 'huge limit', 'method', 'net', 'weight', 'underflow', 'outside', 'other side'))
def test_what_might_refuse_or_is_not_ordinary_goes_the_exact_way(case, monkeypatch):
    arguments, rest = _ordinary()
    support, boundary = arguments[:2]
    assert type(_look(arguments, rest)) is boxes.BoxFilter
    if case == 'curve':
        arguments[1] = SourceSide(boundary.start, boundary.end, object())
    elif case == 'subclass':
        arguments[0] = type('Other', (NurbsSurface,), {})(3, 3, support.knots_u, support.knots_v, support.controls)
    elif case == 'limit':
        rest['surface_error'] = _Limit(1, 500)
    elif case == 'huge limit':
        rest['surface_error'] = Q(10)**400
    elif case == 'method':
        monkeypatch.setattr(NurbsSurface, 'knot_patch_hull', lambda *_: None)
    elif case == 'net':
        net = caps._nurbs_net(support)
        monkeypatch.setitem(caps._NETS, support, ((((Q(0),)*4, *net[0][1:]), *net[1:])))
    elif case == 'weight':
        object.__setattr__(support, 'weights', ((1.,)*4,)*3+((1., 1., 1., -1.),))
    elif case == 'outside':
        rest['quad_uv'] = (((Q(-1, 4),)*2, rest['quad_uv'][0][1]), *rest['quad_uv'][1:])
    elif case == 'other side':
        rest['quad_side'] = 1
    if case == 'underflow':
        with np.errstate(under='raise'):
            assert _look(arguments, rest) is None
    else:
        assert _look(arguments, rest) is None


def test_a_remembered_net_is_compared_with_the_surface_of_now():
    """Another control net in the same surface object gets another filter: nothing of the first is kept."""
    arguments, rest = _ordinary()
    support = arguments[0]
    first = _look(arguments, rest).look(UNIT, UNIT, 0)
    original = support.controls
    object.__setattr__(support, 'controls', tuple(tuple((x, y, z+x*x) for x, y, z in row) for row in original))
    try:
        for s, t, verdict, upper in _nodes(_look(arguments, rest).look(UNIT, UNIT, 9), UNIT, UNIT):
            bound = _exact(arguments, rest, s, t)
            assert verdict != boxes.ACCEPT or bound <= Q(upper)
        assert _look(arguments, rest).look(UNIT, UNIT, 0)[0][1] != first[0][1]
    finally:
        object.__setattr__(support, 'controls', original)
    assert _look(arguments, rest).look(UNIT, UNIT, 0) == first


def test_the_radius_covers_what_the_operations_round():
    """Each operation on numbers with radii against exact values anywhere within the radii."""
    rng = random.Random(4)
    pick = lambda: (rng.uniform(-1, 1)*10.**rng.randint(-160, 150), rng.choice((0., 1e-17, 1e-3)))
    for _ in range(4000):
        (x, e), (y, f) = pick(), pick()
        a, b = (np.array([x]), np.array([abs(x)*e])), (np.array([y]), np.array([abs(y)*f]))
        exact = [Q(v[0].item())+Q(r[0].item())*rng.choice((-1, 0, 1)) for v, r in (a, b)]
        positive = (abs(b[0]), b[1])
        for (v, r), value in ((boxes.add(a, b), exact[0]+exact[1]), (boxes.sub(a, b), exact[0]-exact[1]),
                              (boxes.mul(a, b), exact[0]*exact[1]), (boxes.div(a, positive), exact[0]/abs(exact[1]))):
            assert not np.isfinite(v[0]+r[0]) or abs(value-Q(v[0].item())) <= Q(r[0].item())
        a, b = (np.array([2.**-1060]), np.array([0.])), (np.array([2.**-1000]), np.array([2.**-1020]))
        v, r = boxes.div(a, b)                                  # the radius times the quotient underflows
        assert abs(Q(2)**-1060/(Q(2)**-1000-Q(2)**-1020)-Q(v[0].item())) <= Q(r[0].item())
        rows = [(np.array([[c]]), np.array([[r]])) for c, r in ((abs(x), abs(x)*e), (abs(y), abs(y)*f), (abs(x)/3, 0.))]
        v, r = boxes.norm(tuple(np.concatenate(z) for z in zip(*rows)))
        value = _norm_upper((abs(exact[0]), abs(exact[1]), Q(abs(x)/3)))
        assert not np.isfinite(v[0]+r[0]) or abs(value-Q(v[0].item())) <= Q(r[0].item())
