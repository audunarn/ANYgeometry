"""Faster proofs of NURBS cells and faster guards of the station query: same values, refusals, charges and noticed changes."""
from contextvars import copy_context
from fractions import Fraction as Q
from math import ceil, isqrt
import random
import sys
from types import FunctionType

import pytest

from anygeometry import GeometryError
import anygeometry.curvilinear_reference_maps as maps
import anygeometry.polynomial_cell_bounds as polynomial
import anygeometry.prepared_material_curvilinear as prepared
from anygeometry import _quad_bound_reuse as reuse, _source_box_hull as hull, surface_capabilities as caps
from anygeometry._class_metadata import class_entries
from anygeometry.nurbs import NurbsSurface
from anygeometry.plane_nurbs import CURRENT_WORK
from anygeometry.regular_source_reference import SourceNode, SourceSide
from anygeometry.section_audit import Work
from test_source_box_hull import surface


# --- one bound per quad ------------------------------------------------------------------------------------------

def test_a_finished_patch_calculates_each_quad_bound_once(monkeypatch):
    """The scope of the reuse is the cell proof, not the naming of a failure: four fans, one calculation, three hits."""
    states, original = [], reuse.quadratic_quad_bound

    def seen(*arguments):
        states.append(reuse._ACTIVE.get())
        return original(*arguments)
    monkeypatch.setattr(reuse, 'quadratic_quad_bound', seen)
    from test_prepared_material_curvilinear import test_true_bilinear_source_quads_cover_skew_grid_with_small_error as proof
    proof(.125)
    states = [state for state in states if state is not None]
    assert states and all(state is states[0] for state in states)
    assert states[0]['calculations'] and states[0]['hits'] == 3*states[0]['calculations']
    assert len(states) == 4*states[0]['calculations']


def _quad(support, uv, shift=0):
    return tuple(((u, u), (v, v)) for u, v in uv), tuple(
        tuple(x+Q(shift*(k+1), 1 << 20) for x in support.exact_point(*p)) for k, p in enumerate(uv))


UV = ((Q(1, 4), Q(1, 4)), (Q(1, 2), Q(1, 4)), (Q(1, 2), Q(1, 2)), (Q(1, 4), Q(1, 2)))


def test_a_copied_context_cannot_use_a_bound_after_its_operation():
    support = surface()
    boxes, xyz = _quad(support, UV, 3)
    with reuse.quad_bound_operation() as state:
        expected = reuse.quadratic_quad_bound(support, boxes, xyz, 1)
        context = copy_context()
        assert context.run(reuse.quadratic_quad_bound, support, boxes, xyz, 1) == expected and state['hits'] == 1
    assert context.run(reuse.quadratic_quad_bound, support, boxes, xyz, 1) == expected
    assert (state['calculations'], state['hits'], state['entry']) == (1, 1, None)


# --- the degree-2 bound in whole numbers -------------------------------------------------------------------------

def _general(support, boxes, xyz, orientation):
    """The bound by the fraction route, which an explicit method still takes."""
    values = [polynomial.quad_residual_bound(support, boxes, xyz, orientation, method) for method in ('bernstein', 'hierarchical')]
    return None if None in values else min(values)


@pytest.mark.parametrize('options', ({}, {'degree': 1}, {'cropped': True}, {'cropped': True, 'reversed': True}))
def test_whole_number_bound_is_the_fraction_bound(options):
    support, rng, kinds = surface(**options), random.Random(5), set()
    for _ in range(60):
        bits = rng.choice((3, 20, 53))
        x, y = (sorted(Q(rng.getrandbits(bits), 1 << bits) for _ in range(2)) for _ in (0, 1))
        jitter = lambda: Q(rng.randint(-3, 3), 3000)
        uv = [(min(max(a+jitter(), Q(0)), Q(1)), min(max(b+jitter(), Q(0)), Q(1))) for a, b in
              ((x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1]))]
        boxes, xyz = _quad(support, uv, rng.choice((0, 0, 1, 1 << 12, 1 << 22)))
        for orientation in (1, -1, None):
            actual, expected = polynomial.quad_residual_bound(support, boxes, xyz, orientation), _general(support, boxes, xyz, orientation)
            assert actual == expected and type(actual) is type(expected)
            kinds.add(type(actual))
    assert kinds == {Q, type(None)}


def test_whole_number_norm_is_the_fraction_norm():
    rng = random.Random(9)
    for _ in range(300):
        whole = rng.choice((1, 3, 1 << 40, 10**30+57))
        rows = [[rng.randint(-10**rng.randint(0, 40), 10**20) * rng.choice((0, 1, 1)) for _ in range(3)] for _ in range(4)]
        def norm(row):
            exact = [abs(Q(x, whole)) for x in row]
            return min(sum(exact), Q(isqrt(ceil(sum(x*x for x in exact)*2**128))+1, 2**64))
        assert polynomial._norm_upper_of(rows, whole) == max(map(norm, rows)) == max(
            maps._norm_upper([abs(Q(x, whole)) for x in row]) for row in rows)


@pytest.mark.parametrize('targets', ((), 'short fifth', 'plane'))
def test_other_shapes_keep_the_fraction_route(targets, monkeypatch):
    support = surface(1)
    boxes, xyz = _quad(support, UV)
    xyz = {'short fifth': (*xyz, (Q(0),)), 'plane': tuple(p[:2] for p in xyz)}.get(targets, targets)
    monkeypatch.setattr(polynomial, '_quad_residual_in_integers', lambda *_: pytest.fail('only four world points'))
    results = []
    for method in (None, 'bernstein'):
        try:
            results.append(type(polynomial.quad_residual_bound(support, boxes, xyz, 1, method)))
        except Exception as error:
            results.append((type(error), str(error)))
    assert results[0] == results[1]


def test_an_interval_corner_keeps_the_fraction_route(monkeypatch):
    support = surface()
    boxes, xyz = _quad(support, UV)
    boxes = (((boxes[0][0][0], boxes[0][0][1]+Q(1, 10**6)), boxes[0][1]), *boxes[1:])
    monkeypatch.setattr(polynomial, '_quad_residual_in_integers', lambda *_: pytest.fail('only exact chart points'))
    assert polynomial.quad_residual_bound(support, boxes, xyz, 1) == _general(support, boxes, xyz, 1)


# --- the anchor context: the same bindings, read in bulk ---------------------------------------------------------

ANCHOR_MODULES = ('nurbs_domain', 'nurbs_section_faces', 'branch_predicates', 'support_curves', 'surface_capabilities')


def _reference_context():
    """The bindings the anchor context promises to watch, read one by one."""
    owners = [sys.modules['anygeometry.'+name] for name in ANCHOR_MODULES]
    from anygeometry import material_arrangement, nurbs_section_faces, branch_predicates, section_chart, trimmed_charts
    PlaneNurbsCurve = prepared.PlaneNurbsCurve
    classes = (material_arrangement.MaterialDomain, nurbs_section_faces._Chart, branch_predicates._Arc, PlaneNurbsCurve,
               section_chart.SectionChart, caps.SurfaceCapabilities, caps.JacobianBounds, trimmed_charts.TrimmedSurfaceChart)
    held, rows = [], []

    def keep(value):
        held.append(value)
        return id(value)

    def pin(function):
        keywords, space = function.__kwdefaults__, function.__globals__
        return (keep(function), keep(function.__code__), keep(function.__defaults__), keep(keywords),
                None if keywords is None else tuple((key, keep(keywords[key])) for key in sorted(keywords)), id(space),
                tuple((key, keep(space[key])) for key in function.__code__.co_names if key in space))
    for owner in owners:
        rows += [(keep(owner), name, pin(value)) for name, value in vars(owner).items()
                 if type(value) is FunctionType and value.__globals__ is vars(owner)]
    for cls in classes:
        rows.append((keep(cls), tuple((name, keep(value)) for name, value in sorted(class_entries(cls), key=lambda e: e[0]))))
        for name, value in vars(cls).items():
            value = value.__func__ if type(value) in (staticmethod, classmethod) else value
            if type(value) is FunctionType:
                rows.append((id(cls), name, pin(value)))
            elif type(value) is property:
                rows.append((id(cls), name, tuple(f and pin(f) for f in (value.fget, value.fset, value.fdel))))
    rows += [pin(f) for f in (prepared._sampling_anchor_arithmetic, prepared._sampling_anchor_eligible, prepared._sampling_anchor_context)]
    return rows, held


def _watched():
    """Every place such a binding stands in, as ``(label, change, undo)``."""
    rows, held = _reference_context()
    functions = {id(f): f for f in held if type(f) is FunctionType}.values()
    other = lambda *a, **k: None
    for space in {id(f.__globals__): f.__globals__ for f in functions}.values():
        for name in sorted({key for f in functions if f.__globals__ is space for key in f.__code__.co_names}):
            if name in space:
                yield (f"{space['__name__']}.{name}", lambda s=space, n=name: s.__setitem__(n, other),
                       lambda s=space, n=name, v=space[name]: s.__setitem__(n, v))
            else:                                               # a new name that hides a builtin or an attribute name
                yield (f"{space['__name__']}+{name}", lambda s=space, n=name: s.__setitem__(n, other), lambda s=space, n=name: s.pop(n))
    for f in functions:
        name, code, defaults, keywords = f.__qualname__, f.__code__, f.__defaults__, f.__kwdefaults__
        yield name+' code', lambda f=f: setattr(f, '__code__', f.__code__.replace()), lambda f=f, v=code: setattr(f, '__code__', v)
        yield (name+' defaults', lambda f=f: setattr(f, '__defaults__', (*(f.__defaults__ or ()), None)),
               lambda f=f, v=defaults: setattr(f, '__defaults__', v))
        yield (name+' keywords', lambda f=f: setattr(f, '__kwdefaults__', dict(f.__kwdefaults__ or {})),
               lambda f=f, v=keywords: setattr(f, '__kwdefaults__', v))
        if keywords is not None:
            yield name+' added keyword', lambda k=keywords: k.__setitem__('_added', 1), lambda k=keywords: k.pop('_added')
            for key in keywords:
                yield (f'{name} {key}', lambda k=keywords, n=key: k.__setitem__(n, other),
                       lambda k=keywords, n=key, v=keywords[key]: k.__setitem__(n, v))
    for cls in [c for c in held if type(c) is type and c.__module__.startswith('anygeometry')]:
        yield cls.__name__+' new entry', lambda c=cls: setattr(c, '_added', 1), lambda c=cls: delattr(c, '_added')
        for name, value in list(vars(cls).items()):
            if type(value) in (FunctionType, property, staticmethod, classmethod):
                yield f'{cls.__name__}.{name}', lambda c=cls, n=name: setattr(c, n, other), lambda c=cls, n=name, v=value: setattr(c, n, v)


def _outcome(read, base):
    try:
        return read() != base
    except Exception:                                           # refused: the change was noticed
        return True


def test_the_anchor_context_notices_every_watched_binding():
    """Each watched place is changed once; the context tells the change exactly when reading them one by one does."""
    context, reference = prepared._sampling_anchor_context(), _reference_context()[0]
    assert prepared._sampling_anchor_context() == context and not prepared._sampling_anchor_context() != context
    # the memory of the names is the new code's own; replaced by something else it cannot be read, which refuses
    noticed, places = 0, [place for place in _watched() if not place[0].endswith('._ANCHOR_LOOKUPS')]
    assert len(places) > 2000
    for label, change, undo in random.Random(3).sample(places, 700):
        change()
        try:
            actual, expected = _outcome(prepared._sampling_anchor_context, context), _outcome(lambda: _reference_context()[0], reference)
        finally:
            undo()
        assert actual or not expected, label
        assert actual == expected, label
        noticed += actual
    assert noticed > 400
    assert prepared._sampling_anchor_context() == context


def test_the_anchor_context_reads_names_after_the_code_of_a_function_changed():
    """The names asked for belong to the code objects; other code is asked for its own names at once."""
    from anygeometry import nurbs_domain
    function, original = nurbs_domain.contains_loop, nurbs_domain.contains_loop.__code__
    context, space = prepared._sampling_anchor_context(), vars(nurbs_domain)
    function.__code__ = original.replace(co_names=(*original.co_names, '_only_in_new_code'))
    try:
        changed = prepared._sampling_anchor_context()
        assert changed != context
        space['_only_in_new_code'] = 1
        assert prepared._sampling_anchor_context() != changed
    finally:
        function.__code__ = original
        space.pop('_only_in_new_code', None)
    assert prepared._sampling_anchor_context() == context


# --- the enclosure of a source box: literals of an unchanged surface are walked once ----------------------------

@pytest.mark.parametrize('options', ({}, {'rational': True}, {'degree': 3, 'multispan': True, 'rational': True}))
def test_literals_are_walked_once_and_again_for_any_other_field(options, monkeypatch):
    item, walked, original = surface(**options), [], hull._canonical_literals
    monkeypatch.setattr(hull, '_canonical_literals', lambda s: walked.append(1) or original(s))
    box = (.25, .5), (.125, .75)
    first = hull.source_enclosure(item, box)
    assert walked == [1] and hull.source_enclosure(item, box) == first and walked == [1]
    changes = dict(degree_u=item.degree_u, controls=tuple(tuple((x+1., y, z) for x, y, z in row) for row in item.controls),
        weights=tuple(tuple(1.+i+j for j in range(len(row))) for i, row in enumerate(item.controls)),
        knots_u=tuple(3.*k for k in item.knots_u), knots_v=tuple(2.*k for k in item.knots_v), u_range=(0., .5), v_range=(.25, 1.))
    for name, value in changes.items():
        if name == 'degree_u':
            continue
        original_value = getattr(item, name)
        object.__setattr__(item, name, value)
        try:
            before = len(walked)
            actual, expected = hull.source_enclosure(item, box), caps._nurbs_capabilities(item).enclosure(box)
            assert actual == expected and len(walked) == before+1, name
        finally:
            object.__setattr__(item, name, original_value)
    assert hull.source_enclosure(item, box) == first


@pytest.mark.parametrize('rational', (False, True))
def test_every_edit_of_the_remembered_net_is_seen_after_a_first_use(rational, monkeypatch):
    item = surface(rational=rational)
    box = (.25, .5), (.125, .75)
    first, net = hull.source_enclosure(item, box), caps._nurbs_net(item)
    calls, original = [], caps.capabilities
    def bypass(value):
        calls.append(1)
        return original(value)
    # the specialised route is recognised by not asking the general one; its own pin of that function is moved along
    monkeypatch.setattr(caps, 'capabilities', bypass)
    monkeypatch.setattr(hull, '_FUNCTIONS', tuple(row for row in hull._FUNCTIONS if row[1] != 'capabilities'))
    assert hull.source_enclosure(item, box) == first and not calls
    def edited(i, j, k, value):
        return tuple(tuple(tuple(value if (a, b, c) == (i, j, k) else x for c, x in enumerate(p)) for b, p in enumerate(row))
                     for a, row in enumerate(net))
    unusual = [edited(i, j, k, net[i][j][k]+1) for i in (0, 2) for j in (0, 1) for k in range(4)]
    unusual += [edited(1, 1, 2, float(net[1][1][2])), net[:-1], tuple(row[:-1] for row in net), [*net], tuple(map(list, net)),
                tuple(tuple(p[:3] for p in row) for row in net)]
    for other in unusual:
        monkeypatch.setitem(caps._NETS, item, other)
        before = len(calls)
        try:
            hull.source_enclosure(item, box)
        except Exception:
            pass                                                # what the general route makes of it
        assert len(calls) == before+1
    monkeypatch.setitem(caps._NETS, item, net)
    before = len(calls)
    assert hull.source_enclosure(item, box) == first and len(calls) == before


# --- the general proof of a cell: the middle of a box that is split anyway is not enclosed ----------------------

def _fans(rng, count):
    support = NurbsSurface(3, 3, (0.,)*4+(1.,)*4, (0.,)*4+(1.,)*4, tuple(tuple(
        (i/3, j/3, .3*((i*i-2*j) % 5)/4) for j in range(4)) for i in range(4)))
    for _ in range(count):
        u, v, size = Q(rng.randint(0, 6), 8), Q(rng.randint(0, 6), 8), Q(1, rng.choice((8, 16)))
        uv = (u, v), (u+size, v), (u+size, v+size), (u, v+size)
        nodes = tuple(SourceNode(('n', k), tuple((x, x) for x in p)) for k, p in enumerate(uv))
        xyz = tuple(tuple(Q(float(x)) for x in support.exact_point(*p)) for p in uv)
        side = rng.randrange(4)
        common = dict(orientation=1, surface_error=Q(1, rng.choice((300, 1000, 3000))))
        if rng.random() < .5:
            centre = tuple(sum(p[i] for p in uv)/4 for i in (0, 1))
            yield support, dict(common, boundary=SourceSide(nodes[side], nodes[(side+1) % 4]), centre_uv=centre,
                xyz_side=(xyz[side], xyz[(side+1) % 4]), centre_xyz=tuple(sum(p[i] for p in xyz)/4 for i in range(3)),
                quad_xyz=xyz, quad_uv=tuple(n.box for n in nodes), quad_side=side, quad_nodes=nodes)
        else:
            yield support, dict(common, boundary=SourceSide(nodes[0], nodes[1]), centre_uv=uv[2], xyz_side=xyz[:2], centre_xyz=xyz[2])


def _run(support, arguments, boxes=4000, depth=32, check=None):
    work = Work(boxes, depth)
    token = CURRENT_WORK.set(work)
    try:
        result = maps.certify_fan_subtriangle(support, **arguments, cancellation_check=check)
    except GeometryError as error:
        result = type(error), str(error), {k: v for k, v in vars(error).items() if not k.startswith('__')}
    finally:
        CURRENT_WORK.reset(token)
    return result, tuple(map(type, result)), work.boxes, work.subdivisions


@pytest.mark.parametrize('limits', ({}, {'depth': 2}, {'depth': 0}, {'boxes': 9}))
def test_a_box_that_is_split_anyway_needs_no_middle(limits, monkeypatch):
    enclosed, original = [], maps._source_box
    monkeypatch.setattr(maps, '_source_box', lambda *a: enclosed.append(1) or original(*a))
    total = hull.enclosure_is_total
    counts, kinds = [0, 0], set()
    for support, arguments in _fans(random.Random(11), 14):
        outcomes = []
        for k, rule in enumerate((total, lambda surface: False)):
            monkeypatch.setattr(hull, 'enclosure_is_total', rule)
            before, asked = len(enclosed), []
            outcomes.append((*_run(support, arguments, **limits, check=lambda: asked.append(1) and False), len(asked)))
            counts[k] += len(enclosed)-before
        assert outcomes[0] == outcomes[1]
        kinds.add(outcomes[0][1][0])
    assert counts[0] < counts[1] or limits.get('depth') == 0
    assert type in kinds and (Q in kinds or limits)              # refusals, with their reported bound, and accepted cells


@pytest.mark.parametrize('change', ('huge', 'malformed', 'method', 'subclass'))
def test_an_enclosure_that_might_refuse_is_never_left_out(change, monkeypatch):
    item = surface(3)
    assert hull.enclosure_is_total(item) is True
    if change == 'huge':
        object.__setattr__(item, 'controls', tuple(tuple((x, y, z+2e300) for x, y, z in row) for row in item.controls))
    elif change == 'malformed':
        object.__setattr__(item, 'controls', tuple(tuple(p[:2] for p in row) for row in item.controls))
    elif change == 'method':
        monkeypatch.setattr(NurbsSurface, 'knot_patch_hull', lambda *a: None)
    else:
        item = type('Other', (NurbsSurface,), {})(3, 3, item.knots_u, item.knots_v, item.controls)
    assert not hull.enclosure_is_total(item)
