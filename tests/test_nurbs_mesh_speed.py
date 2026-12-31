"""Faster proofs of NURBS cells and faster guards of the station query: same values, refusals, charges and noticed changes."""
from contextvars import copy_context
from fractions import Fraction as Q
from math import ceil, isqrt
import random
import sys
import threading
from types import FunctionType

import pytest

import anygeometry.curvilinear_reference_maps as maps
import anygeometry.polynomial_cell_bounds as polynomial
import anygeometry.prepared_material_curvilinear as prepared
from anygeometry import _quad_bound_reuse as reuse, _source_box_hull as hull, surface_capabilities as caps
from anygeometry import GeometryError, _class_metadata
from test_source_box_hull import surface


# --- one bound per quad ------------------------------------------------------------------------------------------

def test_a_finished_patch_calculates_each_quad_bound_once(monkeypatch):
    """The scope of the reuse is the cell proof, not the naming of a failure: four fans, one calculation, three hits."""
    calls, original = {}, reuse.quadratic_quad_bound

    def seen(support, uv, xyz, orientation):
        state = reuse._ACTIVE.get()
        assert state is not None                                # every quad of the proof is asked for inside its scope
        before = state['calculations'], state['hits']
        result = original(support, uv, xyz, orientation)
        calls.setdefault((id(state), uv, xyz), []).append((state['calculations']-before[0], state['hits']-before[1]))
        return result
    monkeypatch.setattr(reuse, 'quadratic_quad_bound', seen)
    from test_prepared_material_curvilinear import test_true_bilinear_source_quads_cover_skew_grid_with_small_error as proof
    proof(.125)
    assert len({key[0] for key in calls}) == 1 and len(calls) > 1
    assert all(steps == [(1, 0), (0, 1), (0, 1), (0, 1)] for steps in calls.values())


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


def test_a_kept_bound_is_the_one_that_was_calculated():
    """Numbers edited in place after the first call: an edited input is not the same input, an edited bound is not reused."""
    support = surface()
    boxes, xyz = _quad(support, UV, 3)
    with reuse.quad_bound_operation() as state:
        first = reuse.quadratic_quad_bound(support, boxes, xyz, 1)
        parts = first.numerator, first.denominator
        first._numerator += 3
        again = reuse.quadratic_quad_bound(support, boxes, xyz, 1)
        assert (again.numerator, again.denominator) == parts
        for name in ('_numerator', '_denominator'):
            setattr(again, name, float(getattr(again, name)))
            again = reuse.quadratic_quad_bound(support, boxes, xyz, 1)
            assert (again.numerator, again.denominator) == parts and type(again.numerator) is type(again.denominator) is int
        assert (state['calculations'], state['hits']) == (1, 3)
        whole = tuple(tuple(_raw(float(x), 1) if x.denominator == 1 else x for x in p) for p in xyz)
        whole = ((_raw(float(whole[0][0].numerator), whole[0][0].denominator), *whole[0][1:]), *whole[1:])
        assert _result(reuse.quadratic_quad_bound, support, boxes, whole, 1) == _result(polynomial.quad_residual_bound, support, boxes, whole, 1)
        assert state['hits'] == 3


def test_a_calculation_that_outlives_its_operation_leaves_nothing_behind(monkeypatch):
    support, original = surface(), polynomial._quad_residual_in_integers
    boxes, xyz = _quad(support, UV, 3)
    started, closed, results = threading.Event(), threading.Event(), []

    def slow(*arguments):
        started.set()
        assert closed.wait(30)
        return original(*arguments)
    slow_row = tuple((o, n, slow, slow.__code__, slow.__defaults__) if n == '_quad_residual_in_integers' else (o, n, f, c, d)
                     for o, n, f, c, d in reuse._FUNCTIONS)
    monkeypatch.setattr(polynomial, '_quad_residual_in_integers', slow)
    monkeypatch.setattr(reuse, '_FUNCTIONS', slow_row)
    with reuse.quad_bound_operation() as state:
        context = copy_context()
        worker = threading.Thread(target=lambda: results.append(context.run(reuse.quadratic_quad_bound, support, boxes, xyz, 1)))
        worker.start()
        assert started.wait(30)
    closed.set()
    worker.join(30)
    assert results == [polynomial.quad_residual_bound(support, boxes, xyz, 1)] and state['entry'] is None


# --- the degree-2 bound in whole numbers -------------------------------------------------------------------------

def _scoped(support, boxes, xyz, orientation):
    with reuse.quad_bound_operation():
        return reuse.quadratic_quad_bound(support, boxes, xyz, orientation)


def _result(call, *arguments):
    try:
        value = call(*arguments)
    except Exception as error:
        return type(error), str(error)
    return type(value), value


@pytest.mark.parametrize('options', ({}, {'degree': 1}, {'cropped': True}, {'cropped': True, 'reversed': True}))
def test_whole_number_bound_is_the_fraction_bound(options, monkeypatch):
    support, rng, kinds, used, original = surface(**options), random.Random(5), set(), [], polynomial._quad_residual_in_integers
    monkeypatch.setattr(polynomial, '_quad_residual_in_integers', lambda *a: used.append(1) or original(*a))
    monkeypatch.setattr(reuse, '_FUNCTIONS', tuple(row for row in reuse._FUNCTIONS if row[1] != '_quad_residual_in_integers'))
    for _ in range(60):
        bits = rng.choice((3, 20, 53))
        x, y = (sorted(Q(rng.getrandbits(bits), 1 << bits) for _ in range(2)) for _ in (0, 1))
        jitter = lambda: Q(rng.randint(-3, 3), 3000)
        uv = [(min(max(a+jitter(), Q(0)), Q(1)), min(max(b+jitter(), Q(0)), Q(1))) for a, b in
              ((x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1]))]
        boxes, xyz = _quad(support, uv, rng.choice((0, 0, 1, 1 << 12, 1 << 22)))
        for orientation in (1, -1, None):
            # without a scope the fraction route is taken, as before
            actual, expected = _scoped(support, boxes, xyz, orientation), polynomial.quad_residual_bound(support, boxes, xyz, orientation)
            assert actual == expected and type(actual) is type(expected)
            kinds.add(type(actual))
            assert len(used) == (actual is not None)            # in whole numbers whenever there is a bound
            used.clear()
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


class _Parts:
    """A number whose parts are not in lowest terms."""
    def __init__(self, *parts):
        self.parts = parts

    def as_integer_ratio(self):
        return self.parts


def _raw(numerator, denominator):
    value = Q(1)
    value._numerator, value._denominator = numerator, denominator
    return value


@pytest.mark.parametrize('case', ('none', 'short fifth', 'plane', 'interval', 'float', 'raw minus', 'raw common', 'raw float', 'parts'))
def test_other_numbers_and_shapes_keep_the_fraction_route(case, monkeypatch):
    support = surface(1)
    boxes, xyz = _quad(support, UV)
    first = {'raw minus': lambda: _raw(0, -1), 'raw common': lambda: _raw(2, 4), 'raw float': lambda: _raw(2., 1),
             'parts': lambda: _Parts(0, -1)}.get(case)
    if first:
        xyz = ((first(), *xyz[0][1:]), *xyz[1:])
    elif case == 'interval':
        boxes = (((boxes[0][0][0], boxes[0][0][1]+Q(1, 10**6)), boxes[0][1]), *boxes[1:])
    elif case == 'float':
        xyz = tuple(tuple(map(float, p)) for p in xyz)          # an ordinary number: exact, and so in whole numbers
    else:
        xyz = {'none': (), 'short fifth': (*xyz, (Q(0),)), 'plane': tuple(p[:2] for p in xyz)}[case]
    used, original = [], polynomial._quad_residual_in_integers
    if case != 'float':
        monkeypatch.setattr(polynomial, '_in_lowest_terms', lambda *a, f=polynomial._in_lowest_terms: used.append(f(*a)) or used[-1])
        monkeypatch.setattr(reuse, '_FUNCTIONS', tuple(row for row in reuse._FUNCTIONS if row[1] != '_in_lowest_terms'))
    assert _result(_scoped, support, boxes, xyz, 1) == _result(polynomial.quad_residual_bound, support, boxes, xyz, 1)
    assert not any(used)


@pytest.mark.parametrize('name', ('isqrt', 'ceil'))
def test_a_replaced_function_is_used_and_not_bypassed(name, monkeypatch):
    """The guard of the reuse selects the original calculation, which asks the live function."""
    support = surface()
    boxes, xyz = _quad(support, UV, 1 << 12)

    def live(*_):
        raise RuntimeError('live '+name)
    import math
    monkeypatch.setattr(math, name, live)
    monkeypatch.setattr(maps, name, live, raising=False)
    expected = _result(polynomial.quad_residual_bound, support, boxes, xyz, 1)
    assert expected == (RuntimeError, 'live '+name)
    assert _result(_scoped, support, boxes, xyz, 1) == expected


# --- the anchor context: the same bindings, read in bulk ---------------------------------------------------------

def _entries_before(cls):
    known, = _class_metadata.class_entries.__defaults__
    return tuple((name, value) for name, value in _class_metadata._NAMESPACE(cls).items()
                 if name in known or not _class_metadata.python_entry(cls, name, value))


def _reader_before():
    """The anchor context as it was read before, binding by binding (ANYgeometry c780322b)."""
    GeometryError, PlaneNurbsCurve, __package__ = prepared.GeometryError, prepared.PlaneNurbsCurve, 'anygeometry'
    from types import FunctionType, ModuleType
    import sys
    # Reject unknown loaded metadata providers before import/from attribute reads.
    names = ('nurbs_domain','nurbs_section_faces','branch_predicates','support_curves',
             'surface_capabilities','material_arrangement','section_chart','trimmed_charts')
    registered = sys.modules
    if type(registered) is not dict or any(
            type(dict.__getitem__(registered,__package__+'.'+name)) is not ModuleType
            for name in names if dict.__contains__(registered,__package__+'.'+name)):
        raise GeometryError('boundary sampling anchor calculator context changed')
    from anygeometry import nurbs_domain, nurbs_section_faces, branch_predicates, support_curves
    from anygeometry import surface_capabilities, material_arrangement, section_chart, trimmed_charts
    owners = (nurbs_domain,nurbs_section_faces,branch_predicates,support_curves,
              surface_capabilities,material_arrangement,section_chart,trimmed_charts)
    if any(type(owner) is not ModuleType for owner in owners):
        raise GeometryError('boundary sampling anchor calculator context changed')
    owner_namespaces = tuple(ModuleType.__getattribute__(owner,'__dict__') for owner in owners)
    if any(type(namespace) is not dict or any(type(name) is not str
            for name in dict.keys(namespace)) for namespace in owner_namespaces):
        raise GeometryError('boundary sampling anchor calculator context changed')
    modules = (nurbs_domain,nurbs_section_faces,branch_predicates,support_curves,surface_capabilities)
    functions = []
    for owner in modules:
        namespace = ModuleType.__getattribute__(owner,'__dict__')
        if type(namespace) is not dict or any(type(name) is not str for name in dict.keys(namespace)):
            raise GeometryError('boundary sampling anchor calculator context changed')
        functions.extend((owner,name,value) for name,value in dict.items(namespace)
                         if type(value) is FunctionType and value.__globals__ is namespace)

    def pin(function):
        # Identity-first pairs retain the old objects without comparing any
        # default/keyword/global payload, including signed-zero tuples.
        if type(function) is not FunctionType:
            raise GeometryError('boundary sampling anchor calculator context changed')
        code,defaults,keywords,namespace = (function.__code__,function.__defaults__,
            function.__kwdefaults__,function.__globals__)
        if ((defaults is not None and type(defaults) is not tuple)
                or (keywords is not None and type(keywords) is not dict)
                or type(namespace) is not dict or any(type(key) is not str for key in code.co_names)):
            raise GeometryError('boundary sampling anchor calculator context changed')
        if keywords is not None and any(type(key) is not str for key in dict.keys(keywords)):
            raise GeometryError('boundary sampling anchor calculator context changed')
        items = (() if keywords is None else tuple((key,id(dict.__getitem__(keywords,key)),
            dict.__getitem__(keywords,key)) for key in sorted(dict.keys(keywords))))
        bindings = tuple((key,id(dict.__getitem__(namespace,key)),dict.__getitem__(namespace,key))
            for key in code.co_names if dict.__contains__(namespace,key))
        return (id(function),function,id(code),code,id(defaults),defaults,
                id(keywords),keywords,items,id(namespace),namespace,bindings)
    classes = (dict.__getitem__(owner_namespaces[5],'MaterialDomain'),
               dict.__getitem__(owner_namespaces[1],'_Chart'),
               dict.__getitem__(owner_namespaces[2],'_Arc'),PlaneNurbsCurve,
               dict.__getitem__(owner_namespaces[6],'SectionChart'),
               dict.__getitem__(owner_namespaces[4],'SurfaceCapabilities'),
               dict.__getitem__(owner_namespaces[4],'JacobianBounds'),
               dict.__getitem__(owner_namespaces[7],'TrimmedSurfaceChart'))
    if any(type(cls) is not type for cls in classes):
        raise GeometryError('boundary sampling anchor calculator context changed')
    # Keep the raw bindings alive and compare identity BEFORE the object.
    # A new descriptor is not invoked, and its __eq__ cannot participate.
    namespaces = []
    for cls in classes:
        namespace = type.__getattribute__(cls,'__dict__')
        if any(type(name) is not str for name in namespace):
            raise GeometryError('boundary sampling anchor calculator context changed')
        namespaces.append((id(cls),cls,tuple((name,id(value),value)
            for name,value in sorted(_entries_before(cls),key=lambda entry: entry[0]))))
    methods = []
    for cls in classes:
        for name,value in type.__getattribute__(cls,'__dict__').items():
            if type(value) in (staticmethod,classmethod):
                value = value.__func__
                if type(value) is not FunctionType:
                    raise GeometryError('boundary sampling anchor calculator context changed')
            elif type(value) is not FunctionType:
                continue
            methods.append((cls,name,value))
    rows = []
    for owner,name,function in (*functions,*methods):
        rows.append((id(owner),owner,name,pin(function)))
    own = (prepared._sampling_anchor_arithmetic,prepared._sampling_anchor_eligible,_reader_as_owned)
    properties = tuple((cls,name,id(value),tuple(None if f is None else
        pin(f)
        for f in (value.fget,value.fset,value.fdel)))
        for cls in classes for name,value in vars(cls).items() if type(value) is property)
    return (tuple(namespaces),tuple(rows),tuple((id(cls),cls) for cls in classes),
            tuple(pin(f) for f in own),properties)


# The reader watched its own names as well, in the module it stood in.
_reader_as_owned = FunctionType(_reader_before.__code__, vars(prepared))


def _held(rows):
    """The functions and classes in such a reading."""
    found, stack = {}, [rows]
    while stack:
        value = stack.pop()
        if type(value) is tuple:
            stack.extend(value)
        elif type(value) is FunctionType or type(value) is type and value.__module__.startswith('anygeometry'):
            found[id(value)] = value
    return list(found.values())


def _watched():
    """Every place such a binding stands in, as ``(label, change, undo)``."""
    held = _held(_reader_before())
    functions = [f for f in held if type(f) is FunctionType and f.__module__.startswith('anygeometry')]
    assert _reader_as_owned in functions
    other = lambda *a, **k: None
    for space in {id(f.__globals__): f.__globals__ for f in functions}.values():
        for name in sorted({key for f in functions if f.__globals__ is space for key in f.__code__.co_names}):
            if name in space:
                yield (f"{space['__name__']}.{name}", lambda s=space, n=name: s.__setitem__(n, other),
                       lambda s=space, n=name, v=space[name]: s.__setitem__(n, v))
            else:                                               # a new name that hides a builtin or an attribute name
                yield (f"{space['__name__']}+{name}", lambda s=space, n=name: s.__setitem__(n, other), lambda s=space, n=name: s.pop(n))
    for f in functions:
        if f is _reader_as_owned:
            continue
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
    for cls in [c for c in held if type(c) is type]:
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
    """A sample of 700 watched places, each changed once: the context tells it exactly when reading one by one does."""
    context, reference = prepared._sampling_anchor_context(), _reader_before()
    assert prepared._sampling_anchor_context() == context and not prepared._sampling_anchor_context() != context
    # the memory of the names and the row of objects are the new code's own, and were not there to be watched before
    noticed, places = 0, [place for place in _watched() if '_ANCHOR_LOOKUPS' not in place[0] and '_SameObjects' not in place[0]
                              and place[0].split('+')[-1] not in ('_entries_before', '_reader_as_owned', 'prepared')]
    assert len(places) > 2000
    for label, change, undo in random.Random(3).sample(places, 700):
        change()
        try:
            actual, expected = _outcome(prepared._sampling_anchor_context, context), _outcome(_reader_before, reference)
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


def _refusal(strict=True):
    """What the guard of the sampling says, warmed: the context it expects is the one of now."""
    expected = prepared._sampling_anchor_context(), _reader_before()

    def ask():
        answers = []
        for read, held in zip((prepared._sampling_anchor_context, _reader_before), expected):
            try:
                answers.append(read() == held)
            except GeometryError:
                answers.append(False)
        assert answers[0] == answers[1] or not strict and not answers[0]
        return not answers[0]
    return ask


@pytest.mark.parametrize('name', ('id', 'sorted', 'tuple', 'GeometryError', 'zip', 'property'))
def test_the_reader_watches_its_own_names_as_before(name, monkeypatch):
    import builtins
    refused = _refusal(strict=name not in ('zip', 'property'))
    assert not refused()
    monkeypatch.setitem(vars(prepared), name, getattr(builtins, name, None))
    assert name in ('zip', 'property') or refused()             # these two the reader has only now


class _EverySecond(tuple):
    """Names of which one shows up in every second reading only."""
    count, now_and_then = 0, '_now_and_then'

    def __iter__(self):
        self.count += 1
        return iter((*tuple.__iter__(self), *(() if self.count % 2 else (self.now_and_then,))))


def test_names_are_checked_and_read_in_two_readings():
    from anygeometry import nurbs_domain
    function, original, space = nurbs_domain.contains_loop, nurbs_domain.contains_loop.__code__, vars(nurbs_domain)
    names = _EverySecond(original.co_names)
    assert names.now_and_then not in space
    function.__code__ = original.replace(co_names=names)
    try:
        refused = _refusal()
        assert not refused()
        space[names.now_and_then] = 1
        assert refused()
    finally:
        function.__code__ = original
        space.pop(names.now_and_then, None)


class _Armed(str):
    """A name that raises when it is compared or hashed for the given time after arming."""
    left = None

    def _count(self):
        if self.left is not None:
            self.left -= 1
            if self.left == 0:
                raise RuntimeError('read again')

    def __hash__(self):
        self._count()
        return str.__hash__(self)

    def __eq__(self, other):
        self._count()
        return str.__eq__(self, other)


@pytest.mark.parametrize('time', (1, 2, 3, 4, 9))
def test_an_unusual_key_is_read_as_often_as_before(time):
    """Never passed where the original reading refuses; the same readings of the key as long as it is there."""
    space, name = vars(prepared), 'world_tolerance'
    assert name not in space
    key = _Armed(name)
    try:
        space[key] = 1
        held = prepared._sampling_anchor_context(), _reader_before()
        results = []
        for read, expected in zip((prepared._sampling_anchor_context, _reader_before), held):
            key.left = time
            results.append(_result(lambda: read() == expected))
            key.left = None
        assert results[0] == results[1]
    finally:
        key.left = None
        for k in list(space):
            if k is key:
                del space[k]


def test_a_replaced_id_does_not_join_the_modules(monkeypatch):
    from anygeometry import branch_predicates
    monkeypatch.setitem(vars(prepared), 'id', lambda _: 0)
    context = prepared._sampling_anchor_context()
    assert prepared._sampling_anchor_context() == context
    monkeypatch.setattr(branch_predicates, 'Fraction', object())
    assert prepared._sampling_anchor_context() != context


class _Names(tuple):
    hidden = ()

    def __iter__(self):
        return iter((*tuple.__iter__(self), *self.hidden))


def test_names_that_can_change_are_read_every_time():
    """A code object accepts a subclass of tuple for its names, and that can answer differently later."""
    from anygeometry import nurbs_domain
    function, original = nurbs_domain.contains_loop, nurbs_domain.contains_loop.__code__
    names = _Names(original.co_names)
    function.__code__ = original.replace(co_names=names)
    try:
        assert type(function.__code__.co_names) is _Names
        context, before = prepared._sampling_anchor_context(), _reader_before()
        assert prepared._sampling_anchor_context() == context
        names.hidden = ('Fraction', 'math', 'GeometryError')
        assert _reader_before() != before and prepared._sampling_anchor_context() != context
    finally:
        function.__code__ = original


def test_no_value_passes_for_a_missing_name():
    """Every object the module holds, put at a watched name that was missing, is a change."""
    from anygeometry import nurbs_domain
    space = vars(nurbs_domain)
    name = next(n for n in nurbs_domain.contains_loop.__code__.co_names if n not in space)
    context, before = prepared._sampling_anchor_context(), _reader_before()
    try:
        for value in (None, *vars(prepared).values()):
            space[name] = value
            assert _reader_before() != before and prepared._sampling_anchor_context() != context
    finally:
        del space[name]
    assert prepared._sampling_anchor_context() == context


def test_the_order_of_a_class_counts_as_before():
    """A method or property taken out and put back stands last: the same context for the last of its kind, else another."""
    cls, moved = prepared.PlaneNurbsCurve, (FunctionType, property, staticmethod, classmethod)
    entries = {n: v for n, v in vars(cls).items() if type(v) in moved}
    context, before, answers = prepared._sampling_anchor_context(), _reader_before(), set()
    for name, value in entries.items():
        try:
            delattr(cls, name)
            setattr(cls, name, value)
            same = _reader_before() == before
            assert (prepared._sampling_anchor_context() == context) is same, name
            answers.add((type(value) is property, same))
        finally:                                                # the original order again
            for n in list(entries)[list(entries).index(name)+1:]:
                delattr(cls, n)
                setattr(cls, n, entries[n])
        assert prepared._sampling_anchor_context() == context
    assert {(True, True), (True, False), (False, False)} <= answers


def test_an_unusual_key_is_asked_the_long_way():
    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            return other == '__annotate_func__' or str.__eq__(self, other)
    cls = type('Odd', (), {Key('z'): None, 'plain': 1})
    assert _class_metadata.class_entries(cls) == _entries_before(cls)


# --- the enclosure of a source box: literals of an unchanged surface are walked once ----------------------------

@pytest.mark.parametrize('options', ({}, {'rational': True}, {'degree': 3, 'multispan': True, 'rational': True}))
def test_literals_are_walked_once_and_again_for_any_other_field(options, monkeypatch):
    item, walked, original = surface(**options), [], hull._canonical_literals
    monkeypatch.setattr(hull, '_canonical_literals', lambda s: walked.append(1) or original(s))
    box = (.25, .5), (.125, .75)
    first = hull.source_enclosure(item, box)
    assert walked == [1] and hull.source_enclosure(item, box) == first and walked == [1]
    changes = dict(controls=tuple(tuple((x+1., y, z) for x, y, z in row) for row in item.controls),
        weights=tuple(tuple(1.+i+j for j in range(len(row))) for i, row in enumerate(item.controls)),
        knots_u=tuple(3.*k for k in item.knots_u), knots_v=tuple(2.*k for k in item.knots_v), u_range=(0., .5), v_range=(.25, 1.))
    for name, value in changes.items():
        original_value = getattr(item, name)
        object.__setattr__(item, name, value)
        try:
            before = len(walked)
            actual, expected = hull.source_enclosure(item, box), caps._nurbs_capabilities(item).enclosure(box)
            assert actual == expected and len(walked) == before+1, name
        finally:
            object.__setattr__(item, name, original_value)
    assert hull.source_enclosure(item, box) == first
    for name in ('degree_u', 'degree_v'):                       # no longer fits the net: refused alike
        original_value = getattr(item, name)
        for value in (original_value+1, 4, True, float(original_value)):
            object.__setattr__(item, name, value)
            try:
                before = len(walked)
                assert _result(hull.source_enclosure, item, box) == _result(lambda: caps.capabilities(item).enclosure(box))
                assert len(walked) == before+1
            finally:
                object.__setattr__(item, name, original_value)


class _Box(tuple):
    """A box that does something when it is read."""
    def __iter__(self):
        self.act()
        return tuple.__iter__(self)


def test_the_net_is_compared_with_the_surface_of_that_moment():
    item, old = surface(1), surface(1)
    box = (.25, .5), (.125, .75)
    hull.source_enclosure(item, box)
    net, moved = caps._nurbs_net(item), tuple(tuple((x*16., y, z) for x, y, z in row) for row in item.controls)

    def act():
        object.__setattr__(item, 'controls', moved)
        caps._NETS[item] = net                                  # the net of before, remembered for the surface of now
    reading = _Box(box)
    reading.act = act
    try:
        actual = hull.source_enclosure(item, reading)
        assert actual == caps.capabilities(item).enclosure(box) != hull.source_enclosure(old, box)
    finally:
        caps._NETS.pop(item, None)


def test_a_surface_that_changes_or_lacks_fields_is_refused_as_before():
    """The original comparison and the original order of the checks, with their errors."""
    item, box = surface(1), ((.25, .5), (.125, .75))
    hull.source_enclosure(item, box)
    reading, controls = _Box(box), item.controls
    reading.act = lambda: object.__setattr__(item, 'controls', tuple(tuple((repr(x), y, z) for x, y, z in row) for row in controls))
    assert _result(hull.source_enclosure, item, reading) == (AttributeError, "'str' object has no attribute 'as_integer_ratio'")
    object.__setattr__(item, 'controls', None)
    object.__delattr__(item, 'knots_u')
    refused = _result(hull.source_enclosure, item, box)
    assert refused[0] is not AttributeError and refused == _result(lambda: caps.capabilities(item).enclosure(box))
    object.__setattr__(item, 'controls', controls)
    assert _result(hull.source_enclosure, item, box)[0] is AttributeError


@pytest.mark.parametrize('rational', (False, True))
def test_a_number_edited_inside_the_remembered_net_is_seen(rational):
    item = surface(rational=rational)
    box = (.25, .5), (.125, .75)
    first, net = hull.source_enclosure(item, box), caps._nurbs_net(item)
    for value in (net[0][0][3], net[1][1][2], net[2][1][0]):
        for name, change in (('_numerator', 1), ('_denominator', 1), ('_numerator', 0.)):
            before = getattr(value, name)
            setattr(value, name, before+change)
            try:
                assert _result(hull.source_enclosure, item, box) == _result(lambda: caps.capabilities(item).enclosure(box))
            finally:
                setattr(value, name, before)
    assert hull.source_enclosure(item, box) == first


def test_the_walk_reads_what_it_holds(monkeypatch):
    """Fields that are changed for the time of the walk only do not vouch for the ones that were read."""
    item, original = surface(), hull._canonical_literals
    good, bad = item.knots_u, (item.knots_u[0]-1., *item.knots_u[1:])
    object.__setattr__(item, 'knots_u', bad)

    def during(fields):
        object.__setattr__(item, 'knots_u', good)
        try:
            return original(fields)
        finally:
            object.__setattr__(item, 'knots_u', bad)
    monkeypatch.setattr(hull, '_canonical_literals', during)
    assert hull._checked_literals(item) is None
    assert hull._checked_literals(item) is None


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
        actual = _result(hull.source_enclosure, item, box)
        assert len(calls) == before+1
        monkeypatch.setitem(caps._NETS, item, other)            # what the general route makes of the same net
        assert actual == _result(lambda: original(item).enclosure(box))
    monkeypatch.setitem(caps._NETS, item, net)
    before = len(calls)
    assert hull.source_enclosure(item, box) == first and len(calls) == before
