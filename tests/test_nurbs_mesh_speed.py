"""Faster proofs of NURBS cells and faster guards of the station query: same values, refusals, charges and noticed changes."""
import builtins
import copyreg
from contextvars import copy_context
import dis
from fractions import Fraction as Q
from math import ceil, isqrt
import random
import sys
import threading
import weakref
from types import CodeType, FunctionType, ModuleType

import pytest

import anygeometry.curvilinear_reference_maps as maps
import anygeometry.polynomial_cell_bounds as polynomial
import anygeometry.prepared_material_curvilinear as prepared
from anygeometry import _quad_bound_reuse as reuse, _source_box_hull as hull, surface_capabilities as caps
from anygeometry import GeometryError, _class_metadata
from anygeometry.nurbs import NurbsSurface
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


def test_a_bound_with_other_parts_is_not_made_again_from_them():
    """A sum of zeros and an unreduced number keeps the parts of that number; made again from them it would be reduced."""
    flat = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), ((((0.,)*3,)*2,)*2)[0:2])
    half = _raw(2, 4)
    xyz = ((half, Q(0), Q(0)),)*4
    boxes = tuple(tuple((x, x) for x in p) for p in UV)
    expected = [polynomial.quad_residual_bound(flat, boxes, xyz, 1) for _ in range(2)]
    with reuse.quad_bound_operation():
        actual = [reuse.quadratic_quad_bound(flat, boxes, xyz, 1) for _ in range(2)]
    assert [(x.numerator, x.denominator) for x in actual] == [(x.numerator, x.denominator) for x in expected] == [(2, 4)]*2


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


# --- the anchor guard: the reading is not repeated while nothing it reads has changed ----------------------------

READING = prepared._sampling_anchor_context
LOOK = prepared._new_sampling_arithmetic.__defaults__[0]


def _held(rows):
    """The functions and classes in a reading."""
    found, stack = {}, [rows]
    while stack:
        value = stack.pop()
        if type(value) is tuple:
            stack.extend(value)
        elif type(value) is FunctionType or type(value) is type and value.__module__.startswith('anygeometry'):
            found[id(value)] = value
    return list(found.values())


def _other(*_arguments, **_keywords):
    return None


def _watched():
    """Every place a binding of the reading stands in, as ``(label, change, undo)``."""
    held = _held(READING())
    functions = [f for f in held if type(f) is FunctionType]
    functions += [f for f in vars(_class_metadata).values() if type(f) is FunctionType and f not in functions]
    assert READING in functions
    for space in {id(f.__globals__): f.__globals__ for f in functions}.values():
        for name in sorted({key for f in functions if f.__globals__ is space for key in f.__code__.co_names}):
            if name in space:
                yield (f"{space['__name__']}.{name}", lambda s=space, n=name: s.__setitem__(n, _other),
                       lambda s=space, n=name, v=space[name]: s.__setitem__(n, v))
            else:                                               # a new name that hides a builtin or an attribute name
                yield (f"{space['__name__']}+{name}", lambda s=space, n=name: s.__setitem__(n, _other), lambda s=space, n=name: s.pop(n))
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
                yield (f'{name} {key}', lambda k=keywords, n=key: k.__setitem__(n, _other),
                       lambda k=keywords, n=key, v=keywords[key]: k.__setitem__(n, v))
    for cls in [c for c in held if type(c) is type]:
        yield cls.__name__+' new entry', lambda c=cls: setattr(c, '_added', 1), lambda c=cls: delattr(c, '_added')
        for name, value in list(vars(cls).items()):
            if type(value) in (FunctionType, property, staticmethod, classmethod):
                yield f'{cls.__name__}.{name}', lambda c=cls, n=name: setattr(c, n, _other), lambda c=cls, n=name, v=value: setattr(c, n, v)
                if type(value) is property:                     # another getter in the same object
                    yield (f'{cls.__name__}.{name} fget', lambda v=value: v.__init__(_other, v.fset, v.fdel),
                           lambda v=value, row=(value.fget, value.fset, value.fdel): v.__init__(*row))
                elif type(value) is not FunctionType:
                    yield f'{cls.__name__}.{name} func', lambda v=value: v.__init__(_other), lambda v=value, f=value.__func__: v.__init__(f)
    for name in ('nurbs_domain', 'support_curves', 'trimmed_charts'):
        for space, key in ((sys.modules, 'anygeometry.'+name), (vars(sys.modules['anygeometry']), name)):
            yield 'module '+key, lambda s=space, k=key: s.__setitem__(k, ModuleType(k)), lambda s=space, k=key, v=space[key]: s.__setitem__(k, v)
    for name in ('sorted', 'vars', 'id', 'type'):
        yield ('builtin '+name, lambda s=vars(builtins), n=name: s.__setitem__(n, _other),
               lambda s=vars(builtins), n=name, v=getattr(builtins, name): s.__setitem__(n, v))


def test_every_change_of_what_the_reading_reads_is_seen():
    """All places, each changed once: never a claim that nothing has changed where the reading differs."""
    context, seen = _result(READING), 0
    unchanged, places = LOOK(), list(_watched())
    assert unchanged() is True and len(places) > 2500
    for label, change, undo in places:
        change()
        try:
            said = unchanged()
            assert not said or _result(READING) == context, label               # a place the reading does not ask for
            seen += not said
        finally:
            undo()
        assert unchanged() is True, label
    assert seen > 2000


def test_the_kind_of_a_module_and_the_contents_of_a_cache_count():
    from anygeometry import nurbs_domain, section_chart
    READING()
    unchanged = LOOK()
    nurbs_domain.__class__ = type('Other', (ModuleType,), {})
    try:
        assert not unchanged() and LOOK()() is False
    finally:
        nurbs_domain.__class__ = ModuleType
    assert unchanged()
    cls = section_chart.SectionChart                            # an empty cache is Python's own entry, a filled one is not
    held = vars(cls).get('__annotations_cache__')
    try:
        cache = {}
        type.__setattr__(cls, '__annotations_cache__', cache)
        unchanged = LOOK()
        assert unchanged()
        cache['x'] = 1
        assert not unchanged()
        unchanged = LOOK()
        assert unchanged()
        cache.clear()
        assert not unchanged()
    finally:
        if held is None:
            type.__delattr__(cls, '__annotations_cache__')
        else:
            type.__setattr__(cls, '__annotations_cache__', held)


def test_the_look_asks_for_no_names():
    """A name asked for in a namespace could meet an unusual key there before the reading does."""
    def names(code):
        found = {step.argval for step in dis.get_instructions(code) if step.opname in ('LOAD_GLOBAL', 'LOAD_NAME', 'IMPORT_NAME')}
        return found.union(*(names(c) for c in code.co_consts if type(c) is CodeType))
    READING()
    assert names(LOOK.__code__) == names(LOOK().__code__) == set()


def _never():
    """A look that never finds anything unchanged: the guard then does what it did before there was a look."""
    return lambda: False


def _asked(steps, look, before=lambda: None):
    """What a guard says at every step, with this look before its reading, and how often it read."""
    count, answers, undo = [0], [], [before()]

    def seen(frame, event, _argument):
        count[0] += event == 'call' and frame.f_code is READING.__code__
    try:
        (_access, guard, _close, _pins), cleanup = prepared._new_sampling_arithmetic(look)
        for step in steps:
            undo.append(step())
            sys.setprofile(seen)
            try:
                answer = _result(lambda: guard(anchor=True))
            finally:
                sys.setprofile(None)
            answers.append(answer)
        cleanup()
    finally:
        for back in reversed(undo):
            if back is not None:
                back()
    return answers, count[0]


def _same_answers(*steps, before=lambda: None):
    """The guard with its look and the guard that always reads: the same answers. Returns them and the two counts."""
    READING()
    answers, read = _asked(steps, LOOK, before)
    expected, always = _asked(steps, _never, before)
    assert answers == expected
    return answers, read, always


def _nothing():
    return None


def test_an_unchanged_context_is_read_once():
    answers, read, always = _same_answers(*[_nothing]*5)
    assert answers == [PASSED]*5 and (read, always) == (0, 5)


def _put(space, key, value):
    def step():
        space[key] = value

        def back():
            for held in list(space):
                if held is key or type(held) is type(key) is str and held == key:
                    del space[held]
        return back
    return step


def _replace(owner, name, value):
    def step():
        held = getattr(owner, name)
        setattr(owner, name, value)
        return lambda: setattr(owner, name, held)
    return step


PASSED = type(None), None
REFUSED = GeometryError, 'boundary sampling anchor calculator context changed'


@pytest.mark.parametrize('key', (1, 'issuperset', 'map', '_only_here'))
def test_a_new_name_that_was_not_watched_is_no_change(key):
    """The look sees it and the reading decides; the look goes on from there where all names are ordinary."""
    answers, read, always = _same_answers(_nothing, _put(vars(prepared), key, None), _nothing, _nothing)
    assert answers == [PASSED]*4 and read == (3 if key == 1 else 1) and always == 4


@pytest.mark.parametrize('name', ('id', 'sorted', 'GeometryError'))
def test_a_watched_name_that_hides_or_replaces_is_refused(name):
    assert _same_answers(_nothing, _put(vars(prepared), name, getattr(builtins, name)) if hasattr(builtins, name)
                         else _replace(prepared, name, type('Other', (GeometryError,), {})), _nothing)[0][1][1] == REFUSED[1]


class _Meets(str):
    """A key with the hash of a name that acts when it is compared after arming."""
    act = left = None

    def __new__(cls, text, act):
        self = str.__new__(cls, text)
        self.act = act
        return self

    __hash__ = str.__hash__

    def __eq__(self, other):
        if self.left is not None:
            self.left -= 1
            if self.left == 0:
                self.act()
        return self is other


@pytest.mark.parametrize('name', ('map', 'all', 'id', 'type', 'len', 'world_tolerance', '_look_for', 'look'))
@pytest.mark.parametrize('time', (1, 2, 3))
def test_an_unusual_key_meets_nothing_before_the_reading(name, time):
    """The key puts a changed binding back when it is met. What the reading asks for counts, and nothing else."""
    from anygeometry import branch_predicates
    outcomes = []
    for look in (LOOK, _never):
        held, space = branch_predicates.Fraction, vars(prepared)
        key = _Meets(name, lambda: setattr(branch_predicates, 'Fraction', held))

        def change():
            branch_predicates.Fraction, key.left = object(), time

            def back():
                branch_predicates.Fraction, key.left = held, None
            return back
        outcomes.append(_asked([_put(space, key, None), change, _nothing], look)[0])
    assert outcomes[0] == outcomes[1]


def test_a_type_that_claims_to_be_another_is_refused():
    class Claims(type):
        def __eq__(cls, other):
            return True

        def __hash__(cls):
            return hash(FunctionType)
    fake = Claims('Fake', (), {name: getattr(READING, name) for name in ('__code__', '__defaults__', '__kwdefaults__', '__globals__')})()
    cls = prepared.PlaneNurbsCurve

    def step():
        cls._fake = staticmethod(fake)
        return lambda: delattr(cls, '_fake')
    answers, *_ = _same_answers(_nothing, step, _nothing)
    assert answers == [PASSED, REFUSED, REFUSED]


class _Names(tuple):
    hidden = ()

    def __iter__(self):
        return iter((*tuple.__iter__(self), *self.hidden))


def test_names_of_a_code_that_can_change_are_read_every_time():
    """A code object accepts a subclass of tuple for its names, and that can answer differently later."""
    from anygeometry import nurbs_domain
    function, original = nurbs_domain.contains_loop, nurbs_domain.contains_loop.__code__
    outcomes = []
    for look in (LOOK, _never):
        names = _Names(original.co_names)
        function.__code__ = original.replace(co_names=names)
        try:
            outcomes.append(_asked([_nothing, lambda: setattr(names, 'hidden', ('Fraction', 'math')), _nothing], look)[0])
        finally:
            function.__code__ = original
    assert outcomes[0] == outcomes[1] == [PASSED, REFUSED, REFUSED]


def test_a_class_with_its_entries_in_another_order_is_read_again():
    cls = prepared.PlaneNurbsCurve
    entries = {n: v for n, v in vars(cls).items() if type(v) in (FunctionType, property)}
    for name in [next(n for n, v in entries.items() if type(v) is kind) for kind in (FunctionType, property)]:
        def step():
            delattr(cls, name)
            setattr(cls, name, entries[name])

            def back():                                         # the original order again
                for n in list(entries)[list(entries).index(name)+1:]:
                    delattr(cls, n)
                    setattr(cls, n, entries[n])
            return back
        assert _same_answers(_nothing, step, _nothing)[0] == [PASSED, REFUSED, REFUSED]


def test_a_member_whose_type_compares_with_its_own_code():
    class Flips(type):
        same = False
        __hash__ = type.__hash__

        def __eq__(cls, other):
            return cls.same and other is staticmethod
    from anygeometry import nurbs_section_faces
    kind = Flips('Kind', (), {})

    def member():
        nurbs_section_faces._Chart.extra = kind()

        def back():
            del nurbs_section_faces._Chart.extra
            Flips.same = False
        return back
    answers, *_ = _same_answers(_nothing, lambda: setattr(Flips, 'same', True), before=member)
    assert answers[0] == PASSED and answers[1][0] is AttributeError


@pytest.mark.parametrize('value', ({}, (1, 2), 'ab', [1], property(), staticmethod(len), classmethod(len), _nothing, _nothing.__code__),
                         ids=lambda value: type(value).__name__)
def test_python_lets_no_builtin_object_change_its_type(value):
    """The look asks for the types of such objects once. If a later Python allows this, it must ask again."""
    kind = type(value)
    other = type('Other', (kind,), {'__slots__': ()}) if kind in (dict, tuple, str, list, property, staticmethod, classmethod) else ModuleType
    with pytest.raises(TypeError):
        value.__class__ = other


def test_a_member_that_changes_its_own_type():
    """An object of a class can become one of another class in place."""
    from anygeometry import nurbs_section_faces

    class Claims(type):
        __hash__ = type.__hash__

        def __eq__(cls, other):
            return other is staticmethod
    first, second = type('First', (), {}), Claims('Second', (), {'__func__': None})
    extra = first()
    before = lambda: _put_new(nurbs_section_faces._Chart, 'extra', extra)
    assert _same_answers(_nothing, _replace(extra, '__class__', second), before=before)[0] == [PASSED, REFUSED]


def _put_new(cls, name, value):
    setattr(cls, name, value)
    return lambda: delattr(cls, name)


@pytest.mark.parametrize('case', ('rule', 'reading', 'builtin'))
def test_other_code_is_never_taken_for_the_original(case):
    """Code put in before the start may answer differently later, though nothing the reading reads changes."""
    from anygeometry import nurbs_section_faces
    turned, any_of = [], any
    if case == 'rule':
        original = _class_metadata._NAMESPACE
        put = _put_over(vars(_class_metadata), '_NAMESPACE', lambda cls: {
            name: value for name, value in original(cls).items() if not turned or name != 'extra'})
    elif case == 'reading':
        def reading():
            if turned:
                raise GeometryError(REFUSED[1])
            return READING()
        put = _put_over(vars(prepared), '_sampling_anchor_context', reading)
    else:
        put = _put_over(vars(builtins), 'any', lambda values: any_of(values) or len(turned) > 0)

    def before():
        undo = [put(), _put_new(nurbs_section_faces._Chart, 'extra', 1)]
        return lambda: [back() for back in undo]
    assert _same_answers(_nothing, lambda: turned.append(1) or turned.clear, before=before)[0] == [PASSED, REFUSED]


def test_names_kept_by_copyreg_are_no_reason_to_read():
    """An object that is copied leaves ``__slotnames__`` on its class: usual where a model is meshed."""
    from anygeometry import surface_capabilities
    cls = surface_capabilities.JacobianBounds
    held = vars(cls).get('__slotnames__')
    listed = copyreg._slotnames(cls)
    try:
        assert vars(cls)['__slotnames__'] is listed
        answers, read, _ = _same_answers(_nothing, _nothing)
        assert answers == [PASSED]*2 and read == 0
        assert _same_answers(_nothing, lambda: listed.append('other') or listed.pop)[0] == [PASSED, REFUSED]
    finally:
        if held is None:
            type.__delattr__(cls, '__slotnames__')


def test_the_look_keeps_nothing_alive_that_is_not_read():
    """A value of a module that the reading does not ask for goes when its name goes, also during a sampling."""
    from anygeometry import branch_predicates

    class Kept:
        pass
    gone = []
    for look in (LOOK, _never):
        value = Kept()
        watcher, space = weakref.ref(value, lambda _: gone.append(1)), vars(branch_predicates)
        space['_kept'] = value
        del value
        (_access, guard, _close, _pins), cleanup = prepared._new_sampling_arithmetic(look)
        guard(anchor=True)
        del space['_kept']
        assert len(gone) == (1 if look is LOOK else 2) and watcher() is None
        guard(anchor=True)
        cleanup()


def test_a_hook_on_the_specification_of_a_module_is_not_met(monkeypatch):
    from importlib.machinery import ModuleSpec

    def hook(self, name):
        if name == '__dict__':
            raise RuntimeError('met')
        return object.__getattribute__(self, name)
    monkeypatch.setattr(ModuleSpec, '__getattribute__', hook, raising=False)
    assert _same_answers(_nothing)[0] == [PASSED]


def test_a_look_is_kept_only_after_a_guard_that_passed():
    """The first refusal is for the arithmetic; the second one is what the reading says then."""
    count, accepted = [], READING()

    def reading():
        count.append(1)
        if len(count) > 1:
            raise GeometryError(REFUSED[1])
        return accepted

    def change():
        count.clear()
        undo = [_put_over(vars(prepared), '_sampling_anchor_context', reading)(), _put_over(vars(prepared), '_sampling_arithmetic_context', lambda: None)()]
        return lambda: [back() for back in undo]
    answers = _same_answers(_nothing, change, _nothing)[0]
    assert answers[1] == (GeometryError, 'boundary sampling operation arithmetic context changed') and answers[2] == REFUSED


@pytest.mark.parametrize('case', ('types', 'package', 'import'))
def test_an_import_that_finds_something_else(case):
    """Stand-ins that are there from the start and change their contents later."""
    import types
    from anygeometry import branch_predicates, nurbs_domain
    stand_in = ModuleType(case)
    if case == 'types':
        vars(stand_in).update(vars(types))
        before, later = _put_over(sys.modules, 'types', stand_in), _replace(stand_in, 'ModuleType', FunctionType)
    elif case == 'package':
        package = sys.modules['anygeometry']
        vars(stand_in).update(vars(package))
        extra = {'other'+key[11:]: module for key, module in list(sys.modules.items()) if key.startswith('anygeometry.')}

        def before():
            sys.modules.update(extra, other=stand_in)
            prepared.__package__, held = 'other', prepared.__package__

            def back():
                prepared.__package__ = held
                for key in (*extra, 'other'):
                    del sys.modules[key]
            return back
        later = _replace(stand_in, 'branch_predicates', nurbs_domain)
    else:
        real, turned = builtins.__import__, []

        def wrapper(name, *arguments, **options):
            found = real(name, *arguments, **options)
            if turned and name == 'types':
                return stand_in
            return found
        stand_in.FunctionType, stand_in.ModuleType = FunctionType, FunctionType
        before, later = _put_over(vars(builtins), '__import__', wrapper), lambda: turned.append(1) or turned.clear
    answers, *_ = _same_answers(_nothing, later, before=before)
    assert answers[0] == PASSED and answers[1][0] is (KeyError if case == 'package' else GeometryError)
    assert branch_predicates is sys.modules['anygeometry.branch_predicates']


def _put_over(space, key, value):
    def step():
        held = space[key]
        space[key] = value
        return lambda: space.__setitem__(key, held)
    return step


def test_other_rules_for_the_entries_of_python():
    """A rule that hides an entry, and a rule whose default is a set that changes."""
    from anygeometry import nurbs_section_faces
    cls, original = nurbs_section_faces._Chart, _class_metadata.python_entry

    def member():
        cls.extra = 1
        return lambda: delattr(cls, 'extra')
    hides = _put_over(vars(_class_metadata), 'python_entry', lambda c, name, value: name == 'extra' or original(c, name, value))
    assert _same_answers(_nothing, hides, _nothing, before=member)[0] == [PASSED, REFUSED, REFUSED]
    known = set()

    def rule():
        rules, type_set = _class_metadata.class_entries, type.__setattr__
        held, rules.__defaults__ = rules.__defaults__, (known,)
        type_set(cls, '__annotations_cache__', {})

        def back():
            rules.__defaults__ = held
            type.__delattr__(cls, '__annotations_cache__')
            known.clear()
        return back
    if '__annotations_cache__' not in vars(cls):
        assert _same_answers(_nothing, lambda: known.add('__annotations_cache__'), before=rule)[0] == [PASSED, REFUSED]


@pytest.mark.parametrize('time', range(1, 8))
def test_an_unusual_key_among_the_slots_of_a_class(time):
    """``copyreg`` keeps names on a class that are compared with those of its bases, one by one."""
    from anygeometry import nurbs_section_faces
    outcomes = []
    for look in (LOOK, _never):
        def act():
            raise RuntimeError('met')
        key = _Meets('__slots__', act)
        base = type('Base', (), {key: ()})
        original = nurbs_section_faces._Chart
        entries = {name: value for name, value in vars(original).items() if name not in ('__dict__', '__weakref__')}
        before = _put_over(vars(nurbs_section_faces), '_Chart',
                           type('_Chart', (base,), {**entries, '__slotnames__': []}))

        def change():
            key.left = time
            return _put(vars(prepared), '_only_here', base)()
        outcomes.append(_asked([_nothing, change, _nothing, _nothing], look, before)[0])
    assert outcomes[0] == outcomes[1] and PASSED in outcomes[1]


def test_making_a_guard_asks_for_no_new_name():
    """An unusual key that stands before the look's own name in the module."""
    def refuse():
        raise RuntimeError('met')
    key, space = _Meets('_look_for', refuse), vars(prepared)

    def before():
        rest = dict(space)
        space.pop('_look_for')
        space[key] = None
        space['_look_for'] = rest['_look_for']
        key.left = 1

        def back():
            key.left = None
            for held in list(space):
                if held is key:
                    del space[held]
        return back
    assert _same_answers(_nothing, before=before)[0] == [PASSED]


def test_the_look_is_given_up_where_something_changes_at_every_step():
    looks = []

    def look():
        looks.append(1)
        return LOOK()
    changes = [_put(vars(prepared), f'_only_{k}', None) for k in range(30)]
    answers, read = _asked(changes, look)
    assert answers == [PASSED]*30 and read == 30 and len(looks) == 8


def test_nothing_is_kept_alive_after_the_end():
    class Kept:
        pass
    value, gone = Kept(), []
    watcher, space = weakref.ref(value, lambda _: gone.append(1)), vars(prepared)
    space['_kept'] = value
    (_access, guard, _close, _pins), cleanup = prepared._new_sampling_arithmetic()
    guard(anchor=True)
    cleanup()
    del space['_kept'], value
    assert gone and watcher() is None and guard


def test_the_helpers_of_a_shortcut_are_not_guarded(monkeypatch):
    """No new refusal where such a function is replaced: decided by the owner (312)."""
    prepared._cell_reference_calculator_context()
    expected, original = prepared._cell_reference_calculator_context(), hull._is_net_of
    monkeypatch.setattr(hull, '_is_net_of', lambda *arguments: original(*arguments))
    assert prepared._cell_reference_calculator_context() == expected


# --- the enclosure of a source box: literals of an unchanged surface are walked once ----------------------------

@pytest.mark.parametrize('options', ({}, {'rational': True}, {'degree': 3, 'multispan': True, 'rational': True}))
def test_literals_are_walked_once_and_again_for_any_other_field(options, monkeypatch):
    item, walked, original = surface(**options), [], hull._canonical_literals
    monkeypatch.setattr(hull, '_canonical_literals', lambda s: walked.append(1) or original(s))
    box = (.25, .5), (.125, .75)
    first = hull.source_enclosure(item, box)
    assert walked == [1, 1] and hull.source_enclosure(item, box) == first and walked == [1, 1]     # the second on the held objects
    changes = dict(controls=tuple(tuple((x+1., y, z) for x, y, z in row) for row in item.controls),
        weights=tuple(tuple(1.+i+j for j in range(len(row))) for i, row in enumerate(item.controls)),
        knots_u=tuple(3.*k for k in item.knots_u), knots_v=tuple(2.*k for k in item.knots_v), u_range=(0., .5), v_range=(.25, 1.))
    for name, value in changes.items():
        original_value = getattr(item, name)
        object.__setattr__(item, name, value)
        try:
            before = len(walked)
            actual, expected = hull.source_enclosure(item, box), caps._nurbs_capabilities(item).enclosure(box)
            assert actual == expected and len(walked) == before+2, name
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


def test_the_first_refusal_after_the_box_is_that_of_the_net():
    """What the box changed is not checked again by the comparison: the numbers of the net are asked first, as before."""
    caps._NETS.clear()                                          # no equal surface of another test
    item, box = surface(rational=True), ((.25, .5), (.125, .75))
    hull.source_enclosure(item, box)
    number = caps._nurbs_net(item)[0][0][0]
    held, knots, weights, reading = number._numerator, item.knots_u, item.weights, _Box(box)

    class Weight(float):                                        # hashed with the surface, by the look for its net
        def __hash__(self):
            object.__setattr__(item, 'weights', weights)
            object.__delattr__(item, 'knots_u')
            return hash(weights[0][0])
    reading.act = lambda: object.__setattr__(item, 'weights', ((Weight(weights[0][0]), *weights[0][1:]), *weights[1:]))
    del number._numerator
    try:
        refused = _result(hull.source_enclosure, item, reading)
        assert refused[0] is AttributeError and '_numerator' in refused[1]
    finally:
        number._numerator = held
        object.__setattr__(item, 'knots_u', knots)
        object.__setattr__(item, 'weights', weights)


def test_a_hook_put_in_by_the_box_is_not_met_before_the_net():
    """As above, with a descriptor for a field the comparison of the net does not ask for."""
    caps._NETS.clear()
    item, box = surface(rational=True), ((.25, .5), (.125, .75))
    hull.source_enclosure(item, box)
    number, weights, reading = caps._nurbs_net(item)[0][0][0], item.weights, _Box(box)
    held, cls = number._numerator, type(item)
    slot = vars(cls)['knots_u']

    class Weight(float):
        def __hash__(self):
            object.__setattr__(item, 'weights', weights)
            cls.knots_u = property(lambda self: 1/0)
            return hash(weights[0][0])
    reading.act = lambda: object.__setattr__(item, 'weights', ((Weight(weights[0][0]), *weights[0][1:]), *weights[1:]))
    del number._numerator
    try:
        refused = _result(hull.source_enclosure, item, reading)
        assert refused[0] is AttributeError and '_numerator' in refused[1]
    finally:
        number._numerator = held
        cls.knots_u = slot
        object.__setattr__(item, 'weights', weights)


def test_a_row_of_an_unusual_type_is_no_error():
    class Unhashable(type):
        __hash__ = None
    row = Unhashable('Row', (tuple,), {})
    item, box = surface(), ((.25, .5), (.125, .75))
    first, net = hull.source_enclosure(item, box), caps._nurbs_net(item)
    held = caps._NETS[item]
    caps._NETS[item] = (row(net[0]), *net[1:])
    try:
        assert hull.source_enclosure(item, box) == first
    finally:
        caps._NETS[item] = held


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
    assert hull._remember_parts(item) is None and hull._known_parts(item) is None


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
