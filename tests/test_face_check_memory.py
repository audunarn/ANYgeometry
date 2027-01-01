"""One plan or apply call with a NURBS face checks a face once (``face_check_memory``), and changes no answer by it."""
from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import fields, replace
from enum import Enum

import pytest

import anygeometry.bounded_nurbs as bounded_nurbs
import anygeometry.face_check_memory as memory_module
from anygeometry import (ConnectionIntent, GeometryError, GeometryModel, IntersectionBatchPolicy, apply_intersections,
                         plan_imprint, plan_intersections, query_intersection)
from anygeometry._budget_provenance import FACE_CHECKS
from anygeometry.curve_parameter_matching import _ACTIVE_WORK, bounded_section_work
from anygeometry.entities import Face, Vertex
from anygeometry.face_check_memory import FaceCheckMemory, caller_says, checking_faces_once
from anygeometry.line_ranges import LineRange
from anygeometry.nurbs import CurveOnSurface, NurbsSurface
from anygeometry.plane_nurbs import CURRENT_WORK
from anygeometry.section_audit import Work
from anygeometry.serialization import to_dict
from anygeometry.surfaces import CoonsSurface, Plane
from test_bounded_nurbs import fixture as closed_cut          # a bowl; the section is one closed curve inside the plate
from test_nurbs_pair_public import model_pair
from test_plate_section_size import fixture as cut, frame_plate, quadratic

POLICY = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
CHECK = GeometryModel._validate_face_geometry


def faces(model):
    return tuple(model.handle('face', f) for f in model.faces)


def certified(model):
    """The faces whose check is remembered."""
    return [f for f in model.faces if memory_module._key(model, f, None) is not None]


def ran(model):
    """A model after plan and apply of a plate that ends inside the shell (small: 0.1 of ship size)."""
    apply_intersections(model, plan_intersections(model, faces(model), policy=POLICY), policy=POLICY)
    return model


@pytest.fixture(scope='module')
def applied_open():
    return ran(cut(quadratic(.1), frame_plate(6.031), .1)[0])


@pytest.fixture(scope='module')
def applied_leaning():
    """The plate leans, so its cut sides are kept as ranges of their old lines (``LineRange``)."""
    return ran(cut(quadratic(.1), frame_plate(6.031, .4), .1)[0])


@pytest.fixture(scope='module')
def applied_closed():
    return ran(closed_cut()[0])


@pytest.fixture
def checks(monkeypatch):
    """Counts the checks that really run, by content of the face and work limits."""
    seen = Counter()

    def check(model, face_id):
        key = memory_module._key(model, face_id, CURRENT_WORK.get())
        if key is not None:
            seen[key] += 1
        return CHECK(model, face_id)
    monkeypatch.setattr(GeometryModel, '_validate_face_geometry', check)
    return seen


# ---------------------------------------------------------------------- one call


@pytest.mark.parametrize('made', (lambda: cut(quadratic(.1), frame_plate(6.031), .1)[0], lambda: closed_cut()[0],
                                  lambda: cut(quadratic(.1), frame_plate(6.031, .4), .1)[0]),
                         ids=('ends inside the shell', 'closed section', 'leaning plate'))
def test_a_call_checks_a_face_once(made, checks):
    model = made()
    checks.clear()
    plan = plan_intersections(model, faces(model), policy=POLICY)
    assert checks and set(checks.values()) == {1}
    checks.clear()
    apply_intersections(model, plan, policy=POLICY)            # a call of its own: nothing is left from the plan
    assert set(checks.values()) == {1} and len(checks) == 1 + len(certified(model))
    checks.clear()
    assert not model.validate_topology() and not model.validate_topology()
    assert set(checks.values()) == {2}                         # outside a call nothing is remembered


def test_the_result_is_the_one_without_the_memory(monkeypatch):
    def document(model):
        """The document with ids of its own replaced by their order of appearance."""
        import json, re
        text, found = json.dumps(to_dict(ran(model)), sort_keys=True, default=str), {}
        text = re.sub(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32,64}',
                      lambda m: str(found.setdefault(m.group(), len(found))), text)
        return text
    made = lambda: cut(quadratic(.1), frame_plate(6.031), .1)[0]
    new = document(made())
    monkeypatch.setattr(memory_module, 'checking_faces_once', lambda *_: nullcontext())
    assert document(made()) == new


# ---------------------------------------------------------------------- the key


def set_vertex(model, face):
    edge = model.edges[model.faces[face].loop[0].edge]
    vertex = model.vertices[edge.start]
    model._vertices[vertex.id] = Vertex(vertex.id, vertex.position + (0., 0., 1e-13))


def set_edge(model, face):
    from anygeometry.support_curves import PlaneNurbsCurve
    edge = next(model.edges[u.edge] for u in model.faces[face].loop
                if type(model.edges[u.edge].curve) is PlaneNurbsCurve)
    low, high = edge.curve.domain
    model._edges[edge.id] = replace(edge, curve=replace(edge.curve, domain=(low, high - 1e-15*(high-low or 1.))))


def set_neighbour(model, face):
    """An edge of the face gets another curve through its other face: the same edge, so this face has changed too."""
    use = next(u for u in model.faces[face].loop if len(model.faces_using_edge(u.edge)) > 1)
    other = next(f for f in model.faces_using_edge(use.edge) if f != face)
    edge = next(u for u in model.faces[other].loop if u.edge == use.edge).edge
    vertex = model.vertices[model.edges[edge].end]
    model._vertices[vertex.id] = Vertex(vertex.id, vertex.position + (1e-13, 0., 0.))


def set_support(model, face):
    face = model.faces[face]
    if type(face.surface) is Plane:
        surface = replace(face.surface, origin=tuple(map(float, face.surface.origin + (0., 0., 1e-13))))
    else:
        rows = [list(row) for row in face.surface.controls]
        rows[0][0] = (*rows[0][0][:2], rows[0][0][2] + 1e-13)
        surface = replace(face.surface, controls=tuple(map(tuple, rows)))
    model._faces[face.id] = replace(face, surface=surface)


def set_loop(model, face):
    face = model.faces[face]
    model._faces[face.id] = replace(face, loop=face.loop[1:] + face.loop[:1])


def set_tolerance(model, _face):
    model._tolerance = replace(model.tolerance, length=model.tolerance.length*(1+1e-12))


@pytest.mark.parametrize('change', (set_vertex, set_edge, set_neighbour, set_support, set_loop, set_tolerance))
def test_a_changed_input_is_checked_again(applied_open, monkeypatch, change):
    asked = []
    monkeypatch.setattr(GeometryModel, '_validate_face_geometry', lambda model, face: asked.append(face) or [])
    tested = set()
    for face in certified(applied_open):
        model = applied_open.clone(preserve_identity=True)
        memory = FaceCheckMemory()
        asked.clear()
        assert memory.problems(model, face) == [] and memory.problems(model, face) == [] and asked == [face]
        try:
            change(model, face)
        except StopIteration:
            continue                                           # no such edge on this face
        tested.add(type(model.faces[face].surface))
        assert memory.problems(model, face) == [] and asked == [face, face]
    assert tested == {Plane, NurbsSurface}


def test_only_plane_and_nurbs_faces_have_a_key(applied_open):
    model = applied_open.clone(preserve_identity=True)
    face = model.faces[certified(model)[0]]
    for surface in (None, CoonsSurface()):
        for loop in (face.loop, ()):
            model._faces[face.id] = replace(face, surface=surface, loop=loop, holes=())
            assert memory_module._key(model, face.id, None) is None


def test_a_changed_range_of_a_line_is_checked_again(applied_leaning):
    model = applied_leaning.clone(preserve_identity=True)
    edge = next(edge for edge in model.edges.values() if type(edge.curve) is LineRange)
    owners = model.faces_using_edge(edge.id)
    old = {face: memory_module._key(model, face, None) for face in owners}
    low, high = edge.curve.domain
    model._edges[edge.id] = replace(edge, curve=replace(edge.curve, domain=(low, high - (high - low)/10**15)))
    new = {face: memory_module._key(model, face, None) for face in owners}
    assert old and None not in old.values() and all(new[face] != old[face] for face in owners)


def test_changed_work_limits_are_checked_again(applied_open, monkeypatch):
    asked = []
    monkeypatch.setattr(GeometryModel, '_validate_face_geometry', lambda model, face: asked.append(face) or [])
    memory, face = FaceCheckMemory(), certified(applied_open)[0]
    newton = Work(10, 5)
    newton.max_newton_iterations = 3
    limits = None, Work(10, 5), Work(11, 5), Work(10, 6), newton
    for count, work in enumerate(limits, 1):
        for _ in range(2):
            token = CURRENT_WORK.set(work)
            try:
                assert memory.problems(applied_open, face) == []
            finally:
                CURRENT_WORK.reset(token)
            assert len(asked) == count
    memory.problems(applied_open, face)
    assert len(asked) == len(limits)


# ---------------------------------------------------------------------- what is not kept


def checked_twice(model, face, monkeypatch, check, work=None):
    """What two checks give, and how many ran."""
    asked, answers, memory = [], [], FaceCheckMemory()
    monkeypatch.setattr(GeometryModel, '_validate_face_geometry', lambda *a: asked.append(1) or check(*a))
    token = CURRENT_WORK.set(work)
    try:
        for _ in range(2):
            try:
                answers.append(memory.problems(model, face))
            except GeometryError as error:
                answers.append(str(error))
    finally:
        CURRENT_WORK.reset(token)
    return answers, len(asked)


def test_a_refused_face_is_not_kept(applied_open, monkeypatch):
    face = certified(applied_open)[0]
    assert checked_twice(applied_open, face, monkeypatch, lambda *_: ['wrong']) == ([['wrong']]*2, 2)


def test_a_cancelled_check_is_not_kept(applied_open, monkeypatch):
    def cancelled(*_):
        raise GeometryError('cancelled')
    face = certified(applied_open)[0]
    assert checked_twice(applied_open, face, monkeypatch, cancelled) == (['cancelled']*2, 2)


def test_a_check_that_was_denied_a_box_is_not_kept(applied_open, monkeypatch):
    work = Work(1, 32)
    check = lambda *_: [] if work.take() else []
    face = certified(applied_open)[0]
    # The last box of the limit is still granted, so the first check is complete and is kept. The limit is passed when a
    # box is denied: from then on nothing is kept and nothing is reused.
    assert checked_twice(applied_open, face, monkeypatch, check, work) == ([[], []], 1)
    assert not work.take() and work.denied
    assert checked_twice(applied_open, face, monkeypatch, check, work) == ([[], []], 2)
    memory, asked = FaceCheckMemory(), []
    monkeypatch.setattr(GeometryModel, '_validate_face_geometry', lambda *_: asked.append(1) or [])
    fresh = Work(1, 32)
    token = CURRENT_WORK.set(fresh)
    try:
        memory.problems(applied_open, face)
        fresh.denied = 1
        memory.problems(applied_open, face)
    finally:
        CURRENT_WORK.reset(token)
    assert len(asked) == 2


def test_a_model_that_changes_during_the_check_is_not_kept(applied_open, monkeypatch):
    model = applied_open.clone(preserve_identity=True)
    face, before, asked = certified(model)[0], dict(model._vertices), []

    def check(model, face):
        asked.append(face)
        if len(asked) == 1:
            set_vertex(model, face)
        return []
    monkeypatch.setattr(GeometryModel, '_validate_face_geometry', check)
    memory = FaceCheckMemory()
    memory.problems(model, face)
    memory.problems(model, face)                               # as it is after the change: not checked yet
    model._vertices.update(before)
    memory.problems(model, face)                               # as it was when the first check began: that did not count
    assert len(asked) == 3


def test_work_that_asks_for_cancellation_always_checks(applied_open, monkeypatch):
    class Asking(Work):
        pass
    face = certified(applied_open)[0]
    assert checked_twice(applied_open, face, monkeypatch, lambda *_: [], Asking())[1] == 2
    token = _ACTIVE_WORK.set(object())
    try:
        assert checked_twice(applied_open, face, monkeypatch, lambda *_: [])[1] == 2
    finally:
        _ACTIVE_WORK.reset(token)


# ---------------------------------------------------------------------- cancellation, callbacks, hooks


def test_cancellation_is_asked_as_often_as_without_the_memory(monkeypatch):
    def questions():
        """How often the caller is asked in plan and apply, and that the memory is hidden while it is."""
        asked = [0]

        def ask():
            assert FACE_CHECKS.get() is None
            asked[0] += 1
            return False
        policy = replace(POLICY, cancellation_check=ask)
        model = closed_cut()[0]
        plan = plan_intersections(model, faces(model), policy=policy)
        planned = asked[0]
        apply_intersections(model, plan, policy=policy)
        return planned, asked[0]-planned
    new = questions()
    with monkeypatch.context() as patch:
        patch.setattr(memory_module, 'checking_faces_once', lambda *_: nullcontext())
        assert questions() == new
    assert min(new) >= 1
    for at in (1, new[0]//2, new[0]):                          # a yes is obeyed, also where all faces are remembered
        asked = [0]

        def cancel():
            asked[0] += 1
            return asked[0] == at
        model = closed_cut()[0]
        before = to_dict(model)
        with pytest.raises(GeometryError, match='bounded intersection planning cancelled'):
            plan_intersections(model, faces(model), policy=replace(POLICY, cancellation_check=cancel))
        assert asked[0] == at and to_dict(model) == before


class Answer:
    """What a cancellation callback may return: its truth test is code of the caller as well."""
    def __init__(self, seen, value=False):
        self.seen, self.value = seen, value

    def __bool__(self):
        self.seen.append(FACE_CHECKS.get())
        return self.value


@pytest.mark.parametrize('made', (lambda: closed_cut()[0], lambda: model_pair()[0]), ids=('plate', 'two NURBS faces'))
def test_no_code_of_the_caller_sees_the_memory(made):
    model, seen, contexts = made(), [], []

    def ask():
        seen.append(FACE_CHECKS.get())
        contexts.append(copy_context())                        # outlives the call
        if len(contexts) in (1, 40):
            assert not model.validate_topology()               # the library, called again
        return Answer(seen)
    policy = replace(POLICY, cancellation_check=ask)
    planned = plan_intersections(model, faces(model), policy=policy)
    asked = len(contexts)
    apply_intersections(model, planned, policy=policy)
    assert len(contexts) > asked > 0 and set(seen) == {None}
    assert all(context.get(FACE_CHECKS) is None for context in contexts)
    model = made()
    with pytest.raises(GeometryError, match='cancelled'):
        plan_intersections(model, faces(model), policy=replace(POLICY, cancellation_check=lambda: Answer(seen, True)))
    assert set(seen) == {None} and FACE_CHECKS.get() is None


def nested(depth):
    value = 'wall'
    for _ in range(depth):
        value = {'tag': value}
    return value


class Label(str, Enum):
    WALL = 'wall'

    @property
    def value(self):
        raise RuntimeError('code of the caller')


@pytest.mark.parametrize('label', (nested(330), Label.WALL), ids=('deep', 'a value that is code of the caller'))
def test_metadata_is_no_part_of_the_key(label):
    """No check reads it, and what it holds is the caller's: main answers for such a model, and so does this."""
    model, wall, plate = closed_cut()
    model.set_face_metadata(wall, {'label': label})
    assert memory_module._key(model, wall, None) is not None
    with pytest.raises(GeometryError, match='bounded intersection planning cancelled'):
        plan_intersections(model, faces(model), policy=replace(POLICY, cancellation_check=lambda: True))


def spied(record, seen):
    """The same record, of a class of the caller: every read of a field is code of the caller."""
    class Spied(type(record)):
        def __getattribute__(self, name):
            seen.append(FACE_CHECKS.get())
            return super().__getattribute__(name)
    made = object.__new__(Spied)
    for field in fields(record):
        object.__setattr__(made, field.name, getattr(record, field.name))
    return made


@pytest.mark.parametrize('kind', ('policy', 'tolerance', 'plane', 'curve'))
def test_a_record_of_a_class_of_the_caller_opens_no_memory(kind):
    seen, model, policy = [], closed_cut()[0], POLICY
    if kind == 'policy':
        policy = spied(policy, seen)
    elif kind == 'tolerance':
        model._tolerance = spied(model.tolerance, seen)
    elif kind == 'plane':
        face = next(face for face in model.faces.values() if type(face.surface) is Plane)
        model._faces[face.id] = replace(face, surface=spied(face.surface, seen))
    else:
        edge = next(edge for edge in model.edges.values() if type(edge.curve) is CurveOnSurface)
        model._edges[edge.id] = replace(edge, curve=spied(edge.curve, seen))
    seen.clear()
    try:                                                        # planned or refused, as without the memory
        apply_intersections(model, plan_intersections(model, faces(model), policy=policy), policy=policy)
    except GeometryError:
        pass
    assert seen and set(seen) == {None}


def test_a_call_inside_a_work_context_of_the_caller_has_no_memory():
    """Its checkpoint runs while a face is checked."""
    class Stop(Exception):
        pass
    contexts = []

    def checkpoint():
        contexts.append(copy_context())
        raise Stop
    model = closed_cut()[0]
    with pytest.raises(Stop), bounded_section_work(max_work=10**6, checkpoint=checkpoint):
        plan_intersections(model, faces(model), policy=POLICY)
    assert contexts and all(context.get(FACE_CHECKS) is None for context in contexts)
    token = CURRENT_WORK.set(Work())
    try:
        with checking_faces_once(model, faces(model)):
            assert FACE_CHECKS.get() is None
    finally:
        CURRENT_WORK.reset(token)


def test_a_saved_context_holds_nothing_after_the_call(checks):
    model = ran(closed_cut()[0])
    with checking_faces_once(model, [model.handle('face', f) for f in certified(model)]):
        checks.clear()
        assert not model.validate_topology() and not model.validate_topology() and set(checks.values()) == {1}
        context = copy_context()
    assert not context.run(model.validate_topology) and set(checks.values()) == {2}


def test_a_call_with_two_nurbs_faces_has_no_memory():
    model = model_pair()[0]
    with checking_faces_once(model, faces(model)):
        assert FACE_CHECKS.get() is None


def test_a_missing_vertex_is_reported_as_without_the_memory():
    """A damaged model: the loops name an edge whose end is gone. The check of an uncut NURBS face does not read it."""
    for kind, stores in (('vertices', '_vertices'), ('edges', '_edges')):
        model, face, _plate = closed_cut()
        edge = model.edges[model.faces[face].loop[0].edge]
        del getattr(model, stores)[edge.start if kind == 'vertices' else edge.id]
        answers = []
        for memory in (None, FaceCheckMemory()):
            token = FACE_CHECKS.set(memory)
            try:
                answers.append(model.validate_topology())
            except Exception as error:                         # what it is without the memory
                answers.append((type(error), str(error)))
            finally:
                FACE_CHECKS.reset(token)
        assert answers[0] and answers[0] == answers[1]


def test_a_source_changed_by_the_callback_is_refused():
    model, _wall, plate = closed_cut()
    asked = [0]

    def change():
        asked[0] += 1
        if asked[0] == 20:
            set_vertex(model, plate)
        return False
    with pytest.raises(GeometryError, match='source or policy changed'):
        plan_intersections(model, faces(model), policy=replace(POLICY, cancellation_check=change))
    assert asked[0] == 20


def test_change_hooks_and_the_code_after_the_call_do_not_see_the_memory():
    model, seen = closed_cut()[0], []
    plan = plan_intersections(model, faces(model), policy=POLICY)
    model.add_change_hook(lambda _change: seen.append(FACE_CHECKS.get()))
    apply_intersections(model, plan, policy=POLICY)
    assert seen == [None] and FACE_CHECKS.get() is None


def test_the_memory_ends_with_a_failed_call(monkeypatch):
    model = closed_cut()[0]

    def fail(*_args, **_kwargs):
        assert FACE_CHECKS.get() is not None
        raise GeometryError('stop')
    monkeypatch.setattr(bounded_nurbs, '_candidate', fail)
    # Not CONNECT: after a refusal there the route for closed cuts plans this model (tests/test_closed_rings_*.py).
    with pytest.raises(GeometryError, match='stop'):
        plan_intersections(model, faces(model), policy=IntersectionBatchPolicy(ConnectionIntent.IMPRINT))
    assert FACE_CHECKS.get() is None


# ---------------------------------------------------------------------- where it is not used


def test_flat_calls_queries_and_imprints_have_no_memory(monkeypatch):
    def opened():
        raise AssertionError('a memory was opened')
    monkeypatch.setattr(memory_module, 'FaceCheckMemory', opened)
    flat = GeometryModel()
    for points in (((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)), ((1, -1, -1), (1, 3, -1), (1, 3, 1), (1, -1, 1))):
        flat.add_plate([flat.add_point(*map(float, p)) for p in points])
    assert len(ran(flat).faces) > 2
    model, wall, plate = closed_cut()
    assert query_intersection(model, ('face', wall), ('face', plate)).classified
    plan_imprint(model, ('face', wall), ('face', plate), policy='imprint')
    with pytest.raises(AssertionError, match='opened'):
        plan_intersections(model, faces(model), policy=POLICY)


def test_the_memory_opens_for_a_nurbs_operand_only():
    model, wall, plate = closed_cut()
    with checking_faces_once(model, [model.handle('face', plate)]):
        assert FACE_CHECKS.get() is None
    with checking_faces_once(model, [model.handle('face', plate), model.handle('face', wall)]):
        assert type(FACE_CHECKS.get()) is FaceCheckMemory
        assert caller_says(lambda: FACE_CHECKS.get() is None)
        assert type(FACE_CHECKS.get()) is FaceCheckMemory
    assert FACE_CHECKS.get() is None


# ---------------------------------------------------------------------- the key holds all that a check reads


class NotedFace:
    """Gives what the key holds of a face, and nothing else."""
    def __init__(self, face):
        self.id, self.loop, self.holes, self.surface = face.id, face.loop, face.holes, face.surface


class Noted(Mapping):
    def __init__(self, entities, notes):
        self.entities, self.notes = entities, notes

    def __getitem__(self, key):
        self.notes.add(key)
        entity = self.entities[key]
        return NotedFace(entity) if type(entity) is Face else entity

    def __iter__(self):
        raise AssertionError('the check of one face looks at all entities')

    def __len__(self):
        return len(self.entities)


@pytest.mark.parametrize('name', ('applied_open', 'applied_closed', 'applied_leaning'))
def test_a_check_reads_only_what_the_key_holds(name, request):
    source, notes, used = request.getfixturevalue(name), {}, set()
    stores = {f'{under}{kind}': kind for under in ('', '_') for kind in ('faces', 'edges', 'vertices')}

    class Watched(GeometryModel):
        def __getattribute__(self, attribute):
            value = super().__getattribute__(attribute)
            if attribute.startswith('__') or not notes:
                return value
            used.add(attribute)
            return Noted(value, notes[stores[attribute]]) if attribute in stores else value
    model = source.clone(preserve_identity=True)
    remembered = certified(model)
    assert len(remembered) == 4 and {bool(model.faces[f].holes) for f in remembered} == {name == 'applied_closed', False}
    assert (name == 'applied_leaning') == any(type(edge.curve) is LineRange for edge in model.edges.values())
    model.__class__ = Watched
    for face in remembered:
        notes.clear()
        edges = {use.edge for loop in (source.faces[face].loop, *source.faces[face].holes) for use in loop}
        ends = {end for edge in edges for end in (source.edges[edge].start, source.edges[edge].end)}
        notes.update(faces=set(), edges=set(), vertices=set())
        assert model._validate_face_geometry(face) == []
        assert notes['faces'] == {face} and notes['edges'] <= edges and notes['vertices'] <= ends
    # reads of the model itself: its entities, its tolerance and helpers that only look up entities or compute
    assert used <= set(stores) | {'_validate_face_geometry', 'tolerance', '_tolerance', 'oriented_start_vertex',
                                  'oriented_end_vertex', 'vertex_position', '_require_edge', '_require_vertex',
                                  '_segments_intersect_2d'}


# ------------------------------------------------------- several plates: the curves beside a cut are certified simple once
def section_edges(model):
    from anygeometry.support_curves import PlaneNurbsCurve
    return sorted({use.edge for face in model.faces.values() if type(face.surface) is Plane for use in face.loop
                   if type(model.edges[use.edge].curve) is PlaneNurbsCurve})


def asked(memory, model, tolerance=1e-9, found=((), ), work=None):
    """How often the certificate runs when two pieces of a plate ask for the same curves."""
    runs, edges = [], section_edges(model)

    def find():
        runs.append(1)
        return (list(found[0]), {edge: [(0., 1.)] for edge in edges}), ['joint']
    token = CURRENT_WORK.set(work)
    try:
        for _ in range(2):
            (loose, spans), refined = memory.simple_sections(model, edges, tolerance, find)
            assert loose == list(found[0]) and spans == {edge: [(0., 1.)] for edge in edges} and refined == ['joint']
            spans[edges[0]].append('changed by the reader')
            refined.append('changed by the reader')
    finally:
        CURRENT_WORK.reset(token)
    return len(runs)


def test_the_curves_beside_a_cut_are_certified_once_for_several_plates_only(applied_open):
    model = applied_open.clone(preserve_identity=True)
    memory = FaceCheckMemory()
    assert asked(memory, model) == 2                             # one plate: every time, as before
    memory._simple = {}
    assert asked(memory, model) == 1 and asked(memory, model) == 0
    assert asked(memory, model, tolerance=2e-9) == 1
    limited = Work(100, 20)
    assert asked(memory, model, work=limited) == 1               # what holds under limits is not used without, nor the other way
    assert asked(memory, model, work=Work(50, 20)) == 0          # the boxes left do not change the result
    assert asked(memory, model, work=Work(100, 21)) == 1
    vertex = model.edges[section_edges(model)[0]].start
    with model.transaction():
        model._put_entity('vertex', replace(model.vertices[vertex], position=model.vertices[vertex].position+1e-12))
    assert asked(memory, model) == 1


def test_curves_that_are_not_certified_simple_are_asked_every_time(applied_open):
    memory = FaceCheckMemory()
    memory._simple = {}
    assert asked(memory, applied_open, found=([1],)) == 2
    denied = Work(100, 20)
    denied.denied = 1
    assert asked(memory, applied_open, work=denied) == 2
    memory.close()
    assert asked(memory, applied_open) == 2


@pytest.mark.parametrize('count', (1, 2))
def test_the_memory_of_curves_opens_for_several_plates(count):
    model = cut(quadratic(.1), frame_plate(6.031), .1)[0]
    if count == 2:
        model.add_plate([model.add_point(x, 5., z) for x, z in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))])
    with checking_faces_once(model, faces(model), POLICY):
        assert (FACE_CHECKS.get()._simple is not None) == (count == 2)
