"""``declare_prepared_sheet``: a temporary sheet that keeps the owner source lineage (L17).

The six controls are the ANYmesher provider reproduction: ruled, Coons and analytic faces, each on an
exact and on a new-epoch owner clone. The exact clones are supported; the epoch clones are refused.
"""
import gc
import json

import numpy as np
import pytest

import anygeometry as g
from anygeometry import GeometryError, GeometryModel, Plane
from anygeometry import prepared_material_source_transfer as transfer
from anygeometry import translational_imprint
from anygeometry.local_field_transport import (
    query_local_field_transport, validate_local_field_transport)


CASES = ('ruled', 'coons', 'analytic')
STALE = 'prepared partition source lineage is stale or changed'


def make(case):
    model = GeometryModel()
    if case == 'analytic':
        points = ((0., 0., 0.), (.5, 0., 0.), (1., .2, 0.))
        v = model.add_points(points)
        edge = model.add_spline(v[0], v[1:-1], v[-1])
        face = model.extrude((edge,), (0., 0., 1.))[0]
        model.set_face_surface(face, g.ExtrudedSurface(g.BezierDirectrix(points), (0., 0., 1.)))
        return model, face
    a, b, c, d = np.array(((0., 0., 0.), (2., 0., 0.), (2., 1., .5), (0., 1., 0.)))
    support = (g.RuledSurface(np.array([a, b]), np.array([d, c])) if case == 'ruled' else
               g.CoonsSurface(bottom=np.array([a, b]), right=np.array([b, c]),
                              top=np.array([d, c]), left=np.array([a, d])))
    v = model.add_points([a, b, c, d])
    face = model.add_face([model.add_line(v[i], v[(i + 1) % 4]) for i in range(4)],
                          corners=(0, 1, 2, 3), surface=support)
    return model, face


def prepared(case='ruled'):
    source, face = make(case)
    return source, g.clone_prepared_geometry(source), face


def transport(source, model):
    regions = g.query_material_surface_regions(model, sorted(model.faces),
        expected_revision=model.revision, source_tensors=True)
    return query_local_field_transport(source, model, regions)


def declare(source, model, faces, **options):
    return g.declare_prepared_sheet(model, faces, source=source, **options)


def fingerprint(model):
    """Every persisted byte (structural records, ids, revision, checksum) and the lineage entry itself."""
    return (json.dumps(g.to_dict(model), sort_keys=True).encode(), model.revision,
            dict(model._next_id), dict(model._next_structural_id),
            id(transfer._LINKS.get(model)), transfer._LINKS.get(model))


def assert_refused_unchanged(source, model, faces, match, **options):
    before = fingerprint(model)
    with pytest.raises(GeometryError, match=match):
        declare(source, model, faces, **options)
    assert fingerprint(model) == before


# ---------------------------------------------------------------- the six controls

@pytest.mark.parametrize('case', CASES)
def test_plain_add_sheet_still_invalidates_exact_clone(case):
    source, model, face = prepared(case)
    assert len(transport(source, model).footprints) == 1
    model.add_sheet([face], name='temporary')
    with pytest.raises(GeometryError, match=STALE):
        transport(source, model)


@pytest.mark.parametrize('case', CASES)
def test_declaration_keeps_source_route_on_exact_clone(case):
    source, model, face = prepared(case)
    route = transfer._LINKS[model][0]
    source_before = fingerprint(source)
    before = g.to_dict(model)
    native = g.native_support_snapshots.capture_native_supports(model)
    sheet = declare(source, model, [face], name='temporary')
    assert type(sheet) is int and model.sheets[sheet].name == 'temporary'
    after = g.to_dict(model)
    changed = {key for key in set(before) | set(after) if before.get(key) != after.get(key)}
    assert changed == {'checksum', 'id_state', 'revision', 'structural'}
    assert g.native_support_snapshots.capture_native_supports(model) == native
    kept = transfer._LINKS[model][0]
    assert kept[0]() is source and kept[1] == route[1] and kept[3:] == route[3:]
    result = transport(source, model)
    validate_local_field_transport(source, model, result)
    assert len(result.footprints) == 1
    assert fingerprint(source) == source_before


@pytest.mark.parametrize('case', CASES)
def test_same_document_as_add_sheet(case):
    source, model, face = prepared(case)
    plain = model.clone(preserve_identity=True)
    expected = plain.add_sheet([face], name='temporary')
    assert declare(source, model, [face], name='temporary') == expected
    assert g.to_dict(model) == g.to_dict(plain)


@pytest.mark.parametrize('case', CASES)
def test_epoch_clone_is_refused(case):
    source, face = make(case)
    model = g.clone_prepared_geometry(source, new_preparation_epoch=True)
    assert_refused_unchanged(source, model, [face], 'exact clone_prepared_geometry')


def test_exact_clone_of_an_epoch_clone_is_refused():
    source, face = make('ruled')
    epoch = g.clone_prepared_geometry(source, new_preparation_epoch=True)
    model = g.clone_prepared_geometry(epoch)
    assert_refused_unchanged(epoch, model, [face], 'exact clone_prepared_geometry')


# ---------------------------------------------------------------- composition

def test_several_declarations_compose():
    source, face = make('ruled')
    v = source.add_points(((5., 0., 0.), (7., 0., 0.), (7., 1., 0.), (5., 1., 0.)))
    other = source.add_face([source.add_line(v[i], v[(i + 1) % 4]) for i in range(4)],
                            corners=(0, 1, 2, 3), surface=Plane((5., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    model = g.clone_prepared_geometry(source)
    first = declare(source, model, [face], name='one')
    part = model.sheets[first].part_id
    second = declare(source, model, [other], name='two', part_id=part)
    assert second != first and len(model.sheets) == 2 and len(model.parts) == 1
    current = transfer._state(model)
    assert transfer._prepared_partition_context(model)[0] == current


def test_receipt_issued_before_the_declaration_stays_stale():
    source, model, face = prepared()
    old = transport(source, model)
    declare(source, model, [face])
    with pytest.raises(GeometryError):
        validate_local_field_transport(source, model, old)


def test_later_owner_split_composes_with_the_declaration():
    import test_closure_source_transfer as closure_tests
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(GeometryModel, 'add_sheet', lambda *a, **k: None)
        source, face, _ = closure_tests.source_fixture()
    assert not source.sheets
    model = g.clone_prepared_geometry(source)
    declare(source, model, [face])
    g.apply_plane_split(model, g.plan_plane_split(model, [face],
        Plane((.6, 0., 0.), (0., 1., 0.), (0., 0., 1.))), policy='imprint')
    regions = g.query_material_surface_regions(model, sorted(model.faces))
    assert len(query_local_field_transport(source, model, regions).footprints) == 2


def _unowned_nurbs_source():
    import test_closure_source_transfer as closure_tests
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(GeometryModel, 'add_sheet', lambda *a, **k: None)
        source, face, _ = closure_tests.source_fixture()
    return source, face


def test_clone_already_split_by_an_owner_is_no_longer_an_exact_clone():
    source, face = _unowned_nurbs_source()
    model = g.clone_prepared_geometry(source)
    g.apply_plane_split(model, g.plan_plane_split(model, [face],
        Plane((.6, 0., 0.), (0., 1., 0.), (0., 0., 1.))), policy='imprint')
    assert transfer._prepared_partition_context(model)[2]          # lineage itself is current
    assert_refused_unchanged(source, model, sorted(model.faces)[:1], 'exact clone_prepared_geometry')


def test_route_registered_later_by_closure_qualification_is_not_a_clone_route():
    source, _ = make('ruled')
    closure = g.extract_model_closure(source, [source.handle('face', 1)], include_features=False)
    origin = closure.working_model
    model = g.clone_prepared_geometry(origin)
    other = g.extract_model_closure(source, [source.handle('face', 1)], include_features=False)
    from dataclasses import replace as _replace
    from anygeometry.identity import EntityHandle
    def rebase(handle):
        return EntityHandle(model.model_id, handle.kind, handle.id)
    other = _replace(other, working_model=model,
                     source_to_work={k: rebase(v) for k, v in other.source_to_work.items()},
                     work_to_source={rebase(k): v for k, v in other.work_to_source.items()})
    issued = transfer._LINKS[model]
    g.qualify_model_closure_source(source, other)
    assert transfer._LINKS[model] is not issued and transfer._LINKS[model][0][0]() is source
    assert_refused_unchanged(source, model, [1], 'exact clone_prepared_geometry')


def test_policy_subclass_is_refused():
    class Watching(g.SheetTopologyPolicy):
        pass

    source, model, face = prepared()
    assert_refused_unchanged(source, model, [face], 'SheetTopologyPolicy', policy=Watching())


def test_name_subclass_is_refused():
    class Name(str):
        pass

    source, model, face = prepared()
    assert_refused_unchanged(source, model, [face], 'name', name=Name('x'))


def test_string_orientations_are_refused_without_being_iterated():
    iterated = []

    class Text(str):
        def __iter__(self):
            iterated.append(True)
            return iter(())

    source, model, face = prepared()
    assert_refused_unchanged(source, model, [face], 'orientations', orientations=Text('x'))
    assert not iterated


def test_interrupt_after_the_commit_point_keeps_sheet_and_lineage_together(monkeypatch):
    from anygeometry import r4_trim_membership
    source, model, face = prepared()
    real = r4_trim_membership.observing_change
    links = transfer._LINKS[model]

    def interrupted():
        # publication has finished once the model is notifying its hooks about the re-pinned state
        if model._notifying_hooks and transfer._LINKS.get(model) is not links:
            raise KeyboardInterrupt
        return real()

    monkeypatch.setattr(r4_trim_membership, 'observing_change', interrupted)
    with pytest.raises(KeyboardInterrupt):
        declare(source, model, [face])
    monkeypatch.undo()
    assert len(model.sheets) == 1
    assert len(transport(source, model).footprints) == 1


def test_edit_made_by_a_change_hook_is_a_later_edit():
    source, model, face = prepared()
    model.add_change_hook(lambda change: source.add_points(((5., 5., 5.),)))
    sheet = declare(source, model, [face])
    assert sheet in model.sheets
    with pytest.raises(GeometryError, match=STALE):
        transport(source, model)


def test_ancestor_route_is_kept_as_well():
    source, middle, face = prepared()
    model = g.clone_prepared_geometry(middle)
    declare(source, model, [face])
    assert len(transport(source, model).footprints) == 1
    assert len(transport(middle, model).footprints) == 1


def test_hooks_see_the_published_sheet_with_current_lineage():
    source, model, face = prepared()
    seen = []
    model.add_change_hook(lambda change: seen.append(
        (len(model.sheets), transfer._LINKS[model][0][2] == transfer._state(model))))
    declare(source, model, [face])
    assert seen == [(1, True)]


# ---------------------------------------------------------------- stale or foreign inputs

def _move_vertex(model, face):
    model.move_point(min(model.vertices), -.25, 0., 0.)


def _split_edge(model, face):
    model.split_edge(model.faces[face].loop[0].edge, .5)


def _change_face(model, face):
    model.set_face_metadata(face, {'edited': True})


def _replace_support(model, face):
    model.set_face_surface(face, None)


def _raw_add_sheet(model, face):
    model.add_sheet([face], name='undeclared')


EDITS = [_move_vertex, _split_edge, _change_face, _replace_support, _raw_add_sheet]


@pytest.mark.parametrize('edit', EDITS)
def test_prepared_model_edited_before_the_call_is_refused(edit):
    source, model, face = prepared()
    revision = model.revision
    edit(model, face)
    assert model.revision > revision
    assert_refused_unchanged(source, model, [face], STALE)


@pytest.mark.parametrize('edit', EDITS)
def test_source_edited_before_the_call_is_refused(edit):
    source, model, face = prepared()
    revision = source.revision
    edit(source, face)
    assert source.revision > revision
    assert_refused_unchanged(source, model, [face], STALE)


def test_foreign_source_with_identical_content_is_refused():
    source, model, face = prepared()
    foreign, _ = make('ruled')
    assert_refused_unchanged(foreign, model, [face], 'owner route from the supplied source')


def test_model_as_its_own_source_is_refused():
    source, model, face = prepared()
    assert_refused_unchanged(model, model, [face], 'owner route from the supplied source')


def test_plain_clone_is_refused():
    source, face = make('ruled')
    assert_refused_unchanged(source, source.clone(), [face], 'exact clone_prepared_geometry')


def test_loaded_model_is_refused():
    source, model, face = prepared()
    loaded = g.from_dict(g.to_dict(model))
    assert_refused_unchanged(source, loaded, [face], 'exact clone_prepared_geometry')


def test_qualified_closure_is_refused():
    source, face = make('ruled')
    closure = g.extract_model_closure(source, [source.handle('face', face)], include_features=False)
    g.qualify_model_closure_source(source, closure)
    model = closure.working_model
    assert_refused_unchanged(source, model, sorted(model.faces), 'exact clone_prepared_geometry')


def test_collected_ancestor_is_refused():
    source, face = make('ruled')
    middle = g.clone_prepared_geometry(source)
    model = g.clone_prepared_geometry(middle)
    del source
    gc.collect()
    assert any(route[0]() is None for route in transfer._LINKS[model])
    assert_refused_unchanged(middle, model, [face], STALE)


@pytest.mark.parametrize('source', [None, object(), 'source'])
def test_non_model_source_is_refused(source):
    _, model, face = prepared()
    assert_refused_unchanged(source, model, [face], 'GeometryModel')


def test_non_model_target_is_refused():
    source, _, face = prepared()
    with pytest.raises(GeometryError, match='GeometryModel'):
        declare(source, object(), [face])


def test_open_transaction_is_refused():
    source, model, face = prepared()
    with model.transaction():
        with pytest.raises(GeometryError, match='idle'):
            declare(source, model, [face])
    assert not model.sheets


def test_call_from_a_change_hook_is_refused():
    source, model, face = prepared()
    errors = []

    def hook(change):
        try:
            declare(source, model, [face])
        except GeometryError as error:
            errors.append(str(error))

    model.add_change_hook(hook)
    model.add_points(((5., 5., 5.),))
    assert len(errors) == 1 and 'idle' in errors[0] and not model.sheets


@pytest.mark.parametrize('faces,options', [
    ([], {}), ([999], {}), ([1, 1], {}), ([1], {'part_id': 999}),
    ([1], {'orientations': (1, 1)}), ([1], {'orientations': (0,)}),
    ([1], {'orientations': 1}), (1, {}), ([1], {'name': None}), ([1], {'policy': object()}),
])
def test_invalid_sheet_arguments_are_refused_without_change(faces, options):
    source, model, face = prepared()
    assert face == 1
    assert_refused_unchanged(source, model, faces, None, **options)


# ---------------------------------------------------------------- edits made during the call

class _EditingFaces:
    """A face selection that runs caller code while the operation reads it."""

    def __init__(self, face, action):
        self.face, self.action = face, action

    def __iter__(self):
        self.action()
        yield self.face


@pytest.mark.parametrize('operand', ('source', 'prepared'))
def test_edit_while_reading_the_arguments_is_refused(operand):
    source, model, face = prepared()
    target = source if operand == 'source' else model
    links = transfer._LINKS[model]
    edited = []

    def edit():
        _move_vertex(target, face)
        edited.append(fingerprint(model))

    with pytest.raises(GeometryError, match='changed during the sheet declaration'):
        declare(source, model, _EditingFaces(face, edit))
    # the caller's own edit stands; the operation added nothing and re-pinned nothing
    assert fingerprint(model) == edited[0] and not model.sheets
    assert transfer._LINKS[model] is links


@pytest.mark.parametrize('operand', ('source', 'prepared'))
def test_edit_during_staging_is_refused(operand, monkeypatch):
    source, model, face = prepared()
    target = source if operand == 'source' else model
    real = GeometryModel.add_sheet
    edited = []

    def add_sheet(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        _move_vertex(target, face)
        edited.append(fingerprint(model))
        return result

    monkeypatch.setattr(GeometryModel, 'add_sheet', add_sheet)
    with pytest.raises(GeometryError, match='changed during the sheet declaration'):
        declare(source, model, [face])
    assert fingerprint(model) == edited[0] and not model.sheets


# ---------------------------------------------------------------- rollback at each failure point

class _Injected(Exception):
    pass


def _fail_staged_add_sheet_after_it_wrote(monkeypatch, source, model, face):
    real = GeometryModel.add_sheet

    def add_sheet(self, *args, **kwargs):
        real(self, *args, **kwargs)
        raise _Injected

    monkeypatch.setattr(GeometryModel, 'add_sheet', add_sheet)
    return _Injected


def _staged_geometry_differs(monkeypatch, source, model, face):
    real = GeometryModel.add_sheet

    def add_sheet(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        _move_vertex(self, face)
        return result

    monkeypatch.setattr(GeometryModel, 'add_sheet', add_sheet)
    return GeometryError


def _staged_native_support_differs(monkeypatch, source, model, face):
    from anygeometry import prepared_sheet_declaration as owner
    real = owner.capture_native_supports
    monkeypatch.setattr(owner, 'capture_native_supports',
                        lambda value: real(value) if value is model else object())
    return GeometryError


def _staged_has_an_extra_member(monkeypatch, source, model, face):
    real = GeometryModel.add_sheet

    def add_sheet(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        self.add_member([self.faces[face].loop[0].edge], name='smuggled')
        return result

    monkeypatch.setattr(GeometryModel, 'add_sheet', add_sheet)
    return GeometryError


def _fail_after_topology_was_replaced(monkeypatch, source, model, face):
    real = GeometryModel.restore_topology

    def restore(self, snapshot):
        real(self, snapshot)
        if self is model:
            assert self.sheets
            raise _Injected

    monkeypatch.setattr(GeometryModel, 'restore_topology', restore)
    return _Injected


def _published_checksum_differs(monkeypatch, source, model, face):
    monkeypatch.setattr(translational_imprint, '_checksum', lambda value: 'different')
    return GeometryError


def _source_changes_during_publication(monkeypatch, source, model, face):
    real = GeometryModel.restore_topology

    def restore(self, snapshot):
        real(self, snapshot)
        if self is model:
            _move_vertex(source, face)

    monkeypatch.setattr(GeometryModel, 'restore_topology', restore)
    return GeometryError


def _lineage_replaced_during_publication(monkeypatch, source, model, face):
    real = GeometryModel.restore_topology
    original = transfer._LINKS[model]

    def restore(self, snapshot):
        real(self, snapshot)
        if self is model:
            transfer._LINKS[model] = tuple(list(original))

    monkeypatch.setattr(GeometryModel, 'restore_topology', restore)
    return GeometryError


def _interrupt_right_after_the_repin(monkeypatch, source, model, face):
    real = type(transfer._LINKS).__setitem__
    armed = [True]

    class Interrupting(type(transfer._LINKS)):
        def __setitem__(self, key, value):
            real(self, key, value)
            if armed[0] and key is model:
                armed[0] = False
                assert value is not original
                raise KeyboardInterrupt

    original = transfer._LINKS[model]
    monkeypatch.setattr(transfer._LINKS, '__class__', Interrupting)
    return KeyboardInterrupt


FAILURES = [
    _fail_staged_add_sheet_after_it_wrote, _staged_geometry_differs, _staged_native_support_differs,
    _staged_has_an_extra_member, _fail_after_topology_was_replaced, _published_checksum_differs,
    _source_changes_during_publication, _lineage_replaced_during_publication,
    _interrupt_right_after_the_repin,
]


@pytest.mark.parametrize('inject', FAILURES)
def test_failure_rolls_back_structure_and_lineage_byte_for_byte(inject):
    source, model, face = prepared()
    notified = []
    model.add_change_hook(notified.append)
    before = fingerprint(model)
    links = transfer._LINKS[model]
    with pytest.MonkeyPatch.context() as patch:
        error = inject(patch, source, model, face)
        with pytest.raises(error):
            declare(source, model, [face], name='temporary')
    assert transfer._LINKS[model] is links
    assert fingerprint(model) == before
    assert not notified and not model.sheets and not model.parts
    assert not model._face_structural_uses.get(face)


def test_model_is_usable_after_a_rolled_back_declaration():
    source, model, face = prepared()
    with pytest.MonkeyPatch.context() as patch:
        _fail_after_topology_was_replaced(patch, source, model, face)
        with pytest.raises(_Injected):
            declare(source, model, [face])
    assert len(transport(source, model).footprints) == 1
    declare(source, model, [face])
    assert len(transport(source, model).footprints) == 1


def test_importing_the_package_does_not_load_the_epoch_registries():
    # Loading preparation_epochs at import time puts its registries in front of the planning worker ledger,
    # which declines them: parallel planning would then fall back to serial.
    import subprocess
    import sys
    code = ('import sys, anygeometry; '
            'print("anygeometry.preparation_epochs" in sys.modules)')
    loaded = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True,
                            check=True, timeout=120).stdout.strip()
    assert loaded == 'False'
