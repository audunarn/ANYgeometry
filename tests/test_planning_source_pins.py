import ast
import hashlib
import importlib.util
from pathlib import Path
import re
import shutil
import sys
import types

import pytest


def _tool():
    path = Path(__file__).resolve().parents[1] / 'tools' / 'planning_source_pins.py'
    spec = importlib.util.spec_from_file_location('planning_source_pins', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_model_caller_source_pins_match_the_checked_out_sources():
    # A drifted pin makes every qualified parallel plan decline to serial; re-pin
    # only after review with: py tools/planning_source_pins.py --repin MODULE
    assert _tool().main([]) == 0


def test_pins_are_hashed_from_this_checkout_never_a_foreign_import(tmp_path, monkeypatch):
    tool = _tool()
    module = 'anygeometry.material_arrangement'
    assert tool._source(module).parent == tool.SRC / 'anygeometry'
    foreign = tmp_path / 'material_arrangement.py'
    foreign.write_text('# another checkout\n', encoding='utf-8')
    stand_in = types.ModuleType(module)
    stand_in.__file__ = str(foreign)
    monkeypatch.setitem(sys.modules, module, stand_in)
    with pytest.raises(SystemExit, match='not this checkout'):
        tool.main([])


@pytest.fixture
def copy(tmp_path):
    """The tool pointed at a private copy of src/."""
    tool = _tool()
    src = tmp_path / 'src'
    shutil.copytree(Path(__file__).resolve().parents[1] / 'src' / 'anygeometry', src / 'anygeometry',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyd'))
    tool.SRC = src
    tool.MANIFEST = src / 'anygeometry' / '_planning_manifest.py'
    # The copy is not what this process imported; the foreign-import guard is tested above.
    tool.sys = types.SimpleNamespace(modules={})
    return tool


def _edit(path, old, new):
    data = path.read_bytes()
    assert old in data
    path.write_bytes(data.replace(old, new, 1))


def _touch(tool, name):
    path = tool.MANIFEST.parent / (name + '.py')
    path.write_bytes(path.read_bytes() + b'# changed\r\n')


def test_an_unused_nested_import_does_not_move_a_pin_to_another_module(copy):
    _edit(copy.MANIFEST, b'    from . import r4_angular_patch, r4_trim_membership\r\n',
          b'    from . import r4_angular_patch, r4_trim_membership\r\n'
          b'    def unused():\r\n        from . import errors as r4_angular_patch\r\n')
    assert copy.main([]) == 0


def test_dormant_rows_added_by_update_are_still_checked(copy, capsys):
    _edit(copy.MANIFEST, b'    registered = {\r\n', b'    registered = {}\r\n    registered.update({\r\n')
    _edit(copy.MANIFEST, b'    }\r\n    row=registered.get', b'    })\r\n    row=registered.get')
    _touch(copy, 'r4_cone_interior')
    assert copy.main([]) == 1
    assert 'anygeometry.r4_cone_interior' in capsys.readouterr().out


@pytest.mark.parametrize('name', ['_planning_document_scope', '_planning_executor', '_planning_stages',
                                  '_planning_qualification', 'errors'])
def test_every_enforced_whole_file_pin_is_checked(copy, capsys, name):
    _touch(copy, name)
    assert copy.main([]) == 1
    out = capsys.readouterr().out
    holder = '_dependencies.py' if name == 'errors' else '_planning_manifest.py'
    assert any(holder in line and f'anygeometry.{name}:' in line for line in out.splitlines())


@pytest.mark.parametrize('line', [
    b"_X = '" + b'a' * 64 + b"'",
    b"_X = ('" + b'a' * 32 + b"' '" + b'a' * 32 + b"')",
    b"# " + b'a' * 64,
    b"_X = '" + b'a' * 64 + b"'  # pin: anygeometry.model",
])
@pytest.mark.parametrize('name', ['_planning_manifest', 'model'])
def test_a_digest_the_tool_cannot_attribute_is_an_error(copy, line, name):
    path = copy.MANIFEST.parent / (name + '.py')
    path.write_bytes(path.read_bytes() + line + b'\r\n')
    with pytest.raises(SystemExit):
        copy.main([])


def test_a_new_digest_in_a_file_without_source_pins_is_an_error(copy):
    path = copy.MANIFEST.parent / '_planning_child.py'
    path.write_bytes(path.read_bytes() + b"_X = '" + b'a' * 64 + b"'\r\n")
    with pytest.raises(SystemExit, match='differ from the 2'):
        copy.main([])


def test_a_manifest_that_is_not_utf8_is_an_error(copy):
    data = copy.MANIFEST.read_bytes()
    copy.MANIFEST.write_bytes(b'# coding: latin-1\r\n# \xe9\r\n' + data)
    with pytest.raises(SystemExit, match='UTF-8'):
        copy.main([])


@pytest.mark.parametrize('opening, closing', [(b"'''", b"'''"), (b"r'", b"'"), (b'"""', b'"""')])
def test_prefixed_and_triple_quoted_pins_are_checked_and_repinned(copy, opening, closing):
    data = copy.MANIFEST.read_bytes()
    digest = re.search(rb"'anygeometry.r3_source_stations': '([0-9a-f]{64})'", data).group(1)
    _edit(copy.MANIFEST, b"'" + digest + b"'", opening + digest + closing)
    before = copy.MANIFEST.read_bytes()
    _touch(copy, 'r3_source_stations')
    assert copy.main([]) == 1
    assert copy.main(['--repin', 'anygeometry.r3_source_stations']) == 0
    after = copy.MANIFEST.read_bytes()
    assert len(after) == len(before) and after != before and opening in after
    assert copy.main([]) == 0


def test_repin_writes_nothing_when_the_check_fails(copy):
    _touch(copy, 'r3_source_stations')
    copy.MANIFEST.write_bytes(copy.MANIFEST.read_bytes() + b"_X = '" + b'a' * 64 + b"'\r\n")
    before = copy.MANIFEST.read_bytes()
    with pytest.raises(SystemExit, match='names no source'):
        copy.main(['--repin', 'anygeometry.r3_source_stations'])
    assert copy.MANIFEST.read_bytes() == before


@pytest.mark.parametrize('module, binder', [
    ('r4_angular_patch', 'r4'), ('r4_trim_membership', 'r4'), ('_planning_document_scope', 'document'),
    ('_planning_executor', 'document'), ('_planning_stages', 'document'),
    ('_planning_qualification', 'document'), ('interior_edges', 'interior'), ('r3_source_stations', 'r3'),
])
def test_a_binder_reads_the_pin_row_named_after_the_module_it_hashes(monkeypatch, module, binder):
    # A pin written beside the code can go stale when the import is re-pointed; the row
    # looked up by owner.__name__ cannot, and it is the row the tool re-pins.
    from anygeometry import _planning_manifest as manifest, interior_edges

    def bind():
        checks, evidence = manifest._RetainedChecks(), manifest._ImmutableEvidence()
        if binder == 'r4':
            manifest._bind_inactive_r4_context(checks, evidence)
        elif binder == 'r3':
            manifest._bind_inactive_r3_context(checks, evidence)
        elif binder == 'document':
            manifest._bind_qualified_document_scope(checks, evidence)
        else:
            assert manifest._bind_serial_interior_entry(interior_edges.bind_interior_edge, checks, evidence)

    bind()
    monkeypatch.setitem(manifest._FILE_SOURCE_PINS, 'anygeometry.' + module, '0' * 64)
    with pytest.raises(manifest.QualificationDecline, match='source'):
        bind()


@pytest.mark.parametrize('padded', [b' ', b'\\n', b'\\x20'])
def test_a_padded_pin_the_runtime_would_reject_is_an_error(copy, padded):
    data = copy.MANIFEST.read_bytes()
    digest = re.search(rb"'anygeometry.r3_source_stations': '([0-9a-f]{64})'", data).group(1)
    _edit(copy.MANIFEST, b"'" + digest + b"'", b"'" + digest + padded + b"'")
    _touch(copy, 'r3_source_stations')
    before = copy.MANIFEST.read_bytes()
    with pytest.raises(SystemExit, match='exactly 64'):
        copy.main(['--repin', 'anygeometry.r3_source_stations'])
    assert copy.MANIFEST.read_bytes() == before


def test_a_dependency_row_copied_over_another_is_an_error(copy):
    # The number of pins is unchanged, but errors.py would no longer be checked.
    path = _dependencies(copy)
    rows = {name: re.search(rb' *\("' + name + rb'","[0-9a-f]{64}"\),', path.read_bytes()).group()
            for name in (rb'tolerance\.py', rb'errors\.py')}
    _edit(path, rows[rb'errors\.py'], rows[rb'tolerance\.py'])
    _touch(copy, 'errors')
    with pytest.raises(SystemExit, match='anygeometry.errors 0 rows, listed 1'):
        copy.main([])


def _dependencies(tool):
    return tool.MANIFEST.parent / 'nurbs_surface_intersection' / '_dependencies.py'


def _errors_digest(tool):
    return re.search(rb'"errors.py","([0-9a-f]{64})"', _dependencies(tool).read_bytes()).group(1)


@pytest.mark.parametrize('written', ['split', 'bytes', 'moved'])
def test_a_dependency_pin_written_another_way_is_an_error(copy, written):
    digest = _errors_digest(copy)
    if written == 'split':
        _edit(_dependencies(copy), b'"' + digest + b'"', b'"' + digest[:32] + b'"+"' + digest[32:] + b'"')
    elif written == 'bytes':
        _edit(_dependencies(copy), b'"' + digest + b'"', b'b"' + digest + b'"')
    else:
        _edit(_dependencies(copy), b'"' + digest + b'"', b'None')
        (_dependencies(copy).parent / 'errors.sha256').write_bytes(digest)
    with pytest.raises(SystemExit):
        copy.main([])


def test_a_dependency_file_name_is_hashed_as_that_file(copy):
    package = copy.MANIFEST.parent / 'errors'
    package.mkdir()
    (package / '__init__.py').write_bytes(b'# not what the dependency check reads\r\n')
    copy.main([])
    assert copy._digest('anygeometry/nurbs_surface_intersection/_dependencies.py',
                        'anygeometry.errors', {}) == _errors_digest(copy).decode()


def test_repin_writes_nothing_when_it_would_drift_another_pin(copy):
    # Pin the manifest from the dependency table in place of errors.py, then re-pin inside the manifest.
    current = hashlib.sha256(copy.MANIFEST.read_bytes().replace(b'\r\n', b'\n')).hexdigest().encode()
    _edit(_dependencies(copy), b'"errors.py","' + _errors_digest(copy), b'"_planning_manifest.py","' + current)
    holder = 'anygeometry/nurbs_surface_intersection/_dependencies.py'
    copy.SOURCE_PINS = dict(copy.SOURCE_PINS, **{
        holder: {'PINS': copy.SOURCE_PINS[holder]['PINS'].replace('errors ', '_planning_manifest ')}})
    _touch(copy, 'r3_source_stations')
    before = copy.MANIFEST.read_bytes()
    with pytest.raises(SystemExit, match='would drift'):
        copy.main(['--repin', 'anygeometry.r3_source_stations'])
    assert copy.MANIFEST.read_bytes() == before


def test_a_replaced_unchecked_digest_is_an_error(copy):
    path = copy.MANIFEST.parent / '_planning_profiles.py'
    data = path.read_bytes()
    digest = re.search(rb'[0-9a-f]{64}', data).group()
    path.write_bytes(data.replace(digest, b'a' * 64))
    with pytest.raises(SystemExit, match='differ from the 9'):
        copy.main([])


@pytest.mark.parametrize('key, into', [
    ('anygeometry', b'_FILE_SOURCE_PINS = {\r\n'),
    ('anygeometry.intersections', b"'constructor': {"),
])
def test_a_row_moved_to_another_pin_table_is_an_error(copy, key, into):
    # The same modules stay pinned, but the table the runtime reads loses its check.
    data = copy.MANIFEST.read_bytes()
    start = b'_MODEL_CALLER_SOURCE_PINS = {' if key == 'anygeometry' else b"_ROLE_MODEL_CALLER_SOURCE_PINS = {'host': {"
    row = re.compile(b"'" + key.encode() + rb"': '[0-9a-f]{64}'(, )?").search(data, data.index(b'\n' + start))
    data = data[:row.start()] + data[row.end():]
    at = data.index(into) + len(into)
    copy.MANIFEST.write_bytes(data[:at] + row.group().rstrip(b', ') + b', ' + data[at:])
    compile(copy.MANIFEST.read_bytes(), 'manifest', 'exec')
    with pytest.raises(SystemExit, match='pin inventory changed'):
        copy.main([])


def test_a_file_name_key_outside_the_dependency_table_is_an_error(copy):
    # The runtime looks the row up by module name, so it would decline.
    _edit(copy.MANIFEST, b"'anygeometry.r3_source_stations': '", b"'r3_source_stations.py': '")
    with pytest.raises(SystemExit, match='wrong kind of key'):
        copy.main([])


def test_a_module_name_key_in_the_dependency_table_is_an_error(copy):
    # The runtime reads the key as a file name beside the package.
    _edit(_dependencies(copy), b'"errors.py"', b'"anygeometry.errors"')
    with pytest.raises(SystemExit, match='wrong kind of key'):
        copy.main([])


@pytest.mark.parametrize('case, message', [
    ('second local dict', 'pin inventory changed'),
    ('repeated role key', 'repeated key'),
    ('table assigned twice', 'written in two places'),
])
def test_a_row_the_runtime_dict_would_not_hold_is_an_error(copy, case, message):
    # The row stays under the same top-level name, but the runtime never reads it.
    data = copy.MANIFEST.read_bytes()
    if case == 'second local dict':
        start = data.index(b"        'anygeometry.member_arrangements': (")
        row = data[start:data.index(b"        'anygeometry.r4_support_events'", start)]
        data = data.replace(row, b'').replace(
            b'    row=registered.get', b'    spare = {\r\n' + row + b'    }\r\n    row=registered.get')
    else:
        role = case == 'repeated role key'
        head = b"{'host': {" if role else b'_FILE_SOURCE_PINS = {\r\n'
        name = b'arrangement_geometry' if role else b'r4_angular_patch'
        at = data.index(head)
        row = re.compile(b"'anygeometry." + name + rb"': '[0-9a-f]{64}',\s*").search(data, at)
        data = data[:row.start()] + data[row.end():]
        if role:
            data = data.replace(head, head + row.group() + b"}, 'host': {", 1)
        else:
            data = data[:at] + b'_FILE_SOURCE_PINS = {' + row.group() + b'}\r\n' + data[at:]
    compile(data, 'manifest', 'exec')
    copy.MANIFEST.write_bytes(data)
    with pytest.raises(SystemExit, match=message):
        copy.main([])


def _source_rows(tool):
    """{table: sorted [(module, digest)]} as the tool reads the source text."""
    rows = {}
    for holder, (_, pins) in tool._scan().items():
        literals = tool._tables(ast.parse((tool.SRC / holder).read_bytes()))
        for (_, _, table, _), (module, match) in zip(sorted(literals, key=lambda row: row[:2]), pins, strict=True):
            rows.setdefault(table, []).append((module, match.group()))
    return {table: sorted(found) for table, found in rows.items()}


def _local_table(function, name, *args):
    """A function-local table, read from the frame as the function returns."""
    seen = []

    def profile(frame, event, _):
        if event == 'return' and frame.f_code is function.__code__:
            seen.append(frame.f_locals[name])

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        function(*args)
    finally:
        sys.setprofile(previous)
    assert len(seen) == 1
    return seen[0]


def test_the_pin_inventory_is_what_the_imported_modules_hold():
    tool = _tool()
    manifest = importlib.import_module('anygeometry._planning_manifest')
    dependencies = importlib.import_module('anygeometry.nurbs_surface_intersection._dependencies')
    for module in (manifest, dependencies):
        assert Path(module.__file__).resolve().is_relative_to(tool.SRC)
    # An unregistered function returns at once, after the table is built.
    registered = _local_table(manifest._bind_dormant_r4_entry, 'registered', _tool, [], [])
    runtime = {
        '_MODEL_CALLER_SOURCE_PINS': manifest._MODEL_CALLER_SOURCE_PINS.items(),
        '_FILE_SOURCE_PINS': manifest._FILE_SOURCE_PINS.items(),
        **{f'_ROLE_MODEL_CALLER_SOURCE_PINS[{role}]': pins.items()
           for role, pins in manifest._ROLE_MODEL_CALLER_SOURCE_PINS.items()},
        '_bind_dormant_r4_entry.registered': [(module, row[0]) for module, row in registered.items()],
        'PINS': [(tool._module(name), digest) for name, digest in dependencies.PINS],
    }
    assert {table: sorted(rows) for table, rows in runtime.items()} == _source_rows(tool)
