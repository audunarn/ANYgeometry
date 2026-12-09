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
    marked = [line for line in copy.MANIFEST.read_text(encoding='utf-8').splitlines()
              if line.endswith('# pin: anygeometry.' + name)]
    holder = '_dependencies.py' if name == 'errors' else '_planning_manifest.py'
    assert holder in out
    for line in marked:
        digest = line.split("'")[-2]
        assert digest[:16] in out


@pytest.mark.parametrize('line', [
    b"_X = '" + b'a' * 64 + b"'",
    b"_X = ('" + b'a' * 32 + b"' '" + b'a' * 32 + b"')",
    b"# " + b'a' * 64,
    b"_X = {'anygeometry.errors': '" + b'a' * 64 + b"'}  # pin: anygeometry.model",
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
    digest = re.search(rb"'([0-9a-f]{64})':  # pin: anygeometry.r3_source_stations", data).group(1)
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


def test_a_pin_comment_cannot_redirect_a_pin(copy):
    _edit(copy.MANIFEST, b'# pin: anygeometry._planning_document_scope', b'# pin: anygeometry._planning_executor')
    before = copy.MANIFEST.read_bytes()
    with pytest.raises(SystemExit, match='comments changed'):
        copy.main(['--repin', 'anygeometry._planning_executor'])
    assert copy.MANIFEST.read_bytes() == before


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
