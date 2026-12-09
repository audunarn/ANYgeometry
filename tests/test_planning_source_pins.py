import importlib.util
from pathlib import Path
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
    assert tool._source(module).parent == tool.MANIFEST.parent
    foreign = tmp_path / 'material_arrangement.py'
    foreign.write_text('# another checkout\n', encoding='utf-8')
    stand_in = types.ModuleType(module)
    stand_in.__file__ = str(foreign)
    monkeypatch.setitem(sys.modules, module, stand_in)
    with pytest.raises(SystemExit, match='not this checkout'):
        tool.main([])


def _context_row(tool, raw):
    return [row for row in tool._guards(raw) if row[0] == 'anygeometry.r4_angular_patch']


def test_inline_pins_are_found_by_syntax_not_by_quote_style_or_local_name():
    tool = _tool()
    raw = tool.MANIFEST.read_bytes()
    (module, _, digest), = _context_row(tool, raw)
    # Double quotes: the row is still found (a missed row would report no drift).
    quoted = raw.replace(f"'{digest}'".encode(), f'"{digest}"'.encode(), 1)
    assert [row[2] for row in _context_row(tool, quoted)] == [digest]
    # A local import alias resolves to the imported module, not to the alias text.
    aliased = raw.replace(b'from . import r4_angular_patch, r4_trim_membership',
                          b'from . import r4_angular_patch as r4_oblique_trim, r4_trim_membership', 1)
    aliased = aliased.replace(b"(r4_angular_patch, '_ENABLED'", b"(r4_oblique_trim, '_ENABLED'", 1)
    assert aliased != raw
    assert [row[2] for row in _context_row(tool, aliased)] == [digest]
    assert not [row for row in tool._guards(aliased)
                if row[0] == 'anygeometry.r4_oblique_trim' and row[2] == digest]


def test_an_unparsed_inline_pin_row_is_an_error():
    tool = _tool()
    raw = tool.MANIFEST.read_bytes()
    (_, (start, end), digest), = _context_row(tool, raw)
    broken = raw[:start - 1] + b"'not-a-digest'" + raw[end + 1:]
    with pytest.raises(SystemExit, match='unparsed pin row'):
        tool._guards(broken)
