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
