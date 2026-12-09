import importlib.util
from pathlib import Path


def test_model_caller_source_pins_match_the_checked_out_sources():
    # A drifted pin makes every qualified parallel plan decline to serial; re-pin
    # only after review with: PYTHONPATH=src py tools/planning_source_pins.py --repin MODULE
    path = Path(__file__).resolve().parents[1] / 'tools' / 'planning_source_pins.py'
    spec = importlib.util.spec_from_file_location('planning_source_pins', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.main([]) == 0
