"""R4 module state the planning capture refuses (R4 fold + E4 merge, 2026-12-10).

The planner's ledger requires every module-level ContextVar to be empty (None) while no call is running,
except the switches registered in ``_planning_ledger._UNSET_FALSE_SWITCHES``; a callable capture refuses
any module-level weak store it reaches. The fold branch added ``r4_angular_loop._STATION_ERROR`` (default
0: 14 planning process tests declined), E4 added ``r4_query_trim._MARGIN_CACHE`` (a WeakKeyDictionary
reached from ``qualified_curve_face``), and ``r4_stored_ruling_join._enabled`` (default False) declines a
ledger built after any batch has imported it. Precedent (owner, 2026-11-24, and 5c667b7): change the code
so the state does not exist or is empty when idle, never register it with the ledger.
"""
import contextvars
import importlib
import json
import os
import pathlib
import pkgutil
import subprocess
import sys
import weakref

import anygeometry
from anygeometry import _planning_ledger


def _r4_modules():
    return [importlib.import_module(info.name) for info in pkgutil.iter_modules(anygeometry.__path__, 'anygeometry.')
            if info.name.startswith('anygeometry.r4_')]


def test_r4_context_variables_are_empty_when_idle():
    active = []
    for module in _r4_modules():
        for name, value in vars(module).items():
            if type(value) is not contextvars.ContextVar:
                continue
            path = module.__name__ + '.' + name
            try:
                default = contextvars.Context().run(value.get)
            except LookupError:
                default = None
            if default is not None and path not in _planning_ledger._UNSET_FALSE_SWITCHES:
                active.append((path, default))
    assert active == []


def test_r4_modules_hold_no_module_level_weak_stores():
    weak = (weakref.WeakKeyDictionary, weakref.WeakValueDictionary, weakref.WeakSet)
    stores = [module.__name__ + '.' + name for module in _r4_modules()
              for name, value in vars(module).items() if type(value) in weak]
    assert stores == []


def test_the_planning_ledger_and_the_curve_face_capture_admit_the_r4_modules():
    # Scope: the ledger is built before the capture. A capture first materialises copyreg ``__slotnames__``
    # lists on slots classes, which a later ledger declines for main's classes as well (not R4 state).
    # A fresh interpreter: the ledger census of a long test process sees state other tests left behind.
    src = pathlib.Path(anygeometry.__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if key != 'PYTHONOPTIMIZE'}
    env['PYTHONPATH'] = str(src)
    probe = (
        'import importlib, json, pkgutil\n'
        'import anygeometry\n'
        'from anygeometry import _planning_ledger\n'
        'from anygeometry._planning_manifest import capture_callable_manifest\n'
        'from anygeometry.curved_intersections import qualified_curve_face\n'
        'for info in pkgutil.iter_modules(anygeometry.__path__, "anygeometry."):\n'
        '    if info.name.startswith("anygeometry.r4_"):\n'
        '        importlib.import_module(info.name)\n'
        'ledger = _planning_ledger.loaded_geometry_ledger(trusted_image=True)\n'
        'declined = []\n'
        'for path, row in ledger.rows.items():\n'
        '    if path.startswith("anygeometry.r4_"):\n'
        '        single = object.__new__(_planning_ledger.Ledger)\n'
        '        single.rows = {path: row}\n'
        '        try:\n'
        '            _planning_ledger.Ledger._check_live_state(single, ledger.objects)\n'
        '        except Exception as error:\n'
        '            declined.append(str(error))\n'
        'try:\n'
        '    capture_callable_manifest((qualified_curve_face,))\n'
        '    captured = None\n'
        'except Exception as error:\n'
        '    captured = str(error)\n'
        'print(json.dumps({"declined": declined, "capture": captured}))\n')
    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, env=env,
                            cwd=str(src.parent), timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {'declined': [], 'capture': None}


def test_the_string_annotated_cap_endpoints_still_resolve_their_kind():
    import typing
    from typing import Literal

    from anygeometry.r4_oblique_sections import ObliqueCapEndpoint
    from anygeometry.r4_partial_plate_cap import PlateCapEndpoint

    assert typing.get_type_hints(ObliqueCapEndpoint)['kind'] == Literal["authored_oblique_cap", "authored_oblique_vertex"]
    assert typing.get_type_hints(PlateCapEndpoint)['kind'] == Literal["authored_plate_side"]
