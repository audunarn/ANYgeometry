"""Reusable neutral geometry fixtures."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

import numpy as np
import pytest

from anygeometry import GeometryModel


# Git for Windows refuses paths near 260 characters unless core.longpaths is set. The release-authority
# fixtures failed from a base directory of 118 characters (pytest-xdist's "popen-gwN" included) and use 124
# more for their longest object path; 80 leaves a margin.
WINDOWS_BASETEMP_LIMIT = 80


def default_basetemp(root, windows, temporary=None):
    """A fresh base directory in the checkout or, for a deep checkout on Windows, in the system's
    temporary directory when that is shorter (conftest's header warns when neither is short enough)."""
    inside = Path(root) / f".pytest_tmp_{uuid4().hex}"
    if not windows or len(str(inside)) <= WINDOWS_BASETEMP_LIMIT:
        return inside
    outside = Path(temporary or tempfile.gettempdir()).resolve() / f"anygeometry-pytest-{uuid4().hex[:8]}"
    return min(inside, outside, key=lambda path: len(str(path)))


def pytest_configure(config):
    if getattr(config.option, "basetemp", None) is None:
        config.option.basetemp = str(default_basetemp(Path(__file__).resolve().parents[1], os.name == "nt"))


def pytest_report_header(config):
    """State what makes the parallel planning tests fail on a Windows machine that is not set up for them."""
    if os.name != "nt":
        return None
    try:
        core = importlib.util.find_spec("anygeometry._planning_native_core") is not None
    except ValueError:                      # a stand-in module without a spec
        core = False
    venv = sys.prefix != sys.base_prefix
    lines = [f"planning native core: {'present' if core else 'NOT BUILT, planning tests will fail'}"]
    if venv:
        lines.append("interpreter: virtual environment, parallel planning tests will fail (worker PID check)")
    base = os.path.abspath(config.option.basetemp)
    long = len(base) > WINDOWS_BASETEMP_LIMIT
    if long:
        lines.append(f"temporary files: {base} is long, git tests may fail (pass a short --basetemp)")
    if not core or venv or long:
        lines.append("setup: docs/testing.md, 'Full suite on a Windows machine'")
    return lines


def _ci_shards():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "tools" / "ci_shards.py"
    spec = importlib.util.spec_from_file_location("anygeometry_ci_shards", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """CI tiers C2: the tests the duration table records as slow get ``@pytest.mark.slow`` before
    ``-m`` deselection, so ``-m slow`` and ``-m "not slow"`` partition the suite."""
    shards = _ci_shards()
    slow = shards.slow_ids(shards.load_table())
    for item in items:
        if item.nodeid in slow:
            item.add_marker(pytest.mark.slow)


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session):
    """CI tiers C3: with ``ANYGEOMETRY_TEST_SHARD=k/N`` keep shard ``k`` of the selected tests
    (duration-balanced, ``tools/ci_shards.py``); ``ANYGEOMETRY_SHARD_REPORT`` records the shard: the ids
    it runs, every selected id and the selected slow ids."""
    import json
    import os
    shard = os.environ.get("ANYGEOMETRY_TEST_SHARD")
    report = os.environ.get("ANYGEOMETRY_SHARD_REPORT")
    if not shard and not report:
        return
    shards = _ci_shards()
    table = shards.load_table()
    selected = [item.nodeid for item in session.items]
    slow = sorted(item.nodeid for item in session.items if item.get_closest_marker("slow"))
    index, count = shards.parse_shard(shard) if shard else (1, 1)
    grouping = shards.grouping_policy(os.environ.get('ANYGEOMETRY_SHARD_GROUPING','node'))
    group_modules=shards.fixture_group_modules(session.items) if grouping=='module' else []
    session.config._anygeometry_shard_group_modules=group_modules
    owner = shards.assign(selected, count, table,grouping=grouping,group_modules=group_modules)
    keep = [item for item in session.items if owner[item.nodeid] == index]
    dropped = [item for item in session.items if owner[item.nodeid] != index]
    if dropped:
        session.config.hook.pytest_deselected(items=dropped)
        session.items[:] = keep
    if report:
        Path(report).write_text(json.dumps({"index": index, "count": count, "selected": sorted(selected),
                                            "ran": [item.nodeid for item in keep], "slow": slow,"grouping":grouping,
                                            "group_modules":group_modules}, indent=0),
                                encoding="utf-8")


@pytest.fixture
def rectangle() -> tuple[GeometryModel, int, tuple[int, ...], tuple[int, ...]]:
    geometry = GeometryModel()
    vertices = tuple(
        geometry.add_points(
            ((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 2.0, 0.0), (0.0, 2.0, 0.0))
        )
    )
    edges = tuple(geometry.add_polyline(vertices, close=True))
    face = geometry.add_face(edges)
    return geometry, face, vertices, edges


@pytest.fixture
def quarter_cylinder() -> tuple[GeometryModel, int, int]:
    geometry = GeometryModel()
    radius = 2.0
    start = geometry.add_point(radius, 0.0, 0.0)
    via = geometry.add_point(radius / np.sqrt(2.0), radius / np.sqrt(2.0), 0.0)
    end = geometry.add_point(0.0, radius, 0.0)
    arc = geometry.add_arc(start, via, end)
    face = geometry.extrude((arc,), (0.0, 0.0, 3.0))[0]
    return geometry, arc, face


@pytest.fixture(autouse=True)
def _isolate_ch3_verify_arithmetic_scope():
    """Test isolation: ``_ch3_verify_math.Arithmetic.__init__`` sets a ContextVar and never resets it, so
    a test that builds one directly would leave an active scope for the rest of the session, which makes
    the planning-threads route decline (fail closed) in every later test. Reset it around each test."""
    from anygeometry.certified_hydrostatics._ch3_verify_math import _active
    token = _active.set(None)
    try:
        yield
    finally:
        _active.reset(token)


def _mpmath_precision():
    """``(mp.prec, iv.prec)``; mpmath's default 53 bits while no test module has imported it."""
    mpmath = sys.modules.get("mpmath")
    return (53, 53) if mpmath is None else (mpmath.mp.prec, mpmath.iv.prec)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    """Test isolation: mpmath's working precision is global, so a module that sets it and does not restore it
    changes the references of every later one. Such a module fails here, on its last test and after its own
    fixtures are torn down, and the later ones are protected. Hold a precision in ``with mpmath.workdps(n):``
    or in a module fixture around one."""
    result = yield
    if nextitem is not None and nextitem.path == item.path:
        return result
    found = _mpmath_precision()
    if found != (53, 53):
        mpmath = sys.modules["mpmath"]
        mpmath.mp.prec = mpmath.iv.prec = 53
        pytest.fail(f"{item.path.name} left mpmath's working precision (mp, iv) at {found} bits, not at 53",
                    pytrace=False)
    return result
