"""No test module changes mpmath's global working precision, at import or in its tests.

``test_certified_hydrostatics_ch3_query`` left it at 30 digits, and 8 cases of ``test_r4_fold_station`` that
need 60 then failed when they ran later in the same process.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("mpmath")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

IMPORT_EACH = """
import importlib, sys
import mpmath
changed = []
for name in sys.argv[1:]:
    mpmath.mp.prec = mpmath.iv.prec = 101        # not the default: a module that sets the default is found too
    importlib.import_module(name)
    if (mpmath.mp.prec, mpmath.iv.prec) != (101, 101):
        changed.append(f"{name}: mp {mpmath.mp.prec}, iv {mpmath.iv.prec} bits")
print("\\n".join(changed), end="")
"""


def _environment():
    path = [str(HERE), str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")]
    # the child runs its own tests: no options, plugins or shard of the outer run
    outer = {name: value for name, value in os.environ.items()
             if not name.startswith(("PYTEST_", "ANYGEOMETRY_TEST_SHARD", "ANYGEOMETRY_SHARD_"))}
    return {**outer, "PYTHONPATH": os.pathsep.join(path)}


def test_importing_a_test_module_leaves_the_precision_alone():
    """The last module collected would decide the precision of every test that relies on it."""
    names = sorted(path.stem for path in HERE.glob("*.py")
                   if path.name != Path(__file__).name and "mpmath" in path.read_text(encoding="utf-8"))
    assert {"ch3_reference", "test_r4_fold_station"} <= set(names)
    run = subprocess.run([sys.executable, "-c", IMPORT_EACH, *names], capture_output=True, text=True,
                         env=_environment(), timeout=300)
    assert run.returncode == 0, run.stderr
    assert run.stdout == ""


SETS_MP = """
import mpmath

def test_sets_mp():
    mpmath.mp.dps = 30
"""
SETS_IV_IN_FIXTURE_TEARDOWN = """
import mpmath
import pytest

@pytest.fixture(scope="module", autouse=True)
def _precision():
    with mpmath.workdps(40):
        yield
    mpmath.iv.prec = 300

def test_scoped():
    assert mpmath.mp.dps == 40

def test_still_scoped():
    assert mpmath.mp.dps == 40
"""
DEFAULT = """
import mpmath

def test_default():
    assert (mpmath.mp.prec, mpmath.iv.prec) == (53, 53)
"""


def test_a_module_that_leaves_the_precision_changed_fails_and_the_next_one_is_protected(tmp_path):
    for index, text in enumerate((SETS_MP, DEFAULT, SETS_IV_IN_FIXTURE_TEARDOWN, DEFAULT)):
        (tmp_path / f"test_{index}.py").write_text(text, encoding="utf-8")
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "conftest", "-p", "no:cacheprovider", "-q", "-rE",
                          "--rootdir", str(tmp_path), "--basetemp", str(tmp_path / "t"),
                          *(f"test_{index}.py" for index in range(4))],
                         capture_output=True, text=True, cwd=tmp_path, env=_environment(), timeout=300)
    assert "5 passed, 2 errors" in run.stdout, run.stdout + run.stderr
    assert "ERROR test_0.py::test_sets_mp" in run.stdout and "ERROR test_2.py::test_still_scoped" in run.stdout
