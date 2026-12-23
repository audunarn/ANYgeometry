"""No test module changes mpmath's global working precision, at import or in a test.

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
    mpmath.mp.prec = mpmath.iv.prec = 53
    importlib.import_module(name)
    if (mpmath.mp.prec, mpmath.iv.prec) != (53, 53):
        changed.append(f"{name}: mp {mpmath.mp.prec}, iv {mpmath.iv.prec} bits")
print("\\n".join(changed), end="")
"""


def _environment():
    path = [str(HERE), str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(path)}


def test_importing_a_test_module_leaves_the_precision_alone():
    """The last module collected would decide the precision of every test that relies on it."""
    names = sorted(path.stem for path in HERE.glob("*.py")
                   if path.name != Path(__file__).name and "mpmath" in path.read_text(encoding="utf-8"))
    assert {"ch3_reference", "test_r4_fold_station"} <= set(names)
    run = subprocess.run([sys.executable, "-c", IMPORT_EACH, *names], capture_output=True, text=True,
                         env=_environment(), timeout=300)
    assert run.returncode == 0, run.stderr
    assert run.stdout == ""


LEAKS = """
import mpmath

def test_leaks_mp():
    mpmath.mp.dps = 30

def test_leaks_iv():
    mpmath.iv.prec = 300

def test_scoped():
    with mpmath.workdps(40):
        assert mpmath.mp.dps == 40

def test_later():
    assert (mpmath.mp.prec, mpmath.iv.prec) == (53, 53)
"""


def test_a_test_that_leaves_the_precision_changed_fails_and_the_next_one_is_protected(tmp_path):
    (tmp_path / "test_leaks.py").write_text(LEAKS, encoding="utf-8")
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "conftest", "-p", "no:cacheprovider", "-q", "-rpE",
                          "--rootdir", str(tmp_path), "--basetemp", str(tmp_path / "t"), "test_leaks.py"],
                         capture_output=True, text=True, cwd=tmp_path, env=_environment(), timeout=300)
    assert "4 passed, 2 errors" in run.stdout, run.stdout + run.stderr
    assert "ERROR test_leaks.py::test_leaks_mp" in run.stdout and "ERROR test_leaks.py::test_leaks_iv" in run.stdout
