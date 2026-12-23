"""No test file sets mpmath's global working precision; a precision is held in a scope that restores it.

``test_certified_hydrostatics_ch3_query`` left it at 30 digits, and 8 cases of ``test_r4_fold_station`` that
need 60 then failed when they ran later in the same process. Four modules also set it at import, so the last
one collected decided the precision of all of them.
"""
import ast
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
# Its fixture sets both contexts and restores them after every test (``mpmath.iv`` has no ``workprec``).
RESTORES = {"test_s1_corner_oracle.py"}


def precision_assignments(source):
    """Lines that assign ``prec`` or ``dps`` of something imported from mpmath (decimal contexts are not)."""
    tree = ast.parse(source)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.asname or "mpmath" for alias in node.names if alias.name.split(".")[0] == "mpmath"}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "mpmath":
            names |= {alias.asname or alias.name for alias in node.names}
        elif (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
              and any(isinstance(part, ast.Constant) and part.value == "mpmath" for part in node.value.args)):
            names |= {target.id for target in node.targets if isinstance(target, ast.Name)}      # importorskip
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and node.attr in ("prec", "dps"):
            owner = node.value
            while isinstance(owner, ast.Attribute):
                owner = owner.value
            if isinstance(owner, ast.Name) and owner.id in names:
                lines.append(node.lineno)
    return sorted(lines)


def test_no_test_file_sets_the_global_precision():
    found = {path.relative_to(HERE).as_posix(): lines for path in sorted(HERE.rglob("*.py"))
             if path.name not in RESTORES
             and (lines := precision_assignments(path.read_text(encoding="utf-8-sig")))}
    assert found == {}, "hold the precision in `with mpmath.workdps(n):` or in a fixture around one"


@pytest.mark.parametrize("source,lines", [
    ("import mpmath as mp\nmp.mp.dps = 30", [2]),
    ("import mpmath\ndef f():\n    mpmath.mp.prec += 8", [3]),
    ("from mpmath import iv, mp\niv.prec, mp.prec = 1, 1", [2, 2]),
    ("import pytest\nm = pytest.importorskip('mpmath')\nm.iv.prec = 9", [3]),
    ("import mpmath as mp\nwith mp.workdps(30):\n    x = mp.mp.dps", []),
    ("import mpmath, decimal\nwith decimal.localcontext() as context:\n    context.prec = 60", []),
])
def test_the_scan_finds_mpmath_assignments_only(source, lines):
    assert precision_assignments(source) == lines
