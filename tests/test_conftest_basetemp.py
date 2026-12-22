"""The default pytest base directory stays short enough for Git for Windows."""
import importlib.util
from pathlib import Path

# By path: the tests have several conftest modules.
_SPEC = importlib.util.spec_from_file_location("anygeometry_tests_conftest", Path(__file__).with_name("conftest.py"))
_CONFTEST = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CONFTEST)
WINDOWS_BASETEMP_LIMIT, default_basetemp = _CONFTEST.WINDOWS_BASETEMP_LIMIT, _CONFTEST.default_basetemp


def test_short_checkout_keeps_its_own_base_directory():
    root = Path("C:/work/ANYgeometry")
    for windows in (True, False):
        chosen = default_basetemp(root, windows)
        assert chosen.parent == root and chosen.name.startswith(".pytest_tmp_")


def test_deep_windows_checkout_uses_the_system_temporary_directory(tmp_path):
    root = Path("C:/" + "deep/" * 14 + "ANYgeometry")
    system = Path(tmp_path.anchor) / "t"
    chosen = default_basetemp(root, True, system)
    assert chosen.parent == system.resolve()
    assert default_basetemp(root, True, system) != chosen
    assert len(str(root / (".pytest_tmp_" + "0" * 32))) > WINDOWS_BASETEMP_LIMIT


def test_a_longer_system_directory_is_not_used():
    root = Path("C:/" + "deep/" * 14 + "ANYgeometry")
    assert default_basetemp(root, True, Path("C:/" + "deeper/" * 20)).parent == root


def test_deep_checkout_elsewhere_is_unchanged():
    root = Path("/" + "deep/" * 14 + "ANYgeometry")
    assert default_basetemp(root, False).parent == root
