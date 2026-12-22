"""The default pytest base directory stays short enough for Git for Windows."""
from pathlib import Path

from conftest import _WINDOWS_BASETEMP_LIMIT, default_basetemp


def test_short_checkout_keeps_its_own_base_directory():
    root = Path("C:/work/ANYgeometry")
    for windows in (True, False):
        chosen = default_basetemp(root, windows)
        assert chosen.parent == root and chosen.name.startswith(".pytest_tmp_")


def test_deep_windows_checkout_uses_the_system_temporary_directory(tmp_path):
    root = Path("C:/" + "deep/" * 14 + "ANYgeometry")
    chosen = default_basetemp(root, True, tmp_path)
    assert chosen.parent == tmp_path.resolve()
    assert default_basetemp(root, True, tmp_path) != chosen
    assert len(str(root / (".pytest_tmp_" + "0" * 32))) > _WINDOWS_BASETEMP_LIMIT


def test_deep_checkout_elsewhere_is_unchanged():
    root = Path("/" + "deep/" * 14 + "ANYgeometry")
    assert default_basetemp(root, False).parent == root
