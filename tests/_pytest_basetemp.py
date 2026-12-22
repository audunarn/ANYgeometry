"""Where the tests put their temporary files by default."""
from pathlib import Path
import tempfile
from uuid import uuid4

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
