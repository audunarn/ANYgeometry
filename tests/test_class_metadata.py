"""Reading a class's annotations is not a change of the class (Python 3.14 adds entries)."""
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from anygeometry import _class_metadata as metadata

SRC = Path(__file__).resolve().parents[1] / "src"
READ_ALL = '''
import sys
def read_all():
    for name, module in list(sys.modules.items()):
        if name.startswith("anygeometry"):
            for value in list(vars(module).values()):
                if isinstance(value, type):
                    for entry in ("__annotate__", "__annotations__"):
                        try:
                            getattr(value, entry)
                        except AttributeError:
                            pass            # static builtin types have none
'''


def _child(code):
    """``code`` in a fresh process: the entries are added once per process, so the tests' own would hide the fault."""
    run = subprocess.run([sys.executable, "-c", READ_ALL + code], capture_output=True, text=True, timeout=300,
                         env={**os.environ, "PYTHONPATH": str(SRC)})
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout.splitlines()[-1])


STATE = '''
import json
from fractions import Fraction
import anygeometry.exact_predicates as e
def state():
    engine = e.Canonical(1)
    return [e._native_values(), e._plain_grid(engine) is not None, e._pi_cache_key(engine) is not None]
rows = [state()]
'''


@pytest.mark.parametrize("use", [
    "read_all()", "Fraction.__annotations__", "e.Canonical.__annotations__", "e.Box.__annotate__",
    "import inspect; [inspect.get_annotations(c) for c in (e.Box, e.Canonical, Fraction)]"])
def test_exact_arithmetic_stays_native(use):
    assert _child(STATE + use + "\nrows.append(state()); print(json.dumps(rows))") == [[True]*3]*2


@pytest.mark.parametrize("change", [
    "e.Canonical.mul = lambda *a: None", "e.Canonical.extra = 1", "e.Canonical.__annotations__ = {'a': int}",
    "del e.Canonical.__annotations__", "Fraction.extra = 1",
    "del Fraction.__annotations__", "e.Box.extra = 1", "e.Box.width = None"])
def test_a_real_class_change_is_still_seen(change):
    before, after = _child(STATE + "read_all()\n" + change + "\nrows.append(state()); print(json.dumps(rows))")
    assert before == [True]*3 and after[2] is False


def test_the_sampling_anchor_context_and_memory_layout_ignore_annotation_reads():
    assert _child('''
import json, sys
import anygeometry.prepared_material_curvilinear as p, anygeometry._planning_memory as m

before = p._sampling_anchor_context()
read_all()
same = p._sampling_anchor_context() == before
from anygeometry.surface_capabilities import JacobianBounds
JacobianBounds.extra = 1
changed = p._sampling_anchor_context() != before
memory = True
if sys.platform == "win32":
    m._memory_layout(); m._memory_binding()
print(json.dumps([same, changed, memory]))''') == [True, True, True]


@pytest.mark.parametrize("when", ["before", "after"])
def test_the_json_anchor_accepts_an_annotation_read_and_no_other_annotation_state(when):
    read = "import json.encoder, _json; _json.make_encoder.__annotations__\n"
    load = "import anygeometry._planning_runtime_anchor as r\n"
    assert _child((read+load if when == "before" else load+read) + """
import json, _json, anygeometry.model as owner
def accepted():
    try:
        return r.verify_owner(owner) is r.ANCHOR
    except Exception as error:
        return str(error)
first = accepted()
_json.make_encoder.__annotations__ = {"a": int}
print(json.dumps([r.JSON_ANCHOR[3], first, accepted()]))""") == [True, True, "JSON native descriptor binding changed"]


def test_settling_is_stable_and_runs_no_producer():
    class Plain:
        pass
    ran = []
    namespace = {"__module__": __name__, "__annotate_func__": lambda form: ran.append(form) or {}}
    producer = type("Producer", (), namespace)
    metadata.settle_annotations(Plain, producer, Fraction)
    first = dict(vars(Plain))
    Plain.__annotations__, Plain.__annotate__
    assert dict(vars(Plain)) == first and vars(Plain)["__annotations_cache__"] == {}
    assert not ran
    metadata.settle_annotations(int, object)            # static types: nothing to settle
