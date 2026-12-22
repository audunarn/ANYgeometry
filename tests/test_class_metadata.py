"""Reading a class's annotations, or copying an instance, is not a change of the class (Python 3.14 adds entries)."""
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
import copy, json, pickle
from fractions import Fraction
import anygeometry.exact_predicates as e
def state():
    engine = e.Canonical(1)
    return [e._native_values(), e._plain_grid(engine) is not None, e._pi_cache_key(engine) is not None]
rows = [state()]
'''


@pytest.mark.parametrize("use", [
    "read_all()", "Fraction.__annotations__", "e.Canonical.__annotations__", "e.Box.__annotate__",
    "copy.copy(e.Canonical(1)); copy.copy(e.Box(Fraction(0), Fraction(1))); pickle.dumps(e.Canonical(1))",
    "import copyreg; [copyreg._slotnames(c) for c in (e.Box, e.Canonical, Fraction)]",
    "import inspect; [inspect.get_annotations(c) for c in (e.Box, e.Canonical, Fraction)]"])
def test_exact_arithmetic_stays_native(use):
    assert _child(STATE + use + "\nrows.append(state()); print(json.dumps(rows))") == [[True]*3]*2


@pytest.mark.parametrize("change", [
    "e.Canonical.mul = lambda *a: None", "e.Canonical.extra = 1", "e.Canonical.__annotations__ = {'a': int}", "e.Canonical.__annotations__['a'] = int",
    "Fraction.__annotations__ = {'a': int}", "Fraction.__annotations__['a'] = int", "e.Canonical.__annotate__ = lambda f: {}",
    "del e.Canonical.__annotate_func__; e.Canonical.extra = 1",
    "Fraction.extra = 1", "e.Box.__slotnames__ = []",
    "e.Box.__slotnames__ = ['hi', 'lo']", "e.Box.__slotnames__ = ('lo', 'hi')", "e.Box.__slotnames__ = None",
    "e.Canonical.__slotnames__ = ['a']", "Fraction.__slotnames__ = []",
    "import copyreg; copyreg._slotnames(e.Box).append('a')",
    "e.Box.extra = 1", "e.Box.width = None"])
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
import copyreg
copyreg._slotnames(JacobianBounds)
same = same and p._sampling_anchor_context() == before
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


def test_no_class_is_changed_and_no_code_of_a_class_runs():
    ran = []

    class Meta(type):
        def __getattribute__(cls, name):
            ran.append(name)
            return super().__getattribute__(name)
        __dict__ = property(lambda cls: ran.append("dict"))

    class Slots(tuple):
        def __iter__(self):
            ran.append("iter")
            return super().__iter__()

    plain = Meta("Plain", (), {"__annotate_func__": lambda form: ran.append(form) or {}})
    odd = Meta("Odd", (), {"__slots__": ("a",)})
    type.__setattr__(odd, "__slots__", Slots(("a",)))

    class Compared(type):
        def __eq__(cls, other):
            ran.append("eq")
            return False
        __hash__ = type.__hash__
    strange = type("Strange", (), {})
    strange.__slots__ = Compared("Names", (list,), {})(["a"])
    del ran[:]
    before = [type.__dict__["__dict__"].__get__(cls).copy() for cls in (plain, odd, Fraction)]
    for cls in (plain, odd, Fraction):
        metadata.class_entries(cls)
        metadata.derived_slot_names(cls)
        read = metadata.namespace_reader(cls, id)
        assert read() == read()
    assert not ran
    assert before == [type.__dict__["__dict__"].__get__(cls) for cls in (plain, odd, Fraction)]
    assert metadata.derived_slot_names(strange) is None and not ran
    assert metadata.derived_slot_names(odd) is None and "a" in dict(metadata.class_entries(odd))


def test_a_named_tuple_cache_is_known_by_identity_and_an_entry_of_the_snapshot_stays_strict():
    from typing import NamedTuple

    Row = NamedTuple("Row", [("a", int)])
    read = metadata.namespace_reader(Row, id)
    first = read()
    assert Row.__annotations__ == {"a": int} and read() == first
    Row.__annotations__ = {"a": int}                                       # equal, but not the producer's own
    assert read() != first

    class Plain:
        pass
    Plain.__annotations__
    read = metadata.namespace_reader(Plain, id)
    first = read()
    Plain.__annotations__ = {}
    assert read() != first


def test_retained_planner_checks_accept_python_entries_and_no_other_value():
    rows = _child('''
import copyreg, json, sys
from fractions import Fraction
import anygeometry.exact_predicates as e, anygeometry._planning_memory as memory, anygeometry._planning_runtime_anchor as r
import anygeometry.model as owner, _json
from anygeometry._planning_manifest import _RetainedChecks
from anygeometry._class_metadata import namespace_reader
classes = [Fraction, e.Box, e.Canonical, memory._MemoryStatus, _json.make_encoder]
if sys.platform == "win32":
    classes.append(memory._AvailablePrototype)
checks = _RetainedChecks()
for cls in classes:
    checks.add(cls.__name__, namespace_reader(cls, checks.atom))
def accepted(check):
    try:
        check()
        return True
    except Exception:
        return False
def memory_ok():
    if sys.platform == "win32":
        memory._memory_layout(); memory._memory_binding()
gates = [checks.verify, lambda: r.verify_owner(owner), memory_ok]
rows = [[accepted(gate) for gate in gates]]
for cls in classes:
    cls.__annotations__, cls.__annotate__, copyreg._slotnames(cls)
rows.append([accepted(gate) for gate in gates])
for cls in classes:
    cls.__annotations__ = {"a": int}
rows.append([accepted(gate) for gate in gates])
print(json.dumps(rows))''')
    assert rows[:2] == [[True]*3]*2
    assert rows[2] == [False, False, sys.platform != "win32"]


def test_the_slot_names_are_those_copyreg_writes():
    """For every library class with slots, on a copy of its rule that stores nothing."""
    import copyreg
    import anygeometry
    classes = {value for name, module in list(sys.modules.items()) if name.startswith("anygeometry")
               for value in vars(module).values() if isinstance(value, type)}
    checked = 0
    for cls in classes:
        stored = vars(cls).get("__slotnames__")
        had = "__slotnames__" in vars(cls)
        if had:
            assert tuple(stored) == metadata.derived_slot_names(cls)
            continue
        expected = metadata.derived_slot_names(cls)
        assert tuple(copyreg._slotnames(cls)) == expected
        if "__slotnames__" in vars(cls):
            assert "__slotnames__" not in dict(metadata.class_entries(cls))
            del cls.__slotnames__
            checked += 1
    assert checked or not classes


def test_no_caller_comparison_runs_on_a_foreign_slot_name():
    class Name(str):
        def __eq__(self, other):
            raise AssertionError("compared")
        __hash__ = str.__hash__
    namespace = {"a": 1, "__slotnames__": [Name("lo"), Name("hi")]}
    assert metadata.entry_count(namespace, ("lo", "hi")) == -1
    assert metadata.entry_count({**namespace, "__slotnames__": ["lo", "hi"]}, ("lo", "hi")) == 1
    assert metadata.entry_count({**namespace, "__slotnames__": ["lo", "hi"]}, None) == -1


def test_a_fraction_copied_before_the_import_still_shows_a_removed_member():
    assert _child("""
import copyreg, json
from fractions import Fraction
copyreg._slotnames(Fraction), Fraction.__annotations__
import anygeometry.exact_predicates as e
rows = [e._native_values()]
del Fraction.__floor__
rows.append(e._native_values())
del Fraction.__ceil__, Fraction.__trunc__                 # as many removed as Python added
rows.append(e._native_values())
print(json.dumps(rows))""") == [True, False, False]


def test_only_the_checked_types_of_a_named_tuple_are_its_cache():
    from typing import NamedTuple
    Row = NamedTuple("Row", [("a", "int")])
    producer = vars(Row)["__annotate_func__"]
    cells = dict(zip(producer.__code__.co_freevars, (cell.cell_contents for cell in producer.__closure__)))
    assert cells["types"] is not cells["checked_types"]
    read = metadata.namespace_reader(Row, id)
    first = read()
    type.__setattr__(Row, "__annotations_cache__", cells["checked_types"])
    assert read() == first
    type.__setattr__(Row, "__annotations_cache__", cells["types"])
    assert read() != first


@pytest.mark.parametrize("edit", ["names.append('wrong')", "names[:] = ['wrong']", "notes['a'] = int"])
def test_an_entry_of_the_snapshot_edited_in_place_is_a_change(edit):
    assert _child(f"""
import copyreg, json
from anygeometry._planning_code import InfrastructurePin
from anygeometry._planning_qualification import QualificationDecline
names, notes = copyreg._slotnames(QualificationDecline), QualificationDecline.__annotations__
pin = InfrastructurePin("host")
pin.verify()
{edit}
try:
    pin.verify()
    print("true")
except Exception:
    print("false")""") is False


@pytest.mark.parametrize("change, accepted", [
    ("e.Canonical.__annotations__", True), ("copyreg._slotnames(e.Box)", True),
    ("e.exact_curves._BranchConstants.__annotations__", True),
    ("e.Canonical.__annotations__['a'] = int", False), ("e.Box.__slotnames__ = ['wrong']", False),
    ("copyreg._slotnames(e.Box).append('wrong')", False)])
def test_the_interpreter_ledger_accepts_only_the_entries_python_adds(change, accepted):
    assert _child(f"""
import copyreg, json
import anygeometry.exact_predicates as e, anygeometry.exact_curves
from anygeometry import _planning_ledger
e.exact_curves = anygeometry.exact_curves
ledger = _planning_ledger.loaded_geometry_ledger(trusted_image=True)
ledger.validate()
{change}
try:
    ledger.validate()
    print("true")
except Exception:
    print("false")""") is accepted


def test_slot_names_of_a_dictionary_and_of_an_odd_class_name():
    import copyreg

    class Documented:
        __slots__ = {"x": "documentation", "__y": "private"}
    assert metadata.derived_slot_names(Documented) == tuple(copyreg._slotnames(Documented)) == ("x", "_Documented__y")

    class Name(str):
        def lstrip(self, *args):
            raise AssertionError("ran")

    class Private:
        __slots__ = ("__y",)
    Private.__name__ = Name("Private")
    assert metadata.derived_slot_names(Private) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows memory admission")
@pytest.mark.parametrize("name", ["_MemoryStatus", "_AvailablePrototype"])
def test_memory_admission_refuses_an_annotation_producer(name):
    assert _child(f"""
import anygeometry._planning_memory as memory
memory._memory_binding()
memory.{name}.__annotate__ = lambda form: {{}}
try:
    memory._memory_binding()
    print("true")
except Exception:
    print("false")""") is False


def test_the_function_cache_switch_closes_only_the_sine_and_arctangent_reuse():
    assert _child("""
import copyreg, json
from fractions import Fraction
import anygeometry.exact_predicates as e
from anygeometry._planning_manifest import context_state
from anygeometry._planning_qualification import QualificationDecline
def run():
    engine = e.Canonical(1)
    boxes = [*engine.sincos(Fraction(1, 3)), engine.atan(Fraction(2, 7)), engine.pi()]
    return [[str(box.lo), str(box.hi)] for box in boxes] + [engine.operations]
on = run()
filled = len(e._FUNCTION_CACHE)
e._FUNCTION_CACHE.clear()
context_state(e._FUNCTION_CACHE_OFF, "switch")
e._FUNCTION_CACHE_OFF.set(True)
context_state(e._FUNCTION_CACHE_OFF, "switch", role="worker")
off = run()
engine = e.Canonical(1)
rows = [filled > 0, len(e._FUNCTION_CACHE) == 0, on == off, e._function_key(engine) is None,
        e._pi_cache_key(engine) is not None, e._native_values(), e._plain_grid(engine) is not None]
e._FUNCTION_CACHE_OFF.set(1)
try:
    context_state(e._FUNCTION_CACHE_OFF, "switch")
    rows.append(False)
except QualificationDecline:
    rows.append(True)
print(json.dumps(rows))""") == [True]*8


def test_a_wrong_entry_cannot_stand_in_for_a_removed_member():
    rows = _child("""
import copyreg, json
from fractions import Fraction
names = copyreg._slotnames(Fraction)
import anygeometry.exact_predicates as e
rows = [e._native_values()]
names[:] = ["wrong"]
del Fraction.__floor__
rows.append(e._native_values())
print(json.dumps(rows))""")
    assert rows == [True, False]


def test_the_common_manifest_does_not_depend_on_when_fraction_was_read():
    code = """
import copyreg, json
from fractions import Fraction
{before}
from anygeometry._planning_canaries import _fixture
from anygeometry._planning_executor import freeze_model, thaw_model
from anygeometry._planning_ledger import package_worker_ledger
model = thaw_model(freeze_model(_fixture()[0]))
{after}
print(json.dumps(package_worker_ledger(model).live_code_pins()))"""
    use = "Fraction.__annotations__, copyreg._slotnames(Fraction)"
    pins = [_child(code.format(before=before, after=after)) for before, after in (("", ""), (use, ""), ("", use))]
    assert pins[0] == pins[1] == pins[2]


def test_a_function_that_only_looks_like_a_named_tuple_producer_has_no_cache():
    import types
    import typing

    def make(checked_types):
        def annotate(form):
            return {} if checked_types else {}
        return annotate
    wrong = {"wrong": int}
    source = make(wrong)

    class Plain:
        pass
    Plain.__annotate__ = types.FunctionType(source.__code__, vars(typing), "annotate", None, source.__closure__)
    before = metadata.class_entries(Plain)
    type.__setattr__(Plain, "__annotations_cache__", wrong)
    assert metadata.class_entries(Plain) != before


@pytest.mark.parametrize("slots", [frozenset({"x"}), {"x"}])
def test_slot_names_of_a_set(slots):
    import copyreg
    cls = type("Set", (), {"__slots__": slots})
    assert metadata.derived_slot_names(cls) == ("x",) == tuple(copyreg._slotnames(cls))


def test_slot_names_on_the_class_a_slots_dataclass_replaced_keep_the_manifest():
    assert _child("""
import copyreg, json
import anygeometry.exact_predicates as e
from anygeometry._planning_canaries import _fixture
from anygeometry._planning_executor import freeze_model, thaw_model
from anygeometry._planning_ledger import package_worker_ledger
model = thaw_model(freeze_model(_fixture()[0]))
first = package_worker_ledger(model).live_code_pins()
older = [cell.cell_contents for member in vars(e.Box).values() for cell in getattr(member, "__closure__", None) or ()
         if isinstance(cell.cell_contents, type) and cell.cell_contents is not e.Box]
for cls in older:
    copyreg._slotnames(cls)
print(json.dumps([bool(older), package_worker_ledger(model).live_code_pins() == first]))""") == [True, True]
