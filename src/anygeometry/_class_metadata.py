"""Class entries Python makes on first use, kept from looking like a change of the class.

Python 3.14 stores an empty annotation dictionary and a ``None`` producer on a class the first time its
``__annotations__`` or ``__annotate__`` is read (``inspect``, ``typing``, documentation tools and debuggers do). That
does not change what the class does, but a check that compares the class namespace with an earlier snapshot sees a
changed class. Settling the class first makes the entries part of the snapshot: later reads change nothing, and the
snapshot stays strict (an entry added, removed or replaced afterwards, these two included, is still a change).

``copyreg`` likewise stores ``__slotnames__`` on a class the first time an instance is copied or pickled, and so does
the planner. That list cannot be made beforehand (the planner's ledger declines it as a mutable store), so a check
ignores it, but only while it holds exactly the names ``copyreg`` writes for that class.
"""

import types
import typing

_READ_ANNOTATIONS = type.__dict__["__annotations__"].__get__
_NAMESPACE = type.__dict__["__dict__"].__get__
_READ_ANNOTATE = type.__dict__["__annotate__"].__get__


def settle_annotations(*classes):
    """Make the annotation entries of ``classes`` that a first read would add.

    No producer of a class body is run: a class whose annotations are not evaluated yet is left as it is, except a
    ``typing.NamedTuple``, whose producer (``typing``'s own) returns the types it already holds. Static builtin types
    have no annotations and never change.
    """
    for cls in classes:
        producer = type.__getattribute__(cls, "__dict__").get("__annotate_func__")
        try:
            if producer is None or (type(producer) is types.FunctionType and producer.__globals__ is vars(typing)):
                _READ_ANNOTATIONS(cls)
            _READ_ANNOTATE(cls)
        except AttributeError:
            continue


def derived_slot_names(cls):
    """The names ``copyreg`` would store as ``cls.__slotnames__``, as a tuple; nothing is stored."""
    names = []
    for base in type.__getattribute__(cls, "__mro__"):
        slots = _NAMESPACE(base).get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name in ("__dict__", "__weakref__"):
                continue
            stripped = base.__name__.lstrip("_")
            if name.startswith("__") and not name.endswith("__") and stripped:
                name = f"_{stripped}{name}"
            names.append(name)
    return tuple(names)


def entry_count(namespace, slot_names):
    """The number of entries of a class namespace, without a ``__slotnames__`` that is exactly ``slot_names``."""
    count = len(namespace)
    stored = namespace.get("__slotnames__")
    if stored is not None and type(stored) is list and len(stored) == len(slot_names):
        for name, expected in zip(stored, slot_names):
            if type(name) is not str or name != expected:      # the type first: no caller's comparison runs
                return count
        return count - 1
    return count


def class_entries(cls):
    """The entries of ``cls`` as name / value pairs, without a ``__slotnames__`` exactly as ``copyreg`` writes it."""
    namespace = _NAMESPACE(cls)
    if "__slotnames__" in namespace and entry_count(namespace, derived_slot_names(cls)) < len(namespace):
        return tuple(item for item in namespace.items() if item[0] != "__slotnames__")
    return tuple(namespace.items())
