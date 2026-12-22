"""Class entries Python itself adds on first use, which are not a change of the class.

Python 3.14 stores an empty ``__annotations_cache__`` and a ``None`` ``__annotate_func__`` on a class the first time its
annotations are read (``inspect``, ``typing``, documentation tools and debuggers do), and ``copyreg`` stores
``__slotnames__`` the first time an instance is copied or pickled; the parallel planner does so too. None of them
changes what the class does. A check that compares a class with an earlier snapshot ignores such an entry while it
holds exactly what Python writes there, whether Python wrote it or a caller put an equal value; any other value is a
change of the class. Where a snapshot can keep the entry itself (``known``), it also stays the same object.

Nothing here changes a class or runs its code: namespaces, base classes and names are read by the native type
descriptors, and values are looked at only after their exact type is known.
"""

from operator import is_
import types
import typing

_NAMESPACE = type.__dict__["__dict__"].__get__
_BASES = type.__dict__["__mro__"].__get__
_NAME = type.__dict__["__name__"].__get__


def derived_slot_names(cls):
    """The names ``copyreg`` stores as ``cls.__slotnames__``, as a tuple; None if a base has unusual slots."""
    names = []
    for base in _BASES(cls):
        slots = _NAMESPACE(base).get("__slots__", ())
        if type(slots) is str:
            slots = (slots,)
        kind = type(slots)                                      # a dictionary: names with their documentation
        if (kind is not tuple and kind is not list and kind is not dict) or any(type(name) is not str for name in slots):
            return None
        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                owner = _NAME(base)
                if type(owner) is not str:
                    return None
                stripped = owner.lstrip("_")
                if stripped:
                    name = f"_{stripped}{name}"
            names.append(name)
    return tuple(names)


def python_annotation(namespace, name, value):
    """Whether this entry is what a first annotation read stores: an empty cache, the types a ``typing.NamedTuple``
    producer already holds, or no producer."""
    if name == "__annotate_func__":
        return value is None
    if name != "__annotations_cache__" or type(value) is not dict:
        return False
    if not value:
        return True
    producer = namespace.get("__annotate_func__")
    if type(producer) is not types.FunctionType or producer.__globals__ is not vars(typing):
        return False
    for name, cell in zip(producer.__code__.co_freevars, producer.__closure__ or ()):
        if name == "checked_types":                             # what it returns; ``types`` are the raw annotations
            try:
                return cell.cell_contents is value
            except ValueError:                                  # an empty cell
                return False
    return False


def _python_slot_names(value, slot_names):
    if type(value) is not list or slot_names is None or len(value) != len(slot_names):
        return False
    for name, expected in zip(value, slot_names):
        if type(name) is not str or name != expected:           # the type first: no caller's comparison runs
            return False
    return True


def entry_count(namespace, slot_names, known=()):
    """The number of entries of a class namespace without those Python added since the snapshot with names ``known``."""
    # On the path of every rounded operation once such an entry exists: the usual values are recognised by type and
    # identity first (``copyreg`` stores the very strings of ``__slots__``), the general rule decides the rest.
    count = len(namespace)
    names = namespace.get("__slotnames__")
    if (type(names) is list and "__slotnames__" not in known
            and (slot_names is not None and len(names) == len(slot_names) and all(map(is_, names, slot_names))
                 or _python_slot_names(names, slot_names))):
        count -= 1
    cache = namespace.get("__annotations_cache__")
    if (type(cache) is dict and "__annotations_cache__" not in known
            and (not cache or python_annotation(namespace, "__annotations_cache__", cache))):
        count -= 1
    if namespace.get("__annotate_func__", count) is None and "__annotate_func__" not in known:
        count -= 1
    return count


def class_entries(cls, known=()):
    """The entries of ``cls`` as name / value pairs, without those Python added since the snapshot with names ``known``."""
    return tuple((name, value) for name, value in _NAMESPACE(cls).items()
                 if name in known or not python_entry(cls, name, value))


def python_entry(cls, name, value):
    """Whether this entry of ``cls`` holds exactly what Python itself writes under that name."""
    return (python_annotation(_NAMESPACE(cls), name, value)
            or name == "__slotnames__" and _python_slot_names(value, derived_slot_names(cls)))


def _contents(name, value, atom):
    """The contents of a list or dictionary Python keeps on a class, so an edit in place is seen too."""
    if name == "__slotnames__" and type(value) is list:
        return tuple(atom(item) for item in value)
    if name == "__annotations_cache__" and type(value) is dict:
        return tuple((atom(key), atom(item)) for key, item in value.items())
    return ()


def namespace_reader(cls, atom):
    """A function returning the state of ``cls`` now, equal to its first result until the class is changed."""
    known = frozenset(_NAMESPACE(cls))
    return lambda: tuple(sorted((name, atom(value), _contents(name, value, atom))
                                for name, value in class_entries(cls, known)))
