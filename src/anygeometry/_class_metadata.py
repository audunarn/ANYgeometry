"""Annotation entries Python makes on first use, made before a class is compared with a snapshot of itself.

Python 3.14 stores an empty annotation dictionary and a ``None`` producer on a class the first time its
``__annotations__`` or ``__annotate__`` is read (``inspect``, ``typing``, documentation tools and debuggers do). That
does not change what the class does, but a check that compares the class namespace with an earlier snapshot sees a
changed class. Settling the class first makes the entries part of the snapshot: later reads change nothing, and the
snapshot stays strict (an entry added, removed or replaced afterwards, these two included, is still a change).
"""

import types
import typing

_READ_ANNOTATIONS = type.__dict__["__annotations__"].__get__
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
