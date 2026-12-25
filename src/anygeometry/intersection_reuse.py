"""Reuse of finished planning steps between calls of :func:`anygeometry.plan_intersections` (opt-in).

After a small edit most steps of a plan have the inputs they had before. ``plan_intersections(..., reuse=store)`` with
an :class:`IntersectionReuse` remembers four steps by their COMPLETE input content and calculates only the others:

* ``face_pair``: the traces of two faces,
* ``axis_face``: a beam axis against a face,
* ``axis_axis``: two beam axes,
* ``arrangement``: the material arrangement of one face.

Contract. The plan is the plan of a call without the store (the same :func:`encode_intersection_plan` bytes), or the
same refusal. Everything around these steps always runs: candidate search, member stations, synchronisation of
boundaries and members, contact checks, checksums, seals and the check that the model did not change.
Runtime diagnostics (counters, records, clocks) are not part of it: a reused step counts nothing.

Keys. A key is the SHA-256 of the exact encoding of everything the step reads: identifiers, float bits and types, array
bytes and flags, shared objects, tolerances and seam policy, plus the state of :func:`_environment`. The encoder is the
closed one of ``_planning_values``. An input outside the audited exact types below is calculated on every call and never
stored; so is a step that raises or is cancelled.

Hidden inputs, one by one:

* Context variables of the package (R4 trims and angular patches, R3 stations, stored ruling join, junction bounds,
  sector incidence, open work scopes): any that is not at its default declines the whole call, also one of a module
  added later (:func:`_active_context`). If a cancellation callback changes a context variable, a module switch, a
  warning filter or the NumPy error state, nothing is reused or stored from there on.
* Tolerance policy, the seam-retry switch and the NumPy error state are part of every key.
* The seam policy, as resolved for the call from argument or environment, is part of the arrangement key.
* Curve provenance (``reversal_of``) is an encoded field, so part of the key. A path with an ``event`` or a source
  station is not audited: its step is calculated.
* Domain slots that do not follow from support and boundaries (``_r4_binding``, ``_default_partial_trim``,
  ``_reversals``, ``_angular_setup_proof``): a domain with one is not audited. So every step on a partial cylinder is
  calculated. Cones, NURBS and extruded supports are not audited types.
* Model content: the pair step sees only the tolerance policy (:class:`_ToleranceOnly`); a pair that asks for more
  (coplanar faces) is calculated with the model and not stored. The other three steps get no model.
* A predicate or pair budget, topology-certified mode, a preparation epoch and warning filters that raise decline the
  whole call.
* Source code, NumPy, interpreter, machine and kernel backend are fixed in a process; for bytes they are the fingerprint.

Replacing functions or constants of the package at run time is outside the contract.

Routes. The store works on the ordinary serial route. The existing-material, bounded, thread and process routes and
planning in an epoch are unchanged and leave the store alone; :attr:`IntersectionReuse.report` gives the reason.
"""
from __future__ import annotations

from collections import OrderedDict
import contextvars
from dataclasses import dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import struct
import sys
import threading
import time
import warnings

import numpy as np

from .errors import GeometryError

__all__ = ("IntersectionReuse", "IntersectionReuseRefused", "IntersectionReuseReport", "ReuseCount")

SCHEMA = 1
DEFAULT_MAX_BYTES = 128 * 1024 * 1024
KINDS = ("face_pair", "axis_face", "axis_axis", "arrangement")
_MAGIC = b"ANYgeometry intersection reuse\n"
_ENTRY_OVERHEAD = 200             # bytes charged per entry for its key and bookkeeping
_NODE_LIMIT = 5_000_000
_LOADED = time.time()
_UNSET = object()


class IntersectionReuseRefused(GeometryError):
    """The store or its bytes cannot be used: another fingerprint, damaged bytes, or a store in use."""


@dataclass(frozen=True, slots=True)
class ReuseCount:
    """Steps of one kind in one planning call; ``stored`` of the ``calculated`` ones were remembered."""
    reused: int = 0
    calculated: int = 0
    stored: int = 0


@dataclass(frozen=True, slots=True)
class IntersectionReuseReport:
    """What the last planning call did with the store. ``declined`` is None, or why it did not use it."""
    declined: str | None = None
    face_pair: ReuseCount = ReuseCount()
    axis_face: ReuseCount = ReuseCount()
    axis_axis: ReuseCount = ReuseCount()
    arrangement: ReuseCount = ReuseCount()


class IntersectionReuse:
    """A bounded store of finished planning steps for ``plan_intersections(..., reuse=store)``.

    ``max_bytes`` bounds the stored results (default 128 MiB); the entries whose last use is oldest are dropped first.
    One planning call uses a store at a time; a second one meanwhile calculates everything itself. ``to_bytes`` and
    ``from_bytes`` carry a store to another process of the same installation on the same machine.
    """
    __slots__ = ("_entries", "_size", "_max_bytes", "_lock", "_report", "__weakref__")

    def __init__(self, *, max_bytes=DEFAULT_MAX_BYTES):
        if type(max_bytes) is not int or not 0 <= max_bytes < 1 << 62:
            raise GeometryError("max_bytes must be a non-negative integer")
        self._entries = OrderedDict()            # key -> (kind, immutable bytes), oldest use first
        self._size = 0
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._report = IntersectionReuseReport()

    max_bytes = property(lambda self: self._max_bytes)
    size_bytes = property(lambda self: self._size)
    report = property(lambda self: self._report, doc="The :class:`IntersectionReuseReport` of the last call.")

    def __len__(self):
        return len(self._entries)

    def __reduce_ex__(self, protocol):
        raise TypeError("an IntersectionReuse is not pickled or copied; use to_bytes and from_bytes")

    def clear(self):
        with self._exclusive():
            self._entries.clear()
            self._size = 0

    def to_bytes(self):
        """The store as bytes for :meth:`from_bytes` in another process of this installation."""
        with self._exclusive():
            header = json.dumps({"schema": SCHEMA, "fingerprint": _fingerprint(), "max_bytes": self._max_bytes,
                                 "entries": len(self._entries)}, sort_keys=True).encode("ascii")
            parts = [struct.pack("!I", len(header)), header]
            for key, (kind, packet) in self._entries.items():
                parts += struct.pack("!B32sQ", KINDS.index(kind), key, len(packet)), packet
        body = b"".join(parts)
        return _MAGIC + hashlib.sha256(body).digest() + body

    @classmethod
    def from_bytes(cls, data):
        """The store written by :meth:`to_bytes`, or :class:`IntersectionReuseRefused`; never a part of it."""
        if type(data) is not bytes:
            raise IntersectionReuseRefused("intersection reuse data must be bytes")
        start = len(_MAGIC) + 32
        body = data[start:]
        if data[:len(_MAGIC)] != _MAGIC or data[len(_MAGIC):start] != hashlib.sha256(body).digest():
            raise IntersectionReuseRefused("intersection reuse data are damaged or of another format")
        try:
            size, = struct.unpack_from("!I", body)
            position = 4 + size
            header = json.loads(body[4:position])
            if set(header) != {"schema", "fingerprint", "max_bytes", "entries"} or header["schema"] != SCHEMA:
                raise IntersectionReuseRefused("intersection reuse data have another schema")
            if header["fingerprint"] != _fingerprint():
                raise IntersectionReuseRefused(
                    "intersection reuse data come from another ANYgeometry source, NumPy, interpreter or machine")
            store = cls(max_bytes=header["max_bytes"])
            for _ in range(header["entries"]):
                kind, key, size = struct.unpack_from("!B32sQ", body, position)
                position += struct.calcsize("!B32sQ")
                packet = body[position:position + size]
                position += size
                if len(packet) != size or key in store._entries:
                    raise ValueError
                store._put(key, KINDS[kind], packet)
            if position != len(body) or len(store) != header["entries"]:
                raise ValueError
        except IntersectionReuseRefused:
            raise
        except Exception as error:
            raise IntersectionReuseRefused("intersection reuse data are damaged") from error
        return store

    # ------------------------------------------------------------------------------------------ planner side

    def _exclusive(self):
        return _Exclusive(self._lock)

    def _put(self, key, kind, packet):
        size = len(packet) + _ENTRY_OVERHEAD
        if size > self._max_bytes or key in self._entries:
            return False
        self._entries[key] = kind, packet
        self._size += size
        while self._size > self._max_bytes:
            _, (_, old) = self._entries.popitem(last=False)
            self._size -= len(old) + _ENTRY_OVERHEAD
        return True

    def _drop(self, key):
        _, packet = self._entries.pop(key)
        self._size -= len(packet) + _ENTRY_OVERHEAD

    def _decline(self, reason):
        if not self._lock.locked():              # else the report belongs to the call that uses the store
            self._report = IntersectionReuseReport(declined=reason)

    def _plan(self, model, policy, mode, native, plan):
        """``plan(session)`` with a session on this store, or ``plan(None)``, the call without a store."""
        reason = _ineligible(model, policy, mode, native)
        if reason is not None:
            self._decline(reason)
            return plan(None)
        if not self._lock.acquire(blocking=False):
            return plan(None)
        try:
            session = _Session(self, model.tolerance)
            try:
                return plan(session)
            finally:
                self._report = IntersectionReuseReport(session.interrupted, **{
                    kind: ReuseCount(*counts) for kind, counts in session.counts.items()})
        finally:
            self._lock.release()


class _Exclusive:
    def __init__(self, lock):
        self.lock = lock

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            raise IntersectionReuseRefused("the intersection reuse store is in use by a planning call")

    def __exit__(self, *_):
        self.lock.release()


def _open(store):
    """The planner's entry: only the exact public class; the report of an earlier call is taken away."""
    if type(store) is not IntersectionReuse:
        raise GeometryError("reuse must be an IntersectionReuse or None")
    store._decline("planning ended before its steps")
    return store


# ------------------------------------------------------------------------------------------- fingerprint

_SOURCES = []                     # the digest of the package files, once per process


def _package_files():
    root = Path(__file__).resolve().parent
    return root, sorted(path for path in root.rglob("*")
                        if path.suffix in (".py", ".pyd", ".so", ".dll", ".dylib") and path.is_file())


def _fingerprint():
    """What must be equal for bytes of one process to be valid in another one."""
    root, files = _package_files()
    now = time.time()
    if any(_LOADED < path.stat().st_mtime <= now for path in files):
        raise IntersectionReuseRefused("an ANYgeometry source file changed after this process loaded the package")
    if not _SOURCES:
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0"
                          + hashlib.sha256(path.read_bytes()).digest())
        _SOURCES.append(digest.hexdigest())
    from .backend import backend_info
    values = (SCHEMA, _SOURCES[0], np.__version__, json.dumps(np.__config__.CONFIG, sort_keys=True, default=str),
              sys.version, sys.implementation.cache_tag, sys.flags.optimize, sys.maxsize, sys.byteorder, sys.platform,
              platform.machine(), platform.node(), backend_info()["backend"],
              *(os.environ.get(name) for name in (
                  "OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES")))
    return hashlib.sha256(repr(values).encode()).hexdigest()


# ------------------------------------------------------------------------------------------- hidden inputs

def _context_variables():
    found = {}
    for name, module in list(sys.modules.items()):
        if name.startswith(__package__) and module is not None:
            for value in list(vars(module).values()):
                if type(value) is contextvars.ContextVar:
                    found[id(value)] = value
    return found.values()


def _active_context():
    """The name of a context variable of the package that is not at its default, else None.

    Not counted: the diagnostics collectors (observation only) and the root-isolation memo (a pure answer cache that
    planning itself opens)."""
    from .analytic_roots import _ROOT_MEMO
    from .runtime_diagnostics import _COLLECTORS, _RECORD_COLLECTORS
    empty = contextvars.Context()
    for variable in _context_variables():
        value = variable.get(_UNSET)
        if value is _UNSET or any(variable is known for known in (_ROOT_MEMO, _COLLECTORS, _RECORD_COLLECTORS)):
            continue
        try:
            default = empty.run(variable.get)
        except LookupError:
            return variable.name
        if value is not default and not (type(value) is type(default) is tuple and value == default == ()):
            return variable.name
    return None


def _switches():
    """The module switches the steps read (tests/test_intersection_reuse.py keeps this list complete)."""
    from . import material_arrangement
    return (material_arrangement._SEAM_RETRY_ENABLED,)


def _warnings_raise():
    """Whether a warning of a calculation could be an exception: a reused step would not raise it.

    A category of another package (pytest installs such a filter) is no ancestor of what the steps can issue."""
    filters = getattr(warnings, "_get_filters", lambda: warnings.filters)()
    issuers = sys.stdlib_module_names | {"numpy", "anygeometry"}
    return any(item[0] == "error" and item[2].__module__.partition(".")[0] in issuers for item in filters)


def _callback_settings():
    """What a cancellation callback could change besides context variables. NumPy before 2 keeps its error state in the
    thread, not in the context."""
    return _switches(), _warnings_raise(), np.geterr()


def _ineligible(model, policy, mode, native):
    """Why this call calculates everything, or None."""
    from .tolerance import TolerancePolicy
    if policy.max_predicates is not None or policy.max_candidate_pairs is not None:
        return "a predicate or candidate-pair budget"        # skipped work would move the point of refusal
    if mode != "exact":
        return "topology-certified planning"
    if native is not None:
        return "planning in a preparation epoch"
    if type(model.tolerance) is not TolerancePolicy or any(
            type(value) is not float or not math.isfinite(value)
            for value in (getattr(model.tolerance, item.name) for item in fields(TolerancePolicy))):
        return "a tolerance policy of another type or with a value that is not finite"
    active = _active_context()
    if active is not None:
        return f"the context variable {active}"
    if any(type(value) is not bool for value in _switches()):
        return "a module switch of another type"
    if not set(np.geterr().values()) <= {"ignore", "warn", "raise"}:
        return "a NumPy error state that calls back"
    if _warnings_raise():
        return "a warning filter that raises"
    if not _domain_declaration_known():
        return "a changed declaration of the material domain"
    return None


# MaterialDomain: what a key holds, what must be empty, and pure instance caches of the held fields.
_DOMAIN_KEYED = ("face_id", "support", "boundaries")
_DOMAIN_EMPTY = ("_r4_binding", "_default_partial_trim", "_reversals", "_angular_setup_proof")
_DOMAIN_CACHES = ("_angular_chart_cache", "_exact_chart_cache", "_exact_boundary_cache", "_float_scale_cache")


def _domain_declaration_known():
    from .material_arrangement import MaterialDomain
    return {item.name for item in fields(MaterialDomain)} == {*_DOMAIN_KEYED, *_DOMAIN_EMPTY, *_DOMAIN_CACHES}


class _OutsideKey(BaseException):
    """A step read a part of the model that its key does not hold (never leaves this module)."""


class _ToleranceOnly:
    """The model as the pair step's key knows it. Reading anything else ends the attempt; ``touched`` tells it even
    if the exception is lost."""
    __slots__ = ("tolerance", "touched")

    def __init__(self, tolerance):
        self.tolerance = tolerance
        self.touched = False

    def __getattr__(self, name):
        self.touched = True
        raise _OutsideKey(name)


# ------------------------------------------------------------------------------------------- exact values

class _Unaudited(Exception):
    """A value outside the audited exact types: the step is calculated and not stored."""


def _tree(value):
    from ._planning_qualification import QualificationDecline
    from ._planning_values import _encode_value
    try:
        return _encode_value(value, limit=_NODE_LIMIT)
    except QualificationDecline as error:
        raise _Unaudited from error


def _text(tree):
    return json.dumps(tree, separators=(",", ":")).encode("ascii")


def _number(value):
    """Type and bits of a float."""
    if type(value) is float and math.isfinite(value):
        return b"f" + struct.pack("!d", value)
    if type(value) is np.float64 and np.isfinite(value):
        return b"n" + struct.pack("!d", value)
    raise _Unaudited


def _numbers(packet):
    """The values of joined :func:`_number` packets."""
    return [{b"f": float, b"n": np.float64}[kind](value) for kind, value in struct.iter_unpack("!cd", packet)]


def _line(curve):
    """The six coordinates of a straight path, or None for any other curve or coordinate container."""
    from .arrangement_geometry import LinePath
    if type(curve) is LinePath and all(type(end) is tuple and len(end) == 3 for end in (curve.start, curve.end)):
        return b"".join(map(_number, curve.start + curve.end))
    return None


def _curve_types():
    """The curves whose steps are reused (exact types). They hold tuples of floats and the curve they reverse."""
    from .arrangement_geometry import LinePath
    from .exact_curves import EllipticArc
    return LinePath, EllipticArc


def _curve_chain(curve):
    """``curve`` and the curves it reads backwards."""
    allowed = _curve_types()
    while curve is not None:
        if type(curve) not in allowed:
            raise _Unaudited
        yield curve
        curve = getattr(curve, "reversal_of", None)


def _path_objects(where, path):
    """(access path, object) of an arrangement path, its curve and what that reverses."""
    from .material_arrangement import ArrangementPath
    if type(path) is not ArrangementPath or path.event is not None:
        raise _Unaudited
    yield where, path
    where += ("curve",)
    for curve in _curve_chain(path.curve):
        yield where, curve
        where += ("reversal_of",)


def _admit_domain(domain):
    """A domain whose content is ``_DOMAIN_KEYED``; everything else a step can read of it is derived from that."""
    from .material_arrangement import MaterialDomain
    from .surfaces import Cylinder, Plane
    if (type(domain) is not MaterialDomain or type(domain.support) not in (Plane, Cylinder)
            or any(getattr(domain, name) is not None for name in _DOMAIN_EMPTY)):
        raise _Unaudited
    if type(domain.support) is Plane:
        domain.support.normal                   # a cached derived value: always there, so it cannot vary the key


def _domain_objects(domain):
    yield ("support",), domain.support
    for i, loop in enumerate(domain.boundaries):
        for j, path in enumerate(loop):
            yield from _path_objects(("boundaries", i, j), path)


def _bind(tree, live, memo):
    """Append to ``memo`` the object of ``live`` for every ordinal of its encoding ``tree``."""
    tag = tree[0]
    if tag in ("tuple", "list"):
        memo.append(live)
        for part, item in zip(tree[2], live, strict=True):
            _bind(part, item, memo)
    elif tag == "record":
        memo.append(live)
        for name, part in tree[3]:
            _bind(part, getattr(live, name), memo)
    elif tag == "array":
        memo.append(live)
    elif tag == "dict":
        raise _Unaudited


def _rebuild(tree, memo, classes):
    tag = tree[0]
    if tag == "none":
        return None
    if tag in ("str", "int", "bool"):
        return tree[1]
    if tag == "float":
        return struct.unpack("!d", bytes.fromhex(tree[1]))[0]
    if tag == "scalar":
        return np.frombuffer(bytes.fromhex(tree[2]), dtype=tree[1])[0]
    if tag == "ref":
        return memo[tree[1]]
    ordinal = len(memo)
    memo.append(None)
    if tag in ("tuple", "list"):
        value = [_rebuild(part, memo, classes) for part in tree[2]]
        value = tuple(value) if tag == "tuple" else value
    elif tag == "record":
        value = classes[tree[2]](**{name: _rebuild(part, memo, classes) for name, part in tree[3]})
    else:
        raise _Unaudited
    memo[ordinal] = value
    return value


def _pack(shared, result):
    """``result`` as bytes; it refers to the input objects ``shared``: ((access path, object), ...)."""
    return _text([[list(where) for where, _ in shared], _tree((tuple(item for _, item in shared), result))])


def _unpack(packet, resolve):
    """The result with the live input objects in the places they had, checked by encoding it again."""
    from ._planning_values import registry
    try:
        places, tree = json.loads(packet)
        live = tuple(resolve(where) for where in places)
        memo = [None]
        _bind(tree[2][0], live, memo)
        value = _rebuild(tree[2][1], memo, {cls.__name__: cls for cls in registry()})
    except _Unaudited:
        raise
    except Exception as error:
        raise _Unaudited from error
    if _tree((live, value)) != tree:
        raise _Unaudited
    return value


# ------------------------------------------------------------------------------------------- the session

class _Session:
    """One planning call on a store."""

    def __init__(self, store, tolerance):
        self.store = store
        self.tolerance = tolerance
        self.interrupted = None
        self.counts = {kind: [0, 0, 0] for kind in KINDS}
        self.switches = _switches()
        self.settings = _callback_settings()
        self.environment = self._environment()
        self.domains = {}                        # face id -> (domain, digest or None, ids of its objects)
        self.curves = {}                         # id of a curve -> (curve, digest or None)

    def _environment(self):
        """Everything outside the operands that a step may read."""
        policy = b"".join(_number(getattr(self.tolerance, item.name)) for item in fields(self.tolerance))
        return hashlib.sha256(policy + repr((self.switches, sorted(np.geterr().items()))).encode()).digest()

    def poll(self, callback):
        """The caller's cancellation callback; one that changes a hidden input ends reuse and storing for this call."""
        before = contextvars.copy_context()
        cancelled = bool(callback())
        if self.interrupted is None and (
                contextvars.copy_context() != before or _callback_settings() != self.settings):
            self.interrupted = "the cancellation callback changed a planning setting"
        return cancelled

    def _key(self, kind, **parts):
        digest = hashlib.sha256(self.environment + kind.encode())
        for name, part in parts.items():
            digest.update(struct.pack("!16sI", name.encode(), len(part)) + part)
        return digest.digest()

    def _step(self, kind, key, check, unpack, calculate, pack):
        """The stored result of ``key``, else the calculated one, stored if it is audited."""
        counts, entries = self.counts[kind], self.store._entries
        if key is not None and self.interrupted is None:
            found = entries.get(key)
            if found is not None:
                check()                          # the caller's cancellation is asked for every step
                try:
                    result = unpack(found[1])
                except _Unaudited:
                    self.store._drop(key)        # not a value of this step: calculated below
                else:
                    if self.interrupted is None:
                        entries.move_to_end(key)
                        counts[0] += 1
                        return result
        counts[1] += 1
        result = calculate()
        if key is not None and self.interrupted is None:
            try:
                counts[2] += self.store._put(key, kind, pack(result))
            except _Unaudited:
                pass
        return result

    # operand digests, once per call ------------------------------------------------------------------------

    def _domain(self, domain):
        known = self.domains.get(domain.face_id)
        if known is None or known[0] is not domain:
            try:
                _admit_domain(domain)
                objects = {id(item) for _, item in _domain_objects(domain)}
                digest = hashlib.sha256(_text(_tree(
                    (domain.face_id, domain.support, domain.boundaries)))).digest()
            except _Unaudited:
                objects = digest = None
            known = self.domains[domain.face_id] = domain, digest, objects
        return known[1:]

    def _curve(self, curve):
        known = self.curves.get(id(curve))
        if known is None:
            try:
                digest = _line(curve)
                if digest is None:
                    for _ in _curve_chain(curve):
                        pass
                    digest = hashlib.sha256(_text(_tree(curve))).digest()
            except _Unaudited:
                digest = None
            known = self.curves[id(curve)] = curve, digest          # the curve is kept, so its id stays its own
        return known[1]

    # the four steps ----------------------------------------------------------------------------------------

    def face_pair(self, first, second, model, tolerance, face_tolerances, check, calculate):
        """(curves, points) of two faces; ``calculate(source, points)`` returns the curves and appends the points."""
        from .runtime_diagnostics import _planning_transaction, _publish_planning
        from .surfaces import Plane
        (one, own), (two, other) = self._domain(first), self._domain(second)
        key = None
        if one is not None and two is not None and type(first.support) is type(second.support) is Plane:
            try:
                key = self._key("face_pair", first=one, second=two, tolerance=_number(tolerance),
                                face_tolerances=b"".join(map(_number, face_tolerances)))
            except _Unaudited:
                pass
        audited = [False]

        def attempt():
            points = []
            if key is None:
                return calculate(model, points), points
            view = _ToleranceOnly(self.tolerance)
            curves = None
            try:
                with _planning_transaction() as collected:
                    curves = calculate(view, points)
            except _OutsideKey:
                pass
            except BaseException as error:
                if not view.touched or not isinstance(error, Exception):
                    _publish_planning(collected)
                    raise
            if view.touched:                     # e.g. coplanar faces: the model's sheets and vertices decide
                points = []
                return calculate(model, points), points
            _publish_planning(collected)
            audited[0] = True
            return curves, points

        def pack(result):
            curves, points = result
            if not audited[0] or type(curves) is not tuple or type(points) is not list:
                raise _Unaudited
            for curve in curves:
                if any(id(item) in own or id(item) in other for item in _curve_chain(curve)):
                    raise _Unaudited
            return _pack((), (curves, points))
        return self._step("face_pair", key, check, lambda packet: _unpack(packet, None), attempt, pack)

    def axis_face(self, curve, domain, tolerance, check, calculate):
        """``calculate()`` -> (contacts, None) or (None, clipped parts), both tuples, for one axis and one face.

        Packets: ``H`` with the four numbers of each contact, ``L`` with the six of each straight part, else ``G``."""
        digest, objects = self._domain(domain)
        axis = self._curve(curve)
        key = None
        if digest is not None and axis is not None:
            try:
                key = self._key("axis_face", curve=axis, domain=digest, tolerance=_number(tolerance))
            except _Unaudited:
                pass

        def pack(result):
            hits, parts = result
            if hits is not None:
                if type(hits) is not tuple or any(
                        type(hit) is not tuple or len(hit) != 2 or type(hit[1]) is not tuple or len(hit[1]) != 3
                        for hit in hits):
                    raise _Unaudited             # e.g. a contact bound to its source event
                return b"H" + b"".join(_number(value) for at, position in hits for value in (at, *position))
            if type(parts) is not tuple:
                raise _Unaudited
            own = {id(item) for item in _curve_chain(curve)}
            for part in parts:
                if any(id(item) in own or id(item) in objects for item in _curve_chain(part)):
                    raise _Unaudited
            lines = [_line(part) for part in parts]
            return _pack((), parts) if None in lines else b"L" + b"".join(lines)

        def unpack(packet):
            if packet[:1] == b"H":
                return tuple((row[0], row[1:]) for row in _rows(packet[1:], 4)), None
            if packet[:1] == b"L":
                from .arrangement_geometry import LinePath
                return None, tuple(LinePath(row[:3], row[3:]) for row in _rows(packet[1:], 6))
            return None, _unpack(packet, None)
        return self._step("axis_face", key, check, unpack, calculate, pack)

    def axis_axis(self, first, second, tolerance, check, calculate):
        """``calculate()`` -> the junction parameters ((a, b), ...) of two axes."""
        one, two = self._curve(first), self._curve(second)
        key = None
        if one is not None and two is not None:
            try:
                key = self._key("axis_axis", first=one, second=two, tolerance=_number(tolerance))
            except _Unaudited:
                pass
        return self._step("axis_axis", key, check, _unpack_pairs, calculate, _pack_pairs)

    def arrangement(self, domain, traces, points, tolerance, area_tolerance, seam_policy, check, calculate):
        """``calculate()`` -> the normalised arrangement of one face."""
        source = _ArrangementSource(domain, traces, points)
        key = None
        try:
            key = self._key("arrangement", inputs=source.digest(), tolerance=_number(tolerance),
                            area_tolerance=_number(area_tolerance), seam_policy=seam_policy.encode())
        except _Unaudited:
            pass
        return self._step("arrangement", key, check, lambda packet: _unpack(packet, source.resolve), calculate,
                          lambda result: _pack(source.shared(result), result))


def _pack_pairs(pairs):
    if type(pairs) is not tuple or any(type(pair) is not tuple or len(pair) != 2 for pair in pairs):
        raise _Unaudited
    return b"".join(_number(value) for pair in pairs for value in pair)


def _unpack_pairs(packet):
    return tuple(_rows(packet, 2))


def _rows(packet, width):
    """The numbers of ``packet`` in tuples of ``width``."""
    try:
        values = _numbers(packet)
        if len(values) % width:
            raise ValueError
        return [tuple(values[start:start + width]) for start in range(0, len(values), width)]
    except Exception as error:
        raise _Unaudited from error


class _ArrangementSource:
    """The operands of one arrangement. They are encoded together, so that the key also holds which of them are one
    object, and a stored arrangement refers to the live ones (its support, an unsplit curve) in the same places."""

    def __init__(self, domain, traces, points):
        self.domain, self.traces, self.points = domain, traces, points

    def digest(self):
        from .material_arrangement import ArrangementPoint
        _admit_domain(self.domain)
        if any(type(point) is not ArrangementPoint for point in self.points):
            raise _Unaudited
        for _ in self._objects():
            pass
        domain = self.domain
        return hashlib.sha256(_text(_tree((domain.face_id, domain.support, domain.boundaries,
                                           tuple(self.traces), tuple(self.points))))).digest()

    def _objects(self):
        for where, item in _domain_objects(self.domain):
            yield ("domain", *where), item
        for i, path in enumerate(self.traces):
            yield from _path_objects(("traces", i), path)
        for i, point in enumerate(self.points):
            yield ("points", i), point

    def shared(self, arrangement):
        """The input objects that ``arrangement`` holds, each with its access path."""
        from .material_arrangement import MaterialArrangement
        if type(arrangement) is not MaterialArrangement or type(arrangement.paths) is not tuple:
            raise _Unaudited
        places = {}
        for where, item in self._objects():
            places.setdefault(id(item), (where, item))
        held = [arrangement.support]
        for path in arrangement.paths:
            held.extend(item for _, item in _path_objects((), path))
        return tuple({id(item): places[id(item)] for item in held if id(item) in places}.values())

    def resolve(self, where):
        value = self
        for step in where:
            value = value[step] if type(step) is int else getattr(value, step)
        return value
