"""Reuse of finished planning steps between calls of :func:`anygeometry.plan_intersections` (opt-in).

After a small edit most steps of a plan have the inputs they had before. ``plan_intersections(..., reuse=store)`` with
an :class:`IntersectionReuse` remembers four steps by their COMPLETE input content and calculates only the others:

* ``face_pair``: the traces of two faces,
* ``axis_face``: a beam axis against a face,
* ``axis_axis``: two beam axes,
* ``arrangement``: the material arrangement of one face.

Contract. The plan is the plan of a call without the store, or the same refusal: the same values, content checksum and
shared objects, and the same :func:`encode_intersection_plan` bytes where a plan can be encoded (one with cuts of cones,
splines or oblique extrusions cannot). The two rare cases in which shared objects or the signs of zeros can differ are
described below ("One case is left"). Everything around these steps always runs: candidate search, member stations,
synchronisation of boundaries and members, contact checks, checksums, seals and the check that the model did not change.
Runtime diagnostics (counters, records, clocks) are not part of it: a reused step counts nothing.

Keys. A key is the SHA-256 of the exact encoding of everything the step reads: identifiers, float bits and types, array
bytes and flags, which places hold one object, tolerances and seam policy, plus the state of :func:`_environment`. The
encoder (:class:`_Encoder`) knows a closed list of exact types and all their fields (:func:`_record_types`). An input
outside it is calculated on every call and never stored; so is a step that raises or is cancelled.

Hidden inputs, one by one:

* Context variables of the package (R4 trims and angular patches, R3 stations, stored ruling join, junction bounds,
  sector incidence, open work scopes): any that is not at its default declines the whole call, also one of a module
  added later (:func:`_active_context`). If a cancellation callback changes a context variable, a module switch, a
  warning filter or the NumPy error state, nothing is reused or stored from there on.
* Tolerance policy, the seam-retry switch and the NumPy error state are part of every key. An error state that raises
  or calls back declines the whole call (:func:`_ineligible`), and so does a processor that does not round to nearest
  or that drops denormal numbers (:func:`_standard_arithmetic`).
* A cancellation callback that changes one of these, or the model's tolerance policy, ends reuse and storing.
* The seam policy, as resolved for the call from argument or environment, is part of the arrangement key.
* Curve provenance (``reversal_of``) is an encoded field, so part of the key. A path with an ``event`` or a source
  station is not audited: its step is calculated.
* Partial cylinders: the certificate of the boundary (``_default_partial_trim``) depends on vertex positions, loop
  incidence, holes and the parameterization of the face, and the records of reversed edges (``_reversals``) are found by
  object identity. Both are encoded together with the support and the boundaries, every field and every shared object.
  Their caches are not: they hold answers that follow from the encoded fields. ``AngularLoop._reader`` is the exception,
  a mark of who has read the loop. It is no part of the key: it only decides whether a setup proof
  (``_angular_setup_proof``) is kept, and a domain that has such a proof is not audited.
* A domain with ``_r4_binding`` or ``_angular_setup_proof`` (some full-turn cylinders) is not audited, nor are NURBS
  supports.
* Cones, extruded supports and Bezier paths: all their attributes are encoded, but for the inversion tables of a Bezier
  directrix, which follow from its control points (:func:`_record_types`).
* The plans of a cone with a plane, and of a cone or an extruded support with another curved support, come from caches
  that take ``0.0`` and ``-0.0`` for one number. If such a cache holds the plan of an equal pair with other signs of
  zero, a calculation uses that one; the step is then calculated and not stored (:func:`_guarded`). So a plan of cones
  depends on what the process met before, with a store as without one, and both have the same dependence: a store asks
  the caches only for pairs that the step asks for, too.
  One case is left, when a process has made more than 512 plans (or 256 directrices), so that the caches drop some.
  Whether a step asked for a plan is seen, but not for which one, nor in which order: if it did, the pair of its
  supports and the pairs of the branch curves in its input are looked up. Another plan may then be the next to be
  dropped. If that is one of an equal pair with other zeros, a later cut can have other signs of zero than without a
  store; if it is one that later cuts share, they can hold two equal supports instead of one, or the reverse.
* Model content: the pair step sees only the tolerance policy (:class:`_ToleranceOnly`); a pair that asks for more
  (coplanar faces, patches of one cylinder or cone) is calculated with the model and not stored. The other three
  steps get no model.
* The kernel's plan cache (``branch_algebra._cached_poly_plan``, 512 entries of the process): cuts of one plate with
  the patches of a pipe hold ONE quadric object from it, and the bytes of a plan show that. A reused cut takes the
  object from the same cache in the same order (:func:`_planned`), so it is shared as in a fresh plan, also when the
  cache is full. Cuts of cones and curved extrusions are treated in the same way (``quadric_algebra._cached_plan``).
  One case is left: a reused pair that has no cut does not enter the cache. If more than 512 other pairs
  of a pipe and a plate almost parallel to it lie between two patches of one pipe, such pairs among them, two cuts may
  hold two equal objects instead of one or the reverse. The bytes of the plan then differ from a full calculation; its
  values and the applied model do not (nothing reads that identity).
* A predicate or pair budget, topology-certified mode, a preparation epoch and warning filters that raise decline the
  whole call.
* Source code, NumPy, interpreter, machine and kernel backend are fixed in a process; for bytes they are the fingerprint.

Outside the contract: replacing functions or constants of the package at run time, and a calculation that fails for want
of memory or stack (``MemoryError``, ``RecursionError``): a reused step needs less of both. Also a process that has
calculated geometry with another rounding mode or without denormal numbers before, even if it has restored the setting:
the memo tables of the package (quadrature rules, bounds, constants) keep such values, so there a plan depends on that
history also without a store. A reused step then has the values of the process that calculated it. And a cancellation
callback that makes NumPy errors raise in the middle of a call: a table that a reused step did not build is then built
under that setting.

Cancellation. The callback is asked once for a reused step, more often for a calculated one. A plan with a store asks
it less often, so a callback that counts its calls can cancel one of the two and not the other.

Bytes. ``from_bytes`` finds damage and foreign installations, not forgery: whoever can write the bytes can write the
results in them. They are a cache between processes of one user, not a file format. Read only what your own program
wrote with ``to_bytes``.

Routes. The store works on the ordinary serial route. The existing-material, bounded, thread and process routes and
planning in an epoch are unchanged and leave the store alone; :attr:`IntersectionReuse.report` gives the reason.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
import contextvars
from dataclasses import dataclass, fields
from fractions import Fraction
from functools import lru_cache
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
    declined: str | None
    face_pair: ReuseCount
    axis_face: ReuseCount
    axis_axis: ReuseCount
    arrangement: ReuseCount


def _report(declined=None, counts=None):
    """A report of what is given; a kind without counts has none (no field defaults: see ``_package_digest``)."""
    counts = {} if counts is None else counts
    return IntersectionReuseReport(declined, *(ReuseCount(*counts.get(kind, ())) for kind in KINDS))


class IntersectionReuse:
    """A bounded store of finished planning steps for ``plan_intersections(..., reuse=store)``.

    ``max_bytes`` bounds the stored results (default 128 MiB); the entries whose last use is oldest are dropped first.
    One planning call uses a store at a time; a second one meanwhile calculates everything itself. ``to_bytes`` and
    ``from_bytes`` carry a store to another process of the same installation on the same machine.
    """
    __slots__ = ("_entries", "_size", "_max_bytes", "_lock", "_report", "_interim", "_new", "__weakref__")

    def __init__(self, *, max_bytes=DEFAULT_MAX_BYTES):
        if type(max_bytes) is not int or not 0 <= max_bytes < 1 << 62:
            raise GeometryError("max_bytes must be a non-negative integer")
        self._entries = OrderedDict()            # key -> (kind, immutable bytes), oldest use first
        self._size = 0
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._report = _report()
        self._interim = None                     # an _Interim
        self._new = {}                           # the keys that take_new has not given out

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
            self._new.clear()
            self._size = 0

    def to_bytes(self):
        """The store as bytes for :meth:`from_bytes` in another process of this installation."""
        with self._exclusive():
            return self._bytes()

    def take_new(self):
        """The steps calculated here since the last time, as bytes for :meth:`merge` in another process, or None.

        Steps that came with :meth:`from_bytes` or :meth:`merge` are not among them."""
        with self._exclusive():
            keys, self._new = self._new, {}
            entries = {key: self._entries[key] for key in keys if key in self._entries}
            return self._bytes(entries) if entries else None

    def merge(self, data):
        """Add the steps of :meth:`take_new` or :meth:`to_bytes` of another process; one that is here already stays.

        Raises like :meth:`from_bytes`, and then nothing was added. The limit of this store holds as always."""
        other = type(self).from_bytes(data)
        with self._exclusive():
            for key, (kind, packet) in other._entries.items():
                self._put(key, kind, packet)

    def _bytes(self, entries=None):
        entries = self._entries if entries is None else entries
        header = json.dumps({"schema": SCHEMA, "fingerprint": _fingerprint(), "max_bytes": self._max_bytes,
                             "entries": len(entries)}, sort_keys=True).encode("ascii")
        parts = [struct.pack("!I", len(header)), header]
        for key, (kind, packet) in entries.items():
            parts += struct.pack("!B32sQ", KINDS.index(kind), key, len(packet)), packet
        body = b"".join(parts)
        return _MAGIC + hashlib.sha256(body).digest() + body

    def send_interim(self, callback, seconds=3.):
        """During a planning call, ``callback(data)`` gets the steps so far, as :meth:`to_bytes` gives them.

        It is called when a step was stored and ``seconds`` have passed since the last time, or since this method was
        called; so a calculation that is stopped loses little more than that. It runs in the planning thread, in
        its own copy of the context of this registration, so context variables that it sets (NumPy's error state is one) stay
        there. What it raises ends the planning call, and so does a process-wide planning setting that it changes.
        ``None`` takes the callback away."""
        if callback is not None and not (callable(callback) and math.isfinite(seconds) and seconds >= 0):
            raise GeometryError("send_interim needs a callable and a finite number of seconds")
        self._interim = None if callback is None else _Interim(callback, float(seconds))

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

    @contextlib.contextmanager
    def _between_steps(self):
        """Within a planning call: the store is free for others, as if no call used it."""
        self._lock.release()
        try:
            yield
        finally:
            self._lock.acquire()

    def _put(self, key, kind, packet):
        size = len(packet) + _ENTRY_OVERHEAD
        if size > self._max_bytes or key in self._entries:
            return False
        entry, total = (kind, packet), self._size + size         # nothing to allocate between the next two lines
        self._entries[key] = entry
        self._size = total
        while self._size > self._max_bytes:
            dropped, (_, old) = self._entries.popitem(last=False)
            self._size -= len(old) + _ENTRY_OVERHEAD
            self._new.pop(dropped, None)
        return True

    def _drop(self, key):
        _, packet = self._entries.pop(key)
        self._size -= len(packet) + _ENTRY_OVERHEAD
        self._new.pop(key, None)

    def _opened(self):
        """The planner's entry, after its check for exactly this class: the report of an earlier call is taken away."""
        self._decline("planning ended before its steps")

    def _decline(self, reason):
        if not self._lock.locked():              # else the report belongs to the call that uses the store
            self._report = _report(reason)

    def _plan(self, model, policy, mode, native, plan, session_type=None):
        """``plan(session)`` with a session on this store, or ``plan(None)``, the call without a store."""
        reason = _ineligible(model, policy, mode, native)
        if reason is not None:
            self._decline(reason)
            return plan(None)
        if not self._lock.acquire(blocking=False):
            return plan(None)
        try:
            session = (session_type or _Session)(self, model.tolerance, model)
            try:
                return plan(session)
            except _InterimFailed as failure:
                raise failure.args[0]
            finally:
                self._report = _report(session.interrupted, session.counts)
        finally:
            self._lock.release()


class _Interim:
    """A registered interim callback. A new registration is a new object, so a call that still runs cannot revive it."""

    def __init__(self, callback, seconds):
        self.callback, self.seconds = callback, seconds
        self.context = contextvars.copy_context()
        self.wait()

    def wait(self):
        self.due = time.monotonic() + self.seconds


class _InterimFailed(BaseException):
    """The error of an interim callback on its way out: no handler of a refused step may take it for its own."""


class _Exclusive:
    def __init__(self, lock):
        self.lock = lock

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            raise IntersectionReuseRefused("the intersection reuse store is in use by a planning call")

    def __exit__(self, *_):
        self.lock.release()


# ------------------------------------------------------------------------------------------- fingerprint

def _package_files():
    root = Path(__file__).resolve().parent
    return root, sorted(path for path in root.rglob("*")
                        if path.suffix in (".py", ".pyd", ".so", ".dll", ".dylib") and path.is_file())


@lru_cache(maxsize=1)
def _package_digest():
    """The digest of the package files, once per process.

    The parallel planner takes stock of the state of every loaded module and refuses what it does not know. It knows an
    ``lru_cache``, not a list, and not a dataclass field whose default is an object."""
    root, files = _package_files()
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0"
                      + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _fingerprint():
    """What must be equal for bytes of one process to be valid in another one."""
    _, files = _package_files()
    now = time.time()
    if any(_LOADED < path.stat().st_mtime <= now for path in files):
        raise IntersectionReuseRefused("an ANYgeometry source file changed after this process loaded the package")
    from .backend import backend_info
    values = (SCHEMA, _package_digest(), np.__version__, json.dumps(np.__config__.CONFIG, sort_keys=True, default=str),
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


def _standard_arithmetic(one=1., tiny=2.**-60, half=.5, least=5e-324, normal=2.**-1022):
    """Whether the processor rounds to nearest and keeps denormal numbers, as operands and as results. Native code can
    set a thread otherwise. The arguments keep the compiler from calculating these."""
    return (one+tiny == one and one-tiny == one and -one-tiny == -one
            and least > 0. and least*one > 0. and normal*half > 0.)


def _same_context(first, second):
    """Whether two contexts hold the same objects. Their ``==`` would compare the caller's values, which can raise."""
    return len(first) == len(second) and all(
        variable in second and second[variable] is value for variable, value in first.items())


def _warnings_raise():
    """Whether a warning of a calculation could be an exception: a reused step would not raise it.

    A category of another package (pytest installs such a filter) is no ancestor of what the steps can issue."""
    filters = getattr(warnings, "_get_filters", lambda: warnings.filters)()
    issuers = sys.stdlib_module_names | {"numpy", "anygeometry"}
    return any(item[0] == "error" and item[2].__module__.partition(".")[0] in issuers for item in filters)


def _callback_settings():
    """What a cancellation callback could change besides context variables. NumPy before 2 keeps its error state in the
    thread, not in the context."""
    return _switches(), _warnings_raise(), np.geterr(), _standard_arithmetic()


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
    if not set(np.geterr().values()) <= {"ignore", "warn"}:
        # With "raise" a refusal depends on the tables that supports and plans have built already (the inversion of a
        # directrix, the floats of a plan): a reused step builds none, and a later step would meet the error instead.
        return "a NumPy error state that raises or calls back"
    if _warnings_raise():
        return "a warning filter that raises"
    if not _standard_arithmetic():
        return "a processor setting for rounding or denormal numbers"
    if not _domain_declaration_known():
        return "a changed declaration of the material domain"
    return None


# MaterialDomain: what a key holds, what must be empty, and pure instance caches of the held fields.
_DOMAIN_KEYED = ("face_id", "support", "boundaries", "_default_partial_trim", "_reversals")
_DOMAIN_EMPTY = ("_r4_binding", "_angular_setup_proof")
_DOMAIN_CACHES = ("_angular_chart_cache", "_exact_chart_cache", "_exact_boundary_cache", "_float_scale_cache")


def _domain_declaration_known():
    from .material_arrangement import MaterialDomain
    return {item.name for item in fields(MaterialDomain)} == {*_DOMAIN_KEYED, *_DOMAIN_EMPTY, *_DOMAIN_CACHES}


class _OutsideKey(BaseException):
    """A step read a part of the model that its key does not hold (never leaves this module)."""


class _ToleranceOnly:
    """The model as the pair step's key knows it. Reading anything else ends the attempt; ``touched`` tells it even
    if the exception is lost. The policy is read from the model each time: a callback can replace it."""
    __slots__ = ("_model", "touched")

    def __init__(self, model):
        self._model = model
        self.touched = False

    tolerance = property(lambda self: self._model.tolerance)

    def __getattr__(self, name):
        self.touched = True
        raise _OutsideKey(name)


# ------------------------------------------------------------------------------------------- exact values

class _Unaudited(Exception):
    """A value outside the audited exact types: the step is calculated and not stored."""


@dataclass(frozen=True, slots=True)
class _Record:
    """One audited record type: the fields that are encoded, the instance caches that are not, and whether a result
    may hold a new object of the type."""
    name: str
    held: tuple
    caches: tuple = ()
    derived: tuple = ()                          # attributes outside the declaration, encoded where present
    result: bool = True
    lazy: tuple = ()                             # caches outside the declaration, not encoded and not made


@lru_cache(maxsize=1)
def _record_types():
    """{exact class: :class:`_Record`}. A class whose declared fields are not the ones listed here is left out, so
    a field added later makes its values unaudited until it is reviewed."""
    from . import (arrangement_geometry, branch_algebra, branch_curves, cylinder_angular_lifts, exact_curves,
                   exact_predicates, extrusions, material_arrangement, plane_ruled, quadric_algebra, quadric_curves,
                   r4_angular_loop, r4_default_ordering, r4_native_partial_trim, r4_trim_membership, surfaces)
    trim = "face_id support origin frame sides heights radius boundary_error lower_cap_via holes"
    listed = (
        (surfaces.Plane, "origin u_vector v_vector", "", "normal", False),
        (surfaces.Cylinder, "origin axis radial_direction radius height start_angle sweep_angle", "",
         "_circumferential", False),
        (arrangement_geometry.LinePath, "start end"),
        (exact_curves.EllipticArc, "center u_vector v_vector start_angle sweep_angle reversal_of"),
        (exact_curves._CylinderSupport, "origin axis radial_direction radius height start_angle sweep_angle"),
        (exact_curves.CylinderIntersectionCurve,
         "first second start_angle sweep_angle branch parameterization transform reversal_of"),
        (plane_ruled.PlaneRuledSupport, "base directrix_vector ruling t0 length"),
        (arrangement_geometry.BezierPath, "controls"),
        (surfaces.Cone, "origin axis radial_direction radius_start radius_end height start_angle sweep_angle", "",
         "_circumferential", False),
        (surfaces.ExtrudedSurface, "directrix vector u_range v_range", "", "_vector _rate", False),
        # _inversion, _inversion_one: tables for finding a parameter, made of ``_array`` when first asked for
        (extrusions.BezierDirectrix, "controls", "", "_array origin normal", False, "_inversion _inversion_one"),
        (extrusions.EllipseDirectrix, "center u_vector v_vector start_angle sweep_angle", "",
         "_c _u _v origin normal", False),
        (quadric_algebra.RuledSupport, "origin axis radial_direction radius slope"),
        (quadric_algebra.EllipticRuledSupport, "origin u_vector v_vector axis"),
        (branch_algebra.BezierRuledSupport, "controls direction"),
        (quadric_curves.QuadricIntersectionCurve,
         "first second start_angle sweep_angle branch parameterization transform"),
        (quadric_algebra.QuadricSupport,
         "kind origin axis radius slope matrix linear constant u_vector v_vector"),
        # _inversions: answers of ``inverse`` by point and tolerance
        (branch_curves.BezierQuadricCurve, "first second start sweep branch parameterization transform",
         "_inversions"),
        (material_arrangement.ArrangementPath, "curve source_edge owners decomposition member_ids event"),
        (material_arrangement.ArrangementPoint, "position member_ids"),
        (material_arrangement.ArrangementCell, "outer holes"),
        (material_arrangement.MaterialArrangement, "face_id paths cells area world_tolerance native_area_tolerance "
         "support orientation certified"),
        # The certificates of partial cylinders and cones, only ever part of a key. Their caches hold enclosures and
        # bound loops, each a function of the held fields and its own key.
        (exact_predicates.Box, "lo hi", "", "", False),
        (cylinder_angular_lifts.ExactRay, "x y", "", "", False),
        (r4_default_ordering.StoredChart, "face_id support origin frame", "_binds _reversals", "", False),
        (r4_native_partial_trim.NativePartialLoop,
         "chart start radii corners metric_error boundary_error rulings_divisible", "", "", False),
        (r4_trim_membership.CylinderTrim, trim, "", "", False),
        (r4_trim_membership.AlgebraicChildTrim, trim, "", "", False),
        (r4_trim_membership.OrthogonalCylinderTrim, trim + " projected_loops", "", "", False),
        (r4_trim_membership.RationalChildTrim, trim + " caps rulings cap_definitions shortest_ruling_span", "", "",
         False),
        (r4_trim_membership.ConeTrim, "face_id support origin frame sides heights caps rulings boundary_error", "", "",
         False),
        (r4_angular_loop.AuthoredAngularLoops, "chart boundaries classifiers", "", "", False),
        (r4_angular_loop.AngularLoop, "chart spans metric_error", "_memo _trig_memo _reader", "", False),
        (r4_angular_loop._Span, "chart coefficients kind fold_side reference copy source scale widths split reverse "
         "alias alias_span", "_memo _lift_memo", "", False),
    )
    found = {}
    for cls, held, *rest in listed:
        caches, derived, result, lazy = (*rest, *("", "", True, "")[len(rest):])
        record = _Record(cls.__name__, tuple(held.split()), tuple(caches.split()), tuple(derived.split()), result,
                         tuple(lazy.split()))
        if {item.name for item in fields(cls)} == {*record.held, *record.caches}:
            found[cls] = record
    return found


@lru_cache(maxsize=1)
def _result_types():
    return {record.name: (cls, record) for cls, record in _record_types().items() if record.result}


class _Encoder:
    """Values of the closed exact types as a JSON tree with exact bits.

    Numbers, strings and tuples made only of them are values: they are written out wherever they occur. Records,
    arrays, lists and tuples that hold one of these are objects: ``objects`` lists them in the order in which they are
    finished, and a second occurrence refers to the first, so the tree also tells which places hold one object.
    ``inputs`` (:class:`_Inputs`) are objects of the step's operands; a result refers to them as ``["in", number]``.
    """

    def __init__(self, inputs=None):
        self.known = {} if inputs is None else inputs.places
        self.packing = inputs is not None
        self.objects = []                        # keeps every object of ``places`` alive, so an id stays its own
        self.places = {}                         # id of an object -> its place in ``objects``
        self.arrays = []
        self.plans = {}                          # the supports (first, second) of the branch curves met, by content
        self.nodes = 0
        self.records = _record_types()

    def encode(self, value):
        try:
            return self._node(value)[0]
        except (RecursionError, MemoryError) as error:       # a cycle, a chain too long for this encoder, no room
            raise _Unaudited from error

    def _node(self, value):
        """(tree, whether it is a plain value)."""
        self.nodes += 1
        if self.nodes > _NODE_LIMIT:
            raise _Unaudited
        kind = type(value)
        if value is None:
            return ["none"], True
        if kind is np.float64 or kind is float:
            if not math.isfinite(value):
                raise _Unaudited
            return ["float" if kind is float else "float64", float.hex(value)], True
        if kind is str or kind is bool or kind is int and -1 << 63 <= value < 1 << 63:
            return [kind.__name__, value], True
        if kind is np.int64 or kind is np.bool_:
            return ["scalar", value.dtype.str, int(value)], True
        if self.packing and (kind is Fraction or kind is np.ndarray):
            raise _Unaudited                     # no result holds one; :func:`_rebuild` does not know them
        if kind is Fraction:
            return ["fraction", f"{value.numerator:x}", f"{value.denominator:x}"], True
        for tag, places in (("in", self.known), ("ref", self.places)):
            place = places.get(id(value))
            if place is not None:
                return [tag, place], False
        if kind is tuple or kind is list:
            parts = [self._node(item) for item in value]
            if kind is tuple and all(plain for _, plain in parts):
                return ["tuple", [tree for tree, _ in parts]], True
            tree = ["row" if kind is tuple else "list", [tree for tree, _ in parts]]
        elif kind is np.ndarray:
            tree = self._array(value)
        elif kind in self.records:
            tree = self._record(value, self.records[kind])
        else:
            raise _Unaudited
        self.places[id(value)] = len(self.objects)
        self.objects.append(value)
        return tree, False

    def _array(self, value):
        if (value.dtype != np.dtype(float) or not value.flags.c_contiguous or not np.all(np.isfinite(value))
                or any(np.shares_memory(value, other, max_work=1000) for other in self.arrays)):
            raise _Unaudited
        self.arrays.append(value)
        return ["array", value.dtype.str, list(value.shape), value.tobytes().hex(), bool(value.flags.writeable)]

    def _record(self, value, record):
        held = [self._node(getattr(value, name))[0] for name in record.held]
        extra = vars(value).keys() - {*record.held, *record.caches, *record.lazy} if hasattr(value, "__dict__") else ()
        if (not set(extra) <= {*record.derived} or record.name == "ArrangementPath" and value.event is not None
                or record.name == "StoredChart" and value._reversals):
            raise _Unaudited
        held += [[name, self._node(getattr(value, name))[0]] for name in sorted(extra)]
        branch = record.name in ("BezierQuadricCurve", "QuadricIntersectionCurve")
        if branch and type(value.first).__name__ != "PlaneRuledSupport":     # else the cache's key holds the zeros
            self.plans.setdefault(repr((value.first, value.second)), (value.first, value.second))
        planned = (branch and self.packing and held[1][0] != "in"
                   and _planned(value.first, value.second) is value.second)
        return ["planned" if planned else "record", record.name, held]


def _planned(first, second):
    """The support object that every branch of a plane against one quadric takes from the kernel's plan cache. The
    pairs of a plate with the patches of one pipe hold ONE object that way, and a plan's bytes show it."""
    return _kernel_plan(first, second).second


def _kernel_plan(first, second):
    """The cached plan of a ruled support against a quadric or a surface."""
    from . import branch_algebra, quadric_algebra
    angular = type(first) in (quadric_algebra.RuledSupport, quadric_algebra.EllipticRuledSupport)
    return (quadric_algebra.get_plan if angular else branch_algebra.get_poly_plan)(first, second)


def _lookups():
    """How often the kernel's caches of plans, and of the directrices of their charts, have been asked."""
    from . import branch_algebra, quadric_algebra
    plans, polynomial, directrices = [sum(cache.cache_info()[:2]) for cache in (
        quadric_algebra._cached_plan, branch_algebra._cached_poly_plan, branch_algebra.directrix_of)]
    return plans + polynomial, directrices


def _guarded(supports, unpack, calculate, pack):
    """The last three functions of a step, for one that may ask the kernel's caches for the plans of ``supports()``.

    The caches take ``0.0`` and ``-0.0`` for one number. A calculation that gets the plan of an equal pair with other
    zeros has those, so its result does not follow from the key: it is not stored, and where it would get such a plan,
    nothing is reused. To look is to ask the caches, which moves and drops plans. So a packet begins with what its
    calculation asked for (1: plans, 2: directrices): nothing else is looked up, and only after the calculation or
    instead of it."""
    asked = [0]

    def run():
        before = _lookups()
        result = calculate()
        now = _lookups()
        asked[0] = (now[0] != before[0]) + 2*(now[1] != before[1])
        return result

    def check(asked):
        for first, second in supports() if asked else ():
            _own_plan(first, second, asked)

    def packed(result):
        packet = pack(result)                    # first: a step that read the model asked for no plan of its supports
        check(asked[0])
        return bytes(asked) + packet

    def unpacked(packet):
        if packet[:1] not in (b"\0", b"\1", b"\2", b"\3"):
            raise _Unaudited
        check(packet[0])
        return unpack(packet[1:])
    return unpacked, run, packed


def _own_plan(first, second, asked):
    """Refuses a pair of supports for which the kernel's caches hold an equal pair with other signs of zero."""
    from .branch_algebra import BezierRuledSupport, directrix_of
    from .quadric_algebra import QuadricSupport, _aligned, number_bits
    try:
        second = QuadricSupport.from_surface(second)
        held, own = [], []
        if asked & 1:
            plan = _kernel_plan(first, second)
            held += plan.first, plan.second
            own += first, second if type(first) is BezierRuledSupport else _aligned(first, second)
        if asked & 2 and type(first) is BezierRuledSupport:
            held.append(directrix_of(first, number_bits(first)).controls)
            own.append(first.controls)
    except Exception as error:                   # the step meets it itself
        raise _Unaudited from error
    if repr(held) != repr(own):
        raise _Unaudited


def _pair_supports(one, two):
    """[(first, second)] of the plan that the kernel makes for two supports, looked up as the kernel does it.

    The order of the two and the choice of the first are those of ``cone_support`` and ``extruded_pair_support``."""
    from .branch_algebra import BezierRuledSupport
    from .extruded_pair_supports import _bezier_wall, _parabolic
    from .quadric_algebra import ruled_support
    from .quadric_supports import _prefer_first
    from .surfaces import Cone, ExtrudedSurface, Plane
    kinds = {type(one), type(two)}
    if not kinds & {Cone, ExtrudedSurface} or kinds == {Plane, ExtrudedSurface}:
        return []                                # no such plan, or one whose key holds the signs of the zeros
    if type(one) is not (ExtrudedSurface if ExtrudedSurface in kinds else Cone):
        one, two = two, one
    try:
        if _bezier_wall(one) or _parabolic(one) and _parabolic(two) and not _bezier_wall(two):
            return [(BezierRuledSupport.from_surface(one), two)]
        if _bezier_wall(two):
            return [(BezierRuledSupport.from_surface(two), one)]
        if _parabolic(one) or type(two) is not Plane and not _parabolic(two) and not _prefer_first(one, two):
            one, two = two, one
        return [(ruled_support(one), two)]
    except Exception as error:                   # the step meets it itself
        raise _Unaudited from error


class _Inputs:
    """The objects of the operands (``objects`` of their encoders), which a stored result refers to by number."""

    def __init__(self, *operands):
        self.objects = [item for objects in operands for item in objects]
        self.places = {}
        for place, item in enumerate(self.objects):
            self.places.setdefault(id(item), place)


_NOTHING = _Inputs()


def _text(tree):
    try:
        return json.dumps(tree, separators=(",", ":")).encode("ascii")
    except MemoryError as error:                 # remembering a step must not cost its result
        raise _Unaudited from error


def _digest(value):
    """(SHA-256 of the exact content of ``value``, its encoder)."""
    encoder = _Encoder()
    return hashlib.sha256(_text(encoder.encode(value))).digest(), encoder


def _pack(result, inputs=_NOTHING):
    """``result`` as bytes; objects of ``inputs`` in it are written as references."""
    return _text(_Encoder(inputs).encode(result))


def _unpack(packet, inputs=_NOTHING):
    """The result with the live input objects in the places they had, checked by encoding it again."""
    try:
        tree = json.loads(packet)
        value = _rebuild(tree, inputs.objects, [], _result_types())
    except _Unaudited:
        raise
    except Exception as error:
        raise _Unaudited from error
    if _Encoder(inputs).encode(value) != tree:
        raise _Unaudited
    return value


def _rebuild(tree, inputs, memo, classes):
    tag = tree[0]
    if tag == "none":
        return None
    if tag == "float" or tag == "float64":
        return float.fromhex(tree[1]) if tag == "float" else np.float64(float.fromhex(tree[1]))
    if tag in ("str", "int", "bool"):
        return tree[1]
    if tag == "scalar":
        return np.dtype(tree[1]).type(tree[2])
    if tag == "in" or tag == "ref":
        if tree[1] < 0:
            raise _Unaudited
        return (inputs if tag == "in" else memo)[tree[1]]
    if tag == "tuple":
        return tuple([_rebuild(part, inputs, memo, classes) for part in tree[1]])
    if tag == "row" or tag == "list":
        value = [_rebuild(part, inputs, memo, classes) for part in tree[1]]
        value = tuple(value) if tag == "row" else value
    elif tag == "record" or tag == "planned":
        cls, record = classes[tree[1]]
        held = dict(zip(record.held, [_rebuild(part, inputs, memo, classes) for part in tree[2]], strict=True))
        if tag == "planned":
            shared = _planned(held["first"], held["second"])
            if tree[2][1][0] != "ref":
                memo[-1] = shared                # the support is the object finished last: ``first`` comes before it
            held["second"] = shared
        # Not the constructor: the value was made and checked by the kernel, some of them without one.
        value = object.__new__(cls)
        for name, item in held.items():
            object.__setattr__(value, name, item)
        for name in record.caches:
            object.__setattr__(value, name, {})
    else:
        raise _Unaudited
    memo.append(value)
    return value


def _number(value):
    """Type and bits of a float."""
    if type(value) is float and math.isfinite(value):
        return b"f" + struct.pack("!d", value)
    if type(value) is np.float64 and np.isfinite(value):
        return b"n" + struct.pack("!d", value)
    raise _Unaudited


def _numbers(packet):
    """The values of joined :func:`_number` packets, which holds finite ones only."""
    values = [{b"f": float, b"n": np.float64}[kind](value) for kind, value in struct.iter_unpack("!cd", packet)]
    if not all(map(math.isfinite, values)):
        raise _Unaudited
    return values


def _line(curve):
    """The six coordinates of a straight path, or None for any other curve or coordinate container."""
    from .arrangement_geometry import LinePath
    if type(curve) is LinePath and all(type(end) is tuple and len(end) == 3 for end in (curve.start, curve.end)):
        return b"".join(map(_number, curve.start + curve.end))
    return None


def _curve_types():
    """The curves whose steps are reused (exact types). They hold tuples of floats and the curve they reverse."""
    from .arrangement_geometry import BezierPath, LinePath
    from .exact_curves import EllipticArc
    return LinePath, EllipticArc, BezierPath


def _curve_chain(curve):
    """``curve`` and the curves it reads backwards."""
    allowed = _curve_types()
    while curve is not None:
        if type(curve) not in allowed:
            raise _Unaudited
        yield curve
        curve = getattr(curve, "reversal_of", None)


def _domain_content(domain):
    """Everything a step can read of an admitted domain, or what the rest is derived from."""
    from .material_arrangement import MaterialDomain
    from .surfaces import Cone, Cylinder, ExtrudedSurface, Plane
    if (type(domain) is not MaterialDomain or type(domain.support) not in (Plane, Cylinder, Cone, ExtrudedSurface)
            or any(getattr(domain, name) is not None for name in _DOMAIN_EMPTY)):
        raise _Unaudited
    if type(domain.support) is Plane:
        domain.support.normal                   # a cached derived value: always there, so it cannot vary the key
    return tuple(getattr(domain, name) for name in _DOMAIN_KEYED)


# ------------------------------------------------------------------------------------------- the session

class _Session:
    """One planning call on a store."""

    def __init__(self, store, tolerance, model=None):
        self.store = store
        self.model = model
        self.tolerance = tolerance
        self.interrupted = None
        self.counts = {kind: [0, 0, 0] for kind in KINDS}
        self.switches = _switches()
        self.settings = _callback_settings()
        self.environment = self._environment()
        self.domains = {}                        # face id -> (domain, digest or None, its encoder)
        self.curves = {}                         # id of a curve -> (curve, digest or None)

    def _environment(self):
        """Everything outside the operands that a step may read."""
        policy = b"".join(_number(getattr(self.tolerance, item.name)) for item in fields(self.tolerance))
        return hashlib.sha256(policy + repr((self.switches, sorted(np.geterr().items()))).encode()).digest()

    def poll(self, callback):
        """The caller's cancellation callback; one that changes a hidden input ends reuse and storing for this call."""
        before = contextvars.copy_context()
        try:
            return bool(callback())
        finally:                                 # also when it fails: the caller of this step may go on
            if self.interrupted is None and (
                    not _same_context(before, contextvars.copy_context()) or _callback_settings() != self.settings
                    or self.model is not None and self.model.tolerance is not self.tolerance):
                self.interrupted = "the cancellation callback changed a planning setting"

    def _send_interim(self, interim):
        """Called after a stored step; looks at the clock only, except once in a while."""
        if time.monotonic() >= interim.due:
            data = self.store._bytes()
            try:
                self.poll(lambda: (interim.context.run(interim.callback, data), False)[1])
            except Exception as error:
                raise _InterimFailed(error) from None
            if self.interrupted is not None:                     # the steps before and after would not fit together
                raise _InterimFailed(GeometryError("the interim callback changed a planning setting"))
            interim.wait()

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
            stored = False
            try:
                stored = self.store._put(key, kind, pack(result))
            except (_Unaudited, MemoryError):
                pass
            counts[2] += stored
            if stored:
                self.store._new[key] = None
            interim = self.store._interim        # read once: another thread may take it away
            if stored and interim is not None:
                self._send_interim(interim)
        return result

    # operand digests, once per call ------------------------------------------------------------------------

    def _domain(self, domain):
        known = self.domains.get(domain.face_id)
        if known is None or known[0] is not domain:
            try:
                digest, encoder = _digest(_domain_content(domain))
            except _Unaudited:
                digest = encoder = None
            known = self.domains[domain.face_id] = domain, digest, encoder
        return known[1:]

    def _curve(self, curve):
        known = self.curves.get(id(curve))
        if known is None:
            try:
                digest = _line(curve)
                if digest is None:
                    for _ in _curve_chain(curve):
                        pass
                    digest, _ = _digest(curve)
            except _Unaudited:
                digest = None
            known = self.curves[id(curve)] = curve, digest          # the curve is kept, so its id stays its own
        return known[1]

    # the four steps ----------------------------------------------------------------------------------------

    def face_pair(self, first, second, model, tolerance, face_tolerances, check, calculate):
        """(curves, points) of two faces; ``calculate(source, points)`` returns the curves and appends the points."""
        from .runtime_diagnostics import _planning_transaction, _publish_planning
        (one, own), (two, other) = self._domain(first), self._domain(second)
        key = None
        if one is not None and two is not None:
            shared = sorted((own.places[item], other.places[item]) for item in own.places.keys() & other.places.keys())
            try:
                key = self._key("face_pair", first=one, second=two, shared=_text(shared), tolerance=_number(tolerance),
                                face_tolerances=b"".join(map(_number, face_tolerances)))
            except _Unaudited:
                pass
        audited = [False]

        def inputs():
            return _Inputs(own.objects, other.objects)

        def supports():
            return [*_pair_supports(first.support, second.support), *own.plans.values(), *other.plans.values()]

        def attempt():
            points = []
            if key is None:
                return calculate(model, points), points
            view = _ToleranceOnly(model)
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
            return _pack((curves, points), inputs())
        return self._step("face_pair", key, check,
                          *_guarded(supports, lambda packet: _unpack(packet, inputs()), attempt, pack))

    def axis_face(self, curve, domain, tolerance, check, calculate):
        """``calculate()`` -> (contacts, None) or (None, clipped parts), both tuples, for one axis and one face.

        Packets: ``H`` with the four numbers of each contact, ``L`` with the six of each straight part, else ``G``."""
        digest, encoder = self._domain(domain)
        axis = self._curve(curve)
        key = None
        if digest is not None and axis is not None:
            try:
                key = self._key("axis_face", curve=axis, domain=digest, tolerance=_number(tolerance))
            except _Unaudited:
                pass

        def axis_objects():
            return _Inputs(list(_curve_chain(curve)))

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
            for part in parts:
                if any(id(item) in encoder.places for item in _curve_chain(part)):
                    raise _Unaudited
            own = axis_objects()                 # a Bezier path that lies on the face as a whole is its own part
            lines = [None if id(part) in own.places else _line(part) for part in parts]
            return b"G" + _pack(parts, own) if None in lines else b"L" + b"".join(lines)

        def unpack(packet):
            if packet[:1] == b"H":
                return tuple((row[0], row[1:]) for row in _rows(packet[1:], 4)), None
            if packet[:1] == b"L":
                from .arrangement_geometry import LinePath
                return None, tuple(LinePath(row[:3], row[3:]) for row in _rows(packet[1:], 6))
            if packet[:1] != b"G":
                raise _Unaudited
            return None, _unpack(packet[1:], axis_objects())
        return self._step("axis_face", key, check, *_guarded(lambda: encoder.plans.values(), unpack, calculate, pack))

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
        from .material_arrangement import MaterialArrangement
        key = inputs = None
        try:
            # Encoded together, so that the key also holds which operands are one object.
            digest, encoder = _digest((_domain_content(domain), tuple(traces), tuple(points)))
            key = self._key("arrangement", inputs=digest, tolerance=_number(tolerance),
                            area_tolerance=_number(area_tolerance), seam_policy=seam_policy.encode())
            inputs = _Inputs(encoder.objects)
        except _Unaudited:
            pass

        def pack(result):
            if type(result) is not MaterialArrangement:
                raise _Unaudited
            return _pack(result, inputs)
        return self._step("arrangement", key, check, *_guarded(
            lambda: encoder.plans.values(), lambda packet: _unpack(packet, inputs), calculate, pack))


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
