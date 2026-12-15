"""Opt-in in-process thread dispatch of the pair and face stages of intersection planning.

PROTOTYPE (thread-design slice, 2026-11-10; Codex round-1 fixes 2026-11-11). Serial planning is the
default and is not changed. The route is selected only by ``ANYGEOMETRY_PLANNING_THREADS=<1..8>`` and
is useful only on a free-threaded interpreter (GIL off); on a GIL build it gives the same plan,
without speed-up.

Contract (see thread-design-note.md in the programme work folder):

* The threaded route returns exactly what the serial route returns (plan, deterministic counters,
  records), or planning runs on the serial route, or a typed ``GeometryError`` is raised. Planning runs on the
  serial route when the call is not eligible (``thread_stages`` returns ``None``), and when the threaded
  attempt ended with a PLAIN REFUSAL (``plan_with_threads``): its counters and records are discarded whole and
  planning is repeated serially, so the refusal carries serial's message, cause, counters and records by
  construction. The discarded attempt is visible only as the clock
  ``intersection_thread_discarded_attempt_time_ns``.
* The one decision (``_Attempt.verdict``) when the threaded attempt ended with an ordinary exception:
  (1) an interrupt observed anywhere in the attempt is raised;
  (2) otherwise the PLAIN-REFUSAL outcome, ONLY IF the exception is a plain refusal AND every stage of the
  attempt is finished, i.e. every thread whose start was attempted was joined (``running == 0``). A plain
  refusal is decided by where the exception comes from, not only by its type: it is a typed ``GeometryError``
  or ``_NotAudited`` (an unaudited stage input), and NO stage of the attempt ended with anything but its own
  task refusal - the ``GeometryError`` a stage builds from its lowest-index refused task is the only ordinary
  exception that may leave a stage without marking the attempt as failed. So a ``GeometryError`` raised by the
  route's own machinery (for example while it formats that refusal) is not a plain refusal, while a refusal
  of the planner's own code in the dispatching thread, between the stages, is one;
  (3) otherwise a typed ``GeometryError`` with the original exception as its cause, and nothing is planned:
  any exception of the route's own machinery, a task failure that is not a ``GeometryError``, a failed thread
  start, a crew that is not accounted, a failure while the successful attempt's diagnostics are published.
  The caller plans serially by unsetting the switch.
  The plain-refusal outcome is the serial repeat in ``plan_with_threads``. A ``ThreadStages.run`` called on its
  own has no serial route: there the plain refusal itself is re-raised, and (1) and (3) apply unchanged.
  ``plan_with_threads`` lets no ordinary exception of the attempt out except through this decision: the
  attempt's start-up, the publication after success, the decision itself and the discard clock are inside it,
  and ``thread_stages`` answers a failure of the eligibility test with a typed ``GeometryError``. (The serial
  repeat itself is the serial route: what it raises is serial's.)
  So a failure of the route never turns into a silent serial answer, and an interrupt that was lost in spite
  of the rules below can at worst become a typed refusal.
* ONE outer boundary. ``batch_intersections`` reaches the route only through its helper ``_thread_route``,
  which loads this module inside a handler (a failure to import it is a typed ``GeometryError``), and calls
  exactly two functions of it: ``validate_switches`` at the public entry and ``route`` at the dispatch.
  ``route`` owns everything else - eligibility, the threaded attempt, the decision, the serial repeat.
  Every refusal the route itself raises is a ``_RouteFailure`` (a ``GeometryError`` subclass): switch refusals,
  a failed eligibility test, a stage entered from a foreign thread or inside a worker, a failure while a stage
  reads its tasks or admits its inputs, "did not finish", "failed outside a geometry refusal", "could not
  start". A ``_RouteFailure`` is never a plain refusal, for any boundary: it passes through every decision
  unchanged, a stage does not wrap one that a task raised into its task refusal, and so a nested boundary (a
  stage or a planning call inside a task, a boundary inside a boundary) cannot turn it into a serial repeat.
  The texts of these refusals are built only from literals and from a class name that is checked to be an
  exact ``str``; building them cannot raise.
  The class itself lives in ``batch_intersections`` (``_ThreadRouteFailure``), so that the refusal "the route
  could not be loaded" carries the same provenance although this module is not there to define it.
  Every statement of the route is inside a handler that turns an ordinary exception into such a refusal:
  the reads of the switches (also the two in ``batch_intersections``), ``route``'s own preparation, the
  eligibility test, and the entry of a stage with its guards. Only ``plan(None)`` - the serial route - is
  called outside one, so that serial planning raises what it raises without the switch.
  Out of contract (owner, after review round 16): an allocation failure (``MemoryError``) inside or on entry to
  the route's own statements - also the few that stand outside a handler: raising a refusal that was just
  built, the empty-list return and the decision of a stage called on its own - and any failure BEFORE a guarded
  helper is entered, for example recursion exhaustion at the call of ``_thread_switch_set`` or ``_thread_route``.
  The route does not claim to guard a call instruction itself.
* The planner hands the stage its ordinary task list and its own serial task function through the
  existing ``_stages`` hook; this module only decides WHERE each task runs. Results are returned in
  task order, so everything assembled from them is assembled in the serial order.
* Every task runs in its own copy of the dispatching context with private runtime-diagnostics
  collectors and a root-isolation memo that is private to its worker thread. Counters and records
  are published to the caller's collectors in task order after the stage.
* A failed task stops the stage: tasks with a higher index are abandoned, the failure with the
  lowest index is raised with the serial wrapping (a ``GeometryError`` refusal then leads to the serial repeat
  above, any other task failure to the typed refusal).
  A ROUTE failure (``_RouteFailure``) of a task is not such a task failure and is not subject to "lowest index
  only": after the join the outcomes of ALL tasks that ran are scanned for one, as the interrupt slots are, and
  the lowest-index route failure is raised before any task failure. So the refusal of a lower-index task cannot
  hide a route failure that a higher-index task (already running) met, and cannot lead to a serial repeat
  after it. An ORDINARY failure of a higher-index task stays behind the lower-index one, as in serial planning,
  which never reaches that task.
* Not eligible: a ``cancellation_check`` on the policy (a callback's poll sequence cannot be
  reproduced from several threads), predicate or candidate-pair budgets (their refusal point is order
  dependent), a planning mode other than exact, an epoch/native plan, a face support other than a
  plane or a cylinder, an edge curve other than a straight line, a circular arc or an elliptic arc
  (exact types; these are what the shared-store audit and the identity runs cover), or an active
  tracing/work scope held in a context variable.
* Declined during the attempt (``_NotAudited``, then the serial repeat above): the EFFECTIVE stage
  inputs are checked by exact type, not only the authored model. Before the pair stage every face must
  have a ``MaterialDomain`` whose support is a plane or a cylinder and whose boundary curves are audited
  path curves; before the face stage every trace (pair traces and member inputs) must be an
  ``ArrangementPath`` with an audited path curve and every point an ``ArrangementPoint``.
* Cell normalisation runs inside the face task, directly after that face's arrangement, as in serial.
* Identity excludes clock values only: the ``*_time_ns`` counters and the record fields named in
  ``RECORD_CLOCK_FIELDS``. Every other counter and record value is part of the contract.
* The switch is validated at the public entry before any route is chosen (``validate_switches``): the value
  is unset, empty, ``0`` or exactly one of ``1`` .. ``8``, and it excludes the process-route switch.
* Interrupts (``KeyboardInterrupt`` / ``SystemExit``, any non-``Exception``) are never turned into a serial
  repeat: an interrupt observed anywhere in a stage of the attempt - recorded by a worker (task function,
  setup, bookkeeping, outcome storage; lowest task index first), met by the dispatching thread while it waits
  or in its cleanup - is raised instead of the ordinary exception the attempt ended with. An interrupt that
  propagates by itself is not caught at all. Every ``except`` of this module that can hold an interrupt records
  it as its first statement, the attempt record belongs to the thread that created it, and the context reset
  is inside the region whose ordinary failures go to the verdict.
  Out of contract: exceptions raised by trace or profile hooks INSIDE this module's own statements (a hook can
  raise before any statement, the recording one included), anything that happens in a worker thread after its
  last statement of this module, and an ordinary failure of an interpreter primitive at the very moment of an
  interrupt where no statement of this module observed the interrupt. Because of decision (3) above, what is
  lost there can become a typed refusal, not serial planning beside the failure - except where the hook itself
  raises a ``GeometryError``.
* The threads of a stage are owned by this module (``_Crew``), not by an executor: created -> started -> joined.
  The dispatcher creates every thread object before any runs, marks a thread as possibly running BEFORE it calls
  ``start()`` on it, and joins each one itself. A worker thread registers itself as its first statement and sets
  its ``done`` flag as its last. A stage counts as finished (``attempt.running`` goes down, the serial repeat
  becomes possible) only if the crew is ACCOUNTED: every thread whose start was attempted was joined by the
  dispatcher AND reached its last statement. A ``start()`` that raised, a join that raised, a thread that died
  before its first statement of ours or before its last: each leaves the crew unaccounted, ``running`` stays
  up, and the verdict gives a typed ``GeometryError`` (or an observed interrupt), never the serial repeat -
  also when the stage itself ended with a plain task refusal.
  Limit: what happens in a worker thread AFTER its last statement of this module - the return event of its main
  function and the frames of ``threading`` below it, where a trace or profile hook could still raise - is seen
  by no statement of this module. Such a thread is still joined before the stage counts as finished, so nothing
  of it runs beside a serial repeat; but an exception a hook raises there, an interrupt included, is not
  observed and is outside the interrupt rule (as the owner's limit says: the rule holds as far as a statement
  of this module observed the interrupt).
* Every handler of this module that can hold an interrupt records it as its FIRST statement - in the attempt
  (``note``) or in a preallocated slot of the worker - before it does anything else, the crew's own join loop
  included (source rule in the tests).
* No stage inside a worker of the route: a stage asked to run there refuses with a typed ``GeometryError``
  before it creates a thread, and a planning call there is not eligible for the thread route. Every worker of
  the route therefore belongs to the record whose verdict decides, and "workers may still run" cannot be lost in
  a task failure. "There" is decided by three markers (``_inside_task``):
  (a) the worker's OS thread ident in the module registry ``_WORKERS`` (ident -> the key of its crew slot): the
  thread adds itself as its first statements, inside the handler that records its failures; only the dispatcher
  of the SAME crew removes the entry, under the registry lock, after it has joined that thread, and only while
  the entry still is the key of that very slot - so no cleanup can erase the marker of a later thread that
  reuses the ident, in another stage or in another slot of the same crew.
  It holds from the thread's first statement until the thread is really gone, including finalizers of
  thread-local objects during the teardown of the thread state, and reads no ``threading`` registration, thread
  name or context. A thread that was not joined stays registered;
  (b) the worker thread's name - every crew thread carries the prefix ``anygeometry-plan`` from its
  construction, which covers the frames between the registration of the thread with ``threading`` and marker
  (a), including trace or profile hooks that ``threading`` installs there;
  (c) the task context - ``_IN_TASK`` is set in the copied context before the task body is entered, which
  covers any other thread or callback that inherits or copies a task's context.
  A thread that dies before marker (a) exists has no marker at its teardown; that is why such a thread leaves
  the crew unaccounted (above).
  Out of contract: re-entry from a tracing or profiling hook that is NOT caught by these markers (a hook that
  runs in a worker thread before ``threading`` has registered it, for example one installed for all threads
  below ``threading``); re-entry from an object finalizer or other callback during a worker thread's teardown
  that the ident registry cannot see (one that runs in another thread, or after the thread was joined); a worker
  thread that was renamed; and deliberate bypass of the guards (calling the private ``_run``, resetting a
  marker, replacing module globals).
* Whether an exception is an interrupt is decided on the object's real type (``_ordinary`` / ``_is``), never by
  ``isinstance``, which can run code of the exception object and fail before the interrupt is recorded.
* Inside a stage that ends normally the dispatcher still raises in this order: lowest-index worker interrupt,
  interrupt of the dispatching thread, ordinary machinery failure (lowest task index), lowest-index route
  failure of a task, lowest-index task failure with the serial wrapping.
"""
import contextvars
import os
import sys
import threading
from time import perf_counter_ns

from .errors import GeometryError
from . import runtime_diagnostics as _diagnostics
from .analytic_roots import _ROOT_MEMO
from .arrangement_geometry import LinePath
from .branch_curves import BezierQuadricCurve
from .curves import Arc, Straight
from .exact_curves import CylinderIntersectionCurve, EllipticArc
from .material_arrangement import ArrangementPath, ArrangementPoint, MaterialDomain
from .surfaces import Cylinder, Plane
# The provenance class of the route's own refusals. It is defined by the dispatching module, which exists before
# this module is loaded, so that a refusal to load this module has the same class.
from .batch_intersections import _ThreadRouteFailure as _RouteFailure

THREADS_ENVIRONMENT = 'ANYGEOMETRY_PLANNING_THREADS'
PROCESS_ENVIRONMENT = 'ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING'
MAX_THREADS = 8
# Record fields that hold a clock value, by record key: the only record contents outside the identity contract.
RECORD_CLOCK_FIELDS = {'arrangement_snap_fallback': ('seconds',)}
# What the shared-store audit and the identity runs cover (exact types, no subclasses). NURBS section
# curves use a validated shared runtime store; splines and the other exact curves were never run threaded.
_AUDITED_SUPPORTS = (Plane, Cylinder)
_AUDITED_EDGE_CURVES = (Straight, Arc, EllipticArc)
# Frozen curves that may reach a stage inside a domain boundary or a trace (exact types): what the audited
# edges freeze to and what the pair routes generated in the identity runs (census of the 570 captured N2c
# face inputs, 2026-11-11: LinePath, EllipticArc, CylinderIntersectionCurve, BezierQuadricCurve; their
# per-object stores are rows 1-5 of the object-store audit). QuadricIntersectionCurve was never run threaded.
_AUDITED_PATH_CURVES = (LinePath, EllipticArc, CylinderIntersectionCurve, BezierQuadricCurve)
# Context variables that hold a live mutable work/trace object while their scope is active. A task
# that inherited one would share it with other threads, so an active scope keeps planning serial.
_SCOPE_VARIABLES = (
    ('anygeometry.exact_predicates', '_TRACE'),
    ('anygeometry.curve_parameter_matching', '_ACTIVE_WORK'),
    ('anygeometry.cylinder_charts', '_binding_budget'),
    ('anygeometry.support_curves', '_RUNTIME_CACHE_BANK'),
    ('anygeometry._quad_bound_reuse', '_ACTIVE'),
    ('anygeometry.plane_nurbs', 'CURRENT_WORK'),
    ('anygeometry.nurbs_intersection_curve', '_OPERATIONS'),
    ('anygeometry.nurbs_intersection_curve', '_FACT_ISSUER'),
    ('anygeometry.curvilinear_reference_maps', '_CLOSED_FAN_SCOPE'),
    ('anygeometry.curvilinear_reference_maps', '_CLOSED_FAN_ACTIVE'),
    ('anygeometry.prepared_material_curvilinear', '_SAMPLING_ARITHMETIC'),
    ('anygeometry.prepared_material_curvilinear', '_SAMPLING_ARITHMETIC_ISSUER'),
    ('anygeometry.certified_hydrostatics._admission', '_ACTIVE'),
    ('anygeometry.certified_hydrostatics._ch3_verify_math', '_active'),
)
_PHASES = {'pair': 'intersection_support_and_clipping', 'face': 'intersection_arrangements'}


def requested_threads():
    """The thread count asked for by the environment; 0 means the serial route."""
    try:
        raw = os.environ.get(THREADS_ENVIRONMENT)
        if raw is None or raw in ('', '0'):
            return 0
        # Canonical spelling only ('1' .. '8'): no sign, padding, leading zero or other digit alphabet.
        if raw not in _THREAD_COUNTS:
            shown = repr(raw) if len(raw) <= 16 else repr(raw[:16]) + f'... ({len(raw)} characters)'
            raise _RouteFailure(
                f"{THREADS_ENVIRONMENT}={shown} is not supported (0 or unset: serial; 1..{MAX_THREADS}: threads)")
        return _THREAD_COUNTS[raw]
    except _RouteFailure:
        raise
    except Exception as exc:
        raise _refusal("the thread planning switch could not be read (" + _type_name(exc) + ")", exc)


_THREAD_COUNTS = {str(count): count for count in range(1, MAX_THREADS + 1)}


def validate_switches():
    """Typed refusal of an unsupported thread switch or of both parallel switches; called once per public
    planning call before any route (existing-material, bounded, process, thread, serial) is chosen."""
    threads = requested_threads()
    try:
        both = bool(threads) and os.environ.get(PROCESS_ENVIRONMENT) == '1'
    except Exception as exc:
        raise _refusal("the parallel planning switches could not be read (" + _type_name(exc) + ")", exc)
    if both:
        raise _RouteFailure(THREADS_ENVIRONMENT + " and " + PROCESS_ENVIRONMENT + " are mutually exclusive")


def _scope_active():
    for module_name, name in _SCOPE_VARIABLES:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        # A module that is still being imported (by this or another thread) may not have the variable yet;
        # a scope it would hold cannot be active then.
        variable = getattr(module, name, None)
        if variable is not None and variable.get() not in (None, ()):
            return True
    return False


def _audited_model(model):
    return (all(type(face.surface) in _AUDITED_SUPPORTS for face in model.faces.values())
            and all(type(edge.curve) in _AUDITED_EDGE_CURVES for edge in model.edges.values()))


def route(model, policy, mode, native, plan):
    """The single entry of the route at the dispatch: ``plan(stages)`` threaded where the call is eligible,
    ``plan(None)`` - the unchanged serial call - where it is not, or after a plain refusal of the attempt.

    Everything the route does before it plans is inside the handler; ``plan(None)`` is called outside it, so the
    serial route raises exactly what it raises without the switch.
    """
    try:
        stages = thread_stages(model, policy, mode, native)
        threaded = serial = None
        if stages is not None:
            def threaded():
                stages._verify_source_station()
                result = plan(stages)
                stages._verify_source_station()
                return result

            def serial():
                return plan(None)
    except _RouteFailure:
        raise
    except Exception as exc:
        raise _refusal("thread planning could not be prepared (" + _type_name(exc) + "); unset "
                       + THREADS_ENVIRONMENT + " to plan on the serial route", exc)
    if stages is None:
        return plan(None)
    return plan_with_threads(threaded, serial)


def thread_stages(model, policy, mode, native):
    """A stage dispatcher for this planning call, or None for the unchanged serial route."""
    validate_switches()
    threads = requested_threads()
    if not threads:
        return None
    try:
        if (mode != 'exact' or native is not None or policy.cancellation_check is not None
                or policy.max_predicates is not None or policy.max_candidate_pairs is not None
                or _inside_task() or _scope_active() or not _audited_model(model)):
            return None
        from ._planning_manifest import _RetainedChecks, _bind_inactive_r3_context
        from ._planning_qualification import QualificationDecline
        checks = _RetainedChecks()
        try:
            _bind_inactive_r3_context(checks)
        except Exception as exc:
            # A declined source-station binding is serial-only: the unchanged serial route, like the
            # conditions above. Anything else is a failure of the eligibility test (below).
            if _is(exc, QualificationDecline):
                return None
            raise
        stages = ThreadStages(threads)
        stages._source_station_checks = checks
        return stages
    except Exception as exc:
        # The eligibility test is the route's own machinery: its failure is a typed refusal, not a raw
        # exception and not a silent choice of route.
        raise _refusal("thread planning eligibility could not be decided (" + _type_name(exc) + "); unset "
                       + THREADS_ENVIRONMENT + " to plan on the serial route", exc)


_SUBTYPE = type.__subclasscheck__


def _is(exc, kind):
    """``exc`` is an instance of the plain class ``kind`` by its real type; runs no code of the object."""
    return _SUBTYPE(kind, type(exc))


def _ordinary(exc):
    """Not an interrupt: an ``Exception`` by its real type."""
    return _SUBTYPE(Exception, type(exc))


_TYPE_NAME = type.__dict__['__name__'].__get__


def _type_name(exc):
    """The name of the real class of ``exc`` as an exact ``str``, read from ``type`` itself (no code of the class,
    of its metaclass or of a ``str`` subclass stored as its name); a fixed word if that is not possible."""
    try:
        name = _TYPE_NAME(type(exc))
        return name if type(name) is str else 'exception'
    except Exception:
        return 'exception'


def _refusal(text, cause):
    """The typed refusal of the route (``_RouteFailure``), carrying what happened as its cause. ``text`` is
    built by the callers from literals, module constants and ``_type_name`` only."""
    error = _RouteFailure(text)
    error.__cause__ = cause
    return error


class _Attempt:
    """What the stages of one threaded attempt observed; the single owner of the interrupt rule (``verdict``).

    Written by its owner thread only (``note``, ``running``, ``closed``), except the per-task interrupt slots
    of a stage, each of which is written by the one worker that runs that task.
    """
    __slots__ = ('owner', 'worker_slots', 'dispatcher', 'running', 'closed', 'refusal', 'failed')

    def __init__(self):
        self.owner = threading.get_ident()
        self.worker_slots = []     # per stage: the list of worker interrupts by task index (None = none)
        self.dispatcher = None     # the first interrupt met by the owner thread itself
        self.running = 0           # stages of the owner whose crew was started and is not (yet) accounted
        self.closed = False        # set when the boundary has left the attempt; a closed attempt is not reused
        self.refusal = None        # the GeometryError a stage built from its lowest-index refused task
        self.failed = False        # a stage ended with something else, or the route failed after its stages

    def note(self, exc):
        """Remember an interrupt met by the owner thread (no allocation; ordinary exceptions are not kept)."""
        if self.dispatcher is None and not _ordinary(exc):
            self.dispatcher = exc

    def interrupt(self):
        for slots in self.worker_slots:
            for exc in slots:
                if exc is not None:
                    return exc
        return self.dispatcher

    def verdict(self, failure):
        """The one decision: what must be raised instead of the ordinary ``failure`` the attempt ended with, or
        None for the serial repeat.

        None (the serial repeat; a stage called on its own re-raises ``failure``) needs a plain refusal - a typed
        ``GeometryError`` or ``_NotAudited``, with no stage of the attempt having ended in anything but its own
        task refusal (``failed``) - AND every stage finished (all started threads joined). An observed interrupt
        is raised. Everything else - the route's own machinery failing, a task failure that is not a refusal,
        threads not accounted for - is a typed ``GeometryError`` with ``failure`` as its cause. Never raises.
        """
        interrupt = self.interrupt()
        if interrupt is not None:
            return interrupt
        if _is(failure, _RouteFailure):
            return failure               # already the route's typed refusal (also one of a nested boundary)
        if self.running:
            return _refusal("thread planning stage did not finish: its workers are not known to have "
                            "stopped, so planning is not repeated serially", failure)
        if not self.failed and (_is(failure, GeometryError) or _is(failure, _NotAudited)):
            return None
        return _refusal(
            "thread planning failed outside a geometry refusal (" + _type_name(failure) + "); planning is not "
            "repeated serially - unset " + THREADS_ENVIRONMENT + " to plan on the serial route", failure)


_ATTEMPT = contextvars.ContextVar('anygeometry_planning_thread_attempt', default=None)
# True in the context of a stage task (and of anything that inherits that context): no stage may start there.
_IN_TASK = contextvars.ContextVar('anygeometry_planning_thread_task', default=False)
# Name prefix of every pool thread of the route, given at construction: the thread is marked before it starts.
_WORKER_PREFIX = 'anygeometry-plan'


# The worker threads of the route that may still run Python code: OS thread ident -> the key (crew, slot) of the
# crew slot that owns the thread. Written by the thread itself as its first statements, removed only by the
# dispatcher of that crew after it has joined that thread. Every change is made under the lock and a removal
# compares the key by identity, so it cannot hit a later owner of a reused ident.
_WORKERS = {}
_WORKERS_LOCK = threading.Lock()

# Known limits of the ident registry, left to the per-thread identity redesign (owner, 0.4.7 gate class B,
# 2026-11-24): (1) a process forked from a worker of the route (e.g. in a thread-local finalizer) gives the
# surviving thread a fresh _MainThread under that worker's ident, which the reuse proof of _registered accepts;
# CPython documents fork from a multithreaded process as unsafe and the route does not support it. (2) a second
# interrupt that lands in the dispatcher's handler before ``join_interrupted`` is set can let shutdown remove
# the marks of threads that are still finishing. Accepted after Codex round 4 (owner, 2026-11-24; both also
# hold on 5e2e116): (3) a fork from any thread while another holds _WORKERS_LOCK leaves the child with a held
# lock, so a stage in that child can hang; (4) on CPython 3.11/3.12 an interrupted join can make the cleanup
# join return while a worker still runs (gh-90882), so the interrupt reaches the caller before that worker has
# ended; its mark is kept. New with the kept marks: (5) the entries of an interrupted crew keep that crew (its
# tasks and outcomes) alive until the OS reuses those idents, so memory grows with the number of interrupted
# stages.


class _Crew:
    """The threads of one stage, owned by this module: created -> started -> joined.

    Per thread (slot): ``attempted`` is set by the dispatcher before it calls ``start()``; ``entered`` (the ident)
    is set by the thread just before it registers itself; ``done`` is the thread's last statement; ``joined`` is
    set by the dispatcher when ``join()`` has returned. ``interrupts`` / ``machinery`` hold what a thread met
    outside a task. All lists are preallocated; a slot is written by one thread only.
    """

    def __init__(self, size, work, stopped, note=None):
        self.work, self.stopped = work, stopped
        self.note = _no_note if note is None else note       # where the dispatcher's own interrupts are recorded
        self.keys = [(self, slot) for slot in range(size)]    # registry values, compared by identity
        self.attempted = [False] * size
        self.entered = [None] * size
        self.done = [False] * size
        self.joined = [False] * size
        self.interrupts = [None] * size
        self.machinery = [None] * size
        # Set by the dispatcher when its join of this crew was interrupted: on CPython 3.11/3.12 such an
        # interrupt can mark a running worker stopped (gh-90882), so a later join proves nothing and the
        # registry entries are kept (fail closed; 0.4.7 gate class B, Codex round 3).
        self.join_interrupted = False
        # Every thread object exists, named, before any of them runs.
        # Not daemon threads, whatever the dispatcher is: like the executor's workers they are always joined.
        self.threads = [threading.Thread(target=self._main, args=(slot,), name=f'{_WORKER_PREFIX}_{slot}',
                                         daemon=False) for slot in range(size)]

    def _main(self, slot):
        try:
            ident = threading.get_ident()
            self.entered[slot] = ident       # published first, so that the entry below can always be removed
            with _WORKERS_LOCK:
                _WORKERS[ident] = self.keys[slot]    # from here on a stage refuses in this thread
            self.work()
        except Exception as exc:
            self.machinery[slot] = exc
            self.stopped.set()
        except BaseException as exc:
            self.interrupts[slot] = exc
            self.stopped.set()
        self.done[slot] = True               # last: a thread that never gets here leaves the crew unaccounted

    def start(self):
        for slot, thread in enumerate(self.threads):
            self.attempted[slot] = True      # before start(): from here on this thread may be running
            thread.start()

    def shutdown(self, wait=True):
        """Join every thread whose start was attempted; unmark the ones that are gone. Raises what a join met."""
        first = None
        for slot, thread in enumerate(self.threads):
            if self.attempted[slot] and not self.joined[slot]:
                try:
                    thread.join()
                    self.joined[slot] = True
                except BaseException as exc:
                    self.note(exc)           # first: an interrupt of a join is kept whatever follows here
                    if first is None or (_ordinary(first) and not _ordinary(exc)):
                        first = exc
        with _WORKERS_LOCK:
            for slot, ident in enumerate(self.entered):
                if (ident is not None and self.joined[slot] and not self.join_interrupted
                        and _WORKERS.get(ident) is self.keys[slot]):
                    del _WORKERS[ident]
        if first is not None:
            raise first

    def accounted(self):
        """Every thread whose start was attempted reached its last statement and was joined."""
        for slot, attempted in enumerate(self.attempted):
            if attempted and not (self.joined[slot] and self.done[slot]):
                return False
        return True


def _no_note(exc):
    """A crew used on its own records its dispatcher's interrupts nowhere (it only re-raises them)."""


def wait(crew):
    """Block until every thread of the crew has ended (the dispatcher's waiting point)."""
    for thread in crew.threads:
        thread.join()


def _inside_task():
    """In a worker thread of the route, or in (a copy of) the context of one of its tasks.

    The ident test comes first: it needs nothing but the module registry, so it also answers while the thread is
    being torn down (where ``threading.current_thread()`` would invent a dummy thread).
    """
    return (_registered(threading.get_ident()) or _IN_TASK.get()
            or threading.current_thread().name.startswith(_WORKER_PREFIX))


_MISSING = object()


def _registered(ident, active=None):
    """The registry marks this thread, unless it is proven to belong to a later thread that reused the ident.

    An entry outlives its worker until the dispatcher has joined that thread, and meanwhile the OS may give the
    ident to a new thread (glibc reuses idents at once). The proof is ``threading._active`` holding, for this
    ident, a live Thread object (not a _DummyThread) other than the crew slot's own thread that reports this
    ident: that object exists only for a thread
    that ``threading`` started and that is running now. Anything else keeps the mark (fail closed): a worker in
    teardown (no longer in ``_active``), a native thread, an entry that is not a (crew, slot) key, a present
    ``None``. No lock is taken and no thread is joined or probed (0.4.7 gate class B, Codex review of 43f7810).
    """
    entry = _WORKERS.get(ident, _MISSING)
    if entry is _MISSING:
        return False
    try:
        crew, slot = entry
        own = crew.threads[slot] if type(crew) is _Crew else None
    except Exception:
        return True
    if own is None:
        return True
    current = (threading._active if active is None else active).get(ident)
    # A _DummyThread is no proof: current_thread() registers one under a worker's own ident when a thread-local
    # finalizer runs after the worker left _active (Codex round 2 on a0c16be). The object must also report
    # this ident.
    proof = (isinstance(current, threading.Thread) and not isinstance(current, threading._DummyThread)
             and current is not own and current.ident == ident)
    return not proof


def plan_with_threads(threaded, serial):
    """``threaded()`` with its diagnostics published on success; after a plain refusal the result of ``serial()``;
    after any other failure of the attempt a typed ``GeometryError`` (``_Attempt.verdict``).

    The attempt runs under private collectors. A refusal of the attempt may have counted work the serial route
    never reaches and may come from another task than serial's first failure, so nothing of it is kept: after a
    plain refusal the serial route is run from the start and decides alone.
    ``KeyboardInterrupt`` and ``SystemExit`` pass through, and an interrupt observed anywhere in the attempt is
    raised instead of the ordinary exception the attempt ended with. No ordinary exception of the attempt -
    its start-up, the stages, the publication after success, the decision itself - leaves this function except
    as the typed refusal; only ``serial()`` raises what the serial route raises.
    """
    attempt = failure = start = plan = None
    try:
        start = perf_counter_ns()
        attempt = _Attempt()
        token = _ATTEMPT.set(attempt)
        try:
            try:
                with _diagnostics._planning_transaction() as collected:
                    plan = threaded()
            except BaseException as exc:
                attempt.note(exc)        # whatever leaves the attempt, before the cleanup below can replace it
                raise
        finally:
            attempt.closed = True
            _ATTEMPT.reset(token)
        attempt.failed = True            # the stages are over: what fails from here on is the route, not geometry
        _diagnostics._publish_planning(collected)
    except Exception as exc:             # also an ordinary failure of the start-up, the context reset, the publication
        failure = exc
    if failure is None:
        return plan
    # Outside the handler, so what follows has no threaded context. The one place that decides.
    try:
        if attempt is None:
            instead = _refusal("thread planning could not start (" + _type_name(failure) + "); unset "
                               + THREADS_ENVIRONMENT + " to plan on the serial route", failure)
        else:
            instead = attempt.verdict(failure)
        if instead is None:
            _diagnostics._increment('intersection_thread_discarded_attempt_time_ns', perf_counter_ns() - start)
    except Exception as exc:             # the decision or its clock failed: still the typed refusal, no repeat
        instead = _refusal("thread planning failed while its outcome was decided; planning is not repeated "
                           "serially", exc)
    if instead is not None:
        raise instead
    return serial()


class _NotAudited(Exception):
    """A stage input is outside the audited exact types: the attempt is dropped for the serial route.

    Deliberately not a GeometryError: it is never an answer about the geometry and never reaches a caller
    (``plan_with_threads`` repeats planning serially).
    """


def _audited_paths(paths):
    return all(type(path) is ArrangementPath and type(path.curve) in _AUDITED_PATH_CURVES for path in paths)


class _Abandoned(BaseException):
    """A task stopped because an earlier task failed or the dispatcher is unwinding."""


class ThreadStages:
    in_process = True

    def __init__(self, threads):
        self.threads = threads
        self._local = threading.local()
        self._owner = threading.get_ident()
        self._source_station_checks = None

    def _verify_source_station(self):
        if self._source_station_checks is None:
            return
        from ._planning_qualification import QualificationDecline
        try:
            self._source_station_checks.verify()
        except Exception as exc:
            if _is(exc, QualificationDecline):
                raise _NotAudited('source-station state changed during thread planning') from exc
            raise

    def check_deadline(self):
        # No caller callback exists on this route (a policy with one is not eligible).
        return None

    def admit_domains(self, domains, boundary_only):
        """Before the pair stage: every face has an audited effective material domain."""
        try:
            if boundary_only:
                raise _NotAudited('a face without a material domain')
            for domain in domains.values():
                if (type(domain) is not MaterialDomain or type(domain.support) not in _AUDITED_SUPPORTS
                        or not all(_audited_paths(loop) for loop in domain.boundaries)):
                    raise _NotAudited('material domain outside the audited supports and boundary curves')
        except _NotAudited:
            raise
        except Exception as exc:         # the admission itself failed: the route's failure, not an unaudited input
            raise _refusal("thread planning stage could not admit its domains (" + _type_name(exc) + ")", exc)

    def admit_face_inputs(self, traces, points):
        """Before the face stage: pair traces, member inputs and points are of audited exact types."""
        try:
            if not all(_audited_paths(paths) for paths in traces.values()):
                raise _NotAudited('trace outside the audited path curves')
            if not all(type(point) is ArrangementPoint for found in points.values() for point in found):
                raise _NotAudited('point input of an unaudited type')
        except _NotAudited:
            raise
        except Exception as exc:
            raise _refusal("thread planning stage could not admit its face inputs (" + _type_name(exc) + ")", exc)

    def run(self, kind, tasks, serial):
        self._verify_source_station()
        # The entry of a stage - its guards, reading the task list, finding the attempt record - is the route's
        # own code: whatever fails here is a route failure, never a refusal of geometry.
        try:
            if threading.get_ident() != self._owner:
                raise _RouteFailure("thread planning stage entered from a foreign thread")
            if _inside_task():
                # Before any thread exists: a nested stage would have workers that the outer verdict cannot see.
                raise _RouteFailure("thread planning stage inside a task of another stage is not supported")
            try:
                tasks = list(tasks)
            except Exception as exc:     # reading the task list is the route's own step, not a task
                raise _refusal("thread planning stage could not read its tasks (" + _type_name(exc) + ")", exc)
            attempt = _ATTEMPT.get()
            # The boundary's attempt is used only by the thread that owns it and only while it is open; a stage
            # called on its own, from another thread or after the boundary has left gets a record of its own
            # and applies the same rule here.
            own = attempt is None or attempt.closed or attempt.owner != threading.get_ident()
            if own:
                attempt = _Attempt()
        except _RouteFailure:
            raise
        except Exception as exc:
            raise _refusal("thread planning stage could not be entered (" + _type_name(exc) + ")", exc)
        if not tasks:
            return []
        try:
            return self._run(kind, tasks, serial, attempt)
        except BaseException as exc:
            attempt.note(exc)                # whatever leaves a stage is recorded, also if a caller swallows it
            if _ordinary(exc) and exc is not attempt.refusal:
                attempt.failed = True        # anything but the stage's own task refusal: never a plain refusal
            if not own or not _ordinary(exc):
                raise
            failure = exc
        # Called on its own: the same decision; there is no serial route here, so a plain refusal is re-raised.
        instead = attempt.verdict(failure)
        raise instead if instead is not None else failure

    def _run(self, kind, tasks, serial, attempt):
        phase = _PHASES[kind]
        count = len(tasks)
        outcomes = [None] * count
        stopped = threading.Event()
        lock = threading.Lock()
        first_failure = [count]
        # Per task index, preallocated so that recording needs no allocation: a KeyboardInterrupt / SystemExit
        # (any non-Exception) seen anywhere in that task's worker, and an ordinary exception of the worker
        # machinery outside the task function (setup, bookkeeping, outcome storage).
        interrupts = [None] * count
        machinery = [None] * count
        attempt.worker_slots.append(interrupts)
        parent = contextvars.copy_context()

        def execute(index):
            # Nothing of a task leaves a worker: whatever happens is recorded and judged after the join.
            try:
                if stopped.is_set() or index > first_failure[0]:
                    return
                context = parent.copy()
                context.run(_IN_TASK.set, True)      # marked before the body is entered (its call event included)
                context.run(body, index)
            except Exception as exc:
                machinery[index] = exc
                stopped.set()
            except BaseException as exc:
                interrupts[index] = exc
                stopped.set()

        def work():
            # One crew thread: take the next task in cost order until none is left or the stage is stopped.
            while not stopped.is_set():
                with lock:
                    position = cursor[0]
                    if position >= count:
                        return
                    cursor[0] = position + 1
                execute(order[position])

        def body(index):
            def check():
                if stopped.is_set() or index > first_failure[0]:
                    raise _Abandoned()
            counters, records = {}, {}
            _diagnostics._COLLECTORS.set((counters,))
            _diagnostics._RECORD_COLLECTORS.set((records,))
            memo = getattr(self._local, 'memo', None)
            if memo is None:
                memo = self._local.memo = {}
            _ROOT_MEMO.set(memo)
            start = perf_counter_ns()
            try:
                value, error = serial(tasks[index], check=check), None
            except _Abandoned:
                return
            except Exception as exc:          # a task failure: reported in serial order by the dispatcher
                value, error = None, exc
                with lock:
                    if index < first_failure[0]:
                        first_failure[0] = index
            # A non-Exception out of the task function (an interrupt) goes to execute, like one raised by the
            # setup above or the bookkeeping below.
            counters[phase + '_time_ns'] = counters.get(phase + '_time_ns', 0) + perf_counter_ns() - start
            outcomes[index] = (value, error, dict(counters=counters, records=records))

        order = sorted(range(count), key=lambda i: (-float(tasks[i].get('cost', 0.)), i))
        cursor = [0]
        start = perf_counter_ns()
        crew = _Crew(min(self.threads, count), work, stopped, attempt.note)     # nothing runs yet
        attempt.worker_slots.append(crew.interrupts)
        held = None              # what the dispatching thread itself met; judged after the join
        attempt.running += 1
        try:
            try:
                started = False
                crew.start()
                started = True
                wait(crew)
            except BaseException as exc:
                attempt.note(exc)        # first of all: an interrupt is kept whatever the cleanup below does
                held = exc
                if started:              # the join itself was interrupted (a failed start() joined nothing)
                    crew.join_interrupted = True
                stopped.set()
            finally:
                crew.shutdown(wait=True)
                # The stage is finished only if every thread whose start was attempted has reached its last
                # statement and was joined here: then nothing of this stage can run any more.
                if crew.accounted():
                    attempt.running -= 1
        except BaseException as exc:     # the cleanup itself failed or was interrupted: verdict decides
            attempt.note(exc)
            raise
        for exc in (*interrupts, *crew.interrupts):   # 1. the lowest-index interrupt of a worker
            if exc is not None:
                raise exc
        if held is not None and not _ordinary(held):   # 2. an interrupt of the dispatching thread
            raise held
        for exc in (*machinery, *crew.machinery):    # 3. an ordinary machinery failure
            if exc is not None:
                raise exc
        if held is not None:
            raise held
        if not crew.accounted():
            # A thread died outside our statements, or was not joined: running stays up, the verdict refuses.
            raise RuntimeError("thread planning stage lost track of a worker thread")
        # 4. a route failure of ANY task that ran (also one above the lowest failed index, which was running when
        # that task failed): it is the route that failed, so no task refusal may stand in front of it.
        for outcome in outcomes:
            if outcome is not None and outcome[1] is not None and _is(outcome[1], _RouteFailure):
                raise outcome[1]
        _diagnostics._increment(f'intersection_thread_{kind}_stage_time_ns', perf_counter_ns() - start)
        failed = first_failure[0]
        for index in range(min(failed + 1, count)):
            _diagnostics._publish_planning(outcomes[index][2])
        if failed < count:
            error = outcomes[failed][1]
            if _is(error, GeometryError) and not _is(error, _RouteFailure):
                task = tasks[failed]
                if kind == 'pair':
                    refusal = GeometryError(f"intersection batch face:{task['first']}/face:{task['second']}: {error}")
                else:
                    refusal = GeometryError(f"intersection material arrangement face:{task['face']}: {error}")
                refusal.__cause__ = error
                # Provenance: this object, and nothing else that leaves the stage, is a plain task refusal.
                attempt.refusal = refusal
                raise refusal
            raise error
        return [outcome[0] for outcome in outcomes]
