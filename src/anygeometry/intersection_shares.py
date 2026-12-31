"""The steps of an intersection plan, divided among several processes.

A plan calculates every step in one process. Each step that an :class:`~anygeometry.IntersectionReuse` holds already is
not calculated again, so other processes can calculate steps beforehand: each one a share, each into a store of its own.
The stores are joined with :meth:`~anygeometry.IntersectionReuse.merge`, and then
:func:`~anygeometry.plan_intersections` runs as always, with all that :class:`~anygeometry.IntersectionReuse` says about it. The plan therefore depends on nothing in this module: a step that
is missing, or was found under another key, is calculated there, and a model that is refused is refused there.

There are two stages, because the arrangement of a face depends on all crossings of that face::

    share_intersection_steps(model, operands, policy=policy, reuse=store, stage="crossings", share=share)
    ...                                   # every process gets the steps of the others: take_new() and merge()
    share_intersection_steps(model, operands, policy=policy, reuse=store, stage="arrangements", share=share)

``share(costs)`` gets the keys of the steps that ``reuse`` lacks, with an estimate of the time of each in seconds. It
returns an iterable of the keys to calculate; the next one is asked for when the last one is done, so several processes
can take them from one queue. Between two steps ``reuse`` is free: the iterable may call ``take_new`` and ``merge`` itself.
Contacts between two beams are cheap and are left to the plan.
"""
from __future__ import annotations

from types import GeneratorType

from .errors import GeometryError
from .intersection_reuse import IntersectionReuse, _Session

__all__ = ("share_intersection_steps",)

class _Listing(_Session):
    """Collects the missing steps of one stage instead of calculating them."""

    stage = None
    lists_only = True
    estimate = 0.

    def __init__(self, *args):
        super().__init__(*args)
        self.missing = {}                        # key -> (estimate, the step)

    def _step(self, kind, key, check, unpack, calculate, pack):
        if self.stage == ("arrangements" if kind == "arrangement" else "crossings"):
            if key is not None and key not in self.store._entries:
                estimate, step = self.estimate, super()._step
                self.missing.setdefault(key, (estimate, lambda: step(kind, key, check, unpack, calculate, pack)))
            return None
        return super()._step(kind, key, check, unpack, calculate, pack)

    def face_pair(self, first, second, *rest):
        self.estimate = _pair_seconds(first, second)
        return super().face_pair(first, second, *rest) or ((), [])

    def axis_face(self, curve, domain, *rest, **units):
        self.estimate = .001 if _is_flat(domain) else .01
        return super().axis_face(curve, domain, *rest, **units) or ((), None)

    def arrangement(self, domain, traces, points, *rest):
        if self.stage != "arrangements":
            return None                          # its lines are not known yet
        self.estimate = _arrangement_seconds(domain, traces, points)
        return super().arrangement(domain, traces, points, *rest)


class _Crossings(_Listing):
    stage = "crossings"


class _Arrangements(_Listing):
    stage = "arrangements"


# Rough means of a barge of flat plates and of a tripod of pipes; they decide the order of the steps, nothing else.

def _is_flat(domain):
    from .surfaces import Plane
    return isinstance(domain.support, Plane)


def _pair_seconds(first, second):
    return (.34, .04, .003)[_is_flat(first) + _is_flat(second)]


def _arrangement_seconds(domain, traces, points):
    from .arrangement_geometry import LinePath
    if not _is_flat(domain):
        return .08 * (len(traces) + len(points))
    return sum(.003 if isinstance(path.curve, LinePath) else .05 for path in traces) + .003 * len(points)


def share_intersection_steps(model, operands, *, policy, reuse, stage, share):
    """Calculate the steps of ``stage`` that ``share`` asks for, into ``reuse``. Read-only for the model.

    A step that is refused is left out; the plan meets it again. Raises :class:`GeometryError` like
    :func:`~anygeometry.survey_intersections` for a policy that has no such steps, and when it is cancelled."""
    from .batch_intersections import _policy
    from .intersection_survey import _REFUSALS, _Cancelled, _Failed, _run
    if type(reuse) is not IntersectionReuse:
        raise GeometryError("reuse must be an IntersectionReuse")
    listing = {"crossings": _Crossings, "arrangements": _Arrangements}.get(stage)
    if listing is None or not callable(share):
        raise GeometryError("stage must be 'crossings' or 'arrangements', and share callable")
    policy = _policy(policy)

    def work(survey, session):
        if session is None:
            return                               # the plan cannot use a store for this model either
        survey(session)
        missing = session.missing
        claims = [None]

        def ask():
            with reuse._between_steps():
                claims[0] = next(claims[0], None)

        def begin():
            with reuse._between_steps():
                claims.append(iter(share({key: estimate for key, (estimate, _step) in missing.items()})))
        def cancelled():
            try:
                return policy.cancellation_check is not None and session.poll(policy.cancellation_check)
            except Exception as error:
                raise _Failed(error) from None

        session.poll(begin)
        keys = claims.pop()
        try:
            while session.interrupted is None:
                claims[0] = keys
                session.poll(ask)
                if cancelled():
                    raise _Cancelled
                if claims[0] is None:
                    return
                _estimate, step = missing.pop(claims[0], (0., None))
                if step is not None:             # else another process listed a step that is unknown here
                    try:
                        step()
                    except _REFUSALS:
                        pass
        finally:
            if isinstance(keys, GeneratorType):  # its own cleanup may use the store
                with reuse._between_steps():
                    keys.close()
    _run(model, operands, policy, reuse, work, listing)
