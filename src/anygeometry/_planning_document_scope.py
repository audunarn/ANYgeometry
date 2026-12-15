"""Serialization and host planning boundaries for qualified model transport."""

from contextvars import ContextVar

from ._planning_qualification import QualificationDecline


_NO_INTERIOR = ContextVar("anygeometry_qualified_no_interior",default=False)


def require_serial_interior_documents():
    if _NO_INTERIOR.get():
        raise QualificationDecline("interior edge records are outside qualified planner documents")


def _run_without_interior(operation, *args, **kwargs):
    token = _NO_INTERIOR.set(True)
    try:
        return operation(*args,**kwargs)
    finally:
        _NO_INTERIOR.reset(token)


def to_dict(model):
    from .serialization import to_dict as serialize

    return _run_without_interior(serialize,model)


def from_dict(document):
    from .serialization import from_dict as deserialize

    return _run_without_interior(deserialize,document)


def _plan_intersections(model, operands, *, policy, _planning_mode="exact", _seam_policy="baseline", _stages=None):
    if type(_planning_mode) is not str or _planning_mode != "exact":
        raise QualificationDecline("qualified host preparation requires exact planning")
    from .batch_intersections import _plan_exact_intersections as plan

    return _run_without_interior(plan, model, operands, policy=policy,
                                 _seam_policy=_seam_policy, _stages=_stages)
