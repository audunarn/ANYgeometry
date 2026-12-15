"""Exact source-record validation for the opted-in serial route carrier."""

from dataclasses import fields

from .errors import GeometryError
from .r4_trim_membership import trim_membership_enabled


def is_source_route(value):
    if not trim_membership_enabled():
        return False
    from .batch_intersections import _SourceBoundRoutePlan
    return type(value) is _SourceBoundRoutePlan


def source_route_fields(plan):
    if not trim_membership_enabled():
        return None
    from .batch_intersections import _InteriorContactPlan, _SourceBoundRoutePlan
    if type(plan) is _InteriorContactPlan:
        return _SourceBoundRoutePlan, {item.name: getattr(plan, item.name) for item in fields(_InteriorContactPlan)}
    return None


def validate_source_route(plan):
    """Run the sealed plan rows before checking the exact source payload."""
    if not trim_membership_enabled():
        raise GeometryError("source-bound topology routes require active R4 trim membership")
    from . import batch_intersections as batch
    rules = {
        **batch._CARRIER_FIELDS[batch.TopologyCertifiedPlan],
        "face_contacts": batch._of_type(tuple),
        "interior_contacts": batch._of_type(tuple),
        "cone_interior_contacts": batch._of_type(tuple),
        "existing_cap_edges": batch._of_type(tuple),
        "coincident_contacts": batch._of_type(tuple),
        "skew_contacts": batch._of_type(tuple),
    }
    for row in batch._CARRIER_ROWS[batch.TopologyCertifiedPlan]:
        if row == 14:
            batch._route_row_14(plan, field_rules=rules)
        else:
            getattr(batch, f"_route_row_{row}")(plan)
    _validate_source_records(plan)


def _validate_source_records(plan):
    from .batch_intersections import FacePointContact
    from .r4_cap_contact_split import CoincidentCapSplit
    from .r4_coincident_cylinders import CoincidentBoundaryContact
    from .r4_cone_interior import ConeInteriorContact
    from .r4_cylinder_tangent_point import CylinderTangentPointContact
    from .r4_interior_batch import InteriorContact
    from .r4_ruling_contact_split import is_ruling_split
    from .r4_skew_incidence import SkewContact
    from .r4_tangent_embedded import is_embedded_tangent

    def types(values, kind):
        return all(type(value) is kind for value in values)

    if not (types(plan.interior_contacts, InteriorContact)
            and types(plan.cone_interior_contacts, ConeInteriorContact)
            and types(plan.existing_cap_edges, int)
            and all(edge > 0 for edge in plan.existing_cap_edges)
            and tuple(sorted(set(plan.existing_cap_edges))) == plan.existing_cap_edges
            and all(type(value) in (CoincidentCapSplit, CoincidentBoundaryContact)
                    or is_ruling_split(value) or is_embedded_tangent(value)
                    for value in plan.coincident_contacts)
            and types(plan.skew_contacts, SkewContact)
            and all(type(value) in (FacePointContact, CylinderTangentPointContact)
                    for value in plan.face_contacts)):
        raise GeometryError("source-bound topology route records are malformed")
    if not (plan.interior_contacts or plan.cone_interior_contacts or plan.existing_cap_edges
            or plan.coincident_contacts or plan.skew_contacts
            or any(type(value) is CylinderTangentPointContact for value in plan.face_contacts)):
        raise GeometryError("source-bound topology route has no source records")
