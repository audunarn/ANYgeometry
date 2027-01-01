"""Persistent, dependency-aware geometry feature history.

``EntityRef`` remains the identity of materialized topology.  A
``FeatureOutputRef`` is the stable design-time address of an output slot and
is resolved to materialized entities whenever the history is regenerated.

The history is intentionally executor-agnostic.  ANYgeometry registers its
own neutral operations; downstream packages may register namespaced feature
kinds without creating a reverse dependency from this package.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from numbers import Integral, Real
from typing import Any, Callable, Dict, Iterable, Mapping, Protocol, Sequence, TYPE_CHECKING

import numpy as np

from .curves import Arc, Spline, Straight
from .nurbs import NurbsCurve, NurbsSurface, CurveOnSurface, nurbs_record
from .entities import Edge, EntityKind, EntityRef, Face, Vertex
from .errors import GeometryError
from .extrusions import BezierDirectrix
from .surfaces import CoonsSurface, Cone, Cylinder, ExtrudedSurface, Plane, RuledSurface

if TYPE_CHECKING:
    from .model import GeometryModel

__all__ = [
    "FeatureExecution",
    "FeatureExecutor",
    "FeatureHistory",
    "FeatureInputRef",
    "FeatureOutputRef",
    "FeatureRecord",
    "FeatureRegistry",
    "FeatureResult",
    "FeatureStatus",
    "FeatureTopologyRole",
    "RegenerationReport",
    "builtin_feature_registry",
    "feature_entity_owners",
]


_KINDS = ("vertex", "edge", "face")
_FULL_REPLAY_DIAGNOSTIC = "feature-history structure changed; full replay required"
_INCREMENTAL_ADDITIVE_FEATURES = frozenset(
    {
        "geometry.point",
        "geometry.line",
        "geometry.arc",
        "geometry.spline",
        "geometry.polyline",
        "geometry.face",
        "geometry.plate",
        "geometry.extrude",
        "geometry.solid_prism",
        "geometry.loft",
        "geometry.sketch.extrude",
        "geometry.sketch.plane",
        "geometry.revolve",
        "geometry.copy",
        "geometry.mirror",
        "geometry.pattern.linear",
        "geometry.pattern.circular",
        "geometry.pattern.rectangular",
        "geometry.pattern.transforms",
    }
)
_INCREMENTAL_MUTATING_FEATURES = frozenset(
    {
        "geometry.fragment.overlaps",
        "geometry.transform",
        "geometry.split_edge",
        "geometry.split_face",
        "geometry.strip_face",
        "geometry.trim_hole",
        "geometry.sketch.cut",
        "geometry.set_face_corners",
        "geometry.reverse",
    }
)


def _frozen_feature_diagnostic(kind: str) -> str:
    """Canonical loader-visible diagnostic for an unavailable executor."""

    return (
        f"executor for feature kind {kind!r} is unavailable; "
        "using its verified last-good materialization"
    )


def _values_equal(first: object, second: object) -> bool:
    """Deep equality for JSON-like feature state, including NumPy values."""

    if first is second:
        return True
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        try:
            return bool(np.array_equal(first, second))
        except (TypeError, ValueError):
            return False
    if type(first) is not type(second):
        return False
    if isinstance(first, Mapping):
        return (
            first.keys() == second.keys()  # type: ignore[union-attr]
            and all(_values_equal(first[key], second[key]) for key in first)  # type: ignore[index]
        )
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(  # type: ignore[arg-type]
            _values_equal(left, right)
            for left, right in zip(first, second)  # type: ignore[arg-type]
        )
    if isinstance(first, FeatureRecord):
        return all(
            _values_equal(getattr(first, name), getattr(second, name))
            for name in (
                "feature_id",
                "kind",
                "name",
                "parameters",
                "inputs",
                "suppressed",
                "kind_version",
                "dependencies",
                "outputs",
                "state",
                "diagnostic",
                "materialization_checksum",
            )
        )
    try:
        return bool(first == second)
    except (TypeError, ValueError):
        return False


def _validate_json_value(value: object, path: str) -> None:
    """Reject values that cannot survive the strict JSON feature codec."""

    # Serialized baselines are predominantly built-in JSON scalars. Avoid
    # repeated ABC/subclass dispatch for those leaves; non-built-in numeric
    # values and custom mappings still follow the same validation below.
    kind = type(value)
    if value is None or kind in (bool, str, int):
        return
    if kind is float:
        if not np.isfinite(value):
            raise GeometryError(f"{path} must be finite")
        return
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, Integral):
        return
    if isinstance(value, Real):
        if not np.isfinite(float(value)):
            raise GeometryError(f"{path} must be finite")
        return
    if isinstance(value, np.ndarray):
        _validate_json_value(value.tolist(), path)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise GeometryError(f"{path} keys must be non-empty strings")
            _validate_json_value(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for position, item in enumerate(value):
            _validate_json_value(item, f"{path}[{position}]")
        return
    raise GeometryError(
        f"{path} value of type {type(value).__name__} is not JSON serializable"
    )


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        raise GeometryError(f"{name} must be a positive integer")
    return int(value)


def _validate_entity_ref(reference: object, name: str) -> None:
    if not isinstance(reference, EntityRef):
        raise GeometryError(f"{name} must be an EntityRef")
    if reference.kind not in _KINDS:
        raise GeometryError(f"{name} has unknown entity kind {reference.kind!r}")
    _positive_int(reference.id, f"{name} entity ID")


def _validate_feature_output_ref(reference: object, name: str) -> None:
    if not isinstance(reference, FeatureOutputRef):
        raise GeometryError(f"{name} must be a FeatureOutputRef")
    _positive_int(reference.feature_id, f"{name} feature ID")
    if not isinstance(reference.output_key, str) or not reference.output_key.strip():
        raise GeometryError(f"{name} needs a non-empty output key")
    if reference.kind not in _KINDS:
        raise GeometryError(f"{name} has unknown entity kind {reference.kind!r}")


def _closure_surface(surface: object) -> dict[str, object] | None:
    """Encode one support surface exactly as the geometry document does."""

    if surface is None:
        return None
    if isinstance(surface, NurbsSurface):
        return nurbs_record(surface)
    if isinstance(surface, CoonsSurface):
        if not surface.has_boundaries:
            return {"type": "coons"}
        assert (
            surface.bottom is not None
            and surface.right is not None
            and surface.top is not None
            and surface.left is not None
        )
        return {
            "type": "coons",
            "bottom": surface.bottom.tolist(),
            "right": surface.right.tolist(),
            "top": surface.top.tolist(),
            "left": surface.left.tolist(),
        }
    if isinstance(surface, Plane):
        return {
            "type": "plane",
            "origin": surface.origin.tolist(),
            "u_vector": surface.u_vector.tolist(),
            "v_vector": surface.v_vector.tolist(),
        }
    if isinstance(surface, Cylinder):
        return {
            "type": "cylinder",
            "origin": surface.origin.tolist(),
            "axis": surface.axis.tolist(),
            "radial_direction": surface.radial_direction.tolist(),
            "radius": surface.radius,
            "height": surface.height,
            "start_angle": surface.start_angle,
            "sweep_angle": surface.sweep_angle,
        }
    if isinstance(surface, Cone):
        return {
            "type": "cone",
            "origin": surface.origin.tolist(),
            "axis": surface.axis.tolist(),
            "radial_direction": surface.radial_direction.tolist(),
            "radius_start": surface.radius_start,
            "radius_end": surface.radius_end,
            "height": surface.height,
            "start_angle": surface.start_angle,
            "sweep_angle": surface.sweep_angle,
        }
    if isinstance(surface, RuledSurface):
        return {
            "type": "ruled",
            "first_boundary": surface.first_boundary.tolist(),
            "second_boundary": surface.second_boundary.tolist(),
        }
    if isinstance(surface, ExtrudedSurface):
        directrix = surface.directrix
        if isinstance(directrix, BezierDirectrix):
            curve = {"kind": "bezier", "controls": [list(point) for point in directrix.controls]}
        else:
            curve = {"kind": "ellipse", "center": list(directrix.center), "u_vector": list(directrix.u_vector),
                     "v_vector": list(directrix.v_vector), "start_angle": directrix.start_angle,
                     "sweep_angle": directrix.sweep_angle}
        return {"type": "extruded", "directrix": curve, "vector": list(surface.vector),
                "u_range": list(surface.u_range), "v_range": list(surface.v_range)}
    raise GeometryError(f"unsupported surface type {type(surface).__name__}")


def _closure_vertex(vertex: Vertex) -> dict[str, object]:
    return {"id": vertex.id, "position": vertex.position.tolist()}


def _closure_edge(edge: Edge) -> dict[str, object]:
    if isinstance(edge.curve, Straight):
        curve: dict[str, object] = {"type": "straight"}
    elif isinstance(edge.curve, Arc):
        curve = {"type": "arc", "via_vertex": edge.curve.via_vertex}
    elif isinstance(edge.curve, Spline):
        curve = {
            "type": "spline",
            "control_vertices": list(edge.curve.control_vertices),
        }
    elif isinstance(edge.curve, (NurbsCurve, CurveOnSurface)):
        curve = nurbs_record(edge.curve)
    else:  # pragma: no cover - closed public union
        raise GeometryError(f"unsupported curve type {type(edge.curve).__name__}")
    return {
        "id": edge.id,
        "start": edge.start,
        "end": edge.end,
        "curve": curve,
    }


def _closure_face(face: Face) -> dict[str, object]:
    return {
        "id": face.id,
        "loop": [[item.edge, item.forward] for item in face.loop],
        "corners": list(face.corners),
        "holes": [
            [[item.edge, item.forward] for item in loop] for loop in face.holes
        ],
        "surface": _closure_surface(face.surface),
        "metadata": face.metadata.to_dict(),  # type: ignore[union-attr]
    }


def _exact_entity_payload(
    reference: EntityRef,
    geometry: "GeometryModel",
    memo: dict[EntityRef, object],
) -> object:
    """Return an ID-independent, exact topology payload for one active entity."""

    cached = memo.get(reference)
    if cached is not None:
        return cached
    if reference.kind == "vertex":
        vertex = geometry.vertices[reference.id]
        payload: object = {
            "kind": "vertex",
            "position": vertex.position.tolist(),
        }
    elif reference.kind == "edge":
        edge = geometry.edges[reference.id]
        if isinstance(edge.curve, Straight):
            curve: object = {"type": "straight"}
        elif isinstance(edge.curve, Arc):
            curve = {
                "type": "arc",
                "via": _exact_entity_payload(
                    EntityRef("vertex", edge.curve.via_vertex), geometry, memo
                ),
            }
        elif isinstance(edge.curve, Spline):
            curve = {
                "type": "spline",
                "controls": [
                    _exact_entity_payload(EntityRef("vertex", item), geometry, memo)
                    for item in edge.curve.control_vertices
                ],
            }
        elif isinstance(edge.curve, (NurbsCurve, CurveOnSurface)):
            curve = nurbs_record(edge.curve)
        else:  # pragma: no cover - closed public union
            raise GeometryError(f"unsupported curve type {type(edge.curve).__name__}")
        payload = {
            "kind": "edge",
            "start": _exact_entity_payload(
                EntityRef("vertex", edge.start), geometry, memo
            ),
            "end": _exact_entity_payload(
                EntityRef("vertex", edge.end), geometry, memo
            ),
            "curve": curve,
        }
    else:
        face = geometry.faces[reference.id]

        def loop_payload(loop: Sequence[object]) -> list[object]:
            return [
                {
                    "edge": _exact_entity_payload(
                        EntityRef("edge", item.edge), geometry, memo  # type: ignore[attr-defined]
                    ),
                    "forward": bool(item.forward),  # type: ignore[attr-defined]
                }
                for item in loop
            ]

        payload = {
            "kind": "face",
            "loop": loop_payload(face.loop),
            "corners": list(face.corners),
            "holes": [loop_payload(loop) for loop in face.holes],
            "surface": _closure_surface(face.surface),
            "parameterization": _closure_surface(face.parameterization),
            "metadata": face.metadata.to_dict(),  # type: ignore[union-attr]
        }
    memo[reference] = payload
    return payload


def _exact_outputs_equal(
    old_outputs: Mapping[str, EntityRef],
    old_geometry: "GeometryModel",
    new_outputs: Mapping[str, EntityRef],
    new_geometry: "GeometryModel",
) -> bool:
    """Compare output slots and complete closures without ID/proximity matching."""

    if old_outputs.keys() != new_outputs.keys():
        return False
    old_memo: dict[EntityRef, object] = {}
    new_memo: dict[EntityRef, object] = {}
    for key in sorted(old_outputs):
        old_resolved = old_geometry.resolve_ref(old_outputs[key])
        new_resolved = new_geometry.resolve_ref(new_outputs[key])
        if len(old_resolved) != len(new_resolved):
            return False
        old_payloads = [
            _exact_entity_payload(item, old_geometry, old_memo)
            for item in old_resolved
        ]
        new_payloads = [
            _exact_entity_payload(item, new_geometry, new_memo)
            for item in new_resolved
        ]
        encode = lambda value: json.dumps(  # noqa: E731
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if sorted(map(encode, old_payloads)) != sorted(map(encode, new_payloads)):
            return False
    return True


def _entity_closure_refs(
    references: Iterable[EntityRef], geometry: "GeometryModel"
) -> set[EntityRef]:
    """Return exact active topology closure without crossing replacement by proximity."""

    selected: set[EntityRef] = set()
    pending = list(references)
    while pending:
        reference = pending.pop()
        for active in geometry.resolve_ref(reference):
            if active in selected:
                continue
            selected.add(active)
            if active.kind == "face":
                face = geometry.faces[active.id]
                pending.extend(
                    EntityRef("edge", item.edge)
                    for loop in (face.loop,) + tuple(face.holes)
                    for item in loop
                )
            elif active.kind == "edge":
                edge = geometry.edges[active.id]
                pending.extend(
                    (EntityRef("vertex", edge.start), EntityRef("vertex", edge.end))
                )
                if isinstance(edge.curve, Arc):
                    pending.append(EntityRef("vertex", edge.curve.via_vertex))
                elif isinstance(edge.curve, Spline):
                    pending.extend(
                        EntityRef("vertex", item)
                        for item in edge.curve.control_vertices
                    )
    return selected


def _discard_equivalent_unpublished_owners(working,original,discarded,roles,*,
                                           preserve_parent_ranges=False):
    """Discard a proven duplicate generator closure without deleting owners.

    Exact output-role correspondence qualifies the unpublished core topology.
    Fresh structural owners must additionally match a retained owner in their
    complete axis/face-use definitions and ownership metadata. Referenced fresh
    owners still obey normal removal guards; an ambiguous match fails atomically.
    """
    from .definition_binding import definition_checksum
    edges={ref.id for ref in discarded if ref.kind=='edge'}
    faces={ref.id for ref in discarded if ref.kind=='face'}
    def reference(kind,identifier,mapped):
        ref=EntityRef(kind,identifier)
        if not mapped:
            return ref
        selected=roles.get(ref,())
        if len(selected)!=1 or selected[0].kind!=kind:
            raise GeometryError('discarded structural output lacks exact retained topology roles')
        return selected[0]
    def part_equal(new,old):
        return new.name==old.name and new.metadata==old.metadata
    def member_signature(model,member,mapped):
        orientation=member.orientation_reference
        if orientation is not None and mapped:
            orientation=reference(orientation.kind,orientation.id,True)
        return definition_checksum((member.name,member.metadata,orientation,tuple(
            (reference('edge',use.edge_id,mapped),use.orientation,
             None if preserve_parent_ranges else use.parent_range,use.metadata)
            for identifier in member.edge_use_ids for use in (model.member_edge_uses[identifier],))))
    def sheet_signature(model,sheet,mapped):
        return definition_checksum((sheet.name,sheet.metadata,sheet.policy,
            tuple(reference('edge',edge,mapped) for edge in sheet.declared_non_manifold_edges),
            tuple((reference('face',use.face_id,mapped),use.orientation,use.metadata)
                  for identifier in sheet.face_use_ids for use in (model.face_uses[identifier],))))
    members=[member for member in working.members.values()
        if member.id not in original.members and all(
            working.member_edge_uses[identifier].edge_id in edges for identifier in member.edge_use_ids)]
    sheets=[sheet for sheet in working.sheets.values()
        if sheet.id not in original.sheets and all(
            working.face_uses[identifier].face_id in faces for identifier in sheet.face_use_ids)]
    for made,store,signature in ((members,original.members,member_signature),
                                 (sheets,original.sheets,sheet_signature)):
        for owner in made:
            expected=signature(working,owner,True)
            matches=[old for old in store.values()
                if part_equal(working.parts[owner.part_id],original.parts[old.part_id])
                and signature(original,old,False)==expected]
            if len(matches)!=1:
                raise GeometryError('discarded structural output is not equivalent to one retained owner')
    for member in members:
        working.remove_member(member.id)
    for sheet in sheets:
        working.remove_sheet(sheet.id)
    for part in tuple(working.parts.values()):
        if part.id not in original.parts and not part.member_ids and not part.sheet_ids:
            working.remove_part(part.id)


def _transfer_regenerated_structural_owners(working,original,retired,roles,directions,moved=()):
    """Keep structural identity across unambiguous changed output roles.

    Generator replay creates unpublished structural duplicates. Exact closure
    roles identify those duplicates independently of coordinates; the retained
    owners then acquire the changed geometry; ``moved`` references have it already. Normal attachment/removal guards
    continue to refuse any relation lacking a qualified parameter remap.
    """
    from dataclasses import replace
    from .structural import Orientation
    retired=set(retired)
    reverse={}
    for old in retired.difference(moved):
        selected=roles.get(old,())
        if len(selected)==1 and selected[0].kind==old.kind:
            made=selected[0]
            if made in reverse and reverse[made]!=(old,):
                raise GeometryError('regenerated structural roles are not one-to-one')
            reverse[made]=(old,)
    # Changed geometry retains the original authored parent parameterization.
    # Generated arclength fractions are not replacement identity (even uniform
    # scale changes their last bits); exact ordered edge roles supply the map.
    _discard_equivalent_unpublished_owners(working,original,set(reverse),reverse,
                                          preserve_parent_ranges=True)

    def replacement(kind,identifier):
        old=EntityRef(kind,identifier)
        if old not in retired:
            return identifier
        selected=roles.get(old,())
        if len(selected)!=1 or selected[0].kind!=kind:
            raise GeometryError('regenerated structural owner lacks one exact replacement role')
        return selected[0].id

    for identifier,use in tuple(working.member_edge_uses.items()):
        if use.member_id not in original.members:
            continue
        edge=replacement('edge',use.edge_id)
        if edge!=use.edge_id:
            orientation=use.orientation
            if directions.get(EntityRef('edge',use.edge_id),False):
                orientation=(Orientation.REVERSED if orientation is Orientation.FORWARD
                             else Orientation.FORWARD)
            working._put_structural('member_edge_use',replace(use,edge_id=edge,orientation=orientation))
    for member in tuple(working.members.values()):
        reference=member.orientation_reference
        if member.id in original.members and reference is not None:
            made=EntityRef(reference.kind,replacement(reference.kind,reference.id))
            if made!=reference:
                working._put_structural('member',replace(member,orientation_reference=made))
    for sheet in tuple(working.sheets.values()):
        if sheet.id not in original.sheets:
            continue
        edges=tuple(replacement('edge',edge) for edge in sheet.declared_non_manifold_edges)
        if edges!=sheet.declared_non_manifold_edges:
            working._put_structural('sheet',replace(sheet,declared_non_manifold_edges=edges))
    for old in sorted(retired,key=lambda reference:(reference.kind,reference.id)):
        if old.kind=='face' and working._face_structural_uses.get(old.id):
            # Suppression has an exact empty output role. Retire its FaceUse
            # through the normal guarded owner operation; attachments still
            # require an explicit remap and cannot silently disappear.
            descendants = () if roles.get(old) == () else (replacement('face',old.id),)
            working._replace_structural_face_ownership(old.id,descendants)


def _bind_topology_roles(
    old: EntityRef,
    old_geometry: "GeometryModel",
    new: EntityRef,
    new_geometry: "GeometryModel",
    bindings: Dict[EntityRef, tuple[EntityRef, ...]],
    *,
    _reverse_edge: bool = False,
    _edge_directions: Dict[EntityRef, bool] | None = None,
    _stable_face_edges: bool = False,
) -> None:
    """Bind two feature-output closures by their exact topological roles.

    A mutating downstream executor may replace entities which were themselves
    descendants in an earlier replacement graph.  On an edit, those terminal
    descendants have to lead to the new materialization too.  Stable output
    slots and ordered loops provide that identity without a spatial/tolerance
    match.  Any structural disagreement is rejected instead of guessed.
    """

    if _edge_directions is None:
        _edge_directions = {}
    if old.kind != new.kind:
        raise GeometryError("feature output topology changes entity kind")
    made = (new,)
    previous = bindings.get(old)
    if previous is not None:
        if previous == made:
            if old.kind == "edge":
                previous_direction = _edge_directions.setdefault(
                    old, _reverse_edge
                )
                if previous_direction != _reverse_edge:
                    raise GeometryError(
                        "feature output topology has conflicting edge orientation "
                        f"for {old}"
                    )
            return
        if len(previous) > 1:
            # A downstream topology feature has already replaced this upstream
            # role with a more precise ordered descendant set. Preserve that
            # lineage; the descendants themselves are rebound by the later
            # feature outputs during this replay.
            return
        raise GeometryError(
            f"feature output topology has conflicting roles for {old}"
        )
    if old == new:
        return
    bindings[old] = made
    if old.kind == "edge":
        previous_direction = _edge_directions.setdefault(old, _reverse_edge)
        if previous_direction != _reverse_edge:
            raise GeometryError(
                f"feature output topology has conflicting edge orientation for {old}"
            )

    if old.kind == "vertex":
        return
    if old.kind == "edge":
        old_edge = old_geometry.edges[old.id]
        new_edge = new_geometry.edges[new.id]
        if type(old_edge.curve) is not type(new_edge.curve):
            raise GeometryError("feature output topology changes curve type")
        new_start = new_edge.end if _reverse_edge else new_edge.start
        new_end = new_edge.start if _reverse_edge else new_edge.end
        _bind_topology_roles(
            EntityRef("vertex", old_edge.start),
            old_geometry,
            EntityRef("vertex", new_start),
            new_geometry,
            bindings,
            _edge_directions=_edge_directions,
        )
        _bind_topology_roles(
            EntityRef("vertex", old_edge.end),
            old_geometry,
            EntityRef("vertex", new_end),
            new_geometry,
            bindings,
            _edge_directions=_edge_directions,
        )
        if isinstance(old_edge.curve, Arc):
            assert isinstance(new_edge.curve, Arc)
            _bind_topology_roles(
                EntityRef("vertex", old_edge.curve.via_vertex),
                old_geometry,
                EntityRef("vertex", new_edge.curve.via_vertex),
                new_geometry,
                bindings,
                _edge_directions=_edge_directions,
            )
        elif isinstance(old_edge.curve, Spline):
            assert isinstance(new_edge.curve, Spline)
            if len(old_edge.curve.control_vertices) != len(
                new_edge.curve.control_vertices
            ):
                raise GeometryError(
                    "feature output topology changes spline control count"
                )
            new_controls = new_edge.curve.control_vertices
            if _reverse_edge:
                new_controls = tuple(reversed(new_controls))
            for old_vertex, new_vertex in zip(
                old_edge.curve.control_vertices,
                new_controls,
            ):
                _bind_topology_roles(
                    EntityRef("vertex", old_vertex),
                    old_geometry,
                    EntityRef("vertex", new_vertex),
                    new_geometry,
                    bindings,
                    _edge_directions=_edge_directions,
                )
        return

    old_face = old_geometry.faces[old.id]
    new_face = new_geometry.faces[new.id]
    # A freshly admitted loft may change its analytic representation when its
    # seam or radii change. This is geometric support, not a topological role.
    # Keep the exception confined to canonical four-edge loft patches; the
    # complete stable edge-role bijection is checked immediately below.
    loft_support_transition = (
        _stable_face_edges
        and type(old_face.surface) in (CoonsSurface, Cylinder, Cone)
        and type(new_face.surface) in (CoonsSurface, Cylinder, Cone)
        and len(old_face.loop) == len(new_face.loop) == 4
        and old_face.corners == new_face.corners == (0, 1, 2, 3)
        and not old_face.holes and not new_face.holes
        and old_face.parameterization is None and new_face.parameterization is None
    )
    if (
        (type(old_face.surface) is not type(new_face.surface) and not loft_support_transition)
        or type(old_face.parameterization) is not type(new_face.parameterization)
        or len(old_face.loop) != len(new_face.loop)
        or len(old_face.holes) != len(new_face.holes)
        or tuple(map(len, old_face.holes)) != tuple(map(len, new_face.holes))
    ):
        raise GeometryError("feature output topology changes face structure")
    for old_loop, new_loop in zip(
        (old_face.loop,) + tuple(old_face.holes),
        (new_face.loop,) + tuple(new_face.holes),
    ):
        if _stable_face_edges:
            # Loft publishes explicit vertex/edge output slots before faces.
            # A normal flip changes face uses, never those edge definitions.
            mapped = [bindings.get(EntityRef("edge", item.edge)) for item in old_loop]
            expected = {EntityRef("edge", item.edge) for item in new_loop}
            if any(value is None or len(value) != 1 for value in mapped) or {value[0] for value in mapped} != expected:
                raise GeometryError("loft face boundary no longer matches its stable edge output roles")
            continue
        for old_item, new_item in zip(old_loop, new_loop):
            _bind_topology_roles(
                EntityRef("edge", old_item.edge),
                old_geometry,
                EntityRef("edge", new_item.edge),
                new_geometry,
                bindings,
                _reverse_edge=old_item.forward != new_item.forward,
                _edge_directions=_edge_directions,
            )


def _face_corner_vertex_ids(face: Face, geometry: "GeometryModel") -> tuple[int, ...]:
    """Resolve mapped corner loop positions to their oriented start vertices."""

    made: list[int] = []
    for position in face.corners:
        if position < 0 or position >= len(face.loop):
            raise GeometryError(
                f"face {face.id} mapped corner position {position} is outside its loop"
            )
        oriented = face.loop[position]
        edge = geometry.edges.get(oriented.edge)
        if edge is None:
            raise GeometryError(
                f"face {face.id} corner references missing edge {oriented.edge}"
            )
        made.append(edge.start if oriented.forward else edge.end)
    return tuple(made)


class FeatureStatus(str, Enum):
    """Portable feature state used by history, UI badges, and validation."""

    PENDING = "pending"
    OK = "ok"
    ACTIVE = "active"
    SUPPRESSED = "suppressed"
    BLOCKED = "blocked"
    FAILED = "failed"
    FROZEN = "frozen"
    INVALID = "invalid"


class FeatureTopologyRole(str, Enum):
    """How a feature relates its materialized topology to user intent.

    ``AUTHORED`` outputs are independently authored geometry, such as a point
    or line. ``COMPOSITE`` outputs are subordinate implementation topology of
    one higher-level feature, such as the panels, edges, and vertices used to
    represent a cylinder. ``MODIFIER`` features alter existing topology and
    must not steal presentation ownership from the feature that originated it.

    The role is an executor contract rather than serialized document state.
    It therefore has no effect on regeneration, persistent IDs, or file
    compatibility.
    """

    AUTHORED = "authored"
    COMPOSITE = "composite"
    MODIFIER = "modifier"


_METADATA_PARAMETERS = frozenset({"reference_links"})
_SKETCH_FEATURE_KINDS = frozenset({"geometry.sketch.plane", "geometry.sketch.extrude"})
_AUTHORED_FEATURE_KINDS = frozenset(
    {
        "geometry.point",
        "geometry.line",
        "geometry.arc",
        "geometry.spline",
        "geometry.polyline",
        "geometry.face",
        "geometry.plate",
    }
)
_MODIFIER_FEATURE_KINDS = frozenset(
    {
        "geometry.fragment.overlaps",
        "geometry.transform",
        "geometry.split_edge",
        "geometry.split_face",
        "geometry.strip_face",
        "geometry.trim_hole",
        "geometry.sketch.cut",
        "geometry.set_face_corners",
        "geometry.reverse",
    }
)


def _builtin_topology_role(kind: str) -> FeatureTopologyRole:
    """Return built-in presentation ownership without building executors."""

    if kind in _AUTHORED_FEATURE_KINDS:
        return FeatureTopologyRole.AUTHORED
    if kind in _MODIFIER_FEATURE_KINDS:
        return FeatureTopologyRole.MODIFIER
    return FeatureTopologyRole.COMPOSITE


@dataclass(frozen=True)
class FeatureOutputRef:
    """Stable address of one named output of a modelling feature."""

    feature_id: int
    output_key: str
    kind: EntityKind

    def __post_init__(self) -> None:
        if isinstance(self.feature_id, bool) or int(self.feature_id) <= 0:
            raise ValueError("a feature output needs a positive feature ID")
        if not isinstance(self.output_key, str) or not self.output_key.strip():
            raise ValueError("a feature output needs a non-empty key")
        if self.kind not in _KINDS:
            raise ValueError(f"unknown feature-output entity kind {self.kind!r}")


FeatureInputRef = EntityRef | FeatureOutputRef


@dataclass
class FeatureRecord:
    """Serializable definition and current materialization of one feature."""

    feature_id: int
    kind: str
    name: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    inputs: Dict[str, tuple[FeatureInputRef, ...]] = field(default_factory=dict)
    suppressed: bool = False
    kind_version: int = 1
    dependencies: tuple[int, ...] = ()
    outputs: Dict[str, EntityRef] = field(default_factory=dict)
    state: str = "pending"
    diagnostic: str | None = None
    materialization_checksum: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.feature_id, bool) or int(self.feature_id) <= 0:
            raise ValueError("a feature needs a positive integer ID")
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("a feature needs a non-empty kind")
        if not isinstance(self.name, str) or not self.name.strip():
            self.name = self.kind
        if isinstance(self.kind_version, bool) or int(self.kind_version) <= 0:
            raise ValueError("a feature kind version must be a positive integer")
        self.parameters = deepcopy(dict(self.parameters))
        self.inputs = {
            str(port): tuple(references)
            for port, references in dict(self.inputs).items()
        }
        self.dependencies = tuple(dict.fromkeys(int(item) for item in self.dependencies))
        self.outputs = dict(self.outputs)
        if self.materialization_checksum is not None:
            checksum = str(self.materialization_checksum).lower()
            if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
                raise ValueError("a feature materialization checksum must be SHA-256")
            self.materialization_checksum = checksum

    def output_ref(self, key: str) -> FeatureOutputRef:
        reference = self.outputs.get(str(key))
        if reference is None:
            raise KeyError(f"feature {self.feature_id} has no output {key!r}")
        return FeatureOutputRef(self.feature_id, str(key), reference.kind)


@dataclass(frozen=True)
class FeatureExecution:
    """Outputs returned by a feature executor."""

    outputs: Mapping[str, EntityRef]


class FeatureExecutor(Protocol):
    def execute(
        self,
        geometry: "GeometryModel",
        feature: FeatureRecord,
        inputs: Mapping[str, tuple[EntityRef, ...]],
    ) -> FeatureExecution | Mapping[str, EntityRef]: ...


ExecutorCallable = Callable[
    ["GeometryModel", FeatureRecord, Mapping[str, tuple[EntityRef, ...]]],
    FeatureExecution | Mapping[str, EntityRef],
]


class FeatureRegistry:
    """Executor lookup keyed by a serializable namespaced feature kind."""

    def __init__(self) -> None:
        self._executors: Dict[str, FeatureExecutor | ExecutorCallable] = {}
        self._replay_modes: Dict[str, str] = {}
        self._topology_roles: Dict[str, FeatureTopologyRole] = {}

    def register(
        self,
        kind: str,
        executor: FeatureExecutor | ExecutorCallable,
        *,
        replace: bool = False,
        replay_mode: str | None = None,
        topology_role: FeatureTopologyRole | str = FeatureTopologyRole.COMPOSITE,
    ) -> None:
        key = str(kind).strip()
        if not key:
            raise ValueError("a feature executor needs a non-empty kind")
        if replay_mode not in (None, "additive", "mutating"):
            raise ValueError(
                "feature replay_mode must be 'additive', 'mutating', or None"
            )
        try:
            role = FeatureTopologyRole(topology_role)
        except ValueError:
            raise ValueError(
                "feature topology_role must be 'authored', 'composite', "
                "or 'modifier'"
            ) from None
        if key in self._executors:
            if not replace:
                raise ValueError(
                    f"a feature executor is already registered for {key!r}"
                )
            if replay_mode != self._replay_modes.get(key):
                raise ValueError(
                    f"replacement executor for {key!r} conflicts with its "
                    "registered replay_mode; unregister it explicitly first"
                )
            if role != self._topology_roles.get(key):
                raise ValueError(
                    f"replacement executor for {key!r} conflicts with its "
                    "registered topology_role; unregister it explicitly first"
                )
        self._executors[key] = executor
        self._topology_roles[key] = role
        if replay_mode is None:
            self._replay_modes.pop(key, None)
        else:
            self._replay_modes[key] = replay_mode

    def unregister(self, kind: str) -> None:
        key = str(kind)
        self._executors.pop(key, None)
        self._replay_modes.pop(key, None)
        self._topology_roles.pop(key, None)

    def has(self, kind: str) -> bool:
        return str(kind) in self._executors

    def replay_mode(self, kind: str) -> str | None:
        """Return the registered incremental scheduling contract, if any."""

        return self._replay_modes.get(str(kind))

    def topology_role(self, kind: str) -> FeatureTopologyRole | None:
        """Return the registered topology-intent role, if known."""

        return self._topology_roles.get(str(kind))

    def execute(
        self,
        geometry: "GeometryModel",
        feature: FeatureRecord,
        inputs: Mapping[str, tuple[EntityRef, ...]],
    ) -> FeatureExecution:
        try:
            executor = self._executors[feature.kind]
        except KeyError:
            raise GeometryError(
                f"no executor is available for feature kind {feature.kind!r}"
            ) from None
        execute = getattr(executor, "execute", executor)
        made = execute(geometry, feature, inputs)  # type: ignore[misc,operator]
        if isinstance(made, FeatureExecution):
            return made
        return FeatureExecution(dict(made))

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._executors))


def feature_entity_owners(
    geometry: "GeometryModel",
    *,
    registry: FeatureRegistry | None = None,
) -> dict[EntityRef, int]:
    """Map active composite topology to its original feature exactly.

    Only features registered as :attr:`FeatureTopologyRole.COMPOSITE` claim
    subordinate entities. Authored geometry remains independently exposed,
    while modifiers preserve the earlier owner. Unknown/frozen feature kinds
    conservatively behave as composites so imported generated topology stays
    grouped beneath its feature.

    Output references are resolved solely through persistent replacement
    lineage. The query never compares coordinates or performs proximity
    matching. When several composite histories resolve to the same entity,
    the earliest feature is the stable owner.
    """

    return geometry.features.entity_owners(geometry, registry=registry)


@dataclass(frozen=True)
class FeatureResult:
    feature_id: int
    state: str
    outputs: Mapping[str, EntityRef] = field(default_factory=dict)
    diagnostic: str | None = None


@dataclass(frozen=True)
class RegenerationReport:
    success: bool
    features: tuple[FeatureResult, ...]
    replacements: tuple[tuple[EntityRef, tuple[EntityRef, ...]], ...] = ()
    diagnostic: str | None = None


class FeatureHistory:
    """Ordered persistent feature definitions plus an immutable base model."""

    VERSION = 1

    def __init__(
        self,
        *,
        baseline: Mapping[str, Any] | None = None,
        records: Iterable[FeatureRecord] = (),
        next_id: int = 1,
    ) -> None:
        self._baseline: Dict[str, Any] | None = (
            None if baseline is None else deepcopy(dict(baseline))
        )
        self._records: list[FeatureRecord] = [deepcopy(item) for item in records]
        if isinstance(next_id, bool) or not isinstance(next_id, Integral):
            raise GeometryError("next feature ID must be a positive integer")
        self._next_id = int(next_id)
        self._owner: GeometryModel | None = None
        self._was: list[FeatureRecord] | None = None                # what has made the model, if that is not ``_records``; not saved
        self.validate()

    def _bind_owner(self, owner: "GeometryModel") -> None:
        """Bind this history to its sole document owner without publishing."""

        if self._owner is not None and self._owner is not owner:
            raise GeometryError("a feature history cannot belong to two models")
        self._owner = owner

    @property
    def baseline(self) -> Dict[str, Any] | None:
        """Detached baseline copy; use ``capture_baseline`` to replace it."""

        return deepcopy(self._baseline)

    @property
    def records(self) -> list[FeatureRecord]:
        """Detached records; persistent edits go through owner-aware methods."""

        return deepcopy(self._records)

    def __len__(self) -> int:
        """Return the number of feature definitions without copying them."""

        return len(self._records)

    def entity_owners(
        self,
        geometry: "GeometryModel",
        *,
        registry: FeatureRegistry | None = None,
    ) -> dict[EntityRef, int]:
        """Map active composite topology to its originating feature.

        The history performs this read-only query internally so consumers do
        not have to request detached deep copies of every record merely to
        inspect current output references. Returned owners and all public
        records remain detached; no mutable history storage is exposed.
        """

        if self._owner is not None and geometry is not self._owner:
            raise GeometryError("feature ownership must be queried on its owner model")
        owners: dict[EntityRef, int] = {}
        collections = {
            "vertex": geometry.vertices,
            "edge": geometry.edges,
            "face": geometry.faces,
        }
        for record in sorted(self._records, key=lambda item: int(item.feature_id)):
            if record.suppressed:
                continue
            role = (
                _builtin_topology_role(record.kind)
                if registry is None
                else registry.topology_role(record.kind)
            )
            if role not in (None, FeatureTopologyRole.COMPOSITE):
                continue
            for output in record.outputs.values():
                for current in geometry.resolve_ref(output):
                    collection = collections.get(current.kind)
                    if collection is not None and current.id in collection:
                        owners.setdefault(current, int(record.feature_id))
        return owners

    @property
    def next_id(self) -> int:
        return self._next_id

    def snapshot(self) -> Dict[str, Any]:
        return deepcopy(self._state_view())

    def _state_view(self) -> Dict[str, Any]:
        """Borrow state inside the owner for immediate comparison or copying.

        Never expose this view to consumers or mutate its payloads. Public
        snapshots remain detached, independently mutable copies.
        """

        return {
            "baseline": self._baseline,
            "records": self._records,
            "next_id": self._next_id,
            **({} if self._was is None else {"was": self._was}),
        }

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        """Atomically restore feature state and notify an attached owner once."""

        self._apply_mutation(lambda: self._restore_unchecked(snapshot))

    def _restore_unchecked(self, snapshot: Mapping[str, Any]) -> None:
        self._baseline = deepcopy(snapshot.get("baseline"))
        self._records = deepcopy(list(snapshot.get("records", ())))
        self._was = deepcopy(snapshot.get("was"))
        raw_next = snapshot.get("next_id", 1)
        if isinstance(raw_next, bool) or not isinstance(raw_next, Integral):
            raise GeometryError("next feature ID must be a positive integer")
        self._next_id = int(raw_next)

    def _apply_mutation(self, operation: Callable[[], Any]) -> Any:
        """Run one history edit with rollback and one owner publication."""

        before = self.snapshot()
        if self._owner is not None:
            self._owner._feature_history_will_change(self)  # noqa: SLF001
        owner = self._owner
        revision = None if owner is None else owner.revision
        try:
            try:
                result = operation()
                self.validate()
            except Exception:
                self._restore_unchecked(before)
                raise
            if not _values_equal(before, self._state_view()) and owner is not None:
                owner._feature_history_did_change(self)  # noqa: SLF001
        except BaseException as error:
            # An interrupt before the publication undoes the edit; after it the edit stays.
            if not isinstance(error, Exception) and (owner is None or owner.revision == revision):
                self._restore_unchecked(before)
            raise
        return result

    def capture_baseline(self, geometry: "GeometryModel", *, force: bool = False) -> None:
        """Capture current materialized topology before the first feature."""

        if self._owner is not None and geometry is not self._owner:
            raise GeometryError("a feature baseline must be captured from its owner model")
        if self._baseline is not None and not force:
            return
        from .serialization import to_dict

        baseline = to_dict(geometry, include_features=False)

        def apply() -> None:
            self._baseline, self._was = deepcopy(baseline), None

        self._apply_mutation(apply)

    def _capture_baseline_unchecked(
        self, geometry: "GeometryModel", *, force: bool = False
    ) -> None:
        """Loader-only baseline capture without revision publication."""

        if self._baseline is not None and not force:
            return
        from .serialization import to_dict

        self._baseline = to_dict(geometry, include_features=False)
        self._was = None

    def append(
        self,
        kind: str,
        *,
        name: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Sequence[FeatureInputRef]] | None = None,
        suppressed: bool = False,
        kind_version: int = 1,
        dependencies: Sequence[int] = (),
    ) -> FeatureRecord:
        if kind == "geometry.fragment.overlaps":
            from .overlaps import OverlapOwnershipPolicy

            parameters = {} if parameters is None else dict(parameters)
            if "ownership_policy" not in parameters:
                raise GeometryError("overlap feature requires explicit ownership_policy")
            try:
                parameters["ownership_policy"] = OverlapOwnershipPolicy(parameters["ownership_policy"]).value
            except (ValueError, TypeError) as error:
                raise GeometryError("unknown overlap ownership policy") from error
        from ._cut_lineage import current_inputs
        record = FeatureRecord(
            feature_id=self._next_id,
            kind=str(kind),
            name=name or str(kind),
            parameters={} if parameters is None else dict(parameters),
            inputs=current_inputs(self._records, {
                str(port): tuple(items)
                for port, items in ({} if inputs is None else inputs).items()
            }),
            suppressed=bool(suppressed),
            kind_version=kind_version,
            dependencies=tuple(dependencies),
        )
        def apply() -> None:
            self._records.append(record)
            self._next_id += 1

        self._apply_mutation(apply)
        return deepcopy(record)

    def get(self, feature_id: int) -> FeatureRecord:
        """Return a detached feature record safe for inspection."""

        return deepcopy(self._get_record(feature_id))

    def _state_before(self) -> list | None:
        """Before an edit: keep the features that have made the model; and what a cut keeps of that in a saved file."""
        from ._cut_lineage import edited, state_of
        made = [record for record in self._records if record.outputs]
        if self._was is None and made and not any(map(edited, made)):   # (edited: before the file was saved)
            self._was = deepcopy(made)
        return state_of(self._records)

    def _get_record(self, feature_id: int) -> FeatureRecord:
        for record in self._records:
            if record.feature_id == int(feature_id):
                return record
        raise KeyError(f"no feature {feature_id}")

    def remove(self, feature_id: int, *, cascade: bool = False) -> tuple[int, ...]:
        wanted = int(feature_id)
        dependents = self.dependents(wanted, transitive=True)
        if dependents and not cascade:
            raise GeometryError(
                f"feature {wanted} is used by feature(s) {list(dependents)}"
            )
        removed = {wanted, *(dependents if cascade else ())}
        if not any(item.feature_id == wanted for item in self._records):
            raise KeyError(f"no feature {wanted}")
        earliest = min(
            index
            for index, item in enumerate(self._records)
            if item.feature_id in removed
        )

        def apply() -> None:
            from ._cut_lineage import remember_deleted, remember_state
            state = self._state_before()
            remember_deleted(self._records, removed)
            self._records[:] = [
                item for item in self._records if item.feature_id not in removed
            ]
            remember_state(self._records, state)
            if self._records:
                marker = self._records[min(earliest, len(self._records) - 1)]
                marker.state = FeatureStatus.PENDING.value
                marker.diagnostic = _FULL_REPLAY_DIAGNOSTIC

        self._apply_mutation(apply)
        return tuple(sorted(removed))

    def set_suppressed(self, feature_id: int, suppressed: bool = True) -> None:
        record = self._get_record(feature_id)
        made = bool(suppressed)
        if record.suppressed == made:
            return

        def apply() -> None:
            from ._cut_lineage import remember_state
            state = self._state_before()
            record.suppressed = made
            remember_state(self._records, state)
            record.state = FeatureStatus.PENDING.value
            record.diagnostic = None

        self._apply_mutation(apply)

    def update(
        self,
        feature_id: int,
        *,
        name: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Sequence[FeatureInputRef]] | None = None,
        dependencies: Sequence[int] | None = None,
    ) -> FeatureRecord:
        """Atomically replace editable fields and revalidate dependencies."""

        record = self._get_record(feature_id)

        def apply() -> None:
            before = (
                record.name,
                deepcopy(record.parameters),
                deepcopy(record.inputs),
                tuple(record.dependencies),
            )
            if name is not None:
                if not str(name).strip():
                    raise ValueError("a feature name cannot be empty")
                record.name = str(name)
            from ._cut_lineage import BEFORE, CUT, DELETED, MADE_OF, MARK, PIECES, SHAPES, current_inputs, remember_outline, remember_state
            was, state = self._was, self._state_before()
            made_of = remember_outline(record)
            if parameters is not None:
                kept = {key: record.parameters[key] for key in (PIECES, MARK, MADE_OF, SHAPES, BEFORE, DELETED) if record.kind == CUT and key in record.parameters}
                record.parameters = deepcopy(kept | dict(parameters))
            if inputs is not None:
                record.inputs = current_inputs(self._records, {
                    str(port): tuple(references)
                    for port, references in inputs.items()
                })
            if dependencies is not None:
                record.dependencies = tuple(int(item) for item in dependencies)
            remember_outline(record, made_of)
            after = (
                record.name,
                record.parameters,
                record.inputs,
                record.dependencies,
            )
            if not _values_equal(before, after):
                remember_state(self._records, state)
                record.state = FeatureStatus.PENDING.value
                record.diagnostic = None
            else:
                self._was = was

        self._apply_mutation(apply)
        return deepcopy(record)

    def parameter_values(self, key: str) -> Dict[int, Any]:
        """Detached copies of one optional parameter, for features that carry it.

        A cheap scan for optional metadata (for example sketch reference
        links): only matching values are copied, never whole records.
        """

        return {
            int(record.feature_id): deepcopy(record.parameters[key])
            for record in self._records
            if key in record.parameters
        }

    def set_metadata_parameter(self, feature_id: int, key: str, value: Any) -> None:
        """Replace one optional metadata parameter without invalidating output.

        Only the ``reference_links`` metadata of sketch features is supported: it
        does not influence materialization, so the feature stays up to date and
        nothing regenerates. Any other key or feature kind is refused atomically,
        because it could change geometry without invalidation. An empty value
        removes the key.
        """

        record = self._get_record(feature_id)
        if str(key) not in _METADATA_PARAMETERS or record.kind not in _SKETCH_FEATURE_KINDS:
            raise GeometryError(
                f"{key!r} on a {record.kind!r} feature is not metadata; "
                "use update() so the feature is invalidated"
            )

        def apply() -> None:
            if value is None or (isinstance(value, (list, tuple, dict)) and not value):
                record.parameters.pop(str(key), None)
            else:
                record.parameters[str(key)] = deepcopy(value)

        self._apply_mutation(apply)

    def adopt_frozen(
        self,
        geometry: "GeometryModel",
        *,
        kind: str,
        outputs: Mapping[str, EntityRef],
        name: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Sequence[FeatureInputRef]] | None = None,
        kind_version: int = 1,
        dependencies: Sequence[int] = (),
        expected_checksum: str | None = None,
        diagnostic: str | None = None,
    ) -> FeatureRecord:
        """Append an exact, already-materialized feature as frozen.

        This is the public bridge for trusted importers or script features that
        materialize topology through owner-controlled geometry operations but
        have no replay executor in ANYgeometry.  Output references must name
        active entities in ``geometry`` exactly; replacement lineage is never
        followed while adopting a binding.  The canonical closure checksum is
        computed by ANYgeometry and persisted with the record.

        When this history belongs to a model, ``geometry`` must be that owner.
        Feature-ID allocation, record insertion, checksum verification,
        validation, rollback, model revision, and change notification are one
        owner-aware atomic edit.
        ``expected_checksum`` is optional, but lets an importer fail closed if
        the materialization changed between its own validation and adoption.
        """

        from .model import GeometryModel

        if not isinstance(geometry, GeometryModel):
            raise TypeError("frozen feature adoption needs a GeometryModel")
        if self._owner is not None and geometry is not self._owner:
            raise GeometryError(
                "a frozen feature materialization must belong to its history owner"
            )
        if not isinstance(outputs, Mapping):
            raise GeometryError("frozen feature outputs must be an object")

        made: Dict[str, EntityRef] = {}
        for key, reference in outputs.items():
            if not isinstance(key, str) or not key or "\x00" in key:
                raise GeometryError(
                    "frozen feature output keys must be non-empty strings without NUL"
                )
            _validate_entity_ref(reference, f"frozen feature output {key!r}")
            store = {
                "vertex": geometry.vertices,
                "edge": geometry.edges,
                "face": geometry.faces,
            }[reference.kind]
            if reference.id not in store:
                raise GeometryError(
                    f"frozen feature output {key!r} does not reference an active "
                    f"{reference.kind} {reference.id}; adoption never follows lineage"
                )
            made[key] = reference
        if not made:
            raise GeometryError("a frozen feature needs at least one output")

        if expected_checksum is not None:
            if (
                not isinstance(expected_checksum, str)
                or len(expected_checksum) != 64
                or expected_checksum.lower() != expected_checksum
                or any(character not in "0123456789abcdef" for character in expected_checksum)
            ):
                raise GeometryError(
                    "expected frozen materialization checksum must be lowercase SHA-256"
                )
        if diagnostic is not None and (
            not isinstance(diagnostic, str) or not diagnostic.strip() or "\x00" in diagnostic
        ):
            raise GeometryError(
                "frozen feature diagnostic must be a non-empty string without NUL"
            )

        integrity_errors = (
            *geometry.validate_topology(),
            *geometry._validate_structural(),  # noqa: SLF001
        )
        if integrity_errors:
            raise GeometryError(
                "cannot adopt a frozen materialization from an invalid owner model: "
                + "; ".join(integrity_errors)
            )

        record = FeatureRecord(
            feature_id=self._next_id,
            kind=str(kind),
            name=name or str(kind),
            parameters={} if parameters is None else dict(parameters),
            inputs={
                str(port): tuple(references)
                for port, references in ({} if inputs is None else inputs).items()
            },
            kind_version=kind_version,
            dependencies=tuple(dependencies),
            outputs=dict(made),
            state=FeatureStatus.FROZEN.value,
        )
        frozen_diagnostic = diagnostic or (
            f"feature kind {record.kind!r} uses an explicitly adopted, verified "
            "frozen materialization; regeneration requires a compatible executor"
        )
        record.diagnostic = frozen_diagnostic

        def apply() -> None:
            self._records.append(record)
            self._next_id += 1
            record.materialization_checksum = self.materialization_checksum(
                record, geometry
            )
            if (
                expected_checksum is not None
                and record.materialization_checksum != expected_checksum
            ):
                raise GeometryError(
                    f"feature {record.feature_id} frozen materialization checksum "
                    "does not match the expected checksum"
                )
            invalid = self.validate_materialization(record, geometry)
            if invalid is not None:
                raise GeometryError(
                    f"cannot adopt feature {record.feature_id} materialization: {invalid}"
                )

        self._apply_mutation(apply)
        return deepcopy(record)

    def move(self, feature_id: int, index: int) -> None:
        record = self._get_record(feature_id)
        old = self._records.index(record)
        target = max(0, min(int(index), len(self._records) - 1))
        if target == old:
            return

        def apply() -> None:
            from ._cut_lineage import remember_state
            state = self._state_before()
            self._records.pop(old)
            self._records.insert(target, record)
            remember_state(self._records, state)
            record.state = FeatureStatus.PENDING.value
            record.diagnostic = None

        self._apply_mutation(apply)

    def dependencies_of(self, record: FeatureRecord | int) -> tuple[int, ...]:
        made = self._get_record(record) if isinstance(record, int) else record
        dependencies = list(made.dependencies)
        for references in made.inputs.values():
            dependencies.extend(
                item.feature_id
                for item in references
                if isinstance(item, FeatureOutputRef)
            )
        return tuple(dict.fromkeys(dependencies))

    def dependents(self, feature_id: int, *, transitive: bool = False) -> tuple[int, ...]:
        found: list[int] = []
        pending = [int(feature_id)]
        while pending:
            parent = pending.pop(0)
            direct = [
                item.feature_id
                for item in self._records
                if parent in self.dependencies_of(item) and item.feature_id not in found
            ]
            found.extend(direct)
            if transitive:
                pending.extend(direct)
        return tuple(found)

    def validate(self) -> None:
        """Validate every persisted field after possible hostile tampering."""

        _positive_int(self._next_id, "next feature ID")
        if self._baseline is not None:
            if not isinstance(self._baseline, Mapping):
                raise GeometryError("feature-history baseline must be a geometry object")
            if "features" in self._baseline:
                raise GeometryError("feature-history baseline cannot contain another history")
            _validate_json_value(self._baseline, "feature-history baseline")

        seen: set[int] = set()
        for position, record in enumerate(self._records):
            if not isinstance(record, FeatureRecord):
                raise GeometryError(
                    f"feature record {position} has type {type(record).__name__}, "
                    "expected FeatureRecord"
                )
            feature_id = _positive_int(record.feature_id, "feature ID")
            if feature_id in seen:
                raise GeometryError(f"duplicate feature ID {feature_id}")
            if not isinstance(record.kind, str) or not record.kind.strip():
                raise GeometryError(f"feature {feature_id} kind must be a non-empty string")
            if not isinstance(record.name, str) or not record.name.strip():
                raise GeometryError(f"feature {feature_id} name must be a non-empty string")
            if "\x00" in record.kind or "\x00" in record.name:
                raise GeometryError(f"feature {feature_id} kind/name cannot contain NUL")
            _positive_int(record.kind_version, f"feature {feature_id} kind version")
            if not isinstance(record.suppressed, bool):
                raise GeometryError(f"feature {feature_id} suppressed must be boolean")
            if not isinstance(record.parameters, Mapping):
                raise GeometryError(f"feature {feature_id} parameters must be an object")
            _validate_json_value(record.parameters, f"feature {feature_id} parameters")

            if not isinstance(record.dependencies, (tuple, list)):
                raise GeometryError(f"feature {feature_id} dependencies must be ordered")
            dependencies = tuple(
                _positive_int(item, f"feature {feature_id} dependency")
                for item in record.dependencies
            )
            if len(set(dependencies)) != len(dependencies):
                raise GeometryError(f"feature {feature_id} has duplicate dependencies")

            if not isinstance(record.inputs, Mapping):
                raise GeometryError(f"feature {feature_id} inputs must be an object")
            for port, references in record.inputs.items():
                if not isinstance(port, str) or not port:
                    raise GeometryError(
                        f"feature {feature_id} input ports must be non-empty strings"
                    )
                if not isinstance(references, (tuple, list)):
                    raise GeometryError(
                        f"feature {feature_id} input port {port!r} must be ordered"
                    )
                for reference in references:
                    if isinstance(reference, EntityRef):
                        _validate_entity_ref(
                            reference, f"feature {feature_id} input port {port!r}"
                        )
                    elif isinstance(reference, FeatureOutputRef):
                        _validate_feature_output_ref(
                            reference, f"feature {feature_id} input port {port!r}"
                        )
                    else:
                        raise GeometryError(
                            f"feature {feature_id} has an invalid input reference"
                        )
                try:
                    unique_references = set(references)
                except TypeError as error:
                    raise GeometryError(
                        f"feature {feature_id} input port {port!r} is not hashable"
                    ) from error
                if len(unique_references) != len(references):
                    raise GeometryError(
                        f"feature {feature_id} input port {port!r} has duplicate references"
                    )

            if not isinstance(record.outputs, Mapping):
                raise GeometryError(f"feature {feature_id} outputs must be an object")
            for key, reference in record.outputs.items():
                if not isinstance(key, str) or not key:
                    raise GeometryError(
                        f"feature {feature_id} output keys must be non-empty strings"
                    )
                _validate_entity_ref(reference, f"feature {feature_id} output {key!r}")

            try:
                FeatureStatus(record.state)
            except (TypeError, ValueError) as error:
                raise GeometryError(
                    f"feature {feature_id} state contains an unknown enum value"
                ) from error
            if record.diagnostic is not None and not isinstance(record.diagnostic, str):
                raise GeometryError(
                    f"feature {feature_id} diagnostic must be a string or null"
                )
            checksum = record.materialization_checksum
            if checksum is not None and (
                not isinstance(checksum, str)
                or len(checksum) != 64
                or checksum.lower() != checksum
                or any(character not in "0123456789abcdef" for character in checksum)
            ):
                raise GeometryError(
                    f"feature {feature_id} materialization checksum must be lowercase SHA-256"
                )

            for dependency in self.dependencies_of(record):
                if dependency not in seen:
                    raise GeometryError(
                        f"feature {feature_id} depends on later or missing "
                        f"feature {dependency}"
                    )
            seen.add(feature_id)
        if self._next_id <= max(seen, default=0):
            raise GeometryError("next feature ID would reuse an existing feature ID")

    def validate_persistence(self, geometry: "GeometryModel") -> None:
        """Reject history that the strict loader could not restore faithfully."""

        self.validate()
        registry = builtin_feature_registry()
        for record in self._records:
            known = registry.has(record.kind)
            if known and record.state in ("ok", "active") and not record.outputs:
                raise GeometryError(
                    f"active feature {record.feature_id} has no materialized outputs"
                )
            for key, reference in record.outputs.items():
                if not geometry.resolve_ref(reference):
                    raise GeometryError(
                        f"feature {record.feature_id} output {key!r} references "
                        f"missing entity {reference}"
                    )
            if known or record.suppressed:
                continue

            # The strict loader can preserve an unavailable executor only as
            # an explicitly frozen, checksummed last-good materialization.
            # Requiring its canonical state here makes every accepted current-schema
            # document stable under a to_dict -> from_dict -> to_dict cycle.
            if not record.outputs or record.materialization_checksum is None:
                raise GeometryError(
                    f"unknown feature {record.feature_id} requires verified "
                    "last-good outputs and a materialization checksum"
                )
            diagnostic = self.validate_materialization(record, geometry)
            if diagnostic is not None:
                raise GeometryError(
                    f"unknown feature {record.feature_id} has no verified "
                    f"last-good materialization: {diagnostic}"
                )

    def resolve(
        self, reference: FeatureInputRef, geometry: "GeometryModel"
    ) -> tuple[EntityRef, ...]:
        if isinstance(reference, EntityRef):
            return geometry.resolve_ref(reference)
        record = self._get_record(reference.feature_id)
        if record.suppressed or record.state not in ("ok", "active", "frozen"):
            return ()
        materialized = record.outputs.get(reference.output_key)
        if materialized is None and reference.kind == "face":
            from ._cut_lineage import renamed_pieces

            return tuple(dict.fromkeys(
                item for piece in renamed_pieces(record, reference.output_key) for item in geometry.resolve_ref(piece)))
        if materialized is None or materialized.kind != reference.kind:
            return ()
        return geometry.resolve_ref(materialized)

    def materialization_checksum(
        self, record: FeatureRecord | int, geometry: "GeometryModel"
    ) -> str:
        """Hash the resolved topology owned by one feature.

        The payload contains output-slot identity plus the complete face/edge/
        vertex closure needed to view or mesh those outputs.  It deliberately
        excludes labels and unrelated downstream topology.
        """

        made = self._get_record(record) if isinstance(record, int) else record
        selected: dict[str, set[int]] = {kind: set() for kind in _KINDS}
        resolved_outputs: dict[str, list[list[object]]] = {}

        for key, reference in sorted(made.outputs.items()):
            current = geometry.resolve_ref(reference)
            resolved_outputs[key] = [[item.kind, item.id] for item in current]
            for item in current:
                selected[item.kind].add(item.id)

        for face_id in tuple(selected["face"]):
            face = geometry.faces.get(face_id)
            if face is None:
                continue
            for loop in (face.loop,) + tuple(face.holes):
                selected["edge"].update(item.edge for item in loop)
            # ``Face.corners`` contains loop positions, not entity IDs.  The
            # oriented-start translation is explicit even though the complete
            # edge closure below normally contributes the same vertices.
            selected["vertex"].update(_face_corner_vertex_ids(face, geometry))

        for edge_id in tuple(selected["edge"]):
            edge = geometry.edges.get(edge_id)
            if edge is None:
                continue
            selected["vertex"].update((edge.start, edge.end))
            if isinstance(edge.curve, Arc):
                selected["vertex"].add(edge.curve.via_vertex)
            elif isinstance(edge.curve, Spline):
                selected["vertex"].update(edge.curve.control_vertices)

        selected_refs = {
            (kind, identifier)
            for kind, identifiers in selected.items()
            for identifier in identifiers
        }
        payload = {
            "outputs": resolved_outputs,
            "vertices": [
                _closure_vertex(geometry.vertices[item])
                for item in sorted(selected["vertex"])
                if item in geometry.vertices
            ],
            "edges": [
                _closure_edge(geometry.edges[item])
                for item in sorted(selected["edge"])
                if item in geometry.edges
            ],
            "faces": [
                _closure_face(geometry.faces[item])
                for item in sorted(selected["face"])
                if item in geometry.faces
            ],
            "groups": {
                name: [
                    [reference.kind, reference.id]
                    for reference in geometry.group(name, resolve=False)
                    if (reference.kind, reference.id) in selected_refs
                ]
                for name in sorted(geometry.groups)
                if any(
                    (reference.kind, reference.id) in selected_refs
                    for reference in geometry.group(name, resolve=False)
                )
            },
            "tags": [
                {
                    "entity": [reference.kind, reference.id],
                    "values": sorted(values),
                }
                for reference, values in sorted(
                    geometry.tags.items(),
                    key=lambda item: (item[0].kind, item[0].id),
                )
                if (reference.kind, reference.id) in selected_refs
            ],
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def validate_materialization(
        self, record: FeatureRecord | int, geometry: "GeometryModel"
    ) -> str | None:
        """Return a blocking diagnostic when a frozen materialization is bad."""

        made = self._get_record(record) if isinstance(record, int) else record
        if made.suppressed:
            return None
        if not made.outputs:
            return f"feature {made.feature_id} has no last-good outputs"
        for key, reference in made.outputs.items():
            if not geometry.resolve_ref(reference):
                return f"feature {made.feature_id} output {key!r} is unresolved"
        if made.materialization_checksum is None:
            return f"feature {made.feature_id} has no materialization checksum"
        try:
            actual = self.materialization_checksum(made, geometry)
        except (TypeError, ValueError) as error:
            return f"feature {made.feature_id} materialization is invalid: {error}"
        if actual != made.materialization_checksum:
            return f"feature {made.feature_id} materialization checksum does not match"
        return None

    @staticmethod
    def _incremental_additive(kind: str) -> bool:
        return kind in _INCREMENTAL_ADDITIVE_FEATURES or kind.startswith("generator.")

    def _incremental_start(
        self, dirty_index: int, registry: FeatureRegistry, geometry: "GeometryModel"
    ) -> tuple[int, bool] | None:
        """Return a safe replay start and whether the suffix needs fresh closure."""

        start = dirty_index
        force_new = False
        positions = {
            record.feature_id: index for index, record in enumerate(self._records)
        }
        from ._cut_lineage import crosses
        while True:
            earlier = start
            for record in self._records[start:]:
                replay_mode = registry.replay_mode(record.kind)
                if (
                    self._incremental_additive(record.kind)
                    or replay_mode == "additive"
                    or record.suppressed
                ):
                    continue
                if (
                    record.kind not in _INCREMENTAL_MUTATING_FEATURES
                    and replay_mode != "mutating"
                ):
                    return None
                force_new = True
                if not record.outputs:
                    # A newly appended modifier has an exact live prefix to
                    # consume and no earlier materialization to retire.  Run
                    # it directly so feature-authored boundary identities are
                    # not needlessly regenerated on first publication.
                    continue
                for references in record.inputs.values():
                    for reference in references:
                        if isinstance(reference, FeatureOutputRef):
                            earlier = min(earlier, positions[reference.feature_id])
                        elif record.outputs:
                            # A materialized modifier with a raw topology input
                            # has no exact pre-feature checkpoint to replay.
                            return None
                if crosses((record,), geometry):
                    # It divided the plate's edges as well: they are made again too.
                    # The plate can have been through other cuts since.
                    ways = list(record.inputs["target"])
                    while ways:
                        reference = ways.pop()
                        if not isinstance(reference, FeatureOutputRef):
                            return None
                        source = self._records[positions[reference.feature_id]]
                        earlier = min(earlier, positions[reference.feature_id])
                        if reference.kind == "face":
                            ways.extend(item for port, references in source.inputs.items() for item in references
                                        if item.kind == "face" or item.kind == "edge" and
                                        not (source.kind == "geometry.sketch.cut" and port == "profile"))
            if earlier == start:
                return start, force_new
            start = earlier

    def _earliest_dirty_index(self) -> int | None:
        for index, record in enumerate(self._records):
            clean_state = (
                FeatureStatus.SUPPRESSED.value
                if record.suppressed
                else FeatureStatus.OK.value
            )
            if record.state not in (clean_state, FeatureStatus.ACTIVE.value):
                return index
        return None

    def _regenerate_incremental(
        self,
        geometry: "GeometryModel",
        registry: FeatureRegistry,
        dirty_index: int,
        *,
        force_new: bool = False,
        reuse_detached: bool = False,
    ) -> RegenerationReport:
        """Replay one additive dirty suffix on a clone of live materialization.

        Clean prefix entities stay in the clone with their active IDs.  Each
        dirty feature executes above the owner's allocator high-water mark.
        Stable output keys and exact ID-independent closure payloads decide
        whether the old binding is retained; no spatial or tolerance match is
        involved.
        """

        from ._cut_lineage import ByHand, made_by
        try:
            by_hand = ByHand(self._records, geometry, self._baseline, registry,
                             {record.feature_id for record in self._records[dirty_index:]}, was=self._was)
        except GeometryError as error:
            return RegenerationReport(False, (), diagnostic=str(error))
        # Only the explicit disposable-stage entry point may consume this
        # model directly. Public atomic replay always makes its own clone.
        working = geometry if reuse_detached else geometry.clone(include_features=False)
        working.reserve_id_state(geometry.id_state())
        from ._cut_lineage import crosses, follow_copies, forget_deleted, know_openings_again, take_marks_away
        take_marks_away(working, self._records[dirty_index:])
        replayed = deepcopy(self._records)
        know_openings_again(replayed)
        deleted = forget_deleted(replayed)
        by_id = {record.feature_id: record for record in replayed}
        crossing = crosses(self._records, geometry)
        previous_outputs = {
            (record.feature_id, key): geometry.resolve_ref(reference)
            for record in self._records
            for key, reference in record.outputs.items()
        }
        results = [
            FeatureResult(
                record.feature_id,
                record.state,
                dict(record.outputs),
                record.diagnostic,
            )
            for record in replayed[:dirty_index]
        ]
        discard_new: set[EntityRef] = set()
        retire_old: set[EntityRef] = set()
        discarded_roles: Dict[EntityRef, tuple[EntityRef, ...]] = {}

        for record, previous in zip(
            replayed[dirty_index:], self._records[dirty_index:]
        ):
            old_outputs = dict(previous.outputs)
            record.diagnostic = None
            if record.suppressed:
                record.outputs = {}
                record.state = FeatureStatus.SUPPRESSED.value
                for reference in old_outputs.values():
                    retire_old.update(_entity_closure_refs((reference,), geometry))
                results.append(FeatureResult(record.feature_id, record.state))
                continue

            resolved: Dict[str, tuple[EntityRef, ...]] = {}
            if crossing:
                record.inputs = follow_copies(record, by_id, self._records, geometry, working)
            blocked = next(
                (
                    f"dependency {dependency} is not active"
                    for dependency in record.dependencies
                    if by_id[dependency].state != FeatureStatus.OK.value
                ),
                None,
            )
            for port, references in record.inputs.items():
                if blocked:
                    break
                made: list[EntityRef] = []
                for reference in references:
                    if isinstance(reference, EntityRef):
                        current = working.resolve_ref(reference)
                    else:
                        source = by_id[reference.feature_id]
                        materialized = source.outputs.get(reference.output_key)
                        current = (
                            ()
                            if source.state != FeatureStatus.OK.value
                            or materialized is None
                            else working.resolve_ref(materialized)
                        )
                    if not current:
                        blocked = f"input {port!r} cannot be resolved"
                        break
                    if record.kind == "geometry.loft" and (len(current) != 1 or current[0].kind != "edge"):
                        blocked = f"loft input {port!r} changed topology; reselect its profile edges"
                        break
                    made.extend(current)
                if blocked:
                    break
                resolved[port] = tuple(dict.fromkeys(made))
            if blocked:
                record.outputs = {}
                record.state = FeatureStatus.BLOCKED.value
                record.diagnostic = blocked
                for reference in old_outputs.values():
                    retire_old.update(_entity_closure_refs((reference,), geometry))
                results.append(
                    FeatureResult(record.feature_id, record.state, diagnostic=blocked)
                )
                continue

            snapshot = working.topology_snapshot()
            try:
                execution = registry.execute(working, record, resolved)
                outputs = {str(key): value for key, value in execution.outputs.items()}
                for key, reference in outputs.items():
                    if not key or not isinstance(reference, EntityRef):
                        raise GeometryError(
                            f"feature {record.feature_id} returned an invalid output"
                        )
                    store = {
                        "vertex": working.vertices,
                        "edge": working.edges,
                        "face": working.faces,
                    }[reference.kind]
                    if reference.id not in store:
                        raise GeometryError(
                            f"feature {record.feature_id} output {key!r} is missing"
                        )
                errors = working.validate_topology()
                if errors:
                    raise GeometryError("; ".join(errors))
            except Exception as error:
                working.restore_topology(snapshot)
                detail = str(error) or type(error).__name__
                return RegenerationReport(
                    False,
                    tuple(results)
                    + (FeatureResult(record.feature_id, "failed", diagnostic=detail),),
                    diagnostic=f"feature {record.feature_id} failed: {detail}",
                )

            if record.kind == "geometry.solid_prism" and old_outputs == outputs:
                record.outputs = outputs
            elif not force_new and old_outputs and _exact_outputs_equal(
                old_outputs, geometry, outputs, working
            ):
                for key in old_outputs:
                    _bind_topology_roles(outputs[key],working,old_outputs[key],geometry,
                                         discarded_roles, _stable_face_edges=record.kind == "geometry.loft")
                record.outputs = old_outputs
                for reference in outputs.values():
                    discard_new.update(_entity_closure_refs((reference,), working))
            else:
                record.outputs = outputs
                for reference in old_outputs.values():
                    retire_old.update(_entity_closure_refs((reference,), geometry))
            record.state = FeatureStatus.OK.value
            results.append(
                FeatureResult(record.feature_id, record.state, dict(record.outputs))
            )

        transition_by_old: Dict[EntityRef, tuple[EntityRef, ...]] = {}
        edge_directions: Dict[EntityRef, bool] = {}
        new_by_id = {record.feature_id: record for record in replayed}
        working_history = working.replacement_history()
        from ._cut_lineage import copied_as, cut_lineage, move_owners, is_copy, move_ties, redivided, refuse_lost, refuse_uncertain, refuse_vanished, staying
        try:
            by_hand.after(working, new_by_id)
            leads, _, lines, points = cut_lineage(self._records, new_by_id, geometry, working)
            refuse_uncertain(geometry, leads, lines)
            edge_directions.update((old, True) for line in lines for old in line.turned() if old in leads)
            divided = redivided(self._records, new_by_id, geometry, working, leads)
            stay = staying(new_by_id, working, False) if divided else ()
            for (feature_id, key), old_items in previous_outputs.items():
                if feature_id in divided:
                    now = new_by_id[feature_id].outputs.get(key)
                    if now is None or working.resolve_ref(now) != old_items:
                        transition_by_old.update((old, ()) for old in old_items if old not in leads and old not in stay)
                    continue
                new_binding = new_by_id[feature_id].outputs.get(key)
                if new_binding is None and leads:
                    new_binding = copied_as(key, new_by_id[feature_id].outputs, transition_by_old | leads)
                descendants = (
                    () if new_binding is None else working.resolve_ref(new_binding)
                )
                if len(old_items) == len(descendants):
                    for old, new in zip(old_items, descendants):
                        if old in leads:
                            continue
                        if leads and is_copy(new_by_id[feature_id]):    # its names tell what is what
                            if old != new:
                                transition_by_old[old] = (new,)
                                if edge_directions.get(EntityRef("edge", int(key.rsplit("/", 1)[-1])) if old.kind == "edge" else None):
                                    edge_directions[old] = True
                            continue
                        exact_replacement = working_history.get(old)
                        if exact_replacement == (new,):
                            transition_by_old[old] = exact_replacement
                            continue
                        _bind_topology_roles(
                            old,
                            geometry,
                            new,
                            working,
                            transition_by_old,
                            _edge_directions=edge_directions,
                            _stable_face_edges=new_by_id[feature_id].kind == "geometry.loft",
                        )
                else:
                    for old in old_items:
                        if old in leads:
                            continue
                        same_kind = tuple(
                            item for item in descendants if item.kind == old.kind
                        )
                        if old not in same_kind:
                            transition_by_old[old] = same_kind
        except GeometryError as error:
            return RegenerationReport(
                False,
                tuple(results),
                diagnostic=f"cannot preserve feature lineage: {error}",
            )
        transition_by_old.update(leads)
        retired = {ref for ref in leads if ref.kind == "edge" and ref.id in geometry.edges}
        retire_old.update(retired)
        ends = {vertex for ref in retired for vertex in (geometry.edges[ref.id].start, geometry.edges[ref.id].end)}
        retire_old.update(ref for ref in leads if ref.kind == "vertex" and ref.id in ends and not any(
            EntityRef("edge", edge) not in retire_old for edge in working.edges_using_vertex(ref.id)))
        transitions = tuple(transition_by_old.items())

        kept = _entity_closure_refs(
            (
                reference
                for record in replayed
                for reference in record.outputs.values()
            ),
            working,
        )
        protected_inputs: set[EntityRef] = set()
        for record in replayed:
            for references in record.inputs.values():
                for reference in references:
                    if isinstance(reference, EntityRef):
                        current = working.resolve_ref(reference)
                    else:
                        source = new_by_id[reference.feature_id]
                        binding = source.outputs.get(reference.output_key)
                        current = () if binding is None else working.resolve_ref(binding)
                    protected_inputs.update(_entity_closure_refs(current, working))
        kept.update(protected_inputs)
        conflicting = [
            old
            for old, descendants in transitions
            if old in kept and old not in descendants
        ]
        if conflicting:
            return RegenerationReport(
                False,
                tuple(results),
                diagnostic=(
                    "cannot replace feature output shared by a preserved output: "
                    + ", ".join(map(str, conflicting))
                ),
            )
        discard_new.difference_update(kept)
        retire_old.difference_update(kept)

        existing_history = working.replacement_history()
        pending_transitions: list[
            tuple[EntityRef, tuple[EntityRef, ...]]
        ] = []
        for old, descendants in transitions:
            if old not in existing_history:
                pending_transitions.append((old, descendants))
                continue
            if working.resolve_ref(old) != descendants:
                return RegenerationReport(
                    False,
                    tuple(results),
                    diagnostic=(
                        "cannot preserve feature lineage: replacement history "
                        f"conflicts for {old}"
                    ),
                )

        def remove_exact(references: Iterable[EntityRef]) -> None:
            selected = set(references)
            for region_id, region in tuple(working.solid_regions.items()):
                source_faces = {EntityRef("face", h.id) for h in region.face_refs}
                if source_faces.intersection(selected):
                    if not source_faces.issubset(selected):
                        raise GeometryError("solid region topology conflict: partial feature retirement")
                    working._set_solid_region(region_id, None)
            for reference in sorted(
                selected,
                key=lambda item: (
                    {"face": 0, "edge": 1, "vertex": 2}[item.kind],
                    -item.id,
                ),
            ):
                store = {
                    "vertex": working.vertices,
                    "edge": working.edges,
                    "face": working.faces,
                }[reference.kind]
                if reference.id not in store:
                    continue
                if reference.kind == "face":
                    working.remove_face(reference.id, record=False)
                elif reference.kind == "edge":
                    working.remove_edge(reference.id, record=False)
                else:
                    working.remove_vertex(reference.id, record=False)

        try:
            with working.transaction():
                _discard_equivalent_unpublished_owners(
                    working,geometry,discard_new,discarded_roles)
                if leads:
                    move_owners(geometry, working, leads, lines)
                    move_ties(geometry, working, transition_by_old, retire_old)
                _transfer_regenerated_structural_owners(
                    working,geometry,retire_old,transition_by_old,edge_directions,leads)
                remove_exact(discard_new)
                remove_exact(retire_old)
                working.record_replacements_atomic((*discarded_roles.items(),*pending_transitions))
                if leads:
                    refuse_lost(geometry, working, self._records, lines, points)
                    refuse_vanished(geometry, working, self._records, new_by_id)
        except GeometryError as error:
            return RegenerationReport(
                False,
                tuple(results),
                diagnostic=f"cannot preserve feature lineage: {error}",
            )

        for record in replayed:
            record.materialization_checksum = (
                self.materialization_checksum(record, working)
                if record.state == FeatureStatus.OK.value and record.outputs
                else None
            )
        by_hand.keep(replayed, working)
        if reuse_detached:
            # Topology is already installed in the disposable stage and was
            # qualified after execution. restore still copies and validates
            # all history fields; no borrowed mutable history escapes.
            self.restore({"baseline":self._baseline,"records":replayed,"next_id":self._next_id,"was":made_by(self._was,replayed,working)})
        else:
            staged = FeatureHistory(
                baseline=self._baseline,
                records=replayed,
                next_id=self._next_id,
            )
            staged._was = made_by(self._was, replayed, working)
            from .r4_trim_membership import deciding_document
            with deciding_document():           # publishing a replay, not a load
                geometry.restore_design(
                    {
                        "topology": working.topology_snapshot(),
                        "features": staged.snapshot(),
                    }
                )
        return RegenerationReport(True, tuple(results), transitions)

    def regenerate(
        self,
        geometry: "GeometryModel",
        registry: FeatureRegistry,
    ) -> RegenerationReport:
        """Atomically replay the history from its base materialization."""

        return self._regenerate(geometry,registry)

    def _regenerate(
        self,
        geometry: "GeometryModel",
        registry: FeatureRegistry,
        *,
        appended_feature_ids: Sequence[int] = (),
    ) -> RegenerationReport:

        self.validate()
        unknown = [
            record
            for record in self._records
            if not record.suppressed and not registry.has(record.kind)
        ]
        if unknown:
            results = []
            for record in unknown:
                diagnostic = self.validate_materialization(record, geometry)
                state = "frozen" if diagnostic is None else "invalid"
                results.append(
                    FeatureResult(
                        record.feature_id,
                        state,
                        dict(record.outputs),
                        diagnostic,
                    )
                )
            identifiers = ", ".join(str(record.feature_id) for record in unknown)
            detail = next(
                (item.diagnostic for item in results if item.diagnostic),
                f"no executor is available for frozen feature(s) {identifiers}",
            )
            return RegenerationReport(
                False,
                tuple(results),
                diagnostic=f"regeneration is disabled: {detail}",
            )

        dirty_index = self._earliest_dirty_index()
        force_full_replay = any(
            record.diagnostic == _FULL_REPLAY_DIAGNOSTIC
            for record in self._records
        )
        if dirty_index is None and self._records:
            return RegenerationReport(
                True,
                tuple(
                    FeatureResult(
                        record.feature_id,
                        record.state,
                        dict(record.outputs),
                        record.diagnostic,
                    )
                    for record in self._records
                ),
            )
        dirty_index = 0 if dirty_index is None else dirty_index
        # Every replay path below runs executors on (a clone of) this model or publishes into it.
        from .r4_trim_membership import require_supported_model
        require_supported_model(geometry)
        from ._cut_lineage import crosses, refuse_another_plate
        if crosses(self._records, geometry):
            try:
                refuse_another_plate(self._records, geometry)
            except GeometryError as error:
                return RegenerationReport(False, (), diagnostic=str(error))
        incremental = (
            None
            if force_full_replay
            else self._incremental_start(dirty_index, registry, geometry)
        )
        if incremental is not None:
            start, force_new = incremental
            if start == 0 and force_new:
                # A modifier whose exact FeatureOutputRef dependency reaches
                # the beginning of history must replay from the captured
                # baseline.  It cannot use the live-topology incremental path,
                # but the dependency walk above has proved a full replay safe.
                force_full_replay = True
                dirty_index = 0
            else:
                suffix=self._records[start:]
                reuse_detached=bool(appended_feature_ids) and not force_new and (
                    tuple(appended_feature_ids)==tuple(record.feature_id for record in suffix)
                    and start==dirty_index
                    and all(
                        not record.outputs and record.materialization_checksum is None
                        and not record.suppressed
                        and registry.replay_mode(record.kind)!="mutating"
                        and (self._incremental_additive(record.kind)
                             or registry.replay_mode(record.kind)=="additive")
                        for record in suffix
                    )
                )
                incremental_report = self._regenerate_incremental(
                    geometry, registry, start, force_new=force_new,
                    reuse_detached=reuse_detached,
                )
                if (
                    incremental_report.success
                    or "cannot transfer face ownership: replacement face(s) are already owned"
                    not in (incremental_report.diagnostic or "")
                ):
                    return incremental_report
                # Structural generators materialize their own fresh Sheet.
                # Incremental replay temporarily contains both that owner and
                # the old generated owner, so lineage transfer is ambiguous.
                # Retry the already-detached operation from the exact feature
                # baseline, where only the new generator owner exists.  This
                # is identity/history replay, never a proximity repair.
                force_full_replay = True
                dirty_index = 0
        if dirty_index > 0 and not force_full_replay and self._baseline is not None:
            # A sketch cut may target a face authored in the exact baseline.
            # Full replay restores that pre-cut face before executing every
            # associative profile again. This exception is deliberately scoped
            # to cuts; generic modifiers still require their checkpoint.
            baseline_faces={int(item['id']) for item in self._baseline.get('faces',())}
            modifiers=[r for r in self._records if r.outputs and not r.suppressed and not self._incremental_additive(r.kind)]
            if modifiers and all(r.kind=='geometry.sketch.cut' for r in modifiers):
                raw=[(name,ref) for r in modifiers for name,refs in r.inputs.items() for ref in refs if not isinstance(ref,FeatureOutputRef)]
                if (raw or crosses(self._records, geometry)) and all(name=='target' and ref.kind=='face' and ref.id in baseline_faces for name,ref in raw):
                    force_full_replay=True
                    dirty_index=0
        if dirty_index > 0 and not force_full_replay:
            return RegenerationReport(
                False,
                tuple(
                    FeatureResult(
                        record.feature_id,
                        record.state,
                        dict(record.outputs),
                        record.diagnostic,
                    )
                    for record in self._records
                ),
                diagnostic=(
                    "regeneration requires an exact pre-feature checkpoint: "
                    "a dirty mutating feature uses raw topology after a clean prefix; "
                    "bind feature-owned inputs with FeatureOutputRef"
                ),
            )
        from .serialization import from_dict, to_dict

        from ._cut_lineage import ByHand
        try:
            by_hand = ByHand(self._records, geometry, self._baseline, registry, was=self._was)
        except GeometryError as error:
            return RegenerationReport(False, (), diagnostic=str(error))
        baseline = (
            to_dict(geometry, include_features=False)
            if self._baseline is None
            else deepcopy(self._baseline)
        )

        previous_history = geometry.replacement_history()
        previous_outputs = {
            (record.feature_id, key): geometry.resolve_ref(reference)
            for record in self._records
            for key, reference in record.outputs.items()
        }
        from .r4_trim_membership import deciding_document
        with deciding_document():           # replay input, not a load
            working = from_dict(deepcopy(baseline))
        working.reserve_id_state(geometry.id_state())
        replayed = deepcopy(self._records)
        from ._cut_lineage import crosses, follow_copies, forget_deleted, know_openings_again
        know_openings_again(replayed)
        deleted = forget_deleted(replayed)
        def retain_prism_identity(record):
            # Retain IDs only after this feature's dependencies and inputs are
            # known to be active. Preloading blocked features would publish
            # materialized solids with no active producer after full replay.
            if record.kind != "geometry.solid_prism":
                return
            for region_id, region in geometry.solid_regions.items():
                if region.provenance.get("feature_id") != record.feature_id:
                    continue
                if region_id in working.solid_regions:
                    continue
                for vertex_id in region.vertex_ids:
                    if vertex_id in working.vertices:
                        raise GeometryError("solid full replay vertex identity conflict")
                    working._vertices[vertex_id] = geometry.vertices[vertex_id]
                for handle in region.face_refs:
                    face = geometry.faces[handle.id]
                    if handle.id in working.faces:
                        raise GeometryError("solid full replay face identity conflict")
                    working._faces[handle.id] = face
                    for use in face.loop:
                        working._edges[use.edge] = geometry.edges[use.edge]
                working._solid_regions[region_id] = region.rebound(working.model_id)
                working._rebuild_incidence()
        by_id = {record.feature_id: record for record in replayed}
        crossing = crosses(self._records, geometry)
        results: list[FeatureResult] = []

        for record in replayed:
            record.outputs = {}
            record.diagnostic = None
            if record.suppressed:
                record.state = "suppressed"
                results.append(FeatureResult(record.feature_id, record.state))
                continue
            resolved: Dict[str, tuple[EntityRef, ...]] = {}
            if crossing:
                record.inputs = follow_copies(record, by_id, self._records, geometry, working)
            blocked = next(
                (
                    f"dependency {dependency} is not active"
                    for dependency in record.dependencies
                    if by_id[dependency].state != "ok"
                ),
                None,
            )
            for port, references in record.inputs.items():
                if blocked:
                    break
                made: list[EntityRef] = []
                for reference in references:
                    if isinstance(reference, EntityRef):
                        current = working.resolve_ref(reference)
                    else:
                        source = by_id[reference.feature_id]
                        materialized = source.outputs.get(reference.output_key)
                        current = (
                            ()
                            if source.state != "ok" or materialized is None
                            else working.resolve_ref(materialized)
                        )
                    if not current:
                        blocked = f"input {port!r} cannot be resolved"
                        break
                    if record.kind == "geometry.loft" and (len(current) != 1 or current[0].kind != "edge"):
                        blocked = f"loft input {port!r} changed topology; reselect its profile edges"
                        break
                    made.extend(current)
                if blocked:
                    break
                resolved[port] = tuple(dict.fromkeys(made))
            if blocked:
                record.state = "blocked"
                record.diagnostic = blocked
                results.append(
                    FeatureResult(record.feature_id, record.state, diagnostic=blocked)
                )
                continue

            snapshot = working.topology_snapshot()
            working.begin_replacement_log()
            try:
                retain_prism_identity(record)
                execution = registry.execute(working, record, resolved)
                outputs = {str(key): value for key, value in execution.outputs.items()}
                for key, reference in outputs.items():
                    if not key or not isinstance(reference, EntityRef):
                        raise GeometryError(
                            f"feature {record.feature_id} returned an invalid output"
                        )
                    if not working.resolve_ref(reference):
                        raise GeometryError(
                            f"feature {record.feature_id} output {key!r} is missing"
                        )
                errors = working.validate_topology()
                if errors:
                    raise GeometryError("; ".join(errors))
            except Exception as error:
                working.restore_topology(snapshot)
                detail = str(error) or type(error).__name__
                return RegenerationReport(
                    False,
                    tuple(results)
                    + (FeatureResult(record.feature_id, "failed", diagnostic=detail),),
                    diagnostic=f"feature {record.feature_id} failed: {detail}",
                )
            record.outputs = outputs
            record.state = "ok"
            results.append(FeatureResult(record.feature_id, "ok", dict(outputs)))

        transition_by_old: Dict[EntityRef, tuple[EntityRef, ...]] = {}
        edge_directions: Dict[EntityRef, bool] = {}
        new_by_id = {record.feature_id: record for record in replayed}
        working_history = working.replacement_history()
        # A downstream topology feature and its upstream producer can resolve
        # to the same old terminal entity.  Iterate in history order and let
        # the latest producer own that transition; otherwise an upstream
        # aggregate output could conflict with the child's more precise slot.
        from ._cut_lineage import copied_as, cut_lineage, is_copy, redivided, refuse_not_as_it_was, staying
        only_cuts = all(
            record.kind == "geometry.sketch.cut" or self._incremental_additive(record.kind) or registry.replay_mode(record.kind) == "additive"
            for record in (*self._records, *replayed))
        try:
            by_hand.after(working, new_by_id)
            leads, superseded, *_ = cut_lineage(
                self._records, new_by_id, geometry, working,
                [EntityRef(kind, int(item["id"])) for kind, name in (("edge", "edges"), ("face", "faces"))
                 for item in baseline.get(name, ())], only_cuts)
            divided = redivided(self._records, new_by_id, geometry, working, leads)
            stay = staying(new_by_id, working, True) if divided else ()
            for (feature_id, key), old_items in previous_outputs.items():
                if feature_id in divided:
                    now = new_by_id[feature_id].outputs.get(key)
                    if now is None or working.resolve_ref(now) != old_items:
                        transition_by_old.update((old, ()) for old in old_items if old not in leads and old not in stay)
                    continue
                new_binding = new_by_id[feature_id].outputs.get(key)
                if new_binding is None and leads:
                    new_binding = copied_as(key, new_by_id[feature_id].outputs, transition_by_old | leads)
                descendants = (
                    () if new_binding is None else working.resolve_ref(new_binding)
                )
                if len(old_items) == len(descendants):
                    for old, new in zip(old_items, descendants):
                        if old in leads:
                            continue
                        if leads and is_copy(new_by_id[feature_id]):    # its names tell what is what
                            if old != new:
                                transition_by_old[old] = (new,)
                                if edge_directions.get(EntityRef("edge", int(key.rsplit("/", 1)[-1])) if old.kind == "edge" else None):
                                    edge_directions[old] = True
                            continue
                        exact_replacement = working_history.get(old)
                        if exact_replacement == (new,):
                            transition_by_old[old] = exact_replacement
                            continue
                        _bind_topology_roles(
                            old,
                            geometry,
                            new,
                            working,
                            transition_by_old,
                            _edge_directions=edge_directions,
                            _stable_face_edges=new_by_id[feature_id].kind == "geometry.loft",
                        )
                else:
                    for old in old_items:
                        if old in leads:
                            continue
                        same_kind = tuple(
                            item for item in descendants if item.kind == old.kind
                        )
                        if old not in same_kind:
                            transition_by_old[old] = same_kind
        except GeometryError as error:
            return RegenerationReport(
                False,
                tuple(results),
                diagnostic=f"cannot preserve feature lineage: {error}",
            )
        transition_by_old.update(leads)
        transitions = list(transition_by_old.items())

        historical = [item for item in previous_history.items() if item[0] not in superseded]
        try:
            working.record_replacements_atomic((*historical, *transitions))
            refuse_not_as_it_was(geometry, working, self._records, new_by_id, deleted)
        except GeometryError as error:
            return RegenerationReport(
                False,
                tuple(results),
                diagnostic=f"cannot preserve feature lineage: {error}",
            )

        for record in replayed:
            record.materialization_checksum = (
                self.materialization_checksum(record, working)
                if record.state == "ok" and record.outputs
                else None
            )
        by_hand.keep(replayed, working)
        staged = FeatureHistory(
            baseline=baseline,
            records=replayed,
            next_id=self._next_id,
        )
        staged._was = None if replayed else made_by(self._was, (), working)
        from .r4_trim_membership import deciding_document
        with deciding_document():           # publishing a replay, not a load
            geometry.restore_design(
                {
                    "topology": working.topology_snapshot(),
                    "features": staged.snapshot(),
                }
            )
        return RegenerationReport(True, tuple(results), tuple(transitions))


def _one(
    inputs: Mapping[str, tuple[EntityRef, ...]], port: str, kind: str
) -> EntityRef:
    values = inputs.get(port, ())
    if len(values) != 1 or values[0].kind != kind:
        raise GeometryError(f"feature input {port!r} needs one {kind}")
    return values[0]


def _created_outputs(
    geometry: "GeometryModel", before: Mapping[str, set[int]]
) -> Dict[str, EntityRef]:
    stores = {
        "vertex": geometry.vertices,
        "edge": geometry.edges,
        "face": geometry.faces,
    }
    outputs: Dict[str, EntityRef] = {}
    for kind in _KINDS:
        made = sorted(set(stores[kind]) - before[kind])
        for index, identifier in enumerate(made):
            outputs[f"{kind}/{index}"] = EntityRef(kind, identifier)  # type: ignore[arg-type]
    return outputs


def _before(geometry: "GeometryModel") -> Dict[str, set[int]]:
    return {
        "vertex": set(geometry.vertices),
        "edge": set(geometry.edges),
        "face": set(geometry.faces),
    }


def builtin_feature_registry() -> FeatureRegistry:
    """Return the neutral executors shipped by ANYgeometry."""

    registry = FeatureRegistry()

    def point(geometry, feature, inputs):
        del inputs
        position = feature.parameters.get("position", (0.0, 0.0, 0.0))
        return {"point": EntityRef("vertex", geometry.add_point(*position))}

    def line(geometry, feature, inputs):
        del feature
        start = _one(inputs, "start", "vertex")
        end = _one(inputs, "end", "vertex")
        return {"edge": EntityRef("edge", geometry.add_line(start.id, end.id))}

    def arc(geometry, feature, inputs):
        del feature
        start = _one(inputs, "start", "vertex")
        via = _one(inputs, "via", "vertex")
        end = _one(inputs, "end", "vertex")
        return {"edge": EntityRef("edge", geometry.add_arc(start.id, via.id, end.id))}

    def spline(geometry, feature, inputs):
        del feature
        start = _one(inputs, "start", "vertex")
        end = _one(inputs, "end", "vertex")
        controls = inputs.get("controls", ())
        if any(item.kind != "vertex" for item in controls):
            raise GeometryError("spline controls must be vertices")
        edge = geometry.add_spline(start.id, [item.id for item in controls], end.id)
        return {"edge": EntityRef("edge", edge)}

    def polyline(geometry, feature, inputs):
        vertices = inputs.get("vertices", ())
        if len(vertices) < 2 or any(item.kind != "vertex" for item in vertices):
            raise GeometryError("a polyline feature needs at least two vertices")
        edges = geometry.add_polyline(
            [item.id for item in vertices], bool(feature.parameters.get("close", False))
        )
        return {f"edge/{index}": EntityRef("edge", item) for index, item in enumerate(edges)}

    def face(geometry, feature, inputs):
        edges = inputs.get("edges", ())
        if len(edges) < 3 or any(item.kind != "edge" for item in edges):
            raise GeometryError("a face feature needs at least three edges")
        identifier = geometry.add_face(
            [item.id for item in edges], corners=feature.parameters.get("corners")
        )
        return {"face": EntityRef("face", identifier)}

    def plate(geometry, feature, inputs):
        del feature
        vertices = inputs.get("vertices", ())
        if len(vertices) < 3 or any(item.kind != "vertex" for item in vertices):
            raise GeometryError("a plate feature needs at least three vertices")
        before = _before(geometry)
        identifier = geometry.add_plate([item.id for item in vertices])
        outputs = _created_outputs(geometry, before)
        outputs["face"] = EntityRef("face", identifier)
        return outputs

    def solid_prism(geometry, feature, inputs):
        if inputs:
            raise GeometryError("solid prism feature accepts profile parameters, not inferred topology inputs")
        from .solid_regions import add_prism
        from uuid import uuid5
        region_id = next((r.region_id for r in geometry.solid_regions.values() if r.provenance.get("feature_id") == feature.feature_id),
                         str(uuid5(geometry.model_id, f"anygeometry.solid_prism/{feature.feature_id}")))
        parameters = feature.parameters
        with geometry.transaction():
            if region_id in geometry.solid_regions:
                geometry.regenerate_solid_prism(region_id, parameters["profile"], parameters["vector"], offset=parameters.get("offset", 0))
            else:
                add_prism(geometry, parameters["profile"], parameters["vector"], offset=parameters.get("offset", 0),
                          name=feature.name, region_id=region_id, provenance={"feature_id":feature.feature_id, "feature_kind":"geometry.solid_prism"})
        region = geometry.solid_regions[region_id]
        if region.name != feature.name:
            from dataclasses import replace
            with geometry.transaction():
                geometry._set_solid_region(region_id, replace(region, name=feature.name))
            region = geometry.solid_regions[region_id]
        outputs = {f"face/{key}": EntityRef("face", refs[0].id) for key, refs in region.face_groups.items()
                   if key in ("start", "end", *(f"side_{i}" for i in range(len(region.vertex_ids)//2)))}
        outputs.update({f"vertex/{i}":EntityRef("vertex", vertex_id) for i,vertex_id in enumerate(region.vertex_ids)})
        edge_ids = sorted({item.edge for ref in region.face_refs for item in geometry.faces[ref.id].loop})
        outputs.update({f"edge/{i}":EntityRef("edge", edge_id) for i,edge_id in enumerate(edge_ids)})
        return outputs

    def extrude(geometry, feature, inputs):
        edges = inputs.get("edges", ())
        if not edges or any(item.kind != "edge" for item in edges):
            raise GeometryError("an extrude feature needs edges")
        before = _before(geometry)
        geometry.extrude([item.id for item in edges], feature.parameters["vector"])
        return _created_outputs(geometry, before)

    def loft(geometry, feature, inputs):
        first, second = inputs.get("first_edges", ()), inputs.get("second_edges", ())
        if any(len(inputs.get(port, ())) != len(feature.inputs.get(port, ()))
               for port in ("first_edges", "second_edges")):
            raise GeometryError("loft source topology changed; reselect the profile edges explicitly")
        if not first or not second or any(item.kind != "edge" for item in (*first, *second)):
            raise GeometryError("a loft feature needs two edge profiles")
        before = _before(geometry)
        geometry.loft([item.id for item in first], [item.id for item in second],
                      **{key: feature.parameters[key] for key in
                         ("reverse_first", "reverse_second", "first_start", "second_start", "flip_normal")
                         if key in feature.parameters})
        return _created_outputs(geometry, before)

    def sketch_extrude(geometry, feature, inputs):
        from .sketch import SketchDefinition, materialize_sketch
        from .sketch_references import bind_references

        support = _one(inputs, "support_face", "face")
        # Reference snapshots are fixed anchors; the model is never consulted.
        definition = bind_references(SketchDefinition.from_parameters(feature.parameters))
        return materialize_sketch(geometry, support.id, definition)

    def plane_sketch(geometry, feature, inputs):
        from .sketch import (
            SketchDefinition, materialize_sketch_on_plane, plane_sketch_plane,
        )

        from .sketch_references import bind_references

        if inputs:
            raise GeometryError("a plane sketch cannot have geometry inputs")
        raw_plane = feature.parameters.get("plane")
        if not isinstance(raw_plane, Mapping):
            raise GeometryError("a plane sketch needs plane origin, normal and x axis")
        try:
            plane = plane_sketch_plane(
                raw_plane["origin"], raw_plane["normal"], raw_plane["x_axis"],
            )
        except KeyError as error:
            raise GeometryError(f"a plane sketch needs plane {error.args[0]}") from None
        definition = SketchDefinition.from_parameters(feature.parameters)
        # Reference snapshots are fixed anchors; the model is never consulted.
        definition = bind_references(definition)
        return materialize_sketch_on_plane(geometry, plane, definition)

    def sketch_cut(geometry,feature,inputs):
        from ._cut_lineage import cut_as_before
        target=_one(inputs,'target','face')
        profile=inputs.get('profile',())
        sizes=tuple(int(n) for n in feature.parameters.get('wire_sizes',()))
        if not sizes or any(n<=0 for n in sizes) or sum(sizes)!=len(profile) or any(r.kind!='edge' for r in profile):
            raise GeometryError('cut needs complete closed sketch contour references')
        groups=[]; offset=0
        for n in sizes:
            groups.append(tuple(r.id for r in profile[offset:offset+n])); offset+=n
        return cut_as_before(geometry,target.id,groups,feature)

    def fragment_overlaps(geometry, feature, inputs):
        from .overlaps import OverlapOwnershipPolicy, fragment_coplanar_overlaps

        faces = inputs.get("faces", ())
        if len(faces) < 2 or any(item.kind != "face" for item in faces):
            raise GeometryError(
                "plate overlap fragmentation needs at least two ordered faces"
            )
        return fragment_coplanar_overlaps(
            geometry, [item.id for item in faces],
            ownership_policy=feature.parameters.get("ownership_policy", OverlapOwnershipPolicy.FIRST_SELECTED),
        ).outputs

    def revolve(geometry, feature, inputs):
        edges = inputs.get("edges", ())
        if not edges or any(item.kind != "edge" for item in edges):
            raise GeometryError("a revolve feature needs edges")
        before = _before(geometry)
        geometry.revolve(
            [item.id for item in edges],
            feature.parameters.get("axis_point", (0.0, 0.0, 0.0)),
            feature.parameters.get("axis_direction", (0.0, 0.0, 1.0)),
            float(feature.parameters["angle"]),
            feature.parameters.get("segments"),
        )
        return _created_outputs(geometry, before)

    def transform_feature(geometry, feature, inputs):
        from .operations import transform

        entities = inputs.get("entities", ())
        if not entities:
            raise GeometryError("a transform feature needs entities")
        transform(geometry, feature.parameters["matrix"], entities)
        return {f"entity/{index}": item for index, item in enumerate(entities)}

    def split_edge(geometry, feature, inputs):
        edge = _one(inputs, "edge", "edge")
        point_id, halves = geometry.split_edge(
            edge.id, float(feature.parameters.get("fraction", 0.5))
        )
        return {
            "point": EntityRef("vertex", point_id),
            "edge/0": EntityRef("edge", halves[0]),
            "edge/1": EntityRef("edge", halves[1]),
        }

    def split_face(geometry, feature, inputs):
        from .operations import split_face_at, split_face_between

        face_ref = _one(inputs, "face", "face")
        if "start" in inputs or "end" in inputs:
            start = _one(inputs, "start", "vertex")
            end = _one(inputs, "end", "vertex")
            divider, faces = split_face_between(
                geometry, face_ref.id, start.id, end.id
            )
        else:
            divider, faces = split_face_at(
                geometry,
                face_ref.id,
                int(feature.parameters.get("axis", 0)),
                float(feature.parameters.get("fraction", 0.5)),
            )
        return {
            "divider": EntityRef("edge", divider),
            "face/0": EntityRef("face", faces[0]),
            "face/1": EntityRef("face", faces[1]),
        }

    def strip_face_feature(geometry, feature, inputs):
        from .operations import strip_face

        face_ref = _one(inputs, "face", "face")
        faces, dividers = strip_face(
            geometry,
            face_ref.id,
            int(feature.parameters.get("axis", 0)),
            int(feature.parameters.get("count", 2)),
        )
        return {
            **{
                f"face/{index}": EntityRef("face", identifier)
                for index, identifier in enumerate(faces)
            },
            **{
                f"divider/{index}": EntityRef("edge", identifier)
                for index, identifier in enumerate(dividers)
            },
        }

    def trim_hole_feature(geometry, feature, inputs):
        from .operations import punch_hole

        face_ref = _one(inputs, "face", "face")
        face_id, boundary = punch_hole(
            geometry,
            face_ref.id,
            feature.parameters["centre"],
            float(feature.parameters["radius"]),
        )
        return {
            "face": EntityRef("face", face_id),
            **{
                f"boundary/{index}": EntityRef("edge", identifier)
                for index, identifier in enumerate(boundary)
            },
        }

    def set_corners(geometry, feature, inputs):
        face_ref = _one(inputs, "face", "face")
        geometry.set_face_corners(face_ref.id, feature.parameters.get("corners", ()))
        return {"face": face_ref}

    def copy_feature(geometry, feature, inputs):
        from .editing import copy_entities

        entities = inputs.get("entities", ())
        return copy_entities(
            geometry, entities, matrix=feature.parameters.get("matrix")
        ).outputs

    def mirror_feature(geometry, feature, inputs):
        from .editing import mirror_entities

        return mirror_entities(
            geometry,
            inputs.get("entities", ()),
            feature.parameters.get("plane_point", (0.0, 0.0, 0.0)),
            feature.parameters.get("plane_normal", (1.0, 0.0, 0.0)),
        ).outputs

    def linear_pattern_feature(geometry, feature, inputs):
        from .editing import linear_pattern

        result = linear_pattern(
            geometry,
            inputs.get("entities", ()),
            feature.parameters["direction"],
            float(feature.parameters["spacing"]),
            int(feature.parameters["count"]),
        )
        return {
            f"instance/{index}/{key}": reference
            for index, instance in enumerate(result.instances)
            for key, reference in instance.outputs.items()
        }

    def circular_pattern_feature(geometry, feature, inputs):
        from .editing import circular_pattern

        result = circular_pattern(
            geometry,
            inputs.get("entities", ()),
            feature.parameters.get("axis_point", (0.0, 0.0, 0.0)),
            feature.parameters.get("axis_direction", (0.0, 0.0, 1.0)),
            float(feature.parameters["angle_step"]),
            int(feature.parameters["count"]),
        )
        return {
            f"instance/{index}/{key}": reference
            for index, instance in enumerate(result.instances)
            for key, reference in instance.outputs.items()
        }

    def rectangular_pattern_feature(geometry, feature, inputs):
        from .editing import rectangular_pattern

        result = rectangular_pattern(
            geometry,
            inputs.get("entities", ()),
            feature.parameters["directions"],
            feature.parameters["spacings"],
            feature.parameters["counts"],
        )
        return {
            f"instance/{index}/{key}": reference
            for index, instance in enumerate(result.instances)
            for key, reference in instance.outputs.items()
        }

    def transform_pattern_feature(geometry, feature, inputs):
        from .editing import pattern_entities

        result = pattern_entities(
            geometry,
            inputs.get("entities", ()),
            feature.parameters["matrices"],
        )
        return {
            f"instance/{index}/{key}": reference
            for index, instance in enumerate(result.instances)
            for key, reference in instance.outputs.items()
        }

    def reverse_feature(geometry, feature, inputs):
        from .editing import reverse_edge, reverse_face

        values = inputs.get("entity", ())
        if len(values) != 1:
            raise GeometryError("reverse needs one edge or face")
        entity = values[0]
        if entity.kind == "edge":
            reverse_edge(geometry, entity.id)
        elif entity.kind == "face":
            reverse_face(geometry, entity.id)
        else:
            raise GeometryError("reverse supports edges and faces")
        return {"entity": entity}

    def generator(name: str):
        def execute(geometry, feature, inputs):
            del inputs
            from . import generators
            from .editing import _insert_validated_model

            build = getattr(generators, name)
            source = build(**feature.parameters)
            inserted = _insert_validated_model(geometry, source)
            return inserted.outputs

        return execute

    executors = {
        "geometry.point": point,
        "geometry.line": line,
        "geometry.arc": arc,
        "geometry.spline": spline,
        "geometry.polyline": polyline,
        "geometry.face": face,
        "geometry.plate": plate,
        "geometry.extrude": extrude,
        "geometry.solid_prism": solid_prism,
        "geometry.loft": loft,
        "geometry.sketch.extrude": sketch_extrude,
        "geometry.sketch.plane": plane_sketch,
        "geometry.sketch.cut": sketch_cut,
        "geometry.fragment.overlaps": fragment_overlaps,
        "geometry.revolve": revolve,
        "geometry.transform": transform_feature,
        "geometry.split_edge": split_edge,
        "geometry.split_face": split_face,
        "geometry.strip_face": strip_face_feature,
        "geometry.trim_hole": trim_hole_feature,
        "geometry.set_face_corners": set_corners,
        "geometry.copy": copy_feature,
        "geometry.mirror": mirror_feature,
        "geometry.pattern.linear": linear_pattern_feature,
        "geometry.pattern.circular": circular_pattern_feature,
        "geometry.pattern.rectangular": rectangular_pattern_feature,
        "geometry.pattern.transforms": transform_pattern_feature,
        "geometry.reverse": reverse_feature,
    }
    for kind, executor in executors.items():
        registry.register(
            kind,
            executor,
            topology_role=_builtin_topology_role(kind),
        )
    for name in (
        "plate",
        "stiffened_panel",
        "cylinder",
        "cone",
        "shell",
        "bulkhead",
        "frame",
        "girder",
        "stiffener",
    ):
        registry.register(
            f"generator.{name}",
            generator(name),
            topology_role=FeatureTopologyRole.COMPOSITE,
        )
    return registry
