"""Owner-published structural sheet on an exact prepared clone.

``GeometryModel.add_sheet`` is an ordinary mutation and invalidates the live source lineage of a clone,
because that lineage is bound to the complete document state. This owner operation performs the same
declaration itself: it stages the sheet on a detached copy, verifies that nothing but the sheet's own
structural records changed, and re-pins the unchanged source routes to the published state. A
refusal, or a failure before publication, leaves the model's definitions and its lineage entry as
they were; publication is the commit point, so an error raised after it does not undo the sheet.
"""
from __future__ import annotations

from .errors import GeometryError
from .model import GeometryModel
from .structural import SheetTopologyPolicy
from .native_support_snapshots import capture_native_supports

# The epoch module is imported inside the operation: loading it with the package would
# put its registries in front of the planning worker ledger, which declines them.


__all__ = ["declare_prepared_sheet"]

_MAY_CHANGE = frozenset(("revision", "checksum", "id_state", "structural"))
# Structural tables to which a sheet only appends. ``parts`` is handled separately, because the owning
# part gains the new sheet; every other structural table must stay identical.
_APPEND_ONLY = frozenset(("sheets", "face_uses", "coedges"))


def _verify_staged(before, after, sheet_id):
    for key in set(before) | set(after):
        if key not in _MAY_CHANGE and before.get(key) != after.get(key):
            raise GeometryError(f"sheet declaration would change {key}")
    old, new = before["structural"], after["structural"]
    if set(old) != set(new):
        raise GeometryError("sheet declaration would change the structural tables")
    for table, rows in old.items():
        if table == "parts":
            continue
        made = new[table]
        if table in _APPEND_ONLY:
            kept = {row["id"]: row for row in made}
            if any(kept.get(row["id"]) != row for row in rows):
                raise GeometryError(f"sheet declaration would change existing {table}")
        elif made != rows:
            raise GeometryError(f"sheet declaration would change {table}")
    if ({row["id"] for row in new["sheets"]} - {row["id"] for row in old["sheets"]}) != {sheet_id}:
        raise GeometryError("sheet declaration would create other sheets")
    parts = {row["id"]: row for row in new["parts"]}
    touched = 0
    for row in old["parts"]:
        made = parts.pop(row["id"], None)
        if made is None:
            raise GeometryError("sheet declaration would remove a part")
        if made != row:
            touched += 1
            if {k: v for k, v in made.items() if k != "sheet_ids"} != {k: v for k, v in row.items() if k != "sheet_ids"}:
                raise GeometryError("sheet declaration would change an existing part")
    if touched + len(parts) != 1:
        raise GeometryError("sheet declaration would change other parts")


def declare_prepared_sheet(model, face_ids, *, source, part_id=None, name="", policy=None,
                           orientations=None):
    """Add a structural sheet to an exact prepared clone and keep its source lineage.

    ``model`` must come from ``clone_prepared_geometry(geometry)`` in its default (exact) mode, and
    ``source`` must be a live model from which ``model`` currently holds an owner-issued source route.
    The other arguments are those of :meth:`GeometryModel.add_sheet`, with a plain ``str`` name and an
    unsubclassed ``SheetTopologyPolicy``. Returns the new sheet ID. Declare sheets before any other owner
    operation on the clone: after a split or a closure qualification it is no longer an exact clone.

    Vertices, edges, faces and native supports are unchanged, and the source routes keep their owners
    and their face and edge mappings. A model or source that changed since the lineage was issued is
    refused, as is one that changes during the call. On any failure before publication the model's definitions, allocator
    state, revision and lineage are unchanged and no change hook runs. Publication is the commit point:
    change hooks run after it, an edit a hook makes is a later edit, and an interruption delivered after
    it leaves the sheet and its lineage in place together.

    Receipts issued before the call are bound to the earlier state and must be queried again. The
    change set seen by hooks is that of an owner publication.
    """
    from .preparation_epochs import _epoch_plan_required
    from . import prepared_material_source_transfer as transfer
    if type(model) is not GeometryModel or type(source) is not GeometryModel:
        raise GeometryError("sheet declaration requires a GeometryModel and a GeometryModel source")
    if (model._transaction_journal is not None or model._notifying_hooks
            or source._transaction_journal is not None):
        raise GeometryError("sheet declaration requires idle committed models")
    links = transfer._LINKS.get(model)
    if links is None or transfer._EXACT_CLONES.get(model) is not links or _epoch_plan_required(model):
        raise GeometryError("sheet declaration requires an exact clone_prepared_geometry(geometry) clone")
    current = transfer._state(model)
    owners = []
    for owner, original, bound, mapping, edge_map in links:
        ancestor = owner()
        # A collected ancestor cannot be compared with its recorded state.
        if ancestor is None or bound != current or transfer._state(ancestor) != original:
            raise GeometryError("prepared partition source lineage is stale or changed")
        owners.append((ancestor, original))
    if sum(ancestor is source for ancestor, _ in owners) != 1:
        raise GeometryError("sheet declaration requires one current owner route from the supplied source")

    def unchanged(expected):
        if (transfer._LINKS.get(model) is not links or transfer._state(model) != expected
                or any(transfer._state(ancestor) != original for ancestor, original in owners)):
            raise GeometryError("source or prepared geometry changed during the sheet declaration")

    # Caller-supplied iterables can run caller code: read them once, then recheck every operand.
    if type(name) is not str:
        raise GeometryError("sheet declaration name must be a plain string")
    if policy is not None and type(policy) is not SheetTopologyPolicy:
        raise GeometryError("sheet declaration policy must be a SheetTopologyPolicy")
    try:
        faces = tuple(face_ids)
        made = orientations if orientations is None or isinstance(orientations, (str, bytes)) else tuple(orientations)
    except TypeError as error:
        raise GeometryError("sheet declaration face IDs and orientations must be ordered sequences") from error
    options = {"part_id": part_id, "name": name,
               "orientations": made}
    if policy is not None:
        options["policy"] = policy
    unchanged(current)

    from .serialization import _decision_document as document
    before = document(model)
    staged = model.clone(preserve_identity=True)
    sheet_id = staged.add_sheet(faces, **options)
    after = document(staged)
    _verify_staged(before, after, sheet_id)
    if capture_native_supports(staged) != current[2]:
        raise GeometryError("sheet declaration would change native geometry")
    checksum = after["checksum"]["value"]
    unchanged(current)

    def register():
        published = transfer._state(model)
        if published[1] != checksum or published[2] != current[2]:
            raise GeometryError("sheet declaration publication changed qualified content")
        if (transfer._LINKS.get(model) is not links
                or any(transfer._state(ancestor) != original for ancestor, original in owners)):
            raise GeometryError("source or prepared geometry changed during the sheet declaration")
        repinned = tuple((owner, original, published, mapping, edge_map)
                         for owner, original, _, mapping, edge_map in links)
        try:
            transfer._LINKS[model] = repinned
            transfer._EXACT_CLONES[model] = repinned
        except BaseException:
            transfer._LINKS[model] = links
            transfer._EXACT_CLONES[model] = links
            raise

    from .translational_imprint import _publish_qualified
    try:
        _publish_qualified(model, staged, None, checksum, register=register)
    except BaseException:
        # Before the commit point the publisher has restored the model; restore the lineage with it.
        # After it, sheet and re-pinned lineage are both published and stay together.
        if model.revision == current[0]:
            transfer._LINKS[model] = links
            transfer._EXACT_CLONES[model] = links
        raise
    return sheet_id
