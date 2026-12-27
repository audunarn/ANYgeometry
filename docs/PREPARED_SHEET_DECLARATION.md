# Sheet declaration on a prepared clone

An owner clone holds a live source route to the model it was copied from, bound to the clone's complete
document state. A structural sheet is part of that document, so `GeometryModel.add_sheet` invalidates the route:
`query_local_field_transport` then refuses with `prepared partition source lineage is stale or changed`.

`declare_prepared_sheet` is the owner operation for a consumer that needs a sheet on such a clone and still needs
the route to its source.

```python
import anygeometry as g
from anygeometry.local_field_transport import query_local_field_transport

work = g.clone_prepared_geometry(source)          # exact mode (the default)
sheet_id = g.declare_prepared_sheet(work, [face_id], source=source, name="mesh closure")
regions = g.query_material_surface_regions(work, [face_id], source_tensors=True)
transport = query_local_field_transport(source, work, regions)
```

`face_ids`, `part_id`, `name`, `policy` and `orientations` are those of `add_sheet`, with a plain `str` name and an
unsubclassed `SheetTopologyPolicy`. The new sheet ID is returned.

## What is checked

- `work` was issued by `clone_prepared_geometry` in exact mode, not from an epoch clone, and no other owner
  operation (a split, a closure qualification) has published new source routes for it. Declare sheets first.
- Every source route of `work` is bound to its current state, every routed model is alive and unchanged, and
  exactly one route comes from `source`.
- The sheet is staged on a detached copy first. Vertices, edges, faces, native supports and every other document
  field except revision, checksum, id state and the sheet's own structural records must be identical.
- After publication the same routes, with the same face and edge mappings, are bound to the published state.

## What is refused

- ordinary clones, loaded models, qualified closures and epoch clones (`new_preparation_epoch=True`);
- a clone or a source edited since the lineage was issued, including by a plain `add_sheet`;
- a `source` the clone holds no route from, or a routed model that has been collected;
- an open transaction, a call from a change hook, and an edit to either model during the call;
- anything `add_sheet` itself refuses.

A refusal, or a failure before publication, leaves the clone's definitions, revision, ID allocation and lineage as they were, and no
change hook runs. (An edit that caller code makes itself during the call is the caller's and is not undone.)

## Scope

Publication of the sheet and its lineage is the commit point. Change hooks run after it, so an edit that a hook
makes to either model is a later edit and makes the lineage stale in the usual way.

Receipts issued before the call are bound to the earlier state and must be queried again. The declaration does
not extend any other receipt: an intersection preparation receipt goes stale as with `add_sheet`. Member
declarations and epoch clones are not covered. `apply_intersections` can carry the lineage of a plan that leaves every
face as it was, but a plan that changes the clone ends its exact mode: declare sheets first.
