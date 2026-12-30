# Expanding the optional C++ core

The first deliverable is a batch operation for repeated projections onto the
same trimmed face. Keep the Python API, stored models, numerical policies and
the existing optional [C++17 extension](NATIVE_CORE.md). A plain install must
continue to work without a compiler. No new language runtime, worker pool or
geometry engine is needed.

## First step — classify a batch of projected points

`GeometryModel.project_to_face_many` already computes the points on the
supporting surface. It then has to decide whether each one lies within the trim.
On eligible cylinders and cones, `TreeUse.known` can consult the widened boxes
of boundary pieces established by earlier exact walks. This is a useful place
to test one native call for many points. It leaves decisions about precision,
model ownership and validity with the current code.

- Keep the original route for a cold face, a single point, an ineligible model
  and a Python-only install. Nothing in the kernel can mark a face eligible.
- For a warm batch, traverse only the pieces already available. Read the same
  binary64 bounds and station heights, in the same order, with the same visit
  limit per loop. Process the outer loop before its holes. A box meeting a
  query can require both children. Every ambiguous result goes back to Python.
- Replay unresolved queries in their original order. A later decision made from
  the snapshot can only have used pieces that already existed. Refining a leaf
  for an earlier query leaves the parent's bounds and height comparisons intact.
  Therefore no definite decision can depend on a missing child. Python still
  handles all subdivision, cache growth, eviction and exact boundary decisions.
- Keep published answers bitwise identical, including UVs and distances.
  Compare error paths, deferred queries, cache state and rollback as well as
  successful results. Check the same batch against the independent uncached
  walk, the Python reference and the installed native module where applicable.

## Candidate order after this step

Choose the next operation from current profiles. The order below is a working
hypothesis. No timings or improvement claims are attached to this change.

| Candidate | Work to move together | Evidence needed before enabling |
| --- | --- | --- |
| Trimmed projection and intersection queries | Repeated enclosure and exclusion work over one group of spans | A conservative bound checked against exact arithmetic. Keep inconclusive cases, budgets, cancellation points and witness order with Python. |
| NURBS surface evaluation | Batches of parameters sharing knots and control nets, building on the curve kernel | Independent rational examples, derivatives at repeated knots, scaling and endpoint tests. Adopt explicit error bounds before enabling. |
| Spatial search | Many queries on one stable set of bounds | Exact candidate sets, deterministic ordering, work counters and invalidation after edits. Check downstream contact consumers separately. |

For each candidate, first bound how much of an application operation it could
affect. Prefer eliminating repeated work when construction or validation
dominates. Maintain one authoritative model and transaction log. Leave meshing,
contact policy, file exchange and GUI work in their respective repositories.

## Later measurement and delivery

When the machine is available, compare the same revision with native dispatch
enabled and disabled, keeping the inputs, worker counts, BLAS settings and
machine load comparable. Separate cold calls, warm small and large batches,
near-boundary points and repeated edits. Count native decisions and deferrals.
Include snapshot preparation, allocation and conversion in the total. Measure
peak memory and the complete tripod workflow as well as the projection stage.
Use the existing [performance and regression criteria](PERFORMANCE_ARCHITECTURE.md).
If conversion dominates, revisit batch selection before considering any cache
or broader migration.

Before supported delivery, run the relevant differential suite and installed
wheel checks across the supported matrix, verify the source distribution and
Python-only route, and complete the applicable scientific and consumer review.
Keep release qualification and publishing separate.
