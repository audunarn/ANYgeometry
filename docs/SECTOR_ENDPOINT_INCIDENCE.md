# Sector endpoint incidence for plane/cylinder rulings

## Owner answers (2026-12-15, decision 137: all recommendations accepted)

Answers: 1 NO (typed refusal stays), 2 separate future slice, 3 NO (opt-in stays default-off; decision A and the four pinned tests unchanged).

## Owner questions as asked (yes/no, recommended answer first)

1. Snap in-tolerance offsets (a web within tolerance, about 1e-12, of a sector seam but not at binary64
   distance) onto the seam so the opt-in also plans them? **Recommend NO.** That moves the web / reinterprets the
   tolerance; they stay a typed refusal (pinned by tests).
2. Carry the opt-in into process-parallel workers? **Recommend YES, but as a separate slice**: today workers run
   default-off (ContextVars are not inherited), which fails closed (refusal, never a wrong plan).
3. Make the convention the default (replace decision A; rewrite the four pinned
   `tests/test_t2b_planning_route.py` refusals)? **Recommend NO for now.** Keep it opt-in until the mesher
   consumes it in production and question 2 is settled.

Status on main: implemented and merged in PR 71 (merge `c328fff`, 2026-12-16), opt-in and default off
(owner decisions 134 and 137, below). Original status: design for slice "sector-incidence" (2026-12-15). Applies to the default (legacy) plane/cylinder
support certificate (`r4_legacy_plane_cylinder.certify_parallel`) and the planner's seam guard
(`r4_default_ordering.require_plane_seam`). R4 opt-in contexts are untouched.

## Problem

A cylinder is stored as sector faces with windows `[start, start + sweep]` whose ends are binary64 values (for
example `fl(2 pi i / 8)`). A plane parallel to the axis cuts the support in rulings at exact real angles. A ruling at
a physical sector boundary (the centred web `x = 0` at the angle `pi / 2` of a radial direction `(1, 0, 0)`)
has the exact event at the real number `pi / 2`; the stored shared endpoint is the rational `fl(pi / 2)`, which
differs by about `6e-17` rad. The exact event is therefore *inside* one neighbour and *outside* the other
(`fl(pi/2) < pi/2`: outside the sector that ends there, inside the one that starts there), while the published
records, which admit window ends with the angular tolerance, give a ruling to both. Result: `ruling_count
(published 1, exact 0)` on the sector that ends at the boundary, and `uncertified_seam_ruling` on the sector that
starts there, although the plan is correct once both guards are bypassed (both sectors own the shared edge with
the web: owners `(3, 10)`, `(4, 10)`, web `(3, 4, 10)`).

## Convention (opt-in)

Behind `experimental_sector_endpoint_incidence()` (`r4_legacy_plane_cylinder`), default OFF. Off, owner decision
2026-12-09 option A (stored window ends are read exactly) and its refusals stay byte-identical, including
`tests/test_t2b_planning_route.py`, which pins that refusal on the strips-and-fin fixture (the same class).

1. A shared sector endpoint is a *closed* end of both neighbouring windows. The ruling at it is incident to both
   sectors (both own it with the web); a ruling strictly inside a window has one owner sector.
2. "At the endpoint" means the exact ruling angle is within the **storage-rounding allowance**
   `E = 2 eps` (absolute, one value at every decision site) of the stored end angle. The producer's root slack is
   `min(tolerance / max(radius, 1), 4 eps)` (`analytic_supports._events`); the convention is gated on it being the
   full `4 eps`, so published roots cover `E` with a margin of `2 eps`; otherwise the exact-window refusal stays.
   The tolerance is never a larger allowance.
3. Only open ends of a partial sweep are widened, and only if `|sweep| + 2E < 2 pi` (no periodic copies); closed
   turns are never widened.
4. The certificate (`certify_parallel`, exactly axial plane) widens its exact window by `E`; the planner's seam
   guard (`require_plane_seam`) accepts the stored start edge only on an *angular* proof
   (`start_edge_incident`: an exact ruling event box inside `[start - E, start + E]`), never a distance bound.
5. Ruling inside the tolerance band but outside `E` (e.g. `x = 1e-12`): unchanged typed refusal (a sliver below
   the tolerance would need a snap: owner decision). Nothing is moved.
6. Scope: the legacy route only. Active angular-patch or trim-membership contexts turn the convention off. The
   single-pair `query_intersection` classifier keeps its default-off answers whatever the opt-in (on the centred web
   it still gives DISJOINT on the ending sectors and UNCLASSIFIED on the starting ones; test_single_pair_*). The single-pair fallback to `query_exact_pair` runs with the opt-in suspended (`sector_endpoint_incidence_suspended`; test_single_pair_fallback_*). `query_exact_pair` and the batch
   planner use it (both adjacent sectors certify, CROSS for both). Process-parallel planning does not carry the
   ContextVar; workers run the default (off), so a parallel plan refuses where serial plans (fail closed).
   `intersections.py` is re-pinned in `_planning_manifest.py` for the added keyword.

## Acceptance (tests/test_sector_endpoint_incidence.py)

adjacent sectors, either plane orientation and sector orientation: both certify one ruling at offsets 0, 1e-17,
`+-2^-60`, `+-1 eps` (`+-3 eps`, beyond `E`, is a fail-closed refusal); `+-8 eps` and `+-1e-3`: one owner; `+-1e-12`: planner refuses; centred web (x = 0) and angle-0
web plan with owners `(3,4,web)`, `(7,8,web)` / `(2,9,web)`, `(5,6,web)`; default off keeps the refusal; near-complete
sweeps, closed turns, near-tangent planes, large radius, and other R4 contexts are not widened. Ordinary plans on the
276-case matrix (`ordinary fixtures`, context off): 267 identical, 9 prior refusals of this class now plan only
with the opt-in.

## Owner decision 134 (2026-12-15)

The opt-in stays default off; decision A (stored window ends read exactly) remains the default and the four pinned
`tests/test_t2b_planning_route.py` refusals are unchanged. The questions left open here were answered by decision 137.

## Owner decision 137 (2026-12-15)

In-tolerance offsets (`1e-12`) do not snap to the seam; the typed refusal stays. Carrying the opt-in into
process-parallel workers is a separate future slice (workers run default-off and fail closed until then). The
convention does not become the default now.
