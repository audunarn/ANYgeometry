# Sector endpoint incidence for plane/cylinder rulings

Status: design for slice "sector-incidence" (2026-12-15). Applies to the default (legacy) plane/cylinder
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

## Convention

1. A shared sector endpoint is a *closed* end of both neighbouring windows. The physical ruling at it is
   incident to both sectors (both are incident owners with the web); a ruling strictly inside a window has exactly
   one owner sector.
2. The stored endpoint is the double nearest the intended angle, so "at the endpoint" means: the exact event lies
   within the **storage rounding allowance** `E = 32 * 2^-53 * max(1, |t_end|)` rad of the stored end angle `t_end`
   (about 32 half-ulps). `E` has nothing to do with the model tolerance: tolerance never decides this incidence.
   It covers the error of `start_angle = 2 pi i / n` style endpoints for the generators (`n <= ~16`); larger
   windows counts or hand-authored endpoints further than `E` from the real boundary keep the old behaviour.
3. Open ends (the ends of a non-closed sweep) are the only ends widened. A closed turn has no ends.
4. Ruling within the tolerance band but outside `E` (for example `x = 1e-12`): unchanged typed refusal. The
   interval is not established (a sliver below the tolerance would need a snap, which is a result-changing
   contract decision for the owner) and nothing is moved or reinterpreted.
5. Published and exact paths use the same rule: the exact event set of the certificate is computed for the window
   widened by `E` at its open ends (parallel plane only, rulings). The published records are not changed.
6. The planner's seam guard accepts the start-edge incidence only when the plane is exactly parallel to the axis
   and both seam stations are within `E * radius` of the plane (exact arithmetic); otherwise the old refusal.

## Acceptance

* adjacent sectors, plane through the shared endpoint, either plane orientation and either sector orientation
  (negative sweep): each of the two sectors certifies exactly one ruling, no refusal;
* offsets of `2^-60` and `-2^-60` (inside `E`): the same;
* offsets of `+-1e-3` (outside the band): exactly the sector containing the angle owns the ruling, the other has none;
* offsets `+-1e-12` (inside the tolerance, outside `E`): typed refusal retained;
* centred web in `tests/test_planar_imprint.py` of ANYmesher plans: the shared edge has owners `(3, 10)`, `(4, 10)`
  and the web owners `(3, 4, 10)` (and the same at the opposite side);
* ordinary plans bit-identical to base 1372aae (276-case matrix: 267 identical, 9 previous refusals of this class now plan).
