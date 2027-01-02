# Flat plates joined into one body

`anygeometry.joined_plates.join_plates(plates, box, *, rules=JoinRules())` gives the solid body that flat plates with thickness form
inside a box. It is a read-only result (`JoinedPlates`), not stored in a model. A solid mesher takes it as input.

```python
from anygeometry.joined_plates import JoinBox, ThickPlate, join_plates

flange = ThickPlate("flange", "deck", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], 0.010)
web = ThickPlate("web", "stiffener", [(-1, 0, 0), (1, 0, 0), (1, 0, 1), (-1, 0, 1)], 0.008)
body = join_plates([flange, web], JoinBox((0, 0, 0), (0.1, 0.1, 0.1)))
```

An outline is one loop of corners on the **middle plane**, in metres, with straight sides. Give every plate that comes
within the clearance (0.5 % of the half size) of the box, also those just outside it.

## Result

| Field | Meaning |
|---|---|
| `plates` | name, keys, group, thickness, direction, and how far its corners were moved at most |
| `points` | corners, rounded once to the nearest floats |
| `cells` | convex parts that fill the body and do not overlap, each with its plate |
| `surfaces` | connected flat outer pieces: plate, kind (`top`, `bottom`, `edge`, `cut`), box side for a cut, direction, loops, area |
| `volume` | lower and upper bound |
| `edges` | each side of an outline in the box: `free`, or `attached` to a receiving plate |
| `receives` | pairs (plate that goes through, plate that ends on it), also through a chain of plates |
| `parts` | number of bodies; parts are one body only when they share a face |
| `signature` | SHA-256, the same for any order of the plates and any start or direction of an outline |

The loops of neighbouring surfaces meet corner to corner: each step from corner to corner is in two surfaces, once each way. `top` is the side
whose direction has a positive largest component (the first one, if two are equal).

## Rules

- A side of an outline that lies on the middle plane of another plate (within 1 micrometre), and on that plate (all but 4 micrometres
  of it), is *attached*: the plate goes on to the far side of the other one, in its own plane and between the lines of its neighbouring sides,
  and at an inner corner not past that corner.
  Under the other plate nothing is left of a thick slanted plate that ends there; where its outline goes on through that plate, it keeps its whole thickness.
  The other plate keeps the shared material. A side that is level with a plate but beside it is free.
  The weld line must be in the box: if the box holds only the thickness beside it, the joint is refused (`AMBIGUOUS_OVERLAP`).
- One `group` has one thickness.
- A corner within 1e-8 m of the straight line past it is no corner: it does not matter how a straight side is written. `moved` includes it.
- Coordinates that differ by 1e-10 m or less are taken as equal, and equal to a box side. Plates that are parallel to a common
  direction (a global axis, or the line in which two of them meet) up to that much are made exactly parallel to it, and ends level
  up to that much exactly level. `moved` says how far that moved a corner. Without this, rounding would leave strips between flush plates.
  Nothing drifts along a chain: if values are each within 1e-10 m of the next one but not all of each other, the joint is refused (`UNDECIDED`).
- Corners of the finished body that are 1e-10 m or less apart become one, by the same rule. The bounds of the volume then hold before and after that.
- `points` are the exact corners rounded once to floats, and the bounds are for the exact corners. Very far from the origin (a body of 0.1 mm at 262 km)
  the volume between the rounded corners can lie just outside them.
- `moved` covers every move of a corner, all steps together. The volume and the areas are bounds for the body **after** these moves, not for the
  outlines as they were written.
- All tolerances are in `JoinRules` and in the signature. Only `box_clearance` can be chosen, and only larger.

After these rules, which side of a plane a point is on, and whether two points are one, is decided exactly, also for
slanted plates (see `anygeometry._exact_bodies`). Areas and volumes are bounds, a few units in the last place apart.

## Refused

`JoinRefused` has a fixed `code`:

| Code | When |
|---|---|
| `INVALID_BOX`, `SECTION_INVALID`, `DUPLICATE_KEY` | bad box or clearance; a thickness below 1e-6 m, or two in one group; a name used twice |
| `DEGENERATE_FACE`, `NONPLANAR_FACE`, `UNSUPPORTED_OUTLINE` | no area, crosses or touches itself, not plain numbers; not flat; a hole or a curved side |
| `EMPTY_CUBE`, `PLATE_GRAZES_CUBE`, `PLATE_IN_CUBE_WALL`, `SURFACE_ALONG_CUBE_WALL` | no plate in the box; only the thickness of a plate reaches it; a box side along a plate; a surface of the joint along a box side, closer than the clearance |
| `PARTIAL_JUNCTION`, `SHORT_JUNCTION_EDGE`, `SHALLOW_JUNCTION`, `AMBIGUOUS_JUNCTION` | part of a side is not on the other plate; 10 micrometres of it or less are in the box; an angle below 14.48 degrees; several plates to end on |
| `AMBIGUOUS_OVERLAP`, `OVERLAPPING_PLATE_PIECES`, `JUNCTION_CYCLE` | plates share material but neither ends on the other; a plate overlaps itself; plates end on each other |
| `UNSUPPORTED_JOINT` | plates in one plane: not yet |
| `UNION_TOO_COMPLEX`, `UNION_INCONSISTENT`, `UNDECIDED` | more than 2000 convex parts; a check of the finished body failed; places that are neither equal nor clearly apart |
