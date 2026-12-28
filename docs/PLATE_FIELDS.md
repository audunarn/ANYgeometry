# Plate fields

`anygeometry.plate_fields` gives the fields of the plates of a model: the parts between the lines where other plates and
members meet them. A planner divides each plate into cells; a field is one cell, or several that only a helper cut of the
planner or a seam within one surface keeps apart.

```python
from anygeometry import plan_intersections, survey_intersections
from anygeometry.plate_fields import plate_fields        # not in the package root, and not loaded with it

plan = plan_intersections(model, operands, policy=policy)      # every plate and member of the model
found = plate_fields(model, plan)                              # read-only
for field in found.fields:
    field.cells                       # ((face, cell number), ...)
    field.shape, field.length, field.width, field.radius
    field.sides                       # straight sides, or curved lines, with their lines, length and ends
    field.loops                       # the outline, then the openings
    field.inside, field.contacts      # lines and points where something ends inside
    field.undecided, field.proven     # what is not known, as codes with operands
found.undivided                       # plates without any field
```

The docstring of the module is the contract, with the codes. In short:

- **Source.** A plan or a survey of the same model at the same revision, with no open transaction; anything else is a
  `GeometryError`. For a plan the content of the model is compared too; a survey does not hold what that needs. Cell, line and
  place numbers are those of that source and mean nothing after an edit.
- **Lines** carry facts: the source edge, the members on them, and the other plates there with the angle between the normals and
  a relation (`continues`, `tangent`, `angle`, `unknown`). A line where nothing else is on an edge of the plate is a `boundary`. What
  the line means, such as a support or a girder, is for the application.
- **Tolerances.** Two directions are equal up to a sine of 1e-7; points on one plate are one place within ten times the length
  tolerance that the planner used for that plate, and all points of a place are so near each other. Both are part of the contract.
  A large plate beside a small one loosens nothing on the small one: two surfaces are the same only within the smaller tolerance
  of the two, and where the larger one would make one place of two, the outline of the field that has both plates counts as open.
- **Not known.** A field with a refused or approximate crossing, a seam that differs between its plates, or an outline that does not
  close says so. A field from a survey is never `proven`, even when `undecided` is empty.
- **What `proven` does not say.** It is about the plan and what is read from it here. It does not say that the plan missed nothing, and
  not that the outline is a sound one: an outline that crosses itself or one of its openings is not noticed, and its field can be
  `proven`. To refuse such a plate is for the model.
- **Limits of the plan that is read.** What the planner misses without a word is missing here too, also in a `proven` field. Known on
  2026-12-28: a flat plate in a plane through the axis of a cone; a member that ends on a cylinder hundreds of metres from the
  origin. A plate through the seam of two cylinder patches can be named on one of them only; that gives `seam_mismatch`.
- **Not covered.** A plan for a part of the model, or with a kind of connection switched off, makes all its fields undecided (`not_compared`). A survey does not name its
  operands, so that is not noticed there: give it everything. Fields are not divided around openings.
