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
    field.axial_length, field.arc_width, field.angle, field.axis       # of a curved rectangle
    field.side_lengths, field.ends    # of a curved strip, with arc_width, angle and axis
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
  operands, so that is not noticed there: give it everything. Fields are not divided around openings here; see below.

## Curved rectangles

A field on one cylinder with two straight sides along the axis and two arcs across it has the shape `curved rectangle`:

| | |
|---|---|
| `axial_length` | along the axis, in metres; also where that is the shorter way |
| `arc_width` | along the arc: `radius * angle`, in metres |
| `angle` | round the axis, in radians, above 0 and below a full turn |
| `axis` | a point of the axis, at half of the length, and a unit direction. Which way it points says nothing |

- `length` and `width` stay `None`: they are of flat rectangles. `sides` is as before, with one side for each line that is not straight within the
  tolerance, so that an arc in three such pieces gives six sides. The `length` of such a side is that of 17 points; use `arc_width`. Which of the four sides a
  line is on follows from the axis: it is an arc if its two ends are at one height.
- **Which side is hollow.** `radius` has no sign. `PlateDivision.normal(point)` points away from the axis in every field with a
  `radius`, however its cylinder is stored, so the hollow side is the one against it. The normal of the plate itself (`model.face_normal`) can point either way.

  ```python
  point, along = map(np.array, field.axis)
  out = at - point; out -= out @ along * along             # from the axis to the point `at` of the field
  towards_axis = -np.array(division.normal(at))            # = -out / its length; nearly so over several plates, each with its own axis
  ```
- **Tolerances** are those of flat rectangles: right angles within 1e-7 radians, that is 1e-7 of the length of each line; opposite sides within
  1e-4 of the shorter one, in metres and in radians. An arc can be a circle, an ellipse, a conic span or a spline, in any number of pieces;
  other curves (the general lines between two curved surfaces, and curves in the parameters of a surface) do not count.
  A bow within the place tolerance does not count, as on a flat plate. A spline is judged by its control points, not by points on it.
- **Nearly flat.** The surface decides: a plate on a cylinder is curved however shallow it is, and a plate on a plane never is.
- **Not a curved rectangle:** cones, steps, openings, bands all round the axis, and fields with a doubt. The shape is
  `curved` as before, or `unknown` where the outline is not known, and the numbers are `None`. With slanted ends it is a `curved strip`.
- **Which plates are joined** is for the planner to allow: it refuses many pairs of plates of one cylinder that are stored in different ways.

A program that asks for `shape == "curved"` to find curved fields must also accept `"curved rectangle"` and `"curved strip"`, or ask for
`field.curved`.

## Curved strips: panels with slanted ends

A field on one cylinder with two straight sides along the axis, and ends that are cut in any other way, has the shape `curved strip`. A panel
of a pipe with a mitre is one.

| | |
|---|---|
| `arc_width`, `angle` | as for a curved rectangle |
| `axis` | a point of the axis, halfway between the lowest and the highest place of the field, and a unit direction |
| `side_lengths` | the lengths of the two straight sides |
| `ends` | for each end its least and its greatest position along the axis, in metres from the point of `axis` in its direction |
| `axial_length`, `length`, `width` | `None` |

```python
(low, below), (above, high) = field.ends                 # the first end is the one that the direction comes from
high - low                                               # the greatest length of the panel, from end to end
above - below                                            # the part that is square at both ends; 0 or less where they overlap
```

- **The order of `side_lengths`, and which way the axis points, have no meaning of their own.** `ends` goes with the direction of the axis.
- **The whole end counts**, not only its corners: an end can be highest in its middle. The two positions are certain to hold the end, and are at most the place
  tolerance of its plate (1e-8 m by default) too wide.
- **Which ends.** Circles, ellipses (every flat cut), conic spans and splines, in any number of pieces, that go one way round the axis. The general line where two curved shells
  meet does not count, so a panel of a column at a brace stays `curved`.
- **Ends that overlap along the axis**, so that the upper one begins below the top of the other, get numbers only when it is certain that they do not meet:
  at every angle more than a place apart along the axis. Where that is not shown the field stays `curved`, which can be so for a gap below about 0.1 mm where the ends have sharp corners.
- **What is almost along the axis** is neither a side nor an end: a side is within 1e-7 radians of it, and an end goes round everywhere by at least a hundredth
  of its rise, but for parts that together rise by no more than the tolerance. Between the two the field stays `curved`, as with a step in an end.
- **Beside the curved rectangle.** A field is a curved rectangle wherever it can be. With ends that lean by a little more than 1e-7 it is a strip with the same numbers but for that lean, so
  one rule can serve both. Doubts, openings, steps, cones and bands give no numbers here either.

## Rectangles round openings

`anygeometry.plate_openings` divides flat rectangular fields with rectangular openings further, into rectangles without one.

```python
from anygeometry.plate_openings import round_openings

for division in round_openings(found):        # one for each field with more than one loop; read-only
    division.field                            # its number in found.fields
    division.reason, division.loops           # why it has no parts, and the loops of the field that this concerns
    for part in division.parts:
        part.length, part.width, part.cells
        part.sides                            # four; each with its lines: a line of the model, or None for an open line
        part.outline                          # for drawing, with the plate in rounded corners
        part.regions                          # what of each plate is in it, as polygons
        part.inside, part.contacts            # what ends inside, in the parts that it goes into
        part.undecided, part.proven           # those of the field
```

- **The rule.** The two edges of each opening that run in the main direction are extended both ways, until the outline or another
  opening. The main direction is that of two opposite sides with members when the other two have only plates at an angle, else that
  of the longer side. `least_angle` says from which angle on a plate counts for this.
- **Which openings.** Rectangles along the sides of the field, with sharp or rounded corners. An edge can be a curve of any kind that
  is certain to be straight to within the tolerance. A rounded corner is a curve in the triangle
  between its two ends and the corner of the rectangle; two of them do not overlap. That is decided with the bounds of
  the curve, not with points on it. What lines of the field enclose is an opening also when a plate fills it. A plate that fills one
  with nothing but a seam round it continues the field, so that there is no opening.
- **Sides.** The whole side of an opening counts as its edge, rounded corners included. Where no line of the model lies on a side, the
  side is open there: the plate goes on in the next part. A line is on the plate that borders it from within the part. A member that
  ends inside the field and lies along a side is on that side, not inside the part.
- **How exact.** Every answer is right for places and lines moved by up to three tolerances: `3e-7` times the length of the
  field, or three times the smallest place tolerance of its plates if that is more. By default that is 4 micrometres for 12 m. Lines that are closer together than that without
  being at one place can be taken as one, or be on either side of each other.
- **Not divided.** Any other field with openings has no parts and a reason: `curved_field`, `undecided_field`, `not_a_rectangle`,
  `other_opening`, `openings_touch`, `edges_too_close`, `line_at_opening` or `curved_seam`.
  So a member that stops at an opening leaves the field whole, but one that goes on from its edge, in the main direction, does not.
- **Known fault of the planner.** The cells are those of the planner. It can list an opening with curved edges in the cell beside its
  own when a line passes within 32 times its tolerance of the opening. The field that has the opening then seems to have none, also
  when it is `proven`. With the default tolerance that is less than a thousandth of a millimetre for structures up to 30 km.
