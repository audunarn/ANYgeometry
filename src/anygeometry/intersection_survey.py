"""Every crossing that can be found in a model whose plan is refused; for display only.

:func:`anygeometry.plan_intersections` gives the whole plan or a refusal: one pair of overlapping plates, or one surface
without a qualified predicate, and there is no plan. That is right for a mesh, but it leaves nothing to look at.
:func:`survey_intersections` runs the same steps, goes on after each one that is refused, and names those.

It is no plan: another type, without checksums, that nothing can apply. Contract:

* Steps, tolerances and order are those of the exact serial planner, so where that one gives a plan, the survey has its
  arrangements and its contacts at faces, and ``refused`` is empty. Two routes that ``plan_intersections`` tries before
  that planner are not used here: the one of NURBS faces, whose crossings are in ``loose`` or ``refused`` even where it has
  a plan, and the one for material that exists already.
* A crossing that is missing has an entry in ``refused`` with one operand alone, or with both, or for three kinds of pairs
  (below) in ``approximate``. Two things are left out without an entry: contacts between two beams, and the ports that
  neighbouring faces give each other when their synchronisation is refused (lines are then divided in other places; none
  is missing).
* A face whose material arrangement is refused has its lines in ``loose``, as they were found: not divided where they
  cross. Lines on its own boundary are left out there.
* Three kinds of crossings that the exact serial planner refuses are calculated here (``survey_crossings``): a warped
  four-point plate with a flat plate or with a straight beam, and a NURBS face with a flat plate. The lines are in
  ``loose`` under the warped or NURBS face, with both faces as ``owners``; the arrangement of the flat plate does not
  know them. Only a side of a warped plate that lies on the flat plate, within the tolerance, is in that arrangement
  instead: it is the one of the plan, and nothing below about lines is said of it. The contacts of beams are in ``contacts``.
  They are for display, without a proof: each such pair is named in ``approximate``, with or without a line, or in
  ``refused`` if its calculation failed, with what was found until then. The rule for
  what is shown is its distance: every place of a line, and every contact, is within 1e-4 of the size of the warped or
  NURBS face (and two tolerances) of both parts. So a line can cross a slot that is narrower than that, or go on where two
  parts pass each other that close; and that nothing is missing is not claimed. No plan reads these lines.
  ``approximate_lines`` and ``approximate_contacts`` say which lines and contacts these are, also of a pair that was given
  up later and is in ``refused``. Tell them by that alone: the names of a pair do not, as an exact line can be there of a
  pair that is refused for another place. A line in
  ``loose`` was looked at in nine points: they are on both surfaces and inside both outlines, within 1e-6 of the size of
  the two and two tolerances (and 1e-14 of the largest coordinate, for its rounding); a curved side of a NURBS face is one of
  chords there. Between them the rule of the distance is
  proved with a bound of its bend, from one end of the line to the other.
  A pair whose calculation or check fails is in ``refused``, with what was found. So are most pairs that are so nearly
  parallel where they cross that rounding decides where the line is; those that are not still obey the rule.
  A pair of these kinds is named in neither only if it is certainly apart: the boxes of the two do not meet, or all corners
  or control points are on one side of the flat plate, with a margin of 1e-6 of their size; or if all but those of one corner
  or one edge that both have in the model are, and nothing is beyond the plate but at that joint (``only_joined``). A beam
  that is an edge of a warped plate in the model is not named either, if the plate certainly leads away from it.
* The model can state a surface for a plate that is not the one of its outline, within its tolerance. If the two differ by more
  than the rounding of the coordinates (or a tenth of the tolerance), or if a stated Coons surface is not the plain one of four
  convex corners, no crossing of these kinds is calculated or drawn for the plate, not even a side on
  another plate: every warped or NURBS face near a flat one, and every face and beam near a warped one, also a beam along its
  own edge, is in ``refused`` with it. "Near" is by the boxes of the outline and of the stated surface, with the margin above.
  Crossings of flat plates and beams with each other are as in the plan, whatever is stated.

``reuse`` is the :class:`~anygeometry.IntersectionReuse` of the refused plan: steps that one finished are not calculated
again, and those of the survey help the next plan.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .errors import GeometryError

__all__ = ("IntersectionSurvey", "RefusedIntersection", "survey_intersections")

#: What a step may refuse with. The predicates also meet singular or degenerate input (LinAlgError is a ValueError).
_REFUSALS = (ValueError, ArithmeticError)
STATED_ELSEWHERE = "the surface stated for a plate is not that of its outline"


@dataclass(frozen=True, slots=True)
class RefusedIntersection:
    """Operands whose crossings are unknown (``refused``) or may be incomplete (``approximate``), as ``(kind, id)`` pairs, and why."""
    operands: tuple[tuple[str, int], ...]
    reason: str


@dataclass(frozen=True, slots=True)
class IntersectionSurvey:
    """The crossings that were found. ``loose`` holds ``(face_id, paths)`` of faces without an arrangement, and the lines
    of warped and NURBS faces with flat plates. ``approximate`` names the pairs that were calculated for display only,
    without a proof that everything was found. Which lines and contacts are so: ``approximate_lines`` holds ``(face_id, position)``,
    the place in the paths of that face in ``loose``, and ``approximate_contacts`` places in ``contacts``. All others are
    exact, as are all in ``arrangements`` and ``face_contacts``."""
    model_id: object
    revision: int
    arrangements: tuple
    loose: tuple
    contacts: tuple
    face_contacts: tuple
    refused: tuple[RefusedIntersection, ...]
    approximate: tuple[RefusedIntersection, ...] = ()
    approximate_lines: tuple[tuple[int, int], ...] = ()
    approximate_contacts: tuple[int, ...] = ()

    @property
    def undecided(self):
        """Everything whose crossings can be missing here: ``refused`` and ``approximate``. An empty ``refused`` alone
        does not mean that all was found."""
        return self.refused + self.approximate


class _Cancelled(BaseException):
    """Passes every handler of a refusal."""


class _Failed(BaseException):
    """The error of a caller's callback; passes every handler of a refusal."""


def survey_intersections(model, operands, *, policy, reuse=None):
    """The crossings between ``operands`` that can be found, and what could not be calculated. Read-only."""
    from .intersection_reuse import IntersectionReuse
    return _run(model, operands, policy, IntersectionReuse() if reuse is None else reuse, lambda survey, session: survey(session))


def _run(model, operands, policy, reuse, work, session_type=None):
    """``work(survey, session)``, where ``survey(session)`` is the survey; with the checks and errors of one."""
    from .analytic_roots import root_isolation_memo
    from .batch_intersections import _policy, resolve_planning_mode, resolve_seam_policy
    from .intersection_reuse import IntersectionReuse, _active_context
    from .preparation_epochs import _epoch_plan_required

    policy = _policy(policy)
    faces, members = _operand_ids(model, operands)       # the caller's code, so before any setting is read
    if resolve_planning_mode(policy) != "exact" or _active_context() is not None or _epoch_plan_required(model):
        raise GeometryError("an intersection survey needs the default exact route")
    if policy.max_predicates is not None or policy.max_candidate_pairs is not None:
        raise GeometryError("an intersection survey takes no predicate or candidate-pair budget")
    if type(reuse) is not IntersectionReuse:
        raise GeometryError("reuse must be an IntersectionReuse or None")
    seam = resolve_seam_policy(policy)
    reuse._opened()
    try:
        with root_isolation_memo():
            with model._noting_edits() as edited:
                return reuse._plan(model, policy, "exact", None, lambda session: work(
                    lambda session: _survey(model, faces, members, policy, seam, session, edited), session),
                    *(() if session_type is None else (session_type,)))
    except _Cancelled:
        raise GeometryError("intersection planning cancelled") from None
    except _Failed as failure:
        raise failure.args[0]


def _operand_ids(model, operands):
    from .intersections import _normalize_operand
    faces, members = set(), set()
    for handle in {_normalize_operand(model, item) for item in tuple(operands)}:
        if handle.kind == "face":
            faces.add(handle.id)
        elif handle.kind == "sheet":
            faces.update(model.face_uses[use].face_id for use in model.sheets[handle.id].face_use_ids)
        elif handle.kind == "member":
            members.add(handle.id)
        else:
            raise GeometryError("intersection batch operands must be faces, sheets or members")
    return sorted(faces), sorted(members)


def _apart(first, second, tolerance):
    return bool(np.any(first[1] < second[0] - tolerance) or np.any(second[1] < first[0] - tolerance))


def _reach(domain, box):
    """A box around the whole face. Its outline gives that, except on a NURBS surface, which can bulge past it; that
    one lies in the hull of its control points (the weights are positive). For a rim without its partner and for the
    tip of a cone see ``unproved_contacts``, which the planner asks too."""
    from .nurbs import NurbsSurface
    if not isinstance(domain.support, NurbsSurface):
        return box
    controls = np.array(domain.support.controls, dtype=float).reshape(-1, 3)
    return np.minimum(box[0], controls.min(axis=0)), np.maximum(box[1], controls.max(axis=0))


def _survey(model, faces, members, policy, seam_policy, session, edited):
    from .batch_intersections import (
        FacePointContact, _domain_bounds, _normalise_cells, _pair_paths, _synchronize_boundary_events, _synchronize_member_events)
    from .boundary_contacts import bilinear_boundary, plane_boundary_contacts
    from .intersection_candidates import swept_face_pairs
    from .material_arrangement import (ArrangementPath, ArrangementPoint, MaterialDomain, arrange_material,
                                       plan_trace_seams)
    from .member_arrangements import MemberAxisArrangement, MemberEndContact, without_touching
    from .serialization import _decision_document as to_dict
    from .nurbs import NurbsSurface
    from .surfaces import CoonsSurface, Plane
    from .survey_crossings import (
        APPROXIMATE, MARGIN, ROUNDING, boxes_apart, certainly_apart, coons_box, exact_plate, fitted_plane, nurbs_face_lines, on_joint, only_joined,
        pair_margin, plane_offset, shown_within, sides_offset, stated_elsewhere, trim_rounding, warped_offset,
        warped_plate_lines)

    revision, checksum, units = model.revision, to_dict(model)["checksum"]["value"], model.units
    refused, approximate, settings = {}, {}, np.geterr()

    def refuse(error, *operands):
        refused.setdefault(operands, RefusedIntersection(operands, str(error)))

    def approximated(*operands):
        approximate.setdefault(operands, RefusedIntersection(operands, APPROXIMATE))

    def check():
        callback = policy.cancellation_check
        if callback is not None:
            try:
                cancelled = bool(callback()) if session is None else session.poll(callback)
            except Exception as error:
                raise _Failed(error) from None
            if cancelled:
                raise _Cancelled
        unedited()

    has_stand_in = False

    def unedited(stand_in=False):
        """As in the plan: no edit may begin during a request with a member's end that stands for a contact."""
        nonlocal has_stand_in
        has_stand_in = has_stand_in or stand_in
        if has_stand_in and edited():
            raise _Failed(GeometryError("geometry changed during intersection planning"))

    def poll():
        with np.errstate(**settings):            # the caller's code, on the way of a calculation with its own settings
            check()

    # The model is read here, before the first poll: a callback may open a transaction, edit and roll back.
    domains, corners, boxes, outlines, beside, elsewhere = {}, {}, {}, {}, {}, {}
    for face in faces:
        try:
            domain = MaterialDomain.from_model(model, face)
            boxes[face] = _domain_bounds(domain)
            domains[face] = domain
        except _REFUSALS as refusal:
            if getattr(refusal, "predicate", None) == "outline_past_patch":
                refuse(refusal, ("face", face))         # no surface between its four corners stands for it
                continue
            try:
                points = bilinear_boundary(model, face)
            except _REFUSALS as error:
                refuse(error, ("face", face))
            else:
                corners[face] = points
                boxes[face] = np.min(points, axis=0), np.max(points, axis=0)
    with np.errstate(over="ignore"):             # infinite then
        lengths = {face: float(np.linalg.norm(hi - lo)) for face, (lo, hi) in boxes.items()}
    edge_boxes = dict(boxes)
    boxes.update({face: _reach(domain, boxes[face]) for face, domain in domains.items()})    # tolerances: as planned
    axes = _axes(model, members, refuse) if policy.member_face_connections else {}
    length, area = model.tolerance.effective_length, model.tolerance.effective_area
    listing = getattr(session, "lists_only", False)      # it only wants the steps of a plan: nothing of survey_crossings
    patches = {} if listing else {face: domain.support.controls for face, domain in domains.items()
                                  if isinstance(domain.support, NurbsSurface)}
    if not listing and (corners or patches):
        outlines = {face: _outline(model, face, domains.get(face)) for face in (*domains, *corners)}
        for face in [face for face, extent in lengths.items() if not np.isfinite(extent)]:
            refuse("the box of the face is too large for a comparison", ("face", face))
            for items in (domains, corners, boxes, patches):
                items.pop(face, None)
        for face in (*domains, *corners):        # plates whose stated surface is not that of the outline: a box around both
            surface, own = model.faces[face].surface, isinstance(model.faces[face].surface, CoonsSurface)
            if own and not surface.has_boundaries or face in domains and not (
                    isinstance(domains[face].support, Plane) and (own or isinstance(surface, Plane))):
                continue
            low, high = boxes[face]
            off = (warped_offset(corners[face], surface) if face in corners else
                   sides_offset(domains[face], surface) if own else plane_offset(domains[face]))
            beside[face] = off
            trim = 0. if own else trim_rounding(domains[face], boxes[face])
            if stated_elsewhere((low, high), off, length(lengths[face]), own) or not trim <= MARGIN * lengths[face]:
                least, most = coons_box(surface) if own else (low - 2 * off - trim, high + 2 * off + trim)
                elsewhere[face] = np.fmin(low, least), np.fmax(high, most)
    check()
    traces, points = {face: [] for face in domains}, {face: [] for face in domains}
    face_contacts, extra, planes = [], {}, {}

    def surveyed(face, other, net, lines):
        """The lines of a warped or NURBS ``face`` and a flat one, if they can meet: under ``face``, not in any arrangement."""
        both, pair, joint = (with_surface(face), with_surface(other)), sorted((face, other)), (outlines[face], outlines[other])
        named = [("face", item) for item in (pair if face in domains else (face, other))]
        try:
            surface = model.faces[other].surface
            stated = isinstance(surface, Plane)
            if other not in planes:
                planes[other] = fitted_plane(domains[other], stated)
            (plane, off), tolerance = planes[other], length(max(lengths[face], lengths[other]))
            unsure = beside.get(face, 0.) + (0. if stated else off + beside.get(other, 0.)) + ROUNDING * float(
                np.max(np.abs((*boxes[face], *boxes[other]))))
            off += beside.get(face, 0.) + beside.get(other, 0.)
            margin = pair_margin(*both, tolerance)
            if certainly_apart(net, plane, *both, tolerance, off) or only_joined(
                    net, joint, margin, tolerance, lambda: exact_plate(domains[other], plane, stated, surface), beside.get(face, 0.)):
                return
            check()
            if not off <= shown_within(margin, tolerance):
                raise GeometryError("the outline of a plate is too far from one plane")
            curves, failure = lines(plane, margin, tolerance, poll, unsure, lambda curve: on_joint(curve, joint, tolerance))
        except _REFUSALS as error:
            curves, failure = (), error
        extra.setdefault(face, []).extend(ArrangementPath(curve, owners=tuple(item for _, item in named)) for curve in curves)
        if failure is None:
            approximated(*named)
        else:
            refuse(failure, *named)

    def with_surface(face):
        """The box of a face: its outline, and the surface that the model states for it if that is another one."""
        return elsewhere.get(face, boxes[face])

    def not_as_stated(first, second):
        """Whether one of them has such a surface; the pair is refused then, if they can meet."""
        if first not in elsewhere and second not in elsewhere:
            return False
        both = with_surface(first), with_surface(second)
        if not boxes_apart(*both, pair_margin(*both, length(max(lengths[first], lengths[second])))):
            refuse(STATED_ELSEWHERE, ("face", first), ("face", second))
        return True

    def widened(face):
        """The box of a face, wider by more than its own part of the margin of a pair (``pair_margin`` without the tolerance)."""
        low, high = with_surface(face)
        with np.errstate(over="ignore"):
            room = 2 * pair_margin((low, high), np.zeros((2, 3)), 0.)
            return np.minimum(low, np.maximum(low - room, -1e300)), np.maximum(high, np.minimum(high + room, 1e300))

    def pair(first, second):
        one, two = domains[first], domains[second]
        tolerance = length(max(lengths[first], lengths[second]))
        own = length(lengths[first]), length(lengths[second])

        def step(source, found):
            return _pair_paths(one, two, source, tolerance, check, point_contacts=found, face_tolerances=own,
                               route=None, corner_witness=True, cap_events=False)
        if session is None:
            touching = []
            curves = step(model, touching)
        else:
            curves, touching = session.face_pair(one, two, model, tolerance, own, check, step)
        for curve in curves:
            path = ArrangementPath(curve, owners=(first, second))
            traces[first].append(path)
            traces[second].append(path)
        for point in touching:
            face_contacts.append(FacePointContact((first, second), point, tolerance))
            for face in (first, second):
                points[face].append(ArrangementPoint(point))

    if policy.face_connections:
        wide = max(length(size(lengths[face] for face in domains)) for size in (max, min)) if len(domains) > 1 else 0.
        approximately = {*corners, *patches}             # these faces have a wider margin; the others are swept as in the plan
        pairs = swept_face_pairs({face: box for face, box in boxes.items() if face not in approximately}, wide, poll=check)
        if approximately:
            room = max(length(min(lengths[face], 1e300)) for face in boxes)
            pairs = sorted((*pairs, *swept_face_pairs({face: widened(face) for face in boxes}, room, poll=check, only=approximately)))
        meeting = {face: [] for face in corners}
        for first, second in pairs:
            meeting.get(first, []).append(second)
            meeting.get(second, []).append(first)
        for face, ring in corners.items():
            for other in meeting[face]:
                check()
                if other in corners or not_as_stated(face, other):
                    continue
                domain = domains[other]
                tolerance, flat, found = length(max(lengths[face], lengths[other])), isinstance(domain.support, Plane), ()
                if not _apart(boxes[face], boxes[other], tolerance):
                    try:
                        found = plane_boundary_contacts(model, face, ring, domain, tolerance, check)
                        traces[other].extend(found)
                    except _REFUSALS as error:
                        if listing or not flat:
                            refuse(error, ("face", face), ("face", other))
                if flat and not listing:             # an edge that lies on the plate is in its arrangement
                    surveyed(face, other, np.array(((ring[0], ring[3]), (ring[1], ring[2]))),
                             lambda *limits: ((), None) if found else warped_plate_lines(ring, domain, *limits))
            for other in meeting[face]:
                if other in corners and other > face and not not_as_stated(face, other) and not _apart(
                        boxes[face], boxes[other], length(max(lengths[face], lengths[other]))):
                    refuse("two warped plates have no qualified surface predicate", ("face", face), ("face", other))
        for first, second in pairs:
            if first in corners or second in corners:
                continue
            check()
            order = sorted((first, second), key=lambda face: face not in patches)
            if order[0] in patches and isinstance(domains[order[1]].support, Plane):
                if not not_as_stated(first, second):
                    surveyed(*order, patches[order[0]], lambda *limits: nurbs_face_lines([domains[face] for face in order], *limits))
            elif not _apart(boxes[first], boxes[second], length(max(lengths[first], lengths[second]))):
                try:
                    pair(first, second)
                except _REFUSALS as error:
                    refuse(error, ("face", first), ("face", second))

    contacts, near_contacts, stations = _member_contacts(model, axes, domains, corners, outlines, boxes, lengths, beside, elsewhere,
                                                         traces, points, session, listing, check, refuse, approximated, units, unedited)
    divided = tuple(MemberAxisArrangement(edge, axes[edge][0], axes[edge][1], tuple(sorted({0., 1., *stations[edge]})),
                                          length(float(np.linalg.norm(axes[edge][2][1] - axes[edge][2][0]))))
                    for edge in sorted({contact.edge_ids[0] for contact in contacts if type(contact) is MemberEndContact}))
    contacts, near_contacts, _ = _clear_ends(
        divided, contacts, near_contacts, [(face, items, np.inf) for face, items in traces.items()], points, refuse, model.tolerance.length,
        lambda edge: _beam_crossings(axes, edge, length, check) if policy.member_connections else ())

    if not listing:
        from ._whole_face_reach import refusal, unproved_contacts
        from .arrangement_geometry import freeze_edge
        for unproved in unproved_contacts(
                domains, corners, {face: edge_boxes[face] for face in (*domains, *corners)},
                lambda: {edge: item[1] for edge, item in axes.items()}, model.tolerance, faces=policy.face_connections,
                poll=check, nurbs=False, stored=lambda edge: (model.edges[edge], freeze_edge(model, edge))):
            (_, first), (kind, other) = unproved
            for item in ((("face", first), ("face", other)),) if kind == "face" else (
                    (("member", member), ("face", first)) for member in axes[other][0]):
                if item[::-1] not in refused:            # a step above can have refused the pair, in the other order
                    refuse(refusal(*unproved, len(faces) + len(members) > 2), *item)

    made, loose, near_lines = {}, [], []
    options = {} if seam_policy in ("baseline", "shared_vertex") else {"seam_policy": seam_policy}

    def arranged(face, domain, tolerance, area_tolerance):
        step_policy = seam_policy
        if seam_policy == "shared_vertex":
            from .shared_vertex_seams import trace_vertices
            step_policy, shared = trace_vertices(model, domain, traces[face], points[face], contacts, tolerance, check)
            options.clear()
            options.update(shared)

        def step():
            return arrange_material(domain, traces[face], tolerance=tolerance, area_tolerance=area_tolerance,
                                    points=points[face], cancellation_check=lambda: (check() or False), **options,
                                    **plan_trace_seams(domain))
        return step() if session is None else session.arrangement(
            domain, traces[face], points[face], tolerance, area_tolerance, step_policy, check, step)

    def arrange(face):
        nonlocal contacts
        domain = domains[face]
        if not traces[face] and not points[face]:
            return
        tolerance, area_tolerance = length(lengths[face]), area(lengths[face])
        try:
            try:
                arrangement = arranged(face, domain, tolerance, area_tolerance)
            except _REFUSALS:
                rest = without_touching(face, contacts, points[face], {edge: curve for edge, (_, curve, _) in axes.items()},
                                        domain.support, check)
                if rest is None:
                    raise
                contacts, points[face] = rest    # the places of near_contacts are before those that it leaves out
                if not traces[face] and not points[face]:
                    return
                arrangement = arranged(face, domain, tolerance, area_tolerance)
            if arrangement is not None:          # None: a session that only lists the steps
                made[face] = _normalise_cells(arrangement)
        except _REFUSALS as error:
            refuse(error, ("face", face))
            own, near = tuple(path for path in traces[face] if not _on_boundary(domain, path, tolerance)), tuple(extra.pop(face, ()))
            loose.append((face, own + near))
            near_lines.extend((face, len(own) + place) for place in range(len(near)))

    def synchronized():
        arrangements = [made[face] for face in domains if face in made]
        try:
            return _synchronize_boundary_events(arrangements, check, ())
        except _REFUSALS:
            return arrangements

    for face in domains:
        arrange(face)
    arrangements = synchronized()
    if divided:                                  # as in the plan: again with the stations that the arrangements give a beam
        contacts, near_contacts, left = _clear_ends(
            _synchronize_member_events(arrangements, divided, check), contacts, near_contacts,
            [(item.face_id, item.paths, item.world_tolerance) for item in arrangements], points, refuse, model.tolerance.length,
            arrangements=None if listing else {item.face_id: item for item in arrangements})
        for face in [face for face in made if face in left]:
            del made[face]
            arrange(face)
        arrangements = synchronized() if left else arrangements
    for face, paths in extra.items():            # ``extra`` has the lines of ``surveyed`` only
        if paths:
            loose.append((face, tuple(paths)))
            near_lines.extend((face, place) for place in range(len(paths)))
    unedited()
    if model.revision != revision or to_dict(model)["checksum"]["value"] != checksum:
        raise GeometryError("geometry changed during intersection planning")
    return IntersectionSurvey(model.model_id, revision, tuple(arrangements), tuple(loose), tuple(contacts),
                              tuple(face_contacts), tuple(refused.values()), tuple(approximate.values()),
                              tuple(near_lines), near_contacts)


def _outline(model, face, domain):
    """The edges and corners of a face: edge -> its vertices, vertex -> position; and which of them are sides and corners of the
    net of control points of a NURBS face, or of the four corners of a warped plate (``domain`` is None)."""
    from .nurbs import NurbsSurface
    from .survey_crossings import patch_joints
    face, joints = model.faces[face], {}
    if domain is None or isinstance(domain.support, NurbsSurface):
        starts = [model.oriented_start_vertex(use) for use in face.loop]
        loop = [(use.edge, start, end) for use, start, end in zip(face.loop, starts, starts[1:] + starts[:1])]
        if domain is not None:
            joints = patch_joints(domain, loop)
        else:                                    # in the order of the loop
            for (edge, start, _), corner, side in zip(loop, ((0, 0), (-1, 0), (-1, -1), (0, -1)), (
                    (slice(None), 0), (-1, slice(None)), (slice(None), -1), (0, slice(None)))):
                joints["vertex", start], joints["edge", edge] = corner, side
    edges = {use.edge: (model.edges[use.edge].start, model.edges[use.edge].end) for loop in (face.loop, *face.holes) for use in loop}
    return edges, {vertex: tuple(model.vertex_position(vertex)) for ends in edges.values() for vertex in ends}, joints


def _axes(model, members, refuse):
    """The axes of the beams: edge id -> (its beams, its curve, its box)."""
    from .arrangement_geometry import freeze_edge
    owned = {}
    for use in model.member_edge_uses.values():
        if use.member_id in members:
            owned.setdefault(use.edge_id, set()).add(use.member_id)
    axes = {}
    for edge in sorted(owned):
        owners = tuple(sorted(owned[edge]))
        try:
            curve = freeze_edge(model, edge)
            axes[edge] = owners, curve, curve.bounds()
        except _REFUSALS as error:
            for member in owners:
                refuse(error, ("member", member))
    return axes


def _member_contacts(model, axes, domains, corners, outlines, boxes, lengths, beside, elsewhere, traces, points, session,
                     listing, check, refuse, approximated, units, unedited):
    """The contacts of the beams at faces: the loop of ``plan_member_arrangements``, with its refusals taken one axis
    and one face at a time. Then the places of those at warped plates, which are approximate."""
    from .arrangement_geometry import LinePath, point_parameters
    from .curved_intersections import edge_clear_of_face
    from .material_arrangement import ArrangementPath, ArrangementPoint
    from .member_arrangements import (MemberPointContact, _axis_face_step, _member_contact, _member_parameters,
                                      contact_parameters, member_runs, touching_contacts, touching_ends,
                                      with_an_end_near_a_side)
    from .nurbs import NurbsSurface
    from .survey_crossings import ROUNDING, boxes_apart, leaves_its_side, pair_margin, warped_plate_hits
    from .tolerance import TolerancePolicy

    length, contacts, near_contacts, stations = model.tolerance.effective_length, [], [], {}
    laid, on_outline = [], []
    boxes = {**boxes, **{face: box for face, box in elsewhere.items() if face in corners}}
    order = [*domains, *corners]
    lows, highs = (np.array([boxes[face][side] for face in order]).reshape(-1, 3) for side in (0, 1))
    extents = [float(np.linalg.norm(hi - lo)) for lo, hi in zip(lows, highs)]
    sides = {face: {path.source_edge for loop in domain.boundaries for path in loop} for face, domain in domains.items()}

    # The planner asks another test about these, which can find an axis near that is outside the box.
    own_test = {face for face in domains if isinstance(model.faces[face].surface, NurbsSurface)}
    always = np.array([face in own_test for face in order], dtype=bool)
    # Warped plates are looked at with a wider margin, that of ``pair_margin``.
    warp = np.array([face in corners for face in order], dtype=bool)

    def meet(edge, curve, owners, face, tolerance):
        if face in corners:
            if listing:
                return
            if face in elsewhere:
                raise GeometryError(STATED_ELSEWHERE)
            margin, own = pair_margin(curve.bounds(), boxes[face], tolerance), list(outlines[face][0])
            if edge in own and leaves_its_side(corners[face], own.index(edge), margin + beside.get(face, 0.)):   # in loop order
                return
            unsure = beside.get(face, 0.) + ROUNDING * float(np.max(np.abs((*boxes[face], *curve.bounds()))))
            for at, position in warped_plate_hits(corners[face], curve, margin, tolerance, unsure):
                contacts.append(MemberPointContact(face, position, _member_parameters(model, edge, at, owners), (edge,), tolerance))
                near_contacts.append(len(contacts) - 1)
                stations.setdefault(edge, []).append(at)      # approximate, but reported: it counts for an end too
            for member in owners:
                approximated(("member", member), ("face", face))
            return
        domain = domains[face]
        if edge in sides[face]:
            on_outline.append((face, curve, owners))
            return

        def step():
            return _axis_face_step(curve, domain, tolerance, check, None, units)
        hits, parts = step() if session is None else session.axis_face(curve, domain, tolerance, check, step, units=units)
        if hits is None:
            laid.append((edge, curve, face, domain, parts, tolerance))
            traces[face].extend([ArrangementPath(part, edge, (face,), False, owners) for part in parts])
            stations.setdefault(edge, []).extend(at for part in parts for end in (0., 1.)
                                                 for at in point_parameters(curve, part.evaluate(end), tolerance=tolerance))
            return
        found = [_member_contact(model, face, edge, hit, _member_parameters(model, edge, hit[0], owners), tolerance, units, unedited)
                 for hit in hits]
        stations.setdefault(edge, []).extend(hit[0] for hit in hits)
        contacts.extend(found)
        points[face].extend([ArrangementPoint(contact.position, owners) for contact in found])

    for edge, (owners, curve, (lo, hi)) in axes.items():
        check()
        try:
            extent = np.linalg.norm(hi - lo)     # the planner's number types: a stored step is found by them
            near = range(len(order))
            if type(model.tolerance) is TolerancePolicy and order:       # it does not decrease with the extent
                wide = length(max(extent, *extents))
                if warp.any():
                    wide = wide + np.where(warp, pair_margin((lo, hi), (lows, highs), 0.), 0.)[:, None]
                apart = np.any(hi < lows - wide, axis=1) | np.any(highs < lo - wide, axis=1)
                near = np.flatnonzero(always | ~apart).tolist()
        except _REFUSALS as error:
            for member in owners:
                refuse(error, ("member", member))
            continue
        for face in (order[place] for place in near):
            check()
            try:
                tolerance = length(max(extent, np.float64(lengths[face])))
                if face in corners and (type(curve) is LinePath or face in elsewhere):
                    apart = boxes_apart((lo, hi), boxes[face], pair_margin((lo, hi), boxes[face], tolerance))
                else:
                    apart = edge_clear_of_face(model, edge, face) if face in own_test else _apart((lo, hi), boxes[face], tolerance)
                if apart:
                    continue
                meet(edge, curve, owners, face, tolerance)
            except _REFUSALS as error:
                for member in owners:
                    refuse(error, ("member", member), ("face", face))
    touching = []
    for edge, curve, face, domain, parts, tolerance in with_an_end_near_a_side(laid):
        try:
            touching += [(edge, curve, face, end, tolerance) for end in touching_ends(curve, domain, parts, tolerance)]
        except _REFUSALS as error:
            for member in axes[edge][0]:
                refuse(error, ("member", member), ("face", face))
    runs = member_runs(on_outline, traces) if touching else {}
    done = contact_parameters(contacts, {}) if touching else {}
    for item in touching:
        owners = axes[item[0]][0]
        try:
            for contact in touching_contacts(model, [item], runs, domains, traces, points, owners, check, done):
                contacts.append(contact)
                points[contact.face_id].append(ArrangementPoint(
                    contact.position, tuple(sorted({member for member, _value in contact.member_parameters}))))
        except _REFUSALS as error:
            for member in owners:
                refuse(error, ("member", member), ("face", item[2]))
    return tuple(contacts), tuple(near_contacts), stations


def _beam_crossings(axes, edge, length, check):
    """Where other beams meet the one of ``edge``, found as in the plan. Only for the check of an end: the survey has no
    contacts between beams."""
    from .arrangement_geometry import curve_junctions
    from .member_arrangements import MemberPointContact
    found = []
    for other in axes:
        pair = tuple(sorted((edge, other)))
        (first, one), (second, two) = (axes[item][1:] for item in pair)
        tolerance = max(length(float(np.linalg.norm(hi - lo))) for lo, hi in (one, two))
        if other == edge or _apart(one, two, tolerance):
            continue
        check()
        for ends in curve_junctions(first, second, tolerance=tolerance, cancellation_check=lambda: (check() or False)):
            at = ends[pair.index(edge)]
            found.append((at, MemberPointContact(None, tuple(axes[edge][1].evaluate(at)), (), pair, tolerance)))
    return found


def _clear_ends(divided, contacts, near_contacts, paths, points, refuse, length, crossings=lambda edge: (),
                arrangements=None):
    """``contacts`` without each end that stands for a contact close by where another operand meets the beam between the
    two: refused in the plan, so refused and left out here, also in ``points``. Then the places of ``near_contacts``, and the
    faces that lost one. ``divided`` are the axes with their stations; ``crossings(edge)`` gives more of them.
    With ``arrangements`` of the faces also each end that its face did not take up."""
    from .material_arrangement import ArrangementPoint
    from .member_arrangements import MemberEndContact, require_attached_end, require_clear_end
    dropped, axes = {}, {axis.edge_id: axis for axis in divided}
    for place, contact in enumerate(contacts):
        if type(contact) is MemberEndContact:
            axis = axes[contact.edge_ids[0]]
            try:
                more = crossings(axis.edge_id)
                require_clear_end(replace(axis, split_parameters=(*axis.split_parameters, *(at for at, _ in more))), contact,
                                  (*contacts, *(beam for _, beam in more)), paths, length)
                if arrangements is not None:
                    require_attached_end(contact, arrangements.get(contact.face_id))
            except _REFUSALS as error:
                dropped[place] = contact.face_id
                points[contact.face_id].remove(ArrangementPoint(contact.position, axis.member_ids))
                for member in axis.member_ids:
                    refuse(error, ("member", member), ("face", contact.face_id))
    return (tuple(contact for place, contact in enumerate(contacts) if place not in dropped),
            tuple(place - sum(item < place for item in dropped) for place in near_contacts), set(dropped.values()))


def _on_boundary(domain, path, tolerance):
    from .arrangement_geometry import point_parameters
    return all(any(point_parameters(side.curve, position, tolerance=tolerance)
                   for loop in domain.boundaries for side in loop)
               for position in (path.curve.evaluate(at) for at in (.25, .5, .75)))
