"""Every crossing that can be found in a model whose plan is refused; for display only.

:func:`anygeometry.plan_intersections` gives the whole plan or a refusal: one pair of overlapping plates, or one surface
without a qualified predicate, and there is no plan. That is right for a mesh, but it leaves nothing to look at.
:func:`survey_intersections` runs the same steps, goes on after each one that is refused, and names those.

It is no plan: another type, without checksums, that nothing can apply. Contract:

* Steps, tolerances and order are those of the exact serial planner, so where that one gives a plan, the survey has its
  arrangements and its contacts at faces, and ``refused`` is empty but for the last point here. Two routes that ``plan_intersections`` tries before
  that planner are not used here: the one of NURBS faces, whose crossings are in ``loose`` or ``refused`` even where it has
  a plan, and the one for material that exists already.
* A crossing that is missing has an entry in ``refused`` with one operand alone, or with both. Two things are left
  out without an entry: contacts between two beams, and the ports that neighbouring faces give each other when their
  synchronisation is refused (lines are then divided in other places; none is missing).
* A face whose material arrangement is refused has its lines in ``loose``, as they were found: not divided where they
  cross. Lines on its own boundary are left out there.
* Three kinds of crossings that the exact serial planner refuses are calculated here (``survey_crossings``): a warped
  four-point plate with a flat plate or with a straight beam, and a NURBS face with a flat plate. The lines are in
  ``loose`` under the warped or NURBS face, with both faces as ``owners``; the arrangement of the flat plate does not
  know them. They lie on both surfaces within the length tolerance. The contacts of beams are in ``contacts``.
  Such a pair is not in ``refused`` only if it is certain that nothing is missing. Where the two touch, almost touch, or
  meet at less than 1e-4 rad, or where a corner or an edge of the one ends on the other, the pair stays in ``refused``;
  ``loose`` can hold lines of it all the same. A straight edge or a corner that both have in the model, and where nothing else
  meets, is neither a line nor a refusal.
* A warped plate that only touches a flat one, with a corner that is not a corner of both in the model, is in ``refused``.
  The planner has no line there and does not refuse it.

``reuse`` is the :class:`~anygeometry.IntersectionReuse` of the refused plan: steps that one finished are not calculated
again, and those of the survey help the next plan.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import GeometryError

__all__ = ("IntersectionSurvey", "RefusedIntersection", "survey_intersections")

#: What a step may refuse with. The predicates also meet singular or degenerate input (LinAlgError is a ValueError).
_REFUSALS = (ValueError, ArithmeticError)


@dataclass(frozen=True, slots=True)
class RefusedIntersection:
    """Operands whose crossings are unknown, as ``(kind, id)`` pairs, and why."""
    operands: tuple[tuple[str, int], ...]
    reason: str


@dataclass(frozen=True, slots=True)
class IntersectionSurvey:
    """The crossings that were found. ``loose`` holds ``(face_id, paths)`` of faces without an arrangement, and the lines
    of warped and NURBS faces with flat plates."""
    model_id: object
    revision: int
    arrangements: tuple
    loose: tuple
    contacts: tuple
    face_contacts: tuple
    refused: tuple[RefusedIntersection, ...]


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
            return reuse._plan(model, policy, "exact", None, lambda session: work(
                lambda session: _survey(model, faces, members, policy, seam, session), session),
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
    one lies in the hull of its control points (the weights are positive)."""
    from .nurbs import NurbsSurface
    if not isinstance(domain.support, NurbsSurface):
        return box
    controls = np.array(domain.support.controls, dtype=float).reshape(-1, 3)
    return np.minimum(box[0], controls.min(axis=0)), np.maximum(box[1], controls.max(axis=0))


def _survey(model, faces, members, policy, seam_policy, session):
    from .batch_intersections import (
        FacePointContact, _domain_bounds, _normalise_cells, _pair_paths, _synchronize_boundary_events)
    from .boundary_contacts import bilinear_boundary, plane_boundary_contacts
    from .intersection_candidates import swept_face_pairs
    from .material_arrangement import ArrangementPath, ArrangementPoint, MaterialDomain, arrange_material
    from .serialization import _decision_document as to_dict
    from .nurbs import NurbsSurface
    from .surfaces import Plane
    from .survey_crossings import nurbs_face_lines, warped_plate_lines, warped_plate_touches

    revision, checksum = model.revision, to_dict(model)["checksum"]["value"]
    refused = {}

    def refuse(error, *operands):
        refused.setdefault(operands, RefusedIntersection(operands, str(error)))

    def check():
        callback = policy.cancellation_check
        if callback is not None:
            try:
                cancelled = bool(callback()) if session is None else session.poll(callback)
            except Exception as error:
                raise _Failed(error) from None
            if cancelled:
                raise _Cancelled

    # The model is read here, before the first poll: a callback may open a transaction, edit and roll back.
    domains, corners, boxes, outlines = {}, {}, {}, {}
    for face in faces:
        try:
            domain = MaterialDomain.from_model(model, face)
            boxes[face] = _domain_bounds(domain)
            domains[face] = domain
        except _REFUSALS:
            try:
                points = bilinear_boundary(model, face)
            except _REFUSALS as error:
                refuse(error, ("face", face))
            else:
                corners[face] = points
                boxes[face] = np.min(points, axis=0), np.max(points, axis=0)
    lengths = {face: float(np.linalg.norm(hi - lo)) for face, (lo, hi) in boxes.items()}
    boxes.update({face: _reach(domain, boxes[face]) for face, domain in domains.items()})    # tolerances: as planned
    axes = _axes(model, members, refuse) if policy.member_face_connections else {}
    length, area = model.tolerance.effective_length, model.tolerance.effective_area
    listing = getattr(session, "lists_only", False)      # it only wants the steps of a plan: nothing of survey_crossings
    if not listing and (corners or any(isinstance(domain.support, NurbsSurface) for domain in domains.values())):
        outlines = {face: _outline(model, face) for face in (*domains, *corners)}
    check()
    traces, points = {face: [] for face in domains}, {face: [] for face in domains}
    face_contacts, extra = [], {}

    def surveyed(crossing, face, *pair):
        """The lines of a pair that the planner refuses: under ``face``, not in any arrangement."""
        curves, doubt = crossing
        extra.setdefault(face, []).extend(ArrangementPath(curve, owners=pair) for curve in curves)
        if doubt is not None:
            refuse(doubt, ("face", pair[0]), ("face", pair[1]))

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
        for face, ring in corners.items():
            for other, domain in domains.items():
                check()
                tolerance = length(max(lengths[face], lengths[other]))
                if not _apart(boxes[face], boxes[other], tolerance):
                    pair_outlines = outlines.get(face), outlines.get(other)
                    try:
                        found = plane_boundary_contacts(model, face, ring, domain, tolerance, check)
                        traces[other].extend(found)
                        if not found and not listing and warped_plate_touches(
                                ring, _loop_corners(outlines[face][0]), domain, pair_outlines, tolerance):
                            refuse("they touch at a corner", ("face", face), ("face", other))
                    except _REFUSALS as error:
                        if listing or not isinstance(domain.support, Plane):
                            refuse(error, ("face", face), ("face", other))
                            continue
                        try:
                            surveyed(warped_plate_lines(ring, domain, pair_outlines, tolerance), face, face, other)
                        except _REFUSALS as error:
                            refuse(error, ("face", face), ("face", other))
            for other in corners:
                if other > face and not _apart(boxes[face], boxes[other], length(max(lengths[face], lengths[other]))):
                    refuse("two warped plates have no qualified surface predicate", ("face", face), ("face", other))
        if len(domains) > 1:
            wide = max(length(size(lengths[face] for face in domains)) for size in (max, min))
            for first, second in swept_face_pairs({face: boxes[face] for face in domains}, wide, poll=check):
                check()
                if not _apart(boxes[first], boxes[second], length(max(lengths[first], lengths[second]))):
                    try:
                        pair(first, second)
                    except _REFUSALS as error:
                        order = sorted((first, second), key=lambda face: isinstance(domains[face].support, Plane))
                        if listing or [type(domains[face].support) for face in order] != [NurbsSurface, Plane]:
                            refuse(error, ("face", first), ("face", second))
                            continue
                        check()
                        try:
                            surveyed(nurbs_face_lines(lambda: _pair_model(model, order, domains, outlines),
                                                      *([kept[face] for face in order] for kept in (domains, outlines)),
                                                      length(max(lengths[first], lengths[second]))), order[0], first, second)
                        except _REFUSALS as error:
                            refuse(error, ("face", first), ("face", second))

    contacts = _member_contacts(model, axes, domains, corners, outlines, boxes, lengths, traces, points, session, listing,
                                check, refuse)

    arrangements, loose = [], []
    options = {} if seam_policy == "baseline" else {"seam_policy": seam_policy}

    def arranged(face, domain, tolerance, area_tolerance):
        def step():
            return arrange_material(domain, traces[face], tolerance=tolerance, area_tolerance=area_tolerance,
                                    points=points[face], cancellation_check=lambda: (check() or False), **options)
        return step() if session is None else session.arrangement(
            domain, traces[face], points[face], tolerance, area_tolerance, seam_policy, check, step)

    for face, domain in domains.items():
        if not traces[face] and not points[face]:
            continue
        tolerance, area_tolerance = length(lengths[face]), area(lengths[face])
        try:
            arrangement = arranged(face, domain, tolerance, area_tolerance)
            if arrangement is not None:          # None: a session that only lists the steps
                arrangements.append(_normalise_cells(arrangement))
        except _REFUSALS as error:
            refuse(error, ("face", face))
            own = tuple(path for path in traces[face] if not _on_boundary(domain, path, tolerance))
            loose.append((face, own + tuple(extra.pop(face, ()))))
    loose.extend((face, tuple(paths)) for face, paths in extra.items() if paths)
    try:
        arrangements = _synchronize_boundary_events(arrangements, check, ())
    except _REFUSALS:
        pass
    if model.revision != revision or to_dict(model)["checksum"]["value"] != checksum:
        raise GeometryError("geometry changed during intersection planning")
    return IntersectionSurvey(model.model_id, revision, tuple(arrangements), tuple(loose), tuple(contacts),
                              tuple(face_contacts), tuple(refused.values()))


def _outline(model, face):
    """The edges and corners of a face: edge -> its vertices, vertex -> position."""
    face = model.faces[face]
    edges = {use.edge: (model.edges[use.edge].start, model.edges[use.edge].end) for loop in (face.loop, *face.holes) for use in loop}
    return edges, {vertex: tuple(model.vertex_position(vertex)) for ends in edges.values() for vertex in ends}


def _loop_corners(edges):
    """The corners of a loop of four edges in the order of :func:`~anygeometry.boundary_contacts.bilinear_boundary`."""
    ends = list(edges.values())
    return [next(iter(set(ends[k]) & set(ends[k - 1]))) for k in range(4)]


def _pair_model(model, pair, domains, outlines):
    """A model of two faces alone, and their handles. A callback may have edited the model since it was read, and roll
    back later: then the pair is refused."""
    from .closure import extract_model_closure
    from .material_arrangement import MaterialDomain
    handles = [model.handle("face", face) for face in pair]
    for face in pair:
        now = MaterialDomain.from_model(model, face)
        if (_outline(model, face) != outlines[face] or now.boundaries != domains[face].boundaries
                or _support_content(now.support) != _support_content(domains[face].support)):
            raise GeometryError("the model was changed while its crossings were calculated")
    copy = extract_model_closure(model, handles, include_structural_closure=False)
    return copy.working_model, [copy.source_to_work[handle] for handle in handles]


def _support_content(support):
    from .surfaces import Plane
    if isinstance(support, Plane):
        return tuple(tuple(map(float, item)) for item in (support.origin, support.u_vector, support.v_vector))
    return support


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


def _member_contacts(model, axes, domains, corners, outlines, boxes, lengths, traces, points, session, listing,
                     check, refuse):
    """The contacts of the beams at faces: the loop of ``plan_member_arrangements``, with its refusals taken one axis
    and one face at a time."""
    from .curved_intersections import edge_clear_of_face
    from .material_arrangement import ArrangementPath, ArrangementPoint
    from .member_arrangements import MemberPointContact, _axis_face_step, _member_parameters
    from .nurbs import NurbsSurface
    from .survey_crossings import warped_plate_hits
    from .tolerance import TolerancePolicy

    length, contacts = model.tolerance.effective_length, []
    order = [*domains, *corners]
    lows, highs = (np.array([boxes[face][side] for face in order]).reshape(-1, 3) for side in (0, 1))
    extents = [float(np.linalg.norm(hi - lo)) for lo, hi in zip(lows, highs)]
    sides = {face: {path.source_edge for loop in domain.boundaries for path in loop} for face, domain in domains.items()}

    # The planner asks another test about these, which can find an axis near that is outside the box.
    own_test = {face for face in domains if isinstance(model.faces[face].surface, NurbsSurface)}
    always = np.array([face in own_test for face in order], dtype=bool)

    def meet(edge, curve, owners, face, tolerance):
        if face in corners:
            if listing:
                return
            own = list(outlines[face][0])       # in the order of the loop, as the corners are
            for at, position in warped_plate_hits(corners[face], curve, tolerance, own.index(edge) if edge in own else None):
                contacts.append(MemberPointContact(face, position, _member_parameters(model, edge, at, owners), (edge,), tolerance))
            return
        domain = domains[face]
        if edge in sides[face]:
            return

        def step():
            return _axis_face_step(curve, domain, tolerance, check, None)
        hits, parts = step() if session is None else session.axis_face(curve, domain, tolerance, check, step)
        if hits is None:
            traces[face].extend([ArrangementPath(part, edge, (face,), False, owners) for part in parts])
            return
        found = [MemberPointContact(face, position, _member_parameters(model, edge, at, owners), (edge,), tolerance)
                 for at, position in hits]
        contacts.extend(found)
        points[face].extend([ArrangementPoint(contact.position, owners) for contact in found])

    for edge, (owners, curve, (lo, hi)) in axes.items():
        check()
        try:
            extent = np.linalg.norm(hi - lo)     # the planner's number types: a stored step is found by them
            near = range(len(order))
            if type(model.tolerance) is TolerancePolicy and order:       # it does not decrease with the extent
                wide = length(max(extent, *extents))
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
                if edge_clear_of_face(model, edge, face) if face in own_test else _apart((lo, hi), boxes[face], tolerance):
                    continue
                meet(edge, curve, owners, face, tolerance)
            except _REFUSALS as error:
                for member in owners:
                    refuse(error, ("member", member), ("face", face))
    return tuple(contacts)


def _on_boundary(domain, path, tolerance):
    from .arrangement_geometry import point_parameters
    return all(any(point_parameters(side.curve, position, tolerance=tolerance)
                   for loop in domain.boundaries for side in loop)
               for position in (path.curve.evaluate(at) for at in (.25, .5, .75)))
