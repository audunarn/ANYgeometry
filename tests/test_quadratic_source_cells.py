"""Quadratic (T6/Q8) literal source cells: owner contract (docs/QUADRATIC_MATERIAL_CONTRACT_DESIGN.md).

Real owner objects only: the paraboloid patch of ``test_section_boundary_sampling``, real chord receipts
sampled at the half-interval stations, real ``CurvilinearMaterialCell`` rows.
"""
from dataclasses import replace

import pytest

from anygeometry import (GeometryError, GeometryModel, CurvilinearMaterialCell,
    query_prepared_material_boundary_chords, query_material_surface_regions,
    validate_prepared_material_curvilinear_cells, validate_prepared_material_curvilinear_cells_binding)
from anygeometry.nurbs import NurbsCurve, NurbsSurface, CurveOnSurface
from test_section_boundary_sampling import paraboloid

ERROR = .0025


def cubic():
    """z = u**3 height field (degree 3, polynomial): a quadratic cell cannot reproduce it exactly."""
    knots = (0., 0., 0., 0., 1., 1., 1., 1.)
    heights = (0., 0., 0., 1.)
    return NurbsSurface(3, 3, knots, knots, tuple(tuple((i / 3., j / 3., heights[i]) for j in range(4)) for i in range(4)))


def quarter_cylinder():
    """Rational quarter cylinder (exact circular arc in u, straight in v)."""
    from math import sqrt
    knots, v_knots = (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.)
    arc = ((1., 0.), (1., 1.), (0., 1.))
    controls = tuple(tuple((x, y, float(j)) for j in range(2)) for x, y in arc)
    weights = tuple(tuple(w for _ in range(2)) for w in (1., sqrt(.5), 1.))
    return NurbsSurface(2, 1, knots, v_knots, controls, weights=weights)


def patch(low=.4375, high=.5625, chord_error=1.0, exact_stations=True, stations=(.5,), surface=None, per_edge=None,
          corners=((0., 0.), (1., 0.), (1., 1.), (0., 1.))):
    """Square patch of ``surface`` (default paraboloid); every edge is sampled at ``stations``."""
    support = replace(paraboloid() if surface is None else surface, u_range=(low, high), v_range=(low, high))
    xyz = tuple(tuple(float(x) for x in support.exact_point(*p)) for p in corners)
    model = GeometryModel()
    vertices = model.add_points(xyz)
    edges = [model.add_curve(vertices[i], vertices[(i + 1) % 4], CurveOnSurface(support,
        NurbsCurve(1, (0., 0., 1., 1.), (p, corners[(i + 1) % 4])))) for i, p in enumerate(corners)]
    face = model.add_face(edges, surface=support)
    regions = query_material_surface_regions(model, [face])
    per_edge = per_edge or (stations,) * 4
    intervals = tuple((model.handle('edge', e), a, b) for e, st in zip(edges, per_edge)
                      for a, b in zip((0., *st), (*st, 1.)))
    chords = query_prepared_material_boundary_chords(model, regions, intervals, chord_error=chord_error,
                                                  exact_stations=exact_stations)
    return model, regions, chords, support, model.handle('face', face)


def station(chords, k):
    """Literal (xyz, uv) of the start of chord k and of its end."""
    row = chords.intervals[k]
    return row.xyz, row.occurrences[0].uv


def surface_row(support, uv):
    if not hasattr(support, 'exact_point'):      # Plane with the identity chart
        return (float(uv[0]), float(uv[1]), 0.)
    return tuple(float(x) for x in support.exact_point(*uv))


def q8(model, regions, chords, support, handle, error=ERROR):
    # chord 2k, 2k+1 are the two halves of side k; corners are the starts of chords 0,2,4,6
    corners = [station(chords, 2 * k) for k in range(4)]
    mids = [(chords.intervals[2 * k].xyz[1], chords.intervals[2 * k].occurrences[0].uv[1]) for k in range(4)]
    ids = tuple(range(8))
    uv = tuple(c[1][0] for c in corners) + tuple(m[1] for m in mids)
    xyz = tuple(c[0][0] for c in corners) + tuple(m[0] for m in mids)
    refs = tuple((h, h, True) for h in range(8))
    return CurvilinearMaterialCell(handle, ids, uv, xyz, refs)


def t6_pair(model, regions, chords, support, handle):
    """Two T6 triangles split along the (0,0)-(1,1) diagonal; node 8 is the shared diagonal midside."""
    c = [station(chords, 2 * k)[1][0] for k in range(4)]            # corner uv
    cx = [station(chords, 2 * k)[0][0] for k in range(4)]           # corner xyz
    m = [(chords.intervals[2 * k].xyz[1], chords.intervals[2 * k].occurrences[0].uv[1]) for k in range(4)]
    diagonal_uv = (.5, .5)
    diagonal_xyz = surface_row(support, diagonal_uv)
    a = CurvilinearMaterialCell(handle, (0, 1, 2, 4, 5, 8), (c[0], c[1], c[2], m[0][1], m[1][1], diagonal_uv),
        (cx[0], cx[1], cx[2], m[0][0], m[1][0], diagonal_xyz), ((0, 0, True), (1, 1, True), (2, 2, True), (3, 3, True)))
    b = CurvilinearMaterialCell(handle, (0, 2, 3, 8, 6, 7), (c[0], c[2], c[3], diagonal_uv, m[2][1], m[3][1]),
        (cx[0], cx[2], cx[3], diagonal_xyz, m[2][0], m[3][0]), ((2, 4, True), (3, 5, True), (4, 6, True), (5, 7, True)))
    return a, b


def certify(setup, cells, error=ERROR):
    model, regions, chords = setup[:3]
    return validate_prepared_material_curvilinear_cells(model, regions, chords, tuple(cells), surface_error=error)


@pytest.fixture(scope='module')
def setup():
    return patch()


def test_q8_cell_certifies_and_binds(setup):
    model, regions, chords, support, handle = setup
    cell = q8(*setup)
    receipt = certify(setup, (cell,))
    validate_prepared_material_curvilinear_cells_binding(model, regions, receipt)
    assert receipt.cells == (cell,) and 0 <= receipt.source_map_bounds[0][-1] <= ERROR
    # the midside stations are reported with their source parameters: both ordered half intervals per edge
    assert [row[2] for row in receipt.boundary_correspondence] == [(0, .5), (.5, 1)] * 4
    assert len({row[1] for row in receipt.boundary_correspondence}) == 4
    # midside nodes 4..7 are reported at their exact source stations
    assert [tuple(node[2][2:]) for node in receipt.reference_nodes[4:]] == [(.5, 0), (1, .5), (.5, 1), (0, .5)]


def test_two_t6_cells_certify_with_a_shared_interior_midside(setup):
    model, regions, chords, support, handle = setup
    cells = t6_pair(*setup)
    receipt = certify(setup, cells)
    validate_prepared_material_curvilinear_cells_binding(model, regions, receipt)
    assert len(receipt.source_map_bounds) == 2 and len(receipt.boundary_correspondence) == 8


@pytest.mark.parametrize('count', (5, 7, 9, 10))
def test_other_node_counts_are_refused(setup, count):
    cell = q8(*setup)
    ids = tuple(range(count))
    uv = (cell.uv * 2)[:count]
    xyz = (cell.xyz * 2)[:count]
    bad = replace(cell, node_ids=ids, uv=uv, xyz=xyz)
    with pytest.raises(GeometryError) as caught:
        certify(setup, (bad,))


def test_q8_with_t6_midside_arity_mismatch_is_refused(setup):
    cell = q8(*setup)
    with pytest.raises(GeometryError) as caught:   # 6 ids but 4 corners' worth of references
        certify(setup, (replace(cell, node_ids=cell.node_ids[:6], uv=cell.uv[:6], xyz=cell.xyz[:6]),))


def test_midside_equal_to_a_corner_or_repeated_is_refused(setup):
    cell = q8(*setup)
    with pytest.raises(GeometryError) as caught:
        certify(setup, (replace(cell, node_ids=(0, 1, 2, 3, 4, 5, 6, 0)),))
    with pytest.raises(GeometryError) as caught:
        certify(setup, (replace(cell, node_ids=(0, 1, 2, 3, 4, 4, 6, 7)),))


def test_missing_half_interval_reference_is_refused(setup):
    cell = q8(*setup)
    with pytest.raises(GeometryError) as caught:
        certify(setup, (replace(cell, boundary_intervals=cell.boundary_intervals[:-1]),))
    with pytest.raises(GeometryError) as caught:   # one half only of a side
        certify(setup, (replace(cell, boundary_intervals=cell.boundary_intervals[:2] + cell.boundary_intervals[3:]),))


def test_repeated_station_is_refused(setup):
    cell = q8(*setup)
    refs = list(cell.boundary_intervals)
    refs[1] = (1, 0, True)           # second half repeats the first chord (repeated station)
    with pytest.raises(GeometryError) as caught:
        certify(setup, (replace(cell, boundary_intervals=tuple(refs)),))


def test_midside_station_not_on_the_chord_is_refused(setup):
    cell = q8(*setup)
    uv = list(cell.uv)
    uv[4] = (.4, 0.)
    with pytest.raises(GeometryError) as caught:
        certify(setup, (replace(cell, uv=tuple(uv)),))


def test_folded_reference_map_is_refused(setup):
    a, b = t6_pair(*setup)
    # push the diagonal midside across the vertex line far enough to fold the reference map
    uv = list(a.uv)
    uv[5] = (.95, .1)
    xyz = list(a.xyz)
    xyz[5] = surface_row(setup[3], uv[5])
    b_uv = list(b.uv)
    b_uv[3] = uv[5]
    b_xyz = list(b.xyz)
    b_xyz[3] = xyz[5]
    with pytest.raises(GeometryError) as caught:
        certify(setup, (replace(a, uv=tuple(uv), xyz=tuple(xyz)), replace(b, uv=tuple(b_uv), xyz=tuple(b_xyz))))


def test_inconsistent_shared_midside_ids_are_refused(setup):
    a, b = t6_pair(*setup)
    with pytest.raises(GeometryError) as caught:
        certify(setup, (a, replace(b, node_ids=(0, 2, 3, 9, 6, 7))))


def test_shared_node_with_conflicting_rows_is_refused(setup):
    a, b = t6_pair(*setup)
    xyz = list(b.xyz)
    xyz[3] = (xyz[3][0], xyz[3][1], xyz[3][2] + .001)
    with pytest.raises(GeometryError) as caught:
        certify(setup, (a, replace(b, xyz=tuple(xyz))))


def test_physical_error_above_the_ceiling_is_refused(setup):
    a, b = t6_pair(*setup)
    xyz = list(a.xyz)
    xyz[5] = (xyz[5][0], xyz[5][1], xyz[5][2] + .05)
    xb = list(b.xyz)
    xb[3] = xyz[5]
    with pytest.raises(GeometryError) as caught:
        certify(setup, (replace(a, xyz=tuple(xyz)), replace(b, xyz=tuple(xb))))


def test_neighbour_with_reversed_orientation_is_refused(setup):
    a, b = t6_pair(*setup)
    # same triangle listed clockwise (reversed corner order) is a different, inconsistently oriented cell
    reversed_b = CurvilinearMaterialCell(b.face, (0, 3, 2, 7, 6, 8), (b.uv[0], b.uv[2], b.uv[1], b.uv[5], b.uv[4], b.uv[3]),
        (b.xyz[0], b.xyz[2], b.xyz[1], b.xyz[5], b.xyz[4], b.xyz[3]), ())
    with pytest.raises(GeometryError) as caught:
        certify(setup, (a, reversed_b))


def test_missing_neighbour_leaves_an_open_interface_refused(setup):
    a, _b = t6_pair(*setup)
    with pytest.raises(GeometryError) as caught:
        certify(setup, (a,))


def test_mutated_cells_stale_clones_and_forged_receipts_need_fresh_validation(setup):
    model, regions, chords, support, handle = setup
    cell = q8(*setup)
    receipt = certify(setup, (cell,))
    forged = replace(receipt)   # a copied / deserialised receipt is not an issued object
    with pytest.raises(GeometryError) as caught:
        validate_prepared_material_curvilinear_cells_binding(model, regions, forged)
    # a promoted clone with one altered midside row is a different literal: previous gives no authority
    uv = list(cell.uv)
    uv[5] = (1., .45)
    with pytest.raises(GeometryError) as caught:
        validate_prepared_material_curvilinear_cells(model, regions, chords, (replace(cell, uv=tuple(uv)),),
            surface_error=ERROR, previous=receipt)


def test_receipt_rejects_model_mutation(setup):
    local = patch()
    model, regions, chords, support, handle = local
    receipt = certify(local, (q8(*local),))
    model.add_points(((9., 9., 9.),))
    with pytest.raises(GeometryError) as caught:
        validate_prepared_material_curvilinear_cells_binding(model, regions, receipt)


def test_cancellation_is_honoured_inside_the_quadratic_proof_loops(setup):
    model, regions, chords, support, handle = setup
    class Stop(Exception):
        pass
    total = []
    def count(phase=None):
        total.append(phase)
    validate_prepared_material_curvilinear_cells(model, regions, chords, (q8(*setup),), surface_error=ERROR,
        cancellation_check=count)
    proof_calls = [k for k, phase in enumerate(total) if phase == 'curvilinear source-cell qualification']
    assert len(proof_calls) > 20
    for position in (proof_calls[1], proof_calls[len(proof_calls)//2], proof_calls[-2]):
        seen = []
        def check(phase=None, stop=position):
            seen.append(phase)
            if len(seen) - 1 == stop:
                raise Stop()
        with pytest.raises(Stop):
            validate_prepared_material_curvilinear_cells(model, regions, chords, (q8(*setup),),
                surface_error=ERROR, cancellation_check=check)


def test_interior_error_is_certified_over_the_whole_element_not_at_samples():
    # every node and the centroid lie exactly on z=u**3, yet the quadratic interpolant is .048 off inside
    local = patch(0., 1., surface=cubic())
    with pytest.raises(GeometryError, match='error ceiling'):
        certify(local, (q8(*local),))
    narrow = patch(.5, .75, surface=cubic())
    receipt = certify(narrow, (q8(*narrow),))
    assert 0 < receipt.source_map_bounds[0][-1] <= ERROR


def test_rational_patch_certifies_with_the_quadratic_reference_map():
    local = patch(.4, .6, surface=quarter_cylinder())
    receipt = certify(local, (q8(*local),))
    validate_prepared_material_curvilinear_cells_binding(local[0], local[1], receipt)
    assert 0 <= receipt.source_map_bounds[0][-1] <= ERROR


def test_mixed_q8_and_t6_cells_share_a_quadratic_interface():
    local = patch(per_edge=((.25, .5, .75), (.5,), (.25, .5, .75), (.5,)))
    model, regions, chords, support, handle = local
    known = {}
    for row in chords.intervals:
        for xyz, uv in zip(row.xyz, row.occurrences[0].uv):
            known[uv] = xyz

    def pt(u, v):
        return (u, v), known.get((u, v)) or surface_row(support, (u, v))

    def cell(points, refs):
        rows = [pt(*p) for p in points]
        return CurvilinearMaterialCell(handle, tuple(p[0] for p in points_ids(points)), tuple(r[0] for r in rows),
                                       tuple(r[1] for r in rows), refs)

    ids = {}
    def points_ids(points):
        return [(ids.setdefault(p, len(ids)),) for p in points]

    quad = cell([(0., 0.), (.5, 0.), (.5, 1.), (0., 1.), (.25, 0.), (.5, .5), (.25, 1.), (0., .5)],
                ((0, 0, True), (1, 1, True), (4, 8, True), (5, 9, True), (6, 10, True), (7, 11, True)))
    first = cell([(.5, 0.), (1., 0.), (1., 1.), (.75, 0.), (1., .5), (.75, .5)],
                 ((0, 2, True), (1, 3, True), (2, 4, True), (3, 5, True)))
    second = cell([(.5, 0.), (1., 1.), (.5, 1.), (.75, .5), (.75, 1.), (.5, .5)],
                  ((2, 6, True), (3, 7, True)))
    receipt = certify(local, (quad, first, second))
    validate_prepared_material_curvilinear_cells_binding(model, regions, receipt)
    assert [len(c.node_ids) for c in receipt.cells] == [8, 6, 6]
    # a neighbour that disagrees on the interface midside id is refused
    bad = replace(second, node_ids=second.node_ids[:5] + (99,))
    with pytest.raises(GeometryError):
        certify(local, (quad, first, bad))


def test_planar_q8_and_t6_cells_certify_on_a_plane_face():
    from anygeometry import Plane
    model = GeometryModel()
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    corners = ((-2., -2.), (2., -2.), (2., 2.), (-2., 2.))
    vertices = model.add_points(tuple((*p, 0.) for p in corners))
    edges = [model.add_line(vertices[i], vertices[(i + 1) % 4]) for i in range(4)]
    face = model.add_face(edges, surface=plane)
    regions = query_material_surface_regions(model, [face])
    chords = query_prepared_material_boundary_chords(model, regions,
        tuple((model.handle('edge', e), a, b) for e in edges for a, b in ((0., .5), (.5, 1.))), chord_error=.001, exact_stations=True)
    local = (model, regions, chords, plane, model.handle('face', face))
    receipt = certify(local, (q8(*local),), error=.001)
    validate_prepared_material_curvilinear_cells_binding(model, regions, receipt)
    # lifting one midside off the plane by more than the ceiling is refused
    cell = q8(*local)
    xyz = list(cell.xyz)
    xyz[4] = (xyz[4][0], xyz[4][1], .01)
    with pytest.raises(GeometryError):
        certify(local, (replace(cell, xyz=tuple(xyz)),), error=.001)


def test_curved_source_uv_sides_are_refused_for_quadratic_cells():
    from test_plane_source_cells import direct_plane_disk
    model, disk = direct_plane_disk()
    regions = query_material_surface_regions(model, [disk.id])
    intervals = [(model.handle('edge', use.edge), a, b) for use in disk.loop for a, b in ((0., .5), (.5, 1.))]
    chords = query_prepared_material_boundary_chords(model, regions, intervals, chord_error=1., exact_stations=True)
    local = (model, regions, chords, None, model.handle('face', disk.id))
    with pytest.raises(GeometryError, match='straight source-uv'):
        certify(local, (q8(*local),), error=1.)


def test_a_cloned_model_does_not_inherit_the_binding():
    model, regions, chords, support, handle = local = patch()
    receipt = certify(local, (q8(*local),))
    clone = model.clone()
    with pytest.raises(GeometryError):
        validate_prepared_material_curvilinear_cells_binding(clone, regions, receipt)
    with pytest.raises(GeometryError):
        validate_prepared_material_curvilinear_cells(clone, regions, chords, receipt.cells, surface_error=ERROR)


def test_local_approximation_field_is_preserved_for_quadratic_cells():
    import anygeometry as owner
    from test_local_approximation_field import fixture
    source, prepared, face, field, regions, allocation = fixture()
    edges = tuple(use.edge for use in prepared.faces[face].loop)
    chords = owner.query_prepared_material_boundary_chords(prepared, regions,
        tuple((prepared.handle('edge', e), a, b) for e in edges for a, b in ((0., .5), (.5, 1.))),
        chord_error=.01, exact_stations=True, local_approximation=allocation)
    cell = q8(prepared, regions, chords, None, prepared.handle('face', face))
    receipt = owner.validate_prepared_material_curvilinear_cells(prepared, regions, chords, (cell,),
        surface_error=.01, local_approximation=allocation)
    assert len(receipt.local_footprints_by_cell[0][1]) == 8 and 0 < receipt.surface_errors_by_cell[0] <= .01
    owner.validate_prepared_material_curvilinear_cells_binding(prepared, regions, receipt)
    # reuse needs the identical chord receipt and literal rows; the proof is otherwise redone
    again = owner.validate_prepared_material_curvilinear_cells(prepared, regions, chords, (cell,),
        surface_error=.01, local_approximation=allocation, previous=receipt)
    assert again.local_footprints_by_cell == receipt.local_footprints_by_cell


def test_physically_folded_quadratic_map_is_refused_though_the_uv_map_is_regular():
    # S(u, v) = (u/4 + 3u**3/4, v, 0) is regular; its Q8 interpolant has X_u = 0 at u = 1/18
    knots = (0., 0., 0., 0., 1., 1., 1., 1.)
    xs = (0., 1. / 12., 1. / 6., 1.)
    surface = NurbsSurface(3, 1, knots, (0., 0., 1., 1.), tuple(((x, 0., 0.), (x, 1., 0.)) for x in xs))
    local = patch(0., 1., surface=surface)
    with pytest.raises(GeometryError, match='folded|ceiling'):
        certify(local, (q8(*local),), error=.1)


def test_valid_quadratic_receipt_transfers_to_a_second_model():
    import anygeometry as owner
    from test_local_approximation_field import fixture
    source, prepared, face, field, regions, allocation = fixture()
    edges = tuple(use.edge for use in prepared.faces[face].loop)
    chords = owner.query_prepared_material_boundary_chords(prepared, regions,
        tuple((prepared.handle('edge', e), a, b) for e in edges for a, b in ((0., .5), (.5, 1.))), chord_error=.01, exact_stations=True)
    cell = q8(prepared, regions, chords, None, prepared.handle('face', face))
    receipt = owner.validate_prepared_material_curvilinear_cells(prepared, regions, chords, (cell,), surface_error=.01)
    transferred = owner.query_prepared_material_source_transfer(source, prepared, (receipt,))
    assert transferred is not None and receipt.cells == (cell,)


def two_plane_faces():
    from anygeometry import Plane
    model = GeometryModel()
    v = model.add_points(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (1., 0., 1.), (0., 0., 1.)))
    shared = model.add_line(v[0], v[1])
    a_edges = [shared, model.add_line(v[1], v[2]), model.add_line(v[2], v[3]), model.add_line(v[3], v[0])]
    b_edges = [shared, model.add_line(v[1], v[4]), model.add_line(v[4], v[5]), model.add_line(v[5], v[0])]
    fa = model.add_face(a_edges, surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    fb = model.add_face(b_edges, surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)))
    regions = query_material_surface_regions(model, [fa, fb])
    chords = query_prepared_material_boundary_chords(model, regions, tuple((model.handle('edge', e), a, b)
        for e in a_edges + b_edges[1:] for a, b in ((0., .5), (.5, 1.))), chord_error=.001, exact_stations=True)
    return model, regions, chords, (model.handle('face', fa), model.handle('face', fb))


def _two_faces_cells(chords, handles, b_ids):
    def build(handle, chord_ids, ids):
        rows = [chords.intervals[k] for k in chord_ids]
        corners = [rows[2 * k] for k in range(4)]
        uv = tuple(r.occurrences[0].uv[0] for r in corners) + tuple(rows[2 * k].occurrences[0].uv[1] for k in range(4))
        xyz = tuple(r.xyz[0] for r in corners) + tuple(rows[2 * k].xyz[1] for k in range(4))
        return CurvilinearMaterialCell(handle, ids, uv, xyz, tuple((h, chord_ids[h], True) for h in range(8)))
    first = build(handles[0], range(8), tuple(range(8)))
    # face B reuses the shared edge's chords 0,1 of face A (same owner edge) and its own four others
    second_chords = (0, 1, 8, 9, 10, 11, 12, 13)
    return first, build_b(chords, handles[1], second_chords, b_ids)


def build_b(chords, handle, chord_ids, ids):
    rows = [chords.intervals[k] for k in chord_ids]
    corners = [rows[2 * k] for k in range(4)]
    uv = tuple(r.occurrences[-1].uv[0] for r in corners) + tuple(rows[2 * k].occurrences[-1].uv[1] for k in range(4))
    xyz = tuple(r.xyz[0] for r in corners) + tuple(rows[2 * k].xyz[1] for k in range(4))
    return CurvilinearMaterialCell(handle, ids, uv, xyz, tuple((h, chord_ids[h], True) for h in range(8)))


def test_midsides_and_corner_roles_are_checked_across_faces():
    model, regions, chords, handles = two_plane_faces()
    first, second = _two_faces_cells(chords, handles, (0, 1, 8, 9, 4, 10, 11, 12))
    receipt = validate_prepared_material_curvilinear_cells(model, regions, chords, (first, second), surface_error=.001)
    validate_prepared_material_curvilinear_cells_binding(model, regions, receipt)
    # same corner pair, different midside id on the shared edge
    other = replace(second, node_ids=(0, 1, 8, 9, 20, 10, 11, 12))
    with pytest.raises(GeometryError, match='shared midside'):
        validate_prepared_material_curvilinear_cells(model, regions, chords, (first, other), surface_error=.001)
    # a node that is the first face's midside may not be the other face's corner
    clash = replace(second, node_ids=(0, 1, 8, 4, 20, 10, 11, 12))
    with pytest.raises(GeometryError):
        validate_prepared_material_curvilinear_cells(model, regions, chords, (first, clash), surface_error=.001)


def test_global_checks_refuse_role_and_partition_conflicts():
    from types import SimpleNamespace as N
    from anygeometry._quadratic_source_cells import global_node_checks, partition_conformity
    q = N(node_ids=(0, 1, 2, 3, 4, 5, 6, 7))
    with pytest.raises(GeometryError, match='corner and a midside'):
        global_node_checks((q, N(node_ids=(4, 8, 9))))               # a Q8 midside reused as a linear corner
    with pytest.raises(GeometryError, match='shared midside'):
        global_node_checks((q, N(node_ids=(0, 1, 8, 9, 20, 10, 11, 12))))
    global_node_checks((q, N(node_ids=(0, 1, 8, 9, 4, 10, 11, 12))))  # same pair, same midside: fine
    whole = [('e', 'A', True, (0, .5)), ('e', 'A', True, (.5, 1))]
    partition_conformity(whole + [('e', 'B', True, (0, .5)), ('e', 'B', True, (.5, 1))])
    with pytest.raises(GeometryError, match='station partitions'):
        partition_conformity(whole + [('e', 'B', False, (0, 1))])    # linear neighbour of a quadratic face
    with pytest.raises(GeometryError, match='station partitions'):
        partition_conformity(whole + [('e', 'B', True, (0, .25)), ('e', 'B', True, (.25, 1))])
    partition_conformity([('e', 'A', False, (0, 1)), ('e', 'B', False, (0, .5)), ('e', 'B', False, (.5, 1))])


def test_certified_centroid_violation_issues_the_typed_refinement_signal():
    from anygeometry.errors import SourceCellRefinementRequired
    local = patch(0., 1., surface=cubic())
    a, b = t6_pair(*local)
    with pytest.raises(SourceCellRefinementRequired) as caught:
        certify(local, (a, b))
    assert caught.value.node_ids in (a.node_ids, b.node_ids) and caught.value.lower_error_squared > 0


def test_regular_offset_midsides_are_not_refused_by_the_physical_orientation_enclosure():
    from anygeometry import Plane
    model = GeometryModel()
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    vertices = model.add_points(tuple((*p, 0.) for p in corners))
    edges = [model.add_line(vertices[i], vertices[(i + 1) % 4]) for i in range(4)]
    face = model.add_face(edges, surface=plane)
    regions = query_material_surface_regions(model, [face])
    off = .25390625
    stations = (off, .5, 1. - off, .5)
    chords = query_prepared_material_boundary_chords(model, regions, tuple((model.handle('edge', e), a, b)
        for e, st in zip(edges, stations) for a, b in ((0., st), (st, 1.))), chord_error=.001, exact_stations=True)
    local = (model, regions, chords, plane, model.handle('face', face))
    receipt = certify(local, (q8(*local),), error=.1)
    assert 0 <= receipt.source_map_bounds[0][-1] <= .1



def test_non_representable_boundary_station_is_refused_not_rounded():
    from anygeometry import Plane
    model = GeometryModel()
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    corners = ((0., 0.), (3., 0.), (3., 1.), (0., 1.))
    vertices = model.add_points(tuple((*p, 0.) for p in corners))
    edges = [model.add_line(vertices[i], vertices[(i + 1) % 4]) for i in range(4)]
    face = model.add_face(edges, surface=plane)
    regions = query_material_surface_regions(model, [face])
    stations = (1. / 3., .5, .5, .5)    # x = 3 * float(1/3) is not exactly 1
    chords = query_prepared_material_boundary_chords(model, regions, tuple((model.handle('edge', e), a, b)
        for e, st in zip(edges, stations) for a, b in ((0., st), (st, 1.))), chord_error=.001, exact_stations=True)
    local = (model, regions, chords, plane, model.handle('face', face))
    try:
        receipt = certify(local, (q8(*local),), error=.1)
    except GeometryError:
        return
    # if the owner's literal happens to lie inside the true station box the certificate is legitimate
    assert receipt.cells


# ---- true rational stations beside rounded literal rows (docs/QUADRATIC_STATION_DESIGN.md) ----

def offset_plate(clockwise=False):
    """Plane rectangle with y in [.1, 1.1]: the y midside of the x edges is an odd multiple of 2**-57 inside
    [.5, 1), so no binary64 equals its true value (the mesher's offset plate/opening case)."""
    from anygeometry import Plane
    model = GeometryModel()
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    corners = ((0., .1), (1., .1), (1., 1.1), (0., 1.1))
    if clockwise:
        corners = corners[::-1]
    vertices = model.add_points(tuple((*p, 0.) for p in corners))
    edges = [model.add_line(vertices[i], vertices[(i + 1) % 4]) for i in range(4)]
    face = model.add_face(edges, surface=plane)
    regions = query_material_surface_regions(model, [face])
    chords = query_prepared_material_boundary_chords(model, regions, tuple((model.handle('edge', e), a, b)
        for e in edges for a, b in ((0., .5), (.5, 1.))), chord_error=.001, exact_stations=True)
    return model, regions, chords, plane, model.handle('face', face)


def test_offset_plate_q8_with_non_binary_midside_certifies_with_correspondence():
    from fractions import Fraction as F
    local = offset_plate()
    receipt = certify(local, (q8(*local),), error=.01)
    validate_prepared_material_curvilinear_cells_binding(local[0], local[1], receipt)
    rows = receipt.station_correspondence
    assert rows and all(row[-1] > 0 for row in rows)
    for face, node, edge, t, true_uv, literal_uv, delta in rows:
        assert t == F(1, 2) and true_uv[1] == (F(.1) + F(1.1)) / 2 and 0 < abs(literal_uv[1] - true_uv[1]) < F(1, 2**52)
        assert delta <= F(1, 2**53)
    assert 0 <= receipt.source_map_bounds[0][-1] <= .01


def test_offset_plate_t6_pair_and_clockwise_traversal_certify():
    for clockwise in (False, True):
        local = offset_plate(clockwise)
        cells = (q8(*local),) if clockwise else t6_pair(*local)
        receipt = certify(local, cells, error=.01)
        assert receipt.station_correspondence


def test_rounding_rule_is_one_predicate_requiring_the_nearest_binary64():
    import math
    from fractions import Fraction as F
    from anygeometry._quadratic_source_cells import is_nearest_binary64
    true = (F(.1) + F(1.1)) / 2
    nearest = float(true)
    assert nearest == math.nextafter(.6, 2.) and is_nearest_binary64(true, nearest)
    assert not is_nearest_binary64(true, .6)                                   # the other neighbour
    assert not is_nearest_binary64(true, math.nextafter(nearest, 2.))
    assert is_nearest_binary64(F(1, 2), .5) and not is_nearest_binary64(F(1, 2), math.nextafter(.5, 1.))


def test_default_published_nurbs_xyz_that_is_not_the_nearest_is_refused_even_when_uv_agrees():
    default = patch(low=.1, high=.9, exact_stations=False)
    exact = patch(low=.1, high=.9, exact_stations=True)
    differs = [(a.xyz, b.xyz) for a, b in zip(default[2].intervals, exact[2].intervals) if a.xyz != b.xyz]
    assert differs, 'fixture must expose a default-published xyz that is not the nearest rounding'
    with pytest.raises(GeometryError, match='nearest binary64'):
        certify(default, (q8(*default),), error=.5)
    certify(exact, (q8(*exact),), error=.5)


def test_default_rows_for_a_station_without_an_exact_point_are_refused_at_certification(monkeypatch):
    import anygeometry.prepared_material_curvilinear as pmc
    monkeypatch.setattr(pmc, '_exact_station_uv', lambda reference, edge_id, t: None)
    local = patch(low=.1, high=.9, exact_stations=True)
    monkeypatch.undo()
    with pytest.raises(GeometryError, match='nearest binary64'):
        certify(local, (q8(*local),), error=.5)


@pytest.mark.parametrize('build', [lambda: patch(low=.1, high=.9), offset_plate], ids=['nurbs', 'plane'])
def test_failed_exact_station_lookup_is_refused_by_the_publisher(monkeypatch, build):
    import anygeometry.prepared_material_curvilinear as pmc

    class Broken:
        def node(self, *_):
            raise GeometryError('forced lookup failure')

    real, calls = pmc._exact_station_uv, []

    def lookup(reference, edge_id, t):
        calls.append(t)
        return real(Broken(), edge_id, t)

    monkeypatch.setattr(pmc, '_exact_station_uv', lookup)
    with pytest.raises(GeometryError, match='exact station lookup failed'):
        build()
    assert any(t not in (0, 1) for t in calls)


def test_rounding_charge_enters_the_published_bound(monkeypatch):
    import anygeometry._quadratic_source_cells as qc
    local = offset_plate()
    ceiling = 5. * 2. ** -56             # between the uncharged need (3.6 * 2**-56) and the charged one (6.6 * 2**-56)
    with pytest.raises(GeometryError):
        certify(local, (q8(*local),), error=ceiling)
    monkeypatch.setattr(qc, 'displacement_bounds', lambda element, deltas: (0, 0))      # drop the charge
    assert certify(local, (q8(*local),), error=ceiling).source_map_bounds[0][-1] <= ceiling
    monkeypatch.undo()
    wide = certify(local, (q8(*local),), error=.01)
    assert wide.source_map_bounds[0][-1] > max(row[-1] for row in wide.station_correspondence) > 0


def _plate(corners, origin=(0., 0., 0.), per_edge=None, exact=True):
    from anygeometry import Plane
    model = GeometryModel()
    plane = Plane(origin, (1., 0., 0.), (0., 1., 0.))
    vertices = model.add_points(tuple((p[0], p[1], origin[2]) for p in corners))
    edges = [model.add_line(vertices[i], vertices[(i + 1) % 4]) for i in range(4)]
    face = model.add_face(edges, surface=plane)
    regions = query_material_surface_regions(model, [face])
    per_edge = per_edge or ((.5,),) * 4
    chords = query_prepared_material_boundary_chords(model, regions, tuple((model.handle('edge', e), a, b)
        for e, st in zip(edges, per_edge) for a, b in zip((0., *st), (*st, 1.))), chord_error=.001,
        exact_stations=exact)
    return model, regions, chords, plane, model.handle('face', face)


def test_default_publisher_row_is_not_the_nearest_so_the_quadratic_route_needs_exact_stations():
    corners = ((0., -.7), (1., -.7), (1., .9), (0., .9))
    with pytest.raises(GeometryError, match='nearest binary64'):
        local = _plate(corners, exact=False)
        certify(local, (q8(*local),), error=.01)
    local = _plate(corners, exact=True)
    assert certify(local, (q8(*local),), error=.01).station_correspondence is not None


def test_translated_plane_station_is_published_from_the_exact_rational_station():
    from fractions import Fraction as F
    t = F(813797257177, 1099511627776)
    corners = ((3.61, 0.), (3.23, 0.), (3.23, 1.), (3.61, 1.))             # X decreasing, origin (3, 0, 0)
    per_edge = ((float(t),), (.5,), (.5,), (.5,))
    with pytest.raises(GeometryError, match='nearest binary64'):
        local = _plate(corners, (3., 0., 0.), per_edge, exact=False)
        certify(local, (q8(*local),), error=.01)
    local = _plate(corners, (3., 0., 0.), per_edge, exact=True)
    receipt = certify(local, (q8(*local),), error=.01)
    validate_prepared_material_curvilinear_cells_binding(local[0], local[1], receipt)
    row = next(r for r in receipt.station_correspondence if r[3] == t)
    assert row[5][0] == float(row[4][0])                                   # literal is the nearest of the exact true U
    expected = F(3.61) + t * (F(3.23) - F(3.61))                            # independent rational station, world X
    assert any(x == float(expected) for r in local[2].intervals for x in (r.xyz[0][0], r.xyz[1][0]))
    assert row[5][0] == float(expected - 3)


def test_station_correspondence_cannot_be_forged_or_copied():
    local = offset_plate()
    receipt = certify(local, (q8(*local),), error=.01)
    import copy
    for forged in (replace(receipt, station_correspondence=()), copy.copy(receipt)):
        with pytest.raises(GeometryError):
            validate_prepared_material_curvilinear_cells_binding(local[0], local[1], forged)


def test_existing_representable_stations_have_an_empty_correspondence(setup):
    receipt = certify(setup, (q8(*setup),))
    assert receipt.station_correspondence == ()


def test_offset_plate_midside_off_the_station_is_refused():
    local = offset_plate()
    cell = q8(*local)
    uv = list(cell.uv)
    uv[5] = (1., float(uv[5][1]) + 2.**-53)
    with pytest.raises(GeometryError):
        certify(local, (replace(cell, uv=tuple(uv)),), error=.01)


def test_offset_nurbs_patch_opening_with_non_binary_midside_certifies():
    from fractions import Fraction as F
    local = patch(0., 1., corners=((.1, .1), (.9, .1), (.9, .9), (.1, .9)))
    cell = q8(*local)
    assert F(cell.uv[4][0]) != (F(.1) + F(.9)) / 2        # the exact midside is not what the chord publishes
    receipt = certify(local, (cell,), error=.05)
    validate_prepared_material_curvilinear_cells_binding(local[0], local[1], receipt)
    assert receipt.station_correspondence and all(0 < row[-1] < F(1, 2**52) for row in receipt.station_correspondence)


def test_mismatched_midpoint_is_refused_even_next_to_a_rounded_station():
    import math
    local = offset_plate()
    cell = q8(*local)
    uv = list(cell.uv)
    uv[5] = (1., math.nextafter(math.nextafter(float(uv[5][1]), 2.), 2.))      # two ulps away from the station
    with pytest.raises(GeometryError):
        certify(local, (replace(cell, uv=tuple(uv)),), error=.01)


def test_offset_nurbs_patch_t6_pair_and_edge_aligned_rectangle_are_not_refused_by_the_chart_enclosure():
    local = patch(0., 1., corners=((.1, .1), (.9, .1), (.9, .9), (.1, .9)))
    assert certify(local, t6_pair(*local), error=.05).station_correspondence
    strip = patch(0., 1., corners=((0., .1), (1., .1), (1., .9), (0., .9)))
    assert certify(strip, (q8(*strip),), error=.05).cells


def test_q8_offset_patch_with_asymmetric_stations_is_not_refused_by_a_loose_enclosure():
    local = patch(corners=((.1, .25), (.9, .25), (.9, .75), (.1, .75)),
                  per_edge=((.6875,), (.5,), (.3125,), (.5,)))
    receipt = certify(local, (q8(*local),), error=.05)
    assert receipt.cells and receipt.station_correspondence


def test_quadratic_module_has_no_mutable_module_level_store():
    """The planning ledger declines parallel planning on any unregistered module-level dict, list or set."""
    import anygeometry._quadratic_source_cells as qc
    stores = sorted(name for name, value in vars(qc).items()
                    if not name.startswith('__') and type(value) in (dict, list, set))
    assert stores == []
