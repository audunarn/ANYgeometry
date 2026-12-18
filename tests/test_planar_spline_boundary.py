"""L46 (decision 164): a polynomial ``Spline`` boundary edge on a flat face, qualified exactly.

The positive case is ANYmesher's ``trial44/owner_only.py`` model (rebuilt here, not imported): a deck
plate, a wall extruded from a planar quadratic spline and imprinted with ``policy='connect'``, then a
prepared clone. Both deck halves carry the spline edge. The test goes through boundary sampling,
chords, literal curvilinear cells and source transfer, and checks that the deck and the wall give
the SAME exact world point at every shared spline station.

The negative cases keep refusing with typed errors (decision 164).
"""
from fractions import Fraction as Q

import pytest

import anygeometry as g
from anygeometry import CurvilinearMaterialCell, GeometryError, GeometryModel

CHORD_ERROR = 0.002449489742783287


def trial44(points=((.5, .5, 0.), (1.5, 1.5, 0.), (2.5, .5, 0.)), deck=((0, 0, 0), (3, 0, 0), (3, 2, 0), (0, 2, 0)),
            direction=(0., 0., 1.)):
    m = GeometryModel()
    plate = m.add_plate(m.add_points(deck))
    ends = m.add_points(points)
    edge = m.add_spline(ends[0], tuple(ends[1:-1]), ends[-1])
    wall = m.extrude((edge,), direction)[0]
    m.add_sheet((plate,))
    m.add_sheet((wall,))
    hit = g.query_intersection(m, m.handle('face', plate), m.handle('face', wall))
    g.apply_imprint(m, g.plan_imprint(m, hit, policy='connect'), policy='connect')
    return m, edge, g.clone_prepared_geometry(m)


def sample(p, faces, extra=None):
    regions = g.query_material_surface_regions(p, faces, source_tensors=True)
    edges = sorted({s.source_edge for r in regions.regions for loop in r.boundaries for s in loop})
    params = tuple((p.handle('edge', e), (extra or {}).get(e, (Q(0), Q(1)))) for e in edges)
    receipt = g.query_prepared_material_boundary_sampling(
        p, regions, params, expected_revision=p.revision, chord_error=CHORD_ERROR,
        error_measure='cell_reference', proposal_fraction=.25)
    return regions, receipt


def _station(p, chord, t):
    edge = p.edges[chord.edge.id]
    return ('v', edge.start if t == 0 else edge.end) if t in (0, 1) else ('e', edge.id, t)


def fan_cells(p, face, chords, centre_xyz, ids, select=lambda chord: True, interior=()):
    """Triangles against one interior centre: one per selected boundary chord plus one per ``interior``
    segment ``((key, uv, xyz), (key, uv, xyz))``; each is oriented positively in the face chart."""
    from anygeometry.planar_exact import ExactPlane
    frame = ExactPlane.from_plane(p.faces[face].surface)
    centre = (('centre', face, tuple(centre_xyz)), tuple(float(x) for x in frame.uv(centre_xyz)),
              tuple(float(x) for x in centre_xyz))
    number = lambda key: ids.setdefault(key, len(ids))
    cells = []

    def triangle(a, b, boundary):
        (_, (u0, v0), _), (_, (u1, v1), _), (_, (u2, v2), _) = a, b, centre
        along = (u1-u0)*(v2-v0)-(v1-v0)*(u2-u0) > 0
        if not along:
            a, b = b, a
        sides = ((0, boundary[0], boundary[1] == along),) if boundary else ()
        rows = (a, b, centre)
        cells.append(CurvilinearMaterialCell(p.handle('face', face), tuple(number(r[0]) for r in rows),
                     tuple(r[1] for r in rows), tuple(r[2] for r in rows), sides))

    for index, chord in enumerate(chords.intervals):
        occurrence = next((o for o in chord.occurrences if o.face.id == face), None)
        if occurrence is None or not select(chord):
            continue
        a, b = ((_station(p, chord, t), uv, xyz) for t, uv, xyz in zip(chord.parameter_range, occurrence.uv, chord.xyz))
        triangle(a, b, (index, True))
    for a, b in interior:
        triangle(a, b, None)
    return tuple(cells)


def station_row(p, chords, face, edge, t):
    """The literal (key, uv, xyz) of the published station ``t`` of ``edge`` on ``face``."""
    for chord in chords.intervals:
        if chord.edge.id == edge and t in chord.parameter_range:
            occurrence = next(o for o in chord.occurrences if o.face.id == face)
            k = chord.parameter_range.index(t)
            return _station(p, chord, t), occurrence.uv[k], chord.xyz[k]
    raise AssertionError((edge, t))


def deck_cells(p, chords, spline):
    """Face 3 (convex under the arc): one fan. Face 4: split at x = 3/2 through the arc apex B(1/2)
    and the top edge's midpoint, with one fan per half, so no triangle is a sliver at a spline end."""
    from anygeometry.planar_exact import ExactPlane
    ids = {}
    cells = fan_cells(p, 3, chords, (Q(3, 2), Q(1, 4), Q(0)), ids)
    top = next(e for e in p.faces[4].loop if p.edges[e.edge].curve.__class__.__name__ == 'Straight'
               and {tuple(p.vertex_position(v)) for v in (p.edges[e.edge].start, p.edges[e.edge].end)}
               == {(3., 2., 0.), (0., 2., 0.)}).edge
    apex = station_row(p, chords, 4, spline, Q(1, 2))
    summit = station_row(p, chords, 4, top, Q(1, 2))
    frame = ExactPlane.from_plane(p.faces[4].surface)
    middle_xyz = (1.5, 1.5, 0.)
    middle = (('middle',), tuple(float(x) for x in frame.uv(middle_xyz)), middle_xyz)
    left = lambda chord: (chord.xyz[0][0]+chord.xyz[1][0])/2 < 1.5
    right = lambda chord: not left(chord)
    interior = ((apex, middle), (middle, summit))
    cells += fan_cells(p, 4, chords, (Q(3, 8), Q(3, 2), Q(0)), ids, left, interior)
    cells += fan_cells(p, 4, chords, (Q(21, 8), Q(3, 2), Q(0)), ids, right, interior)
    return cells


@pytest.fixture(scope='module')
def l46():
    m, edge, p = trial44()
    assert set(p.faces) == {2, 3, 4}
    regions, receipt = sample(p, (2, 3, 4))
    return m, edge, p, regions, receipt


def test_trial44_deck_halves_sample_through_the_spline_edge(l46):
    m, edge, p, regions, receipt = l46
    assert type(p.edges[edge].curve).__name__ == 'Spline'
    sampled = {row[0].id for row in receipt.edge_parameters}
    assert edge in sampled
    stations = next(row[1] for row in receipt.edge_parameters if row[0].id == edge)
    assert stations[0] == 0 and stations[-1] == 1 and len(stations) > 2


def test_trial44_each_deck_half_alone_samples_like_anymesher(l46):
    _, edge, p, _, _ = l46
    for face in (3, 4):
        _, receipt = sample(p, (face,))
        assert edge in {row[0].id for row in receipt.edge_parameters}


def test_shared_spline_stations_are_the_same_exact_world_point_on_deck_and_wall(l46):
    from anygeometry.prepared_material_curvilinear import _sampling_references
    from anygeometry.source_tensor_chart import _edge_curve
    from anygeometry.curvilinear_reference_maps import _source_box
    from anygeometry._quadratic_source_cells import exact_world_point
    m, edge, p, regions, receipt = l46
    references = _sampling_references(p, regions)
    exact = _edge_curve(p, p.edges[edge])
    controls = [tuple(Q(x) for x in row) for row in exact.controls]
    stations = next(row[1] for row in receipt.edge_parameters if row[0].id == edge)
    assert len(stations) > 2
    for t in (Q(1, 4), Q(1, 3), *map(Q, stations[1:-1])):
        rows = list(controls)
        while len(rows) > 1:
            rows = [tuple((1-t)*a+t*b for a, b in zip(u, v)) for u, v in zip(rows, rows[1:])]
        world = rows[0]
        for face in (2, 3, 4):
            support, reference = references[face]
            box = reference.node(edge, t, None).box
            assert all(lo == hi for lo, hi in box)
            if face == 2:   # the wall's exact tensor chart point, evaluated exactly
                assert exact_world_point(support, tuple(lo for lo, _ in box)) == world
            else:
                assert _source_box(support, box) == tuple((x, x) for x in world)


def test_spline_station_identity_key_is_named_and_exact(l46):
    _, edge, p, regions, _ = l46
    from anygeometry.prepared_material_curvilinear import _sampling_references
    references = _sampling_references(p, regions)
    node = references[3][1].node(edge, Q(1, 4), None)
    assert node.identity[0] == 'plane_spline_station'
    assert node.box == ((Q(1, 3), Q(1, 3)), (Q(7, 16), Q(7, 16)))


@pytest.mark.slow
def test_trial44_chords_cells_and_source_transfer(l46):
    m, edge, p, _, wall_receipt = l46
    assert all({o.face.id for o in c.occurrences} == {2, 3, 4} for c in wall_receipt.chords.intervals if c.edge.id == edge)
    top = 3   # the deck's far edge (3,2,0)-(0,2,0), split at its midpoint for the face-4 mesh
    assert {tuple(p.vertex_position(v)) for v in (p.edges[top].start, p.edges[top].end)} == {(3., 2., 0.), (0., 2., 0.)}
    regions, receipt = sample(p, (3, 4), {top: (Q(0), Q(1, 2), Q(1))})   # cells cover both deck halves
    chords = receipt.chords
    spline_chords = [c for c in chords.intervals if c.edge.id == edge]
    assert spline_chords and all({o.face.id for o in c.occurrences} == {3, 4} for c in spline_chords)
    cells = deck_cells(p, chords, edge)
    result = g.validate_prepared_material_curvilinear_cells(p, regions, chords, cells, surface_error=.01)
    g.validate_prepared_material_curvilinear_cells_binding(p, regions, result)
    assert result.cells == cells
    transferred = g.query_prepared_material_source_transfer(m, p, (result,))
    assert {face.id for face, _ in transferred.source_to_prepared_faces} == {3, 4}
    assert edge in {row[1].id for row in transferred.edge_parameter_maps}


def test_explicit_chord_query_on_the_spline_edge(l46):
    _, edge, p, regions, _ = l46
    chords = g.query_prepared_material_boundary_chords(p, regions,
        ((p.handle('edge', edge), 0., .5), (p.handle('edge', edge), .5, 1.)), chord_error=1.)
    assert len(chords.intervals) == 2
    middle = chords.intervals[0].xyz[1]
    assert middle == (1.5, 1.0, 0.)


# ---------------------------------------------------------------------------------------------------------
# Direct planar faces: a spline arc closed by two straight pieces through the chord midpoint.

def direct(points, plane=None, sheet=True):
    from anygeometry.surfaces import Plane
    plane = plane or Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    m = GeometryModel()
    ids = m.add_points(points)
    spline = m.add_spline(ids[0], tuple(ids[1:-1]), ids[-1])
    middle = m.add_point(*[(a+b)/2 for a, b in zip(points[0], points[-1])])
    face = m.add_face((spline, m.add_line(ids[-1], middle), m.add_line(middle, ids[0])), surface=plane)
    if sheet:
        m.add_sheet((face,))
    return m, face, spline


QUADRATIC = ((0., 0., 0.), (1., 1., 0.), (2., 0., 0.))
CUBIC = ((0., 0., 0.), (.5, 1., 0.), (1.5, 1., 0.), (2., 0., 0.))


def direct_receipts(m, face, p=None):
    p = p or g.clone_prepared_geometry(m)
    regions, receipt = sample(p, (face,))
    cells = fan_cells(p, face, receipt.chords, (Q(1), Q(3, 10), Q(0)), {})
    return p, regions, receipt, g.validate_prepared_material_curvilinear_cells(
        p, regions, receipt.chords, cells, surface_error=.01)


@pytest.mark.slow
@pytest.mark.parametrize('points', (QUADRATIC, CUBIC), ids=('degree2', 'degree3'))
def test_direct_spline_face_qualifies_through_cells_and_transfer(points):
    m, face, spline = direct(points)
    p, regions, receipt, cells = direct_receipts(m, face)
    stations = next(row[1] for row in receipt.edge_parameters if row[0].id == spline)
    assert len(stations) > 2
    transferred = g.query_prepared_material_source_transfer(m, p, (cells,))
    assert spline in {row[1].id for row in transferred.edge_parameter_maps}


def test_degree3_spline_station_is_the_exact_cubic_point():
    from anygeometry.prepared_material_curvilinear import _sampling_references
    m, face, spline = direct(CUBIC)
    p = g.clone_prepared_geometry(m)
    regions = g.query_material_surface_regions(p, (face,), source_tensors=True)
    node = _sampling_references(p, regions)[face][1].node(spline, Q(1, 3), None)
    t = Q(1, 3)
    expected = tuple(sum(Q(c[i])*w for c, w in zip(CUBIC, ((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3))) for i in (0, 1))
    assert node.identity[0] == 'plane_spline_station'
    assert node.box == tuple((x, x) for x in expected)


@pytest.mark.slow
def test_hole_bounded_by_splines_qualifies_through_cells():
    """A deck with a hole whose loop is two splines and a straight piece: the hole's exact (negative)
    Bezier area orients it, and a four-quadrant fan mesh around the hole is certified."""
    from dataclasses import replace
    from anygeometry import OrientedEdge
    from anygeometry.planar_exact import ExactPlane
    m = GeometryModel()
    deck = m.add_plate(m.add_points(((0, 0, 0), (3, 0, 0), (3, 2, 0), (0, 2, 0))))
    a, b, c, d, e = m.add_points(((1., 1., 0.), (1.5, 1.5, 0.), (2., 1., 0.), (1.875, .625, 0.), (1.5, .5, 0.)))
    top_arc, low_arc, line = m.add_spline(a, (b,), c), m.add_spline(c, (d,), e), m.add_line(e, a)
    with m.transaction():
        m._put_entity('face', replace(m.faces[deck], holes=((OrientedEdge(top_arc, True), OrientedEdge(low_arc, True),
                                                               OrientedEdge(line, True)),)))
    m.add_sheet((deck,))
    p = g.clone_prepared_geometry(m)
    outer = {}
    for use in p.faces[deck].loop:
        ends = sorted(tuple(p.vertex_position(v)) for v in (p.edges[use.edge].start, p.edges[use.edge].end))
        outer[{((0., 0., 0.), (3., 0., 0.)): 'bottom', ((3., 0., 0.), (3., 2., 0.)): 'right',
               ((0., 2., 0.), (3., 2., 0.)): 'top', ((0., 0., 0.), (0., 2., 0.)): 'left'}[tuple(ends)]] = use.edge
    half = (Q(0), Q(1, 2), Q(1))
    regions, receipt = sample(p, (deck,), {edge: half for edge in outer.values()})
    chords = receipt.chords
    row = lambda edge, t: station_row(p, chords, deck, edge, t)
    west, east = row(outer['left'], Q(1, 2)), row(outer['right'], Q(1, 2))
    north, south = row(outer['top'], Q(1, 2)), row(outer['bottom'], Q(1, 2))
    apex, left_tip, right_tip, foot = row(top_arc, Q(1, 2)), row(top_arc, Q(0)), row(top_arc, Q(1)), row(line, Q(0))
    assert (west[2], east[2], north[2], south[2], apex[2], foot[2]) == (
        (0., 1., 0.), (3., 1., 0.), (1.5, 2., 0.), (1.5, 0., 0.), (1.5, 1.25, 0.), (1.5, .5, 0.))
    mid = lambda chord: tuple((x+y)/2 for x, y in zip(*chord.xyz))
    quadrants = (
        ((Q(5, 4), Q(7, 4), Q(0)), lambda q: q[0] < 1.5 and q[1] > 1, ((west, left_tip), (apex, north))),
        ((Q(7, 4), Q(7, 4), Q(0)), lambda q: q[0] > 1.5 and q[1] > 1, ((apex, north), (right_tip, east))),
        ((Q(3, 4), Q(1, 2), Q(0)), lambda q: q[0] < 1.5 and q[1] < 1, ((west, left_tip), (foot, south))),
        ((Q(9, 4), Q(1, 2), Q(0)), lambda q: q[0] > 1.5 and q[1] < 1, ((right_tip, east), (foot, south))))
    ids, cells = {}, ()
    for centre, inside, cuts in quadrants:
        cells += fan_cells(p, deck, chords, centre, ids, lambda chord, inside=inside: inside(mid(chord)), cuts)
    assert sum(len(cell.boundary_intervals) for cell in cells) == len(chords.intervals)
    result = g.validate_prepared_material_curvilinear_cells(p, regions, chords, cells, surface_error=.01)
    assert result.cells == cells
    frame = ExactPlane.from_plane(p.faces[deck].surface)
    from anygeometry.plane_section_plate import loop_area
    area = loop_area(p, p.faces[deck].holes[0], frame, lambda: None)
    assert area[0] == area[1] < 0


# ---------------------------------------------------------------------------------------------------------
# Refusals (decision 164): each is a typed GeometryError naming the reason.

def test_control_point_not_exactly_in_the_plane_refuses():
    m, face, _ = direct(((0., 0., 0.), (1., 1., 2.**-40), (2., 0., 0.)))
    p = g.clone_prepared_geometry(m)
    with pytest.raises(GeometryError, match='not exactly in the face plane'):
        sample(p, (face,))


def test_tilted_plane_with_inexact_controls_refuses():
    from anygeometry.surfaces import Plane
    tilted = Plane((0., 0., 0.), (1., 0., 0.), (0., .6, .8))
    m, face, _ = direct(((0., 0., 0.), (1., .6*1.1, .8*1.1), (2., 0., 0.)), tilted)
    p = g.clone_prepared_geometry(m)
    with pytest.raises(GeometryError, match='not exactly in the face plane'):
        sample(p, (face,))


def test_tilted_plane_with_exactly_coplanar_controls_is_decided_by_the_exact_rule():
    """The rule is exact coplanarity, not the plane's tilt: controls exactly on y = z qualify."""
    from anygeometry.surfaces import Plane
    tilted = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 1.))
    m, face, spline = direct(((0., 0., 0.), (1., 1., 1.), (2., 0., 0.)), tilted)
    p = g.clone_prepared_geometry(m)
    _, receipt = sample(p, (face,))
    assert spline in {row[0].id for row in receipt.edge_parameters}


def _section_curve(plane):
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve
    points = ((.5, .5, 0.), (1.5, 1.5, 0.), (2.5, .5, 0.))
    carrier = NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.),
                           tuple(tuple((x, y, z) for z in (-1., 1.)) for x, y, _ in points))
    return PlaneNurbsCurve.from_plane(plane, carrier, 0)


def test_spline_joined_to_a_plane_section_curve_refuses():
    """The model already refuses to author the face (B1-P4b); the reference refuses it independently."""
    from types import SimpleNamespace
    from anygeometry import OrientedEdge
    from anygeometry.curves import Spline
    from anygeometry.surfaces import Plane
    from anygeometry.plane_source_reference import PlaneReference
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    m = GeometryModel()
    a, c, low, d = m.add_points(((.5, .5, 0.), (2.5, .5, 0.), (2.5, 0., 0.), (1.5, 0., 0.)))
    section = m.add_curve(a, c, _section_curve(plane))
    spline = m.add_spline(c, (low,), d)
    with pytest.raises(GeometryError, match='only straight and plane x NURBS section edges'):
        m.add_face((section, spline, m.add_line(d, a)), surface=plane)
    edges = {1: SimpleNamespace(curve=_section_curve(plane), start=1, end=2),
             2: SimpleNamespace(curve=Spline((3,)), start=2, end=4),
             3: SimpleNamespace(curve=g.Straight(), start=4, end=1)}
    face = SimpleNamespace(surface=plane, loop=tuple(OrientedEdge(i, True) for i in (1, 2, 3)), holes=())
    with pytest.raises(GeometryError, match='spline joined with a section curve'):
        PlaneReference(SimpleNamespace(edges=edges), face)


def test_world_nurbs_curve_on_a_plane_keeps_refusing():
    from anygeometry.nurbs import NurbsCurve
    from anygeometry.surfaces import Plane
    from anygeometry.plane_source_reference import PlaneReference
    points = ((.5, .5, 0.), (1.5, 1.5, 0.), (2.5, .5, 0.))
    m = GeometryModel()
    a, c, d = m.add_points((points[0], points[2], (1.5, 0., 0.)))
    curve = m.add_curve(a, c, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), points))
    face = m.add_face((curve, m.add_line(c, d), m.add_line(d, a)), surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    m.add_sheet((face,))
    with pytest.raises(GeometryError, match='planar source curve family is not qualified'):
        PlaneReference(m, m.faces[face])
    p = g.clone_prepared_geometry(m)
    with pytest.raises(GeometryError):
        sample(p, (face,))


def test_preparation_cannot_split_a_spline_face_and_a_spline_partition_refuses_transfer():
    """A split spline keeps refusing (decision 164). The public preparation split refuses the face, and the
    source-transfer partition record refuses a spline producer partition."""
    from anygeometry import Plane, plan_plane_split
    from anygeometry.prepared_material_source_transfer import (
        _before_edge_partition_split, _record_edge_partition_split, _edge_definition)
    m, face, spline = direct(QUADRATIC)
    p = g.clone_prepared_geometry(m, new_preparation_epoch=True)
    with pytest.raises(GeometryError, match='exact topology-Coons rational translation'):
        plan_plane_split(p, list(p.faces), Plane((.6, 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    draft = {'current': {spline: (spline, Q(0), Q(1), _edge_definition(m, spline))}, 'generated': set()}
    before = _before_edge_partition_split(draft, m, spline)
    _, children = m.split_edge(spline, .5)
    assert all(type(m.edges[child].curve).__name__ == 'Spline' for child in children)
    with pytest.raises(GeometryError, match='producer edge partition curve family is not qualified'):
        _record_edge_partition_split(draft, m, spline, .5, children, before)


# ---------------------------------------------------------------------------------------------------------
# Review round 1: exact enclosures, receipts, Q4, callbacks, lineage, regularity, embedding.

def _bezier(points, t):
    rows = [tuple(Q(x) for x in p[:2]) for p in points]
    while len(rows) > 1:
        rows = [tuple((1-t)*a+t*b for a, b in zip(u, v)) for u, v in zip(rows, rows[1:])]
    return rows[0]


def _hodograph(points, t):
    n = len(points)-1
    return _bezier([tuple(n*(Q(b)-Q(a)) for a, b in zip(u[:2], v[:2])) for u, v in zip(points, points[1:])], t)


def _spline_side(points, a, b):
    from anygeometry.plane_source_reference import PlaneReference
    m, face, spline = direct(points)
    reference = PlaneReference(m, m.faces[face])
    edge = m.edges[spline]
    nodes = [reference.node(spline, t, edge.start if t == 0 else edge.end if t == 1 else None) for t in (a, b)]
    return reference.side(spline, (a, b), *nodes)


@pytest.mark.parametrize('points', (QUADRATIC, CUBIC), ids=('degree2', 'degree3'))
@pytest.mark.parametrize('a, b', ((Q(0), Q(1)), (Q(3, 4), Q(1, 8)), (Q(1, 5), Q(7, 9))))
def test_spline_side_enclosures_contain_interior_extrema_exactly(points, a, b):
    """Dense exact samples (including the interior extremum of the position and of the cubic's
    derivative) lie in the side's value and derivative enclosures, on reversed partial sides too."""
    side = _spline_side(points, a, b)
    for lo, hi in ((Q(0), Q(1)), (Q(1, 4), Q(3, 4)), (Q(1, 3), Q(1, 3))):
        box, rates = side.box(lo, hi), side.derivative(lo, hi)
        for k in range(33):
            s = lo+(hi-lo)*Q(k, 32)
            t = a+(b-a)*s
            assert all(x <= p <= y for (x, y), p in zip(box, _bezier(points, t)))
            assert all(x <= (b-a)*d <= y for (x, y), d in zip(rates, _hodograph(points, t)))
    assert side.box(Q(0), Q(0)) == tuple((x, x) for x in _bezier(points, a))
    peak = max(_bezier(points, Q(1, 2))[1], _bezier(points, a)[1])
    assert side.box(Q(0), Q(1))[1][1] >= peak


def test_published_chord_enclosures_contain_the_exact_spline_station():
    from anygeometry.planar_exact import ExactPlane
    m, face, spline = direct(CUBIC)
    p = g.clone_prepared_geometry(m)
    regions = g.query_material_surface_regions(p, (face,), source_tensors=True)
    for exact_stations in (False, True):
        chords = g.query_prepared_material_boundary_chords(p, regions,
            ((p.handle('edge', spline), 0., .2), (p.handle('edge', spline), .2, 1.)), chord_error=1.,
            exact_stations=exact_stations)
        frame = ExactPlane.from_plane(p.faces[face].surface)
        for chord in chords.intervals:
            for t, box in zip(chord.parameter_range, chord.occurrences[0].uv_enclosures):
                point = frame.uv((*_bezier(CUBIC, Q(t)), Q(0)))
                assert all(Q(lo) <= x <= Q(hi) for (lo, hi), x in zip(box, point))


def test_quadrilateral_cell_with_a_spline_side_is_certified():
    m = GeometryModel()
    a, b, c, top, d = m.add_points(((0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (1., 1.125, 0.), (0., 1., 0.)))
    edges = (m.add_line(a, b), m.add_line(b, c), m.add_spline(c, (top,), d), m.add_line(d, a))
    from anygeometry.surfaces import Plane
    face = m.add_face(edges, surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    regions = g.query_material_surface_regions(m, (face,), source_tensors=True)
    chords = g.query_prepared_material_boundary_chords(m, regions,
        tuple((m.handle('edge', e), 0., 1.) for e in edges), chord_error=1.)
    order = [chords.intervals.index(next(c for c in chords.intervals if c.edge.id == e)) for e in edges]
    uv = ((0., 0.), (2., 0.), (2., 1.), (0., 1.))
    cell = CurvilinearMaterialCell(m.handle('face', face), (0, 1, 2, 3), uv, tuple((*q, 0.) for q in uv),
                                   tuple((i, order[i], True) for i in range(4)))
    result = g.validate_prepared_material_curvilinear_cells(m, regions, chords, (cell,), surface_error=.1)
    assert result.cells == (cell,)


def test_callback_cannot_swap_the_spline_calculators():
    """Without the swap the coarse cell is refused (the arc is 1/8 from its chord); a callback that
    replaces the spline side's enclosures by straight-chord ones must not obtain a receipt."""
    from anygeometry import plane_source_reference as plane
    m, face, spline = direct(QUADRATIC)
    regions = g.query_material_surface_regions(m, (face,), source_tensors=True)
    edges = sorted({s.source_edge for r in regions.regions for loop in r.boundaries for s in loop})
    pieces = ((0., .25), (.25, .5), (.5, .75), (.75, 1.))
    chords = g.query_prepared_material_boundary_chords(m, regions, tuple((m.handle('edge', e), lo, hi)
        for e in edges for lo, hi in (pieces if e == spline else ((0., 1.),))), chord_error=1.)
    cells = fan_cells(m, face, chords, (Q(1), Q(1, 5), Q(0)), {})
    with pytest.raises(GeometryError):
        g.validate_prepared_material_curvilinear_cells(m, regions, chords, cells, surface_error=.001)
    original = plane.PlaneSplineSide.box, plane.PlaneSplineSide.derivative

    def chord_box(self, lo, hi):
        return tuple((min(x[0]+(y[0]-x[0])*Q(t) for t in (lo, hi)), max(x[0]+(y[0]-x[0])*Q(t) for t in (lo, hi)))
                     for x, y in zip(self.start.box, self.end.box))

    def chord_rate(self, lo, hi):
        return tuple((y[0]-x[0],)*2 for x, y in zip(self.start.box, self.end.box))

    def swap(*_):
        plane.PlaneSplineSide.box, plane.PlaneSplineSide.derivative = chord_box, chord_rate
        return False
    try:
        with pytest.raises(GeometryError, match='planar spline calculator changed'):
            g.validate_prepared_material_curvilinear_cells(m, regions, chords, cells, surface_error=.001,
                                                           cancellation_check=swap)
    finally:
        plane.PlaneSplineSide.box, plane.PlaneSplineSide.derivative = original


def test_spline_split_in_the_source_model_refuses_at_sampling():
    m, face, spline = direct(QUADRATIC)
    m.split_edge(spline, .5)
    p = g.clone_prepared_geometry(m)
    with pytest.raises(GeometryError, match='split planar spline is not qualified'):
        sample(p, (face,))


def test_spline_with_an_exact_zero_derivative_refuses():
    m, face, _ = direct(((0., 0., 0.), (1., 1., 0.), (-1., 0., 0.), (3., 0., 0.)))   # B'(1/3) = 0
    p = g.clone_prepared_geometry(m)
    with pytest.raises(GeometryError, match='regularity is not certified'):
        sample(p, (face,))


@pytest.mark.parametrize('lift', (2.**-36, 0.), ids=('crossing', 'touching'))
def test_spline_hole_crossing_or_touching_the_outer_loop_refuses(lift):
    """The hole's top quadratic peaks at t = 1/3 (between the model validator's samples at k/16) at
    ``1 + 4 lift / 3``: just above, or exactly on, the deck rim ``y = 1``. Only the exact certificate sees it."""
    from dataclasses import replace
    from anygeometry import OrientedEdge
    m = GeometryModel()
    deck = m.add_plate(m.add_points(((0, 0, 0), (3, 0, 0), (3, 1, 0), (0, 1, 0))))
    y0 = .8125+lift
    a, control, b, e = m.add_points(((1., y0, 0.), (1.5, 2*y0-.25, 0.), (2., .25, 0.), (1., .25, 0.)))
    assert max(_bezier(((1., y0), (1.5, 2*y0-.25), (2., .25)), Q(k, 16))[1] for k in range(17)) < 1
    assert _bezier(((1., y0), (1.5, 2*y0-.25), (2., .25)), Q(1, 3))[1] == 1+Q(4, 3)*Q(lift)
    loop = (m.add_spline(a, (control,), b), m.add_line(b, e), m.add_line(e, a))
    with m.transaction():
        m._put_entity('face', replace(m.faces[deck], holes=(tuple(OrientedEdge(x, True) for x in loop),)))
    m.add_sheet((deck,))
    p = g.clone_prepared_geometry(m)
    with pytest.raises(GeometryError, match='embedding is not certified|not strictly nested'):
        sample(p, (deck,))


def test_embedding_certificate_refuses_a_self_intersecting_cubic_and_accepts_the_simple_loops():
    from anygeometry._planar_spline_embedding import certify_planar_loops
    net = lambda *points: tuple(tuple(Q(x) for x in p) for p in points)
    looped = net((0, 0), (3, 2), (-1, 2), (2, 0))          # crosses itself above the chord
    with pytest.raises(GeometryError, match='not certified'):
        certify_planar_loops(((looped, net((2, 0), (1, -1)), net((1, -1), (0, 0))),))
    for points in (QUADRATIC, CUBIC):
        arc = net(*(p[:2] for p in points))
        certify_planar_loops(((arc, net((2, 0), (1, 0)), net((1, 0), (0, 0))),))
    outer = (net((0, 0), (3, 0)), net((3, 0), (3, 2)), net((3, 2), (0, 2)), net((0, 2), (0, 0)))
    hole = (net((1, 1), (Q(3, 2), Q(3, 2)), (2, 1)), net((2, 1), (Q(15, 8), Q(5, 8)), (Q(3, 2), Q(1, 2))),
            net((Q(3, 2), Q(1, 2)), (1, 1)))
    certify_planar_loops((outer, hole))
    outside = tuple(tuple((x+4, y) for x, y in piece) for piece in hole)
    with pytest.raises(GeometryError, match='not strictly nested'):
        certify_planar_loops((outer, outside))


# ---------------------------------------------------------------------------------------------------------
# Review round 2: indirect dispatch, early tampering, ray tangency, work budget, exact magnitudes.

def _net(*points):
    return tuple(tuple(Q(x) for x in p) for p in points)


def test_callback_cannot_redirect_spline_side_dispatch_and_instances_cannot_shadow_methods():
    from anygeometry import plane_source_reference as plane
    m, face, spline = direct(QUADRATIC)
    regions = g.query_material_surface_regions(m, (face,), source_tensors=True)
    edges = sorted({s.source_edge for r in regions.regions for loop in r.boundaries for s in loop})
    pieces = ((0., .25), (.25, .5), (.5, .75), (.75, 1.))
    chords = g.query_prepared_material_boundary_chords(m, regions, tuple((m.handle('edge', e), lo, hi)
        for e in edges for lo, hi in (pieces if e == spline else ((0., 1.),))), chord_error=1.)
    cells = fan_cells(m, face, chords, (Q(1), Q(1, 5), Q(0)), {})
    side = _spline_side(QUADRATIC, Q(0), Q(1))
    with pytest.raises((AttributeError, TypeError)):
        object.__setattr__(side, 'box', lambda lo, hi: None)

    def redirect(*_):
        def lookup(self, name):
            if name in ('box', 'derivative'):
                return lambda lo, hi: object.__getattribute__(self, name)(Q(0), Q(1))
            return object.__getattribute__(self, name)
        plane.PlaneSplineSide.__getattribute__ = lookup
        return False
    try:
        with pytest.raises(GeometryError, match='planar spline calculator changed'):
            g.validate_prepared_material_curvilinear_cells(m, regions, chords, cells, surface_error=.001,
                                                           cancellation_check=redirect)
    finally:
        if '__getattribute__' in vars(plane.PlaneSplineSide):
            del plane.PlaneSplineSide.__getattribute__


def test_tampering_after_the_snapshot_and_before_the_operation_is_refused_at_spline_admission():
    """Decision 168(b): the snapshot is taken when a spline route first imports ``_planar_spline_embedding``
    (never by planning), so this tripwire covers a rebinding made after that import; one made before any
    spline use becomes the baseline (decision 165: callbacks and callers are trusted)."""
    from anygeometry import plane_source_reference as plane
    import anygeometry._planar_spline_embedding                     # snapshot (if not taken already)
    m, face, _ = direct(QUADRATIC)
    p = g.clone_prepared_geometry(m)
    original = plane._bezier_piece
    plane._bezier_piece = lambda points, lo, hi: original(points, lo, hi)
    try:
        with pytest.raises(GeometryError, match='planar spline calculator changed'):
            sample(p, (face,))
    finally:
        plane._bezier_piece = original
    sample(p, (face,))


def test_witness_ray_tangent_to_another_hole_is_decided_exactly():
    """The left hole's witness (1, 3/2) sends its ray tangent to the right hole's quadratic peak (4, 3/2)."""
    from dataclasses import replace
    from anygeometry import OrientedEdge
    from anygeometry._planar_spline_embedding import certify_planar_loops
    outer = (_net((0, 0), (6, 0)), _net((6, 0), (6, 3)), _net((6, 3), (0, 3)), _net((0, 3), (0, 0)))
    left = (_net((1, Q(3, 2)), (Q(3, 2), 1)), _net((Q(3, 2), 1), (Q(1, 2), 1)), _net((Q(1, 2), 1), (1, Q(3, 2))))
    right = (_net((Q(7, 2), 1), (4, 2), (Q(9, 2), 1)), _net((Q(9, 2), 1), (4, Q(1, 2))), _net((4, Q(1, 2)), (Q(7, 2), 1)))
    certify_planar_loops((outer, left, right))
    m = GeometryModel()
    deck = m.add_plate(m.add_points(((0, 0, 0), (6, 0, 0), (6, 3, 0), (0, 3, 0))))
    a, b, c = m.add_points(((1., 1.5, 0.), (1.5, 1., 0.), (.5, 1., 0.)))
    d, top, e, f = m.add_points(((3.5, 1., 0.), (4., 2., 0.), (4.5, 1., 0.), (4., .5, 0.)))
    holes = ((m.add_line(a, b), m.add_line(b, c), m.add_line(c, a)),
             (m.add_spline(d, (top,), e), m.add_line(e, f), m.add_line(f, d)))
    with m.transaction():
        m._put_entity('face', replace(m.faces[deck], holes=tuple(tuple(OrientedEdge(x, True) for x in h) for h in holes)))
    m.add_sheet((deck,))
    p = g.clone_prepared_geometry(m)
    _, receipt = sample(p, (deck,))
    assert holes[1][0] in {row[0].id for row in receipt.edge_parameters}


def test_holes_touching_each_other_and_a_repeated_end_control_refuse():
    from anygeometry._planar_spline_embedding import certify_planar_loops
    outer = (_net((0, 0), (3, 0)), _net((3, 0), (3, 3)), _net((3, 3), (0, 3)), _net((0, 3), (0, 0)))
    lower = (_net((1, 1), (Q(3, 2), 2), (2, 1)), _net((2, 1), (Q(3, 2), Q(1, 2))), _net((Q(3, 2), Q(1, 2)), (1, 1)))
    upper = (_net((1, Q(3, 2)), (2, Q(3, 2))), _net((2, Q(3, 2)), (Q(3, 2), Q(5, 2))), _net((Q(3, 2), Q(5, 2)), (1, Q(3, 2))))
    with pytest.raises(GeometryError, match='embedding is not certified'):     # touch at the peak (3/2, 3/2)
        certify_planar_loops((outer, lower, upper))
    repeated = (_net((0, 0), (0, 0), (2, 1), (2, 0)), _net((2, 0), (1, -1)), _net((1, -1), (0, 0)))
    with pytest.raises(GeometryError, match='regularity is not certified'):
        certify_planar_loops((repeated,))


def test_near_parallel_pieces_exhaust_the_finite_work_budget_and_refuse():
    from anygeometry._planar_spline_embedding import certify_planar_loops
    gap = Q(1, 2**20)
    loop = (_net((0, 0), (Q(1, 2), Q(1, 2)), (1, 1)), _net((1, 1), (1, 1+gap)), _net((1, 1+gap), (0, gap)),
            _net((0, gap), (0, 0)))
    with pytest.raises(GeometryError, match='work budget|embedding is not certified'):
        certify_planar_loops((loop,))


def _boole(f):
    """Boole's rule on [0, 1]: exact for polynomials of degree <= 5."""
    return (7*f(Q(0))+32*f(Q(1, 4))+12*f(Q(1, 2))+32*f(Q(3, 4))+7*f(Q(1)))/90


@pytest.mark.parametrize('points', (QUADRATIC, CUBIC), ids=('degree2', 'degree3'))
def test_spline_loop_area_is_the_exact_enclosed_area_in_both_orientations(points):
    from anygeometry.planar_exact import ExactPlane
    from anygeometry.plane_section_plate import loop_area
    from anygeometry import OrientedEdge
    m, face, _ = direct(points)
    loop = m.faces[face].loop
    frame = ExactPlane.from_plane(m.faces[face].surface)
    enclosed = _boole(lambda t: _bezier(points, t)[1]*_hodograph(points, t)[0])   # integral of y dx under the arc
    area = loop_area(m, loop, frame, lambda: None)
    reverse = loop_area(m, tuple(OrientedEdge(u.edge, not u.forward) for u in reversed(loop)), frame, lambda: None)
    assert area[0] == area[1] and reverse[0] == reverse[1] == -area[0]
    assert abs(area[0]) == enclosed
    assert enclosed == {QUADRATIC: Q(2, 3), CUBIC: Q(21, 20)}[points]


def test_published_chart_error_covers_the_interior_arc_deviation():
    m, face, spline = direct(QUADRATIC)
    regions = g.query_material_surface_regions(m, (face,), source_tensors=True)
    chords = g.query_prepared_material_boundary_chords(m, regions, ((m.handle('edge', spline), 0., 1.),), chord_error=1.)
    chord, = chords.intervals
    assert chord.chart_error >= .5 and chord.world_error >= .5          # the arc peaks 1/2 above its chord


# ---------------------------------------------------------------------------------------------------------
# Decision 165: cancellation inside the certificate and the spline area; pins only for selected splines.
# Callback contract (option A): callbacks are trusted not to rebind module code; the tests above that swap
# pinned bindings check the tripwire for those bindings only.

class _Stop(Exception):
    pass


def _inside(*names):
    import sys
    frame, seen = sys._getframe(1), set()
    while frame is not None:
        seen.add(frame.f_code.co_name)
        frame = frame.f_back
    return all(name in seen for name in names)


def _near_parallel_model():
    gap = 2.**-20
    m = GeometryModel()
    a, b, c, d, e = m.add_points(((0., 0., 0.), (.5, .5, 0.), (1., 1., 0.), (1., 1.+gap, 0.), (0., gap, 0.)))
    from anygeometry.surfaces import Plane
    face = m.add_face((m.add_spline(a, (b,), c), m.add_line(c, d), m.add_line(d, e), m.add_line(e, a)),
                      surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    m.add_sheet((face,))
    return m, face


def test_cancellation_is_polled_inside_the_embedding_certificate_on_the_public_route():
    m, face = _near_parallel_model()
    p = g.clone_prepared_geometry(m)
    regions = g.query_material_surface_regions(p, (face,), source_tensors=True)
    edges = sorted({s.source_edge for r in regions.regions for loop in r.boundaries for s in loop})
    def cancel(*_):
        if _inside('certify_planar_loops', 'spend'):
            raise _Stop
        return False
    with pytest.raises(_Stop):
        g.query_prepared_material_boundary_sampling(
            p, regions, tuple((p.handle('edge', e), (Q(0), Q(1))) for e in edges), expected_revision=p.revision,
            chord_error=CHORD_ERROR, error_measure='cell_reference', proposal_fraction=.25, cancellation_check=cancel)


def test_cancellation_is_polled_inside_the_spline_area_certificate():
    from anygeometry.planar_exact import ExactPlane
    from anygeometry.plane_section_plate import loop_area
    m, face = _near_parallel_model()
    def cancel():
        if _inside('_spline_loop_area', 'spend'):
            raise _Stop
    with pytest.raises(_Stop):
        loop_area(m, m.faces[face].loop, ExactPlane.from_plane(m.faces[face].surface), cancel)


def test_spline_pins_apply_only_to_selections_with_a_spline_edge():
    from anygeometry import plane_source_reference as plane
    m, _, _ = direct(QUADRATIC)
    square = m.add_plate(m.add_points(((5, 0, 0), (6, 0, 0), (6, 1, 0), (5, 1, 0))))
    m.add_sheet((square,))
    p = g.clone_prepared_geometry(m)
    regions = g.query_material_surface_regions(p, (square,), source_tensors=True)
    edges = sorted({s.source_edge for r in regions.regions for loop in r.boundaries for s in loop})
    rows = tuple((p.handle('edge', e), (Q(0), Q(1))) for e in edges)
    def query(callback):
        return g.query_prepared_material_boundary_sampling(
            p, regions, rows, expected_revision=p.revision, chord_error=CHORD_ERROR, error_measure='cell_reference',
            proposal_fraction=.25, cancellation_check=callback)
    plain = query(None)
    original = plane._blossom
    def rebind(*_):
        plane._blossom = lambda points, parameters: original(points, parameters)
        return False
    try:
        wrapped = query(rebind)
    finally:
        plane._blossom = original
    assert wrapped.edge_parameters == plain.edge_parameters and wrapped.chords.intervals == plain.chords.intervals


# ---------------------------------------------------------------------------------------------------------
# Decision 166: the public cell query polls cancellation in the spline area certificate; degree cap.

def test_public_cell_query_cancels_during_the_spline_area_certificate():
    m, face, spline = direct(QUADRATIC)
    regions = g.query_material_surface_regions(m, (face,), source_tensors=True)
    edges = sorted({s.source_edge for r in regions.regions for loop in r.boundaries for s in loop})
    pieces = ((0., .25), (.25, .5), (.5, .75), (.75, 1.))
    chords = g.query_prepared_material_boundary_chords(m, regions, tuple((m.handle('edge', e), lo, hi)
        for e in edges for lo, hi in (pieces if e == spline else ((0., 1.),))), chord_error=1.)
    cells = fan_cells(m, face, chords, (Q(1), Q(1, 5), Q(0)), {})
    asked = []
    def cancel(*_):
        if _inside('_boundary_proof', '_spline_loop_area'):
            asked.append(True)
            return True
        return False
    with pytest.raises(GeometryError, match='cancel'):
        g.validate_prepared_material_curvilinear_cells(m, regions, chords, cells, surface_error=.001,
                                                       cancellation_check=cancel)
    assert asked


def _degree_face(degree, shape='bump'):
    from anygeometry.surfaces import Plane
    m = GeometryModel()
    if shape == 'bump':
        ids = m.add_points([(2.*i/degree, 0. if i in (0, degree) else 1., 0.) for i in range(degree+1)])
        closing = m.add_point(1., -1., 0.),
    else:
        gap = 2.**-20
        ids = m.add_points([(i/degree, i/degree, 0.) for i in range(degree+1)])
        closing = m.add_points(((1., 1.+gap, 0.), (0., gap, 0.)))
    ring = (ids[-1], *closing, ids[0])
    face = m.add_face((m.add_spline(ids[0], tuple(ids[1:-1]), ids[-1]),
                       *(m.add_line(a, b) for a, b in zip(ring, ring[1:]))),
                      surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    m.add_sheet((face,))
    return m, face


def test_the_degree_cap_itself_is_admitted_exactly():
    from anygeometry.plane_source_reference import PlaneReference, PLANAR_SPLINE_MAX_DEGREE
    from anygeometry.planar_exact import ExactPlane
    from anygeometry.plane_section_plate import loop_area
    assert PLANAR_SPLINE_MAX_DEGREE == 7
    m, face = _degree_face(PLANAR_SPLINE_MAX_DEGREE)
    p = g.clone_prepared_geometry(m)
    reference = PlaneReference(p, p.faces[face])
    assert len(reference.splines) == 1
    area = loop_area(m, m.faces[face].loop, ExactPlane.from_plane(m.faces[face].surface), lambda: None)
    assert area[0] == area[1] != 0


@pytest.mark.slow
def test_degree4_spline_face_qualifies_through_sampling():
    m, face = _degree_face(4)
    p = g.clone_prepared_geometry(m)
    _, receipt = sample(p, (face,))
    assert any(len(row[1]) > 2 for row in receipt.edge_parameters)


@pytest.mark.parametrize('route', ('sampling', 'area'))
def test_above_the_degree_cap_refuses_before_any_unpolled_work(route):
    from anygeometry.planar_exact import ExactPlane
    from anygeometry.plane_section_plate import loop_area
    m, face = _degree_face(8, shape='parallel')
    entered = []
    def poll(*_):
        entered.append(_inside('certify_planar_loops'))
        return False
    with pytest.raises(GeometryError, match='planar spline degree 8 is above the qualified cap 7'):
        if route == 'area':
            loop_area(m, m.faces[face].loop, ExactPlane.from_plane(m.faces[face].surface), poll)
        else:
            p = g.clone_prepared_geometry(m)
            regions = g.query_material_surface_regions(p, (face,), source_tensors=True)
            edges = sorted({s.source_edge for r in regions.regions for loop in r.boundaries for s in loop})
            g.query_prepared_material_boundary_sampling(
                p, regions, tuple((p.handle('edge', e), (Q(0), Q(1))) for e in edges), expected_revision=p.revision,
                chord_error=CHORD_ERROR, error_measure='cell_reference', proposal_fraction=.25, cancellation_check=poll)
    assert not any(entered)


# ---------------------------------------------------------------------------------------------------------
# Decision 168(b): the spline pin snapshot must not widen the modules a planning process loads.

PLANNING_PROBE = r'''
import sys
from uuid import UUID
from anygeometry import GeometryModel, plan_intersections
from anygeometry.generators import cylinder
from anygeometry.batch_intersections import IntersectionBatchPolicy
model = GeometryModel(model_id=UUID(int=20261124))
model.insert_model(cylinder(1., 6., origin=(-3., 0., 0.), axis=(1., 0., 0.), radial_direction=(0., 1., 0.),
                            circumferential_segments=4))
model.add_plate(model.add_points(((-2.5, -2., .2), (2.5, -2., .2), (2.5, 2., .2), (-2.5, 2., .2))))
plan_intersections(model, sorted(model.faces), policy=IntersectionBatchPolicy())
import anygeometry._planning_ledger, anygeometry.prepared_material_curvilinear
print(' '.join(sorted(n for n in sys.modules if n.startswith('anygeometry'))))
'''


def test_planning_and_the_curvilinear_module_do_not_load_the_spline_route():
    import os, pathlib, subprocess, sys
    import anygeometry
    src = pathlib.Path(anygeometry.__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', PLANNING_PROBE], capture_output=True, text=True, timeout=600,
                            env=dict(os.environ, PYTHONPATH=str(src)))
    assert result.returncode == 0, result.stderr[-2000:]
    loaded = set(result.stdout.split())
    spline_route = {'anygeometry._planar_spline_embedding', 'anygeometry.plane_source_reference',
                    'anygeometry.plane_section_plate', 'anygeometry.curvilinear_reference_maps',
                    'anygeometry.source_cell_complex', 'anygeometry.regular_source_reference'}
    assert 'anygeometry.prepared_material_curvilinear' in loaded
    assert not loaded & spline_route, sorted(loaded & spline_route)


# ---------------------------------------------------------------------------------------------------------
# Decision 169: a module still being imported (by another thread) never enters the pinned set.

_SPLINE_QUERY = r'''
import anygeometry as g
from fractions import Fraction as Q
from anygeometry.surfaces import Plane
def spline_query(callback=lambda *_: False):
    m = g.GeometryModel()
    ids = m.add_points(((0., 0., 0.), (1., 1., 0.), (2., 0., 0.)))
    middle = m.add_point(1., 0., 0.)
    face = m.add_face((m.add_spline(ids[0], (ids[1],), ids[2]), m.add_line(ids[2], middle), m.add_line(middle, ids[0])),
                      surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    m.add_sheet((face,))
    p = g.clone_prepared_geometry(m)
    regions = g.query_material_surface_regions(p, (face,), source_tensors=True)
    edges = sorted({s.source_edge for r in regions.regions for loop in r.boundaries for s in loop})
    return g.query_prepared_material_boundary_sampling(
        p, regions, tuple((p.handle('edge', e), (Q(0), Q(1))) for e in edges), expected_revision=p.revision,
        chord_error=.01, error_measure='cell_reference', proposal_fraction=.25, cancellation_check=callback)
'''

_PAUSED_IMPORT = _SPLINE_QUERY + r'''
import importlib, importlib.abc, importlib.util, sys, threading
import anygeometry.plane_source_reference
NAME = 'anygeometry.source_cell_complex'
assert NAME not in sys.modules
gate, started = threading.Event(), threading.Event()
class Pausing(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != NAME:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        real = spec.loader
        class Paused(importlib.abc.Loader):
            def create_module(self, spec):
                return real.create_module(spec)
            def exec_module(self, module):
                started.set()
                assert gate.wait(120)
                real.exec_module(module)
        spec.loader = Paused()
        return spec
sys.meta_path.insert(0, Pausing())
worker = threading.Thread(target=importlib.import_module, args=(NAME,))
worker.start()
assert started.wait(120)
assert sys.modules[NAME].__spec__._initializing
from anygeometry._planar_spline_embedding import check_calculators
check_calculators()                       # first snapshot while the other thread is inside the import
gate.set()
worker.join()
check_calculators()                       # the completed import is not a calculator change
spline_query()
spline_query(None)
print('ok')
'''

_CONCURRENT_FIRST_QUERIES = _SPLINE_QUERY + r'''
import sys, threading
assert 'anygeometry._planar_spline_embedding' not in sys.modules
barrier, failures = threading.Barrier(2), []
def run():
    barrier.wait()
    try:
        spline_query()
    except Exception as error:
        failures.append(repr(error))
threads = [threading.Thread(target=run) for _ in range(2)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert not failures, failures
spline_query(None)
print('ok')
'''


@pytest.mark.parametrize('script', (_PAUSED_IMPORT, _CONCURRENT_FIRST_QUERIES), ids=('paused-import', 'two-first-queries'))
def test_a_module_still_being_imported_never_enters_the_pinned_set(script):
    import os, pathlib, subprocess, sys
    import anygeometry
    src = pathlib.Path(anygeometry.__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=600,
                            env=dict(os.environ, PYTHONPATH=str(src)))
    assert result.returncode == 0 and result.stdout.split()[-1:] == ['ok'], result.stderr[-3000:]
