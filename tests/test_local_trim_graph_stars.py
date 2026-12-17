"""Decision 144: trim-graph stars for selections whose faces share trim edges."""
from dataclasses import replace
from fractions import Fraction as Q

import pytest

from anygeometry.arrangement_geometry import BezierPath, LinePath
from anygeometry.predicates import DEFAULT_INTERSECTION_QUALIFICATION_POLICY
from anygeometry._local_curvature import LocalApproximationNotCertified
from anygeometry._local_curve_stars import certify_curve_stars


def certify_trim_graph_stars(*args, **kwargs):
    from anygeometry._local_trim_graph_stars import certify_trim_graph_stars as certify
    return certify(*args, **kwargs)


def line(a, b):
    return LinePath(tuple(map(float, (*a, 0))), tuple(map(float, (*b, 0))))


def polygon(points):
    return tuple(line(points[i], points[(i+1) % len(points)]) for i in range(len(points)))


def covered(stars, index):
    intervals = sorted(star.inner for star in stars if star.curve_index == index)
    assert intervals[0][0] == 0 and intervals[-1][1] == 1
    assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))


def two_squares():
    left = polygon(((0, 0), (1, 0), (1, 1), (0, 1)))
    right = polygon(((1, 1), (1, 0), (2, 0), (2, 1)))   # uses the shared edge (1,1)->(1,0) reversed
    return (left, right), (1, 2, 3, 4, 2, 5, 6, 7)


def test_shared_straight_edge_counts_once_and_keeps_true_clearance():
    loops, edges = two_squares()
    with pytest.raises(LocalApproximationNotCertified):   # pooled loops: shared edge competes with itself
        certify_curve_stars(loops)
    stars = certify_trim_graph_stars(loops, edges)
    for index in range(8):
        covered(stars, index)
    clearance = min(star.clearance_lower for star in stars)
    assert 0 < clearance <= 1   # true feature size: opposite sides of each unit square are 1 apart
    # The degree-three vertices (1,0) and (1,1) take every other branch into the outer domain.
    corner = [s for s in stars if s.curve_index == 1 and s.inner[1] == 1]
    assert {other for other, lo, hi in corner[0].outer_domains} == {1, 2, 7}


def test_t_junction_three_faces():
    # Square [0,2]x[0,1]: right face, left-bottom and left-top split by y=1/2; T at (1, 1/2).
    right = polygon(((1, 0), (2, 0), (2, 1), (1, 1), (1, .5)))
    bottom = polygon(((0, 0), (1, 0), (1, .5), (0, .5)))
    top = polygon(((0, .5), (1, .5), (1, 1), (0, 1)))
    edges = (10, 11, 12, 13, 14,   20, 14, 21, 22,   21, 13, 23, 24)
    # right: (1,0)-(2,0)=10 ... (1,1)-(1,.5)=13, (1,.5)-(1,0)=14; bottom uses 14 reversed and 21 = (1,.5)-(0,.5)
    stars = certify_trim_graph_stars((right, bottom, top), edges)
    for index in range(13):
        covered(stars, index)
    assert 0 < min(star.clearance_lower for star in stars) <= Q(1, 2)
    # A piece of edge 21 ending at the T vertex sees three branches there (13, 14, and their reversed uses).
    # Bottom's (1,0)->(1,.5) use of edge 14 ends at the T: its star reaches 21 and both uses of 13.
    # Indices: right 0-4, bottom 5-8 (6 = edge 14 up to the T), top 9-12.
    t_star = [s for s in stars if s.curve_index == 6 and s.inner[1] == 1][0]
    assert {other for other, lo, hi in t_star.outer_domains} == {6, 3, 7, 9, 10}


def test_near_touching_unshared_edges_give_a_true_bound():
    gap = 2.**-10
    left = polygon(((0, 0), (1, 0), (1, 1), (0, 1)))
    # Right square shares edge (1,0)-(1,1); its notch tip comes within `gap` of the left square's top edge
    # from outside (above y=1 is outside both squares, so use a third loop above).
    right = polygon(((1, 1), (1, 0), (2, 0), (2, 1)))
    above = polygon(((.25, 1+gap), (.75, 1+gap), (.5, 2)))
    stars = certify_trim_graph_stars((left, right, above), (1, 2, 3, 4, 2, 5, 6, 7, 8, 9, 10))
    clearance = min(star.clearance_lower for star in stars)
    assert 0 < clearance <= Q(gap)


def test_coincident_edges_with_different_ids_are_not_shared():
    left = polygon(((0, 0), (1, 0), (1, 1), (0, 1)))
    right = polygon(((1, 1), (1, 0), (2, 0), (2, 1)))
    policy = replace(DEFAULT_INTERSECTION_QUALIFICATION_POLICY, max_boxes_per_pair=20000)
    with pytest.raises(LocalApproximationNotCertified):
        certify_trim_graph_stars((left, right), (1, 2, 3, 4, 99, 5, 6, 7), policy=policy)


def test_shared_occurrences_must_agree_at_both_endpoints():
    left = polygon(((0, 0), (1, 0), (1, 1), (0, 1)))
    right = polygon(((1, 1), (1, 0), (2, 0), (2, 1)))
    with pytest.raises(LocalApproximationNotCertified, match='disagree'):
        certify_trim_graph_stars((left, right), (1, 2, 3, 4, 3, 5, 6, 7))   # claims (1,1)-(1,0) is edge 3
    with pytest.raises(LocalApproximationNotCertified, match='identities'):
        certify_trim_graph_stars((left, right), (1, 2, 3))


def test_shared_bezier_edge_between_two_faces():
    arch = BezierPath(((0., 0., 0.), (1., 1., 0.), (2., 0., 0.)))
    back = BezierPath(arch.controls[::-1])
    below = (arch, line((2, 0), (2, -1)), line((2, -1), (0, -1)), line((0, -1), (0, 0)))
    above = (back, line((0, 0), (0, 2)), line((0, 2), (2, 2)), line((2, 2), (2, 0)))
    stars = certify_trim_graph_stars((below, above), (5, 6, 7, 8, 5, 9, 10, 11))
    for index in range(8):
        covered(stars, index)
    assert 0 < min(star.clearance_lower for star in stars) <= 1



def planes_in_a_row(count, coincident=()):
    """Unit squares side by side on one plane. Squares i, i+1 share their edge unless i is in
    ``coincident``; then each square gets its own edge on the same segment (different ids) and
    each side of that seam is its own sheet."""
    import anygeometry as owner
    from anygeometry.surfaces import Plane
    model = owner.GeometryModel()
    bottom = [model.add_point(float(x), 0., 0.) for x in range(count+1)]
    top = [model.add_point(float(x), 1., 0.) for x in range(count+1)]
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    seams = {}
    faces = []
    for i in range(count):
        left = seams.get(i)
        if left is None or i-1 in coincident:
            left = model.add_line(bottom[i], top[i])
        right = model.add_line(bottom[i+1], top[i+1])
        seams[i+1] = right
        faces.append(model.add_face((model.add_line(bottom[i], bottom[i+1]), right,
                                     model.add_line(top[i+1], top[i]), left), surface=plane))
    sheets, current = [], [faces[0]]
    for i in range(1, count):
        if i-1 in coincident:
            sheets.append(current); current = []
        current.append(faces[i])
    sheets.append(current)
    for sheet in sheets:
        model.add_sheet(tuple(sheet))
    return model, tuple(faces)


def test_two_planes_sharing_a_straight_edge_pass_trim_clearance_and_stop_at_spatial_stage():
    # Regression (decision 144): on f239304 the pooled trim stage refused
    # ('nonlocal/contact trim clearance unresolved'). Now the shared edge counts once; the
    # selection reaches the inter-face spatial stage, which has no rule for faces joined
    # along an edge yet and refuses typed there (owner decision pending).
    from anygeometry.local_approximation_field import query_local_approximation_field
    model, faces = planes_in_a_row(2)
    with pytest.raises(LocalApproximationNotCertified, match='whole-tile sheet/contact clearance unresolved'):
        query_local_approximation_field(model, faces, relative_accuracy=.01, scale_error=.02, policy_floor=1e-8)


def test_coincident_distinct_edges_still_refuse_in_the_trim_graph_stage():
    # A|B share one edge (graph route); B|C meet along coincident edges with different ids.
    from anygeometry.local_approximation_field import query_local_approximation_field
    model, faces = planes_in_a_row(3, coincident=(1,))
    # B and C meet at the seam vertices through no shared edge: the source-junction check refuses
    # before the star stage, which refused here on 4fb9525 ('trim graph branch star projection
    # unresolved').
    with pytest.raises(LocalApproximationNotCertified, match='not one source vertex'):
        query_local_approximation_field(model, faces, relative_accuracy=.01, scale_error=.02, policy_floor=1e-8)


# Codex review of 8f490a8.

def test_same_id_same_endpoints_but_crossing_interiors_refuse():
    # A straight edge and a reversed cubic with the same endpoints that crosses it mid-span.
    straight = line((0, 0), (2, 0))
    cubic = BezierPath(((2., 0., 0.), (1.5, 1., 0.), (.5, -1., 0.), (0., 0., 0.)))
    below = (straight, line((2, 0), (2, -1)), line((2, -1), (0, -1)), line((0, -1), (0, 0)))
    above = (cubic, line((0, 0), (0, 2)), line((0, 2), (2, 2)), line((2, 2), (2, 0)))
    with pytest.raises(LocalApproximationNotCertified, match='not proven to be one curve'):
        certify_trim_graph_stars((below, above), (5, 6, 7, 8, 5, 9, 10, 11))


def rim_patch(row, top=None, **options):
    from anygeometry.nurbs import NurbsSurface
    top = top or tuple((x, y, z+1.) for x, y, z in row)
    return NurbsSurface(len(row)-1, 1, (0.,)*len(row)+(1.,)*len(row), (0., 0., 1., 1.),
                        tuple((p, q) for p, q in zip(row, top)), **options)


def test_tensor_rim_occurrence_is_proven_equal_to_the_bezier_and_a_different_rim_is_not():
    from anygeometry.nurbs import NurbsCurve, CurveOnSurface
    from anygeometry._local_trim_graph_stars import _exact_net
    row = ((.5, .5, 0.), (1.5, 1.5, 0.), (2.5, .5, 0.))
    bezier = BezierPath(row)
    bottom = NurbsCurve(1, (0., 0., 1., 1.), ((0., 0.), (1., 0.)))
    rim = CurveOnSurface(rim_patch(row), bottom)
    assert _exact_net(rim) == _exact_net(bezier)
    backwards = CurveOnSurface(rim_patch(row), NurbsCurve(1, (0., 0., 1., 1.), ((1., 0.), (0., 0.))))
    assert _exact_net(backwards) == _exact_net(bezier)[::-1]
    bent = CurveOnSurface(rim_patch(((.5, .5, 0.), (1.5, 1.25, 0.), (2.5, .5, 0.))), bottom)
    assert _exact_net(bent) != _exact_net(bezier)
    interior = CurveOnSurface(rim_patch(row), NurbsCurve(1, (0., 0., 1., 1.), ((0., .5), (1., .5))))
    assert _exact_net(interior) is None   # not a full boundary iso-curve: no certificate
    # In a graph, the bent rim sharing the Bezier's id and endpoints refuses.
    plane_loop = (bezier, line((2.5, .5), (3, .5)), line((3, .5), (3, 0)), line((3, 0), (0, 0)),
                  line((0, 0), (0, .5)), line((0, .5), (.5, .5)))
    wall = (BezierPath(row[::-1]), LinePath((.5, .5, 0.), (.5, .5, 1.)),
            LinePath((.5, .5, 1.), (2.5, .5, 1.)), LinePath((2.5, .5, 1.), (2.5, .5, 0.)))
    wall_bent = (CurveOnSurface(rim_patch(((.5, .5, 0.), (1.5, 1.25, 0.), (2.5, .5, 0.))),
                                NurbsCurve(1, (0., 0., 1., 1.), ((1., 0.), (0., 0.)))),) + wall[1:]
    with pytest.raises(LocalApproximationNotCertified, match='not proven to be one curve'):
        certify_trim_graph_stars((plane_loop, wall_bent), (5, 1, 2, 3, 4, 6, 5, 7, 8, 9))


def test_bvh_depth_refusal_is_typed_in_both_star_routes():
    policy = replace(DEFAULT_INTERSECTION_QUALIFICATION_POLICY, max_subdivision_depth=1)
    loops, edges = two_squares()
    from anygeometry._local_clearance_bvh import ClearanceBVHRefused
    with pytest.raises(LocalApproximationNotCertified) as graph:
        certify_trim_graph_stars(loops, edges, policy=policy)
    assert type(graph.value.__cause__) is ClearanceBVHRefused
    arch = BezierPath(((0., 0., 0.), (1., .5, 0.), (2., 0., 0.)))
    loop = (arch, line((2, 0), (2, 1)), line((2, 1), (0, 1)), line((0, 1), (0, 0)))
    with pytest.raises(LocalApproximationNotCertified) as curve:
        certify_curve_stars((loop,), policy=policy)
    assert type(curve.value.__cause__) is ClearanceBVHRefused


def test_line_chart_box_encloses_a_tiny_exact_endpoint_and_keeps_ordinary_boxes():
    from anygeometry.surfaces import Plane
    from anygeometry.local_approximation_field import _field_uv_interval
    from anygeometry.prepared_material_curvilinear import _uv_interval
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    tiny = LinePath((-1., 0., 0.), (2.**-54, 0., 0.))
    (u_lo, u_hi), _ = _field_uv_interval(plane, tiny, Q(7, 8), Q(1))
    assert u_hi >= Q(2.**-54) and u_lo <= Q(-1)+Q(7, 8)*(1+Q(2.**-54))
    ordinary = LinePath((0., 0., 0.), (2., 1., 0.))
    for lo, hi in ((Q(0), Q(1)), (Q(1, 8), Q(1, 4)), (Q(3, 8), Q(1, 2))):
        assert _field_uv_interval(plane, ordinary, lo, hi) == _uv_interval(plane, ordinary, lo, hi)


# Codex review of 313a0f3.

def test_rim_row_is_chosen_through_the_support_range_never_from_the_raw_chart_coordinate():
    from anygeometry.nurbs import NurbsCurve, CurveOnSurface
    from anygeometry._local_trim_graph_stars import _exact_net
    row = ((.5, .5, 0.), (1.5, 1.5, 0.), (2.5, .5, 0.))
    top = ((2.5, .5, 1.), (1.5, -.5, 1.), (.5, .5, 1.))
    bottom = NurbsCurve(1, (0., 0., 1., 1.), ((0., 0.), (1., 0.)))
    flipped = CurveOnSurface(rim_patch(row, top, v_range=(1., 0.)), bottom)
    # Chart v=0 is knot v=1 here: the TOP row, not the bottom one.
    assert _exact_net(flipped) == tuple(tuple(Q(x) for x in p) for p in top)
    assert _exact_net(flipped) != _exact_net(BezierPath(row))
    half = CurveOnSurface(rim_patch(row, top, v_range=(.5, 1.)), bottom)
    assert _exact_net(half) is None      # chart v=0 is an interior iso-curve
    weighted = CurveOnSurface(rim_patch(row, weights=((2., 2.),)*3), bottom)
    assert _exact_net(weighted) == _exact_net(BezierPath(row))   # constant weights are polynomial


def test_equivalent_tensor_rim_is_accepted_as_the_shared_edge_in_a_graph():
    from anygeometry.nurbs import NurbsCurve, CurveOnSurface
    row = ((.5, .5, 0.), (1.5, 1.5, 0.), (2.5, .5, 0.))
    plane_loop = (BezierPath(row), line((2.5, .5), (3, .5)), line((3, .5), (3, 0)), line((3, 0), (0, 0)),
                  line((0, 0), (0, .5)), line((0, .5), (.5, .5)))
    rim = CurveOnSurface(rim_patch(row), NurbsCurve(1, (0., 0., 1., 1.), ((1., 0.), (0., 0.))))
    wall = (rim, LinePath((.5, .5, 0.), (.5, .5, 1.)), LinePath((.5, .5, 1.), (2.5, .5, 1.)),
            LinePath((2.5, .5, 1.), (2.5, .5, 0.)))
    stars = certify_trim_graph_stars((plane_loop, wall), (5, 1, 2, 3, 4, 6, 5, 7, 8, 9))
    for index in range(10):
        covered(stars, index)
    assert min(star.clearance_lower for star in stars) > 0


# Source junctions: curve ends that coincide must be one source vertex (topology, not position).

def test_pinched_loop_inside_one_face_refuses():
    # Two lobes of ONE loop touch at (1,1) through two different corners; the shared edge
    # (2,0)-(2,2) with a neighbour puts the selection on the graph route. On 4fb9525 the pinch
    # got a positive trim clearance.
    pinched = polygon(((0, 0), (1, 1), (2, 0), (2, 2), (1, 1), (0, 2)))
    neighbour = polygon(((2, 2), (2, 0), (3, 0), (3, 2)))
    edges = (1, 2, 3, 4, 5, 6, 3, 7, 8, 9)
    with pytest.raises(LocalApproximationNotCertified, match='not one source vertex'):
        certify_trim_graph_stars((pinched, neighbour), edges)


def test_curves_of_different_loops_meeting_at_a_point_without_a_shared_vertex_refuse():
    # A square and a polygon sharing (1,0)-(1,1); the polygon also reaches the square's corner
    # (0,1) through its own corner. On 4fb9525 this got a positive trim clearance.
    square = polygon(((0, 0), (1, 0), (1, 1), (0, 1)))
    other = polygon(((1, 1), (1, 0), (3, 0), (3, 3), (-1, 3), (0, 1), (1, 2)))
    edges = (1, 2, 3, 4, 2, 5, 6, 7, 8, 9, 10)
    with pytest.raises(LocalApproximationNotCertified, match='not one source vertex'):
        certify_trim_graph_stars((square, other), edges)


def test_two_loops_touching_at_a_corner_without_any_shared_edge_refuse():
    # Edge ids are disjoint, but a repeated id elsewhere selects the graph route.
    first = polygon(((0, 0), (1, 0), (1, 1), (0, 1)))
    second = polygon(((1, 1), (2, 1), (2, 2), (1, 2)))
    third = polygon(((3, 0), (4, 0), (4, 1), (3, 1)))
    fourth = polygon(((4, 1), (4, 0), (5, 0), (5, 1)))
    edges = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 10, 13, 14, 15)
    with pytest.raises(LocalApproximationNotCertified, match='not one source vertex'):
        certify_trim_graph_stars((first, second, third, fourth), edges)


def test_four_loops_at_one_source_vertex_still_certify():
    # A 2x2 grid: four faces meet at (1,1); the centre is one source vertex through shared edges.
    squares = (polygon(((0, 0), (1, 0), (1, 1), (0, 1))), polygon(((1, 0), (2, 0), (2, 1), (1, 1))),
               polygon(((1, 1), (2, 1), (2, 2), (1, 2))), polygon(((0, 1), (1, 1), (1, 2), (0, 2))))
    # Ids: bottom-left 1-4, centre spokes: right 'b-e' 2, top 'e-d' 3, etc.
    edges = (1, 2, 3, 4,      5, 6, 7, 2,      7, 8, 9, 10,      3, 10, 11, 12)
    stars = certify_trim_graph_stars(squares, edges)
    for index in range(16):
        covered(stars, index)
    assert min(star.clearance_lower for star in stars) > 0


def test_shared_edge_used_forward_in_both_loops_passes_the_junction_check():
    # A triangle inside a square, sharing the bottom edge in the SAME direction (curve geometry
    # only; overlap is the spatial stage's business). The junction check must not reject it.
    square = polygon(((0, 0), (2, 0), (2, 2), (0, 2)))
    triangle = polygon(((0, 0), (2, 0), (1, 1)))
    stars = certify_trim_graph_stars((square, triangle), (1, 2, 3, 4, 1, 5, 6))
    assert min(star.clearance_lower for star in stars) > 0


# Codex junction review round 1: a shared edge whose two ends are at one position.

TEARDROP = ((0., 0., 0.), (1., 2., 0.), (-1., 2., 0.), (0., 0., 0.))


def test_shared_edge_with_both_ends_at_one_position_keeps_its_endpoint_roles():
    # Both loops pass the teardrop's position twice (a pinch per loop). Joining each end of the
    # shared cubic to both ends of the other occurrence merged the pinch's two vertices.
    cubic = BezierPath(TEARDROP)
    below = (cubic, line((0, 0), (1, -1)), line((1, -1), (-1, -1)), line((-1, -1), (0, 0)))
    right = (BezierPath(TEARDROP[::-1]), line((0, 0), (3, 1)), line((3, 1), (3, 0)), line((3, 0), (0, 0)))
    with pytest.raises(LocalApproximationNotCertified, match='not one source vertex'):
        certify_trim_graph_stars((below, right), (1, 2, 3, 4, 1, 5, 6, 7))


def test_shared_closed_single_curve_loop_still_certifies():
    # One closed teardrop bounds an inner face and the hole of an outer face. The hole's copy is a
    # different (reversed) definition, so the direction comes from the exact nets (-1). A closed
    # net equal to its own reverse would be ambiguous and refuses; such a curve traces out and
    # back and is refused by the star stage anyway, so that branch is defensive only.
    inner = (BezierPath(TEARDROP),)
    outer = polygon(((-2, -1), (2, -1), (2, 3), (-2, 3)))
    hole = (BezierPath(TEARDROP[::-1]),)
    stars = certify_trim_graph_stars((inner, outer, hole), (1, 2, 3, 4, 5, 1))
    for index in range(6):
        covered(stars, index)
    assert min(star.clearance_lower for star in stars) > 0


def test_same_object_shared_in_one_direction_keeps_its_endpoint_roles():
    # Equal-signature path (Codex junction round 2, low): the same cubic object in both loops,
    # each loop pinched at the teardrop's position.
    cubic = BezierPath(TEARDROP)
    below = (cubic, line((0, 0), (1, -1)), line((1, -1), (-1, -1)), line((-1, -1), (0, 0)))
    left = (cubic, line((0, 0), (-3, 1)), line((-3, 1), (-3, 0)), line((-3, 0), (0, 0)))
    with pytest.raises(LocalApproximationNotCertified, match='not one source vertex'):
        certify_trim_graph_stars((below, left), (1, 2, 3, 4, 1, 5, 6, 7))


# Combined-branch review (joint-fix, 9121beb): a face passing through one source vertex twice.

def test_pinched_loop_joined_through_a_neighbour_loop_refuses():
    # The neighbour's shared edges make both visits of (1,1) one source vertex, but the first loop
    # passes through it twice: a pinch. d4ee48c certified 72 stars with clearance 1/16.
    pinched = polygon(((0, 0), (1, 1), (2, 3), (2, 0), (1, 1), (0, 2)))
    neighbour = polygon(((1, 1), (0, 0), (2, 0)))
    with pytest.raises(LocalApproximationNotCertified, match='more than once'):
        certify_trim_graph_stars((pinched, neighbour), (1, 2, 3, 4, 5, 6, 1, 7, 4))


LOBE_A = polygon(((1, 1), (2, 3), (2, 0)))
LOBE_B = polygon(((1, 1), (0, 2), (0, 0)))
WEDGE = polygon(((1, 1), (0, 0), (2, 0)))
LOBE_EDGES = (1, 2, 3, 4, 5, 6, 6, 7, 3)


def test_two_loops_of_one_face_touching_at_a_vertex_through_other_faces_refuse():
    # The same pinch, with the two lobes as two loops of ONE face.
    with pytest.raises(LocalApproximationNotCertified, match='more than once'):
        certify_trim_graph_stars((LOBE_A, LOBE_B, WEDGE), LOBE_EDGES, faces=({10}, {10}, {11}))


def test_three_faces_meeting_at_one_vertex_still_certify():
    # Same geometry as three faces: a genuine shared source vertex, not a pinch.
    stars = certify_trim_graph_stars((LOBE_A, LOBE_B, WEDGE), LOBE_EDGES, faces=({10}, {12}, {11}))
    for index in range(9):
        covered(stars, index)
    assert min(star.clearance_lower for star in stars) > 0


def test_seam_used_twice_in_one_loop_still_certifies():
    # bottom closed curve at P, seam P->Q, top closed curve at Q, seam Q->P: the loop visits P and
    # Q twice, joined by its own seam occurrences.
    bottom = BezierPath(TEARDROP)
    top = BezierPath(((0., -2., 0.), (1., -4., 0.), (-1., -4., 0.), (0., -2., 0.)))
    loop = (bottom, line((0, 0), (0, -2)), top, line((0, -2), (0, 0)))
    stars = certify_trim_graph_stars((loop,), (1, 2, 3, 2))
    for index in range(4):
        covered(stars, index)
    assert min(star.clearance_lower for star in stars) > 0


# Decision 156: within a face, shared-edge occurrences link to that face's own representative,
# so the verdict does not depend on loop order.

def seam_loop():
    bottom = BezierPath(TEARDROP)
    top = BezierPath(((0., -2., 0.), (1., -4., 0.), (-1., -4., 0.), (0., -2., 0.)))
    return (bottom, line((0, 0), (0, -2)), top, line((0, -2), (0, 0)))


SEAM_NEIGHBOUR = polygon(((0, -2), (0, 0), (-2, -1)))   # uses the seam edge (id 2)


def star_records(stars, remap):
    return sorted((remap[star.curve_index], star.inner, star.clearance_lower,
                   tuple(sorted((remap[d[0]],)+tuple(d[1:]) for d in star.outer_domains))) for star in stars)


def test_seam_with_a_neighbour_certifies_in_either_loop_order():
    seam_first = certify_trim_graph_stars((seam_loop(), SEAM_NEIGHBOUR), (1, 2, 3, 2, 2, 4, 5))
    neighbour_first = certify_trim_graph_stars((SEAM_NEIGHBOUR, seam_loop()), (2, 4, 5, 1, 2, 3, 2))
    # curve k of the seam-first order is curve (k+3) % 7 of the neighbour-first order
    assert star_records(seam_first, list(range(7))) == star_records(neighbour_first, [4, 5, 6, 0, 1, 2, 3])
    for index in range(7):
        covered(neighbour_first, index)


def _rotated(loop, ids, shift):
    return loop[shift:]+loop[:shift], ids[shift:]+ids[:shift]


ORDER_CASES = {
    'two_squares': (two_squares()[0], two_squares()[1], None, True),
    'seam_neighbour': ((seam_loop(), SEAM_NEIGHBOUR), (1, 2, 3, 2, 2, 4, 5), None, True),
    'three_faces': ((LOBE_A, LOBE_B, WEDGE), LOBE_EDGES, ({10}, {12}, {11}), True),
    'pinch_repro': ((polygon(((0, 0), (1, 1), (2, 3), (2, 0), (1, 1), (0, 2))), WEDGE),
                    (1, 2, 3, 4, 5, 6, 1, 7, 4), None, False),
    'pinch_two_loops': ((LOBE_A, LOBE_B, WEDGE), LOBE_EDGES, ({10}, {10}, {11}), False),
    'pinch_alone': ((polygon(((0, 0), (1, 1), (2, 3), (2, 0), (1, 1), (0, 2))),), (1, 2, 3, 4, 5, 6), None, False),
}


@pytest.mark.parametrize('name', sorted(ORDER_CASES))
def test_verdict_does_not_depend_on_loop_order_or_loop_start(name):
    loops, edges, faces, certifies = ORDER_CASES[name]
    split, position = [], 0
    for loop in loops:
        split.append(tuple(edges[position:position+len(loop)]))
        position += len(loop)
    orders = {tuple(range(len(loops))), tuple(reversed(range(len(loops)))),
              tuple(range(1, len(loops)))+(0,)}
    for order in sorted(orders):
        for shift in (0, 1):
            new_loops, new_edges, new_faces = [], [], []
            for number in order:
                loop, ids = _rotated(loops[number], split[number], shift % len(loops[number]))
                new_loops.append(loop)
                new_edges.extend(ids)
                new_faces.append(faces[number] if faces else {number})
            call = lambda: certify_trim_graph_stars(tuple(new_loops), tuple(new_edges), faces=tuple(new_faces))
            if certifies:
                stars = call()
                assert sorted(star.clearance_lower for star in stars) == sorted(
                    star.clearance_lower for star in certify_trim_graph_stars(loops, edges, faces=tuple(
                        faces[n] if faces else {n} for n in range(len(loops)))))
            else:
                with pytest.raises(LocalApproximationNotCertified):
                    call()
