"""The pieces of a face, read off from edges, vertices, areas and containment that are written down by hand."""
import itertools

import pytest

from anygeometry.cut_walk import CutWalkRefused, closed_walks, pieces
from anygeometry.entities import OrientedEdge


def ring(points, first=1):
    """A closed boundary through named points, edges numbered from ``first``."""
    return [(OrientedEdge(first+i, True), a, points[(i+1) % len(points)]) for i, a in enumerate(points)]


def names(walks):
    """Each walk as its signed edges, started at the smallest edge."""
    rows = []
    for walk in walks:
        row = [use.edge if use.forward else -use.edge for use in walk]
        at = min(range(len(row)), key=lambda i: abs(row[i]))
        rows.append(tuple(row[at:]+row[:at]))
    return sorted(rows)


# a square a b c d (edges 1..4); h lies on b c and g on d a, so the boundary is a b h c d g (edges 1..6)
SQUARE = ring('abhcdg')


def signed(table):
    def area(walk):
        value = table[names([walk])[0]]
        return value, value
    return area


def never(*_):
    raise AssertionError('not asked for here')


def test_one_cut_gives_two_pieces_with_the_material_to_the_left():
    asked = []
    found = pieces(SQUARE, [(10, 'h', 'g')], 0, (4, 4), signed({(1, 2, 10, 6): 1, (3, 4, 5, -10): 3}), never,
                   lambda: asked.append(1))
    assert names(outer for outer, _holes in found) == [(1, 2, 10, 6), (3, 4, 5, -10)]
    assert all(not holes for _outer, holes in found) and len(asked) == 8+2*7       # half edges, then ends of edges


@pytest.mark.parametrize('forward', itertools.product((True, False), repeat=6))
def test_the_direction_in_which_boundary_edges_are_stored_does_not_matter(forward):
    boundary = [(OrientedEdge(use.edge, way), start, end) for (use, start, end), way in zip(SQUARE, forward)]
    walks = closed_walks(boundary, [(10, 'h', 'g')])
    assert sorted(sorted(use.edge for use in walk) for walk in walks) == [[1, 2, 6, 10], [3, 4, 5, 10]]


@pytest.mark.parametrize('cuts, text', [
    ([(10, 'h', 'x')], 'loose end'),
    ([(10, 'x', 'y')], 'loose end'),
    ([(10, 'h', 'h')], 'closes on one vertex'),
    ([(10, 'h', 'g'), (10, 'b', 'd')], 'repeated'),
    ([(1, 'h', 'g')], 'lies on the boundary'),
    ([(10, 'h', 'g'), (11, 'h', 'd')], 'order of the cuts at a vertex is not certified'),
    ([(10, 'h', 'x'), (11, 'x', 'g'), (12, 'x', 'd')], 'order of the cuts at a vertex is not certified'),
])
def test_what_the_facts_do_not_decide_is_refused(cuts, text):
    with pytest.raises(CutWalkRefused, match=text):
        closed_walks(SQUARE, cuts)


def test_a_boundary_that_is_open_or_passes_a_vertex_twice_is_refused():
    with pytest.raises(CutWalkRefused, match='not closed'):
        closed_walks(SQUARE[:-1], [])
    with pytest.raises(CutWalkRefused, match='more than once'):
        closed_walks(ring('abcade'), [])
    with pytest.raises(CutWalkRefused, match='more than once'):
        closed_walks([*SQUARE, SQUARE[0]], [])


def test_a_bridge_between_the_boundary_and_a_hole_is_refused():
    hole = ring('zyx', 21)
    with pytest.raises(CutWalkRefused, match='both sides'):
        closed_walks([*SQUARE, *hole], [(10, 'h', 'x')])


def crossing(order):
    """Two cuts that cross in m: h-m-g and p-m-q on the boundary a p b h c q d g (edges 1..8)."""
    cuts = [(10, 'h', 'm'), (11, 'm', 'g'), (12, 'p', 'm'), (13, 'm', 'q')]
    return closed_walks(ring('apbhcqdg'), cuts, None if order is None else {'m': order})


def test_four_cuts_at_a_vertex_need_their_order():
    right = [(10, False), (13, True), (11, True), (12, False)]                  # east, north, west, south
    expected = [(1, 12, 11, 8), (2, 3, 10, -12), (4, 5, -13, -10), (6, 7, -11, 13)]
    for turn in range(4):
        assert names(crossing(right[turn:]+right[:turn])) == expected
    with pytest.raises(CutWalkRefused, match='not certified'):
        crossing(None)
    with pytest.raises(CutWalkRefused, match='does not name its edges'):
        crossing(right[:3])


def test_a_wrong_order_is_found_by_the_walks_or_by_the_number_of_pieces():
    wrong = [(10, False), (11, True), (13, True), (12, False)]
    with pytest.raises(CutWalkRefused):
        crossing(wrong)
        pieces(ring('apbhcqdg'), [(10, 'h', 'm'), (11, 'm', 'g'), (12, 'p', 'm'), (13, 'm', 'q')], 0, (4, 4),
               lambda _walk: (1, 1), never, lambda: None, {'m': wrong})


@pytest.mark.parametrize('small', [(-1, -1), (0, 1), (-1, 1), (0, 0)])
def test_a_small_piece_without_a_certified_direction_is_refused(small):
    table = {(1, 2, 10, 6): small, (3, 4, 5, -10): (4, 4)}
    with pytest.raises(CutWalkRefused):
        pieces(SQUARE, [(10, 'h', 'g')], 0, (4, 4), lambda walk: table[names([walk])[0]], never, lambda: None)


def test_the_areas_must_add_up_to_the_face():
    area = signed({(1, 2, 10, 6): 1, (3, 4, 5, -10): 3})
    for total in ((5, 6), (2, 3)):
        with pytest.raises(CutWalkRefused, match='add up'):
            pieces(SQUARE, [(10, 'h', 'g')], 0, total, area, never, lambda: None)


HOLE = ring('zyx', 21)                                                           # clockwise around the hole
WITH_HOLE = {(1, 2, 10, 6): 1, (3, 4, 5, -10): 3, (21, 22, 23): -.5}


def test_a_hole_goes_to_the_one_piece_around_it():
    for owner in (1, 3):
        found = pieces([*SQUARE, *HOLE], [(10, 'h', 'g')], 1, (3.5, 3.5), signed(WITH_HOLE),
                       lambda outer, _walk: outer[0].edge in (owner,) or names([outer])[0][0] == owner, lambda: None)
        assert {names([outer])[0]: names(holes) for outer, holes in found} == {
            (1, 2, 10, 6): [(21, 22, 23)] if owner == 1 else [], (3, 4, 5, -10): [(21, 22, 23)] if owner == 3 else []}


@pytest.mark.parametrize('answer', (True, False))
def test_a_hole_in_both_pieces_or_in_none_is_refused(answer):
    with pytest.raises(CutWalkRefused, match='not uniquely certified'):
        pieces([*SQUARE, *HOLE], [(10, 'h', 'g')], 1, (3.5, 3.5), signed(WITH_HOLE),
               lambda outer, walk: answer if len(walk) == 3 else False, lambda: None)


def test_a_closed_cut_is_a_piece_and_a_hole_of_the_piece_around_it():
    """A closed cut 31, 32 in the face; a hole of the face lies inside it, and goes to the innermost piece."""
    cuts, table = [(31, 'p', 'q'), (32, 'q', 'p')], {(1, 2, 3, 4, 5, 6): 4, (31, 32): 1, (-31, -32): -1, (21, 22, 23): -.5}

    def contains(outer, walk):
        return {1: True, 31: abs(names([walk])[0][0]) == 21}[abs(names([outer])[0][0])]
    found = pieces([*SQUARE, *HOLE], cuts, 1, (3.5, 3.5), signed(table), contains, lambda: None)
    assert {names([outer])[0][:1]: names(holes) for outer, holes in found} == {(1,): [(-31, -32)], (31,): [(21, 22, 23)]}


def test_too_few_pieces_for_euler_s_formula_is_refused():
    with pytest.raises(CutWalkRefused, match='Euler'):
        pieces([*SQUARE, *HOLE], [(10, 'h', 'g')], 0, (3.5, 3.5), signed(WITH_HOLE), lambda *_: True, lambda: None)


def test_cancellation_is_asked_for_at_every_half_edge():
    left = [5]

    def check():
        left[0] -= 1
        if left[0] < 0:
            raise RuntimeError('stop')
    with pytest.raises(RuntimeError, match='stop'):
        pieces(SQUARE, [(10, 'h', 'g')], 0, (4, 4), lambda _walk: (1, 1), never, check)


@pytest.mark.parametrize('stop', range(1, 7))
def test_the_walk_can_be_stopped_at_every_half_edge(stop):
    """A square with one cut across: the walk is stopped before it takes the next half edge, not after the whole of it."""
    from anygeometry.entities import OrientedEdge
    asked = []

    def check():
        asked.append(0)
        if len(asked) == stop:
            raise RuntimeError('stopped')
    boundary = [(OrientedEdge(i, True), i, (i+1) % 4) for i in range(4)]
    with pytest.raises(RuntimeError, match='stopped'):
        closed_walks(boundary, [(9, 0, 2)], check=check)
    assert len(asked) == stop
    asked.clear()
    assert len(closed_walks(boundary, [(9, 0, 2)], check=lambda: asked.append(0))) == 2 and len(asked) == 6


@pytest.mark.parametrize('count', (1, 2, 40))
def test_the_parts_are_counted_with_one_question_at_each_end_of_an_edge(count):
    """``count`` separate rings of three edges, and a chain of cuts from the first ring to a loose vertex."""
    from anygeometry.cut_walk import _parts
    rings = [(None, (ring, i), (ring, (i+1) % 3)) for ring in range(count) for i in range(3)]
    chain = [(None, (0, i), (0, i+1)) for i in range(2, 2+count)]
    asked = []
    found = _parts(rings, chain, lambda: asked.append(0))
    assert found == (4*count, 4*count, count) and len(asked) == 8*count
