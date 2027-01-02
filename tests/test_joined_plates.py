"""Thick plates joined into one body (anygeometry.joined_plates), slice 1: one plate and the square T."""
from collections import Counter, defaultdict
from fractions import Fraction
import math
import pickle

import numpy as np
import pytest

from anygeometry import joined_plates as jp
from anygeometry.joined_plates import JoinBox, JoinRefused, JoinRules, ThickPlate, join_plates

H = 0.1
CUBE = JoinBox((0, 0, 0), (H, H, H))


def rect(*corners):
    return np.array(corners, dtype=float)


def t_joint(tf=0.010, tw=0.008, size=1.0):
    return [ThickPlate("flange", "f", rect((-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)), tf),
            ThickPlate("web", "w", rect((-size, 0, 0), (size, 0, 0), (size, 0, size), (-size, 0, size)), tw)]


def holds(bounds, value, width=1e-12):
    return bounds[0] <= value * (1 + 4e-16) and bounds[1] >= value * (1 - 4e-16) and bounds[1] - bounds[0] <= width * value


def by_name(body):
    out = defaultdict(float)
    for surface in body.surfaces:
        out[surface.plate, surface.kind, surface.side] += sum(surface.area) / 2
    return dict(out)


def refused(plates, box=CUBE, **more):
    with pytest.raises(JoinRefused) as error:
        join_plates(plates, box, **more)
    return error.value.code


def check_closed(body):
    """Every step of a loop is taken once each way; the directions add to zero; the volume from surfaces and from cells."""
    steps = Counter((a, b) for s in body.surfaces for loop in s.loops for a, b in zip(loop, loop[1:] + loop[:1]))
    assert set(steps.values()) == {1} and all((b, a) in steps for a, b in steps)
    # No corner lies inside a step: surfaces meet corner to corner.
    points = body.points
    used = sorted({v for step in steps for v in step})
    for a, b in steps:
        along = points[b] - points[a]
        t = (points[used] - points[a]) @ along / (along @ along)
        off = np.linalg.norm(points[used] - points[a] - t[:, None] * along, axis=1)
        assert not np.any((t > 1e-9) & (t < 1 - 1e-9) & (off < 1e-9))
    total, around = np.zeros(3), 0.0
    for s in body.surfaces:
        turned = sum(np.cross(points[a], points[b]) for loop in s.loops for a, b in zip(loop, loop[1:] + loop[:1])) / 2
        assert turned @ np.array(s.normal) == pytest.approx(sum(s.area) / 2, rel=1e-9)
        assert np.linalg.norm(turned) == pytest.approx(sum(s.area) / 2, rel=1e-9)
        total += turned
        around += points[s.loops[0][0]] @ turned / 3
    assert np.abs(total).max() < 1e-12
    cells = 0.0
    for cell in body.cells:
        for loop in cell.faces:
            a = points[loop[0]]
            cells += sum(a @ np.cross(points[p], points[q]) for p, q in zip(loop[1:], loop[2:])) / 6
    middle = sum(body.volume) / 2
    assert around == pytest.approx(middle, rel=1e-9) and cells == pytest.approx(middle, rel=1e-9)
    # Around each corner the surfaces form one closed fan for each part of the body there.
    fans = defaultdict(list)
    for s in body.surfaces:
        for loop in s.loops:
            for before, v, after in zip(loop[-1:] + loop[:-1], loop, loop[1:] + loop[:1]):
                fans[v].append((after, before))
    for v, pairs in fans.items():
        follow = dict(pairs)
        assert len(follow) == len(pairs) and set(follow) == set(follow.values())
        start, at, count = pairs[0][0], follow[pairs[0][0]], 1
        while at != start:
            at, count = follow[at], count + 1
        assert count == len(pairs)


def turned(angles):
    a, b, c = angles
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def moved(plates, change):
    return [ThickPlate(p.key, p.group, change(np.asarray(p.outline, dtype=float)), p.thickness) for p in plates]


def exact_normal(points):
    """The direction of an outline, exactly for the numbers given."""
    given = [tuple(map(Fraction, map(float, p))) for p in points]
    return [sum(p[i] * q[j] - p[j] * q[i] for p, q in zip(given, given[1:] + given[:1])) for i, j in ((1, 2), (2, 0), (0, 1))]


# -- one plate
@pytest.mark.parametrize("angles", [(0, 0, 0), (0.3, 0, 0), (0.3, 1.1, 2.0), (math.pi / 4, 0, 0), (1.5, -0.7, 0.2), (0, 0, 0.5)])
def test_one_plate_turned_any_way_has_area_times_thickness(angles):
    sides, thickness = (0.06, 0.05), 0.012
    plate = rect((0, 0, 0), (sides[0], 0, 0), (sides[0], sides[1], 0), (0, sides[1], 0)) - [0.03, 0.025, 0]
    points = plate @ turned(angles).T
    body = join_plates([ThickPlate("a", "g", points, thickness)], CUBE)
    given = np.array(points)
    area = np.linalg.norm(sum(np.cross(a, b) for a, b in zip(given, np.roll(given, -1, axis=0)))) / 2
    assert body.volume[1] - body.volume[0] <= 1e-15 * body.volume[1]
    assert sum(body.volume) / 2 == pytest.approx(area * thickness, rel=1e-13)
    assert sorted(s.kind for s in body.surfaces) == ["bottom", "edge", "edge", "edge", "edge", "top"]
    top, bottom = ([s for s in body.surfaces if s.kind == kind][0] for kind in ("top", "bottom"))
    normal = np.array(body.plates[0].normal)
    # The largest component is positive. At 45 degrees the last digit of the input, which differs between computers, decides which one that is.
    exact = exact_normal(points)
    sizes = sorted(map(abs, exact))
    near = sizes[1] > 0 and sizes[2] - sizes[1] <= Fraction(1, 10**12) * sizes[2]
    assert near == (angles == (math.pi / 4, 0, 0))
    largest = [i for i in range(3) if abs(exact[i]) >= sizes[2 if not near else 1]]
    assert any(normal[i] > 0 for i in largest) and len(largest) == 1 + near
    assert np.allclose(np.cross(normal, np.array(exact, dtype=float)), 0, atol=1e-15)
    assert top.normal == body.plates[0].normal and np.allclose(bottom.normal, -normal)
    for surface, way in ((top, 1), (bottom, -1)):
        off = (body.points[list(surface.loops[0])] - given.mean(axis=0)) @ normal
        assert np.allclose(off, way * thickness / 2, rtol=0, atol=1e-15)
    assert body.parts == 1 and len(body.cells) == 1 and body.receives == ()
    assert [e.kind for e in body.edges] == ["free"] * 4
    check_closed(body)


@pytest.mark.parametrize("y, z, positive", [(0.02, 0.02, 1), (0.02, -0.02, 1), (0.02 * (1 + 2.0**-52), 0.02, 2), (0.02, 0.02 * (1 + 2.0**-52), 1)])
@pytest.mark.parametrize("backwards", [False, True])
def test_the_last_digit_decides_which_side_is_top_at_45_degrees(y, z, positive, backwards):
    # The largest component of the direction is positive, and the first one if two are equal. No rounding here: the same input on every computer.
    outline = rect((-0.03, -y, -z), (0.03, -y, -z), (0.03, y, z), (-0.03, y, z))
    exact = exact_normal(outline)
    assert positive == max(range(3), key=lambda i: (abs(exact[i]), -i))
    body = join_plates([ThickPlate("a", "g", outline[::-1] if backwards else outline, 0.012)], CUBE)
    top, bottom = ([s for s in body.surfaces if s.kind == kind][0] for kind in ("top", "bottom"))
    assert body.plates[0].normal[positive] > 0 and top.normal == body.plates[0].normal == tuple(-v if v else 0.0 for v in bottom.normal)
    assert sum(body.volume) / 2 == pytest.approx(0.06 * 2 * math.hypot(y, z) * 0.012, rel=1e-13)


def test_volume_of_a_slanted_plate_holds_an_independent_value_with_fifty_digits():
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(50):
        points = [(0.01, 0.02, 0.0), (0.05, 0.02, 0.0), (0.05, 0.04, 0.03), (0.01, 0.04, 0.03)]
        u = [mpmath.mpf(q) - mpmath.mpf(p) for p, q in zip(points[0], points[1])]
        v = [mpmath.mpf(q) - mpmath.mpf(p) for p, q in zip(points[1], points[2])]
        area = mpmath.sqrt(sum((u[i - 2] * v[i - 1] - u[i - 1] * v[i - 2]) ** 2 for i in range(3)))
        exact = area * mpmath.mpf(0.007)
        body = join_plates([ThickPlate("a", "g", points, 0.007)], CUBE)
        assert body.plates[0].moved == 0.0
        assert mpmath.mpf(body.volume[0]) <= exact <= mpmath.mpf(body.volume[1])


def test_one_plate_with_a_notch_is_one_region_on_each_side():
    outline = rect((0, 0, 0), (0.06, 0, 0), (0.06, 0.05, 0), (0.04, 0.05, 0), (0.04, 0.02, 0), (0.02, 0.02, 0),
                   (0.02, 0.05, 0), (0, 0.05, 0))
    body = join_plates([ThickPlate("a", "g", outline, 0.01)], CUBE)
    assert holds(body.volume, (0.06 * 0.05 - 0.02 * 0.03) * 0.01)
    kinds = Counter(s.kind for s in body.surfaces)
    assert kinds == {"top": 1, "bottom": 1, "edge": 8}
    top, = [s for s in body.surfaces if s.kind == "top"]
    assert len(top.loops) == 1 and len(top.loops[0]) == 8 and top.normal == (0.0, 0.0, 1.0)
    check_closed(body)


def test_a_plate_that_a_box_cuts_in_two_is_two_parts():
    outline = rect((-1, -0.05, 0), (1, -0.05, 0), (1, 0.05, 0), (0.15, 0.05, 0), (0.15, -0.02, 0), (-0.15, -0.02, 0),
                   (-0.15, 0.05, 0), (-1, 0.05, 0))
    body = join_plates([ThickPlate("a", "g", outline, 0.01)], JoinBox((0, 0.02, 0), (0.3, 0.02, 0.1)))
    assert body.parts == 2
    assert holds(body.volume, 2 * 0.15 * 0.04 * 0.01)
    check_closed(body)


# -- the square T
def test_square_t_has_the_volume_and_the_surfaces_by_name():
    body = join_plates(t_joint(), CUBE)
    assert holds(body.volume, 0.000552)
    expected = {("flange", "bottom", None): 0.0400, ("flange", "top", None): 0.0384,
                ("web", "top", None): 0.0190, ("web", "bottom", None): 0.0190,
                ("flange", "cut", "xm"): 0.00200, ("flange", "cut", "xp"): 0.00200,
                ("flange", "cut", "ym"): 0.00200, ("flange", "cut", "yp"): 0.00200,
                ("web", "cut", "xm"): 0.00076, ("web", "cut", "xp"): 0.00076, ("web", "cut", "zp"): 0.00160}
    got = by_name(body)
    assert got == pytest.approx(expected, rel=1e-13)
    assert set(got) == set(expected)
    assert all(s.area[1] - s.area[0] <= 1e-15 * s.area[1] for s in body.surfaces)
    assert Counter((s.plate, s.kind) for s in body.surfaces)["flange", "top"] == 2      # left and right of the web
    assert body.receives == (("flange", "web"),) and body.parts == 1
    assert [(e.key, e.kind, e.receiver, e.start, e.end) for e in body.edges] == [
        ("web", "attached", "flange", (-0.1, 0.0, 0.0), (0.1, 0.0, 0.0))]
    assert [(p.name, p.keys, p.group, p.thickness, p.normal, p.moved) for p in body.plates] == [
        ("flange", ("flange",), "f", 0.010, (0.0, 0.0, 1.0), 0.0), ("web", ("web",), "w", 0.008, (0.0, 1.0, 0.0), 0.0)]
    # Nothing but the eight levels of the joint.
    assert set(body.points[:, 1]) == {-0.1, -0.004, 0.004, 0.1} and set(body.points[:, 2]) == {-0.005, 0.005, 0.1}
    check_closed(body)


def test_the_web_goes_to_the_far_side_of_the_flange_where_the_flange_ends():
    # The flange ends 20 mm beside the web; the web is not wider than the flange in x and ends in the box.
    plates = [ThickPlate("flange", "f", rect((-0.05, -1, 0), (0.05, -1, 0), (0.05, 1, 0), (-0.05, 1, 0)), 0.01),
              ThickPlate("web", "w", rect((-0.05, 0, 0), (0.05, 0, 0), (0.05, 0, 1), (-0.05, 0, 1)), 0.008)]
    body = join_plates(plates, CUBE)
    assert holds(body.volume, 0.1 * 0.2 * 0.01 + 0.1 * 0.008 * 0.095)
    # End to end flush: the end of the web and the end of the flange are two surfaces in one plane.
    ends = [s for s in body.surfaces if s.kind == "edge" and abs(s.normal[0]) == 1]
    assert Counter(s.plate for s in ends) == {"flange": 2, "web": 2}
    check_closed(body)


def test_signature_does_not_depend_on_how_the_plates_are_written():
    first = join_plates(t_joint(), CUBE)
    assert len(first.signature) == 64
    for order in (1, -1):
        for start in range(4):
            plates = [ThickPlate(p.key, p.group, np.roll(p.outline, start, axis=0)[::order], p.thickness)
                      for p in t_joint()][::order]
            again = join_plates(plates, CUBE)
            assert again.signature == first.signature
            assert again.points.tobytes() == first.points.tobytes()
            assert (again.cells, again.surfaces, again.edges, again.volume) == (
                first.cells, first.surfaces, first.edges, first.volume)
    other = join_plates(t_joint(tw=math.nextafter(0.008, 1)), CUBE)
    assert other.signature != first.signature


def test_moved_body_has_the_same_surfaces():
    first = join_plates(t_joint(), CUBE)
    for shift in ((0.1, 0.2, 0.3), (700.1, -1.0 / 3.0, 12.7)):
        shift = np.array(shift)
        body = join_plates(moved(t_joint(), lambda p: p + shift), JoinBox(tuple(shift), (H, H, H)))
        assert by_name(body) == pytest.approx(by_name(first), rel=1e-9)
        assert body.cells == first.cells
        assert [(s.plate, s.kind, s.side, s.loops) for s in body.surfaces] == [
            (s.plate, s.kind, s.side, s.loops) for s in first.surfaces]
        assert np.abs(body.points - shift - first.points).max() < 1e-12
        check_closed(body)


QUARTERS = [np.array(m) for m in
            {tuple(map(tuple, np.round(turned((i * math.pi / 2, j * math.pi / 2, k * math.pi / 2))).astype(int).tolist()))
             for i in range(4) for j in range(4) for k in range(4)}]


def test_quarter_turns_give_the_same_surfaces_when_sides_are_matched():
    first = by_name(join_plates(t_joint(), CUBE))
    assert len(QUARTERS) == 24
    for turn in QUARTERS:
        body = join_plates(moved(t_joint(), lambda p: p @ turn.T), CUBE)
        back = {}
        for (plate, kind, side), area in by_name(body).items():
            if side is not None:
                out = np.zeros(3)
                out["xyz".index(side[0])] = 1 if side[1] == "p" else -1
                out = turn.T @ out
                axis = int(np.argmax(np.abs(out)))
                side = "xyz"[axis] + ("p" if out[axis] > 0 else "m")
            if kind in ("top", "bottom"):                             # top faces the positive global axis
                normal = np.array([p.normal for p in body.plates if p.name == plate][0]) * (1 if kind == "top" else -1)
                kind = "top" if (turn.T @ normal).sum() > 0 else "bottom"
            back[plate, kind, side] = area
        assert back == pytest.approx(first, rel=1e-13)
        check_closed(body)


def test_the_box_can_have_three_sizes():
    body = join_plates(t_joint(), JoinBox((0, 0, 0), (0.03, 0.1, 0.2)))
    assert holds(body.volume, 0.06 * 0.2 * 0.01 + 0.06 * 0.008 * 0.195)


def test_coordinates_that_differ_by_rounding_only_give_the_plain_joint():
    noise = np.random.default_rng(1)
    plates = moved(t_joint(size=0.05), lambda p: p + noise.uniform(-2e-17, 2e-17, p.shape) * (p != 0))
    body, plain = join_plates(plates, CUBE), join_plates(t_joint(size=0.05), CUBE)
    assert [(s.plate, s.kind, s.side, s.loops) for s in body.surfaces] == [
        (s.plate, s.kind, s.side, s.loops) for s in plain.surfaces]
    # Edge against the 1 micrometre rule: the weld line of the web is 0.8 micrometre off the middle of the flange.
    web = rect((-1, 0, 8e-6), (1, 0, -8e-6), (1, 0, 1), (-1, 0, 1))
    body = join_plates([t_joint()[0], ThickPlate("web", "w", web, 0.008)], CUBE)
    assert body.receives == (("flange", "web"),)
    check_closed(body)


def test_a_result_cannot_be_changed_and_survives_a_process():
    body = join_plates(t_joint(), CUBE)
    with pytest.raises(AttributeError):
        body.parts = 2
    with pytest.raises(ValueError):
        body.points[0, 0] = 1.0
    with pytest.raises(ValueError):
        body.points.flags.writeable = True
    error = pickle.loads(pickle.dumps(JoinRefused("UNDECIDED", "why", {"key": "a"})))
    assert (error.code, error.message, error.details) == ("UNDECIDED", "why", {"key": "a"})


def test_a_joint_turned_to_no_axis_with_flush_ends_has_no_strips_of_rounding():
    random, first = np.random.default_rng(3), None
    for _ in range(8):
        turn, shift = turned(random.uniform(0, 6, 3)), random.uniform(-3, 3, 3)
        body = join_plates(moved(t_joint(size=0.05), lambda p: p @ turn.T + shift), JoinBox(tuple(shift), (H, H, H)))
        assert sum(body.volume) / 2 == pytest.approx(0.1 * 0.1 * 0.01 + 0.1 * 0.008 * 0.045, rel=1e-12)
        assert len(body.surfaces) == 12 and max(p.moved for p in body.plates) < 1e-14
        check_closed(body)


def slanted_web(degrees, *places):
    """Corners (along the weld, up the web) of a web on z = 0."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return ThickPlate("web", "w", np.array([(x, u * c, u * s) for x, u in places]), 0.024)


def test_a_notch_far_from_the_box_changes_nothing():
    # The prototype was 4e-4 off here: it took the web on to the far side in triangles, which left wedges between them.
    flange = ThickPlate("flange", "f", t_joint()[0].outline, 0.007)
    plain = slanted_web(30, (-0.07, 0), (0.07, 0), (0.07, 1), (-0.07, 1))
    notched = slanted_web(30, (-0.07, 0), (0.07, 0), (0.07, 1), (0.014, 1), (0.014, 0.4), (-0.014, 0.4), (-0.014, 1), (-0.07, 1))
    one, two = (join_plates([flange, web], CUBE) for web in (plain, notched))
    assert sum(two.volume) == pytest.approx(sum(one.volume), rel=1e-13)
    check_closed(two)


def test_a_web_on_two_feet_is_taken_on_under_both():
    # Square web with an opening at the weld: two attached sides, by hand.
    web = ThickPlate("web", "w", np.array([(x, 0, z) for x, z in ((-0.06, 0), (-0.02, 0), (-0.02, 0.03), (0.01, 0.03), (0.01, 0),
                                                                  (0.06, 0), (0.06, 0.06), (-0.06, 0.06))]), 0.008)
    body = join_plates([t_joint()[0], web], CUBE)
    assert [e.kind for e in body.edges].count("attached") == 2
    assert holds(body.volume, 0.04 * 0.01 + 0.008 * (0.12 * 0.03 + 0.09 * 0.025))
    check_closed(body)


# -- refused by name
def plate(*corners, thickness=0.02, key="a", group=None):
    return ThickPlate(key, group or key, rect(*corners), thickness)


def ending(end, thickness=0.02):
    return plate((-1, -1, 0), (end, -1, 0), (end, 1, 0), (-1, 1, 0), thickness=thickness)


@pytest.mark.parametrize("off", [0.0, 5e-7, -5e-7, -1e-5, -4e-4, 1e-5])
def test_a_plate_that_ends_at_a_box_side_is_refused(off):
    assert refused([ending(0.1 + off)]) == "SURFACE_ALONG_CUBE_WALL"


def test_a_plate_that_ends_clear_of_the_box_side_is_ordinary():
    sides = [{s.side for s in join_plates([ending(end)], CUBE).surfaces} - {None} for end in (0.095, 0.105)]
    assert sides == [{"xm", "ym", "yp"}, {"xm", "xp", "ym", "yp"}]
    assert refused([ending(0.095)], rules=JoinRules(box_clearance=0.06)) == "SURFACE_ALONG_CUBE_WALL"


@pytest.mark.parametrize("z, code", [(0.1, "PLATE_IN_CUBE_WALL"), (0.095, "PLATE_IN_CUBE_WALL"), (-0.0901, "PLATE_IN_CUBE_WALL"),
                                     (0.0899995, "SURFACE_ALONG_CUBE_WALL"), (0.0897, "SURFACE_ALONG_CUBE_WALL"),
                                     (0.103, "PLATE_GRAZES_CUBE"), (0.1101, "PLATE_GRAZES_CUBE")])
def test_a_plate_along_a_box_side_is_refused(z, code):
    web = plate((-1, 0, z), (1, 0, z), (1, 0, z - 1), (-1, 0, z - 1), thickness=0.01, key="web")
    assert refused([plate((-1, -1, z), (1, -1, z), (1, 1, z), (-1, 1, z)), web]) == code


def test_a_plate_well_outside_the_box_is_left_out():
    far = plate((-1, -1, 0.5), (1, -1, 0.5), (1, 1, 0.5), (-1, 1, 0.5), key="far")
    assert join_plates([*t_joint(), far], CUBE).signature == join_plates(t_joint(), CUBE).signature
    assert refused([far]) == "EMPTY_CUBE"
    assert refused([]) == "EMPTY_CUBE"


def test_bad_outlines_are_refused():
    square = [(0, 0, 0), (0.05, 0, 0), (0.05, 0.05, 0), (0, 0.05, 0)]
    for outline, code in (
            (square[:2], "DEGENERATE_FACE"), ([*square, square[0]], "DEGENERATE_FACE"),
            ([square[0], square[2], square[1], square[3]], "DEGENERATE_FACE"),
            ([(0, 0, 0), (0.05, 0, 0), (0.02, 0, 0)], "DEGENERATE_FACE"),
            ([(0, 0, 0), (0.06, 0, 0), (0.06, 0.04, 0), (0.03, 0, 0), (0, 0.04, 0)], "DEGENERATE_FACE"),
            ([(0, 0), (1, 0), (1, 1)], "DEGENERATE_FACE"), ([*square[:3], (0, math.nan, 0)], "DEGENERATE_FACE"),
            ([*square[:3], (0, 0.05, 1j)], "DEGENERATE_FACE"),
            (np.ma.masked_equal(np.array(square), 0.05), "DEGENERATE_FACE"),
            ([square, [(0.01, 0.01, 0), (0.02, 0.01, 0), (0.02, 0.02, 0)]], "UNSUPPORTED_OUTLINE"),
            ([square, square], "UNSUPPORTED_OUTLINE"), ([object(), object(), object()], "UNSUPPORTED_OUTLINE"),
            ([*square[:2], (0.05, 0.05, 0.001), square[3]], "NONPLANAR_FACE")):
        assert refused([ThickPlate("a", "g", outline, 0.01)]) == code, outline
    for thickness in (0, -0.01, math.inf, math.nan, True, "1", None):
        assert refused([ThickPlate("a", "g", square, thickness)]) == "SECTION_INVALID"
    assert refused([*t_joint(), t_joint()[1]]) == "DUPLICATE_KEY"


def test_bad_boxes_are_refused():
    for box in (JoinBox((0, 0), (1, 1, 1)), JoinBox((0, 0, 0), (1, 0, 1)), JoinBox((0, 0, math.nan), (1, 1, 1)),
                JoinBox((0, 0, 0), (1, -1, 1)), JoinBox((0, 0, 0), 1.0)):
        assert refused(t_joint(), box) == "INVALID_BOX"
    for clearance in (0.004, 1.0, math.nan, True):
        with pytest.raises(JoinRefused):
            JoinRules(box_clearance=clearance)
    with pytest.raises(TypeError):
        JoinRules(on_plane=1.0)


def test_a_notch_in_the_flange_under_the_web_is_refused():
    flange = rect((-1, -1, 0), (1, -1, 0), (1, 1, 0), (0.04, 1, 0), (0.04, -0.05, 0), (0.02, -0.05, 0), (0.02, 1, 0), (-1, 1, 0))
    assert refused([ThickPlate("flange", "f", flange, 0.01), t_joint()[1]]) == "PARTIAL_JUNCTION"


def test_short_edges_on_another_plate_are_refused():
    for half, start in ((0.1, 0.1 - 5e-6), (2.0, 2.0 - 1e-9)):
        plates = [plate((-3, -3, 0), (4, -3, 0), (4, 3, 0), (-3, 3, 0), thickness=0.01, key="flange"),
                  plate((start, 0, 0), (3, 0, 0), (3, 0, 3), (start, 0, 3), thickness=0.008, key="web")]
        assert refused(plates, JoinBox((0, 0, 0), (half,) * 3)) == "SHORT_JUNCTION_EDGE"


@pytest.mark.parametrize("shift", [0.0, 0.1, 0.3, 1.0 / 3.0, 700.1])
def test_an_edge_that_meets_the_box_in_one_point_is_free(shift):
    plates = [plate((2, 0, 0), (3, 0, 0), (3, 0, 1), (1.5, 0, 1), thickness=0.008, key="web"),
              plate((-3, -3, 0), (0, -3, 0), (0, 3, 0), (-3, 3, 0), thickness=0.01, key="flange")]
    body = join_plates(moved(plates, lambda p: p + [shift, 0, 0]), JoinBox((shift, 0, 0), (2, 2, 2)))
    assert {e.kind for e in body.edges} == {"free"} and body.parts == 2
    assert sum(body.volume) / 2 == pytest.approx(2 * 4 * 0.01 + 0.25 * 0.008, rel=1e-9)


def test_plates_that_cross_or_end_on_each_other_without_an_owner_are_refused():
    crossing = plate((-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1), key="web")
    assert refused([t_joint()[0], crossing]) == "AMBIGUOUS_OVERLAP"
    one = plate((-1, 0, 0), (1, 0, 0), (1, 1, 0), (-1, 1, 0), key="one")
    two = plate((-1, 0, 0), (1, 0, 0), (1, 0, 1), (-1, 0, 1), key="two")
    assert refused([one, two]) == "JUNCTION_CYCLE"


def test_two_plates_that_touch_along_an_edge_only_are_two_bodies():
    # Two square bars, corner to corner.
    one = plate((-1, -0.02, -0.005), (1, -0.02, -0.005), (1, 0, -0.005), (-1, 0, -0.005), thickness=0.01, key="one")
    two = plate((-1, 0, 0.005), (1, 0, 0.005), (1, 0.02, 0.005), (-1, 0.02, 0.005), thickness=0.01, key="two")
    body = join_plates([one, two], CUBE)
    assert body.parts == 2 and holds(body.volume, 2 * 0.2 * 0.02 * 0.01)


def test_an_edge_level_with_a_plate_beside_it_is_free():
    # In the plane of the flange, but not on the flange (review round 1). The prototype refused it as PARTIAL_JUNCTION.
    flange = plate((-0.05, -0.05, 0), (0.05, -0.05, 0), (0.05, 0.05, 0), (-0.05, 0.05, 0), thickness=0.01, key="flange", group="f")
    beside = plate((0.06, 0, 0), (0.09, 0, 0), (0.09, 0, 0.05), (0.06, 0, 0.05), thickness=0.008, key="beside")
    body = join_plates([flange, beside], CUBE)
    assert body.parts == 2 and body.receives == () and holds(body.volume, 0.1 * 0.1 * 0.01 + 0.03 * 0.05 * 0.008)
    web = plate((-0.05, 0.01, 0), (0.05, 0.01, 0), (0.05, 0.01, 0.05), (-0.05, 0.01, 0.05), thickness=0.008, key="web")
    assert join_plates([flange, beside, web], CUBE).receives == (("flange", "web"),)
    # Beside the flange by less than half its own thickness: they share material, and nobody owns it.
    close = plate((-0.05, 0.052, 0), (0.05, 0.052, 0), (0.05, 0.052, 0.05), (-0.05, 0.052, 0.05), thickness=0.008, key="close")
    assert refused([flange, close]) == "AMBIGUOUS_OVERLAP"


def test_a_short_piece_of_an_edge_beside_a_plate_is_free():
    # Level with the flange and beside it, and the box leaves 5 micrometres of it (review round 2).
    flange = plate((-0.05, -0.05, 0), (0.05, -0.05, 0), (0.05, 0.05, 0), (-0.05, 0.05, 0), thickness=0.01, key="flange")
    web = plate((0.099995, 0.065, 0), (0.14, 0.065, 0), (0.14, 0.065, 0.05), (0.06, 0.065, 0.05), thickness=0.008, key="web")
    body = join_plates([flange, web], CUBE)
    assert body.parts == 2 and body.receives == () and holds(body.volume, 0.1 * 0.1 * 0.01 + (0.04 + 5e-6) / 2 * 0.05 * 0.008, 1e-9)


def test_extra_corners_on_straight_sides_change_nothing():
    # A skew web on a flange, its welded side in two or three pieces (review round 3); then any side of any joint.
    flange = plate((0, -0.06, 0), (0.18, -0.06, 0), (0.18, 0.06, 0), (0, 0.06, 0), thickness=0.016, key="flange")
    corners = [(0.05, 0, 0), (0.065, 0, 0), (0.17, 0, 0.03), (0.155, 0, 0.03)]
    def web(*more):
        return plate(corners[0], *more, *corners[1:], thickness=0.008, key="web")
    box = JoinBox((0, 0, 0), (0.25,) * 3)
    whole = join_plates([flange, web()], box)
    assert holds(whole.volume, 0.18 * 0.12 * 0.016 + 0.015 * 0.022 * 0.008, 1e-9)
    for more in ([(0.057, 0, 0)], [(0.0501, 0, 0), (0.0649, 0, 0)], [(0.057, 0, 4e-7)], [(0.057, 0, -4e-7)]):
        split = join_plates([flange, web(*more)], box)
        assert sum(split.volume) == pytest.approx(sum(whole.volume), rel=1e-6) and split.receives == whole.receives
        assert (split.signature == whole.signature) == (more[0][2] == 0)

    random = np.random.default_rng(3)
    for _ in range(10):
        turned = np.linalg.qr(random.normal(size=(3, 3)))[0] if random.random() < 0.5 else np.eye(3)
        slope = math.radians(random.uniform(25, 155))
        up = np.array([0, math.cos(slope), math.sin(slope)])
        at = [np.array([x, 0, 0]) + h * up for x, h in ((-0.05, 0), (0.05, 0), (0.05 + random.uniform(-0.04, 0.04), 0.06), (-0.05 + random.uniform(-0.04, 0.04), 0.06))]
        outlines = [rect((-0.08, -0.07, 0), (0.08, -0.07, 0), (0.08, 0.07, 0), (-0.08, 0.07, 0)), np.array(at)]
        bodies = []
        for count in (0, 1, 2):
            plates = []
            for key, t, outline in zip("ab", (0.012, 0.008), outlines):
                new = []
                for p, q in zip(outline, np.roll(outline, -1, axis=0)):
                    new += [p, *(p + share * (q - p) for share in sorted(random.uniform(0.1, 0.9, size=count)))]
                plates.append(ThickPlate(key, key, np.array(new) @ turned.T, t))
            bodies.append(join_plates(plates, CUBE))
        for body in bodies[1:]:
            assert sum(body.volume) == pytest.approx(sum(bodies[0].volume), rel=1e-9)
            assert by_name(body) == pytest.approx(by_name(bodies[0]), rel=1e-6, abs=1e-12)
            check_closed(body)


def test_extra_corners_do_not_change_a_side_that_leaves_the_box_or_the_other_plate():
    # Review round 4. A weld across the diagonal of a flange, with a corner where it crosses the box wall.
    box = JoinBox((0, 0, 0), (0.125, 0.25, 0.25))
    flange = plate((-0.1875, -0.21875, 0), (0.1875, 0.15625, 0), (0.1875, 0.19140625, 0), (-0.1875, -0.18359375, 0), thickness=0.015625, key="f")
    def diagonal(*more):
        return plate((-0.0625, -0.0625, 0), *more, (0.1875, 0.1875, 0), (0.1875, 0.1875, 0.0625), (-0.0625, -0.0625, 0.0625), thickness=0.015625, key="w")
    whole = join_plates([flange, diagonal()], box)
    for at in (0.125, 0.1249, 0.1251, 0.17):
        assert join_plates([flange, diagonal((at, at, 0))], box).signature == whole.signature
        nearly = join_plates([flange, diagonal((at, at, 3e-7))], box)          # not straight, but on the flange
        assert nearly.signature != whole.signature and sum(nearly.volume) == pytest.approx(sum(whole.volume), rel=1e-5)
    # A corner 5 micrometres from the end, and one where the flange ends: as without them.
    def web(*more):
        return plate((-0.0625, 0, 0), *more, (0.0625, 0, 0), (0.0625, 0, 0.0625), (-0.0625, 0, 0.0625), thickness=0.008, key="w")
    for right, at in ((0.09, -0.0625 + 5e-6), (0.0, 2e-6), (0.0, 0.0), (0.0, -0.01)):
        flange = plate((-0.09, -0.06, 0), (right, -0.06, 0), (right, 0.06, 0), (-0.09, 0.06, 0), thickness=0.016, key="f")
        if right:
            assert join_plates([flange, web((at, 0, 0))], CUBE).signature == join_plates([flange, web()], CUBE).signature
        else:
            assert refused([flange, web((at, 0, 0))]) == refused([flange, web()]) == "PARTIAL_JUNCTION"


def test_nearly_straight_corners_are_real_ones():
    # 1e-8 m is the limit, and many small turns in a row are not one straight side.
    arc = [(0.05 * math.cos(a), 0.05 * math.sin(a), 0) for a in np.linspace(0, 2 * math.pi, 4001)[:-1:8]]
    body = join_plates([plate(*arc)], CUBE)
    assert len(body.edges) == len(arc)
    # Each corner of this one is nearly straight, and the whole side is not: no corner may end up more than 1e-8 m off.
    gentle = [(x, -0.05 - 1e-9 * (1 - (20 * x) ** 2) * 1000, 0) for x in np.linspace(-0.05, 0.05, 41)]
    body = join_plates([plate(*gentle, (0.05, 0.05, 0), (-0.05, 0.05, 0))], CUBE)
    area = sum((a[0] * b[1] - a[1] * b[0]) / 2 for a, b in zip(gentle + [(0.05, 0.05), (-0.05, 0.05)], gentle[1:] + [(0.05, 0.05), (-0.05, 0.05), gentle[0]]))
    assert 7 < len(body.edges) < 43 and 0 < body.plates[0].moved <= 1.02e-8
    assert abs(sum(body.volume) / 2 / 0.02 - area) <= 1e-8 * 0.1
    # A straight corner close beside a real one that is nearly straight (review round 5).
    flange, bent = plate((-0.09, -0.06, 0), (0.09, -0.06, 0), (0.09, 0.06, 0), (-0.09, 0.06, 0), key="f"), 2.0**-20
    outlines = [[(-0.0625, 0, 0), *more, (0, 0, bent), (0.0625, 0, 0), (0.0625, 0, 0.0625), (-0.0625, 0, 0.0625)]
                for more in ([], [(-2.0**-17, 0, bent * (1 - 2.0**-13))])]
    one, two = (join_plates([flange, plate(*outline, key="w")], CUBE) for outline in outlines)
    assert one.signature == two.signature and len(one.edges) == 4 + 5
    for off, sides in ((9e-9, 4), (1.1e-8, 5)):
        body = join_plates([plate((-0.05, -0.05, 0), (0, -0.05 - off, 0), (0.05, -0.05, 0), (0.05, 0.05, 0), (-0.05, 0.05, 0))], CUBE)
        assert len(body.edges) == sides and body.plates[0].moved == pytest.approx(off if sides == 4 else 0, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("turn", range(6))
def test_a_web_round_the_inner_corner_of_two_plates(turn):
    # Two welds meet at an inner corner of the web; the corner belongs to both other plates.
    flange = plate((0, -0.05, 0), (0.09, -0.05, 0), (0.09, 0.05, 0), (0, 0.05, 0), thickness=0.016, key="f")
    back = plate((0, -0.06, -0.09), (0, 0.06, -0.09), (0, 0.06, 0.09), (0, -0.06, 0.09), thickness=0.012, key="b")
    corners = [(-0.06, 0, -0.06), (0, 0, -0.06), (0, 0, 0), (0.06, 0, 0), (0.06, 0, 0.06), (-0.06, 0, 0.06)]
    web = plate(*corners[turn:], *corners[:turn], thickness=0.008, key="w")
    body = join_plates([flange, back, web], CUBE)
    middle = 0.12 * 0.18 * 0.012 + (0.09 - 0.006) * 0.1 * 0.016
    left, right = 0.054 * 0.12 * 0.008, 0.054 * 0.052 * 0.008                    # the web beside the back plate, and above the flange
    assert body.parts == 1 and holds(body.volume, middle + left + right, 1e-9)
    assert body.receives == (("b", "f"), ("b", "w"), ("f", "w"))
    check_closed(body)


def test_a_shallow_notch_in_a_thick_slanted_web():
    # The web reaches through the flange beside the notch too: it ends on the far side of the flange along its whole length.
    flange = plate((-0.2, -0.2, 0), (0.2, -0.2, 0), (0.2, 0.2, 0), (-0.2, 0.2, 0), thickness=0.008, key="f")
    feet = [(-0.0625, 0), (-0.03125, 0), (-0.03125, 0.002), (0.03125, 0.002), (0.03125, 0), (0.0625, 0), (0.0625, 0.0625), (-0.0625, 0.0625)]
    body = join_plates([flange, plate(*((x, z, z) for x, z in feet), thickness=0.032, key="w")], JoinBox((0, 0, 0), (0.25,) * 3))
    check_closed(body)
    assert body.parts == 1 and body.receives == (("f", "w"),)
    step = 1e-4
    along, off = np.meshgrid(np.arange(-0.05, 0.0625 * math.sqrt(2), step) + step / 2, np.arange(-0.016, 0.016, step) + step / 2)
    above = ((along + off) / math.sqrt(2) > 0.004) & (along < 0.0625 * math.sqrt(2))   # up the web, and through its thickness
    area = above.sum() * step**2, (above & (along > 0.002 * math.sqrt(2))).sum() * step**2
    assert sum(body.volume) / 2 == pytest.approx(0.4 * 0.4 * 0.008 + 0.0625 * sum(area), rel=2e-4)


def test_a_slanted_web_with_shoulders_beside_the_flange():
    # The foot ends on the far side of the flange; the shoulders beside the flange keep their whole thickness (review round 5).
    flange = plate((-0.03125, -0.125, 0), (0.03125, -0.125, 0), (0.03125, 0.125, 0), (-0.03125, 0.125, 0), thickness=0.008, key="f")
    outline = [(-0.0625, 0.002), (-0.03125, 0.002), (-0.03125, 0), (0.03125, 0), (0.03125, 0.002), (0.0625, 0.002), (0.0625, 0.0625), (-0.0625, 0.0625)]
    for turn in range(0, 8, 3):
        web = plate(*((x, z, z) for x, z in outline[turn:] + outline[:turn]), thickness=0.032, key="w")
        body = join_plates([flange, web], JoinBox((0, 0, 0), (0.25,) * 3))
        check_closed(body)
        under = by_name(body)["f", "bottom", None]
        step = 1e-4
        along, off = np.meshgrid(np.arange(-0.05, 0.0625 * math.sqrt(2), step) + step / 2, np.arange(-0.016, 0.016, step) + step / 2)
        inside = along < 0.0625 * math.sqrt(2)
        foot = (((along + off) / math.sqrt(2) > 0.004) & inside).sum() * step**2
        shoulder = 0.0605 * math.sqrt(2) * 0.032
        assert under == pytest.approx(0.0625 * 0.25, rel=1e-9)
        assert sum(body.volume) / 2 == pytest.approx(0.0625 * 0.25 * 0.008 + 0.0625 * (foot + shoulder), rel=2e-4)


def half_turned(plates):
    return [ThickPlate(p.key, p.group, np.array(p.outline) * [-1, -1, 1], p.thickness) for p in plates]


def slanted(points, thickness):
    """A web at 45 degrees from corners (along the weld, height)."""
    return plate(*((x, z, z) for x, z in points), thickness=thickness, key="w")


def across(key, start, end, thickness, z=0.0):
    return plate((start, -0.1, z), (end, -0.1, z), (end, 0.1, z), (start, 0.1, z), thickness=thickness, key=key)


WIDE = JoinBox((0, 0, 0), (0.25,) * 3)


def test_a_slanted_web_on_two_flanges_with_their_far_sides_in_one_plane():
    # Review round 6: only one of the two was taken into account.
    plates = [across("l", -0.08, -0.01, 0.01), across("r", 0.01, 0.08, 0.02, 0.005),
              slanted([(-0.06, 0), (-0.02, 0), (-0.02, 0.032), (0.02, 0.032), (0.02, 0.005), (0.06, 0.005), (0.06, 0.08), (-0.06, 0.08)], 0.04)]
    # Above a flange with its top at z = h, a strip of web of width b holds b * t * sqrt(2) * (height - h).
    web = 0.04 * 0.04 * math.sqrt(2) * ((0.08 - 0.005) + (0.08 - 0.015) + (0.08 - 0.032))
    for given in (plates, half_turned(plates)):
        body = join_plates(given, WIDE)
        check_closed(body)
        assert holds(body.volume, 0.07 * 0.2 * (0.01 + 0.02) + web)
        names = by_name(body)
        assert names["l", "bottom", None] == pytest.approx(0.014, rel=1e-12) == names["r", "bottom", None]


def test_a_slanted_web_with_a_shoulder_that_goes_down_beside_the_flange():
    # Review round 6: refused. Under the flange nothing is left; beside it the web ends on its own outline and not on the far side.
    plates = [across("f", -0.075, 0, 0.008),
              slanted([(-0.06, 0), (0, 0), (0.04, -0.01), (0.075, -0.01), (0.075, 0.016), (-0.06, 0.022)], 0.032)]

    def top(x):
        return 0.022 - 0.006 * (x + 0.06) / 0.135

    above = 0.06 * (top(-0.03) - 0.004)
    beside = 0.075 * top(0.0375) + 0.04 * 0.005 + 0.035 * 0.01
    for given in (plates, half_turned(plates)):
        body = join_plates(given, WIDE)
        check_closed(body)
        assert holds(body.volume, 0.075 * 0.2 * 0.008 + 0.032 * math.sqrt(2) * (above + beside))
        assert body.receives == (("f", "w"),) and by_name(body)["f", "bottom", None] == pytest.approx(0.015, rel=1e-12)


@pytest.mark.parametrize("side", [1, -1])
def test_a_slanted_web_that_ends_on_a_flange_and_goes_on_through_it_beside_that(side):
    # Review round 7: refused. Left of the step nothing is under the flange; right of it the web goes on with its whole thickness.
    web = plate(*((x, z, side * z) for x, z in [(-0.06, 0), (0, 0), (0, -0.01), (0.06, -0.01), (0.06, 0.04), (-0.06, 0.04)]), thickness=0.032, key="w")
    body = join_plates([across("f", -0.075, 0.075, 0.008), web], WIDE)
    check_closed(body)
    assert holds(body.volume, 0.0004534867529817257)                   # the reviewer's integration over cross-sections
    assert body.parts == 1 and body.receives == (("f", "w"),)


def by_columns(outline, flange, tf, tw, angle, columns=1500, across_it=121):
    """Volume of a web (corners: along the weld, up the web) and a flange, calculated without the package: lines through the web along its height
    for columns along the weld and across the thickness. Sides that start at a weld must be upright or go down."""
    sine, cosine = math.sin(angle), math.cos(angle)
    steps = list(zip(outline, outline[1:] + outline[:1]))
    welds = [(p[0], q[0]) for p, q in steps if p[1] == q[1] == 0]
    places = sorted({p[0] for p in outline} | set(flange))
    off = ((np.arange(across_it) + 0.5) / across_it - 0.5) * tw
    above, below = (tf / 2 - off * cosine) / sine, (-tf / 2 - off * cosine) / sine      # where a line leaves the flange
    total = 0.0
    for a, b in zip(places, places[1:]):
        count = max(4, int(columns * (b - a) / (places[-1] - places[0])))
        for x in a + (np.arange(count) + 0.5) * (b - a) / count:
            ends = sorted(p[1] + (x - p[0]) * (q[1] - p[1]) / (q[0] - p[0]) for p, q in steps if (p[0] > x) != (q[0] > x))
            over, welded = flange[0] < x < flange[1], any(p < x < q for p, q in welds)
            length = np.zeros(across_it)
            goes_on = any(low < -1e-9 for low in ends[::2])
            for low, high in zip(ends[::2], ends[1::2]):
                low = np.minimum(low, below) if welded and abs(low) < 1e-9 else np.full(across_it, low)
                if not over:
                    length += high - low
                    continue
                length += np.maximum(0, high - np.maximum(low, above))
                if goes_on:
                    length += np.maximum(0, np.minimum(high, below) - low)
            total += length.mean() * tw * (b - a) / count
    return total + (flange[1] - flange[0]) * 0.3 * tf


# Cosine and sine as fixed numbers: their last digit differs between computers, and some of the webs below are refused (UNDECIDED) when it does.
SLOPES = {30: (0.8660254037844387, 0.49999999999999994), 60: (0.5000000000000001, 0.8660254037844386), 90: (6.123233995736766e-17, 1.0), 120: (-0.4999999999999998, 0.8660254037844387)}


@pytest.mark.parametrize("degrees, outline, flange, tf, tw", [
    (60, [(-0.06, 0), (0, 0), (0, 0.02), (0.05, 0.02), (0.05, 0.1), (-0.06, 0.1)], (-0.06, 0), 0.0082, 0.0344),
    (60, [(-0.06, 0), (0, 0), (0, 0.004), (0.05, 0.004), (0.05, 0.1), (-0.06, 0.1)], (-0.07, 0.06), 0.0082, 0.0344),
    (90, [(-0.06, 0), (0, 0), (0, -0.03), (0.05, -0.03), (0.05, 0.1), (-0.06, 0.1)], (-0.07, 0.06), 0.012, 0.008),
    (30, [(-0.06, -0.0045), (-0.0347, -0.0045), (-0.0347, 0), (-0.0012, 0), (-0.0012, 0.1), (-0.06, 0.1)], (-0.0347, 0.0116), 0.0162, 0.0389),
    (120, [(-0.06, 0), (-0.0251, 0), (-0.0251, -0.0355), (-0.0025, -0.0355), (-0.0025, 0.0159), (0.0265, 0.0159), (0.0265, 0), (0.0569, 0),
           (0.0569, 0.1), (-0.06, 0.1)], (-0.06, 0.0673), 0.012, 0.0315),
    (120, [(-0.06, 0), (-0.038, 0), (-0.0355, -0.017), (-0.013, -0.017), (-0.013, 0.1), (-0.06, 0.1)], (-0.0837, -0.015), 0.0057, 0.0354)])
def test_notches_shoulders_and_parts_that_go_through_against_a_separate_calculation(degrees, outline, flange, tf, tw):
    angle = math.radians(degrees)
    wanted = by_columns(outline, flange, tf, tw, angle)
    base = plate((flange[0], -0.15, 0), (flange[1], -0.15, 0), (flange[1], 0.15, 0), (flange[0], 0.15, 0), thickness=tf, key="f")
    along, up = SLOPES[degrees]
    web = ThickPlate("w", "w", [(x, u * along, u * up) for x, u in outline], tw)
    for given in ([base, web], half_turned([base, web])):
        body = join_plates(given, JoinBox((0, 0, 0), (0.3,) * 3))
        check_closed(body)
        assert sum(body.volume) / 2 == pytest.approx(wanted, rel=2e-4)


def test_bounds_hold_also_when_corners_of_the_body_become_one():
    # Review round 7: two corners 4e-11 m apart became one, and the bounds were those from before.
    off = 2.0**-35
    flat = plate((-0.25, -0.25, 0), (0.5 - off, -0.25, 0), (-0.25, 0.5 - off, 0), thickness=0.015625, key="a")
    body = join_plates([flat], JoinBox((0, 0, 0), (0.125,) * 3))
    before, after = Fraction(1, 1024) - Fraction(off) ** 2 / 128, Fraction(1, 1024) - Fraction(off) / 512
    assert body.volume[0] <= after < before <= body.volume[1] and body.volume[1] - body.volume[0] < 2e-8 * body.volume[0]
    assert off * math.sqrt(2) <= body.plates[0].moved < 2 * off


def test_areas_hold_and_bounds_stay_narrow_when_corners_become_one():
    # Review round 8.
    half, off, thick = 2.0**-14, 2.0**-34, 2.0**-6
    flat = ThickPlate("a", "a", [(-2 * half, -2 * half, 0), (4 * half - off, -2 * half, 0), (-2 * half, 4 * half - off, 0)], thick)
    body = join_plates([flat], JoinBox((0, 0, 0), (half, half, 0.125)))
    low, high = next(s.area for s in body.surfaces if s.side == "xp")
    assert Fraction(low) ** 2 <= Fraction(thick) ** 2 * (4 * Fraction(half) ** 2 + Fraction(off) ** 2) <= Fraction(high) ** 2
    flat = ThickPlate("a", "a", [(0.8, 0.8, 0), (1.4, 0.8, 0), (0.8, 1.4, 0)], 0.003)
    body = join_plates([flat], JoinBox((1, 1, 0), (0.1, 0.1, 0.125)))
    assert holds(body.volume, 0.2 * 0.2 * 0.003) and body.volume[1] - body.volume[0] <= 1e-12 * body.volume[0]


def test_moved_is_never_less_than_the_move():
    # Review round 7: one unit in the last place less.
    step = 2.0**-36
    flat = plate((-0.0625 + 2 * step, -0.0625 + 3 * step, 0), (0.0625, -0.0625, 0), (0.0625, 0.0625, 0), (-0.0625, 0.0625, 0), thickness=0.015625)
    told = join_plates([flat], WIDE).plates[0].moved
    assert 13 * Fraction(step) ** 2 <= Fraction(told) ** 2 <= 13 * Fraction(step) ** 2 * Fraction(1 + 1e-12)


def flush(*ends):
    """Webs beside each other on a flange that ends at x = 0.05, and where each of them ends."""
    webs = [plate((-0.05, y, 0), (end, y, 0), (end, y, 1), (-0.05, y, 1), thickness=0.008, key=f"web{i}")
            for i, (end, y) in enumerate(zip(ends, (0.0, 0.03, -0.03)))]
    return [plate((-0.05, -0.05, 0), (0.05, -0.05, 0), (0.05, 0.05, 0), (-0.05, 0.05, 0), thickness=0.01, key="flange"), *webs]


def test_coordinates_just_below_and_just_above_the_limit():
    plain = join_plates(flush(0.05), CUBE)
    for way in (-1, 1):
        below, above = (join_plates(flush(0.05 + way * off), CUBE) for off in (0.99e-10, 1.01e-10))
        assert [(s.plate, s.kind, s.side, s.loops) for s in below.surfaces] == [(s.plate, s.kind, s.side, s.loops) for s in plain.surfaces]
        # One of the two was moved, and by no more than it says: the volume is that of the body after the move.
        most = max(p.moved for p in below.plates)
        assert 0.98e-10 < most <= 1e-10
        assert abs(sum(below.volume) - sum(plain.volume)) / 2 <= most * (0.1 * 0.01 + 0.008 * 0.095) + 1e-18
        # Above it nothing is moved, and the small step is there.
        assert max(p.moved for p in above.plates) == 0 and len(above.surfaces) != len(plain.surfaces)
        assert sum(above.volume) / 2 - sum(plain.volume) / 2 == pytest.approx(way * 1.01e-10 * 0.008 * (0.1 if way > 0 else 0.095), rel=0.06)


@pytest.mark.parametrize("seed", [None, 0, 1, 2])
def test_no_coordinate_drifts_along_a_chain(seed):
    turn = np.eye(3) if seed is None else turned(np.random.default_rng(seed).uniform(0, 6, 3))

    def joint(*ends):
        return moved(flush(*ends), lambda p: p @ turn.T)

    assert refused(joint(0.05 + 0.8e-10, 0.05 + 1.6e-10)) == "UNDECIDED"
    assert refused(joint(0.05 - 0.8e-10, 0.05 + 0.8e-10)) == "UNDECIDED"
    body = join_plates(joint(0.05 + 0.4e-10, 0.05 + 0.8e-10), CUBE)
    assert 0.7e-10 < max(p.moved for p in body.plates) < 2e-10


def test_a_box_side_is_part_of_such_a_chain():
    web = ThickPlate("web", "w", rect((-1, 0, 0), (1, 0, 0), (1, 0, H + 0.8e-10), (-1, 0, H + 1.6e-10)), 0.008)
    assert refused([t_joint()[0], web]) == "UNDECIDED"


def test_a_turned_joint_ten_kilometres_away():
    random = np.random.default_rng(10)
    for _ in range(4):
        turn, shift = turned(random.uniform(0, 6, 3)), random.uniform(-1, 1, 3)
        shift *= 1e4 / np.linalg.norm(shift)
        body = join_plates(moved(t_joint(size=0.05), lambda p: p @ turn.T + shift), JoinBox(tuple(shift), (H, H, H)))
        assert len(body.surfaces) == 12 and 0 < max(p.moved for p in body.plates) < 1e-11
        # Coordinates have steps of 2e-12 m there.
        assert sum(body.volume) / 2 == pytest.approx(0.1 * 0.1 * 0.01 + 0.1 * 0.008 * 0.045, rel=1e-10)
        assert (body.volume[1] - body.volume[0]) <= 1e-12 * body.volume[0]


def test_every_move_is_told():
    web = ThickPlate("web", "w", rect((-1, 0, 1e-31), (1, 0, 0), (1, 0, 1), (-1, 0, 1)), 0.008)
    body = join_plates([t_joint()[0], web], CUBE)
    flange, web = (p.moved for p in body.plates)
    assert flange == 0 and 0.99e-31 < web < 1.01e-31


def test_the_signature_holds_all_rules():
    plain = join_plates(t_joint(), CUBE)
    for name in ("same_coordinate", "straight", "on_plane", "box_clearance"):
        rules = JoinRules()
        object.__setattr__(rules, name, getattr(rules, name) * 1.5)
        other = join_plates(t_joint(), CUBE, rules=rules)
        assert other.signature != plain.signature and len(other.surfaces) == len(plain.surfaces)


def test_one_group_has_one_thickness():
    flange, web = t_joint()
    assert refused([flange, ThickPlate("web", "f", web.outline, web.thickness)]) == "SECTION_INVALID"
    assert join_plates([flange, ThickPlate("web", "f", web.outline, flange.thickness)], CUBE).parts == 1


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("level", [-0.1, 0.1])
def test_a_plate_in_any_box_side_is_refused_by_the_same_name(axis, level):
    square = np.roll(rect((-0.05, -0.05, level), (0.05, -0.05, level), (0.05, 0.05, level), (-0.05, 0.05, level)), axis + 1, axis=1)
    assert refused([ThickPlate("a", "g", square, 0.01)]) == "PLATE_IN_CUBE_WALL"


def test_a_plate_thinner_than_the_tolerances_is_refused():
    assert refused([ending(0.0, thickness=1e-12)]) == "SECTION_INVALID"
    assert refused([ending(0.0, thickness=math.nextafter(1e-6, 0))]) == "SECTION_INVALID"
    assert join_plates([ending(0.0, thickness=1e-6)], CUBE).parts == 1


def test_coordinates_that_are_zero_but_for_rounding():
    for tiny in (1e-165, 5e-324, 1e-40):
        corners = [(-0.05, 0, tiny), (0.05, 0, 0.02), (0.05, 0.04, 0.06), (-0.05, 0.04, 0.04)]
        zero = [corners[0][:2] + (0.0,), *corners[1:]]
        assert join_plates([plate(*corners)], CUBE).volume == join_plates([plate(*zero)], CUBE).volume


def test_signs_and_floats_of_numbers_far_from_one():
    from anygeometry._exact_bodies import Numbers
    numbers = Numbers([2**999 + 1])
    assert numbers.sign((Fraction(-1, 2**600), Fraction(1, 2**1075))) == 1
    assert numbers.sign((Fraction(1), Fraction(0))) == 1 and numbers.sign(numbers.zero) == 0
    numbers = Numbers([2, 3, 6, 8, 9])
    assert numbers.roots == [1, 2, 3, 6] and numbers.root(8) == (0, 2, 0, 0) and numbers.root(9) == (3, 0, 0, 0)
    assert numbers.nearest((Fraction(0), Fraction(1, 2**400), Fraction(0), Fraction(0))) == math.sqrt(2) * 2.0**-400
    large = Fraction(math.isqrt(2 << 2840), 2**20), Fraction(2**1400)          # two huge numbers that nearly cancel
    assert 0 < Numbers([2]).nearest((-large[0], large[1])) < 2.0**-20
    # sqrt(2) + sqrt(3) against 53-bit neighbours of it.
    near = Fraction(math.sqrt(2)) + Fraction(math.sqrt(3))
    exact = (math.isqrt(2 << 400) + math.isqrt(3 << 400)) / Fraction(2) ** 200
    assert numbers.sign((-near, Fraction(1), Fraction(1), Fraction(0))) == (1 if exact > near else -1)


def test_plates_in_one_plane_are_refused_until_they_are_supported():
    one, two = ending(0.0), plate((0, -1, 0), (1, -1, 0), (1, 1, 0), (0, 1, 0), key="b")
    assert refused([one, two]) == "UNSUPPORTED_JOINT"


def test_right_angled_joints_hold_the_volume_in_exact_fractions():
    # Webs on a flange at random places with whole millimetres: the volume is a sum by hand.
    random = np.random.default_rng(20270101)
    for _ in range(25):
        tf, half = int(random.integers(3, 12)) * 2, 100
        places = np.cumsum(random.integers(25, 40, 4)) - 80
        plates, exact = [ThickPlate("flange", "f", np.array([(-1000, -1000, 0), (1000, -1000, 0), (1000, 1000, 0),
                                                             (-1000, 1000, 0)]) / 1000, tf / 1000)], Fraction(200 * 200 * tf)
        for i, y in enumerate(places):
            up, t, top = int(random.choice((-1, 1))), int(random.integers(2, 10)) * 2, int(random.integers(30, 90))
            web = np.array([(-1000, y, 0), (1000, y, 0), (1000, y, up * top), (-1000, y, up * top)]) / 1000
            plates.append(ThickPlate(f"w{i}", f"w{i}", web, t / 1000))
            if abs(y) < half:
                exact += 200 * t * (top - Fraction(tf, 2))
        body = join_plates(plates, CUBE)
        assert holds(body.volume, float(exact) * 1e-9)
        check_closed(body)
