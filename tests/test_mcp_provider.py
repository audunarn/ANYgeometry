"""The ``geometry`` provider of the ``anymcp`` contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from anygeometry import EntityRef, read_geometry
from anygeometry.automation import describe_capabilities
from anygeometry.automation.planning import _OPERATIONS, _OPTIONAL, _PORTS, _REQUIRED
from anygeometry.editing import measure
from anygeometry.mcp_provider import provider

TARGET = "anygeometry.mcp_provider:provider"


def context(root: Path):
    def resolve_write(path, overwrite=False):
        made = root / path
        if made.exists() and not overwrite:
            raise FileExistsError(path)
        return made

    return {"resolve_read": lambda path: root / path, "resolve_write": resolve_write}


@pytest.fixture
def session(tmp_path):
    made = provider().open(context(tmp_path))
    yield made
    made.close()


def q(value, unit="m", frame="model_local"):
    return {"value": value, "unit": unit, "frame": frame}


def command(name, operation, **arguments):
    return {"name": name, "operation": operation, "arguments": arguments}


def run(session, *commands):
    plan = session.call("plan", {"commands": list(commands)})
    assert plan["applicable"], plan["diagnostics"]
    return session.call("apply", {"digest": plan["digest"]})


POINTS = ((0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0))


def plate_commands():
    made = [command(f"p{i}", "create_point", position=q(list(p))) for i, p in enumerate(POINTS, 1)]
    made.append(command("deck", "create_plate", vertices=[f"p{i}.vertex" for i in range(1, 5)]))
    return made


def refusal(session, name, arguments):
    with pytest.raises(Exception) as caught:
        session.call(name, arguments)
    return caught.value.code


def test_build_inspect_save_and_reopen(session, tmp_path):
    assert session.call("new", {})["entity_counts"] == {}
    applied = run(session, *plate_commands())
    face = applied["outputs"]["deck.face"]["handles"][0]
    assert face == {"kind": "face", "id": 1}

    listed = session.call("select", {"where": {"kind": "face"}})
    assert listed["total"] == 1 and listed["units"]["area"] == "m^2"
    assert listed["entities"][0]["area"] == pytest.approx(4.0 * 3.0)
    measured = session.call("query", {"operation": "measure", "handles": [face], "quantity": "area"})

    page = session.call("select", {"where": {"kind": "edge"}, "limit": 3, "offset": 2})
    assert page["total"] == 4
    assert [item["handle"]["id"] for item in page["entities"]] == [3, 4]
    detail = session.call("select", {"handles": [face], "detail": True})
    assert {"kind": "edge", "id": 1} in detail["entities"][0]["adjacent"]

    assert refusal(session, "new", {}) == "UNSAVED_CHANGES"
    assert session.call("write", {"path": "deck.json"})["written"] == "deck.json"
    with pytest.raises(FileExistsError):
        session.call("write", {"path": "deck.json"})
    reloaded = read_geometry(tmp_path / "deck.json")
    assert measured["value"] == measure(reloaded, EntityRef("face", 1), quantity="area").value
    opened = session.call("open", {"path": "deck.json"})
    assert opened["entity_counts"]["face"] == 1 and opened["unsaved_changes"] is False


def test_refusals(session):
    assert refusal(session, "summary", {}) == "NO_DOCUMENT"
    session.call("new", {})
    assert refusal(session, "new", {"bogus": 1}) == "UNKNOWN_FIELD"
    assert refusal(session, "select", {"where": {"kind": "face"}, "limit": True}) == "BAD_ARGUMENTS"
    assert refusal(session, "apply", {"digest": "0" * 64}) == "UNKNOWN_PLAN"
    assert refusal(session, "plan", {"commands": [command("p", "create_point", position=q([0, 0, 0]), z=1)]}) == "UNKNOWN_FIELD"
    assert refusal(session, "select", {"where": {"colour": "red"}}) == "UNSUPPORTED"

    first = session.call("plan", {"commands": [command("a", "create_point", position=q([0, 0, 0]))]})
    other = session.call("plan", {"commands": [command("b", "create_point", position=q([1, 0, 0]))]})
    session.call("apply", {"digest": first["digest"]})
    # The owner refuses a plan made for an earlier revision, and a second apply.
    assert refusal(session, "apply", {"digest": other["digest"]}) == "STALE_PLAN"
    assert refusal(session, "apply", {"digest": first["digest"]}) == "STALE_PLAN"
    assert session.call("summary", {})["entity_counts"] == {"vertex": 1}
    session.call("new", {"discard_changes": True})
    assert refusal(session, "apply", {"digest": other["digest"]}) == "UNKNOWN_PLAN"


def test_plan_store_is_bounded(session):
    session.call("new", {})
    digests = [
        session.call("plan", {"commands": [command("p", "create_point", position=q([i, 0, 0]))]})["digest"]
        for i in range(17)
    ]
    assert refusal(session, "apply", {"digest": digests[0]}) == "UNKNOWN_PLAN"
    session.call("apply", {"digest": digests[-1]})


def test_reference_matches_the_owner(session):
    made = session.call("reference", {})
    capabilities = describe_capabilities()
    assert set(made["commands"]) == set(capabilities["command_operations"]) == set(_OPERATIONS)
    assert set(made["selectors"]) == set(capabilities["selection_operators"])
    assert set(made["queries"]) == set(capabilities["query_operations"])
    for name, item in made["commands"].items():
        assert set(item["required"]) == _REQUIRED[name], name
        assert set(item["optional"]) == set(_OPTIONAL.get(name, ())), name
        assert tuple(item["ports"]) == _PORTS[name], name
    assert list(session.call("reference", {"names": ["rotate"]})["commands"]) == ["rotate"]
    assert refusal(session, "reference", {"names": ["spin"]}) == "UNKNOWN_NAME"


def test_every_documented_command_form_is_accepted(session):
    session.call("new", {})
    deck = run(session, *plate_commands())["outputs"]
    face = deck["deck.face"]["handles"][0]
    z = {"value": [0, 0, 1], "unit": "1", "frame": "model_local"}
    x = {"value": [1, 0, 0], "unit": "1", "frame": "model_local"}
    origin = q([0, 0, 0])
    angle = {"value": 10, "unit": "deg"}
    selector = {"where": {"kind": "face"}, "expected_cardinality": [1, 10]}
    run(session, command("m", "translate", targets=selector, vector=q([0, 0, 1])))
    run(session, command("m2", "translate", targets=[face], vector=q([0, 0, -1])))
    run(session, command("r", "rotate", targets=[face], axis_point=origin, axis_direction=z, angle=angle))
    run(session, command("v", "move", target={"kind": "vertex", "id": 1}, to=q([-1, 0, 1])))
    run(session, command("c", "copy", targets=[face], transform={"translate": q([0, 0, 5])}, group_prefix="c"))
    run(session, command("c2", "copy", targets=face, transform={"rotate": {
        "axis_point": q([200, 0, 0]), "axis_direction": z, "angle": {"value": 1.5, "unit": "rad"}}}))
    run(session, command("mi", "mirror", targets=[face], plane_point=q([10, 0, 0]), plane_normal=x))
    run(session, command("l", "pattern", targets=[face], pattern={
        "type": "linear", "direction": {"value": [0, -1, 0], "unit": "1", "frame": "model_local"},
        "spacing": {"value": 40, "unit": "m"}, "count": 2}))
    run(session, command("o", "pattern", targets=[face], pattern={
        "type": "circular", "axis_point": q([100, 0, 0]), "axis_direction": z, "angle": angle, "count": 2}))
    run(session, command("g", "pattern", targets=[face], pattern={
        "type": "rectangular", "directions": [z], "spacings": [{"value": 30, "unit": "m"}], "counts": [2]}))
    made = run(
        session,
        command("a", "create_point", position=q([0, 0, 50])),
        command("b", "create_point", position=q([1, 0, 50])),
        command("d", "create_point", position=q([0, 1, 50])),
        command("ab", "create_edge", start="a.vertex", end="b.vertex"),
        command("bd", "create_edge", start="b.vertex", end="d.vertex"),
        command("da", "create_edge", start="d.vertex", end="a.vertex"),
        command("tri", "create_face", edges=["ab.edge", "bd.edge", "da.edge"]),
        command("gr", "group", targets="tri.face", group="hatch"),
        command("tg", "tag", targets=["tri.face"], tags=["opening"]),
    )
    tri = made["outputs"]["tri.face"]["handles"][0]
    assert session.call("select", {"where": {"group": "hatch"}})["entities"][0]["tags"] == ["opening"]
    run(session, command("x", "delete", targets=[tri]))
    assert session.call("select", {"where": {"group": "hatch"}})["total"] == 0

    # A wall through a fresh deck.
    session.call("new", {"discard_changes": True})
    face = run(session, *plate_commands())["outputs"]["deck.face"]["handles"][0]
    wall = ([2, -1, -1], [2, 4, -1], [2, 4, 1], [2, -1, 1])
    crossing = run(
        session,
        *[command(f"w{i}", "create_point", position=q(p)) for i, p in enumerate(wall, 1)],
        command("wall", "create_plate", vertices=[f"w{i}.vertex" for i in range(1, 5)]),
    )["outputs"]["wall.face"]["handles"][0]
    applied = run(session, command("i", "imprint", first=face, second=crossing, policy="imprint"))
    assert applied["outputs"]["i.entity"]["total"] > 0


def test_every_documented_selector_and_query(session):
    session.call("new", {})
    outputs = run(session, *plate_commands())["outputs"]
    face = outputs["deck.face"]["handles"][0]
    part = outputs["deck.part"]["handles"][0]
    edge = {"kind": "edge", "id": 1}
    one = {"value": 1, "unit": "m"}
    examples = {
        "kind": "face", "handle": face, "handles": [face], "group": "none", "tag": "none", "owner": part,
        "incident_to": edge, "boundary_of": face, "connected_to": face, "curve_type": "Straight",
        "support_type": "Cylinder", "metadata": {"key": "a:b", "equals": 1},
        "aabb": {"min": q([0, 0, 0]), "max": q([1, 1, 1])}, "centroid_axis": {"axis": "x", "min": one},
        "nearest": {"point": q([0, 0, 0]), "max_distance": one, "limit": 1}, "length": {"min": one},
        "area": {"min": {"value": 1, "unit": "m^2"}}, "radius": {"min": one},
        "all": [{"kind": "face"}], "any": [{"kind": "face"}], "not": {"kind": "face"},
    }
    assert set(examples) == set(describe_capabilities()["selection_operators"])
    for name, value in examples.items():
        session.call("select", {"where": {name: value}})

    for quantity, handles in (
        ("position", [{"kind": "vertex", "id": 1}]), ("length", [edge]), ("area", [face]),
        ("perimeter", [face]), ("centroid", [face]), ("normal", [face]),
        ("angle", [edge, {"kind": "edge", "id": 2}]), ("distance", [edge, {"kind": "edge", "id": 3}]),
    ):
        session.call("query", {"operation": "measure", "handles": handles, "quantity": quantity})
    assert refusal(session, "query", {"operation": "measure", "handles": [face]}) == "BAD_ARGUMENTS"
    crossed = session.call("query", {"operation": "intersection", "handles": [edge, {"kind": "edge", "id": 2}]})
    assert crossed["length_unit"] == "m"


def test_conforms_to_the_host_contract():
    pytest.importorskip("anymcp")
    from anymcp.check import check_target

    assert check_target("geometry", TARGET) == []
