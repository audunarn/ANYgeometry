"""The slowest macOS Intel tests must not be scheduled as unknown (2026-12-08).

Without entries they were costed at the table mean (under 0.1 s), piled onto one shard and that
shard exhausted the shared CI driver budget with no test failing.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ci_shards", ROOT / "tools" / "ci_shards.py")
shards = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shards)


@pytest.mark.parametrize("node", [
    "tests/test_local_contact_field.py::test_one_parent_generation_keeps_all_shared_boundary_restrictions",
    "tests/test_local_contact_field.py::test_actual_connect_realizes_before_numerical_queries",
    "tests/test_local_contact_field.py::test_complete_local_source_partition_is_conditional",
    "tests/test_local_contact_field.py::test_field_final_issuance_refuses_contact_mutation_after_chart_validation",
    "tests/test_bounded_nurbs_clipping.py::test_joint_symbol_survives_save_and_load_regeneration",
    "tests/test_bounded_nurbs_clipping.py::test_partial_crossing_clips_both_domains_with_physical_traces_and_nurbs_only_auxiliaries[points0]",
])
def test_measured_heavy_test_has_a_scheduling_cost(node):
    path, _, name = node.partition("::")
    assert "def " + name.split("[")[0] + "(" in (ROOT / path).read_text(encoding="utf-8-sig")
    assert shards.duration(shards.load_table(), node) >= 100.0
