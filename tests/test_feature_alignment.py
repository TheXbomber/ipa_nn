"""
Regression tests for the canonical port-order / feature-label alignment used
by dataset conversion, evaluation, and the interactive simulator.

Run with:
    .venv/bin/python -m pytest tests/test_feature_alignment.py -q
"""

import os
import sys

import networkx as nx

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in [
    PROJECT_ROOT,
    os.path.join(PROJECT_ROOT, "ml_model"),
    os.path.join(PROJECT_ROOT, "ml_model", "src"),
    os.path.join(PROJECT_ROOT, "ml_model", "testing"),
    os.path.join(PROJECT_ROOT, "satellite_simulator"),
    os.path.join(PROJECT_ROOT, "satellite_simulator", "src"),
]:
    if path not in sys.path:
        sys.path.insert(0, path)

from dataset import convert_simulator_data_to_pyg  # noqa: E402
from routing import RoutingSolver  # noqa: E402
from verify_routing import get_snapshot_eval_cache  # noqa: E402


def _make_snapshot(failed_edges=None):
    nodes = {
        # Index 0: the next-hop target in the fallback test (regression for the
        # old `if nxt_idx := ...` falsy-index bug).
        "gs_A": {"type": "ground_station", "pos": [7_000_000.0, 0.0, 0.0], "plane": None, "sat_idx": None},
        "sat_0_0": {"type": "satellite", "pos": [7_000_000.0, 1_000_000.0, 0.0], "plane": 0, "sat_idx": 0},
        "sat_0_1": {"type": "satellite", "pos": [7_000_000.0, 0.0, 1_000_000.0], "plane": 0, "sat_idx": 1},
        "sat_0_2": {"type": "satellite", "pos": [7_000_000.0, -1_000_000.0, 0.0], "plane": 0, "sat_idx": 2},
        "gs_B": {"type": "ground_station", "pos": [-7_000_000.0, 0.0, 0.0], "plane": None, "sat_idx": None},
    }

    edge_pairs = [
        ("gs_A", "sat_0_0", "gsl"),
        ("gs_A", "sat_0_1", "gsl"),
        ("gs_A", "sat_0_2", "gsl"),
        ("sat_0_0", "sat_0_1", "intra_isl"),
        ("sat_0_1", "sat_0_2", "intra_isl"),
        ("sat_0_1", "gs_B", "gsl"),
    ]
    failed = {frozenset(e) for e in (failed_edges or [])}
    edges = []
    for u, v, edge_type in edge_pairs:
        edges.append({
            "source": u,
            "target": v,
            "type": edge_type,
            "weight": 1.0,
            "distance": 1.0,
            "failed": frozenset({u, v}) in failed,
        })

    return {
        "timestep": 0.0,
        "nodes": nodes,
        "edges": edges,
        "failed_edges": [list(e) for e in (failed_edges or [])],
    }


def test_local_hop_labels_follow_canonical_lexicographic_port_order():
    # Deliberately provide the record in a non-canonical (e.g. distance) order
    # to ensure the converter re-maps ports by node ID, not raw index.
    routing = {
        "local_hop_records": [{
            "curr_node": "gs_A",
            "dst_node": "gs_B",
            "ingress_node": None,
            "ingress_port": -1,
            "neighbors": ["sat_0_2", "sat_0_0", "sat_0_1"],
            "interface_states": [1, 1, 0],
            "next_hop_node": "sat_0_1",
            "next_port": 2,
            "action": "FORWARD",
        }]
    }

    data = convert_simulator_data_to_pyg(_make_snapshot(failed_edges=[["gs_A", "sat_0_1"]]), routing)

    # Canonical order is lexicographic: sat_0_0, sat_0_1, sat_0_2.
    assert data.y.tolist() == [1]
    assert data.student_x[0, :8].tolist() == [1, 0, 1, 0, 0, 0, 0, 0]
    assert data.student_x[0, 8].item() == 0.0  # ingress = -1 -> 0.0

    # The failed link is still a physical port, but is excluded from the GNN.
    assert data.failed_edges == [[0, 2]]
    edge_pairs = {frozenset(pair) for pair in data.edge_index.t().tolist()}
    assert frozenset({0, 2}) not in edge_pairs


def test_fallback_keeps_sample_when_next_hop_index_is_zero():
    routing = {
        "local_hop_records": [],
        "next_hop_tables": {
            # sat_0_1 (index 2) forwards toward gs_B via gs_A (index 0).
            "sat_0_1": {"gs_B": "gs_A"},
        },
    }

    data = convert_simulator_data_to_pyg(_make_snapshot(failed_edges=[]), routing)

    assert len(data.y) == 1
    assert data.y.tolist() == [0]
    assert len(data.student_x) == 1


def test_reroute_path_cache_keys_are_not_based_on_object_identity():
    solver = RoutingSolver()

    g_via_a = nx.Graph()
    g_via_a.add_weighted_edges_from([("s", "a", 1.0), ("a", "t", 1.0), ("s", "t", 10.0)])

    g_via_b = nx.Graph()
    g_via_b.add_weighted_edges_from([("s", "b", 1.0), ("b", "t", 1.0), ("s", "t", 10.0)])

    cache = {}
    key_a = frozenset({("s", "a")})
    key_b = frozenset()

    assert solver._get_path(g_via_a, "s", "t", cache=cache, cache_key=key_a) == ["s", "a", "t"]
    assert solver._get_path(g_via_b, "s", "t", cache=cache, cache_key=key_b) == ["s", "b", "t"]
    # Same key must reuse the same reduced-graph entry.
    assert solver._get_path(g_via_b, "s", "t", cache=cache, cache_key=key_a) == ["s", "a", "t"]


def test_eval_cache_uses_canonical_order_and_invalidates_on_target_change():
    data = convert_simulator_data_to_pyg(_make_snapshot(failed_edges=[]), {"local_hop_records": []})

    cache = get_snapshot_eval_cache(data, target_dst_idx=0, max_routes_per_snap=1)
    # gs_A is index 0; its neighbors must be in lexicographic node-ID order.
    assert cache["neighbors_map"][0] == [1, 2, 3]
    assert cache["distinct_pairs"] == [(4, 0)]

    # A different target must rebuild the cache instead of reusing the old pairs.
    cache2 = get_snapshot_eval_cache(data, target_dst_idx=4, max_routes_per_snap=1)
    assert cache2 is not cache
    assert cache2["signature"] != cache["signature"]
    assert cache2["distinct_pairs"] == [(0, 4)]
