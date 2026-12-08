"""Unit tests for the synthetic intermodal network and demand generator."""

import networkx as nx

from src.data_generator import NetworkInstance, generate_network


def test_default_18_node_topology_counts():
    inst = generate_network(num_nodes=18, seed=42)
    assert len(inst.nodes) == 18
    tiers = [n.tier for n in inst.nodes]
    assert tiers.count("hub") == 3
    assert tiers.count("regional") == 6
    assert tiers.count("peripheral") == 9
    assert len(inst.commodities) >= 20
    assert len(inst.arcs) > 60


def test_network_is_strongly_connected_and_resilient():
    inst = generate_network(num_nodes=18, seed=42)
    g = inst.to_networkx()
    assert nx.is_strongly_connected(g)

    # Removing any single hub should leave all remaining nodes strongly connected
    for hub in [n.node_id for n in inst.nodes if n.tier == "hub"]:
        g_sub = g.copy()
        g_sub.remove_node(hub)
        assert nx.is_strongly_connected(g_sub), f"Disconnected after removing {hub}"


def test_modes_have_economies_of_scale():
    inst = generate_network(num_nodes=18, seed=42)
    by_pair = {}
    for a in inst.arcs:
        by_pair.setdefault((a.u, a.v), {})[a.mode] = a

    paired = [m for m in by_pair.values() if "express_small" in m and "trunk_high" in m]
    assert len(paired) > 0
    for m in paired:
        exp_a = m["express_small"]
        trk_a = m["trunk_high"]
        assert trk_a.fixed_cost > exp_a.fixed_cost
        assert trk_a.var_cost < exp_a.var_cost
        assert trk_a.cap_pax > exp_a.cap_pax
        assert trk_a.cap_weight > exp_a.cap_weight


def test_json_roundtrip(tmp_path):
    inst = generate_network(num_nodes=18, seed=42)
    target = tmp_path / "net.json"
    inst.save_json(target)
    loaded = NetworkInstance.load_json(target)
    assert loaded.name == inst.name
    assert len(loaded.nodes) == len(inst.nodes)
    assert len(loaded.arcs) == len(inst.arcs)
    assert len(loaded.commodities) == len(inst.commodities)
