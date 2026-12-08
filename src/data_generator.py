"""Synthetic intermodal transportation network and demand generator.

Generates deterministic, reproducible directed multi-mode networks with:
- Three-tier node hierarchy (Hubs, Regional Centers, Peripheral Terminals)
- Dual service modes per corridor ('express_small' vs. 'trunk_high')
- Direct bypass shortcuts to capture point-to-point vs. hub-and-spoke trade-offs
- Multi-commodity Origin-Destination (O-D) passenger demands with baggage weights
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class NodeSpec:
    """Represents a physical transportation terminal or hub."""

    node_id: str
    tier: str  # "hub", "regional", or "peripheral"
    x: float
    y: float
    hub_group: int


@dataclass(frozen=True)
class ArcSpec:
    """Represents a directed scheduled service arc between two nodes."""

    arc_id: str
    u: str
    v: str
    mode: str  # "express_small" or "trunk_high"
    distance: float
    fixed_cost: float
    var_cost: float
    cap_pax: float
    cap_weight: float
    corridor_type: str  # "backbone", "feeder", "regional_link", "direct_bypass"


@dataclass(frozen=True)
class CommoditySpec:
    """Represents an Origin-Destination passenger demand group."""

    commodity_id: str
    origin: str
    destination: str
    demand: float
    weight_per_pax: float


@dataclass
class NetworkInstance:
    """Complete problem instance for MC-FCNF optimization."""

    name: str
    seed: int
    nodes: List[NodeSpec]
    arcs: List[ArcSpec]
    commodities: List[CommoditySpec]

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "seed": self.seed,
            "nodes": [asdict(n) for n in self.nodes],
            "arcs": [asdict(a) for a in self.arcs],
            "commodities": [asdict(c) for c in self.commodities],
        }

    def save_json(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "NetworkInstance":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls(
            name=raw["name"],
            seed=raw["seed"],
            nodes=[NodeSpec(**n) for n in raw["nodes"]],
            arcs=[ArcSpec(**a) for a in raw["arcs"]],
            commodities=[CommoditySpec(**c) for c in raw["commodities"]],
        )

    def to_networkx(self) -> nx.MultiDiGraph:
        """Convert instance into a NetworkX MultiDiGraph for analysis/plotting."""
        g = nx.MultiDiGraph()
        for n in self.nodes:
            g.add_node(n.node_id, tier=n.tier, x=n.x, y=n.y, hub_group=n.hub_group)
        for a in self.arcs:
            g.add_edge(
                a.u,
                a.v,
                key=a.arc_id,
                arc_id=a.arc_id,
                mode=a.mode,
                distance=a.distance,
                fixed_cost=a.fixed_cost,
                var_cost=a.var_cost,
                cap_pax=a.cap_pax,
                cap_weight=a.cap_weight,
                corridor_type=a.corridor_type,
            )
        return g


def _euclid(a: NodeSpec, b: NodeSpec) -> float:
    return round(math.hypot(a.x - b.x, a.y - b.y), 2)


def _make_arc(
    u: NodeSpec,
    v: NodeSpec,
    mode: str,
    corridor_type: str,
    cap_scale: float = 1.0,
) -> ArcSpec:
    dist = _euclid(u, v)
    if mode == "express_small":
        fixed_cost = round(180.0 + 4.2 * dist, 2)
        var_cost = round(6.5 + 0.52 * dist, 2)
        cap_pax = round(55.0 * cap_scale, 1)
        cap_weight = round(1150.0 * cap_scale, 1)
        suffix = "EXP"
    elif mode == "trunk_high":
        fixed_cost = round(680.0 + 9.5 * dist, 2)
        var_cost = round(3.0 + 0.24 * dist, 2)
        cap_pax = round(190.0 * cap_scale, 1)
        cap_weight = round(4750.0 * cap_scale, 1)
        suffix = "TRK"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return ArcSpec(
        arc_id=f"{u.node_id}->{v.node_id}_{suffix}",
        u=u.node_id,
        v=v.node_id,
        mode=mode,
        distance=dist,
        fixed_cost=fixed_cost,
        var_cost=var_cost,
        cap_pax=cap_pax,
        cap_weight=cap_weight,
        corridor_type=corridor_type,
    )


def _add_bidir_corridor(
    arcs: List[ArcSpec],
    seen_ids: set[str],
    u: NodeSpec,
    v: NodeSpec,
    modes: Tuple[str, ...],
    corridor_type: str,
    cap_scale: float = 1.0,
) -> None:
    if u.node_id == v.node_id:
        return
    for src, dst in ((u, v), (v, u)):
        for mode in modes:
            arc = _make_arc(src, dst, mode, corridor_type, cap_scale=cap_scale)
            if arc.arc_id not in seen_ids:
                seen_ids.add(arc.arc_id)
                arcs.append(arc)


def generate_network(
    num_nodes: int = 18,
    seed: int = 42,
    num_commodities: int | None = None,
    name: str | None = None,
) -> NetworkInstance:
    """Generate a reproducible three-tier intermodal network instance.

    Default (num_nodes=18):
    - 3 Hubs (H1, H2, H3)
    - 6 Regional Centers (R1..R6)
    - 9 Peripheral Terminals (P1..P9)

    For general num_nodes >= 9, scales the tier counts proportionally while
    preserving full connectivity and alternative bypass paths.
    """
    if num_nodes < 9:
        raise ValueError("num_nodes must be >= 9 to form a 3-tier network.")

    rng = np.random.default_rng(seed)
    n_hubs = max(2, min(4, round(num_nodes / 6)))
    n_regional = max(n_hubs * 2, round(num_nodes * 0.34))
    n_peripheral = num_nodes - n_hubs - n_regional
    if n_peripheral < 2:
        n_regional -= 2 - n_peripheral
        n_peripheral = 2

    nodes: List[NodeSpec] = []

    # 1. Place hubs along a horizontal/slightly staggered spine in [15, 85] x [32, 42]
    hub_xs = np.linspace(18.0, 82.0, n_hubs)
    for idx in range(n_hubs):
        hx = float(hub_xs[idx] + rng.uniform(-2.0, 2.0))
        hy = float(36.0 + (6.0 if idx % 2 == 1 else -3.0) + rng.uniform(-1.5, 1.5))
        nodes.append(
            NodeSpec(
                node_id=f"H{idx + 1}",
                tier="hub",
                x=round(hx, 2),
                y=round(hy, 2),
                hub_group=idx,
            )
        )

    hubs = [n for n in nodes if n.tier == "hub"]

    # 2. Place regional centers above and below their assigned hub
    reg_counter = 1
    for idx in range(n_regional):
        h_idx = idx % n_hubs
        hub = hubs[h_idx]
        side = 1.0 if (idx // n_hubs) % 2 == 0 else -1.0
        rx = float(np.clip(hub.x + rng.uniform(-10.0, 10.0), 6.0, 94.0))
        ry = float(np.clip(hub.y + side * rng.uniform(14.0, 20.0), 6.0, 68.0))
        nodes.append(
            NodeSpec(
                node_id=f"R{reg_counter}",
                tier="regional",
                x=round(rx, 2),
                y=round(ry, 2),
                hub_group=h_idx,
            )
        )
        reg_counter += 1

    regionals = [n for n in nodes if n.tier == "regional"]

    # 3. Place peripheral terminals around regional centers
    per_counter = 1
    for idx in range(n_peripheral):
        reg = regionals[idx % len(regionals)]
        angle = (2.0 * math.pi * ((idx // len(regionals)) + 0.35 * (idx % 3))) / 3.0 + rng.uniform(-0.35, 0.35)
        radius = rng.uniform(9.0, 14.5)
        px = float(np.clip(reg.x + radius * math.cos(angle), 3.0, 97.0))
        py = float(np.clip(reg.y + radius * math.sin(angle), 3.0, 71.0))
        nodes.append(
            NodeSpec(
                node_id=f"P{per_counter}",
                tier="peripheral",
                x=round(px, 2),
                y=round(py, 2),
                hub_group=reg.hub_group,
            )
        )
        per_counter += 1

    peripherals = [n for n in nodes if n.tier == "peripheral"]

    arcs: List[ArcSpec] = []
    seen_ids: set[str] = set()

    # Backbone: connect hubs (ring + spine) with both trunk_high and express_small
    for i in range(len(hubs)):
        for j in range(i + 1, len(hubs)):
            _add_bidir_corridor(
                arcs,
                seen_ids,
                hubs[i],
                hubs[j],
                modes=("trunk_high", "express_small"),
                corridor_type="backbone",
                cap_scale=1.15,
            )

    # Regional <-> assigned Hub (both modes so consolidation vs. express choice exists)
    for reg in regionals:
        home_hub = hubs[reg.hub_group]
        _add_bidir_corridor(
            arcs,
            seen_ids,
            reg,
            home_hub,
            modes=("trunk_high", "express_small"),
            corridor_type="feeder",
        )
        # Also link to adjacent hub for resilience under hub capacity shocks
        if len(hubs) > 1:
            other_hubs = sorted(
                [h for h in hubs if h.node_id != home_hub.node_id],
                key=lambda h: _euclid(reg, h),
            )
            _add_bidir_corridor(
                arcs,
                seen_ids,
                reg,
                other_hubs[0],
                modes=("express_small", "trunk_high"),
                corridor_type="regional_link",
            )

    # Regional <-> neighboring Regionals (direct regional bypass corridors)
    for i, r1 in enumerate(regionals):
        neighbors = sorted(
            [r2 for j, r2 in enumerate(regionals) if j != i],
            key=lambda r2: _euclid(r1, r2),
        )[:2]
        for r2 in neighbors:
            _add_bidir_corridor(
                arcs,
                seen_ids,
                r1,
                r2,
                modes=("express_small",),
                corridor_type="direct_bypass",
            )

    # Peripheral <-> nearest 2 Regionals (feeder + secondary path for disruption resilience)
    for per in peripherals:
        nearest_regs = sorted(regionals, key=lambda r: _euclid(per, r))[:2]
        for idx, reg in enumerate(nearest_regs):
            modes = ("express_small", "trunk_high") if idx == 0 else ("express_small",)
            _add_bidir_corridor(
                arcs,
                seen_ids,
                per,
                reg,
                modes=modes,
                corridor_type="feeder",
            )
        # Connect each peripheral to its closest hub directly via express_small (hub-bypass option)
        nearest_hub = min(hubs, key=lambda h: _euclid(per, h))
        _add_bidir_corridor(
            arcs,
            seen_ids,
            per,
            nearest_hub,
            modes=("express_small",),
            corridor_type="direct_bypass",
        )

    # Peripheral <-> nearest Peripheral (local direct shortcuts)
    for i, p1 in enumerate(peripherals):
        nearest_p = min(
            [p2 for j, p2 in enumerate(peripherals) if j != i],
            key=lambda p2: _euclid(p1, p2),
        )
        _add_bidir_corridor(
            arcs,
            seen_ids,
            p1,
            nearest_p,
            modes=("express_small",),
            corridor_type="direct_bypass",
        )

    # Generate multi-commodity O-D pairs
    target_k = num_commodities if num_commodities is not None else max(18, int(round(num_nodes * 1.45)))
    non_hubs = regionals + peripherals
    candidate_pairs: List[Tuple[NodeSpec, NodeSpec]] = []
    for o in non_hubs:
        for d in non_hubs:
            if o.node_id != d.node_id and _euclid(o, d) >= 18.0:
                candidate_pairs.append((o, d))

    # Prioritize cross-hub-group pairs and diverse coverage
    cross_group = [pair for pair in candidate_pairs if pair[0].hub_group != pair[1].hub_group]
    same_group = [pair for pair in candidate_pairs if pair[0].hub_group == pair[1].hub_group]
    rng.shuffle(cross_group)
    rng.shuffle(same_group)

    selected_pairs = (cross_group[: int(target_k * 0.75)] + same_group)[:target_k]
    if len(selected_pairs) < target_k:
        remaining = [p for p in candidate_pairs if p not in selected_pairs]
        rng.shuffle(remaining)
        selected_pairs.extend(remaining[: target_k - len(selected_pairs)])

    commodities: List[CommoditySpec] = []
    for idx, (orig, dest) in enumerate(selected_pairs, start=1):
        # Moderate demands (14-42 pax) so multiple O-D streams can share trunk_high arcs
        # or split into direct express_small shortcuts depending on fixed cost regime.
        demand = float(int(rng.integers(14, 43)))
        # Mix of standard luggage (16-22 kg/pax) and cargo-heavy routes (23-28 kg/pax)
        weight_per_pax = round(float(rng.uniform(16.0, 28.0)), 1)
        commodities.append(
            CommoditySpec(
                commodity_id=f"K{idx:02d}",
                origin=orig.node_id,
                destination=dest.node_id,
                demand=demand,
                weight_per_pax=weight_per_pax,
            )
        )

    instance_name = name or f"intermodal_{num_nodes}node_seed{seed}"
    return NetworkInstance(
        name=instance_name,
        seed=seed,
        nodes=nodes,
        arcs=arcs,
        commodities=commodities,
    )


if __name__ == "__main__":
    inst = generate_network(num_nodes=18, seed=42)
    out = Path(__file__).resolve().parent.parent / "data" / "network_18node.json"
    inst.save_json(out)
    print(
        f"Saved {inst.name}: {len(inst.nodes)} nodes, "
        f"{len(inst.arcs)} directed arcs, {len(inst.commodities)} O-D commodities, "
        f"total demand = {sum(c.demand for c in inst.commodities):.0f} pax."
    )
