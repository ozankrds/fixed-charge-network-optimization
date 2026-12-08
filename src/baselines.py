"""Heuristic baselines for Fixed-Charge Network Flow comparison.

Implements two constructive baselines:
1. Naive Variable-Cost Successive Shortest-Path (ignores fixed dispatch costs)
2. Fixed-Cost-Aware Amortized Greedy Routing (charges full setup cost when
   opening a closed arc, zero marginal setup cost once open)
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx

from src.data_generator import ArcSpec, NetworkInstance
from src.model import ModelConfig, effective_arc_capacities


@dataclass
class BaselineResult:
    """Result container matching key metrics of MILP SolveResult."""

    name: str
    feasible: bool
    objective: float
    fixed_cost: float
    variable_cost: float
    solve_time_sec: float
    active_arc_count: int
    active_express_count: int
    active_trunk_count: int
    avg_hops_per_pax: float
    direct_pax_share: float
    transfer_pax_share: float
    hub_routed_pax_share: float
    trunk_pax_km_share: float
    mean_active_pax_util: float


def _run_sequential_routing(
    inst: NetworkInstance,
    cfg: ModelConfig,
    include_fixed_on_closed: bool,
    name: str,
) -> BaselineResult:
    t0 = time.perf_counter()
    hub_ids = {n.node_id for n in inst.nodes if n.tier == "hub"}
    arc_by_id = {a.arc_id: a for a in inst.arcs}

    eff_caps = {a.arc_id: effective_arc_capacities(a, cfg) for a in inst.arcs}
    rem_pax = {a.arc_id: eff_caps[a.arc_id][0] for a in inst.arcs}
    rem_wt = {a.arc_id: eff_caps[a.arc_id][1] for a in inst.arcs}
    used_pax: Dict[str, float] = defaultdict(float)
    used_wt: Dict[str, float] = defaultdict(float)

    # Sort commodities from largest to smallest demand for stronger greedy packing
    comms = sorted(
        inst.commodities,
        key=lambda c: c.demand * cfg.demand_mult,
        reverse=True,
    )

    feasible = True
    total_demand = 0.0
    total_pax_hops = 0.0
    total_pax_km = 0.0
    trunk_pax_km = 0.0
    direct_pax = 0.0
    transfer_pax = 0.0
    hub_pax = 0.0

    for c in comms:
        d_rem = c.demand * cfg.demand_mult
        w_eff = c.weight_per_pax * cfg.weight_mult
        total_demand += d_rem

        while d_rem > 1e-6:
            g = nx.DiGraph()
            for n in inst.nodes:
                g.add_node(n.node_id)

            # Build cheapest parallel arc per (u, v) given current residual state
            best_edge: Dict[Tuple[str, str], Tuple[float, str, float]] = {}
            for a in inst.arcs:
                rp = rem_pax[a.arc_id]
                rw = rem_wt[a.arc_id]
                max_by_wt = (rw / w_eff) if w_eff > 1e-9 else rp
                avail = min(rp, max_by_wt)
                if avail <= 1e-6:
                    continue

                send_chunk = min(d_rem, avail)
                marginal_cost = cfg.var_cost_mult * a.var_cost
                if include_fixed_on_closed and used_pax[a.arc_id] <= 1e-6:
                    marginal_cost += (cfg.fixed_cost_mult * a.fixed_cost) / max(send_chunk, 1.0)

                pair = (a.u, a.v)
                if pair not in best_edge or marginal_cost < best_edge[pair][0]:
                    best_edge[pair] = (marginal_cost, a.arc_id, avail)

            for (u, v), (weight, aid, avail) in best_edge.items():
                g.add_edge(u, v, weight=weight, arc_id=aid, avail=avail)

            try:
                path = nx.shortest_path(g, source=c.origin, target=c.destination, weight="weight")
            except nx.NetworkXNoPath:
                feasible = False
                break

            path_arcs = [g[path[i]][path[i + 1]]["arc_id"] for i in range(len(path) - 1)]
            bottleneck = min(d_rem, *(g[path[i]][path[i + 1]]["avail"] for i in range(len(path) - 1)))

            for aid in path_arcs:
                rem_pax[aid] -= bottleneck
                rem_wt[aid] -= bottleneck * w_eff
                used_pax[aid] += bottleneck
                used_wt[aid] += bottleneck * w_eff
                arc = arc_by_id[aid]
                total_pax_hops += bottleneck
                total_pax_km += bottleneck * arc.distance
                if arc.mode == "trunk_high":
                    trunk_pax_km += bottleneck * arc.distance

            if len(path_arcs) == 1:
                direct_pax += bottleneck
            else:
                transfer_pax += bottleneck
            if any(node_id in hub_ids for node_id in path):
                hub_pax += bottleneck

            d_rem -= bottleneck

        if not feasible:
            break

    elapsed = time.perf_counter() - t0
    active_arcs = [a for a in inst.arcs if used_pax[a.arc_id] > 1e-6]
    fixed_cost = sum(cfg.fixed_cost_mult * a.fixed_cost for a in active_arcs)
    var_cost = sum(cfg.var_cost_mult * a.var_cost * used_pax[a.arc_id] for a in active_arcs)
    mean_util = (
        sum(used_pax[a.arc_id] / eff_caps[a.arc_id][0] for a in active_arcs) / len(active_arcs)
        if active_arcs
        else 0.0
    )

    return BaselineResult(
        name=name,
        feasible=feasible,
        objective=fixed_cost + var_cost if feasible else float("inf"),
        fixed_cost=fixed_cost,
        variable_cost=var_cost,
        solve_time_sec=elapsed,
        active_arc_count=len(active_arcs),
        active_express_count=sum(1 for a in active_arcs if a.mode == "express_small"),
        active_trunk_count=sum(1 for a in active_arcs if a.mode == "trunk_high"),
        avg_hops_per_pax=(total_pax_hops / total_demand) if total_demand > 1e-9 else 0.0,
        direct_pax_share=(direct_pax / total_demand) if total_demand > 1e-9 else 0.0,
        transfer_pax_share=(transfer_pax / total_demand) if total_demand > 1e-9 else 0.0,
        hub_routed_pax_share=(hub_pax / total_demand) if total_demand > 1e-9 else 0.0,
        trunk_pax_km_share=(trunk_pax_km / total_pax_km) if total_pax_km > 1e-9 else 0.0,
        mean_active_pax_util=mean_util,
    )


def solve_shortest_path_baseline(
    inst: NetworkInstance, cfg: Optional[ModelConfig] = None
) -> BaselineResult:
    """Naive successive shortest-path baseline ignoring fixed setup costs."""
    return _run_sequential_routing(
        inst,
        cfg or ModelConfig(),
        include_fixed_on_closed=False,
        name="Naive Shortest-Path (Var-Cost Only)",
    )


def solve_amortized_greedy_baseline(
    inst: NetworkInstance, cfg: Optional[ModelConfig] = None
) -> BaselineResult:
    """Fixed-cost-aware sequential greedy routing baseline."""
    return _run_sequential_routing(
        inst,
        cfg or ModelConfig(),
        include_fixed_on_closed=True,
        name="Amortized Greedy (Fixed-Cost Aware)",
    )
