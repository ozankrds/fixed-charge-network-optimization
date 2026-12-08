"""Multi-Commodity Capacitated Fixed-Charge Network Flow (MC-FCNF) optimization model.

Implements:
- Exact MILP formulation (weak Big-M and strong disaggregated-cut variants) via HiGHS
- LP relaxation solver for integrality gap evaluation
- Fixed-y* post-optimal LP dual / shadow-price & degeneracy analyzer
- Flow decomposition for hop-count and transfer metrics
- PuLP cross-check reference solver
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import highspy
import pulp

from src.data_generator import ArcSpec, CommoditySpec, NetworkInstance


@dataclass
class ModelConfig:
    """Configuration and what-if parameter overrides for MC-FCNF."""

    fixed_cost_mult: float = 1.0
    var_cost_mult: float = 1.0
    demand_mult: float = 1.0
    weight_mult: float = 1.0
    arc_cap_overrides: Dict[str, float] = field(default_factory=dict)
    hub_cap_overrides: Dict[str, float] = field(default_factory=dict)
    strong_cuts: bool = True
    relax_binary: bool = False
    integer_flow: bool = False
    presolve: str = "on"
    time_limit: float = 120.0
    mip_rel_gap: float = 1e-4
    threads: int = 1
    warm_start_y: Optional[Dict[str, float]] = None
    warm_start_x: Optional[Dict[Tuple[str, str], float]] = None


@dataclass
class ArcUsage:
    """Flow and utilization summary on a single directed arc."""

    arc_id: str
    u: str
    v: str
    mode: str
    corridor_type: str
    y_val: float
    pax_flow: float
    weight_flow: float
    cap_pax_eff: float
    cap_weight_eff: float
    pax_util: float
    weight_util: float
    binding_pax: bool
    binding_weight: bool


@dataclass
class DualInfo:
    """Post-optimal LP dual and degeneracy metrics with y fixed to y*."""

    lp_var_cost_obj: float
    arc_shadow_prices_pax: Dict[str, float]
    arc_shadow_prices_weight: Dict[str, float]
    binding_pax_arcs: List[str]
    binding_weight_arcs: List[str]
    degenerate_binding_count: int
    max_pax_shadow_price: float
    max_weight_shadow_price: float


@dataclass
class SolveResult:
    """Complete optimization output and operational metrics."""

    status: str
    objective: float
    fixed_cost: float
    variable_cost: float
    solve_time_sec: float
    mip_node_count: int
    mip_gap: float
    mip_dual_bound: float
    simplex_iterations: int
    num_variables: int
    num_constraints: int
    active_arcs: List[str]
    active_express_count: int
    active_trunk_count: int
    total_demand_pax: float
    avg_hops_per_pax: float
    direct_pax_share: float
    transfer_pax_share: float
    hub_routed_pax_share: float
    trunk_pax_km_share: float
    mean_active_pax_util: float
    mean_active_weight_util: float
    arc_usages: Dict[str, ArcUsage]
    y_values: Dict[str, float]
    x_values: Dict[Tuple[str, str], float]


def effective_arc_capacities(arc: ArcSpec, cfg: ModelConfig) -> Tuple[float, float]:
    """Compute effective passenger and weight capacities after applying shock overrides."""
    scale = 1.0
    if arc.u in cfg.hub_cap_overrides:
        scale = min(scale, cfg.hub_cap_overrides[arc.u])
    if arc.v in cfg.hub_cap_overrides:
        scale = min(scale, cfg.hub_cap_overrides[arc.v])
    if arc.arc_id in cfg.arc_cap_overrides:
        scale = min(scale, cfg.arc_cap_overrides[arc.arc_id])
    scale = max(0.0, scale)
    return arc.cap_pax * scale, arc.cap_weight * scale


def _decompose_commodity_hops(
    inst: NetworkInstance,
    comm: CommoditySpec,
    demand_eff: float,
    x_comm_flows: Dict[str, float],
) -> Tuple[float, float, float]:
    """Decompose commodity flow into (direct_pax, transfer_pax, hub_routed_pax)."""
    if demand_eff <= 1e-9:
        return 0.0, 0.0, 0.0

    hub_ids = {n.node_id for n in inst.nodes if n.tier == "hub"}
    arc_by_id = {a.arc_id: a for a in inst.arcs}

    adj: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)
    for arc_id, val in x_comm_flows.items():
        if val > 1e-6:
            arc = arc_by_id[arc_id]
            adj[arc.u].append((arc.v, arc_id, val))

    # Residual flow extraction along simple paths (bounded iterations)
    residual = {arc_id: val for arc_id, val in x_comm_flows.items() if val > 1e-6}
    direct_pax = 0.0
    transfer_pax = 0.0
    hub_pax = 0.0
    remaining_demand = demand_eff

    for _ in range(200):
        if remaining_demand <= 1e-6:
            break
        # BFS/DFS for an active residual path from origin to destination
        parent: Dict[str, Tuple[str, str]] = {}
        queue = [comm.origin]
        visited = {comm.origin}
        found = False
        while queue and not found:
            curr = queue.pop(0)
            for nxt, aid, _ in adj.get(curr, []):
                if nxt not in visited and residual.get(aid, 0.0) > 1e-6:
                    visited.add(nxt)
                    parent[nxt] = (curr, aid)
                    if nxt == comm.destination:
                        found = True
                        break
                    queue.append(nxt)
        if not found:
            break

        path_arcs: List[str] = []
        path_nodes: List[str] = [comm.destination]
        curr = comm.destination
        bottleneck = remaining_demand
        while curr != comm.origin:
            prev, aid = parent[curr]
            path_arcs.append(aid)
            path_nodes.append(prev)
            bottleneck = min(bottleneck, residual[aid])
            curr = prev

        for aid in path_arcs:
            residual[aid] -= bottleneck
        remaining_demand -= bottleneck

        hops = len(path_arcs)
        if hops == 1:
            direct_pax += bottleneck
        else:
            transfer_pax += bottleneck

        if any(n in hub_ids for n in path_nodes):
            hub_pax += bottleneck

    return direct_pax, transfer_pax, hub_pax


def solve_mc_fcnf(
    inst: NetworkInstance,
    cfg: Optional[ModelConfig] = None,
) -> SolveResult:
    """Build and solve the MC-FCNF problem using HiGHS."""
    if cfg is None:
        cfg = ModelConfig()

    t0 = time.perf_counter()
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("presolve", cfg.presolve)
    h.setOptionValue("time_limit", cfg.time_limit)
    h.setOptionValue("mip_rel_gap", cfg.mip_rel_gap)
    h.setOptionValue("random_seed", inst.seed)
    h.setOptionValue("threads", cfg.threads)

    arcs = inst.arcs
    comms = inst.commodities
    nodes = inst.nodes

    eff_caps = {a.arc_id: effective_arc_capacities(a, cfg) for a in arcs}
    eff_demands = {c.commodity_id: c.demand * cfg.demand_mult for c in comms}
    eff_weights = {c.commodity_id: c.weight_per_pax * cfg.weight_mult for c in comms}

    y_type = (
        highspy.HighsVarType.kContinuous
        if cfg.relax_binary
        else highspy.HighsVarType.kInteger
    )
    x_type = (
        highspy.HighsVarType.kInteger
        if (cfg.integer_flow and not cfg.relax_binary)
        else highspy.HighsVarType.kContinuous
    )

    y_vars = {}
    for a in arcs:
        cap_p, cap_w = eff_caps[a.arc_id]
        ub = 0.0 if (cap_p <= 1e-9 or cap_w <= 1e-9) else 1.0
        y_vars[a.arc_id] = h.addVariable(lb=0.0, ub=ub, type=y_type, name=f"y_{a.arc_id}")

    x_vars: Dict[Tuple[str, str], object] = {}
    for a in arcs:
        cap_p, _ = eff_caps[a.arc_id]
        for c in comms:
            d_eff = eff_demands[c.commodity_id]
            ub = min(cap_p, d_eff) if cap_p > 1e-9 else 0.0
            x_vars[(a.arc_id, c.commodity_id)] = h.addVariable(
                lb=0.0,
                ub=ub,
                type=x_type,
                name=f"x_{a.arc_id}_{c.commodity_id}",
            )

    # Objective: fixed setup + variable passenger transport cost
    obj_expr = highspy.HighsLinearObjective() if False else None
    fixed_terms = [
        (cfg.fixed_cost_mult * a.fixed_cost) * y_vars[a.arc_id]
        for a in arcs
    ]
    var_terms = [
        (cfg.var_cost_mult * a.var_cost) * x_vars[(a.arc_id, c.commodity_id)]
        for a in arcs
        for c in comms
    ]
    total_obj = sum(fixed_terms) + sum(var_terms)

    # Adjacency lists for fast constraint construction
    out_arcs: Dict[str, List[ArcSpec]] = defaultdict(list)
    in_arcs: Dict[str, List[ArcSpec]] = defaultdict(list)
    for a in arcs:
        out_arcs[a.u].append(a)
        in_arcs[a.v].append(a)

    num_constrs = 0

    # 1. Flow conservation constraints
    for c in comms:
        d_eff = eff_demands[c.commodity_id]
        for n in nodes:
            rhs = 0.0
            if n.node_id == c.origin:
                rhs = d_eff
            elif n.node_id == c.destination:
                rhs = -d_eff
            lhs = sum(x_vars[(a.arc_id, c.commodity_id)] for a in out_arcs[n.node_id]) - sum(
                x_vars[(a.arc_id, c.commodity_id)] for a in in_arcs[n.node_id]
            )
            h.addConstr(lhs == rhs)
            num_constrs += 1

    # 2. Bundle passenger and baggage/cargo weight capacity constraints
    for a in arcs:
        cap_p, cap_w = eff_caps[a.arc_id]
        y_a = y_vars[a.arc_id]
        pax_sum = sum(x_vars[(a.arc_id, c.commodity_id)] for c in comms)
        wt_sum = sum(
            eff_weights[c.commodity_id] * x_vars[(a.arc_id, c.commodity_id)]
            for c in comms
        )
        h.addConstr(pax_sum - cap_p * y_a <= 0.0)
        h.addConstr(wt_sum - cap_w * y_a <= 0.0)
        num_constrs += 2

        # 3. Strong disaggregated linking cuts
        if cfg.strong_cuts:
            for c in comms:
                d_eff = eff_demands[c.commodity_id]
                h.addConstr(x_vars[(a.arc_id, c.commodity_id)] - d_eff * y_a <= 0.0)
                num_constrs += 1

    h.setObjective(total_obj, highspy.ObjSense.kMinimize)
    if cfg.warm_start_y is not None and not cfg.relax_binary:
        ws_indices = []
        ws_values = []
        for aid, var in y_vars.items():
            if aid in cfg.warm_start_y:
                ws_indices.append(var.index)
                ws_values.append(float(round(cfg.warm_start_y[aid])))
        if cfg.warm_start_x is not None:
            for key, var in x_vars.items():
                if key in cfg.warm_start_x:
                    ws_indices.append(var.index)
                    ws_values.append(float(cfg.warm_start_x[key]))
        if ws_indices:
            h.setSolution(len(ws_indices), ws_indices, ws_values)
    h.run()
    solve_time = time.perf_counter() - t0

    status_str = h.modelStatusToString(h.getModelStatus())
    info = h.getInfo()
    sol = h.getSolution()

    num_vars = len(y_vars) + len(x_vars)
    if not sol.value_valid:
        return SolveResult(
            status=status_str,
            objective=float("inf"),
            fixed_cost=float("inf"),
            variable_cost=float("inf"),
            solve_time_sec=solve_time,
            mip_node_count=int(getattr(info, "mip_node_count", 0)),
            mip_gap=float("inf"),
            mip_dual_bound=float("nan"),
            simplex_iterations=int(getattr(info, "simplex_iteration_count", 0)),
            num_variables=num_vars,
            num_constraints=num_constrs,
            active_arcs=[],
            active_express_count=0,
            active_trunk_count=0,
            total_demand_pax=sum(eff_demands.values()),
            avg_hops_per_pax=0.0,
            direct_pax_share=0.0,
            transfer_pax_share=0.0,
            hub_routed_pax_share=0.0,
            trunk_pax_km_share=0.0,
            mean_active_pax_util=0.0,
            mean_active_weight_util=0.0,
            arc_usages={},
            y_values={},
            x_values={},
        )

    y_vals = {aid: float(h.val(var)) for aid, var in y_vars.items()}
    x_vals = {key: float(h.val(var)) for key, var in x_vars.items()}

    fixed_cost = sum(cfg.fixed_cost_mult * a.fixed_cost * y_vals[a.arc_id] for a in arcs)
    var_cost = sum(
        cfg.var_cost_mult * a.var_cost * x_vals[(a.arc_id, c.commodity_id)]
        for a in arcs
        for c in comms
    )

    arc_usages: Dict[str, ArcUsage] = {}
    active_arcs: List[str] = []
    active_express = 0
    active_trunk = 0
    total_pax_hops = 0.0
    total_pax_km = 0.0
    trunk_pax_km = 0.0

    for a in arcs:
        cap_p, cap_w = eff_caps[a.arc_id]
        y_v = y_vals[a.arc_id]
        p_flow = sum(x_vals[(a.arc_id, c.commodity_id)] for c in comms)
        w_flow = sum(
            eff_weights[c.commodity_id] * x_vals[(a.arc_id, c.commodity_id)]
            for c in comms
        )
        p_util = (p_flow / cap_p) if cap_p > 1e-9 else 0.0
        w_util = (w_flow / cap_w) if cap_w > 1e-9 else 0.0
        is_active = y_v > 0.5 or (cfg.relax_binary and y_v > 1e-5)
        if is_active:
            active_arcs.append(a.arc_id)
            if a.mode == "express_small":
                active_express += 1
            else:
                active_trunk += 1

        total_pax_hops += p_flow
        total_pax_km += p_flow * a.distance
        if a.mode == "trunk_high":
            trunk_pax_km += p_flow * a.distance

        arc_usages[a.arc_id] = ArcUsage(
            arc_id=a.arc_id,
            u=a.u,
            v=a.v,
            mode=a.mode,
            corridor_type=a.corridor_type,
            y_val=y_v,
            pax_flow=p_flow,
            weight_flow=w_flow,
            cap_pax_eff=cap_p,
            cap_weight_eff=cap_w,
            pax_util=p_util,
            weight_util=w_util,
            binding_pax=is_active and cap_p > 1e-9 and abs(p_flow - cap_p * y_v) < 1e-4,
            binding_weight=is_active and cap_w > 1e-9 and abs(w_flow - cap_w * y_v) < 1e-4,
        )

    total_demand = sum(eff_demands.values())
    direct_total = 0.0
    transfer_total = 0.0
    hub_total = 0.0
    for c in comms:
        c_flows = {a.arc_id: x_vals[(a.arc_id, c.commodity_id)] for a in arcs}
        d_p, t_p, h_p = _decompose_commodity_hops(
            inst, c, eff_demands[c.commodity_id], c_flows
        )
        direct_total += d_p
        transfer_total += t_p
        hub_total += h_p

    active_u_list = [arc_usages[aid] for aid in active_arcs]
    mean_pax_util = (
        sum(u.pax_util for u in active_u_list) / len(active_u_list)
        if active_u_list
        else 0.0
    )
    mean_wt_util = (
        sum(u.weight_util for u in active_u_list) / len(active_u_list)
        if active_u_list
        else 0.0
    )

    return SolveResult(
        status=status_str,
        objective=float(info.objective_function_value),
        fixed_cost=float(fixed_cost),
        variable_cost=float(var_cost),
        solve_time_sec=solve_time,
        mip_node_count=int(getattr(info, "mip_node_count", 0)),
        mip_gap=float(getattr(info, "mip_gap", 0.0)),
        mip_dual_bound=float(getattr(info, "mip_dual_bound", info.objective_function_value)),
        simplex_iterations=int(getattr(info, "simplex_iteration_count", 0)),
        num_variables=num_vars,
        num_constraints=num_constrs,
        active_arcs=active_arcs,
        active_express_count=active_express,
        active_trunk_count=active_trunk,
        total_demand_pax=total_demand,
        avg_hops_per_pax=(total_pax_hops / total_demand) if total_demand > 1e-9 else 0.0,
        direct_pax_share=(direct_total / total_demand) if total_demand > 1e-9 else 0.0,
        transfer_pax_share=(transfer_total / total_demand) if total_demand > 1e-9 else 0.0,
        hub_routed_pax_share=(hub_total / total_demand) if total_demand > 1e-9 else 0.0,
        trunk_pax_km_share=(trunk_pax_km / total_pax_km) if total_pax_km > 1e-9 else 0.0,
        mean_active_pax_util=mean_pax_util,
        mean_active_weight_util=mean_wt_util,
        arc_usages=arc_usages,
        y_values=y_vals,
        x_values=x_vals,
    )


def analyze_fixed_lp_duals(
    inst: NetworkInstance,
    milp_result: SolveResult,
    cfg: Optional[ModelConfig] = None,
) -> DualInfo:
    """Fix binary variables y = y* and extract shadow prices and degeneracy metrics."""
    if cfg is None:
        cfg = ModelConfig()

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("presolve", "off")  # preserve full constraint duals for inspection

    arcs = inst.arcs
    comms = inst.commodities
    nodes = inst.nodes

    eff_caps = {a.arc_id: effective_arc_capacities(a, cfg) for a in arcs}
    eff_demands = {c.commodity_id: c.demand * cfg.demand_mult for c in comms}
    eff_weights = {c.commodity_id: c.weight_per_pax * cfg.weight_mult for c in comms}

    active_set = {aid for aid, yv in milp_result.y_values.items() if yv > 0.5}

    x_vars: Dict[Tuple[str, str], object] = {}
    for a in arcs:
        cap_p, _ = eff_caps[a.arc_id]
        is_open = a.arc_id in active_set
        for c in comms:
            ub = min(cap_p, eff_demands[c.commodity_id]) if is_open else 0.0
            x_vars[(a.arc_id, c.commodity_id)] = h.addVariable(lb=0.0, ub=ub)

    obj = sum(
        (cfg.var_cost_mult * a.var_cost) * x_vars[(a.arc_id, c.commodity_id)]
        for a in arcs
        for c in comms
    )

    out_arcs: Dict[str, List[ArcSpec]] = defaultdict(list)
    in_arcs: Dict[str, List[ArcSpec]] = defaultdict(list)
    for a in arcs:
        out_arcs[a.u].append(a)
        in_arcs[a.v].append(a)

    for c in comms:
        d_eff = eff_demands[c.commodity_id]
        for n in nodes:
            rhs = d_eff if n.node_id == c.origin else (-d_eff if n.node_id == c.destination else 0.0)
            lhs = sum(x_vars[(a.arc_id, c.commodity_id)] for a in out_arcs[n.node_id]) - sum(
                x_vars[(a.arc_id, c.commodity_id)] for a in in_arcs[n.node_id]
            )
            h.addConstr(lhs == rhs)

    pax_constrs: Dict[str, object] = {}
    wt_constrs: Dict[str, object] = {}
    for a in arcs:
        if a.arc_id not in active_set:
            continue
        cap_p, cap_w = eff_caps[a.arc_id]
        pax_sum = sum(x_vars[(a.arc_id, c.commodity_id)] for c in comms)
        wt_sum = sum(
            eff_weights[c.commodity_id] * x_vars[(a.arc_id, c.commodity_id)]
            for c in comms
        )
        pax_constrs[a.arc_id] = h.addConstr(pax_sum <= cap_p)
        wt_constrs[a.arc_id] = h.addConstr(wt_sum <= cap_w)

    h.minimize(obj)
    sol = h.getSolution()
    info = h.getInfo()

    pax_shadows: Dict[str, float] = {}
    wt_shadows: Dict[str, float] = {}
    binding_pax: List[str] = []
    binding_wt: List[str] = []
    degen_count = 0

    for aid, constr in pax_constrs.items():
        idx = constr.index
        # For <= constraint, dual <= 0 in minimization; shadow price is -dual >= 0
        sp = max(0.0, -float(sol.row_dual[idx]))
        val = float(sol.row_value[idx])
        cap_p, _ = eff_caps[aid]
        pax_shadows[aid] = sp
        if abs(cap_p - val) < 1e-5:
            binding_pax.append(aid)
            if sp < 1e-6:
                degen_count += 1

    for aid, constr in wt_constrs.items():
        idx = constr.index
        sp = max(0.0, -float(sol.row_dual[idx]))
        val = float(sol.row_value[idx])
        _, cap_w = eff_caps[aid]
        wt_shadows[aid] = sp
        if abs(cap_w - val) < 1e-5:
            binding_wt.append(aid)
            if sp < 1e-6:
                degen_count += 1

    return DualInfo(
        lp_var_cost_obj=float(info.objective_function_value),
        arc_shadow_prices_pax=pax_shadows,
        arc_shadow_prices_weight=wt_shadows,
        binding_pax_arcs=binding_pax,
        binding_weight_arcs=binding_wt,
        degenerate_binding_count=degen_count,
        max_pax_shadow_price=max(pax_shadows.values(), default=0.0),
        max_weight_shadow_price=max(wt_shadows.values(), default=0.0),
    )


def verify_solution_feasibility(
    inst: NetworkInstance,
    res: SolveResult,
    cfg: Optional[ModelConfig] = None,
    tol: float = 1e-4,
) -> None:
    """Assert flow conservation, passenger/weight capacities, and binary linking."""
    if cfg is None:
        cfg = ModelConfig()

    eff_caps = {a.arc_id: effective_arc_capacities(a, cfg) for a in inst.arcs}
    eff_demands = {c.commodity_id: c.demand * cfg.demand_mult for c in inst.commodities}
    eff_weights = {c.commodity_id: c.weight_per_pax * cfg.weight_mult for c in inst.commodities}

    out_arcs: Dict[str, List[ArcSpec]] = defaultdict(list)
    in_arcs: Dict[str, List[ArcSpec]] = defaultdict(list)
    for a in inst.arcs:
        out_arcs[a.u].append(a)
        in_arcs[a.v].append(a)

    for c in inst.commodities:
        d_eff = eff_demands[c.commodity_id]
        for n in inst.nodes:
            expected = d_eff if n.node_id == c.origin else (-d_eff if n.node_id == c.destination else 0.0)
            net_flow = sum(res.x_values[(a.arc_id, c.commodity_id)] for a in out_arcs[n.node_id]) - sum(
                res.x_values[(a.arc_id, c.commodity_id)] for a in in_arcs[n.node_id]
            )
            assert abs(net_flow - expected) <= tol, (
                f"Flow conservation violated at {n.node_id} for {c.commodity_id}: {net_flow} != {expected}"
            )

    for a in inst.arcs:
        cap_p, cap_w = eff_caps[a.arc_id]
        y_v = res.y_values[a.arc_id]
        if not cfg.relax_binary:
            assert min(abs(y_v), abs(y_v - 1.0)) <= tol, f"Non-binary y on {a.arc_id}: {y_v}"
        p_flow = sum(res.x_values[(a.arc_id, c.commodity_id)] for c in inst.commodities)
        w_flow = sum(
            eff_weights[c.commodity_id] * res.x_values[(a.arc_id, c.commodity_id)]
            for c in inst.commodities
        )
        assert p_flow <= cap_p * y_v + tol, f"Pax cap violated on {a.arc_id}: {p_flow} > {cap_p * y_v}"
        assert w_flow <= cap_w * y_v + tol, f"Weight cap violated on {a.arc_id}: {w_flow} > {cap_w * y_v}"


def solve_with_pulp_reference(inst: NetworkInstance, cfg: Optional[ModelConfig] = None) -> float:
    """Reference PuLP implementation using HiGHS backend for cross-verification."""
    if cfg is None:
        cfg = ModelConfig()

    prob = pulp.LpProblem("MC_FCNF_Ref", pulp.LpMinimize)
    eff_caps = {a.arc_id: effective_arc_capacities(a, cfg) for a in inst.arcs}
    eff_demands = {c.commodity_id: c.demand * cfg.demand_mult for c in inst.commodities}
    eff_weights = {c.commodity_id: c.weight_per_pax * cfg.weight_mult for c in inst.commodities}

    y_cat = pulp.LpContinuous if cfg.relax_binary else pulp.LpBinary
    y = {
        a.arc_id: prob.add_variable(
            f"y_{a.arc_id}",
            lowBound=0.0,
            upBound=0.0 if min(eff_caps[a.arc_id]) <= 1e-9 else 1.0,
            cat=y_cat,
        )
        for a in inst.arcs
    }
    x = {
        (a.arc_id, c.commodity_id): prob.add_variable(
            f"x_{a.arc_id}_{c.commodity_id}",
            lowBound=0.0,
            upBound=min(eff_caps[a.arc_id][0], eff_demands[c.commodity_id]),
            cat=pulp.LpContinuous,
        )
        for a in inst.arcs
        for c in inst.commodities
    }

    prob += pulp.lpSum(cfg.fixed_cost_mult * a.fixed_cost * y[a.arc_id] for a in inst.arcs) + pulp.lpSum(
        cfg.var_cost_mult * a.var_cost * x[(a.arc_id, c.commodity_id)]
        for a in inst.arcs
        for c in inst.commodities
    )

    out_arcs: Dict[str, List[ArcSpec]] = defaultdict(list)
    in_arcs: Dict[str, List[ArcSpec]] = defaultdict(list)
    for a in inst.arcs:
        out_arcs[a.u].append(a)
        in_arcs[a.v].append(a)

    for c in inst.commodities:
        d_eff = eff_demands[c.commodity_id]
        for n in inst.nodes:
            rhs = d_eff if n.node_id == c.origin else (-d_eff if n.node_id == c.destination else 0.0)
            prob += (
                pulp.lpSum(x[(a.arc_id, c.commodity_id)] for a in out_arcs[n.node_id])
                - pulp.lpSum(x[(a.arc_id, c.commodity_id)] for a in in_arcs[n.node_id])
                == rhs
            )

    for a in inst.arcs:
        cap_p, cap_w = eff_caps[a.arc_id]
        prob += pulp.lpSum(x[(a.arc_id, c.commodity_id)] for c in inst.commodities) <= cap_p * y[a.arc_id]
        prob += (
            pulp.lpSum(eff_weights[c.commodity_id] * x[(a.arc_id, c.commodity_id)] for c in inst.commodities)
            <= cap_w * y[a.arc_id]
        )
        if cfg.strong_cuts:
            for c in inst.commodities:
                prob += x[(a.arc_id, c.commodity_id)] <= eff_demands[c.commodity_id] * y[a.arc_id]

    solver = pulp.HiGHS(msg=False)
    prob.solve(solver)
    return float(pulp.value(prob.objective))
