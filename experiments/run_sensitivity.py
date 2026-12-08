"""What-If sensitivity analyses: capacity shocks, fixed-cost regime shifts, and dual bottlenecks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.data_generator import NetworkInstance
from src.model import (
    ModelConfig,
    analyze_fixed_lp_duals,
    solve_mc_fcnf,
    verify_solution_feasibility,
)

ROOT = Path(__file__).resolve().parent.parent


def run_capacity_shocks(inst: NetworkInstance, out_dir: Path) -> pd.DataFrame:
    """Evaluate hub and corridor capacity disruptions plus dual shadow-price shifts."""
    base_cfg = ModelConfig(strong_cuts=True)
    base_res = solve_mc_fcnf(inst, base_cfg)
    base_active = set(base_res.active_arcs)
    base_obj = base_res.objective

    scenarios = [
        ("Baseline (100% Cap)", {}),
        ("H2 Shock (-25% Cap)", {"hub_cap_overrides": {"H2": 0.75}}),
        ("H2 Shock (-50% Cap)", {"hub_cap_overrides": {"H2": 0.50}}),
        ("H2 Shock (-75% Cap)", {"hub_cap_overrides": {"H2": 0.25}}),
        ("H2 Shutdown (0% Cap)", {"hub_cap_overrides": {"H2": 0.00}}),
        ("H1 Shock (-50% Cap)", {"hub_cap_overrides": {"H1": 0.50}}),
        ("H1 Shutdown (0% Cap)", {"hub_cap_overrides": {"H1": 0.00}}),
        (
            "H1-H2 Trunk Outage",
            {"arc_cap_overrides": {"H1->H2_TRK": 0.0, "H2->H1_TRK": 0.0}},
        ),
    ]

    rows: List[Dict] = []
    for label, overrides in scenarios:
        cfg = ModelConfig(strong_cuts=True, time_limit=25.0, mip_rel_gap=5e-4, **overrides)
        res = solve_mc_fcnf(inst, cfg)
        verify_solution_feasibility(inst, res, cfg)
        dual = analyze_fixed_lp_duals(inst, res, cfg)
        print(f"  [{label}] status={res.status} obj={res.objective:.2f} t={res.solve_time_sec:.2f}s", flush=True)

        curr_active = set(res.active_arcs)
        newly_opened = sorted(curr_active - base_active)
        closed_arcs = sorted(base_active - curr_active)

        rows.append(
            {
                "scenario": label,
                "status": res.status,
                "objective": round(res.objective, 2),
                "cost_delta_pct": round(100.0 * (res.objective - base_obj) / base_obj, 2),
                "fixed_cost": round(res.fixed_cost, 2),
                "variable_cost": round(res.variable_cost, 2),
                "active_arcs": len(res.active_arcs),
                "newly_opened_count": len(newly_opened),
                "closed_count": len(closed_arcs),
                "newly_opened_sample": ";".join(newly_opened[:5]),
                "active_express": res.active_express_count,
                "active_trunk": res.active_trunk_count,
                "avg_hops": round(res.avg_hops_per_pax, 3),
                "transfer_share_pct": round(100.0 * res.transfer_pax_share, 2),
                "hub_share_pct": round(100.0 * res.hub_routed_pax_share, 2),
                "trunk_pax_km_pct": round(100.0 * res.trunk_pax_km_share, 2),
                "mean_pax_util_pct": round(100.0 * res.mean_active_pax_util, 2),
                "binding_pax_arcs": len(dual.binding_pax_arcs),
                "binding_wt_arcs": len(dual.binding_weight_arcs),
                "degenerate_binding": dual.degenerate_binding_count,
                "max_pax_shadow_price": round(dual.max_pax_shadow_price, 2),
                "max_wt_shadow_price": round(dual.max_weight_shadow_price, 2),
                "solve_time_sec": round(res.solve_time_sec, 4),
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "capacity_shocks.csv", index=False)
    return df


def run_fixed_cost_sensitivity(inst: NetworkInstance, out_dir: Path) -> pd.DataFrame:
    """Sweep fixed setup cost multiplier alpha to detect consolidation regime shifts."""
    alphas = [0.10, 0.25, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00, 4.00]
    rows: List[Dict] = []
    prev_res = None

    for alpha in alphas:
        cfg = ModelConfig(
            fixed_cost_mult=alpha,
            strong_cuts=True,
            time_limit=25.0,
            mip_rel_gap=5e-4,
            warm_start_y=prev_res.y_values if prev_res is not None else None,
            warm_start_x=prev_res.x_values if prev_res is not None else None,
        )
        res = solve_mc_fcnf(inst, cfg)
        prev_res = res
        verify_solution_feasibility(inst, res, cfg)
        dual = analyze_fixed_lp_duals(inst, res, cfg)
        print(f"  [alpha={alpha:.2f}] status={res.status} obj={res.objective:.2f} t={res.solve_time_sec:.2f}s", flush=True)

        rows.append(
            {
                "alpha": alpha,
                "objective": round(res.objective, 2),
                "fixed_cost": round(res.fixed_cost, 2),
                "variable_cost": round(res.variable_cost, 2),
                "fixed_share_pct": round(100.0 * res.fixed_cost / res.objective, 2),
                "active_arcs": len(res.active_arcs),
                "active_express": res.active_express_count,
                "active_trunk": res.active_trunk_count,
                "avg_hops": round(res.avg_hops_per_pax, 3),
                "direct_pax_pct": round(100.0 * res.direct_pax_share, 2),
                "transfer_share_pct": round(100.0 * res.transfer_pax_share, 2),
                "hub_share_pct": round(100.0 * res.hub_routed_pax_share, 2),
                "trunk_pax_km_pct": round(100.0 * res.trunk_pax_km_share, 2),
                "mean_pax_util_pct": round(100.0 * res.mean_active_pax_util, 2),
                "mean_wt_util_pct": round(100.0 * res.mean_active_weight_util, 2),
                "binding_pax_arcs": len(dual.binding_pax_arcs),
                "mip_node_count": res.mip_node_count,
                "solve_time_sec": round(res.solve_time_sec, 4),
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "fixed_cost_sensitivity.csv", index=False)
    return df


def run_weight_and_demand_sensitivity(inst: NetworkInstance, out_dir: Path) -> pd.DataFrame:
    """Examine passenger-vs-weight bottleneck switching under demand and baggage growth."""
    rows: List[Dict] = []

    for gamma in [0.60, 0.80, 1.00, 1.15, 1.30, 1.45, 1.60]:
        cfg = ModelConfig(weight_mult=gamma, strong_cuts=True, time_limit=20.0, mip_rel_gap=5e-4)
        res = solve_mc_fcnf(inst, cfg)
        dual = analyze_fixed_lp_duals(inst, res, cfg)
        print(f"  [weight={gamma:.2f}] status={res.status} obj={res.objective:.2f} t={res.solve_time_sec:.2f}s", flush=True)
        rows.append(
            {
                "sweep_type": "weight_mult",
                "multiplier": gamma,
                "status": res.status,
                "objective": round(res.objective, 2),
                "active_arcs": len(res.active_arcs),
                "active_express": res.active_express_count,
                "active_trunk": res.active_trunk_count,
                "mean_pax_util_pct": round(100.0 * res.mean_active_pax_util, 2),
                "mean_wt_util_pct": round(100.0 * res.mean_active_weight_util, 2),
                "binding_pax_arcs": len(dual.binding_pax_arcs),
                "binding_wt_arcs": len(dual.binding_weight_arcs),
                "max_pax_shadow": round(dual.max_pax_shadow_price, 2),
                "max_wt_shadow": round(dual.max_weight_shadow_price, 2),
                "degenerate_binding": dual.degenerate_binding_count,
            }
        )

    for delta in [0.70, 0.85, 1.00, 1.15, 1.30, 1.45]:
        cfg = ModelConfig(demand_mult=delta, strong_cuts=True, time_limit=20.0, mip_rel_gap=5e-4)
        res = solve_mc_fcnf(inst, cfg)
        dual = analyze_fixed_lp_duals(inst, res, cfg)
        print(f"  [demand={delta:.2f}] status={res.status} obj={res.objective:.2f} t={res.solve_time_sec:.2f}s", flush=True)
        rows.append(
            {
                "sweep_type": "demand_mult",
                "multiplier": delta,
                "status": res.status,
                "objective": round(res.objective, 2),
                "active_arcs": len(res.active_arcs),
                "active_express": res.active_express_count,
                "active_trunk": res.active_trunk_count,
                "mean_pax_util_pct": round(100.0 * res.mean_active_pax_util, 2),
                "mean_wt_util_pct": round(100.0 * res.mean_active_weight_util, 2),
                "binding_pax_arcs": len(dual.binding_pax_arcs),
                "binding_wt_arcs": len(dual.binding_weight_arcs),
                "max_pax_shadow": round(dual.max_pax_shadow_price, 2),
                "max_wt_shadow": round(dual.max_weight_shadow_price, 2),
                "degenerate_binding": dual.degenerate_binding_count,
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "weight_demand_sensitivity.csv", index=False)
    return df


def extract_dual_bottlenecks(inst: NetworkInstance, out_dir: Path) -> pd.DataFrame:
    """Extract detailed shadow prices on active arcs across key stress regimes."""
    regimes = [
        ("Baseline", ModelConfig(strong_cuts=True, time_limit=25.0, mip_rel_gap=5e-4)),
        ("H2 Shock (-50%)", ModelConfig(strong_cuts=True, hub_cap_overrides={"H2": 0.50}, time_limit=25.0, mip_rel_gap=5e-4)),
        ("Heavy Baggage (1.45x)", ModelConfig(strong_cuts=True, weight_mult=1.45, time_limit=25.0, mip_rel_gap=5e-4)),
    ]

    rows: List[Dict] = []
    for label, cfg in regimes:
        res = solve_mc_fcnf(inst, cfg)
        dual = analyze_fixed_lp_duals(inst, res, cfg)
        for aid in res.active_arcs:
            usage = res.arc_usages[aid]
            sp_p = dual.arc_shadow_prices_pax.get(aid, 0.0)
            sp_w = dual.arc_shadow_prices_weight.get(aid, 0.0)
            is_bind_p = aid in dual.binding_pax_arcs
            is_bind_w = aid in dual.binding_weight_arcs
            if is_bind_p or is_bind_w or sp_p > 1e-4 or sp_w > 1e-4:
                rows.append(
                    {
                        "regime": label,
                        "arc_id": aid,
                        "mode": usage.mode,
                        "pax_flow": round(usage.pax_flow, 2),
                        "cap_pax_eff": round(usage.cap_pax_eff, 1),
                        "weight_flow": round(usage.weight_flow, 1),
                        "cap_weight_eff": round(usage.cap_weight_eff, 1),
                        "binding_pax": is_bind_p,
                        "binding_wt": is_bind_w,
                        "shadow_price_pax": round(sp_p, 3),
                        "shadow_price_wt": round(sp_w, 3),
                    }
                )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "dual_shadow_prices.csv", index=False)
    return df


if __name__ == "__main__":
    inst_18 = NetworkInstance.load_json(ROOT / "data" / "network_18node.json")
    results_dir = ROOT / "results"

    df_shocks = run_capacity_shocks(inst_18, results_dir)
    print("=== Capacity Shocks ===")
    print(df_shocks.to_string(index=False))

    df_cost = run_fixed_cost_sensitivity(inst_18, results_dir)
    print("\n=== Fixed Cost Sensitivity ===")
    print(df_cost.to_string(index=False))

    df_wd = run_weight_and_demand_sensitivity(inst_18, results_dir)
    print("\n=== Weight & Demand Sensitivity ===")
    print(df_wd.to_string(index=False))

    df_dual = extract_dual_bottlenecks(inst_18, results_dir)
    print("\n=== Binding Arcs & Dual Shadow Prices ===")
    print(df_dual.to_string(index=False))
