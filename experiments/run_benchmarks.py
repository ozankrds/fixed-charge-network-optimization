"""Run baseline comparisons and Branch-and-Bound scalability benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.baselines import (
    solve_amortized_greedy_baseline,
    solve_shortest_path_baseline,
)
from src.data_generator import NetworkInstance, generate_network
from src.model import ModelConfig, solve_mc_fcnf

ROOT = Path(__file__).resolve().parent.parent


def run_baseline_comparison(inst: NetworkInstance, out_dir: Path) -> pd.DataFrame:
    """Compare exact MILP variants, LP relaxations, and heuristic baselines."""
    milp_strong = solve_mc_fcnf(inst, ModelConfig(strong_cuts=True, integer_flow=False))
    milp_int = solve_mc_fcnf(inst, ModelConfig(strong_cuts=True, integer_flow=True))
    milp_weak = solve_mc_fcnf(inst, ModelConfig(strong_cuts=False, integer_flow=False))
    lp_strong = solve_mc_fcnf(inst, ModelConfig(strong_cuts=True, relax_binary=True))
    lp_weak = solve_mc_fcnf(inst, ModelConfig(strong_cuts=False, relax_binary=True))
    naive = solve_shortest_path_baseline(inst, ModelConfig())
    greedy = solve_amortized_greedy_baseline(inst, ModelConfig())

    opt_obj = milp_strong.objective

    rows: List[Dict] = []
    for label, res in [
        ("MILP (Strong Cuts, Continuous Flow)", milp_strong),
        ("MILP (Strong Cuts, Integer Flow)", milp_int),
        ("MILP (Weak Big-M)", milp_weak),
        ("LP Relaxation (Strong Cuts)", lp_strong),
        ("LP Relaxation (Weak Big-M)", lp_weak),
    ]:
        rows.append(
            {
                "method": label,
                "status": res.status,
                "objective": round(res.objective, 2),
                "fixed_cost": round(res.fixed_cost, 2),
                "variable_cost": round(res.variable_cost, 2),
                "gap_vs_milp_pct": round(100.0 * (res.objective - opt_obj) / opt_obj, 2),
                "solve_time_sec": round(res.solve_time_sec, 4),
                "mip_node_count": res.mip_node_count,
                "active_arcs": len(res.active_arcs),
                "active_express": res.active_express_count,
                "active_trunk": res.active_trunk_count,
                "avg_hops": round(res.avg_hops_per_pax, 3),
                "transfer_share_pct": round(100.0 * res.transfer_pax_share, 2),
                "hub_share_pct": round(100.0 * res.hub_routed_pax_share, 2),
                "trunk_pax_km_pct": round(100.0 * res.trunk_pax_km_share, 2),
                "mean_pax_util_pct": round(100.0 * res.mean_active_pax_util, 2),
            }
        )

    for b in [greedy, naive]:
        rows.append(
            {
                "method": b.name,
                "status": "Feasible" if b.feasible else "Infeasible",
                "objective": round(b.objective, 2),
                "fixed_cost": round(b.fixed_cost, 2),
                "variable_cost": round(b.variable_cost, 2),
                "gap_vs_milp_pct": round(100.0 * (b.objective - opt_obj) / opt_obj, 2),
                "solve_time_sec": round(b.solve_time_sec, 4),
                "mip_node_count": 0,
                "active_arcs": b.active_arc_count,
                "active_express": b.active_express_count,
                "active_trunk": b.active_trunk_count,
                "avg_hops": round(b.avg_hops_per_pax, 3),
                "transfer_share_pct": round(100.0 * b.transfer_pax_share, 2),
                "hub_share_pct": round(100.0 * b.hub_routed_pax_share, 2),
                "trunk_pax_km_pct": round(100.0 * b.trunk_pax_km_share, 2),
                "mean_pax_util_pct": round(100.0 * b.mean_active_pax_util, 2),
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "baseline_comparison.csv", index=False)
    return df


def run_scalability_benchmark(
    out_dir: Path,
    node_counts: tuple[int, ...] = (10, 14, 18, 22, 26, 30),
    time_limit: float = 45.0,
) -> pd.DataFrame:
    """Measure B&B runtime, node count, and LP integrality gap across network sizes."""
    rows: List[Dict] = []
    for n in node_counts:
        inst = generate_network(num_nodes=n, seed=42)
        strong_milp = solve_mc_fcnf(
            inst, ModelConfig(strong_cuts=True, time_limit=time_limit)
        )
        strong_lp = solve_mc_fcnf(
            inst, ModelConfig(strong_cuts=True, relax_binary=True)
        )
        weak_milp = solve_mc_fcnf(
            inst, ModelConfig(strong_cuts=False, time_limit=time_limit)
        )
        weak_lp = solve_mc_fcnf(
            inst, ModelConfig(strong_cuts=False, relax_binary=True)
        )

        strong_igap = (
            100.0 * (strong_milp.objective - strong_lp.objective) / strong_milp.objective
            if strong_milp.objective < float("inf")
            else float("nan")
        )
        weak_igap = (
            100.0 * (weak_milp.objective - weak_lp.objective) / weak_milp.objective
            if weak_milp.objective < float("inf")
            else float("nan")
        )

        rows.append(
            {
                "num_nodes": n,
                "num_arcs": len(inst.arcs),
                "num_commodities": len(inst.commodities),
                "strong_vars": strong_milp.num_variables,
                "strong_constrs": strong_milp.num_constraints,
                "strong_obj": round(strong_milp.objective, 2),
                "strong_lp_bound": round(strong_lp.objective, 2),
                "strong_integrality_gap_pct": round(strong_igap, 2),
                "strong_time_sec": round(strong_milp.solve_time_sec, 4),
                "strong_bb_nodes": strong_milp.mip_node_count,
                "strong_status": strong_milp.status,
                "weak_obj": round(weak_milp.objective, 2),
                "weak_lp_bound": round(weak_lp.objective, 2),
                "weak_integrality_gap_pct": round(weak_igap, 2),
                "weak_time_sec": round(weak_milp.solve_time_sec, 4),
                "weak_bb_nodes": weak_milp.mip_node_count,
                "weak_status": weak_milp.status,
                "weak_mip_gap_pct": round(100.0 * weak_milp.mip_gap, 2),
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "scalability_benchmark.csv", index=False)
    return df


if __name__ == "__main__":
    inst_18 = NetworkInstance.load_json(ROOT / "data" / "network_18node.json")
    results_dir = ROOT / "results"
    df_base = run_baseline_comparison(inst_18, results_dir)
    print("=== Baseline Comparison (18-node) ===")
    print(df_base.to_string(index=False))

    df_scale = run_scalability_benchmark(results_dir)
    print("\n=== Scalability Benchmark ===")
    print(df_scale.to_string(index=False))
