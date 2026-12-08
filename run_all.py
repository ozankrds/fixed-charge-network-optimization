"""End-to-end reproducibility pipeline for MC-FCNF optimization experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.run_benchmarks import (
    run_baseline_comparison,
    run_scalability_benchmark,
)
from experiments.run_sensitivity import (
    extract_dual_bottlenecks,
    run_capacity_shocks,
    run_fixed_cost_sensitivity,
    run_weight_and_demand_sensitivity,
)
from src.data_generator import generate_network

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all MC-FCNF optimization experiments and generate outputs."
    )
    parser.add_argument(
        "--skip-scalability",
        action="store_true",
        help="Skip the multi-size Branch-and-Bound scalability sweep.",
    )
    parser.add_argument(
        "--scalability-timeout",
        type=float,
        default=30.0,
        help="Per-solve MILP time limit (seconds) for scalability benchmarks.",
    )
    args = parser.parse_args()

    data_path = ROOT / "data" / "network_18node.json"
    results_dir = ROOT / "results"
    figures_dir = ROOT / "figures"

    print("[1/6] Generating canonical 18-node intermodal network...")
    inst = generate_network(num_nodes=18, seed=42)
    inst.save_json(data_path)

    print("[2/6] Running baseline & formulation comparison...")
    run_baseline_comparison(inst, results_dir)

    if not args.skip_scalability:
        print("[3/6] Running Branch-and-Bound scalability benchmark...")
        run_scalability_benchmark(results_dir, time_limit=args.scalability_timeout)
    else:
        print("[3/6] Skipping scalability benchmark (--skip-scalability).")

    print("[4/6] Running hub & corridor capacity shock scenarios...")
    run_capacity_shocks(inst, results_dir)

    print("[5/6] Running fixed-cost regime-shift and weight/demand sensitivity...")
    run_fixed_cost_sensitivity(inst, results_dir)
    run_weight_and_demand_sensitivity(inst, results_dir)
    extract_dual_bottlenecks(inst, results_dir)

    try:
        from src.visualize import generate_all_figures

        print("[6/6] Generating publication figures and Graphical Abstract...")
        generate_all_figures(inst, results_dir, figures_dir)
    except ImportError:
        print("[6/6] Visualization module not yet installed; skipping figures.")

    print("Pipeline complete. Results saved in:", results_dir)


if __name__ == "__main__":
    main()
