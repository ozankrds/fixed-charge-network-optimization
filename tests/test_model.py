"""Unit and integration tests for the MC-FCNF MILP, LP relaxation, and dual analyzer."""

import pytest

from src.data_generator import generate_network
from src.model import (
    ModelConfig,
    analyze_fixed_lp_duals,
    solve_mc_fcnf,
    solve_with_pulp_reference,
    verify_solution_feasibility,
)


def test_milp_optimal_and_matches_pulp_reference():
    inst = generate_network(num_nodes=12, seed=7, num_commodities=12)
    cfg = ModelConfig(strong_cuts=True)
    res = solve_mc_fcnf(inst, cfg)
    assert res.status == "Optimal"
    verify_solution_feasibility(inst, res, cfg)

    pulp_obj = solve_with_pulp_reference(inst, cfg)
    assert res.objective == pytest.approx(pulp_obj, rel=1e-4)


def test_strong_lp_relaxation_tighter_than_weak_lp():
    inst = generate_network(num_nodes=18, seed=42)
    milp_res = solve_mc_fcnf(inst, ModelConfig(strong_cuts=True))
    lp_strong = solve_mc_fcnf(inst, ModelConfig(strong_cuts=True, relax_binary=True))
    lp_weak = solve_mc_fcnf(inst, ModelConfig(strong_cuts=False, relax_binary=True))

    assert milp_res.status == "Optimal"
    assert lp_weak.objective <= lp_strong.objective + 1e-4
    assert lp_strong.objective <= milp_res.objective + 1e-4
    # Strong disaggregated linking cuts strictly improve LP lower bound
    assert lp_strong.objective > lp_weak.objective + 100.0


def test_dual_analyzer_consistent_with_milp_variable_cost():
    inst = generate_network(num_nodes=18, seed=42)
    cfg = ModelConfig(strong_cuts=True)
    milp_res = solve_mc_fcnf(inst, cfg)
    dual_info = analyze_fixed_lp_duals(inst, milp_res, cfg)

    assert dual_info.lp_var_cost_obj == pytest.approx(milp_res.variable_cost, rel=1e-4)


def test_hub_shutdown_remains_feasible():
    inst = generate_network(num_nodes=18, seed=42)
    cfg = ModelConfig(hub_cap_overrides={"H2": 0.0})
    res = solve_mc_fcnf(inst, cfg)
    assert res.status == "Optimal"
    verify_solution_feasibility(inst, res, cfg)
    # Zero flow through H2
    for aid, usage in res.arc_usages.items():
        if usage.u == "H2" or usage.v == "H2":
            assert usage.pax_flow == pytest.approx(0.0, abs=1e-6)
