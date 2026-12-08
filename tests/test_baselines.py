"""Unit tests for baseline routing heuristics."""

from src.baselines import (
    solve_amortized_greedy_baseline,
    solve_shortest_path_baseline,
)
from src.data_generator import generate_network
from src.model import ModelConfig, solve_mc_fcnf


def test_baselines_are_feasible_and_bounded_below_by_milp():
    inst = generate_network(num_nodes=18, seed=42)
    cfg = ModelConfig(strong_cuts=True)

    milp = solve_mc_fcnf(inst, cfg)
    naive = solve_shortest_path_baseline(inst, cfg)
    greedy = solve_amortized_greedy_baseline(inst, cfg)

    assert naive.feasible
    assert greedy.feasible
    assert milp.objective <= naive.objective + 1e-4
    assert milp.objective <= greedy.objective + 1e-4
    assert greedy.objective <= naive.objective + 1e-4
