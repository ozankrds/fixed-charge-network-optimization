"""Publication-grade figures and Graphical Abstract generator for MC-FCNF."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.data_generator import NetworkInstance
from src.model import ModelConfig, SolveResult, solve_mc_fcnf

# Clean IEEE-friendly typography and colorblind-safe palette
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

NAVY = "#1B365D"
TEAL = "#008080"
ORANGE = "#D95F02"
CRIMSON = "#B2182B"
SLATE = "#5C6B73"
GOLD = "#E6AB02"
LIGHT_GRAY = "#D9DEE3"


def _draw_network_panel(
    ax: plt.Axes,
    inst: NetworkInstance,
    res: SolveResult,
    title: str,
    disrupted_hub: str | None = None,
) -> None:
    """Render directed active flows and mode choices on the 18-node layout."""
    pos = {n.node_id: (n.x, n.y) for n in inst.nodes}

    # Draw faint background physical corridors (unique undirected pairs)
    drawn_bg = set()
    for a in inst.arcs:
        pair = tuple(sorted((a.u, a.v)))
        if pair not in drawn_bg:
            drawn_bg.add(pair)
            x0, y0 = pos[a.u]
            x1, y1 = pos[a.v]
            ax.plot([x0, x1], [y0, y1], color=LIGHT_GRAY, lw=0.65, alpha=0.55, zorder=1)

    # Draw active arcs grouped by mode
    max_flow = max((u.pax_flow for u in res.arc_usages.values()), default=1.0)
    for aid in res.active_arcs:
        usage = res.arc_usages[aid]
        if usage.pax_flow <= 1e-4:
            continue
        x0, y0 = pos[usage.u]
        x1, y1 = pos[usage.v]
        is_trunk = usage.mode == "trunk_high"
        color = NAVY if is_trunk else ORANGE
        lw = 1.1 + 2.8 * (usage.pax_flow / max(max_flow, 1.0))
        rad = 0.12 if is_trunk else -0.10
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.25",
                color=color,
                lw=lw,
                alpha=0.88,
                shrinkA=7,
                shrinkB=7,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=3 if is_trunk else 2,
        )

    # Draw nodes by tier
    for tier, marker, size, color in [
        ("peripheral", "o", 110, SLATE),
        ("regional", "o", 165, TEAL),
        ("hub", "s", 240, NAVY),
    ]:
        xs, ys, labels = [], [], []
        for n in inst.nodes:
            if n.tier != tier:
                continue
            if n.node_id == disrupted_hub:
                continue
            xs.append(n.x)
            ys.append(n.y)
            labels.append(n.node_id)
        if xs:
            ax.scatter(
                xs, ys, s=size, c=color, marker=marker, edgecolors="white", linewidths=1.1, zorder=5
            )
            for x, y, lbl in zip(xs, ys, labels):
                ax.text(
                    x,
                    y,
                    lbl,
                    color="white",
                    fontsize=6.6 if tier == "peripheral" else 7.2,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=6,
                )

    if disrupted_hub and disrupted_hub in pos:
        dx, dy = pos[disrupted_hub]
        ax.scatter([dx], [dy], s=260, c=CRIMSON, marker="X", edgecolors="white", linewidths=1.2, zorder=7)
        ax.text(dx, dy - 4.8, f"{disrupted_hub} (OFF)", color=CRIMSON, fontsize=7.5, fontweight="bold", ha="center", zorder=7)

    ax.set_title(title, pad=8)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 75)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")
        spine.set_linewidth(0.8)


def plot_network_regimes(inst: NetworkInstance, figures_dir: Path) -> None:
    """Figure 1: Side-by-side optimal network topology across strategic regimes."""
    res_base = solve_mc_fcnf(inst, ModelConfig(strong_cuts=True, time_limit=25.0, mip_rel_gap=5e-4))
    res_shock = solve_mc_fcnf(
        inst, ModelConfig(strong_cuts=True, hub_cap_overrides={"H2": 0.0}, time_limit=25.0, mip_rel_gap=5e-4)
    )
    res_prev = res_base
    for a_val in (2.0, 2.5, 3.0):
        res_prev = solve_mc_fcnf(
            inst,
            ModelConfig(
                strong_cuts=True,
                fixed_cost_mult=a_val,
                time_limit=25.0,
                mip_rel_gap=5e-4,
                warm_start_y=res_prev.y_values,
                warm_start_x=res_prev.x_values,
            ),
        )
    res_high = res_prev

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), constrained_layout=True)

    _draw_network_panel(
        axes[0],
        inst,
        res_base,
        f"(a) Baseline Optimum ($\\alpha=1.0$)\nCost: {res_base.objective:,.0f} | Active: {len(res_base.active_arcs)} arcs (6 Trunk)",
    )
    _draw_network_panel(
        axes[1],
        inst,
        res_shock,
        f"(b) Hub H2 Shutdown (0% Cap)\nCost: {res_shock.objective:,.0f} (+12.9%) | Active: {len(res_shock.active_arcs)} arcs",
        disrupted_hub="H2",
    )
    _draw_network_panel(
        axes[2],
        inst,
        res_high,
        f"(c) High Fixed Cost ($\\alpha=3.0$)\nCost: {res_high.objective:,.0f} | Active: {len(res_high.active_arcs)} arcs ({res_high.active_trunk_count} Trunk)",
    )

    legend_handles = [
        mpatches.Patch(color=NAVY, label="Hub Node / Trunk-High Arc (190 pax)"),
        mpatches.Patch(color=TEAL, label="Regional Center"),
        mpatches.Patch(color=SLATE, label="Peripheral Terminal"),
        mpatches.Patch(color=ORANGE, label="Express-Small Arc (55 pax)"),
        mpatches.Patch(color=CRIMSON, label="Disrupted Hub (0% Capacity)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, -0.07),
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "fig1_network_regimes.png", bbox_inches="tight")
    fig.savefig(figures_dir / "fig1_network_regimes.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fixed_cost_sensitivity(results_dir: Path, figures_dir: Path) -> None:
    """Figure 2: Cost decomposition and consolidation regime shift vs. alpha."""
    df = pd.read_csv(results_dir / "fixed_cost_sensitivity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)

    x = np.arange(len(df))
    labels = [f"{a:g}" for a in df["alpha"]]
    ax1.bar(x, df["variable_cost"] / 1000.0, width=0.62, color=TEAL, label="Variable Passenger Cost")
    ax1.bar(
        x,
        df["fixed_cost"] / 1000.0,
        width=0.62,
        bottom=df["variable_cost"] / 1000.0,
        color=NAVY,
        label="Fixed Dispatch Cost",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30)
    ax1.set_xlabel("Fixed-Cost Multiplier ($\\alpha$)")
    ax1.set_ylabel("Total System Cost (Thousands)")
    ax1.set_title("(a) Optimal Cost Breakdown & Active Services")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, df["active_arcs"], color=ORANGE, marker="o", lw=2.0, label="Total Active Arcs")
    ax1_r.set_ylabel("Opened Arcs ($\\sum y_a^*$)", color=ORANGE)
    ax1_r.tick_params(axis="y", labelcolor=ORANGE)
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white")

    ax2.plot(df["alpha"], df["trunk_pax_km_pct"], marker="s", lw=2.2, color=NAVY, label="Trunk Pax-km Share (%)")
    ax2.plot(df["alpha"], df["hub_share_pct"], marker="^", lw=2.0, color=TEAL, label="Hub-Routed Pax (%)")
    ax2.plot(df["alpha"], df["mean_pax_util_pct"], marker="o", lw=2.0, color=GOLD, label="Mean Vehicle Load Factor (%)")
    ax2.plot(df["alpha"], df["direct_pax_pct"], marker="D", lw=2.0, linestyle="--", color=ORANGE, label="Direct (1-Hop) Pax (%)")
    ax2.axvline(1.0, color="#64748B", linestyle=":", lw=1.2)
    ax2.text(1.04, 12, "Baseline\n($\\alpha=1$)", fontsize=8, color="#475569")
    ax2.set_xlabel("Fixed-Cost Multiplier ($\\alpha$)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 102)
    ax2.set_title("(b) Consolidation Shift: Direct Express to Hub-Trunk")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="best", frameon=True, facecolor="white")

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "fig2_fixed_cost_regime_shift.png", bbox_inches="tight")
    fig.savefig(figures_dir / "fig2_fixed_cost_regime_shift.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_shocks_and_bottlenecks(results_dir: Path, figures_dir: Path) -> None:
    """Figure 3: Hub disruption impact and passenger-vs-weight constraint switching."""
    df_s = pd.read_csv(results_dir / "capacity_shocks.csv")
    df_w = pd.read_csv(results_dir / "weight_demand_sensitivity.csv")
    df_wt = df_w[df_w["sweep_type"] == "weight_mult"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    # Left: Shock cost delta (%)
    short_names = [
        s.replace("Baseline (100% Cap)", "Base")
        .replace("H2 Shock (-25% Cap)", "H2 -25%")
        .replace("H2 Shock (-50% Cap)", "H2 -50%")
        .replace("H2 Shock (-75% Cap)", "H2 -75%")
        .replace("H2 Shutdown (0% Cap)", "H2 Off")
        .replace("H1 Shock (-50% Cap)", "H1 -50%")
        .replace("H1 Shutdown (0% Cap)", "H1 Off")
        .replace("H1-H2 Trunk Outage", "H1-H2 Out")
        for s in df_s["scenario"]
    ]
    colors = [SLATE if i == 0 else (CRIMSON if "H2 " in n else TEAL) for i, n in enumerate(short_names)]
    bars = ax1.bar(np.arange(len(df_s)), df_s["cost_delta_pct"], color=colors, width=0.62)
    ax1.set_xticks(np.arange(len(df_s)))
    ax1.set_xticklabels(short_names, rotation=28, ha="right")
    ax1.set_ylabel("Total Cost Increase vs. Baseline (%)")
    ax1.set_title("(a) Capacity Shock Impact & Hub Centrality Asymmetry")
    ax1.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, df_s["cost_delta_pct"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.3,
            f"+{val:.1f}%" if val > 0 else "0%",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

    # Right: Weight multiplier vs binding constraints & shadow prices
    ax2.plot(
        df_wt["multiplier"],
        df_wt["binding_pax_arcs"],
        marker="o",
        lw=2.2,
        color=NAVY,
        label="Binding Passenger Cap Arcs",
    )
    ax2.plot(
        df_wt["multiplier"],
        df_wt["binding_wt_arcs"],
        marker="s",
        lw=2.2,
        color=CRIMSON,
        label="Binding Weight Cap Arcs",
    )
    ax2.set_xlabel("Baggage / Cargo Weight Multiplier ($\\gamma$)")
    ax2.set_ylabel("Count of Binding Arcs")
    ax2.set_title("(b) Dual Bottleneck Transition Under Weight Growth")
    ax2.grid(axis="y", alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        df_wt["multiplier"],
        df_wt["max_wt_shadow"],
        marker="^",
        linestyle="--",
        lw=1.8,
        color=ORANGE,
        label="Max Weight Shadow Price ($/kg)",
    )
    ax2_r.set_ylabel("Max Weight Shadow Price", color=ORANGE)
    ax2_r.tick_params(axis="y", labelcolor=ORANGE)
    ax2_r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white")

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "fig3_capacity_shocks_and_duals.png", bbox_inches="tight")
    fig.savefig(figures_dir / "fig3_capacity_shocks_and_duals.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_method_and_scalability(results_dir: Path, figures_dir: Path) -> None:
    """Figure 4: Baseline comparison and Branch-and-Bound scalability."""
    df_b = pd.read_csv(results_dir / "baseline_comparison.csv")
    df_sc = pd.read_csv(results_dir / "scalability_benchmark.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    # Left: Select key methods cleanly
    keep = [
        "LP Relaxation (Weak Big-M)",
        "LP Relaxation (Strong Cuts)",
        "MILP (Strong Cuts, Continuous Flow)",
        "Amortized Greedy (Fixed-Cost Aware)",
        "Naive Shortest-Path (Var-Cost Only)",
    ]
    sub = df_b[df_b["method"].isin(keep)].copy()
    order_map = {m: idx for idx, m in enumerate(keep)}
    sub["ord"] = sub["method"].map(order_map)
    sub = sub.sort_values("ord")
    short_lbl = {
        "LP Relaxation (Weak Big-M)": "LP Relax\n(Weak Big-M)",
        "LP Relaxation (Strong Cuts)": "LP Relax\n(Strong Cuts)",
        "MILP (Strong Cuts, Continuous Flow)": "Exact MILP\n(Optimum)",
        "Amortized Greedy (Fixed-Cost Aware)": "Amortized\nGreedy",
        "Naive Shortest-Path (Var-Cost Only)": "Naive\nShortest-Path",
    }
    sub["lbl"] = sub["method"].map(short_lbl)
    bar_colors = [SLATE, TEAL, NAVY, GOLD, CRIMSON]
    bars = ax1.bar(np.arange(len(sub)), sub["objective"] / 1000.0, color=bar_colors, width=0.58)
    ax1.set_xticks(np.arange(len(sub)))
    ax1.set_xticklabels(sub["lbl"])
    ax1.set_ylabel("Total Cost Objective (Thousands)")
    ax1.set_title("(a) Formulation Tightness & Baseline Comparison")
    ax1.grid(axis="y", alpha=0.25)
    for bar, (_, row) in zip(bars, sub.iterrows()):
        gap = row["gap_vs_milp_pct"]
        tag = "Opt" if abs(gap) < 1e-6 else (f"{gap:+.1f}%" if gap > 0 else f"{gap:.1f}%")
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.8,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(sub["objective"] / 1000.0) * 1.15)

    # Right: Scalability runtime (log) & integrality gap
    ax2.plot(
        df_sc["num_nodes"],
        df_sc["strong_time_sec"],
        marker="o",
        lw=2.2,
        color=NAVY,
        label="Strong MILP Time (s)",
    )
    ax2.plot(
        df_sc["num_nodes"],
        df_sc["weak_time_sec"],
        marker="s",
        lw=2.0,
        linestyle="--",
        color=ORANGE,
        label="Weak Big-M MILP Time (s)",
    )
    ax2.set_yscale("log")
    ax2.axhline(45.0, color=CRIMSON, linestyle=":", lw=1.2)
    ax2.text(10.3, 49.0, "45s Solver Cap", color=CRIMSON, fontsize=7.8)
    ax2.set_xlabel("Network Size ($|V|$ Nodes)")
    ax2.set_ylabel("Solve Time in Seconds (Log Scale)")
    ax2.set_title("(b) NP-Hard Scalability & LP Integrality Gap")
    ax2.grid(True, which="both", alpha=0.22)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        df_sc["num_nodes"],
        df_sc["strong_integrality_gap_pct"],
        marker="^",
        lw=1.8,
        color=TEAL,
        label="Strong LP Gap (%)",
    )
    ax2_r.plot(
        df_sc["num_nodes"],
        df_sc["weak_integrality_gap_pct"],
        marker="d",
        lw=1.6,
        linestyle=":",
        color="#7C3AED",
        label="Weak LP Gap (%)",
    )
    ax2_r.set_ylabel("Root LP Integrality Gap (%)", color=TEAL)
    ax2_r.set_ylim(0, 34)
    ax2_r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", fontsize=7.5)

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "fig4_method_and_scalability.png", bbox_inches="tight")
    fig.savefig(figures_dir / "fig4_method_and_scalability.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_graphical_abstract(
    inst: NetworkInstance, results_dir: Path, figures_dir: Path
) -> None:
    """Create a 3-column high-resolution Graphical Abstract summarizing the paper."""
    df_b = pd.read_csv(results_dir / "baseline_comparison.csv")
    df_cost = pd.read_csv(results_dir / "fixed_cost_sensitivity.csv")
    df_s = pd.read_csv(results_dir / "capacity_shocks.csv")
    res_base = solve_mc_fcnf(inst, ModelConfig(strong_cuts=True))

    fig = plt.figure(figsize=(16.5, 8.8), facecolor="#F8FAFC")
    gs = fig.add_gridspec(
        3, 3, height_ratios=[0.14, 0.43, 0.43], width_ratios=[1.05, 0.95, 1.05], hspace=0.44, wspace=0.28
    )

    # Top Banner
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.add_patch(
        mpatches.FancyBboxPatch(
            (0.0, 0.05), 1.0, 0.9, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor=NAVY, edgecolor="none"
        )
    )
    ax_title.text(
        0.5,
        0.64,
        "Fixed-Charge Intermodal Network Flow & Capacity Optimization (MC-FCNF)",
        color="white",
        fontsize=15.5,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax_title.text(
        0.5,
        0.26,
        "Strong-Cut MILP Formulation  |  Branch-and-Bound & Dual Shadow-Price Analysis  |  Disruption & Consolidation Regimes",
        color="#CBD5E1",
        fontsize=10.2,
        ha="center",
        va="center",
    )

    # Column 1 Top: Network Topology & Optimal Flows
    ax_net = fig.add_subplot(gs[1, 0])
    ax_net.set_facecolor("white")
    _draw_network_panel(
        ax_net,
        inst,
        res_base,
        "1. Three-Tier Intermodal Network (18 Nodes, 162 Arcs)",
    )

    # Column 1 Bottom: Mathematical Core Box
    ax_math = fig.add_subplot(gs[2, 0])
    ax_math.axis("off")
    ax_math.add_patch(
        mpatches.FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor="white", edgecolor="#CBD5E1", lw=1.2
        )
    )
    ax_math.text(0.05, 0.87, "2. MILP Formulation (NP-Hard)", fontsize=10.5, fontweight="bold", color=NAVY)
    math_lines = [
        r"$\min \sum_{a} f_a y_a + \sum_{a,k} c_a x_a^k$  ($y_a \in \{0,1\},\; x_a^k \geq 0$)",
        r"• Flow conservation across 26 O-D pairs",
        r"• Dual caps: $\sum_k x_a^k \leq u_a^{\mathrm{pax}} y_a$ & $\sum_k w_k x_a^k \leq u_a^{\mathrm{kg}} y_a$",
        r"• Strong cuts: $x_a^k \leq d_k y_a$ (LP gap: $24.4\% \rightarrow 0.22\%$)",
    ]
    for i, line in enumerate(math_lines):
        ax_math.text(0.05, 0.67 - i * 0.19, line, fontsize=8.3, color="#1E293B", va="center")

    # Column 2 Top: Cost & Baseline Savings Bar Chart
    ax_base = fig.add_subplot(gs[1, 1])
    ax_base.set_facecolor("white")
    methods = [
        ("LP Weak", float(df_b.loc[df_b["method"] == "LP Relaxation (Weak Big-M)", "objective"].iloc[0])),
        ("LP Strong", float(df_b.loc[df_b["method"] == "LP Relaxation (Strong Cuts)", "objective"].iloc[0])),
        ("MILP Opt", float(df_b.loc[df_b["method"] == "MILP (Strong Cuts, Continuous Flow)", "objective"].iloc[0])),
        ("Greedy", float(df_b.loc[df_b["method"] == "Amortized Greedy (Fixed-Cost Aware)", "objective"].iloc[0])),
        ("Shortest", float(df_b.loc[df_b["method"] == "Naive Shortest-Path (Var-Cost Only)", "objective"].iloc[0])),
    ]
    m_lbls, m_vals = zip(*methods)
    m_cols = [SLATE, TEAL, NAVY, GOLD, CRIMSON]
    bars = ax_base.bar(np.arange(len(m_lbls)), np.array(m_vals) / 1000.0, color=m_cols, width=0.58)
    ax_base.set_xticks(np.arange(len(m_lbls)))
    ax_base.set_xticklabels(m_lbls, fontsize=8.3)
    ax_base.set_ylabel("Total Cost (Thousands)")
    ax_base.set_title("3. Exact MILP vs. Relaxations & Heuristics")
    ax_base.grid(axis="y", alpha=0.25)
    ax_base.set_ylim(0, max(m_vals) / 1000.0 * 1.18)
    tags = ["-24.4%", "-0.22%", "Opt", "+22.7%", "+45.5%"]
    for b, t in zip(bars, tags):
        ax_base.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, t, ha="center", fontsize=8.0, fontweight="bold")

    # Column 2 Bottom: Key Methodological Findings Box
    ax_find = fig.add_subplot(gs[2, 1])
    ax_find.axis("off")
    ax_find.add_patch(
        mpatches.FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor="white", edgecolor="#CBD5E1", lw=1.2
        )
    )
    ax_find.text(0.05, 0.87, "4. Methodological Takeaways", fontsize=10.5, fontweight="bold", color=NAVY)
    bullets = [
        "• Strong cuts tighten root LP gap >100x (0.22%).",
        "• MILP cuts cost 18.5% vs. Greedy & 31.3% vs. SP.",
        "• Continuous vs. integer flow: same opt, 12.8x faster.",
        "• Fixed-y* duals expose weight & hub bottlenecks.",
    ]
    for i, line in enumerate(bullets):
        ax_find.text(0.05, 0.67 - i * 0.19, line, fontsize=8.4, color="#1E293B", va="center")

    # Column 3 Top: Consolidation Regime Shift
    ax_shift = fig.add_subplot(gs[1, 2])
    ax_shift.set_facecolor("white")
    ax_shift.plot(df_cost["alpha"], df_cost["trunk_pax_km_pct"], marker="s", lw=2.1, color=NAVY, label="Trunk Pax-km (%)")
    ax_shift.plot(df_cost["alpha"], df_cost["mean_pax_util_pct"], marker="o", lw=2.0, color=GOLD, label="Load Factor (%)")
    ax_shift.plot(df_cost["alpha"], df_cost["direct_pax_pct"], marker="D", lw=1.9, ls="--", color=ORANGE, label="Direct Express (%)")
    ax_shift.set_xlabel("Fixed-Cost Multiplier ($\\alpha$)")
    ax_shift.set_ylabel("Share / Utilization (%)")
    ax_shift.set_ylim(0, 102)
    ax_shift.set_title("5. Fixed-Cost Consolidation Regime Shift")
    ax_shift.grid(axis="y", alpha=0.25)
    ax_shift.legend(loc="best", fontsize=7.6, frameon=True, facecolor="white")

    # Column 3 Bottom: Capacity Shock Resilience
    ax_shock = fig.add_subplot(gs[2, 2])
    ax_shock.set_facecolor("white")
    sel = df_s[df_s["scenario"].isin(["Baseline (100% Cap)", "H2 Shock (-25% Cap)", "H2 Shock (-50% Cap)", "H2 Shutdown (0% Cap)", "H1 Shutdown (0% Cap)"])]
    lbls_s = ["Base", "H2 -25%", "H2 -50%", "H2 Off", "H1 Off"]
    cols_s = [SLATE, ORANGE, CRIMSON, CRIMSON, TEAL]
    bars_s = ax_shock.bar(np.arange(len(sel)), sel["cost_delta_pct"], color=cols_s, width=0.56)
    ax_shock.set_xticks(np.arange(len(sel)))
    ax_shock.set_xticklabels(lbls_s, fontsize=8.4)
    ax_shock.set_ylabel("Cost Increase (%)")
    ax_shock.set_title("6. Hub Disruption & Rerouting Resilience")
    ax_shock.grid(axis="y", alpha=0.25)
    ax_shock.set_ylim(0, max(sel["cost_delta_pct"]) * 1.25)
    for b, v in zip(bars_s, sel["cost_delta_pct"]):
        ax_shock.text(b.get_x() + b.get_width() / 2.0, v + 0.35, f"+{v:.1f}%" if v > 0 else "0%", ha="center", fontsize=8.0, fontweight="bold")

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "graphical_abstract.png", bbox_inches="tight")
    fig.savefig(figures_dir / "graphical_abstract.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    inst: NetworkInstance, results_dir: Path, figures_dir: Path
) -> None:
    """Generate every paper figure and the Graphical Abstract."""
    plot_network_regimes(inst, figures_dir)
    plot_fixed_cost_sensitivity(results_dir, figures_dir)
    plot_shocks_and_bottlenecks(results_dir, figures_dir)
    plot_method_and_scalability(results_dir, figures_dir)
    plot_graphical_abstract(inst, results_dir, figures_dir)
