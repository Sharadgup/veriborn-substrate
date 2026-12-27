#!/usr/bin/env python3
"""Generate publication-grade PNG charts from results/verified_benchmark_summary.json."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = (HERE / "verified_benchmark_summary.json") if (HERE / "verified_benchmark_summary.json").exists() else (HERE.parent / "results/verified_benchmark_summary.json")
DATA = json.loads(DATA_PATH.read_text(encoding="utf-8"))
ASSETS = HERE if (HERE / "verified_benchmark_summary.json").exists() else (HERE.parent / "assets")
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "figure.dpi": 200,
})

NAVY = "#142A4C"
GOLD = "#B88A2E"
SLATE = "#64748B"
CRIMSON = "#B91C1C"
TEAL = "#0F766E"


def make_fig1_suite_g():
    sg = DATA["suite_g"]
    labels = ["Stage 1\n(Env A MSE)", "Stage 2\n(Env B Shift MSE)", "Stage 3\n(Env A Retention)"]
    x = np.arange(len(labels))
    w = 0.25
    v_small = [sg["fixed_small"]["envA_mse"], sg["fixed_small"]["envB_mse"], sg["fixed_small"]["envA_retention_mse"]]
    v_large = [sg["fixed_large"]["envA_mse"], sg["fixed_large"]["envB_mse"], sg["fixed_large"]["envA_retention_mse"]]
    v_born = [sg["born_suite_g"]["envA_mse"], sg["born_suite_g"]["envB_mse"], sg["born_suite_g"]["envA_retention_mse"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.65, 1.0]})
    b1 = ax1.bar(x - w, v_small, w, label="Fixed-Small Static (H=2)", color=SLATE)
    b2 = ax1.bar(x, v_large, w, label="Fixed-Large Unfiltered (H=16)", color=CRIMSON)
    b3 = ax1.bar(x + w, v_born, w, label="VeriBORN v1.0 Suite G (Dynamic)", color=NAVY)
    ax1.set_ylabel("Mean Squared Error (Lower is Better)", fontsize=10, fontweight="bold")
    ax1.set_title("Suite G: 100% Label-Free Adaptation & Retention (N=20 Seeds)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 1.12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=8.5, loc="upper left")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    # Subplot 2: Active Edge Efficiency
    edge_labels = ["Fixed-Large\nUnfiltered", "VeriBORN v1.0\n(Dynamic)"]
    edges = [sg["fixed_large"]["avg_edges"], sg["born_suite_g"]["avg_edges"]]
    bars2 = ax2.bar(edge_labels, edges, width=0.48, color=[CRIMSON, GOLD])
    ax2.set_ylabel("Avg Active Edges", fontsize=10, fontweight="bold")
    ax2.set_title("48.1% Edge Efficiency Gain", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 115)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(ASSETS / "fig1_suite_g_label_free.png", bbox_inches="tight")
    plt.close()


def make_fig2_suite_h():
    sh = DATA["suite_h"]
    models = ["static_pretrained_np", "ewc_np", "reservoir_er_np", "online_sgd_np", "born_pure_python"]
    names = ["Static\nPretrained\n(NumPy)", "Online\nEWC\n(NumPy)", "Reservoir\nER\n(NumPy)", "Online\nSGD\n(NumPy)", "VeriBORN\nv1.0\n(Pure Python)"]
    colors = [SLATE, "#94A3B8", "#3B82F6", TEAL, NAVY]

    def parse_mean(s):
        return float(s.split("+/-")[0].strip())

    rh_acc = [parse_mean(sh["rotating_hyperplane_2001"]["models"][m]["post_drift_acc_pct"]["mean_std"]) for m in models]
    sea_acc = [parse_mean(sh["sea_concepts_2001"]["models"][m]["post_drift_acc_pct"]["mean_std"]) for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    b1 = ax1.bar(names, rh_acc, color=colors, width=0.58)
    ax1.set_title("Rotating Hyperplane (KDD 2001, d=10)\nPost-Drift Accuracy (N=20 Seeds)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Post-Drift Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(45, 93)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.tick_params(axis="x", labelsize=8.5)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    b2 = ax2.bar(names, sea_acc, color=colors, width=0.58)
    ax2.set_title("SEA Concepts (KDD 2001, 10% Noise)\nPost-Drift Accuracy (N=20 Seeds)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Post-Drift Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_ylim(75, 90)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.tick_params(axis="x", labelsize=8.5)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(ASSETS / "fig2_suite_h_international.png", bbox_inches="tight")
    plt.close()


def make_fig3_suite_ef():
    sf = DATA["suite_f"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Left: Suite E Active Memory Footprint
    b1 = ax1.bar(["Unfiltered\nBaseline", "VeriBORN v1.0\nNeed-Gated"], [300, 32], color=[CRIMSON, TEAL], width=0.45)
    ax1.set_title("Suite E: Active Working-Set Memory\n(89.33% Reduction)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Active Memory Slots", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 350)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 7, f"{int(h)} slots", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Right: Suite F Grounded Accuracy vs OOD Hallucination Rate
    x = np.arange(2)
    w = 0.32
    acc_vals = [sf["no_bt_acc_mean"], sf["born_bt_acc_mean"]]
    hall_vals = [sf["no_bt_hallucination_mean"], sf["born_bt_hallucination_mean"]]
    r1 = ax2.bar(x - w / 2, acc_vals, w, label="Grounded Causal Accuracy (%)", color=NAVY)
    r2 = ax2.bar(x + w / 2, hall_vals, w, label="OOD Hallucination Rate (%) [Lower=Better]", color=CRIMSON)
    ax2.set_title("Suite F: Anti-Hallucination Backtracking\n(0.00% OOD Hallucination)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Non-Linear\n(No Backtracking)", "VeriBORN v1.0\n(Positive-Cycle BT)"], fontsize=9)
    ax2.set_ylim(0, 128)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="upper right")
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(ASSETS / "fig3_suite_ef_gating_hallucination.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig1_suite_g()
    make_fig2_suite_h()
    make_fig3_suite_ef()
    print("CHARTS_GENERATED_OK")
