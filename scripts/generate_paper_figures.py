#!/usr/bin/env python3
"""Generate all 7 publication-grade figures for the MEDA-DRL manuscript using formal naming."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from drl_meda.sensing_faults import BENCHMARK_SCENARIO_NAMES

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FORMAL_METHOD = {
    "Baseline": "SP-H",
    "Formal": "VI-MDP",
    "FormalMDP": "VI-MDP",
    "B0_Vanilla_Elfar": "V-DRL",
    "B1_DR_CNN": "DR-CNN",
    "M2_GRU_Asym": "Raw-GRU",
    "M1_Belief_CNN": "BF-CNN",
    "M3_Hybrid_All": "BF-Hyb",
    "M4_Active_Hybrid": "AS-Hyb",
    "M3_Static_ROI": "BF-Hyb-ROI",
    "B0_Vanilla_DMFB": "V-DRL (DMFB)",
    "M3_Belief_DMFB": "BF-Hyb (DMFB)",
}

SCENARIO_LABEL = {
    "01_clean": "S1:\nClean",
    "02_health_noise_quant": "S2:\nHMU Noise",
    "03_health_false_healthy": "S3:\nOpt. Bias",
    "04_droplet_stuck_at": "S4:\nStuck-At",
    "05_biofouling_hysteresis": "S5:\nBiofouling",
    "06_scan_chain_correlated": "S6:\nScan-Chain",
    "07_ijtag_blackout_delay": "S7:\nIJTAG+Lag",
    "08_adversarial_spoof": "S8:\nAdv. Spoof",
    "09_unified_moderate": "S9:\nUni. Mod.",
    "10_unified_severe_ood": "S10:\nUni. Sev.\n(OOD)",
}

COLORS = {
    "V-DRL": "#d62728",
    "SP-H": "#64748b",
    "VI-MDP": "#0284c7",
    "BF-CNN": "#2563eb",
    "BF-Hyb": "#15803d",
    "AS-Hyb": "#7e22ce",
    "BF-Hyb-ROI": "#d97706",
    "V-DRL (DMFB)": "#d62728",
    "BF-Hyb (DMFB)": "#15803d",
}


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    fc: str,
    ec: str,
    lw: float = 1.6,
    title_color: str = "#0f172a",
    body_color: str = "#334155",
    title_fs: float = 8.9,
    body_fs: float = 7.35,
    zorder: int = 4,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.05,rounding_size=0.13",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w * 0.5
    ax.text(cx, y + h * 0.79, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=zorder + 1)
    ax.plot([x + 0.12, x + w - 0.12], [y + h * 0.62, y + h * 0.62], color=ec, linewidth=0.75, alpha=0.45, zorder=zorder + 1)
    ax.text(cx, y + h * 0.33, body, ha="center", va="center", fontsize=body_fs, color=body_color, linespacing=1.28, zorder=zorder + 1)


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#1e293b",
    lw: float = 1.65,
    ls: str = "-",
    zorder: int = 5,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>,head_length=5.5,head_width=3.3",
            color=color,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def gen_system_overview(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 6.9))
    ax.set_xlim(0.0, 10.4)
    ax.set_ylim(0.0, 7.0)
    ax.axis("off")

    # Outer containers
    ax.add_patch(FancyBboxPatch((0.14, 2.38), 10.12, 4.46, boxstyle="round,pad=0.04,rounding_size=0.16", facecolor="#f4f8ff", edgecolor="#64748b", linewidth=1.35, zorder=1))
    ax.text(0.36, 6.61, "ONLINE CLOSED-LOOP RUNTIME PIPELINE  (1.1–15.0 ms/step on CPU up to 180×180)", ha="left", va="center", fontsize=10.0, fontweight="bold", color="#1e3a8a", zorder=2)

    ax.add_patch(FancyBboxPatch((0.14, 0.12), 10.12, 1.82, boxstyle="round,pad=0.04,rounding_size=0.16", facecolor="#fffbeb", edgecolor="#d97706", linewidth=1.35, linestyle="--", zorder=1))
    ax.text(0.32, 1.72, "OFFLINE TRAINING ONLY (Discarded at Deployment)", ha="left", va="center", fontsize=9.4, fontweight="bold", color="#92400e", zorder=2)

    # Row 1 (L -> R) & Row 2 (R -> L) aligned 3x2 grid with wide arrow gaps
    w, h = 2.48, 1.28
    xs = [0.62, 3.96, 7.30]
    y1, y2 = 4.92, 2.62

    # Row 1: Physical Env -> 4-Layer Fault Channel -> MBBF
    _draw_box(ax, xs[0], y1, w, h, "MEDA Physical Env", "True ($\\delta_k, D_{\\mathrm{true}}$)\nEWOD Linear & Pinning ($\\theta_{\\mathrm{pin}}=0.65$)\nActuation + Sensing Wear", fc="#e2e8f0", ec="#475569", title_fs=10.1, body_fs=8.5)
    _draw_box(ax, xs[1], y1, w, h, "4-Layer Fault Channel", "L1: Biofouling & Hysteresis\nL2: CMOS/HMU Drift & Quant.\nL3–L4: Scan, IJTAG, Lag & Spoof", fc="#fee2e2", ec="#b91c1c", title_color="#7f1d1d", title_fs=10.1, body_fs=8.5)
    _draw_box(ax, xs[2], y1, w, h, "MBBF (Bayesian Filter)", "Multi-Lag 2D HMM ($d\\in\\{0,1,2\\}$)\nHuber Health EMA + Motion Residual\n$\\rightarrow$ 6-Ch $B_k$ & MAP Box $\\hat{\\delta}_k$", fc="#dbeafe", ec="#1d4ed8", lw=2.2, title_color="#1e3a8a", title_fs=10.1, body_fs=8.5)

    # Row 2 (R -> L): Hybrid Resampler -> Belief-DRL Policy -> Goal Safety Interlock
    _draw_box(ax, xs[2], y2, w, h, "Hybrid Resampler", "Area-Avg: Ch 0, 2, 3\nMax-Pool: Ch 1, 4, 5 (1-MC Stalls)\n$\\rightarrow$ Unified $30{\\times}30{\\times}6$", fc="#e0f2fe", ec="#0284c7", title_color="#0c4a6e", title_fs=10.1, body_fs=8.5)
    _draw_box(ax, xs[1], y2, w, h, "Belief-DRL Policy", "BF-CNN / BF-Hyb / AS-Hyb\nCNN (+ Res-GRU + Sense Head)\n$\\rightarrow$ Direction $a_k$ (+ Mode $s_k$)", fc="#dcfce7", ec="#15803d", lw=2.0, title_color="#14532d", title_fs=10.1, body_fs=8.5)
    _draw_box(ax, xs[0], y2, w, h, "Goal Safety Interlock", "Upgrades Skip $\\rightarrow$ Local-ROI\nRequires Sensed Goal Hit\nApplies $U(\\hat{\\delta}_k, a_k)$ & Mask $M_k$", fc="#f3e8ff", ec="#7e22ce", title_color="#581c87", title_fs=10.1, body_fs=8.5)

    # Row 1 horizontal arrows (L -> R)
    r1_labels = ["$Y, D$", "$\\tilde{Y}, \\tilde{H}, M$"]
    for i, lbl in enumerate(r1_labels):
        x0 = xs[i] + w + 0.05
        x1 = xs[i + 1] - 0.05
        _arrow(ax, (x0, y1 + h * 0.50), (x1, y1 + h * 0.50), color="#1e293b", lw=1.85)
        ax.text(0.5 * (x0 + x1), y1 + h * 0.50 + 0.14, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0f172a", zorder=6)

    # Down arrow MBBF -> Hybrid Resampler
    col2_cx = xs[2] + w * 0.62
    _arrow(ax, (col2_cx, y1 - 0.05), (col2_cx, y2 + h + 0.05), color="#1e293b", lw=1.85)
    ax.text(col2_cx + 0.12, 0.5 * (y1 + y2 + h), "$B_k$", ha="left", va="center", fontsize=9.2, fontweight="bold", color="#0f172a", zorder=6)

    # Row 2 horizontal arrows (R -> L)
    _arrow(ax, (xs[2] - 0.05, y2 + h * 0.50), (xs[1] + w + 0.05, y2 + h * 0.50), color="#1e293b", lw=1.85)
    ax.text(0.5 * (xs[1] + w + xs[2]), y2 + h * 0.50 + 0.14, "$30{\\times}30{\\times}6$", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f172a", zorder=6)

    _arrow(ax, (xs[1] - 0.05, y2 + h * 0.50), (xs[0] + w + 0.05, y2 + h * 0.50), color="#1e293b", lw=1.85)
    ax.text(0.5 * (xs[0] + w + xs[1]), y2 + h * 0.50 + 0.14, "$(a_k, s_k)$", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0f172a", zorder=6)

    # Upward closed-loop feedback arrow: Goal Safety Interlock -> MEDA Physical Env
    col0_cx = xs[0] + w * 0.34
    _arrow(ax, (col0_cx, y2 + h + 0.05), (col0_cx, y1 - 0.05), color="#6d28d9", lw=2.05)
    ax.text(col0_cx - 0.12, 0.5 * (y1 + y2 + h), "Actuation $U(\\hat{\\delta}_k, a_k)$\n+ Scan Mask $M_k$", ha="right", va="center", fontsize=8.0, fontweight="bold", color="#581c87", bbox=dict(boxstyle="round,pad=0.14", facecolor="#faf5ff", edgecolor="#c084fc", lw=0.85), zorder=6)

    # Dashed blue bypass: MBBF MAP Box -> Goal Safety Interlock across middle corridor
    map_x0 = xs[2] + w * 0.25
    map_x1 = xs[0] + w * 0.80
    map_y = 4.44
    ax.plot([map_x0, map_x0], [y1 - 0.05, map_y], color="#1d4ed8", lw=1.6, ls="--", zorder=5)
    ax.plot([map_x0, map_x1], [map_y, map_y], color="#1d4ed8", lw=1.6, ls="--", zorder=5)
    _arrow(ax, (map_x1, map_y), (map_x1, y2 + h + 0.05), color="#1d4ed8", lw=1.6, ls="--")
    ax.text(0.5 * (map_x0 + map_x1), map_y, "Filtered MAP Box $\\hat{\\delta}_k$  (Actuation Target & Arrival Check)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1d4ed8", bbox=dict(boxstyle="round,pad=0.14", facecolor="#eff6ff", edgecolor="#93c5fd", lw=0.8), zorder=6)

    # Offline simulation boxes (aligned cleanly below)
    oy, oh = 0.28, 1.18
    ow = 2.48
    ox = [0.62, 3.96, 7.30]

    _draw_box(ax, ox[0], oy, ow, oh, "Privileged Simulator Truth", "6-Ch $(D_{\\mathrm{true}}, Y_{\\mathrm{true}}, \\delta_g, E_H, E_Y, \\mathcal{F})$\n+ Downsampled $10{\\times}10$ Targets", fc="#fef3c7", ec="#d97706", title_color="#78350f", title_fs=9.6, body_fs=8.2)
    _draw_box(ax, ox[1], oy, ow, oh, "Asymmetric Privileged Critic", "Separate CNN Value Trunk\nClean GAE Advantages", fc="#ffedd5", ec="#ea580c", title_color="#7c2d12", title_fs=9.6, body_fs=8.2)
    _draw_box(ax, ox[2], oy, ow, oh, "Auxiliary Spatial Decoder", "Conv $3{\\times}3\\rightarrow 1{\\times}1$ on L1 Features\nBCE on $(E_H, E_Y)$ ($\\lambda_{\\mathrm{aux}}=0.25$)", fc="#fef9c3", ec="#ca8a04", title_color="#713f12", title_fs=9.6, body_fs=8.2)

    # Route Priv Truth from MEDA Physical Env left edge cleanly into Offline Priv Truth box
    ax.plot([xs[0] - 0.05, 0.32, 0.32], [y1 + h * 0.50, y1 + h * 0.50, oy + oh * 0.50], color="#b45309", lw=1.6, ls="--", zorder=5)
    _arrow(ax, (0.32, oy + oh * 0.50), (ox[0] - 0.05, oy + oh * 0.50), color="#b45309", lw=1.6, ls="--")
    _arrow(ax, (ox[0] + ow + 0.05, oy + oh * 0.50), (ox[1] - 0.05, oy + oh * 0.50), color="#b45309", lw=1.6, ls="--")
    _arrow(ax, (ox[1] + ow + 0.05, oy + oh * 0.50), (ox[2] - 0.05, oy + oh * 0.50), color="#b45309", lw=1.6, ls="--")

    # Vertical bidirectional gradient / feature link cleanly to the right of Offline banner text
    pol_cx = xs[1] + w * 0.72
    _arrow(ax, (pol_cx - 0.18, y2 - 0.05), (pol_cx - 0.18, oy + oh + 0.05), color="#64748b", lw=1.5, ls="--")
    _arrow(ax, (pol_cx + 0.18, oy + oh + 0.05), (pol_cx + 0.18, y2 - 0.05), color="#b45309", lw=1.75, ls="--")
    ax.text(pol_cx + 0.34, 2.16, "L1 Features $\\downarrow$  /  PPO + Aux Gradients $\\uparrow$", ha="left", va="center", fontsize=8.3, fontweight="bold", color="#92400e", bbox=dict(boxstyle="round,pad=0.14", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.8), zorder=6)

    fig.tight_layout(pad=0.3)
    save_fig(fig, out_dir, "system_overview")


def gen_training_curves(phase_c_dir: Path, out_dir: Path, seeds: List[int]) -> None:
    methods = ["M1", "M3", "M4"]
    labels = {
        "M1": "BF-CNN (Stateless Belief)",
        "M3": "BF-Hyb (Recurrent Hybrid)",
        "M4": "AS-Hyb (Active Sensing)",
    }
    cols = {"M1": COLORS["BF-CNN"], "M3": COLORS["BF-Hyb"], "M4": COLORS["AS-Hyb"]}

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4))
    for method in methods:
        succ_runs, score_runs, sense_runs = [], [], []
        epochs = None
        for sd in [phase_c_dir / f"seed_{s}" for s in seeds]:
            d = json.loads((sd / "training_histories.json").read_text(encoding="utf-8"))
            epochs = np.asarray(d[method]["epoch"], dtype=np.float64)
            succ_runs.append(np.asarray(d[method]["success_rate"], dtype=np.float64) * 100.0)
            score_runs.append(np.asarray(d[method]["mean_score"], dtype=np.float64))
            sense_runs.append(np.asarray(d[method]["mean_sense_frac"], dtype=np.float64) * 100.0)
        assert epochs is not None
        for idx_ax, (ax, runs) in enumerate(zip(axes, (succ_runs, score_runs, sense_runs))):
            mat = np.stack(runs, axis=0)
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
            ls = "--" if (idx_ax == 2 and method == "M1") else "-"
            zo = 5 if (idx_ax == 2 and method == "M1") else 3
            ax.plot(epochs, mu, color=cols[method], lw=2.2, linestyle=ls, zorder=zo, label=labels[method])
            ax.fill_between(epochs, mu - sd, mu + sd, color=cols[method], alpha=0.16)

    axes[0].set_title(f"Validation Success Rate (S9: Uni. Mod., Mixed, n={len(seeds)})")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_ylim(64.0, 87.0)
    axes[1].set_title("Validation Mean Episode Return")
    axes[1].set_ylabel("Episode Return")
    axes[2].set_title("Array Sensing Fraction (%)")
    axes[2].set_ylabel("Microelectrodes Sensed (%)")
    axes[2].set_ylim(0.0, 108.0)
    for ax in axes:
        ax.set_xlabel("Training Epoch (16,384 steps/epoch, 500 eval episodes)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    save_fig(fig, out_dir, "training_curves_3seed")


def _plot_heatmap(
    methods: List[str],
    scenarios: List[str],
    mat_mean: np.ndarray,
    mat_std: np.ndarray,
    out_dir: Path,
    stem: str,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(11.8, max(4.2, 0.72 * len(methods) + 1.6)))
    im = ax.imshow(mat_mean, cmap="RdYlGn", vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels([SCENARIO_LABEL[s] for s in scenarios], fontsize=8.3, rotation=18, ha="right")
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([FORMAL_METHOD[m] for m in methods], fontsize=9.5, fontweight="bold")
    for i in range(len(methods)):
        for j in range(len(scenarios)):
            m = mat_mean[i, j]
            s = mat_std[i, j]
            txt = f"{m:.1f}%" if s < 0.05 else f"{m:.1f}\n±{s:.1f}"
            color = "black" if 22.0 <= m <= 78.0 else "white"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7.8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("Routing Success Rate (%)")
    ax.set_title(title, fontsize=11.0, pad=10)
    fig.tight_layout()
    save_fig(fig, out_dir, stem)


def gen_heatmaps(summary: Dict[str, Any], out_dir: Path, n_seeds: int) -> None:
    # 1. Single-job 10-scenario heatmap
    methods_comp = ["B0_Vanilla_Elfar", "M1_Belief_CNN", "M3_Hybrid_All", "M4_Active_Hybrid", "Baseline"]
    scenarios = list(BENCHMARK_SCENARIO_NAMES)
    mat_m = np.zeros((len(methods_comp), len(scenarios)))
    mat_s = np.zeros_like(mat_m)
    for i, m in enumerate(methods_comp):
        for j, sc in enumerate(scenarios):
            mat_m[i, j] = summary["single_job"][m][sc]["mean_pct"]
            mat_s[i, j] = summary["single_job"][m][sc]["std_pct"]
    _plot_heatmap(
        methods_comp,
        scenarios,
        mat_m,
        mat_s,
        out_dir,
        "comparison_heatmap_3seed",
        f"Single-Job 30×30 Routing Success Across 10 Sensing-Fault Regimes (n={n_seeds} Seeds, Mean ± Std)",
    )

    # 2. Threshold pinning 8-scenario heatmap
    b1_methods = ["Baseline", "Formal", "B0_Vanilla_Elfar", "M1_Belief_CNN", "M3_Hybrid_All", "M4_Active_Hybrid", "M3_Static_ROI"]
    b1_scenarios = [s for s in summary["threshold_pinning"]["M3_Hybrid_All"].keys() if s != "_faulty_mean"]
    b1_m = np.zeros((len(b1_methods), len(b1_scenarios)))
    b1_s = np.zeros_like(b1_m)
    for i, m in enumerate(b1_methods):
        for j, sc in enumerate(b1_scenarios):
            b1_m[i, j] = summary["threshold_pinning"][m][sc]["mean_pct"]
            b1_s[i, j] = summary["threshold_pinning"][m][sc]["std_pct"]
    _plot_heatmap(
        b1_methods,
        b1_scenarios,
        b1_m,
        b1_s,
        out_dir,
        "threshold_heatmap_3seed",
        f"EWOD Threshold Pinning ($\\theta_{{\\mathrm{{pin}}}} = 0.65$, 15% Fault + 5% Defect, $n={n_seeds}$ Seeds, Mean $\\pm$ Std)",
    )


def gen_bioassay_pareto(summary: Dict[str, Any], out_dir: Path, n_seeds: int) -> None:
    methods = ["B0_Vanilla_Elfar", "Baseline", "M1_Belief_CNN", "M3_Hybrid_All", "M4_Active_Hybrid", "M3_Static_ROI"]
    short_lbl = {
        "B0_Vanilla_Elfar": "V-DRL",
        "Baseline": "SP-H",
        "M1_Belief_CNN": "BF-CNN",
        "M3_Hybrid_All": "BF-Hyb",
        "M4_Active_Hybrid": "AS-Hyb",
        "M3_Static_ROI": "BF-Hyb\n-ROI",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    x = np.arange(len(methods))
    w = 0.36

    rat = summary["bioassays"]["covid_rat"]
    a_mu = [rat[m]["assay_succ_pct"] for m in methods]
    a_sd = [rat[m]["assay_succ_std"] for m in methods]
    j_mu = [rat[m]["job_succ_pct"] for m in methods]
    j_sd = [rat[m]["job_succ_std"] for m in methods]
    b1 = axes[0].bar(x - w / 2, a_mu, w, yerr=a_sd, capsize=3, color="#15803d", alpha=0.88, label="Full Assay Succ. (%)")
    axes[0].bar(x + w / 2, j_mu, w, yerr=j_sd, capsize=3, color="#2563eb", alpha=0.84, label="Job Succ. (%)")
    for bar, val, sd in zip(b1, a_mu, a_sd):
        axes[0].text(bar.get_x() + bar.get_width() / 2, min(106.0, val + sd + 2.2), f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([short_lbl[m] for m in methods], fontsize=8.3)
    axes[0].set_ylim(0.0, 114.0)
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title(f"COVID-RAT (25 Jobs, S9: Uni. Mod., n={n_seeds})")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", frameon=True)

    pcr = summary["bioassays"]["covid_pcr"]
    pj_mu = [pcr[m]["job_succ_pct"] for m in methods]
    pj_sd = [pcr[m]["job_succ_std"] for m in methods]
    ph_mu = [pcr[m]["final_health"] * 100.0 for m in methods]
    axes[1].bar(x - w / 2, pj_mu, w, yerr=pj_sd, capsize=3, color="#2563eb", alpha=0.85, label="Job Succ. (%)")
    b4 = axes[1].bar(x + w / 2, ph_mu, w, color="#d97706", alpha=0.88, label="Final Modeled Health (%)")
    for bar, val in zip(b4, ph_mu):
        axes[1].text(bar.get_x() + bar.get_width() / 2, min(104.0, val + 2.0), f"{val:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([short_lbl[m] for m in methods], fontsize=8.3)
    axes[1].set_ylim(0.0, 108.0)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title(f"COVID-PCR (91 Jobs, Modeled Health, n={n_seeds})")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(loc="upper left", frameon=True)

    b1_agg = summary["threshold_pinning"]
    pareto_methods = ["B0_Vanilla_Elfar", "Baseline", "Formal", "M1_Belief_CNN", "M3_Hybrid_All", "M4_Active_Hybrid", "M3_Static_ROI"]
    p_markers = {
        "B0_Vanilla_Elfar": "X",
        "Baseline": "s",
        "Formal": "^",
        "M1_Belief_CNN": "o",
        "M3_Hybrid_All": "D",
        "M4_Active_Hybrid": "*",
        "M3_Static_ROI": "P",
    }
    offsets = {
        "B0_Vanilla_Elfar": (-9, -6),
        "Baseline": (-9, -3),
        "Formal": (-9, -9),
        "M1_Belief_CNN": (-9, 2),
        "M3_Hybrid_All": (-9, 4),
        "M4_Active_Hybrid": (9, -11),
        "M3_Static_ROI": (9, 5),
    }
    pts = []
    for m in pareto_methods:
        fname = FORMAL_METHOD[m]
        sx = b1_agg[m]["_faulty_mean"]["sense_pct"]
        sy = b1_agg[m]["09_unified_moderate"]["mean_pct"]
        ss = b1_agg[m]["09_unified_moderate"]["std_pct"]
        pts.append((sx, sy))
        sz = 12 if m in ("M4_Active_Hybrid", "M3_Static_ROI") else 9
        axes[2].errorbar(
            [sx], [sy], yerr=[ss] if ss > 0 else None,
            fmt=p_markers[m], color=COLORS[fname], markersize=sz,
            capsize=3, markeredgecolor="black", zorder=5,
        )
        dx, dy = offsets[m]
        ha = "right" if dx < 0 else "left"
        axes[2].annotate(
            f"{fname}\n({sy:.1f}%, {sx:.0f}%)",
            xy=(sx, sy), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, fontweight="bold", ha=ha, color=COLORS[fname],
        )

    # Compute & plot empirical non-dominated Pareto frontier (min sense_pct, max S9 succ)
    sorted_pts = sorted(pts, key=lambda t: (t[0], -t[1]))
    pareto_front = []
    best_y = -1.0
    for px, py in sorted_pts:
        if py > best_y + 1e-9:
            pareto_front.append((px, py))
            best_y = py
    if pareto_front:
        fx = [pareto_front[0][0], pareto_front[0][0]]
        fy = [22.0, pareto_front[0][1]]
        for idx_p in range(1, len(pareto_front)):
            fx.extend([pareto_front[idx_p][0], pareto_front[idx_p][0]])
            fy.extend([pareto_front[idx_p - 1][1], pareto_front[idx_p][1]])
        fx.append(100.0)
        fy.append(pareto_front[-1][1])
        axes[2].plot(fx, fy, color="#0f766e", lw=2.1, ls="--", zorder=3, label="Empirical Pareto Frontier")
        axes[2].fill_between(fx, 22.0, fy, color="#94a3b8", alpha=0.10, zorder=1)
        axes[2].legend(loc="lower center", fontsize=7.8, frameon=True)

    axes[2].set_xlim(-2.0, 112.0)
    axes[2].set_ylim(22.0, 64.0)
    axes[2].set_xlabel("Array Sensing Fraction (%)  [Lower = Less Modeled Wear]")
    axes[2].set_ylabel("Threshold-Pinned S9: Uni. Mod. Succ. (%)")
    axes[2].set_title(f"Wear vs. Pinning Reliability Pareto (n={n_seeds})")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    save_fig(fig, out_dir, "bioassay_pareto_3seed")


def gen_bioassay_cdfs(phase_c_dir: Path, out_dir: Path, seeds: List[int]) -> None:
    """Plot 2x2 3-seed COVID-RAT & COVID-PCR completion CDFs (per-job linear + full-assay log)."""
    models = [
        ("B0_Vanilla_Elfar", "V-DRL",      ":",  "X", 2.0, False),
        ("Baseline",         "SP-H",       "-",  "s", 2.0, False),
        ("M1_Belief_CNN",    "BF-CNN",     "--", "o", 2.0, True),
        ("M3_Hybrid_All",    "BF-Hyb",     "-",  "D", 2.3, True),
        ("M4_Active_Hybrid", "AS-Hyb",     "-.", "*", 2.2, True),
        ("M3_Static_ROI",    "BF-Hyb-ROI", "--", "P", 2.1, True),
    ]
    n_seeds = len(seeds)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))

    for col, (assay_key, sub_title) in enumerate([("covid_rat", "COVID-RAT (25 Jobs)"), ("covid_pcr", "COVID-PCR (91 Jobs)")]):
        ax_job = axes[0, col]
        ax_assay = axes[1, col]

        jk_grid = np.arange(1, 122)
        for m_key, m_lbl, ls, mk, lw, is_learned in models:
            col_c = COLORS[m_lbl]
            seed_cdfs, final_rates = [], []
            for s in seeds:
                d = json.loads((phase_c_dir / f"seed_{s}" / "bioassay_results.json").read_text(encoding="utf-8"))[assay_key][m_key]
                jc = np.asarray(d["all_job_cycles"], dtype=np.float64)
                js = np.asarray(d["all_job_success"], dtype=bool)
                seed_cdfs.append(np.array([np.mean((jc <= k) & js) * 100.0 for k in jk_grid]))
                final_rates.append(float(np.mean(js)) * 100.0)
            mat = np.stack(seed_cdfs, axis=0)
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1) if (is_learned and n_seeds > 1) else np.zeros_like(mu)
            lbl = f"{m_lbl} ({np.mean(final_rates):.1f}% ± {np.std(final_rates, ddof=1):.1f}%)" if is_learned else f"{m_lbl} ({np.mean(final_rates):.1f}%)"
            ax_job.plot(jk_grid, mu, color=col_c, linestyle=ls, lw=lw, marker=mk, markevery=12, markersize=5.0, label=lbl)
            if is_learned:
                ax_job.fill_between(jk_grid, np.clip(mu - sd, 0.0, 100.0), np.clip(mu + sd, 0.0, 100.0), color=col_c, alpha=0.12)

        ax_job.set_title(f"{sub_title} — Individual Job Completion CDF (n={n_seeds})")
        ax_job.set_xlabel("Per-Job Clock Cycles (k)")
        ax_job.set_ylabel("Jobs Completed (%)")
        ax_job.set_ylim(-3.0, 114.0 if col == 1 else 106.0)
        ax_job.grid(True, alpha=0.28)
        ax_job.legend(loc="lower right" if col == 0 else "upper left", ncol=2 if col == 1 else 1, fontsize=7.4 if col == 1 else 7.8, framealpha=0.94)

        all_c = []
        for s in seeds:
            raw = json.loads((phase_c_dir / f"seed_{s}" / "bioassay_results.json").read_text(encoding="utf-8"))[assay_key]
            for m_key, *_ in models:
                all_c.extend(raw[m_key]["cycles"])
        k_grid = np.unique(np.round(np.geomspace(max(10, int(min(all_c) * 0.9)), int(max(all_c) * 1.1), 250)).astype(int))

        zero_idx = 0
        for m_key, m_lbl, ls, mk, lw, is_learned in models:
            col_c = COLORS[m_lbl]
            seed_cdfs, final_rates = [], []
            for s in seeds:
                d = json.loads((phase_c_dir / f"seed_{s}" / "bioassay_results.json").read_text(encoding="utf-8"))[assay_key][m_key]
                c = np.asarray(d["cycles"], dtype=np.float64)
                succ = np.asarray(d["success"], dtype=bool)
                seed_cdfs.append(np.array([np.mean((c <= k) & succ) * 100.0 for k in k_grid]))
                final_rates.append(float(np.mean(succ)) * 100.0)
            mat = np.stack(seed_cdfs, axis=0)
            mu = mat.mean(axis=0)
            mu_plot = (mu + 0.7 * zero_idx) if float(mu.max()) == 0.0 else mu
            if float(mu.max()) == 0.0:
                zero_idx += 1
            lbl = f"{m_lbl} ({np.mean(final_rates):.1f}% ± {np.std(final_rates, ddof=1):.1f}%)" if (is_learned and float(mu.max()) > 0.0) else f"{m_lbl} ({np.mean(final_rates):.1f}%)"
            ax_assay.plot(k_grid, mu_plot, color=col_c, linestyle=ls, lw=lw, marker=mk, markevery=30, markersize=5.0, label=lbl)

        ax_assay.set_xscale("log")
        ax_assay.set_title(f"{sub_title} — Full-Assay All-or-Nothing CDF (n={n_seeds})")
        ax_assay.set_xlabel("Total Assay Clock Cycles (k, log scale)")
        ax_assay.set_ylabel("Full Assays Passed (%)")
        ax_assay.set_ylim(-3.0, 106.0)
        ax_assay.grid(True, which="both", alpha=0.25)
        ax_assay.legend(loc="upper left", ncol=1, fontsize=7.8, framealpha=0.94)

    fig.suptitle("Three-Seed COVID-RAT & COVID-PCR Completion CDFs Under S9 (Unified Moderate) + Sensing Wear ($w_s=0.08$)", fontsize=11.2, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    save_fig(fig, out_dir, "covid_bioassay_cdfs")


def gen_dmfb_figure(dmfb_path: Path, out_dir: Path) -> None:
    payload = json.loads(dmfb_path.read_text(encoding="utf-8"))
    conditions = ["Clean_10pct", "Spoofed_10pct", "Unified_Mod_10pct"]
    cond_labels = ["Clean\n(10% Fault + 5% Def.)", "Adversarial Spoof\n(10% Faults)", "Unified Moderate\n(Layers 1–4)"]
    methods = ["Baseline", "Formal", "B0_Vanilla_DMFB", "M3_Belief_DMFB"]
    method_labels = {
        "Baseline": "SP-H (Shortest Path)",
        "Formal": "VI-MDP (Exact VI)",
        "B0_Vanilla_DMFB": "V-DRL (DMFB)",
        "M3_Belief_DMFB": "BF-Hyb (DMFB)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.05, 1.15]})
    x = np.arange(len(conditions))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    bar_handles, bar_labels = [], []
    for idx, m in enumerate(methods):
        fname = FORMAL_METHOD[m]
        vals = [payload["conditions"][c][m]["job_success_rate"] * 100.0 for c in conditions]
        bars = ax1.bar(x + offsets[idx], vals, width=w, color=COLORS[fname], edgecolor="black", linewidth=0.7, label=method_labels[m])
        bar_handles.append(bars[0])
        bar_labels.append(method_labels[m])
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.set_xticks(x, cond_labels, fontsize=8.8)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("DMFB Task (T1–T5) Success Rate (%)")
    ax1.set_title("9×12 PCB DMFB T1–T5 Reliability Under Sensing Faults")
    ax1.grid(True, axis="y", alpha=0.3)

    W, H = 12, 9
    for gx in range(W + 1):
        ax2.axvline(gx - 0.5, color="#dddddd", lw=0.8, zorder=1)
    for gy in range(H + 1):
        ax2.axhline(gy - 0.5, color="#dddddd", lw=0.8, zorder=1)

    for fx, fy in [(5, 4), (6, 4)]:
        ax2.add_patch(Rectangle((fx - 0.5, fy - 0.5), 1.0, 1.0, facecolor="#ffcccc", edgecolor="#cc0000", lw=1.6, zorder=2))
    spoof_pt = ax2.scatter([5, 6], [4, 4], marker="X", s=160, color="#cc0000", zorder=6)
    start_pt = ax2.scatter([2], [4], marker="s", s=140, color="#06b6d4", edgecolors="black", zorder=7)
    goal_pt = ax2.scatter([9], [4], marker="*", s=240, color="#f59e0b", edgecolors="black", zorder=7)

    traces = payload["spoofed_fig14"]
    traj_styles = [
        ("Baseline", COLORS["SP-H"], "--", "o", -0.14),
        ("Formal", COLORS["VI-MDP"], ":", "^", -0.05),
        ("B0_Vanilla_DMFB", COLORS["V-DRL"], "-.", "v", 0.08),
        ("M3_Belief_DMFB", COLORS["BF-Hyb"], "-", "D", 0.0),
    ]
    traj_handles = [spoof_pt, start_pt, goal_pt]
    traj_labels = ["Spoofed Dead Barrier ($H_{\\max}$)", "Start (2,4)", "Goal (9,4)"]

    for name, col, ls, mk, y_off in traj_styles:
        tr = traces[name]
        pts = np.asarray(tr["path"], dtype=np.float64)
        xs = pts[:, 0]
        ys = pts[:, 1] + (y_off if name != "M3_Belief_DMFB" else 0.0)
        status = f"OK ({tr['cycles']}c)" if tr["success"] else f"STALL@{tuple(tr['path'][-1])}"
        lbl = f"{method_labels[name]} [{status}]"
        (line,) = ax2.plot(xs, ys, linestyle=ls, color=col, marker=mk, markersize=5.0, lw=2.0, zorder=5)
        traj_handles.append(line)
        traj_labels.append(lbl)

    ax2.set_xlim(-0.5, W - 0.5)
    ax2.set_ylim(-0.5, H - 0.5)
    ax2.set_xticks(np.arange(W))
    ax2.set_yticks(np.arange(H))
    ax2.set_xlabel("X Electrode Coordinate")
    ax2.set_ylabel("Y Electrode Coordinate")
    ax2.set_title("Hidden-Barrier Case Study: Spoofed Dead Barrier at (5,4)–(6,4)")
    ax2.set_aspect("equal")

    ax1.legend(bar_handles, bar_labels, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.0, frameon=True)
    ax2.legend(traj_handles, traj_labels, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.98))
    save_fig(fig, out_dir, "dmfb_sensing")


def gen_scalability_figure(cal_path: Path, out_dir: Path) -> None:
    payload = json.loads(cal_path.read_text(encoding="utf-8"))
    prof = payload["deployment_profile"]
    lat_map = prof["latency_by_policy"]
    sizes = prof["chip_sizes"]
    size_keys = [f"{s}x{s}" for s in sizes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 8.0))
    styles = [
        ("FormalMDP", "VI-MDP (Per-Job Synth.)", COLORS["VI-MDP"], "^", "-"),
        ("B0_Vanilla_Elfar", "V-DRL (Step)", COLORS["SP-H"], "s", "--"),
        ("M1_Belief_CNN", "BF-CNN (Step)", "#d97706", "o", "-"),
        ("M3_Hybrid_All", "BF-Hyb (Step)", COLORS["BF-Hyb"], "D", "-"),
        ("M4_Active_Hybrid", "AS-Hyb (Step)", COLORS["AS-Hyb"], "P", "-"),
    ]
    h1, l1 = [], []
    for key, label, col, mk, ls in styles:
        xs, ys = [], []
        for s, sk in zip(sizes, size_keys):
            if sk in lat_map[key]:
                xs.append(s)
                ys.append(lat_map[key][sk]["synth_ms"] if key == "FormalMDP" else lat_map[key][sk]["total_step_ms"])
        (ln,) = ax1.plot(xs, ys, linestyle=ls, color=col, marker=mk, markersize=7, lw=2.0)
        h1.append(ln)
        l1.append(label)

    budget_line = ax1.axhline(200.0, color="#d62728", linestyle="--", lw=1.8)
    h1.append(budget_line)
    l1.append("200 ms Real-Time Budget (RPi 4)")

    ax1.set_yscale("log")
    ax1.set_xticks(sizes, [f"{s}×{s}" for s in sizes], fontsize=9)
    ax1.set_xlabel("MEDA Biochip Array Dimensions (H × W)")
    ax1.set_ylabel("CPU Latency (ms, log scale)")
    ax1.set_title("Real-Time Inference & Synthesis Scalability (CPU)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.0, frameon=True)

    sw = payload["sweeps"]
    vth_grid = np.asarray(sw["vth_grid_mv"], dtype=np.float64)
    foul_grid = np.asarray(sw["foul_grid_ff"], dtype=np.float64)
    sev_pct = np.linspace(0.0, 100.0, len(vth_grid))

    # Closed-form 0.35-um CMOS sensing curves for both sigma_v=140mV and sigma_v=220mV
    vdd, r_dis, ts, vm = 3.3, 250e3, 4.5e-9, 1.65
    v_drop = vdd * math.exp(-ts / (r_dis * 48e-15))
    v_air_arr = np.array([vdd * math.exp(-ts / (r_dis * (12e-15 + cf * 1e-15))) for cf in foul_grid])
    def _phi_arr(z: np.ndarray) -> np.ndarray:
        return np.array([0.5 * (1.0 + math.erf(float(zi) / math.sqrt(2.0))) for zi in z])

    fn_220_pct = _phi_arr((vm + vth_grid * 1e-3 - v_drop) / 0.220) * 100.0
    fp_220_pct = np.minimum(45.0, (1.0 - _phi_arr((vm - v_air_arr) / 0.220)) * 100.0)

    (ln_fn_140,) = ax2.plot(sev_pct, sw["fn_curve_pct"], color="#d62728", lw=2.2)
    (ln_fn_220,) = ax2.plot(sev_pct, fn_220_pct, color="#7c2d12", lw=2.0, linestyle="--")
    (ln_fp_140,) = ax2.plot(sev_pct, sw["fp_curve_pct"], color="#2563eb", lw=2.1, linestyle="-.")
    (ln_fp_220,) = ax2.plot(sev_pct, fp_220_pct, color="#1d4ed8", lw=1.7, linestyle=":", alpha=0.85)

    corners = payload["circuit_calibration"]["corners"]
    corner_specs = [
        ("nominal_035um", "Nominal (0.35 $\\mu$m, $\\sigma_v = 35$ mV)", "#15803d", "o", 0.0),
        ("aged_bti_biofouled", "Aged BTI & Biofouled ($\\sigma_v = 140$ mV)", "#d97706", "D", 100.0 * 360.0 / 580.0),
        ("extreme_pvt_drift", "Extreme PVT Drift ($\\sigma_v = 220$ mV)", "#7c2d12", "X", 100.0 * 520.0 / 580.0),
    ]
    h2 = [ln_fn_140, ln_fn_220, ln_fp_140, ln_fp_220]
    l2 = [
        "False Negative $p_{\\mathrm{FN}}$ ($\\sigma_v = 140$ mV)",
        "False Negative $p_{\\mathrm{FN}}$ ($\\sigma_v = 220$ mV)",
        "False Positive $p_{\\mathrm{FP}}$ ($\\sigma_v = 140$ mV, $\\Delta C_{\\mathrm{foul}}: 0 \\rightarrow 26$ fF)",
        "False Positive $p_{\\mathrm{FP}}$ ($\\sigma_v = 220$ mV, $\\Delta C_{\\mathrm{foul}}: 0 \\rightarrow 26$ fF)",
    ]
    for c_key, c_lbl, c_col, c_mk, x_pos in corner_specs:
        d = corners[c_key]["diagnostics"]
        p_fn_val = d["y_fn_prob"] * 100.0
        sc = ax2.scatter([x_pos], [p_fn_val], s=95, color=c_col, marker=c_mk, edgecolors="black", zorder=6)
        h2.append(sc)
        l2.append(f"{c_lbl} ($p_{{\\mathrm{{FN}}}}={p_fn_val:.1f}\\%$, $p_{{\\mathrm{{FP}}}}={d['y_fp_prob']*100:.1f}\\%$)")

    ax2.set_ylim(-1.5, 48.0)
    ax2.set_xlabel("Circuit Degradation Severity (% of 580 mV $\\Delta V_{\\mathrm{th}}$ / 26 fF Biofouling)")
    ax2.set_ylabel("Predicted Error Rate (%)")
    ax2.set_title("0.35-μm CMOS Capacitive Circuit-to-Fault Calibration")
    ax2.grid(True, alpha=0.3)
    ax2.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, fontsize=7.6, frameon=True)

    fig.tight_layout(rect=(0.0, 0.23, 1.0, 0.98))
    save_fig(fig, out_dir, "scalability_latency")


def _arch_node(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    fc: str = "#ffffff",
    ec: str = "#334155",
    lw: float = 1.4,
    ls: str = "-",
    title_color: str = "#0f172a",
    sub_color: str = "#475569",
    title_fs: float = 7.9,
    sub_fs: float = 6.9,
    zorder: int = 4,
) -> tuple[float, float, float, float]:
    """Draw a compact rounded neural module node centered at (cx, cy); returns (x0, y0, x1, y1)."""
    x0, y0 = cx - 0.5 * w, cy - 0.5 * h
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.03,rounding_size=0.11",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(cx, cy + h * 0.19, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(cx, cy - h * 0.21, subtitle, ha="center", va="center", fontsize=sub_fs, color=sub_color, linespacing=1.18, zorder=zorder + 1)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=zorder + 1)
    return (x0, y0, x0 + w, y0 + h)


def gen_policy_architectures(out_dir: Path) -> None:
    """Render 3-panel comparative neural architecture diagram for BF-CNN, BF-Hyb (+ROI), and AS-Hyb."""
    fig, ax = plt.subplots(figsize=(15.4, 7.2))
    ax.set_xlim(0.0, 15.6)
    ax.set_ylim(0.0, 7.25)
    ax.axis("off")

    panels = [
        (0.20, 4.75, "(a) BF-CNN: Stateless Belief-Filtered CNN", "#eff6ff", "#2563eb", "#1e3a8a", "714,889 params  |  2.86 MB FP32  |  Stateless  |  Full-Scan"),
        (5.25, 4.95, "(b) BF-Hyb: Recurrent Hybrid (+ BF-Hyb-ROI)", "#f0fdf4", "#15803d", "#14532d", "1,193,963 params  |  4.78 MB FP32  |  Recurrent  |  ROI: Zero-Retrain"),
        (10.50, 4.90, "(c) AS-Hyb: Active-Sensing Hybrid Router", "#faf5ff", "#7e22ce", "#581c87", "1,194,734 params  |  4.78 MB FP32  |  Recurrent  |  13.3% Mean Scan"),
    ]
    for px, pw, ptitle, pfc, pec, ptcol, pfoot in panels:
        ax.add_patch(FancyBboxPatch((px, 0.20), pw, 6.85, boxstyle="round,pad=0.04,rounding_size=0.18", facecolor=pfc, edgecolor=pec, linewidth=1.6, zorder=1))
        ax.text(px + pw * 0.5, 6.82, ptitle, ha="center", va="center", fontsize=9.4, fontweight="bold", color=ptcol, zorder=3)
        ax.plot([px + 0.18, px + pw - 0.18], [6.58, 6.58], color=pec, lw=0.9, alpha=0.4, zorder=2)
        ax.text(px + pw * 0.5, 0.43, pfoot, ha="center", va="center", fontsize=7.3, fontweight="bold", color=ptcol, bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor=pec, lw=0.9), zorder=5)

    # ---------------- Panel (a): BF-CNN ----------------
    ax_cx = 0.20 + 4.75 * 0.5
    in_a = _arch_node(ax, ax_cx, 6.08, 3.85, 0.60, "6-Channel Belief Tensor $B_k$ ($30{\\times}30{\\times}6$)", "Warm-Start Map $(H, Y, \\delta_g) \\rightarrow$ Ch $(0, 2, 3)$; Ch $(1, 4, 5)=0$", fc="#dbeafe", ec="#1d4ed8", title_color="#1e3a8a")

    # Actor branch (left) & Symmetric Critic (right)
    act_x = 1.48
    cri_x = 3.72
    c1_a = _arch_node(ax, act_x, 4.92, 2.18, 0.72, "Actor CNN L1–L3", "Conv(6→64→128→128)\nStride 3 → 10×10 → 4×4 → 2×2", fc="#ffffff", ec="#2563eb")
    fc_a = _arch_node(ax, act_x, 3.78, 2.18, 0.56, "Flatten(512) → FC(256)", "ReLU Activation", fc="#ffffff", ec="#2563eb")
    hd_a = _arch_node(ax, act_x, 2.66, 2.18, 0.58, "Direction Head (256→8)", "Policy $\\pi_{\\mathrm{dir}}(a_k \\mid B_k)$", fc="#dcfce7", ec="#15803d", title_color="#14532d")
    out_a = _arch_node(ax, act_x, 1.50, 2.18, 0.64, "Action $a_k$ (8-Dir.)", "Fixed Full-Scan Mask $M^{(k)}$\nNo Recurrent Memory", fc="#e2e8f0", ec="#475569")

    # Dashed symmetric critic
    ax.add_patch(FancyBboxPatch((cri_x - 1.05, 2.22), 2.10, 3.16, boxstyle="round,pad=0.03,rounding_size=0.14", facecolor="#fffbeb", edgecolor="#d97706", lw=1.2, ls="--", zorder=2))
    ax.text(cri_x, 5.20, "Training-Only Critic", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#92400e", zorder=3)
    cc_a = _arch_node(ax, cri_x, 4.42, 1.84, 0.72, "Symmetric CNN", "Separate L1–L3 + FC(256)\non $B_k$ ($30{\\times}30{\\times}6$)", fc="#ffffff", ec="#d97706", ls="--")
    vh_a = _arch_node(ax, cri_x, 3.00, 1.84, 0.62, "Value Head (256→1)", "State Value $V_\\phi(B_k)$", fc="#fef3c7", ec="#d97706", ls="--", title_color="#78350f")

    _arrow(ax, (act_x, in_a[1] - 0.03), (act_x, c1_a[3] + 0.03), color="#1d4ed8")
    _arrow(ax, (cri_x, in_a[1] - 0.03), (cri_x, cc_a[3] + 0.03), color="#d97706", ls="--")
    _arrow(ax, (act_x, c1_a[1] - 0.03), (act_x, fc_a[3] + 0.03), color="#2563eb")
    _arrow(ax, (act_x, fc_a[1] - 0.03), (act_x, hd_a[3] + 0.03), color="#15803d")
    _arrow(ax, (act_x, hd_a[1] - 0.03), (act_x, out_a[3] + 0.03), color="#475569")
    _arrow(ax, (cri_x, cc_a[1] - 0.03), (cri_x, vh_a[3] + 0.03), color="#d97706", ls="--")

    # ---------------- Panel (b): BF-Hyb (+ BF-Hyb-ROI) ----------------
    bx_act = 6.62
    bx_off = 9.00
    in_b = _arch_node(ax, bx_act, 6.08, 2.40, 0.60, "Belief Tensor $B_k$ ($30{\\times}30{\\times}6$)", "From MBBF + Hybrid Resampler", fc="#dbeafe", ec="#1d4ed8", title_color="#1e3a8a")
    l1_b = _arch_node(ax, bx_act, 5.14, 2.40, 0.56, "Actor Conv1 (6→64, s=3)", "Output L1 Features: $10{\\times}10{\\times}64$", fc="#ffffff", ec="#15803d")
    l23_b = _arch_node(ax, bx_act, 4.22, 2.40, 0.56, "Conv2–3 + Flatten → FC(256)", "Outputs Spatial Feature $\\mathbf{f}_k \\in \\mathbb{R}^{256}$", fc="#ffffff", ec="#15803d")
    gru_b = _arch_node(ax, bx_act, 3.24, 2.40, 0.68, "Residual GRU (h=256, g=0.15)", "$\\mathbf{z}_k = \\mathbf{f}_k + W_{\\mathrm{proj}}\\,\\mathrm{GRU}(\\mathbf{f}_k, \\mathbf{h}_{k-1})$\nExact Reset at Episode Boundary", fc="#dcfce7", ec="#15803d", lw=1.8, title_color="#14532d")
    hd_b = _arch_node(ax, bx_act, 2.24, 2.40, 0.56, "Direction Head (256→8)", "Policy $\\pi_{\\mathrm{dir}}(a_k \\mid \\mathbf{z}_k)$", fc="#ffffff", ec="#15803d")
    roi_b = _arch_node(ax, bx_act, 1.28, 2.40, 0.66, "BF-Hyb: Full-Scan  |  BF-Hyb-ROI", "BF-Hyb-ROI: Frozen Weights\n+ Fixed $m=3$ Local-ROI + Interlock", fc="#fef3c7", ec="#d97706", title_color="#78350f")

    # Offline training box (Panel b right)
    ax.add_patch(FancyBboxPatch((bx_off - 1.05, 1.56), 2.12, 4.80, boxstyle="round,pad=0.03,rounding_size=0.14", facecolor="#fffbeb", edgecolor="#d97706", lw=1.25, ls="--", zorder=2))
    ax.text(bx_off, 6.18, "Offline Training Only", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#92400e", zorder=3)
    aux_b = _arch_node(ax, bx_off, 5.14, 1.90, 0.72, "Aux Fault Decoder", "Conv $3{\\times}3\\to 32$, $1{\\times}1\\to 2$\nBCE on $(E_H, E_Y)$ ($\\lambda=0.25$)", fc="#fef9c3", ec="#ca8a04", ls="--", title_color="#713f12")
    priv_b = _arch_node(ax, bx_off, 3.74, 1.90, 0.72, "Privileged Input $O_{\\mathrm{priv}}$", "$30{\\times}30{\\times}6$ Ground Truth:\n$(D_{\\mathrm{true}}, Y_{\\mathrm{true}}, \\delta_g, E_H, E_Y, \\mathcal{F}_{\\mathrm{phys}})$", fc="#ffedd5", ec="#ea580c", ls="--", title_color="#7c2d12")
    ac_b = _arch_node(ax, bx_off, 2.38, 1.90, 0.74, "Asymmetric Critic", "Separate CNN + FC(256)\nClean GAE Value $V_\\phi(O_{\\mathrm{priv}})$", fc="#ffedd5", ec="#ea580c", ls="--", title_color="#7c2d12")

    _arrow(ax, (bx_act, in_b[1] - 0.03), (bx_act, l1_b[3] + 0.03), color="#15803d")
    _arrow(ax, (bx_act, l1_b[1] - 0.03), (bx_act, l23_b[3] + 0.03), color="#15803d")
    _arrow(ax, (bx_act, l23_b[1] - 0.03), (bx_act, gru_b[3] + 0.03), color="#15803d")
    _arrow(ax, (bx_act, gru_b[1] - 0.03), (bx_act, hd_b[3] + 0.03), color="#15803d")
    _arrow(ax, (bx_act, hd_b[1] - 0.03), (bx_act, roi_b[3] + 0.03), color="#d97706", ls="--")
    _arrow(ax, (l1_b[2] + 0.03, 5.14), (aux_b[0] - 0.03, 5.14), color="#ca8a04", ls="--")
    _arrow(ax, (bx_off, priv_b[1] - 0.03), (bx_off, ac_b[3] + 0.03), color="#ea580c", ls="--")

    # ---------------- Panel (c): AS-Hyb ----------------
    cx_act = 12.15
    cx_off = 14.35
    in_c = _arch_node(ax, cx_act, 6.08, 2.60, 0.60, "Belief Tensor $B_k$ ($30{\\times}30{\\times}6$)", "Contains Staleness $U_H$ & Stalls $S_{\\mathrm{stall}}$", fc="#dbeafe", ec="#1d4ed8", title_color="#1e3a8a")
    cnn_c = _arch_node(ax, cx_act, 5.10, 2.60, 0.64, "Shared Actor CNN (L1–L3 + FC)", "Outputs $\\mathbf{f}_k \\in \\mathbb{R}^{256}$ (L1 $\\rightarrow$ Aux)", fc="#ffffff", ec="#7e22ce")
    gru_c = _arch_node(ax, cx_act, 4.10, 2.60, 0.66, "Residual GRU (h=256, g=0.15)", "Shared Latent State $\\mathbf{z}_k \\in \\mathbb{R}^{256}$", fc="#f3e8ff", ec="#7e22ce", lw=1.8, title_color="#581c87")

    # Dual factorized heads
    dir_c = _arch_node(ax, 11.42, 2.86, 1.56, 0.72, "Direction Head", "Linear(256→8)\n$\\pi_{\\mathrm{dir}}(a_k \\mid \\mathbf{z}_k)$", fc="#dcfce7", ec="#15803d", title_color="#14532d")
    sns_c = _arch_node(ax, 13.12, 2.86, 1.56, 0.72, "Sensing Head", "Linear(256→3)\n$\\pi_{\\mathrm{sense}}(s_{\\mathrm{sense},k} \\mid \\mathbf{z}_k)$", fc="#ede9fe", ec="#6d28d9", title_color="#4c1d95")
    int_c = _arch_node(ax, cx_act, 1.56, 3.00, 0.80, "Goal-Confirmation Safety Interlock", "Upgrades Skip $\\rightarrow$ Local-ROI at $\\delta_g$; Emits $M^{(k)}$\nCost: $-\\alpha_{\\mathrm{sense}}\\bar{M}_k$ + Wear $w_s M_{ij}^{(k)}$", fc="#fae8ff", ec="#9333ea", lw=1.6, title_color="#581c87")

    # Compact offline badge (Panel c right)
    ax.add_patch(FancyBboxPatch((cx_off - 0.88, 3.45), 1.76, 2.90, boxstyle="round,pad=0.03,rounding_size=0.14", facecolor="#fffbeb", edgecolor="#d97706", lw=1.2, ls="--", zorder=2))
    ax.text(cx_off, 6.16, "Offline Training", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#92400e", zorder=3)
    aux_c = _arch_node(ax, cx_off, 5.20, 1.58, 0.78, "Aux Decoder", "L1 ($10{\\times}10$) $\\rightarrow$\nBCE on $(E_H, E_Y)$", fc="#fef9c3", ec="#ca8a04", ls="--", title_color="#713f12", title_fs=7.3, sub_fs=6.5)
    ac_c = _arch_node(ax, cx_off, 4.08, 1.58, 0.82, "Asym. Critic", "Privileged $O_{\\mathrm{priv}}$\n$V_\\phi(O_{\\mathrm{priv}})$", fc="#ffedd5", ec="#ea580c", ls="--", title_color="#7c2d12", title_fs=7.3, sub_fs=6.5)

    _arrow(ax, (cx_act, in_c[1] - 0.03), (cx_act, cnn_c[3] + 0.03), color="#7e22ce")
    _arrow(ax, (cx_act, cnn_c[1] - 0.03), (cx_act, gru_c[3] + 0.03), color="#7e22ce")
    _arrow(ax, (cx_act - 0.45, gru_c[1] - 0.03), (11.42, dir_c[3] + 0.03), color="#15803d")
    _arrow(ax, (cx_act + 0.45, gru_c[1] - 0.03), (13.12, sns_c[3] + 0.03), color="#6d28d9")
    _arrow(ax, (11.42, dir_c[1] - 0.03), (cx_act - 0.55, int_c[3] + 0.03), color="#15803d")
    _arrow(ax, (13.12, sns_c[1] - 0.03), (cx_act + 0.55, int_c[3] + 0.03), color="#6d28d9")
    _arrow(ax, (cnn_c[2] + 0.03, 5.15), (aux_c[0] - 0.03, 5.15), color="#ca8a04", ls="--")

    fig.tight_layout(pad=0.30)
    save_fig(fig, out_dir, "policy_architectures")


def main() -> None:
    phase_c_dir = _ROOT / "outputs" / "phase_c"
    out_dir = _ROOT / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((phase_c_dir / "phase_c_summary.json").read_text(encoding="utf-8"))
    seeds = summary["seeds"]

    gen_system_overview(out_dir)
    gen_policy_architectures(out_dir)
    gen_training_curves(phase_c_dir, out_dir, seeds)
    gen_heatmaps(summary, out_dir, len(seeds))
    gen_bioassay_pareto(summary, out_dir, len(seeds))
    gen_bioassay_cdfs(phase_c_dir, out_dir, seeds)
    gen_dmfb_figure(phase_c_dir / "phase_b_dmfb_scale" / "dmfb_sensing_results.json", out_dir)
    gen_scalability_figure(phase_c_dir / "phase_b_dmfb_scale" / "deployment_and_calibration.json", out_dir)


if __name__ == "__main__":
    main()
