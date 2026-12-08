#!/usr/bin/env python3
"""Render publication-grade closed-loop System Overview figure (vector PDF + 300-DPI PNG)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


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
    title_fs: float = 9.0,
    body_fs: float = 7.45,
    zorder: int = 4,
) -> None:
    """Draw a rounded architecture block with title divider and centered body text."""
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
    ax.text(
        cx,
        y + h * 0.79,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=title_color,
        zorder=zorder + 1,
    )
    ax.plot(
        [x + 0.12, x + w - 0.12],
        [y + h * 0.62, y + h * 0.62],
        color=ec,
        linewidth=0.75,
        alpha=0.45,
        zorder=zorder + 1,
    )
    ax.text(
        cx,
        y + h * 0.33,
        body,
        ha="center",
        va="center",
        fontsize=body_fs,
        color=body_color,
        linespacing=1.28,
        zorder=zorder + 1,
    )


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
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.5,head_width=3.3",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def plot_system_overview(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14.4, 6.2))
    ax.set_xlim(0.0, 14.6)
    ax.set_ylim(0.0, 6.25)
    ax.axis("off")

    # Outer Tier 1: Online Closed-Loop Runtime Inference & Control Band
    online_band = FancyBboxPatch(
        (0.18, 2.38),
        14.24,
        3.68,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#f4f8ff",
        edgecolor="#64748b",
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(online_band)
    ax.text(
        0.40,
        5.83,
        "ONLINE CLOSED-LOOP RUNTIME PIPELINE  (Real-Time Embedded Control: 1.1–15.0 ms/step on CPU up to 180×180)",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#1e3a8a",
        zorder=2,
    )

    # Outer Tier 2: Offline Simulation Training Band
    offline_band = FancyBboxPatch(
        (0.18, 0.16),
        14.24,
        1.82,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#fffbeb",
        edgecolor="#d97706",
        linewidth=1.35,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(offline_band)
    ax.text(
        0.40,
        1.77,
        "OFFLINE SIMULATION TRAINING ONLY — Discarded at Deployment (Zero Inference Runtime Overhead)",
        ha="left",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#92400e",
        zorder=2,
    )

    # 6 Online Pipeline Blocks with generous horizontal gaps for clean arrow labels
    by, bh = 2.66, 1.98
    ws = [1.74, 1.78, 1.98, 1.58, 1.82, 1.78]
    gap = 0.67
    xs = [0.38]
    for idx in range(1, 6):
        xs.append(xs[-1] + ws[idx - 1] + gap)

    _draw_box(
        ax, xs[0], by, ws[0], bh,
        "MEDA Physical Env",
        "True ($\\delta_k, D_{\\mathrm{true}}$)\nEWOD Linear & Pinning\n($\\theta_{\\mathrm{pin}} = 0.65$)\nActuation + Sensing Wear",
        fc="#e2e8f0", ec="#475569",
    )
    _draw_box(
        ax, xs[1], by, ws[1], bh,
        "4-Layer Fault Channel",
        "L1: Biofouling & Hyster.\nL2: CMOS & HMU Drift\nL3: Scan-Chain & IJTAG\nL4: Lag $d\\in\\{0,1,2\\}$ & Spoof",
        fc="#fee2e2", ec="#b91c1c", title_color="#7f1d1d",
    )
    _draw_box(
        ax, xs[2], by, ws[2], bh,
        "MEDABeliefFilter",
        "Multi-Lag 2D HMM ($d=0..2$)\nHuber Health EMA ($\\alpha=0.35$)\nMotion-Residual Diagnosis\n$\\rightarrow$ 6-Ch $B_k$ & MAP $\\hat{\\delta}_k$",
        fc="#dbeafe", ec="#1d4ed8", lw=2.3, title_color="#1e3a8a",
    )
    _draw_box(
        ax, xs[3], by, ws[3], bh,
        "Mixed Resampler",
        "Area-Avg: Ch 0, 2, 3\nMax-Pool: Ch 1, 4, 5\nPreserves 1-MC Stalls\n$\\rightarrow$ Unified $30\\times 30\\times 6$",
        fc="#e0f2fe", ec="#0284c7", title_color="#0c4a6e",
    )
    _draw_box(
        ax, xs[4], by, ws[4], bh,
        "Belief-DRL Policy",
        "M1: 6-Ch Stateless CNN\nM3: Belief + Res-GRU\nM4: + Active Sense Head\n$\\rightarrow$ Direction $a_k$ (+ $s_k$)",
        fc="#dcfce7", ec="#15803d", lw=2.0, title_color="#14532d",
    )
    _draw_box(
        ax, xs[5], by, ws[5], bh,
        "Goal Safety Interlock",
        "Upgrades SKIP $\\rightarrow$ ROI at $\\delta_g$\nRequires Sensed Goal Hit\nApplies $U(\\hat{\\delta}_k, a_k)$\n& Scan Mask $M_k$",
        fc="#f3e8ff", ec="#7e22ce", title_color="#581c87",
    )

    # Forward horizontal arrows in clear whitespace gaps
    arrow_y = by + bh * 0.48
    forward_labels = [
        "$Y, D$",
        "$\\tilde{Y}, \\tilde{H}, M$",
        "$B_k$",
        "$30{\\times}30{\\times}6$",
        "$(a_k, s_k)$",
    ]
    for idx_f, lbl in enumerate(forward_labels):
        x0 = xs[idx_f] + ws[idx_f] + 0.06
        x1 = xs[idx_f + 1] - 0.06
        _arrow(ax, (x0, arrow_y), (x1, arrow_y), color="#1e293b", lw=1.75)
        ax.text(
            0.5 * (x0 + x1),
            arrow_y + 0.14,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#0f172a",
            zorder=6,
        )

    # Top orthogonal feedback bus: Goal Safety Interlock -> MEDA Physical Env
    fb_x_start = xs[5] + ws[5] * 0.55
    fb_x_end = xs[0] + ws[0] * 0.50
    fb_y_top = 5.36
    ax.plot([fb_x_start, fb_x_start], [by + bh + 0.05, fb_y_top], color="#6d28d9", lw=1.9, zorder=5)
    ax.plot([fb_x_start, fb_x_end], [fb_y_top, fb_y_top], color="#6d28d9", lw=1.9, zorder=5)
    _arrow(ax, (fb_x_end, fb_y_top), (fb_x_end, by + bh + 0.06), color="#6d28d9", lw=1.9)
    ax.text(
        0.5 * (fb_x_start + fb_x_end),
        fb_y_top + 0.06,
        "Closed-Loop Control Feedback:   Actuation Pattern $U(\\hat{\\delta}_k, a_k)$   +   MC Sensing Mask $M_k$",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#581c87",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#faf5ff", edgecolor="#c084fc", lw=0.9),
        zorder=6,
    )

    # MAP Box bypass arrow: MEDABeliefFilter -> Goal Safety Interlock
    map_x0 = xs[2] + ws[2] * 0.50
    map_x1 = xs[5] + ws[5] * 0.24
    map_y = 4.94
    ax.plot([map_x0, map_x0], [by + bh + 0.05, map_y], color="#1d4ed8", lw=1.45, ls="--", zorder=5)
    ax.plot([map_x0, map_x1], [map_y, map_y], color="#1d4ed8", lw=1.45, ls="--", zorder=5)
    _arrow(ax, (map_x1, map_y), (map_x1, by + bh + 0.06), color="#1d4ed8", lw=1.45, ls="--")
    ax.text(
        0.5 * (map_x0 + map_x1),
        map_y + 0.05,
        "Filtered MAP Box $\\hat{\\delta}_k$  (Drives Actuation Target & Arrival Check)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.11", facecolor="#eff6ff", edgecolor="none", alpha=0.92),
        zorder=6,
    )

    # Bottom Offline Training Blocks aligned with Env (left), middle (Critic), Policy (right)
    oy, oh = 0.34, 1.18
    ow = [3.10, 3.25, 3.30]
    ox0 = 0.42
    ox1 = 4.95
    ox2 = 9.55

    _draw_box(
        ax, ox0, oy, ow[0], oh,
        "Privileged Simulator Ground Truth",
        "6-Ch Tensor ($D_{\\mathrm{true}}, Y_{\\mathrm{true}}, \\delta_g$, Err Masks)\n+ Downsampled $10{\\times}10$ Fault Targets",
        fc="#fef3c7", ec="#d97706", title_color="#78350f", body_fs=7.4,
    )
    _draw_box(
        ax, ox1, oy, ow[1], oh,
        "Asymmetric Privileged Critic",
        "Separate CNN Value Trunk (M2/M3/M4)\nClean GAE Advantages Under Sensor Faults",
        fc="#ffedd5", ec="#ea580c", title_color="#7c2d12", body_fs=7.4,
    )
    _draw_box(
        ax, ox2, oy, ow[2], oh,
        "Auxiliary Spatial Fault Decoder",
        "Conv $3{\\times}3\\rightarrow 1{\\times}1$ on L1 Features (M3/M4)\nBCE Supervision on $(H_{\\mathrm{fault}}, Y_{\\mathrm{fault}})$ ($\\lambda=0.25$)",
        fc="#fef9c3", ec="#ca8a04", title_color="#713f12", body_fs=7.4,
    )

    # Straight vertical connection: MEDA Physical Env center -> Privileged Simulator GT top
    env_cx = xs[0] + ws[0] * 0.50
    _arrow(ax, (env_cx, by - 0.05), (env_cx, oy + oh + 0.05), color="#b45309", lw=1.55, ls="--")

    # Horizontal arrows across offline training modules
    _arrow(ax, (ox0 + ow[0] + 0.06, oy + oh * 0.48), (ox1 - 0.06, oy + oh * 0.48), color="#b45309", lw=1.55, ls="--")
    _arrow(ax, (ox1 + ow[1] + 0.06, oy + oh * 0.48), (ox2 - 0.06, oy + oh * 0.48), color="#b45309", lw=1.55, ls="--")

    # Vertical bidirectional/training arrows connecting Offline Critic/Aux to Belief-DRL Policy
    pol_cx = xs[4] + ws[4] * 0.50
    _arrow(ax, (pol_cx - 0.25, by - 0.05), (pol_cx - 0.25, oy + oh + 0.05), color="#64748b", lw=1.4, ls="--")
    _arrow(ax, (pol_cx + 0.25, oy + oh + 0.05), (pol_cx + 0.25, by - 0.05), color="#b45309", lw=1.65, ls="--")
    ax.text(
        pol_cx + 0.40,
        2.17,
        "L1 Features $\\downarrow$  /  PPO + Aux Gradients $\\uparrow$",
        ha="left",
        va="center",
        fontsize=7.35,
        fontweight="bold",
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.75),
        zorder=6,
    )

    fig.tight_layout(pad=0.35)
    png_path = out_dir / "system_overview.png"
    pdf_path = out_dir / "system_overview.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved system overview diagram to {png_path} and {pdf_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate System Overview diagram for MEDA-DRL.")
    parser.add_argument("--out-dir", type=str, default="outputs/phase_c")
    args = parser.parse_args()
    plot_system_overview(Path(args.out_dir))


if __name__ == "__main__":
    main()
