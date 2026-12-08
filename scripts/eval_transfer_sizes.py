#!/usr/bin/env python3
"""Evaluate zero-shot vs. progressive transfer policies on 60x60 and 120x120 MEDA chips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drl_meda.baselines import (
    BaseRoutingPolicy,
    HealthAgnosticShortestPathPolicy,
    SensingAwareDRLPolicy,
)
from drl_meda.config import BiochipConfig, DegradationConfig
from drl_meda.ppo import load_checkpoint
from drl_meda.sensing_benchmark import run_benchmark_matrix, save_benchmark_json
from drl_meda.sensing_faults import BENCHMARK_SCENARIO_NAMES, SenseMode


def evaluate_size(
    chip_size: int,
    out_dir: Path,
    zeroshot_dir: Path,
    b0_dir: Path,
    n_episodes: int,
    fault_rate: float,
    inherent_defect_rate: float,
    seed: int,
    device: str,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluate B0, Baseline, zero-shot 30x30 models, and transferred models on ``chip_size``."""
    biochip_cfg = BiochipConfig(width=chip_size, height=chip_size)
    deg_cfg = DegradationConfig(
        fault_rate=fault_rate,
        inherent_defect_rate=inherent_defect_rate,
        ensure_reachable=True,
    )

    policies: List[BaseRoutingPolicy] = []

    b0_path = b0_dir / f"meda_{chip_size}x{chip_size}_fault10.pt"
    if b0_path.exists():
        b0_net, _ = load_checkpoint(b0_path, device=device)
        policies.append(
            SensingAwareDRLPolicy(
                b0_net,
                name="B0_Vanilla_Elfar",
                use_belief_filter=False,
                deterministic=False,
                stall_recovery=False,
                degradation_cfg=deg_cfg,
                device=device,
            )
        )

    policies.append(HealthAgnosticShortestPathPolicy(max_step=2))

    specs: List[Tuple[str, str, bool, bool]] = [
        ("m1", "M1", True, False),
        ("m3", "M3", True, False),
        ("m4", "M4", True, True),
    ]

    for code, label, use_bf, act_sense in specs:
        zs_path = zeroshot_dir / f"{code}_meda_30x30.pt"
        if zs_path.exists():
            net, meta = load_checkpoint(zs_path, device=device)
            policies.append(
                SensingAwareDRLPolicy(
                    net,
                    name=f"{label}_ZeroShot_30",
                    use_belief_filter=bool(meta.get("use_belief_filter", use_bf)),
                    active_sensing=bool(meta.get("active_sensing", act_sense)),
                    deterministic=False,
                    stall_recovery=False,
                    degradation_cfg=deg_cfg,
                    persist_health_belief=True,
                    device=device,
                )
            )

    xfer_ckpt_dir = out_dir / f"{chip_size}x{chip_size}" / "checkpoints"
    m3_xfer_net = None
    for code, label, use_bf, act_sense in specs:
        xf_path = xfer_ckpt_dir / f"{code}_meda_{chip_size}x{chip_size}.pt"
        if xf_path.exists():
            net, meta = load_checkpoint(xf_path, device=device)
            if label == "M3":
                m3_xfer_net = net
            policies.append(
                SensingAwareDRLPolicy(
                    net,
                    name=f"{label}_Transfer",
                    use_belief_filter=bool(meta.get("use_belief_filter", use_bf)),
                    active_sensing=bool(meta.get("active_sensing", act_sense)),
                    deterministic=False,
                    stall_recovery=False,
                    degradation_cfg=deg_cfg,
                    persist_health_belief=True,
                    device=device,
                )
            )

    if m3_xfer_net is not None:
        policies.append(
            SensingAwareDRLPolicy(
                m3_xfer_net,
                name="M3_Static_ROI_Transfer",
                use_belief_filter=True,
                active_sensing=False,
                deterministic=False,
                stall_recovery=False,
                degradation_cfg=deg_cfg,
                persist_health_belief=True,
                fixed_sense_mode=SenseMode.LOCAL_ROI,
                device=device,
            )
        )

    print(f"\n================ Evaluating {chip_size}x{chip_size} ({len(policies)} policies, {n_episodes} eps/scenario) ================")
    results = run_benchmark_matrix(
        policies=policies,
        biochip_cfg=biochip_cfg,
        degradation_cfg=deg_cfg,
        scenario_names=BENCHMARK_SCENARIO_NAMES,
        n_episodes=n_episodes,
        seed=seed,
        verbose=True,
    )
    save_benchmark_json(results, out_dir / f"transfer_eval_{chip_size}x{chip_size}.json")
    return results


def _aggregate_policy_row(res: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    faulty = [s for s in BENCHMARK_SCENARIO_NAMES if s != "01_clean"]
    return {
        "all10_pct": float(np.mean([res[s]["success_rate"] * 100.0 for s in BENCHMARK_SCENARIO_NAMES])),
        "faulty9_pct": float(np.mean([res[s]["success_rate"] * 100.0 for s in faulty])),
        "clean_pct": float(res["01_clean"]["success_rate"] * 100.0),
        "spoof_pct": float(res["08_adversarial_spoof"]["success_rate"] * 100.0),
        "unimod_pct": float(res["09_unified_moderate"]["success_rate"] * 100.0),
        "severe_pct": float(res["10_unified_severe_ood"]["success_rate"] * 100.0),
        "cycles": float(np.mean([res[s]["mean_cycles"] for s in faulty])),
        "ft_pct": float(np.mean([res[s]["false_term_rate"] * 100.0 for s in faulty])),
        "sense_pct": float(np.mean([res[s]["mean_sense_frac"] * 100.0 for s in faulty])),
    }


def build_summary_and_plot(out_dir: Path, sizes: List[int]) -> None:
    """Create transfer_summary.md and 2x2 transfer figure across sizes."""
    md_lines = [
        "# Progressive Scale Transfer Evaluation (Seed 42: 30x30 -> 60x60 -> 120x120)",
        "",
    ]
    eval_by_size: Dict[int, Dict[str, Dict[str, Dict[str, float]]]] = {}
    hist_by_size: Dict[int, Dict[str, Dict]] = {}

    for sz in sizes:
        eval_path = out_dir / f"transfer_eval_{sz}x{sz}.json"
        if not eval_path.exists():
            continue
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        eval_by_size[sz] = eval_data
        h_path = out_dir / f"{sz}x{sz}" / "training_histories.json"
        if h_path.exists():
            hist_by_size[sz] = json.loads(h_path.read_text(encoding="utf-8"))

        md_lines.extend([
            f"## {sz}x{sz} Chip Results Across 10 Sensing-Fault Regimes",
            "",
            "| Method | All-10 (%) | 9-Faulty (%) | Clean `01` (%) | Spoof `08` (%) | UniMod `09` (%) | Severe `10` (%) | Cycles | FT (%) | Sense (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, sc_dict in eval_data.items():
            r = _aggregate_policy_row(sc_dict)
            md_lines.append(
                f"| **{name}** | {r['all10_pct']:.1f} | {r['faulty9_pct']:.1f} | {r['clean_pct']:.1f} | "
                f"{r['spoof_pct']:.1f} | {r['unimod_pct']:.1f} | {r['severe_pct']:.1f} | "
                f"{r['cycles']:.1f} | {r['ft_pct']:.1f} | {r['sense_pct']:.1f} |"
            )
        md_lines.append("")

    (out_dir / "transfer_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))
    colors = {"M1": "#ff7f0e", "M3": "#2ca02c", "M4": "#9467bd"}
    markers = {"M1": "o", "M3": "D", "M4": "^"}

    for col_idx, sz in enumerate(sizes[:2]):
        ax_top = axes[0, col_idx]
        hist_dict = hist_by_size.get(sz, {})
        for code in ("M1", "M3", "M4"):
            if code not in hist_dict:
                continue
            eps_data = hist_dict[code]["epochs"]
            xs = [int(e["epoch"]) for e in eps_data]
            ys = [float(e["success_rate"]) * 100.0 for e in eps_data]
            ax_top.plot(
                xs,
                ys,
                marker=markers[code],
                color=colors[code],
                lw=2.2,
                markersize=5.5,
                label=f"{code} (Ep0={ys[0]:.1f}% -> Best={max(ys):.1f}%)",
            )
        ax_top.set_title(f"{sz}x{sz} Progressive Transfer Curves (09_uni_mod Eval)", fontsize=11.5, fontweight="bold")
        ax_top.set_xlabel("Transfer Fine-Tuning Epoch (lr=1e-4, mixed physics)")
        ax_top.set_ylabel("Validation Success (%)")
        ax_top.set_ylim(50.0, 100.0)
        ax_top.grid(True, alpha=0.3)
        ax_top.legend(fontsize=8.8, loc="lower right")

        ax_bot = axes[1, col_idx]
        ev = eval_by_size.get(sz, {})
        order = [
            ("B0_Vanilla_Elfar", f"B0\n({sz})"),
            ("Baseline", "Baseline\n(Short.)"),
            ("M1_ZeroShot_30", "M1\nZS-30"),
            ("M1_Transfer", "M1\nXfer"),
            ("M3_ZeroShot_30", "M3\nZS-30"),
            ("M3_Transfer", "M3\nXfer"),
            ("M4_ZeroShot_30", "M4\nZS-30"),
            ("M4_Transfer", "M4\nXfer"),
            ("M3_Static_ROI_Transfer", "M3\nROI-Xf"),
        ]
        present = [(k, lbl) for k, lbl in order if k in ev]
        x = np.arange(len(present))
        w = 0.38
        f9_vals = [_aggregate_policy_row(ev[k])["faulty9_pct"] for k, _ in present]
        sev_vals = [_aggregate_policy_row(ev[k])["severe_pct"] for k, _ in present]
        s_vals = [_aggregate_policy_row(ev[k])["sense_pct"] for k, _ in present]

        b1 = ax_bot.bar(x - w / 2, f9_vals, w, color="#1f77b4", alpha=0.88, label="9-Faulty Mean (%)")
        b2 = ax_bot.bar(x + w / 2, sev_vals, w, color="#d62728", alpha=0.82, label="10_severe_ood (%)")

        for idx_b, (bar1, bar2, vf, vs, sf) in enumerate(zip(b1, b2, f9_vals, sev_vals, s_vals)):
            ax_bot.text(bar1.get_x() + bar1.get_width() / 2, min(105.0, vf + 1.5), f"{vf:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
            ax_bot.text(bar2.get_x() + bar2.get_width() / 2, min(105.0, vs + 1.5), f"{vs:.0f}%", ha="center", va="bottom", fontsize=7.1, color="#a01010", fontweight="bold")
            if sf < 95.0:
                ax_bot.text(x[idx_b], 3.0, f"{sf:.0f}% scan", ha="center", va="bottom", fontsize=6.8, color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55))

        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([lbl for _, lbl in present], fontsize=8.0)
        ax_bot.set_ylim(0.0, 110.0)
        ax_bot.set_ylabel("Routing Success (%)")
        ax_bot.set_title(f"{sz}x{sz} Zero-Shot vs. Transferred Fault Robustness", fontsize=11.5, fontweight="bold")
        ax_bot.grid(axis="y", alpha=0.3)
        ax_bot.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "phase_c_transfer_60_120.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary and plot to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate zero-shot vs. progressive transfer on 60x60 and 120x120.")
    parser.add_argument("--out-dir", type=str, default="outputs/phase_c/transfer_seed42")
    parser.add_argument("--zeroshot-dir", type=str, default="outputs/phase_c/seed_42/checkpoints")
    parser.add_argument("--b0-dir", type=str, default="outputs/colab_transfer/checkpoints")
    parser.add_argument("--sizes", nargs="+", type=int, default=[60, 120])
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--fault-rate", type=float, default=0.10)
    parser.add_argument("--inherent-defect-rate", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        for sz in args.sizes:
            evaluate_size(
                chip_size=sz,
                out_dir=out_dir,
                zeroshot_dir=Path(args.zeroshot_dir),
                b0_dir=Path(args.b0_dir),
                n_episodes=args.episodes,
                fault_rate=args.fault_rate,
                inherent_defect_rate=args.inherent_defect_rate,
                seed=args.seed,
                device=args.device,
            )
    build_summary_and_plot(out_dir, args.sizes)


if __name__ == "__main__":
    main()
