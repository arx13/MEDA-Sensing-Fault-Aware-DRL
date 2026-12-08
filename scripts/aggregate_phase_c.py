#!/usr/bin/env python3
"""Aggregate multi-seed Phase C results (training curves, 10 scenarios, bioassays, & threshold pinning)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from drl_meda.sensing_faults import BENCHMARK_SCENARIO_NAMES


def _mean_ci(vals: List[float]) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    # t_0.975 for n=3 is 4.303, n=5 is 2.776; fallback to 1.96*se for larger n
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(arr), 1.96)
    ci95 = float(t_crit * std / np.sqrt(max(1, len(arr)))) if len(arr) > 1 else 0.0
    return mean, std, ci95


def plot_multiseed_training(seed_dirs: List[Path], out_path: Path) -> None:
    methods = ["M1", "M3", "M4"]
    labels = {"M1": "M1: Belief + CNN", "M3": "M3: Belief + Hybrid GRU + Aux/Asym", "M4": "M4: Belief + Active Hybrid"}
    colors = {"M1": "#1f77b4", "M3": "#2ca02c", "M4": "#d62728"}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for method in methods:
        succ_runs, score_runs, sense_runs = [], [], []
        epochs = None
        for sd in seed_dirs:
            hist_p = sd / "training_histories.json"
            if not hist_p.exists():
                continue
            d = json.loads(hist_p.read_text(encoding="utf-8"))
            if method not in d:
                continue
            epochs = np.asarray(d[method]["epoch"], dtype=np.float64)
            succ_runs.append(np.asarray(d[method]["success_rate"], dtype=np.float64) * 100.0)
            score_runs.append(np.asarray(d[method]["mean_score"], dtype=np.float64))
            sense_runs.append(np.asarray(d[method]["mean_sense_frac"], dtype=np.float64) * 100.0)
        if not succ_runs or epochs is None:
            continue
        col = colors[method]
        lbl = labels[method]
        for idx_ax, (ax, runs) in enumerate(zip(axes, (succ_runs, score_runs, sense_runs))):
            mat = np.stack(runs, axis=0)
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
            ls = "--" if (idx_ax == 2 and method == "M1") else "-"
            zo = 5 if (idx_ax == 2 and method == "M1") else 3
            ax.plot(epochs, mu, color=col, lw=2.2, linestyle=ls, zorder=zo, label=lbl)
            ax.fill_between(epochs, mu - sd, mu + sd, color=col, alpha=0.16)

    axes[0].set_title(f"Eval Success Rate (09_unified_moderate, mixed, n={len(seed_dirs)})")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_ylim(62.0, 88.0)
    axes[1].set_title("Eval Mean Return Score")
    axes[1].set_ylabel("Episode Return")
    axes[2].set_title("Sensing Fraction (%)")
    axes[2].set_ylabel("Microelectrodes Sensed (%)")
    axes[2].set_ylim(0.0, 108.0)
    for ax in axes:
        ax.set_xlabel("Training Epoch (16,384 steps/epoch, 500 eval eps)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_3seed_comparison_heatmap(
    methods: List[str],
    scenarios: List[str],
    agg_matrix: np.ndarray,
    std_matrix: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(11.5, max(4.2, 0.72 * len(methods) + 1.5)))
    im = ax.imshow(agg_matrix, cmap="RdYlGn", vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels([s.replace("_", "\n", 1) for s in scenarios], fontsize=8.5, rotation=22, ha="right")
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods, fontsize=9.5, fontweight="bold")
    for i in range(len(methods)):
        for j in range(len(scenarios)):
            m = agg_matrix[i, j]
            s = std_matrix[i, j]
            txt = f"{m:.1f}%" if s < 0.05 else f"{m:.1f}\n±{s:.1f}"
            color = "black" if 22.0 <= m <= 78.0 else "white"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7.6, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Success Rate (%)")
    ax.set_title(title, fontsize=11.5, pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_3seed_bioassay_pareto(
    comp_agg: Dict[str, Any],
    bio_agg: Dict[str, Any],
    b1_agg: Dict[str, Any],
    out_path: Path,
    n_seeds: int,
) -> None:
    """3-panel 3-seed summary: COVID-RAT Assay/Job, COVID-PCR Health Preservation, & Threshold Pareto."""
    methods = [
        "B0_Vanilla_Elfar",
        "Baseline",
        "M1_Belief_CNN",
        "M3_Hybrid_All",
        "M4_Active_Hybrid",
        "M3_Static_ROI",
    ]
    short_lbl = {
        "B0_Vanilla_Elfar": "B0\n(Elfar)",
        "Baseline": "Baseline\n(Short.)",
        "M1_Belief_CNN": "M1\n(CNN)",
        "M3_Hybrid_All": "M3\n(Hybrid)",
        "M4_Active_Hybrid": "M4\n(Active)",
        "M3_Static_ROI": "M3\n(ROI)",
    }
    colors = {
        "B0_Vanilla_Elfar": "#d62728",
        "Baseline": "#7f7f7f",
        "M1_Belief_CNN": "#1f77b4",
        "M3_Hybrid_All": "#2ca02c",
        "M4_Active_Hybrid": "#9467bd",
        "M3_Static_ROI": "#ff7f0e",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    x = np.arange(len(methods))
    w = 0.36

    # Panel 1: COVID-RAT Full Assay & Job Success
    rat = bio_agg["covid_rat"]
    a_mu = [rat[m]["assay_succ_pct"] for m in methods]
    a_sd = [rat[m]["assay_succ_std"] for m in methods]
    j_mu = [rat[m]["job_succ_pct"] for m in methods]
    j_sd = [rat[m]["job_succ_std"] for m in methods]
    b1 = axes[0].bar(x - w / 2, a_mu, w, yerr=a_sd, capsize=3, color="#2ca02c", alpha=0.88, label="Full Assay Succ. (%)")
    b2 = axes[0].bar(x + w / 2, j_mu, w, yerr=j_sd, capsize=3, color="#1f77b4", alpha=0.82, label="Job Succ. (%)")
    for bar, val, sd in zip(b1, a_mu, a_sd):
        y_txt = min(106.0, val + sd + 2.2)
        axes[0].text(bar.get_x() + bar.get_width() / 2, y_txt, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([short_lbl[m] for m in methods], fontsize=8.3)
    axes[0].set_ylim(0.0, 114.0)
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title(f"COVID-RAT (25 Jobs, 09_uni_mod, n={n_seeds})")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.0, loc="upper left")

    # Panel 2: COVID-PCR Job Success & Final Chip Health (%)
    pcr = bio_agg["covid_pcr"]
    pj_mu = [pcr[m]["job_succ_pct"] for m in methods]
    pj_sd = [pcr[m]["job_succ_std"] for m in methods]
    ph_mu = [pcr[m]["final_health"] * 100.0 for m in methods]
    b3 = axes[1].bar(x - w / 2, pj_mu, w, yerr=pj_sd, capsize=3, color="#1f77b4", alpha=0.85, label="Job Succ. (%)")
    b4 = axes[1].bar(x + w / 2, ph_mu, w, color="#ff7f0e", alpha=0.88, label="Final True Chip Health (%)")
    for bar, val in zip(b4, ph_mu):
        axes[1].text(bar.get_x() + bar.get_width() / 2, min(104, val + 2.0), f"{val:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([short_lbl[m] for m in methods], fontsize=8.3)
    axes[1].set_ylim(0.0, 108.0)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title(f"COVID-PCR (91 Jobs, Wear Preservation, n={n_seeds})")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.0, loc="upper left")

    # Panel 3: EWOD Threshold Pinning (09_unified_moderate) vs. Sensing Fraction Pareto
    pareto_methods = ["B0_Vanilla_Elfar", "Baseline", "Formal", "M1_Belief_CNN", "M3_Hybrid_All", "M4_Active_Hybrid", "M3_Static_ROI"]
    p_colors = {**colors, "Formal": "#17becf"}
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
        "B0_Vanilla_Elfar": (-8, -5),
        "Baseline": (-8, -4),
        "Formal": (-8, -8),
        "M1_Belief_CNN": (-8, 2),
        "M3_Hybrid_All": (-8, 4),
        "M4_Active_Hybrid": (8, -10),
        "M3_Static_ROI": (8, 5),
    }
    for m in pareto_methods:
        if m not in b1_agg:
            continue
        sx = b1_agg[m]["_faulty_mean"]["sense_pct"]
        sy = b1_agg[m]["09_unified_moderate"]["mean_pct"]
        ss = b1_agg[m]["09_unified_moderate"]["std_pct"]
        sz = 190 if m in ("M4_Active_Hybrid", "M3_Static_ROI") else 110
        axes[2].errorbar(
            [sx], [sy], yerr=[ss] if ss > 0 else None,
            fmt=p_markers[m], color=p_colors[m], markersize=9 if sz < 150 else 12,
            capsize=3, markeredgecolor="black", zorder=5,
        )
        dx, dy = offsets.get(m, (5, 5))
        ha = "right" if dx < 0 else "left"
        axes[2].annotate(
            f"{m.replace('_Hybrid_All','').replace('_Active_Hybrid',' Active').replace('_Vanilla_Elfar','').replace('_Belief_CNN','')}\n({sy:.1f}%, {sx:.0f}%)",
            xy=(sx, sy), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, fontweight="bold", ha=ha, color=p_colors[m],
        )
    axes[2].set_xlim(-2.0, 112.0)
    axes[2].set_ylim(22.0, 64.0)
    axes[2].set_xlabel("Array Sensing Fraction (%)  [Lower = Longer Chip Life]")
    axes[2].set_ylabel("Threshold-Pinned 09_uni_mod Succ. (%)")
    axes[2].set_title(f"Wear vs. Pinning Reliability Pareto (n={n_seeds})")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Phase C multi-seed evaluation results.")
    parser.add_argument("--phase-c-dir", type=str, default="outputs/phase_c")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 1024])
    args = parser.parse_args()

    base_dir = Path(args.phase_c_dir)
    seed_dirs = [base_dir / f"seed_{s}" for s in args.seeds]
    for sd in seed_dirs:
        if not (sd / "comparison_results.json").exists():
            raise FileNotFoundError(f"Missing {sd / 'comparison_results.json'}")
        if not (sd / "phase_b" / "threshold_pinning_results.json").exists():
            raise FileNotFoundError(f"Missing {sd / 'phase_b' / 'threshold_pinning_results.json'}")

    n_seeds = len(seed_dirs)
    plot_multiseed_training(seed_dirs, base_dir / f"phase_c_training_curves_{n_seeds}seed.png")

    comp_per_seed = [json.loads((sd / "comparison_results.json").read_text(encoding="utf-8")) for sd in seed_dirs]
    methods_comp = list(comp_per_seed[0].keys())
    faulty_scenarios = [s for s in BENCHMARK_SCENARIO_NAMES if s != "01_clean"]

    comp_agg: Dict[str, Any] = {}
    mat_mean = np.zeros((len(methods_comp), len(BENCHMARK_SCENARIO_NAMES)), dtype=np.float64)
    mat_std = np.zeros_like(mat_mean)

    md_lines = [
        f"# Phase C {n_seeds}-Seed Aggregated Benchmark Report (Seeds: {', '.join(map(str, args.seeds))})",
        "",
        "## 1. Single-Job 30x30 Across 10 Sensing-Fault Regimes (Mean ± Std / 95% CI)",
        "",
        "| Method | All-10 Mean (%) | 9-Faulty Mean (%) | Mean Cycles | False-Term (%) | Sense Frac (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, m in enumerate(methods_comp):
        comp_agg[m] = {}
        all10_vals, faulty9_vals, cyc_vals, ft_vals, sense_vals = [], [], [], [], []
        for j, sc in enumerate(BENCHMARK_SCENARIO_NAMES):
            sc_succ = [c[m][sc]["success_rate"] * 100.0 for c in comp_per_seed]
            mu, sd, ci = _mean_ci(sc_succ)
            comp_agg[m][sc] = {"mean_pct": mu, "std_pct": sd, "ci95_pct": ci}
            mat_mean[i, j] = mu
            mat_std[i, j] = sd
        for c in comp_per_seed:
            all10_vals.append(float(np.mean([c[m][s]["success_rate"] * 100.0 for s in BENCHMARK_SCENARIO_NAMES])))
            faulty9_vals.append(float(np.mean([c[m][s]["success_rate"] * 100.0 for s in faulty_scenarios])))
            cyc_vals.append(float(np.mean([c[m][s]["mean_cycles"] for s in faulty_scenarios])))
            ft_vals.append(float(np.mean([c[m][s]["false_term_rate"] * 100.0 for s in faulty_scenarios])))
            sense_vals.append(float(np.mean([c[m][s]["mean_sense_frac"] * 100.0 for s in faulty_scenarios])))
        a_mu, a_sd, a_ci = _mean_ci(all10_vals)
        f_mu, f_sd, f_ci = _mean_ci(faulty9_vals)
        c_mu, c_sd, _ = _mean_ci(cyc_vals)
        ft_mu, ft_sd, _ = _mean_ci(ft_vals)
        sn_mu, sn_sd, _ = _mean_ci(sense_vals)
        comp_agg[m]["_aggregate"] = {
            "all10_mean_pct": a_mu, "all10_std_pct": a_sd, "all10_ci95_pct": a_ci,
            "faulty9_mean_pct": f_mu, "faulty9_std_pct": f_sd, "faulty9_ci95_pct": f_ci,
            "mean_cycles": c_mu, "mean_cycles_std": c_sd,
            "false_term_pct": ft_mu, "sense_frac_pct": sn_mu,
        }
        md_lines.append(
            f"| **{m}** | {a_mu:.1f} ± {a_sd:.1f} (CI ±{a_ci:.1f}) | "
            f"{f_mu:.1f} ± {f_sd:.1f} (CI ±{f_ci:.1f}) | "
            f"{c_mu:.1f} ± {c_sd:.1f} | {ft_mu:.1f} | {sn_mu:.1f} |"
        )

    plot_3seed_comparison_heatmap(
        methods_comp,
        list(BENCHMARK_SCENARIO_NAMES),
        mat_mean,
        mat_std,
        base_dir / f"phase_c_comparison_heatmap_{n_seeds}seed.png",
        f"Phase C {n_seeds}-Seed Mean ± Std Success Rate Across 10 Sensing-Fault Regimes",
    )

    # Bioassays
    bio_per_seed = [json.loads((sd / "bioassay_results.json").read_text(encoding="utf-8")) for sd in seed_dirs]
    bio_agg: Dict[str, Any] = {}
    md_lines.extend(["", "## 2. Multi-Job Bioassays (COVID-RAT & COVID-PCR, 09_unified_moderate)", ""])
    for assay in ("covid_rat", "covid_pcr"):
        bio_agg[assay] = {}
        md_lines.extend([
            f"### {assay.upper()}",
            "| Method | Assay Succ. (%) | Job Succ. (%) | Mean Cycles | Sense Frac (%) | Final Health |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for m in bio_per_seed[0][assay].keys():
            a_vals = [float(np.mean(b[assay][m]["success"])) * 100.0 for b in bio_per_seed]
            j_vals = [float(np.mean(b[assay][m]["job_success_rate"])) * 100.0 for b in bio_per_seed]
            cy_vals = [float(np.mean(b[assay][m]["cycles"])) for b in bio_per_seed]
            sn_vals = [float(np.mean(b[assay][m]["mean_sense_fraction"])) * 100.0 for b in bio_per_seed]
            hl_vals = [float(np.mean(b[assay][m]["final_true_mean_health"])) for b in bio_per_seed]
            a_mu, a_sd, a_ci = _mean_ci(a_vals)
            j_mu, j_sd, j_ci = _mean_ci(j_vals)
            cy_mu, cy_sd, _ = _mean_ci(cy_vals)
            sn_mu, sn_sd, _ = _mean_ci(sn_vals)
            hl_mu, hl_sd, _ = _mean_ci(hl_vals)
            bio_agg[assay][m] = {
                "assay_succ_pct": a_mu, "assay_succ_std": a_sd, "assay_succ_ci95": a_ci,
                "job_succ_pct": j_mu, "job_succ_std": j_sd,
                "mean_cycles": cy_mu, "sense_frac_pct": sn_mu, "final_health": hl_mu,
            }
            md_lines.append(
                f"| **{m}** | {a_mu:.1f} ± {a_sd:.1f} | {j_mu:.1f} ± {j_sd:.1f} | "
                f"{cy_mu:.1f} ± {cy_sd:.1f} | {sn_mu:.1f} ± {sn_sd:.1f} | {hl_mu:.3f} ± {hl_sd:.3f} |"
            )
        md_lines.append("")

    # Threshold pinning Exp B1
    b1_per_seed = [
        json.loads((sd / "phase_b" / "threshold_pinning_results.json").read_text(encoding="utf-8"))
        for sd in seed_dirs
    ]
    b1_methods = list(b1_per_seed[0].keys())
    b1_scenarios = list(b1_per_seed[0][b1_methods[0]].keys())
    b1_faulty = [s for s in b1_scenarios if s != "01_clean"]
    b1_agg: Dict[str, Any] = {}
    b1_mean = np.zeros((len(b1_methods), len(b1_scenarios)), dtype=np.float64)
    b1_std = np.zeros_like(b1_mean)

    md_lines.extend([
        "## 3. Physical EWOD Threshold Pinning (threshold=0.65, 15% fault + 5% defect)",
        "",
        "| Method | Clean (%) | 7-Faulty Mean (%) | Spoof (`08`) (%) | UniMod (`09`) (%) | Severe (`10`) (%) | Sense (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for i, m in enumerate(b1_methods):
        b1_agg[m] = {}
        for j, sc in enumerate(b1_scenarios):
            vals = [b[m][sc]["success_rate"] * 100.0 for b in b1_per_seed]
            mu, sd, ci = _mean_ci(vals)
            b1_agg[m][sc] = {"mean_pct": mu, "std_pct": sd, "ci95_pct": ci}
            b1_mean[i, j] = mu
            b1_std[i, j] = sd
        f_vals = [float(np.mean([b[m][s]["success_rate"] * 100.0 for s in b1_faulty])) for b in b1_per_seed]
        s_vals = [float(np.mean([b[m][s]["mean_sense_frac"] * 100.0 for s in b1_scenarios])) for b in b1_per_seed]
        f_mu, f_sd, f_ci = _mean_ci(f_vals)
        s_mu, _, _ = _mean_ci(s_vals)
        b1_agg[m]["_faulty_mean"] = {"mean_pct": f_mu, "std_pct": f_sd, "ci95_pct": f_ci, "sense_pct": s_mu}
        md_lines.append(
            f"| **{m}** | {b1_agg[m]['01_clean']['mean_pct']:.1f} ± {b1_agg[m]['01_clean']['std_pct']:.1f} | "
            f"{f_mu:.1f} ± {f_sd:.1f} (CI ±{f_ci:.1f}) | "
            f"{b1_agg[m]['08_adversarial_spoof']['mean_pct']:.1f} ± {b1_agg[m]['08_adversarial_spoof']['std_pct']:.1f} | "
            f"{b1_agg[m]['09_unified_moderate']['mean_pct']:.1f} ± {b1_agg[m]['09_unified_moderate']['std_pct']:.1f} | "
            f"{b1_agg[m]['10_unified_severe_ood']['mean_pct']:.1f} ± {b1_agg[m]['10_unified_severe_ood']['std_pct']:.1f} | "
            f"{s_mu:.1f} |"
        )

    plot_3seed_comparison_heatmap(
        b1_methods,
        b1_scenarios,
        b1_mean,
        b1_std,
        base_dir / f"phase_c_threshold_heatmap_{n_seeds}seed.png",
        f"Phase C {n_seeds}-Seed Mean ± Std Under Physical EWOD Threshold Pinning (threshold=0.65)",
    )
    plot_3seed_bioassay_pareto(
        comp_agg,
        bio_agg,
        b1_agg,
        base_dir / f"phase_c_bioassay_pareto_{n_seeds}seed.png",
        n_seeds=n_seeds,
    )

    summary_json = {"seeds": args.seeds, "single_job": comp_agg, "bioassays": bio_agg, "threshold_pinning": b1_agg}
    (base_dir / "phase_c_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    (base_dir / "phase_c_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    print(f"\nSaved {n_seeds}-seed Phase C summary and figures to {base_dir}")


if __name__ == "__main__":
    main()
