#!/usr/bin/env python3
"""Head-to-head comparative evaluation across B0, B1, M1, M2, M3, M4 on all 10 scenarios + bioassays."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np

from drl_meda.baselines import (
    BaseRoutingPolicy,
    HealthAgnosticShortestPathPolicy,
    SensingAwareDRLPolicy,
)
from drl_meda.bioassays import (
    build_covid_pcr_bioassay,
    build_covid_rat_bioassay,
)
from drl_meda.config import BiochipConfig, DegradationConfig
from drl_meda.ppo import load_checkpoint
from drl_meda.sensing_benchmark import (
    evaluate_bioassay_under_sensing_faults,
    evaluate_policy_on_scenario,
    format_markdown_table,
    plot_lifetime_pareto,
    plot_method_scenario_heatmap,
    plot_sensing_bioassay_cdf,
    run_benchmark_matrix,
    save_benchmark_json,
)
from drl_meda.sensing_faults import BENCHMARK_SCENARIO_NAMES, SenseMode, make_fault_preset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare B0 (Vanilla Elfar) against trained B1, M1, M2, M3, M4 on unified sensing-fault benchmark."
    )
    parser.add_argument(
        "--b0-checkpoint",
        type=str,
        default="outputs/colab_transfer/checkpoints/meda_30x30_fault10.pt",
    )
    parser.add_argument("--study-dir", type=str, default="outputs/sensing_study")
    parser.add_argument("--chip-size", type=int, default=30)
    parser.add_argument("--fault-rate", type=float, default=0.10)
    parser.add_argument("--inherent-defect-rate", type=float, default=0.03)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--bioassay-trials", type=int, default=15)
    parser.add_argument("--deterministic", action="store_true", help="Use argmax instead of PPO stochastic predict.")
    parser.add_argument("--skip-matrix", action="store_true", help="Reuse existing comparison_results.json.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    study_dir = Path(args.study_dir)
    ckpt_dir = study_dir / "checkpoints"
    study_dir.mkdir(parents=True, exist_ok=True)

    biochip_cfg = BiochipConfig(width=args.chip_size, height=args.chip_size)
    deg_cfg = DegradationConfig(
        fault_rate=args.fault_rate,
        inherent_defect_rate=args.inherent_defect_rate,
        ensure_reachable=True,
    )

    policies: List[BaseRoutingPolicy] = []

    if Path(args.b0_checkpoint).exists():
        b0_net, _ = load_checkpoint(args.b0_checkpoint, device="cpu")
        policies.append(
            SensingAwareDRLPolicy(
                b0_net,
                name="B0_Vanilla_Elfar",
                use_belief_filter=False,
                deterministic=args.deterministic,
                stall_recovery=False,
                degradation_cfg=deg_cfg,
            )
        )

    method_specs = [
        ("B1", "B1_DR_CNN", False, False),
        ("M1", "M1_Belief_CNN", True, False),
        ("M2", "M2_GRU_Asym", False, False),
        ("M3", "M3_Hybrid_All", True, False),
        ("M4", "M4_Active_Hybrid", True, True),
    ]
    loaded_methods: Dict[str, SensingAwareDRLPolicy] = {}
    for code, label, use_bf, act_sense in method_specs:
        p = ckpt_dir / f"{code.lower()}_meda_{args.chip_size}x{args.chip_size}.pt"
        if p.exists():
            net, meta = load_checkpoint(p, device="cpu")
            pol = SensingAwareDRLPolicy(
                net,
                name=label,
                use_belief_filter=bool(meta.get("use_belief_filter", use_bf)),
                active_sensing=bool(meta.get("active_sensing", act_sense)),
                deterministic=args.deterministic,
                stall_recovery=False,
                degradation_cfg=deg_cfg,
                persist_health_belief=True,
            )
            policies.append(pol)
            loaded_methods[code] = pol

    policies.append(HealthAgnosticShortestPathPolicy(max_step=2))

    comp_json_path = study_dir / "comparison_results.json"
    if args.skip_matrix and comp_json_path.exists():
        import json

        with open(comp_json_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Loaded existing matrix results from {comp_json_path}")
    else:
        print(f"Evaluating {len(policies)} policies across {len(BENCHMARK_SCENARIO_NAMES)} scenarios...")
        results = run_benchmark_matrix(
            policies=policies,
            biochip_cfg=biochip_cfg,
            degradation_cfg=deg_cfg,
            scenario_names=BENCHMARK_SCENARIO_NAMES,
            n_episodes=args.episodes,
            seed=args.seed,
            verbose=True,
        )

    md_table = format_markdown_table(results, BENCHMARK_SCENARIO_NAMES)
    print("\n" + md_table)
    (study_dir / "comparison_table.md").write_text(md_table, encoding="utf-8")
    save_benchmark_json(results, comp_json_path)
    plot_method_scenario_heatmap(
        results,
        study_dir / "method_comparison_heatmap.png",
        scenario_names=BENCHMARK_SCENARIO_NAMES,
        metric="success_rate",
        title=f"Comparative Sensing-Fault Robustness ({args.chip_size}x{args.chip_size}, {int(args.fault_rate*100)}% Phys. Faults)",
    )

    # --- Bioassay Evaluation (COVID-RAT & COVID-PCR) under Unified Moderate Sensing Faults ---
    print("\n--- Evaluating COVID-RAT & COVID-PCR under 09_unified_moderate sensing faults ---")
    rat_cfg, rat_jobs = build_covid_rat_bioassay(args.chip_size)
    pcr_cfg, pcr_jobs = build_covid_pcr_bioassay(args.chip_size)
    bio_s_cfg = make_fault_preset("09_unified_moderate")
    bio_deg_cfg = DegradationConfig(
        fault_rate=0.05,
        inherent_defect_rate=0.02,
        sensing_wear_weight=0.08,
    )

    bio_policies = list(policies)
    m3_roi_single_stats: Dict[str, float] | None = None
    if "M3" in loaded_methods:
        m3_roi = SensingAwareDRLPolicy(
            loaded_methods["M3"].policy,
            name="M3_Static_ROI",
            use_belief_filter=True,
            active_sensing=False,
            deterministic=args.deterministic,
            degradation_cfg=bio_deg_cfg,
            persist_health_belief=True,
            fixed_sense_mode=SenseMode.LOCAL_ROI,
        )
        bio_policies.append(m3_roi)
        # Also measure single-job sensing fraction & faulty success for Pareto Panel 1
        roi_single_cfg = make_fault_preset("09_unified_moderate", selective_sensing_mode="roi")
        m3_roi_single_stats = evaluate_policy_on_scenario(
            m3_roi,
            "09_unified_moderate",
            biochip_cfg,
            deg_cfg,
            n_episodes=args.episodes,
            seed=args.seed,
            sensing_cfg_override=roi_single_cfg,
        )

    rat_res = evaluate_bioassay_under_sensing_faults(
        "COVID-RAT", rat_cfg, rat_jobs, bio_policies, bio_deg_cfg, bio_s_cfg, n_trials=args.bioassay_trials, seed=500
    )
    pcr_res = evaluate_bioassay_under_sensing_faults(
        "COVID-PCR", pcr_cfg, pcr_jobs, bio_policies, bio_deg_cfg, bio_s_cfg, n_trials=max(5, args.bioassay_trials // 2), seed=700
    )
    plot_sensing_bioassay_cdf(
        rat_res,
        pcr_res,
        study_dir / "bioassay_sensing_cdf.png",
        title="COVID-RAT & COVID-PCR Completion Under Unified Sensing Faults + Sensing Wear",
    )

    # --- Sensing Wear vs. Reliability Pareto Study ---
    faulty_scenarios = [s for s in BENCHMARK_SCENARIO_NAMES if s != "01_clean"]
    pareto_entries = []
    for name, m in rat_res.items():
        entry: Dict = {
            "label": name,
            "success_rate": float(np.mean(m["success"])),
            "job_success_rate": float(np.mean(m["job_success_rate"])),
            "mean_sense_frac": float(np.mean(m["mean_sense_fraction"])),
            "final_true_mean_health": float(np.mean(m["final_true_mean_health"])),
            "mean_cycles": float(np.mean(m["cycles"])),
        }
        if name in results:
            entry["faulty_success_rate"] = float(
                np.mean([results[name][s]["success_rate"] for s in faulty_scenarios])
            )
            entry["single_sense_frac"] = float(
                np.mean([results[name][s]["mean_sense_frac"] for s in faulty_scenarios])
            )
        elif name == "M3_Static_ROI" and m3_roi_single_stats is not None:
            entry["faulty_success_rate"] = m3_roi_single_stats["success_rate"]
            entry["single_sense_frac"] = m3_roi_single_stats["mean_sense_frac"]
        pareto_entries.append(entry)

    save_benchmark_json(
        {
            "covid_rat": {k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in rat_res.items()},
            "covid_pcr": {k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in pcr_res.items()},
        },
        study_dir / "bioassay_results.json",
    )
    save_benchmark_json({"covid_rat_pareto": pareto_entries}, study_dir / "lifetime_pareto.json")
    plot_lifetime_pareto(
        pareto_entries,
        study_dir / "lifetime_pareto.png",
        title="Sensing Wear & Chip Lifetime vs. Routing Reliability Pareto Frontier",
    )
    print(f"\nComparative evaluation complete! Outputs saved in {study_dir}")


if __name__ == "__main__":
    main()
