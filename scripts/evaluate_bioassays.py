"""Run COVID-RAT and COVID-PCR bioassay comparisons (DRL vs Formal vs Baseline, Fig. 9)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from drl_meda.baselines import DRLRoutingPolicy, FormalMDPPolicy, HealthAgnosticShortestPathPolicy
from drl_meda.bioassays import build_covid_pcr_bioassay, build_covid_rat_bioassay
from drl_meda.config import DegradationConfig
from drl_meda.evaluation import evaluate_bioassay_cdf, plot_bioassay_cdf
from drl_meda.ppo import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate COVID-RAT & COVID-PCR bioassays.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--chip-size", type=int, default=30)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--out", type=str, default="outputs/covid_bioassay_cdf.png")
    args = parser.parse_args()

    policy, _ = load_checkpoint(args.checkpoint)
    deg_cfg = DegradationConfig()
    policies = [
        HealthAgnosticShortestPathPolicy(max_step=2),
        FormalMDPPolicy(max_step=2, degradation_cfg=deg_cfg),
        DRLRoutingPolicy(policy, unified_obs_size=policy.obs_shape[:2]),
    ]

    rat_cfg, rat_jobs = build_covid_rat_bioassay(args.chip_size)
    pcr_cfg, pcr_jobs = build_covid_pcr_bioassay(args.chip_size)

    rat_data = evaluate_bioassay_cdf("COVID-RAT", rat_cfg, rat_jobs, policies, deg_cfg, args.trials, args.seed)
    pcr_data = evaluate_bioassay_cdf("COVID-PCR", pcr_cfg, pcr_jobs, policies, deg_cfg, args.trials, args.seed + 5000)

    for assay, data in (("COVID-RAT", rat_data), ("COVID-PCR", pcr_data)):
        print(f"\n=== {assay} ({args.trials} trials) ===")
        for name, metrics in data.items():
            print(
                f"{name:10s} | succ={metrics['success'].mean():.3f} "
                f"| mean_cycles={metrics['cycles'].mean():.2f} +/- {metrics['cycles'].std():.2f} "
                f"| synth_s={metrics['synth_time_s'].mean():.4f} "
                f"| decision_ms={metrics['decision_time_s'].mean()*1e3:.2f}"
            )

    out_path = plot_bioassay_cdf(rat_data, pcr_data, args.out)
    print(f"\nSaved CDF plot to {out_path}")


if __name__ == "__main__":
    main()
