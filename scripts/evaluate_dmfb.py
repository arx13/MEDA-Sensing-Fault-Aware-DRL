"""Evaluate 9x12 PCB DMFB prototype tasks T1-T5 under 0% & 10% faults (Figs. 13 & 14)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from drl_meda.baselines import DRLRoutingPolicy, HealthAgnosticShortestPathPolicy
from drl_meda.bioassays import (
    build_dmfb_prototype_bioassay,
    build_fig14_task_t1_scenario,
    execute_bioassay,
)
from drl_meda.config import BiochipConfig, DegradationConfig, PPOConfig, RewardConfig
from drl_meda.evaluation import plot_dmfb_tasks_comparison, trace_single_job_trajectory
from drl_meda.ppo import load_checkpoint, train_ppo


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 9x12 DMFB T1-T5 and Fig. 14 scenario.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Trained MEDA CNN checkpoint.")
    parser.add_argument("--finetune-epochs", type=int, default=4, help="Optional DMFB transfer epochs (0 for zero-shot).")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--inherent-health", type=float, default=0.35, help="Residual EWOD health on unsensed inherent defects.")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--out", type=str, default="outputs/dmfb_t1_t5.png")
    args = parser.parse_args()

    meda_policy, _ = load_checkpoint(args.checkpoint)
    dmfb_cfg, dmfb_jobs = build_dmfb_prototype_bioassay()

    if args.finetune_epochs > 0:
        d_ft = DegradationConfig(
            fault_rate=0.10,
            fault_cluster_size=(1, 1),
            exclude_endpoints_from_faults=True,
            ensure_reachable=True,
        )
        ppo_ft = PPOConfig(
            unified_obs_size=meda_policy.obs_shape[:2],
            steps_per_epoch=4096,
            eval_episodes_per_epoch=100,
            seed=args.seed,
        )
        dmfb_policy, _ = train_ppo(
            dmfb_cfg, d_ft, RewardConfig(), ppo_ft, n_epochs=args.finetune_epochs, pretrained_policy=meda_policy
        )
    else:
        dmfb_policy = meda_policy

    drl_pol = DRLRoutingPolicy(dmfb_policy, unified_obs_size=dmfb_policy.obs_shape[:2], stall_recovery=True)
    base_pol = HealthAgnosticShortestPathPolicy(max_step=1)

    def run_condition(fault_rate: float) -> Dict[str, Dict[str, Tuple[float, float]]]:
        stats: Dict[str, Dict[str, Tuple[float, float]]] = {}
        d_cfg = DegradationConfig(
            fault_rate=fault_rate,
            fault_cluster_size=(1, 1),
            inherent_defect_rate=0.05,
            inherent_defect_health=args.inherent_health,
            exclude_endpoints_from_faults=True,
            ensure_reachable=True,
        )
        for pol in (base_pol, drl_pol):
            per_task = {j.name: [] for j in dmfb_jobs}
            succs = []
            for t in range(args.trials):
                res = execute_bioassay(
                    f"DMFB_{int(fault_rate*100)}pct",
                    dmfb_cfg,
                    dmfb_jobs,
                    pol,
                    d_cfg,
                    seed=args.seed + t,
                    reset_health_per_job=True,
                )
                for j in dmfb_jobs:
                    per_task[j.name].append(res.job_cycles[j.name])
                succs.append(float(res.success))
            stats[pol.name] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in per_task.items()}
            print(f"[Fault={int(fault_rate*100)}%] {pol.name:10s} | full_succ={np.mean(succs):.3f} | " +
                  " ".join(f"{k}={stats[pol.name][k][0]:.1f}" for k in per_task))
        return stats

    s0 = run_condition(0.0)
    s10 = run_condition(0.10)
    out_path = plot_dmfb_tasks_comparison(s0, s10, args.out)
    print(f"Saved DMFB comparison plot to {out_path}")

    # Reproduce Fig. 14(a)-(f) scenario
    f14_cfg, f14_job, f14_mask = build_fig14_task_t1_scenario()
    d_f14 = DegradationConfig()
    b_path, b_ok = trace_single_job_trajectory(f14_cfg, f14_job, f14_mask, base_pol, d_f14, seed=0)
    d_path, d_ok = trace_single_job_trajectory(f14_cfg, f14_job, f14_mask, drl_pol, d_f14, seed=0)
    print(
        f"\nFig. 14 T1 scenario -> Baseline: success={b_ok} steps={len(b_path)-1}; "
        f"DRL: success={d_ok} steps={len(d_path)-1}"
    )


if __name__ == "__main__":
    main()
