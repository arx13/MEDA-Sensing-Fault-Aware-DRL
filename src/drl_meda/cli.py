"""Command-line entrypoints for training and evaluating DRL-MEDA agents."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import yaml

from drl_meda.baselines import DRLRoutingPolicy, FormalMDPPolicy, HealthAgnosticShortestPathPolicy
from drl_meda.bioassays import (
    build_covid_pcr_bioassay,
    build_covid_rat_bioassay,
    build_dmfb_prototype_bioassay,
    execute_bioassay,
)
from drl_meda.config import BiochipConfig, DegradationConfig, PPOConfig, RewardConfig
from drl_meda.evaluation import (
    evaluate_bioassay_cdf,
    plot_bioassay_cdf,
    plot_degradation_physics,
    plot_dmfb_tasks_comparison,
    plot_training_curves,
)
from drl_meda.ppo import load_checkpoint, run_transfer_learning_pipeline, save_checkpoint, train_ppo


def _load_yaml_config(path: str | None) -> dict:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def train_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train DRL-MEDA CNN routing policies via PPO2.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file.")
    parser.add_argument("--mode", choices=["traditional", "transfer"], default="transfer")
    parser.add_argument("--sizes", type=int, nargs="+", default=[30, 60, 90, 120])
    parser.add_argument("--fault-rates", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--transfer-epochs", type=int, default=8)
    parser.add_argument("--steps-per-epoch", type=int, default=16384)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default="outputs/train")
    args = parser.parse_args(argv)

    cfg_dict = _load_yaml_config(args.config)
    deg_cfg = DegradationConfig(**cfg_dict.get("degradation", {}))
    rew_cfg = RewardConfig(**cfg_dict.get("reward", {}))
    ppo_kwargs = dict(cfg_dict.get("ppo", {}))
    ppo_kwargs.update(
        steps_per_epoch=args.steps_per_epoch,
        eval_episodes_per_epoch=args.eval_episodes,
        seed=args.seed,
        device=args.device,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "transfer":
        ppo_cfg = PPOConfig(**ppo_kwargs, unified_obs_size=(30, 30))
        results = run_transfer_learning_pipeline(
            sizes=args.sizes,
            fault_rates=args.fault_rates,
            healthy_epochs_base=args.epochs,
            transfer_epochs=args.transfer_epochs,
            degradation_cfg=deg_cfg,
            reward_cfg=rew_cfg,
            ppo_cfg=ppo_cfg,
            output_dir=out_dir / "checkpoints",
        )
        histories = {f"{s}x{s} ({int(fr*100)}% fault)": hist for (s, fr), (_, hist) in results.items()}
        plot_training_curves(histories, out_dir / "transfer_training_curves.png", "Transfer Learning Curves")
    else:
        histories = {}
        for size in args.sizes:
            for fr in args.fault_rates:
                b_cfg = BiochipConfig(width=size, height=size)
                d_cfg = DegradationConfig(
                    tau_min=deg_cfg.tau_min,
                    tau_max=deg_cfg.tau_max,
                    c_min=deg_cfg.c_min,
                    c_max=deg_cfg.c_max,
                    health_bits=deg_cfg.health_bits,
                    fault_rate=fr,
                    fault_cluster_size=deg_cfg.fault_cluster_size,
                    exclude_endpoints_from_faults=deg_cfg.exclude_endpoints_from_faults,
                    ensure_reachable=deg_cfg.ensure_reachable,
                    transition_mode=deg_cfg.transition_mode,
                )
                ppo_cfg = PPOConfig(**ppo_kwargs, unified_obs_size=None)
                pol, hist = train_ppo(b_cfg, d_cfg, rew_cfg, ppo_cfg, n_epochs=args.epochs)
                save_checkpoint(pol, out_dir / "checkpoints" / f"trad_{size}x{size}_fault{int(fr*100)}.pt")
                histories[f"{size}x{size} ({int(fr*100)}% fault)"] = hist
        plot_training_curves(histories, out_dir / "traditional_training_curves.png", "Traditional Learning Curves")


def eval_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained DRL-MEDA agent on benchmarks.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt policy checkpoint.")
    parser.add_argument("--trials", type=int, default=30, help="Monte Carlo trials per benchmark.")
    parser.add_argument("--chip-size", type=int, default=30, help="Chip size for COVID-RAT / COVID-PCR.")
    parser.add_argument("--out-dir", type=str, default="outputs/eval")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy, _ = load_checkpoint(args.checkpoint)

    deg_cfg = DegradationConfig()
    drl_pol = DRLRoutingPolicy(policy, unified_obs_size=policy.obs_shape[:2])
    base_pol = HealthAgnosticShortestPathPolicy(max_step=2)
    formal_pol = FormalMDPPolicy(max_step=2, degradation_cfg=deg_cfg)

    rat_cfg, rat_jobs = build_covid_rat_bioassay(args.chip_size)
    pcr_cfg, pcr_jobs = build_covid_pcr_bioassay(args.chip_size)

    rat_data = evaluate_bioassay_cdf("COVID-RAT", rat_cfg, rat_jobs, [base_pol, formal_pol, drl_pol], deg_cfg, args.trials, args.seed)
    pcr_data = evaluate_bioassay_cdf("COVID-PCR", pcr_cfg, pcr_jobs, [base_pol, formal_pol, drl_pol], deg_cfg, args.trials, args.seed)
    plot_bioassay_cdf(rat_data, pcr_data, out_dir / "covid_bioassay_cdf.png")
    plot_degradation_physics(out_dir / "degradation_physics.png")

    dmfb_cfg, dmfb_jobs = build_dmfb_prototype_bioassay()
    for fr_label, fr in [("0%", 0.0), ("10%", 0.10)]:
        d_dmfb = DegradationConfig(
            fault_rate=fr,
            fault_cluster_size=(1, 1),
            inherent_defect_rate=0.05,
            inherent_defect_health=0.0,
            exclude_endpoints_from_faults=True,
            ensure_reachable=True,
        )
        for p in (HealthAgnosticShortestPathPolicy(max_step=1), drl_pol):
            res = execute_bioassay(f"DMFB_{fr_label}", dmfb_cfg, dmfb_jobs, p, d_dmfb, seed=args.seed)
            print(f"DMFB ({fr_label}) {p.name}: total_cycles={res.total_cycles}, success={res.success}, jobs={res.job_cycles}")
