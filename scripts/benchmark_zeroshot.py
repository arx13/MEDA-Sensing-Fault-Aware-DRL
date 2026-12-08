#!/usr/bin/env python3
"""Phase 1: Zero-shot sensing-fault vulnerability benchmark on pretrained Elfar et al. checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from drl_meda.baselines import (
    BaseRoutingPolicy,
    FormalMDPPolicy,
    HealthAgnosticShortestPathPolicy,
    SensingAwareDRLPolicy,
)
from drl_meda.config import BiochipConfig, DegradationConfig
from drl_meda.ppo import load_checkpoint
from drl_meda.sensing_benchmark import (
    format_markdown_table,
    plot_failure_breakdown,
    plot_method_scenario_heatmap,
    run_benchmark_matrix,
    save_benchmark_json,
)
from drl_meda.sensing_faults import BENCHMARK_SCENARIO_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-shot vulnerability stress test of pretrained Elfar et al. models across 10 sensing-fault scenarios."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/colab_transfer/checkpoints/meda_30x30_fault10.pt",
        help="Path to pretrained Elfar et al. CNN checkpoint.",
    )
    parser.add_argument("--chip-size", type=int, default=30)
    parser.add_argument("--fault-rate", type=float, default=0.10, help="Physical 2x2 actuation fault rate.")
    parser.add_argument("--inherent-defect-rate", type=float, default=0.03)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--localizer", type=str, default="template_match", choices=["template_match", "naive_bbox"])
    parser.add_argument("--deterministic", action="store_true", help="Use argmax instead of PPO stochastic predict.")
    parser.add_argument("--include-formal", action="store_true", help="Include FormalMDP baseline (slower).")
    parser.add_argument("--out-dir", type=str, default="outputs/sensing_zeroshot")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_nn, meta = load_checkpoint(args.checkpoint, device="cpu")
    print(f"Loaded pretrained checkpoint: {args.checkpoint} (meta={meta})")

    biochip_cfg = BiochipConfig(width=args.chip_size, height=args.chip_size)
    deg_cfg = DegradationConfig(
        fault_rate=args.fault_rate,
        inherent_defect_rate=args.inherent_defect_rate,
        ensure_reachable=True,
    )

    policies: List[BaseRoutingPolicy] = [
        SensingAwareDRLPolicy(
            policy_nn,
            name="B0_Vanilla_Elfar (raw)",
            use_belief_filter=False,
            deterministic=True,
            stall_recovery=False,
            degradation_cfg=deg_cfg,
        ),
        SensingAwareDRLPolicy(
            policy_nn,
            name="B0_Vanilla_Elfar (+stall_rec)",
            use_belief_filter=False,
            deterministic=True,
            stall_recovery=True,
            degradation_cfg=deg_cfg,
        ),
        HealthAgnosticShortestPathPolicy(max_step=2),
    ]
    if args.include_formal:
        policies.append(FormalMDPPolicy(degradation_cfg=deg_cfg))

    results = run_benchmark_matrix(
        policies=policies,
        biochip_cfg=biochip_cfg,
        degradation_cfg=deg_cfg,
        scenario_names=BENCHMARK_SCENARIO_NAMES,
        n_episodes=args.episodes,
        seed=args.seed,
        localizer_mode=args.localizer,
        verbose=True,
    )

    # Also run a naive_bbox ablation on B0 raw if default localizer is template_match
    if args.localizer == "template_match":
        print("\n--- Ablation: B0_Vanilla_Elfar with naive_bbox localizer ---")
        ablation = run_benchmark_matrix(
            policies=[
                SensingAwareDRLPolicy(
                    policy_nn,
                    name="B0_Vanilla_Elfar (naive_bbox)",
                    use_belief_filter=False,
                    deterministic=True,
                    stall_recovery=False,
                    degradation_cfg=deg_cfg,
                )
            ],
            biochip_cfg=biochip_cfg,
            degradation_cfg=deg_cfg,
            scenario_names=BENCHMARK_SCENARIO_NAMES,
            n_episodes=args.episodes,
            seed=args.seed,
            localizer_mode="naive_bbox",
            verbose=True,
        )
        results.update(ablation)

    md_table = format_markdown_table(results, BENCHMARK_SCENARIO_NAMES)
    print("\n" + md_table)

    save_benchmark_json(results, out_dir / "zeroshot_results.json")
    (out_dir / "zeroshot_table.md").write_text(md_table, encoding="utf-8")
    plot_method_scenario_heatmap(
        results,
        out_dir / "vulnerability_heatmap.png",
        scenario_names=BENCHMARK_SCENARIO_NAMES,
        metric="success_rate",
        title=f"Zero-Shot Vulnerability of Elfar et al. ({args.chip_size}x{args.chip_size}, {int(args.fault_rate*100)}% Phys. Faults)",
    )
    plot_failure_breakdown(
        results,
        "B0_Vanilla_Elfar (raw)",
        out_dir / "b0_failure_breakdown.png",
        scenario_names=BENCHMARK_SCENARIO_NAMES,
    )
    print(f"Saved zero-shot benchmark artifacts to {out_dir}")


if __name__ == "__main__":
    main()
