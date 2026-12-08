#!/usr/bin/env python3
"""Train all five sensing-fault-aware DRL methods (B1, M1, M2, M3, M4) under identical curricula."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from drl_meda.config import BiochipConfig, DegradationConfig, PPOConfig, RewardConfig
from drl_meda.model import MEDACnnPolicy, MEDARecurrentPolicy
from drl_meda.ppo import (
    AnyPolicy,
    TrainingHistory,
    load_checkpoint,
    save_checkpoint,
    train_sensing_aware_ppo,
)
from drl_meda.sensing_benchmark import plot_sensing_training_curves
from drl_meda.sensing_faults import (
    make_fault_preset,
    sample_domain_randomized_fault_config,
)

ALL_METHODS = ("B1", "M1", "M2", "M3", "M4")


def build_method_ppo_cfg(
    method: str,
    preset: str,
    seed: int,
    device: str,
    epochs_override: int | None = None,
    steps_per_epoch_override: int | None = None,
    eval_episodes_override: int | None = None,
    lr_init_override: float | None = None,
    no_aux: bool = False,
    no_asym: bool = False,
) -> tuple[PPOConfig, RewardConfig, int]:
    """Return (PPOConfig, RewardConfig, n_epochs) for one of {B1, M1, M2, M3, M4}."""
    if preset == "quick":
        steps_per_epoch = 4096
        eval_eps = 40
        default_epochs = 4
        n_envs = 8
    else:
        # Base paper (Elfar et al. TCAD 2023 Sec. V-B & Fig. 8): N_actor=8, 2^14 steps/epoch, 20 epochs, 500 eval eps
        steps_per_epoch = 16384
        eval_eps = 500
        default_epochs = 20
        n_envs = 8

    if steps_per_epoch_override is not None:
        steps_per_epoch = steps_per_epoch_override
    if eval_episodes_override is not None:
        eval_eps = eval_episodes_override
    n_epochs = epochs_override if epochs_override is not None else default_epochs
    rew_cfg = RewardConfig(alpha_dis=1.0, alpha_ter=10.0, alpha_act=1.0, alpha_false_term=10.0)

    if method == "B1":
        ppo_cfg = PPOConfig(
            arch="cnn",
            use_belief_filter=False,
            use_asymmetric_critic=False,
            use_aux_fault_head=False,
            active_sensing=False,
            n_envs=n_envs,
            steps_per_epoch=steps_per_epoch,
            eval_episodes_per_epoch=eval_eps,
            lr_init=2.0e-4,
            lr_schedule="cosine",
            seed=seed,
            device=device,
        )
    elif method == "M1":
        ppo_cfg = PPOConfig(
            arch="cnn",
            use_belief_filter=True,
            use_asymmetric_critic=False,
            use_aux_fault_head=False,
            active_sensing=False,
            n_envs=n_envs,
            steps_per_epoch=steps_per_epoch,
            eval_episodes_per_epoch=eval_eps,
            lr_init=2.5e-4,
            lr_schedule="cosine",
            seed=seed,
            device=device,
        )
    elif method == "M2":
        ppo_cfg = PPOConfig(
            arch="gru",
            use_belief_filter=False,
            use_asymmetric_critic=True,
            use_aux_fault_head=False,
            active_sensing=False,
            gru_hidden_size=256,
            seq_len=16,
            n_envs=n_envs,
            steps_per_epoch=steps_per_epoch,
            eval_episodes_per_epoch=eval_eps,
            lr_init=2.5e-4,
            lr_schedule="cosine",
            seed=seed,
            device=device,
        )
    elif method == "M3":
        ppo_cfg = PPOConfig(
            arch="hybrid",
            use_belief_filter=True,
            use_asymmetric_critic=True,
            use_aux_fault_head=True,
            aux_fault_coef=0.25,
            active_sensing=False,
            gru_hidden_size=256,
            seq_len=16,
            n_envs=n_envs,
            steps_per_epoch=steps_per_epoch,
            eval_episodes_per_epoch=eval_eps,
            lr_init=1.5e-4,
            ent_coef=0.01,
            lr_schedule="cosine",
            seed=seed,
            device=device,
        )
    elif method == "M4":
        rew_cfg.alpha_sense = 0.25
        ppo_cfg = PPOConfig(
            arch="active_hybrid",
            use_belief_filter=True,
            use_asymmetric_critic=True,
            use_aux_fault_head=True,
            aux_fault_coef=0.25,
            active_sensing=True,
            gru_hidden_size=256,
            seq_len=16,
            n_envs=n_envs,
            steps_per_epoch=steps_per_epoch,
            eval_episodes_per_epoch=eval_eps,
            lr_init=2.5e-4,
            lr_schedule="cosine",
            seed=seed,
            device=device,
        )
    else:
        raise ValueError(f"Unknown method: {method}. Valid: {ALL_METHODS}")

    if lr_init_override is not None:
        ppo_cfg.lr_init = float(lr_init_override)
    if no_aux:
        ppo_cfg.use_aux_fault_head = False
    if no_asym:
        ppo_cfg.use_asymmetric_critic = False
    return ppo_cfg, rew_cfg, n_epochs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train sensing-fault-aware MEDA DRL methods (B1, M1, M2, M3, M4)."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(ALL_METHODS),
        choices=list(ALL_METHODS),
        help="Subset of methods to train (default: all five).",
    )
    parser.add_argument("--preset", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--steps-per-epoch", type=int, default=None, help="Override steps per epoch.")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Override eval episodes per epoch.")
    parser.add_argument("--lr-init", type=float, default=None, help="Override initial PPO learning rate.")
    parser.add_argument("--chip-size", type=int, default=30)
    parser.add_argument("--fault-rate", type=float, default=0.10)
    parser.add_argument("--inherent-defect-rate", type=float, default=0.03)
    parser.add_argument("--transition-mode", type=str, default="linear", choices=["linear", "threshold", "mixed"])
    parser.add_argument("--transition-threshold", type=float, default=0.65)
    parser.add_argument("--no-aux", action="store_true", help="Disable auxiliary fault-mask head (ablation).")
    parser.add_argument("--no-asym", action="store_true", help="Disable asymmetric critic (ablation).")
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default="outputs/colab_transfer/checkpoints/meda_30x30_fault10.pt",
        help="Optional pretrained CNN or recurrent checkpoint for transfer warm-start.",
    )
    parser.add_argument("--from-scratch", action="store_true", help="Disable transfer warm-start.")
    parser.add_argument("--save-tag", type=str, default="", help="Optional suffix/prefix tag for saved artifacts.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default="outputs/sensing_study")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    init_cnn: MEDACnnPolicy | None = None
    init_pretrained: AnyPolicy | None = None
    if not args.from_scratch and args.init_checkpoint and Path(args.init_checkpoint).exists():
        loaded, _ = load_checkpoint(args.init_checkpoint, device="cpu")
        if isinstance(loaded, MEDACnnPolicy):
            init_cnn = loaded
            print(f"Using CNN transfer warm-start from: {args.init_checkpoint}")
        elif isinstance(loaded, MEDARecurrentPolicy):
            init_pretrained = loaded
            print(f"Using recurrent transfer warm-start from: {args.init_checkpoint}")

    biochip_cfg = BiochipConfig(width=args.chip_size, height=args.chip_size)
    deg_cfg = DegradationConfig(
        fault_rate=args.fault_rate,
        inherent_defect_rate=args.inherent_defect_rate,
        ensure_reachable=True,
        transition_mode=args.transition_mode,
        transition_threshold=args.transition_threshold,
    )

    histories: Dict[str, TrainingHistory] = {}
    summary: Dict[str, Dict] = {}

    for method in args.methods:
        ppo_cfg, rew_cfg, n_epochs = build_method_ppo_cfg(
            method,
            args.preset,
            args.seed,
            args.device,
            epochs_override=args.epochs,
            steps_per_epoch_override=args.steps_per_epoch,
            eval_episodes_override=args.eval_episodes,
            lr_init_override=args.lr_init,
            no_aux=args.no_aux,
            no_asym=args.no_asym,
        )
        print(f"\n================ Training {method} ({ppo_cfg.arch}, {n_epochs} epochs, {args.transition_mode}) ================")

        def _sampler(rng, _active=ppo_cfg.active_sensing):
            return sample_domain_randomized_fault_config(rng, active_sensing=_active)

        method_eval_cfg = make_fault_preset(
            "09_unified_moderate",
            selective_sensing_mode="active" if ppo_cfg.active_sensing else "full",
        )
        policy, hist = train_sensing_aware_ppo(
            biochip_cfg=biochip_cfg,
            degradation_cfg=deg_cfg,
            reward_cfg=rew_cfg,
            ppo_cfg=ppo_cfg,
            n_epochs=n_epochs,
            fault_sampler=_sampler,
            eval_sensing_cfg=method_eval_cfg,
            init_from_cnn=init_cnn,
            pretrained_policy=init_pretrained,
            verbose=True,
        )
        tag = f"_{args.save_tag}" if args.save_tag else ""
        ckpt_path = ckpt_dir / f"{method.lower()}_meda_{args.chip_size}x{args.chip_size}{tag}.pt"
        save_checkpoint(
            policy,
            ckpt_path,
            metadata={
                "method": method,
                "chip_size": args.chip_size,
                "fault_rate": args.fault_rate,
                "transition_mode": args.transition_mode,
                "transition_threshold": args.transition_threshold,
                "use_belief_filter": ppo_cfg.use_belief_filter,
                "use_asymmetric_critic": ppo_cfg.use_asymmetric_critic,
                "use_aux_fault_head": ppo_cfg.use_aux_fault_head,
                "active_sensing": ppo_cfg.active_sensing,
                "preset": args.preset,
                "seed": args.seed,
            },
        )
        histories[method] = hist
        summary[method] = hist.to_dict()
        print(f"Saved {method} checkpoint to {ckpt_path}")

    with open(out_dir / "training_histories.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_sensing_training_curves(
        summary,
        out_dir / "sensing_training_curves.png",
        title=f"Sensing-Fault-Aware DRL Training ({args.chip_size}x{args.chip_size}, Unified Moderate Eval)",
    )
    print(f"\nTraining complete. Artifacts written to {out_dir}")


if __name__ == "__main__":
    main()
