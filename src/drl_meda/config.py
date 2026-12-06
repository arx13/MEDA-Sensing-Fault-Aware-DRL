"""Configuration dataclasses for the DRL-MEDA framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple


@dataclass
class DegradationConfig:
    """Parameters for MC aging degradation and fault injection (Eq. 1, Sec. V-A/V-B/VI-C)."""

    tau_min: float = 0.5
    tau_max: float = 0.7
    c_min: float = 500.0
    c_max: float = 800.0
    health_bits: int = 8  # b in Eq. (1): H_ij = floor(2^b * D_ij) clamped to [0, 2^b - 1]
    fault_rate: float = 0.0  # Fraction of MCs covered by injected dead 2x2 clusters (e.g., 0.10, 0.20)
    fault_cluster_size: Tuple[int, int] = (2, 2)  # (width, height) of injected fault clusters (Sec. V-B)
    inherent_defect_rate: float = 0.0  # Unobservable defects (Sec. VI-C, e.g., 0.05 on PCB DMFB)
    inherent_defect_health: float = 0.0  # Residual health of an inherent defect MC (0.0 = dead)
    exclude_endpoints_from_faults: bool = True  # Keep start & goal MCs free of dead clusters
    ensure_reachable: bool = True  # Verify path exists under fault injection
    transition_mode: Literal["linear", "power", "threshold"] = "linear"
    transition_power: float = 1.0
    transition_threshold: float = 0.0


@dataclass
class BiochipConfig:
    """Geometry and task sampling settings for a MEDA / DMFB biochip (Sec. III-A, IV-A)."""

    width: int = 30
    height: int = 30
    droplet_sizes: Tuple[int, ...] = (2, 3, 4, 5, 6)
    aspect_ratio_min: float = 0.8
    aspect_ratio_max: float = 1.25
    edge_job_prob: float = 0.30  # 20%-40% edge-adjacent routing jobs (Sec. IV-A)
    sample_hazard_zone: bool = False  # Sample sub-chip hazard zone during training
    min_hazard_fraction: float = 0.5
    k_max_alpha: float = 1.5  # alpha in [1, 2] for k_max = alpha * (W_h + H_h) (Sec. IV-B)
    allow_unit_droplet: bool = False  # Enables 1x1 droplets (e.g. 9x12 PCB DMFB in Sec. VI)
    reset_health_per_episode: bool = True  # True for single-job training; False for multi-job bioassays


@dataclass
class RewardConfig:
    """Reward weights (Sec. III-D): r = alpha_dis * r_dis + alpha_ter * r_ter + alpha_act * r_act."""

    alpha_dis: float = 1.0
    alpha_ter: float = 10.0
    alpha_act: float = 1.0  # Multiplies r_act = -1 on invalid boundary-exiting action


@dataclass
class PPOConfig:
    """PPO2 training and dynamic learning rate scheduler settings (Sec. IV-B, V-B)."""

    unified_obs_size: Tuple[int, int] | None = (30, 30)  # None = native (H, W, 3); (30, 30) = resized for TL
    n_envs: int = 8
    steps_per_epoch: int = 2 ** 14  # 16,384 total steps per epoch (Sec. V-B)
    rollout_steps: int = 128  # Steps per actor per PPO update (128 * 8 = 1024 transitions/update)
    ppo_epochs: int = 4
    minibatch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    max_grad_norm: float = 0.5
    shared_backbone: bool = False
    # Dynamic learning rate scheduler (Sec. IV-B)
    lr_init: float = 3.5e-4
    lr_min: float = 1.0e-6
    lr_decay: float = 0.7
    lr_success_threshold: float = 0.99
    eval_episodes_per_epoch: int = 200  # Paper evaluates 500; configurable for speed vs exactness
    eval_deterministic: bool = False  # Matches Stable-Baselines PPO2 default predict behavior
    seed: int = 42
    device: str = "auto"


@dataclass
class ExperimentConfig:
    """Top-level configuration bundle."""

    biochip: BiochipConfig = field(default_factory=BiochipConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
