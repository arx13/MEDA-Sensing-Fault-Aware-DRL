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
    transition_mode: Literal["linear", "power", "threshold", "mixed"] = "linear"
    transition_power: float = 1.0
    transition_threshold: float = 0.0
    sensing_wear_weight: float = 0.0  # Equivalent actuation count per sensing cycle (Liang et al. TCAD 2020)


@dataclass
class SensingFaultConfig:
    """Unified 4-layer sensing-fault model for MEDA biochips (Layers 1-4 + control coupling)."""

    enabled: bool = False

    # Layer 1: Fluidic & Surface-Interface Anomalies
    biofouling_rate: float = 0.0  # Per-traversal probability of persistent residue (Y=1)
    static_biofouling_rate: float = 0.0  # Initial fraction of fouled MCs at episode start
    hysteresis_prob: float = 0.0  # Trailing ghost Y=1 on recently vacated MCs
    hysteresis_decay: float = 0.5  # Per-cycle persistence of trailing ghost
    satellite_prob: float = 0.0  # Per-step probability of 1-2 stray satellite pixels near droplet
    boundary_jitter_prob: float = 0.0  # Perimeter MC flicker probability (partial coverage)

    # Layer 2: Analog MC Capacitive Sensing & HMU Circuit Faults
    y_stuck_at_0_rate: float = 0.0  # Permanent blind droplet sensors (open circuit)
    y_stuck_at_1_rate: float = 0.0  # Permanent phantom droplet sensors (short circuit)
    y_fn_prob: float = 0.0  # Transient per-MC false-negative probability
    y_fp_prob: float = 0.0  # Transient per-MC false-positive probability
    h_noise_std: float = 0.0  # Additive Gaussian readout noise on normalized health D in [0, 1]
    h_gain_std: float = 0.0  # Per-MC multiplicative HMU gain spread alpha ~ N(1, h_gain_std)
    h_bias_mean: float = 0.0  # Systematic HMU bias (>0 = dangerous false-healthy bias)
    h_bias_std: float = 0.0  # Per-MC HMU threshold offset spread
    h_stuck_high_rate: float = 0.0  # Health sensors permanently stuck at max health (2^b - 1)
    h_stuck_low_rate: float = 0.0  # Health sensors permanently stuck at 0 (false-dead)
    h_override_bits: int | None = None  # Optional coarser HMU bit-width (e.g., 3 or 4 bits)

    # Layer 3: Digital Readout Network (Scan-Chain / Daisy-Chain & IJTAG)
    scan_chain_layout: Literal["row_serpentine", "row_major"] = "row_serpentine"
    scan_stuck_fault_prob: float = 0.0  # Probability an episode contains a downstream stuck-at chain fault
    scan_stuck_max_len: int = 12  # Max downstream MCs corrupted before next SIB segment boundary
    scan_shift_prob: float = 0.0  # Per-step probability of 1-MC shift/delay error along scan chain
    h_bit_flip_prob: float = 0.0  # Per-bit flip probability in b-bit health words (incl. MSB flips)
    ijtag_blackout_tiles: int = 0  # Number of k x k IJTAG sub-chain tiles locked out (stale/zero)
    ijtag_tile_size: int = 6

    # Layer 4: System Latency, Selective Sensing & Adversarial Spoofing
    readout_delay: int = 0  # Observation lag d in control cycles (0 = synchronous)
    adversarial_spoof_clusters: int = 0  # Hide up to N dead fault clusters as healthy (H = max)
    selective_sensing_mode: Literal["full", "roi", "active"] = "full"
    selective_roi_margin: int = 3  # Margin (MCs) around estimated droplet for local ROI scan
    sensing_wear_weight: float = 0.0  # Equivalent actuation fraction per sensed MC (Liang 2020)

    # Control-Plane Localization & Coupling
    localizer_mode: Literal["template_match", "naive_bbox", "oracle"] = "template_match"
    control_plane_coupling: bool = True  # Algorithm 1 & termination use estimated delta_hat
    confirm_goal_steps: int = 1  # Consecutive cycles delta_hat == goal required to declare arrival
    require_goal_sense_confirmation: bool = True  # Never terminate on SKIP without scanning goal MCs
    h_fault_err_threshold: float = 0.15  # |H_tilde/2^b - D_true| threshold for ground-truth fault mask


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
    alpha_sense: float = 0.0  # Sensing wear penalty weight for active selective sensing (M4)
    alpha_false_term: float = 10.0  # Penalty when controller falsely terminates away from physical goal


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
    lr_schedule: Literal["threshold", "cosine", "linear"] = "threshold"
    eval_episodes_per_epoch: int = 200  # Paper evaluates 500; configurable for speed vs exactness
    eval_deterministic: bool = False  # Matches Stable-Baselines PPO2 default predict behavior
    seed: int = 42
    device: str = "auto"
    # Sensing-fault-aware DRL extensions (B1, M1-M4)
    arch: Literal["cnn", "gru", "hybrid", "active_hybrid"] = "cnn"
    gru_hidden_size: int = 256
    seq_len: int = 16
    use_belief_filter: bool = False
    use_asymmetric_critic: bool = False
    use_aux_fault_head: bool = False
    aux_fault_coef: float = 0.2
    active_sensing: bool = False


@dataclass
class ExperimentConfig:
    """Top-level configuration bundle."""

    biochip: BiochipConfig = field(default_factory=BiochipConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sensing: SensingFaultConfig = field(default_factory=SensingFaultConfig)
