"""Package exports and CLI entrypoints for DRL-MEDA."""

from drl_meda.action_space import Action, Box, build_actuation_pattern, compute_step_distance
from drl_meda.baselines import (
    DRLRoutingPolicy,
    FormalMDPPolicy,
    HealthAgnosticShortestPathPolicy,
    SensingAwareDRLPolicy,
)
from drl_meda.belief_filter import MEDABeliefFilter
from drl_meda.circuit_calibration import (
    CMOSCircuitParams,
    calibrate_liang_2020_sensing_wear,
    circuit_corner_presets,
    derive_sensing_fault_config_from_circuit,
    estimate_policy_macs,
    profile_deployment_footprint,
)
from drl_meda.config import (
    BiochipConfig,
    DegradationConfig,
    ExperimentConfig,
    PPOConfig,
    RewardConfig,
    SensingFaultConfig,
)
from drl_meda.env import MEDARoutingEnv, VecMEDAEnv
from drl_meda.model import MEDACnnPolicy, MEDARecurrentPolicy
from drl_meda.ppo import (
    evaluate_sensing_aware_policy,
    load_checkpoint,
    run_transfer_learning_pipeline,
    save_checkpoint,
    train_ppo,
    train_sensing_aware_ppo,
)
from drl_meda.sensing_faults import (
    BENCHMARK_SCENARIO_NAMES,
    SenseMode,
    SensingChannel,
    SensingReadout,
    make_fault_preset,
    sample_domain_randomized_fault_config,
)

__all__ = [
    "Action",
    "BENCHMARK_SCENARIO_NAMES",
    "BiochipConfig",
    "Box",
    "CMOSCircuitParams",
    "DRLRoutingPolicy",
    "DegradationConfig",
    "ExperimentConfig",
    "FormalMDPPolicy",
    "HealthAgnosticShortestPathPolicy",
    "MEDABeliefFilter",
    "MEDACnnPolicy",
    "MEDARecurrentPolicy",
    "MEDARoutingEnv",
    "PPOConfig",
    "RewardConfig",
    "SenseMode",
    "SensingAwareDRLPolicy",
    "SensingChannel",
    "SensingFaultConfig",
    "SensingReadout",
    "VecMEDAEnv",
    "build_actuation_pattern",
    "calibrate_liang_2020_sensing_wear",
    "circuit_corner_presets",
    "compute_step_distance",
    "derive_sensing_fault_config_from_circuit",
    "estimate_policy_macs",
    "evaluate_sensing_aware_policy",
    "load_checkpoint",
    "make_fault_preset",
    "profile_deployment_footprint",
    "run_transfer_learning_pipeline",
    "sample_domain_randomized_fault_config",
    "save_checkpoint",
    "train_ppo",
    "train_sensing_aware_ppo",
]
