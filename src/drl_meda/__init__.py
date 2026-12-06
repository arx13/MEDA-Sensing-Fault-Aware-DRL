"""Package exports and CLI entrypoints for DRL-MEDA."""

from drl_meda.action_space import Action, Box, build_actuation_pattern, compute_step_distance
from drl_meda.baselines import DRLRoutingPolicy, FormalMDPPolicy, HealthAgnosticShortestPathPolicy
from drl_meda.config import BiochipConfig, DegradationConfig, ExperimentConfig, PPOConfig, RewardConfig
from drl_meda.env import MEDARoutingEnv, VecMEDAEnv
from drl_meda.model import MEDACnnPolicy
from drl_meda.ppo import load_checkpoint, run_transfer_learning_pipeline, save_checkpoint, train_ppo

__all__ = [
    "Action",
    "BiochipConfig",
    "Box",
    "DRLRoutingPolicy",
    "DegradationConfig",
    "ExperimentConfig",
    "FormalMDPPolicy",
    "HealthAgnosticShortestPathPolicy",
    "MEDACnnPolicy",
    "MEDARoutingEnv",
    "PPOConfig",
    "RewardConfig",
    "VecMEDAEnv",
    "build_actuation_pattern",
    "compute_step_distance",
    "load_checkpoint",
    "run_transfer_learning_pipeline",
    "save_checkpoint",
    "train_ppo",
]
