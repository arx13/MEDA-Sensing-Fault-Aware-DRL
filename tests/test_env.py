"""Unit tests for MEDARoutingEnv and VecMEDAEnv."""

import numpy as np

from drl_meda.action_space import Action
from drl_meda.config import BiochipConfig, DegradationConfig, RewardConfig
from drl_meda.env import MEDARoutingEnv, VecMEDAEnv


def test_env_step_reward_and_boundary_penalty() -> None:
    b_cfg = BiochipConfig(width=12, height=12, droplet_sizes=(2,), k_max_alpha=1.5)
    d_cfg = DegradationConfig(fault_rate=0.0)
    r_cfg = RewardConfig(alpha_dis=1.0, alpha_ter=10.0, alpha_act=1.0)
    env = MEDARoutingEnv(b_cfg, d_cfg, r_cfg, unified_obs_size=(30, 30), seed=42)

    obs, info = env.reset(
        options={
            "droplet_start": (0, 0, 1, 1),
            "droplet_goal": (2, 2, 3, 3),
            "hazard_bounds": (0, 0, 11, 11),
            "k_max": 10,
        }
    )
    assert obs.shape == (30, 30, 3)
    assert info["distance"] == 4

    # Invalid move West off hazard bounds -> stays in place, negative penalty
    obs, rew, term, trunc, info = env.step(Action.W)
    assert not info["valid_action"]
    assert rew == -1.0
    assert info["droplet"] == (0, 0, 1, 1)
    assert not term and not trunc

    # Valid NE move by (1, 1) -> distance drops from 4 to 2 (+2)
    obs, rew, term, trunc, info = env.step(Action.NE)
    assert info["valid_action"]
    assert info["droplet"] == (1, 1, 2, 2)
    assert rew == 2.0
    assert not term

    # Reach goal with another NE move -> +2 distance + 10 terminal = 12
    obs, rew, term, trunc, info = env.step(Action.NE)
    assert term and not trunc
    assert info["is_success"]
    assert rew == 12.0


def test_env_truncation_no_terminal_penalty() -> None:
    b_cfg = BiochipConfig(width=10, height=10, droplet_sizes=(2,))
    env = MEDARoutingEnv(b_cfg, DegradationConfig(), RewardConfig(), unified_obs_size=None, seed=0)
    env.reset(
        options={
            "droplet_start": (2, 2, 3, 3),
            "droplet_goal": (7, 7, 8, 8),
            "hazard_bounds": (0, 0, 9, 9),
            "k_max": 2,
        }
    )
    _, _, term1, trunc1, _ = env.step(Action.W)
    assert not term1 and not trunc1
    _, rew2, term2, trunc2, _ = env.step(Action.W)
    assert not term2 and trunc2
    assert rew2 == -1.0  # Only invalid action penalty, no timeout penalty (Sec. III-D)


def test_vec_env_preserves_terminal_observation() -> None:
    vec = VecMEDAEnv(
        n_envs=4,
        biochip_cfg=BiochipConfig(width=12, height=12, droplet_sizes=(2,), k_max_alpha=1.0),
        degradation_cfg=DegradationConfig(),
        reward_cfg=RewardConfig(),
        unified_obs_size=(30, 30),
        seed=1,
    )
    obs = vec.reset()
    assert obs.shape == (4, 30, 30, 3)
    saw_terminal = False
    for _ in range(40):
        obs, rew, term, trunc, infos = vec.step(np.zeros(4, dtype=np.int64))
        for i in range(4):
            if term[i] or trunc[i]:
                assert "terminal_observation" in infos[i]
                saw_terminal = True
    assert saw_terminal
