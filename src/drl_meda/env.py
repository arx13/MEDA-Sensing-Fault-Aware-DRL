"""Gymnasium environment and fast vectorized wrapper for MEDA droplet routing."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from drl_meda.action_space import (
    Action,
    Box,
    build_actuation_pattern,
    compute_step_distance,
)
from drl_meda.config import BiochipConfig, DegradationConfig, RewardConfig
from drl_meda.degradation import (
    BiochipHealthState,
    create_health_state,
    inject_fault_clusters,
    inject_inherent_defects,
    sample_stochastic_displacement,
)
from drl_meda.observation import build_observation, resize_observation_area


class MEDARoutingEnv(gym.Env):
    """Single-droplet adaptive routing environment on MEDA / DMFB biochips (Sec. III)."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        biochip_cfg: BiochipConfig | None = None,
        degradation_cfg: DegradationConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        unified_obs_size: Tuple[int, int] | None = (30, 30),
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.biochip_cfg = biochip_cfg or BiochipConfig()
        self.degradation_cfg = degradation_cfg or DegradationConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.unified_obs_size = unified_obs_size
        self._rng = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(len(Action))
        obs_h, obs_w = (
            unified_obs_size
            if unified_obs_size is not None
            else (self.biochip_cfg.height, self.biochip_cfg.width)
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_h, obs_w, 3),
            dtype=np.float32,
        )

        # Episode state
        self.health_state: BiochipHealthState = create_health_state(
            self.biochip_cfg.width, self.biochip_cfg.height, self.degradation_cfg, self._rng
        )
        self.hazard_bounds: Box = Box(0, 0, self.biochip_cfg.width - 1, self.biochip_cfg.height - 1)
        self.droplet_start: Box = Box(0, 0, 1, 1)
        self.droplet: Box = Box(0, 0, 1, 1)
        self.goal: Box = Box(0, 0, 1, 1)
        self.cycle: int = 0
        self.k_max: int = int(self.biochip_cfg.k_max_alpha * (self.biochip_cfg.width + self.biochip_cfg.height))
        self.episode_return: float = 0.0

        self._valid_droplet_shapes = self._build_valid_shapes()

    def _build_valid_shapes(self) -> List[Tuple[int, int]]:
        if self.biochip_cfg.allow_unit_droplet and self.biochip_cfg.droplet_sizes == (1,):
            return [(1, 1)]
        shapes: List[Tuple[int, int]] = []
        for w in self.biochip_cfg.droplet_sizes:
            for h in self.biochip_cfg.droplet_sizes:
                ratio = w / float(h)
                if self.biochip_cfg.aspect_ratio_min <= ratio <= self.biochip_cfg.aspect_ratio_max:
                    if w <= self.biochip_cfg.width - 2 and h <= self.biochip_cfg.height - 2:
                        shapes.append((w, h))
        if not shapes:
            shapes.append((1, 1) if self.biochip_cfg.allow_unit_droplet else (2, 2))
        return shapes

    def _sample_hazard_bounds(self, drop_w: int, drop_h: int) -> Box:
        W, H = self.biochip_cfg.width, self.biochip_cfg.height
        if not self.biochip_cfg.sample_hazard_zone:
            return Box(0, 0, W - 1, H - 1)

        min_w = min(W, max(drop_w + 6, int(round(W * self.biochip_cfg.min_hazard_fraction))))
        min_h = min(H, max(drop_h + 6, int(round(H * self.biochip_cfg.min_hazard_fraction))))
        w_h = int(self._rng.integers(min_w, W + 1))
        h_h = int(self._rng.integers(min_h, H + 1))
        x_ah = int(self._rng.integers(0, W - w_h + 1))
        y_ah = int(self._rng.integers(0, H - h_h + 1))
        return Box(x_ah, y_ah, x_ah + w_h - 1, y_ah + h_h - 1)

    def _sample_droplet_anchor(self, bounds: Box, drop_w: int, drop_h: int, on_edge: bool) -> Tuple[int, int]:
        x_lo = bounds.xa
        x_hi = bounds.xb - drop_w + 1
        y_lo = bounds.ya
        y_hi = bounds.yb - drop_h + 1

        if not on_edge and (x_hi - x_lo >= 4) and (y_hi - y_lo >= 4):
            # Stratified interior distribution matching U{2, W-w-1} (Sec. IV-A)
            ix_lo = x_lo + 2
            ix_hi = x_hi - 1
            iy_lo = y_lo + 2
            iy_hi = y_hi - 1
            if ix_lo <= ix_hi and iy_lo <= iy_hi:
                return int(self._rng.integers(ix_lo, ix_hi + 1)), int(self._rng.integers(iy_lo, iy_hi + 1))

        if on_edge:
            side = int(self._rng.integers(0, 4))
            if side == 0:  # West edge
                return x_lo, int(self._rng.integers(y_lo, y_hi + 1))
            if side == 1:  # East edge
                return x_hi, int(self._rng.integers(y_lo, y_hi + 1))
            if side == 2:  # South edge
                return int(self._rng.integers(x_lo, x_hi + 1)), y_lo
            return int(self._rng.integers(x_lo, x_hi + 1)), y_hi

        return int(self._rng.integers(x_lo, x_hi + 1)), int(self._rng.integers(y_lo, y_hi + 1))

    def _get_obs(self) -> np.ndarray:
        h_mat = self.health_state.quantized_health_matrix(self.degradation_cfg.health_bits)
        obs = build_observation(
            health_matrix=h_mat,
            health_bits=self.degradation_cfg.health_bits,
            droplet=self.droplet,
            goal=self.goal,
            hazard_bounds=self.hazard_bounds,
        )
        if self.unified_obs_size is not None:
            obs = resize_observation_area(obs, self.unified_obs_size)
        return obs

    def _get_info(self) -> Dict[str, Any]:
        return {
            "cycle": self.cycle,
            "k_max": self.k_max,
            "droplet": self.droplet.as_tuple(),
            "goal": self.goal.as_tuple(),
            "hazard_bounds": self.hazard_bounds.as_tuple(),
            "distance": self.droplet.manhattan_to(self.goal),
            "is_success": self.droplet == self.goal,
            "episode_return": self.episode_return,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}

        # Optional persistent health state across bioassay jobs
        if "health_state" in opts and opts["health_state"] is not None:
            self.health_state = opts["health_state"]
        elif self.biochip_cfg.reset_health_per_episode:
            self.health_state = create_health_state(
                self.biochip_cfg.width,
                self.biochip_cfg.height,
                self.degradation_cfg,
                self._rng,
            )

        if "droplet_start" in opts and "droplet_goal" in opts:
            self.droplet_start = Box(*opts["droplet_start"])
            self.goal = Box(*opts["droplet_goal"])
            drop_w, drop_h = self.droplet_start.width, self.droplet_start.height
            if "hazard_bounds" in opts and opts["hazard_bounds"] is not None:
                self.hazard_bounds = Box(*opts["hazard_bounds"])
            else:
                self.hazard_bounds = Box(0, 0, self.biochip_cfg.width - 1, self.biochip_cfg.height - 1)
        else:
            drop_w, drop_h = self._valid_droplet_shapes[int(self._rng.integers(0, len(self._valid_droplet_shapes)))]
            self.hazard_bounds = self._sample_hazard_bounds(drop_w, drop_h)
            start_on_edge = bool(self._rng.random() < self.biochip_cfg.edge_job_prob)
            goal_on_edge = bool(self._rng.random() < self.biochip_cfg.edge_job_prob)
            sx, sy = self._sample_droplet_anchor(self.hazard_bounds, drop_w, drop_h, start_on_edge)
            gx, gy = self._sample_droplet_anchor(self.hazard_bounds, drop_w, drop_h, goal_on_edge)
            for _ in range(10):
                if (gx, gy) != (sx, sy):
                    break
                gx, gy = self._sample_droplet_anchor(self.hazard_bounds, drop_w, drop_h, goal_on_edge)
            self.droplet_start = Box(sx, sy, sx + drop_w - 1, sy + drop_h - 1)
            self.goal = Box(gx, gy, gx + drop_w - 1, gy + drop_h - 1)

        self.droplet = self.droplet_start

        if "fault_mask" in opts and opts["fault_mask"] is not None:
            self.health_state.injected_fault_mask = np.asarray(opts["fault_mask"], dtype=bool).copy()
        elif "health_state" not in opts:
            inject_fault_clusters(
                self.health_state,
                fault_rate=self.degradation_cfg.fault_rate,
                cluster_size=self.degradation_cfg.fault_cluster_size,
                rng=self._rng,
                hazard_bounds=self.hazard_bounds,
                droplet_start=self.droplet_start,
                droplet_goal=self.goal,
                exclude_endpoints=self.degradation_cfg.exclude_endpoints_from_faults,
                ensure_reachable=self.degradation_cfg.ensure_reachable,
            )

        if "inherent_defect_mask" in opts and opts["inherent_defect_mask"] is not None:
            self.health_state.inherent_defect_mask = np.asarray(opts["inherent_defect_mask"], dtype=bool).copy()
        elif "health_state" not in opts:
            inject_inherent_defects(
                self.health_state,
                defect_rate=self.degradation_cfg.inherent_defect_rate,
                rng=self._rng,
                droplet_start=self.droplet_start,
                droplet_goal=self.goal,
                exclude_endpoints=self.degradation_cfg.exclude_endpoints_from_faults,
            )

        if "k_max" in opts and opts["k_max"] is not None:
            self.k_max = int(opts["k_max"])
        else:
            self.k_max = max(
                1,
                int(round(self.biochip_cfg.k_max_alpha * (self.hazard_bounds.width + self.hazard_bounds.height))),
            )

        self.cycle = 0
        self.episode_return = 0.0
        return self._get_obs(), self._get_info()

    def step(self, action: int | Action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        dx, dy = compute_step_distance(
            self.droplet,
            self.goal,
            action,
            allow_unit_step=self.biochip_cfg.allow_unit_droplet or (self.droplet.width == 1 or self.droplet.height == 1),
        )
        proposed = self.droplet.shift(dx, dy)
        is_valid = self.hazard_bounds.contains(proposed)

        d_before = self.droplet.manhattan_to(self.goal)
        r_act = 0.0
        if not is_valid:
            r_act = -1.0
            actual_dx, actual_dy = 0, 0
        else:
            u = build_actuation_pattern(
                self.biochip_cfg.width,
                self.biochip_cfg.height,
                self.droplet,
                dx,
                dy,
            )
            self.health_state.update_actuations(u)
            actual_dx, actual_dy = sample_stochastic_displacement(
                self.droplet,
                dx,
                dy,
                self.health_state.true_health,
                self.degradation_cfg,
                self._rng,
            )
            self.droplet = self.droplet.shift(actual_dx, actual_dy)

        d_after = self.droplet.manhattan_to(self.goal)
        r_dis = float(d_before - d_after)
        reached = self.droplet == self.goal
        r_ter = 1.0 if reached else 0.0

        reward = (
            self.reward_cfg.alpha_dis * r_dis
            + self.reward_cfg.alpha_ter * r_ter
            + self.reward_cfg.alpha_act * r_act
        )
        self.cycle += 1
        self.episode_return += reward

        terminated = bool(reached)
        truncated = bool((not terminated) and (self.cycle >= self.k_max))

        info = self._get_info()
        info["valid_action"] = is_valid
        info["intended_delta"] = (dx, dy)
        info["actual_delta"] = (actual_dx, actual_dy)
        info["r_dis"] = r_dis
        info["r_ter"] = r_ter
        info["r_act"] = r_act

        return self._get_obs(), float(reward), terminated, truncated, info


class VecMEDAEnv:
    """Fast synchronous vectorized environment over N_actor MEDARoutingEnv instances."""

    def __init__(
        self,
        n_envs: int,
        biochip_cfg: BiochipConfig,
        degradation_cfg: DegradationConfig,
        reward_cfg: RewardConfig,
        unified_obs_size: Tuple[int, int] | None = (30, 30),
        seed: int = 42,
    ) -> None:
        self.n_envs = n_envs
        self.envs = [
            MEDARoutingEnv(
                biochip_cfg=biochip_cfg,
                degradation_cfg=degradation_cfg,
                reward_cfg=reward_cfg,
                unified_obs_size=unified_obs_size,
                seed=seed + i * 1009,
            )
            for i in range(n_envs)
        ]
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space

    def reset(self) -> np.ndarray:
        obs_list = []
        for env in self.envs:
            obs, _ = env.reset()
            obs_list.append(obs)
        return np.stack(obs_list, axis=0)

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        obs_list: List[np.ndarray] = []
        rewards = np.zeros(self.n_envs, dtype=np.float32)
        terminateds = np.zeros(self.n_envs, dtype=bool)
        truncateds = np.zeros(self.n_envs, dtype=bool)
        infos: List[Dict[str, Any]] = []

        for idx, env in enumerate(self.envs):
            obs, rew, term, trunc, info = env.step(int(actions[idx]))
            rewards[idx] = rew
            terminateds[idx] = term
            truncateds[idx] = trunc
            if term or trunc:
                info["terminal_observation"] = obs
                obs, _ = env.reset()
            obs_list.append(obs)
            infos.append(info)

        return np.stack(obs_list, axis=0), rewards, terminateds, truncateds, infos
