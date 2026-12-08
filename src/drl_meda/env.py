"""Gymnasium environment and fast vectorized wrapper for MEDA droplet routing."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from drl_meda.action_space import (
    Action,
    Box,
    build_actuation_pattern,
    compute_step_distance,
)
from drl_meda.belief_filter import MEDABeliefFilter
from drl_meda.config import BiochipConfig, DegradationConfig, RewardConfig, SensingFaultConfig
from drl_meda.degradation import (
    BiochipHealthState,
    create_health_state,
    inject_fault_clusters,
    inject_inherent_defects,
    sample_actuation_overlap_displacement,
    sample_stochastic_displacement,
)
from drl_meda.observation import (
    build_observation,
    build_privileged_observation,
    downsample_fault_targets,
    resize_observation_area,
    resize_observation_mixed,
)
from drl_meda.sensing_faults import (
    SenseMode,
    SensingChannel,
    SensingReadout,
    make_sense_mask,
)


class MEDARoutingEnv(gym.Env):
    """Single-droplet adaptive routing environment on MEDA / DMFB biochips (Sec. III + Sensing Faults)."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        biochip_cfg: BiochipConfig | None = None,
        degradation_cfg: DegradationConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        unified_obs_size: Tuple[int, int] | None = (30, 30),
        seed: int | None = None,
        sensing_fault_cfg: SensingFaultConfig | None = None,
        fault_sampler: Callable[[np.random.Generator], SensingFaultConfig] | None = None,
        use_belief_filter: bool = False,
        active_sensing: bool = False,
        return_privileged_obs: bool = False,
        aux_target_size: Tuple[int, int] = (10, 10),
        always_emit_readout: bool = False,
    ) -> None:
        super().__init__()
        self.biochip_cfg = biochip_cfg or BiochipConfig()
        self.degradation_cfg = replace(degradation_cfg) if degradation_cfg is not None else DegradationConfig()
        self._base_transition_mode: str = self.degradation_cfg.transition_mode
        self.reward_cfg = reward_cfg or RewardConfig()
        self.unified_obs_size = unified_obs_size
        self._rng = np.random.default_rng(seed)

        self.sensing_fault_cfg = sensing_fault_cfg or SensingFaultConfig(enabled=False)
        self.fault_sampler = fault_sampler
        self.use_belief_filter = use_belief_filter
        self.active_sensing = active_sensing
        self.return_privileged_obs = return_privileged_obs
        self.aux_target_size = aux_target_size
        self.always_emit_readout = always_emit_readout

        if self.active_sensing:
            self.action_space = spaces.MultiDiscrete([len(Action), len(SenseMode)])
        else:
            self.action_space = spaces.Discrete(len(Action))

        obs_h, obs_w = (
            unified_obs_size
            if unified_obs_size is not None
            else (self.biochip_cfg.height, self.biochip_cfg.width)
        )
        obs_c = 6 if self.use_belief_filter else 3
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_h, obs_w, obs_c),
            dtype=np.float32,
        )
        self.privileged_obs_shape: Tuple[int, int, int] = (obs_h, obs_w, 6)

        # Episode state
        self.health_state: BiochipHealthState = create_health_state(
            self.biochip_cfg.width, self.biochip_cfg.height, self.degradation_cfg, self._rng
        )
        self.hazard_bounds: Box = Box(0, 0, self.biochip_cfg.width - 1, self.biochip_cfg.height - 1)
        self.droplet_start: Box = Box(0, 0, 1, 1)
        self.droplet: Box = Box(0, 0, 1, 1)
        self.estimated_droplet: Box = Box(0, 0, 1, 1)
        self.goal: Box = Box(0, 0, 1, 1)
        self.cycle: int = 0
        self.k_max: int = int(self.biochip_cfg.k_max_alpha * (self.biochip_cfg.width + self.biochip_cfg.height))
        self.episode_return: float = 0.0

        # Sensing & belief modules
        self.active_sensing_cfg: SensingFaultConfig = self.sensing_fault_cfg
        self.sensing_channel: SensingChannel = SensingChannel(self.active_sensing_cfg)
        self.belief_filter: Optional[MEDABeliefFilter] = (
            MEDABeliefFilter(self.biochip_cfg.height, self.biochip_cfg.width, self.degradation_cfg)
            if self.use_belief_filter
            else None
        )
        self.last_readout: Optional[SensingReadout] = None
        self._goal_confirm_count: int = 0
        self._total_sense_frac: float = 0.0
        self._total_loc_err: int = 0
        self._false_termination: bool = False
        self._ctrl_terminated: bool = False
        self._missed_termination_steps: int = 0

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

    def _sensing_active(self) -> bool:
        return bool(
            self.active_sensing_cfg.enabled
            or self.use_belief_filter
            or self.active_sensing
            or self.always_emit_readout
        )

    def _effective_sensing_wear_weight(self) -> float:
        return max(
            float(self.degradation_cfg.sensing_wear_weight),
            float(self.active_sensing_cfg.sensing_wear_weight),
        )

    def _get_obs(self) -> np.ndarray:
        if self.use_belief_filter and self.belief_filter is not None:
            obs = self.belief_filter.build_observation(self.goal, self.hazard_bounds)
        elif self.active_sensing_cfg.enabled and self.last_readout is not None:
            obs = build_observation(
                health_matrix=self.last_readout.h_tilde,
                health_bits=self.last_readout.health_bits,
                droplet=self.estimated_droplet,
                goal=self.goal,
                hazard_bounds=self.hazard_bounds,
                sensor_matrix=self.last_readout.y_tilde,
            )
        else:
            h_mat = self.health_state.quantized_health_matrix(self.degradation_cfg.health_bits)
            obs = build_observation(
                health_matrix=h_mat,
                health_bits=self.degradation_cfg.health_bits,
                droplet=self.droplet,
                goal=self.goal,
                hazard_bounds=self.hazard_bounds,
            )
        if self.unified_obs_size is not None:
            if self.use_belief_filter:
                obs = resize_observation_mixed(obs, self.unified_obs_size, max_pool_channels=(1, 4, 5))
            else:
                obs = resize_observation_area(obs, self.unified_obs_size)
        return obs

    def _get_privileged_obs(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.last_readout is not None:
            h_f = self.last_readout.true_h_fault_mask
            y_f = self.last_readout.true_y_fault_mask
        else:
            H, W = self.biochip_cfg.height, self.biochip_cfg.width
            h_f = np.zeros((H, W), dtype=bool)
            y_f = np.zeros((H, W), dtype=bool)
        priv = build_privileged_observation(
            health_state=self.health_state,
            true_droplet=self.droplet,
            goal=self.goal,
            hazard_bounds=self.hazard_bounds,
            true_h_fault_mask=h_f,
            true_y_fault_mask=y_f,
        )
        if self.unified_obs_size is not None:
            priv = resize_observation_mixed(priv, self.unified_obs_size, max_pool_channels=(3, 4, 5))
        aux = downsample_fault_targets(h_f, y_f, target_size=self.aux_target_size)
        return priv, aux

    def _get_info(self) -> Dict[str, Any]:
        use_coupling = bool(self.active_sensing_cfg.enabled and self.active_sensing_cfg.control_plane_coupling)
        is_succ = (
            bool(self._ctrl_terminated and (self.droplet == self.goal) and (not self._false_termination))
            if use_coupling
            else bool((self.droplet == self.goal) and (not self._false_termination))
        )
        info: Dict[str, Any] = {
            "cycle": self.cycle,
            "k_max": self.k_max,
            "droplet": self.droplet.as_tuple(),
            "estimated_droplet": self.estimated_droplet.as_tuple(),
            "goal": self.goal.as_tuple(),
            "hazard_bounds": self.hazard_bounds.as_tuple(),
            "distance": self.droplet.manhattan_to(self.goal),
            "is_success": is_succ,
            "physical_reached": self.droplet == self.goal,
            "false_termination": self._false_termination,
            "missed_termination_steps": self._missed_termination_steps,
            "localization_l1_err": self.estimated_droplet.manhattan_to(self.droplet),
            "mean_localization_l1_err": self._total_loc_err / float(max(1, self.cycle)),
            "mean_sense_fraction": self._total_sense_frac / float(max(1, self.cycle)),
            "mean_true_health": float(np.mean(self.health_state.true_health)),
            "episode_return": self.episode_return,
        }
        if self.return_privileged_obs:
            priv, aux = self._get_privileged_obs()
            info["privileged_obs"] = priv
            info["aux_fault_targets"] = aux
        return info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}

        # Support mixed linear/threshold training physics per episode cleanly
        if self._base_transition_mode == "mixed":
            self.degradation_cfg.transition_mode = "linear" if float(self._rng.random()) < 0.5 else "threshold"
        else:
            self.degradation_cfg.transition_mode = self._base_transition_mode  # type: ignore[assignment]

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
            min_fh = (
                self.degradation_cfg.transition_threshold
                if self.degradation_cfg.transition_mode == "threshold"
                else 0.0
            )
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
                min_frontier_health=min_fh,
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
        self._goal_confirm_count = 0
        self._total_sense_frac = 0.0
        self._total_loc_err = 0
        self._false_termination = False
        self._ctrl_terminated = False
        self._missed_termination_steps = 0

        # Initialize sensing channel & belief filter
        if "sensing_fault_cfg" in opts and opts["sensing_fault_cfg"] is not None:
            self.active_sensing_cfg = opts["sensing_fault_cfg"]
        elif self.fault_sampler is not None:
            self.active_sensing_cfg = self.fault_sampler(self._rng)
        else:
            self.active_sensing_cfg = self.sensing_fault_cfg

        self.sensing_channel = SensingChannel(self.active_sensing_cfg)
        if self._sensing_active():
            self.sensing_channel.reset(
                health_state=self.health_state,
                droplet_start=self.droplet_start,
                goal=self.goal,
                hazard_bounds=self.hazard_bounds,
                rng=self._rng,
                health_bits=self.degradation_cfg.health_bits,
            )
            init_sense = make_sense_mask(
                self.biochip_cfg.height,
                self.biochip_cfg.width,
                SenseMode.FULL_SCAN,
                self.droplet_start,
                self.active_sensing_cfg.selective_roi_margin,
                self.hazard_bounds,
            )
            self.last_readout = self.sensing_channel.observe(
                true_droplet=self.droplet,
                health_state=self.health_state,
                health_bits=self.degradation_cfg.health_bits,
                prev_estimated_droplet=self.droplet_start,
                hazard_bounds=self.hazard_bounds,
                rng=self._rng,
                sense_mask=init_sense,
            )
            if self.use_belief_filter and self.belief_filter is not None:
                self.estimated_droplet = self.belief_filter.reset(
                    droplet_start=self.droplet_start,
                    hazard_bounds=self.hazard_bounds,
                    initial_readout=self.last_readout,
                )
            else:
                self.estimated_droplet = self.last_readout.estimated_droplet
        else:
            self.last_readout = None
            self.estimated_droplet = self.droplet

        return self._get_obs(), self._get_info()

    def _decode_action(self, action: Any) -> Tuple[int, SenseMode]:
        if isinstance(action, (tuple, list, np.ndarray)):
            arr = np.asarray(action).reshape(-1)
            move_act = int(arr[0])
            sense_mode = SenseMode(int(arr[1])) if arr.size > 1 else SenseMode.FULL_SCAN
            return move_act, sense_mode
        move_act = int(action)
        if self.active_sensing_cfg.selective_sensing_mode == "roi":
            return move_act, SenseMode.LOCAL_ROI
        return move_act, SenseMode.FULL_SCAN

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        move_action, sense_mode = self._decode_action(action)
        use_coupling = bool(self.active_sensing_cfg.enabled and self.active_sensing_cfg.control_plane_coupling)
        ctrl_droplet = self.estimated_droplet if use_coupling else self.droplet

        dx, dy = compute_step_distance(
            ctrl_droplet,
            self.goal,
            move_action,
            allow_unit_step=self.biochip_cfg.allow_unit_droplet or (ctrl_droplet.width == 1 or ctrl_droplet.height == 1),
        )
        proposed = ctrl_droplet.shift(dx, dy)
        is_valid = self.hazard_bounds.contains(proposed)

        d_before = self.droplet.manhattan_to(self.goal)
        r_act = 0.0
        prev_true_droplet = self.droplet
        if not is_valid:
            r_act = -1.0
            actual_dx, actual_dy = 0, 0
        else:
            u = build_actuation_pattern(
                self.biochip_cfg.width,
                self.biochip_cfg.height,
                ctrl_droplet,
                dx,
                dy,
            )
            self.health_state.update_actuations(u)
            if ctrl_droplet == self.droplet:
                actual_dx, actual_dy = sample_stochastic_displacement(
                    self.droplet,
                    dx,
                    dy,
                    self.health_state.true_health,
                    self.degradation_cfg,
                    self._rng,
                )
            else:
                actual_dx, actual_dy = sample_actuation_overlap_displacement(
                    self.droplet,
                    u,
                    dx,
                    dy,
                    self.health_state.true_health,
                    self.degradation_cfg,
                    self._rng,
                )
            self.droplet = self.droplet.shift(actual_dx, actual_dy)
            if self._sensing_active():
                self.sensing_channel.update_post_step(prev_true_droplet, self.droplet, self._rng)

        # Sensing readout & sensing-induced wear
        sense_frac = 1.0
        goal_requested_sensed = True
        if self._sensing_active():
            # Goal-confirmation safety interlock: auto-upgrade SKIP -> LOCAL_ROI when at/stepping onto goal
            if (
                self.active_sensing_cfg.require_goal_sense_confirmation
                and sense_mode == SenseMode.SKIP
                and (proposed == self.goal or ctrl_droplet == self.goal)
            ):
                sense_mode = SenseMode.LOCAL_ROI
            roi_center = proposed if is_valid else ctrl_droplet
            sense_mask = make_sense_mask(
                self.biochip_cfg.height,
                self.biochip_cfg.width,
                sense_mode,
                roi_center,
                self.active_sensing_cfg.selective_roi_margin,
                self.hazard_bounds,
            )
            goal_requested_sensed = (sense_mode != SenseMode.SKIP) and bool(
                np.any(sense_mask[self.goal.ya : self.goal.yb + 1, self.goal.xa : self.goal.xb + 1])
            )
            sense_frac = float(np.mean(sense_mask))
            wear_w = self._effective_sensing_wear_weight()
            if wear_w > 0.0:
                self.health_state.update_sensing_wear(sense_mask, wear_w)

            self.last_readout = self.sensing_channel.observe(
                true_droplet=self.droplet,
                health_state=self.health_state,
                health_bits=self.degradation_cfg.health_bits,
                prev_estimated_droplet=ctrl_droplet,
                hazard_bounds=self.hazard_bounds,
                rng=self._rng,
                sense_mask=sense_mask,
            )
            if self.use_belief_filter and self.belief_filter is not None:
                self.estimated_droplet = self.belief_filter.update(
                    readout=self.last_readout,
                    intended_dx=dx,
                    intended_dy=dy,
                    valid_action=is_valid,
                )
            else:
                self.estimated_droplet = self.last_readout.estimated_droplet
        else:
            self.estimated_droplet = self.droplet

        self._total_sense_frac += sense_frac
        self._total_loc_err += self.estimated_droplet.manhattan_to(self.droplet)

        d_after = self.droplet.manhattan_to(self.goal)
        r_dis = float(d_before - d_after)
        physical_reached = self.droplet == self.goal

        # Controller termination vs. physical arrival
        r_false_term = 0.0
        if use_coupling:
            if self.estimated_droplet == self.goal:
                if (not self.active_sensing_cfg.require_goal_sense_confirmation) or goal_requested_sensed:
                    self._goal_confirm_count += 1
            else:
                self._goal_confirm_count = 0
            ctrl_terminated = self._goal_confirm_count >= max(1, int(self.active_sensing_cfg.confirm_goal_steps))
            if ctrl_terminated:
                self._ctrl_terminated = True
                terminated = True
                if physical_reached:
                    r_ter = 1.0
                    self._false_termination = False
                else:
                    r_ter = 0.0
                    self._false_termination = True
                    r_false_term = -self.reward_cfg.alpha_false_term
            else:
                terminated = False
                r_ter = 0.0
                if physical_reached:
                    self._missed_termination_steps += 1
        else:
            terminated = bool(physical_reached)
            r_ter = 1.0 if physical_reached else 0.0

        r_sense = (-self.reward_cfg.alpha_sense * sense_frac) if self.active_sensing else 0.0

        reward = (
            self.reward_cfg.alpha_dis * r_dis
            + self.reward_cfg.alpha_ter * r_ter
            + self.reward_cfg.alpha_act * r_act
            + r_sense
            + r_false_term
        )
        self.cycle += 1
        self.episode_return += reward

        truncated = bool((not terminated) and (self.cycle >= self.k_max))

        info = self._get_info()
        info["valid_action"] = is_valid
        info["intended_delta"] = (dx, dy)
        info["actual_delta"] = (actual_dx, actual_dy)
        info["sense_mode"] = int(sense_mode)
        info["sense_fraction"] = sense_frac
        info["goal_requested_sensed"] = goal_requested_sensed
        info["r_dis"] = r_dis
        info["r_ter"] = r_ter
        info["r_act"] = r_act
        info["r_sense"] = r_sense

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
        sensing_fault_cfg: SensingFaultConfig | None = None,
        fault_sampler: Callable[[np.random.Generator], SensingFaultConfig] | None = None,
        use_belief_filter: bool = False,
        active_sensing: bool = False,
        return_privileged_obs: bool = False,
        aux_target_size: Tuple[int, int] = (10, 10),
    ) -> None:
        self.n_envs = n_envs
        self.return_privileged_obs = return_privileged_obs
        self.active_sensing = active_sensing
        self.envs = [
            MEDARoutingEnv(
                biochip_cfg=biochip_cfg,
                degradation_cfg=degradation_cfg,
                reward_cfg=reward_cfg,
                unified_obs_size=unified_obs_size,
                seed=seed + i * 1009,
                sensing_fault_cfg=sensing_fault_cfg,
                fault_sampler=fault_sampler,
                use_belief_filter=use_belief_filter,
                active_sensing=active_sensing,
                return_privileged_obs=return_privileged_obs,
                aux_target_size=aux_target_size,
            )
            for i in range(n_envs)
        ]
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        self.privileged_obs_shape = self.envs[0].privileged_obs_shape
        self.last_privileged_obs: Optional[np.ndarray] = None
        self.last_aux_targets: Optional[np.ndarray] = None

    def reset(self) -> np.ndarray:
        obs_list = []
        priv_list = []
        aux_list = []
        for env in self.envs:
            obs, info = env.reset()
            obs_list.append(obs)
            if self.return_privileged_obs:
                priv_list.append(info["privileged_obs"])
                aux_list.append(info["aux_fault_targets"])
        if self.return_privileged_obs:
            self.last_privileged_obs = np.stack(priv_list, axis=0)
            self.last_aux_targets = np.stack(aux_list, axis=0)
        return np.stack(obs_list, axis=0)

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        obs_list: List[np.ndarray] = []
        priv_list: List[np.ndarray] = []
        aux_list: List[np.ndarray] = []
        rewards = np.zeros(self.n_envs, dtype=np.float32)
        terminateds = np.zeros(self.n_envs, dtype=bool)
        truncateds = np.zeros(self.n_envs, dtype=bool)
        infos: List[Dict[str, Any]] = []

        for idx, env in enumerate(self.envs):
            act = actions[idx] if self.active_sensing else int(actions[idx])
            obs, rew, term, trunc, info = env.step(act)
            rewards[idx] = rew
            terminateds[idx] = term
            truncateds[idx] = trunc
            if term or trunc:
                info["terminal_observation"] = obs
                if self.return_privileged_obs:
                    info["terminal_privileged_obs"] = info["privileged_obs"]
                obs, reset_info = env.reset()
                if self.return_privileged_obs:
                    priv_list.append(reset_info["privileged_obs"])
                    aux_list.append(reset_info["aux_fault_targets"])
            elif self.return_privileged_obs:
                priv_list.append(info["privileged_obs"])
                aux_list.append(info["aux_fault_targets"])
            obs_list.append(obs)
            infos.append(info)

        if self.return_privileged_obs:
            self.last_privileged_obs = np.stack(priv_list, axis=0)
            self.last_aux_targets = np.stack(aux_list, axis=0)
        return np.stack(obs_list, axis=0), rewards, terminateds, truncateds, infos
