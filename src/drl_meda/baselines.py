"""Routing policies for comparison: DRL agent, health-agnostic baseline, and formal MDP solver."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from drl_meda.action_space import (
    ACTION_UNIT_VECTORS,
    Action,
    Box,
    compute_step_distance,
)
from drl_meda.belief_filter import MEDABeliefFilter
from drl_meda.config import DegradationConfig
from drl_meda.degradation import frontier_step_probability
from drl_meda.model import MEDACnnPolicy, MEDARecurrentPolicy
from drl_meda.observation import build_observation, resize_observation_area, resize_observation_mixed
from drl_meda.sensing_faults import SenseMode, SensingReadout


class BaseRoutingPolicy:
    """Common interface for routing policies."""

    name: str = "base"

    def prepare_job(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet_start: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> float:
        """Optional pre-computation hook returning synthesis/setup time in seconds."""
        return 0.0

    def select_step(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> Tuple[int, int]:
        """Return intended signed displacement (dx, dy) for the current control cycle."""
        raise NotImplementedError


class DRLRoutingPolicy(BaseRoutingPolicy):
    """Trained CNN agent using Algorithm 1 adaptive step sizing (Sec. III-B, IV)."""

    name = "DRL"

    def __init__(
        self,
        policy: MEDACnnPolicy,
        unified_obs_size: Tuple[int, int] | None = (30, 30),
        device: str = "cpu",
        deterministic: bool = True,
        stall_recovery: bool = True,
        seed: int | None = None,
    ) -> None:
        self.policy = policy.to(device)
        self.policy.eval()
        self.unified_obs_size = unified_obs_size
        self.device = device
        self.deterministic = deterministic
        self.stall_recovery = stall_recovery
        self._rng = np.random.default_rng(seed)
        self._tried_actions_at_pos: Dict[Tuple[int, int, int, int], set[int]] = {}
        self._visit_counts: Dict[Tuple[int, int, int, int], int] = {}

    def reset_rng(self, seed: int | None = None) -> None:
        """Reset internal stochastic action sampling RNG for reproducible evaluations."""
        self._rng = np.random.default_rng(seed)

    def prepare_job(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet_start: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> float:
        self._tried_actions_at_pos.clear()
        self._visit_counts.clear()
        return 0.0

    @torch.no_grad()
    def select_step(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> Tuple[int, int]:
        pos = droplet.as_tuple()
        self._visit_counts[pos] = self._visit_counts.get(pos, 0) + 1
        tried = self._tried_actions_at_pos.setdefault(pos, set())

        obs = build_observation(health_matrix, health_bits, droplet, goal, hazard_bounds)
        if self.unified_obs_size is not None:
            obs = resize_observation_area(obs, self.unified_obs_size)

        tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        logits, _ = self.policy.forward(tensor)
        logits_np = logits.squeeze(0).cpu().numpy()

        # Cycle/stall recovery: if we revisit a position or stall (e.g. unsensed defect or
        # deterministic argmax 2-cycle), rank untried valid actions by policy logits.
        if self.stall_recovery and (self._visit_counts[pos] > 1 or tried):
            ranked = np.argsort(-logits_np)
            for act_idx in ranked:
                if int(act_idx) in tried:
                    continue
                dx, dy = compute_step_distance(droplet, goal, int(act_idx), allow_unit_step=True)
                if hazard_bounds.contains(droplet.shift(dx, dy)):
                    tried.add(int(act_idx))
                    return dx, dy
            # All actions tried at this position: fall back to stochastic policy sampling
            probs = np.exp(logits_np - np.max(logits_np))
            probs /= probs.sum()
            action = int(self._rng.choice(len(probs), p=probs))
            return compute_step_distance(droplet, goal, action, allow_unit_step=True)

        if self.deterministic:
            action = int(np.argmax(logits_np))
        else:
            probs = np.exp(logits_np - np.max(logits_np))
            probs /= probs.sum()
            action = int(self._rng.choice(len(probs), p=probs))

        if self.stall_recovery:
            tried.add(action)
        return compute_step_distance(droplet, goal, action, allow_unit_step=True)


class HealthAgnosticShortestPathPolicy(BaseRoutingPolicy):
    """Health-agnostic shortest-path baseline (Sec. V-B and Sec. VI-C).

    Does not observe the health matrix H; moves monotonically along the shortest
    path toward goal using either 1-step (DMFB) or up-to-2-step (MEDA [18]) moves.
    """

    name = "Baseline"

    def __init__(self, max_step: int = 2) -> None:
        self.max_step = max_step

    def select_step(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> Tuple[int, int]:
        rem_x = goal.xa - droplet.xa
        rem_y = goal.ya - droplet.ya

        cap_x = min(self.max_step, max(1, droplet.width // 2))
        cap_y = min(self.max_step, max(1, droplet.height // 2))

        dx = 0
        if rem_x > 0:
            dx = min(rem_x, cap_x)
        elif rem_x < 0:
            dx = max(rem_x, -cap_x)

        dy = 0
        if rem_y > 0:
            dy = min(rem_y, cap_y)
        elif rem_y < 0:
            dy = max(rem_y, -cap_y)

        if not hazard_bounds.contains(droplet.shift(dx, dy)):
            # Clamp to 1-step if needed
            dx = int(np.sign(rem_x))
            dy = int(np.sign(rem_y))
        return dx, dy


@dataclass
class FormalMDPPolicy(BaseRoutingPolicy):
    """Exact MDP Value-Iteration solver over single/double-step moves (<=2 steps) [18], [19].

    Computes an optimal health-aware policy given the sensed health matrix H(k) by
    minimizing expected steps to goal (with cycle horizon penalty), capturing both
    the optimal health-avoidance behavior and the <=2 step limitation of [18].
    """

    name: str = "Formal"
    max_step: int = 2
    gamma: float = 0.99
    tol: float = 1e-4
    max_vi_iters: int = 300
    stall_penalty: float = 1.0
    degradation_cfg: DegradationConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.degradation_cfg is None:
            self.degradation_cfg = DegradationConfig()
        self._policy_table: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._last_synthesis_s: float = 0.0

    def _enumerate_actions(self, w: int, h: int) -> List[Tuple[int, int]]:
        cap_x = min(self.max_step, max(1, w // 2))
        cap_y = min(self.max_step, max(1, h // 2))
        actions: List[Tuple[int, int]] = []
        for act in Action:
            ux, uy = ACTION_UNIT_VECTORS[act]
            xs = [0] if ux == 0 else [ux * s for s in range(1, cap_x + 1)]
            ys = [0] if uy == 0 else [uy * s for s in range(1, cap_y + 1)]
            for dx in xs:
                for dy in ys:
                    actions.append((dx, dy))
        return list(dict.fromkeys(actions))

    def _axis_step_probs(
        self,
        xa: int,
        ya: int,
        w: int,
        h: int,
        dx: int,
        dy: int,
        d_sensed: np.ndarray,
    ) -> Tuple[List[float], List[float]]:
        """Exact marginal step-length distributions along x and y under frontier physics."""
        sx = 1 if dx > 0 else (-1 if dx < 0 else 0)
        sy = 1 if dy > 0 else (-1 if dy < 0 else 0)
        mx = abs(dx)
        my = abs(dy)

        tya = ya + dy
        tyb = ya + h - 1 + dy
        txa = xa + dx
        txb = xa + w - 1 + dx
        xb = xa + w - 1
        yb = ya + h - 1

        # p_x[k] = probability of advancing exactly k in [0..mx]
        px_steps: List[float] = []
        surv = 1.0
        for r in range(1, mx + 1):
            xf = (xb + r) if sx > 0 else (xa - r)
            pr = frontier_step_probability(d_sensed[tya : tyb + 1, xf], self.degradation_cfg)
            px_steps.append(surv * (1.0 - pr))
            surv *= pr
        px_steps.append(surv)  # index mx

        py_steps: List[float] = []
        surv = 1.0
        for r in range(1, my + 1):
            yf = (yb + r) if sy > 0 else (ya - r)
            pr = frontier_step_probability(d_sensed[yf, txa : txb + 1], self.degradation_cfg)
            py_steps.append(surv * (1.0 - pr))
            surv *= pr
        py_steps.append(surv)

        return px_steps, py_steps

    def prepare_job(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet_start: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> float:
        t0 = time.perf_counter()
        w = droplet_start.width
        h = droplet_start.height
        d_sensed = health_matrix.astype(np.float64) / float(1 << health_bits)

        x_lo = hazard_bounds.xa
        x_hi = hazard_bounds.xb - w + 1
        y_lo = hazard_bounds.ya
        y_hi = hazard_bounds.yb - h + 1
        nx = x_hi - x_lo + 1
        ny = y_hi - y_lo + 1
        gx = goal.xa - x_lo
        gy = goal.ya - y_lo

        actions = self._enumerate_actions(w, h)
        # Value represents minimum expected discounted cost-to-go (1 per cycle, 0 at goal)
        unreach_cost = float(nx + ny) * 5.0
        V = np.full((ny, nx), unreach_cost, dtype=np.float64)
        V[gy, gx] = 0.0

        # Precompute transitions for every valid (iy, ix, action)
        transitions: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], List[Tuple[int, int, float]]]]] = {}
        for iy in range(ny):
            ya = y_lo + iy
            for ix in range(nx):
                if ix == gx and iy == gy:
                    continue
                xa = x_lo + ix
                state_acts = []
                for dx, dy in actions:
                    nxa, nya = xa + dx, ya + dy
                    if not (x_lo <= nxa <= x_hi and y_lo <= nya <= y_hi):
                        continue
                    px, py = self._axis_step_probs(xa, ya, w, h, dx, dy, d_sensed)
                    sx = 1 if dx > 0 else (-1 if dx < 0 else 0)
                    sy = 1 if dy > 0 else (-1 if dy < 0 else 0)
                    outcomes: List[Tuple[int, int, float]] = []
                    for kx, pr_x in enumerate(px):
                        if pr_x <= 0.0:
                            continue
                        for ky, pr_y in enumerate(py):
                            prob = pr_x * pr_y
                            if prob <= 0.0:
                                continue
                            ox = ix + sx * kx
                            oy = iy + sy * ky
                            outcomes.append((ox, oy, prob))
                    if outcomes:
                        state_acts.append(((dx, dy), outcomes))
                transitions[(iy, ix)] = state_acts

        policy_idx: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for _ in range(self.max_vi_iters):
            delta = 0.0
            V_new = V.copy()
            for iy in range(ny):
                for ix in range(nx):
                    if ix == gx and iy == gy:
                        continue
                    best_q = unreach_cost
                    best_act = (0, 0)
                    for act, outcomes in transitions[(iy, ix)]:
                        q = self.stall_penalty
                        for ox, oy, prob in outcomes:
                            q += self.gamma * prob * V[oy, ox]
                        if q < best_q:
                            best_q = q
                            best_act = act
                    V_new[iy, ix] = best_q
                    policy_idx[(x_lo + ix, y_lo + iy)] = best_act
                    diff = abs(best_q - V[iy, ix])
                    if diff > delta:
                        delta = diff
            V = V_new
            if delta < self.tol:
                break

        self._policy_table = policy_idx
        self._last_synthesis_s = time.perf_counter() - t0
        return self._last_synthesis_s

    def select_step(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> Tuple[int, int]:
        key = (droplet.xa, droplet.ya)
        if key in self._policy_table and self._policy_table[key] != (0, 0):
            return self._policy_table[key]
        # Fallback if prepare_job wasn't called or state unreachable
        rem_x = goal.xa - droplet.xa
        rem_y = goal.ya - droplet.ya
        dx = int(np.clip(rem_x, -self.max_step, self.max_step))
        dy = int(np.clip(rem_y, -self.max_step, self.max_step))
        return dx, dy


class SensingAwareDRLPolicy(BaseRoutingPolicy):
    """Unified runtime wrapper for B0, B1, M1, M2, M3, and M4 policies under sensing faults."""

    def __init__(
        self,
        policy: MEDACnnPolicy | MEDARecurrentPolicy,
        name: str = "SensingDRL",
        use_belief_filter: bool = False,
        active_sensing: bool = False,
        unified_obs_size: Tuple[int, int] | None = (30, 30),
        device: str = "cpu",
        deterministic: bool = True,
        stall_recovery: bool = False,
        degradation_cfg: DegradationConfig | None = None,
        persist_health_belief: bool = False,
        fixed_sense_mode: SenseMode = SenseMode.FULL_SCAN,
        seed: int | None = None,
    ) -> None:
        self.policy = policy.to(device)
        self.policy.eval()
        self.name = name
        self.is_recurrent = isinstance(policy, MEDARecurrentPolicy)
        self.use_belief_filter = use_belief_filter
        self.active_sensing = active_sensing and self.is_recurrent and bool(
            getattr(policy, "active_sensing", False)
        )
        self.unified_obs_size = unified_obs_size
        self.device = device
        self.deterministic = deterministic
        self.stall_recovery = stall_recovery
        self.degradation_cfg = degradation_cfg or DegradationConfig()
        self.persist_health_belief = persist_health_belief
        self.fixed_sense_mode = fixed_sense_mode
        self._rng = np.random.default_rng(seed)

        self._hidden: Optional[torch.Tensor] = None
        self._belief_filter: Optional[MEDABeliefFilter] = None
        self._saved_health_belief: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self._tried_actions_at_pos: Dict[Tuple[int, int, int, int], set[int]] = {}
        self._visit_counts: Dict[Tuple[int, int, int, int], int] = {}

    def reset_rng(self, seed: int | None = None) -> None:
        """Reset internal stochastic action sampling RNG for reproducible evaluations."""
        self._rng = np.random.default_rng(seed)

    def reset_bioassay_state(self) -> None:
        """Clear persistent cross-job belief memory before starting a new bioassay."""
        self._saved_health_belief = None
        self._belief_filter = None
        self._hidden = None

    def prepare_job(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet_start: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> float:
        self._tried_actions_at_pos.clear()
        self._visit_counts.clear()
        if self.is_recurrent and isinstance(self.policy, MEDARecurrentPolicy):
            self._hidden = self.policy.init_hidden(1, device=self.device)
        else:
            self._hidden = None
        return 0.0

    def prepare_job_with_readout(
        self,
        initial_readout: SensingReadout,
        droplet_start: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> Box:
        """Reset per-job recurrent state and belief filter from initial SensingReadout."""
        self.prepare_job(
            initial_readout.h_tilde,
            initial_readout.health_bits,
            droplet_start,
            goal,
            hazard_bounds,
        )
        if self.use_belief_filter:
            H, W = initial_readout.h_tilde.shape
            if self._belief_filter is not None and self.persist_health_belief:
                self._saved_health_belief = self._belief_filter.export_health_belief()
            self._belief_filter = MEDABeliefFilter(H, W, self.degradation_cfg)
            return self._belief_filter.reset(
                droplet_start=droplet_start,
                hazard_bounds=hazard_bounds,
                initial_readout=initial_readout,
                persistent_health_belief=self._saved_health_belief if self.persist_health_belief else None,
            )
        return initial_readout.estimated_droplet

    @torch.no_grad()
    def select_action_from_readout(
        self,
        readout: SensingReadout,
        goal: Box,
        hazard_bounds: Box,
        last_intended_delta: Tuple[int, int] = (0, 0),
        last_valid: bool = True,
        is_first_step: bool = False,
    ) -> Tuple[int, int, SenseMode, Box]:
        """Consume raw SensingReadout and return (dx, dy, next_sense_mode, working_droplet_box)."""
        if self.use_belief_filter and self._belief_filter is not None:
            if not is_first_step:
                working_box = self._belief_filter.update(
                    readout=readout,
                    intended_dx=last_intended_delta[0],
                    intended_dy=last_intended_delta[1],
                    valid_action=last_valid,
                )
            else:
                working_box = self._belief_filter.map_box
            obs = self._belief_filter.build_observation(goal, hazard_bounds)
        else:
            working_box = readout.estimated_droplet
            obs = build_observation(
                health_matrix=readout.h_tilde,
                health_bits=readout.health_bits,
                droplet=working_box,
                goal=goal,
                hazard_bounds=hazard_bounds,
                sensor_matrix=readout.y_tilde,
            )

        if self.unified_obs_size is not None:
            if self.use_belief_filter:
                obs = resize_observation_mixed(obs, self.unified_obs_size, max_pool_channels=(1, 4, 5))
            else:
                obs = resize_observation_area(obs, self.unified_obs_size)

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        sense_mode = self.fixed_sense_mode

        if self.is_recurrent and isinstance(self.policy, MEDARecurrentPolicy):
            if self._hidden is None:
                self._hidden = self.policy.init_hidden(1, device=self.device)
            feat, _ = self.policy.encode_actor(obs_t)
            gru_out, self._hidden = self.policy.gru(feat.unsqueeze(0), self._hidden)
            actor_repr = feat + self.policy.gru_proj(gru_out.squeeze(0))
            logits_np = self.policy.policy_head(actor_repr).squeeze(0).cpu().numpy()
            if self.active_sensing and self.policy.sense_head is not None:
                s_logits = self.policy.sense_head(actor_repr).squeeze(0).cpu().numpy()
                if self.deterministic:
                    sense_mode = SenseMode(int(np.argmax(s_logits)))
                else:
                    sp = np.exp(s_logits - np.max(s_logits))
                    sp /= sp.sum()
                    sense_mode = SenseMode(int(self._rng.choice(len(sp), p=sp)))
        else:
            logits, _ = self.policy.forward(obs_t)  # type: ignore[union-attr]
            logits_np = logits.squeeze(0).cpu().numpy()

        pos = working_box.as_tuple()
        self._visit_counts[pos] = self._visit_counts.get(pos, 0) + 1
        tried = self._tried_actions_at_pos.setdefault(pos, set())

        if self.stall_recovery and (self._visit_counts[pos] > 1 or tried):
            ranked = np.argsort(-logits_np)
            for act_idx in ranked:
                if int(act_idx) in tried:
                    continue
                dx, dy = compute_step_distance(working_box, goal, int(act_idx), allow_unit_step=True)
                if hazard_bounds.contains(working_box.shift(dx, dy)):
                    tried.add(int(act_idx))
                    return dx, dy, sense_mode, working_box

        if self.deterministic:
            action = int(np.argmax(logits_np))
        else:
            probs = np.exp(logits_np - np.max(logits_np))
            probs /= probs.sum()
            action = int(self._rng.choice(len(probs), p=probs))

        if self.stall_recovery:
            tried.add(action)
        dx, dy = compute_step_distance(working_box, goal, action, allow_unit_step=True)
        # Goal-confirmation safety interlock: never execute a blind SKIP when stepping onto or at goal
        if self.active_sensing and sense_mode == SenseMode.SKIP:
            proposed = working_box.shift(dx, dy)
            if proposed == goal or working_box == goal:
                sense_mode = SenseMode.LOCAL_ROI
        return dx, dy, sense_mode, working_box

    def select_step(
        self,
        health_matrix: np.ndarray,
        health_bits: int,
        droplet: Box,
        goal: Box,
        hazard_bounds: Box,
    ) -> Tuple[int, int]:
        """Clean-mode BaseRoutingPolicy compatibility shim."""
        H, W = health_matrix.shape
        y_clean = np.zeros((H, W), dtype=np.uint8)
        y_clean[droplet.ya : droplet.yb + 1, droplet.xa : droplet.xb + 1] = 1
        readout = SensingReadout(
            y_tilde=y_clean,
            h_tilde=health_matrix,
            health_bits=health_bits,
            sense_mask=np.ones((H, W), dtype=bool),
            estimated_droplet=droplet,
            true_h_fault_mask=np.zeros((H, W), dtype=bool),
            true_y_fault_mask=np.zeros((H, W), dtype=bool),
            localization_l1_err=0,
        )
        is_first = self.use_belief_filter and self._belief_filter is None
        if is_first:
            self.prepare_job_with_readout(readout, droplet, goal, hazard_bounds)
        dx, dy, _, _ = self.select_action_from_readout(readout, goal, hazard_bounds, is_first_step=is_first)
        return dx, dy
