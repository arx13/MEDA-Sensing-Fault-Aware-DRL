"""Online Bayesian belief & motion-residual filter for sensing-fault-aware MEDA routing.

Maintains real-time (< 2 ms/step even on 180x180) posterior estimates over:
1. Physical droplet position via a vectorized multi-lag 2D Hidden Markov Model (HMM)
   over anchor coordinates (xa, ya), rejecting stuck-at-1 biofouling, stuck-at-0 holes,
   1-MC scan-chain shifts, IJTAG blackout tiles (via local dead-reckoning), skip-sensing
   cycles, and 1-to-2 cycle readout delays (automatic Bayesian lag inference).
2. Physical MC health via Huber-clipped temporal filtering + delay-aligned motion-residual
   self-diagnosis: whenever an actuation stalls against a frontier whose sensor claims high
   health, the filter decays its physical-evidence cap on those frontier MCs, discovering
   false-healthy HMU bias, stuck-high health sensors, adversarial spoofing, and inherent
   defects in 1-2 steps.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np

from drl_meda.action_space import Box
from drl_meda.config import DegradationConfig
from drl_meda.degradation import frontier_step_probability
from drl_meda.sensing_faults import SensingReadout, box_sum_2d


class MEDABeliefFilter:
    """Fast multi-lag 2D Bayesian droplet & health belief estimator (used by M1, M3, M4)."""

    def __init__(
        self,
        height: int,
        width: int,
        degradation_cfg: DegradationConfig | None = None,
        health_ema_alpha: float = 0.35,
        huber_clip: float = 0.25,
        stall_cap_decay: float = 0.25,
        success_cap_recover: float = 0.30,
        staleness_rate: float = 0.12,
        anomaly_ema_alpha: float = 0.30,
        max_lag: int = 2,
        scan_shift_prior: float = 0.06,
    ) -> None:
        self.height = height
        self.width = width
        self.degradation_cfg = degradation_cfg or DegradationConfig()
        self.health_ema_alpha = health_ema_alpha
        self.huber_clip = huber_clip
        self.stall_cap_decay = stall_cap_decay
        self.success_cap_recover = success_cap_recover
        self.staleness_rate = staleness_rate
        self.anomaly_ema_alpha = anomaly_ema_alpha
        self.max_lag = max(0, int(max_lag))
        self.scan_shift_prior = float(scan_shift_prior)

        # Internal state (initialized in reset)
        self.hazard_bounds: Box = Box(0, 0, width - 1, height - 1)
        self.drop_w: int = 2
        self.drop_h: int = 2
        self.x_lo: int = 0
        self.x_hi: int = 0
        self.y_lo: int = 0
        self.y_hi: int = 0

        self.health_belief: np.ndarray = np.ones((height, width), dtype=np.float32)
        self.raw_health_belief: np.ndarray = np.ones((height, width), dtype=np.float32)
        self.physical_evidence_cap: np.ndarray = np.ones((height, width), dtype=np.float32)
        self.health_uncertainty: np.ndarray = np.zeros((height, width), dtype=np.float32)
        self.last_stall_map: np.ndarray = np.zeros((height, width), dtype=np.float32)
        self.y_anomaly_ema: np.ndarray = np.zeros((height, width), dtype=np.float32)
        self.anchor_prob: np.ndarray = np.ones((1, 1), dtype=np.float64)
        self.droplet_occupancy_belief: np.ndarray = np.zeros((height, width), dtype=np.float32)
        self.map_box: Box = Box(0, 0, 1, 1)
        self.prev_map_box: Box = Box(0, 0, 1, 1)

        # Multi-lag HMM bank (d = 0..max_lag)
        self.lag_posterior: np.ndarray = self._init_lag_prior()
        self._lag_beliefs: List[np.ndarray] = []
        self._lag_boxes: List[Box] = []
        self._action_history: Deque[Tuple[int, int, bool]] = deque(maxlen=self.max_lag + 4)
        self._step_count: int = 0
        self._tentative_stall_coords: List[Tuple[slice, slice]] = []

    def _init_lag_prior(self) -> np.ndarray:
        if self.max_lag == 0:
            return np.array([1.0], dtype=np.float64)
        if self.max_lag == 1:
            return np.array([0.93, 0.07], dtype=np.float64)
        if self.max_lag == 2:
            return np.array([0.92, 0.06, 0.02], dtype=np.float64)
        weights = np.array([0.35 ** d for d in range(self.max_lag + 1)], dtype=np.float64)
        weights[0] *= 5.0
        return weights / weights.sum()

    def _box_from_prob(self, prob: np.ndarray) -> Box:
        ny, nx = prob.shape
        iy, ix = divmod(int(np.argmax(prob)), nx)
        return Box(
            self.x_lo + ix,
            self.y_lo + iy,
            self.x_lo + ix + self.drop_w - 1,
            self.y_lo + iy + self.drop_h - 1,
        )

    def reset(
        self,
        droplet_start: Box,
        hazard_bounds: Box,
        initial_readout: SensingReadout,
        persistent_health_belief: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> Box:
        """Initialize belief state at the start of a routing job."""
        self.hazard_bounds = hazard_bounds
        self.drop_w = droplet_start.width
        self.drop_h = droplet_start.height
        self.x_lo = hazard_bounds.xa
        self.x_hi = hazard_bounds.xb - self.drop_w + 1
        self.y_lo = hazard_bounds.ya
        self.y_hi = hazard_bounds.yb - self.drop_h + 1

        nx = max(1, self.x_hi - self.x_lo + 1)
        ny = max(1, self.y_hi - self.y_lo + 1)

        if persistent_health_belief is not None:
            hb, cap, unc = persistent_health_belief
            self.health_belief = hb.copy()
            self.raw_health_belief = hb.copy()
            self.physical_evidence_cap = cap.copy()
            self.health_uncertainty = unc.copy()
        else:
            h_norm = initial_readout.h_tilde.astype(np.float32) / float(1 << initial_readout.health_bits)
            self.health_belief = np.clip(h_norm, 0.0, 1.0)
            self.raw_health_belief = self.health_belief.copy()
            self.physical_evidence_cap = np.ones((self.height, self.width), dtype=np.float32)
            self.health_uncertainty = np.where(initial_readout.sense_mask, 0.1, 0.6).astype(np.float32)

        self.last_stall_map = np.zeros((self.height, self.width), dtype=np.float32)
        self.y_anomaly_ema = np.zeros((self.height, self.width), dtype=np.float32)

        # Sharp prior at known start anchor (dispensed/previous-op handoff)
        self.anchor_prob = np.full((ny, nx), 1e-6, dtype=np.float64)
        iy0 = max(0, min(ny - 1, droplet_start.ya - self.y_lo))
        ix0 = max(0, min(nx - 1, droplet_start.xa - self.x_lo))
        self.anchor_prob[iy0, ix0] = 1.0
        self.anchor_prob /= self.anchor_prob.sum()

        self.map_box = droplet_start
        self.prev_map_box = droplet_start
        self._prev_obs_box = droplet_start
        self._recompute_occupancy_belief()

        self.lag_posterior = self._init_lag_prior()
        self._lag_beliefs = [self.anchor_prob.copy() for _ in range(self.max_lag + 1)]
        self._lag_boxes = [droplet_start for _ in range(self.max_lag + 1)]
        self._action_history.clear()
        self._step_count = 0
        self._tentative_stall_coords.clear()

        # Seed y_anomaly_ema on initial readout (flags static stuck-at-1 / biofouling)
        if np.any(initial_readout.sense_mask):
            discrepancy = np.abs(initial_readout.y_tilde.astype(np.float32) - self.droplet_occupancy_belief)
            self.y_anomaly_ema[initial_readout.sense_mask] = (
                0.5 * discrepancy[initial_readout.sense_mask]
            )
        return self.map_box

    def export_health_belief(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Export persistent (health_belief, physical_evidence_cap, health_uncertainty) across jobs."""
        return (
            self.health_belief.copy(),
            self.physical_evidence_cap.copy(),
            self.health_uncertainty.copy(),
        )

    def _recompute_occupancy_belief(self) -> None:
        """Project anchor posterior P(xa, ya) into full H x W pixel occupancy probability B_Y in O(HW)."""
        ny, nx = self.anchor_prob.shape
        diff = np.zeros((self.height + 1, self.width + 1), dtype=np.float64)
        y0 = self.y_lo
        y1 = self.y_lo + ny
        x0 = self.x_lo
        x1 = self.x_lo + nx
        diff[y0:y1, x0:x1] += self.anchor_prob
        diff[y0 + self.drop_h : y1 + self.drop_h, x0:x1] -= self.anchor_prob
        diff[y0:y1, x0 + self.drop_w : x1 + self.drop_w] -= self.anchor_prob
        diff[y0 + self.drop_h : y1 + self.drop_h, x0 + self.drop_w : x1 + self.drop_w] += self.anchor_prob
        occ = np.cumsum(np.cumsum(diff, axis=0), axis=1)[: self.height, : self.width]
        self.droplet_occupancy_belief = np.clip(occ, 0.0, 1.0).astype(np.float32)

    def _axis_step_probs_at(
        self, box: Box, dx: int, dy: int, use_raw_health: bool = False
    ) -> Tuple[list[float], list[float]]:
        """Compute marginal step probabilities along x and y using current health_belief."""
        H, W = self.height, self.width
        h_field = self.raw_health_belief if use_raw_health else self.health_belief
        sx = 1 if dx > 0 else (-1 if dx < 0 else 0)
        sy = 1 if dy > 0 else (-1 if dy < 0 else 0)
        mx = abs(dx)
        my = abs(dy)

        tya = max(0, min(H - box.height, box.ya + dy))
        tyb = tya + box.height - 1
        txa = max(0, min(W - box.width, box.xa + dx))
        txb = txa + box.width - 1

        p_cap = 0.95 if (box.width * box.height == 1) else 1.0
        px_steps: list[float] = []
        surv = 1.0
        for r in range(1, mx + 1):
            xf = (box.xb + r) if sx > 0 else (box.xa - r)
            if 0 <= xf < W:
                pr = min(p_cap, frontier_step_probability(h_field[tya : tyb + 1, xf], self.degradation_cfg))
            else:
                pr = 0.0
            px_steps.append(surv * (1.0 - pr))
            surv *= pr
        px_steps.append(surv)

        py_steps: list[float] = []
        surv = 1.0
        for r in range(1, my + 1):
            yf = (box.yb + r) if sy > 0 else (box.ya - r)
            if 0 <= yf < H:
                pr = min(p_cap, frontier_step_probability(h_field[yf, txa : txb + 1], self.degradation_cfg))
            else:
                pr = 0.0
            py_steps.append(surv * (1.0 - pr))
            surv *= pr
        py_steps.append(surv)

        return px_steps, py_steps

    def _predict_grid(
        self,
        prob: np.ndarray,
        ref_box: Box,
        intended_dx: int,
        intended_dy: int,
        valid_action: bool = True,
        apply_diffusion: bool = True,
        use_raw_health: bool = False,
    ) -> np.ndarray:
        """Propagate a 2D anchor belief grid through the EWOD transition kernel."""
        ny, nx = prob.shape
        dx_eff = intended_dx if valid_action else 0
        dy_eff = intended_dy if valid_action else 0

        if dx_eff == 0 and dy_eff == 0:
            prior = prob.copy()
        else:
            if ref_box.width == 1 and ref_box.height == 1 and dx_eff != 0 and dy_eff != 0:
                # 1x1 diagonal step probes the single diagonal electrode; both axes are 100% correlated
                h_field = self.raw_health_belief if use_raw_health else self.health_belief
                tx = ref_box.xa + dx_eff
                ty = ref_box.ya + dy_eff
                if 0 <= tx < self.width and 0 <= ty < self.height:
                    p_diag = min(
                        0.95,
                        frontier_step_probability(h_field[ty : ty + 1, tx : tx + 1], self.degradation_cfg),
                    )
                else:
                    p_diag = 0.0
                transitions = [(0, 0, 1.0 - p_diag), (dx_eff, dy_eff, p_diag)]
            else:
                px_steps, py_steps = self._axis_step_probs_at(ref_box, dx_eff, dy_eff, use_raw_health=use_raw_health)
                sx = 1 if dx_eff > 0 else (-1 if dx_eff < 0 else 0)
                sy = 1 if dy_eff > 0 else (-1 if dy_eff < 0 else 0)
                transitions = [
                    (sx * kx, sy * ky, pr_x * pr_y)
                    for kx, pr_x in enumerate(px_steps)
                    for ky, pr_y in enumerate(py_steps)
                ]

            prior = np.zeros_like(prob)
            p_sum = float(prob.sum())
            for shift_x, shift_y, tr_p in transitions:
                if tr_p <= 1e-6:
                    continue
                src_y0 = max(0, -shift_y)
                src_y1 = min(ny, ny - shift_y)
                dst_y0 = max(0, shift_y)
                dst_y1 = min(ny, ny + shift_y)
                src_x0 = max(0, -shift_x)
                src_x1 = min(nx, nx - shift_x)
                dst_x0 = max(0, shift_x)
                dst_x1 = min(nx, nx + shift_x)
                if src_y0 < src_y1 and src_x0 < src_x1:
                    slice_p = prob[src_y0:src_y1, src_x0:src_x1]
                    prior[dst_y0:dst_y1, dst_x0:dst_x1] += tr_p * slice_p
                    lost = tr_p * (p_sum - float(slice_p.sum()))
                else:
                    lost = tr_p * p_sum
                if lost > 0.0:
                    prior += lost * prob

        if not apply_diffusion:
            s = float(prior.sum())
            return (prior / s) if s > 0.0 else prob.copy()

        # Mild isotropic diffusion + scan-chain 1-MC horizontal shift tolerance
        half_scan = 0.5 * self.scan_shift_prior
        vert_diff = 0.01
        keep_w = max(0.5, 1.0 - 2.0 * vert_diff - 2.0 * half_scan)
        diffused = keep_w * prior
        neighbors = (
            (-1, 0, vert_diff),
            (1, 0, vert_diff),
            (0, -1, half_scan),
            (0, 1, half_scan),
        )
        for dy_n, dx_n, w_n in neighbors:
            if w_n <= 0.0:
                continue
            sy0, sy1 = max(0, -dy_n), min(ny, ny - dy_n)
            dy0, dy1 = max(0, dy_n), min(ny, ny + dy_n)
            sx0, sx1 = max(0, -dx_n), min(nx, nx - dx_n)
            dx0, dx1 = max(0, dx_n), min(nx, nx + dx_n)
            if sy0 < sy1 and sx0 < sx1:
                diffused[dy0:dy1, dx0:dx1] += w_n * prior[sy0:sy1, sx0:sx1]
        diffused += 1e-5 / float(ny * nx)
        diffused /= float(diffused.sum())
        return diffused

    def _diagnose_motion_residual(
        self,
        prev_box: Box,
        curr_box: Box,
        intended_dx: int,
        intended_dy: int,
        valid_action: bool,
    ) -> None:
        """Update physical_evidence_cap & last_stall_map from temporally aligned motion residual."""
        if not valid_action or (intended_dx == 0 and intended_dy == 0):
            return

        realized_dx = curr_box.xa - prev_box.xa
        realized_dy = curr_box.ya - prev_box.ya

        sx = 1 if intended_dx > 0 else (-1 if intended_dx < 0 else 0)
        sy = 1 if intended_dy > 0 else (-1 if intended_dy < 0 else 0)
        mx = abs(intended_dx)
        my = abs(intended_dy)

        if mx > 0:
            adv_x = realized_dx * sx
            tya = max(0, min(self.height - self.drop_h, prev_box.ya + intended_dy))
            tyb = tya + self.drop_h - 1
            if adv_x <= 0:
                xf = (prev_box.xb + 1) if sx > 0 else (prev_box.xa - 1)
                if 0 <= xf < self.width:
                    self.physical_evidence_cap[tya : tyb + 1, xf] *= self.stall_cap_decay
                    self.last_stall_map[tya : tyb + 1, xf] = 1.0
                    self.health_uncertainty[tya : tyb + 1, xf] = np.maximum(
                        self.health_uncertainty[tya : tyb + 1, xf], 0.85
                    )
                    if self._step_count <= self.max_lag:
                        self._tentative_stall_coords.append((slice(tya, tyb + 1), slice(xf, xf + 1)))
            else:
                for r in range(1, min(mx, adv_x) + 1):
                    xf = (prev_box.xb + r) if sx > 0 else (prev_box.xa - r)
                    if 0 <= xf < self.width:
                        self.physical_evidence_cap[tya : tyb + 1, xf] = np.minimum(
                            1.0, self.physical_evidence_cap[tya : tyb + 1, xf] + self.success_cap_recover
                        )

        if my > 0:
            adv_y = realized_dy * sy
            txa = max(0, min(self.width - self.drop_w, prev_box.xa + intended_dx))
            txb = txa + self.drop_w - 1
            if adv_y <= 0:
                yf = (prev_box.yb + 1) if sy > 0 else (prev_box.ya - 1)
                if 0 <= yf < self.height:
                    self.physical_evidence_cap[yf, txa : txb + 1] *= self.stall_cap_decay
                    self.last_stall_map[yf, txa : txb + 1] = 1.0
                    self.health_uncertainty[yf, txa : txb + 1] = np.maximum(
                        self.health_uncertainty[yf, txa : txb + 1], 0.85
                    )
                    if self._step_count <= self.max_lag:
                        self._tentative_stall_coords.append((slice(yf, yf + 1), slice(txa, txb + 1)))
            else:
                for r in range(1, min(my, adv_y) + 1):
                    yf = (prev_box.yb + r) if sy > 0 else (prev_box.ya - r)
                    if 0 <= yf < self.height:
                        self.physical_evidence_cap[yf, txa : txb + 1] = np.minimum(
                            1.0, self.physical_evidence_cap[yf, txa : txb + 1] + self.success_cap_recover
                        )

    def update(
        self,
        readout: SensingReadout,
        intended_dx: int,
        intended_dy: int,
        valid_action: bool = True,
    ) -> Box:
        """Run one multi-lag Predict + Measurement Update + Delay-Aligned Self-Diagnosis cycle."""
        self.prev_map_box = self.map_box
        self._step_count += 1
        self._action_history.append((intended_dx, intended_dy, valid_action))
        act_list = list(self._action_history)

        sense_f = readout.sense_mask.astype(np.float64)
        has_sensed_pixels = float(sense_f.sum()) > 0.0

        # --- 1. Measurement Log-Likelihood Ratio (LLR) & IJTAG Blackout Detection ---
        llr: Optional[np.ndarray] = None
        local_blackout = False
        reacquire = False
        if has_sensed_pixels:
            rel_w = np.clip(1.0 - 0.85 * self.y_anomaly_ema.astype(np.float64), 0.15, 1.0) * sense_f
            y_f = readout.y_tilde.astype(np.float64)
            s_in = box_sum_2d(y_f * rel_w, self.drop_h, self.drop_w)[
                self.y_lo : self.y_hi + 1, self.x_lo : self.x_hi + 1
            ]
            w_in = box_sum_2d(rel_w, self.drop_h, self.drop_w)[
                self.y_lo : self.y_hi + 1, self.x_lo : self.x_hi + 1
            ]
            llr = 2.68 * s_in - 2.06 * (w_in - s_in)

            # Check whether expected droplet neighborhood shows signal vs IJTAG blackout vs mislocalization
            pred0_tmp = self._predict_grid(
                self._lag_beliefs[0], self._lag_boxes[0], intended_dx, intended_dy, valid_action, False
            )
            p0_box = self._box_from_prob(pred0_tmp)
            ry0 = max(0, min(p0_box.ya, self.prev_map_box.ya) - 2)
            ry1 = min(self.height - 1, max(p0_box.yb, self.prev_map_box.yb) + 2)
            rx0 = max(0, min(p0_box.xa, self.prev_map_box.xa) - 2)
            rx1 = min(self.width - 1, max(p0_box.xb, self.prev_map_box.xb) + 2)
            local_y_sum = int(np.sum(readout.y_tilde[ry0 : ry1 + 1, rx0 : rx1 + 1]))
            max_noise_px = max(0, int(0.15 * self.drop_w * self.drop_h))
            box_partially_blacked_out = not bool(
                np.all(readout.sense_mask[p0_box.ya : p0_box.yb + 1, p0_box.xa : p0_box.xb + 1])
            )
            coherent_droplet_visible = float(s_in.max()) >= max(0.8, 0.5 * self.drop_w * self.drop_h)
            if local_y_sum <= max_noise_px:
                if (not box_partially_blacked_out) and coherent_droplet_visible:
                    # Expected location is actively sensed empty while real droplet is visible elsewhere
                    reacquire = True
                elif np.any(readout.sense_mask[ry0 : ry1 + 1, rx0 : rx1 + 1]) or box_partially_blacked_out:
                    local_blackout = True
                    llr = 0.10 * llr

        # --- 2. Multi-Lag Filter Bank (d = 0 .. max_lag) ---
        n_lags = len(self._lag_beliefs)
        log_evidences = np.zeros(n_lags, dtype=np.float64)
        curr_time_beliefs: List[np.ndarray] = []
        prev_lag_boxes = list(self._lag_boxes)

        for d in range(n_lags):
            use_raw = d > 0
            if d == 0:
                lag_prior = self._predict_grid(
                    self._lag_beliefs[0],
                    self._lag_boxes[0],
                    intended_dx,
                    intended_dy,
                    valid_action,
                    True,
                    use_raw_health=False,
                )
            elif self._step_count <= d:
                # Ring buffer has not reached capacity d yet: readout still reflects t=0
                lag_prior = self._lag_beliefs[d].copy()
            else:
                # Advance lagged belief by action taken at t - d
                a_dx, a_dy, a_val = act_list[-(d + 1)]
                lag_prior = self._predict_grid(
                    self._lag_beliefs[d],
                    self._lag_boxes[d],
                    a_dx,
                    a_dy,
                    a_val,
                    True,
                    use_raw_health=True,
                )

            if llr is not None:
                eff_prior = (
                    (0.05 * lag_prior + 0.95 / float(lag_prior.size))
                    if reacquire
                    else lag_prior
                )
                log_joint = np.log(np.maximum(eff_prior, 1e-12)) + llr
                m_val = float(log_joint.max())
                exp_joint = np.exp(log_joint - m_val)
                z_sum = float(exp_joint.sum())
                log_evidences[d] = m_val + float(np.log(max(z_sum, 1e-12)))
                lag_post = exp_joint / max(z_sum, 1e-12)
            else:
                lag_post = lag_prior

            self._lag_beliefs[d] = lag_post
            self._lag_boxes[d] = self._box_from_prob(lag_post)

            # Roll lagged posterior forward through the remaining d actions to current time t
            rolled = lag_post
            r_box = self._lag_boxes[d]
            if d > 0:
                roll_actions = act_list if self._step_count <= d else act_list[-d:]
                for r_dx, r_dy, r_val in roll_actions:
                    rolled = self._predict_grid(
                        rolled, r_box, r_dx, r_dy, r_val, apply_diffusion=False, use_raw_health=use_raw
                    )
                    r_box = self._box_from_prob(rolled)
            curr_time_beliefs.append(rolled)

        # Update Bayesian posterior over readout lag d when an informative non-blackout move occurred
        obs_box = self._box_from_prob(llr) if llr is not None else self._prev_obs_box
        sensor_moved = obs_box != self._prev_obs_box
        self._prev_obs_box = obs_box
        stationary_stall = (not sensor_moved) and (obs_box == self.prev_map_box)
        allow_lag_update = sensor_moved or (
            (self.drop_w * self.drop_h > 1) and (not stationary_stall or self._step_count <= self.max_lag)
        )
        if (
            n_lags > 1
            and has_sensed_pixels
            and (not local_blackout)
            and valid_action
            and (intended_dx != 0 or intended_dy != 0)
            and allow_lag_update
        ):
            ev_rel = np.clip(log_evidences - float(log_evidences.max()), -2.5, 0.0)
            log_lp = 0.98 * np.log(np.maximum(self.lag_posterior, 1e-4)) + 0.70 * ev_rel
            log_lp -= float(log_lp.max())
            lp = np.exp(log_lp)
            lp = np.maximum(lp, 0.01)
            self.lag_posterior = lp / float(lp.sum())

        est_lag = int(np.argmax(self.lag_posterior))
        if est_lag > 0 and self._tentative_stall_coords:
            # Sensor was identified as delayed rather than stalled at t <= max_lag -> revert tentative penalties
            for ys_s, xs_s in self._tentative_stall_coords:
                self.physical_evidence_cap[ys_s, xs_s] = 1.0
                self.last_stall_map[ys_s, xs_s] = 0.0
                self.health_uncertainty[ys_s, xs_s] = 0.1
            self._tentative_stall_coords.clear()

        # Fuse multi-lag current-time beliefs
        fused = np.zeros_like(self.anchor_prob)
        for d in range(n_lags):
            fused += float(self.lag_posterior[d]) * curr_time_beliefs[d]
        f_sum = float(fused.sum())
        self.anchor_prob = (fused / f_sum) if f_sum > 0.0 else curr_time_beliefs[0]

        self.map_box = self._box_from_prob(self.anchor_prob)
        self._recompute_occupancy_belief()

        # Update pixel-level droplet anomaly tracker |Y_tilde - B_Y| on sensed non-blackout MCs
        if np.any(readout.sense_mask) and not local_blackout:
            # Compare Y_tilde against the lag-aligned occupancy for cleanest anomaly detection
            if est_lag == 0:
                ref_occ = self.droplet_occupancy_belief
            else:
                saved_occ = self.droplet_occupancy_belief
                tmp_prob = self.anchor_prob
                self.anchor_prob = self._lag_beliefs[est_lag]
                self._recompute_occupancy_belief()
                ref_occ = self.droplet_occupancy_belief
                self.anchor_prob = tmp_prob
                self.droplet_occupancy_belief = saved_occ
            discrep = np.abs(readout.y_tilde.astype(np.float32) - ref_occ)
            m = readout.sense_mask
            self.y_anomaly_ema[m] = (
                (1.0 - self.anomaly_ema_alpha) * self.y_anomaly_ema[m]
                + self.anomaly_ema_alpha * discrep[m]
            )

        # --- 3. Health Belief Huber Temporal Update & Staleness Uncertainty ---
        h_norm = readout.h_tilde.astype(np.float32) / float(1 << readout.health_bits)
        sensed = readout.sense_mask
        unsensed = ~sensed

        if np.any(sensed):
            innov = h_norm[sensed] - self.raw_health_belief[sensed]
            clipped_innov = np.clip(innov, -self.huber_clip, self.huber_clip)
            self.raw_health_belief[sensed] = np.clip(
                self.raw_health_belief[sensed] + self.health_ema_alpha * clipped_innov, 0.0, 1.0
            )
            self.health_belief[sensed] = self.raw_health_belief[sensed]
            inst_unc = np.clip(np.abs(innov) * 1.5, 0.0, 1.0)
            self.health_uncertainty[sensed] = (
                0.7 * self.health_uncertainty[sensed] + 0.3 * inst_unc
            )
        if np.any(unsensed):
            self.health_uncertainty[unsensed] = np.clip(
                self.health_uncertainty[unsensed] + self.staleness_rate, 0.0, 1.0
            )

        # --- 4. Delay-Aligned Motion-Residual Self-Diagnosis ---
        self.last_stall_map *= 0.80
        if has_sensed_pixels and not local_blackout:
            if est_lag == 0:
                self._diagnose_motion_residual(
                    self.prev_map_box, self.map_box, intended_dx, intended_dy, valid_action
                )
            elif self._step_count > est_lag and len(act_list) > est_lag:
                a_dx, a_dy, a_val = act_list[-(est_lag + 1)]
                self._diagnose_motion_residual(
                    prev_lag_boxes[est_lag], self._lag_boxes[est_lag], a_dx, a_dy, a_val
                )

        self.health_belief = np.minimum(self.raw_health_belief, self.physical_evidence_cap)
        return self.map_box

    def build_observation(self, goal: Box, hazard_bounds: Box) -> np.ndarray:
        """Build 6-channel belief observation tensor in [0, 1]^{H x W x 6}.

        Channels:
        - 0: Health belief B_H (masked by hazard_bounds)
        - 1: Health uncertainty / staleness U_H (masked by hazard_bounds)
        - 2: Droplet occupancy posterior belief B_Y
        - 3: Goal footprint mask delta_g
        - 4: Recent motion-residual stall map
        - 5: Droplet sensor anomaly EMA |Y_tilde - B_Y|
        """
        obs = np.zeros((self.height, self.width, 6), dtype=np.float32)
        ys = slice(hazard_bounds.ya, hazard_bounds.yb + 1)
        xs = slice(hazard_bounds.xa, hazard_bounds.xb + 1)

        obs[ys, xs, 0] = self.health_belief[ys, xs]
        obs[ys, xs, 1] = self.health_uncertainty[ys, xs]
        obs[:, :, 2] = self.droplet_occupancy_belief
        obs[goal.ya : goal.yb + 1, goal.xa : goal.xb + 1, 3] = 1.0
        obs[:, :, 4] = self.last_stall_map
        obs[:, :, 5] = self.y_anomaly_ema
        return obs
