"""Unified 4-layer MEDA sensing-fault physics channel, localization, and benchmark presets.

Models hardware-to-system sensing-layer faults in CMOS MEDA biochips:
- Layer 1 (Fluidic/Dielectric): dynamic & static biofouling, charge-trapping hysteresis,
  satellite micro-droplets, and partial-coverage boundary jitter.
- Layer 2 (Analog MC & HMU): sensing-path stuck-at-0/1, transient FN/FP flips, HMU additive
  noise, multiplicative gain & asymmetric false-healthy bias, stuck-high/low health sensors,
  and reduced ADC quantization bit-width.
- Layer 3 (Digital Scan-Chain / IJTAG): row-serpentine/row-major downstream stuck-at
  propagation, 1-MC scan-shift/delay errors, b-bit health word bit-flips (including MSB),
  and IJTAG sub-chain tile blackouts.
- Layer 4 (System / Security): multi-cycle readout latency, selective-sensing masks (for
  Liang et al. TCAD 2020 wear co-design), and adversarial false-healthy cluster spoofing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from functools import lru_cache
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from drl_meda.action_space import Box
from drl_meda.config import SensingFaultConfig
from drl_meda.degradation import BiochipHealthState


class SenseMode(IntEnum):
    """Selective sensing modes for active sensing co-design (M4)."""

    SKIP = 0       # Open-loop step: 0% MCs sensed (zero sensing wear, relies on prior/belief)
    LOCAL_ROI = 1  # Local window around estimated droplet (low sensing wear, Liang 2020)
    FULL_SCAN = 2  # Full hazard-zone array scan (full observability, maximum sensing wear)


@dataclass
class SensingReadout:
    """Single-cycle output of the MEDA sensing stack (corrupted + ground-truth diagnostics)."""

    y_tilde: np.ndarray           # uint8 [H, W] in {0, 1} corrupted droplet sensor map
    h_tilde: np.ndarray           # int32 [H, W] in {0..2^b - 1} corrupted quantized health
    health_bits: int              # Effective quantization bit-width b
    sense_mask: np.ndarray        # bool [H, W] MCs actively sensed this cycle
    estimated_droplet: Box        # Controller-localized droplet box from y_tilde
    true_h_fault_mask: np.ndarray # bool [H, W] ground-truth |H_tilde/2^b - D_true| > threshold
    true_y_fault_mask: np.ndarray # bool [H, W] ground-truth Y_tilde != Y_true
    localization_l1_err: int      # Manhattan error |delta_hat - delta_true|


@lru_cache(maxsize=32)
def build_scan_order(height: int, width: int, layout: str = "row_serpentine") -> Tuple[np.ndarray, np.ndarray]:
    """Return (ys, xs) flat scan-chain traversal indices for a W x H MEDA array."""
    ys = np.empty(height * width, dtype=np.int32)
    xs = np.empty(height * width, dtype=np.int32)
    idx = 0
    for y in range(height):
        col_iter = range(width) if (layout == "row_major" or y % 2 == 0) else range(width - 1, -1, -1)
        for x in col_iter:
            ys[idx] = y
            xs[idx] = x
            idx += 1
    return ys, xs


def box_sum_2d(grid: np.ndarray, box_h: int, box_w: int) -> np.ndarray:
    """Exact 2D sliding-window box sum via summed-area table in O(H*W).

    Returns array of shape (H - box_h + 1, W - box_w + 1) where entry [y, x] is
    sum(grid[y : y + box_h, x : x + box_w]).
    """
    arr = np.asarray(grid, dtype=np.float64)
    H, W = arr.shape
    sat = np.zeros((H + 1, W + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return sat[box_h:, box_w:] - sat[:-box_h, box_w:] - sat[box_h:, :-box_w] + sat[:-box_h, :-box_w]


def make_sense_mask(
    height: int,
    width: int,
    mode: SenseMode | str,
    center_box: Box,
    margin: int = 3,
    hazard_bounds: Box | None = None,
) -> np.ndarray:
    """Construct boolean MC sensing mask M_sens in {0, 1}^{H x W}."""
    mask = np.zeros((height, width), dtype=bool)
    if isinstance(mode, str):
        mode_map = {
            "skip": SenseMode.SKIP,
            "roi": SenseMode.LOCAL_ROI,
            "local_roi": SenseMode.LOCAL_ROI,
            "full": SenseMode.FULL_SCAN,
            "full_scan": SenseMode.FULL_SCAN,
            "active": SenseMode.FULL_SCAN,
        }
        mode = mode_map.get(mode.lower(), SenseMode.FULL_SCAN)

    if mode == SenseMode.SKIP:
        return mask

    if mode == SenseMode.FULL_SCAN:
        if hazard_bounds is not None:
            mask[hazard_bounds.ya : hazard_bounds.yb + 1, hazard_bounds.xa : hazard_bounds.xb + 1] = True
        else:
            mask[:, :] = True
        return mask

    # SenseMode.LOCAL_ROI
    x0 = max(0, center_box.xa - margin)
    x1 = min(width - 1, center_box.xb + margin)
    y0 = max(0, center_box.ya - margin)
    y1 = min(height - 1, center_box.yb + margin)
    if hazard_bounds is not None:
        x0 = max(x0, hazard_bounds.xa)
        x1 = min(x1, hazard_bounds.xb)
        y0 = max(y0, hazard_bounds.ya)
        y1 = min(y1, hazard_bounds.yb)
    if x0 <= x1 and y0 <= y1:
        mask[y0 : y1 + 1, x0 : x1 + 1] = True
    return mask


def localize_droplet(
    y_tilde: np.ndarray,
    drop_w: int,
    drop_h: int,
    prev_box: Box,
    hazard_bounds: Box,
    mode: str = "template_match",
    true_droplet: Box | None = None,
) -> Box:
    """Estimate droplet bounding box delta_hat from raw binary sensor matrix Y_tilde."""
    if mode == "oracle":
        if true_droplet is None:
            return prev_box
        return true_droplet

    H, W = y_tilde.shape
    x_lo = hazard_bounds.xa
    x_hi = hazard_bounds.xb - drop_w + 1
    y_lo = hazard_bounds.ya
    y_hi = hazard_bounds.yb - drop_h + 1
    if x_lo > x_hi or y_lo > y_hi:
        return prev_box

    if mode == "naive_bbox":
        sub = y_tilde[hazard_bounds.ya : hazard_bounds.yb + 1, hazard_bounds.xa : hazard_bounds.xb + 1]
        ys, xs = np.nonzero(sub)
        if ys.size == 0:
            return prev_box
        # Unprotected min/max bounding-box centroid (vulnerable to stuck-at-1 & biofouling)
        min_x, max_x = int(xs.min()) + hazard_bounds.xa, int(xs.max()) + hazard_bounds.xa
        min_y, max_y = int(ys.min()) + hazard_bounds.ya, int(ys.max()) + hazard_bounds.ya
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        xa = int(round(cx - 0.5 * (drop_w - 1)))
        ya = int(round(cy - 0.5 * (drop_h - 1)))
        xa = max(x_lo, min(x_hi, xa))
        ya = max(y_lo, min(y_hi, ya))
        return Box(xa, ya, xa + drop_w - 1, ya + drop_h - 1)

    if mode == "template_match":
        # Fast exact 2D sliding-window box overlap with mild continuity tie-breaker toward prev_box
        scores = box_sum_2d(y_tilde.astype(np.float64), drop_h, drop_w)
        sub_scores = scores[y_lo : y_hi + 1, x_lo : x_hi + 1]
        if float(sub_scores.max()) <= 0.0:
            return prev_box
        yy, xx = np.mgrid[y_lo : y_hi + 1, x_lo : x_hi + 1]
        l1 = np.abs(xx - prev_box.xa) + np.abs(yy - prev_box.ya)
        # Small continuity prior breaks ties cleanly without overriding real motion
        combined = sub_scores - 0.05 * l1
        flat_idx = int(np.argmax(combined))
        iy, ix = divmod(flat_idx, sub_scores.shape[1])
        xa = x_lo + ix
        ya = y_lo + iy
        return Box(xa, ya, xa + drop_w - 1, ya + drop_h - 1)

    raise ValueError(f"Unknown localizer_mode: {mode}")


@dataclass
class SensingFaultState:
    """Persistent hardware & dynamic sensing fault masks for a biochip episode/bioassay."""

    height: int
    width: int
    y_sa0: np.ndarray             # bool [H, W]
    y_sa1: np.ndarray             # bool [H, W]
    biofouling_mask: np.ndarray   # bool [H, W]
    hysteresis_map: np.ndarray    # float32 [H, W] probability/intensity of trailing ghost
    h_gain: np.ndarray            # float32 [H, W]
    h_bias: np.ndarray            # float32 [H, W]
    h_stuck_high: np.ndarray      # bool [H, W]
    h_stuck_low: np.ndarray       # bool [H, W]
    scan_break_mask: np.ndarray   # bool [H, W] downstream cells corrupted by scan stuck-at
    scan_break_val: int           # 0 or 1 forced value on scan_break_mask
    ijtag_blackout_mask: np.ndarray  # bool [H, W] tiles locked out by faulty IJTAG SIBs
    spoof_mask: np.ndarray        # bool [H, W] adversarially spoofed false-healthy cells
    last_sensed_y: np.ndarray     # uint8 [H, W] cached readout for selective sensing / lockout
    last_sensed_h: np.ndarray     # int32 [H, W] cached health for selective sensing / lockout
    y_delay_buf: Deque[np.ndarray] = field(default_factory=deque)
    h_delay_buf: Deque[np.ndarray] = field(default_factory=deque)
    mask_delay_buf: Deque[np.ndarray] = field(default_factory=deque)


class SensingChannel:
    """Simulates the full 4-layer MEDA sensing stack (Layers 1-4) with exact reproducibility."""

    def __init__(self, cfg: SensingFaultConfig | None = None) -> None:
        self.cfg = cfg or SensingFaultConfig()
        self.state: Optional[SensingFaultState] = None

    def reset(
        self,
        health_state: BiochipHealthState,
        droplet_start: Box,
        goal: Box,
        hazard_bounds: Box,
        rng: np.random.Generator,
        health_bits: int = 8,
    ) -> SensingFaultState:
        """Sample persistent hardware sensing faults for a chip/episode."""
        H, W = health_state.height, health_state.width
        cfg = self.cfg
        eff_bits = cfg.h_override_bits if cfg.h_override_bits is not None else health_bits
        max_h = (1 << eff_bits) - 1

        y_sa0 = np.zeros((H, W), dtype=bool)
        y_sa1 = np.zeros((H, W), dtype=bool)
        biofouling = np.zeros((H, W), dtype=bool)
        h_gain = np.ones((H, W), dtype=np.float32)
        h_bias = np.zeros((H, W), dtype=np.float32)
        h_stuck_high = np.zeros((H, W), dtype=bool)
        h_stuck_low = np.zeros((H, W), dtype=bool)
        scan_break_mask = np.zeros((H, W), dtype=bool)
        scan_break_val = 0
        ijtag_blackout = np.zeros((H, W), dtype=bool)
        spoof_mask = np.zeros((H, W), dtype=bool)

        if cfg.enabled:
            # Layer 1: Static initial biofouling (avoid exact start footprint so t=0 is well-posed)
            if cfg.static_biofouling_rate > 0.0:
                biofouling = rng.random((H, W)) < cfg.static_biofouling_rate
                biofouling[droplet_start.ya : droplet_start.yb + 1, droplet_start.xa : droplet_start.xb + 1] = False

            # Layer 2: Analog MC droplet stuck-at-0 / stuck-at-1 (mutually exclusive)
            if cfg.y_stuck_at_0_rate > 0.0 or cfg.y_stuck_at_1_rate > 0.0:
                u = rng.random((H, W))
                y_sa0 = u < cfg.y_stuck_at_0_rate
                y_sa1 = (u >= cfg.y_stuck_at_0_rate) & (u < cfg.y_stuck_at_0_rate + cfg.y_stuck_at_1_rate)

            # Layer 2: HMU gain/bias & stuck health sensors
            if cfg.h_gain_std > 0.0:
                h_gain = np.clip(rng.normal(1.0, cfg.h_gain_std, size=(H, W)), 0.5, 1.5).astype(np.float32)
            if cfg.h_bias_mean != 0.0 or cfg.h_bias_std > 0.0:
                h_bias = rng.normal(cfg.h_bias_mean, cfg.h_bias_std, size=(H, W)).astype(np.float32)
            if cfg.h_stuck_high_rate > 0.0 or cfg.h_stuck_low_rate > 0.0:
                uh = rng.random((H, W))
                h_stuck_high = uh < cfg.h_stuck_high_rate
                h_stuck_low = (uh >= cfg.h_stuck_high_rate) & (
                    uh < cfg.h_stuck_high_rate + cfg.h_stuck_low_rate
                )

            # Layer 3: Scan-chain downstream stuck-at fault along serpentine/row-major chain
            if cfg.scan_stuck_fault_prob > 0.0 and rng.random() < cfg.scan_stuck_fault_prob:
                ys, xs = build_scan_order(H, W, cfg.scan_chain_layout)
                n_cells = len(ys)
                seg_len = min(n_cells, max(2, int(rng.integers(3, max(4, cfg.scan_stuck_max_len + 1)))))
                start_idx = int(rng.integers(0, max(1, n_cells - seg_len + 1)))
                scan_break_val = int(rng.integers(0, 2))
                for k in range(start_idx, min(n_cells, start_idx + seg_len)):
                    scan_break_mask[ys[k], xs[k]] = True

            # Layer 3: IJTAG k x k sub-chain tile blackouts
            if cfg.ijtag_blackout_tiles > 0:
                ts = min(cfg.ijtag_tile_size, H, W)
                for _ in range(cfg.ijtag_blackout_tiles):
                    tx = int(rng.integers(0, max(1, W - ts + 1)))
                    ty = int(rng.integers(0, max(1, H - ts + 1)))
                    ijtag_blackout[ty : ty + ts, tx : tx + ts] = True

            # Layer 4: Adversarial false-healthy spoofing targeting injected dead clusters
            if cfg.adversarial_spoof_clusters > 0:
                dead_coords = np.argwhere(health_state.injected_fault_mask)
                if dead_coords.size > 0:
                    # Rank dead cells by proximity to the line segment connecting start and goal
                    sx = 0.5 * (droplet_start.xa + droplet_start.xb)
                    sy = 0.5 * (droplet_start.ya + droplet_start.yb)
                    gx = 0.5 * (goal.xa + goal.xb)
                    gy = 0.5 * (goal.ya + goal.yb)
                    mx, my = 0.5 * (sx + gx), 0.5 * (sy + gy)
                    dists = np.abs(dead_coords[:, 1] - mx) + np.abs(dead_coords[:, 0] - my)
                    order = np.argsort(dists)
                    spoofed_centers: List[Tuple[int, int]] = []
                    for idx in order:
                        cy, cx = int(dead_coords[idx, 0]), int(dead_coords[idx, 1])
                        if all(abs(cy - py) + abs(cx - px) >= 3 for py, px in spoofed_centers):
                            spoofed_centers.append((cy, cx))
                            y0, y1 = max(0, cy - 1), min(H - 1, cy + 1)
                            x0, x1 = max(0, cx - 1), min(W - 1, cx + 1)
                            spoof_mask[y0 : y1 + 1, x0 : x1 + 1] |= health_state.injected_fault_mask[
                                y0 : y1 + 1, x0 : x1 + 1
                            ]
                            if len(spoofed_centers) >= cfg.adversarial_spoof_clusters:
                                break

        # Initialize cached last-sensed arrays with clean initial snapshot (or full healthy)
        init_y = np.zeros((H, W), dtype=np.uint8)
        init_y[droplet_start.ya : droplet_start.yb + 1, droplet_start.xa : droplet_start.xb + 1] = 1
        init_h = np.full((H, W), max_h, dtype=np.int32)

        self.state = SensingFaultState(
            height=H,
            width=W,
            y_sa0=y_sa0,
            y_sa1=y_sa1,
            biofouling_mask=biofouling,
            hysteresis_map=np.zeros((H, W), dtype=np.float32),
            h_gain=h_gain,
            h_bias=h_bias,
            h_stuck_high=h_stuck_high,
            h_stuck_low=h_stuck_low,
            scan_break_mask=scan_break_mask,
            scan_break_val=scan_break_val,
            ijtag_blackout_mask=ijtag_blackout,
            spoof_mask=spoof_mask,
            last_sensed_y=init_y,
            last_sensed_h=init_h,
        )
        return self.state

    def update_post_step(
        self,
        prev_droplet: Box,
        new_droplet: Box,
        rng: np.random.Generator,
    ) -> None:
        """Update dynamic Layer 1 surface artifacts (biofouling & trailing hysteresis)."""
        if self.state is None or not self.cfg.enabled:
            return
        st = self.state
        cfg = self.cfg

        # Decay existing trailing hysteresis
        if cfg.hysteresis_prob > 0.0:
            st.hysteresis_map *= float(cfg.hysteresis_decay)
            st.hysteresis_map[st.hysteresis_map < 0.05] = 0.0

        # MCs vacated during this step
        if prev_droplet != new_droplet:
            prev_mask = np.zeros((st.height, st.width), dtype=bool)
            prev_mask[prev_droplet.ya : prev_droplet.yb + 1, prev_droplet.xa : prev_droplet.xb + 1] = True
            new_mask = np.zeros((st.height, st.width), dtype=bool)
            new_mask[new_droplet.ya : new_droplet.yb + 1, new_droplet.xa : new_droplet.xb + 1] = True
            vacated = prev_mask & (~new_mask)

            if cfg.hysteresis_prob > 0.0 and np.any(vacated):
                st.hysteresis_map[vacated] = np.maximum(
                    st.hysteresis_map[vacated], float(cfg.hysteresis_prob)
                )

            if cfg.biofouling_rate > 0.0 and np.any(vacated):
                fouled_now = vacated & (rng.random((st.height, st.width)) < cfg.biofouling_rate)
                st.biofouling_mask |= fouled_now

    def _apply_scan_shift(self, grid: np.ndarray, shift: int) -> np.ndarray:
        """Shift readout values by `shift` cells along the physical scan-chain order."""
        H, W = grid.shape
        ys, xs = build_scan_order(H, W, self.cfg.scan_chain_layout)
        flat = grid[ys, xs]
        shifted = np.roll(flat, shift)
        if shift > 0:
            shifted[:shift] = 0
        elif shift < 0:
            shifted[shift:] = 0
        out = np.empty_like(grid)
        out[ys, xs] = shifted
        return out

    def _apply_health_bit_flips(
        self, h_mat: np.ndarray, bits: int, prob: float, rng: np.random.Generator
    ) -> np.ndarray:
        """Flip individual bits in b-bit quantized health integers (captures heavy-tailed MSB flips)."""
        if prob <= 0.0:
            return h_mat
        out = h_mat.copy()
        for bit in range(bits):
            flip_mask = rng.random(out.shape) < prob
            if np.any(flip_mask):
                out[flip_mask] ^= (1 << bit)
        return np.clip(out, 0, (1 << bits) - 1)

    def observe(
        self,
        true_droplet: Box,
        health_state: BiochipHealthState,
        health_bits: int,
        prev_estimated_droplet: Box,
        hazard_bounds: Box,
        rng: np.random.Generator,
        sense_mask: np.ndarray | None = None,
    ) -> SensingReadout:
        """Generate a cycle's SensingReadout (Y_tilde, H_tilde, localized box, ground-truth fault masks)."""
        H, W = health_state.height, health_state.width
        cfg = self.cfg
        eff_bits = cfg.h_override_bits if (cfg.enabled and cfg.h_override_bits is not None) else health_bits
        levels = 1 << eff_bits
        max_h = levels - 1

        y_true = np.zeros((H, W), dtype=np.uint8)
        y_true[true_droplet.ya : true_droplet.yb + 1, true_droplet.xa : true_droplet.xb + 1] = 1

        if sense_mask is None:
            if cfg.enabled and cfg.selective_sensing_mode == "roi":
                sense_mask = make_sense_mask(
                    H, W, SenseMode.LOCAL_ROI, prev_estimated_droplet, cfg.selective_roi_margin, hazard_bounds
                )
            else:
                sense_mask = make_sense_mask(
                    H, W, SenseMode.FULL_SCAN, prev_estimated_droplet, cfg.selective_roi_margin, hazard_bounds
                )

        if not cfg.enabled or self.state is None:
            h_clean = health_state.quantized_health_matrix(eff_bits)
            d_true = health_state.true_health
            if self.state is not None and not np.all(sense_mask):
                y_merged = self.state.last_sensed_y.copy()
                h_merged = self.state.last_sensed_h.copy()
                y_merged[sense_mask] = y_true[sense_mask]
                h_merged[sense_mask] = h_clean[sense_mask]
                self.state.last_sensed_y = y_merged.copy()
                self.state.last_sensed_h = h_merged.copy()
                y_loc = (
                    y_merged * sense_mask.astype(np.uint8)
                    if (np.any(sense_mask) and np.any(y_merged[sense_mask]))
                    else y_merged
                )
                est_box = localize_droplet(
                    y_tilde=y_loc,
                    drop_w=true_droplet.width,
                    drop_h=true_droplet.height,
                    prev_box=prev_estimated_droplet,
                    hazard_bounds=hazard_bounds,
                    mode=cfg.localizer_mode,
                    true_droplet=true_droplet,
                )
                return SensingReadout(
                    y_tilde=y_merged,
                    h_tilde=h_merged,
                    health_bits=eff_bits,
                    sense_mask=sense_mask,
                    estimated_droplet=est_box,
                    true_h_fault_mask=np.abs(h_merged.astype(np.float32) / float(levels) - d_true)
                    > cfg.h_fault_err_threshold,
                    true_y_fault_mask=(y_merged != y_true),
                    localization_l1_err=est_box.manhattan_to(true_droplet),
                )
            if self.state is not None:
                self.state.last_sensed_y = y_true.copy()
                self.state.last_sensed_h = h_clean.copy()
            true_h_fault = np.abs(h_clean.astype(np.float32) / float(levels) - d_true) > cfg.h_fault_err_threshold
            return SensingReadout(
                y_tilde=y_true,
                h_tilde=h_clean,
                health_bits=eff_bits,
                sense_mask=sense_mask,
                estimated_droplet=true_droplet,
                true_h_fault_mask=true_h_fault,
                true_y_fault_mask=np.zeros((H, W), dtype=bool),
                localization_l1_err=0,
            )

        st = self.state

        # --- 1. Build Droplet Sensor Matrix Y_tilde (Layers 1 -> 2 -> 3) ---
        y_curr = y_true.copy()

        # Layer 1: Boundary partial-coverage jitter on droplet perimeter
        if cfg.boundary_jitter_prob > 0.0 and (true_droplet.width >= 2 or true_droplet.height >= 2):
            perim = np.zeros((H, W), dtype=bool)
            perim[true_droplet.ya, true_droplet.xa : true_droplet.xb + 1] = True
            perim[true_droplet.yb, true_droplet.xa : true_droplet.xb + 1] = True
            perim[true_droplet.ya : true_droplet.yb + 1, true_droplet.xa] = True
            perim[true_droplet.ya : true_droplet.yb + 1, true_droplet.xb] = True
            jitter_drop = perim & (rng.random((H, W)) < cfg.boundary_jitter_prob)
            y_curr[jitter_drop] = 0

        # Layer 1: Trailing hysteresis & biofouling residue
        if cfg.hysteresis_prob > 0.0:
            ghost = (st.hysteresis_map > 0.0) & (rng.random((H, W)) < st.hysteresis_map)
            y_curr[ghost] = 1
        if np.any(st.biofouling_mask):
            y_curr[st.biofouling_mask] = 1

        # Layer 1: Satellite micro-droplet artifact near droplet
        if cfg.satellite_prob > 0.0 and rng.random() < cfg.satellite_prob:
            sx = int(np.clip(true_droplet.xa + rng.integers(-3, true_droplet.width + 3), 0, W - 1))
            sy = int(np.clip(true_droplet.ya + rng.integers(-3, true_droplet.height + 3), 0, H - 1))
            y_curr[sy, sx] = 1

        # Layer 2: Transient FN / FP flips & persistent stuck-at-0 / stuck-at-1
        if cfg.y_fn_prob > 0.0:
            fn = (y_curr == 1) & (rng.random((H, W)) < cfg.y_fn_prob)
            y_curr[fn] = 0
        if cfg.y_fp_prob > 0.0:
            fp = (y_curr == 0) & (rng.random((H, W)) < cfg.y_fp_prob)
            y_curr[fp] = 1
        y_curr[st.y_sa1] = 1
        y_curr[st.y_sa0] = 0

        # --- 2. Build Health Matrix H_tilde (Layers 2 -> 3 -> 4) ---
        d_sensed = health_state.sensed_health.astype(np.float32)
        d_meas = st.h_gain * d_sensed + st.h_bias
        if cfg.h_noise_std > 0.0:
            d_meas = d_meas + rng.normal(0.0, cfg.h_noise_std, size=(H, W)).astype(np.float32)
        # Biofouling slightly elevates measured capacitance -> lowers apparent HMU health slightly
        if np.any(st.biofouling_mask):
            d_meas[st.biofouling_mask] -= 0.15
        d_meas = np.clip(d_meas, 0.0, 1.0)

        h_curr = np.clip(np.floor(levels * d_meas.astype(np.float64)).astype(np.int32), 0, max_h)
        h_curr[st.h_stuck_high] = max_h
        h_curr[st.h_stuck_low] = 0
        if np.any(st.spoof_mask):
            h_curr[st.spoof_mask] = max_h

        # Layer 3: Scan-chain bit-flips, downstream stuck-at, and 1-MC shift fault
        if cfg.h_bit_flip_prob > 0.0:
            h_curr = self._apply_health_bit_flips(h_curr, eff_bits, cfg.h_bit_flip_prob, rng)
        if np.any(st.scan_break_mask):
            y_curr[st.scan_break_mask] = np.uint8(st.scan_break_val)
            h_curr[st.scan_break_mask] = max_h if st.scan_break_val == 1 else 0
        if cfg.scan_shift_prob > 0.0 and rng.random() < cfg.scan_shift_prob:
            shift_dir = 1 if rng.random() < 0.5 else -1
            y_curr = self._apply_scan_shift(y_curr, shift_dir)
            h_curr = self._apply_scan_shift(h_curr, shift_dir)

        # Layer 3/4: Selective sensing mask & IJTAG tile blackout (unsensed MCs keep stale cache)
        eff_sense_mask = sense_mask & (~st.ijtag_blackout_mask)
        y_merged = st.last_sensed_y.copy()
        h_merged = st.last_sensed_h.copy()
        y_merged[eff_sense_mask] = y_curr[eff_sense_mask]
        h_merged[eff_sense_mask] = h_curr[eff_sense_mask]
        # Zero-out IJTAG blackout in Y so dead tiles don't leave permanent stale ghost droplets
        if np.any(st.ijtag_blackout_mask):
            y_merged[st.ijtag_blackout_mask] = 0
        st.last_sensed_y = y_merged.copy()
        st.last_sensed_h = h_merged.copy()

        # Layer 4: Multi-cycle readout delay ring buffer (synchronized across Y, H, and sense_mask)
        if cfg.readout_delay > 0:
            st.y_delay_buf.append(y_merged.copy())
            st.h_delay_buf.append(h_merged.copy())
            st.mask_delay_buf.append(eff_sense_mask.copy())
            if len(st.y_delay_buf) > cfg.readout_delay:
                y_out = st.y_delay_buf.popleft()
                h_out = st.h_delay_buf.popleft()
                mask_out = st.mask_delay_buf.popleft()
            else:
                y_out = st.y_delay_buf[0].copy()
                h_out = st.h_delay_buf[0].copy()
                mask_out = st.mask_delay_buf[0].copy()
        else:
            y_out = y_merged
            h_out = h_merged
            mask_out = eff_sense_mask

        y_loc = (
            y_out * mask_out.astype(np.uint8)
            if (np.any(mask_out) and not np.all(mask_out) and np.any(y_out[mask_out]))
            else y_out
        )
        est_box = localize_droplet(
            y_tilde=y_loc,
            drop_w=true_droplet.width,
            drop_h=true_droplet.height,
            prev_box=prev_estimated_droplet,
            hazard_bounds=hazard_bounds,
            mode=cfg.localizer_mode,
            true_droplet=true_droplet,
        )

        d_true = health_state.true_health
        true_h_fault = np.abs(h_out.astype(np.float32) / float(levels) - d_true) > cfg.h_fault_err_threshold
        true_y_fault = y_out != y_true
        loc_err = est_box.manhattan_to(true_droplet)

        return SensingReadout(
            y_tilde=y_out,
            h_tilde=h_out,
            health_bits=eff_bits,
            sense_mask=mask_out,
            estimated_droplet=est_box,
            true_h_fault_mask=true_h_fault,
            true_y_fault_mask=true_y_fault,
            localization_l1_err=loc_err,
        )


# ---------------------------------------------------------------------------
# Unified 10-Scenario Sensing-Fault Benchmark Presets & Domain Randomization
# ---------------------------------------------------------------------------

BENCHMARK_SCENARIO_NAMES: Tuple[str, ...] = (
    "01_clean",
    "02_health_noise_quant",
    "03_health_false_healthy",
    "04_droplet_stuck_at",
    "05_biofouling_hysteresis",
    "06_scan_chain_correlated",
    "07_ijtag_blackout_delay",
    "08_adversarial_spoof",
    "09_unified_moderate",
    "10_unified_severe_ood",
)


def make_fault_preset(
    name: str,
    localizer_mode: str = "template_match",
    selective_sensing_mode: str = "full",
) -> SensingFaultConfig:
    """Return a canonical SensingFaultConfig for one of the 10 benchmark scenarios."""
    if name == "01_clean":
        return SensingFaultConfig(enabled=False, localizer_mode=localizer_mode)

    if name == "02_health_noise_quant":
        return SensingFaultConfig(
            enabled=True,
            h_noise_std=0.08,
            h_gain_std=0.06,
            h_override_bits=4,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    if name == "03_health_false_healthy":
        return SensingFaultConfig(
            enabled=True,
            h_bias_mean=0.18,
            h_bias_std=0.05,
            h_stuck_high_rate=0.10,
            h_stuck_low_rate=0.02,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    if name == "04_droplet_stuck_at":
        return SensingFaultConfig(
            enabled=True,
            y_stuck_at_0_rate=0.05,
            y_stuck_at_1_rate=0.05,
            y_fn_prob=0.03,
            y_fp_prob=0.02,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    if name == "05_biofouling_hysteresis":
        return SensingFaultConfig(
            enabled=True,
            static_biofouling_rate=0.02,
            biofouling_rate=0.08,
            hysteresis_prob=0.35,
            hysteresis_decay=0.55,
            satellite_prob=0.15,
            boundary_jitter_prob=0.12,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    if name == "06_scan_chain_correlated":
        return SensingFaultConfig(
            enabled=True,
            scan_stuck_fault_prob=0.70,
            scan_stuck_max_len=14,
            scan_shift_prob=0.15,
            h_bit_flip_prob=0.015,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    if name == "07_ijtag_blackout_delay":
        return SensingFaultConfig(
            enabled=True,
            ijtag_blackout_tiles=2,
            ijtag_tile_size=6,
            readout_delay=1,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    if name == "08_adversarial_spoof":
        return SensingFaultConfig(
            enabled=True,
            adversarial_spoof_clusters=3,
            h_stuck_high_rate=0.05,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    if name == "09_unified_moderate":
        return SensingFaultConfig(
            enabled=True,
            static_biofouling_rate=0.015,
            biofouling_rate=0.04,
            hysteresis_prob=0.20,
            hysteresis_decay=0.5,
            satellite_prob=0.08,
            boundary_jitter_prob=0.08,
            y_stuck_at_0_rate=0.03,
            y_stuck_at_1_rate=0.03,
            y_fn_prob=0.02,
            y_fp_prob=0.01,
            h_noise_std=0.06,
            h_bias_mean=0.10,
            h_bias_std=0.04,
            h_stuck_high_rate=0.05,
            h_stuck_low_rate=0.02,
            h_override_bits=5,
            scan_stuck_fault_prob=0.35,
            scan_stuck_max_len=10,
            scan_shift_prob=0.08,
            h_bit_flip_prob=0.008,
            ijtag_blackout_tiles=1,
            ijtag_tile_size=5,
            readout_delay=0,
            adversarial_spoof_clusters=1,
            sensing_wear_weight=0.05,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    if name == "10_unified_severe_ood":
        return SensingFaultConfig(
            enabled=True,
            static_biofouling_rate=0.03,
            biofouling_rate=0.07,
            hysteresis_prob=0.30,
            hysteresis_decay=0.55,
            satellite_prob=0.12,
            boundary_jitter_prob=0.12,
            y_stuck_at_0_rate=0.05,
            y_stuck_at_1_rate=0.05,
            y_fn_prob=0.03,
            y_fp_prob=0.02,
            h_noise_std=0.10,
            h_bias_mean=0.15,
            h_bias_std=0.05,
            h_stuck_high_rate=0.08,
            h_stuck_low_rate=0.03,
            h_override_bits=4,
            scan_stuck_fault_prob=0.55,
            scan_stuck_max_len=14,
            scan_shift_prob=0.12,
            h_bit_flip_prob=0.015,
            ijtag_blackout_tiles=2,
            ijtag_tile_size=6,
            readout_delay=1,
            adversarial_spoof_clusters=2,
            sensing_wear_weight=0.10,
            localizer_mode=localizer_mode,
            selective_sensing_mode=selective_sensing_mode,  # type: ignore[arg-type]
        )

    raise ValueError(f"Unknown sensing fault preset: {name}. Valid: {BENCHMARK_SCENARIO_NAMES}")


def sample_domain_randomized_fault_config(
    rng: np.random.Generator,
    active_sensing: bool = False,
    localizer_mode: str = "template_match",
) -> SensingFaultConfig:
    """Sample a diverse per-episode SensingFaultConfig for robust DRL training (B1, M1-M4).

    Mixes clean episodes (15%), single-layer targeted fault episodes (45%), and
    unified multi-layer episodes (40%) while holding out `10_unified_severe_ood` as OOD.
    """
    u = float(rng.random())
    sel_mode = "active" if active_sensing else "full"
    wear = 0.05 if active_sensing else 0.03

    if u < 0.15:
        return SensingFaultConfig(
            enabled=active_sensing,
            sensing_wear_weight=wear,
            localizer_mode=localizer_mode,
            selective_sensing_mode=sel_mode,  # type: ignore[arg-type]
        )
    if u < 0.60:
        single_choices = (
            "02_health_noise_quant",
            "03_health_false_healthy",
            "04_droplet_stuck_at",
            "05_biofouling_hysteresis",
            "06_scan_chain_correlated",
            "07_ijtag_blackout_delay",
            "08_adversarial_spoof",
        )
        chosen = single_choices[int(rng.integers(0, len(single_choices)))]
        cfg = make_fault_preset(chosen, localizer_mode=localizer_mode, selective_sensing_mode=sel_mode)
        cfg.sensing_wear_weight = wear
        return cfg

    # Unified randomized combination (bounded at moderate severity so severe stays OOD)
    return SensingFaultConfig(
        enabled=True,
        static_biofouling_rate=float(rng.uniform(0.0, 0.02)),
        biofouling_rate=float(rng.uniform(0.0, 0.05)),
        hysteresis_prob=float(rng.uniform(0.0, 0.25)),
        hysteresis_decay=0.5,
        satellite_prob=float(rng.uniform(0.0, 0.10)),
        boundary_jitter_prob=float(rng.uniform(0.0, 0.10)),
        y_stuck_at_0_rate=float(rng.uniform(0.0, 0.04)),
        y_stuck_at_1_rate=float(rng.uniform(0.0, 0.04)),
        y_fn_prob=float(rng.uniform(0.0, 0.025)),
        y_fp_prob=float(rng.uniform(0.0, 0.015)),
        h_noise_std=float(rng.uniform(0.0, 0.08)),
        h_gain_std=float(rng.uniform(0.0, 0.06)),
        h_bias_mean=float(rng.uniform(0.0, 0.14)),
        h_bias_std=float(rng.uniform(0.0, 0.04)),
        h_stuck_high_rate=float(rng.uniform(0.0, 0.07)),
        h_stuck_low_rate=float(rng.uniform(0.0, 0.02)),
        h_override_bits=int(rng.choice([4, 5, 8])),
        scan_stuck_fault_prob=float(rng.uniform(0.0, 0.45)),
        scan_stuck_max_len=12,
        scan_shift_prob=float(rng.uniform(0.0, 0.10)),
        h_bit_flip_prob=float(rng.uniform(0.0, 0.01)),
        ijtag_blackout_tiles=int(rng.integers(0, 2)),
        ijtag_tile_size=5,
        readout_delay=int(rng.choice([0, 0, 1])),
        adversarial_spoof_clusters=int(rng.integers(0, 2)),
        sensing_wear_weight=wear,
        localizer_mode=localizer_mode,
        selective_sensing_mode=sel_mode,  # type: ignore[arg-type]
    )
