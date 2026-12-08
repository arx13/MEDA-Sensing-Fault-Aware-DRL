"""MC degradation physics, fault injection, and probabilistic transition model."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from drl_meda.action_space import Box
from drl_meda.config import DegradationConfig


@dataclass
class BiochipHealthState:
    """Tracks physical degradation, sensed health, actuation counts, and faults on a W x H chip."""

    width: int
    height: int
    tau: np.ndarray  # float32 [H, W]
    c: np.ndarray  # float32 [H, W]
    n_actuations: np.ndarray  # int32 [H, W]
    injected_fault_mask: np.ndarray  # bool [H, W] (sensed dead/degraded faults)
    inherent_defect_mask: np.ndarray  # bool [H, W] (unsensed physical defects, Sec. VI-C)
    inherent_defect_health: float = 0.0
    sensing_wear: np.ndarray = field(init=False)  # float32 [H, W] (sensing-induced wear, Liang 2020)
    aging_health: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.sensing_wear = np.zeros((self.height, self.width), dtype=np.float32)
        self.recompute_aging_health()

    def recompute_aging_health(self) -> None:
        """Compute D_ij^(n) = tau_ij^(n_eff_ij / c_ij) in [0, 1] (Sec. III-A + Liang 2020 wear)."""
        eff_n = self.n_actuations.astype(np.float64) + self.sensing_wear.astype(np.float64)
        exponents = eff_n / np.maximum(self.c.astype(np.float64), 1e-6)
        self.aging_health = np.power(self.tau.astype(np.float64), exponents).astype(np.float32)

    def update_actuations(self, actuation_pattern: np.ndarray) -> None:
        """Increment actuation counts n_ij using actuation matrix U and update D_ij."""
        if actuation_pattern.shape != (self.height, self.width):
            raise ValueError(
                f"Expected actuation pattern shape {(self.height, self.width)}, got {actuation_pattern.shape}"
            )
        mask = actuation_pattern > 0
        if not np.any(mask):
            return
        self.n_actuations[mask] += actuation_pattern[mask].astype(np.int32)
        eff_n = self.n_actuations[mask].astype(np.float64) + self.sensing_wear[mask].astype(np.float64)
        exponents = eff_n / np.maximum(self.c[mask].astype(np.float64), 1e-6)
        self.aging_health[mask] = np.power(self.tau[mask].astype(np.float64), exponents).astype(np.float32)

    def update_sensing_wear(self, sense_mask: np.ndarray, weight: float) -> None:
        """Apply sensing-induced charging/discharging wear to sensed MCs (Liang et al. TCAD 2020)."""
        if weight <= 0.0:
            return
        mask = np.asarray(sense_mask, dtype=bool)
        if mask.shape != (self.height, self.width):
            raise ValueError(
                f"Expected sense_mask shape {(self.height, self.width)}, got {mask.shape}"
            )
        if not np.any(mask):
            return
        self.sensing_wear[mask] += float(weight)
        eff_n = self.n_actuations[mask].astype(np.float64) + self.sensing_wear[mask].astype(np.float64)
        exponents = eff_n / np.maximum(self.c[mask].astype(np.float64), 1e-6)
        self.aging_health[mask] = np.power(self.tau[mask].astype(np.float64), exponents).astype(np.float32)

    @property
    def sensed_health(self) -> np.ndarray:
        """Health visible to on-board sensors (includes aging & injected faults, NOT inherent defects)."""
        d = self.aging_health.copy()
        d[self.injected_fault_mask] = 0.0
        return d

    @property
    def true_health(self) -> np.ndarray:
        """Physical health governing EWOD transitions (includes aging, injected faults, & inherent defects)."""
        d = self.aging_health.copy()
        d[self.inherent_defect_mask] = float(self.inherent_defect_health)
        d[self.injected_fault_mask] = 0.0
        return d

    def quantized_health_matrix(self, health_bits: int = 8) -> np.ndarray:
        """Compute b-bit quantized health matrix H^(n) in {0, ..., 2^b - 1}^{H x W} via Eq. (1)."""
        levels = 1 << health_bits
        raw = np.floor(levels * self.sensed_health.astype(np.float64)).astype(np.int32)
        return np.clip(raw, 0, levels - 1)


def create_health_state(
    width: int,
    height: int,
    cfg: DegradationConfig,
    rng: np.random.Generator,
    initial_n: np.ndarray | None = None,
) -> BiochipHealthState:
    """Sample degradation parameters (tau, c) and initialize chip health state."""
    tau = rng.uniform(cfg.tau_min, cfg.tau_max, size=(height, width)).astype(np.float32)
    c = rng.uniform(cfg.c_min, cfg.c_max, size=(height, width)).astype(np.float32)
    if initial_n is None:
        n_act = np.zeros((height, width), dtype=np.int32)
    else:
        n_act = np.asarray(initial_n, dtype=np.int32).copy()
    return BiochipHealthState(
        width=width,
        height=height,
        tau=tau,
        c=c,
        n_actuations=n_act,
        injected_fault_mask=np.zeros((height, width), dtype=bool),
        inherent_defect_mask=np.zeros((height, width), dtype=bool),
        inherent_defect_health=cfg.inherent_defect_health,
    )


def _is_droplet_position_viable(
    health: np.ndarray,
    xa: int,
    ya: int,
    w: int,
    h: int,
) -> bool:
    """Check whether a droplet footprint has non-zero health on at least one MC."""
    return bool(np.any(health[ya : ya + h, xa : xa + w] > 0.0))


def is_goal_reachable(
    fault_mask: np.ndarray,
    droplet_start: Box,
    droplet_goal: Box,
    hazard_bounds: Box,
    allow_unit_step: bool = True,
    min_frontier_health: float = 0.0,
) -> bool:
    """Verify whether droplet can reach goal from start under physical frontier constraints.

    When ``min_frontier_health <= 0.0`` (default linear mode), checks that the leading edge has at
    least one healthy MC (``np.any``), preserving exact legacy behavior. When
    ``min_frontier_health > 0.0`` (e.g. ``transition_mode == 'threshold'``), every intermediate
    leading frontier slice must satisfy ``mean(frontier) >= min_frontier_health`` so threshold pinning
    does not render the goal physically unreachable.
    """
    w = droplet_start.width
    h = droplet_start.height
    cap_x = max(1, w // 2) if allow_unit_step else (w // 2)
    cap_y = max(1, h // 2) if allow_unit_step else (h // 2)

    x_min, x_max = hazard_bounds.xa, hazard_bounds.xb - w + 1
    y_min, y_max = hazard_bounds.ya, hazard_bounds.yb - h + 1
    if x_min > x_max or y_min > y_max:
        return False

    healthy_i = (~fault_mask).astype(np.int32)
    chip_h, chip_w = healthy_i.shape
    col_cs = np.zeros((chip_h + 1, chip_w), dtype=np.int32)
    np.cumsum(healthy_i, axis=0, out=col_cs[1:])
    row_cs = np.zeros((chip_h, chip_w + 1), dtype=np.int32)
    np.cumsum(healthy_i, axis=1, out=row_cs[:, 1:])
    rect_cs = np.zeros((chip_h + 1, chip_w + 1), dtype=np.int32)
    rect_cs[1:, 1:] = np.cumsum(np.cumsum(healthy_i, axis=0), axis=1)

    visited = np.zeros((y_max - y_min + 1, x_max - x_min + 1), dtype=bool)
    queue: deque[Tuple[int, int]] = deque()
    sx, sy = droplet_start.xa, droplet_start.ya
    gx, gy = droplet_goal.xa, droplet_goal.ya
    queue.append((sx, sy))
    visited[sy - y_min, sx - x_min] = True

    step_choices_x = (1, cap_x) if cap_x > 1 else (1,)
    step_choices_y = (1, cap_y) if cap_y > 1 else (1,)
    use_threshold = min_frontier_health > 0.0
    h_f = float(h)
    w_f = float(w)

    while queue:
        cx, cy = queue.popleft()
        if cx == gx and cy == gy:
            return True
        for sx_dir in (-1, 0, 1):
            for sy_dir in (-1, 0, 1):
                if sx_dir == 0 and sy_dir == 0:
                    continue
                for mx in (step_choices_x if sx_dir != 0 else (0,)):
                    for my in (step_choices_y if sy_dir != 0 else (0,)):
                        nx = cx + sx_dir * mx
                        ny = cy + sy_dir * my
                        if not (x_min <= nx <= x_max and y_min <= ny <= y_max):
                            continue
                        if visited[ny - y_min, nx - x_min]:
                            continue
                        viable = True
                        if sx_dir != 0:
                            if use_threshold:
                                for r in range(1, mx + 1):
                                    fx = (cx + w + r - 1) if sx_dir > 0 else (cx - r)
                                    cnt = int(col_cs[ny + h, fx] - col_cs[ny, fx])
                                    if (cnt / h_f) < min_frontier_health:
                                        viable = False
                                        break
                            else:
                                fx = (cx + w + mx - 1) if sx_dir > 0 else (cx - mx)
                                if int(col_cs[ny + h, fx] - col_cs[ny, fx]) <= 0:
                                    viable = False
                        if viable and sy_dir != 0:
                            if use_threshold:
                                for r in range(1, my + 1):
                                    fy = (cy + h + r - 1) if sy_dir > 0 else (cy - r)
                                    cnt = int(row_cs[fy, nx + w] - row_cs[fy, nx])
                                    if (cnt / w_f) < min_frontier_health:
                                        viable = False
                                        break
                            else:
                                fy = (cy + h + my - 1) if sy_dir > 0 else (cy - my)
                                if int(row_cs[fy, nx + w] - row_cs[fy, nx]) <= 0:
                                    viable = False
                        if viable and (
                            int(
                                rect_cs[ny + h, nx + w]
                                - rect_cs[ny, nx + w]
                                - rect_cs[ny + h, nx]
                                + rect_cs[ny, nx]
                            )
                            > 0
                        ):
                            visited[ny - y_min, nx - x_min] = True
                            queue.append((nx, ny))
    return False


def inject_fault_clusters(
    health_state: BiochipHealthState,
    fault_rate: float,
    cluster_size: Tuple[int, int],
    rng: np.random.Generator,
    hazard_bounds: Box | None = None,
    droplet_start: Box | None = None,
    droplet_goal: Box | None = None,
    exclude_endpoints: bool = True,
    ensure_reachable: bool = True,
    max_attempts: int = 25,
    min_frontier_health: float = 0.0,
) -> np.ndarray:
    """Inject dead MC clusters (default 2x2 per Sec. V-B) into health_state.

    Returns the boolean fault mask [H, W].
    """
    H, W = health_state.height, health_state.width
    if fault_rate <= 0.0:
        health_state.injected_fault_mask[:] = False
        return health_state.injected_fault_mask

    bounds = hazard_bounds if hazard_bounds is not None else Box(0, 0, W - 1, H - 1)
    cw, ch = cluster_size
    zone_area = bounds.width * bounds.height
    target_cells = int(round(fault_rate * zone_area))

    forbidden = np.zeros((H, W), dtype=bool)
    if exclude_endpoints:
        if droplet_start is not None:
            forbidden[droplet_start.ya : droplet_start.yb + 1, droplet_start.xa : droplet_start.xb + 1] = True
        if droplet_goal is not None:
            forbidden[droplet_goal.ya : droplet_goal.yb + 1, droplet_goal.xa : droplet_goal.xb + 1] = True

    cand_xs = np.arange(bounds.xa, max(bounds.xa + 1, bounds.xb - cw + 2))
    cand_ys = np.arange(bounds.ya, max(bounds.ya + 1, bounds.yb - ch + 2))
    candidates = [(int(x), int(y)) for y in cand_ys for x in cand_xs]
    valid_candidates = [
        (x, y) for (x, y) in candidates if not np.any(forbidden[y : y + ch, x : x + cw])
    ]
    if not valid_candidates:
        valid_candidates = candidates

    n_attempts = max(max_attempts, 40) if min_frontier_health > 0.0 else max_attempts
    best_mask = np.zeros((H, W), dtype=bool)
    for _ in range(n_attempts):
        mask = np.zeros((H, W), dtype=bool)
        order = rng.permutation(len(valid_candidates))
        for idx in order:
            if int(mask[bounds.ya : bounds.yb + 1, bounds.xa : bounds.xb + 1].sum()) >= target_cells:
                break
            x, y = valid_candidates[idx]
            if np.all(mask[y : y + ch, x : x + cw]):
                continue
            mask[y : y + ch, x : x + cw] = True

        best_mask = mask
        if (
            not ensure_reachable
            or droplet_start is None
            or droplet_goal is None
            or is_goal_reachable(
                mask,
                droplet_start,
                droplet_goal,
                bounds,
                min_frontier_health=min_frontier_health,
            )
        ):
            break

    health_state.injected_fault_mask = best_mask
    return best_mask


def inject_inherent_defects(
    health_state: BiochipHealthState,
    defect_rate: float,
    rng: np.random.Generator,
    droplet_start: Box | None = None,
    droplet_goal: Box | None = None,
    exclude_endpoints: bool = True,
) -> np.ndarray:
    """Inject unobservable inherent defects (Sec. VI-C, ~5% on fabricated DMFBs)."""
    H, W = health_state.height, health_state.width
    mask = np.zeros((H, W), dtype=bool)
    if defect_rate <= 0.0:
        health_state.inherent_defect_mask = mask
        return mask

    forbidden = health_state.injected_fault_mask.copy()
    if exclude_endpoints:
        if droplet_start is not None:
            forbidden[droplet_start.ya : droplet_start.yb + 1, droplet_start.xa : droplet_start.xb + 1] = True
        if droplet_goal is not None:
            forbidden[droplet_goal.ya : droplet_goal.yb + 1, droplet_goal.xa : droplet_goal.xb + 1] = True

    available = np.argwhere(~forbidden)
    n_defects = min(int(round(defect_rate * H * W)), len(available))
    if n_defects > 0:
        chosen = rng.choice(len(available), size=n_defects, replace=False)
        for idx in chosen:
            y, x = available[idx]
            mask[y, x] = True

    health_state.inherent_defect_mask = mask
    return mask


def frontier_step_probability(
    frontier_health: np.ndarray,
    cfg: DegradationConfig,
) -> float:
    """Convert frontier MC health values into a single-step actuation success probability."""
    if frontier_health.size == 0:
        return 0.0
    mean_h = float(np.mean(frontier_health))
    mean_h = max(0.0, min(1.0, mean_h))
    if cfg.transition_mode == "linear":
        p = mean_h
    elif cfg.transition_mode == "power":
        p = mean_h ** cfg.transition_power
    elif cfg.transition_mode == "threshold":
        p = mean_h if mean_h >= cfg.transition_threshold else 0.0
    else:
        raise ValueError(f"Unknown transition_mode: {cfg.transition_mode}")
    return float(max(0.0, min(1.0, p)))


def sample_stochastic_displacement(
    droplet: Box,
    dx: int,
    dy: int,
    true_health: np.ndarray,
    cfg: DegradationConfig,
    rng: np.random.Generator,
) -> Tuple[int, int]:
    """Sample realized droplet movement (actual_dx, actual_dy) under probabilistic EWOD model.

    Each cardinal or ordinal step advances sequentially across its frontier slices in
    U = delta_next \\ delta. If all MCs in a frontier are healthy (1.0), movement is
    deterministic. Partial/degraded frontiers yield partial steps, axis slips, or stalls.
    """
    sx = 1 if dx > 0 else (-1 if dx < 0 else 0)
    sy = 1 if dy > 0 else (-1 if dy < 0 else 0)
    mx = abs(dx)
    my = abs(dy)

    target_ya = droplet.ya + dy
    target_yb = droplet.yb + dy
    target_xa = droplet.xa + dx
    target_xb = droplet.xb + dx

    kx = 0
    for r in range(1, mx + 1):
        xf = (droplet.xb + r) if sx > 0 else (droplet.xa - r)
        frontier = true_health[target_ya : target_yb + 1, xf]
        p_x = frontier_step_probability(frontier, cfg)
        if rng.random() < p_x:
            kx = r
        else:
            break

    ky = 0
    for r in range(1, my + 1):
        yf = (droplet.yb + r) if sy > 0 else (droplet.ya - r)
        frontier = true_health[yf, target_xa : target_xb + 1]
        p_y = frontier_step_probability(frontier, cfg)
        if rng.random() < p_y:
            ky = r
        else:
            break

    return sx * kx, sy * ky


def sample_actuation_overlap_displacement(
    true_droplet: Box,
    actuation_pattern: np.ndarray,
    intended_dx: int,
    intended_dy: int,
    true_health: np.ndarray,
    cfg: DegradationConfig,
    rng: np.random.Generator,
) -> Tuple[int, int]:
    """Sample physical displacement of true_droplet under an arbitrary actuation pattern U_hat.

    When U_hat was computed around true_droplet (aligned sensing), this is mathematically
    identical to sample_stochastic_displacement. When U_hat was computed around a mislocalized
    droplet estimate delta_hat != true_droplet, only MCs where U_hat > 0 generate EWOD force,
    yielding realistic stalls, reduced steps, or unintended perpendicular pull.
    """
    H, W = true_health.shape
    eff_health = true_health * (actuation_pattern > 0).astype(true_health.dtype)

    sx = 1 if intended_dx > 0 else (-1 if intended_dx < 0 else 0)
    sy = 1 if intended_dy > 0 else (-1 if intended_dy < 0 else 0)
    mx = abs(intended_dx)
    my = abs(intended_dy)

    # Check unintended perpendicular pull if intended axis displacement is 0 but misaligned U_hat
    # directly energizes an adjacent edge of the true droplet.
    if sx == 0:
        east_pull = (
            float(np.mean(eff_health[true_droplet.ya : true_droplet.yb + 1, true_droplet.xb + 1]))
            if true_droplet.xb + 1 < W
            else 0.0
        )
        west_pull = (
            float(np.mean(eff_health[true_droplet.ya : true_droplet.yb + 1, true_droplet.xa - 1]))
            if true_droplet.xa - 1 >= 0
            else 0.0
        )
        if east_pull > west_pull and east_pull > 0.0:
            sx, mx = 1, 1
        elif west_pull > east_pull and west_pull > 0.0:
            sx, mx = -1, 1

    if sy == 0:
        north_pull = (
            float(np.mean(eff_health[true_droplet.yb + 1, true_droplet.xa : true_droplet.xb + 1]))
            if true_droplet.yb + 1 < H
            else 0.0
        )
        south_pull = (
            float(np.mean(eff_health[true_droplet.ya - 1, true_droplet.xa : true_droplet.xb + 1]))
            if true_droplet.ya - 1 >= 0
            else 0.0
        )
        if north_pull > south_pull and north_pull > 0.0:
            sy, my = 1, 1
        elif south_pull > north_pull and south_pull > 0.0:
            sy, my = -1, 1

    target_ya = max(0, min(H - true_droplet.height, true_droplet.ya + sy * my))
    target_yb = target_ya + true_droplet.height - 1
    target_xa = max(0, min(W - true_droplet.width, true_droplet.xa + sx * mx))
    target_xb = target_xa + true_droplet.width - 1

    kx = 0
    for r in range(1, mx + 1):
        xf = (true_droplet.xb + r) if sx > 0 else (true_droplet.xa - r)
        if xf < 0 or xf >= W:
            break
        frontier = eff_health[target_ya : target_yb + 1, xf]
        p_x = frontier_step_probability(frontier, cfg)
        if rng.random() < p_x:
            kx = r
        else:
            break

    ky = 0
    for r in range(1, my + 1):
        yf = (true_droplet.yb + r) if sy > 0 else (true_droplet.ya - r)
        if yf < 0 or yf >= H:
            break
        frontier = eff_health[yf, target_xa : target_xb + 1]
        p_y = frontier_step_probability(frontier, cfg)
        if rng.random() < p_y:
            ky = r
        else:
            break

    return sx * kx, sy * ky


def rc_charging_voltage(
    t: np.ndarray | float,
    v_pp: float = 200.0,
    rc_tau: float = 1e-4,
) -> np.ndarray | float:
    """Compute electrode capacitor voltage V_C(t) = V_pp * (1 - exp(-t / RC)) (Sec. V-A)."""
    return v_pp * (1.0 - np.exp(-np.asarray(t) / rc_tau))


def ewod_force(
    capacitance: np.ndarray | float,
    v_c: np.ndarray | float,
    v_t: float = 130.0,
    dA_dx: float = 1.8e-3,
) -> np.ndarray | float:
    """Compute EWOD driving force F = 0.5 * C * (V_C - V_T)^2 * (dA/dx) (Sec. V-A)."""
    v_eff = np.maximum(np.asarray(v_c) - v_t, 0.0)
    return 0.5 * np.asarray(capacitance) * (v_eff ** 2) * dA_dx


def simulate_dmfb_degradation_curve(
    actuations: np.ndarray,
    tau_range: Tuple[float, float] = (0.5, 0.7),
    c_range: Tuple[float, float] = (500.0, 800.0),
    c0_nf: float = 0.17,
    c_slope_nf_per_act: float = 5e-5,
    v_pp: float = 200.0,
    v_t: float = 130.0,
    charge_time_ratio: float = 2.8,
    electrode_area_m2: float = 2.5e-6,
    electrode_width_m: float = 2.0e-3,
    n_chips: int = 5,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Generate capacitance increase & EWOD force degradation curves matching Sec. V-A / Fig. 6."""
    rng = np.random.default_rng(seed)
    n_pts = len(actuations)
    cap_nf = np.zeros((n_chips, n_pts), dtype=np.float64)
    force_mn = np.zeros((n_chips, n_pts), dtype=np.float64)
    health = np.zeros((n_chips, n_pts), dtype=np.float64)

    for chip_idx in range(n_chips):
        tau = rng.uniform(*tau_range)
        c_param = rng.uniform(*c_range)
        noise_scale = rng.uniform(0.96, 1.04)
        c_vals = c0_nf + c_slope_nf_per_act * noise_scale * actuations
        # Charging time increases with capacitance, reducing effective V_C under fixed pulse width
        rc_ratio = charge_time_ratio * (c0_nf / c_vals)
        v_c = v_pp * (1.0 - np.exp(-rc_ratio))
        # Capacitance per unit area (F/m^2) * electrode width (m) gives N; * 1e3 gives mN (~0.19-0.23 mN)
        c_per_area = (c_vals * 1e-9) / electrode_area_m2
        f_vals = ewod_force(c_per_area, v_c, v_t=v_t, dA_dx=electrode_width_m) * 1e3
        # Add minor measurement jitter consistent with oscilloscope data in Fig. 6
        f_vals *= rng.normal(1.0, 0.008, size=n_pts)
        d_vals = np.power(tau, actuations / c_param)
        cap_nf[chip_idx] = c_vals
        force_mn[chip_idx] = f_vals
        health[chip_idx] = d_vals

    return {
        "actuations": actuations,
        "capacitance_nf": cap_nf,
        "force_mn": force_mn,
        "health_d": health,
    }
