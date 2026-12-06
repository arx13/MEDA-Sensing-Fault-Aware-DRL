"""Unit tests for MC degradation Eq. (1), fault injection, and EWOD transition physics."""

import numpy as np

from drl_meda.action_space import Box
from drl_meda.config import DegradationConfig
from drl_meda.degradation import (
    create_health_state,
    inject_fault_clusters,
    inject_inherent_defects,
    is_goal_reachable,
    sample_stochastic_displacement,
    simulate_dmfb_degradation_curve,
)


def test_eq1_health_quantization_and_update() -> None:
    cfg = DegradationConfig(tau_min=0.6, tau_max=0.6, c_min=500.0, c_max=500.0, health_bits=8)
    rng = np.random.default_rng(0)
    hs = create_health_state(10, 10, cfg, rng)

    h0 = hs.quantized_health_matrix(8)
    assert h0.min() == 255 and h0.max() == 255

    u = np.zeros((10, 10), dtype=np.uint8)
    u[2:4, 3:5] = 1
    for _ in range(500):
        hs.update_actuations(u)

    # After 500 actuations with c=500, tau=0.6 -> D = 0.6 -> H = floor(256 * 0.6) = 153
    assert np.isclose(hs.aging_health[2, 3], 0.6, atol=1e-4)
    assert hs.quantized_health_matrix(8)[2, 3] == int(np.floor(256 * 0.6))
    assert hs.quantized_health_matrix(8)[0, 0] == 255


def test_inherent_defects_hidden_from_sensed_health() -> None:
    cfg = DegradationConfig(inherent_defect_rate=0.1, inherent_defect_health=0.0)
    rng = np.random.default_rng(7)
    hs = create_health_state(10, 10, cfg, rng)
    mask = inject_inherent_defects(hs, 0.1, rng)
    assert int(mask.sum()) == 10
    # Sensed health remains 1.0, while true physical health drops to 0.0 on defective MCs
    assert np.allclose(hs.sensed_health, 1.0)
    assert np.all(hs.true_health[mask] == 0.0)
    assert np.all(hs.true_health[~mask] == 1.0)


def test_fault_clusters_2x2_and_reachability() -> None:
    cfg = DegradationConfig(fault_rate=0.20, fault_cluster_size=(2, 2))
    rng = np.random.default_rng(123)
    hs = create_health_state(30, 30, cfg, rng)
    start = Box(2, 2, 4, 4)
    goal = Box(25, 25, 27, 27)
    bounds = Box(0, 0, 29, 29)
    mask = inject_fault_clusters(
        hs,
        fault_rate=0.20,
        cluster_size=(2, 2),
        rng=rng,
        hazard_bounds=bounds,
        droplet_start=start,
        droplet_goal=goal,
        exclude_endpoints=True,
        ensure_reachable=True,
    )
    assert not np.any(mask[start.ya : start.yb + 1, start.xa : start.xb + 1])
    assert not np.any(mask[goal.ya : goal.yb + 1, goal.xa : goal.xb + 1])
    assert is_goal_reachable(mask, start, goal, bounds)
    assert mask.mean() >= 0.18


def test_stochastic_transition_healthy_dead_and_slip() -> None:
    cfg = DegradationConfig()
    rng = np.random.default_rng(1)
    droplet = Box(2, 2, 4, 4)  # 3x3

    # 1. Fully healthy -> deterministic displacement
    healthy = np.ones((10, 10), dtype=np.float32)
    assert sample_stochastic_displacement(droplet, 1, 1, healthy, cfg, rng) == (1, 1)

    # 2. Dead East frontier (x=5) -> x stalls, y still moves if North is healthy
    east_dead = np.ones((10, 10), dtype=np.float32)
    east_dead[3:6, 5] = 0.0
    dx, dy = sample_stochastic_displacement(droplet, 1, 1, east_dead, cfg, rng)
    assert dx == 0
    assert dy in (0, 1)

    # 3. Pure East onto dead East frontier -> guaranteed stall (0, 0)
    east_card_dead = np.ones((10, 10), dtype=np.float32)
    east_card_dead[2:5, 5] = 0.0
    assert sample_stochastic_displacement(droplet, 1, 0, east_card_dead, cfg, rng) == (0, 0)


def test_dmfb_rc_and_ewod_force_degradation_curve() -> None:
    acts = np.array([0.0, 400.0, 800.0, 1200.0])
    data = simulate_dmfb_degradation_curve(acts, seed=0)
    mean_c = data["capacitance_nf"].mean(axis=0)
    mean_f = data["force_mn"].mean(axis=0)
    assert np.all(np.diff(mean_c) > 0.0)  # Capacitance increases with actuations
    assert np.all(np.diff(mean_f) < 0.0)  # EWOD force decreases with actuations
