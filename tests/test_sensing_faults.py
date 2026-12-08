"""Unit tests for the 4-layer MEDA sensing-fault physics channel & overlap actuation."""

from __future__ import annotations

import numpy as np

from drl_meda.action_space import Box, build_actuation_pattern
from drl_meda.config import BiochipConfig, DegradationConfig, SensingFaultConfig
from drl_meda.degradation import (
    create_health_state,
    inject_fault_clusters,
    sample_actuation_overlap_displacement,
    sample_stochastic_displacement,
)
from drl_meda.env import MEDARoutingEnv
from drl_meda.sensing_faults import (
    BENCHMARK_SCENARIO_NAMES,
    SenseMode,
    SensingChannel,
    localize_droplet,
    make_fault_preset,
    make_sense_mask,
    sample_domain_randomized_fault_config,
)


def test_clean_sensing_matches_legacy_env_exactly() -> None:
    bio = BiochipConfig(width=20, height=20)
    deg = DegradationConfig(fault_rate=0.1)
    env_legacy = MEDARoutingEnv(bio, deg, seed=77)
    env_clean_s = MEDARoutingEnv(bio, deg, seed=77, sensing_fault_cfg=SensingFaultConfig(enabled=False))

    o1, i1 = env_legacy.reset(seed=101)
    o2, i2 = env_clean_s.reset(seed=101)
    np.testing.assert_allclose(o1, o2)
    assert i1["droplet"] == i2["droplet"]

    for act in (0, 2, 4, 1, 3):
        o1, r1, t1, tr1, i1 = env_legacy.step(act)
        o2, r2, t2, tr2, i2 = env_clean_s.step(act)
        np.testing.assert_allclose(o1, o2)
        assert r1 == r2 and t1 == t2 and tr1 == tr2
        assert i1["droplet"] == i2["droplet"]


def test_overlap_actuation_matches_stochastic_when_aligned_and_stalls_when_misaligned() -> None:
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    deg = DegradationConfig()
    health = np.full((20, 20), 0.75, dtype=np.float32)
    drop = Box(5, 5, 8, 8)
    u_aligned = build_actuation_pattern(20, 20, drop, 2, 1)

    for _ in range(30):
        d1 = sample_stochastic_displacement(drop, 2, 1, health, deg, rng_a)
        d2 = sample_actuation_overlap_displacement(drop, u_aligned, 2, 1, health, deg, rng_b)
        assert d1 == d2

    # Misaligned actuation pattern far away from true droplet -> physical stall (0, 0)
    far_est = Box(14, 14, 17, 17)
    u_far = build_actuation_pattern(20, 20, far_est, 1, 0)
    rng_c = np.random.default_rng(99)
    for _ in range(10):
        assert sample_actuation_overlap_displacement(drop, u_far, 1, 0, health, deg, rng_c) == (0, 0)


def test_sensing_wear_degrades_sensed_mcs_only() -> None:
    rng = np.random.default_rng(0)
    deg = DegradationConfig(c_min=100.0, c_max=100.0, tau_min=0.5, tau_max=0.5)
    hs = create_health_state(12, 12, deg, rng)
    mask = make_sense_mask(12, 12, SenseMode.LOCAL_ROI, Box(4, 4, 5, 5), margin=1)
    hs.update_sensing_wear(mask, weight=50.0)
    # Sensed cells aged: 0.5^(50/100) = sqrt(0.5) ~ 0.7071; unsensed remain 1.0
    assert np.allclose(hs.aging_health[mask], np.sqrt(0.5), atol=1e-5)
    assert np.allclose(hs.aging_health[~mask], 1.0, atol=1e-6)


def test_localize_droplet_template_rejects_stuck_at_1_while_naive_bbox_fails() -> None:
    H, W = 30, 30
    bounds = Box(0, 0, W - 1, H - 1)
    true_drop = Box(4, 4, 7, 7)
    y = np.zeros((H, W), dtype=np.uint8)
    y[true_drop.ya : true_drop.yb + 1, true_drop.xa : true_drop.xb + 1] = 1
    # Inject a stuck-at-1 phantom pixel in opposite corner
    y[28, 28] = 1

    est_tmpl = localize_droplet(y, 4, 4, prev_box=true_drop, hazard_bounds=bounds, mode="template_match")
    est_naive = localize_droplet(y, 4, 4, prev_box=true_drop, hazard_bounds=bounds, mode="naive_bbox")

    assert est_tmpl == true_drop
    assert est_naive.manhattan_to(true_drop) >= 10


def test_all_four_fault_layers_and_presets_operate_cleanly() -> None:
    rng = np.random.default_rng(42)
    deg = DegradationConfig(fault_rate=0.15)
    hs = create_health_state(30, 30, deg, rng)
    start = Box(2, 2, 5, 5)
    goal = Box(22, 22, 25, 25)
    bounds = Box(0, 0, 29, 29)
    inject_fault_clusters(hs, 0.15, (2, 2), rng, bounds, start, goal)

    # Verify all 10 named presets + DR sampler produce valid readouts
    for name in BENCHMARK_SCENARIO_NAMES:
        cfg = make_fault_preset(name)
        ch = SensingChannel(cfg)
        ch.reset(hs, start, goal, bounds, rng, health_bits=8)
        ro1 = ch.observe(start, hs, 8, start, bounds, rng)
        ch.update_post_step(start, start.shift(2, 0), rng)
        ro2 = ch.observe(start.shift(2, 0), hs, 8, ro1.estimated_droplet, bounds, rng)
        assert ro2.y_tilde.shape == (30, 30)
        assert ro2.h_tilde.shape == (30, 30)
        assert ro2.true_h_fault_mask.shape == (30, 30)
        assert ro2.true_y_fault_mask.shape == (30, 30)

    # Verify adversarial spoofing hides dead MCs as max health
    adv_cfg = make_fault_preset("08_adversarial_spoof")
    ch_adv = SensingChannel(adv_cfg)
    st_adv = ch_adv.reset(hs, start, goal, bounds, rng, health_bits=8)
    assert np.any(st_adv.spoof_mask)
    ro_adv = ch_adv.observe(start, hs, 8, start, bounds, rng)
    assert np.all(ro_adv.h_tilde[st_adv.spoof_mask] == 255)
    assert np.all(ro_adv.true_h_fault_mask[st_adv.spoof_mask])

    # Verify readout delay lags by d cycles
    delay_cfg = SensingFaultConfig(enabled=True, readout_delay=2)
    ch_d = SensingChannel(delay_cfg)
    ch_d.reset(hs, start, goal, bounds, rng, health_bits=8)
    r0 = ch_d.observe(start, hs, 8, start, bounds, rng)
    r1 = ch_d.observe(start.shift(2, 0), hs, 8, start, bounds, rng)
    r2 = ch_d.observe(start.shift(4, 0), hs, 8, start, bounds, rng)
    r3 = ch_d.observe(start.shift(6, 0), hs, 8, start, bounds, rng)
    assert r0.estimated_droplet == start
    assert r1.estimated_droplet == start
    assert r2.estimated_droplet == start
    assert r3.estimated_droplet == start.shift(2, 0)

    # Verify DR sampler
    for _ in range(10):
        dr_cfg = sample_domain_randomized_fault_config(rng, active_sensing=True)
        assert isinstance(dr_cfg, SensingFaultConfig)


def test_m4_goal_confirmation_interlock_blocks_blind_skip_termination() -> None:
    bio = BiochipConfig(width=16, height=16, droplet_sizes=(2,))
    deg = DegradationConfig(fault_rate=0.0)
    s_cfg = SensingFaultConfig(
        enabled=True,
        selective_sensing_mode="active",
        require_goal_sense_confirmation=True,
        control_plane_coupling=True,
    )
    env = MEDARoutingEnv(
        biochip_cfg=bio,
        degradation_cfg=deg,
        unified_obs_size=None,
        seed=5,
        sensing_fault_cfg=s_cfg,
        use_belief_filter=True,
        active_sensing=True,
    )
    start = Box(4, 4, 5, 5)
    goal = Box(5, 4, 6, 5)  # 1 step East
    env.reset(options={"droplet_start": start.as_tuple(), "droplet_goal": goal.as_tuple(), "k_max": 10})

    # Force a SKIP (0) sensing action while stepping East (Action.E = 2) onto goal:
    # Interlock must auto-upgrade sense_mode from SKIP (0) -> LOCAL_ROI (1) and confirm goal!
    _, _, terminated, _, info = env.step((2, int(SenseMode.SKIP)))
    assert info["sense_mode"] == int(SenseMode.LOCAL_ROI)
    assert info["goal_requested_sensed"] is True
    assert terminated is True
    assert info["is_success"] is True
    assert info["false_termination"] is False

    # Now place a dead physical MC at (6, 4..5) and disable auto-upgrade by commanding North (not goal)
    # or test direct termination block when goal was not requested sensed:
    env.reset(options={"droplet_start": start.as_tuple(), "droplet_goal": goal.as_tuple(), "k_max": 10})
    env.health_state.injected_fault_mask[4:6, 6] = True
    # Even if droplet stalls physically, interlock ensures goal was scanned so belief filter sees stall!
    _, _, terminated2, _, info2 = env.step((2, int(SenseMode.SKIP)))
    assert info2["sense_mode"] == int(SenseMode.LOCAL_ROI)
    assert terminated2 is False
    assert info2["false_termination"] is False
