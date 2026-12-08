"""Phase B unit & integration tests: threshold reachability, circuit calibration, profiler & Spoofed Fig. 14."""

from __future__ import annotations

import numpy as np

from drl_meda.action_space import Box
from drl_meda.baselines import (
    FormalMDPPolicy,
    HealthAgnosticShortestPathPolicy,
    SensingAwareDRLPolicy,
)
from drl_meda.belief_filter import MEDABeliefFilter
from drl_meda.bioassays import build_fig14_task_t1_scenario
from drl_meda.circuit_calibration import (
    CMOSCircuitParams,
    calibrate_liang_2020_sensing_wear,
    circuit_corner_presets,
    derive_sensing_fault_config_from_circuit,
    profile_deployment_footprint,
)
from drl_meda.config import BiochipConfig, DegradationConfig, SensingFaultConfig
from drl_meda.degradation import (
    create_health_state,
    inject_fault_clusters,
    is_goal_reachable,
)
from drl_meda.model import MEDARecurrentPolicy
from drl_meda.sensing_faults import SensingChannel


def test_threshold_reachability_blocks_low_mean_frontier() -> None:
    """Under threshold=0.65, a 4x4 droplet cannot cross a frontier with 2 dead MCs (mean=0.5)."""
    bounds = Box(0, 0, 11, 7)
    start = Box(0, 2, 3, 5)
    goal = Box(8, 2, 11, 5)
    # Build a vertical wall at x=5 with 2 dead MCs in rows 2..5 (mean health = 0.5 < 0.65)
    # and completely dead rows outside rows 2..5
    fault_mask = np.zeros((8, 12), dtype=bool)
    fault_mask[:, 5] = True
    fault_mask[2:4, 5] = False  # 2 healthy, 2 dead in droplet rows [2..5] -> mean = 0.5

    # Legacy linear reachability accepts any partially healthy frontier (mean=0.5 > 0)
    assert is_goal_reachable(fault_mask, start, goal, bounds, min_frontier_health=0.0)
    # Threshold reachability at 0.65 rejects it
    assert not is_goal_reachable(fault_mask, start, goal, bounds, min_frontier_health=0.65)

    # inject_fault_clusters with min_frontier_health=0.65 guarantees threshold-solvable maps
    rng = np.random.default_rng(123)
    d_cfg = DegradationConfig(
        fault_rate=0.15,
        fault_cluster_size=(2, 2),
        transition_mode="threshold",
        transition_threshold=0.65,
    )
    hs = create_health_state(30, 30, d_cfg, rng)
    mask = inject_fault_clusters(
        hs,
        fault_rate=0.15,
        cluster_size=(2, 2),
        rng=rng,
        hazard_bounds=Box(0, 0, 29, 29),
        droplet_start=Box(1, 1, 4, 4),
        droplet_goal=Box(24, 24, 27, 27),
        min_frontier_health=0.65,
    )
    assert is_goal_reachable(
        mask,
        Box(1, 1, 4, 4),
        Box(24, 24, 27, 27),
        Box(0, 0, 29, 29),
        min_frontier_health=0.65,
    )


def test_circuit_calibration_monotonicity_and_corners() -> None:
    """Circuit physics parameters map monotonically to SensingFaultConfig parameters."""
    p_low = CMOSCircuitParams(delta_vth_mv=0.0, biofouling_dc_ff=0.0, hmu_sigma_c_nf=0.002)
    p_high_vth = CMOSCircuitParams(delta_vth_mv=450.0, biofouling_dc_ff=0.0, hmu_sigma_c_nf=0.002)
    p_high_foul = CMOSCircuitParams(delta_vth_mv=0.0, biofouling_dc_ff=20.0, hmu_sigma_c_nf=0.015)

    cfg_low, _ = derive_sensing_fault_config_from_circuit(p_low)
    cfg_vth, _ = derive_sensing_fault_config_from_circuit(p_high_vth)
    cfg_foul, _ = derive_sensing_fault_config_from_circuit(p_high_foul)

    assert cfg_vth.y_fn_prob > cfg_low.y_fn_prob
    assert cfg_foul.y_fp_prob > cfg_low.y_fp_prob
    assert cfg_foul.h_noise_std > cfg_low.h_noise_std

    corners = circuit_corner_presets()
    assert set(corners.keys()) == {"nominal_035um", "aged_bti_biofouled", "extreme_pvt_drift"}
    for name, cparam in corners.items():
        scfg, diag = derive_sensing_fault_config_from_circuit(cparam)
        assert scfg.enabled
        assert 0.0 <= scfg.y_fn_prob <= 0.45, name
        assert 0.0 <= scfg.y_fp_prob <= 0.45, name
        assert diag["tau_drop_ns"] > diag["tau_air_ns"]


def test_liang_2020_wear_calibration() -> None:
    """Liang-2020 calibration recovers target 94% sensing share and >4x ROI lifetime gain."""
    cal = calibrate_liang_2020_sensing_wear(30, 30, droplet_w=4, droplet_h=4, roi_margin=3)
    assert abs(cal["full_scan_sensing_wear_share"] - 0.94) < 1e-6
    assert 0.20 <= cal["calibrated_sensing_wear_weight"] <= 0.35
    assert cal["predicted_lifetime_extension_x"] > 4.0


def test_deployment_profiler_meets_realtime_budget() -> None:
    """Belief filter + recurrent DRL policy meets < 200 ms budget up to 180x180 on CPU."""
    net = MEDARecurrentPolicy(obs_shape=(30, 30, 6), num_actions=8, gru_hidden_size=128, active_sensing=True)
    pol = SensingAwareDRLPolicy(
        net,
        name="M4_Test",
        use_belief_filter=True,
        active_sensing=True,
        unified_obs_size=(30, 30),
        device="cpu",
    )
    prof = profile_deployment_footprint(
        {"M4_Test": pol, "Baseline": HealthAgnosticShortestPathPolicy()},
        chip_sizes=(30, 180),
        n_steps=5,
        warmup_steps=2,
        formal_mdp_sizes=(),
    )
    stats = prof["model_stats"]["M4_Test"]
    assert stats["num_params"] > 0
    assert stats["macs_per_step"] > 0
    assert stats["fp32_size_mb"] > 0.0
    assert prof["latency_by_policy"]["M4_Test"]["30x30"]["total_step_ms"] < 200.0
    assert prof["latency_by_policy"]["M4_Test"]["180x180"]["total_step_ms"] < 200.0


def test_spoofed_fig14_belief_filter_discovers_hidden_barrier() -> None:
    """Baseline & FormalMDP move blind into spoofed dead cell (5,4); Belief filter discovers it."""
    cfg, job, f14_mask = build_fig14_task_t1_scenario()
    d_cfg = DegradationConfig()
    rng = np.random.default_rng(7)
    hs = create_health_state(cfg.width, cfg.height, d_cfg, rng)
    hs.injected_fault_mask = f14_mask.copy()

    # Spoof the dead cluster (4,5)-(4,6) as completely healthy (H_tilde = 255)
    s_cfg = SensingFaultConfig(
        enabled=True,
        adversarial_spoof_clusters=2,
        control_plane_coupling=True,
    )
    chan = SensingChannel(s_cfg)
    chan.reset(hs, job.start, job.goal, job.hazard_bounds, rng=rng, health_bits=8)

    # Probe reads spoofed H_tilde[4,5] == 255 even though true_health[4,5] == 0
    r0 = chan.observe(
        true_droplet=job.start,
        health_state=hs,
        health_bits=8,
        prev_estimated_droplet=job.start,
        hazard_bounds=job.hazard_bounds,
        rng=np.random.default_rng(1),
    )
    assert r0.h_tilde[4, 5] == 255
    assert hs.true_health[4, 5] == 0.0

    # FormalMDP solves against spoofed H_tilde -> predicts clear path directly through (5,4)!
    mdp = FormalMDPPolicy(max_step=1, degradation_cfg=d_cfg)
    mdp.prepare_job(r0.h_tilde, 8, job.start, job.goal, job.hazard_bounds)
    base = HealthAgnosticShortestPathPolicy(max_step=1)

    at_barrier = Box(4, 4, 4, 4)
    assert base.select_step(r0.h_tilde, 8, at_barrier, job.goal, job.hazard_bounds) == (1, 0)
    assert mdp.select_step(r0.h_tilde, 8, at_barrier, job.goal, job.hazard_bounds) == (1, 0)

    # MEDABeliefFilter initialized on spoofed r0 believes (4,5) is healthy, then observes stall
    bf = MEDABeliefFilter(cfg.height, cfg.width, d_cfg, max_lag=1)
    bf.reset(at_barrier, job.hazard_bounds, r0)
    assert bf.health_belief[4, 5] > 0.9

    r1 = chan.observe(
        true_droplet=at_barrier,
        health_state=hs,
        health_bits=8,
        prev_estimated_droplet=at_barrier,
        hazard_bounds=job.hazard_bounds,
        rng=np.random.default_rng(2),
    )
    bf.update(r1, intended_dx=1, intended_dy=0, valid_action=True)
    assert bf.health_belief[4, 5] < 0.5
