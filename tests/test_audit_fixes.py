"""Regression tests verifying all pre-Phase-C audit fixes and optimizations."""

from __future__ import annotations

import time

import numpy as np

from drl_meda.action_space import Box
from drl_meda.baselines import DRLRoutingPolicy, SensingAwareDRLPolicy
from drl_meda.belief_filter import MEDABeliefFilter
from drl_meda.config import BiochipConfig, DegradationConfig, PPOConfig, RewardConfig, SensingFaultConfig
from drl_meda.degradation import create_health_state
from drl_meda.model import MEDACnnPolicy, MEDARecurrentPolicy
from drl_meda.observation import resize_observation_mixed
from drl_meda.ppo import train_sensing_aware_ppo
from drl_meda.sensing_benchmark import evaluate_policy_on_scenario
from drl_meda.sensing_faults import SenseMode, SensingChannel, make_sense_mask


def test_resize_observation_mixed_vectorized_matches_exact_block_max() -> None:
    """Vectorized integer-scale mixed resizing preserves block maxima and runs fast on 180x180."""
    rng = np.random.default_rng(11)
    obs = rng.uniform(0.0, 0.2, size=(180, 180, 6)).astype(np.float32)
    # Plant localized 1-pixel spikes in max-pool channels (1, 4, 5)
    obs[7, 13, 1] = 0.99
    obs[125, 67, 4] = 1.0
    obs[179, 179, 5] = 0.95

    t0 = time.perf_counter()
    for _ in range(5):
        out = resize_observation_mixed(obs, (30, 30), max_pool_channels=(1, 4, 5))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    assert out.shape == (30, 30, 6)
    # (7 // 6 = 1, 13 // 6 = 2), (125 // 6 = 20, 67 // 6 = 11), (179 // 6 = 29, 179 // 6 = 29)
    assert np.isclose(out[1, 2, 1], 0.99, atol=1e-5)
    assert np.isclose(out[20, 11, 4], 1.0, atol=1e-5)
    assert np.isclose(out[29, 29, 5], 0.95, atol=1e-5)
    assert elapsed_ms < 5.0


def test_sensing_channel_delay_buffers_sense_mask_and_clean_skip_no_leak() -> None:
    """SensingChannel syncs sense_mask with readout_delay and does not leak new Y under clean SKIP."""
    bounds = Box(0, 0, 11, 11)
    start = Box(2, 2, 4, 4)
    goal = Box(8, 8, 10, 10)
    moved = Box(4, 2, 6, 4)
    deg = DegradationConfig()
    rng = np.random.default_rng(3)
    hs = create_health_state(12, 12, deg, rng)

    # 1. Clean mode with SKIP must hold last_sensed snapshot instead of leaking moved droplet
    clean_ch = SensingChannel(SensingFaultConfig(enabled=False))
    clean_ch.reset(hs, start, goal, bounds, rng, health_bits=8)
    full_m = make_sense_mask(12, 12, SenseMode.FULL_SCAN, start)
    skip_m = make_sense_mask(12, 12, SenseMode.SKIP, moved)
    ro0 = clean_ch.observe(start, hs, 8, start, bounds, rng, sense_mask=full_m)
    assert ro0.estimated_droplet == start
    ro1 = clean_ch.observe(moved, hs, 8, start, bounds, rng, sense_mask=skip_m)
    assert ro1.estimated_droplet == start  # Did NOT leak unscanned move at `moved`!

    # 2. Delayed readout buffers sense_mask in lockstep with y_tilde / h_tilde
    delay_ch = SensingChannel(SensingFaultConfig(enabled=True, readout_delay=1))
    delay_ch.reset(hs, start, goal, bounds, rng, health_bits=8)
    _ = delay_ch.observe(start, hs, 8, start, bounds, rng, sense_mask=full_m)  # t=0: FULL
    r1 = delay_ch.observe(moved, hs, 8, start, bounds, rng, sense_mask=skip_m)  # t=1: emits t=0 FULL!
    assert np.all(r1.sense_mask == full_m)
    r2 = delay_ch.observe(moved, hs, 8, moved, bounds, rng, sense_mask=full_m)  # t=2: emits t=1 SKIP!
    assert np.all(r2.sense_mask == skip_m)


def test_evaluate_policy_on_scenario_static_roi_and_clean_belief() -> None:
    """evaluate_policy_on_scenario honors fixed_sense_mode=LOCAL_ROI and initializes clean readouts."""
    b_cfg = BiochipConfig(width=30, height=30)
    d_cfg = DegradationConfig(fault_rate=0.10, ensure_reachable=True)
    net = MEDARecurrentPolicy(obs_shape=(30, 30, 6), num_actions=8, gru_hidden_size=64, use_belief_filter=True)
    pol_roi = SensingAwareDRLPolicy(
        net,
        name="M3_Static_ROI",
        use_belief_filter=True,
        active_sensing=False,
        deterministic=False,
        degradation_cfg=d_cfg,
        fixed_sense_mode=SenseMode.LOCAL_ROI,
    )
    m_clean = evaluate_policy_on_scenario(
        pol_roi, "01_clean", b_cfg, d_cfg, n_episodes=4, seed=42
    )
    # Single-job eval must scan LOCAL_ROI (< 45% of 30x30 array) instead of silently doing 100%
    assert m_clean["mean_sense_frac"] < 0.45
    assert m_clean["mean_loc_err"] >= 0.0


def test_drl_routing_policy_select_step_resized_and_reproducible_rng() -> None:
    """DRLRoutingPolicy handles unified_obs_size without AttributeError; seeded policies reproduce identically."""
    cnn3 = MEDACnnPolicy(obs_shape=(30, 30, 3), num_actions=8)
    drl = DRLRoutingPolicy(cnn3, unified_obs_size=(30, 30), deterministic=False, seed=99)
    h = np.full((60, 60), 255, dtype=np.int32)
    step = drl.select_step(h, 8, Box(2, 2, 5, 5), Box(50, 50, 53, 53), Box(0, 0, 59, 59))
    assert len(step) == 2

    net6 = MEDACnnPolicy(obs_shape=(30, 30, 6), num_actions=8)
    p1 = SensingAwareDRLPolicy(net6, use_belief_filter=True, deterministic=False)
    p2 = SensingAwareDRLPolicy(net6, use_belief_filter=True, deterministic=False)
    b_cfg = BiochipConfig(width=30, height=30)
    d_cfg = DegradationConfig(fault_rate=0.10, ensure_reachable=True)
    m1 = evaluate_policy_on_scenario(p1, "04_droplet_stuck_at", b_cfg, d_cfg, n_episodes=4, seed=777)
    m2 = evaluate_policy_on_scenario(p2, "04_droplet_stuck_at", b_cfg, d_cfg, n_episodes=4, seed=777)
    assert m1["success_rate"] == m2["success_rate"]
    assert m1["mean_cycles"] == m2["mean_cycles"]


def test_recurrent_ppo_dynamic_aux_shape_cosine_lr_and_pretrained_transfer() -> None:
    """train_sensing_aware_ppo supports native non-30x30 aux heads, remainder chunks, cosine LR & GRU transfer."""
    b_cfg = BiochipConfig(width=12, height=9, droplet_sizes=(1,), allow_unit_droplet=True)
    d_cfg = DegradationConfig(fault_rate=0.05, fault_cluster_size=(1, 1), ensure_reachable=True)
    ppo_cfg = PPOConfig(
        arch="hybrid",
        unified_obs_size=None,  # native 9x12 -> aux_spatial_size (3, 4)!
        use_belief_filter=True,
        use_asymmetric_critic=False,  # exercises non-asym 6-ch critic warm-start (0, 2, 3)
        use_aux_fault_head=True,
        gru_hidden_size=64,
        rollout_steps=20,  # 20 % seq_len(16) != 0 -> exercises remainder chunk path!
        seq_len=16,
        n_envs=2,
        steps_per_epoch=40,
        minibatch_size=16,
        eval_episodes_per_epoch=4,
        lr_init=3e-4,
        lr_min=1e-5,
        lr_schedule="cosine",
        seed=5,
        device="cpu",
    )
    cnn3 = MEDACnnPolicy(obs_shape=(9, 12, 3), num_actions=8)
    pol1, hist1 = train_sensing_aware_ppo(
        b_cfg, d_cfg, RewardConfig(), ppo_cfg, n_epochs=2, init_from_cnn=cnn3, verbose=False
    )
    assert isinstance(pol1, MEDARecurrentPolicy)
    assert pol1.aux_spatial_size == (3, 4)
    # Cosine LR must decay across epochs even when success_rate < 0.99
    assert hist1.epochs[-1].learning_rate < ppo_cfg.lr_init

    # Recurrent -> recurrent transfer via pretrained_policy
    pol2, _ = train_sensing_aware_ppo(
        b_cfg, d_cfg, RewardConfig(), ppo_cfg, n_epochs=1, pretrained_policy=pol1, verbose=False
    )
    assert isinstance(pol2, MEDARecurrentPolicy)


def test_dmfb_spoofed_belief_filter_no_false_lag_termination() -> None:
    """Repeated stalls on 1x1 DMFB do not hallucinate readout_delay > 0."""
    bounds = Box(0, 0, 11, 8)
    start = Box(4, 4, 4, 4)
    goal = Box(9, 4, 9, 4)
    deg = DegradationConfig()
    rng = np.random.default_rng(1)
    hs = create_health_state(12, 9, deg, rng)
    hs.injected_fault_mask[4, 5] = True

    s_cfg = SensingFaultConfig(enabled=True, adversarial_spoof_clusters=1, control_plane_coupling=True)
    ch = SensingChannel(s_cfg)
    ch.reset(hs, start, goal, bounds, rng, health_bits=8)
    r0 = ch.observe(start, hs, 8, start, bounds, rng)

    bf = MEDABeliefFilter(9, 12, deg, max_lag=2)
    bf.reset(start, bounds, r0)
    for step in range(4):
        ro = ch.observe(start, hs, 8, start, bounds, np.random.default_rng(step + 10))
        est = bf.update(ro, intended_dx=1, intended_dy=0, valid_action=True)
        assert est == start
        assert int(np.argmax(bf.lag_posterior)) == 0


def test_dmfb_1x1_diagonal_stall_never_hallucinates_phantom_droplet() -> None:
    """1x1 diagonal stall stays locked on sensed pixel and active chip re-acquires after perturbation."""
    bounds = Box(0, 0, 11, 8)
    start = Box(3, 1, 3, 1)
    goal = Box(10, 7, 10, 7)
    deg = DegradationConfig()
    rng = np.random.default_rng(79)
    hs = create_health_state(12, 9, deg, rng)
    hs.injected_fault_mask[2, 4] = True

    s_cfg = SensingFaultConfig(enabled=True, adversarial_spoof_clusters=1, control_plane_coupling=True)
    ch = SensingChannel(s_cfg)
    ch.reset(hs, start, goal, bounds, rng, health_bits=8)
    r0 = ch.observe(start, hs, 8, start, bounds, rng)

    bf = MEDABeliefFilter(9, 12, deg, max_lag=2)
    bf.reset(start, bounds, r0)
    for step in range(10):
        ro = ch.observe(start, hs, 8, start, bounds, np.random.default_rng(100 + step))
        est = bf.update(ro, intended_dx=1, intended_dy=1, valid_action=True)
        assert est == start, f"Hallucinated est={est} on step {step}"

    # Verify re-acquisition when anchor prior is elsewhere while full array is actively sensed
    bf.anchor_prob.fill(1e-9)
    bf.anchor_prob[6, 9] = 1.0
    bf._lag_beliefs[0] = bf.anchor_prob.copy()
    bf._lag_boxes[0] = Box(9, 6, 9, 6)
    bf.map_box = Box(9, 6, 9, 6)
    bf.prev_map_box = Box(9, 6, 9, 6)
    ro_reacq = ch.observe(start, hs, 8, Box(9, 6, 9, 6), bounds, rng)
    est_reacq = bf.update(ro_reacq, intended_dx=0, intended_dy=0, valid_action=True)
    assert est_reacq == start


def test_pretrained_recurrent_transfer_mismatched_critic_channels() -> None:
    """Transferring a 6-ch asymmetric critic policy into a 3-ch non-asymmetric target succeeds."""
    b_cfg = BiochipConfig(width=12, height=9, droplet_sizes=(1,), allow_unit_droplet=True)
    d_cfg = DegradationConfig(fault_rate=0.05, fault_cluster_size=(1, 1), ensure_reachable=True)
    src_pol = MEDARecurrentPolicy(
        obs_shape=(9, 12, 3),
        num_actions=8,
        critic_obs_shape=(9, 12, 6),
        gru_hidden_size=64,
        use_aux_fault_head=False,
    )
    tgt_cfg = PPOConfig(
        arch="gru",
        unified_obs_size=None,
        use_belief_filter=False,
        use_asymmetric_critic=False,  # 3-ch critic vs src_pol's 6-ch critic!
        gru_hidden_size=64,
        rollout_steps=16,
        seq_len=16,
        n_envs=2,
        steps_per_epoch=32,
        minibatch_size=16,
        eval_episodes_per_epoch=2,
        seed=11,
        device="cpu",
    )
    pol_out, _ = train_sensing_aware_ppo(
        b_cfg, d_cfg, RewardConfig(), tgt_cfg, n_epochs=1, pretrained_policy=src_pol, verbose=False
    )
    assert isinstance(pol_out, MEDARecurrentPolicy)
    assert pol_out.critic_obs_shape == (9, 12, 3)


def test_localize_droplet_ignores_stale_ghost_outside_roi() -> None:
    """SKIP -> LOCAL_ROI localizes on freshly sensed ROI pixels rather than stale outside ghosts."""
    bounds = Box(0, 0, 15, 15)
    start = Box(2, 2, 4, 4)
    moved = Box(10, 10, 12, 12)
    goal = Box(13, 13, 15, 15)
    deg = DegradationConfig()
    rng = np.random.default_rng(19)
    hs = create_health_state(16, 16, deg, rng)

    s_cfg = SensingFaultConfig(enabled=True, y_fn_prob=0.0, control_plane_coupling=True)
    ch = SensingChannel(s_cfg)
    ch.reset(hs, start, goal, bounds, rng, health_bits=8)
    full_m = make_sense_mask(16, 16, SenseMode.FULL_SCAN, start)
    _ = ch.observe(start, hs, 8, start, bounds, rng, sense_mask=full_m)

    roi_m = make_sense_mask(16, 16, SenseMode.LOCAL_ROI, moved, margin=2)
    ro_roi = ch.observe(moved, hs, 8, start, bounds, rng, sense_mask=roi_m)
    assert ro_roi.estimated_droplet == moved


def test_final_cycle_belief_rejection_becomes_timeout_not_false_term(monkeypatch) -> None:
    """Raw localizer false goal match on k_max rejected by belief filter is timeout, not false_term."""
    b_cfg = BiochipConfig(width=12, height=12, droplet_sizes=(2,), k_max_alpha=0.1)
    d_cfg = DegradationConfig(fault_rate=0.0)
    s_cfg = SensingFaultConfig(enabled=True, y_stuck_at_1_rate=0.0, control_plane_coupling=True)

    net = MEDARecurrentPolicy(obs_shape=(12, 12, 6), num_actions=8, gru_hidden_size=32, use_belief_filter=True)
    pol = SensingAwareDRLPolicy(
        net,
        name="M3_Test",
        use_belief_filter=True,
        unified_obs_size=(12, 12),
        deterministic=False,
        degradation_cfg=d_cfg,
    )

    from drl_meda import sensing_benchmark as sb

    orig_observe = SensingChannel.observe

    def _fake_observe(self, true_droplet, health_state, health_bits, prev_estimated_droplet, hazard_bounds, rng, sense_mask=None):
        ro = orig_observe(
            self, true_droplet, health_state, health_bits, prev_estimated_droplet, hazard_bounds, rng, sense_mask
        )
        # Corrupt raw localizer on step to point falsely at goal while y_tilde shows droplet far away
        if true_droplet != hazard_bounds:
            ro.estimated_droplet = Box(hazard_bounds.xb - 1, hazard_bounds.yb - 1, hazard_bounds.xb, hazard_bounds.yb)
        return ro

    monkeypatch.setattr(SensingChannel, "observe", _fake_observe)

    # Tiny k_max=2 env where droplet never reaches corner goal
    m = sb.evaluate_policy_on_scenario(
        pol, "01_clean", b_cfg, d_cfg, n_episodes=2, seed=5, sensing_cfg_override=s_cfg
    )
    assert m["false_term_rate"] == 0.0


def test_train_vs_eval_exact_parity_under_delay_and_unified() -> None:
    """MEDARoutingEnv(use_belief_filter=True) and evaluate_policy_on_scenario match exactly."""
    import torch
    from drl_meda.env import MEDARoutingEnv
    from drl_meda.sensing_faults import make_fault_preset

    torch.manual_seed(0)
    b_cfg = BiochipConfig(width=30, height=30)
    d_cfg = DegradationConfig(fault_rate=0.10, inherent_defect_rate=0.03, ensure_reachable=True)
    net = MEDARecurrentPolicy(
        obs_shape=(30, 30, 6), num_actions=8, gru_hidden_size=64, active_sensing=True, use_belief_filter=True
    )
    net.eval()

    for sc in ("01_clean", "07_ijtag_blackout_delay", "09_unified_moderate"):
        s_cfg = make_fault_preset(sc)
        env = MEDARoutingEnv(
            b_cfg,
            d_cfg,
            RewardConfig(),
            unified_obs_size=(30, 30),
            seed=2026,
            sensing_fault_cfg=s_cfg,
            use_belief_filter=True,
            active_sensing=True,
        )
        cycs_a, succs_a, fts_a, sens_a, hs_a = [], [], [], [], []
        for ep in range(4):
            obs, _ = env.reset(seed=2026 + ep * 97)
            h = net.init_hidden(1)
            done = False
            while not done:
                with torch.no_grad():
                    da, sa, _, _, _, h = net.step_actor_critic(
                        torch.as_tensor(obs).unsqueeze(0), h, deterministic=True
                    )
                obs, _, term, trunc, info = env.step((int(da.item()), int(sa.item())))
                done = term or trunc
            cycs_a.append(info["cycle"])
            succs_a.append(float(info["is_success"]))
            fts_a.append(float(info["false_termination"]))
            sens_a.append(info["mean_sense_fraction"])
            hs_a.append(info["mean_true_health"])

        pol = SensingAwareDRLPolicy(
            net,
            name="M4_Parity",
            use_belief_filter=True,
            active_sensing=True,
            unified_obs_size=(30, 30),
            deterministic=True,
            degradation_cfg=d_cfg,
        )
        rb = evaluate_policy_on_scenario(pol, sc, b_cfg, d_cfg, n_episodes=4, seed=2026)
        assert abs(float(np.mean(cycs_a)) - rb["mean_cycles"]) < 1e-6, sc
        assert abs(float(np.mean(succs_a)) - rb["success_rate"]) < 1e-6, sc
        assert abs(float(np.mean(fts_a)) - rb["false_term_rate"]) < 1e-6, sc
        assert abs(float(np.mean(sens_a)) - rb["mean_sense_frac"]) < 1e-6, sc
        assert abs(float(np.mean(hs_a)) - rb["mean_final_health"]) < 1e-6, sc
