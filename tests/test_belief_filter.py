"""Unit tests for the Online Bayesian Belief & Motion-Residual Filter."""

from __future__ import annotations

import time
import numpy as np

from drl_meda.action_space import Box
from drl_meda.belief_filter import MEDABeliefFilter
from drl_meda.config import DegradationConfig, SensingFaultConfig
from drl_meda.degradation import create_health_state
from drl_meda.sensing_faults import SensingChannel, SensingReadout


def _make_readout(
    H: int,
    W: int,
    y_tilde: np.ndarray,
    h_norm: np.ndarray,
    sense_mask: np.ndarray | None = None,
    est_box: Box | None = None,
) -> SensingReadout:
    bits = 8
    h_q = np.clip(np.floor(h_norm * (1 << bits)).astype(np.int32), 0, (1 << bits) - 1)
    sm = np.ones((H, W), dtype=bool) if sense_mask is None else sense_mask
    return SensingReadout(
        y_tilde=y_tilde.astype(np.uint8),
        h_tilde=h_q,
        health_bits=bits,
        sense_mask=sm,
        estimated_droplet=est_box or Box(0, 0, 1, 1),
        true_h_fault_mask=np.zeros((H, W), dtype=bool),
        true_y_fault_mask=np.zeros((H, W), dtype=bool),
        localization_l1_err=0,
    )


def test_belief_filter_discovers_false_healthy_frontier_on_stall() -> None:
    H, W = 20, 20
    bounds = Box(0, 0, W - 1, H - 1)
    start = Box(4, 4, 7, 7)
    goal = Box(14, 4, 17, 7)

    y_fixed = np.zeros((H, W), dtype=np.uint8)
    y_fixed[start.ya : start.yb + 1, start.xa : start.xb + 1] = 1
    # Sensor lies: claims entire chip is 100% healthy (false-healthy / adversarial spoof!)
    h_lie = np.ones((H, W), dtype=np.float32)

    bf = MEDABeliefFilter(H, W, DegradationConfig())
    ro0 = _make_readout(H, W, y_fixed, h_lie, est_box=start)
    bf.reset(start, bounds, ro0)

    # Frontier column x=8 starts near 1.0
    assert float(np.mean(bf.health_belief[4:8, 8])) > 0.95

    # Command move East (+2, 0), droplet physically stalls at `start` twice while H keeps screaming 1.0
    for _ in range(2):
        ro = _make_readout(H, W, y_fixed, h_lie, est_box=start)
        bf.update(ro, intended_dx=2, intended_dy=0, valid_action=True)

    # Physical-evidence cap must pin frontier health belief far below 0.2 and raise uncertainty!
    assert float(np.mean(bf.health_belief[4:8, 8])) < 0.15
    assert float(np.mean(bf.health_uncertainty[4:8, 8])) > 0.70
    assert float(np.mean(bf.last_stall_map[4:8, 8])) > 0.70

    obs = bf.build_observation(goal, bounds)
    assert obs.shape == (H, W, 6)
    assert float(obs.min()) >= 0.0 and float(obs.max()) <= 1.0


def test_belief_filter_rejects_biofouling_and_bridges_skip_sensing() -> None:
    H, W = 30, 30
    bounds = Box(0, 0, W - 1, H - 1)
    start = Box(4, 4, 7, 7)
    h_healthy = np.ones((H, W), dtype=np.float32)

    # Put a large 3x3 biofouling cluster elsewhere + missing pixel inside droplet
    y0 = np.zeros((H, W), dtype=np.uint8)
    y0[start.ya : start.yb + 1, start.xa : start.xb + 1] = 1
    y0[20:23, 20:23] = 1  # Biofouling cluster!
    bf = MEDABeliefFilter(H, W, DegradationConfig())
    bf.reset(start, bounds, _make_readout(H, W, y0, h_healthy, est_box=start))

    # Step 1: droplet moves East by (+2, 0) with 2 blind pixels inside its footprint
    next_box = start.shift(2, 0)
    y1 = np.zeros((H, W), dtype=np.uint8)
    y1[next_box.ya : next_box.yb + 1, next_box.xa : next_box.xb + 1] = 1
    y1[next_box.ya, next_box.xa] = 0
    y1[next_box.yb, next_box.xb] = 0
    y1[20:23, 20:23] = 1
    t0 = time.perf_counter()
    est1 = bf.update(_make_readout(H, W, y1, h_healthy, est_box=next_box), intended_dx=2, intended_dy=0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert est1 == next_box
    assert dt_ms < 25.0  # Real-time check (well under 200ms budget)

    # Step 2: SKIP sensing cycle (all sense_mask=False) while moving East (+2, 0)
    skip_mask = np.zeros((H, W), dtype=bool)
    est2 = bf.update(
        _make_readout(H, W, np.zeros((H, W), dtype=np.uint8), h_healthy, sense_mask=skip_mask),
        intended_dx=2,
        intended_dy=0,
    )
    assert est2 == next_box.shift(2, 0)
    # Staleness uncertainty must have risen across unsensed chip
    assert float(np.mean(bf.health_uncertainty)) > 0.15


def test_belief_filter_infers_readout_delay_and_prevents_false_blacklisting() -> None:
    H, W = 24, 24
    bounds = Box(0, 0, W - 1, H - 1)
    start = Box(2, 10, 5, 13)
    goal = Box(18, 10, 21, 13)
    rng = np.random.default_rng(7)
    deg = DegradationConfig()
    hs = create_health_state(W, H, deg, rng)

    # 1-cycle readout delay on an otherwise healthy chip
    s_cfg = SensingFaultConfig(enabled=True, readout_delay=1)
    ch = SensingChannel(s_cfg)
    ch.reset(hs, start, goal, bounds, rng, health_bits=8)

    bf = MEDABeliefFilter(H, W, deg, max_lag=2)
    ro0 = ch.observe(start, hs, 8, start, bounds, rng)
    bf.reset(start, bounds, ro0)

    curr = start
    actions = [(2, 0), (2, 0), (0, 2), (0, 2)]
    for step, (adx, ady) in enumerate(actions):
        prev = curr
        curr = curr.shift(adx, ady)
        ch.update_post_step(prev, curr, rng)
        ro = ch.observe(curr, hs, 8, prev, bounds, rng)
        est = bf.update(ro, intended_dx=adx, intended_dy=ady, valid_action=True)
        # Once delayed motion appears (step >= 1), current-time belief tracks true position!
        if step >= 1:
            assert est == curr

    # After delayed turn, lag posterior must strongly lock onto lag d=1 without false blacklisting
    assert int(np.argmax(bf.lag_posterior)) == 1
    assert float(bf.lag_posterior[1]) > 0.65
    assert float(np.min(bf.physical_evidence_cap[10:14, 6:12])) > 0.80


def test_belief_filter_dead_reckons_across_ijtag_blackout_tile() -> None:
    H, W = 24, 24
    bounds = Box(0, 0, W - 1, H - 1)
    start = Box(2, 10, 5, 13)
    h_healthy = np.ones((H, W), dtype=np.float32)

    # Place a distant biofouling / stuck-at-1 cluster in (20..22, 20..22)
    y0 = np.zeros((H, W), dtype=np.uint8)
    y0[start.ya : start.yb + 1, start.xa : start.xb + 1] = 1
    y0[20:23, 20:23] = 1

    bf = MEDABeliefFilter(H, W, DegradationConfig())
    bf.reset(start, bounds, _make_readout(H, W, y0, h_healthy, est_box=start))

    # Droplet steps into an IJTAG blackout tile (so y_tilde has 0 signal near droplet, only distant sa1)
    next_box = start.shift(2, 0)
    y_blackout = np.zeros((H, W), dtype=np.uint8)
    y_blackout[20:23, 20:23] = 1
    est = bf.update(_make_readout(H, W, y_blackout, h_healthy, est_box=start), intended_dx=2, intended_dy=0)
    assert est == next_box


def test_belief_filter_realtime_latency_on_large_chips() -> None:
    for size in (120, 180):
        H, W = size, size
        bounds = Box(0, 0, W - 1, H - 1)
        start = Box(10, 10, 13, 13)
        y = np.zeros((H, W), dtype=np.uint8)
        y[start.ya : start.yb + 1, start.xa : start.xb + 1] = 1
        h = np.ones((H, W), dtype=np.float32)
        bf = MEDABeliefFilter(H, W, DegradationConfig())
        bf.reset(start, bounds, _make_readout(H, W, y, h, est_box=start))

        next_box = start.shift(2, 0)
        y2 = np.zeros((H, W), dtype=np.uint8)
        y2[next_box.ya : next_box.yb + 1, next_box.xa : next_box.xb + 1] = 1
        ro2 = _make_readout(H, W, y2, h, est_box=next_box)

        t0 = time.perf_counter()
        est = bf.update(ro2, intended_dx=2, intended_dy=0, valid_action=True)
        _ = bf.build_observation(Box(size - 10, size - 10, size - 7, size - 7), bounds)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert est == next_box
        # Plan threshold: must stay well under 50 ms on 180x180 (and < 200 ms budget)
        assert dt_ms < 50.0, f"{size}x{size} belief update took {dt_ms:.2f} ms"
