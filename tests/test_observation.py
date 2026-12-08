"""Unit tests for 3-channel observation construction and pixel-area-relation resizing."""

import numpy as np

from drl_meda.action_space import Box
from drl_meda.observation import build_observation, resize_observation_area, resize_observation_mixed


def test_build_observation_channels_and_hazard_masking() -> None:
    h_mat = np.full((12, 12), 255, dtype=np.int32)
    droplet = Box(2, 3, 4, 5)
    goal = Box(7, 8, 9, 10)
    bounds = Box(1, 2, 10, 10)

    obs = build_observation(h_mat, health_bits=8, droplet=droplet, goal=goal, hazard_bounds=bounds)
    assert obs.shape == (12, 12, 3)
    assert obs.dtype == np.float32
    assert 0.0 <= obs.min() <= obs.max() <= 1.0

    # Outside hazard bounds must be masked to 0 in channel 0
    assert np.all(obs[:2, :, 0] == 0.0)
    assert np.all(obs[:, :1, 0] == 0.0)
    assert np.all(obs[11:, :, 0] == 0.0)
    assert np.all(obs[:, 11:, 0] == 0.0)
    assert np.allclose(obs[2:11, 1:11, 0], 255.0 / 256.0)

    # Channel 1 = droplet, Channel 2 = goal
    assert np.all(obs[3:6, 2:5, 1] == 1.0)
    assert float(obs[:, :, 1].sum()) == 9.0
    assert np.all(obs[8:11, 7:10, 2] == 1.0)
    assert float(obs[:, :, 2].sum()) == 9.0


def test_area_resizing_preserves_small_droplets_and_block_means() -> None:
    # 180x180 chip with 2x2 droplet (smallest droplet on largest biochip in paper)
    h_mat = np.full((180, 180), 255, dtype=np.int32)
    droplet = Box(4, 4, 5, 5)
    goal = Box(170, 170, 171, 171)
    bounds = Box(0, 0, 179, 179)

    obs = build_observation(h_mat, 8, droplet, goal, bounds)
    resized = resize_observation_area(obs, (30, 30))
    assert resized.shape == (30, 30, 3)
    assert 0.0 <= resized.min() <= resized.max() <= 1.0
    # 2x2 inside 6x6 block -> pixel area fraction = 4 / 36 = 1/9, never dropped to 0!
    assert np.isclose(resized[:, :, 1].max(), 4.0 / 36.0, atol=1e-5)
    assert np.isclose(resized[:, :, 2].max(), 4.0 / 36.0, atol=1e-5)

    # Upsampling 9x12 DMFB to 30x30 preserves [0, 1] bounds and droplet presence
    h_dmfb = np.full((9, 12), 255, dtype=np.int32)
    obs_dmfb = build_observation(h_dmfb, 8, Box(2, 4, 2, 4), Box(9, 4, 9, 4), Box(0, 0, 11, 8))
    resized_dmfb = resize_observation_area(obs_dmfb, (30, 30))
    assert resized_dmfb.shape == (30, 30, 3)
    assert resized_dmfb[:, :, 1].max() > 0.9
    assert resized_dmfb[:, :, 2].max() > 0.9


def test_mixed_resizing_preserves_sparse_stall_and_anomaly_spikes() -> None:
    obs = np.zeros((120, 120, 6), dtype=np.float32)
    # Channel 0 (smooth health): single 1.0 spike diluted to 1/16 = 0.0625
    obs[4, 4, 0] = 1.0
    # Channels 1, 4, 5 (uncertainty, stall, anomaly): single 1.0 spike preserved at 1.0!
    obs[4, 4, 1] = 1.0
    obs[4, 4, 4] = 1.0
    obs[4, 4, 5] = 1.0

    mixed = resize_observation_mixed(obs, (30, 30), max_pool_channels=(1, 4, 5))
    assert mixed.shape == (30, 30, 6)
    assert np.isclose(mixed[1, 1, 0], 1.0 / 16.0, atol=1e-5)
    assert np.isclose(mixed[1, 1, 1], 1.0, atol=1e-5)
    assert np.isclose(mixed[1, 1, 4], 1.0, atol=1e-5)
    assert np.isclose(mixed[1, 1, 5], 1.0, atol=1e-5)
