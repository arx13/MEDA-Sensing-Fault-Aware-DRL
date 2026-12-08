"""Observation matrix construction (Sec. III-C) and pixel-area-relation resampling (Sec. IV-C)."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

from drl_meda.action_space import Box
from drl_meda.degradation import BiochipHealthState


def build_observation(
    health_matrix: np.ndarray,
    health_bits: int,
    droplet: Box,
    goal: Box,
    hazard_bounds: Box,
    sensor_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Build 3-D observation tensor o in [0, 1]^{H x W x 3} (Sec. III-C, Fig. 2).

    - Channel 0: H(x, y) / 2^b inside hazard_bounds, 0 outside.
    - Channel 1: Raw binary droplet sensor matrix Y_tilde if provided, else 1 inside droplet Box.
    - Channel 2: 1 inside goal footprint delta_g, 0 outside.
    """
    h, w = health_matrix.shape
    obs = np.zeros((h, w, 3), dtype=np.float32)

    scale = float(1 << health_bits)
    obs[
        hazard_bounds.ya : hazard_bounds.yb + 1,
        hazard_bounds.xa : hazard_bounds.xb + 1,
        0,
    ] = (
        health_matrix[
            hazard_bounds.ya : hazard_bounds.yb + 1,
            hazard_bounds.xa : hazard_bounds.xb + 1,
        ].astype(np.float32)
        / scale
    )

    if sensor_matrix is not None:
        obs[:, :, 1] = np.clip(sensor_matrix.astype(np.float32), 0.0, 1.0)
    else:
        obs[droplet.ya : droplet.yb + 1, droplet.xa : droplet.xb + 1, 1] = 1.0
    obs[goal.ya : goal.yb + 1, goal.xa : goal.xb + 1, 2] = 1.0
    return obs


def build_privileged_observation(
    health_state: BiochipHealthState,
    true_droplet: Box,
    goal: Box,
    hazard_bounds: Box,
    true_h_fault_mask: np.ndarray,
    true_y_fault_mask: np.ndarray,
) -> np.ndarray:
    """Build 6-channel ground-truth privileged critic observation in [0, 1]^{H x W x 6}.

    Used exclusively by the Asymmetric Actor-Critic during offline simulation training:
    - Ch 0: Physical true_health (masked by hazard_bounds)
    - Ch 1: True binary droplet footprint
    - Ch 2: Goal footprint
    - Ch 3: Ground-truth health sensing error mask |H_tilde/2^b - D_true| > threshold
    - Ch 4: Ground-truth droplet sensing error mask (Y_tilde != Y_true)
    - Ch 5: Physical dead/defect mask (injected_fault_mask | inherent_defect_mask)
    """
    H, W = health_state.height, health_state.width
    priv = np.zeros((H, W, 6), dtype=np.float32)
    ys = slice(hazard_bounds.ya, hazard_bounds.yb + 1)
    xs = slice(hazard_bounds.xa, hazard_bounds.xb + 1)

    priv[ys, xs, 0] = health_state.true_health[ys, xs]
    priv[true_droplet.ya : true_droplet.yb + 1, true_droplet.xa : true_droplet.xb + 1, 1] = 1.0
    priv[goal.ya : goal.yb + 1, goal.xa : goal.xb + 1, 2] = 1.0
    priv[:, :, 3] = true_h_fault_mask.astype(np.float32)
    priv[:, :, 4] = true_y_fault_mask.astype(np.float32)
    priv[:, :, 5] = (health_state.injected_fault_mask | health_state.inherent_defect_mask).astype(np.float32)
    return priv


def downsample_fault_targets(
    true_h_fault_mask: np.ndarray,
    true_y_fault_mask: np.ndarray,
    target_size: Tuple[int, int] = (10, 10),
) -> np.ndarray:
    """Downsample ground-truth (H_fault, Y_fault) masks to (target_h, target_w, 2) for aux loss."""
    stacked = np.stack(
        [true_h_fault_mask.astype(np.float32), true_y_fault_mask.astype(np.float32)],
        axis=-1,
    )
    return resize_observation_area(stacked, target_size=target_size)


@lru_cache(maxsize=64)
def _area_resample_matrix(in_len: int, out_len: int) -> np.ndarray:
    """Compute exact 1-D pixel-area-relation resampling weights W in [0, 1]^{out_len x in_len}.

    Matches OpenCV's cv2.INTER_AREA area-overlap averaging for integer and fractional scales.
    """
    mat = np.zeros((out_len, in_len), dtype=np.float32)
    scale = in_len / float(out_len)
    for out_idx in range(out_len):
        src_start = out_idx * scale
        src_end = (out_idx + 1) * scale
        i_min = max(0, int(np.floor(src_start)))
        i_max = min(in_len - 1, int(np.ceil(src_end)) - 1)
        for in_idx in range(i_min, i_max + 1):
            overlap = min(src_end, float(in_idx + 1)) - max(src_start, float(in_idx))
            if overlap > 0.0:
                mat[out_idx, in_idx] = overlap
        row_sum = float(mat[out_idx].sum())
        if row_sum > 0.0:
            mat[out_idx] /= row_sum
    return mat


def resize_observation_area(
    obs: np.ndarray,
    target_size: Tuple[int, int] = (30, 30),
) -> np.ndarray:
    """Resample (H, W, C) observation to (target_h, target_w, C) using pixel area relation."""
    in_h, in_w, channels = obs.shape
    out_h, out_w = target_size
    if in_h == out_h and in_w == out_w:
        return obs.astype(np.float32, copy=False)

    if in_h >= out_h and in_w >= out_w and in_h % out_h == 0 and in_w % out_w == 0:
        fy = in_h // out_h
        fx = in_w // out_w
        arr = np.ascontiguousarray(obs, dtype=np.float32)
        resized = arr.reshape(out_h, fy, out_w, fx, channels).mean(axis=(1, 3))
        return np.clip(resized, 0.0, 1.0).astype(np.float32, copy=False)

    wy = _area_resample_matrix(in_h, out_h)
    wx = _area_resample_matrix(in_w, out_w)
    # (out_h, in_h) @ (in_h, in_w, C) -> (out_h, in_w, C), then along W
    resized = np.einsum("oh,hwc,pw->opc", wy, obs, wx, optimize=True)
    return np.clip(resized, 0.0, 1.0).astype(np.float32, copy=False)


@lru_cache(maxsize=64)
def _maxpool_spans(in_len: int, out_len: int) -> Tuple[Tuple[int, int], ...]:
    """Precompute source index [i_min, i_max + 1) slice bounds per output bin."""
    scale = in_len / float(out_len)
    spans = []
    for out_idx in range(out_len):
        src_start = out_idx * scale
        src_end = (out_idx + 1) * scale
        i_min = max(0, int(np.floor(src_start)))
        i_max = min(in_len - 1, int(np.ceil(src_end)) - 1)
        spans.append((i_min, max(i_min + 1, i_max + 1)))
    return tuple(spans)


def resize_observation_mixed(
    obs: np.ndarray,
    target_size: Tuple[int, int] = (30, 30),
    max_pool_channels: Tuple[int, ...] = (1, 4, 5),
) -> np.ndarray:
    """Resample (H, W, C) using area averaging on smooth channels and max-pooling on sparse flags.

    Preserves localized 1-MC stall lines, uncertainty spikes, and sensor anomaly flags when
    downsampling large MEDA chips (e.g. 120x120 or 180x180 -> 30x30).
    """
    in_h, in_w, channels = obs.shape
    out_h, out_w = target_size
    if in_h == out_h and in_w == out_w:
        return obs.astype(np.float32, copy=False)

    resized = resize_observation_area(obs, target_size=target_size)
    if in_h < out_h or in_w < out_w or not max_pool_channels:
        return resized

    valid_ch = [c for c in max_pool_channels if 0 <= c < channels]
    if not valid_ch:
        return resized

    out = resized.copy()
    sub = obs[:, :, valid_ch]
    if in_h % out_h == 0 and in_w % out_w == 0:
        fy = in_h // out_h
        fx = in_w // out_w
        out[:, :, valid_ch] = sub.reshape(out_h, fy, out_w, fx, len(valid_ch)).max(axis=(1, 3))
    else:
        y_spans = _maxpool_spans(in_h, out_h)
        x_spans = _maxpool_spans(in_w, out_w)
        for oy, (y0, y1) in enumerate(y_spans):
            row_strip = sub[y0:y1]
            for ox, (x0, x1) in enumerate(x_spans):
                out[oy, ox, valid_ch] = np.max(row_strip[:, x0:x1, :], axis=(0, 1))
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)
