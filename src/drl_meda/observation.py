"""Observation matrix construction (Sec. III-C) and pixel-area-relation resampling (Sec. IV-C)."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

from drl_meda.action_space import Box


def build_observation(
    health_matrix: np.ndarray,
    health_bits: int,
    droplet: Box,
    goal: Box,
    hazard_bounds: Box,
) -> np.ndarray:
    """Build 3-D observation tensor o in [0, 1]^{H x W x 3} (Sec. III-C, Fig. 2).

    - Channel 0: H(x, y) / 2^b inside hazard_bounds, 0 outside.
    - Channel 1: 1 inside current droplet footprint delta, 0 outside.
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

    obs[droplet.ya : droplet.yb + 1, droplet.xa : droplet.xb + 1, 1] = 1.0
    obs[goal.ya : goal.yb + 1, goal.xa : goal.xb + 1, 2] = 1.0
    return obs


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

    wy = _area_resample_matrix(in_h, out_h)
    wx = _area_resample_matrix(in_w, out_w)
    # (out_h, in_h) @ (in_h, in_w, C) -> (out_h, in_w, C), then along W
    resized = np.einsum("oh,hwc,pw->opc", wy, obs, wx, optimize=True)
    return np.clip(resized, 0.0, 1.0).astype(np.float32, copy=False)
