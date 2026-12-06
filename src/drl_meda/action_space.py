"""Parameterized action space, Algorithm 1 step computation, and actuation patterns."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Tuple

import numpy as np


class Action(IntEnum):
    """Eight cardinal and ordinal movement directions (Sec. III-B)."""

    N = 0
    S = 1
    E = 2
    W = 3
    NE = 4
    NW = 5
    SE = 6
    SW = 7


NORTH_ACTIONS = frozenset({Action.N, Action.NE, Action.NW})
SOUTH_ACTIONS = frozenset({Action.S, Action.SE, Action.SW})
EAST_ACTIONS = frozenset({Action.E, Action.NE, Action.SE})
WEST_ACTIONS = frozenset({Action.W, Action.NW, Action.SW})

ACTION_UNIT_VECTORS: Dict[Action, Tuple[int, int]] = {
    Action.N: (0, 1),
    Action.S: (0, -1),
    Action.E: (1, 0),
    Action.W: (-1, 0),
    Action.NE: (1, 1),
    Action.NW: (-1, 1),
    Action.SE: (1, -1),
    Action.SW: (-1, -1),
}


@dataclass(frozen=True)
class Box:
    """Inclusive axis-aligned rectangle (xa, ya, xb, yb) in grid coordinates.

    Following Fig. 1 and Sec. III-A:
    - x runs along chip width [0, W-1] (West -> East)
    - y runs along chip height [0, H-1] (South -> North)
    - Width w = xb - xa + 1, Height h = yb - ya + 1
    """

    xa: int
    ya: int
    xb: int
    yb: int

    def __post_init__(self) -> None:
        if self.xb < self.xa or self.yb < self.ya:
            raise ValueError(f"Invalid Box coordinates: {self}")

    @property
    def width(self) -> int:
        return self.xb - self.xa + 1

    @property
    def height(self) -> int:
        return self.yb - self.ya + 1

    def shift(self, dx: int, dy: int) -> "Box":
        return Box(self.xa + dx, self.ya + dy, self.xb + dx, self.yb + dy)

    def contains(self, other: "Box") -> bool:
        return (
            self.xa <= other.xa
            and other.xb <= self.xb
            and self.ya <= other.ya
            and other.yb <= self.yb
        )

    def manhattan_to(self, other: "Box") -> int:
        """Manhattan distance D(delta, delta_g) between same-size droplet footprints."""
        return abs(self.xa - other.xa) + abs(self.ya - other.ya)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.xa, self.ya, self.xb, self.yb)


def compute_step_distance(
    droplet: Box,
    goal: Box,
    action: Action | int,
    allow_unit_step: bool = True,
) -> Tuple[int, int]:
    """Compute signed displacement (lambda_x, lambda_y) via Algorithm 1 (Sec. III-B).

    Parameters
    ----------
    droplet:
        Current droplet footprint delta = (xa, ya, xb, yb).
    goal:
        Target droplet footprint delta_g = (xag, yag, xbg, ybg).
    action:
        Parameterized direction a in A (8 directions).
    allow_unit_step:
        If True, floor(w/2) is clamped to at least 1 so 1x1 DMFB electrodes (Sec. VI)
        move 1 step at a time. For all MEDA droplets (w, h >= 2), floor(w/2) >= 1 so
        this gives identical results to raw floor(w/2).
    """
    act = Action(int(action))
    lam_x = 0
    lam_y = 0

    dx = goal.xa - droplet.xa
    dy = goal.ya - droplet.ya

    cap_x = droplet.width // 2
    cap_y = droplet.height // 2
    if allow_unit_step:
        cap_x = max(1, cap_x)
        cap_y = max(1, cap_y)

    if act in NORTH_ACTIONS:
        ind = 1 if (0 < dy < cap_y) else 0
        lam_y = cap_y - (cap_y - dy) * ind
    if act in SOUTH_ACTIONS:
        ind = 1 if (-cap_y < dy < 0) else 0
        lam_y = -cap_y + (cap_y + dy) * ind
    if act in EAST_ACTIONS:
        ind = 1 if (0 < dx < cap_x) else 0
        lam_x = cap_x - (cap_x - dx) * ind
    if act in WEST_ACTIONS:
        ind = 1 if (-cap_x < dx < 0) else 0
        lam_x = -cap_x + (cap_x + dx) * ind

    return lam_x, lam_y


def build_actuation_pattern(
    chip_width: int,
    chip_height: int,
    droplet: Box,
    dx: int,
    dy: int,
) -> np.ndarray:
    """Construct actuation pattern U in {0, 1}^{H x W} for moving droplet by (dx, dy).

    Matches Fig. 1: actuated MCs are those in the target footprint delta_next that
    were not occupied by the current droplet footprint delta (i.e., delta_next \\ delta).
    """
    u = np.zeros((chip_height, chip_width), dtype=np.uint8)
    target = droplet.shift(dx, dy)
    if (
        target.xa < 0
        or target.ya < 0
        or target.xb >= chip_width
        or target.yb >= chip_height
    ):
        raise ValueError(f"Target footprint {target} exceeds biochip ({chip_width}x{chip_height}).")

    u[target.ya : target.yb + 1, target.xa : target.xb + 1] = 1
    u[droplet.ya : droplet.yb + 1, droplet.xa : droplet.xb + 1] = 0
    return u
