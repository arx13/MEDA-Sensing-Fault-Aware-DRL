"""Unit tests for parameterized action space, Algorithm 1, and actuation matrix U."""

import numpy as np
import pytest

from drl_meda.action_space import Action, Box, build_actuation_pattern, compute_step_distance


def test_box_geometry() -> None:
    b = Box(3, 2, 6, 4)
    assert b.width == 4
    assert b.height == 3
    assert b.shift(2, 1) == Box(5, 3, 8, 5)
    assert b.manhattan_to(Box(4, 3, 7, 5)) == 2
    assert Box(0, 0, 9, 9).contains(b)
    assert not Box(4, 2, 9, 9).contains(b)


def test_algorithm1_example1_and_fig1() -> None:
    # Paper Example 1 (p. 4): droplet 4x3 at (3,2,6,4), goal (4,3,7,5), action a_NE -> (1, 1)
    droplet = Box(3, 2, 6, 4)
    goal_close = Box(4, 3, 7, 5)
    assert compute_step_distance(droplet, goal_close, Action.NE) == (1, 1)

    # Paper Fig. 1 (p. 3): goal further away -> max reliable step (floor(4/2), floor(3/2)) = (2, 1)
    goal_far = Box(8, 6, 11, 8)
    assert compute_step_distance(droplet, goal_far, Action.NE) == (2, 1)


def test_algorithm1_detour_when_aligned_and_negative_directions() -> None:
    droplet = Box(5, 5, 8, 8)  # 4x4 -> cap (2, 2)
    # Already aligned in y (dy == 0), moving NE still steps +2 in y to allow obstacle detour
    goal_east = Box(12, 5, 15, 8)
    assert compute_step_distance(droplet, goal_east, Action.NE) == (2, 2)
    # Overshoot capping in negative directions (SW)
    goal_sw_close = Box(4, 4, 7, 7)  # dx = -1, dy = -1
    assert compute_step_distance(droplet, goal_sw_close, Action.SW) == (-1, -1)
    goal_sw_far = Box(0, 0, 3, 3)
    assert compute_step_distance(droplet, goal_sw_far, Action.SW) == (-2, -2)


def test_build_actuation_pattern_matches_fig1() -> None:
    # Using 0-indexed coordinates shifted by -1 from Fig. 1 (1..9, 1..7)
    droplet = Box(2, 1, 5, 3)
    u = build_actuation_pattern(chip_width=9, chip_height=7, droplet=droplet, dx=2, dy=1)
    # Target footprint: x in [4..7], y in [2..4].
    # Actuated = target \ droplet = (x in [4,5], y=4) U (x in [6,7], y in [2,3,4]) -> 2 + 6 = 8 cells
    assert int(u.sum()) == 8
    assert np.all(u[1:4, 2:6] == 0)  # Inside current droplet is unactuated
    assert np.all(u[4, 4:6] == 1)
    assert np.all(u[2:5, 6:8] == 1)

    with pytest.raises(ValueError):
        build_actuation_pattern(chip_width=9, chip_height=7, droplet=Box(7, 5, 8, 6), dx=1, dy=0)
