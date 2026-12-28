"""The maze is one connected drawing, and a walk is judged step by step against its walls."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.maze import GOAL, MOVES, START, WALL
from worlds.maze.first_person import ACTIONS, Maze3D, view
from worlds.maze.solver import solve

BACK = {"U": "D", "D": "U", "L": "R", "R": "L"}


def small(seed=0, rows=6, cols=9):
    env = gym.make("Whim/Maze-v0", rows=rows, cols=cols).unwrapped
    maze, info = env.reset(seed=seed)
    return env, maze, info


def test_default_maze_is_hundreds_of_thousands_of_characters_and_solvable():
    env = gym.make("Whim/Maze-v0").unwrapped
    maze, info = env.reset(seed=7)
    assert info["characters"] == len(maze) == 401_802
    assert (info["lines"], info["width"]) == (501, 801)
    assert env.observation_space.contains(maze)
    assert maze.count(START) == maze.count(GOAL) == 1

    walk = solve(maze)
    assert len(walk) > 2000
    _, reward, terminated, truncated, verdict = env.step(walk)
    assert (reward, terminated, truncated) == (1.0, True, False)
    assert verdict["success"] and verdict["steps"] == len(walk) == verdict["shortest"]
    assert env.render().shape == (501, 801, 3)


@pytest.mark.parametrize("seed", range(5))
def test_every_open_cell_is_joined_by_exactly_one_route(seed):
    env, maze, _ = small(seed, 12, 17)
    lines = maze.splitlines()
    assert len(lines) == 25 and {len(line) for line in lines} == {35}
    assert set(lines[0]) == set(lines[-1]) == {WALL}
    assert all(line[0] == line[-1] == WALL for line in lines)
    floor = int((env.grid != WALL).sum())
    # A tree: every cell opened, with one fewer passage than cells.
    assert floor == 12 * 17 + 12 * 17 - 1
    assert env.shortest > 0 and solve(maze) is not None


def test_same_seed_draws_the_same_maze_and_another_seed_a_different_one():
    assert small(3)[1] == small(3)[1]
    assert small(3)[1] != small(4)[1]


def test_a_walk_into_a_wall_stops_there_and_fails():
    env, maze, _ = small()
    walk = solve(maze)
    row, col = env.start
    blocked = next(
        m for m, (dr, dc) in MOVES.items() if env.grid[row + dr, col + dc] == WALL
    )
    *_, verdict = env.step(
        walk[:2] + "".join(BACK[m] for m in walk[1::-1]) + blocked + walk
    )
    assert not verdict["success"] and verdict["reason"] == "walked into a wall"
    assert verdict["steps"] == 4 and verdict["stopped_at"] == [row, col]


def test_a_walk_that_stops_short_or_uses_another_letter_fails():
    env, maze, _ = small()
    walk = solve(maze)
    _, reward, terminated, _, verdict = env.step(walk[:-1])
    assert (reward, terminated, verdict["reason"]) == (
        0.0,
        True,
        "stopped before the goal",
    )

    env, maze, _ = small()
    *_, verdict = env.step("x" + walk)
    assert not verdict["success"] and verdict["steps"] == 0

    env, maze, _ = small()
    *_, verdict = env.step("")
    assert not verdict["success"]


def test_the_walk_ends_on_arrival_and_longer_detours_still_win():
    env, maze, _ = small()
    walk = solve(maze)
    detour = walk[0] + BACK[walk[0]] + walk + "UUUU"
    _, reward, *_, verdict = env.step(detour)
    assert reward == 1.0 and verdict["steps"] == len(walk) + 2


def test_the_drawing_shows_the_walk_and_overlong_walks_are_refused():
    env, maze, _ = small()
    before = env.render()
    env.step(solve(maze))
    assert not np.array_equal(before, env.render())

    env, maze, _ = small()
    with pytest.raises(ValueError):
        env.step("U" * (len(maze) + 1))
    with pytest.raises(ValueError):
        gym.make("Whim/Maze-v0", rows=1, cols=5)


def test_a_drawing_with_no_route_has_no_walk():
    assert solve("#####\n#S#G#\n#####\n") is None
    assert solve("#####\n#S G#\n#####\n") == "RR"


def test_first_person_turns_backtracking_and_reset():
    env = Maze3D()
    start, _ = env.reset(seed=0)
    here, heading = env.position, env.facing
    with pytest.raises(ValueError):
        env.step(len(ACTIONS))
    env.step(ACTIONS.index("forward"))
    assert env.position != here
    returned, *_ = env.step(ACTIONS.index("back"))
    assert (env.position, env.facing) == (here, heading)
    assert not np.array_equal(start, returned)  # the visited tile now has a dot
    env.step(ACTIONS.index("left"))
    assert env.facing == (heading - 1) % 4
    assert np.array_equal(env.step(ACTIONS.index("right"))[0], returned)
    assert np.array_equal(env.reset(seed=0)[0], start)


def test_first_person_bump_costs_a_move_and_timeout_is_a_loss():
    env = Maze3D(limit=2)
    start, _ = env.reset(seed=0)
    for last in (False, True):
        frame, reward, won, late, info = env.step(ACTIONS.index("back"))
        assert np.array_equal(frame, start)
        assert (reward, won, late, info["blocked"]) == (0, False, last, True)
    assert not info["success"] and info["moves_left"] == 0


def test_wall_hides_exit_and_trail():
    grid = np.array([list(line) for line in ("#####", "#S#G#", "#####")])
    hidden = view(grid, (1, 1), 1, {(1, 3)})
    grid[1, 3] = " "
    assert np.array_equal(hidden, view(grid, (1, 1), 1, set()))
    grid[1, 2] = " "
    empty = view(grid, (1, 1), 1, set())
    grid[1, 3] = GOAL
    assert not np.array_equal(empty, view(grid, (1, 1), 1, set()))


def test_reaching_the_exit_on_the_last_move_wins():
    env = Maze3D(limit=2)
    env.reset(seed=0)
    env.grid[env.goal] = " "
    env.goal = (env.position[0] - 2, env.position[1])
    env.grid[env.goal] = GOAL
    assert env.step(ACTIONS.index("forward"))[1:4] == (0, False, False)
    assert env.step(ACTIONS.index("forward"))[1:4] == (1, True, False)
