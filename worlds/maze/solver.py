"""A reference walker that reads only the drawing the agent is given."""

from collections import deque

from . import GOAL, MOVES, START, WALL


def solve(maze):
    """The shortest walk from S to G as move letters, or None when there is none."""
    width = maze.index("\n") + 1
    start, goal = maze.index(START), maze.index(GOAL)
    offsets = [(letter, dr * width + dc) for letter, (dr, dc) in MOVES.items()]
    came = {start: None}
    queue = deque([start])
    while queue:
        at = queue.popleft()
        if at == goal:
            break
        for letter, offset in offsets:
            spot = at + offset
            if spot not in came and maze[spot] != WALL and maze[spot] != "\n":
                came[spot] = (at, letter)
                queue.append(spot)
    if goal not in came:
        return None
    walk, at = [], goal
    while came[at]:
        at, letter = came[at]
        walk.append(letter)
    return "".join(reversed(walk))
