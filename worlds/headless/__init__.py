"""Execute policies using Gymnasium alone, then regrade actions in a fresh world."""

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from truckpark import train as driving
from worlds import train_policies
from worlds.hotel import train as packing
from worlds.pocket_cube import train as cubing
from worlds.pyraminx import train as twisting
from worlds.runner import collect_actions, native
from worlds.shop import Task
from worlds.spacewalk import train as eva


@dataclass(frozen=True)
class Scenario:
    id: str
    policy: str
    seed: int
    options: dict


SCENARIOS = {
    "spacewalk": Scenario("Whim/Spacewalk-v0", "Q-learning · EVA", 200000, {}),
    "hotel": Scenario("Whim/HotelCheckout-v0", "Q-learning · hotel checkout", 42, {}),
    "dockyard": Scenario(
        "Whim/Dockyard-v0",
        "Q-learning · straight approach",
        200000,
        {"case": "straight"},
    ),
    "grocery": Scenario(
        "Whim/GroceryCheckout-v0",
        "Contextual bandit",
        700000,
        {"case": "cash-cart"},
    ),
    "cameraman": Scenario(
        "Whim/Cameraman-v0",
        "Policy gradient",
        700000,
        {"case": "studio"},
    ),
    "shop": Scenario("Whim/Shop-v0", "Q-learning", 700000, {"task": int(Task.BUY)}),
    "marble": Scenario("Whim/Marble-v0", "Cross-entropy policy search", 700000, {}),
    "pyraminx": Scenario("Whim/Pyraminx-v0", "Q-learning", 200000, {"depth": 3}),
}

# The active suite uses Pyraminx. Historical cube trace IDs retain their physics.
REPLAY_SCENARIOS = {
    **SCENARIOS,
    "pocket-cube": Scenario("Whim/PocketCube-v0", "Q-learning", 200000, {"depth": 3}),
}


def collect(name, seed=None, *, untrained=False, options=None, parameters=None):
    scenario = REPLAY_SCENARIOS[name]
    seed = scenario.seed if seed is None else seed
    options = {**scenario.options, **(options or {})}
    if parameters is not None and (untrained or name not in train_policies.TRAINERS):
        raise ValueError(
            "Custom parameters require a trained Grocery, Shop, Marble or Cameraman policy"
        )
    rng = np.random.default_rng(seed)
    if name == "dockyard":
        q = np.load(Path(driving.__file__).with_name("q.npy"), allow_pickle=False)
        if untrained:
            q = np.zeros_like(q)
        trace, _ = driving.episode(q, seed, case=options["case"], rng=rng)
        actions = [
            [a["steer_deg"], a["speed_mps"], a["seconds"]] for a in trace["actions"]
        ]
    elif name in ("pyraminx", "pocket-cube"):
        puzzle = twisting if name == "pyraminx" else cubing
        weights = puzzle.checkpoint()
        if untrained:
            weights = {} if name == "pocket-cube" else np.zeros_like(weights)
        actions, _ = puzzle.episode(weights, seed, options["depth"], rng)
    elif name in train_policies.TRAINERS:
        model = train_policies.TRAINERS[name]
        if parameters is not None:
            if (
                parameters.shape != model.initial().shape
                or not np.isfinite(parameters).all()
            ):
                raise ValueError(f"Invalid {name} checkpoint")
            weights = parameters
        else:
            weights = model.initial() if untrained else train_policies.checkpoint(name)
        actions = train_policies.rollout(name, weights, seed, options)
    else:
        model = eva if name == "spacewalk" else packing
        weights = model.checkpoint()
        if untrained:
            weights = np.zeros_like(weights)
        policy = {
            "spacewalk": lambda frame: eva.choose(weights, eva.state(frame), rng),
            "hotel": lambda frame: packing.greedy(weights[packing.state(frame)], rng),
        }[name]
        with gym.make(scenario.id) as env:
            actions = collect_actions(env, policy, seed=seed, options=options)
    return {
        "environment": name,
        "policy": "Before training" if untrained else scenario.policy,
        "seed": seed,
        "options": dict(options),
        "actions": actions,
    }


def replay(trace, visit=None):
    """Derive the verdict and optional visualization from seed, options and actions."""

    def observe(env, step, action, obs, info):
        visit(step, action, obs, info)

    return replay_with_state(trace, observe if visit else None)


def replay_with_state(trace, visit):
    """Visit the live state for synchronized spectator cameras during grading."""
    name = trace["environment"]
    budget = driving.LIMIT if name == "dockyard" else None
    world = REPLAY_SCENARIOS[name].id
    paths = ("Whim/Cameraman-v1", "Whim/Cameraman-v2")  # a camera path per cut
    if name == "cameraman" and trace.get("world") in paths:
        world = trace["world"]
    elif name == "cameraman" and np.ndim(trace["actions"]) == 3:
        world = "Whim/Cameraman-v1"
    with gym.make(world, max_episode_steps=budget) as env:
        obs, info = env.reset(seed=trace["seed"], options=trace["options"])
        if visit:
            visit(env.unwrapped, 0, None, obs, info)
        terminated = truncated = False
        total = 0.0
        for i, action in enumerate(trace["actions"], 1):
            if terminated or truncated:
                raise ValueError(f"Action {i} follows the end of the episode")
            if name == "grocery":
                action = {**action, "eligible": np.asarray(action["eligible"])}
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            if visit:
                visit(env.unwrapped, i, action, obs, info)
        done = terminated or truncated
        checks = info.get("objectives", {})
        success = info.get(
            "score", info.get("success", bool(checks) and all(checks.values()))
        )
        reason = info.get("reason") or (
            "objectives met" if success else "objectives missed"
        )
        if not done:
            reason = "incomplete"
        elif (
            truncated
            and not terminated
            and (not info.get("reason") or reason == "driving")
        ):
            reason = "call limit" if name == "dockyard" else "step limit"
        return {
            "score": float(success)
            if done and isinstance(success, float)
            else int(done and success),
            "reason": reason,
            "steps": len(trace["actions"]),
            "total_reward": total,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "info": native(info),
        }
