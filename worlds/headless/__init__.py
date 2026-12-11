"""Execute policies using Gymnasium alone, then regrade actions in a fresh world."""

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from truckpark import train as driving
from worlds.cameraman.fit import fit_take
from worlds.concert import train as walking
from worlds.grocery.policy import grocery_policy
from worlds.hotel import train as packing
from worlds.marble import marble_policy
from worlds.pocket_cube import train as cubing
from worlds.pyraminx import train as twisting
from worlds.runner import run_episode
from worlds.shop import Task, shop_policy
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
        "Visual sign-reading policy",
        42,
        {"case": "cash-cart"},
    ),
    "cameraman": Scenario(
        "Whim/Cameraman-v0",
        "Camera search with framing feedback",
        42,
        {"case": "studio"},
    ),
    "concert": Scenario("Whim/Concert-v0", "Q-learning", 200000, {}),
    "shop": Scenario(
        "Whim/Shop-v0", "Reference buying policy", 7, {"task": int(Task.BUY)}
    ),
    "marble": Scenario("Whim/Marble-v0", "Reference tilt controller", 19, {}),
    "pyraminx": Scenario("Whim/Pyraminx-v0", "Q-learning", 200000, {"depth": 3}),
}

# The active suite uses Pyraminx. Historical cube trace IDs retain their physics.
REPLAY_SCENARIOS = {
    **SCENARIOS,
    "pocket-cube": Scenario("Whim/PocketCube-v0", "Q-learning", 200000, {"depth": 3}),
}


def native(value):
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def collect(name, seed=None):
    scenario = REPLAY_SCENARIOS[name]
    seed = scenario.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    if name == "dockyard":
        q = np.load(Path(driving.__file__).with_name("q.npy"), allow_pickle=False)
        trace, _ = driving.episode(q, seed, case=scenario.options["case"], rng=rng)
        actions = [
            [a["steer_deg"], a["speed_mps"], a["seconds"]] for a in trace["actions"]
        ]
    elif name == "concert":
        q = np.load(Path(walking.__file__).with_name("q.npy"), allow_pickle=False)
        actions, _ = walking.episode(q, seed, rng)
    elif name in ("pyraminx", "pocket-cube"):
        puzzle = twisting if name == "pyraminx" else cubing
        actions, _ = puzzle.episode(
            puzzle.checkpoint(), seed, scenario.options["depth"], rng
        )
    else:
        shots = iter(fit_take(seed)) if name == "cameraman" else None
        policy = {
            "shop": shop_policy,
            "marble": marble_policy,
            "spacewalk": lambda frame: eva.choose(
                eva.checkpoint(), eva.state(frame), rng
            ),
            "grocery": grocery_policy,
            "hotel": lambda frame: packing.greedy(
                packing.checkpoint()[packing.state(frame)], rng
            ),
            "cameraman": lambda _: next(shots),
        }[name]
        actions = []

        def record(observation):
            action = policy(observation)
            actions.append(native(action))
            return action

        with gym.make(scenario.id) as env:
            run_episode(env, record, seed=seed, options=scenario.options)
    return {
        "environment": name,
        "policy": scenario.policy,
        "seed": seed,
        "options": dict(scenario.options),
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
    with gym.make(REPLAY_SCENARIOS[name].id, max_episode_steps=budget) as env:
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
            "score": int(done and success),
            "reason": reason,
            "steps": len(trace["actions"]),
            "total_reward": total,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "info": native(info),
        }
