"""One live vision-model attempt using only images, task instructions and controls."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

from truckpark.tool import DRIVE_TOOL, GOAL, image_url
from truckpark.train import LIMIT as DRIVE_LIMIT
from worlds.cameraman import HIGH, LOW
from worlds.concert import MOVES as CONCERT_MOVES
from worlds.headless import SCENARIOS, native, replay
from worlds.headless.shots import marble, shop
from worlds.pyraminx import GOAL as PYRAMINX_GOAL
from worlds.pyraminx.geometry import MOVES as TWISTS
from worlds.shop import Action
from worlds.spacewalk import ACTIONS
from worlds.spacewalk import GOAL as EVA_GOAL

CONTROLS = {
    "spacewalk": ACTIONS,
    "concert": [f"{pace} {direction}" for direction, pace in CONCERT_MOVES],
    "pyraminx": TWISTS,
    "hotel": ("leave", "pack"),
    "shop": [a.name.lower() for a in Action],
    "marble": ("tilt left", "level", "tilt right"),
}
GOALS = {
    "dockyard": GOAL + " Negative speed reverses. Speed changes gradually.",
    "grocery": "Inspect your basket, payment method, and the five checkout lanes. List every open lane that accepts both, estimate wait times from the queues, cart fullness, baggers, self-checkout speed, and any amber ASSIST light, then join the fastest eligible lane. Lane numbers run from 1 to 5.",
    "cameraman": "Film six cuts. Match the lead dancer's position and size in the original (left) using the camera (right). Pan increases rightward across the stage, tilt increases downward, zoom increases magnification. Preview settings or record the current shot. Record all six before running out of calls.",
    "concert": "A camera above a concert floor, stage at the top. You are the person in the teal hoodie at the back. The message at the top says what your friend is wearing; other people wear the same cap or the same jacket, only she wears both. Reach the spot where she stands before the set starts. The floor is 9 standing spots wide and 10 deep, and each move takes you one spot. Walking into a spot where someone stands costs three seconds while they make room; hurrying into one knocks them over and ends your run. An empty spot costs one second at a hurry or two walking. People shuffle to neighbouring spots while you move.",
    "hotel": "Read your departure card. Pack every item you may take home for free at this rate. Leave everything else.",
    "pyraminx": PYRAMINX_GOAL,
    "shop": "Order the New, in-stock kettle with the lowest total price (item price after any coupon rounded to the nearest dollar, plus shipping) that arrives within two days, then finish.",
    "marble": "Park the marble in the green zone for five consecutive steps at low speed. Tilt right accelerates toward the top of the overhead view, tilt left toward the bottom. Level lets speed decay. Falling off either end fails.",
    "spacewalk": EVA_GOAL
    + " The pale circle is you, the amber outline is the active target, and the top-right compass indicates drift. Each thrust changes velocity on one axis by one grid cell per tick.",
}


def tool_spec(name):
    if name in CONTROLS:
        fields = {"control": {"type": "string", "enum": list(CONTROLS[name])}}
    elif name == "dockyard":
        fields = DRIVE_TOOL["parameters"]["properties"].copy()
    elif name == "grocery":
        lane = {"type": "integer", "minimum": 1, "maximum": 5}
        fields = {
            "eligible": {"type": "array", "items": lane, "uniqueItems": True},
            "join": lane,
        }
    else:
        fields = {
            key: {"type": "number", "minimum": lo, "maximum": hi}
            for key, lo, hi in zip(("pan", "tilt", "zoom"), LOW, HIGH)
        }
        fields["mode"] = {"type": "string", "enum": ["preview", "record"]}
    return {
        "name": "act",
        "description": "Choose the next control. Write an optional short memory for your next decision.",
        "input_schema": {
            "type": "object",
            "properties": {**fields, "memory": {"type": "string"}},
            "required": list(fields),
            "additionalProperties": False,
        },
    }


def action_from_call(name, args):
    if name in CONTROLS:
        return CONTROLS[name].index(args["control"])
    if name == "grocery":
        lanes = args["eligible"]
        if any(type(i) is not int or not 1 <= i <= 5 for i in lanes) or len(
            set(lanes)
        ) != len(lanes):
            raise ValueError("Eligible lanes must be distinct numbers from 1 to 5")
        return {
            "eligible": np.array([int(i in lanes) for i in range(1, 6)]),
            "join": args["join"],
        }
    if name == "dockyard":
        return np.array(
            [args[k] for k in ("steer_deg", "speed_mps", "seconds")], dtype=np.float32
        )
    if args["mode"] not in ("preview", "record"):
        raise ValueError("Choose preview or record")
    return np.array([args[k] for k in ("pan", "tilt", "zoom")])


def visual(name, obs, *, instruments=False):
    if instruments:
        if name != "spacewalk":
            raise ValueError("Flight instruments require a Spacewalk image")
        from worlds.spacewalk.policy_search import key

        # Read the same markers as the rule policy. No simulator state or action hint.
        signals = key(obs)
        img = Image.fromarray(obs)
        panel = Image.new("RGB", (img.width, img.height + 50), "#0e1724")
        panel.paste(img)
        draw = ImageDraw.Draw(panel)
        draw.text(
            (5, img.height), f"TARGET X,Y   {signals[0]}   {signals[1]}", fill="white"
        )
        draw.text(
            (5, img.height + 15),
            f"DRIFT X,Y      {signals[2]}   {signals[3]}",
            fill="white",
        )
        draw.text((5, img.height + 30), f"SIGNAL     {signals}", fill="#ffd387")
        return panel.resize(
            (panel.width * 3, panel.height * 3), Image.Resampling.NEAREST
        )
    if name == "shop":
        return shop(obs)
    if name == "marble":
        return marble(obs)
    img = Image.fromarray(obs)
    if max(img.size) < 400:
        return img.resize((img.width * 2, img.height * 2), Image.Resampling.NEAREST)
    return img


def save(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def run(name, seed, model, directory, budget, *, practice_note="", instruments=False):
    from anthropic import Anthropic

    client = Anthropic(timeout=90, max_retries=3)
    scenario = SCENARIOS[name]
    directory.mkdir(parents=True, exist_ok=False)
    log = []
    trace = {
        "environment": name,
        "policy": model,
        "seed": seed,
        "options": scenario.options,
        "actions": [],
        "goal": GOALS[name],
        "tool": tool_spec(name),
        "call_limit": budget,
        "calls": log,
    }
    if practice_note:
        trace["practice_note"] = practice_note
    if instruments:
        if name != "spacewalk":
            raise ValueError("Flight instruments require Spacewalk")
        trace["instruments"] = True
        trace["goal"] += (
            " The bottom rows repeat the signs of target offset and drift, horizontal then vertical. Positive is right or down. Zero means aligned or stationary on that axis."
        )
    with gym.make(
        scenario.id, max_episode_steps=DRIVE_LIMIT if name == "dockyard" else None
    ) as env:
        obs, _ = env.reset(seed=seed, options=scenario.options)
        frame = visual(name, obs, instruments=instruments)
        frame.save(directory / "initial.png")
        try:
            for turn in range(budget):
                history = [event["input"] for event in log]
                prompt = (
                    f"{trace['goal']}\nCall {turn + 1} of {budget}. Choose from the current image. "
                    f"Your previous calls in order: {json.dumps(history)}"
                )
                if practice_note:
                    prompt += (
                        "\nFlight instructions learned in practice:\n" + practice_note
                    )
                if log and "error" in log[-1]:
                    prompt += "\nPrevious call rejected: " + log[-1]["error"]
                response = client.messages.create(
                    model=model,
                    max_tokens=500,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": image_url(np.asarray(frame)).split(
                                            ",", 1
                                        )[1],
                                    },
                                },
                            ],
                        }
                    ],
                    tools=[trace["tool"]],
                    tool_choice={
                        "type": "tool",
                        "name": "act",
                        "disable_parallel_tool_use": True,
                    },
                )
                calls = [
                    b
                    for b in response.content
                    if b.type == "tool_use" and b.name == "act"
                ]
                if len(calls) != 1:
                    raise RuntimeError("Expected one action from the model")
                args = calls[0].input
                event = {
                    "response_id": response.id,
                    "model": response.model,
                    "input": args,
                }
                log.append(event)
                try:
                    action = action_from_call(name, args)
                    if not env.action_space.contains(action):
                        raise ValueError("Control outside documented ranges")
                except (TypeError, KeyError, ValueError) as error:
                    event["error"] = str(error)
                    continue
                if name == "cameraman" and args["mode"] == "preview":
                    env.unwrapped.camera = action
                    frame = visual(name, env.unwrapped.render())
                else:
                    obs, _, terminated, truncated, _ = env.step(action)
                    trace["actions"].append(native(action))
                    frame = visual(name, obs, instruments=instruments)
                    if terminated or truncated:
                        break
                save(directory / "trace.json", trace)
            else:
                trace["stop"] = "model call limit"
        except Exception as error:
            trace["stop"] = type(error).__name__
            raise
        finally:
            frame.save(directory / "final.png")
            trace["verdict"] = replay(trace)
            save(directory / "trace.json", trace)
            print(name, trace["verdict"]["reason"], len(trace["actions"]), flush=True)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env", choices=SCENARIOS, help="Default: test all environments"
    )
    parser.add_argument("--seed", type=int, default=320731)
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--calls", type=int, default=64)
    parser.add_argument(
        "--spacewalk-instruments",
        action="store_true",
        help="Label target and drift signs decoded from the suit image",
    )
    parser.add_argument(
        "--spacewalk-policy",
        type=Path,
        help="Give the Spacewalk pilot the frozen rules and note from policy search",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New attempt directory"
    )
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("Use at least one call")
    note = ""
    if (
        args.spacewalk_policy or args.spacewalk_instruments
    ) and args.env != "spacewalk":
        parser.error("Spacewalk options require --env spacewalk")
    if args.spacewalk_policy:
        from worlds.spacewalk.policy_search import FEATURES, check

        policy = json.loads(args.spacewalk_policy.read_text())
        note = (
            policy["pilot_note"]
            + "\n"
            + FEATURES
            + "\n"
            + json.dumps(check(policy["rules"]))
        )
    if args.env:
        run(
            args.env,
            args.seed,
            args.model,
            args.output,
            args.calls,
            practice_note=note,
            instruments=args.spacewalk_instruments,
        )
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for name in SCENARIOS:
            run(name, args.seed, args.model, args.output / name, args.calls)


if __name__ == "__main__":
    main()
