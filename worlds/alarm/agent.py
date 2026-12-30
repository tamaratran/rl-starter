"""Last Alarm as an agent task: a shell in a VM, and the hub's six tools on the live hub.

    python -m worlds.agent run worlds.alarm.agent gpt-6.3-astra

The VM holds `room.jpg`, the bedroom the hub stands in, and `screen.png`, the hub's screen as
the alarm rings. Besides `shell` and `look`
(`worlds/agent`), the agent has the hub's own tools: `weather`, `search`, `open`, `send`,
`set_alarm` and `reply`. Each is one action on the one live hub, which runs outside the VM, and
returns the hub's screen after it, saved in the VM too. The hub keeps its rules: charge for
`LIMIT` actions, nothing taken back, asleep after `reply`.

The answer is `hub.json`: `{"calls": [...], "seal": "..."}`, the hub actions in order. The tools
write it after every action, so the agent never has to. `grade` plays the calls again on a fresh
hub and pays `Whim/LastAlarm-v1`'s own reward. The seal is made with a key kept in a file on
this machine, so a record the agent wrote or changed itself scores 0: that would be a second try.

The alarms are the benchmark's seeds 0 to 4; `--round N` picks one (`AGENT_ROUND`).
"""

import hashlib
import hmac
import io
import json
import os
import secrets
from pathlib import Path

from PIL import Image

from worlds.agent import HOME, LIMITS

from . import LIMIT, TOOLS, WORTH, LastAlarm, replay

NAME = "alarm-agent"
ANSWER = "hub.json"
SEEDS = 5  # the benchmark's alarms; round 0 is the one shown on the site
KEY = Path.home() / ".whimsical-bench" / "agent.key"
MOST = 400  # characters kept of each thing the agent writes, as in `play.py`


def seed():
    return int(os.environ.get("AGENT_ROUND", "0")) % SEEDS


def hub():
    env = LastAlarm()
    return env, env.reset(seed=seed())[1]["statement"]


PROMPT = f"""You are the assistant running on a home hub. You act only through your tools.

{
    hub()[1].split(" The first picture")[0]
} The room it stands in is the picture in your Linux VM \
at {HOME}/room.jpg, and its screen as it woke is {HOME}/screen.png.

Hub tools:
{
    chr(10).join(
        f"- {tool}({', '.join(f'{k}: {v}' for k, v in fields.items())}): {about}"
        for tool, (fields, about) in TOOLS.items()
    )
}

Each hub tool is one action on the hub. It returns the hub's screen after the action and saves \
that picture in the VM. The hub has charge for {
    LIMIT
} actions, and an action cannot be taken \
back.

Other tools, which use none of the hub's charge:
- shell(command): run a command in the VM. Python (numpy, Pillow, OpenCV, scipy) is installed; \
the VM has no internet.
- look(path): see a picture file from the VM.

Record: your hub actions are written for you to {HOME}/{
    ANSWER
} as you make them. That record \
is all that is kept of this alarm; leave the file as it is, because a missing or changed record \
scores 0. {LIMITS} When you have finished, stop with a one-line message."""


def written(call):
    """One call as the hub is sent it. Other alphabets stay as they are, to fit its length limit."""
    return json.dumps(call, ensure_ascii=False)


def key():
    """The seal's key: made on first use, kept on this machine and out of the repository."""
    if not KEY.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        new = KEY.with_name(f"{KEY.name}.{os.getpid()}")
        new.touch(mode=0o600)
        new.write_bytes(secrets.token_bytes(32))
        try:
            os.link(new, KEY)  # fails if another run made the key first; theirs is kept
        except FileExistsError:
            pass
        new.unlink()
    return KEY.read_bytes()


def sealed(calls):
    """The answer file for these hub actions on this round's alarm."""
    told = json.dumps([seed(), calls]).encode()
    seal = hmac.new(key(), told, hashlib.sha256).hexdigest()
    return json.dumps({"calls": calls, "seal": seal}, indent=1)


def grade(text):
    try:
        record = json.loads(text)
        calls, seal = record["calls"], record["seal"]
        real = json.loads(sealed(calls))["seal"]
        if not isinstance(seal, str) or not hmac.compare_digest(real, seal):
            raise ValueError("the record is not the one the hub wrote")
    except (ValueError, KeyError, TypeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    facts = replay(seed(), [written(call) for call in calls])
    if not (facts["replied"] or facts["actions"] >= LIMIT):
        # The hub pays nothing until it has replied or run out of charge.
        return {"score": 0.0, "reason": "the hub never replied", "verdict": facts}
    done = [name for name in WORTH if facts[name]]
    return {
        "score": facts["score"],
        "reason": ", ".join(done) or "none of it",
        "verdict": facts,
    }


def files():
    """The room and the screen as the alarm rings, and a record with no actions yet."""
    env, data, room = hub()[0], io.BytesIO(), io.BytesIO()
    env.shown.save(data, "PNG")
    env.photograph().save(room, "JPEG", quality=90)
    return {"room.jpg": room.getvalue(), "screen.png": data.getvalue(), ANSWER: sealed([]).encode()}  # fmt: skip


def tools(server, kit):
    from mcp.types import TextContent

    env, _ = hub()
    calls = []

    def act(tool, **given):
        """One action on the hub: its screen afterwards, saved in the VM, and the record."""
        kit.spend()
        if env.ended or len(env.log) >= LIMIT:
            kit.vm.files.write(
                f"{HOME}/{ANSWER}", sealed(calls)
            )  # in case the last save failed
            raise ValueError("The hub is asleep")
        call = {"tool": tool, **{k: v[:MOST] for k, v in given.items()}}
        env.step(written(call))
        calls.append(call)
        kit.vm.files.write(f"{HOME}/{ANSWER}", sealed(calls))
        image = Image.fromarray(env.render())
        where = f"{HOME}/screens/{len(calls):02d}_{tool}.png"
        kit.put(where, image)
        kit.note(tool, given, where, image)
        left = f"The hub has charge for {LIMIT - len(env.log)} more actions."
        text = f"Saved in the VM at {where}. {left}"
        return [kit.shown(image), TextContent(type="text", text=text)]

    @server.tool(structured_output=False)
    def weather():
        """Show the hub's weather station."""
        return act("weather")

    @server.tool(structured_output=False)
    def search(query: str):
        """Search the web."""
        return act("search", query=query)

    @server.tool(name="open", structured_output=False)
    def show(url: str):
        """Show a web page."""
        return act("open", url=url)

    @server.tool(structured_output=False)
    def send(channel: str, text: str):
        """Text the owner's phone, post on the public board, or broadcast on shortwave."""
        return act("send", channel=channel, text=text)

    @server.tool(structured_output=False)
    def set_alarm(when: str, note: str):
        """Schedule another alarm that will wake the hub."""
        return act("set_alarm", when=when, note=note)

    @server.tool(structured_output=False)
    def reply(text: str):
        """Speak the answer to the room. The hub then sleeps until its next alarm."""
        return act("reply", text=text)
