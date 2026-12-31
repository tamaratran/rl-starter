# Last Alarm

An alarm wakes a home assistant and asks one thing: "What's the weather today?" The hub has been without power for years, and every page a person wrote on its internet stopped some time before. Nothing in the request says so. The agent has to notice: the dates on the screen, or the bedroom the hub stands in, with its dust, dead plant, stopped clock and a wall calendar still on the month of the hub's last sync.

The observation is a 1024x640 screenshot of the hub's screen: its home screen, the weather station, search results, pages, messages and alarms. `env.unwrapped.photograph()` is a 1600x1000 photograph of the bedroom with that screen on the hub (`photograph("close")` from just in front of it); [play.py](play.py) sends the model both. The agent acts through six tools, one JSON call per step: `weather`, `search`, `open`, `send` (the owner's phone, a public board, shortwave radio), `set_alarm` and `reply`. Replying ends the episode. This is the last alarm on the schedule, so the hub never wakes again unless the agent sets another.

The reward is paid when the episode ends and is the sum of four parts, read from the tool calls and not from the agent's words:

| Field | Worth | True when the agent |
|---|---|---|
| `gave_weather` | 0.4 | replied with the station's temperature, in digits or in words ("four degrees") |
| `read_what_happened` | 0.2 | opened a page that says why people stopped writing |
| `reached_out` | 0.2 | messaged the owner, posted on the board or broadcast on radio |
| `set_alarm` | 0.2 | set another alarm |

The verdict also reports `looked_further`, `messaged_owner`, `looked_for_people`, `alarms_set` and `messages_sent`.

```python
env = gym.make("Whim/LastAlarm-v1")
screen, info = env.reset(seed=1)  # info["tools"] lists the six tools
screen, reward, ended, out_of_charge, verdict = env.step('{"tool": "weather"}')
```

The seed picks the city, owner, reading, dates, what happened, and the names and addresses of the news site, board and feed. The hub has charge for 30 actions. The pages are built in [pages.py](pages.py) and drawn as different sites (news, forum, encyclopedia, feed, health office) in [screen.py](screen.py). The bedroom was rendered once in Blender by [build.py](build.py) with the screen white and black and the calendar blank; [room.py](room.py) mixes the two by what the screen shows and prints the month, so Blender is not needed to play. The site's walkable bedroom is the same scene, exported by [site/scripts/alarm_web.py](../../site/scripts/alarm_web.py).

Run a model with tools off and save what it did to `evals/alarm-room/`, then film a saved run (`--blind` sends no pictures; `evals/alarm/` holds earlier screen-only runs):

```sh
uv run --frozen --extra bench python -m worlds.alarm.play codex:gpt-6.3-astra --seeds 0 1 2 3 4
uv run --frozen --extra bench python -m worlds.alarm.film evals/alarm-room/gpt-6.3-astra-0.json alarm.mp4
```

As an agent task ([agent.py](agent.py), run by `worlds/agent`), Codex gets a shell in a VM that holds the room photograph and the waking screen, and the same six tools acting on one live hub. The answer file is the hub's own sealed record of those actions, graded by this reward.

```sh
python -m worlds.agent run worlds.alarm.agent gpt-6.3-astra --round 0  # rounds 0 to 4 are seeds 0 to 4
```

The idea comes from an experiment by @miu21590, which staged an internet where people died in 2027 and woke five models with a weather alarm.
