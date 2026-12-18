"""Ask any model for a structured plan. A model is named `provider:name`.

anthropic:<model>   Anthropic Messages API               ANTHROPIC_API_KEY
openai:<model>      OpenAI Responses API                 OPENAI_API_KEY
chat:<model>        any OpenAI-compatible chat endpoint  BENCH_CHAT_URL, BENCH_CHAT_KEY
command:<shell>     any harness: reads a JSON request on stdin, prints the plan as JSON
"""

import base64
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
import time
from io import BytesIO
from pathlib import Path

import requests

TOOL = "submit_plan"
# USD per million input and output tokens at list price.
PRICES = json.loads(Path(__file__).with_name("prices.json").read_text())


def post(url, headers, payload):
    for attempt in range(4):
        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=(15, 600)
            )
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 3:
                raise
            time.sleep(4 * (attempt + 1))
            continue
        if response.status_code not in (429, 500, 502, 503, 504, 529) or attempt == 3:
            break
        time.sleep(4 * (attempt + 1))
    if not response.ok:
        # Keep provider headers and credentials out of logs.
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
    return response.json()


def anthropic(name, prompt, pictures, schema, budget):
    content = [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": picture},
        }
        for picture in pictures
    ]
    content.append({"type": "text", "text": prompt})
    tool = {
        "name": TOOL,
        "description": "Submit your complete answer.",
        "input_schema": schema,
    }
    payload = {
        "model": name,
        "messages": [{"role": "user", "content": content}],
        "tools": [tool],
        "tool_choice": {"type": "auto"},
        "max_tokens": budget,
    }
    headers = {
        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
        "anthropic-version": "2023-06-01",
    }
    body = post("https://api.anthropic.com/v1/messages", headers, payload)
    plans = [p["input"] for p in body["content"] if p["type"] == "tool_use"]
    usage = body["usage"]
    return plans[0] if plans else {}, usage["input_tokens"], usage["output_tokens"]


def openai(name, prompt, pictures, schema, budget):
    content = [{"type": "input_text", "text": prompt}]
    content += [
        {"type": "input_image", "image_url": "data:image/png;base64," + picture}
        for picture in pictures
    ]
    payload = {
        "model": name,
        "input": [{"role": "user", "content": content}],
        "tools": [{"type": "function", "name": TOOL, "parameters": schema}],
        "tool_choice": {"type": "function", "name": TOOL},
        "store": False,
        "max_output_tokens": budget,
    }
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    body = post("https://api.openai.com/v1/responses", headers, payload)
    calls = [p for p in body["output"] if p["type"] == "function_call"]
    usage = body["usage"]
    return (
        parse(calls[0]["arguments"] if calls else ""),
        usage["input_tokens"],
        usage["output_tokens"],
    )


def chat(name, prompt, pictures, schema, budget):
    content = [{"type": "text", "text": prompt}]
    content += [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture}}
        for picture in pictures
    ]
    payload = {
        "model": name,
        "messages": [{"role": "user", "content": content}],
        "tools": [
            {"type": "function", "function": {"name": TOOL, "parameters": schema}}
        ],
        "tool_choice": {"type": "function", "function": {"name": TOOL}},
        "max_tokens": budget,
    }
    headers = {"Authorization": "Bearer " + os.environ.get("BENCH_CHAT_KEY", "none")}
    url = os.environ["BENCH_CHAT_URL"].rstrip("/") + "/chat/completions"
    body = post(url, headers, payload)
    calls = body["choices"][0]["message"].get("tool_calls") or []
    usage = body.get("usage", {})
    plan = parse(calls[0]["function"]["arguments"] if calls else "")
    return plan, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


def command(line, prompt, pictures, schema, budget):
    with tempfile.TemporaryDirectory() as folder:
        images = []
        for index, picture in enumerate(pictures):
            name = "observation.png" if index == 0 else f"observation-{index}.png"
            images.append(str(Path(folder) / name))
            Path(images[-1]).write_bytes(base64.b64decode(picture))
        request = {
            "prompt": prompt,
            "image": images[0] if images else None,
            "images": images,
            "schema": schema,
            "max_tokens": budget,
        }
        done = subprocess.run(
            shlex.split(line),
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
    if done.returncode:  # a failed harness is a failed call, never a kept empty reply
        raise RuntimeError(
            f"{shlex.split(line)[0]} failed: {done.stderr.strip()[-300:]}"
        )
    lines = done.stdout.strip().splitlines()
    return parse(lines[-1] if lines else ""), 0, 0


def parse(text):
    try:
        plan = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return plan if isinstance(plan, dict) else {}


PROVIDERS = {"anthropic": anthropic, "openai": openai, "chat": chat, "command": command}


def encode(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=3)
    return base64.b64encode(buffer.getvalue()).decode()


def ask(model, prompt, image, schema, cache, budget=16384):
    """Return the plan with its token use and list-price cost. Replies are kept by exact request.

    `image` is one picture, a list of pictures shown in order, or None for text alone.
    """
    provider, _, name = model.partition(":")
    if provider not in PROVIDERS or not name:
        raise ValueError(
            f"Name the model as provider:name with a provider from {sorted(PROVIDERS)}"
        )
    several = image is None or isinstance(image, (list, tuple))
    pictures = [encode(each) for each in image or []] if several else [encode(image)]
    seen = pictures if several else pictures[0]
    request = json.dumps([model, prompt, seen, schema, budget], sort_keys=True)
    key = hashlib.sha256(request.encode()).hexdigest()
    path = Path(cache) / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    started = time.time()
    plan, read, written = PROVIDERS[provider](name, prompt, pictures, schema, budget)
    price = PRICES.get(model)
    reply = {
        "request_hash": key,
        "model": model,
        "proposal": plan,
        "input_tokens": read,
        "output_tokens": written,
        "cost": (read * price[0] + written * price[1]) / 1e6 if price else None,
        "seconds": round(time.time() - started, 2),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reply) + "\n")
    return reply
