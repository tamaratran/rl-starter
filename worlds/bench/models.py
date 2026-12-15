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


def anthropic(name, prompt, picture, schema, budget):
    content = [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": picture},
        },
        {"type": "text", "text": prompt},
    ]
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


def openai(name, prompt, picture, schema, budget):
    content = [
        {"type": "input_text", "text": prompt},
        {"type": "input_image", "image_url": "data:image/png;base64," + picture},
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


def chat(name, prompt, picture, schema, budget):
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture}},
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


def command(line, prompt, picture, schema, budget):
    with tempfile.TemporaryDirectory() as folder:
        image = Path(folder) / "observation.png"
        image.write_bytes(base64.b64decode(picture))
        request = {
            "prompt": prompt,
            "image": str(image),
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
    lines = done.stdout.strip().splitlines()
    return parse(lines[-1] if lines else ""), 0, 0


def parse(text):
    try:
        plan = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return plan if isinstance(plan, dict) else {}


PROVIDERS = {"anthropic": anthropic, "openai": openai, "chat": chat, "command": command}


def ask(model, prompt, image, schema, cache, budget=16384):
    """Return the plan with its token use and list-price cost. Replies are kept by exact request."""
    provider, _, name = model.partition(":")
    if provider not in PROVIDERS or not name:
        raise ValueError(
            f"Name the model as provider:name with a provider from {sorted(PROVIDERS)}"
        )
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=3)
    picture = base64.b64encode(buffer.getvalue()).decode()
    request = json.dumps([model, prompt, picture, schema, budget], sort_keys=True)
    key = hashlib.sha256(request.encode()).hexdigest()
    path = Path(cache) / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    started = time.time()
    plan, read, written = PROVIDERS[provider](name, prompt, picture, schema, budget)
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
