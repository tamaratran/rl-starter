"""Frozen API workers. Persist successful replies by the exact inputs for paired comparisons."""

import base64
import hashlib
import json
import os
import time
from io import BytesIO
from uuid import uuid4

import requests

MODELS = {"astra": "gpt-6-astra", "fable": "claude-fable-5-2"}


def ask(worker, prompt, image, schema, cache_dir=None, *, recorded=None):
    model = MODELS[worker]
    buf = BytesIO()
    image.save(buf, format="PNG", compress_level=3)
    data = base64.b64encode(buf.getvalue()).decode()
    name = "submit_plan"
    if worker == "astra":
        url = "https://api.openai.com/v1/responses"
        content = [
            {"type": "input_text", "text": prompt},
            {"type": "input_image", "image_url": "data:image/png;base64," + data},
        ]
        payload = {
            "model": model,
            "input": [{"role": "user", "content": content}],
            "tools": [{"type": "function", "name": name, "parameters": schema}],
            "tool_choice": {"type": "function", "name": name},
            "store": False,
            "reasoning": {"effort": "low"},
            "max_output_tokens": 4096,
        }
    else:
        url = "https://api.anthropic.com/v1/messages"
        content = [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": data},
            },
            {"type": "text", "text": prompt},
        ]
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "tools": [
                {
                    "name": name,
                    "description": "Submit your complete command sequence.",
                    "input_schema": schema,
                }
            ],
            "tool_choice": {"type": "auto"},
            "max_tokens": 4096,
            "output_config": {"effort": "low"},
        }
    signature = json.dumps([url, payload], sort_keys=True)
    key = hashlib.sha256(signature.encode()).hexdigest()
    if recorded is not None:
        if key not in recorded:
            raise ValueError(f"No recorded reply for request {key}")
        return recorded[key]
    if cache_dir is None:
        raise ValueError("Supply a live cache directory or a recorded reply set")
    path = cache_dir / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    if worker == "astra":
        headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    else:
        headers = {
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
        }
    for attempt in range(3):
        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=(15, 150)
            )
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
            continue
        if (
            response.status_code not in (429, 500, 502, 503, 504)
            or attempt == 2
            or "credits" in response.text[:500].lower()
        ):
            break
        time.sleep(3 * (attempt + 1))
    if not response.ok:
        # Avoid writing provider headers or credentials into logs.
        raise RuntimeError(
            f"{model}: HTTP {response.status_code}: {response.json().get('error', {}).get('message', '')[:400]}"
        )
    body = response.json()
    if worker == "astra":
        calls = [
            p
            for p in body["output"]
            if p["type"] == "function_call" and p["name"] == name
        ]
        try:
            proposal = json.loads(calls[0]["arguments"]) if calls else {}
        except (json.JSONDecodeError, KeyError):
            proposal = {}
    else:
        proposal = next(
            (
                p["input"]
                for p in body["content"]
                if p["type"] == "tool_use" and p["name"] == name
            ),
            {},
        )
    result = {
        "request_hash": key,
        "model": body["model"],
        "requested_model": model,
        "request_id": body["id"],
        "usage": body["usage"],
        "completion_status": body.get("stop_reason") or body.get("status"),
        "proposal": proposal,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    temp.write_text(json.dumps(result) + "\n")
    try:
        os.link(temp, path)
    except FileExistsError:
        # Concurrent identical requests must use the same sampled response.
        return json.loads(path.read_text())
    finally:
        temp.unlink()
    return result
