"""Ask any model or harness for a structured plan. A model is named `provider:name`.

anthropic:<model>    Anthropic Messages API               ANTHROPIC_API_KEY
openai:<model>       OpenAI Responses API                 OPENAI_API_KEY
openrouter:<model>   OpenRouter chat completions          OPENROUTER_API_KEY
gemini:<model>       Google Gemini API                    GEMINI_API_KEY (or GOOGLE_API_KEY)
ollama:<model>       Local Ollama server                  OLLAMA_HOST (default localhost:11434)
chat:<model>         Any OpenAI-compatible chat endpoint  BENCH_CHAT_URL (or OPENAI_BASE_URL), BENCH_CHAT_KEY
claude-code:<model>  Claude Code CLI harness              claude on PATH
codex:<model>        Codex CLI harness                    codex on PATH
command:<shell>      Any harness: reads JSON on stdin, prints the plan as JSON
"""

import base64
import contextlib
import contextvars
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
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


def media(picture):
    """The type of a base64 picture; JPEG data always opens with these characters."""
    return "image/jpeg" if picture.startswith("/9j/") else "image/png"


def anthropic(name, prompt, pictures, schema, budget):
    content = [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": media(picture), "data": picture},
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
        {"type": "input_image", "image_url": f"data:{media(picture)};base64," + picture}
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


def _chat_completion(url, key, name, prompt, pictures, schema, budget):
    content = [{"type": "text", "text": prompt}]
    content += [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{media(picture)};base64," + picture},
        }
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
    headers = {"Authorization": "Bearer " + key}
    body = post(url, headers, payload)
    message = body["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    usage = body.get("usage", {})
    if calls:
        plan = parse(calls[0]["function"]["arguments"])
    else:
        plan = parse(message.get("content") or "")
    return plan, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


def chat(name, prompt, pictures, schema, budget):
    if os.environ.get("BENCH_CHAT_URL"):
        base = os.environ["BENCH_CHAT_URL"]
        key = os.environ.get("BENCH_CHAT_KEY") or "none"
    else:
        base = os.environ["OPENAI_BASE_URL"]
        key = (
            os.environ.get("BENCH_CHAT_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "none"
        )
    url = base.rstrip("/") + "/chat/completions"
    return _chat_completion(url, key, name, prompt, pictures, schema, budget)


def openrouter(name, prompt, pictures, schema, budget):
    url = "https://openrouter.ai/api/v1/chat/completions"
    return _chat_completion(
        url, os.environ["OPENROUTER_API_KEY"], name, prompt, pictures, schema, budget
    )


def gemini(name, prompt, pictures, schema, budget):
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
    return _chat_completion(url, key, name, prompt, pictures, schema, budget)


def ollama(name, prompt, pictures, schema, budget):
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    base = host if host.endswith("/v1") else host + "/v1"
    return _chat_completion(
        base + "/chat/completions", "ollama", name, prompt, pictures, schema, budget
    )


def _run_command(argv, prompt, pictures, schema, budget):
    with tempfile.TemporaryDirectory() as folder:
        images = []
        for index, picture in enumerate(pictures):
            name = "observation" if index == 0 else f"observation-{index}"
            kind = media(picture).removeprefix("image/").replace("jpeg", "jpg")
            images.append(str(Path(folder) / f"{name}.{kind}"))
            Path(images[-1]).write_bytes(base64.b64decode(picture))
        request = {
            "prompt": prompt,
            "image": images[0] if images else None,
            "images": images,
            "schema": schema,
            "max_tokens": budget,
        }
        done = subprocess.run(
            argv,
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
    if done.returncode:  # a failed harness is a failed call, never a kept empty reply
        raise RuntimeError(f"{argv[0]} failed: {done.stderr.strip()[-300:]}")
    lines = done.stdout.strip().splitlines()
    plan = parse(lines[-1] if lines else "")
    read, written = 0, 0
    usage = plan.pop("_usage", None)
    if isinstance(usage, dict):
        read = int(usage.get("input_tokens") or 0)
        written = int(usage.get("output_tokens") or 0)
    return plan, read, written


def command(line, prompt, pictures, schema, budget):
    return _run_command(shlex.split(line), prompt, pictures, schema, budget)


def claude_code(name, prompt, pictures, schema, budget):
    argv = [sys.executable, "-m", "worlds.bench.claude_code", name]
    return _run_command(argv, prompt, pictures, schema, budget)


def codex(name, prompt, pictures, schema, budget):
    argv = [sys.executable, "-m", "worlds.bench.codex", name]
    return _run_command(argv, prompt, pictures, schema, budget)


def antigravity(name, prompt, pictures, schema, budget):
    argv = [sys.executable, "-m", "worlds.bench.antigravity", name]
    return _run_command(argv, prompt, pictures, schema, budget)


def parse(text):
    try:
        plan = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return plan if isinstance(plan, dict) else {}


PROVIDERS = {
    "anthropic": anthropic,
    "openai": openai,
    "openrouter": openrouter,
    "gemini": gemini,
    "ollama": ollama,
    "chat": chat,
    "claude-code": claude_code,
    "codex": codex,
    "antigravity": antigravity,
    "command": command,
}


def provider_status():
    """Describe every built-in provider/harness and whether it is configured on this machine."""
    specs = [
        (
            "anthropic",
            "anthropic:claude-sonnet-5-5",
            "ANTHROPIC_API_KEY",
            bool(os.environ.get("ANTHROPIC_API_KEY")),
            "ANTHROPIC_API_KEY set"
            if os.environ.get("ANTHROPIC_API_KEY")
            else "set ANTHROPIC_API_KEY",
        ),
        (
            "openai",
            "openai:gpt-6.3-astra",
            "OPENAI_API_KEY",
            bool(os.environ.get("OPENAI_API_KEY")),
            "OPENAI_API_KEY set"
            if os.environ.get("OPENAI_API_KEY")
            else "set OPENAI_API_KEY",
        ),
        (
            "openrouter",
            "openrouter:google/gemini-2.5-pro",
            "OPENROUTER_API_KEY",
            bool(os.environ.get("OPENROUTER_API_KEY")),
            "OPENROUTER_API_KEY set"
            if os.environ.get("OPENROUTER_API_KEY")
            else "set OPENROUTER_API_KEY",
        ),
        (
            "gemini",
            "gemini:gemini-2.5-pro",
            "GEMINI_API_KEY",
            bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
            "GEMINI_API_KEY set"
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            else "set GEMINI_API_KEY or GOOGLE_API_KEY",
        ),
        (
            "ollama",
            "ollama:qwen2.5vl",
            "OLLAMA_HOST (default localhost:11434)",
            bool(shutil.which("ollama") or os.environ.get("OLLAMA_HOST")),
            os.environ.get("OLLAMA_HOST")
            or (
                "ollama on PATH"
                if shutil.which("ollama")
                else "install ollama or set OLLAMA_HOST"
            ),
        ),
        (
            "chat",
            "chat:my-model",
            "BENCH_CHAT_URL (or OPENAI_BASE_URL)",
            bool(os.environ.get("BENCH_CHAT_URL") or os.environ.get("OPENAI_BASE_URL")),
            os.environ.get("BENCH_CHAT_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "set BENCH_CHAT_URL",
        ),
        (
            "claude-code",
            "claude-code:claude-sonnet-5-5",
            "claude CLI",
            bool(shutil.which("claude")),
            shutil.which("claude") or "install Claude Code CLI",
        ),
        (
            "codex",
            "codex:gpt-6.3-astra",
            "codex CLI",
            bool(shutil.which("codex")),
            shutil.which("codex") or "install Codex CLI",
        ),
        (
            "antigravity",
            "antigravity:gemini-helium-medium",
            "agy CLI",
            bool(shutil.which("agy")),
            shutil.which("agy") or "install Antigravity CLI (agy)",
        ),
        (
            "command",
            "command:python examples/harness.py",
            "any executable",
            True,
            "reads JSON on stdin, prints plan JSON on stdout",
        ),
    ]
    return [
        {
            "provider": provider,
            "example": example,
            "needs": needs,
            "ready": ready,
            "detail": detail,
        }
        for provider, example, needs, ready, detail in specs
    ]


def encode(image):
    """PNG, or JPEG for a picture marked `info["lossy"]`: many video frames outgrow a request."""
    buffer = BytesIO()
    if image.info.get("lossy"):
        image.save(buffer, format="JPEG", quality=90)
    else:
        image.save(buffer, format="PNG", compress_level=3)
    return base64.b64encode(buffer.getvalue()).decode()


def request(model, prompt, image, schema, budget=16384):
    """The pictures as sent and the key a reply to this exact request is saved under."""
    several = image is None or isinstance(image, (list, tuple))
    pictures = [encode(each) for each in image or []] if several else [encode(image)]
    seen = pictures if several else pictures[0]
    text = json.dumps([model, prompt, seen, schema, budget], sort_keys=True)
    return pictures, hashlib.sha256(text.encode()).hexdigest()


CALLS = contextvars.ContextVar("calls", default=None)


@contextlib.contextmanager
def calls():
    """Collect, in order, the key of every request `ask` makes inside this block."""
    made = []
    token = CALLS.set(made)
    try:
        yield made
    finally:
        CALLS.reset(token)


def keep(cache, key, prompt, pictures, schema):
    """Save what this request sent, under the replies: `inputs/<key>.json` names the pictures.

    Pictures are rendered again on every run and differ by a few bytes between machines, so
    the reply alone cannot show what the model saw. Each picture is stored once by its content.
    """
    folder = Path(cache) / "inputs"
    note = folder / f"{key}.json"
    if note.exists():
        return
    names = []
    for picture in pictures:
        data = base64.b64decode(picture)
        kind = "jpg" if data[:2] == b"\xff\xd8" else "png"
        name = f"{hashlib.sha256(data).hexdigest()}.{kind}"
        file = folder / "pictures" / name
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        names.append(name)
    sent = {"prompt": prompt, "pictures": names, "schema": schema}
    folder.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(sent) + "\n")


def ask(model, prompt, image, schema, cache, budget=16384, use_cache=True):
    """Return the plan with its token use and list-price cost. Replies are kept by exact request.

    `image` is one picture, a list of pictures shown in order, or None for text alone.
    """
    provider, _, name = model.partition(":")
    if provider not in PROVIDERS or not name:
        raise ValueError(
            f"Name the model as provider:name with a provider from {sorted(PROVIDERS)}"
        )
    pictures, key = request(model, prompt, image, schema, budget)
    if CALLS.get() is not None:
        CALLS.get().append(key)
    cached = use_cache and not os.environ.get("BENCH_NO_CACHE")
    path = Path(cache) / f"{key}.json" if cache is not None else None
    if cached and path is not None and path.exists():
        keep(cache, key, prompt, pictures, schema)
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
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(reply) + "\n")
        keep(cache, key, prompt, pictures, schema)
    return reply
