"""Provider calls are tested against a stand-in for the network: no key, no request leaves the machine."""

import json

import pytest
from PIL import Image

from worlds.bench import models
from worlds.orchestration import worker

SCHEMA = {"type": "object", "properties": {"actions": {"type": "array"}}}
PLAN = {"actions": [1, 2]}
IMAGE = Image.new("RGB", (8, 8), "white")


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.ok = body, status, status < 400
        self.text = json.dumps(body)

    def json(self):
        return self.body


@pytest.fixture
def net(monkeypatch):
    """Queue replies; record every request that would have been sent."""
    sent, queue = [], []

    def post(url, headers, json, timeout):
        sent.append({"url": url, "headers": headers, "payload": json})
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    for module in (models, worker):
        monkeypatch.setattr(module.requests, "post", post)
        monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "BENCH_CHAT_KEY"):
        monkeypatch.setenv(name, "test-secret")
    monkeypatch.setenv("BENCH_CHAT_URL", "http://local.test/v1/")
    return sent, queue


BODIES = {
    "anthropic:claude-test": {
        "content": [
            {"type": "text", "text": "thinking"},
            {"type": "tool_use", "name": "submit_plan", "input": PLAN},
        ],
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    },
    "openai:gpt-test": {
        "output": [
            {"type": "reasoning"},
            {"type": "function_call", "arguments": json.dumps(PLAN)},
        ],
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    },
    "chat:local-test": {
        "choices": [
            {"message": {"tool_calls": [{"function": {"arguments": json.dumps(PLAN)}}]}}
        ],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
    },
}
URLS = {
    "anthropic:claude-test": "https://api.anthropic.com/v1/messages",
    "openai:gpt-test": "https://api.openai.com/v1/responses",
    "chat:local-test": "http://local.test/v1/chat/completions",
}


@pytest.mark.parametrize("model", BODIES)
def test_each_provider_sends_the_image_and_reads_back_the_plan(model, net, tmp_path):
    sent, queue = net
    queue.append(Reply(BODIES[model]))
    reply = models.ask(model, "Park the truck.", IMAGE, SCHEMA, tmp_path, budget=512)

    assert reply["proposal"] == PLAN
    assert (reply["input_tokens"], reply["output_tokens"]) == (1000, 200)
    assert reply["cost"] is None  # no list price for an unknown model
    request = sent[0]
    assert request["url"] == URLS[model]
    wire = json.dumps(request["payload"])
    assert "Park the truck." in wire and "base64" in wire
    assert json.dumps(SCHEMA) in wire and "512" in wire
    assert "test-secret" not in wire

    again = models.ask(model, "Park the truck.", IMAGE, SCHEMA, tmp_path, budget=512)
    assert again == reply and len(sent) == 1
    queue.append(Reply(BODIES[model]))
    models.ask(model, "Park the truck now.", IMAGE, SCHEMA, tmp_path, budget=512)
    assert len(sent) == 2


def test_cost_uses_the_list_price_per_million_tokens(net, tmp_path):
    model, (read, written) = next(iter(models.PRICES.items()))
    net[1].append(Reply(BODIES["anthropic:claude-test"]))
    reply = models.ask(model, "Go.", IMAGE, SCHEMA, tmp_path)
    assert reply["cost"] == pytest.approx((1000 * read + 200 * written) / 1e6)


@pytest.mark.parametrize(
    "model, body",
    [
        (
            "anthropic:claude-test",
            {
                "content": [{"type": "text", "text": "ran out"}],
                "usage": {"input_tokens": 5, "output_tokens": 9},
            },
        ),
        (
            "openai:gpt-test",
            {
                "output": [{"type": "function_call", "arguments": '{"actions": [1'}],
                "usage": {"input_tokens": 5, "output_tokens": 9},
            },
        ),
        ("chat:local-test", {"choices": [{"message": {"content": "no tool"}}]}),
    ],
)
def test_a_reply_without_a_complete_plan_is_an_empty_plan(model, body, net, tmp_path):
    net[1].append(Reply(body))
    assert models.ask(model, "Go.", IMAGE, SCHEMA, tmp_path)["proposal"] == {}


def test_busy_servers_are_retried_and_errors_keep_the_key_out(net, tmp_path):
    sent, queue = net
    busy = Reply({"error": "overloaded"}, 529)
    queue.extend(
        [
            busy,
            models.requests.ConnectionError(),
            Reply(BODIES["anthropic:claude-test"]),
        ]
    )
    reply = models.ask("anthropic:claude-test", "Go.", IMAGE, SCHEMA, tmp_path)
    assert reply["proposal"] == PLAN and len(sent) == 3

    queue.extend([busy] * 4)
    with pytest.raises(RuntimeError) as error:
        models.ask("anthropic:claude-test", "Again.", IMAGE, SCHEMA, tmp_path)
    assert "529" in str(error.value) and "test-secret" not in str(error.value)
    assert len(sent) == 7 and len(list(tmp_path.iterdir())) == 1

    queue.append(Reply({"error": "bad key"}, 401))
    with pytest.raises(RuntimeError):
        models.ask("anthropic:claude-test", "Third.", IMAGE, SCHEMA, tmp_path)
    assert len(sent) == 8  # a refused key is not retried


def test_model_names_need_a_known_provider(tmp_path):
    for name in ("claude-test", "nobody:model", "anthropic:"):
        with pytest.raises(ValueError):
            models.ask(name, "Go.", IMAGE, SCHEMA, tmp_path)
    assert models.parse("[1, 2]") == {} and models.parse("not json") == {}


def test_frozen_workers_reuse_one_reply_per_request(net, tmp_path):
    sent, queue = net
    fable = {
        "id": "msg_1",
        "model": "claude-fable-5-2",
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 20},
        "content": [{"type": "tool_use", "name": "submit_plan", "input": PLAN}],
    }
    astra = {
        "id": "resp_1",
        "model": "gpt-6-astra",
        "status": "completed",
        "usage": {"input_tokens": 10, "output_tokens": 20},
        "output": [
            {
                "type": "function_call",
                "name": "submit_plan",
                "arguments": json.dumps(PLAN),
            }
        ],
    }
    queue.extend([Reply(fable), Reply(astra)])
    first = worker.ask("fable", "Park.", IMAGE, SCHEMA, tmp_path)
    second = worker.ask("astra", "Park.", IMAGE, SCHEMA, tmp_path)
    assert first["proposal"] == second["proposal"] == PLAN
    assert first["request_hash"] != second["request_hash"]
    assert (first["completion_status"], second["completion_status"]) == (
        "tool_use",
        "completed",
    )
    assert worker.ask("fable", "Park.", IMAGE, SCHEMA, tmp_path) == first
    assert len(sent) == 2

    recorded = {first["request_hash"]: first}
    assert worker.ask("fable", "Park.", IMAGE, SCHEMA, recorded=recorded) == first
    with pytest.raises(ValueError, match="No recorded reply"):
        worker.ask("fable", "Park somewhere else.", IMAGE, SCHEMA, recorded=recorded)
    with pytest.raises(ValueError):
        worker.ask("fable", "Park.", IMAGE, SCHEMA)
    assert len(sent) == 2


def test_frozen_worker_with_no_plan_or_no_credits_fails_plainly(net, tmp_path):
    sent, queue = net
    empty = {
        "id": "msg_2",
        "model": "claude-fable-5-2",
        "stop_reason": "max_tokens",
        "usage": {},
        "content": [{"type": "text", "text": "still thinking"}],
    }
    queue.append(Reply(empty))
    reply = worker.ask("fable", "Park.", IMAGE, SCHEMA, tmp_path)
    assert reply["proposal"] == {} and reply["completion_status"] == "max_tokens"

    queue.append(Reply({"error": {"message": "You have no credits remaining"}}, 429))
    with pytest.raises(RuntimeError, match="no credits") as error:
        worker.ask("astra", "Park.", IMAGE, SCHEMA, tmp_path)
    assert "test-secret" not in str(error.value) and len(sent) == 2


def test_openrouter_gemini_and_ollama_providers_route_to_their_endpoints(
    net, monkeypatch, tmp_path
):
    sent, queue = net
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")

    chat_body = BODIES["chat:local-test"]
    content_json_body = {
        "choices": [{"message": {"content": json.dumps(PLAN)}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
    }
    queue.extend([Reply(chat_body), Reply(chat_body), Reply(content_json_body)])

    r1 = models.ask("openrouter:google/gemini-2.5-pro", "Go.", IMAGE, SCHEMA, tmp_path)
    r2 = models.ask("gemini:gemini-2.5-pro", "Go.", IMAGE, SCHEMA, tmp_path)
    r3 = models.ask("ollama:qwen2.5vl", "Go.", IMAGE, SCHEMA, tmp_path)

    assert r1["proposal"] == PLAN and r2["proposal"] == PLAN and r3["proposal"] == PLAN
    assert [s["url"] for s in sent] == [
        "https://openrouter.ai/api/v1/chat/completions",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "http://127.0.0.1:11434/v1/chat/completions",
    ]
    assert sent[0]["headers"]["Authorization"] == "Bearer or-key"
    assert sent[1]["headers"]["Authorization"] == "Bearer gem-key"
    assert (r3["input_tokens"], r3["output_tokens"]) == (50, 10)


def test_command_harness_optional_usage_and_no_cache(tmp_path):
    script = tmp_path / "h.py"
    script.write_text(
        "import json, sys\n"
        "req = json.load(sys.stdin)\n"
        "print(json.dumps({'actions': [1, 2], '_usage': {'input_tokens': 123, 'output_tokens': 45}}))\n"
    )
    import sys

    model = f"command:{sys.executable} {script}"
    reply = models.ask(model, "Go.", IMAGE, SCHEMA, tmp_path / "cache")
    assert reply["proposal"] == PLAN
    assert (reply["input_tokens"], reply["output_tokens"]) == (123, 45)
    assert "_usage" not in reply["proposal"]

    # use_cache=False re-runs the harness instead of returning the cached reply
    script.write_text("import json\nprint(json.dumps({'actions': [9]}))\n")
    fresh = models.ask(model, "Go.", IMAGE, SCHEMA, tmp_path / "cache", use_cache=False)
    assert fresh["proposal"] == {"actions": [9]}


def test_builtin_cli_harnesses_invoke_their_modules(monkeypatch, tmp_path):
    seen = []

    def fake_run(argv, prompt, pictures, schema, budget):
        seen.append(argv)
        return PLAN, 0, 0

    monkeypatch.setattr(models, "_run_command", fake_run)
    r1 = models.ask("claude-code:claude-sonnet-5-5", "Go.", IMAGE, SCHEMA, tmp_path)
    r2 = models.ask("codex:gpt-6.3-astra", "Go.", IMAGE, SCHEMA, tmp_path)
    assert r1["proposal"] == PLAN and r2["proposal"] == PLAN
    assert seen[0][-3:] == ["-m", "worlds.bench.claude_code", "claude-sonnet-5-5"]
    assert seen[1][-3:] == ["-m", "worlds.bench.codex", "gpt-6.3-astra"]


def test_provider_status_lists_every_provider():
    names = {item["provider"] for item in models.provider_status()}
    assert names == set(models.PROVIDERS)


def test_chat_with_custom_url_does_not_leak_openai_api_key(net, monkeypatch, tmp_path):
    sent, queue = net
    monkeypatch.delenv("BENCH_CHAT_KEY", raising=False)
    monkeypatch.setenv("BENCH_CHAT_URL", "http://custom.local/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    queue.append(Reply(BODIES["chat:local-test"]))
    models.ask("chat:local-test", "Go.", IMAGE, SCHEMA, tmp_path)
    assert sent[0]["headers"]["Authorization"] == "Bearer none"
