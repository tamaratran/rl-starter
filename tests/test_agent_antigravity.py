import json
from pathlib import Path

from worlds.agent import antigravity_reply, antigravity_strays
from worlds.bench.antigravity_strict import listed


def tool(name, **given):
    step = {"step_type": "tool", "state": "DONE", "tool_name": name}
    return json.dumps({"step_update": step | {"tool_info": {"parameters": given}}})


def test_listed_turns_a_slug_into_antigravitys_name():
    assert listed("gemini-neon-low") == "Gemini Neon (Low)"
    assert listed("Gemini Neon (High)") == "Gemini Neon (High)"
    assert listed("gemini-neon") == "gemini-neon"


def test_strays_allow_only_the_vm_tools_and_their_descriptions():
    schema = Path.home() / ".gemini/antigravity-cli/mcp/vm/tilt.json"
    events = [
        tool("call_mcp_tool", ServerName="vm", ToolName="tilt"),
        tool("read_file", Path=str(schema)),
        tool("read_file", Path=str(Path.home() / ".gemini/antigravity-cli/brain/x/.system_generated/steps/2/media_0.png")),  # fmt: skip
        "not json",
    ]
    assert antigravity_strays("\n".join(events)) == []
    events += [tool("read_file", Path="/etc/hosts"), tool("call_mcp_tool", ServerName="web")]
    assert antigravity_strays("\n".join(events)) == ["call_mcp_tool", "read_file"]


def test_reply_is_the_last_result():
    rows = [{"event": "result", "result": {"response": "first"}}, {"event": "other"}]
    rows.append({"event": "result", "result": {"response": "done"}})
    assert antigravity_reply("\n".join(map(json.dumps, rows))) == "done"
    assert antigravity_reply("") == ""
