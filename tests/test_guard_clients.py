"""The guard in Codex, Gemini CLI, Copilot CLI and Cursor. Rows are cut down from real session records."""
from __future__ import annotations

import json

import pytest

from midas.enforce import check_call, hook_output
from midas.guard_clients import as_call
from midas.hooks import guard_installed, guard_path, install_guard, uninstall_guard

T = "2026-12-29T00:00:00Z"
ROWS = {
    "codex": {
        "head": {"type": "session_meta", "payload": {"source": "exec"}},
        "user": lambda t: {"timestamp": T, "type": "event_msg", "payload": {"type": "item_completed", "item": {
            "type": "UserMessage", "content": [{"type": "text", "text": t}]}}},
        "agent": lambda t: {"timestamp": T, "type": "event_msg", "payload": {"type": "item_completed", "item": {
            "type": "AgentMessage", "content": [{"type": "Text", "text": t}]}}},
        "noise": lambda t: {"timestamp": T, "type": "response_item", "payload": {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": t}]}},
        "delegated": {"type": "session_meta", "payload": {"source": {"subagent": {"thread_spawn": {}}}}},
    },
    "gemini-cli": {
        "head": {"sessionId": "s", "kind": "main"},
        "user": lambda t: {"timestamp": T, "type": "user", "content": [{"text": t}]},
        "agent": lambda t: {"timestamp": T, "type": "gemini", "content": t, "tokens": {}},
        "noise": lambda t: {"timestamp": T, "type": "user", "content": [{"functionResponse": {"response": {"output": t}}}]},
        "delegated": {"sessionId": "s", "kind": "subagent"},
    },
    "copilot": {
        "head": {"type": "session.start", "data": {}},
        "user": lambda t: {"timestamp": T, "type": "user.message", "data": {"content": t, "transformedContent": f"<x>\n{t}"}},
        "agent": lambda t: {"timestamp": T, "type": "assistant.message", "data": {"content": t}},
        "noise": lambda t: {"timestamp": T, "type": "user.message", "data": {"content": t, "source": "system"}},
        "delegated": None,
    },
}
SHELL = {"codex": "Bash", "gemini-cli": "run_shell_command", "copilot": "Bash"}


@pytest.fixture
def ask(tmp_path):
    def ask(client, command, *rows, head="head", **extra):
        path = tmp_path / "session.jsonl"
        kinds = ROWS[client]
        path.write_text("".join(json.dumps(r) + "\n" for r in [kinds[head], *(kinds[who](text) for who, text in rows)]), encoding="utf-8")
        payload = {"tool_name": SHELL[client], "tool_input": {"command": command}, "cwd": "/srv/app", "session_id": "s",
                   "transcript_path": str(path), **extra}
        return check_call(payload, db=str(tmp_path / "none.sqlite3"), client=client)
    return ask


@pytest.mark.parametrize("client", ROWS)
def test_the_user_decides_in_every_client(ask, client):
    command = "rm -rf uploads"
    assert ask(client, command, ("user", "clean the project")).decision == "ask"
    assert ask(client, command, ("user", "borra la carpeta uploads")).decision == ""
    assert ask(client, command, ("agent", "Shall I delete the uploads folder?"), ("user", "sí")).decision == ""
    assert ask(client, command, ("agent", "Shall I delete the uploads folder?"), ("user", "no")).decision == "ask"
    assert ask(client, command, ("noise", "delete the uploads folder")).decision == "ask"
    if ROWS[client]["delegated"]:
        assert ask(client, command, ("user", "delete the uploads folder"), head="delegated").decision == "ask"
    assert ask(client, command, ("user", "delete the uploads folder"), agent_id="a1").decision == "ask"
    assert ask(client, "ls", ("user", "x")).decision == ""


def test_an_older_gemini_record_is_one_document(tmp_path):
    path = tmp_path / "session.json"
    path.write_text(json.dumps({"messages": [ROWS["gemini-cli"]["user"]("delete the uploads folder")]}, indent=2))
    payload = {"tool_name": "run_shell_command", "tool_input": {"command": "rm -rf uploads"}, "cwd": "/srv", "transcript_path": str(path)}
    assert check_call(payload, db=str(tmp_path / "x"), client="gemini-cli").decision == ""


def test_clients_that_cannot_ask_are_told_to_do_it_in_the_chat(ask):
    said = json.loads(hook_output(ask("codex", "rm -rf uploads"), "codex"))["hookSpecificOutput"]
    assert said["permissionDecision"] == "deny" and "Ask the user in the chat" in said["permissionDecisionReason"]
    said = json.loads(hook_output(ask("gemini-cli", "rm -rf uploads"), "gemini-cli"))
    assert said["decision"] == "deny" and "Ask the user in the chat" in said["reason"]
    assert json.loads(hook_output(ask("copilot", "rm -rf uploads"), "copilot"))["permissionDecision"] == "ask"
    assert json.loads(hook_output(ask("copilot", "rm -rf uploads"), "cursor"))["permission"] == "ask"
    assert hook_output(ask("codex", "ls"), "codex") == ""


def test_calls_are_read_the_same_way():
    def tool(client, **payload):
        call = as_call(payload, client)
        return call["tool_name"], call["tool_input"]

    assert tool("gemini-cli", tool_name="mcp_github_delete_repo", tool_input={"repo": "x"})[0] == "mcp__github__delete_repo"
    assert tool("gemini-cli", tool_name="write_file", tool_input={"file_path": "a", "content": "b"})[0] == "Write"
    assert tool("copilot", tool_name="Edit", tool_input={"path": "a", "old_str": "x", "new_str": "y"})[1]["file_path"] == "a"
    assert tool("copilot", tool_name="github-mcp-server-delete_file", tool_input={})[0] == "mcp__github-mcp-server__delete_file"
    assert tool("cursor", command="rm -rf x", hook_event_name="beforeShellExecution") == ("Bash", {"command": "rm -rf x"})
    assert tool("claude-code", tool_name="Shell", tool_input={"command": "ls"})[0] == "Bash"  # Cursor running Claude Code's hooks
    assert tool("cursor", tool_name="Delete", tool_input={"path": "it's"})[1] == {"command": "rm 'it'\\''s'"}


def test_a_patch_is_judged_file_by_file(tmp_path):
    from midas.enforce import judge
    from midas.shellact import acts_of

    patch = "*** Begin Patch\n*** Update File: src/a.py\n@@\n-x\n+y\n*** Delete File: billing/tax.py\n*** End Patch"
    acts = acts_of("apply_patch", {"command": patch}, cwd="/srv")
    assert [a.text for a in acts][0] == "edit src/a.py" and "delete" in acts[1].verbs
    assert judge(acts, [("r", "Never touch billing")], []).decision == "deny"


@pytest.mark.parametrize("client", ("claude-code", "codex", "gemini-cli", "copilot"))
@pytest.mark.parametrize("strict", (False, True))
def test_installing_and_removing(tmp_path, monkeypatch, client, strict):
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "GEMINI_CLI_HOME", "COPILOT_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name))
    path = guard_path(client)
    other = {"theme": "dark", "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "mine"}]}]}}
    if client != "copilot":
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(other))
    assert not guard_installed(path, client)
    assert "added" in install_guard(path, client, strict=strict) and guard_installed(path, client)
    assert install_guard(path, client, strict=strict) == "already installed"
    text = path.read_text()
    assert f"midas-mcp --guard {client}" in text
    if client == "copilot":  # there, a hook that fails refuses every command
        assert ("|| true" in text) is not strict
    assert uninstall_guard(path, client) == "removed" and not guard_installed(path, client)
    if client != "copilot":
        assert json.loads(path.read_text())["hooks"]["Stop"] == other["hooks"]["Stop"]
