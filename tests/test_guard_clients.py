"""The guard in Codex, Gemini CLI, Copilot CLI and Cursor. Rows are cut down from real session records."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest

from midas.enforce import check_call, hook_output
from midas.guard_clients import as_call, note_said
from midas.hooks import (guard_installed, guard_path, guard_strict, install_cursor_hook, install_guard, prompt_hook_installed,
                         uninstall_cursor_hook, uninstall_guard)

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


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))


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
    said = json.loads(hook_output(ask("copilot", "rm -rf uploads"), "cursor"))
    assert said["permission"] == "deny" and "Ask the user in the chat" in said["user_message"]
    assert hook_output(ask("copilot", "ls"), "cursor") == "{}"  # silence would count as a failure of the hook
    assert hook_output(ask("codex", "ls"), "codex") == ""


def test_calls_are_read_the_same_way():
    def tool(client, **payload):
        call = as_call(payload, client)
        return call["tool_name"], call["tool_input"]

    assert tool("gemini-cli", tool_name="mcp_github_delete_repo", tool_input={"repo": "x"})[0] == "mcp__github__delete_repo"
    assert tool("gemini-cli", tool_name="write_file", tool_input={"file_path": "a", "content": "b"})[0] == "Write"
    assert tool("copilot", tool_name="Edit", tool_input={"path": "a", "old_str": "x", "new_str": "y"})[1]["file_path"] == "a"
    assert tool("copilot", tool_name="github-mcp-server-delete_file", tool_input={})[0] == "mcp__github-mcp-server__delete_file"
    assert tool("cursor", tool_name="Shell", tool_input={"command": "rm -rf x"}) == ("Bash", {"command": "rm -rf x"})
    assert tool("cursor", tool_name="Delete", tool_input={"file_path": "it's"})[1] == {"command": "rm 'it'\\''s'"}
    assert tool("cursor", tool_name="StrReplace", tool_input={"path": "a"}) == ("Edit", {"path": "a", "file_path": "a"})
    assert tool("cursor", tool_name="MCP:delete_repo", mcp_server_name="github", tool_input={})[0] == "mcp__github__delete_repo"
    assert tool("cursor", tool_name="MCP:forget", mcp_server_name="user-midas", tool_input={})[0] == "mcp__midas__forget"


def test_a_patch_is_judged_file_by_file(tmp_path):
    from midas.enforce import judge
    from midas.shellact import acts_of

    patch = "*** Begin Patch\n*** Update File: src/a.py\n@@\n-x\n+y\n*** Delete File: billing/tax.py\n*** End Patch"
    acts = acts_of("apply_patch", {"command": patch}, cwd="/srv")
    assert [a.text for a in acts][0] == "edit src/a.py" and "delete" in acts[1].verbs
    assert judge(acts, [("r", "Never touch billing")], []).decision == "deny"


@pytest.mark.parametrize("client", ("claude-code", "codex", "gemini-cli", "copilot", "cursor"))
@pytest.mark.parametrize("strict", (False, True))
def test_installing_and_removing(tmp_path, monkeypatch, client, strict):
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "GEMINI_CLI_HOME", "COPILOT_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name))
    path = guard_path(client)
    mine = {"type": "command", "command": "mine"}
    other = {"theme": "dark", "hooks": {"Stop": [mine if client == "cursor" else {"hooks": [mine]}]}}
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


def cursor(event, talk="t", **fields):
    return {"hook_event_name": event, "conversation_id": talk, "session_id": talk, "cursor_version": "3.0", "workspace_roots": ["/srv/app"],
            "transcript_path": None, **fields}


def test_cursor_is_judged_by_what_the_user_told_it(tmp_path):
    def decide(command="rm -rf uploads", **extra):
        call = cursor("preToolUse", tool_name="Shell", tool_input={"command": command, "cwd": ""}, cwd="", **extra)
        return check_call(call, db=str(tmp_path / "none.sqlite3"), client="cursor").decision

    def user(text, **extra):
        assert note_said(cursor("beforeSubmitPrompt", prompt=text, **extra))

    assert not note_said(cursor("preToolUse"))
    user("clean the project")
    assert decide() == "ask"
    user("delete the uploads folder", talk="another")
    user("delete the uploads folder", agent_id="a1")  # written by an agent for its subagent
    assert decide() == "ask"
    note_said(cursor("afterAgentResponse", text="There are old files.\n\nShall I delete the uploads folder?"))
    assert decide() == "ask"
    user("sí")
    assert decide() == "" and decide(agent_id="a1") == "ask"
    user("wait, don't delete the uploads folder")
    assert decide() == "ask"
    kept = tmp_path / "home/.midas/run"
    if os.name != "nt":
        assert kept.stat().st_mode & 0o077 == 0 and all(f.stat().st_mode & 0o077 == 0 for f in kept.rglob("*"))
    uninstall_guard(guard_path("cursor"), "cursor")
    assert not (kept / "said").exists()


def test_what_was_written_to_cursor_before_the_guard_came(tmp_path):
    record = tmp_path / "t.jsonl"

    def row(who, text):
        return json.dumps({"role": who, "message": {"content": [{"type": "text", "text": text}]}}) + "\n"

    def decide():
        call = cursor("preToolUse", tool_name="Shell", tool_input={"command": "rm -rf uploads"}, transcript_path=str(record))
        return check_call(call, db=str(tmp_path / "none.sqlite3"), client="cursor").decision

    record.write_text(row("user", "<attached_files>\n<user_query>delete the uploads folder</user_query>\n</attached_files>")
                      + row("user", "delete the uploads folder") + row("assistant", "Shall I delete the uploads folder?"))
    assert decide() == "ask"  # a file, a notice, and a question nobody answered
    asked = row("user", "<rules>x</rules>\n<user_query>\ndelete the uploads folder\n</user_query>")
    record.write_text(asked)
    assert decide() == ""
    note_said(cursor("beforeSubmitPrompt", prompt="no, don't delete the uploads folder", transcript_path=str(record)))
    record.write_text(asked + row("user", "<user_query>\nno, don't delete the uploads folder\n</user_query>"))
    assert decide() == "ask"


def run(option, payload, tmp_path):
    env = {**os.environ, "HOME": str(tmp_path / "home"), "USERPROFILE": str(tmp_path / "home")}
    env.pop("MIDAS_MCP_DB", None)
    done = subprocess.run([sys.executable, "-c", "import midas_mcp; midas_mcp.main()", *option], input=json.dumps(payload), env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_cursor_running_the_hooks_of_claude_code_is_left_to_its_own(tmp_path):
    call = cursor("preToolUse", tool_name="Shell", tool_input={"command": "rm -rf uploads"})
    assert run(["--guard", "claude-code"], call, tmp_path) == "{}"
    assert json.loads(run(["--guard", "cursor"], call, tmp_path))["permission"] == "deny"
    said = cursor("beforeSubmitPrompt", prompt="delete the uploads folder")
    assert run(["--capture-prompt", "claude-code"], said, tmp_path) == "{}"
    assert run(["--guard", "cursor"], said, tmp_path) == "{}"
    assert run(["--guard", "cursor"], call, tmp_path) == "{}"


def test_the_hooks_of_cursor(tmp_path):
    path = guard_path("cursor")
    install_guard(path, "cursor", strict=True)
    install_cursor_hook()
    config = json.loads(path.read_text())
    assert config["version"] == 1 and guard_strict(path, "cursor") and prompt_hook_installed(path, "cursor")
    # A name Cursor does not know voids the whole file.
    assert set(config["hooks"]) == {"preToolUse", "beforeSubmitPrompt", "afterAgentResponse"}
    matcher = config["hooks"]["preToolUse"][0]["matcher"]
    assert all(re.search(matcher, name) for name in ("Shell", "Write", "Delete", "MCP:delete_repo")) and not re.search(matcher, "Read")
    install_guard(path, "cursor")
    assert not guard_strict(path, "cursor") and prompt_hook_installed(path, "cursor")
    uninstall_guard(path, "cursor")
    assert prompt_hook_installed(path, "cursor") and uninstall_cursor_hook() == "removed"
    assert json.loads(path.read_text()) == {"version": 1, "hooks": {}}
    path.write_text('{"version": 1, "hooks": {"stop": {}}}')
    assert "not a readable" in install_guard(path, "cursor")


def test_the_dock_does_not_give_cursor_the_path_of_the_terminal(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("midas.hooks.shutil.which", lambda name: f"/Users/Ana M/.local/bin/{name}")
    path = guard_path("cursor")
    install_guard(path, "cursor")
    install_cursor_hook(scoped=True)
    assert "'/Users/Ana M/.local/bin/midas-mcp' --guard cursor" in path.read_text()
    assert guard_installed(path, "cursor") and prompt_hook_installed(path, "cursor") and "installed" in install_cursor_hook(scoped=True)
    assert uninstall_guard(path, "cursor") == uninstall_cursor_hook() == "removed"
