"""What differs between the agents the guard can stop: the call they report, the answer they expect and
the session record where the user's words are.

Claude Code and Copilot CLI can put a question to the user. Codex, Gemini CLI and Cursor can only refuse,
so there the agent is told to ask in the chat, and the answer is read from the session record. Cursor's
record mixes what the agent said with what it only thought, so there Midas keeps its own (`note_said`).

Checked against Claude Code, Codex 0.180, Gemini CLI 0.74 and Copilot CLI 1.0.129, and against the hook
runner of Cursor's own SDK 1.7.0, not the Cursor app.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .consent import Statement, json_rows, read_rows, read_transcript

CLIENTS = ("claude-code", "codex", "gemini-cli", "copilot", "cursor")
_CANNOT_ASK = ("codex", "gemini-cli", "cursor")  # Cursor takes an "ask" before a tool as a refusal, and drops the reason
_ASK_IN_CHAT = (" Do not run it, or anything with the same effect, yet. Ask the user in the chat with a single yes-or-no question that "
                "says exactly what would be done and to what, and run it again only if they agree.")
_TOOLS = {"run_shell_command": "Bash", "Shell": "Bash", "write_file": "Write", "replace": "Edit", "StrReplace": "Edit",
          "EditNotebook": "NotebookEdit", "ApplyPatch": "apply_patch"}
SAID_DAYS = 7


# ---- the call ------------------------------------------------------------------------------------

def as_call(payload: dict[str, Any], client: str) -> dict[str, Any]:
    """The payload with Claude Code's names for tools and arguments."""
    call = dict(payload)
    tool, arguments = call.get("tool_name"), call.get("tool_input")
    if not isinstance(tool, str) or not isinstance(arguments, dict):
        return call
    arguments = dict(arguments)
    if client == "gemini-cli" and (name := re.match(r"mcp_([^_].*?)_(.+)", tool)):
        tool = f"mcp__{name[1]}__{name[2]}"
    elif client == "cursor" and tool.startswith("MCP:"):
        server = str(call.get("mcp_server_name") or "cursor")  # "user-midas" for one set up in ~/.cursor
        tool = f"mcp__{'midas' if server.endswith('-midas') else server}__{tool[4:]}"
    elif client == "copilot" and "mcp__" not in tool and "-" in tool:
        tool = "mcp__{}__{}".format(*tool.rsplit("-", 1))
    tool = _TOOLS.get(tool, tool)
    for name, theirs in (("file_path", "path"), ("new_string", "new_str"), ("old_string", "old_str"), ("content", "file_text")):
        if tool in ("Edit", "Write", "NotebookEdit", "Delete") and theirs in arguments:
            arguments.setdefault(name, arguments[theirs])
    if tool == "Delete":
        tool, arguments = "Bash", {"command": f"rm {_quoted(str(arguments.get('file_path') or ''))}"}
    if tool == "Bash" and isinstance(arguments.get("dir_path"), str):  # Gemini CLI, relative to the project
        call["cwd"] = os.path.join(str(call.get("cwd") or ""), arguments["dir_path"])
    roots = call.get("workspace_roots")
    if not call.get("cwd") and isinstance(roots, list) and roots:
        call["cwd"] = str(roots[0])
    call.setdefault("session_id", call.get("conversation_id"))
    if client == "copilot" and not call.get("transcript_path") and re.fullmatch(r"[\w-]+", str(call.get("session_id") or "")):
        home = Path(os.getenv("COPILOT_HOME") or Path.home() / ".copilot").expanduser()
        call["transcript_path"] = str(home / "session-state" / call["session_id"] / "events.jsonl")
    return {**call, "tool_name": tool, "tool_input": arguments}


def _quoted(path: str) -> str:
    return "'" + path.replace("'", "'\\''") + "'"


# ---- the user's words ----------------------------------------------------------------------------

def _row(who: str, text: Any, at: Any) -> dict[str, Any]:
    return {"type": who, "timestamp": str(at or ""), "message": {"role": who, "content": text if isinstance(text, str) else ""}}


def _texts(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(str(part["text"]) for part in content or [] if isinstance(part, dict) and isinstance(part.get("text"), str))


def _codex(row: dict) -> Iterable[dict]:
    if row.get("type") != "event_msg":
        return
    event = row.get("payload") or {}
    item = event.get("item") or {}
    if event.get("type") == "item_completed" and item.get("type") in ("UserMessage", "AgentMessage"):
        yield _row("user" if item["type"] == "UserMessage" else "assistant", _texts(item.get("content")), row.get("timestamp"))
    elif event.get("type") in ("user_message", "agent_message"):  # until 2026
        yield _row("user" if event["type"] == "user_message" else "assistant", event.get("message"), row.get("timestamp"))


def _gemini(row: dict) -> Iterable[dict]:
    for message in row.get("messages") or [row]:  # one JSON document in older versions
        if isinstance(message, dict) and message.get("type") in ("user", "gemini"):
            yield _row("user" if message["type"] == "user" else "assistant", _texts(message.get("content")), message.get("timestamp"))


def _copilot(row: dict) -> Iterable[dict]:
    data = row.get("data") or {}
    if row.get("type") in ("user.message", "assistant.message") and not row.get("agentId") and data.get("source") in (None, "user"):
        yield _row(row["type"].split(".")[0], data.get("content"), row.get("timestamp"))


def _cursor(row: dict) -> Iterable[dict]:
    """Only what the person wrote: Cursor adds files, rules and notices to their message, outside these marks."""
    text = _texts((row.get("message") or {}).get("content"))
    if row.get("role") == "user" and (typed := re.search(r"<user_query>((?:(?!<user_query>).)*)</user_query>\s*$", text, re.DOTALL)):
        yield _row("user", typed[1].strip(), "")


_READERS: dict[str, tuple[Callable[[dict], Iterable[dict]], tuple[bytes, ...]]] = {
    "codex": (_codex, (b"UserMessage", b"AgentMessage", b"user_message", b"agent_message")),
    "gemini-cli": (_gemini, (b'"user"', b'"gemini"')),
    "copilot": (_copilot, (b"user.message", b"assistant.message")),
    "cursor": (_cursor, (b"<user_query>",)),
}


def _said() -> Path:
    return Path.home() / ".midas" / "run" / "said"


def forget_said() -> None:
    """Without the guard there is no reason to keep any of it."""
    shutil.rmtree(_said(), ignore_errors=True)


def _said_file(payload: dict[str, Any]) -> Path | None:
    talk = str(payload.get("conversation_id") or payload.get("session_id") or "")
    name = hashlib.sha256(talk.encode("utf-8", "replace")).hexdigest()[:24]
    return _said() / f"{name}.jsonl" if talk and not payload.get("agent_id") else None


def note_said(payload: dict[str, Any]) -> bool:
    """Keep what the person wrote to Cursor, and the end of what it answered, to know what a "yes" is for.
    Whether the payload was that kind of event."""
    who = {"beforeSubmitPrompt": "user", "afterAgentResponse": "assistant"}.get(str(payload.get("hook_event_name")))
    if not who:
        return False
    path, text = _said_file(payload), payload.get("prompt" if who == "user" else "text")
    if path is None or not isinstance(text, str) or not text.strip():
        return True
    row = _row(who, text if who == "user" else text[-4000:], time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    for folder in (path.parent.parent, path.parent):  # each one private: `mode` only reaches the last
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        for old in path.parent.glob("*.jsonl"):
            if old.stat().st_mtime < time.time() - SAID_DAYS * 86_400:
                old.unlink(missing_ok=True)
        # The guard may arrive halfway through a conversation: what was written before is in Cursor's record.
        row["before"] = len(_record(payload, "cursor"))
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def _delegated(path: Path) -> bool:
    """Whether the record is a subagent's: what "the user" says there was written by another agent."""
    with path.open(encoding="utf-8", errors="replace") as handle:
        try:
            first = json.loads(handle.readline())
        except ValueError:
            return False
    details = first.get("payload") if isinstance(first.get("payload"), dict) else first
    return isinstance(details.get("source"), dict) or details.get("kind") == "subagent"


def statements(payload: dict[str, Any], client: str) -> list[Statement]:
    """What the user said in this session, oldest first. Nothing readable means nothing approved."""
    if client == "claude-code":
        return read_transcript(payload.get("transcript_path"))
    rows = _record(payload, client)
    if client == "cursor" and (path := _said_file(payload)) and path.exists():
        try:
            noted = list(json_rows(path))
            rows = rows[:noted[0]["before"]] + noted
        except (OSError, LookupError, TypeError):
            pass
    # Gemini CLI writes a message again each time it grows.
    return read_rows(row for row, after in zip(rows, [*rows[1:], None]) if row != after)


def _record(payload: dict[str, Any], client: str) -> list[dict]:
    """The client's own record of the session, in Claude Code's shape."""
    path = payload.get("transcript_path")
    if not path or client not in _READERS or payload.get("agent_id"):
        return []
    reader, marks = _READERS[client]
    try:
        if _delegated(Path(str(path))):
            return []
        # Older versions of Gemini CLI keep one JSON document instead of a row per message.
        record = [json.loads(Path(str(path)).read_text(encoding="utf-8"))] if str(path).endswith(".json") \
            else json_rows(Path(str(path)), marks)
        return [out for row in record if isinstance(row, dict) for out in reader(row)]
    except (OSError, ValueError, AttributeError, TypeError, KeyError):
        return []


_WROTE = re.compile(rb'"(?:Edit|Write|MultiEdit|NotebookEdit|StrReplace|EditNotebook|ApplyPatch|replace|write_file|create|edit)"|apply_patch|sed -i|>>? ?[^&=]|\btee ')


def agent_wrote(payload: dict[str, Any], files: Iterable[str]) -> bool:
    """Whether every one of `files` was written by the agent in this session, as far as its record tells."""
    left = {os.path.basename(f).encode() for f in files}
    calls = (b'"tool_use"', b'"function_call"', b'"custom_tool_call"', b'"toolCalls"', b'"tool.execution_start"')
    try:
        with open(str(payload.get("transcript_path") or ""), "rb") as handle:
            for line in handle:
                if any(name in line for name in left) and any(c in line for c in calls) and _WROTE.search(line):
                    left = {name for name in left if name not in line}
    except OSError:
        return False
    return not left


# ---- the answer ----------------------------------------------------------------------------------

def answer_for(decision: str, reason: str, client: str) -> str:
    """The JSON the client expects. Silence when there is nothing to object to, which Cursor would take as a failure."""
    if not decision:
        return "{}" if client == "cursor" else ""
    if decision == "ask" and client in _CANNOT_ASK:
        decision, reason = "deny", reason + _ASK_IN_CHAT
    if client == "gemini-cli":
        answer: dict[str, Any] = {"decision": decision, "reason": reason}
    elif client == "cursor":
        answer = {"permission": decision, "user_message": reason, "agent_message": reason}
    elif client == "copilot":
        answer = {"permissionDecision": decision, "permissionDecisionReason": reason}
    else:
        answer = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision,
                                         "permissionDecisionReason": reason}}
    return json.dumps(answer, ensure_ascii=False)
