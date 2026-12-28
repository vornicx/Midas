"""Live prompt hook setup and compatibility with the original Claude SessionEnd hook."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from . import client_config


def _text_of(content: Any) -> str:
    """A message's text: transcripts store content as a plain string or a list of typed blocks."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return " ".join(
            str(b.get("text") or "").strip() for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
    return ""


def user_turns(transcript_path: str | Path) -> list[str]:
    """The user-authored texts in a Claude Code transcript (JSONL), in order. Tool results, meta
    lines, and unparseable rows are skipped — a hook must tolerate format drift."""
    turns: list[str] = []
    try:
        lines = Path(transcript_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return []
    for line in lines:
        try:
            row = json.loads(line)
        except Exception:
            continue
        if not isinstance(row, dict) or row.get("type") != "user" or row.get("isMeta"):
            continue
        message = row.get("message")
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _text_of(message.get("content"))
        if text and not text.startswith("<"):  # skip tool_result / system-reminder style payloads
            turns.append(text)
    return turns


def capture_session(payload: dict, *, db: str | None = None) -> dict:
    """Offer a finished session's user turns to memory. `payload` is the hook's stdin JSON
    (session_id, transcript_path, cwd). Returns {offered, stored, skipped} — never raises."""
    try:
        from midas import Memory
        from midas.sqlite_store import SQLiteStore

        transcript = payload.get("transcript_path") or ""
        turns = user_turns(transcript)
        if not turns:
            return {"offered": 0, "stored": 0, "skipped": 0}

        from midas import cli  # the clients' store and embedder: other vectors would be invisible to them

        path = cli._store_path(db)
        store, embedder = SQLiteStore(path), cli._load_embedder(path)
        cli._check_dimensions(store, embedder)
        mem = Memory(store=store, embedder=embedder)
        session = payload.get("session_id") or "session"
        cwd = payload.get("cwd") or ""
        stored = 0
        for text in turns:
            result = mem.capture(
                text, kind="chat", actor="claude-code",
                source=f"hook:claude-code:{session}",
                metadata={"session": session} | ({"origin": {"cwd": cwd}} if cwd else {}),
            )
            stored += bool(result.stored)
        return {"offered": len(turns), "stored": stored, "skipped": len(turns) - stored}
    except Exception as exc:  # fail-open: a memory hook must never break the session
        return {"offered": 0, "stored": 0, "skipped": 0, "error": str(exc)[:200]}


HOOK_COMMAND = "midas hook capture-session"  # legacy SessionEnd command


def _prompt_command(client: str) -> str:
    return f"midas-mcp --capture-prompt {client}"


GUARD_COMMAND = "midas-mcp --guard claude-code"
# Every tool that runs a command, changes a file or acts through another server.
GUARD_MATCHER = "^(Bash|PowerShell|Monitor|Edit|Write|MultiEdit|NotebookEdit|mcp__.*)$"


def _arguments(db: str | None, scoped: bool) -> str:
    return ((" --db-encoded " + base64.urlsafe_b64encode(db.encode()).decode() if db else "")
            + (" --project-scoped" if scoped else ""))


def _update_hook(path: Path, owned: dict[str, str], *, add: tuple[str, dict] | None = None,
                 dry: bool = False) -> str:
    """Replace Midas's handlers (`owned`: event -> command) with `add`, or just remove them."""
    try:
        cfg = client_config.load(path)[0] if path.exists() else {}
        original = client_config.servers(cfg, "hooks", path)
        for groups in original.values():  # {event: [{"hooks": [{"command": …}]}]}; null means none
            if not isinstance(groups or [], list) or not all(
                    isinstance(g, dict) and isinstance(g.get("hooks") or [], list)
                    and all(isinstance(h, dict) for h in g.get("hooks") or []) for g in groups or []):
                raise ValueError("unexpected hook configuration")
    except ValueError:
        return f"⚠  {path} is not a readable hook configuration"

    hooks = dict(original)
    for event, command in owned.items():
        if event not in hooks:
            continue
        groups = []
        for group in hooks[event] or []:
            kept = [hook for hook in group.get("hooks") or []
                    if hook.get("command") != command
                    and not str(hook.get("command", "")).startswith(command + " ")]
            if kept or not group.get("hooks"):
                groups.append({**group, "hooks": kept} if group.get("hooks") else group)
        if hooks[event] is not None or groups:
            hooks[event] = groups

    event = next(iter(owned))
    if add:
        event, group = add
        hooks[event] = [*(hooks.get(event) or []), group]
    if hooks == original:
        return "already installed" if add else "not installed"
    if dry:
        return f"would add {event} hook → {path}"
    client_config.back_up(path)
    client_config.write(path, json.dumps({**cfg, "hooks": hooks}, indent=2, ensure_ascii=False) + "\n")
    return f"{event} hook added → {path}" if add else "removed"


def _update_prompt_hook(path: Path, client: str, *, install: bool, dry: bool = False,
                        db: str | None = None, scoped: bool = False) -> str:
    command = _prompt_command(client)
    owned = {"UserPromptSubmit": command}
    if client == "claude-code":
        owned["SessionEnd"] = HOOK_COMMAND
    handler = {"type": "command", "command": command + _arguments(db, scoped), "timeout": 5}
    if client == "claude-code":
        handler["async"] = True
    return _update_hook(path, owned, add=("UserPromptSubmit", {"hooks": [handler]}) if install else None, dry=dry)


def install_guard(settings_path: Path, *, strict: bool = False, dry: bool = False, db: str | None = None,
                  scoped: bool = False) -> str:
    """Have Claude Code consult Midas before each command. `strict` also blocks the call when the hook
    itself cannot run (Claude Code 2.1.295 or later); otherwise the client carries on without it."""
    handler: dict[str, Any] = {"type": "command", "command": GUARD_COMMAND + _arguments(db, scoped), "timeout": 15}
    if strict:
        handler["onFailure"] = "block"
    return _update_hook(settings_path, {"PreToolUse": GUARD_COMMAND}, dry=dry,
                        add=("PreToolUse", {"matcher": GUARD_MATCHER, "hooks": [handler]}))


def uninstall_guard(settings_path: Path) -> str:
    return _update_hook(settings_path, {"PreToolUse": GUARD_COMMAND})


def guard_installed(settings_path: Path) -> bool:
    try:
        groups = client_config.load(settings_path)[0].get("hooks", {}).get("PreToolUse") or []
        return any(str(h.get("command", "")).startswith(GUARD_COMMAND) for g in groups for h in g.get("hooks") or [])
    except (OSError, ValueError, AttributeError):
        return False


def install_claude_hook(settings_path: Path, *, dry: bool = False, db: str | None = None,
                        scoped: bool = False) -> str:
    return _update_prompt_hook(settings_path, "claude-code", install=True, dry=dry, db=db,
                               scoped=scoped)


def uninstall_claude_hook(settings_path: Path) -> str:
    return _update_prompt_hook(settings_path, "claude-code", install=False)


def codex_hook_path() -> Path:
    import os

    return Path(os.getenv("CODEX_HOME") or Path.home() / ".codex").expanduser() / "hooks.json"


def install_codex_hook(*, dry: bool = False, db: str | None = None, scoped: bool = False) -> str:
    return _update_prompt_hook(codex_hook_path(), "codex", install=True, dry=dry, db=db, scoped=scoped)


def uninstall_codex_hook() -> str:
    return _update_prompt_hook(codex_hook_path(), "codex", install=False)
