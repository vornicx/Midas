"""Live prompt hook setup and compatibility with the original Claude SessionEnd hook."""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import shutil
import sys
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


def _ours(handler: dict, owned: str) -> bool:
    rest = re.escape(owned.removeprefix("midas-mcp"))
    return bool(re.search(rf"(?:^|/)midas-mcp'?{rest}(?: |$)", str(handler.get("command", ""))))


def _for_an_app(command: str) -> str:
    """Opened from the Dock, an app may not get the terminal's PATH."""
    found = shutil.which("midas-mcp") if sys.platform == "darwin" else None
    return shlex.quote(found) + command.removeprefix("midas-mcp") if found else command


def _update_flat(path: Path, owned: str, add: dict[str, dict], *, dry: bool = False) -> str:
    """The same for Cursor, whose events hold the handlers themselves. One mistake voids its whole file."""
    try:
        cfg = client_config.load(path)[0] if path.exists() else {}
        original = client_config.servers(cfg, "hooks", path)
        if not all(isinstance(hs, list) and all(isinstance(h, dict) for h in hs) for hs in original.values()):
            raise ValueError("unexpected hook configuration")
    except ValueError:
        return f"⚠  {path} is not a readable hook configuration"
    hooks = {event: kept for event, handlers in original.items()
             if (kept := [h for h in handlers if not _ours(h, owned)]) or not handlers}
    for event, handler in add.items():
        hooks[event] = [*hooks.get(event, []), handler]
    if hooks == original:
        return "already installed" if add else "not installed"
    if dry:
        return f"would add {next(iter(add))} hook → {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    client_config.back_up(path)
    client_config.write(path, json.dumps({"version": 1, **cfg, "hooks": hooks}, indent=2, ensure_ascii=False) + "\n")
    return f"{next(iter(add))} hook added → {path}" if add else "removed"


def _update_prompt_hook(path: Path, client: str, *, install: bool, dry: bool = False,
                        db: str | None = None, scoped: bool = False) -> str:
    command = _prompt_command(client)
    if client == "cursor":
        handler = {"command": _for_an_app(command) + _arguments(db, scoped), "timeout": 5}
        return _update_flat(path, command, {"beforeSubmitPrompt": handler} if install else {}, dry=dry)
    owned = {"UserPromptSubmit": command}
    if client == "claude-code":
        owned["SessionEnd"] = HOOK_COMMAND
    handler = {"type": "command", "command": command + _arguments(db, scoped), "timeout": 5}
    if client == "claude-code":
        handler["async"] = True
    return _update_hook(path, owned, add=("UserPromptSubmit", {"hooks": [handler]}) if install else None, dry=dry)


# Where each client keeps its hooks, the event before a tool runs, and the tools worth a look.
_GUARDS = {
    "codex": ("PreToolUse", "^(Bash|apply_patch|mcp__.*)$"),
    "gemini-cli": ("BeforeTool", "^(run_shell_command|write_file|replace|mcp_.*)$"),
    "cursor": ("preToolUse", "^(Shell|Write|Edit|StrReplace|EditNotebook|ApplyPatch|Delete|MCP:.*)$"),
}
GUARDED = {"claude-code": "Claude Code", "codex": "Codex", "gemini-cli": "Gemini CLI", "copilot": "Copilot CLI",
           "cursor": "Cursor"}


def guard_path(client: str) -> Path:
    if client == "codex":
        return codex_hook_path()
    if client == "gemini-cli":
        return Path(os.getenv("GEMINI_CLI_HOME") or Path.home()).expanduser() / ".gemini" / "settings.json"
    if client == "copilot":
        return Path(os.getenv("COPILOT_HOME") or Path.home() / ".copilot").expanduser() / "hooks" / "midas-guard.json"
    if client == "cursor":
        return Path.home() / ".cursor" / "hooks.json"
    return Path(os.getenv("CLAUDE_CONFIG_DIR") or Path.home() / ".claude").expanduser() / "settings.json"


def install_guard(settings_path: Path, client: str = "claude-code", *, strict: bool = False, dry: bool = False,
                  db: str | None = None, scoped: bool = False) -> str:
    """Have a client consult Midas before each command. `strict` also blocks the call when the hook
    itself cannot run (Claude Code 2.1.295 or later, Codex, Copilot CLI and Cursor); otherwise the client
    carries on without it."""
    owned = f"midas-mcp --guard {client}"
    command = owned + _arguments(db, scoped)
    if client == "copilot":
        return _copilot_guard(settings_path, command, strict=strict, dry=dry)
    event, matcher = _GUARDS.get(client, ("PreToolUse", GUARD_MATCHER))
    if client == "cursor":  # it also has to hear what the user says: see `guard_clients.note_said`
        listen = {"command": _for_an_app(command), "timeout": 15}
        judge = {**listen, "matcher": matcher} | ({"failClosed": True} if strict else {})
        return _update_flat(settings_path, owned, {event: judge, "beforeSubmitPrompt": listen, "afterAgentResponse": listen}, dry=dry)
    handler: dict[str, Any] = {"type": "command", "command": command, "timeout": 15}
    if client == "gemini-cli":
        handler = {"name": "midas-guard", **handler, "timeout": 15_000}  # milliseconds, and no way to block on failure
    elif strict:
        handler["onFailure"] = "block"
    return _update_hook(settings_path, {event: owned}, dry=dry, add=(event, {"matcher": matcher, "hooks": [handler]}))


def _copilot_guard(path: Path, command: str, *, strict: bool, dry: bool) -> str:
    """A file of our own. Copilot refuses every command when a hook fails, so unless asked for that
    (`strict`) a missing `midas-mcp` must not count as a failure."""
    handler = {"type": "command", "matcher": "[Bb]ash|[Pp]ower[Ss]hell|[Cc]reate|[Ww]rite|[Ee]dit|apply_patch|mcp__.*|.+-.+",
               "bash": command if strict else f"{command} || true",
               "powershell": command if strict else f"{command}; exit 0", "timeoutSec": 15}
    text = json.dumps({"version": 1, "hooks": {"PreToolUse": [handler]}}, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return "already installed"
    if dry:
        return f"would add PreToolUse hook → {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    client_config.write(path, text)
    return f"PreToolUse hook added → {path}"


def uninstall_guard(settings_path: Path, client: str = "claude-code") -> str:
    if client == "copilot":
        if not settings_path.exists():
            return "not installed"
        settings_path.unlink()
        return "removed"
    owned = f"midas-mcp --guard {client}"
    if client == "cursor":
        from .guard_clients import forget_said

        forget_said()
        return _update_flat(settings_path, owned, {})
    return _update_hook(settings_path, {_GUARDS.get(client, ("PreToolUse",))[0]: owned})


def guard_installed(settings_path: Path, client: str = "claude-code") -> bool:
    if client == "copilot":
        return settings_path.exists()
    return any(_ours(h, f"midas-mcp --guard {client}") for h in _handlers(settings_path, _GUARDS.get(client, ("PreToolUse",))[0]))


def guard_strict(settings_path: Path, client: str = "claude-code") -> bool:
    """Whether an installed guard blocks when the hook itself fails (see `install_guard`)."""
    try:
        text = settings_path.read_text(encoding="utf-8")
    except OSError:
        return False
    if client == "copilot":
        return "|| true" not in text
    return any(_ours(h, f"midas-mcp --guard {client}") and (h.get("onFailure") == "block" or h.get("failClosed") is True)
               for h in _handlers(settings_path, _GUARDS.get(client, ("PreToolUse",))[0]))


def _handlers(path: Path, event: str) -> list[dict]:
    try:
        groups = client_config.load(path)[0].get("hooks", {}).get(event) or []
        return [h for g in groups for h in (g["hooks"] or [] if "hooks" in g else [g])]  # Cursor has no groups
    except (OSError, ValueError, AttributeError):
        return []


def guard_clients_here() -> list[str]:
    """Clients on this machine that can be guarded, besides Claude Code."""
    found = {"codex": codex_hook_path().parent, "gemini-cli": guard_path("gemini-cli").parent,
             "copilot": guard_path("copilot").parent.parent, "cursor": guard_path("cursor").parent}
    return [c for c, home in found.items() if home.is_dir() or c != "gemini-cli" and shutil.which(c)]


def prompt_hook_installed(settings_path: Path, client: str = "claude-code") -> bool:
    event = "beforeSubmitPrompt" if client == "cursor" else "UserPromptSubmit"
    return any(_ours(h, _prompt_command(client)) for h in _handlers(settings_path, event))


def install_claude_hook(settings_path: Path, *, dry: bool = False, db: str | None = None,
                        scoped: bool = False) -> str:
    return _update_prompt_hook(settings_path, "claude-code", install=True, dry=dry, db=db,
                               scoped=scoped)


def uninstall_claude_hook(settings_path: Path) -> str:
    return _update_prompt_hook(settings_path, "claude-code", install=False)


def codex_hook_path() -> Path:
    return Path(os.getenv("CODEX_HOME") or Path.home() / ".codex").expanduser() / "hooks.json"


def install_codex_hook(*, dry: bool = False, db: str | None = None, scoped: bool = False) -> str:
    return _update_prompt_hook(codex_hook_path(), "codex", install=True, dry=dry, db=db, scoped=scoped)


def uninstall_codex_hook() -> str:
    return _update_prompt_hook(codex_hook_path(), "codex", install=False)


def install_cursor_hook(*, dry: bool = False, db: str | None = None, scoped: bool = False) -> str:
    return _update_prompt_hook(guard_path("cursor"), "cursor", install=True, dry=dry, db=db, scoped=scoped)


def uninstall_cursor_hook() -> str:
    return _update_prompt_hook(guard_path("cursor"), "cursor", install=False)
