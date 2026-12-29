"""What the guard remembers between calls: the exceptions you made, what it stopped, and which of its
questions you answered yes to.

Two files next to the memory store, readable only by their owner. The log holds no command lines, which
can carry secrets: only what the guard made of them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Iterable
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from .shellact import Act

MAX_LOG_BYTES = 512 * 1024
# In the others the client may answer for the user, so a command that ran proves nothing.
_USER_DECIDES = ("default", "acceptEdits")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    draft = path.with_name(f"{path.name}.{os.getpid()}")
    with open(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(draft, path)


# ---- exceptions ----------------------------------------------------------------------------------

def _settings(db: str) -> Path:
    return Path(db).expanduser().parent / "guard.json"


def allowed(db: str) -> list[dict[str, str]]:
    """[{"pattern": "docker compose down*", "folder": ""}]: acts that need no approval."""
    try:
        found = json.loads(_settings(db).read_text(encoding="utf-8")).get("allow")
        return [e for e in found if isinstance(e, dict) and isinstance(e.get("pattern"), str)]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def _tidy(pattern: str) -> str:
    return " ".join(pattern.split())


def allow(db: str, pattern: str, folder: str = "") -> None:
    pattern = _tidy(pattern)
    if not re.match(r"[\w./~-]+", pattern) or re.search(r"[;&|\n`]|\$\(", pattern):
        raise ValueError("a pattern starts with the program and covers one command, such as \"docker compose down*\"")
    kept = [e for e in allowed(db) if (e["pattern"], e.get("folder", "")) != (pattern, folder)]
    _write(_settings(db), json.dumps({"allow": [*kept, {"pattern": pattern, "folder": folder}]}, indent=2, ensure_ascii=False) + "\n")


def disallow(db: str, pattern: str) -> bool:
    before = allowed(db)
    after = [e for e in before if e["pattern"] != _tidy(pattern)]
    if len(after) < len(before):
        _write(_settings(db), json.dumps({"allow": after}, indent=2, ensure_ascii=False) + "\n")
    return len(after) < len(before)


def is_allowed(act: Act, exceptions: Iterable[dict[str, str]]) -> bool:
    commands = [_tidy(a.command) for a in (act, act.via) if a and a.command]
    folder = os.path.abspath(os.path.expanduser(act.folder)) if act.folder and "$" not in act.folder else ""
    return any(fnmatchcase(command, e["pattern"]) and (not e.get("folder") or folder and Path(folder).is_relative_to(os.path.abspath(e["folder"])))
               for e in exceptions for command in commands)


# ---- the log -------------------------------------------------------------------------------------

def _log(db: str) -> Path:
    return Path(db).expanduser().parent / "guard.log"


def key_of(act: Act) -> str:
    """The same command, in the same place, with the same thing to lose."""
    return hashlib.sha256("\0".join((act.command, act.folder, act.risk)).encode("utf-8", "replace")).hexdigest()[:16] if act.command else ""


def record(db: str, payload: dict[str, Any], decision: str, reason: str, acts: Iterable[Act], *, now: float | None = None) -> None:
    """Note an objection. Never in the way: a log that cannot be written is a log less."""
    path = _log(db)
    entry = {"at": time.time() if now is None else now, "decision": decision, "reason": reason.removeprefix("Midas: "),
             "folder": str(payload.get("cwd") or ""), "session": str(payload.get("session_id") or ""),
             "call": str(payload.get("tool_use_id") or ""), "mode": str(payload.get("permission_mode") or ""),
             "acts": sorted({k for k in map(key_of, acts) if k})}
    try:
        if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            _write(path, "".join(lines[len(lines) // 2:]))
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def history(db: str) -> list[dict[str, Any]]:
    """Objections, oldest first."""
    found = []
    try:
        with open(_log(db), encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict) and isinstance(entry.get("at"), (int, float)):
                    found.append(entry)
    except OSError:
        pass
    return found


def _ran(transcript: str, calls: set[str]) -> set[str]:
    """Those of `calls` that went ahead. A refused one is reported as an error without an exit code."""
    done: set[str] = set()
    try:
        with open(transcript, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if '"tool_result"' not in line or not any(c in line for c in calls):
                    continue
                try:
                    row = json.loads(line)
                    if row.get("type") != "user" or row.get("isSidechain"):
                        continue
                    for block in row["message"]["content"]:
                        if block.get("type") == "tool_result" and block.get("tool_use_id") in calls and (
                                not block.get("is_error") or str(block.get("content")).startswith("Exit code")):
                            done.add(block["tool_use_id"])
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
    except OSError:
        pass
    return done


def accepted(db: str, payload: dict[str, Any], acts: Iterable[Act]) -> dict[str, float]:
    """{key: when} for acts the guard asked about earlier in this session and the user let through."""
    session, wanted = payload.get("session_id"), {key_of(a) for a in acts} - {""}
    if not session or not wanted or not payload.get("transcript_path"):
        return {}
    asked = [e for e in history(db) if e.get("session") == session and e.get("decision") == "ask" and e.get("call")
             and e.get("mode") in _USER_DECIDES and wanted & set(e.get("acts") or ())]
    ran = _ran(str(payload["transcript_path"]), {e["call"] for e in asked}) if asked else set()
    return {key: e["at"] for e in asked if e["call"] in ran for key in wanted & set(e["acts"])}
