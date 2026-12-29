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


def _load(db: str, kind: str) -> list[dict[str, Any]]:
    try:
        found = json.loads(_settings(db).read_text(encoding="utf-8")).get(kind)
        return [e for e in found if isinstance(e, dict) and isinstance(e.get("pattern"), str)]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def _save(db: str, allow: list[dict[str, Any]], ask: list[dict[str, Any]]) -> None:
    _write(_settings(db), json.dumps({"allow": allow, **({"ask": ask} if ask else {})}, indent=2, ensure_ascii=False) + "\n")


def allowed(db: str) -> list[dict[str, Any]]:
    """Acts that need no approval: [{"pattern": "docker compose down*", "folder": ""}]. One made from an alert has
    no pattern, since the log keeps no commands: it has the `acts` it is about and the `reason` that was given."""
    return _load(db, "allow")


def asked_first(db: str) -> list[dict[str, Any]]:
    """Acts the user wants to be asked about, whatever the guard makes of them."""
    return _load(db, "ask")


def _tidy(pattern: str) -> str:
    return " ".join(pattern.split())


def allow(db: str, pattern: str, folder: str = "", *, ask: bool = False) -> None:
    """Never ask about what matches the pattern or, with `ask`, always do."""
    pattern = _tidy(pattern)
    if not re.match(r"[\w./~-]+", pattern) or re.search(r"[;&|\n`]|\$\(", pattern):
        raise ValueError("a pattern starts with the program and covers one command, such as \"docker compose down*\"")
    lists = [[e for e in found if (e["pattern"], e.get("folder", "")) != (pattern, folder)] for found in (allowed(db), asked_first(db))]
    lists[ask].append({"pattern": pattern, "folder": folder})
    _save(db, *lists)


def allow_again(db: str, at: float) -> bool:
    """Stop asking about what the log has at that moment: the same command in the same folder."""
    entry = next((e for e in reversed(history(db)) if e["at"] == at and e.get("again")), None)
    if not entry:
        return False
    made = {"pattern": "", "folder": str(entry.get("folder") or ""), "acts": entry["again"], "reason": str(entry.get("reason") or "")}
    _save(db, [*(e for e in allowed(db) if e.get("acts") != made["acts"]), made], asked_first(db))
    return True


def name_of(exception: dict[str, Any]) -> str:
    """What to call it by, to take it back."""
    return exception["pattern"] or str((exception.get("acts") or [""])[0])


def disallow(db: str, name: str) -> bool:
    """Forget what was said about a pattern, or about an alert."""
    before = [allowed(db), asked_first(db)]
    after = [[e for e in found if name_of(e) != _tidy(name)] for found in before]
    if after != before:
        _save(db, *after)
    return after != before


def is_allowed(act: Act, exceptions: Iterable[dict[str, Any]]) -> bool:
    """Whether one of the exceptions, of either kind, is about this act."""
    exceptions = list(exceptions)
    if act.command and any(place_of(act) in (e.get("acts") or ()) for e in exceptions):
        return True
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


def place_of(act: Act) -> str:
    """The same command in the same place, whatever there is to lose this time."""
    return hashlib.sha256("\0".join((act.command, act.folder)).encode("utf-8", "replace")).hexdigest()[:16]


def record(db: str, payload: dict[str, Any], decision: str, reason: str, acts: Iterable[Act], *, again: Iterable[Act] = (),
           now: float | None = None) -> None:
    """Note an objection. Never in the way: a log that cannot be written is a log less. `again`: the acts to
    let through for the user not to be asked this any more, when that is up to them and not to a rule."""
    path = _log(db)
    entry = {"at": time.time() if now is None else now, "decision": decision, "reason": reason.removeprefix("Midas: "),
             "folder": str(payload.get("cwd") or ""), "session": str(payload.get("session_id") or ""),
             "call": str(payload.get("tool_use_id") or ""), "mode": str(payload.get("permission_mode") or ""),
             "acts": sorted({k for k in map(key_of, acts) if k}), "again": sorted({place_of(a) for a in again if a.command})}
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
