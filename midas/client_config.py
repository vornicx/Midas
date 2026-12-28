"""Read and edit the config files of other programs without damaging them.

Those files belong to the user: they hold other servers, comments, and hand-made changes to our own
entry. So: strict JSON is re-serialised, JSON with comments is edited in place, a file we do not
understand is left alone, and the first backup is never overwritten by a later one."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

_IGNORED = re.compile(r'(?:\s+|//[^\n]*|/\*.*?\*/)*', re.S)
_TOKEN = re.compile(r'"(?:[^"\\\n]|\\.)*"|//[^\n]*|/\*.*?\*/', re.S)


class ConfigError(ValueError):
    """The file cannot be read as the config we expected. The message says what is wrong."""


def _without_comments(text: str) -> str:
    """Blank out comments and trailing commas, keeping every other character at its position."""
    def blank(match: re.Match[str]) -> str:
        token = match.group()
        return token if token[0] == '"' else re.sub(r"[^\n]", " ", token)

    text = _TOKEN.sub(blank, text)
    return re.sub(r'("(?:[^"\\\n]|\\.)*")|,(?=\s*[}\]])', lambda m: m.group(1) or " ", text)


def load(path: Path) -> tuple[dict[str, Any], str, bool]:
    """The parsed config, its text, and whether it is strict JSON (safe to re-serialise)."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"{path} cannot be read ({exc.__class__.__name__})") from exc
    if not text.strip():
        return {}, "", True
    strict = True
    try:
        config = json.loads(text)
    except ValueError:
        strict = False
        try:
            config = json.loads(_without_comments(text))
        except ValueError as exc:
            raise ConfigError(f"{path} is not valid JSON") from exc
    if not isinstance(config, dict):
        raise ConfigError(f"{path} does not contain a JSON object")
    return config, text, strict


def servers(config: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    """The server map under `key`. A missing or null map is empty; any other type is an error."""
    found = config.get(key)
    if found is None:
        return {}
    if not isinstance(found, dict):
        raise ConfigError(f'"{key}" in {path} is not an object')
    return found


def set_server(path: Path, key: str, entry: dict[str, Any] | None, name: str = "midas") -> Path | None:
    """Write (or with None, remove) one server entry. Returns the backup path, if a file existed."""
    config, text, strict = load(path) if path.exists() else ({}, "", True)
    current = dict(servers(config, key, path))
    if entry is None:
        if current.pop(name, None) is None:
            return None
    else:
        current[name] = entry
    wanted = {**config, key: current}
    if strict:
        text = json.dumps(wanted, indent=2, ensure_ascii=False) + "\n"
    else:
        try:
            text = _edit_in_place(text, config, key, name, entry)
            safe = json.loads(_without_comments(text)) == wanted
        except (ValueError, KeyError):
            safe = False
        if not safe:
            raise ConfigError(f"{path} has comments and could not be edited safely")
    backup = back_up(path)
    write(path, text)
    return backup


def _edit_in_place(text: str, config: dict[str, Any], key: str, name: str,
                   entry: dict[str, Any] | None) -> str:
    """Change one entry of a commented file, leaving the rest of the text as it is."""
    clean = _without_comments(text)
    root = _members(clean, _IGNORED.match(clean).end())
    value = json.dumps(entry, indent=2, ensure_ascii=False)
    if not isinstance(config.get(key), dict):
        if key in root:  # an explicit null
            _, start, end = root[key]
            return text[:start] + json.dumps({name: entry}, indent=2, ensure_ascii=False) + text[end:]
        return _insert(text, clean, clean.index("{"), key,
                       json.dumps({name: entry}, indent=2, ensure_ascii=False), bool(root))
    _, start, _ = root[key]
    members = _members(clean, start)
    if name not in members:
        return _insert(text, clean, start, name, value, bool(members)) if entry is not None else text
    key_start, value_start, value_end = members[name]
    if entry is not None:
        return text[:value_start] + value + text[value_end:]
    after = re.compile(r"\s*,").match(text, value_end)
    if after:
        return text[:key_start] + text[after.end():].lstrip(" \t")
    return text[:key_start] + text[value_end:]  # a comma left before "}" is fine in this dialect


def _insert(text: str, clean: str, brace: int, name: str, value: str, followed: bool) -> str:
    block = f'\n  {json.dumps(name)}: ' + value.replace("\n", "\n  ") + ("," if followed else "\n")
    return text[:brace + 1] + block + text[brace + 1:]


def _members(clean: str, brace: int) -> dict[str, tuple[int, int, int]]:
    """Positions of each member of the object opening at `brace`: key start, value start, value end."""
    decoder = json.JSONDecoder()
    out: dict[str, tuple[int, int, int]] = {}
    space = re.compile(r"[\s,]*")
    at = space.match(clean, brace + 1).end()
    while at < len(clean) and clean[at] != "}":
        key, after = decoder.raw_decode(clean, at)
        start = space.match(clean, clean.index(":", after) + 1).end()
        _, end = decoder.raw_decode(clean, start)
        out[key] = (at, start, end)
        at = space.match(clean, end).end()
    return out


def back_up(path: Path) -> Path | None:
    if not path.exists():
        return None
    backup = Path(f"{path}.midas-bak")
    if backup.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = Path(f"{path}.midas-bak-{stamp}")
        serial = 1
        while backup.exists():
            serial += 1
            backup = Path(f"{path}.midas-bak-{stamp}-{serial}")
    shutil.copy(path, backup)
    return backup


def write(path: Path, text: str) -> None:
    """Replace the file in one step, so a crash cannot leave half a config. Follows symlinks: many
    people keep these files in a dotfiles repository."""
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as out:
            out.write(text)
        if target.exists():
            shutil.copymode(target, temporary)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
