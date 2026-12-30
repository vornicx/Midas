"""What a container of this project does before the command it was given: its entrypoint.

`docker compose run --rm api python manage.py check` reads like a check, and the image may migrate the
database first. The compose file says how the image is built, and its Dockerfile what always runs.
"""
from __future__ import annotations

import json
import os
import re
import shlex
from pathlib import Path

from .scripts import Script, read_text

_FILES = ("compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml")
_VALUED = frozenset("-f --file -p --project-name --profile --env-file --project-directory -e --env -v --volume -u --user -w --workdir --name -l --label --publish --scale --timeout -t --entrypoint".split())


def _under(lines: list[str], key: str) -> tuple[str, list[str]]:
    """What `key:` says on its own line, and the lines nested below it."""
    for i, line in enumerate(lines):
        found = re.match(rf"(\s*)['\"]?{re.escape(key)}['\"]?\s*:\s*(.*?)\s*(?:\s#.*)?$", line)
        if not found:
            continue
        depth, inside = len(found[1]), []
        for below in lines[i + 1:]:
            if below.strip() and not below.lstrip().startswith("#") and len(below) - len(below.lstrip()) <= depth and not (
                    below.lstrip().startswith("- ") and len(below) - len(below.lstrip()) == depth):
                break
            inside.append(below)
        return found[2], inside
    return "", []


def _top(lines: list[str]) -> list[str]:
    """The keys at the first level of `lines`."""
    keys = [(len(m[1]), m[2]) for line in lines if (m := re.match(r"(\s*)['\"]?([\w.-]+)['\"]?\s*:", line))]
    return [k for depth, k in keys if depth == min(d for d, _ in keys)]


def _own(lines: list[str], key: str) -> tuple[str, list[str]]:
    """`key` at the first level of `lines`, and not one of the same name further inside."""
    depth = min((len(line) - len(line.lstrip()) for line in lines if line.strip() and not line.lstrip().startswith("#")), default=0)
    for i, line in enumerate(lines):
        if len(line) - len(line.lstrip()) == depth and re.match(rf"['\"]?{re.escape(key)}['\"]?\s*:", line.lstrip()):
            return _under(lines[i:], key)
    return "", []


def _words(value: str, inside: list[str]) -> str:
    """A command written as text, as `["a", "b"]` or as a list below, as one line."""
    items = [m[1].strip("'\"") for line in inside if (m := re.match(r"\s*-\s+(.*?)\s*$", line))]
    if value.startswith("["):
        try:
            items = [str(i) for i in json.loads(value.replace("'", '"'))]
        except ValueError:
            return ""
    return shlex.join(items) if items else value.strip("'\"") if value not in ("|", ">", "null", "~") else ""


def _image(folder: Path, name: str) -> tuple[str, str, str]:
    """The ENTRYPOINT and CMD of a Dockerfile, and the folder of the image they start in."""
    text = re.sub(r"\\\n", " ", read_text(folder / name))
    last = re.split(r"(?im)^FROM\b", text)[-1]
    said = {m[1].upper(): m[2].strip() for m in re.finditer(r"(?im)^\s*(ENTRYPOINT|CMD|WORKDIR)\s+(.+)$", last)}
    return _words(said.get("ENTRYPOINT", ""), []), _words(said.get("CMD", ""), []), said.get("WORKDIR", "")


def _here(command: str, folder: Path, inside: str) -> str:
    """`/app/entrypoint.sh` as the file of this project it was copied from."""
    try:
        first, *rest = shlex.split(command)
    except ValueError:
        return command
    shell = [first] if os.path.basename(first) in ("sh", "bash") and rest and not rest[0].startswith("-") else []
    if shell:
        first, *rest = rest
    if first.startswith(("/", "./")) or shell or "." in first:
        for name in dict.fromkeys((first.removeprefix(inside.rstrip("/") + "/") if inside else first, first.lstrip("./"), os.path.basename(first), f"docker/{os.path.basename(first)}")):
            if name and not name.startswith("/") and (folder / name).is_file():
                return shlex.join(["sh", name, *rest])
    return shlex.join([*shell, first, *rest])


def container_scripts(argv: list[str], folder: str) -> list[Script]:
    """What starts with `docker compose run api …` or `docker compose up`, or [] when nothing of this project does."""
    args = argv[1:] if os.path.basename(argv[0]) == "docker-compose" else argv[2:] if os.path.basename(argv[0]) in ("docker", "podman") and argv[1:2] == ["compose"] else None
    if args is None or not folder or not os.path.isdir(folder):
        return []
    named, words, i = "", [], 0
    while i < len(args):
        if words[:1] == ["run"] and len(words) > 1:
            words += args[i:]
            break
        if args[i] in _VALUED:
            named = args[i + 1] if args[i] in ("-f", "--file") and not words and i + 1 < len(args) else named
            i += 1
        elif not args[i].startswith("-"):
            words.append(args[i])
        i += 1
    if words[:1] not in (["run"], ["up"], ["start"]) or "--entrypoint" in args or "--no-start" in args:
        return []
    here = Path(folder)
    text = next((t for n in ([named] if named else _FILES) if (t := read_text(here / n))), "")
    services = _own(text.splitlines(), "services")[1]
    known = _top(services) if services else []
    wanted = words[1:2] if words[0] == "run" else words[1:] or [s for s in known if not any(_own(_own(services, s)[1], "profiles"))]
    found = []
    for name in wanted:
        if name not in known:
            continue
        about = _own(services, name)[1]
        value, inside = _own(about, "build")
        context = (value or _own(inside, "context")[0] or ".").strip("'\"") if value or inside else ""
        entry, start, home = _image(here / context, (_own(inside, "dockerfile")[0] or "Dockerfile").strip("'\"")) if context else ("", "", "")
        entry = _words(*_own(about, "entrypoint")) or entry
        start = _words(*_own(about, "command")) or start
        given = shlex.join(words[2:]) if words[0] == "run" and words[2:] else start
        entry, given = _here(entry, here / context, home) if entry else "", given if words[0] == "run" and words[2:] else _here(given, here / context, home) if given else ""
        body = f"{entry} {given}".strip() if entry else given if words[0] != "run" or not words[2:] else ""
        if not body:
            continue
        single, listed = _own(about, "environment")
        settings = [m for line in listed if (m := re.match(r"\s*(?:-\s+)?['\"]?([A-Z_][A-Z0-9_]*)['\"]?\s*[:=]\s*['\"]?([^'\"\s]+)['\"]?\s*$", line))]
        exports = "".join(f"export {m[1]}={shlex.quote(m[2])}\n" for m in settings if "$" not in m[2])
        found.append(Script(f"{name} container", exports + body, "sh", str(here / context) if context else folder, contained=True))
    return found
