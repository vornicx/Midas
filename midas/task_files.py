"""What a task runner would run: `task build`, `composer build`, `deno task start`, `poe lint`, `rake seed`.

`midas.scripts` reads the scripts most projects have. These runners keep theirs in a file of their own.
Read as text: no YAML library is needed for the few shapes these files take, and nothing here runs.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import tomllib
from collections.abc import Callable
from pathlib import Path

from .scripts import Script, _upwards, _words, read_text

Tasks = dict[str, tuple[list[str], str]]  # {name: (what it needs first, its commands)}


def _yaml_tasks(text: str) -> Tasks:
    """The tasks of a Taskfile.yml."""
    found: Tasks = {}
    start = re.search(r"^tasks:[ \t]*\n", text, re.MULTILINE)
    if not start:
        return found
    body = re.split(r"^\S", text[start.end():], maxsplit=1, flags=re.MULTILINE)[0]
    indent = re.match(r"\s*?( +)\S", body)
    if not indent:
        return found
    pieces = re.split(rf"^{indent[1]}([\w:.-]+|\"[^\"]+\"):", body, flags=re.MULTILINE)
    for name, block in zip(pieces[1::2], pieces[2::2]):
        needs, commands = [], []
        inline = re.findall(r"^\s*(cmds|deps):\s*\[(.*)\]\s*$", block, re.MULTILINE)
        for key, items in inline:
            (needs if key == "deps" else commands).extend(i.strip().strip("'\"") for i in items.split(","))
        section = ""
        for line in block.split("\n"):
            if key := re.match(r"\s*(\w+):\s*(.*)$", line):
                section = key[1] if not key[2] or key[2] in ("|", "|-", ">") else section
                if key[1] in ("cmd", "sh") and key[2]:
                    commands.append(key[2].strip("'\""))
                continue
            if item := re.match(r"\s*-\s+(?:(task|cmd):\s*)?(.+?)\s*$", line):
                value = item[2].strip("'\"")
                if item[1] == "task" or section == "deps":
                    needs.append(value)
                elif section in ("cmds", "") and value not in ("|", "|-"):
                    commands.append(value)
            elif section in ("cmds", "cmd") and line.strip():
                commands.append(line.strip())
        if not block.startswith("\n") and (short := block.split("\n")[0].strip()):
            commands.append(short.strip("[]'\""))
        found[name.strip('"')] = (needs, "\n".join(commands))
    return found


def _json_tasks(text: str, key: str) -> Tasks:
    """`scripts` of composer.json or `tasks` of deno.json. "@clean" is another one of them."""
    text = re.sub(r"^\s*//.*$", "", text, flags=re.MULTILINE)
    try:
        held = json.loads(text).get(key)
    except (ValueError, AttributeError):
        return {}
    found: Tasks = {}
    for name, value in (held.items() if isinstance(held, dict) else ()):
        value = value.get("command", "") if isinstance(value, dict) else value
        steps = [str(s) for s in (value if isinstance(value, list) else [value])]
        found[name] = ([s[1:].split()[0] for s in steps if re.match(r"@(?!php|composer|putenv)\w", s)],
                       "\n".join(re.sub(r"^@(php|composer)\b", r"\1", s) for s in steps if not re.match(r"@(?!php|composer)\w", s) and "::" not in s))
    return found


def _toml_tasks(text: str, *where: str) -> Tasks:
    try:
        held = tomllib.loads(text)
    except ValueError:
        return {}
    for key in where:
        held = held.get(key) if isinstance(held, dict) else None
    found: Tasks = {}
    for name, value in (held.items() if isinstance(held, dict) else ()):
        needs: list[str] = []
        if isinstance(value, dict):
            needs = [str(n) for k in ("deps", "depends", "sequence", "composite") for n in (value.get(k) if isinstance(value.get(k), list) else [value[k]] if k in value else []) if isinstance(n, str)]
            value = value.get("cmd") or value.get("shell") or value.get("run") or ""
        lines = value if isinstance(value, list) else [value]
        found[name] = (needs, "\n".join(shlex.join(map(str, x)) if isinstance(x, list) else str(x) for x in lines))
        if needs and not found[name][1]:
            found[name] = (needs, "\n".join(n for n in needs if " " in n))
    return found


def _rake_tasks(text: str) -> Tasks:
    """What each task of a Rakefile hands to the shell."""
    found: Tasks = {}
    space: list[str] = []
    for line in text.split("\n"):
        if m := re.match(r"\s*namespace\s+:?['\"]?(\w+)", line):
            space.append(m[1])
        elif m := re.match(r"\s*(?:multi)?task\s+:?['\"]?([\w:]+)['\"]?(?:\s*(?:=>|:)\s*(.*?))?\s*(?:do\b|$)", line):
            current = ":".join([*space, m[1]])
            found[current] = (re.findall(r"\w+", m[2] or ""), "")
        elif found and (m := re.match(r"\s*(?:sh|system|exec|`)\s*\(?\s*(['\"]?)(.+?)\1\)?\s*$", line)):
            name = next(reversed(found))
            found[name] = (found[name][0], f"{found[name][1]}\n{m[2]}".strip())
        elif found and (m := re.match(r"\s*(?:FileUtils\.)?rm_rf?\s*\(?\s*['\"]([^'\"]+)", line)):
            name = next(reversed(found))
            found[name] = (found[name][0], f"{found[name][1]}\nrm -rf {shlex.quote(m[1])}".strip())
        elif re.match(r"end\b", line):
            space.clear()
    return found


# {runner: (the words before the task's name, the files to look in, how to read one)}
_RUNNERS: dict[str, tuple[tuple[str, ...], tuple[str, ...], Callable[[str], Tasks]]] = {
    "task": ((), ("Taskfile.yml", "Taskfile.yaml", "taskfile.yml", "taskfile.yaml", "Taskfile.dist.yml"), _yaml_tasks),
    "composer": (("run", "run-script"), ("composer.json",), lambda t: _json_tasks(t, "scripts")),
    "deno": (("task",), ("deno.json", "deno.jsonc", "package.json"), lambda t: _json_tasks(t, "tasks") or _json_tasks(t, "scripts")),
    "poe": ((), ("pyproject.toml", "poe_tasks.toml"), lambda t: _toml_tasks(t, "tool", "poe", "tasks") or _toml_tasks(t, "tasks")),
    "pdm": (("run",), ("pyproject.toml",), lambda t: _toml_tasks(t, "tool", "pdm", "scripts")),
    "rye": (("run",), ("pyproject.toml",), lambda t: _toml_tasks(t, "tool", "rye", "scripts")),
    "pixi": (("run",), ("pixi.toml", "pyproject.toml"), lambda t: _toml_tasks(t, "tasks") or _toml_tasks(t, "tool", "pixi", "tasks")),
    "hatch": (("run",), ("pyproject.toml",), lambda t: _toml_tasks(t, "tool", "hatch", "envs", "default", "scripts")),
    "mise": (("run", "r"), ("mise.toml", ".mise.toml"), lambda t: _toml_tasks(t, "tasks")),
    "rake": ((), ("Rakefile", "rakefile", "Rakefile.rb"), _rake_tasks),
}


def task_scripts(argv: list[str], folder: str) -> list[Script]:
    """The steps of the task `argv` names, or [] when there is none to read."""
    base = os.path.basename(argv[0]) if argv else ""
    if base not in _RUNNERS or not folder or not os.path.isdir(folder) or {"--dry", "-n", "--dry-run", "--list", "-l", "-T"} & set(argv[1:]):
        return []
    before, files, read = _RUNNERS[base]
    words = _words(argv[1:], ("-t", "--taskfile", "-d", "--dir", "-C", "-e", "--env", "-p", "--project"))
    if before and words[:1] and words[0] in before:
        words = words[1:]
    elif before and base != "composer":
        return []
    path = _upwards(Path(folder), *files)
    if path is None:
        return []
    try:
        tasks = read(read_text(path))
    except (IndexError, AttributeError, TypeError, ValueError):
        return []
    wanted = [re.sub(r"\[.*$", "", w) for w in words] if base in ("task", "rake") else words[:1]
    if not words and base in ("task", "rake"):
        wanted = ["default"]
    order: list[str] = []

    def collect(name: str) -> None:
        if name in tasks and name not in order:
            order.append(name)
            for need in tasks[name][0]:
                collect(need)

    for name in wanted:
        collect(name)
    called = " ".join([base, *(before[:1] if words is not argv[1:] and before and base != "composer" else ()), *(w for w in wanted if w in tasks)])
    return [Script(called, tasks[t][1], folder=str(path.parent), about=t) for t in order if tasks[t][1]]
