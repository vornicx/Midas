"""Local repository identity shared across linked Git worktrees."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path


@dataclass(frozen=True)
class ProjectScope:
    namespace: str
    name: str
    legacy_namespace: str


@cache
def _has_git() -> bool:
    """On a Mac without the developer tools, `git` is a stand-in that opens a window offering to install them."""
    if sys.platform != "darwin" or shutil.which("git") != "/usr/bin/git":
        return True
    try:
        return subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True, timeout=2).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return True


def git_output(directory: str | Path, *args: str) -> str:
    return ask_git(directory, *args) or ""


def ask_git(directory: str | Path, *args: str) -> str | None:
    """What git prints, or None when it fails: "no changes" and "no idea" are different answers."""
    if not _has_git():
        return None
    # An MCP worker inherits the first launcher's environment. Its Git overrides must not select
    # the repository for all later clients.
    env = {key: value for key, value in os.environ.items()
           if key not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"}}
    try:
        result = subprocess.run(
            ["git", *args], cwd=directory, env=env, capture_output=True,
            encoding="utf-8", errors="surrogateescape", timeout=2,
        )
        return result.stdout.rstrip("\r\n") if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def project_scope(directory: str | Path) -> ProjectScope:
    cwd = Path(directory).resolve()
    common = git_output(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if not common:
        common = git_output(cwd, "rev-parse", "--git-common-dir")
    if common:
        identity = (cwd / common).resolve()
        root = git_output(cwd, "rev-parse", "--show-toplevel")
        worktree = Path(root) if root else cwd
        # Normal clones keep .git in the main worktree. External Git dirs can use another name.
        name = identity.parent.name if identity.name == ".git" else identity.name
        prefix = "repo"
    else:
        identity = worktree = cwd
        name = cwd.name or str(cwd)
        prefix = "folder"
    digest = hashlib.sha256(os.fsencode(os.path.normcase(str(identity)))).hexdigest()[:24]
    return ProjectScope(f"{prefix}:{digest}", name, worktree.name or name)


@cache
def _find_program() -> str | None:
    """Unix's find. Windows has another program of that name in System32, and starts it first: Git for Windows brings the good one."""
    if os.name != "nt":
        return "find"
    above = Path(shutil.which("git") or "").resolve().parents
    return next((str(f) for folder in list(above)[:4] if (f := folder / "usr/bin/find.exe").is_file()), None)


def slashed(path: str, windows: bool = os.name == "nt") -> str:
    """A path to compare with others: Windows writes the same one with either slash, in any case, or as Git Bash does (`/c/Users`)."""
    if not windows:
        return path
    return re.sub(r"^/([a-z])(?=/|$)", r"\1:", path.replace("\\", "/").lower())


def within(path: str, folder: str, windows: bool = os.name == "nt") -> bool:
    """Whether `path` is `folder` or something in it. Both are absolute."""
    path, folder = slashed(path, windows).rstrip("/"), slashed(folder, windows).rstrip("/")
    return path == folder or path.startswith(folder + "/")


def find_files(args: list[str], folder: str | None) -> tuple[list[str], bool]:
    """What `find` lists with these conditions, and whether that is all of it."""
    program = _find_program()
    env = {**os.environ, "MSYS": "noglob", "CYGWIN": "noglob"}  # on Windows it would expand `*.csv` itself, as a shell does
    try:
        listed = subprocess.run([program, *args, "-print0"], cwd=folder, env=env, capture_output=True, timeout=2, encoding="utf-8",
                                errors="surrogateescape") if program else None
    except (OSError, subprocess.SubprocessError):
        return [], False
    return ([p for p in listed.stdout.split("\0") if p], not listed.returncode) if listed else ([], False)
