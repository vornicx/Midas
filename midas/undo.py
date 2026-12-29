"""Copies of what a command is about to delete, so that a mistake is not the end of it.

The guard compares words, and it will miss things. Before a command that deletes files or throws away
changes, it puts what would be lost in `undo/`, next to the memory store; `midas undo` brings it back.
Copies stay on this machine, are readable only by their owner, and go away after a week.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

MAX_BYTES = 200 * 1024 * 1024  # per command: someone freeing disk space wants it freed
MAX_TOTAL = 2 * 1024 * 1024 * 1024
DAYS = 7


def undo_days() -> float:
    """MIDAS_GUARD_UNDO_DAYS: how long copies last. 0 keeps none."""
    try:
        return max(0.0, float(os.getenv("MIDAS_GUARD_UNDO_DAYS", DAYS)))
    except ValueError:
        return DAYS


def undo_dir(db: str | Path) -> Path:
    return Path(db).expanduser().parent / "undo"


def _size(path: str) -> int:
    try:
        return os.lstat(path).st_size
    except OSError:
        return 0


def _place(source: str, target: Path) -> bool:
    try:
        if os.path.islink(source):
            os.symlink(os.readlink(source), target)
        else:
            shutil.copy2(source, target)
        return True
    except OSError:
        return False


def keep(root: Path, command: str, files: Iterable[str], refs: Iterable[tuple[str, str, str]] = (), *,
         folder: str = "", now: float | None = None) -> str:
    """Copy `files` and note `refs`. Returns the id to undo it with, or "" if it is not worth it or
    does not fit: a partial copy would promise more than it can give."""
    files, refs, now = list(files), list(refs), time.time() if now is None else now
    if not undo_days() or not files and not refs or sum(map(_size, files)) > MAX_BYTES:
        return ""
    prune(root, now=now)
    last = next(iter(entries(root)), None)
    if last and last["command"] == command[:500] and last["folder"] == folder and last["refs"] == [list(r) for r in refs] and \
            [f["path"] for f in last["files"]] == files and \
            all(_same(Path(f["path"]), root / last["id"] / "files" / f["copy"]) for f in last["files"]):
        return last["id"]  # asked about a moment ago, and now approved
    name = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "-" + uuid.uuid4().hex[:4]
    entry = root / name
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        (entry / "files").mkdir(mode=0o700, parents=True)
        entry.chmod(0o700)
        kept = [{"path": source, "copy": f"{i:05d}"} for i, source in enumerate(files)
                if _place(source, entry / "files" / f"{i:05d}")]
        if len(kept) < len(files):
            shutil.rmtree(entry, ignore_errors=True)
            return ""
        (entry / "manifest.json").write_text(json.dumps(
            {"at": now, "command": command[:500], "folder": folder, "files": kept, "refs": refs}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        shutil.rmtree(entry, ignore_errors=True)
        return ""
    return name


def entries(root: Path) -> list[dict[str, Any]]:
    """What can be undone, newest first."""
    found = []
    for manifest in root.glob("*/manifest.json"):
        try:
            found.append({"id": manifest.parent.name, **json.loads(manifest.read_text(encoding="utf-8"))})
        except (OSError, ValueError):
            continue
    return sorted(found, key=lambda e: e["at"], reverse=True)


def prune(root: Path, *, now: float | None = None) -> None:
    """Drop copies past their time, and the oldest ones while they take too much room."""
    now, total = time.time() if now is None else now, 0
    for entry in entries(root):
        total += sum(_size(str(root / entry["id"] / "files" / f["copy"])) for f in entry["files"])
        if now - entry["at"] > undo_days() * 86_400 or total > MAX_TOTAL:
            shutil.rmtree(root / entry["id"], ignore_errors=True)


def _same(a: Path, b: Path) -> bool:
    try:
        return a.is_symlink() == b.is_symlink() and a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def restore(root: Path, name: str, git: Callable[..., str]) -> dict[str, list[str]]:
    """Put everything of one entry back. A file that is there now with other content is itself kept
    first, so an undo can be undone."""
    entry = next(e for e in entries(root) if e["id"] == name)
    copies = root / name / "files"
    todo = [(Path(f["path"]), copies / f["copy"]) for f in entry["files"]
            if not _same(Path(f["path"]), copies / f["copy"])]
    replaced = [str(path) for path, _ in todo if os.path.lexists(path) and not path.is_dir()]
    if replaced and not keep(root, f"midas undo {name}", replaced, folder=entry["folder"]):
        return {"restored": [], "failed": [f"{p} has changed since, and there is no room to keep it" for p in replaced]}
    restored, failed = [], []
    for path, copy in todo:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(path):
                path.unlink()
        except OSError as exc:
            failed.append(f"{path}: {exc.strerror}")
            continue
        (restored if _place(str(copy), path) else failed).append(str(path))
    for kind, label, commit in entry["refs"]:
        folder = entry["folder"]
        if kind == "stash":
            git(folder, "stash", "store", "-m", label, commit)
            restored.append(f"stash: {label}")
            continue
        branch = label if kind == "branch" else f"undo-{name}"
        if not git(folder, "rev-parse", "--verify", "-q", f"refs/heads/{branch}"):
            git(folder, "branch", branch, commit)
        done = git(folder, "rev-parse", "--verify", "-q", f"refs/heads/{branch}") == commit
        (restored if done else failed).append(f"branch {branch}")
    return {"restored": restored, "failed": failed}
