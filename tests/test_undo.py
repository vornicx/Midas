"""What a command would really lose, and getting it back."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from midas.enforce import check_call
from midas.project_scope import git_output
from midas.undo import entries, keep, prune, restore, undo_dir


def git(repo, *args):
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=repo,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A repository with a remote it is level with, and the guard's store elsewhere. pytest's own folder
    is in the system's temporary one, where the guard lets anything be deleted."""
    monkeypatch.setattr("midas.shellact._in_temp", lambda *_: False)
    monkeypatch.setattr("midas.stakes._regenerable", lambda p: "node_modules" in p)
    monkeypatch.setattr("midas.shellact._regenerable", lambda p: "node_modules" in p)
    remote, repo = tmp_path / "remote.git", tmp_path / "app"
    git(tmp_path, "init", "-q", "--bare", str(remote))
    git(tmp_path, "init", "-q", "-b", "main", str(repo))
    git(repo, "remote", "add", "origin", str(remote))
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("one\n")
    (repo / ".gitignore").write_text(".env\nnode_modules\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "first")
    git(repo, "push", "-q", "-u", "origin", "main")
    return repo


def run(repo, command):
    """The guard's verdict, and what the command leaves behind once it is let through."""
    db = str(repo.parent / "store" / "memory.sqlite3")
    verdict = check_call({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(repo)}, db=db)
    subprocess.run(["sh", "-c", command], cwd=repo, capture_output=True)
    return verdict, undo_dir(db)


def undo(root):
    result = restore(root, entries(root)[0]["id"], git_output)
    assert not result["failed"]
    return result["restored"]


@pytest.mark.parametrize("command", [
    "rm -rf src", "rm -rf ./src/", "git reset --hard", "git checkout .", "git restore .", "git clean -fd", "git stash clear",
    "git branch -D merged", "find . -name '*.py' -not -path './.git/*' -delete", "rm -rf node_modules", "git reset --hard HEAD~0",
])
def test_nothing_is_asked_when_nothing_is_lost(work, command):
    if command.startswith("find") and os.name == "nt":
        pytest.skip("another program there")
    git(work, "branch", "merged")
    verdict, root = run(work, command)
    assert verdict.decision == "", verdict.reason
    assert not entries(root) or entries(root)[0]["refs"]


def test_a_folder_with_files_git_does_not_have(work):
    (work / "src" / ".env").write_text("KEY=1\n")
    (work / "src" / "a.py").write_text("edited\n")
    call = {"tool_name": "Bash", "tool_input": {"command": "rm -rf src"}, "cwd": str(work)}
    assert check_call(call, db=str(work.parent / "store" / "memory.sqlite3")).decision == "ask"
    verdict, root = run(work, "rm -rf src")
    assert len(entries(root)) == 1  # one copy, however often it is asked
    assert verdict.decision == "ask" and "2 files git cannot give back" in verdict.reason and "midas undo" in verdict.reason
    assert not (work / "src").exists()
    undo(root)
    assert (work / "src" / ".env").read_text() == "KEY=1\n" and (work / "src" / "a.py").read_text() == "edited\n"


def test_a_folder_outside_any_repository(work):
    photos = work.parent / "photos"
    (photos / "2020").mkdir(parents=True)
    (photos / "2020" / "x.jpg").write_bytes(b"\xff\0")
    verdict, root = run(work, "rm -rf ../photos")
    assert "1 file git cannot give back" in verdict.reason
    undo(root)
    assert (photos / "2020" / "x.jpg").read_bytes() == b"\xff\0"


def test_uncommitted_changes(work):
    (work / "src" / "a.py").write_text("two\n")
    verdict, root = run(work, "git reset --hard")
    assert verdict.decision == "ask" and "1 file with uncommitted changes: src" in verdict.reason
    assert (work / "src" / "a.py").read_text() == "one\n"
    undo(root)
    assert (work / "src" / "a.py").read_text() == "two\n"
    undo(root)  # what the undo replaced was kept too
    assert (work / "src" / "a.py").read_text() == "one\n"


def test_untracked_files(work):
    (work / "notes.md").write_text("n")
    (work / ".env").write_text("KEY=1")
    verdict, root = run(work, "git clean -fd")
    assert "notes.md" in verdict.reason and ".env" not in verdict.reason
    undo(root)
    assert (work / "notes.md").exists()
    assert ".env" in run(work, "git clean -fdx")[0].reason


def test_a_single_file_is_not_asked_about_but_can_be_undone(work):
    (work / ".env").write_text("KEY=1")
    verdict, root = run(work, "rm .env")
    assert verdict.decision == "" and not (work / ".env").exists()
    undo(root)
    assert (work / ".env").read_text() == "KEY=1"


def test_commits_branches_and_stashes(work):
    git(work, "checkout", "-q", "-b", "feature")
    (work / "b.py").write_text("b")
    git(work, "add", "-A")
    git(work, "commit", "-qm", "second")
    commit = git(work, "rev-parse", "HEAD")
    verdict, root = run(work, "git reset --hard HEAD~1")
    assert "1 commit not pushed anywhere" in verdict.reason
    assert git(work, "rev-parse", undo(root)[-1].removeprefix("branch ")) == commit

    git(work, "reset", "-q", "--hard", commit)
    git(work, "checkout", "-q", "main")
    git(work, "branch", "-D", next(b.strip() for b in git(work, "branch").splitlines() if "undo-" in b))
    verdict, root = run(work, "git branch -D feature")
    assert "1 commit not pushed or merged" in verdict.reason
    assert "feature" not in git(work, "branch")
    undo(root)
    assert git(work, "rev-parse", "feature") == commit

    (work / "src" / "a.py").write_text("stashed\n")
    git(work, "stash")
    verdict, root = run(work, "git stash drop")
    assert verdict.decision == "ask" and not git(work, "stash", "list")
    undo(root)
    git(work, "stash", "pop")
    assert (work / "src" / "a.py").read_text() == "stashed\n"


def test_a_repository_inside_another(work):
    clone = work / "vendor"
    git(work, "clone", "-q", str(work.parent / "remote.git"), str(clone))
    assert run(work, "ls vendor")[0].decision == ""
    (clone / "c.py").write_text("c")
    git(clone, "add", "-A")
    git(clone, "commit", "-qm", "only here")
    assert "with 1 commit not pushed" in run(work, "rm -rf vendor")[0].reason


def test_scripts_are_weighed_too(work):
    (work / "reset.sh").write_text("#!/bin/sh\ngit reset --hard\n")
    git(work, "add", "-A")
    assert run(work, "sh reset.sh")[0].decision == "ask"  # reset.sh itself is not committed


def test_what_cannot_be_known_is_still_asked(work):
    for command in ("rm -rf $DIR", "rm -rf elsewhere", "mv src old && rm -rf old"):
        assert run(work, command)[0].decision == "ask", command


def test_copies_are_private_bounded_and_short_lived(tmp_path, monkeypatch):
    file, root = tmp_path / "f", tmp_path / "undo"
    file.write_text("x")
    name = keep(root, "rm f", [str(file)], now=1000.0)
    if os.name != "nt":
        assert (root / name).stat().st_mode & 0o077 == 0
    prune(root, now=1000.0 + 6 * 86_400)
    assert entries(root)
    prune(root, now=1000.0 + 8 * 86_400)
    assert not entries(root)
    monkeypatch.setattr("midas.undo.MAX_BYTES", 0)
    assert keep(root, "rm f", [str(file)]) == ""
    monkeypatch.undo()
    monkeypatch.setenv("MIDAS_GUARD_UNDO_DAYS", "0")
    assert keep(root, "rm f", [str(file)]) == "" and not entries(root)
    assert keep(root, "rm f", [str(Path(tmp_path, "missing"))]) == ""


@pytest.mark.parametrize("command", [
    "git stash && git stash drop", "echo x > src/b.py && rm -rf src", "mv notes.md src/ && rm -rf src", "ls | xargs rm -rf",
    "ssh host 'rm -rf src'", "docker exec app sh -c 'rm -rf src'", "(cd src) ; rm -rf ../photos", "pushd src && popd && rm -rf src",
    "cd - && rm -rf src", "GIT_DIR=../other/.git git reset --hard", "rm -rf .git", "git reset HEAD~0 && git clean -fd",
    "git checkout main && git branch -D only-here",
])
def test_looking_now_does_not_settle_what_is_there_later(work, command):
    (work.parent / "photos").mkdir()
    (work.parent / "photos" / "x.jpg").write_text("x")
    git(work, "checkout", "-q", "-b", "only-here")
    git(work, "commit", "-q", "--allow-empty", "-m", "second")
    db = str(work.parent / "store" / "memory.sqlite3")
    verdict = check_call({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(work)}, db=db)
    assert verdict.decision == "ask", command


@pytest.mark.parametrize("command", [
    "git fetch && git reset --hard origin/main", "git status; rm -rf src", "git reset --hard && git clean -fd",
    "git checkout main && git branch -D merged", "(cd src && ls) && rm -rf src", "ls 2>/dev/null && git checkout .",
])
def test_looking_first_changes_nothing(work, command):
    git(work, "checkout", "-q", "-b", "merged")
    db = str(work.parent / "store" / "memory.sqlite3")
    verdict = check_call({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(work)}, db=db)
    assert verdict.decision == "", verdict.reason


def test_git_failing_is_not_the_same_as_nothing_to_lose(work, monkeypatch):
    monkeypatch.setattr("midas.enforce.ask_git", lambda d, *a: str(work) if "--show-toplevel" in a else None)
    db = str(work.parent / "store" / "memory.sqlite3")
    for command in ("rm -rf src", "git reset --hard", "git clean -fd"):
        assert check_call({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(work)}, db=db).decision == "ask"


def test_a_list_cut_short_is_not_kept(work, monkeypatch):
    monkeypatch.setattr("midas.stakes.MAX_FILES", 2)
    for i in range(5):
        (work / "src" / f"{i}.txt").write_text("x")
    verdict, root = run(work, "rm -rf src")
    assert "more than 2 files" in verdict.reason and "midas undo" not in verdict.reason and not entries(root)
