"""Exceptions, the log, and not asking twice."""
from __future__ import annotations

import json
import os
import re
import sys

import pytest

from midas import cli, guard_state
from midas.enforce import check_call
from midas.shellact import acts_of_command
from midas.undo import entries, undo_dir

COMMAND = "docker compose down -v"


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "store" / "memory.sqlite3")


def call(db, command, tmp_path, *, rows=(), id="t1", mode="default", session="s", **extra):
    path = tmp_path / "chat.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return check_call({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": "/srv/app", "session_id": session,
                       "tool_use_id": id, "permission_mode": mode, "transcript_path": str(path), **extra}, db=db).decision


def result(id, *, error=False, content="done"):
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": id, "is_error": error, "content": content}]}}


def test_a_yes_in_the_dialog_is_not_asked_again(db, tmp_path):
    assert call(db, COMMAND, tmp_path) == "ask"
    assert call(db, COMMAND, tmp_path, rows=[result("t1")], id="t2") == ""
    assert call(db, COMMAND, tmp_path, rows=[result("t1", error=True, content="Exit code 1\n…")], id="t2") == ""
    assert call(db, "docker compose down -v other", tmp_path, rows=[result("t1")], id="t2") == "ask"
    assert call(db, COMMAND, tmp_path, rows=[result("t1")], id="t2", cwd="/srv/other") == "ask"


def test_what_is_not_a_yes(db, tmp_path):
    assert call(db, COMMAND, tmp_path) == "ask"
    refusal = result("t1", error=True, content="The user doesn't want to proceed with this tool use.")
    assert call(db, COMMAND, tmp_path, rows=[refusal], id="t2") == "ask"
    assert call(db, COMMAND, tmp_path, rows=[], id="t3") == "ask"
    assert call(db, COMMAND, tmp_path, rows=[result("t1")], id="t4", session="another") == "ask"
    later = {"type": "user", "timestamp": "2999-01-01T00:00:00Z", "message": {"role": "user", "content": "don't take the volumes down again"}}
    assert call(db, COMMAND, tmp_path, rows=[result("t1"), later], id="t5") == "ask"


def test_a_mode_where_nobody_answers_proves_nothing(db, tmp_path):
    assert call(db, COMMAND, tmp_path, mode="bypassPermissions") == "ask"
    assert call(db, COMMAND, tmp_path, rows=[result("t1")], id="t2") == "ask"


def test_exceptions(db, tmp_path):
    guard_state.allow(db, "docker compose  down*")
    assert call(db, COMMAND, tmp_path) == ""
    assert call(db, f"{COMMAND} && git push --force origin main", tmp_path) == "ask"
    assert call(db, "docker compose down -v", tmp_path,
                rows=[{"type": "user", "message": {"role": "user", "content": "do not take docker compose down"}}]) == "ask"
    assert guard_state.disallow(db, "docker compose down*") and call(db, COMMAND, tmp_path) == "ask"
    guard_state.allow(db, "docker compose down*", "/srv/other")
    assert call(db, COMMAND, tmp_path) == "ask"
    guard_state.allow(db, "docker compose down*", "/srv")
    assert call(db, COMMAND, tmp_path) == ""
    for bad in ("*", "", "ls; rm *", "ls && rm", "echo $(rm *)"):
        with pytest.raises(ValueError):
            guard_state.allow(db, bad)


def test_exceptions_are_not_for_the_agent_to_make():
    for command in ("midas guard allow 'rm *'", "python -m midas.cli guard allow x", "bash -c 'midas guard --db x disallow y'",
                    "uvx --from midas-memory midas guard allow 'git *'"):
        assert any(a.destructive for a in acts_of_command(command)), command
    for command in ("midas guard", "midas guard test 'rm -rf data'", "midas undo", "git commit -m 'midas guard allow'"):
        assert not any("Midas" in a.risk for a in acts_of_command(command)), command


def test_the_log_is_private_bounded_and_holds_no_command(db, tmp_path, monkeypatch):
    call(db, "psql postgres://u:hunter2@h/db -c 'DROP TABLE users'", tmp_path)
    path = guard_state._log(db)
    assert "users" in path.read_text() and "hunter2" not in path.read_text()
    if os.name != "nt":
        assert path.stat().st_mode & 0o077 == 0
    monkeypatch.setattr(guard_state, "MAX_LOG_BYTES", 2000)
    for i in range(40):
        call(db, COMMAND, tmp_path, id=f"n{i}")
    assert path.stat().st_size < 3000 and guard_state.history(db)[-1]["call"] == "n39"


def guard(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["midas", *argv])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    return stop.value.code, capsys.readouterr().out


def test_the_commands(db, tmp_path, monkeypatch, capsys):
    from midas import Memory
    from midas.embeddings import HashingEmbedder
    from midas.sqlite_store import SQLiteStore

    os.makedirs(os.path.dirname(db))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    store = SQLiteStore(db)
    memory = Memory(embedder=HashingEmbedder(), store=store)
    for text in ("Never force-push to main", "Never be rude", "Never deploy without asking"):
        memory.remember(text, metadata={"code_kind": "forbidden_action"})
    code, out = guard(monkeypatch, capsys, "guard", "--db", db)
    assert code == 0 and "○  off" in out and "3 rules in this folder" in out
    code, out = guard(monkeypatch, capsys, "guard", "rules", "--db", db)
    assert re.search(r"✗  Never force-push", out) and "only commands that mention: rud" in out and re.search(r"\?  Never deploy", out)
    assert "would be blocked" in guard(monkeypatch, capsys, "guard", "test", "git push -f origin main", "--db", db)[1]
    assert "would ask" in guard(monkeypatch, capsys, "guard", "test", COMMAND, "--db", db)[1]
    assert not guard_state.history(db)  # trying it leaves no trace
    assert guard(monkeypatch, capsys, "guard", "allow", "--here", "docker compose down*", "--db", db)[0] == 0
    assert "without a word" in guard(monkeypatch, capsys, "guard", "test", COMMAND, "--db", db)[1]
    assert str(tmp_path) in guard(monkeypatch, capsys, "guard", "--db", db)[1]
    assert guard(monkeypatch, capsys, "guard", "disallow", "docker compose down*", "--db", db)[0] == 0
    assert guard(monkeypatch, capsys, "guard", "allow", "*", "--db", db)[0] == 2
    call(db, COMMAND, tmp_path)
    assert "asked" in guard(monkeypatch, capsys, "guard", "log", "--db", db)[1]


def test_undo_from_the_terminal(db, tmp_path, monkeypatch, capsys):
    from midas.undo import keep

    assert "nothing to undo" in guard(monkeypatch, capsys, "undo", "--db", db)[1]
    file = tmp_path / "notes.md"
    file.write_text("mine")
    keep(undo_dir(db), "rm notes.md", [str(file)])
    file.unlink()
    assert "rm notes.md" in guard(monkeypatch, capsys, "undo", "--db", db)[1]
    assert guard(monkeypatch, capsys, "undo", "nope", "--db", db)[0] == 1
    assert guard(monkeypatch, capsys, "undo", "last", "--db", db)[0] == 0 and file.read_text() == "mine"
    assert "already there" in guard(monkeypatch, capsys, "undo", entries(undo_dir(db))[0]["id"], "--db", db)[1]


def test_an_alert_can_be_the_last_of_its_kind(db, tmp_path):
    def last():
        return guard_state.history(db)[-1]

    assert call(db, COMMAND, tmp_path) == "ask" and guard_state.allow_again(db, last()["at"])
    assert call(db, COMMAND, tmp_path) == "" and call(db, "docker compose down -v other", tmp_path) == "ask"
    assert call(db, COMMAND, tmp_path, cwd="/srv/other") == "ask"  # only where it was
    made, = guard_state.allowed(db)
    assert COMMAND not in json.dumps(made) and "container" in made["reason"]
    assert guard_state.disallow(db, guard_state.name_of(made)) and call(db, COMMAND, tmp_path) == "ask"


def test_a_rule_is_not_silenced_from_an_alert(db, tmp_path):
    said = [{"type": "user", "message": {"role": "user", "content": "do not take docker compose down"}}]
    assert call(db, COMMAND, tmp_path, rows=said) == "ask"  # it is their word, not a guess of the guard
    assert not guard_state.allow_again(db, guard_state.history(db)[-1]["at"])
    assert call(db, "midas guard allow 'rm *'", tmp_path) == "ask"
    assert not guard_state.allow_again(db, guard_state.history(db)[-1]["at"]) and not guard_state.allow_again(db, 1.5)


def test_what_you_want_to_be_asked_about(db, tmp_path):
    assert call(db, "make seed", tmp_path) == ""
    guard_state.allow(db, "make seed*", ask=True)
    assert call(db, "make seed", tmp_path) == "ask" and call(db, "make test", tmp_path) == ""
    assert call(db, "make seed", tmp_path, rows=[{"type": "user", "message": {"role": "user", "content": "run make seed"}}]) == ""
    guard_state.allow(db, "make seed*")  # changing your mind leaves one of the two
    assert not guard_state.asked_first(db) and call(db, "make seed", tmp_path) == ""
    assert guard_state.disallow(db, "make seed*") and not guard_state.allowed(db)
