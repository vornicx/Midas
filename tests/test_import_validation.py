"""Imports are read and checked completely before anything is stored, and land where clients can see them."""
from __future__ import annotations

import argparse
import json
import sqlite3

import pytest

from midas import HashingEmbedder, Memory, cli
from midas.importers import parse_markdown_rules
from midas.project_scope import project_scope
from midas.sqlite_store import SQLiteStore


@pytest.fixture
def db(tmp_path) -> str:
    return str(tmp_path / "m.sqlite3")


def _import(db: str, file, source: str = "midas", **options) -> int:
    return cli.cmd_import(argparse.Namespace(file=str(file), source=source, db=db, overwrite=False, **options))


def _records(db: str) -> list:
    with SQLiteStore(db) as store:
        return store.all()


def test_wrapped_bullets_stay_one_rule() -> None:
    text = "- Never push to main\n  unless the CI is green.\n- Second rule here\n\n<!-- hidden\nnote text -->\n" \
           "Files named __init__ and sums like 2 * 3 * 4 stay as written."
    items = parse_markdown_rules(text)
    assert [i.content for i in items] == [
        "Never push to main unless the CI is green.", "Second rule here",
        "Files named __init__ and sums like 2 * 3 * 4 stay as written."]
    assert [i.line for i in items] == [1, 3, 7]


def test_confirmed_vouches_for_rules_already_imported(tmp_path, db, capsys) -> None:
    rules = tmp_path / "CLAUDE.md"
    rules.write_text("- Always write tests first\n")
    _import(db, rules, "claude-md")
    assert _records(db)[0].provenance == "observation"
    _import(db, rules, "claude-md", confirmed=True)
    assert [r.provenance for r in _records(db)] == ["user_confirmation"]
    assert "marked 1" in capsys.readouterr().out


def test_into_places_rules_in_the_projects_scope(tmp_path, db) -> None:
    rules = tmp_path / "CLAUDE.md"
    rules.write_text("- Always write tests first\n")
    _import(db, rules, "claude-md")
    _import(db, rules, "claude-md", into=str(tmp_path))
    assert [r.metadata.get("namespace") for r in _records(db)] == [None, project_scope(tmp_path).namespace]
    assert _import(db, rules, "claude-md", into=str(tmp_path / "missing")) == 1


def test_mem0_and_zep_keep_dates_and_leave_out_expired_facts(tmp_path, db, capsys) -> None:
    mem0 = tmp_path / "mem0.json"
    mem0.write_text(json.dumps({"results": [
        {"id": "1", "memory": "Ana likes tea", "created_at": "2025-01-02T00:00:00Z",
         "metadata": {"namespace": "elsewhere"}}]}))
    zep = tmp_path / "zep.json"
    zep.write_text(json.dumps({"facts": [
        {"fact": "Ana lives in Sevilla", "valid_at": "2025-03-01T00:00:00Z"},
        {"fact": "Ana lives in Madrid", "invalid_at": "2025-03-01T00:00:00Z"}]}))
    assert _import(db, mem0, "mem0", project="crm") == 0 and _import(db, zep, "zep", confirmed=True) == 0
    tea, home = _records(db)
    assert tea.created_at == 1735776000 and tea.metadata["project"] == "crm"
    assert "namespace" not in tea.metadata
    assert home.content == "Ana lives in Sevilla" and home.provenance == "user_confirmation"
    assert "left out 1" in capsys.readouterr().err


GOOD = {"id": "a", "content": "fine", "kind": "note", "importance": 2, "created_at": 1.0, "updated_at": 1.0}


@pytest.mark.parametrize("bad, message", [
    ({"kind": "banana"}, "unknown kind"), ({"importance": 99}, "between 1 and 5"),
    ({"created_at": "abc"}, "epoch seconds"), ({"content": ""}, "`content` is missing"),
    ({"id": None}, "`id` is missing"), ({"embedding": ["x"]}, "list of numbers"),
    ({"metadata": []}, None), ({"metadata": "x"}, "not an object"), ({"superseded_by": 3}, "not text"),
])
def test_a_bad_record_stops_the_import_before_it_starts(tmp_path, db, capsys, bad, message) -> None:
    dump = tmp_path / "dump.json"
    dump.write_text(json.dumps({"records": [GOOD, {**GOOD, "id": "b", **bad}]}))
    if message is None:
        assert _import(db, dump) == 0
        return
    assert _import(db, dump) == 1
    error = capsys.readouterr().err
    assert "record 2" in error and message in error
    assert not (tmp_path / "m.sqlite3").exists()


@pytest.mark.parametrize("source", ["midas", "jsonl", "mem0", "claude-md"])
def test_unreadable_files_give_one_line(tmp_path, db, capsys, source: str) -> None:
    broken = tmp_path / "broken"
    broken.write_bytes(b"\xff\xfe{nope")
    assert _import(db, tmp_path / "missing", source) == 1 and _import(db, broken, source) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 2


def test_import_refuses_vectors_the_clients_could_not_search(tmp_path, db, capsys) -> None:
    Memory(store=SQLiteStore(db), embedder=HashingEmbedder(dim=64)).remember("old fact")
    rules = tmp_path / "CLAUDE.md"
    rules.write_text("- Always write tests first\n")
    assert _import(db, rules, "claude-md") == 1
    assert "midas reindex" in capsys.readouterr().err and len(_records(db)) == 1


def _reindex(db: str, **options) -> int:
    return cli.cmd_reindex(argparse.Namespace(**{"db": db, "embedder": None, "all": False, "dry_run": False,
                                                 **options}))


def test_reindex_makes_old_memories_searchable_again(db, capsys) -> None:
    with SQLiteStore(db) as store:
        old = Memory(store=store, embedder=HashingEmbedder(dim=64)).remember("The office cat is called Miso")
        current = Memory(store=store, embedder=HashingEmbedder())
        current.remember("The API listens on port 8080")
        assert not [h for h in current.recall("office cat") if h.record.id == old.id]
    assert _reindex(db, dry_run=True) == 0 and "1 of 2" in capsys.readouterr().out
    assert _reindex(db) == 0
    with SQLiteStore(db) as store:
        after = store.get(old.id)
        assert store.embedding_dimensions() == {256} and after.updated_at == old.updated_at
        assert Memory(store=store, embedder=HashingEmbedder()).recall("office cat")[0].record.id == old.id
        assert store.verify_audit_log()["ok"] and store.audit_log()[-1]["op"] == "reindex"
    assert _reindex(db) == 0 and "0 of 2" in capsys.readouterr().out


def test_reindex_changes_nothing_without_the_model(db, monkeypatch, capsys) -> None:
    Memory(store=SQLiteStore(db), embedder=HashingEmbedder(dim=64)).remember("old fact")
    monkeypatch.setattr(cli, "_load_embedder", lambda _, **kw: HashingEmbedder())
    monkeypatch.setenv("MIDAS_MCP_EMBEDDER", "local")
    assert _reindex(db) == 1 and "nothing was changed" in capsys.readouterr().err
    with SQLiteStore(db) as store:
        assert store.embedding_dimensions() == {64}


def test_a_batch_is_stored_whole_or_not_at_all(db) -> None:
    from midas.types import MemoryRecord

    with SQLiteStore(db) as store:
        with pytest.raises(sqlite3.Error):
            store.put_many([MemoryRecord(id="a", content="x"), MemoryRecord(id="b", content=None)])
        assert store.count() == 0 and store.audit_log() == []


@pytest.mark.parametrize("command", ["status", "audit", "export", "projects", "reindex"])
def test_a_file_that_is_not_a_store_gives_one_line(tmp_path, monkeypatch, capsys, command: str) -> None:
    bad = tmp_path / "bad.db"
    bad.write_text("not a database " * 100)
    monkeypatch.setattr("sys.argv", ["midas", command, "--db", str(bad)])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 1 and "not a database" in capsys.readouterr().err


def test_bench_fails_when_any_metric_does(monkeypatch) -> None:
    from eval import benches

    monkeypatch.setattr(benches, "run", lambda verbose: {"green": False})
    assert cli.cmd_bench(argparse.Namespace()) == 1
