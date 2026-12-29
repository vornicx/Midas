"""MCP server edges: bad arguments, dates, mixed embedders, session scope and start-up failures."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("mcp")
os.environ["MIDAS_MCP_EMBEDDER"] = "hashing"

from midas import HashingEmbedder, Memory  # noqa: E402
from midas import mcp_server as server  # noqa: E402
from midas.policy import env_int  # noqa: E402
from midas.sqlite_store import SQLiteStore  # noqa: E402


@pytest.fixture(autouse=True)
def _empty():
    server.forget_all()
    yield
    server.forget_all()


@pytest.fixture
def scoped(tmp_path):
    context = server.session_context(
        {"cwd": str(tmp_path), "client": "test", "actor": "", "namespace": "team-a"})
    token = server._session.set(context)
    yield
    server._session.reset(token)


def test_a_misspelt_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="invalid kind 'banana'"):
        server.remember("x is y", kind="banana")


def test_as_of_reads_a_date_as_the_end_of_that_day() -> None:
    midnight = datetime(2026, 3, 2, tzinfo=timezone.utc).timestamp()
    assert server._as_of("") is None
    assert midnight - 1 < server._as_of("2026-03-01") < midnight
    assert server._as_of("2026-03-02T00:00:00") == midnight
    assert server._as_of("2026-03-02T01:00:00+01:00") == midnight


def test_remember_supersedes_through_the_tool() -> None:
    server.remember("Backups run nightly", kind="fact")
    old = server.recall("backups nightly", limit=1)[0]["id"]
    server.remember("Snapshots are taken every hour", kind="fact", supersedes=old)
    assert server.inspect_memory(old)["superseded_by"]


def test_rules_checked_tells_no_rules_from_no_match() -> None:
    assert server.check_forbidden_action("drop the users table", "shop")["rules_checked"] == 0
    server.remember_code("Never force-push to main", code_kind="forbidden_action", project="shop")
    result = server.check_forbidden_action("write a unit test", "shop")
    assert result["rules_checked"] == 1 and not result["forbidden"]


def test_forget_all_clears_only_the_sessions_namespace(scoped) -> None:
    server.remember("Team A deploys on Tuesday", kind="fact")
    server._memory().remember("Team B deploys on Thursday", metadata={"namespace": "team-b"})
    assert "1" in server.forget_all()
    assert [r.metadata["namespace"] for r in server._memory().store.all()] == ["team-b"]


@pytest.mark.parametrize("store", [None, "sqlite"])
def test_vectors_from_another_model_are_skipped_and_reported(tmp_path, store) -> None:
    def memory(dim: int) -> Memory:
        return Memory(store=backing, embedder=HashingEmbedder(dim=dim))

    from midas.store import InMemoryStore

    backing = SQLiteStore(tmp_path / "m.sqlite3") if store else InMemoryStore()
    memory(64).remember("The office cat is called Miso", kind="fact")
    current = memory(256)
    current.remember("The API listens on port 8080", kind="fact")
    assert [h.record.content for h in current.recall("which port does the API use", limit=5)] == [
        "The API listens on port 8080"]
    if store:
        assert "midas reindex" in server._embedding_mismatch(current)
        assert server._embedding_mismatch(memory(256)) and server.stats()


@pytest.mark.parametrize("raw, expected", [("", 7), ("  ", 7), ("3", 3), ("2.0", 2), ("lots", 7), ("nan", 7)])
def test_numeric_settings_accept_what_clients_send(monkeypatch, raw: str, expected: int) -> None:
    monkeypatch.setenv("MIDAS_TEST_NUMBER", raw)
    assert env_int("MIDAS_TEST_NUMBER", 7) == expected


def test_a_worker_that_fails_to_start_is_reported_at_once(tmp_path, monkeypatch) -> None:
    import midas_mcp

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    starts = []

    def broken_worker(db, endpoint):
        starts.append(db)
        with midas_mcp._worker_log(endpoint).open("ab") as log:
            process = subprocess.Popen([sys.executable, "-c", "raise SystemExit('no such model')"], stderr=log)
        process.wait()
        return process

    monkeypatch.setattr(midas_mcp, "_start_worker", broken_worker)
    with pytest.raises(RuntimeError, match="no such model .full log:"):
        midas_mcp.connect(str(tmp_path / "m.sqlite3"))
    assert len(starts) == 1
