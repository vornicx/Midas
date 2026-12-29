"""The Inspector's HTTP layer: other websites cannot read or change memory, and stored text stays text."""
from __future__ import annotations

import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import pytest

from midas import HashingEmbedder, Memory
from midas.inspector import INDEX_HTML, _make_handler, api_correct, api_records
from midas.sqlite_store import SQLiteStore


@pytest.fixture
def mem(tmp_path) -> Memory:
    return Memory(store=SQLiteStore(tmp_path / "m.sqlite3"), embedder=HashingEmbedder(), supersede=True)


@pytest.fixture
def call(mem):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(mem, db="m", embedder_name="hashing"))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(method: str, path: str, body=None, **headers):
        connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        connection.request(method, path, body=None if body is None else json.dumps(body),
                           headers={k.replace("_", "-"): v for k, v in headers.items()})
        response = connection.getresponse()
        return response.status, response.read().decode(), response.headers

    yield request
    server.shutdown()
    server.server_close()


def test_only_our_own_page_can_write(mem, call) -> None:
    record = mem.remember("The launch date is May 3", kind="fact")
    target = {"id": record.id}
    for headers in ({"Content_Type": "text/plain"}, {},
                    {"Content_Type": "application/json", "Origin": "https://evil.example"},
                    {"Content_Type": "application/json", "Host": "evil.example"}):
        assert call("POST", "/api/forget", target, **headers)[0] == 403
    assert mem.store.get(record.id) is not None
    assert call("POST", "/api/forget", target, Content_Type="application/json")[0] == 200
    assert mem.store.get(record.id) is None


def test_a_rebound_domain_cannot_read(call) -> None:
    assert call("GET", "/api/stats", Host="evil.example")[0] == 403
    assert call("GET", "/api/stats", Host="localhost:7777")[0] == 200


def test_page_only_runs_its_own_script(call) -> None:
    status, page, headers = call("GET", "/")
    policy = headers["Content-Security-Policy"]
    nonce = policy.split("'nonce-")[1].split("'")[0]
    assert status == 200 and page.count(f'<script nonce="{nonce}">') == INDEX_HTML.count("<script>")
    assert "onclick=\"" not in INDEX_HTML and "&quot;" in INDEX_HTML  # no inline handlers; quotes escaped


@pytest.mark.parametrize("path", [
    "/api/records?limit=abc", "/api/diff?hours=x", "/api/audit?query=a&use=bogus"])
def test_bad_parameters_are_a_400(call, path: str) -> None:
    status, body, _ = call("GET", path)
    assert status == 400 and "error" in json.loads(body)


def test_bad_bodies_are_a_400(call) -> None:
    for body in ([1], {"id": 3}):
        assert call("POST", "/api/forget", body, Content_Type="application/json")[0] == 400


def test_filters_and_order_cover_the_whole_store(mem) -> None:
    mem.remember("Deploys need approval", provenance="user_confirmation", importance=5, created_at=1.0)
    for i in range(30):
        mem.remember(f"note {i}", importance=1, created_at=100.0 + i)
    assert [r["content"] for r in api_records(mem, provenance="user_confirmation", limit=5)] == [
        "Deploys need approval"]
    assert api_records(mem, sort="old", limit=1)[0]["content"] == "Deploys need approval"
    assert api_records(mem, sort="imp", limit=1)[0]["importance"] == 5
    pages = [r["content"] for offset in range(0, 40, 10) for r in api_records(mem, limit=10, offset=offset)]
    assert len(pages) == len(set(pages)) == 31


def test_correcting_keeps_history_and_adds_no_authority(mem) -> None:
    record = mem.remember("The launch date is May 3", kind="fact", metadata={"project": "apollo"})
    out = api_correct(mem, record.id, "Launch happens on July 1")
    assert out["ok"] and out["record"]["project"] == "apollo"
    assert out["record"]["provenance"] == "observation"
    assert mem.store.get(record.id).superseded_by == out["record"]["id"]
    assert not api_correct(mem, record.id, "again")["ok"] and not api_correct(mem, "missing", "x")["ok"]
    assert not api_correct(mem, out["record"]["id"], "  ")["ok"]
