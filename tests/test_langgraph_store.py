"""MidasStore as a LangGraph BaseStore — put / get / semantic search / delete / namespaces."""
import pytest

pytest.importorskip("langgraph")

from midas.integrations.langgraph_store import MidasStore  # noqa: E402


def test_put_get_and_semantic_search():
    store = MidasStore()  # offline hashing embedder
    store.put(("user", "1"), "db", {"text": "the primary database is postgresql"})
    store.put(("user", "1"), "lunch", {"text": "we chatted about lunch options"})

    got = store.get(("user", "1"), "db")
    assert got is not None and "postgresql" in got.value["text"]

    hits = store.search(("user",), query="which database did we choose?", limit=1)
    assert hits and "postgresql" in hits[0].value["text"]
    assert hits[0].score is not None  # semantic search yields a score


def test_delete_and_list_namespaces():
    store = MidasStore()
    store.put(("a", "x"), "k1", {"text": "alpha"})
    store.put(("b",), "k2", {"text": "beta"})
    store.put(("a", "x"), "k1", None)  # value=None deletes

    assert store.get(("a", "x"), "k1") is None
    namespaces = store.list_namespaces()
    assert ("b",) in namespaces
    assert ("a", "x") not in namespaces  # its only item was deleted


def test_items_survive_a_restart_and_keep_one_record_per_key(tmp_path):
    from midas import HashingEmbedder, Memory
    from midas.sqlite_store import SQLiteStore

    def open_store():
        return MidasStore(Memory(store=SQLiteStore(tmp_path / "m.db"), embedder=HashingEmbedder(), supersede=True))

    first, other = open_store(), open_store()
    first.put(("u",), "db", {"text": "the primary database is postgresql"})
    created = first.get(("u",), "db").created_at
    assert other.get(("u",), "db").value["text"].endswith("postgresql")  # written by another process
    again = open_store()
    again.put(("u",), "db", {"text": "the primary database is now mysql"})
    assert open_store().get(("u",), "db").value["text"].endswith("mysql")
    assert open_store().get(("u",), "db").created_at == created
    assert len(open_store().search(("u",))) == 1


def test_search_reaches_a_namespace_that_ranks_low():
    store = MidasStore()
    for i in range(80):
        store.put(("other",), str(i), {"text": "primary database"})
    store.put(("mine",), "k", {"text": "our database, among many other words that lower its rank, is mysql"})
    assert [i.key for i in store.search(("mine",), query="primary database", limit=1)] == ["k"]


def test_filters_index_and_namespace_patterns():
    store = MidasStore()
    store.put(("a", "v1"), "low", {"text": "red apple", "score": 2})
    store.put(("b", "v1"), "high", {"text": "red pear", "score": 5, "meta": {"tags": ["sweet"]}}, index=["meta.tags[*]"])
    store.put(("b", "v2"), "hidden", {"text": "red secret"}, index=False)
    assert [i.key for i in store.search((), filter={"score": {"$gte": 4}})] == ["high"]
    assert [i.key for i in store.search((), query="sweet")] == ["high"]
    assert "hidden" not in [i.key for i in store.search((), query="red secret")]
    assert store.get(("b", "v2"), "hidden") is not None
    assert store.list_namespaces(suffix=("v1",)) == [("a", "v1"), ("b", "v1")]
    assert store.list_namespaces(prefix=("*", "v2")) == [("b", "v2")]
