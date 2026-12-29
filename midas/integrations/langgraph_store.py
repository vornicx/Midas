"""Use Midas as a LangGraph long-term-memory store.

Experimental: may change or be removed in a minor version (see ROADMAP).

LangGraph agents read/write long-term memory through a `BaseStore`. `MidasStore` implements that
interface backed by Midas, so recall is **semantic, local, and provenance-bearing — with no LLM at
ingest or query**. Each LangGraph item (namespace, key, value) maps to one Midas record; the
searchable text is the value (or its `index` fields).

    from midas.integrations.langgraph_store import MidasStore
    from midas import LocalEmbedder, LocalReranker, Memory

    store = MidasStore()  # offline hashing by default; pass a configured Memory for semantic quality
    store.put(("user", "123"), "pref", {"text": "prefers dark mode and concise answers"})
    hits = store.search(("user", "123"), query="ui preferences", limit=3)

Install: `uv pip install -e ".[langgraph,local]"`.
"""
from __future__ import annotations

import operator
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Iterable

from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    MatchCondition,
    Op,
    PutOp,
    SearchItem,
    SearchOp,
    get_text_at_path,
    tokenize_path,
)

from ..embeddings import HashingEmbedder
from ..index import scan_records
from ..memory import Memory
from ..types import MemoryRecord


def _dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _matches(condition: MatchCondition, namespace: tuple[str, ...]) -> bool:
    path = tuple(condition.path)
    if len(namespace) < len(path):
        return False
    part = namespace[: len(path)] if condition.match_type == "prefix" else namespace[len(namespace) - len(path):]
    return all(want in ("*", have) for want, have in zip(path, part))


_OPERATORS = {"$eq": operator.eq, "$ne": operator.ne, "$gt": operator.gt, "$gte": operator.ge,
              "$lt": operator.lt, "$lte": operator.le}


def _compare(have: Any, want: Any) -> bool:
    """LangGraph's filter rules: `{"score": {"$gte": 4}}` compares, nested objects match by field."""
    if not isinstance(want, dict):
        return have == want
    if any(k.startswith("$") for k in want):
        for op, value in want.items():
            if op not in _OPERATORS:
                raise ValueError(f"Unsupported operator: {op}")
            try:
                if not _OPERATORS[op](have, value):
                    return False
            except TypeError:  # a missing value is neither above nor below anything
                return False
        return True
    return isinstance(have, dict) and all(_compare(have.get(k), v) for k, v in want.items())


def _searchable_text(value: dict[str, Any], index: Any) -> str:
    """Text used for semantic recall: the `index` paths if given (`"a.b"`, `"tags[*]"`), else all values."""
    if index:
        parts = [text for path in index for text in get_text_at_path(value, tokenize_path(path))]
    else:
        parts = [str(v) for v in value.values()]
    return " ".join(p for p in parts if p)


class MidasStore(BaseStore):
    """A LangGraph `BaseStore` backed by Midas (semantic, local, no-LLM recall).

    Items live in the `Memory`'s own store, so with a `SQLiteStore` they survive restarts. TTL is not
    supported; semantic search needs a semantic embedder on the `Memory`.
    """

    def __init__(self, memory: Memory | None = None) -> None:
        self._mem = memory or Memory(embedder=HashingEmbedder())
        self._ids: dict[tuple[tuple[str, ...], str], str] = {}  # (namespace, key) -> record id
        self._scanned: Any = None  # the store version `_ids` was read at
        self._scan()

    def _items(self) -> list[MemoryRecord]:
        """Our records. The same `Memory` may hold others, which are not LangGraph items."""
        return [r for r in scan_records(self._mem.store) if "ns" in r.metadata and "key" in r.metadata]

    def _version(self) -> Any:
        refresh = getattr(self._mem.store, "refresh_version", None)
        return refresh() if refresh is not None else getattr(self._mem.store, "version", None)

    def _scan(self) -> None:
        self._scanned = self._version()
        rows = sorted(self._items(), key=lambda r: r.updated_at)
        self._ids = {(tuple(r.metadata["ns"]), r.metadata["key"]): r.id for r in rows}

    def _find(self, namespace: tuple[str, ...], key: str) -> MemoryRecord | None:
        nk = (tuple(namespace), key)
        for attempt in range(2):
            rid = self._ids.get(nk)
            record = self._mem.store.get(rid) if rid is not None else None
            if record is not None:
                return record
            # Another process may have written it since the last look.
            if attempt or self._scanned == self._version():
                break
            self._scan()
        return None

    # The one abstract method (concrete get/put/search/list_namespaces delegate here).
    def batch(self, ops: Iterable[Op]) -> list[Any]:
        results: list[Any] = []
        for op in ops:
            if isinstance(op, PutOp):
                self._put(op)
                results.append(None)
            elif isinstance(op, GetOp):
                results.append(self._get(op))
            elif isinstance(op, SearchOp):
                results.append(self._search(op))
            elif isinstance(op, ListNamespacesOp):
                results.append(self._list_namespaces(op))
            else:  # pragma: no cover - unknown op
                results.append(None)
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Any]:
        return self.batch(ops)  # Midas is synchronous + fast; no benefit to a thread here

    # -- op handlers ---------------------------------------------------------------------------
    def _put(self, op: PutOp) -> None:
        nk = (tuple(op.namespace), op.key)
        old = self._find(op.namespace, op.key)
        up_to_date = self._scanned == self._version()
        if op.value is not None:  # None means delete
            text = _searchable_text(op.value, op.index) or op.key
            metadata = {"ns": list(op.namespace), "key": op.key, "value": op.value}
            if op.index is False:
                metadata["indexed"] = False
            # An item changes only through its own key, never because another one resembles it.
            record = self._mem._remember_embedded(
                text, self._mem.embedder.embed(text), kind="note", importance=None, source=None,
                provenance="observation", actor=None, metadata=metadata, created_at=None, revise=False,
            )
            if old is not None:
                record = replace(record, created_at=old.created_at)
                self._mem.store.put(record)
            self._ids[nk] = record.id
        else:
            self._ids.pop(nk, None)
        if old is not None:
            self._mem.store.delete(old.id)
        if up_to_date:  # only our own write happened since the last look: no need to scan again
            self._scanned = self._version()

    def _get(self, op: GetOp) -> Item | None:
        rec = self._find(op.namespace, op.key)
        return self._to_item(rec) if rec is not None else None

    def _search(self, op: SearchOp) -> list[SearchItem]:
        prefix = op.namespace_prefix
        items: list[SearchItem] = []
        if op.query:
            wanted = op.limit + op.offset
            fetch = wanted + 20
            while True:
                hits = self._mem.recall(op.query, limit=fetch, min_relevance_ratio=0)
                items = [
                    self._to_search_item(h.record, float(h.score)) for h in hits
                    if "key" in h.record.metadata and h.record.metadata.get("indexed") is not False
                    and self._in_prefix(h.record, prefix) and self._match_filter(h.record, op.filter)
                ]
                if len(items) >= wanted or len(hits) < fetch:
                    break
                fetch *= 4  # the best matches belong to other namespaces: look further down
        else:
            for rec in self._items():
                if self._in_prefix(rec, prefix) and self._match_filter(rec, op.filter):
                    items.append(self._to_search_item(rec, None))
            items.sort(key=lambda si: si.created_at, reverse=True)
        return items[op.offset : op.offset + op.limit]

    def _list_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        seen: set[tuple[str, ...]] = set()
        for rec in self._items():
            ns = tuple(rec.metadata["ns"])
            if not all(_matches(c, ns) for c in op.match_conditions or ()):
                continue
            if op.max_depth is not None:
                ns = ns[: op.max_depth]
            seen.add(ns)
        return sorted(seen)[op.offset : op.offset + op.limit]

    # -- helpers -------------------------------------------------------------------------------
    @staticmethod
    def _in_prefix(rec, prefix: tuple[str, ...]) -> bool:
        ns = tuple(rec.metadata.get("ns", []))
        return ns[: len(prefix)] == prefix

    @staticmethod
    def _match_filter(rec, filter: dict[str, Any] | None) -> bool:
        if not filter:
            return True
        value = rec.metadata.get("value", {})
        return all(_compare(value.get(k), v) for k, v in filter.items())

    def _to_item(self, rec) -> Item:
        md = rec.metadata
        return Item(
            value=md.get("value", {}), key=md.get("key", ""), namespace=tuple(md.get("ns", [])),
            created_at=_dt(rec.created_at), updated_at=_dt(rec.updated_at),
        )

    def _to_search_item(self, rec, score: float | None) -> SearchItem:
        md = rec.metadata
        return SearchItem(
            namespace=tuple(md.get("ns", [])), key=md.get("key", ""), value=md.get("value", {}),
            created_at=_dt(rec.created_at), updated_at=_dt(rec.updated_at), score=score,
        )
