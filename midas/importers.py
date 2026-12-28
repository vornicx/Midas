"""Import existing agent memory INTO Midas — the migration on-ramp.

Most teams already carry agent memory in files: a `CLAUDE.md`, a `.cursorrules`, exported JSONL from
another memory product. Instead of retyping it, `midas import --from …` ingests those as first-class
Midas records (with `imported_from` provenance metadata), so the constraints an agent already obeys
become recallable, supersedable, and governable.

Parsing is deliberately dumb and lossless-enough: bullets and standalone paragraphs become one record
each (a memory that answers on its own retrieves better than a whole file), fenced code blocks are
skipped, and headings become a "Section:" prefix so a rule keeps its context. No LLM.

Governance note: imported rules default to provenance="observation". They inform planning and recall,
but they cannot authorize external/destructive actions through the guard — pass `--confirmed` only
when you vouch that the file states user-confirmed policy.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .types import MEMORY_KINDS, MEMORY_PROVENANCE, MemoryRecord

_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
# Emphasis hugs its text and stands apart from words, unlike `2 * 3 * 4` or `__init__`.
_MD_INLINE_RE = re.compile(
    r"\*\*(\S(?:[^*]*\S)?)\*\*|(?<![\w*])\*([^\s*](?:[^*]*[^\s*])?)\*(?![\w*])"
    r"|(?<!\w)__([^\s_][^_]*\s[^_]*[^\s_])__(?!\w)|`([^`]+)`"
)
_COMMENT_RE = re.compile(r"<!--.*?(?:-->|\Z)", re.S)


@dataclass(frozen=True)
class ImportedItem:
    content: str
    section: str  # the heading path the item sat under ("" at top level)
    line: int = 1


def _strip_inline_md(text: str) -> str:
    return _MD_INLINE_RE.sub(lambda m: next(g for g in m.groups() if g is not None), text).strip()


def parse_markdown_rules(text: str) -> list[ImportedItem]:
    """Extract one item per bullet / standalone paragraph from a rules-style markdown file
    (CLAUDE.md, .cursorrules, AGENTS.md…). Fenced code blocks are skipped; headings become context."""
    items: list[ImportedItem] = []
    section = ""
    in_fence = in_bullet = False
    paragraph: list[str] = []
    paragraph_line = 1

    def flush_paragraph() -> None:
        nonlocal paragraph, in_bullet
        joined = _strip_inline_md(" ".join(paragraph))
        if len(joined) >= (8 if in_bullet else 20):  # a one-word line is noise, not a rule
            items.append(ImportedItem(content=joined, section=section, line=paragraph_line))
        paragraph, in_bullet = [], False

    text = _COMMENT_RE.sub(lambda m: "\n" * m.group().count("\n"), text)  # keep line numbers

    for line, raw in enumerate(text.splitlines(), 1):
        if _FENCE_RE.match(raw):
            flush_paragraph()
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        heading = _HEADING_RE.match(raw)
        if heading:
            flush_paragraph()
            section = heading.group(2).strip()
            continue
        bullet = _BULLET_RE.match(raw)
        if bullet:
            # Kept open: the wrapped lines that follow belong to it ("never push to main / unless…").
            flush_paragraph()
            paragraph, paragraph_line, in_bullet = [bullet.group(1).strip()], line, True
            continue
        if raw.strip():
            if not paragraph:
                paragraph_line = line
            paragraph.append(raw.strip())
        else:
            flush_paragraph()
    flush_paragraph()
    return items


def to_record_dicts(
    items: list[ImportedItem],
    *,
    source_file: str,
    project: str | None = None,
    confirmed: bool = False,
) -> list[dict]:
    """Turn parsed items into `Memory.remember(**kwargs)` dicts. Section context is prefixed into the
    content (self-contained memories retrieve better), never invented."""
    out: list[dict] = []
    for item in items:
        content = f"{item.section}: {item.content}" if item.section else item.content
        meta: dict = {"imported_from": source_file}
        if project:
            meta["project"] = project
        out.append({
            "content": content,
            "kind": "constraint",
            "importance": 4,
            "provenance": "user_confirmation" if confirmed else "observation",
            "source": f"import:{source_file}",
            "metadata": meta,
        })
    return out


def _mem0_items(data: object) -> list[dict]:
    """Mem0 exports arrive as a list of memory objects, or wrapped in {"results": […]} /
    {"memories": […]}. The distilled text lives in "memory" (older exports: "text")."""
    if isinstance(data, dict):
        data = data.get("results") or data.get("memories") or []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def _timestamp(value: object) -> float | None:
    """Epoch seconds from an ISO date or a number (milliseconds too), None when absent or unreadable."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        if isinstance(value, (int, float)):
            number = float(value)
            return number / 1000 if number > 1e11 else number if math.isfinite(number) else None
        moment = datetime.fromisoformat(str(value).strip())
        return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()
    except (ValueError, OverflowError):
        return None


def parse_mem0_export(data: object, *, source_file: str) -> list[dict]:
    """Mem0 → Midas: each distilled memory becomes a fact (importance 3), keeping its date, the
    original id and the user/agent attribution so nothing silently loses its origin."""
    out: list[dict] = []
    for d in _mem0_items(data):
        content = str(d.get("memory") or d.get("text") or "").strip()
        if not content:
            continue
        meta = {"imported_from": source_file, "mem0_id": d.get("id")}
        for k in ("user_id", "agent_id", "run_id"):
            if d.get(k):
                meta[k] = d[k]
        if isinstance(d.get("metadata"), dict):
            # `namespace` decides who can read a record here; a foreign field must not set it.
            meta.update({k: v for k, v in d["metadata"].items() if k not in meta and k != "namespace"})
        out.append({"content": content, "kind": "fact", "importance": 3,
                    "provenance": "observation", "source": f"import:{source_file}",
                    "actor": d.get("agent_id") or None, "metadata": meta,
                    "created_at": _timestamp(d.get("updated_at")) or _timestamp(d.get("created_at"))})
    return out


def _zep_split(data: object) -> tuple[list[dict], list[dict]]:
    if isinstance(data, dict):
        return ([d for d in (data.get("facts") or data.get("edges") or []) if isinstance(d, dict)],
                [d for d in (data.get("messages") or []) if isinstance(d, dict)])
    rows = [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []
    return [d for d in rows if "fact" in d], [d for d in rows if "fact" not in d]


def _zep_expired(fact: dict) -> bool:
    return bool(fact.get("invalid_at") or fact.get("expired_at"))


def parse_zep_export(data: object, *, source_file: str) -> list[dict]:
    """Zep → Midas: facts (graph edges / session facts) become facts; raw messages become chat turns.
    Accepts {"facts": […]}, {"edges": […]}, {"messages": […]}, or a bare list of either shape. Facts Zep
    has marked as no longer true are left out: imported, they would read as current."""
    facts, messages = _zep_split(data)
    out: list[dict] = []
    for d in facts:
        content = str(d.get("fact") or "").strip()
        if not content or _zep_expired(d):
            continue
        out.append({"content": content, "kind": "fact", "importance": 3,
                    "provenance": "observation", "source": f"import:{source_file}",
                    "metadata": {"imported_from": source_file, "zep_uuid": d.get("uuid")},
                    "created_at": _timestamp(d.get("valid_at")) or _timestamp(d.get("created_at"))})
    for d in messages:
        content = str(d.get("content") or "").strip()
        if not content:
            continue
        out.append({"content": content, "kind": "chat", "importance": 2,
                    "provenance": "observation", "source": f"import:{source_file}",
                    "actor": d.get("role") or None,
                    "metadata": {"imported_from": source_file, "zep_uuid": d.get("uuid")},
                    "created_at": _timestamp(d.get("created_at"))})
    return out


# --- reading files (validated before anything is written) ---------------------------------------

def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise ValueError(f"No such file: {path}") from None
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not UTF-8 text") from None


def _record(d: object, where: str) -> dict[str, Any]:
    """The fields shared by every format, checked. A bad kind or date would surface much later, as a
    record missing from a view or a crash while sorting."""
    if not isinstance(d, dict):
        raise ValueError(f"{where}: expected an object")
    content, kind = d.get("content"), d.get("kind", "note")
    importance, provenance = d.get("importance", 3), d.get("provenance") or "observation"
    metadata = d.get("metadata") or {}
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"{where}: `content` is missing")
    if kind not in MEMORY_KINDS:
        raise ValueError(f"{where}: unknown kind {kind!r} (expected one of: {', '.join(MEMORY_KINDS)})")
    if not isinstance(importance, int) or isinstance(importance, bool) or not 1 <= importance <= 5:
        raise ValueError(f"{where}: importance {importance!r} is not between 1 and 5")
    if provenance not in MEMORY_PROVENANCE:
        raise ValueError(f"{where}: unknown provenance {provenance!r} "
                         f"(expected one of: {', '.join(MEMORY_PROVENANCE)})")
    if not isinstance(metadata, dict):
        raise ValueError(f"{where}: `metadata` is not an object")
    return {"content": content, "kind": kind, "importance": importance, "provenance": provenance,
            "metadata": metadata}


def load_file(path: Path, source: str, *, project: str | None = None, confirmed: bool = False
              ) -> tuple[list[dict], list[str]]:
    """Read one import file into `Memory.remember(**kwargs)` dicts, plus notes for the user."""
    text = _read(path)
    notes: list[str] = []
    if source in ("claude-md", "cursorrules"):
        return to_record_dicts(parse_markdown_rules(text), source_file=path.name, project=project,
                               confirmed=confirmed), notes
    if source == "jsonl":
        out = []
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"{where}: not valid JSON") from None
            record = _record(row, where)
            record["metadata"] = {**record["metadata"], "imported_from": path.name}
            record["source"] = f"import:{path.name}"
            record["created_at"] = _timestamp(row.get("created_at"))
            out.append(record)
    else:
        try:
            data = json.loads(text)
        except ValueError:
            raise ValueError(f"{path} is not valid JSON (expected a {source} export)") from None
        out = (parse_mem0_export if source == "mem0" else parse_zep_export)(data, source_file=path.name)
        if source == "zep" and (expired := sum(map(_zep_expired, _zep_split(data)[0]))):
            notes.append(f"left out {expired} facts Zep marks as no longer true")
    for record in out:
        if project:
            record["metadata"]["project"] = project
        if confirmed:
            record["provenance"] = "user_confirmation"
    return out, notes


def load_export(path: Path) -> list[MemoryRecord]:
    """Read and check a `midas export` file completely before any of it is stored."""
    try:
        data = json.loads(_read(path))
    except json.JSONDecodeError:
        raise ValueError(f"{path} is not valid JSON (expected a `midas export` file)") from None
    rows = data.get("records") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f"{path} is not a `midas export` file. For other formats use --from "
                         "(claude-md, cursorrules, jsonl, mem0, zep…)")
    out = []
    for number, d in enumerate(rows, 1):
        where = f"{path}, record {number}"
        fields = _record(d, where)
        dates = [d.get("created_at"), d.get("updated_at", d.get("created_at"))]
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in dates):
            raise ValueError(f"{where}: `created_at`/`updated_at` must be numbers (epoch seconds)")
        texts = {k: d.get(k) for k in ("source", "actor", "superseded_by")}
        if not isinstance(d.get("id"), str) or not d["id"]:
            raise ValueError(f"{where}: `id` is missing")
        for name, value in texts.items():
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{where}: `{name}` is not text")
        vector = d.get("embedding")
        if vector is not None and not (isinstance(vector, list) and vector and all(
                isinstance(x, (int, float)) and math.isfinite(x) for x in vector)):
            raise ValueError(f"{where}: `embedding` is not a list of numbers")
        out.append(MemoryRecord(id=d["id"], **fields, **texts, created_at=dates[0], updated_at=dates[1],
                                embedding=vector))
    return out
