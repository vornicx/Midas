"""Midas as an MCP server — agent memory for any MCP client (Claude Desktop, IDEs, agents).

Exposes the Midas SDK over the Model Context Protocol. Same design as the library: **no LLM and no
network at ingest/query** (local embeddings only), and recall returns **source-traceable** memories.

Setup:
    uv pip install -e ".[mcp,local]"
    python -m midas.mcp_server          # or the `midas-mcp` console script

Register with an MCP client (e.g. Claude Desktop) — command: `python`, args: `["-m", "midas.mcp_server"]`.

Config (env):
    MIDAS_MCP_EMBEDDER     = local | hashing   (default: local if fastembed is present, else hashing)
    MIDAS_MCP_DB           = path to a SQLite file (persist memory across restarts; default: in-memory)
    MIDAS_MCP_MAX_RECORDS  = cap the store; over it, `remember` auto-forgets the lowest-value tail
                             (no LLM) so memory stays bounded out of the box (default: unbounded)
    MIDAS_MCP_MIN_IMPORTANCE = relevance floor for `capture` (1-5); turns scoring below it are skipped
                             (default: 2 — keeps anything with a real fact/name/number, drops chit-chat)
    MIDAS_MCP_CLIENT       = the client/agent id (claude-code | codex | cursor…) — stamped as actor and
                             into source so every memory is traceable (default: agent; `midas init` sets it)
    MIDAS_MCP_ACTOR        = override the actor id stamped on MCP memories (default: the client)
    MIDAS_MCP_NAMESPACE    = default namespace stamped on writes and applied to reads — lets many
                             projects/agents share one DB file with scoped memory (default: none)
    MIDAS_MCP_SUPERSEDE    = 1/0 typed belief revision for stale facts (default: 1)
    MIDAS_MCP_SUPERSEDE_CONVO = 1 enables strict-cue chat revision (default: 0)
    MIDAS_MCP_NLI          = 1 gates revision with the local NLI model (default: 0)
    MIDAS_MCP_MODEL_THREADS = CPU threads per local embedding/ranking model (default: 2)
    MIDAS_MCP_AUTO_MAINTAIN = minutes between background maintenance passes (consolidate
                             near-duplicates + bound the store) — "sleep-time" upkeep at $0,
                             no LLM, while the agent is idle (default: 0 = off)
    MIDAS_MCP_PINNED       = standing-directive slots pinned into every build_context — durable
                             user rules ("from now on…", "always…") detected at ingest (no LLM)
                             and kept in context regardless of query relevance. Measured on BEAM
                             instruction-following recall@k: 0.26 off -> 0.44 at 2 (default) ->
                             0.51 at 4, overall unchanged-to-better (0 = off)
    MIDAS_MCP_TTL          = age-based retention, "kind=days" comma list (e.g. "chat=30,note=90"),
                             applied on maintenance passes; user-confirmed/standing records and
                             supersession chains never expire (default: none)
    MIDAS_MCP_TOKEN        = require `Authorization: Bearer <token>` on the HTTP transport — without
                             it any local process can read/write the shared store (default: off)
    MIDAS_MCP_KEY          = encrypt the store at rest with SQLCipher (`pip install
                             "midas-memory[encrypted]"`); fails closed if the extra is missing
"""
from __future__ import annotations

import os
import sys
import time
from base64 import b64encode
from collections import deque
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import cache, partial, wraps
from pathlib import Path
from threading import Event, RLock

from midas import (
    AGENT_MEMORY_INSTRUCTIONS, MEMORY_KINDS, MEMORY_PROVENANCE, MEMORY_USES, Memory,
    MemoryPolicy, StructuralImportance, __version__, policy_summary,
)
from midas.state import memory_diff as _diff_view, memory_state as _state_view
from midas.audit import audit_use as _audit_use
from midas.embeddings import HashingEmbedder, mcp_embeddings
from midas.coding import (
    is_forbidden as _is_forbidden,
    project_state as _project_state_view,
    remember_code as _remember_code_impl,
)
from midas.consent import Statement, is_injected, read_transcript, said_by_user
from midas.continuity import (
    close_loop as _close_loop_impl,
    memory_conflicts as _conflicts_view,
    open_loops as _open_loops_view,
    remember_commitment as _remember_commitment_impl,
    resume as _resume_view,
)
from midas.policy import env_int, parse_ttl_spec
from midas.project_scope import git_output, project_scope
from midas.index import count_records, scan_records
# Age-based retention (MIDAS_MCP_TTL="chat=30,note=90": kind -> days) applied on maintenance passes.
_TTL = parse_ttl_spec(os.getenv("MIDAS_MCP_TTL", ""))

# Auto-retention cap: when set, the store is kept at or below this many records by no-LLM selective
# forgetting after each write — bounded memory for long-running/enterprise deployments.
_MAX_RECORDS = env_int("MIDAS_MCP_MAX_RECORDS", 0) or None
# The relevance parameters Midas imposes on `capture` (the no-LLM "what's worth keeping" gate).
_POLICY = MemoryPolicy(min_importance=env_int("MIDAS_MCP_MIN_IMPORTANCE", 2))


@dataclass(frozen=True)
class SessionContext:
    client: str
    actor: str
    namespace: str
    origin: dict
    session_id: str = "default"
    scope_name: str | None = None
    cwd: str = ""


class _Heard:
    """What the user typed in one client and folder, as reported by its prompt hook."""

    def __init__(self) -> None:
        self.prompts: deque[Statement] = deque(maxlen=200)
        self.transcripts: deque[str] = deque(maxlen=4)

    def statements(self) -> list[Statement]:
        # The transcript also has the question a bare "yes" answered; the prompt arrives sooner.
        return [s for path in self.transcripts for s in read_transcript(path)] + list(self.prompts)


_heard: dict[tuple[str, str], _Heard] = {}


def _hearing() -> _Heard | None:
    """The user's words for this session, or None when its client has no prompt hook to report them."""
    context = _context()
    return _heard.get((context.client, os.path.realpath(context.cwd))) if context.cwd else None


def _checked_provenance(content: str, provenance: str) -> tuple[str, dict, str]:
    """An agent may claim "the user confirmed this". Where the user's messages can be read, the claim
    holds only if one of them says so. Returns (provenance, metadata, note for the agent)."""
    if provenance != "user_confirmation":
        return provenance, {}, ""
    heard = _hearing()
    if heard is None:
        return provenance, {"confirmed_by": "agent"}, ""
    if statement := said_by_user(content, heard.statements()):
        return provenance, {"confirmed_by": "user", "quote": statement.said[:300]}, ""
    return "observation", {"confirmed_by": "nobody"}, (
        "stored as an observation: no message from the user says this. If they did confirm it, use their "
        "words; otherwise ask them")


_session: ContextVar[SessionContext | None] = ContextVar("midas_session", default=None)


def session_context(config: dict) -> SessionContext:
    """Resolve the launching client's scope and code origin, independent of the worker's cwd."""
    cwd = config["cwd"]
    basename = os.path.basename(cwd)

    namespace = config["namespace"]
    scope = project_scope(cwd) if namespace == "auto" else None
    origin = {"cwd": basename} if basename else {}
    commit = git_output(cwd, "rev-parse", "--short", "HEAD")
    if commit:
        origin.update(git=commit, branch=git_output(cwd, "rev-parse", "--abbrev-ref", "HEAD"))
    client = config["client"]
    return SessionContext(
        client, config["actor"] or client, scope.namespace if scope else namespace, origin,
        config.get("session") or "default", scope.name if scope else None, cwd,
    )


@cache
def _default_session() -> SessionContext:
    return session_context({
        "cwd": os.getcwd(), "client": os.getenv("MIDAS_MCP_CLIENT", "agent"),
        "actor": os.getenv("MIDAS_MCP_ACTOR", ""), "namespace": os.getenv("MIDAS_MCP_NAMESPACE", ""),
    })


def _context() -> SessionContext:
    return _session.get() or _default_session()


def _ns(namespace: str) -> str:
    context = _context()
    if context.scope_name is not None:
        if namespace and namespace != context.namespace:
            raise ValueError("This session is scoped to its current project.")
        return context.namespace
    return namespace or context.namespace


def _in_session_scope(record) -> bool:
    context = _context()
    return context.scope_name is None or record.metadata.get("namespace") == context.namespace


def _isolated_namespace() -> str | None:
    context = _context()
    return context.namespace if context.scope_name is not None else None


def _kind(kind: str) -> str:
    """Reject a misspelt kind here: stored as is, the record would never show up in any state view."""
    if kind not in MEMORY_KINDS:
        raise ValueError(f"invalid kind '{kind}' (expected one of: {', '.join(MEMORY_KINDS)})")
    return kind


def _as_of(value: str) -> float | None:
    """A bare date means "by the end of that day"; a time without an offset is UTC."""
    if not value:
        return None
    import datetime as _dt

    moment = _dt.datetime.fromisoformat(value)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=_dt.timezone.utc)
    if len(value.strip()) <= 10:
        moment += _dt.timedelta(days=1, microseconds=-1)
    return moment.timestamp()


def _embedding_mismatch(mem: Memory) -> str | None:
    """Say so when stored vectors come from another model: semantic recall cannot see those records."""
    dimensions = getattr(mem.store, "embedding_dimensions", None)
    others = dimensions() - {mem.embedder.dim} if dimensions is not None else set()
    if not others:
        return None
    return (f"some memories were embedded with another model ({', '.join(map(str, sorted(others)))} "
            f"dimensions, current {mem.embedder.dim}) and are invisible to semantic recall; "
            "run `midas reindex`")


def _count_namespace(store, namespace: str | None) -> int:
    if namespace is None:
        return count_records(store)
    return sum(record.metadata.get("namespace") == namespace for record in scan_records(store))


def _source(session: str) -> str:
    context = _context()
    return f"mcp:{context.client}:{context.session_id if session == 'default' else session}"


def _ns_metadata(namespace: str, session: str) -> dict:
    context = _context()
    md = {"session": context.session_id if session == "default" else session}
    if ns := _ns(namespace):
        md["namespace"] = ns
    if context.scope_name is not None:
        md["project_scope_name"] = context.scope_name
    if context.origin:
        md["origin"] = context.origin
    return md


def _ns_filter(namespace: str) -> dict | None:
    ns = _ns(namespace)
    return {"namespace": ns} if ns else None


_SUPERSEDE = os.getenv("MIDAS_MCP_SUPERSEDE", "1") != "0"
_SUPERSEDE_CONVO = os.getenv("MIDAS_MCP_SUPERSEDE_CONVO", "0") == "1"
_USE_NLI = os.getenv("MIDAS_MCP_NLI", "0") == "1"
_PINNED = env_int("MIDAS_MCP_PINNED", 2)


def build_memory() -> Memory:
    """Build the shared engine with the selected local embedder and persistent store."""
    store = None
    legacy_embedder = None
    # One shared, persistent store BY DEFAULT: ~/.midas/memory.sqlite3 — so every MCP client (Claude
    # Code, Codex, Cursor…) that launches `midas-mcp` reads and writes the SAME memory, with zero config.
    # Override with MIDAS_MCP_DB=<path>, or MIDAS_MCP_DB=":memory:" for an ephemeral store.
    db = os.getenv("MIDAS_MCP_DB")
    if db is None:
        db = os.path.expanduser("~/.midas/memory.sqlite3")
    elif db == ":memory:":
        db = ""
    else:
        db = os.path.expanduser(db)
    # Opt-in sub-linear (IVF) search for very large stores — approximate (recall ~0.95 at the
    # default nprobe; BENCHMARKS §4), so exact scan stays the default. Kicks in at >= 10k records.
    ann = os.getenv("MIDAS_MCP_ANN", "0") == "1"
    if db:
        from midas.sqlite_store import SQLiteStore

        store = SQLiteStore(db, ann_threshold=10_000 if ann else None)
        if os.getenv("MIDAS_MCP_EMBEDDER", "local").lower() == "local":
            hashing = HashingEmbedder()
            # The former reranker fallback could write just hashing vectors under the default config.
            if store.has_only_embedding_dimension(hashing.dim):
                legacy_embedder = hashing
                print(f"[midas-mcp] retaining hashing for existing {hashing.dim}-dimensional memory",
                      file=sys.stderr)
        print(f"[midas-mcp] memory: {db}", file=sys.stderr)
    elif ann:
        from midas import InMemoryStore

        store = InMemoryStore(ann_threshold=10_000)
    embedder, reranker = (legacy_embedder, None) if legacy_embedder is not None else mcp_embeddings(
        widths=getattr(store, "embedding_dimensions", set)())
    nli = None
    if _USE_NLI:
        from midas.nli import LocalNLI

        nli = LocalNLI()
    memory = Memory(
        embedder=embedder, reranker=reranker, store=store,
        importance_scorer=StructuralImportance(), policy=_POLICY,  # measured-better fact-vs-question
        supersede=_SUPERSEDE or _SUPERSEDE_CONVO,
        supersede_conversational=_SUPERSEDE_CONVO,
        nli=nli,
        include_provenance=False,
        detect_standing=_PINNED > 0,  # tag durable user directives at ingest (no LLM)
    )
    if warning := _embedding_mismatch(memory):
        print(f"[midas-mcp] {warning}", file=sys.stderr)
    return memory


try:
    import anyio
    from mcp.server.fastmcp import FastMCP
    from mcp import types
    from mcp.types import ToolAnnotations
except ImportError as exc:  # pragma: no cover
    raise SystemExit('Midas MCP server needs the MCP SDK: uv pip install -e ".[mcp]"') from exc

@cache
def _memory() -> Memory:
    return build_memory()


_engine_lock = RLock()
session_opened = Event()


def _follow_reindex() -> None:
    """`midas reindex` can change the vectors under a loaded engine. An agent opened after it gets the new model."""
    if not session_opened.is_set():
        return
    session_opened.clear()
    if _memory.cache_info().currsize:
        mem = _memory()
        widths = getattr(mem.store, "embedding_dimensions", set)()
        if widths and mem.embedder.dim not in widths:
            _memory.cache_clear()


def _call_tool(func, **kwargs):
    with _engine_lock:
        _follow_reindex()
        return func(**kwargs)

# `instructions` are surfaced to the model by the MCP client on connect — this is how installing Midas
# makes an agent start remembering on its own: it injects the recall->work->capture loop + the policy.
server = FastMCP("midas-memory", instructions=AGENT_MEMORY_INSTRUCTIONS)
# Report Midas's own version in the MCP handshake (FastMCP otherwise reports the MCP SDK version).
server._mcp_server.version = __version__
server._mcp_server.website_url = "https://github.com/vornicx/Midas"
if hasattr(types, "Icon"):  # clients can show it next to the name; it travels inside, so nobody has to download it
    server._mcp_server.icons = [types.Icon(
        src="data:image/png;base64," + b64encode((Path(__file__).parent / "web/icon-64.png").read_bytes()).decode(),
        mimeType="image/png", sizes=["64x64"])]


@cache
def _tool_limiter():
    return anyio.CapacityLimiter(1)


def _tool(**options):
    """Keep the transport responsive and serialize shared model/SQLite work across sessions."""
    def decorate(func):
        @wraps(func)
        async def call(**kwargs):
            return await anyio.to_thread.run_sync(
                partial(_call_tool, func, **kwargs), limiter=_tool_limiter(),
            )

        server.tool(**options)(call)
        return func

    return decorate


def _trim_after_write() -> None:
    if _MAX_RECORDS:
        namespace = _isolated_namespace()
        mem = _memory()
        if _count_namespace(mem.store, namespace) > _MAX_RECORDS:
            mem.forget_decayed(max_records=_MAX_RECORDS, namespace=namespace)


async def capture_prompt(event: dict) -> None:
    """Offer a live, opted-in client prompt to the same engine as the MCP sessions."""
    if not isinstance(event, dict) or any(not isinstance(event.get(field), str)
            for field in ("prompt", "session_id", "cwd", "namespace", "client")):
        return
    prompt, session_id, client = event["prompt"].strip(), event["session_id"], event["client"]
    if not prompt or not session_id or client not in ("claude-code", "codex", "cursor"):
        return
    if is_injected(prompt):  # a report from a subagent or a scheduled task, not the user
        return
    heard = _heard.setdefault((client, os.path.realpath(event["cwd"])), _Heard())
    heard.prompts.append(Statement(prompt, prompt))
    transcript = event.get("transcript_path")
    if isinstance(transcript, str) and transcript and transcript not in heard.transcripts:
        heard.transcripts.append(transcript)

    def store_prompt():
        session = session_context({**event, "actor": client, "session": session_id})
        token = _session.set(session)
        try:
            mem = _memory()
            result = mem.capture(prompt, kind="chat", actor=client, source=f"hook:{client}:{session_id}",
                                 metadata=_ns_metadata("", session_id))
            if result.stored:
                _trim_after_write()
        finally:
            _session.reset(token)

    await anyio.to_thread.run_sync(partial(_call_tool, store_prompt), limiter=_tool_limiter())


@_tool(
    title="Remember",
    annotations=ToolAnnotations(title="Remember", readOnlyHint=False, destructiveHint=False),
)
def remember(
    content: str,
    kind: str = "note",
    importance: int = 0,
    session: str = "default",
    provenance: str = "observation",
    actor: str = "",
    namespace: str = "",
    supersedes: str = "",
) -> str:
    """Store a memory for later recall.

    content: text to remember (a fact, decision, preference, or conversation turn).
    kind: note | chat | fact | preference | constraint | mission | commitment.
    importance: 1-5 (higher is weighted up in recall and protected from forgetting). 0 = auto-derive
        from content (no LLM) — concrete facts score higher than chit-chat.
    session: conversation/thread id used to group related memories.
    provenance: planning | action | observation | user_confirmation. Use user_confirmation only when
        the user explicitly confirmed the content, in their own words; external actions may rely only on
        that provenance. With the prompt hook installed it is checked against what the user typed.
    actor: agent/process that produced the memory (default: MIDAS_MCP_ACTOR).
    namespace: scope tag (e.g. a project or user id); defaults to MIDAS_MCP_NAMESPACE.
    supersedes: id of the memory this one replaces. Clear updates ("X is now Y") are detected without
        it; use it when the new wording differs, or to lift a forbidden-action rule. Replacing a
        user-confirmed memory needs provenance="user_confirmation".
    """
    imp = int(importance) or None  # 0 -> derive importance from content
    provenance, evidence, note = _checked_provenance(content, provenance)
    rec = _memory().remember(
        content,
        kind=_kind(kind),
        importance=imp,
        source=_source(session),
        provenance=provenance,
        actor=actor or _context().actor,
        metadata=_ns_metadata(namespace, session) | evidence,
        supersedes=supersedes or None,
    )
    _trim_after_write()
    return f"remembered ({rec.id})" + (f" — {note}" if note else "")


@_tool(
    title="Capture turn",
    annotations=ToolAnnotations(title="Capture turn", readOnlyHint=False, destructiveHint=False),
)
def capture(
    content: str,
    kind: str = "chat",
    session: str = "default",
    provenance: str = "observation",
    actor: str = "",
    namespace: str = "",
) -> dict:
    """Offer a turn to memory; Midas decides whether to keep it (no LLM).

    Forward anything that might be durable — a fact, decision, preference, constraint, or correction.
    Midas scores its importance and keeps it only if it clears the relevance policy and isn't a
    duplicate, so you can capture freely without polluting memory. Returns whether it was stored and
    why (so you learn the bar). This is the workhorse for hands-off, automatic remembering.
    kind: note | chat | fact | preference | constraint | mission.
    provenance: planning | action | observation | user_confirmation.
    """
    provenance, evidence, note = _checked_provenance(content, provenance)
    result = _memory().capture(
        content,
        kind=_kind(kind),
        source=_source(session),
        provenance=provenance,
        actor=actor or _context().actor,
        metadata=_ns_metadata(namespace, session) | evidence,
    )
    if result.stored:
        _trim_after_write()
    return {
        "stored": result.stored,
        "reason": f"{result.reason}; {note}" if note else result.reason,
        "importance": result.importance,
        "id": result.record.id if result.record else None,
        "provenance": result.record.provenance if result.record else None,
        "actor": result.record.actor if result.record else None,
    }


@_tool(
    title="Remember code memory",
    annotations=ToolAnnotations(title="Remember code memory", readOnlyHint=False, destructiveHint=False),
)
def remember_code(
    content: str,
    code_kind: str,
    project: str,
    provenance: str = "",
    importance: int = 0,
    session: str = "default",
    namespace: str = "",
) -> dict:
    """Capture a CODE memory tagged by category + project, for the coding-agent views. code_kind: one of
    architecture_decision | dependency_choice | convention | bug_fixed | recurring_failure |
    forbidden_action | command_worked | command_failed. Use forbidden_action for rules the agent must not
    violate (they gate `check_forbidden_action`); afterwards `project_state` shows the live state by
    category. No LLM. Set provenance="user_confirmation" only when the user explicitly confirmed it.
    """
    evidence, note = {}, ""
    if code_kind != "forbidden_action":  # a rule only restricts, so it needs no proof to be kept
        provenance, evidence, note = _checked_provenance(content, provenance)
    rec = _remember_code_impl(
        _memory(), content, code_kind, project=project,
        provenance=(provenance or None), importance=(int(importance) or None),
        actor=_context().actor, source=_source(session),
        metadata=_ns_metadata(namespace, session) | evidence,
    )
    _trim_after_write()
    return _serialize_record(rec) | ({"note": note} if note else {})


def _round_score(value: float) -> float:
    return round(float(value), 3)


def _serialize_record(record) -> dict:
    """Human-auditable memory evidence. Deliberately omits the embedding."""
    return {
        "id": record.id,
        "kind": record.kind,
        "importance": record.importance,
        "provenance": record.provenance,
        "actor": record.actor,
        "source": record.source,
        "metadata": record.metadata,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "superseded_by": record.superseded_by,
        "content": record.content,
    }


def _serialize_recall_hit(hit, *, explain: bool = True) -> dict:
    """Structured, source-traceable recall evidence for MCP clients.

    Keep this separate from `build_context`: agents need compact prompt context by default, while audit
    workflows need the deterministic retrieval signals that explain why a record surfaced.
    """
    record = hit.record
    item = {
        **_serialize_record(record),
        "score": _round_score(hit.score),
    }
    if explain:
        item["explanation"] = {
            "score": _round_score(hit.score),
            "relevance": _round_score(hit.relevance),
            "importance_norm": _round_score(hit.importance_norm),
            "recency": _round_score(hit.recency),
            "formula": "score = relevance + 0.3*importance_norm + 0.2*recency",
        }
        # Keep the raw components at the top level too so simple clients can filter/sort without digging.
        item.update(
            {
                "relevance": _round_score(hit.relevance),
                "importance_norm": _round_score(hit.importance_norm),
                "recency": _round_score(hit.recency),
            }
        )
    return item


@_tool(
    title="Recall",
    annotations=ToolAnnotations(title="Recall", readOnlyHint=True, openWorldHint=False),
)
def recall(
    query: str,
    limit: int = 5,
    kind: str | None = None,
    min_importance: int = 0,
    min_relevance: float = 0.0,
    hybrid: bool = False,
    fusion: str = "rrf",
    pool: int = 0,
    explain: bool = True,
    namespace: str = "",
    as_of: str = "",
) -> list[dict]:
    """Retrieve relevant memories with deterministic, source-traceable evidence.

    Returns exact stored text plus provenance/source/timestamps and, by default, score components
    (relevance, importance_norm, recency). No LLM rewrites or rationales are generated.
    Set hybrid=true to fuse BM25 lexical matching with semantic recall — useful when the query is
    an exact identifier (an error code, a function name) rather than a paraphrase.
    as_of: ISO date (YYYY-MM-DD, through the end of that day) for a HISTORICAL query — "what did
    memory say on that date": later records are excluded and revised beliefs resolve to the version valid then.
    """
    return [
        _serialize_recall_hit(h, explain=bool(explain))
        for h in _memory().recall(
            query,
            limit=int(limit),
            kind=_kind(kind) if kind else None,
            min_importance=int(min_importance) or None,
            min_relevance=float(min_relevance) or None,
            hybrid=bool(hybrid),
            fusion=fusion,
            pool=int(pool) or None,
            metadata_filter=_ns_filter(namespace),
            as_of=_as_of(as_of),
        )
    ]


@_tool(
    title="Inspect memory",
    annotations=ToolAnnotations(title="Inspect memory", readOnlyHint=True, openWorldHint=False),
)
def inspect_memory(memory_id: str) -> dict:
    """Inspect one stored memory by id without search, mutation, or embedding exposure."""
    record = _memory().store.get(memory_id)
    if record is None or not _in_session_scope(record):
        return {"found": False, "id": memory_id}
    return {"found": True, **_serialize_record(record)}


@_tool(
    title="Build context",
    annotations=ToolAnnotations(title="Build context", readOnlyHint=True, openWorldHint=False),
)
def build_context(
    query: str,
    token_budget: int = 512,
    limit: int = 6,
    hybrid: bool = False,
    namespace: str = "",
) -> str:
    """Assemble a budgeted, prompt-ready context block for a query.

    Highest-value memories first, with same-session neighbours pulled in, trimmed to token_budget.
    Drop the returned string straight into an LLM prompt. It uses lean memory lines by default;
    call `recall` or `inspect_memory` when you need full provenance/source evidence. Each line is dated
    and the header anchors today's date so the reader can resolve relative time. Standing user
    directives ("from now on…", "always…") are pinned in regardless of query relevance.
    """
    return _memory().assemble(
        query,
        token_budget=int(token_budget),
        limit=int(limit),
        window=1,
        thread_key="session",
        hybrid=bool(hybrid),
        metadata_filter=_ns_filter(namespace),
        pinned_limit=_PINNED,
        # The "Today is ..." anchor + per-memory relative ages — the LLM-free temporal grounding
        # that lifted temporal recall@k 0.86 -> 0.95 in the eval; identical recency scoring.
        now=time.time(),
    )


@_tool(
    title="Memory state",
    annotations=ToolAnnotations(title="Memory state", readOnlyHint=True, openWorldHint=False),
)
def memory_state(namespace: str = "", kinds: str = "", limit: int = 50) -> dict:
    """The CURRENT durable state of a project/scope: the live (non-superseded) decisions, constraints,
    facts, and preferences, newest first. Use this to ONBOARD into a project or before planning — when
    a broad 'what's the current state?' has no single matching turn, so `recall` under-retrieves. Not a
    similarity search and no LLM. kinds: optional comma list (constraint,fact,preference,mission) to
    narrow; empty = all durable kinds.
    """
    kind_tuple = tuple(k.strip() for k in kinds.split(",") if k.strip())
    extra = {"kinds": kind_tuple} if kind_tuple else {}
    records = _state_view(_memory(), scope=_ns_filter(namespace), limit=int(limit),
                          embeddings=False, **extra)
    return {"count": len(records), "state": [_serialize_record(r) for r in records]}


@_tool(
    title="Memory diff",
    annotations=ToolAnnotations(title="Memory diff", readOnlyHint=True, openWorldHint=False),
)
def memory_diff(hours: float = 24.0, namespace: str = "") -> dict:
    """What CHANGED in memory in the last `hours`: beliefs newly added, and beliefs revised (old -> new).
    The 'what's new since our last session' view for resuming long-horizon work without re-reading
    everything. Deterministic, no LLM.
    """
    since = time.time() - float(hours) * 3600.0
    diff = _diff_view(_memory(), since, scope=_ns_filter(namespace), embeddings=False)
    return {
        "since_hours": float(hours),
        "added": [_serialize_record(r) for r in diff.added],
        "revised": [
            {"old": _serialize_record(o), "new": _serialize_record(n)} for o, n in diff.revised
        ],
    }


@_tool(
    title="Resume session",
    annotations=ToolAnnotations(title="Resume session", readOnlyHint=True, openWorldHint=False),
)
def resume(project: str = "", namespace: str = "", hours: float = 168.0,
           token_budget: int = 900) -> dict:
    """START OF SESSION: everything needed to pick up where the last session left off, in ONE call —
    pinned standing directives, live forbidden rules, what changed in the last `hours` (default: a
    week), the current durable state, open commitments, and unresolved memory conflicts. `context` is
    prompt-ready and token-budgeted; use it silently, then work. Complements `build_context` (which
    needs a query): resume is the query-less session start. Deterministic, no LLM.
    """
    pack = _resume_view(
        _memory(), scope=_ns_filter(namespace), project=project or None, embeddings=False,
        since=time.time() - float(hours) * 3600.0, token_budget=int(token_budget),
    )
    return {
        "context": pack["context"],
        "truncated": pack["truncated"],
        "counts": {k: len(pack[k]) for k in
                   ("pinned", "forbidden", "state", "added", "revised", "open_loops", "conflicts")},
        "open_loops": [_serialize_record(r) for r in pack["open_loops"]],
        "conflicts": [
            {"signal": c.signal, "similarity": _round_score(c.similarity),
             "a": _serialize_record(c.a), "b": _serialize_record(c.b)}
            for c in pack["conflicts"]
        ],
    }


@_tool(
    title="Memory conflicts",
    annotations=ToolAnnotations(title="Memory conflicts", readOnlyHint=True, openWorldHint=False),
)
def memory_conflicts(namespace: str = "", limit: int = 10) -> dict:
    """Live beliefs that CONTRADICT each other with neither superseding the other — the multi-agent
    failure mode where two clients wrote opposite facts into the shared memory and both stayed live.
    Returns ranked candidate pairs (NLI-scored when the local NLI model is enabled, else a same-slot
    heuristic: numbers disagree / one side negates). Midas never resolves these silently: verify with
    the user, then `forget` the wrong one or capture the corrected value (which supersedes). No LLM.
    """
    found = _conflicts_view(_memory(), scope=_ns_filter(namespace), limit=int(limit))
    return {
        "count": len(found),
        "conflicts": [
            {"signal": c.signal, "similarity": _round_score(c.similarity),
             "strength": _round_score(c.strength),
             "a": _serialize_record(c.a), "b": _serialize_record(c.b)}
            for c in found
        ],
    }


@_tool(
    title="Open loops",
    annotations=ToolAnnotations(title="Open loops", readOnlyHint=True, openWorldHint=False),
)
def open_loops(project: str = "", namespace: str = "", limit: int = 20) -> dict:
    """Unresolved commitments — work someone said WOULD be done and never closed — oldest (most
    overdue) first. Continuity is not only facts: check this when resuming so promised work isn't
    silently dropped. Record one with `remember_commitment`; close it with `close_loop`.
    """
    scope = _ns_filter(namespace) or {}
    if project:
        scope["project"] = project
    records = _open_loops_view(_memory(), scope=scope or None, limit=int(limit), embeddings=False)
    return {"count": len(records), "open_loops": [_serialize_record(r) for r in records]}


@_tool(
    title="Remember commitment",
    annotations=ToolAnnotations(title="Remember commitment", readOnlyHint=False,
                                destructiveHint=False),
)
def remember_commitment(content: str, project: str = "", due: str = "", session: str = "default",
                        namespace: str = "") -> str:
    """Record a commitment (an OPEN LOOP): work you or the user said WILL be done — a promised fix,
    a follow-up, a migration to finish. It stays visible in `open_loops`/`resume` until closed with
    `close_loop`, so promises survive across sessions. due: optional free-text deadline.
    """
    rec = _remember_commitment_impl(
        _memory(), content, project=project or None, due=due or None, actor=_context().actor,
        source=_source(session), metadata=_ns_metadata(namespace, session),
    )
    return f"commitment recorded ({rec.id}) — close it with close_loop when done"


@_tool(
    title="Close loop",
    annotations=ToolAnnotations(title="Close loop", readOnlyHint=False, destructiveHint=False),
)
def close_loop(loop_id: str, resolution: str) -> str:
    """Close an open commitment: records the resolution and supersedes the open loop with it, so
    `open_loops` stops returning it while the promise -> resolution history stays auditable. Get
    `loop_id` from `open_loops` (the record id).
    """
    try:
        if _isolated_namespace() is not None:
            record = _memory().store.get(loop_id)
            if record is None or not _in_session_scope(record):
                return f"no open commitment with id '{loop_id}'"
        rec = _close_loop_impl(_memory(), loop_id, resolution, actor=_context().actor)
    except ValueError as exc:
        return str(exc)
    return f"loop closed ({loop_id} -> {rec.id})"


@_tool(
    title="Project state",
    annotations=ToolAnnotations(title="Project state", readOnlyHint=True, openWorldHint=False),
)
def project_state(project: str, limit: int = 200) -> dict:
    """The current code-state of a project for a coding agent, grouped by code_kind
    (architecture_decision, bug_fixed, convention, forbidden_action, dependency_choice, ...). Live
    (non-superseded) memories only — call this to ONBOARD into a project, or to see what is decided and
    what is forbidden before acting. Deterministic, no LLM. Capture code memories with the SDK's
    `midas.coding.remember_*` helpers (they tag `code_kind` + `project`).
    """
    grouped = _project_state_view(_memory(), project, limit=int(limit), namespace=_isolated_namespace())
    return {
        "project": project,
        "counts": {k: len(recs) for k, recs in grouped.items()},
        "state": {k: [_serialize_record(r) for r in recs] for k, recs in grouped.items()},
    }


@_tool(
    title="Check forbidden action",
    annotations=ToolAnnotations(title="Check forbidden action", readOnlyHint=True, openWorldHint=False),
)
def check_forbidden_action(action: str, project: str) -> dict:
    """Before a code action, check it against the project's live `forbidden_action` rules. Two tiers, by
    confidence (deterministic, no LLM; superseded/retired rules ignored):
      - `forbidden` (HIGH confidence, lexical match) → do NOT do it; refuse and cite `rules`.
      - `possibly_forbidden` (ADVISORY, semantic/paraphrase match) → ASK the user before proceeding; the
        semantic signal is noisy (~31% false positives, `eval.forbidden_eval`), so it warns, not blocks.
    `rules_checked` counts the live rules for this project: 0 means none are recorded, not that the
    action is safe. Separate from the provenance/currency gate (`check_memory_use`).
    """
    namespace = _isolated_namespace()
    lexical = _is_forbidden(_memory(), action, project, use_embeddings=False, namespace=namespace)
    matched = _is_forbidden(_memory(), action, project, namespace=namespace)
    lex_ids = {r.id for r in lexical}
    semantic_only = [r for r in matched if r.id not in lex_ids]
    return {
        "action": action,
        "project": project,
        "rules_checked": len(_project_state_view(
            _memory(), project, namespace=namespace, limit=sys.maxsize).get("forbidden_action", [])),
        "forbidden": bool(lexical),
        "rules": [_serialize_record(r) for r in lexical],
        "possibly_forbidden": bool(semantic_only),
        "candidate_rules": [_serialize_record(r) for r in semantic_only],
    }


@_tool(
    title="Audit memory use",
    annotations=ToolAnnotations(title="Audit memory use", readOnlyHint=True, openWorldHint=False),
)
def audit_use(query: str, intended_use: str = "external_action", namespace: str = "") -> dict:
    """The compliance audit artifact for a memory-justified use: the guard decision + the full provenance
    and belief-revision history of every supporting memory + an attributability score (fraction of evidence
    with both a source and an actor). Hand this to an auditor to prove WHY an action is or isn't justified.
    Source-traceable, deterministic, no LLM.
    """
    return _audit_use(_memory(), query, intended_use, metadata_filter=_ns_filter(namespace))


@_tool(
    title="Memory policy",
    annotations=ToolAnnotations(title="Memory policy", readOnlyHint=True, openWorldHint=False),
)
def memory_policy() -> dict:
    """Return the exact MCP-injected memory policy text and guard parameters."""
    return {
        "instructions": AGENT_MEMORY_INSTRUCTIONS,
        "relevance_policy": policy_summary(_POLICY),
        "provenance": list(MEMORY_PROVENANCE),
        "guard_uses": list(MEMORY_USES),
    }


@_tool(
    title="Check memory use",
    annotations=ToolAnnotations(title="Check memory use", readOnlyHint=True, openWorldHint=False),
)
def check_memory_use(
    query: str,
    intended_use: str = "planning",
    limit: int = 5,
    acting_agent: str = "",
    namespace: str = "",
) -> dict:
    """Decide whether recalled memory may justify the intended use.

    intended_use: planning | answer | external_action | destructive_action.
    External/destructive actions require a user_confirmation that mentions the whole action, so phrase
    `query` as the exact action ("drop the staging database"). If it is not allowed, ask the user first;
    `reason` names what no confirmation covers.
    """
    decision = _memory().guard_reliance(
        query,
        intended_use=intended_use,
        acting_agent=acting_agent or _context().actor,
        limit=int(limit),
        metadata_filter=_ns_filter(namespace),
        require_verified=_hearing() is not None,
    )
    return asdict(decision)


@_tool(
    title="Forget memory",
    annotations=ToolAnnotations(title="Forget memory", readOnlyHint=False, destructiveHint=True),
)
def forget(memory_id: str) -> str:
    """Delete a single memory by id (ids come from `recall`). Supersession chains through the
    deleted record are relinked, so belief-revision history stays walkable."""
    if _isolated_namespace() is not None:
        record = _memory().store.get(memory_id)
        if record is None or not _in_session_scope(record):
            return f"no memory with id {memory_id}"
    return "forgotten" if _memory().forget(memory_id) else f"no memory with id {memory_id}"


@_tool(
    title="Forget matching",
    annotations=ToolAnnotations(title="Forget matching", readOnlyHint=False, destructiveHint=True),
)
def forget_matching(
    query: str,
    min_relevance: float = 0.5,
    limit: int = 20,
    dry_run: bool = True,
    namespace: str = "",
) -> dict:
    """Topic-level erasure ("forget what you know about X") with a reviewable audit.

    Matches memories at relevance >= min_relevance that mention the topic. `related` lists others close in
    meaning that do not: they are never deleted here; show them, and use `forget` by id if they apply. By default this is a DRY RUN: it returns what
    *would* be deleted so you (or the user) can review; call again with dry_run=false to delete.
    Deletion bypasses durability protections — an explicit erasure request outranks retention —
    and returns the full list of removed memories as the audit trail.
    """
    scope = dict(min_relevance=float(min_relevance), limit=int(limit), metadata_filter=_ns_filter(namespace))
    matched = _memory().forget_matching(query, dry_run=bool(dry_run), **scope)
    related = _memory().related_to_topic(query, **scope)
    return {
        "dry_run": bool(dry_run),
        "matched": len(matched),
        "records": [_serialize_record(r) for r in matched],  # the erasure audit trail
        "related": [{"id": r.id, "content": r.content} for r in related],
        "note": "dry run — nothing deleted; repeat with dry_run=false to erase"
        if dry_run
        else "deleted",
    }


@_tool(
    title="Forget all",
    annotations=ToolAnnotations(title="Forget all", readOnlyHint=False, destructiveHint=True),
)
def forget_all() -> str:
    """Clear this session's project or namespace, or the whole store when it has neither."""
    store = _memory().store
    if namespace := _context().namespace:
        clear = getattr(store, "clear_namespace", None)
        if clear is not None:
            return f"cleared {clear(namespace)} memories"
        ids = [r.id for r in scan_records(store) if r.metadata.get("namespace") == namespace]
        return f"cleared {sum(store.delete(rid) for rid in ids)} memories"
    n = count_records(store)
    store.clear()
    return f"cleared {n} memories"


@_tool(
    title="Maintain memory",
    annotations=ToolAnnotations(title="Maintain memory", readOnlyHint=False, destructiveHint=True),
)
def maintain(consolidate_threshold: float = 0.0, max_records: int = 0, min_value: float = 0.0,
             ttl: str = "") -> dict:
    """Run a no-LLM memory-maintenance pass and return the deletion audit.

    Bounds storage and keeps recall clean without sending anything to an LLM — the enterprise
    retention / "right to be forgotten" lever, with a full audit of exactly what was removed:
      - consolidate_threshold: if > 0, dedup near-duplicate restatements at this cosine (e.g. 0.95).
      - max_records: if > 0, forget the lowest-value tail until at most this many remain.
      - min_value: if > 0, forget every (non-durable, unprotected) memory scoring below this value.
      - ttl: age-based retention, "kind=days" comma list (e.g. "chat=30,note=90"); empty uses the
        server's MIDAS_MCP_TTL. User-confirmed/standing records and supersession chains never expire.
    Durable memories (facts/preferences/constraints, high importance) and supersession chains are
    never dropped. Returns counts and the ids removed (auditable).
    """
    namespace = _isolated_namespace()
    before = _count_namespace(_memory().store, namespace)
    ttl_map = parse_ttl_spec(ttl) if ttl else _TTL
    expired = _memory().forget_expired(ttl_map, namespace=namespace) if ttl_map else []
    consolidated = (
        _memory().consolidate(similarity_threshold=float(consolidate_threshold), namespace=namespace)
        if consolidate_threshold and consolidate_threshold > 0
        else []
    )
    forgotten = (
        _memory().forget_decayed(
            max_records=int(max_records) or None,
            min_value=float(min_value) or None,
            namespace=namespace,
        )
        if (max_records or min_value)
        else []
    )
    return {
        "before": before,
        "remaining": _count_namespace(_memory().store, namespace),
        "expired": len(expired),
        "consolidated": len(consolidated),
        "forgotten": len(forgotten),
        "removed_ids": expired + consolidated + forgotten,  # the deletion audit trail
    }


@_tool(
    title="Memory stats",
    annotations=ToolAnnotations(title="Memory stats", readOnlyHint=True, openWorldHint=False),
)
def stats(namespace: str = "") -> dict:
    """Memory stats: total count, breakdown by kind, namespace, and the temporal-tier distribution.

    tiers: short (<= 1 day) / medium (<= 1 week) / long (older) — the short/medium/multi-day horizons.
    Pass namespace to scope the counts to one project/agent scope.
    """
    ns = _ns(namespace)
    by_kind: dict[str, int] = {}
    by_provenance: dict[str, int] = {p: 0 for p in MEMORY_PROVENANCE}
    by_tier: dict[str, int] = {"short": 0, "medium": 0, "long": 0}
    by_namespace: dict[str, int] = {}
    isolated = _isolated_namespace()
    for record in scan_records(_memory().store):
        rec_ns = record.metadata.get("namespace") or "(none)"
        if isolated is not None and rec_ns != isolated:
            continue
        by_namespace[rec_ns] = by_namespace.get(rec_ns, 0) + 1
        if ns and record.metadata.get("namespace") != ns:
            continue
        by_kind[record.kind] = by_kind.get(record.kind, 0) + 1
        by_provenance[record.provenance] = by_provenance.get(record.provenance, 0) + 1
        by_tier[_memory().tier(record)] += 1
    from midas_mcp.updates import check_updates

    update = check_updates(cached_only=True)
    return {
        "total": sum(by_kind.values()),
        "namespace": ns or None,
        "by_kind": by_kind,
        "by_provenance": by_provenance,
        "by_tier": by_tier,
        "by_namespace": by_namespace,
        "guard_uses": list(MEMORY_USES),
        **({"update": update} if update["status"] == "available" else {}),
        **({"warning": warning} if (warning := _embedding_mismatch(_memory())) else {}),
    }


@server.prompt()
def memory_session(goal: str = "") -> str:
    """A drop-in prompt that switches an agent into Midas auto-memory mode for a session.

    Clients that don't surface server `instructions` automatically can pin this as a system prompt.
    """
    g = f' for this goal: "{goal.strip()}"' if goal.strip() else ""
    return (
        AGENT_MEMORY_INSTRUCTIONS
        + f"\n\nStart now{g}: call `build_context` with the goal to load relevant memory, then proceed — "
        "calling `capture` as durable facts, decisions, preferences, constraints, or corrections come up.\n"
        f"Relevance policy in effect: {policy_summary(_POLICY)}."
    )


@server.prompt()
def distill(session: str = "default") -> str:
    """Drive a no-Midas-LLM distillation pass: YOUR model turns the recent conversation into compact,
    self-contained memories.

    This is the architecturally-honest version of the frontier's LLM-at-ingest memory (Mem0/Letta/
    LIGHT): the gains in those systems come from distilling raw turns into high-signal facts — but
    they pay a separate LLM per session. Here the model you're ALREADY running does it, and Midas
    stays no-LLM and $0. A distilled fact ("X's deploy target is staging, as of 2026-06") retrieves
    far better than the conversational fragment it came from.
    """
    return (
        "Distill the durable knowledge from this session into memory, using your own reasoning "
        "(no extra tool/model needed):\n"
        "1) Identify the facts, decisions, preferences, constraints, and corrections worth keeping.\n"
        "2) For each, write ONE compact, self-contained sentence — name the entities, the value, and "
        "when it holds — so it answers on its own without the surrounding chat.\n"
        f"3) Store each with `capture` (session=\"{session}\", kind=fact|preference|constraint|note, "
        "provenance=user_confirmation only if the user explicitly confirmed it). Midas dedups and "
        "scores; restating an existing memory just reinforces it, so err on the side of capturing.\n"
        "4) Do NOT dump raw turns — distillation is the point."
    )


def _run_maintenance_pass() -> dict:
    """One no-LLM upkeep pass: expire per-kind TTLs, collapse near-duplicate restatements, and
    re-bound the store.

    This is the sleep-time idea (reorganise memory while the agent is idle) at Midas prices:
    extractive consolidation + value-ranked forgetting, $0, nothing leaves the box — versus
    LLM-agent rewrites of memory in systems like Letta's sleep-time agents."""
    expired = _memory().forget_expired(_TTL) if _TTL else []
    consolidated = _memory().consolidate(similarity_threshold=0.95)
    forgotten = _memory().forget_decayed(max_records=_MAX_RECORDS) if _MAX_RECORDS else []
    return {"expired": len(expired), "consolidated": len(consolidated), "forgotten": len(forgotten)}


def _auto_maintain_loop(interval_seconds: float) -> None:
    import time as _time

    while True:
        _time.sleep(interval_seconds)
        try:
            result = _call_tool(_run_maintenance_pass)
            if any(result.values()):
                print(f"[midas-mcp] auto-maintain: {result}", file=sys.stderr)
        except Exception as exc:  # never let upkeep kill the server
            print(f"[midas-mcp] auto-maintain error: {exc}", file=sys.stderr)


class _BearerAuth:
    """Minimal ASGI middleware: reject any HTTP request that doesn't carry `Authorization: Bearer
    <MIDAS_MCP_TOKEN>`. The HTTP transport turns one process into a shared memory endpoint — without
    this, ANY local process (or anyone on the interface you bind) could read and write the whole store.
    Constant-time comparison; stdio transport is unaffected."""

    def __init__(self, app, token: str) -> None:
        self.app, self._expected = app, f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            import hmac

            sent = next((v for k, v in scope.get("headers") or [] if k == b"authorization"), b"")
            if not hmac.compare_digest(sent, self._expected):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"text/plain"),
                                        (b"www-authenticate", b"Bearer")]})
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await self.app(scope, receive, send)


def _start_maintenance() -> None:
    interval_min = env_int("MIDAS_MCP_AUTO_MAINTAIN", 0)
    if interval_min > 0:
        import threading

        threading.Thread(
            target=_auto_maintain_loop, args=(interval_min * 60.0,), daemon=True
        ).start()
        print(f"[midas-mcp] auto-maintain every {interval_min} min (no LLM)", file=sys.stderr)


def run_server(transport: str = "stdio", host: str = "127.0.0.1", port: int = 7077) -> None:
    """Run the MCP server. transport='stdio' for standalone operation or 'http' for an explicit endpoint.
    The default `midas-mcp` command connects to the shared local worker.
    Set MIDAS_MCP_TOKEN (or `midas serve --token`) to require a bearer token on the HTTP transport."""
    _start_maintenance()
    if transport in ("http", "streamable-http"):
        server.settings.host = host
        server.settings.port = port
        print(f"[midas-mcp] MCP URL -> http://{host}:{port}/mcp  (Ctrl-C to stop)", file=sys.stderr)
        token = os.getenv("MIDAS_MCP_TOKEN", "")
        if token:
            import uvicorn

            print("[midas-mcp] bearer-token auth enabled (MIDAS_MCP_TOKEN)", file=sys.stderr)
            uvicorn.run(_BearerAuth(server.streamable_http_app(), token), host=host, port=port)
        else:
            server.run(transport="streamable-http")
    else:
        server.run()


def main() -> None:
    from midas_mcp import main as relay

    relay()


if __name__ == "__main__":
    main()
