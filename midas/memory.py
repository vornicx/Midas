"""Midas v0 — semantic agentic memory.

`recall()` ranks candidates by relevance x importance x recency. Relevance is semantic
cosine, or — when a `reranker` (cross-encoder) is configured — its sharper score. A
`min_relevance` floor enforces **parsimony**: low-value memories are dropped rather than
padded into the budget (padding hurts — the eval's budget sweep showed more context can
lower answer quality via distraction). `build_context()` optionally expands each hit with
its same-thread neighbours (`window`) and packs the highest-value memories into a budgeted,
prompt-ready block (critical context first, so it sits at the top of a prompt, not buried).

Supersession (belief revision) takes two steps:
1. Semantic similarity finds related memories (a change cue such as "now" or "has taken over"
   lowers the bar, since real updates are often paraphrased).
2. `textmatch.revises` then requires that the new memory gives a new value for the same thing.
   Similarity alone would let one fact retire another that is merely about a related subject.
"""
from __future__ import annotations

import datetime as _dt
import math
import re
import time
import uuid
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol, runtime_checkable

from .embeddings import Embedder, HashingEmbedder, cosine, embed_query, model_for
from .importance import ContentImportance
from .index import scan_records
from .policy import DEFAULT_POLICY, MemoryPolicy
from .store import InMemoryStore
from .textmatch import mentions, restates, revises
from .types import MEMORY_PROVENANCE, MemoryKind, MemoryProvenance, MemoryRecord, RecallHit

RECENCY_HALF_LIFE_DAYS = 30.0
# How much a cross-encoder point moves a hit against its cosine similarity. Measured on LoCoMo, two
# embedders, dev and held-out (BENCHMARKS, "Ranking"): anything from 0.02 to 0.05 works alike.
_RERANK_WEIGHT = 0.03
_RERANK_RANGE = 11.0  # the logits of the shipped model span about -11…11
DEFAULT_RECALL_LIMIT = 6
# Acting in the world needs STRONG evidence, not just a retrieved one: a memory must be at least this
# relevant to authorize an external/destructive action via the Guard. This is only a prefilter: it
# separates topics on the hashing embedder, but bge scores unrelated sentences at 0.4-0.6. What stops an
# approval for a *different* action is `textmatch.uncovered_terms`, applied by `decide_memory_use`.
GUARD_ACTION_MIN_RELEVANCE = 0.25


def _strength(similarity: float, logit: float) -> float:
    """Similarity and the cross-encoder's score on one 0-1 scale that does not saturate."""
    logit = max(-_RERANK_RANGE, min(_RERANK_RANGE, logit)) + _RERANK_RANGE
    return (similarity + _RERANK_WEIGHT * logit) / (1 + 2 * _RERANK_WEIGHT * _RERANK_RANGE)


def _confidence(best: RecallHit) -> float:
    """How likely it is that memory holds an answer at all, from the best hit."""
    return min(1.0, max(0.0, (best.relevance + 0.3 * best.importance_norm + 0.2 * best.recency) / 1.5))


def _default_embedder(store: object = None) -> Embedder:
    """The best available embedder for a bare `Memory()`: LocalEmbedder (real semantic quality) when
    fastembed is installed, else the offline HashingEmbedder. So `pip install "midas-memory[local]"`
    upgrades recall with zero code change. Override with MIDAS_EMBEDDER=hashing|local (default auto)."""
    import os

    if os.getenv("MIDAS_EMBEDDER", "auto").lower() != "hashing":
        try:
            from .embeddings import LocalEmbedder

            return LocalEmbedder(model_for("local", getattr(store, "embedding_dimensions", set)()))
        except Exception as exc:
            if os.getenv("MIDAS_EMBEDDER", "").lower() == "local":
                raise  # explicitly asked for local but it's unavailable
            if not isinstance(exc, ImportError):  # installed, but the model could not be loaded
                warnings.warn(f"Midas is using the lexical hashing embedder: the local model failed ({exc}). "
                              "Set MIDAS_EMBEDDER=hashing to choose it.", RuntimeWarning, stacklevel=3)
    return HashingEmbedder()

# Temporal horizons for tiering (short -> medium -> long). Recency-based and orthogonal to
# durability: a memory's *tier* is how recent it is; whether it survives forgetting also depends on
# its kind/importance (the durable semantic tier is kept regardless of age). These thresholds name
# the "short / medium / multi-day" horizons; they are reporting/policy knobs, not magic numbers.
SHORT_TERM_DAYS = 1.0    # <= 1 day  : short-term, recent raw turns
MEDIUM_TERM_DAYS = 7.0   # <= 1 week : medium-term; older than this is long-term / multi-day
# Durable kinds = the semantic/identity tier (distilled facts, standing preferences, hard
# constraints). Never decayed away by forgetting — they are the point of long-horizon memory.
DURABLE_KINDS: tuple[MemoryKind, ...] = ("fact", "preference", "constraint")

# Patterns that indicate a belief update/change (case-insensitive)
_UPDATE_PATTERNS = [
    # Direct updates
    r"\bactually\b",
    r"\binstead\b",
    r"\bnow\b",
    r"\bcurrently\b",
    r"\bupdated\b",
    r"\bchanged\b",
    r"\bchange\b",
    r"\bnew\b",
    r"\breplaced\b",
    r"\breplace\b",
    # Leadership/ownership changes
    r"\btaken over\b",
    r"\btake over\b",
    r"\bhanded over\b",
    r"\bhand over\b",
    r"\bsigned off\b",
    r"\bresigned\b",
    r"\bstepped down\b",
    r"\bstepped up\b",
    # Time/date changes
    r"\bpostponed\b",
    r"\bdelayed\b",
    r"\bmoved to\b",
    r"\bmoved from\b",
    r"\brescheduled\b",
    r"\bcancelled\b",
    # Negations that indicate change
    r"\bno longer\b",
    r"\bnot anymore\b",
    r"\bnever\b",
    r"\bwas\b.*\bbut now\b",
    # Spanish
    r"\bahora\b",
    r"\bya no\b",
    r"\ben realidad\b",
    r"\bactualmente\b",
    r"\bnuev[oa]s?\b",
    r"\bactualiza(?:do|da|ci[oó]n)\b",
    r"\b(?:ha|han|hemos) (?:cambiado|movido|mudado|pasado|migrado|sustituido|reemplazado|aplazado|retrasado)\b",
    r"\ben (?:vez|lugar) de\b",
]


# Compile patterns for efficiency
_UPDATE_RE = re.compile("|".join(_UPDATE_PATTERNS), re.IGNORECASE)

# STRICT revision cues for *conversational* belief revision. Plain chat rarely contains these, so
# gating chat-supersession on them avoids the catastrophic over-supersession of all-chat data (LoCoMo
# recall 0.62 -> 0.00) while still catching genuine "I changed X" updates. Deliberately excludes
# common words ("now", "new", "change", "never") that fire on ordinary chatter.
_CONVO_UPDATE_PATTERNS = [
    r"\bactually\b",
    r"\binstead\b",
    r"\bno longer\b",
    r"\bnot anymore\b",
    r"\banymore\b",
    r"\bused to\b",
    r"\bthese days\b",
    r"\bcurrently\b",
    r"\bnowadays\b",
    r"\bswitch(?:ed)?\s+(?:to|from|back)\b",
    r"\bchang(?:ed|ing)\s+(?:to|my|the|from|it)\b",
    r"\bmov(?:ed|ing)\s+(?:to|from)\b",
    r"\bupdat(?:ed|e\s+my|e\s+the)\b",
    r"\brenamed\b",
    r"\breplac(?:ed|ing)\b",
    r"\bnow\s+(?:i'?m|it'?s|we'?re|my|the|use|using|prefer|live|living|work|working|have)\b",
    # Spanish
    r"\bya no\b",
    r"\ben realidad\b",
    r"\bahora (?:uso|usamos|prefiero|vivo|trabajo|tengo|es|mi)\b",
    r"\b(?:he|hemos|ha|han) (?:cambiado|mudado|pasado|migrado)\b",
    r"\bme he (?:cambiado|mudado|pasado)\b",
]
_CONVO_UPDATE_RE = re.compile("|".join(_CONVO_UPDATE_PATTERNS), re.IGNORECASE)


_PROVENANCE_RANK = {
    "planning": 0,
    "observation": 1,
    "action": 2,
    "user_confirmation": 3,
}


# Code memories that accumulate instead of replacing each other: every rule and every incident stands on
# its own. A rule is retired explicitly (`supersedes=`, `forget`), never because a similar one arrived.
_ADDITIVE_CODE_KINDS = frozenset(
    {"forbidden_action", "bug_fixed", "recurring_failure", "command_worked", "command_failed"}
)


def _same_scope(a: MemoryRecord | dict[str, Any], b: MemoryRecord) -> bool:
    """Same namespace, project and code category: the only records that may revise, absorb or stand in
    for one another. Project A's rule says nothing about project B."""
    left = a.metadata if isinstance(a, MemoryRecord) else a
    return all(left.get(key) == b.metadata.get(key) for key in ("namespace", "project", "code_kind"))


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[float]: ...


@dataclass
class ContextBlock:
    text: str
    records: list[MemoryRecord] = field(default_factory=list)
    tokens: int = 0


@dataclass
class CaptureResult:
    """Outcome of an auto-`capture`: whether Midas's policy kept the turn, and why/why not. Returned to
    the agent so it learns the relevance bar instead of guessing it."""

    stored: bool
    reason: str
    record: MemoryRecord | None = None
    importance: int = 0


class Memory:
    def __init__(
        self,
        *,
        store: InMemoryStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        calibration_reranker: Reranker | None = None,  # scores context for abstention; does NOT reorder
        now: Callable[[], float] | None = None,
        w_relevance: float = 1.0,
        # Importance and recency settle near-ties. Any larger and an important memory about something else
        # outranks the one that answers: 0.3 cost 3-4 points of recall@10 on LoCoMo (BENCHMARKS, "Ranking").
        w_importance: float = 0.1,
        w_recency: float = 0.05,
        supersede: bool = False,
        supersede_threshold: float = 0.55,
        supersede_pool: int = 20,
        supersede_margin: float = 0.05,
        supersede_lower_threshold: float = 0.30,
        supersede_same_kind_only: bool = True,
        supersede_conversational: bool = False,
        supersede_contradiction_threshold: float = 0.5,
        min_relevance_ratio: float = 0.3,  # drop hits < ratio*top-hit relevance (0 disables)
        exclude_superseded_from_context: bool = True,
        abstention_threshold: float = 0.3,
        abstention_relevance_floor: float = 0.0,  # >0: abstain when top-hit relevance is below this
        abstention_entailment_floor: float = 0.0,  # >0: abstain when no turn ENTAILS an answer (NLI)
        nli: object | None = None,  # LocalNLI: precise contradiction (revise) + entailment (abstain)
        importance_scorer: Callable[[str], int] | None = None,  # derive importance from content (no LLM)
        policy: MemoryPolicy | None = None,  # relevance parameters Midas imposes when `capture`-ing
        novelty_weight: float = 0.0,  # >0: blend novelty-vs-store into derived importance (no LLM)
        reinforce: bool = False,  # a restated memory gains importance + recency (repetition ⇒ salience)
        reinforce_threshold: float = 0.85,
        reinforce_bump: int = 1,
        include_provenance: bool = False,
        detect_standing: bool = False,  # tag standing directives at ingest (no LLM cue detector)
        distiller: object | None = None,  # OPTIONAL LLM distiller (tier 3); None = pure no-LLM
        lexical_index_factory: Callable[[list[MemoryRecord]], Any] | None = None,  # hybrid lexical backend; None = BM25
    ) -> None:
        self.store = store if store is not None else InMemoryStore()
        self.embedder = embedder if embedder is not None else _default_embedder(self.store)
        self.reranker = reranker
        self._calibration_reranker = calibration_reranker
        self._now = now if now is not None else time.time
        self.w_relevance = w_relevance
        self.w_importance = w_importance
        self.w_recency = w_recency
        self._supersede = supersede
        self._supersede_threshold = supersede_threshold
        self._supersede_pool = supersede_pool
        self._supersede_margin = supersede_margin
        self._supersede_lower_threshold = supersede_lower_threshold
        self._supersede_same_kind_only = supersede_same_kind_only
        self._supersede_conversational = supersede_conversational
        self._supersede_contradiction_threshold = supersede_contradiction_threshold
        # Scale-free parsimony default. Measured (deterministic, all offline datasets + LongMemEval):
        # at 0.3 it never evicted a gold turn anywhere, while doubling precision@k and cutting ~30%
        # of context tokens on spread-scale embedders; 0.4+ starts evicting buried updates (multiday
        # recall 1.00 -> 0.80). On bge's compressed cosine scale 0.3 is a no-op — it only prunes
        # what is *far* below the query's own best hit.
        self._min_relevance_ratio = max(0.0, min_relevance_ratio or 0.0)
        self._nli = nli
        self._importance_scorer = importance_scorer
        self._policy = policy or DEFAULT_POLICY
        self._novelty_weight = max(0.0, min(1.0, novelty_weight))
        self._reinforce = reinforce
        self._reinforce_threshold = reinforce_threshold
        self._reinforce_bump = reinforce_bump
        self._exclude_superseded_from_context = exclude_superseded_from_context
        self._abstention_threshold = abstention_threshold
        self._abstention_relevance_floor = abstention_relevance_floor
        self._abstention_entailment_floor = abstention_entailment_floor
        self._include_provenance = include_provenance
        self._detect_standing = detect_standing
        self._distiller = distiller
        # Cached BM25 lexical index for hybrid recall, keyed by the store's change counter —
        # rebuilding it per query made hybrid ~35x slower at LongMemEval scale (66 ms vs 1.9 ms).
        self._bm25_cache: tuple[int, Any] | None = None
        # Hybrid lexical backend factory (`records -> index` with `.scores(query)`); None = BM25.
        # A learned-sparse factory (SPLADE/BM42) swaps in here without touching the fusion code.
        self._lexical_index_factory = lexical_index_factory
        # All-records-by-id, cached on the store's version counter — lets hybrid recall skip an
        # O(N) per-query rebuild on the no-filter path.
        self._rec_by_id_cache: tuple[int, dict[str, MemoryRecord]] | None = None

    def remember(
        self,
        content: str,
        *,
        kind: MemoryKind = "note",
        importance: int | None = None,
        source: str | None = None,
        provenance: MemoryProvenance = "observation",
        actor: str | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: float | None = None,
        supersedes: str | None = None,
    ) -> MemoryRecord:
        """Store one memory. `supersedes` names the record it replaces, for the revisions the automatic
        rules leave alone: a paraphrased update, or a forbidden-action rule the user lifts. A
        user-confirmed memory can only be replaced with `provenance="user_confirmation"`."""
        content = (content or "").strip()
        if not content:
            raise ValueError("Memory.remember: `content` is required")
        replaced = None
        if supersedes:
            replaced = self.store.get(supersedes)
            if replaced is None:
                raise ValueError(f"no memory with id '{supersedes}' to supersede")
            if replaced.superseded_by is not None:
                raise ValueError(f"memory '{supersedes}' was already replaced by '{replaced.superseded_by}'")
            if replaced.metadata.get("namespace") != (metadata or {}).get("namespace"):
                raise ValueError(f"memory '{supersedes}' belongs to another namespace")
            if replaced.provenance == "user_confirmation" and provenance != "user_confirmation":
                raise ValueError(
                    f"memory '{supersedes}' was confirmed by the user; only a user confirmation can replace it"
                )
        record = self._remember_embedded(
            content, self.embedder.embed(content), kind=kind, importance=importance, source=source,
            provenance=provenance, actor=actor, metadata=metadata, created_at=created_at,
            revise=replaced is None,
        )
        if replaced is not None:
            self._retire(replaced, record)
        return record

    def _remember_embedded(
        self,
        content: str,
        embedding: list[float],
        *,
        kind: MemoryKind,
        importance: int | None,
        source: str | None,
        provenance: MemoryProvenance,
        actor: str | None,
        metadata: dict[str, Any] | None,
        created_at: float | None,
        revise: bool = True,
    ) -> MemoryRecord:
        if self._detect_standing:
            from .importance import is_standing_instruction

            if is_standing_instruction(content):
                # A durable directive ("from now on…", "always format…") applies to every future
                # turn yet is semantically unrelated to most queries — tag it so build_context can
                # PIN it into the prompt regardless of relevance (the Letta core-memory idea, no LLM).
                metadata = {**(metadata or {}), "standing": True}
        embedding = _as_f32(embedding)
        # `created_at` is the EVENT time (when the fact was true/stated), distinct from ingest order.
        # Passing it makes recency and chronological context reflect real time, not load order — the
        # bitemporal signal long-horizon temporal reasoning needs. Defaults to the wall clock.
        ts = created_at if created_at is not None else self._now()
        namespace = (metadata or {}).get("namespace")
        if self._reinforce:
            self._reinforce_existing(embedding, ts, namespace)
        importance = self._derive_importance(importance, content, embedding, namespace)
        record = MemoryRecord(
            id=str(uuid.uuid4()),
            content=content,
            kind=kind,
            importance=importance,
            source=source,
            provenance=_normalize_provenance(provenance),
            actor=actor,
            metadata=metadata or {},
            created_at=ts,
            updated_at=ts,
            embedding=embedding,
        )
        self.store.put(record)
        if self._supersede and revise:
            self._maybe_supersede(record)
        return record

    def remember_many(self, items: list[dict[str, Any]]) -> list[MemoryRecord]:
        """Remember multiple records, batching embeddings when the embedder supports it."""
        if not items:
            return []

        normalized: list[dict[str, Any]] = []
        contents: list[str] = []
        for item in items:
            content = (item.get("content") or "").strip()
            if not content:
                raise ValueError("Memory.remember_many: every item requires `content`")
            normalized.append({**item, "content": content})
            contents.append(content)

        embed_many = getattr(self.embedder, "embed_many", None)
        embeddings = (
            embed_many(contents)
            if callable(embed_many)
            else [self.embedder.embed(content) for content in contents]
        )
        if len(embeddings) != len(normalized):
            raise ValueError("Memory.remember_many: embedder returned the wrong number of embeddings")

        return [
            self._remember_embedded(
                item["content"], embedding,
                kind=item.get("kind", "note"),
                importance=item.get("importance"),
                source=item.get("source"),
                provenance=item.get("provenance") or "observation",
                actor=item.get("actor"),
                metadata=item.get("metadata"),
                created_at=item.get("created_at"),
            )
            for item, embedding in zip(normalized, embeddings)
        ]

    def capture(
        self,
        content: str,
        *,
        kind: MemoryKind = "chat",
        source: str | None = None,
        provenance: MemoryProvenance = "observation",
        actor: str | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: float | None = None,
        policy: MemoryPolicy | None = None,
    ) -> CaptureResult:
        """Auto-remember a turn **only if it clears the relevance policy** (no LLM). Scores the content's
        importance (`ContentImportance`), then enforces the policy's floor + accepted-kinds + dedup, and
        reports the outcome. This is what makes "capture everything" safe: the agent forwards turns and
        *Midas decides* what is worth keeping (and says why). For unconditional storage, use `remember`."""
        content = (content or "").strip()
        if not content:
            return CaptureResult(False, "empty content")
        policy = policy or self._policy
        scorer = self._importance_scorer or ContentImportance()
        namespace = (metadata or {}).get("namespace")
        importance = _clamp_importance(scorer(content))
        embedding = None
        if self._novelty_weight > 0:
            embedding = self.embedder.embed(content)
            importance = self._blend_novelty(importance, embedding, namespace)
        if kind not in policy.accept_kinds:
            return CaptureResult(False, f"kind '{kind}' not accepted by policy", importance=importance)
        if importance < policy.min_importance:
            return CaptureResult(
                False,
                f"below relevance floor (importance {importance} < {policy.min_importance})",
                importance=importance,
            )
        if embedding is None:
            embedding = self.embedder.embed(content)
        if policy.dedup_threshold and policy.dedup_threshold > 0:
            existing = self._restated_by(
                content, embedding, provenance=provenance, metadata=metadata or {},
                threshold=policy.dedup_threshold,
            )
            if existing is not None:
                upgraded = self._upgrade_provenance(
                    existing,
                    provenance=provenance,
                    actor=actor,
                    source=source,
                    metadata=metadata,
                    updated_at=created_at,
                )
                if self._reinforce:
                    self._reinforce_record(existing, created_at if created_at is not None else self._now())
                    return CaptureResult(
                        False, "reinforced an existing memory (restatement)", record=existing,
                        importance=importance,
                    )
                reason = "near-duplicate of an existing memory"
                if upgraded:
                    reason += " (provenance upgraded)"
                return CaptureResult(
                    False, reason, record=existing, importance=importance,
                )
        record = self._remember_embedded(
            content, embedding, kind=kind, importance=importance, source=source,
            provenance=provenance, actor=actor,
            metadata=metadata, created_at=created_at,
        )
        return CaptureResult(True, "stored", record=record, importance=importance)

    def distill(
        self,
        texts: list[str],
        *,
        kind: MemoryKind = "fact",
        importance: int | None = 4,
        keep_raw: bool = True,
        source: str | None = None,
        provenance: MemoryProvenance = "observation",
        actor: str | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: float | None = None,
    ) -> list[MemoryRecord]:
        """Tier-3 distillation: run the configured `distiller` (an LLM — typically a LOCAL one) over
        raw `texts` and store the compact facts it returns. This is the only path where an LLM runs
        at ingest; it requires `Memory(distiller=...)` and is **off unless you opt in**.

        `keep_raw=True` (the **measured-safe default**) also stores the source turns (kind="chat"),
        so the distilled facts are an index layer over a verbatim audit trail, not a replacement.
        This default is not cosmetic: on a judged BEAM A/B, distilling *to replace* raw turns was
        catastrophic (answer 0.30 → 0.08 — it destroys the temporal / knowledge-update detail a
        lossy summary drops), while *augmenting* recovered to roughly neutral (0.32). Distilled
        records are stamped `metadata["distilled"]=True` so they stay identifiable and auditable as
        LLM-derived. Returns the stored records (distilled first)."""
        if self._distiller is None:
            raise RuntimeError(
                "Memory.distill requires Memory(distiller=...). The default and agent-driven tiers "
                "store via remember/capture and never call an LLM."
            )
        texts = [t for t in (s.strip() for s in texts) if t]
        if not texts:
            return []
        facts = [f.strip() for f in self._distiller.distill(texts) if f and f.strip()]
        meta = {**(metadata or {}), "distilled": True}
        records = [
            self.remember(
                fact, kind=kind, importance=importance, source=source,
                provenance=provenance, actor=actor, metadata=meta, created_at=created_at,
            )
            for fact in facts
        ]
        if keep_raw:
            records += self.remember_many(
                [
                    {
                        "content": t, "kind": "chat", "source": source,
                        "provenance": provenance, "actor": actor,
                        "metadata": metadata or {}, "created_at": created_at,
                    }
                    for t in texts
                ]
            )
        return records

    def _restated_by(
        self, content: str, embedding: list[float], *, provenance: MemoryProvenance,
        metadata: dict[str, Any], threshold: float,
    ) -> MemoryRecord | None:
        """The live memory that already says `content`, if any. Similarity only nominates: "port 5432"
        and "port 5433" embed almost identically, and an outdated belief is no reason to refuse a value
        that has become true again."""
        for score, existing in self._search_in_namespace(
                embedding, limit=10, namespace=metadata.get("namespace")):
            if score < threshold:
                break
            if existing.superseded_by is not None or not _same_scope(metadata, existing):
                continue
            # Raising a record's trust to "user confirmed" needs the same statement, not a similar one.
            upgrades = _PROVENANCE_RANK[_normalize_provenance(provenance)] > _PROVENANCE_RANK[existing.provenance]
            if restates(content, existing.content, exact=upgrades):
                return existing
        return None

    def _upgrade_provenance(
        self,
        record: MemoryRecord,
        *,
        provenance: MemoryProvenance,
        actor: str | None,
        source: str | None,
        metadata: dict[str, Any] | None,
        updated_at: float | None,
    ) -> bool:
        provenance = _normalize_provenance(provenance)
        now_verified = (metadata or {}).get("confirmed_by") == "user" != record.metadata.get("confirmed_by")
        if _PROVENANCE_RANK[provenance] <= _PROVENANCE_RANK[record.provenance] and not (
                now_verified and provenance == record.provenance):
            return False
        record.provenance = provenance
        record.actor = actor or record.actor
        record.source = source or record.source
        record.metadata = {**record.metadata, **(metadata or {})}
        record.updated_at = updated_at if updated_at is not None else self._now()
        self.store.put(record)
        return True

    def _search_in_namespace(
        self, embedding: list[float], *, limit: int, namespace: str | None,
        predicate: Callable[[MemoryRecord], bool] | None = None,
    ) -> list[tuple[float, MemoryRecord]]:
        search_namespace = getattr(self.store, "search_namespace", None)
        if isinstance(namespace, str) and search_namespace is not None:
            return search_namespace(embedding, namespace=namespace, limit=limit, predicate=predicate)
        return self.store.search(
            embedding, limit=limit,
            predicate=lambda r: r.metadata.get("namespace") == namespace
            and (predicate is None or predicate(r)),
        )

    def _novelty(self, embedding: list[float] | None, namespace: str | None = None) -> float:
        """Novelty-vs-store: 1 - max cosine similarity to anything already stored (1 = wholly new,
        0 = an exact duplicate). A store-aware salience signal — a turn dissimilar to every existing
        memory carries new information; a near-restatement of a known fact does not. No LLM."""
        if embedding is None:
            return 1.0
        hits = self._search_in_namespace(embedding, limit=1, namespace=namespace)
        max_sim = max(0.0, hits[0][0]) if hits else 0.0
        return max(0.0, 1.0 - max_sim)

    def _reinforce_record(self, record: MemoryRecord, now: float) -> None:
        """A memory was just restated -> it matters more (importance climbs) and is current again
        (recency refreshes). The principled inverse of novelty: repetition signals salience."""
        record.importance = _clamp_importance(record.importance + self._reinforce_bump)
        record.updated_at = now
        self.store.put(record)

    def _reinforce_existing(self, embedding: list[float] | None, now: float,
                            namespace: str | None = None) -> MemoryRecord | None:
        """When a new turn closely matches an existing memory (cosine >= `reinforce_threshold`), treat
        it as a restatement and reinforce that memory. Returns the reinforced record, or None. No LLM."""
        if not self._reinforce or embedding is None:
            return None
        hits = self._search_in_namespace(embedding, limit=1, namespace=namespace)
        if hits and hits[0][0] >= self._reinforce_threshold:
            self._reinforce_record(hits[0][1], now)
            return hits[0][1]
        return None

    def _blend_novelty(self, base_importance: int, embedding: list[float] | None,
                       namespace: str | None = None) -> int:
        """Blend a content-salience importance (1-5) with novelty-vs-store via `novelty_weight` in
        [0,1] (a convex combination of the two normalised signals), then bucket back to 1-5. At weight
        0 this is exactly the content score; higher weights let a *new* fact outrank a *repeated* one
        even when both look equally salient in isolation — which is what the content heuristic alone
        cannot see."""
        base = _clamp_importance(base_importance)
        if self._novelty_weight <= 0 or embedding is None:
            return base
        nov = self._novelty(embedding, namespace)
        content_norm = (base - 1) / 4
        combined = (1 - self._novelty_weight) * content_norm + self._novelty_weight * nov
        return _clamp_importance(1 + round(combined * 4))

    def _derive_importance(
        self, importance: int | None, content: str, embedding: list[float] | None = None,
        namespace: str | None = None,
    ) -> int:
        """Importance as given, else derived (no LLM): the content scorer's salience (or 1 when no
        scorer), optionally blended with novelty-vs-store. Used by `remember`/`remember_many` so raw
        turns get a salience without the caller annotating every one."""
        if importance is not None:
            return _clamp_importance(importance)
        base = self._importance_scorer(content) if self._importance_scorer else 1
        return self._blend_novelty(base, embedding, namespace)

    def recall(
        self,
        query: str,
        *,
        limit: int = DEFAULT_RECALL_LIMIT,
        kind: MemoryKind | None = None,
        min_importance: int | None = None,
        min_relevance: float | None = None,
        min_relevance_ratio: float | None = None,
        pool: int | None = None,
        hybrid: bool = False,
        fusion: str = "rrf",
        now: float | None = None,
        metadata_filter: dict[str, Any] | None = None,
        thread_cap: int = 0,
        thread_key: str = "session",
        as_of: float | None = None,
        anchor_boost: float = 0.0,
        mmr_lambda: float = 0.0,
    ) -> list[RecallHit]:
        q_emb = embed_query(self.embedder, query)
        # `now` is the query's reference time (e.g. when the question is asked); recency decays
        # relative to it, so "what is my current X" favours the most recent evidence. Defaults to
        # the wall clock, which leaves time-agnostic datasets behaving exactly as before.
        # `as_of` asks the HISTORICAL question instead: "what did memory say on date X" — records
        # born later are excluded and supersession chains resolve to the version valid at X
        # (each retired belief carries its `superseded_at` validity bound).
        if as_of is not None:
            now = as_of
        now = now if now is not None else self._now()

        def predicate(record: MemoryRecord) -> bool:
            if as_of is not None and record.created_at > as_of:
                return False  # didn't exist yet at the as-of time
            if kind is not None and record.kind != kind:
                return False
            if min_importance is not None and record.importance < min_importance:
                return False
            if metadata_filter:
                # Equality scoping (namespace / user / agent / project): every key must match.
                for key, value in metadata_filter.items():
                    if record.metadata.get(key) != value:
                        return False
            return True

        # When no scope filter is active, drop the predicate so the hybrid/semantic paths take their
        # no-filter fast path — avoids an O(N) Python scan per query (measured at 11.6 s/query on the
        # 246k-turn LongMemEval hybrid run).
        if as_of is None and kind is None and min_importance is None and not metadata_filter:
            predicate = None

        # Vector prefilter to a candidate pool, then score and (optionally) rerank.
        pool = pool or max(limit * 5, limit)
        relevance_map: dict[str, float] = {}
        if hybrid:
            candidates, relevance_map = self._hybrid_candidates(
                query, q_emb, pool=pool, predicate=predicate, fusion=fusion
            )
        else:
            ns = (metadata_filter or {}).get("namespace")
            search_namespace = getattr(self.store, "search_namespace", None)
            if isinstance(ns, str) and search_namespace is not None:
                scope_only = (metadata_filter == {"namespace": ns} and as_of is None
                              and kind is None and min_importance is None)
                candidates = search_namespace(q_emb, namespace=ns, limit=pool,
                                              predicate=None if scope_only else predicate)
            else:
                candidates = self.store.search(q_emb, limit=pool, predicate=predicate)
        if self._supersede:
            candidates = self._resolve_candidates(candidates, as_of=as_of)
        if not candidates:
            return []

        if hybrid:
            # Fused lexical+semantic relevance (RRF by default; see _hybrid_candidates) — a lexical
            # match the bi-encoder ranked low still earns relevance and survives the top-k cut.
            # (No cross-encoder here — it reorders within-budget items but doesn't change recall.)
            relevances = strengths = [relevance_map.get(rec.id, max(0.0, cos)) for cos, rec in candidates]
        else:
            relevances = strengths = [max(0.0, cos) for cos, _ in candidates]
            if self.reranker is not None:
                raw = _rerank_scores(self.reranker, query, [rec.content for _, rec in candidates])
                if raw is not None:
                    # Two readings of one judgement. `relevance` says whether a memory is about the question
                    # (it feeds the floors). It saturates at 1, so for the order the raw scores are added up:
                    # otherwise every good match ties, and importance decides.
                    strengths = [_strength(cosine, s) for s, cosine in zip(raw, relevances)]
                    relevances = [max(_sigmoid(s), cosine) for s, cosine in zip(raw, relevances)]

        # Relative parsimony floor: drop hits far below the query's own best hit. Unlike the
        # absolute `min_relevance` (whose useful value depends on the embedder's cosine scale),
        # the ratio is scale-free, so one default transfers across embedders and queries.
        # None falls back to the instance default (0.3, measured-safe); pass 0 to disable.
        ratio = self._min_relevance_ratio if min_relevance_ratio is None else min_relevance_ratio
        ratio_floor = ratio * max(relevances) if ratio and relevances else None
        # Absolute noise floor: an explicit `min_relevance` wins; else the embedder's own. The hashing
        # fallback declares one (cosine ~0 = no token overlap), so a query with no real match returns
        # nothing instead of the lone irrelevant memory. Semantic embedders declare 0 — unchanged.
        abs_floor = min_relevance if min_relevance is not None else getattr(self.embedder, "min_relevance", 0.0)

        hits: list[RecallHit] = []
        for (_, record), relevance, strength in zip(candidates, relevances, strengths):
            if abs_floor and relevance < abs_floor:
                continue  # parsimony: drop no-overlap / low-value hits rather than pad the budget
            if ratio_floor is not None and relevance < ratio_floor:
                continue
            importance_norm = (record.importance - 1) / 4
            age_days = max(0.0, (now - record.updated_at) / 86_400.0)
            recency = math.exp(-age_days / RECENCY_HALF_LIFE_DAYS)
            score = (
                self.w_relevance * strength
                + self.w_importance * importance_norm
                + self.w_recency * recency
            )
            hits.append(RecallHit(record, score, relevance, importance_norm, recency))
        hits.sort(key=lambda h: (h.score, h.record.updated_at), reverse=True)
        if anchor_boost and anchor_boost > 0 and hits:
            # Hit-anchored expansion (pseudo-relevance feedback, no LLM): the other instances of
            # an evolving fact resemble EACH OTHER even when the query's phrasing only matches one
            # of them. Treat the top hits as confirmed-relevant anchors and let records near an
            # anchor earn relevance = anchor_boost x cosine-to-anchor, then re-rank.
            by_id: dict[str, RecallHit] = {h.record.id: h for h in hits}
            for anchor in [h.record for h in hits[:3]]:
                if anchor.embedding is None:
                    continue
                for sim, rec in self.store.search(anchor.embedding, limit=pool, predicate=predicate):
                    if rec.id == anchor.id or (self._supersede and rec.superseded_by is not None):
                        continue
                    rel = anchor_boost * max(0.0, sim)
                    existing = by_id.get(rec.id)
                    if existing is not None and rel <= existing.relevance:
                        continue
                    importance_norm = (rec.importance - 1) / 4
                    age_days = max(0.0, (now - rec.updated_at) / 86_400.0)
                    recency = math.exp(-age_days / RECENCY_HALF_LIFE_DAYS)
                    by_id[rec.id] = RecallHit(
                        rec,
                        self.w_relevance * (_strength(rel, 0.0) if strengths is not relevances else rel)
                        + self.w_importance * importance_norm + self.w_recency * recency,
                        rel,
                        importance_norm,
                        recency,
                    )
            hits = sorted(by_id.values(), key=lambda h: (h.score, h.record.updated_at), reverse=True)
        if mmr_lambda and mmr_lambda > 0.0 and hits:
            # Diversify via MMR (no LLM): relevant-but-not-redundant re-selection — helps multi-turn /
            # summary questions where plain top-k crowds in near-duplicates of one region.
            return self._mmr_select(hits, limit, mmr_lambda)
        if thread_cap and thread_cap > 0:
            # Thread diversification: multi-evidence questions ("when did I first…?") have gold
            # spread across sessions, and plain top-k lets consecutive turns of one session crowd
            # the answer out. Greedily cap hits per thread, then backfill with the skipped
            # overflow if the limit isn't reached — pure re-selection, no scoring change.
            per_thread: dict[Any, int] = {}
            diversified: list[RecallHit] = []
            overflow: list[RecallHit] = []
            for hit in hits:
                key = hit.record.metadata.get(thread_key)
                if key is not None and per_thread.get(key, 0) >= thread_cap:
                    overflow.append(hit)
                    continue
                per_thread[key] = per_thread.get(key, 0) + 1
                diversified.append(hit)
                if len(diversified) >= limit:
                    break
            if len(diversified) < limit:
                diversified.extend(overflow[: limit - len(diversified)])
            return diversified
        return hits[:limit]

    def _mmr_select(self, hits: list[RecallHit], limit: int, lam: float) -> list[RecallHit]:
        """Maximal Marginal Relevance re-selection (no LLM): greedily pick hits that are relevant but
        not redundant with those already chosen — score = λ·relevance − (1−λ)·max cosine-to-selected.
        Spreads retrieval across diverse evidence, which helps multi-turn / summary questions where
        plain top-k crowds in near-duplicates. Pure re-selection; the relevance scores are unchanged."""
        selected: list[RecallHit] = []
        remaining = list(hits)
        while remaining and len(selected) < limit:
            best_i, best_score = 0, float("-inf")
            for i, h in enumerate(remaining):
                emb = h.record.embedding
                if emb is not None and selected:
                    redundancy = max(
                        (cosine(emb, s.record.embedding) for s in selected
                         if s.record.embedding is not None),
                        default=0.0,
                    )
                else:
                    redundancy = 0.0
                score = lam * h.relevance - (1.0 - lam) * redundancy
                if score > best_score:
                    best_score, best_i = score, i
            selected.append(remaining.pop(best_i))
        return selected

    def _hybrid_candidates(
        self,
        query: str,
        q_emb: list[float],
        *,
        pool: int,
        predicate: Callable[[MemoryRecord], bool] | None,
        fusion: str = "rrf",
    ) -> tuple[list[tuple[float, MemoryRecord]], dict[str, float]]:
        """Union the semantic top-`pool` with the BM25 top-`pool` (lexical), computing cosine for any
        BM25-only records, and return a fused relevance in [0,1] per record id. Pure lexical+vector
        fusion (no LLM) so lexically-relevant memories the embedder ranks low can still surface.

        fusion="rrf" (default): reciprocal-rank fusion, score = sum of 1/(k+rank) over the dense and
        lexical rankings — rank-based, so it sidesteps the cosine/BM25 scale mismatch that made the
        older fusion="max" (max of cosine and max-normalised BM25) displace true gold at tight budgets.
        """
        # Apply the scope filter ONCE: build the allowed-id set, then push it into the semantic
        # search as an id-allowlist (O(1) membership) instead of re-running `predicate` per row.
        # Collapses the two O(N) predicate passes (here over all(), and inside the store's scan)
        # into one — and is the seam id-based backends (IVF mask, TurboVec in-kernel) plug into.
        # No-filter fast path (the common case): reuse the version-cached record map and skip the
        # O(N) per-query scan; only build a filtered set when a scope filter is actually active.
        if predicate is None:
            rec_by_id = self._records_by_id()
            allowed: set[str] | None = None
            semantic = self.store.search(q_emb, limit=pool)
        else:
            records = [r for r in scan_records(self.store) if predicate(r)]
            allowed = {r.id for r in records}
            rec_by_id = {r.id: r for r in records}
            semantic = self.store.search(q_emb, limit=pool, allowed_ids=allowed)
        # Score with the cached whole-store index, then keep only allowed records (IDF is corpus-wide
        # either way; rebuilding a filtered index per query was the 35x latency hole).
        bm_scores = {
            rid: s for rid, s in self._bm25_index().scores(query).items()
            if allowed is None or rid in allowed
        }
        bm_ranked = sorted(bm_scores, key=bm_scores.get, reverse=True)

        by_id: dict[str, tuple[float, MemoryRecord]] = {rec.id: (cos, rec) for cos, rec in semantic}
        for rid in bm_ranked[:pool]:
            if rid not in by_id:
                if rid not in rec_by_id:
                    continue
                rec = self.store.get(rid)
                if rec is None or (predicate is not None and not predicate(rec)):
                    continue
                cos = cosine(q_emb, rec.embedding) if rec.embedding is not None else 0.0
                by_id[rid] = (cos, rec)

        if fusion == "rrf":
            k = 60  # standard RRF damping constant
            dense_rank = {rec.id: i for i, (_, rec) in enumerate(semantic)}
            bm_rank = {rid: i for i, rid in enumerate(bm_ranked)}
            raw = {
                rid: (1.0 / (k + dense_rank[rid] + 1) if rid in dense_rank else 0.0)
                + (1.0 / (k + bm_rank[rid] + 1) if rid in bm_rank else 0.0)
                for rid in by_id
            }
            top = max(raw.values(), default=0.0) or 1.0
            relevance_map = {rid: s / top for rid, s in raw.items()}
        else:  # "max": legacy max(cosine, max-normalised BM25)
            max_bm = max(bm_scores.values(), default=0.0) or 1.0
            relevance_map = {
                rid: max(max(0.0, by_id[rid][0]), bm_scores.get(rid, 0.0) / max_bm) for rid in by_id
            }
        return list(by_id.values()), relevance_map

    def _records_by_id(self) -> dict[str, MemoryRecord]:
        """All records keyed by id, cached on the store's `version` (falls back to a per-call build
        for stores without a counter). Lets hybrid recall reuse the map instead of rebuilding it per
        query — the no-filter fast path."""
        version = self._store_version()
        if version is None:
            return {r.id: r for r in scan_records(self.store)}
        if self._rec_by_id_cache is None or self._rec_by_id_cache[0] != version:
            self._rec_by_id_cache = (version, {r.id: r for r in scan_records(self.store)})
        return self._rec_by_id_cache[1]

    def _bm25_index(self):
        """The BM25 index over the whole store, rebuilt only when the store has changed (keyed by
        the store's `version` counter). Falls back to a per-call build for custom stores without
        a counter."""
        from .bm25 import BM25

        factory = self._lexical_index_factory or BM25
        version = self._store_version()
        if version is None or self._bm25_cache is None or self._bm25_cache[0] != version:
            records = list(scan_records(self.store, embeddings=self._lexical_index_factory is not None))
            index = factory(records)
            if version is None:
                return index
            self._bm25_cache = (version, index)
        return self._bm25_cache[1]

    def _store_version(self):
        refresh = getattr(self.store, "refresh_version", None)
        return refresh() if refresh is not None else getattr(self.store, "version", None)

    def recall_confidence(self, query: str, **recall_kwargs: Any) -> tuple[list[RecallHit], float]:
        """Recall with confidence score.
        
        Returns the recall hits along with a confidence score (0-1) indicating
        how confident the system is that the retrieved memories answer the query.
        Lower confidence suggests the system should abstain from answering.
        """
        hits = self.recall(query, **recall_kwargs)
        if not hits:
            return hits, 0.0
        
        return hits, _confidence(hits[0])

    def guard_reliance(
        self,
        query: str,
        *,
        intended_use: str = "planning",
        acting_agent: str | None = None,
        limit: int = DEFAULT_RECALL_LIMIT,
        require_verified: bool = False,
        **recall_kwargs: Any,
    ):
        """Recall evidence for `query` and decide whether it can justify `intended_use`.

        This is the Guard boundary: memory that is fine for planning may still be insufficient for an
        external action unless it came from explicit user confirmation *of that action*. For those uses
        `query` is the proposed action: a confirmation counts only if it mentions everything the action
        does, and every live forbidden-action rule in scope is checked, not just the ones recalled. A rule
        that shares the action's words vetoes it. One that is merely close in meaning does not overrule
        the user's explicit approval (that signal is wrong about a third of the time), but it is named.

        `require_verified` accepts only confirmations matched to a message the user typed (the MCP server
        sets it when the client's prompt hook lets it check), not ones an agent vouched for.
        """
        from .coding import is_forbidden
        from .guard import decide_memory_use

        high_stakes = intended_use in ("external_action", "destructive_action")
        if high_stakes:
            recall_kwargs.setdefault("min_relevance", GUARD_ACTION_MIN_RELEVANCE)
        records = [h.record for h in self.recall(query, limit=limit, **recall_kwargs)]
        similar: list[MemoryRecord] = []
        if high_stakes:
            filters = recall_kwargs.get("metadata_filter") or {}
            scope = {"project": filters.get("project"), "namespace": filters.get("namespace")}
            rules = is_forbidden(self, query, use_embeddings=False, **scope)
            similar = [r for r in is_forbidden(self, query, **scope) if r.id not in {x.id for x in rules}]
            applicable = {rule.id for rule in rules}
            # On a semantic embedder every rule is "recalled" in a small store, related or not. The
            # hashing embedder only recalls a rule that shares words with the action.
            lexical_recall = getattr(self.embedder, "min_relevance", 0.0) > 0
            records = [
                r for r in records
                if r.id not in applicable
                and (lexical_recall or r.metadata.get("code_kind") != "forbidden_action")
            ] + rules
        decision = decide_memory_use(
            records,
            intended_use=intended_use,
            acting_agent=acting_agent,
            action=query if high_stakes else None,
            require_verified=require_verified,
        )
        if decision.allowed and similar:
            named = "; ".join(f'"{r.content}"' for r in similar[:3])
            decision = replace(decision, reason=f"{decision.reason}; check that no similar rule applies: {named}")
        return decision

    def _maybe_supersede(self, new_record: MemoryRecord) -> None:
        """LLM-free belief revision: when a new memory gives a new value for something an existing one
        describes, mark the old one superseded so recall returns only the current value.

        Embedding similarity finds the candidates; `textmatch.revises` decides. Similarity alone cannot:
        two independent facts about related things score as high as a real update, and retiring one
        hides something still true. A missed revision is the cheaper error, because both beliefs stay
        visible and `memory_conflicts` can report them. Measured by `eval.revision_eval`.

        Rules, incidents and commitments never revise each other (see `_ADDITIVE_CODE_KINDS`).
        Restatements of the outdated belief are retired together with it."""
        if new_record.embedding is None:
            return
        if (new_record.kind == "commitment"
                or new_record.metadata.get("code_kind") in _ADDITIVE_CODE_KINDS):
            return
        is_chat = new_record.kind == "chat"
        if is_chat and self._supersede_same_kind_only:
            # Conversational belief revision (opt-in): a chat turn may revise an earlier chat belief
            # ONLY if it carries a STRICT revision cue ("actually", "no longer", "switched to"...).
            # Ordinary chatter has no cue -> stays inert, preserving conversational recall (guardrail
            # against the LoCoMo 0.62->0.00 over-supersession). Without the opt-in, chat never revises.
            if not (self._supersede_conversational and _CONVO_UPDATE_RE.search(new_record.content)):
                return

        # An explicit update cue lowers the bar: real revisions are often paraphrased (lower cosine)
        # yet signal the change lexically. With no cue, demand strong similarity to revise a belief.
        has_update_pattern = bool(_UPDATE_RE.search(new_record.content))
        effective_threshold = (
            self._supersede_lower_threshold if has_update_pattern else self._supersede_threshold
        )
        if is_chat:
            # Conversations are noisy and embeddings cluster by topic, so demand STRONG similarity
            # (not the lowered cue-threshold) before revising a chat belief — precision over recall.
            effective_threshold = max(effective_threshold, self._supersede_threshold)

        candidates = self._search_in_namespace(
            new_record.embedding, limit=self._supersede_pool,
            predicate=lambda r: (
                r.id != new_record.id
                and _same_scope(r, new_record)
                and r.kind != "commitment"
                and (not self._supersede_same_kind_only or r.kind == new_record.kind)
            ),
            namespace=new_record.metadata.get("namespace"),
        )

        by_head: dict[str, tuple[float, MemoryRecord]] = {}
        for score, candidate in candidates:
            if score < effective_threshold:
                continue
            head = self._resolve_head(candidate)
            if head.id == new_record.id or head.superseded_by is not None:
                continue
            if head.id in by_head and score <= by_head[head.id][0]:
                continue
            if not (revises(new_record.content, head.content)
                    or (head.id != candidate.id and revises(new_record.content, candidate.content))):
                continue
            by_head[head.id] = (score, head)

        if not by_head:
            return
        ranked = sorted(by_head.values(), key=lambda item: item[0], reverse=True)
        best_score, best = ranked[0]
        outdated = [best]
        for score, head in ranked[1:]:
            if restates(head.content, best.content) or restates(best.content, head.content):
                outdated.append(head)
            elif best_score - score < self._supersede_margin:
                return  # two different beliefs fit equally well: don't guess which one to revise
        # Provenance integrity: a user-CONFIRMED belief is only revised by another user confirmation —
        # never laundered away by lower-provenance memory. An attacker's observation must not overwrite
        # what the user confirmed (which would also bypass the Guard's currency rule via supersession).
        if new_record.provenance != "user_confirmation" and any(
                head.provenance == "user_confirmation" for head in outdated):
            return
        # Precision gate: with a local NLI model, only revise a belief the new record actually
        # CONTRADICTS. This is what makes conversational revision safe on diverse data, where
        # "similar + cue" is often a distinct fact.
        if self._nli is not None and (
                self._nli.contradiction(new_record.content, best.content)
                < self._supersede_contradiction_threshold):
            return
        for head in outdated:
            self._retire(head, new_record)

    def _retire(self, old: MemoryRecord, new: MemoryRecord) -> None:
        """Link `old` to the record that replaces it. `superseded_at` keeps WHEN it stopped being
        current, so `recall(as_of=…)` can answer "what did we believe on date X"."""
        old.superseded_by = new.id
        old.metadata = {**old.metadata, "superseded_at": new.created_at}
        self.store.put(old)

    def _resolve_head(self, record: MemoryRecord) -> MemoryRecord:
        seen: set[str] = set()
        current = record
        while current.superseded_by is not None and current.id not in seen:
            seen.add(current.id)
            nxt = self.store.get(current.superseded_by)
            if nxt is None or nxt.metadata.get("namespace") != record.metadata.get("namespace"):
                break
            current = nxt
        return current

    def _resolve_at(self, record: MemoryRecord, as_of: float) -> MemoryRecord:
        """Walk the supersession chain to the version that was CURRENT at `as_of` — the record
        whose validity window (created_at .. superseded_at) contains it."""
        seen: set[str] = set()
        current = record
        while current.superseded_by is not None and current.id not in seen:
            seen.add(current.id)
            nxt = self.store.get(current.superseded_by)
            if (nxt is None or nxt.metadata.get("namespace") != record.metadata.get("namespace")
                    or nxt.created_at > as_of):
                break  # the successor wasn't true yet at the as-of time
            current = nxt
        return current

    def _resolve_candidates(
        self, candidates: list[tuple[float, MemoryRecord]], *, as_of: float | None = None
    ) -> list[tuple[float, MemoryRecord]]:
        """Map each stale candidate to its current head (keeping the match score that
        surfaced the chain), de-duplicated by head — so a query phrased like the OLD value
        resolves to the CURRENT belief (or, with `as_of`, the belief current at that time)."""
        best: dict[str, tuple[float, MemoryRecord]] = {}
        for score, record in candidates:
            head = self._resolve_head(record) if as_of is None else self._resolve_at(record, as_of)
            if head.id not in best or score > best[head.id][0]:
                best[head.id] = (score, head)
        return list(best.values())

    def build_context(
        self,
        query: str,
        *,
        token_budget: int = 512,
        limit: int = DEFAULT_RECALL_LIMIT,
        header: bool = True,
        window: int = 0,
        thread_key: str | None = None,
        neighbor_min_importance: int | None = None,
        max_record_chars: int = 600,
        include_abstention: bool = True,
        context_order: str = "relevance",
        include_provenance: bool | None = None,
        now: float | None = None,
        pinned_limit: int = 0,
        **recall_kwargs: Any,
    ) -> ContextBlock:
        hits = self.recall(query, limit=limit, now=now, **recall_kwargs)
        records = [h.record for h in hits]
        # Pinned channel: standing directives (metadata["standing"], or mission-kind records) are
        # applicable to EVERY turn but semantically unrelated to most queries, so relevance-ranked
        # recall misses them. Reserve up to `pinned_limit` slots for them, ranked by importance
        # then recency — the no-LLM version of Letta's always-in-context core memory.
        pinned: list[MemoryRecord] = []
        if pinned_limit > 0:
            metadata_filter = recall_kwargs.get("metadata_filter")
            hit_ids = {r.id for r in records}
            candidates = [
                r
                for r in scan_records(self.store)
                if (r.metadata.get("standing") or r.kind == "mission")
                and r.id not in hit_ids
                and r.superseded_by is None
                and not (
                    metadata_filter
                    and any(r.metadata.get(k) != v for k, v in metadata_filter.items())
                )
            ]
            candidates.sort(key=lambda r: (r.importance, r.updated_at), reverse=True)
            pinned = [self.store.get(r.id) or r for r in candidates[:pinned_limit]]
        if window > 0 and thread_key is not None:
            records = self._append_neighbors(
                records,
                window=window,
                thread_key=thread_key,
                min_importance=neighbor_min_importance,
                # Neighbour expansion must respect the recall scope, or a same-thread record from
                # another namespace would leak past the filter.
                metadata_filter=recall_kwargs.get("metadata_filter"),
            )

        # Filter out superseded records if enabled (with `as_of`, "current" means current at
        # that time — a later-retired belief is still the right record for a historical query).
        if self._supersede and self._exclude_superseded_from_context:
            as_of = recall_kwargs.get("as_of")
            resolve = (
                self._resolve_head if as_of is None else (lambda r: self._resolve_at(r, as_of))
            )
            records = [r for r in records if resolve(r).id == r.id]

        if pinned:
            records = pinned + records  # pinned first: they must survive the budget cut

        # Fill the budget in priority order (highest-value first). Build-context defaults to lean lines
        # because Memory(include_provenance=False) is now the default; full provenance/source remains one
        # `recall()`/`inspect_memory(id)` away, and callers can opt into audit-mode lines explicitly.
        use_provenance = self._include_provenance if include_provenance is None else include_provenance
        chosen: list[tuple[MemoryRecord, str, int]] = []
        used = 0
        for record in records:
            line = format_record(
                record,
                max_chars=max_record_chars,
                include_provenance=use_provenance,
                now=now,
            )
            if use_provenance and record.source:
                line = f"{line} [source: {record.source}]"
            cost = approx_tokens(line)
            if used + cost > token_budget:
                break
            chosen.append((record, line, cost))
            used += cost
        if not chosen:
            return ContextBlock(text="", records=[], tokens=0)

        if context_order == "chronological":
            chosen.sort(key=lambda item: item[0].created_at)
        elif context_order == "recency":
            chosen.sort(key=lambda item: item[0].created_at, reverse=True)
        elif context_order != "relevance":
            raise ValueError("context_order must be 'relevance', 'chronological', or 'recency'")
        chosen_records = [record for record, _, _ in chosen]
        body = "\n".join(line for _, line, _ in chosen)
        
        # Calibrated (abstention). The top hit's RELEVANCE is the calibration signal: with the
        # cross-encoder reranker on it cleanly separates answerable (~0.93) from unanswerable (~0.17)
        # — where the bi-encoder cosine cannot (0.70 vs 0.64). A low-relevance top hit means no stored
        # memory actually answers the query, so tell the reader to abstain instead of confabulating
        # from topically-near distractors (Midas's strong retrieval otherwise *tempts* a guess).
        if include_abstention and hits:
            # Calibration score: a SEPARATE cross-encoder pass over the IN-CONTEXT records (it does not
            # reorder retrieval — that side-effect sank the naive version). The cross-encoder, unlike
            # bi-encoder cosine, tells answer-match (~0.93) from mere topic-match (~0.17): a low score
            # means none of the surfaced memories actually answer, so warn the reader off guessing.
            # NLI entailment (the principled Calibrated signal): does ANY in-context turn *entail* an
            # answer to the question? Tests answer-PRESENCE directly — answerable median 0.98 vs
            # unanswerable 0.37, where cosine/relevance both fail (~0.7 vs ~0.64). Local, no LLM.
            ent = None
            if self._nli is not None and self._abstention_entailment_floor > 0 and chosen_records:
                hyp = f"This passage answers the question: {query}"
                ent = max((self._nli.entailment(r.content, hyp) for r in chosen_records), default=0.0)
            cal = None
            if self._calibration_reranker is not None and self._abstention_relevance_floor > 0 and chosen_records:
                raw = _rerank_scores(self._calibration_reranker, query, [r.content for r in chosen_records])
                if raw is not None:
                    cal = max(_sigmoid(s) for s in raw)
            top_conf = _confidence(hits[0])
            if ent is not None and ent < self._abstention_entailment_floor:
                # No turn entails an answer -> drop the tempting snippets so the only honest reply is
                # "I don't know" (a soft caution backfires: the reader scrutinises and confabulates).
                body = "(No stored memory answers this question.)"
            elif cal is not None and cal < self._abstention_relevance_floor:
                body = "(No stored memory is relevant to this question.)"
            elif self._abstention_threshold > 0 and top_conf < self._abstention_threshold:
                body = body.rstrip() + "\n\n[Memory: confidence low - consider abstaining if unsure]"

        if header:
            head = "# Memory - relevant context (use silently to stay consistent)"
            # Anchor the reader's clock so it can resolve relative time ("how long ago...") against
            # the dated memories — the signal LongMemEval temporal-reasoning questions need.
            if now is not None:
                head += f"\n# Today is {_fmt_date(now)}"
            body = head + "\n" + body
        return ContextBlock(text=body, records=chosen_records, tokens=used)

    def _expand_neighbors(
        self,
        hits: list[RecallHit],
        *,
        window: int,
        thread_key: str,
        min_importance: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        """Expand each hit with its ±window same-thread neighbours, in hit-priority order.
        Threads are grouped by `record.metadata[thread_key]`, ordered by insertion."""
        if not hits:
            return []
        relevant_threads = {hit.record.metadata.get(thread_key) for hit in hits}
        threads: dict[Any, list[MemoryRecord]] = {}
        for record in scan_records(self.store):
            thread = record.metadata.get(thread_key)
            if thread not in relevant_threads:
                continue
            if metadata_filter and any(
                record.metadata.get(k) != v for k, v in metadata_filter.items()
            ):
                continue
            threads.setdefault(thread, []).append(record)
        index: dict[str, tuple[Any, int]] = {}
        for key, recs in threads.items():
            for i, rec in enumerate(recs):
                index[rec.id] = (key, i)

        ordered: list[MemoryRecord] = []
        seen: set[str] = set()
        for hit in hits:
            rec = hit.record
            located = index.get(rec.id)
            if located is None:
                if rec.id not in seen:
                    seen.add(rec.id)
                    ordered.append(rec)
                continue
            key, idx = located
            recs = threads[key]
            for j in range(max(0, idx - window), min(len(recs), idx + window + 1)):
                nb = recs[j]
                if self._supersede and nb.superseded_by is not None:
                    continue
                if min_importance is not None and nb.importance < min_importance:
                    continue
                if nb.id not in seen:
                    seen.add(nb.id)
                    ordered.append(self.store.get(nb.id) or nb)
        return ordered

    def _append_neighbors(
        self,
        records: list[MemoryRecord],
        *,
        window: int,
        thread_key: str,
        min_importance: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        """Keep direct hits first, then append same-thread neighbours in hit-priority order."""
        direct_ids = {record.id for record in records}
        ordered = list(records)
        seen = set(direct_ids)
        for nb in self._expand_neighbors(
            [RecallHit(record, 0.0, 0.0, 0.0, 0.0) for record in records],
            window=window,
            thread_key=thread_key,
            min_importance=min_importance,
            metadata_filter=metadata_filter,
        ):
            if nb.id in seen or nb.id in direct_ids:
                continue
            seen.add(nb.id)
            ordered.append(nb)
        return ordered

    def memory_value(self, record: MemoryRecord, *, now: float | None = None) -> float:
        """Decay-based retention value in [0, 1] — how worth keeping a memory is, independent of any
        query. It blends the two query-agnostic signals `recall()` already ranks by — **importance**
        and **recency** — and is what `forget_decayed()` evicts the bottom of. (Relevance is excluded:
        it depends on a query; forgetting is a query-free maintenance pass.) High = keep; low = a
        forgetting candidate (old AND unimportant). No LLM."""
        now = now if now is not None else self._now()
        importance_norm = (record.importance - 1) / 4
        age_days = max(0.0, (now - record.updated_at) / 86_400.0)
        recency = math.exp(-age_days / RECENCY_HALF_LIFE_DAYS)
        denom = self.w_importance + self.w_recency
        if denom <= 0:
            return 0.0
        return (self.w_importance * importance_norm + self.w_recency * recency) / denom

    def tier(self, record: MemoryRecord, *, now: float | None = None) -> str:
        """The memory's temporal horizon by age: 'short' (<= 1d), 'medium' (<= 1w), or 'long'
        (older / multi-day). This names the short/medium/multi-day tiers explicitly. Orthogonal to
        durability — `forget_decayed` keeps the durable semantic tier (DURABLE_KINDS / high
        importance) even when its age puts it in 'long'."""
        now = now if now is not None else self._now()
        age_days = max(0.0, (now - record.updated_at) / 86_400.0)
        if age_days <= SHORT_TERM_DAYS:
            return "short"
        if age_days <= MEDIUM_TERM_DAYS:
            return "medium"
        return "long"

    def forget_decayed(
        self,
        *,
        now: float | None = None,
        max_records: int | None = None,
        min_value: float | None = None,
        protect_importance: int = 4,
        protect_kinds: tuple[MemoryKind, ...] = DURABLE_KINDS,
        keep_chains: bool = True,
        namespace: str | None = None,
    ) -> list[str]:
        """Selective forgetting (no LLM): bound memory growth by evicting the lowest-`memory_value`
        records — the aging, low-importance, non-durable long tail — so storage and the retrieved
        context stay small as an agent runs for days/weeks. This is the maintenance half of
        long-horizon memory: 2026 evidence is that *selective* forgetting beats both unlimited
        retention (storage cost + retrieval dilution; the budget sweep showed volume hurts answers)
        and blind compression (loses the critical detail). It is also the basis of the time tiers:
        recent and durable memories keep a high value; the medium/long tail decays out.

        **Protections — never forgotten** (the long-term semantic/identity tier is sacred):
          - kind in `protect_kinds` (durable: facts, preferences, constraints);
          - importance >= `protect_importance` (critical);
          - user-confirmed records, standing directives and open commitments, whatever their importance;
          - with `keep_chains` (default), any record in a supersession chain — it has `superseded_by`
            set, or another record points to it. Dropping one mid-chain would orphan `_resolve_head`
            (a query phrased like the old value would resolve to a deleted record). Compacting stale
            chains is a separate, careful operation.

        **Policy:** if `min_value` is set, drop every unprotected record scoring below it; if
        `max_records` is set, additionally drop the lowest-value unprotected records until the store
        holds <= `max_records`. Returns the forgotten ids, lowest-value first — the deletion audit
        trail (what was dropped and in what order), which the enterprise retention/“right to be
        forgotten” story needs. A no-op (returns []) when nothing is unprotected or both limits are
        None."""
        now = now if now is not None else self._now()
        records = list(scan_records(self.store))
        # Anything still referenced by a `superseded_by` link must not be orphaned.
        pointed_to = {r.superseded_by for r in records if r.superseded_by is not None}

        def protected(r: MemoryRecord) -> bool:
            if r.kind in protect_kinds or r.importance >= protect_importance:
                return True
            if r.provenance == "user_confirmation" or r.metadata.get("standing"):
                return True
            if r.kind == "commitment" and not r.metadata.get("closes"):
                return True
            if keep_chains and (r.superseded_by is not None or r.id in pointed_to):
                return True
            return False

        if namespace is not None:
            records = [r for r in records if r.metadata.get("namespace") == namespace]
        candidates = [r for r in records if not protected(r)]
        value = {r.id: self.memory_value(r, now=now) for r in candidates}
        scored = sorted(candidates, key=lambda r: value[r.id])  # lowest value first

        to_drop: list[str] = []
        dropped: set[str] = set()
        if min_value is not None:
            for r in scored:
                if value[r.id] < min_value:
                    to_drop.append(r.id)
                    dropped.add(r.id)
        if max_records is not None:
            surviving = len(records) - len(dropped)
            for r in scored:
                if surviving <= max_records:
                    break
                if r.id in dropped:
                    continue
                to_drop.append(r.id)
                dropped.add(r.id)
                surviving -= 1

        return [rid for rid in to_drop if self.store.delete(rid)]

    def forget_expired(
        self,
        ttl_by_kind: dict[str, float],
        *,
        now: float | None = None,
        keep_chains: bool = True,
        namespace: str | None = None,
    ) -> list[str]:
        """Retention policy: delete records whose kind has outlived its TTL (`ttl_by_kind` maps kind ->
        max age in DAYS, e.g. {"chat": 30, "note": 90}). This is age-based retention — the compliance
        dial ("we keep chat for 30 days") — distinct from `forget_decayed`, which is value-based bounding.

        Protections mirror the forgetting rules: supersession-chain members are kept (`keep_chains` —
        belief history is audit material), and user-confirmed or standing/pinned records never expire
        silently (an explicit `forget` outranks retention; a TTL should not). Returns the deleted ids,
        oldest first — the retention audit trail. No LLM."""
        now = now if now is not None else self._now()
        records = list(scan_records(self.store))
        pointed_to = {r.superseded_by for r in records if r.superseded_by is not None}
        expired = [
            r for r in records
            if r.kind in ttl_by_kind
            and (namespace is None or r.metadata.get("namespace") == namespace)
            and (now - r.created_at) > ttl_by_kind[r.kind] * 86_400.0
            and r.provenance != "user_confirmation"
            and not r.metadata.get("standing")
            and not (keep_chains and (r.superseded_by is not None or r.id in pointed_to))
        ]
        expired.sort(key=lambda r: r.created_at)
        return [r.id for r in expired if self.store.delete(r.id)]

    def forget(self, record_id: str) -> bool:
        """Delete one memory by id, repairing any supersession chain that runs through it.

        A record mid-chain may be the `superseded_by` target of older records; deleting it naively
        would make `_resolve_head` dead-end on a missing id (a query phrased like the old value
        resolves to nothing). Relinking those pointers to the deleted record's own successor keeps
        every chain walkable. Deleting the newest version makes the previous one current again, which
        undoes a wrong revision (`forget_matching` erases all versions instead). Explicit deletion ignores the forgetting protections on purpose —
        "forget this" from a user outranks retention policy."""
        target = self.store.get(record_id)
        if target is None:
            return False
        predecessors = [r.id for r in scan_records(self.store) if r.superseded_by == record_id
                        and r.metadata.get("namespace") == target.metadata.get("namespace")]
        for predecessor in predecessors:
            record = self.store.get(predecessor)
            if record is not None:
                record.superseded_by = target.superseded_by
                if record.superseded_by is None:
                    record.metadata = {k: v for k, v in record.metadata.items() if k != "superseded_at"}
                self.store.put(record)
        return self.store.delete(record_id)

    def forget_matching(
        self,
        query: str,
        *,
        min_relevance: float = 0.5,
        limit: int = 20,
        kind: MemoryKind | None = None,
        metadata_filter: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> list[MemoryRecord]:
        """Topic-level erasure (right-to-be-forgotten): delete every memory matching `query` at
        relevance >= `min_relevance` that also mentions it, returning the matched records as the audit
        trail. Relevance alone is not enough to delete on: with a semantic model unrelated text in the
        same language can pass 0.5. `related_to_topic` lists what is close but does not mention it.

        With `dry_run=True` nothing is deleted — the returned records are a reviewable preview, the
        safe default for agent-driven erasure. Deletion uses `forget`, so supersession chains stay
        walkable, and it bypasses the durability protections: an explicit "remove what you know
        about X" must also remove protected facts about X. No LLM."""
        near = self._near_topic(query, min_relevance=min_relevance, limit=limit, kind=kind,
                                metadata_filter=metadata_filter)
        matched = {r.id: r for r in near if mentions(query, r.content)}
        # Recall resolves an outdated belief to its current version. Erasing only that version would
        # leave the older ones in the store and bring the previous one back as current, so an erased
        # belief takes its earlier versions with it. They are part of the preview too.
        older: dict[str, list[MemoryRecord]] = {}
        for record in scan_records(self.store):
            if record.superseded_by is not None:
                older.setdefault(record.superseded_by, []).append(record)
        pending = list(matched)
        while pending:
            for record in older.get(pending.pop(), ()):
                if record.id not in matched:
                    matched[record.id] = record
                    pending.append(record.id)
        if not dry_run:
            for record_id in matched:
                self.forget(record_id)
        return list(matched.values())

    def _near_topic(self, query: str, *, min_relevance: float, **recall_kwargs: Any) -> list[MemoryRecord]:
        hits = self.recall(query, min_relevance=min_relevance, **recall_kwargs)
        return [h.record for h in hits if h.relevance >= min_relevance]

    def related_to_topic(self, query: str, *, min_relevance: float = 0.5, limit: int = 20,
                         kind: MemoryKind | None = None, metadata_filter: dict[str, Any] | None = None,
                         ) -> list[MemoryRecord]:
        """What `forget_matching` leaves alone: memories near `query` in meaning that do not mention it.
        A paraphrase can be among them, so an erasure preview should show them for the user to judge."""
        near = self._near_topic(query, min_relevance=min_relevance, limit=limit, kind=kind,
                                metadata_filter=metadata_filter)
        return [r for r in near if not mentions(query, r.content)]

    def consolidate(
        self,
        *,
        similarity_threshold: float = 0.95,
        now: float | None = None,
        keep_chains: bool = True,
        pool: int = 50,
        namespace: str | None = None,
    ) -> list[str]:
        """Extractive consolidation (no LLM): collapse near-**duplicate** memories — restatements of the
        *same* thing — keeping the single highest-value copy and dropping the redundant rest. This is the
        compression half of the medium/long tiers: a long conversation restates the same fact many times
        ("still targeting Sept 14", "launch is Sept 14", "Sept 14 is launch day"), which inflates storage
        and dilutes retrieval with copies. Distinct from supersession (which revises a *contradicted*
        belief) — this removes *redundancy*, not staleness.

        Extractive, not abstractive: it drops whole duplicate records rather than LLM-summarise them, so
        the zero-LLM-at-ingest wedge holds and every surviving memory keeps its real source/provenance.
        Greedy + conservative (the supersession lesson — over-merging destroys recall): representatives
        are chosen **highest-value first**, only cosine **>= `similarity_threshold`** (very near) is
        considered and only a true restatement (`textmatch.restates`: same values, scope and polarity) is
        merged, a user-confirmed copy is always the one kept, and supersession-chain members are left intact (`keep_chains`). Returns the dropped ids
        (audit trail). Run as a periodic maintenance pass; one pass merges clusters up to `pool` wide."""
        now = now if now is not None else self._now()
        records = list(scan_records(self.store, embedded_only=True))
        pointed_to = {r.superseded_by for r in records if r.superseded_by is not None}

        def in_chain(r: MemoryRecord) -> bool:
            return r.superseded_by is not None or r.id in pointed_to

        def absorbs(rep: MemoryRecord, other: MemoryRecord) -> bool:
            """Only a true restatement in the same scope is redundant: near-identical wording can carry
            a different port, project or approval."""
            return (
                _same_scope(rep, other)
                and (rep.kind == "commitment") == (other.kind == "commitment")
                and bool(rep.metadata.get("standing")) >= bool(other.metadata.get("standing"))
                and restates(other.content, rep.content)
            )

        # A user-confirmed copy outranks any other (dropping it would lose the authorisation), then
        # highest-value first: the copy we keep as the cluster representative.
        if namespace is not None:
            records = [r for r in records if r.metadata.get("namespace") == namespace]
        records.sort(key=lambda r: (r.provenance == "user_confirmation", self.memory_value(r, now=now)),
                     reverse=True)
        dropped: dict[str, None] = {}
        for rep in records:
            if rep.id in dropped or (keep_chains and in_chain(rep)):
                continue
            stored = self.store.get(rep.id)
            if stored is None or stored.embedding is None:
                continue
            near = self.store.search(
                stored.embedding,
                limit=pool,
                predicate=lambda r: r.id != rep.id and r.id not in dropped and _same_scope(rep, r),
            )
            for sim, other in near:
                if sim < similarity_threshold:
                    break  # search is sorted by similarity desc
                if (keep_chains and in_chain(other)) or not absorbs(rep, other):
                    continue
                dropped[other.id] = None

        return [d for d in dropped if self.store.delete(d)]

    def assemble(self, query: str, **kwargs: Any) -> str:
        """Prompt-ready context string (thin wrapper over `build_context`)."""
        return self.build_context(query, **kwargs).text


def _as_f32(embedding):
    """Store the embedding as a float32 numpy array, not a Python list[float]. Embeddings dominate the
    in-memory footprint and a list of floats costs ~32 B/value (PyObject + pointer) vs 4 B for float32
    — a ~7x reduction at 768 dims. Falls back to the list unchanged when numpy is absent. (SQLite
    persistence already stores float32 BLOBs; this fixes the in-memory side.)"""
    if embedding is None:
        return None
    try:
        import numpy as np
    except ImportError:
        return embedding
    return np.asarray(embedding, dtype=np.float32)


def _rerank_scores(reranker: Reranker, query: str, documents: list[str]) -> list[float] | None:
    try:
        scores = reranker.rerank(query, documents)
        if len(scores) == len(documents) and all(math.isfinite(s) for s in scores):
            return scores
    except Exception:
        pass  # The embedding scores remain available if the optional reranker fails.
    return None


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _clamp_importance(value: Any) -> int:
    try:
        n = int(round(float(value)))
    except (TypeError, ValueError):
        return 1
    return max(1, min(5, n))


def _normalize_provenance(value: str) -> MemoryProvenance:
    if value in MEMORY_PROVENANCE:
        return value  # type: ignore[return-value]
    allowed = ", ".join(MEMORY_PROVENANCE)
    raise ValueError(f"invalid memory provenance '{value}' (expected one of: {allowed})")


def _fmt_date(ts: float) -> str:
    """Render an epoch as a UTC date. UTC (not local) so event dates match the dataset's own
    timestamps and relative-time answers ("how many days ago") don't drift by a timezone offset."""
    return _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc).strftime("%Y-%m-%d")


def _relative_age(created_at: float, now: float) -> str:
    """Human relative age ("3w ago", "today") so a reader can answer "how long ago…" by reading,
    not by date subtraction — which a non-reasoning reader often gets wrong."""
    days = int((now - created_at) // 86_400)
    if days <= 0:
        return "today"
    if days < 14:
        return f"{days}d ago"
    if days < 60:
        return f"{days // 7}w ago"
    if days < 730:
        return f"{days // 30}mo ago"
    return f"{days // 365}y ago"


def format_record(
    record: MemoryRecord,
    *,
    max_chars: int = 600,
    include_provenance: bool = False,
    now: float | None = None,
) -> str:
    # Show the event date, plus its age relative to `now` when known (the temporal-reasoning anchor).
    date = _fmt_date(record.created_at)
    if now is not None:
        date = f"{date}, {_relative_age(record.created_at, now)}"
    body = " ".join(record.content.split())[:max_chars]
    if include_provenance:
        actor = f" | actor:{record.actor}" if record.actor else ""
        return (
            f"- [{record.kind}/{record.provenance} | imp{record.importance} | {date} "
            f"| id:{record.id[:8]}{actor}] {body}"
        )
    # Default line stays lean: importance is Midas's internal ranking signal, noise to the reader —
    # dropping it makes budget room for the date/age the reader actually uses.
    return f"- [{record.kind} | {date}] {body}"


def approx_tokens(text: str) -> int:
    """Crude token estimate (~1.3 tokens/word). Install tiktoken for exact counts."""
    return max(1, int(len(text.split()) * 1.3))
