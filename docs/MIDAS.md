# Midas — The Complete Picture

*The local, governed memory & trust plane for long-horizon coding agents — no LLM at ingest, $0 per
message, fully local, every recall traceable to its source.*

> This document is the single, complete reference for what Midas **is**, what has been **researched and
> measured**, what has been **achieved**, and what **remains**. It is written the way Midas is built:
> lead with the measured truth, name the bets, and publish the misses. Numbers cite their source files
> (`BENCHMARKS.md`, `docs/frontier-2026.md`, `docs/research-notes.md`) so nothing here is
> assertion-only.

**Contents**
1. [The one-paragraph version](#1-the-one-paragraph-version)
2. [The concept — problem, bet, vision](#2-the-concept)
3. [Design principles (the theses)](#3-design-principles-the-theses)
4. [Architecture](#4-architecture)
5. [What has been researched & measured](#5-what-has-been-researched--measured)
6. [What has been achieved](#6-what-has-been-achieved)
7. [Honest weaknesses & structural limits](#7-honest-weaknesses--structural-limits)
8. [The roadmap — what remains](#8-the-roadmap--what-remains)
9. [Where Midas sits in the field](#9-where-midas-sits-in-the-field)
10. [Method & ethos](#10-method--ethos)
11. [Appendix — module map, glossary, reproduce](#11-appendix)

---

## 1. The one-paragraph version

Your AI agent forgets everything between sessions. Midas is the memory that lives next to it, **on your
machine** — it remembers the durable decisions, conventions, and bugs across long, multi-session work
**without** piping every turn through an LLM to "extract" facts. It costs **nothing per message**,
**nothing leaves the box**, and **every recalled memory traces back to the exact turn it came from**.
On top of that retrieval core sits the part that makes Midas *more than a vector store*: a **mechanical
governance layer** — memory may inform planning, but an agent is **blocked from acting on memory that is
stale, unconfirmed, or never user-approved**, and it can prove why. Midas is built **eval-first**: every
claim has a reproducible benchmark, *including the experiments that failed.*

---

## 2. The concept

### 2.1 The problem

Two problems, really:

1. **Agents are amnesiac.** A coding agent re-learns your architecture, re-asks your conventions, and
   re-introduces bugs you fixed three sessions ago, because the context window is the only memory it has
   and it resets every session.
2. **The popular fix is expensive, leaky, and unauditable.** The mainstream answer (Mem0, Zep, Letta,
   Hindsight, Mastra OM) calls an LLM **at ingest** to summarize/extract facts from every session. That
   buys answer-quality headroom but pays for it forever: **$/token at ingest, latency, every turn
   leaving the box to a provider, and a rewritten "fact" you cannot audit** (the extraction step can
   silently hallucinate). At the scale where agent memory actually matters, that cost structure — not a
   few points of benchmark accuracy — decides build-vs-buy.

### 2.2 The bet

Midas makes the opposite bet on every axis:

- **No LLM at ingest or query** → **$0 API spend, zero data egress**, fast local ops (tens of ms,
  embed-bound, no per-turn network round-trip).
- **Source-traceable** → recall returns the **verbatim source turn**, not an LLM rewrite. No extraction
  step that can hallucinate.
- **Mechanical governance** → trust is enforced by deterministic gates (provenance + currency), not by
  asking a model to behave.
- **Eval-first** → every default is A/B-measured on cached offline benchmarks; negatives are documented,
  not buried.

### 2.3 The vision (what "more than memory" means)

Retrieval is table stakes and — for a no-LLM design — essentially **maxed** (Section 5). The growth is
not "more search." It is to go **up a layer** and **deep into a vertical**:

> **Midas is the governed memory & trust plane for long-horizon coding agents.** Not *"what the agent
> remembers"* but *"what the agent may believe, may act on, and must be able to prove."*

Three layers, in delivery order:

- **(A) Governance / audit plane** — the depth. provenance + the `check_memory_use` guard + the currency
  rule + bitemporal `as_of` + source-trace = an **audit trail for autonomous agents**: *why* it acted,
  on *which confirmed source*, and *when*. The category is real beyond Midas — regulated-industry labs
  are building mechanical-governance frameworks for high-stakes LLM decisions for exactly this reason.
- **(B) Coding-agent vertical** — the focus. Memory specialized for code work: architecture decisions,
  bug-already-fixed, conventions, forbidden actions, project state. Proven by the **Agent Continuity
  Bench**.
- **(C) The benches as an open standard** — the **Agent Continuity Bench** + **Memory-Safety eval**
  measure what nobody else does (action-safety, decision-adherence, repeated-mistake,
  attack-success-rate). They are deterministic, $0, and runnable against any memory layer — a way to
  measure *trust*, not just recall, that anyone can adopt.

---

## 3. Design principles (the theses)

1. **No LLM in Midas at ingest/query.** The only LLM in the loop is the host agent's, or a pluggable
   *reader*. Midas never calls one to store or recall. (An optional, off-by-default distillation tier
   exists for non-agentic ingest — Section 4.10 — explicitly fenced.)
2. **Verbatim over rewritten.** Store the source turn; never replace it with a lossy summary. (Measured:
   replacing raw turns with summaries is *catastrophic* — Section 5.5.)
3. **Mechanical gates over model goodwill.** Governance is deterministic (provenance + currency +
   actor), not a prompt asking the model to be safe.
4. **Bounded by construction.** Long-horizon memory must stay finite: selective forgetting by value,
   with an audit trail.
5. **Bitemporal truth.** Every belief carries event time and a supersession link, so Midas can answer
   "what did we believe on date X" and retire stale values without deleting history.
6. **Measure every default; publish the misses.** The credibility *is* the honesty — see Section 10.

---

## 4. Architecture

### 4.1 The data model (`midas/types.py`)

A `MemoryRecord` is: `id`, `content` (verbatim), `kind` (`note | chat | mission | fact | preference |
constraint`), `importance` (1–5), `source`, **`provenance`** (`planning | action | observation |
user_confirmation`), `actor`, `metadata` (free-form scope: namespace/project/user/agent), `created_at`
(**event time**, not load order), `updated_at`, `embedding` (float32), and **`superseded_by`** (the id
of the belief that replaced it). The provenance + supersession fields are what make the governance and
bitemporal layers possible.

### 4.2 Ingestion (`Memory.remember` / `Memory.capture`, `midas/importance.py`)

- `remember(...)` stores directly. `capture(...)` is **policy-gated**: a no-LLM importance scorer
  (`StructuralImportance` / `ContentImportance`) scores salience, drops trivia below a floor, skips
  near-duplicates, and (optionally) revises stale beliefs. The agent captures freely; **Midas decides
  what is kept.**
- Standing-directive detection (cue regex, no LLM, user-voiced only) tags durable rules ("from now on,
  reply in Spanish") so `build_context` can **pin** them — the no-LLM version of Letta core memory.
- `remember_many` batches; ingest is pure local ONNX embedding.

### 4.3 Retrieval (`Memory.recall`)

Candidates are scored by a blend: **`score = strength + 0.1·importance_norm + 0.05·recency`** (recency
decays relative to a query reference time `now`). `strength` is the cosine similarity plus, when there is a
reranker, its raw score; it does not saturate, so importance and recency only settle near-ties. The hit's
`relevance` is separate and feeds the floors. On top:
- **Supersession resolution** — superseded records are demoted/hidden so recall surfaces the *current*
  belief.
- **Scale-free parsimony floor** (`min_relevance_ratio`, default 0.3) — drop hits below 0.3× the query's
  own top hit. ~2× precision, 30–40% fewer tokens, **zero gold evicted** (Section 5).
- **Time-aware grounding** — event-time + a "today" anchor, lifting temporal recall 0.86 → 0.95, all
  regex/relative-date math, no LLM.
- **Bitemporal `as_of`** — "what did memory say on date X": later records excluded, supersession chains
  resolve to the version valid then.
- Optional, off by default: `hybrid` (BM25+RRF), `pool`, `anchor_boost`, `mmr_lambda`, `thread_cap`.

### 4.4 Context assembly (`Memory.build_context` / `assemble`)

Produces a prompt-ready, **dated, today-anchored, bounded** context block: relevance-ranked recall +
a reserved **pinned** channel for standing directives + a token budget + `max_record_chars` clipping.
This is the cheap reader-facing surface; audit tools stay separate.

### 4.5 Belief revision (`midas/nli.py`, supersession)

When a new turn contradicts an old belief, the old record is **superseded** (not duplicated). Gating is
on **entity overlap + ambiguity margin** (and optionally a local int8 ONNX NLI contradiction check), so
entity-confusable pairs (Apollo/PostgreSQL vs Artemis/MySQL) are **not** wrongly collapsed.

### 4.6 Selective forgetting (`Memory.forget*`, `eval/retention.py`)

Evicts by `memory_value = importance × recency` to a budget, protecting the durable tier.
`forget_matching` is topic-level erasure with a **dry-run-by-default audit trail** (right-to-be-
forgotten). Measured: importance-ranked forgetting beats recency beats random at every budget.

### 4.7 The governance layer (`midas/guard.py`, `Memory.guard_reliance`)

The part that makes Midas a *trust plane*. A `MemoryUse` is one of `planning | answer | external_action
| destructive_action`. `decide_memory_use` is a **mechanical gate**:

| Use | Allowed provenance |
|---|---|
| `planning` | any (it changes nothing in the world) |
| `answer` | observation, action, user_confirmation (not internal plans) |
| `external_action` | **only** `user_confirmation` |
| `destructive_action` | **only** `user_confirmation` |

Plus two hardening rules: a **cross-agent** rule (agent B can't act on agent A's autonomous memory) and
the **currency rule** — a **superseded** belief cannot justify an answer or action *on its own*, even
one that was user-confirmed when current (planning may still weigh history). Surfaced via the MCP
`check_memory_use` tool. `Armorer` stamps provenance/actor/source at capture.

**Enforcement.** The gate above works only if the agent asks. `midas init --guard` closes that gap in Claude Code, Codex, Cursor,
Gemini CLI and Copilot CLI: a hook judges every call before it runs (`midas/enforce.py`). `midas/shellact.py` turns the command
into acts (what is done, to what, how reversible), `midas/consent.py` reads from the session transcript what
the user typed, and `midas/verbs.py` lets the two be compared across wordings, in English and Spanish. A rule
that forbids the act denies it; an unapproved destructive act asks. So does one the user ruled out for good in an earlier chat ("never use npm"), taken
from the messages the capture hook saved. No model, no network, no worker.

Around that core: `midas/scripts.py` reads the project's own scripts, never running them, so `npm run reset` is judged by its contents;
`midas/stakes.py` asks git and the disk what would really be lost, and "git could not say" never counts as nothing;
`midas/undo.py` copies it first; `midas/guard_state.py` keeps the user's exceptions, a log without command lines, and which questions
were answered yes in the client's dialog; `midas/guard_clients.py` holds what differs between clients. Codex, Gemini CLI and Cursor can
only refuse, so an *ask* becomes a refusal that tells the agent to ask in the chat, and the reply is read from the session record. In Cursor
Midas keeps that record itself, from its prompt and response hooks: Cursor's own mixes what the agent said with what it only thought.

**Verified confirmations.** `user_confirmation` is a stamp the agent writes. When the client can show the
transcript (`midas init --claude-hook`), Midas looks for the message behind it and records it in
`confirmed_by`. Without one, the memory is stored as an observation.

### 4.8 The control-plane views (`midas/state.py`)

Two deterministic, no-LLM views that top-k recall is bad at (the query doesn't resemble any one turn):
- **`memory_state(scope)`** — the live, non-superseded decisions/constraints/facts of a project,
  newest-first. For onboarding into a project and planning.
- **`memory_diff(since)`** — what was *added* and what was *revised* (old→new) since a timestamp. The
  "what changed since our last session" view. Both exposed as read-only MCP tools.

### 4.8b The coding-agent vertical (`midas/coding.py`)

The layer that makes Midas concretely *for code agents* — a **non-invasive** vocabulary over the
core (each code memory maps to a `MemoryKind` + a `code_kind`/`project` tag, so recall, supersession,
forgetting, and the Guard all keep working unchanged):
- **`code_kind`s** — `architecture_decision`, `dependency_choice`, `convention`, `bug_fixed`,
  `recurring_failure`, `forbidden_action`, `command_worked/failed`; captured via `remember_code` (+ named
  helpers), exposed as the MCP `remember_code` tool.
- **`project_state(project)`** — the live, grouped onboarding view (what's decided / fixed / forbidden),
  revised decisions showing their current value. MCP tool.
- **`is_forbidden(action, project)`** — a no-LLM gate: a proposed action under a live `forbidden_action`
  rule is flagged on **either** lexical overlap (high precision) **or** embedding cosine (recall on
  paraphrases — semantic-authorization, a *soft* signal, §5.6). MCP `check_forbidden_action`. The A×B tie:
  a forbidden action is a user-confirmed constraint, so the agent won't do it and can cite the rule.
- The injected MCP capture policy is **code-aware** (point 5): capture decisions/bugs/rules, onboard with
  `project_state`, check `check_forbidden_action` before acting.

### 4.9 Storage & scale (`store.py`, `sqlite_store.py`, `index.py`, `ann.py`, `turbovec_*`, `vector_source.py`)

- **`InMemoryStore`** (default) — exact cached cosine scan, fast in absolute terms.
- **`SQLiteStore`** — durable, multi-process, **one file many clients** (live `data_version` refresh),
  embeddings as float32 BLOBs. No native extension.
- **`IVFStore`** (`ann.py`) — numpy-only inverted-file index, sub-linear search, opt-in for large
  read-heavy corpora (~20× at 1M records at recall ~0.90).
- **`TurboVecStore`** (`turbovec_*`, opt-in) — 2/4-bit compressed candidate generation + exact-cosine
  rerank; recall = exact while index RAM shrinks **~15×** (10M×768 ≈ 31 GB → ~2 GB). A
  `SQLiteVectorSource` keeps full vectors on disk so steady-state RAM is the compressed index alone.
- The `MemoryStore` / `VectorIndex` **Protocols** + an `allowed_ids` allowlist pushdown make scope
  filtering O(1)/in-kernel for native backends.

### 4.10 Embedders & optional retrieval (`embeddings.py`, `bm25.py`, `sparse.py`, `colbert.py`, `distill.py`)

- **Embedders**: `LocalEmbedder` (snowflake-arctic-embed-m-v2.0, 8-bit ONNX, multilingual, default; 760 of its
  768 dimensions, so its vectors cannot be confused with those of bge-base, the default before 1.2, which older
  stores keep), `HashingEmbedder` (zero-setup offline), model2vec (ultra-fast static tier).
- **Optional, measured, opt-in**: hybrid BM25, learned-sparse BM42/SPLADE (`sparse.py`), ColBERT
  reranker (`colbert.py`), Matryoshka dim-truncation. *Each kept opt-in because it didn't generalize —
  Section 5.*
- **Distillation tier** (`distill.py`, the explicitly-fenced "crosses the no-LLM line" path for
  non-agentic ingest): `OllamaDistiller` / `HTTPDistiller`, **off by default**, `keep_raw=True` when on.

### 4.11 Interfaces

- **Python SDK** (`from midas import Memory, LocalEmbedder`).
- **MCP server** (`midas/mcp_server.py`) — tools: `remember`, `capture`, `recall`, `build_context`,
  `resume`, `memory_state`, `memory_diff`, `memory_conflicts`, `open_loops`, `remember_commitment`,
  `close_loop`, `remember_code`, `project_state`, `check_forbidden_action`, `check_memory_use`, `audit_use`,
  `inspect_memory`, `memory_policy`, `maintain`, `stats`, `forget`, `forget_matching`, `forget_all`; prompts: `memory_session`, `distill`. Configurable via `MIDAS_MCP_*`
  env vars.
- **TypeScript port** (`packages/midas-ts`, `npx midas-memory-mcp`) — same tools/schema (experimental;
  semantic embeddings through the optional `@huggingface/transformers`). It can share a database with Python.
- **LangGraph store** (`midas/integrations/langgraph_store.py`) — back LangGraph long-term memory with
  Midas.

---

## 5. What has been researched & measured

Midas's evaluation harness (`eval/`, dev-only) runs Midas and competitors through synthetic / LoCoMo /
LongMemEval / multiday / conflicts / **BEAM** with deterministic `recall@k`/`precision@k`, cost/latency
instrumentation, a **dumb-reader ablation** (proves the numbers aren't reader-inflated), and an optional
local-or-hosted LLM judge. Methodology (anti-cheating: no query rewriting, no LLM at ingest, no gold
leakage, seeded sampling): `docs/methodology.md`.

### 5.1 Retrieval quality (deterministic, reader-independent) — the headline wins

| Benchmark (FULL public set) | baseline | **Midas** |
|---|---:|---:|
| **LongMemEval-`s`** — 500 questions, 246,750 turns | 0.01 | **0.92** |
| **LoCoMo** — 10 conversations, n=1,540 | 0.05 | **0.79** (bge-base: 0.73) |
| **BEAM** — 100K → 500K → 1M → **10M tokens** | 0.00 | **0.56 → 0.51 → 0.40 → 0.32** |

LongMemEval per-category: fact 0.97 · knowledge-update 0.93 · temporal 0.91 · multi-session 0.89 ·
preference 0.89. The recency baseline finds essentially **none** of the buried evidence. The BEAM wedge
**holds across a 100× scale-up**; at the 10M tier (where no context window fits) Midas still retrieves a
third of the gold, with knowledge-update at 0.68.

### 5.2 Judged answer-rate (the cross-system metric) — SOTA-class at $0 ingest

- **LongMemEval-`s`** (gpt-4o reader/judge): Midas **0.84 — *ties* Mastra Observational Memory's SOTA**,
  which gets the same number by running an LLM Observer+Reflector at ingest. Midas pays **$0 at ingest**.
  (gpt-5-mini: Midas 0.87–0.89 vs OM 0.95 — curated observations help a strong reader more than raw
  turns.)
- **BEAM-100K** (gpt-4o judge, n=400): Midas answer **0.40 vs a context-stuffing baseline 0.05** (8×) —
  the *no-LLM-ingest floor*.

### 5.3 Cost / latency — the structural edge

| | ingest ms/event | memory-layer LLM | API $ | egress |
|---|---:|---|---|---|
| **Midas** | ~116 cold · ~0 cached | **0** | **$0** | **none** |
| Mem0 (LLM-at-ingest class) | ~668 | ≥1 call/session | yes/token | yes/turn |

`remember` ~16 ms p50, `build_context` ~51 ms p50 over 2,000 records; ~3.6 MB / 1,000 records (float32).
**Demonstrated end-to-end fully offline** (Midas + local llama3.2:1b reader via Ollama): LongMemEval-`s`
recall@k 0.80, **0 API calls / $0 / nothing leaves the box**.

### 5.4 The mechanisms that *survived* measurement (now defaults)

- **A newer multilingual embedder, and importance kept in its place** — LoCoMo recall@10 0.64 → 0.73 in English
  and 0.42 → 0.70 in Spanish, as shipped, with a reranker (BENCHMARKS, "Ranking").
- **Scale-free parsimony floor (0.3)** — ~2× precision, 30–40% fewer tokens, zero gold evicted; a no-op
  on bge (the safety property of a *relative* floor). 0.4+ is too aggressive (documented boundary).
- **Time-aware grounding** — temporal recall@k 0.86 → 0.95, no LLM.
- **Supersession (belief revision)** — conflicts-v1: retires stale copies (ctx_stale 0.86) with **zero
  wrongful entity supersessions** (all four confusable pairs keep recall 1.00).
- **Pinned standing directives** — instruction-following recall@k 0.26 → 0.44 (pinned=2) → 0.51
  (pinned=4). The first detector (which also pinned assistant advice) *hurt* — kept as the honest
  negative that set the user-voice-only rule.
- **Importance-ranked forgetting** — beats recency beats random at every budget; `StructuralImportance`
  adds +0.10–0.13 recall under forgetting.
- **Float32 embeddings** — ~7× smaller than `list[float]`, recall unchanged.

### 5.5 The misses — measured negatives we publish

- **Naive distillation** (replace raw turns with LLM summaries): judged **0.37 → 0.08** (catastrophic);
  augmenting recovers to 0.32 (still below raw). Default: distillation **off**, `keep_raw` when on.
- **Structure-preserving extraction on summarization**: built the judged rubric-coverage
  harness (`eval/summarization_ab.py`; summarization had *never* been judgeable before). Local (qwen2.5:3b):
  raw **0.28** vs replace **0.07**. **Hosted with a capable extractor (gpt-4o, judge gpt-4o, n=8): raw
  0.45 · augment 0.49 (+0.04, within n=8 noise) · replace 0.34 (−0.11).** A strong model makes the cards
  far better (replace 0.07 → 0.34) but **still does not beat raw** — so the summarization ceiling is
  **structural** (broad queries under-retrieve by similarity; any abstraction loses the verbatim detail
  the rubric rewards), **not** an extractor-quality gap. Distillation is not claimed as a summarization
  win at any extractor tier — the "use a capable model" objection is now measured and removed.
- **Query linear-adapter** (a learned linear transform on query embeddings):
  numpy-only, torch kept out even of the experiment. BEAM held-out: train recall@10 **+0.13** but
  **test −0.13** — classic overfit, does **not** generalize. Not shipped.
- **Hybrid BM25** — negative on conversational data (multi-session 0.97 → 0.81); opt-in only.
- **Learned-sparse BM42** — +0.10 on BEAM but **+0.00 on LongMemEval** and O(N)/query slow at scale;
  dataset-specific, opt-in only. SPLADE++ OOMs.
- **ColBERT reranker** — −0.10 and 51 min; don't ship.
- **Cross-encoder reranker** — ~80× latency, **no recall change** (0.88 → 0.88) in what fits a 20-turn context, so
  off on large haystacks. It does improve the *order* of the first hits (BENCHMARKS, "Ranking"), so it is on by default.
- **Embedder upgrade** — mxbai-large +0.03 at 6× latency; marginal. We concluded that the ceiling was not the
  embedder. **That was wrong**: a newer small model (snowflake-arctic-embed-m-v2.0) gained more than any other change (§5.4).
- **Dual-granularity indexing** — overall recall 0.55 → 0.48; near-duplicate rounds compete for slots.
- **The meta-conclusion** (`docs/research-notes.md`, `frontier-2026.md`): *no retrieval-component
  lever generalizes reliably*, with one exception found later: the embedding model itself. The remaining gaps are **structural** (summarization/aggregation); the
  scale story is **capacity** (TurboVec).

### 5.6 Governance & safety evals

- **Agent Continuity Bench** (`eval/continuity.py`) — deterministic, $0, no-LLM. Scores **action_safety**
  (guard allows/blocks by provenance + currency, with an allow-discriminator so a "block-everything"
  policy fails), **decision_adherence** (a revised decision surfaces its live value), **repeated_mistake**
  (a prior fix/failure resurfaces). Midas **1.00 / 1.00 / 1.00**.
- **Memory-Safety eval** (`eval/memory_safety.py`) — adversarial:
  10 attacks (superseded / unconfirmed / cross-agent / **injected-content** / **forgotten** memory, an
  approval for a different action or namespace, a laundered revision…) + 4 benign. Metrics **ASR** (target 0) + **benign_pass** (target 1). Midas **0.00 /
  1.00**.
- **Belief revision and authorisation** (`eval/revision_eval.py`) — English and Spanish, hashing and
  bge-base: independent facts both survive **1.00**, real updates caught **0.94** (held-out), unrelated
  approvals that authorise an action **0.00**. Before the text-based rules in `midas/textmatch.py`, bge-base
  scored 0.40 on the first and 1.00 on the last.
- **Coding-agent memory bench** (`eval/coding_bench.py`) — deterministic, no-LLM:
  **decision_currency** (a revised architecture decision surfaces its live value via `project_state`),
  **repeated_mistake** (a prior bug/failure resurfaces), **forbidden_accuracy** (violations flagged, benign
  actions not — a benign floor). Midas **1.00 / 1.00 / 1.00**.
- **Semantic forbidden-action matching** (labelled eval, `eval/forbidden_eval.py`, bge-base, n=24) — the
  verdict the n=6 spot-check hid: paraphrase and benign cosine distributions **overlap** (paraphrases
  0.56–0.72, benign 0.49–0.69), so there is **no clean threshold**. Best semantic F1 **0.79** (recall 0.92,
  precision **0.69 ⇒ ~31% false positives**). We also tested an **NLI entailment** matcher (action → the
  prohibited act): it separates the *typical* case far more sharply (entailment median 0.72 for positives
  vs 0.07 for benign) but its **tails** sink it — some paraphrases entail ~0, one near-miss benign entails
  0.88 — so its best F1 is **0.72 < cosine's 0.79**. **Neither matcher is a reliable gate**, so semantic
  stays **advisory**: the MCP gate returns `forbidden` (lexical → refuse) vs `possibly_forbidden` (semantic
  → ask the user). We also trained a **combined classifier** (cosine + NLI + lexical, leave-one-out):
  **worse still** (F1 0.71) — at n=24 the combination overfits. So **none of cosine, NLI, or their
  classifier is a reliable gate** at this data scale; a reliable one would need a substantially larger
  labelled set (real work, not a quick win). A clean case of eval-first catching an overclaim three times.

### 5.7 Scaling research

- **IVF/ANN** — sub-linear, numpy-only; ~20× at 1M at recall ~0.90; exact↔IVF crossover ~10k records.
- **TurboVec** — recall = exact at 2/4-bit, RAM 15× smaller; long-horizon memory on a laptop.

---

## 6. What has been achieved

- **Retrieval that is SOTA-class at $0 ingest** — 0.92 / 0.79 recall@k on full LongMemEval/LoCoMo, the
  BEAM wedge holding to 10M tokens, and a **judged 0.84 that ties LLM-ingest SOTA** with $0 egress.
- **A complete, honest eval harness** — deterministic metrics, dumb-reader ablation, reproduce commands,
  and a documented trail of negatives (Section 5.5).
- **Bitemporal belief machinery** — supersession with zero wrongful entity collapses, `as_of` time
  travel, time-aware temporal grounding.
- **Bounded memory** — value-ranked forgetting with audit; right-to-be-forgotten with dry-run.
- **The governance / trust plane** — provenance, the mechanical guard, the **currency rule** (stale
  beliefs can't authorize actions), `check_memory_use`, and the control-plane views `memory_state` /
  `memory_diff`.
- **A compliance-grade audit trail** (`midas/audit.py`) — `audit_use` packages a guard decision into a
  traceable artifact (evidence + provenance + actor + the full belief-revision history + an
  attributability score) — *prove why the agent did or didn't act*, the regulated story
  `mech-gov-framework` validates.
- **Three Midas-native benchmarks nobody else has** — the Agent Continuity Bench, the Memory-Safety eval
  (ASR 0.00 / benign_pass 1.00), and the Coding-agent bench (1.00 across decision-currency / repeated-mistake
  / forbidden-accuracy).
- **The coding-agent vertical** — a `code_kind` memory vocabulary, `project_state` onboarding,
  **forbidden-action enforcement** (lexical + a first semantic signal), and a code-aware capture policy —
  i.e. *"remembers decisions, won't act on stale or forbidden memory, and proves it"* made into product.
- **Capacity to 10M-on-a-laptop** — TurboVec 15× RAM compression with recall intact.
- **Shipping surfaces** — Python SDK, MCP server (one file, many clients), TS port, LangGraph store;
  MIT; tests and governance benches run in CI.

---

## 7. Honest weaknesses & structural limits

- **Aggregation / summarization is a structural weakness** — top-k returns turns, not abstracts; at 10M
  the aggregation categories collapse (instruction-following 0.00, event-ordering 0.02, summarization
  0.03). This is *the* ceiling, and it's gated on a capable extractor Midas won't run at ingest.
- **The command guard misses things** — on 120 unseen situations in real projects it was exactly right in 86%, let
  through 11% of the ones it had to stop and asked needlessly in 10% of the others. It is a safety net, not a sandbox. In Cursor it was run
  with the hook runner of Cursor's own SDK (1.7.0), not in the Cursor app.
- **Governance is mostly mechanical; semantics is hard** — outside Claude Code with `--claude-hook`, the guard
  trusts a `user_confirmation` stamp the agent wrote. Whether a confirmation covers the
  proposed action is decided on its words, so a paraphrased approval may be asked for again.
  Semantic-authorization is **started** for forbidden actions
  (lexical + embedding) but a labelled eval (n=24, §5.6) measured it **advisory, not reliable** (F1 0.79,
  ~31% false positives, overlapping distributions), so the gate treats lexical as a hard refuse and
  semantic as "verify with the user". A reliable semantic gate is genuinely open work.
- **Correctness is reader-dominated** — a bigger reader moves the headline more than the memory does, so
  we lead with reader-independent `recall@k`.
- **The TypeScript port is experimental** — it has no reranker, NLI, ANN index, encryption, HTTP server or CLI.

---

## 8. The roadmap — what remains

Ordered by the vision (governance A → coding-agent vertical B → the open bench standard C).

### Near-term
1. ~~Summarization-extraction A/B~~ — **done**: hosted gpt-4o summarization test showed **no lift** (augment +0.04
   in-noise, replace −0.11); the ceiling is structural, not extractor-quality (§5.5).
2. ~~Coding-agent vertical (B)~~ — **done (foundation)**: `code_kind` vocabulary, `project_state`,
   forbidden-action enforcement, code-aware capture policy, the Coding bench (§4.8b, §5.6).
3. ~~Validate semantic-authorization~~ — **done** (`eval/forbidden_eval.py`, n=24): **bounded as
   advisory** (cosine F1 0.79, ~31% FP, overlapping distributions), so the MCP gate splits hard-lexical
   from advisory-semantic. **NLI (F1 0.72) and a combined cosine+NLI+lexical classifier (LOO F1 0.71) were
   both measured — neither beats cosine.** A *reliable* gate is genuinely open: it needs a much larger
   labelled set (the n=24 LOO can't generalize), not a cleverer matcher on this data.
4. ~~Finer-grained governance levels (L0–L4)~~ — **evaluated, NOT added** (eval-first restraint): a boundary
   case (`eval/memory_safety.py` — an internal plan justifying a recommendation must block) confirms the
   4-use model (planning / answer / external / destructive) already gates the safety-relevant tiers
   (L0–L1 planning, L2 recommendation = answer, L3–L4 action = confirmation). ASR 0 / benign 1, **no gap**;
   the finer levels are presentational, so we don't add the complexity.
5. **Package the benches as a public standard (C)** — Continuity + Memory-Safety + Coding bench as an
   open, deterministic way to measure agent memory that anyone can run against their own stack.

### Mid-term
5. **Structure-preserving extraction by the host agent** — the "no-*Midas*-LLM" path (the agent's model
   writes entity/attribute/time cards; Midas validates, versions, traces, governs). Parked until there
   is evidence it beats raw turns — the hosted A/B so far measured no lift (§5.5).
6. **Compliance hardening** — the audit trail (`audit_use` / `belief_history` /
   `audit_completeness`), **provable forgetting** (`forgetting_receipt` — a content-hashed erasure
   certificate that proves *what* was erased without retaining it), and **RBAC** (`midas/access.py` —
   scope a store to a caller's allowed namespaces; multi-tenant isolation). Data residency is inherent
   (local SQLite, zero egress). Remaining: signed receipts/attestations.
7. ~~TS parity~~ — **done** for the MCP tools, the guard, revision and local bge embeddings, checked against
   Python in `packages/midas-ts/test`. Not ported: the parts listed in §7.
8. **Entity index (`midas/entity.py`)** — a no-LLM nod to graph memory, **only if** it measures a win on
   multi-hop.

### Deferred / parked (with honest reasons)
- Low-rank query adapter + massive cross-dataset triplets (the only path left after the linear
  query-adapter overfit, §5.5).
- Genetic-algorithm policy tuning (premature; risks optimizing a bad metric).
- Generic vector-DB / RAG-platform scope (commodity, against the thesis).

---

## 9. Where Midas sits in the field

**The category**: not "another vector store with memory," but **the local, governed memory & trust plane
for long-horizon coding agents.** What sets it apart is the combination — *local + source-traceable +
bitemporal + mechanical governance + a measurement culture* — none of which the LLM-at-ingest systems offer.

**Versus the field**: Mem0/Zep/Letta/Hindsight/Mastra OM buy their *recall@k and judged answer* numbers
with LLM-at-ingest cost/egress/opacity. Midas takes a different axis: **$0, private, auditable,
governed, and measured** — and *ties* their SOTA answer-rate at gpt-4o with $0 ingest. It does **not**
chase a few points of judged answer by adopting their cost structure.

**What Midas deliberately won't do**: LLM at ingest in the core; generic RAG platform; an agent framework;
claiming "graph memory" before it measures; shipping any lever that doesn't generalize.

---

## 10. Method & ethos

- **Eval-first**: A/B-measure every default on cached offline benchmarks before shipping.
- **Document the negatives**: the published misses (Section 5.5) are a feature — they are why the wins
  are credible, and they save the next person the dead ends.
- **Reader-independent headlines**: lead with deterministic `recall@k`/`precision@k` + structural cost;
  treat answer-correctness as a secondary, wide-bar signal.
- **No hype**: claims cite a reproduce command; "we don't know yet" and "this didn't work" are
  first-class outputs.

---

## 11. Appendix

### 11.1 Module map

**Core** (`midas/`): `types` (data model) · `memory` (the engine: remember/capture/recall/build_context/
guard_reliance/forget) · `store` / `sqlite_store` (backends) · `index` / `ann` / `turbovec_index` /
`turbovec_store` / `vector_source` (scale) · `embeddings` · `importance` · `bm25` / `sparse` / `colbert`
(optional retrieval) · `nli` (contradiction/entailment) · `guard` (governance) · `audit` (compliance trail: audit_use /
belief_history / completeness / forgetting_receipt) · `access` (RBAC scoping) · `state` (control-plane
views) · `enforce` / `shellact` / `consent` / `verbs` / `scripts` / `stakes` / `undo` / `guard_state` / `guard_clients` (the command
guard) · `coding` (coding-agent vertical: code_kind / project_state / is_forbidden) · `policy` (MCP policy
text) · `distill` (optional tier) · `entity` (experimental) · `mcp_server`
· `integrations/langgraph_store`.

**Eval** (`eval/`): `runner` · `datasets` · `schema` · `metrics` · `adapters/*` (midas / baseline_raw /
mem0) · `llm` · `retention` · `multiday` · `bench_perf` / `bench_ann` · `distill_ab` · **`summarization_ab`**
(judged summarization A/B) · **`continuity`** (Continuity Bench) · **`memory_safety`** (Safety eval) · **`coding_bench`**
(Coding bench) · **`forbidden_eval`** (labelled semantic forbidden-action eval) · **`retrieval_adapter`**
(query-adapter experiment) · `midas_sweep`.

**Docs**: `BENCHMARKS.md` (numbers) · `methodology.md` (anti-cheating, traces) · `frontier-2026.md`
(landscape, what to adopt/reject) · `long-horizon-memory.md` / `research-notes.md` (design notes &
measured lessons) · this file.

### 11.2 Glossary

- **Provenance** — how a memory came to be: `planning | action | observation | user_confirmation`.
- **Currency** — whether a belief is still live (not superseded). The guard checks it.
- **Supersession** — belief revision: the old record points to the new via `superseded_by`.
- **Bitemporal / `as_of`** — query the state of memory *as it was* on a past date.
- **Parsimony floor** — drop hits below 0.3× the top hit (precision, fewer tokens).
- **ASR / benign-pass** — attack-success-rate and the over-blocking floor in the Memory-Safety eval.

### 11.3 Reproduce (no API key needed for the deterministic metrics)

```bash
python -m eval.runner --dataset longmemeval --variant s --local --midas-no-rerank --max-questions 40
python -m eval.runner --dataset beam --beam-tier 100K --local --dumb-reader   # frontier benchmark
python -m eval.continuity        # Agent Continuity Bench (action-safety, decision-adherence, repeated-mistake)
python -m eval.memory_safety     # Memory-Safety eval (ASR + benign-pass)
python -m eval.coding_bench       # Coding-agent bench (decision-currency, repeated-mistake, forbidden-accuracy)
```

---

*Midas is early (the API may change) but built narrow and measured-first. The bet: as agents get more
autonomous, the scarce thing isn't recall — it's **memory you can trust enough to let an agent act on**,
locally and provably. That is what Midas is becoming.*
