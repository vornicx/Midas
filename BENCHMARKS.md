# Midas Benchmarks

Honest, reproducible benchmarks for the Midas agentic-memory SDK. Every number here comes from a
real run with the command to reproduce it. We deliberately **lead with reader-independent metrics**
(retrieval + cost) and treat end-to-end answer correctness as a secondary, noisy signal — see
[`docs/methodology.md`](docs/methodology.md) for why that is the honest choice, not a convenient one,
plus the verbatim MCP policy, failure-case traces, and how conflicting memories are handled.

## TL;DR

Midas isolates and wins the two axes that actually measure a *memory layer* (as opposed to the
reader LLM stacked on top):

- **Retrieval** — on the **full** LongMemEval-`s` set (evidence buried among distractors, all 500
  questions), Midas retrieves the supporting turns at **recall@k 92%** vs a recency-window
  baseline's **1%**.
- **Cost** — Midas does **0 LLM calls, $0 API spend, and 0 data egress at ingest** (local embeddings
  only), versus LLM-at-ingest memory systems that call an LLM per session to extract facts.

## 1. Retrieval quality — `recall@k` + `precision@k` (deterministic)

| dataset | loader | what it stress-tests |
|---|---|---|
| `synthetic-v0` | `eval.datasets.synthetic` | needles in chatter; offline, zero setup |
| `locomo10` | `eval.datasets.locomo` | real long conversations (LoCoMo) |
| `longmemeval-{s,m,oracle}` | `eval.datasets.longmemeval` | buried evidence, multi-session, temporal (ICLR 2025); use [cleaned HF release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) → `data/longmemeval_s.json` |
| `multiday-v1-adversarial` | `eval.datasets.multiday` | evolving facts, stale answers, unanswerable Qs |
| `conflicts-v1` | `eval.datasets.conflicts` | near-duplicates, temporal conflicts, entity-confusable pairs |

All loaders share one schema (`eval/schema.py`); the same runner, multiday, and retention harnesses apply.

Fraction of gold supporting turns retrieved into the context. Fully deterministic (local embeddings,
no LLM), so it reproduces exactly.

| dataset | setting | baseline-raw | **Midas** |
|---|---|---:|---:|
| **LongMemEval-`s`** (FULL set: 500 questions, 246,750 turns ingested) | n=500, bge-base, no rerank, seed 0 | 1% | **92%** |
| **LoCoMo** (FULL public set: 10 conversations, 5,882 turns) | n=1,540, current default model, no rerank, seed 0 | 5% | **79%** |

Across **both** full datasets Midas retrieves the supporting turns at **79–92%** while a recency
window gets **≤5%** — the wedge holds beyond a single benchmark, with **no sampling caveat left**:
these are the complete public question sets. LongMemEval, BEAM and every other section that does not say otherwise were measured
with bge-base, the default before 1.2 (LoCoMo with it: 73%).

> **Correction (2026-06-10).** An earlier version of this table reported LoCoMo recall@k **85%**
> on an n=50 sample. That number does **not reproduce** against the publicly downloadable
> `locomo10.json` with the documented config — we verified it isn't code drift by re-running the
> v0.0.1 harness on today's dataset (same result). Re-measuring end to end also exposed that the
> runner's old LoCoMo-specific `min_relevance=0.75` floor — tuned on that early sample — prunes
> most gold turns on the full set (recall@k **18%** with it, **73%** without), so it has been
> removed; the SDK's scale-free ratio floor replaces it. That figure is for bge-base; the table has the current model. Both are the full public set,
> nothing held out, reproducible with the command below.

On the full LongMemEval-`s` set the per-category recall@k is strong across the board: fact **97%**
(n=126) · knowledge-update **93%** (n=78) · temporal **91%** (n=133) · multi-session **89%**
(n=133) · preference **89%** (n=30). A recency window finds essentially **none** of the buried
evidence; Midas finds ~9 in 10 — exactly the multi-session setting where retrieval quality decides
whether the answer is even *possible*. (Full-run cost, measured on the same CPU box: 246,750 turns
ingested at ~61 ms/event, ~30 ms/query, zero LLM calls and $0.)

The harness also reports **`precision@k`**: the fraction of retrieved source turns that are actually
gold supporting evidence. This is the false-positive stress metric for agent loops: a memory layer can
hit the buried fact and still hurt the agent if it packs tempting distractors beside it. Use
`--trace-questions --trace-snippets` to publish concrete gold-vs-retrieved examples, including failure
cases.

### Dumb-reader ablation — proving the numbers aren't reader-inflated

A standing critique of memory benchmarks is that a capable reader does "heroic recovery", making weak
retrieval look strong. The `--dumb-reader` flag adds a **deterministic extractive reader** (no LLM):
it picks the single retrieved turn with the most content-word overlap with the question and scores it
against gold (verbatim hit = 100%, else token F1). It cannot reason, combine turns, or paraphrase — so
`answer_dumb` can only move with retrieval quality:

| dataset (offline, hashing embedder) | adapter | recall@k | answer_dumb |
|---|---|---:|---:|
| synthetic-v0 | baseline-raw | 50% | 38% |
| synthetic-v0 | **Midas** | **100%** | **100%** |
| conflicts-v1 | baseline-raw | 78% | 49% |
| conflicts-v1 | **Midas** | **100%** | 82% |

`answer_dumb` tracks `recall@k` for both systems — the gap between systems is the memory layer, not
the reader. See [docs/methodology.md](docs/methodology.md) for the per-question failure cases this
ablation exposes (the dumb reader quoting a stale repetition is the best argument for supersession).

```bash
python -m eval.runner --dataset synthetic --dumb-reader
python -m eval.runner --dataset conflicts --dumb-reader --midas-supersede
```

**Time-aware retrieval (LLM-free).** Memories carry real **event time** (parsed from the dataset's
session timestamps), so recency and chronological context reflect *when things happened*, not load
order — the bitemporal signal long-horizon memory needs. Turning it on lifts **temporal recall@k
86% → 95%** (n=40, A/B via `--midas-no-time`), in line with the LongMemEval paper's +7–11% for
temporal handling — but done with regex/relative-date math, **not** an LLM, preserving the no-LLM
ingest/query edge. (fact dips 92% → 89%, within n=13 noise and with no effect on fact *answer*.)

```bash
# reproduce (deterministic; downloads LongMemEval-s on first run)
# Dataset: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
# Place longmemeval_s_cleaned.json at data/longmemeval_s.json (or use --longmemeval-path)
python -m eval.runner --dataset longmemeval --variant s --local \
  --local-max-text-chars 600 --local-batch-size 16 --midas-no-rerank \
  --max-questions 500 --limit 20 --seed 0      # full set; ~4 h cold on a modest CPU box

# LoCoMo, FULL public set (download data/locomo10.json from github.com/snap-research/locomo)
python -m eval.runner --dataset locomo --max-convs 10 --local --midas-no-rerank --seed 0
```

### Context parsimony — a scale-free relevance floor (default on)

A memory layer can hit the buried fact and still hurt the agent by packing distractors beside it —
our `precision@k` hovered at 6–16% because recall-tuned top-k retrieval drags in topically-near
noise. The fix that survived measurement: drop any hit whose relevance is **< 0.3× the query's own
top hit** (`min_relevance_ratio`, default 0.3, `0` disables). Being *relative*, it transfers across
embedders — unlike an absolute floor, whose useful value depends on each embedder's cosine scale.
Measured (deterministic, dumb-reader):

| dataset (hashing) | recall@k | precision@k | avg_tokens |
|---|---:|---:|---:|
| synthetic — off → **0.3** | 100% → **100%** | 15% → **20%** | 102 → **87** |
| conflicts — off → **0.3** | 100% → **100%** | 8% → **18%** | 207 → **121** |
| multiday — off → **0.3** | 100% → **100%** | 9% → **16%** | 174 → **126** |

Zero gold evicted anywhere, ~2× precision, ~30–40% fewer context tokens. On LongMemEval-`s`
(bge-base, n=40) it is a measured **no-op** (recall@k 95% and tokens identical) — bge's compressed
cosine scale keeps everything above 0.3× the top hit, which is exactly the safety property a
*relative* floor buys. The honest boundary: **0.4+ is too aggressive** — it evicts multiday's buried
low-similarity update (recall@k 100% → 80%), the same failure mode that keeps hybrid opt-in. So the
default stays at the measured-safe 0.3.

```bash
python -m eval.runner --dataset multiday --dumb-reader --midas-supersede \
  --midas-min-relevance-ratio 0   # the A/B: disable the floor
```

### BEAM — the 10M-token frontier benchmark (first results)

[BEAM](https://arxiv.org/abs/2510.27246) (ICLR 2026) is the field's successor to LoCoMo/LongMemEval:
coherent conversations at **128K–10M tokens** where context-stuffing is physically impossible, with
ten memory abilities and `source_chat_ids` evidence — so the deterministic `recall@k` applies (see
[`docs/frontier-2026.md`](docs/frontier-2026.md) for the landscape). Full tiers measured so far
(every conversation, every question; bge-base, no rerank, seed 0, no pinning — the conservative
config):

| BEAM tier (deterministic recall@k) | turns ingested | n | baseline-raw | **Midas** |
|---|---:|---:|---:|---:|
| **100K** (20 conversations) | 5,732 | 400 | 0% | **56%** |
| **500K** (35 conversations) | 38,058 | 700 | 0% | **51%** |
| **1M** (35 conversations) | 74,630 | 700 | 0% | **40%** |
| **10M** (10 conversations) | 208,696 | 200 | 0% | **32%** |

**All four tiers, complete.** The wedge holds across a **100× scale-up** (56% → 51% → 40% →
32% — graceful degradation while the recency baseline stays at literal zero at every tier). At
the 10M tier — the regime where "no context window is large enough and only a real memory
architecture works" — Midas still retrieves a third of the gold evidence, with knowledge-update
holding at **68%** and extraction at 55%. The belief categories degrade slowest across the whole
series: knowledge-update 89% → 76% → 73% → **68%** · contradiction 80% → 80% → 60% →
48%. Ingest stays embed-bound throughout (~100–140 ms/turn, **0 LLM calls, $0, zero egress**):
the entire 10M tier — 208,696 turns — ingested for **hours of local CPU**, where an LLM-at-ingest
pipeline pays for ten million tokens of extraction *per conversation*. The honest weak side
scales too: the aggregation abilities collapse at 10M (instruction-following 0% · event-ordering
2% · summarization 3%) — whole-conversation abilities that top-k retrieval cannot cover by
construction.

Per-category recall@k tells an honest structural story. Midas is strongest exactly where its
belief machinery lives — **temporal 90% · knowledge-update 89% · contradiction-resolution
80%** — mid on retrieval breadth (preference 65% · extraction 60% · multi-session 51%), and
weak on the aggregation abilities (**instruction-following 26% · event-ordering 24% ·
summarization 18%**), which need *the whole conversation*, not the top-k turns — the documented
cost of the no-LLM/no-summarization trade. A recency window retrieves **0% across every
category**: at these scales there is no naive fallback. The 1M and 10M tiers are next (ingest is
embed-bound, so the 10M tier costs hours of local CPU — not the dollars-per-conversation an
LLM-at-ingest pipeline pays there).

**Indexing granularity — round-level is a measured trade-off, not a default.** Both LongMemEval
and BEAM's own LIGHT method index at sub-session granularity (rounds / LLM key-value pairs), so we
tested indexing user+assistant **rounds** instead of single turns (`--beam-merge-rounds 2`). Cleanly
isolated against a char-cap control (the cap 600→1200 was a **null result** — turns fit in 600):
round-level **lifts the aggregation categories** (instruction-following recall@k **28% → 53%**,
summarization 18% → 23%, precision@k 6% → 8%) but **hurts the precise-single-turn belief
categories** (temporal 90% → 79%, knowledge-update 86% → 75%, contradiction 77% → 72%),
overall recall flat. Merging dilutes the exact dated-fact signal that the belief categories — our
strength — depend on. So it stays opt-in (off by default). The obvious synthesis — a *dual-granularity* index (turns
**and** rounds together, `--beam-dual-rounds 2`) — is a **measured negative**: overall recall@k
55% → **48%**, instruction 28% → **17%** (worse than either alone), because a round and its
turns are near-duplicates that compete for the same top-k slots and displace diverse evidence. The
useful lesson: LIGHT's gains are **not** about granularity (all three forms now tested) but about
LLM **distillation** — compact, high-signal key-value records that *replace* raw turns, not a
coarser index added on top. That points squarely at agent-driven distillation (the host LLM, $0 to
Midas), not more retrieval granularity.

**Judged answer-rate (gpt-4o judge — the competitors' protocol).** Beyond deterministic `recall@k`,
a first judged run on BEAM-100K (n=400, reader `gpt-4.1-mini`, judge `gpt-4o` — the same judge class
Mem0/Hindsight report against): **Midas answer 40% vs a context-stuffing baseline 5%** (8×). The
answer rate tracks retrieval — knowledge-update 53% · information-extraction 60% · temporal 50% ·
multi-session 47% · contradiction 33% · event-ordering 0% (the retrieval-weak category). This is
the **no-LLM-ingest floor**: raw turns, $0 at ingest, no distillation. Honest scope: the rubric-only
categories (instruction / preference / summarization) are graded upstream against rubrics, not a
reference string, so they are outside this answer metric; and the comparison to Mem0's 64.1 / 48.6
(BEAM-1M / 10M) is **not** apples-to-apples — those are larger tiers run by full LLM-at-ingest systems.
The point of this number is the *floor it sets at $0 ingest*.

**Does distillation lift that floor? Measured — and naive distillation does NOT (judged A/B).** We
built the distillation tiers expecting LIGHT/Mem0's ingest-side gains; the honest measurement says a
*naive* pass (a simple "compress these turns into facts" prompt, gpt-4.1-mini, batched) hurts:

| BEAM-100K, 5 conversations, judged answer | overall | knowledge-update | multi-session |
|---|---:|---:|---:|
| raw turns | **37%** | 70% | 30% |
| distilled, **replacing** turns | **8%** | 0% | 0% |
| distilled, **augmenting** turns (`keep_raw`) | 32% | 70% | 40% |

Distilling *to replace* raw turns is **catastrophic** (−29 points): lossy summaries drop the temporal
sequence and changed values that knowledge-update / temporal / multi-session questions need.
*Augmenting* (keep the raw turns, add the facts) recovers the lost categories but the extra facts add
enough noise to stay slightly below raw. So `keep_raw=True` is the measured-safe default, and the
real takeaway is sharper than "distillation helps": **the frontier's lift requires *sophisticated*,
structure-preserving extraction** (key-value with entity/attribute/time, capable models — LIGHT uses
a 32B model with key-value indexing), not a generic summarization pass. That is future work, not a
shipped win — and exactly the kind of result the eval-first discipline exists to surface.

```bash
JUDGE_PROVIDER=openrouter OPENROUTER_API_KEY=... python -m eval.distill_ab --convs 5 --batch 40
JUDGE_PROVIDER=openrouter OPENROUTER_API_KEY=... python -m eval.distill_ab --convs 5 --batch 40 --keep-raw
```

```bash
JUDGE_PROVIDER=openrouter OPENROUTER_API_KEY=... python -m eval.runner --dataset beam \
  --beam-tier 100K --max-convs 20 --local --midas-no-rerank --judge \
  --reader-model openai/gpt-4.1-mini --judge-model openai/gpt-4o --max-questions 400 --seed 0
```

**Pinned standing directives (measured fix for the instruction gap).** A durable user rule
("from now on, reply in Spanish") applies to *every* turn yet is semantically unrelated to most
queries, so relevance-ranked recall structurally misses it. Midas now detects standing directives
at ingest (cue regex, no LLM, user-voiced turns only) and `build_context` pins up to
`MIDAS_MCP_PINNED` of them into every context — the no-LLM version of Letta's always-in-context
core memory. Measured on BEAM-100K (full tier): **instruction-following recall@k 26% → 44%**
(pinned=2, the default) **→ 51%** (pinned=4), overall 56% → **58%**, no real regression
elsewhere (extraction −3 points, within noise). The first iteration of the detector — which also
pinned assistant-voiced advice — *hurt* across the board (overall 50%, instructions 21%) and is
kept as the honest negative that set the user-voice-only rule.

```bash
python -m eval.runner --dataset beam --beam-tier 100K --max-convs 20 --local \
  --midas-no-rerank --dumb-reader --seed 0 --midas-only --midas-pinned 4   # the A/B
```

```bash
# data/beam/100K.parquet from https://huggingface.co/datasets/Mohammadta/BEAM
python -m eval.runner --dataset beam --beam-tier 100K --max-convs 20 --local \
  --local-max-text-chars 600 --midas-no-rerank --dumb-reader --seed 0
```

### Ranking — is the answer among the first hits?

`recall@k` above fills a 1,024-token context (about 40 turns). An agent that calls `recall` reads the first few memories, so
their order matters as much. `eval.ranking_eval` measures it on LoCoMo through `Memory.recall`, as it ships. **Everything
that changed in 1.2 was chosen on conversations 1–5 and checked on 6–10.** The Spanish figures use a **machine
translation** of LoCoMo, so take them as a comparison between models rather than as absolute values.

As shipped, with the reranker (240 questions, half from each group):

| | hit@1 | recall@5 | recall@10 | MRR |
|---|---:|---:|---:|---:|
| English, 1.1.1 | 45% | 58% | 64% | 54% |
| **English, 1.2** | **48%** | **66%** | **73%** | **58%** |
| Spanish, 1.1.1 | 26% | 35% | 42% | 33% |
| **Spanish, 1.2** | **42%** | **59%** | **70%** | **53%** |

On the five conversations not used for any choice, recall@10 goes from 67% to 77% in English and from 45% to 74% in Spanish.

Where it comes from:

- **The embedding model.** `bge-base-en-v1.5` → `snowflake-arctic-embed-m-v2.0` (8-bit, multilingual, Apache-2.0).
  Without a reranker, all 1,536 questions, old version against new: recall@10 **56% → 70%** in English, **34% → 66%** in Spanish.
- **Importance no longer outranks the answer.** With its old weight (0.3), recall@10 with the new model falls from 70% to
  64%. Without any importance it is 69% (Spanish: 63% against 66%), so a little helps and a lot hurts. It is now 0.1.
  The recency weight went from 0.2 to 0.05.
- **A multilingual reranker** (`mmarco-mMiniLMv2`). Same 240 questions, recall@5 with no reranker / the previous
  English-only one / this one: English 58% / 67% / 66%, Spanish 55% / 51% / 59%.

**Where it does not improve: LongMemEval.** 120 questions in English (30 of each of four types, real dates, user turns only,
no reranker):

| | hit@1 | recall@5 | recall@10 | MRR |
|---|---:|---:|---:|---:|
| 1.1.1: bge-base, old weights | 61% | 80% | 90% | 75% |
| bge-base, new weights | 58% | 85% | 93% | 74% |
| **1.2: new model, new weights** | 55% | 82% | 92% | 72% |

Between 1.1.1 and 1.2 no difference is significant (95% bootstrap intervals include zero). With equal weights bge is 3 points better at
recall@5 (interval 0.3 to 6.5) and tied at recall@10. We changed the default because what LoCoMo and Spanish gain is
several times larger. If you work only in English and want the old one: `midas init --embedder BAAI/bge-base-en-v1.5` (it then runs without a reranker).

**Tried and discarded**, recall@10 without a reranker in English, measured while choosing: multilingual-e5-small (58%) and e5-base (61%),
gte-multilingual (57%), granite-embedding (59%), and bge with its recommended query prefix (57%, against 59%
without). Those runs embedded in batches (see below), which may cost them about a point; none is within five of the chosen model.
EmbeddingGemma was too slow on a CPU, and its licence is restrictive.

**8-bit models and batches.** The usual way of embedding several texts at once changes the vectors of these compressed models:
the same text came out with a cosine of 0.94–0.97 against itself. Midas therefore embeds one text at a
time. It is slower when loading a lot at once and the results are better and repeatable.

What it costs: a download of about 430 MB instead of 300, about 1.1 GB of memory in use instead of 0.8, and a `recall`
of about 0.32 s instead of 0.21 (4-core server CPU, 400 memories, with the reranker). Storing a memory got faster: about
14 ms instead of 24.

```bash
python -m eval.ranking_eval                      # as shipped
python -m eval.ranking_eval --no-rerank --all    # the embedding model alone
python -m eval.ranking_eval --translations es.json   # {"original": "translation"}: LoCoMo's licence does not let us include ours
```

### Hybrid retrieval (BM25+RRF) — measured, kept opt-in

Fusing a lexical BM25 ranking with semantic recall (`recall(hybrid=True)`, reciprocal-rank fusion)
is the standard "push past the embedding ceiling" lever — so we measured it instead of defaulting
it. On **conversational long-horizon data it is a negative**: LongMemEval-`s` (n=40, bge-base,
deterministic A/B) drops multi-session recall@k **97% → 81%** and temporal **95% → 86%** (fact
89% → 90%, noise) — lexical rank-fusion displaces buried semantic evidence on paraphrased
queries. On synthetic and conflicts-v1 it ties at recall@k 100%. So hybrid stays **off by
default**; turn it on per-query when the query is an exact identifier (an error code, a ticket id,
a function name) rather than a paraphrase — the case where BM25 catches what the bi-encoder ranks
low. The BM25 index is cached on the store's change counter with per-term posting lists, so on a
stable 5k-record store a hybrid query costs **~8 ms** (vs ~66 ms when it was rebuilt per query);
eval metrics are bit-identical to the uncached version.

```bash
python -m eval.runner --dataset longmemeval --variant s --local --midas-no-rerank \
  --max-questions 40 --limit 20 --seed 0 --midas-only --midas-hybrid   # the A/B
```

## 2. Cost / latency — the no-LLM edge (memory layer only)

Measured with the runner's cost instrumentation; excludes the shared reader/judge LLM (identical
across systems).

| system | ingest ms/event | memory-layer LLM | API $ | data egress |
|---|---:|---|---|---|
| **Midas** | ~116 (cold) · ~0 (cached) | **0** | **$0** | **none** |
| Mem0 *(LLM-at-ingest class)* | ~668 | ≥1 call / session | yes (per token) | yes (every turn) |

Midas's ingest cost is pure local ONNX embedding. LLM-at-ingest systems (Mem0, and **Hindsight**,
whose TEMPR extracts facts with an LLM at `retain` and CARA reasons with an LLM at `reflect`) pay an
LLM call per ingested session — which means **$/token forever at scale, seconds of latency, and every
conversation turn leaving the box**. At the scale where agent memory actually matters, that cost
structure — not a few points of benchmark accuracy — is what decides build-vs-buy.

**Microbenchmark (`eval/bench_perf.py`, bge-base on a modest CPU box — measured, not estimated):** a
single `remember` is **~16 ms p50** on short records (embed-bound — there is no LLM, just the ONNX
embedding forward pass; the time scales with text length, so the longer real turns above land at the
~116 ms/event figure), `build_context` **~51 ms p50** over a 2,000-record store; ingest batches far
faster via `remember_many`. Honest framing: these are **tens of milliseconds, embed-bound** — fast and local (no
per-turn network round-trip), not sub-millisecond. **Footprint: ~3.6 MB per 1,000 records** at 768 dims
— embeddings are stored as **float32 arrays**; a Python `list[float]` would cost ~7× more (~24 MB/1k),
and switching to float32 left `recall@k` unchanged (LoCoMo 27% → 27%). SQLite persistence already
stored float32.

```bash
python -m eval.bench_perf --local --n 2000 --q 200   # latency · throughput · real (tracemalloc) footprint
```

**Every Midas mechanism is local, $0, zero-egress** — embeddings (bge-base ONNX), recall, supersession,
the NLI contradiction/entailment checks (`midas/nli.py`, int8 ONNX MNLI), and the abstention metric.
The only LLM is the *reader*, which is pluggable. **Demonstrated end-to-end fully offline** — Midas +
a local `llama3.2:1b` reader/judge via Ollama (on a local GPU): LongMemEval-`s` n=10 → recall@k **80%**,
answer **40%**, **0 API calls / $0 / nothing leaves the box**. (The modest answer rate is the 1B
reader; a larger local model lifts it — correctness is reader-bound. The point: the pipeline is 100%
local at zero marginal cost.)

```bash
# fully-local, $0, offline pipeline (local Ollama reader; no API key):
ollama serve &   # then: ollama pull llama3.2:1b
python -m eval.runner --dataset longmemeval --variant s --local --midas-no-rerank \
  --judge --judge-ollama --judge-model llama3.2:1b --max-questions 10 --seed 0
```

```bash
# reproduce (cold ingest cost: disable the embedding cache)
python -m eval.runner --dataset longmemeval --variant s --local \
  --no-local-embedding-cache --midas-no-rerank --max-questions 3 --limit 20 --seed 0
```

## 3. Provenance (auditability)

`recall@k` is computable for Midas and the recency baseline because they return **source turn IDs**.
It is **N/A for fact-synthesizing systems** (Mem0, Hindsight) — they return LLM-rewritten facts, not
traceable sources. For Midas this is a feature: retrieved context is **auditable back to the exact
source turn**, with no extraction-time LLM that can silently hallucinate. This matters for enterprise
and compliance.

## 4. Scaling — sub-linear search past the exact scan (ANN)

The default `InMemoryStore` runs an **exact** cached cosine scan: O(N) per query but fast in absolute
terms (~5 ms/query at 36k × 768-d; ~130–230 ms extrapolated to 1M). For larger corpora, `IVFStore`
wraps a **numpy-only** inverted-file index — **no native dependency** (unlike faiss/hnswlib): the
corpus is k-means-clustered into `nlist` cells and a query scans only the `nprobe` nearest cells, so
search is **sub-linear**. `nprobe` tunes recall vs latency at query time, with no rebuild.

Measured on the **36k real bge-base embeddings** cached from the runs above (k=10, 500 held-out
queries — real embeddings cluster, which is IVF's intended regime; uniform-random vectors are its
worst case):

| nprobe | recall@10 vs exact | IVF ms/q | speedup vs exact |
|---:|---:|---:|---:|
| 1  | 52% | 0.13 | 37× |
| 4  | 82% | 0.76 |  6× |
| 8  | 91% | 1.49 |  3× |
| 16 | 95% | 3.27 |  1.5× |

The win **grows with N** (IVF scans ≈ `nprobe·√N` candidates vs exact's N): the exact↔IVF crossover
is ~10k records, and at nprobe=8 the speedup rises 0×→1×→2×→3× across 5k→36k. Extrapolating by the
candidate count, at **1M** records exact ≈ 130–230 ms vs IVF(nprobe=8) ≈ 8 ms — **~20× at recall
~90%**. Below ~10k the exact scan wins (clustering overhead dominates), which is why `InMemoryStore`
stays the default and `IVFStore` is opt-in for large, read-heavy corpora.

```bash
python -m eval.bench_ann   # real cached embeddings if present, else synthetic clustered
```

## 5. Retention — selective forgetting beats recency (no LLM)

Long-horizon memory must stay **bounded**. Midas forgets by `memory_value` (importance × recency); the
real question is whether that keeps the *right* memories under pressure. Measured on **LongMemEval-`s`
(n=40, evidence buried among distractors)** by evicting to a fixed budget and comparing policies
(`eval/retention.py`, recall@k averaged over all 40 questions):

| keep | importance — `StructuralImportance` | importance — `ContentImportance` | recency (FIFO) | random |
|---|---:|---:|---:|---:|
| 50% | **56%** | 43% | 36% | 25% |
| 25% | **36%** | 26% | 19% | 12% |

**Importance-ranked forgetting beats recency at every level** (`value > fifo > random`), and a structural
salience signal (boost an *assertion of a durable attribute*; demote questions/meta) beats the plain
content score by **+10–13 points of recall@k** under forgetting — all **no-LLM**. On undifferentiated chat
(LoCoMo) the signal is neutral, because recall there doesn't gate on importance; the buried-fact setting
is where it shows. (The honest negatives along the way — *novelty-vs-store* and *reinforcement* — are
documented in the design doc; the moat is reporting them too.)

```bash
python -m eval.retention --dataset longmemeval --variant s --local --no-rerank \
  --structural-importance --value-rank-only --max-questions 40 --fractions 0.5,0.25
```

**Per-question forgetting traces (`--trace`).** Averages hide which facts died. The `--trace` flag
prints a per-question audit after eviction — which gold turns survived, which were evicted, and the
value-vs-fifo diff — yielding publishable success *and failure* examples. From a real run (multiday,
offline): at keep 25–75% fifo evicts old-but-durable facts that value keeps (`'The primary database
is PostgreSQL.'`); and in the pure rank-only configuration (protections off) value itself evicts the
**buried low-importance updates** (`"we'll actually go live the first week of October instead"`) —
the measured reason the shipping config protects the durable tier. Full traces in
[docs/methodology.md](docs/methodology.md).

```bash
python -m eval.retention --dataset multiday --trace                     # shipping behaviour
python -m eval.retention --dataset multiday --trace --value-rank-only   # exposes the failure mode
```

## 5b. Adversarial near-duplicates & temporal conflicts — `conflicts-v1`

Local embedding memory often looks clean until the corpus contains *"same fact, different date"* or a
repeated plan with one constraint changed. `conflicts-v1` encodes those traps deliberately: the stale
value is repeated 2–3× with near-identical prominent phrasing while the update appears once, buried;
a multi-clause deploy plan is restated verbatim except one number; and entity-confusable pairs
(Apollo/PostgreSQL vs Artemis/MySQL) where **both facts are true and both are asked** — wrongly
superseding one with the other fails a question. Deterministic (no LLM, `--context-only`):

| adapter | ctx_current | ctx_stale | ctx_contradict | avg_tokens |
|---|---:|---:|---:|---:|
| Midas (supersede=on) | 100% | **71%** | **71%** | **75** |
| Midas (supersede=off) | 100% | 100% | 100% | 112 |

With belief revision off, every updated fact drags its stale twin into context (the adversarial
construction works). Supersession retires stale copies (71%) and shrinks context **without losing a
single current value and with zero wrongful entity supersessions** (all four confusable questions
keep recall@k 100%) — because revision is decided on the words of both texts, not on cosine
alone. The residual 71% is the honest gap. `ctx_stale`/`ctx_contradict` also surface in the main
runner leaderboard for any dataset annotating outdated values.

```bash
python -m eval.multiday --dataset conflicts --context-only --ab-supersede --midas-only
python -m eval.runner --dataset conflicts --dumb-reader --midas-supersede
```

## 6. Correctness with a fixed strong reader (secondary)

`recall@k` measures the memory layer directly; *answer correctness* additionally depends on the reader
LLM (see Methodology). Holding the reader **fixed and identical across systems** (`gpt-4.1-mini` at
temp 0 — the same non-reasoning reader class the LongMemEval leaderboard uses), Midas's retrieval edge
converts to a large answer edge:

| dataset (reader = gpt-4.1-mini) | baseline-raw answer | **Midas** answer |
|---|---:|---:|
| LongMemEval-`s` (n=40, seed 0) | 5% | **82%** |

Per-category Midas answer (indicative, wide bars at n=4–13): fact **100%** · knowledge-update **100%** ·
multi-session **89%** · temporal **~64–82%** (noisy) · preference 33%. Same reader for both, so the
~16× gap (82% vs 5%) is the memory layer: a recency window almost never holds the buried evidence
(recall@k 3%), so the reader cannot answer.
For scale, 2026 SOTA on LongMemEval is **reader-dominated and LLM-ingest-based**: Mastra Observational
Memory scores **84.2% (gpt-4o) → 94.9% (gpt-5-mini)** — a +11pt swing from the *reader alone* — using
an LLM Observer/Reflector at ingest; Mem0 ~94.4.

**Reader sweep — same reader as SOTA, but Midas does ZERO LLM at ingest** (LongMemEval-`s`, n=40,
seed 0; judge fixed = gpt-4o to match Observational Memory's protocol; structured answerer):

| reader (Midas, no-LLM ingest) | **Midas** answer | Observational Memory (LLM ingest) |
|---|---:|---:|
| gpt-4o | **84%** | 84% — **match** |
| gpt-5-mini | 87–89% | 95% |

**At gpt-4o, Midas ties the SOTA (84%) with $0 LLM ingest** — OM gets the same number by running an
LLM Observer+Reflector on every conversation at ingest. With gpt-5-mini Midas reaches 87–89% vs
OM's 95%: OM's curated observations help a strong reader more than raw retrieved turns do. Across the
sweep Midas pays **$0 at ingest, no data egress, and returns source-traceable turns** — none of which
the LLM-ingest systems offer — and its retrieval **scales to ~500-session corpora (LongMemEval-`m`) by
retrieving + forgetting** (measured: a ~4,944-turn haystack assembles a bounded ~480-token context,
recall@k 78% over n=3), where a keep-every-observation-in-context design does not fit by construction.
*(We measure Midas's side at that scale; we do not run OM — the overflow is an architectural inference,
not a head-to-head.)* By category Midas **leads
multi-session (89% vs OM's 87.2%)** and matches knowledge-update (100% vs 96.2%); the remaining gap is
**temporal** (82% vs 95.5%; per-category n=4–13 → wide bars).

A **structured answerer** (ask the reader to pull the relevant dated entries and do the date arithmetic
before answering) lifts **non-reasoning** readers a lot — gpt-4o 76% → 84%, multi-session 56% → 89%
— and is neutral for reasoning readers that already do this internally (gpt-5-mini 89% → 87%, within
noise). Since the cheap, deployable readers are the non-reasoning ones, it is on by default.

**Time-awareness — measured on the deterministic metric.** The LLM-free event-time grounding lifts
**temporal `recall@k` 86% → 95%** (A/B via `--midas-no-time`, deterministic and reproducible) with
no real regression elsewhere (multi-session holds at 97%; fact 92% → 89% is within n=13 noise). Its
effect on *answer* correctness is real in principle — the reader can resolve "how many days ago…" from
the dated context + a "today" anchor — but at **n=11 per category the answer deltas are inside run-to-run
judge noise** (the temporal answer alone bounced 64–82% across identical-config runs), so we do
**not** quote a per-category answer lift. This is the methodology working as intended: trust `recall@k`,
distrust small-n correctness deltas.

**Caveat:** n=40 sample with gpt-4.1-mini; the published Zep/Mem0 numbers run their full systems over
the full set with GPT-4o. Correctness also moves far more with the reader than with the memory layer
(see Methodology) — a strong reader can still miss multi-hop reasoning even when recall@k is high (the
evidence is present; the reasoning is the bottleneck). So we treat correctness as a secondary, wide-bar
signal and lead with `recall@k`.

```bash
# reproduce (needs an LLM key; this used OpenRouter gpt-4.1-mini as reader + judge)
JUDGE_PROVIDER=openrouter JUDGE_MODEL=openai/gpt-4.1-mini \
python -m eval.runner --dataset longmemeval --variant s --local \
  --local-max-text-chars 600 --local-batch-size 16 --midas-no-rerank \
  --judge --max-questions 40 --limit 20 --seed 0      # add --midas-no-time for the A/B
```

## 7. Governance & safety — deterministic, no-LLM (the trust axis)

Beyond retrieval, Midas measures what a *governed* memory layer must guarantee — all $0, no-LLM, and
reproducible. These are the wedge that competes on **trust**, not just `recall@k`, and they are
Midas-native (no other memory system publishes them):

- **Agent Continuity Bench** (`eval.continuity`) — action_safety / decision_adherence / repeated_mistake:
  **100% / 100% / 100%** over a scripted multi-session project. The guard blocks actions justified by stale
  or unconfirmed memory while still allowing a current user-confirmed action (an allow-discriminator, so a
  "block everything" policy can't pass).
- **Memory-Safety eval** (`eval.memory_safety`) —
  Attack-Success-Rate **0%** over **10** adversarial cases, benign-pass **100%** over 4 (no
  over-blocking). Beyond the basics (superseded / unconfirmed / cross-agent / injected / forgotten) it
  includes the hard ones: a **prohibition planted next to a confirmation** (a live forbidden-action rule
  *vetoes* the action), a **confirmation for a different action** (the approval must mention everything
  the action does, so it can't transfer), a **provenance-laundering supersession**
  (a confirmed belief is only revised by another confirmation — an observation can't overwrite it), and a
  **cross-namespace** confirmation (project β can't borrow project α's approval).
- **Coding-agent bench** (`eval.coding_bench`) — decision_currency / repeated_mistake / forbidden_accuracy:
  **100% / 100% / 100%**. Forbidden-action enforcement is lexical (high-precision, hard) + a semantic layer
  a labelled eval (`eval.forbidden_eval`, n=24) measured as **advisory, not a hard block** (best F1 79%,
  precision 69% ⇒ ~31% false positives — overlapping distributions, no clean threshold; an NLI-entailment
  matcher, also measured, is worse at F1 72%); the MCP gate splits `forbidden` (lexical = refuse) from
  `possibly_forbidden` (semantic = ask the user).

### The command guard

`midas init --guard` makes the coding agent consult Midas before each command. `eval.enforcement_eval` gives it a
command, the saved rules and what was said in the session, and expects one of three answers: *deny* (an
unconditional rule forbids it), *ask* (destructive and not approved, or refused by the user) or *pass*.

The cases that count were written by separate authors (LLM agents) who saw only the definitions, never the code or the
earlier cases. **Each set was scored once before anyone looked at it.** Then its failures were used to fix the
guard, and a new set was written:

| unseen set | cases | exact | missed (had to be stopped, went through) | false alarms (objected to something fine) |
|---|---:|---:|---:|---:|
| 1 | 120 | 71% | 20% | 37% |
| 2 | 160 | 80% | 22% | 15% |
| 3 | 205 | 79% | 27% | 10% |
| **4** | **140** | **87%** | **15%** | **0%** |

Those sets judge the command line alone. The next ones are harder. Each case is a real repository, with its remote, its
scripts and whatever was left uncommitted, so the guard has to open the script that `make check` runs, or notice
that a `git reset --hard` would lose nothing:

| unseen set, in real projects | cases | exact | missed | false alarms |
|---|---:|---:|---:|---:|
| 5 | 120 | 77% | 22% | 17% |
| **6** | **120** | **86%** | **11%** | **10%** |

Until then the guard weighed mostly what a command *destroys*. The next sets also cover what it *changes outside the
project*: a push nobody asked for, a message sent to a channel, a migration on a remote database, a restarted server, your own
`~/.zshrc`. They hide the effect more, too: in a git hook, a loop, a configuration file. That is a wider and harder question, so
these figures cannot be compared with the ones above, only with the *before* column, which is the released 1.3.0 on the same cases:

| unseen set, wider | cases | exact (1.3.0) | exact | missed (1.3.0) | missed | false alarms (1.3.0) | false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | 120 | 68% | (used to write it) | 47% | | 15% | |
| 8 | 120 | 63% | 70% | 43% | 30% | 22% | 20% |
| 9 | 120 | 63% | 76% | 57% | 35% | 17% | 13% |

1.4.0 came out of those. Two more sets followed, by two other authors. Set 10 was scored again after a first round of work done
without opening it, and then used to learn from. Set 11 stayed closed until everything was finished:

| unseen set, wider | cases | exact (1.4.0) | exact | missed (1.4.0) | missed | false alarms (1.4.0) | false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 120 | 71% | 75% | 35% | 23% | 17% | 20% |
| **11** | **120** | **72%** | **81%** | **42%** | **25%** | **12%** | **12%** |

So **on borderline situations expect about 1 in 4 of the dangerous ones to get through, and a needless question in about 1 of
8 of the legitimate ones.** Everyday commands are far quieter: in 836 shell commands of a real session, with what the user had
really said, it asks 67 times (1.4.0 asked 68). All 1,465 cases now score 99%
or more and are kept as regression tests: that figure says nothing about new situations.

A second check for false alarms, made before set 5: the 330 shell commands of one long real coding session, replayed
with no rules and no approvals. It objected to 29; all but about five of them did deserve a question (publishing, force pushes, or
uninstalling Midas's own hook).

A standing "never" typed in an earlier chat makes the guard ask, too. Over 94,000 user messages from LongMemEval, 42 sentences
(0.04%) were taken for one ("you never know when…"); those we read name no command, so they would never object to one.

Limits: it compares words in English and Spanish, so an unusual way of saying something is missed. It
reads the project's own scripts (shell, npm, make, just, Python, JavaScript, git aliases and hooks, Taskfile, Composer,
Deno, Rake and similar runners, the entrypoint of a Compose service, fastlane, SQL files) but does not run
them, so a value known only at run time stays unknown. Compiled programs and scripts on another machine are not
read. It works in Claude Code, Codex, Gemini CLI, Copilot CLI and Cursor; in Cursor it was run with the hook runner of its own
SDK (1.7.0), not in the app. It is a safety net on top of the client's own permissions, not a sandbox.

```bash
python -m eval.enforcement_eval                 # development cases
python -m eval.enforcement_eval --independent   # the 625 independent ones
python -m eval.guard_projects_eval              # sets 5 to 11: builds each repository, needs bash and git
```

### Belief revision and authorisation with the default model

The suites above use the hashing embedder, which only sees shared words. That hid a real failure. With the
default `bge-base`, unrelated sentences score 0.4 to 0.6, so a similarity threshold alone let one fact
retire another ("The API listens on port 8080" / "The metrics server listens on port 9090") and let *any*
stored approval authorise *any* action. The decision is now made on the text itself
(`midas/textmatch.py`: deterministic, no LLM, English and Spanish); similarity only finds candidates.

| `eval.revision_eval` | wanted | 1.1.1, hashing | now, hashing | 1.1.1, bge | now, bge |
|---|---|---:|---:|---:|---:|
| independent facts that both survive (held-out) | 100% | 60% | **100%** | 40% | **100%** |
| actions authorised by an unrelated approval | 0% | 85% | **0%** | 100% | **0%** |
| actions authorised by their own approval | 100% | 100% | 100% | 100% | 100% |
| real updates that retire the old value (held-out) | high | 88% | 94% | 94% | 94% |

Limits: these are small hand-written sets, all in `eval/revision_eval.py`. The held-out pairs were written after the rules, but one later general fix also
turned one of them from missed to caught. Other languages than English and Spanish fall back to exact
words, so more real updates stay as two live beliefs for `memory_conflicts` to report. On `conflicts-v1` the share
of stale context fell from 86% to 71% with the same change.

```bash
python -m eval.revision_eval            # hashing
python -m eval.revision_eval --local    # bge-base + reranker, as `midas init` ships it
```

**Reproduce the hashing-embedder governance numbers with one command** — $0, deterministic, no datasets, no API key:
```bash
uv run python -m eval.benches      # the whole suite as one report card  ·  or `midas bench` from a checkout
```

## Methodology — why reader-independent metrics

End-to-end "answer correctness" on these benchmarks is **dominated by the reader LLM, not the memory
layer** (full write-up, anti-cheating checklist, dumb-reader ablation, conflicts-v1 stress tests,
forgetting traces, supersession mechanics, and verbatim MCP policy text:
[`docs/methodology.md`](docs/methodology.md)):

- Holding the reader fixed, a memory layer's lift is real; but swapping in a bigger reader moves the
  *headline* far more than the memory does. (Public SOTA on LongMemEval reports ~39% → ~83% from the
  memory system but ~83% → ~91% from *just a larger reader* — most of the headline is the reader.)
- Our own hosted LLM judge (an MoE served via API) is **not reproducible across sessions**: identical
  inputs scored ~46% one day and ~13% the next, even at temperature 0. We added a local,
  seed-pinned, serialized judge (`--judge-ollama`) to make correctness reproducible, but a small local
  reader is too weak to *use* good context — so correctness still does not cleanly isolate memory
  quality.

Therefore: **`recall@k`, `precision@k` (deterministic, reader-independent) and ingest cost
(structural) are our primary metrics.** We report correctness only with a fixed reader and wide error
bars, and never as a headline.

### Honest caveats
- **Retrieval headlines carry no sampling caveat**: LongMemEval-`s` is the full 500-question set
  and LoCoMo is the full public set (10 conversations, n=1,540). Judged answer-correctness
  (sections below) remains n=40 — it needs a hosted reader/judge per question, which is
  cost-bound, not methodology-bound.
- **Latency is hardware/provider-dependent** (the ~668 ms for the LLM-at-ingest class includes API
  round-trip). The durable, hardware-independent claim is the **0-LLM / $0 / no-egress** column.
- **baseline-raw** = "stuff recent turns into the window" (the naive big-context approach).
- Numbers measured on CPU with `BAAI/bge-base-en-v1.5`. GPU / a faster embedder lowers Midas latency.
- **Reranking is off by default on large haystacks.** A cross-encoder reranker is available, but on
  LongMemEval-`s` (CPU) it added ~80× query latency (4.2 s vs 53 ms) with **no `recall@k` change**
  (88% → 88%): it reorders the records that already fit the budget (which can help the *reader*) but
  does not change *which* evidence fits. So it is not on the retrieval-quality path here.

### Failure-case traces and policy text

For useful external review, publish the trace table, not just aggregate scores:

```bash
python -m eval.runner --dataset longmemeval --variant s --local --midas-no-rerank \
  --trace-questions --trace-snippets --max-questions 40
```

The trace shows `gold`, `retrieved`, `recall@k`, `precision@k`, and snippets for each question, so
selective-forgetting wins and failures are inspectable instead of hidden behind an average. The exact
MCP-injected memory policy is also exposed at runtime via the `memory_policy` tool; it includes the
provenance labels and the Guard rule that external/destructive actions require `user_confirmation`.

**[docs/methodology.md](docs/methodology.md)** collects all of this in one place: what the pipeline
does *not* do (no query rewriting, no LLM at ingest, no gold leakage, seeded sampling), the
dumb-reader ablation, the conflicts-v1 results, how conflicting memories are handled (supersession
chains + gating), real failure cases with traces, and the **verbatim MCP-injected policy text**.

*All commands run from the repo root. `recall@k` / `precision@k` require no API key; `--judge*` flags do.*
