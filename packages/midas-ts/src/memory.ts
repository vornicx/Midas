/** Midas core, a TypeScript port of `midas/memory.py`'s shipping behaviour: recall ranks by relevance x
 * importance x recency with the scale-free parsimony floor (`minRelevanceRatio` 0.3), optional BM25+RRF
 * hybrid (cached index), belief revision (supersession chains), policy-gated `capture`, budgeted lean
 * `buildContext` with the dated "Today is …" anchor, the provenance guard, and no-LLM forgetting.
 *
 * Embedding may be asynchronous. Every method embeds first and then runs its reads and writes without
 * awaiting, so two calls in flight never interleave between a check and the write that depends on it. */
import { randomUUID } from "node:crypto";

import { BM25 } from "./bm25.js";
import { forbiddenRules } from "./coding.js";
import { cosine, HashingEmbedder, type Embedder } from "./embeddings.js";
import { decideMemoryUse, type GuardDecision, type MemoryUse } from "./guard.js";
import { contentImportance, isStandingInstruction, type ImportanceScorer } from "./importance.js";
import { cpSlice, oneLine, pyRegExp, pySplit, pyStrip } from "./pytext.js";
import { InMemoryStore, type Predicate } from "./store.js";
import { mentions, restatementKeys, restates, revises } from "./textmatch.js";
import type { MemoryKind, MemoryProvenance, MemoryRecord, RecallHit } from "./types.js";
import { MEMORY_PROVENANCE } from "./types.js";

export const RECENCY_HALF_LIFE_DAYS = 30.0;
export const DEFAULT_RECALL_LIMIT = 6;
export const DURABLE_KINDS: readonly MemoryKind[] = ["fact", "preference", "constraint"];
/** A memory must be at least this relevant to authorise an external or destructive action. Only a
 * prefilter: what stops an approval for a different action is `uncoveredTerms`, in the guard. */
export const GUARD_ACTION_MIN_RELEVANCE = 0.25;

// Cues that a statement may be an update (English and Spanish). They only lower the similarity bar;
// `revises` decides.
const UPDATE_RE = pyRegExp(
  String.raw`\bactually\b|\binstead\b|\bnow\b|\bcurrently\b|\bupdated\b|\bchanged\b|\bchange\b|\bnew\b|` +
  String.raw`\breplaced\b|\breplace\b|\btaken over\b|\btake over\b|\bhanded over\b|\bhand over\b|` +
  String.raw`\bsigned off\b|\bresigned\b|\bstepped down\b|\bstepped up\b|\bpostponed\b|\bdelayed\b|` +
  String.raw`\bmoved to\b|\bmoved from\b|\brescheduled\b|\bcancelled\b|\bno longer\b|\bnot anymore\b|` +
  String.raw`\bnever\b|\bwas\b.*\bbut now\b|\bahora\b|\bya no\b|\ben realidad\b|\bactualmente\b|` +
  String.raw`\bnuev[oa]s?\b|\bactualiza(?:do|da|ci[oó]n)\b|` +
  String.raw`\b(?:ha|han|hemos) (?:cambiado|movido|mudado|pasado|migrado|sustituido|reemplazado|aplazado|retrasado)\b|` +
  String.raw`\ben (?:vez|lugar) de\b`,
  "i",
);

// Stricter cues for plain chat, which contains words like "now" and "new" without revising anything.
const CONVO_UPDATE_RE = pyRegExp(
  String.raw`\bactually\b|\binstead\b|\bno longer\b|\bnot anymore\b|\banymore\b|\bused to\b|\bthese days\b|` +
  String.raw`\bcurrently\b|\bnowadays\b|\bswitch(?:ed)?\s+(?:to|from|back)\b|` +
  String.raw`\bchang(?:ed|ing)\s+(?:to|my|the|from|it)\b|\bmov(?:ed|ing)\s+(?:to|from)\b|` +
  String.raw`\bupdat(?:ed|e\s+my|e\s+the)\b|\brenamed\b|\breplac(?:ed|ing)\b|` +
  String.raw`\bnow\s+(?:i'?m|it'?s|we'?re|my|the|use|using|prefer|live|living|work|working|have)\b|\bya no\b|` +
  String.raw`\ben realidad\b|\bahora (?:uso|usamos|prefiero|vivo|trabajo|tengo|es|mi)\b|` +
  String.raw`\b(?:he|hemos|ha|han) (?:cambiado|mudado|pasado|migrado)\b|\bme he (?:cambiado|mudado|pasado)\b`,
  "i",
);

const PROVENANCE_RANK: Record<MemoryProvenance, number> = {
  planning: 0,
  observation: 1,
  action: 2,
  user_confirmation: 3,
};

/** Code memories that accumulate instead of replacing each other: every rule and every incident stands on
 * its own. A rule is retired explicitly (`supersedes`, `forget`), never because a similar one arrived. */
export const ADDITIVE_CODE_KINDS: ReadonlySet<unknown> = new Set([
  "forbidden_action",
  "bug_fixed",
  "recurring_failure",
  "command_worked",
  "command_failed",
]);

type Metadata = Record<string, unknown>;

/** Metadata equality. A key that is absent and one that is null both mean "none". */
export function sameValue(a: Metadata, b: Metadata, key: string): boolean {
  return (a[key] ?? null) === (b[key] ?? null);
}

/** Same namespace, project and code category: the only records that may revise, absorb or stand in for one
 * another. Project A's rule says nothing about project B. */
function sameScope(a: Metadata, b: Metadata): boolean {
  return sameValue(a, b, "namespace") && sameValue(a, b, "project") && sameValue(a, b, "code_kind");
}

export function matchesFilter(record: MemoryRecord, filter: Metadata | null | undefined): boolean {
  return !filter || Object.entries(filter).every(([k, v]) => (record.metadata[k] ?? null) === (v ?? null));
}

export interface MemoryPolicy {
  minImportance: number;
  acceptKinds: readonly string[];
  dedupThreshold: number;
}

export const DEFAULT_POLICY: MemoryPolicy = {
  minImportance: 2,
  acceptKinds: ["note", "chat", "fact", "preference", "constraint", "mission"],
  dedupThreshold: 0.95,
};

export interface CaptureResult {
  stored: boolean;
  reason: string;
  record: MemoryRecord | null;
  importance: number;
}

export interface RememberOptions {
  kind?: MemoryKind;
  importance?: number | null;
  source?: string | null;
  provenance?: MemoryProvenance;
  actor?: string | null;
  metadata?: Metadata;
  createdAt?: number | null;
  /** Id of the memory this one replaces, for the revisions the automatic rules leave alone: a paraphrased
   * update, or a forbidden-action rule the user lifts. A user-confirmed memory can only be replaced with
   * `provenance: "user_confirmation"`. */
  supersedes?: string | null;
}

export interface RecallOptions {
  limit?: number;
  kind?: MemoryKind | null;
  minImportance?: number | null;
  minRelevance?: number | null;
  minRelevanceRatio?: number | null;
  pool?: number | null;
  hybrid?: boolean;
  fusion?: "rrf" | "max";
  now?: number | null;
  /** Historical query: what did memory say at this time (epoch seconds)? Later records are excluded and
   * revised beliefs resolve to the version valid then. */
  asOf?: number | null;
  metadataFilter?: Metadata | null;
}

export interface ContextOptions extends RecallOptions {
  tokenBudget?: number;
  header?: boolean;
  maxRecordChars?: number;
  /** Slots reserved for standing directives and missions, whatever the query is about. Default 0. */
  pinnedLimit?: number;
  /** Also pull in this many neighbours on each side of a hit from the same thread. Default 0. */
  window?: number;
  threadKey?: string;
}

export interface GuardOptions {
  intendedUse?: MemoryUse;
  limit?: number;
  minRelevance?: number | null;
  metadataFilter?: Metadata | null;
}

export interface TopicOptions {
  minRelevance?: number;
  limit?: number;
  kind?: MemoryKind | null;
  metadataFilter?: Metadata | null;
}

export interface ContextBlock {
  text: string;
  records: MemoryRecord[];
  tokens: number;
}

export interface MemoryOptions {
  store?: InMemoryStore;
  embedder?: Embedder;
  wRelevance?: number;
  wImportance?: number;
  wRecency?: number;
  supersede?: boolean;
  supersedeThreshold?: number;
  supersedePool?: number;
  supersedeMargin?: number;
  supersedeLowerThreshold?: number;
  /** Let chat turns with an explicit revision cue revise earlier chat turns. Default false. */
  supersedeConversational?: boolean;
  minRelevanceRatio?: number;
  /** Below this normalised top score, `buildContext` tells the reader the match is weak. 0 disables. */
  abstentionThreshold?: number;
  importanceScorer?: ImportanceScorer | null;
  /** Tag standing directives ("from now on…") when they are stored, so they can be pinned. */
  detectStanding?: boolean;
  policy?: MemoryPolicy;
  now?: () => number;
}

export class Memory {
  readonly store: InMemoryStore;
  readonly embedder: Embedder;
  private wRelevance: number;
  private wImportance: number;
  private wRecency: number;
  private supersede: boolean;
  private supersedeThreshold: number;
  private supersedePool: number;
  private supersedeMargin: number;
  private supersedeLowerThreshold: number;
  private supersedeConversational: boolean;
  private minRelevanceRatio: number;
  private abstentionThreshold: number;
  private importanceScorer: ImportanceScorer | null;
  private detectStanding: boolean;
  private policy: MemoryPolicy;
  private now: () => number;
  private bm25Cache: [number, BM25] | null = null;

  constructor(opts: MemoryOptions = {}) {
    this.store = opts.store ?? new InMemoryStore();
    this.embedder = opts.embedder ?? new HashingEmbedder();
    this.wRelevance = opts.wRelevance ?? 1.0;
    this.wImportance = opts.wImportance ?? 0.3;
    this.wRecency = opts.wRecency ?? 0.2;
    this.supersede = opts.supersede ?? false;
    this.supersedeThreshold = opts.supersedeThreshold ?? 0.55;
    this.supersedePool = opts.supersedePool ?? 20;
    this.supersedeMargin = opts.supersedeMargin ?? 0.05;
    this.supersedeLowerThreshold = opts.supersedeLowerThreshold ?? 0.3;
    this.supersedeConversational = opts.supersedeConversational ?? false;
    this.minRelevanceRatio = Math.max(0, opts.minRelevanceRatio ?? 0.3);
    this.abstentionThreshold = opts.abstentionThreshold ?? 0.3;
    this.importanceScorer = opts.importanceScorer ?? null;
    this.detectStanding = opts.detectStanding ?? false;
    this.policy = opts.policy ?? DEFAULT_POLICY;
    this.now = opts.now ?? (() => Date.now() / 1000);
  }

  async remember(content: string, opts: RememberOptions = {}): Promise<MemoryRecord> {
    content = pyStrip(content ?? "");
    if (!content) throw new Error("Memory.remember: `content` is required");
    return this.rememberEmbedded(content, await this.embedder.embed(content), opts);
  }

  /** `remember` for content that is already embedded. Synchronous, so callers can check and store in one
   * step. */
  rememberEmbedded(content: string, embedding: Float32Array, opts: RememberOptions = {}): MemoryRecord {
    const provenance = checkProvenance(opts.provenance ?? "observation");
    const metadata = { ...(opts.metadata ?? {}) };
    if (this.detectStanding && isStandingInstruction(content)) metadata.standing = true;

    const replaced = opts.supersedes ? this.replaceable(opts.supersedes, metadata, provenance) : null;
    const ts = opts.createdAt ?? this.now();
    const record: MemoryRecord = {
      id: randomUUID(),
      content,
      kind: opts.kind ?? "note",
      importance: this.deriveImportance(opts.importance ?? null, content),
      source: opts.source ?? null,
      provenance,
      actor: opts.actor ?? null,
      metadata,
      createdAt: ts,
      updatedAt: ts,
      embedding,
      supersededBy: null,
    };
    this.store.put(record);
    if (replaced) this.retire(replaced, record);
    else if (this.supersede) this.maybeSupersede(record);
    return record;
  }

  private replaceable(id: string, metadata: Metadata, provenance: MemoryProvenance): MemoryRecord {
    const target = this.store.get(id);
    if (!target) throw new Error(`no memory with id '${id}' to supersede`);
    if (target.supersededBy !== null) {
      throw new Error(`memory '${id}' was already replaced by '${target.supersededBy}'`);
    }
    if (!sameValue(target.metadata, metadata, "namespace")) {
      throw new Error(`memory '${id}' belongs to another namespace`);
    }
    if (target.provenance === "user_confirmation" && provenance !== "user_confirmation") {
      throw new Error(`memory '${id}' was confirmed by the user; only a user confirmation can replace it`);
    }
    return target;
  }

  async capture(content: string, opts: Omit<RememberOptions, "importance" | "supersedes"> = {}): Promise<CaptureResult> {
    content = pyStrip(content ?? "");
    if (!content) return { stored: false, reason: "empty content", record: null, importance: 0 };
    const importance = clampImportance((this.importanceScorer ?? contentImportance)(content));
    const refuse = (reason: string, record: MemoryRecord | null = null): CaptureResult => ({
      stored: false,
      reason,
      record,
      importance,
    });
    const kind = opts.kind ?? "chat";
    if (!this.policy.acceptKinds.includes(kind)) return refuse(`kind '${kind}' not accepted by policy`);
    if (importance < this.policy.minImportance) {
      return refuse(`below relevance floor (importance ${importance} < ${this.policy.minImportance})`);
    }
    const embedding = await this.embedder.embed(content);
    if (this.policy.dedupThreshold > 0) {
      const existing = this.restatedBy(content, embedding, opts);
      if (existing) {
        const current = this.upgradeProvenance(existing, opts);
        return refuse(
          "near-duplicate of an existing memory" + (current ? " (provenance upgraded)" : ""),
          current ?? existing,
        );
      }
    }
    const record = this.rememberEmbedded(content, embedding, { ...opts, kind, importance });
    return { stored: true, reason: "stored", record, importance };
  }

  /** The live memory that already says `content`, if any. Similarity only nominates: "port 5432" and "port
   * 5433" embed almost identically, and an outdated belief is no reason to refuse a value that has become
   * true again. */
  private restatedBy(content: string, embedding: Float32Array, opts: RememberOptions): MemoryRecord | null {
    const metadata = opts.metadata ?? {};
    const rank = PROVENANCE_RANK[checkProvenance(opts.provenance ?? "observation")];
    const near = this.store.search(embedding, {
      limit: 10,
      predicate: (r) => sameValue(r.metadata, metadata, "namespace"),
    });
    for (const [score, existing] of near) {
      if (score < this.policy.dedupThreshold) break;
      if (existing.supersededBy !== null || !sameScope(metadata, existing.metadata)) continue;
      // Raising a record's trust to "user confirmed" needs the same statement, not a similar one.
      if (restates(content, existing.content, { exact: rank > rankOf(existing) })) return existing;
    }
    return null;
  }

  private upgradeProvenance(record: MemoryRecord, opts: RememberOptions): MemoryRecord | null {
    const provenance = opts.provenance ?? "observation";
    if (PROVENANCE_RANK[provenance] <= rankOf(record)) return null;
    const upgraded: MemoryRecord = {
      ...record,
      provenance,
      actor: opts.actor || record.actor,
      source: opts.source || record.source,
      metadata: { ...record.metadata, ...(opts.metadata ?? {}) },
      updatedAt: opts.createdAt ?? this.now(),
    };
    this.store.put(upgraded);
    return upgraded;
  }

  private deriveImportance(importance: number | null, content: string): number {
    if (importance !== null && importance > 0) return clampImportance(importance);
    return clampImportance(this.importanceScorer ? this.importanceScorer(content) : 1);
  }

  async recall(query: string, opts: RecallOptions = {}): Promise<RecallHit[]> {
    return this.recallEmbedded(query, await this.embedder.embed(query), opts);
  }

  private recallEmbedded(query: string, qEmb: Float32Array, opts: RecallOptions): RecallHit[] {
    const limit = opts.limit ?? DEFAULT_RECALL_LIMIT;
    if (limit <= 0) return [];
    const asOf = opts.asOf ?? null;
    const now = asOf ?? opts.now ?? this.now();
    const predicate = (r: MemoryRecord): boolean =>
      (asOf === null || r.createdAt <= asOf) &&
      (!opts.kind || r.kind === opts.kind) &&
      (opts.minImportance == null || r.importance >= opts.minImportance) &&
      matchesFilter(r, opts.metadataFilter);

    const pool = opts.pool || limit * 5;
    let candidates: Array<[number, MemoryRecord]>;
    let relevanceMap: Map<string, number> | null = null;
    if (opts.hybrid) {
      [candidates, relevanceMap] = this.hybridCandidates(query, qEmb, pool, predicate, opts.fusion ?? "rrf");
    } else {
      candidates = this.store.search(qEmb, { limit: pool, predicate });
    }
    if (this.supersede) candidates = this.resolveCandidates(candidates, asOf);
    if (!candidates.length) return [];

    const relevances = candidates.map(([cos, r]) => relevanceMap?.get(r.id) ?? Math.max(0, cos));
    const ratio = opts.minRelevanceRatio ?? this.minRelevanceRatio;
    const ratioFloor = ratio > 0 ? ratio * relevances.reduce((a, b) => Math.max(a, b), 0) : 0;
    const floor = opts.minRelevance ?? this.embedder.minRelevance ?? 0;

    const hits: RecallHit[] = [];
    candidates.forEach(([, record], i) => {
      const relevance = relevances[i];
      if (relevance < floor || relevance < ratioFloor) return;
      const importanceNorm = (record.importance - 1) / 4;
      const recency = recencyOf(record, now);
      hits.push({
        record,
        score: this.wRelevance * relevance + this.wImportance * importanceNorm + this.wRecency * recency,
        relevance,
        importanceNorm,
        recency,
      });
    });
    hits.sort((a, b) => b.score - a.score || b.record.updatedAt - a.record.updatedAt);
    return hits.slice(0, limit);
  }

  private hybridCandidates(
    query: string,
    qEmb: Float32Array,
    pool: number,
    predicate: Predicate,
    fusion: "rrf" | "max",
  ): [Array<[number, MemoryRecord]>, Map<string, number>] {
    const semantic = this.store.search(qEmb, { limit: pool, predicate });
    const allowed = new Map(this.store.all().filter(predicate).map((r) => [r.id, r]));
    const bmScores = new Map([...this.bm25Index().scores(query)].filter(([rid]) => allowed.has(rid)));
    const bmRanked = [...bmScores.keys()].sort((a, b) => bmScores.get(b)! - bmScores.get(a)!);

    const byId = new Map<string, [number, MemoryRecord]>(semantic.map(([cos, r]) => [r.id, [cos, r]]));
    for (const rid of bmRanked.slice(0, pool)) {
      if (byId.has(rid)) continue;
      const rec = allowed.get(rid)!;
      byId.set(rid, [rec.embedding ? cosine(qEmb, rec.embedding) : 0, rec]);
    }
    const relevanceMap = new Map<string, number>();
    if (fusion === "max") {
      const maxBm = bmRanked.length ? bmScores.get(bmRanked[0])! : 1;
      for (const [rid, [cos]] of byId) {
        relevanceMap.set(rid, Math.max(0, cos, (bmScores.get(rid) ?? 0) / maxBm));
      }
    } else {
      // Reciprocal-rank fusion (k=60), normalised to [0,1].
      const K = 60;
      const denseRank = new Map(semantic.map(([, r], i) => [r.id, i]));
      const bmRank = new Map(bmRanked.map((rid, i) => [rid, i]));
      const share = (rank: number | undefined): number => (rank === undefined ? 0 : 1 / (K + rank + 1));
      let top = 0;
      for (const rid of byId.keys()) {
        const s = share(denseRank.get(rid)) + share(bmRank.get(rid));
        relevanceMap.set(rid, s);
        top = Math.max(top, s);
      }
      for (const [rid, s] of relevanceMap) relevanceMap.set(rid, top > 0 ? s / top : 0);
    }
    return [[...byId.values()], relevanceMap];
  }

  private bm25Index(): BM25 {
    const records = this.store.all(); // also refreshes the version if another process wrote
    const version = this.store.version;
    if (!this.bm25Cache || this.bm25Cache[0] !== version) this.bm25Cache = [version, new BM25(records)];
    return this.bm25Cache[1];
  }

  /** Recall evidence for `query` and decide whether it can justify `intendedUse`.
   *
   * Memory that is fine for planning may still be insufficient for an external action unless it came from
   * explicit user confirmation *of that action*. For those uses `query` is the proposed action: a
   * confirmation counts only if it mentions everything the action does, and every live forbidden-action
   * rule in scope is checked, not just the ones recalled. A rule that shares the action's words vetoes it.
   * One that is merely close in meaning does not overrule the user's explicit approval (that signal is
   * wrong about a third of the time), but `reason` names it. */
  async guardReliance(query: string, opts: GuardOptions = {}): Promise<GuardDecision> {
    const use = opts.intendedUse ?? "planning";
    const highStakes = use === "external_action" || use === "destructive_action";
    const qEmb = await this.embedder.embed(query);
    let similar: MemoryRecord[] = [];
    let records = this.recallEmbedded(query, qEmb, {
      limit: opts.limit,
      metadataFilter: opts.metadataFilter,
      minRelevance: opts.minRelevance ?? (highStakes ? GUARD_ACTION_MIN_RELEVANCE : null),
    }).map((h) => h.record);
    if (highStakes) {
      const filter = opts.metadataFilter ?? {};
      const scope = {
        project: (filter.project as string | undefined) ?? null,
        namespace: (filter.namespace as string | undefined) ?? null,
      };
      const all = this.store.all();
      const rules = forbiddenRules(all, query, scope);
      const applicable = new Set(rules.map((r) => r.id));
      similar = forbiddenRules(all, query, { ...scope, embedding: qEmb }).filter((r) => !applicable.has(r.id));
      // A semantic embedder "recalls" every rule in a small store, related or not. The hashing embedder
      // only recalls a rule that shares words with the action.
      const lexicalRecall = (this.embedder.minRelevance ?? 0) > 0;
      records = records
        .filter((r) => !applicable.has(r.id) && (lexicalRecall || r.metadata.code_kind !== "forbidden_action"))
        .concat(rules);
    }
    const decision = decideMemoryUse(records, { intendedUse: use, action: highStakes ? query : null });
    if (decision.allowed && similar.length) {
      const named = similar.slice(0, 3).map((r) => `"${r.content}"`).join("; ");
      decision.reason += `; check that no similar rule applies: ${named}`;
    }
    return decision;
  }

  /** Belief revision: when a new memory gives a new value for something an existing one describes, mark the
   * old one superseded so recall returns only the current value.
   *
   * Embedding similarity finds the candidates; `revises` decides. Similarity alone cannot: two independent
   * facts about related things score as high as a real update, and retiring one hides something still true.
   * A missed revision is the cheaper error, because both beliefs stay visible and `memoryConflicts` can
   * report them. Rules, incidents and commitments never revise each other. Restatements of the outdated
   * belief are retired together with it. */
  private maybeSupersede(record: MemoryRecord): void {
    if (!record.embedding || record.kind === "commitment") return;
    if (ADDITIVE_CODE_KINDS.has(record.metadata.code_kind)) return;
    const isChat = record.kind === "chat";
    if (isChat && !(this.supersedeConversational && CONVO_UPDATE_RE.test(record.content))) return;
    // A cue lowers the bar, since real updates are often paraphrased. Chat keeps the strict one.
    const threshold =
      !isChat && UPDATE_RE.test(record.content) ? this.supersedeLowerThreshold : this.supersedeThreshold;

    const candidates = this.store.search(record.embedding, {
      limit: this.supersedePool,
      predicate: (r) => r.id !== record.id && r.kind === record.kind && sameScope(r.metadata, record.metadata),
    });
    const byHead = new Map<string, [number, MemoryRecord]>();
    for (const [score, candidate] of candidates) {
      if (score < threshold) continue;
      const head = this.resolveHead(candidate);
      if (head.id === record.id || head.supersededBy !== null) continue;
      if (score <= (byHead.get(head.id)?.[0] ?? -Infinity)) continue;
      if (
        revises(record.content, head.content) ||
        (head.id !== candidate.id && revises(record.content, candidate.content))
      ) {
        byHead.set(head.id, [score, head]);
      }
    }
    if (!byHead.size) return;
    const [[bestScore, best], ...others] = [...byHead.values()].sort((a, b) => b[0] - a[0]);
    const outdated = [best];
    for (const [score, head] of others) {
      if (restates(head.content, best.content) || restates(best.content, head.content)) outdated.push(head);
      // Two different beliefs fit equally well: don't guess which one to revise.
      else if (bestScore - score < this.supersedeMargin) return;
    }
    // A user-confirmed belief is only revised by another user confirmation, never by weaker memory.
    if (record.provenance !== "user_confirmation" && outdated.some((r) => r.provenance === "user_confirmation")) {
      return;
    }
    for (const head of outdated) this.retire(head, record);
  }

  /** Link `old` to the record that replaces it. `superseded_at` keeps WHEN it stopped being current, so
   * `recall({ asOf })` can answer "what did we believe on date X". */
  retire(old: MemoryRecord, replacement: MemoryRecord): void {
    this.store.put({
      ...old,
      supersededBy: replacement.id,
      metadata: { ...old.metadata, superseded_at: replacement.createdAt },
    });
  }

  /** The current version of a belief, or with `asOf` the version that was current then. */
  resolveHead(record: MemoryRecord, asOf: number | null = null): MemoryRecord {
    const seen = new Set<string>();
    let current = record;
    while (current.supersededBy !== null && !seen.has(current.id)) {
      seen.add(current.id);
      const next = this.store.get(current.supersededBy);
      if (!next || !sameValue(next.metadata, record.metadata, "namespace")) break;
      if (asOf !== null && next.createdAt > asOf) break; // the successor wasn't true yet
      current = next;
    }
    return current;
  }

  private resolveCandidates(
    candidates: Array<[number, MemoryRecord]>,
    asOf: number | null,
  ): Array<[number, MemoryRecord]> {
    const best = new Map<string, [number, MemoryRecord]>();
    for (const [score, record] of candidates) {
      const head = this.resolveHead(record, asOf);
      const prev = best.get(head.id);
      if (!prev || score > prev[0]) best.set(head.id, [score, head]);
    }
    return [...best.values()];
  }

  async buildContext(query: string, opts: ContextOptions = {}): Promise<ContextBlock> {
    const budget = opts.tokenBudget ?? 512;
    const now = opts.now ?? this.now();
    const asOf = opts.asOf ?? null;
    const hits = await this.recall(query, { ...opts, now });
    let records = hits.map((h) => h.record);
    const pinned = this.pinned(opts.pinnedLimit ?? 0, new Set(records.map((r) => r.id)), opts.metadataFilter);
    if (opts.window && opts.threadKey) {
      records = this.withNeighbours(records, opts.window, opts.threadKey, opts.metadataFilter);
    }
    if (this.supersede) records = records.filter((r) => this.resolveHead(r, asOf).id === r.id);

    const chosen: Array<[MemoryRecord, string]> = [];
    let used = 0;
    // Pinned directives come first: they must survive the budget cut.
    for (const record of [...pinned, ...records]) {
      const line = formatRecord(record, { maxChars: opts.maxRecordChars ?? 600, now });
      const cost = approxTokens(line);
      if (used + cost > budget) break;
      chosen.push([record, line]);
      used += cost;
    }
    if (!chosen.length) return { text: "", records: [], tokens: 0 };

    let body = chosen.map(([, line]) => line).join("\n");
    if (hits.length && this.abstentionThreshold > 0) {
      const confidence = hits[0].score / (this.wRelevance + this.wImportance + this.wRecency);
      if (confidence < this.abstentionThreshold) {
        body += "\n\n[Memory: confidence low - consider abstaining if unsure]";
      }
    }
    if (opts.header !== false) {
      body =
        "# Memory - relevant context (use silently to stay consistent)" + `\n# Today is ${fmtDate(now)}\n` + body;
    }
    return { text: body, records: chosen.map(([r]) => r), tokens: used };
  }

  /** Standing directives and missions apply to every turn but resemble few queries, so recall misses them. */
  private pinned(limit: number, exclude: Set<string>, filter: Metadata | null | undefined): MemoryRecord[] {
    if (limit <= 0) return [];
    return this.store
      .all()
      .filter(
        (r) =>
          (r.metadata.standing || r.kind === "mission") &&
          !exclude.has(r.id) &&
          r.supersededBy === null &&
          matchesFilter(r, filter),
      )
      .sort((a, b) => b.importance - a.importance || b.updatedAt - a.updatedAt)
      .slice(0, limit);
  }

  /** Direct hits first, then the records stored around each of them in the same thread. */
  private withNeighbours(
    hits: MemoryRecord[],
    window: number,
    threadKey: string,
    filter: Metadata | null | undefined,
  ): MemoryRecord[] {
    const threadOf = (r: MemoryRecord): unknown => r.metadata[threadKey] ?? null;
    const relevant = new Set(hits.map(threadOf));
    const threads = new Map<unknown, MemoryRecord[]>();
    for (const r of this.store.all()) {
      if (!relevant.has(threadOf(r)) || !matchesFilter(r, filter)) continue;
      const thread = threads.get(threadOf(r));
      if (thread) thread.push(r);
      else threads.set(threadOf(r), [r]);
    }
    const ordered = new Map(hits.map((r) => [r.id, r]));
    for (const hit of hits) {
      const thread = threads.get(threadOf(hit)) ?? [];
      const at = thread.findIndex((r) => r.id === hit.id);
      if (at < 0) continue;
      for (const r of thread.slice(Math.max(0, at - window), at + window + 1)) {
        if (!(this.supersede && r.supersededBy !== null) && !ordered.has(r.id)) ordered.set(r.id, r);
      }
    }
    return [...ordered.values()];
  }

  /** Delete one memory by id, relinking any supersession chain that runs through it. Deleting the newest
   * version makes the previous one current again, which undoes a wrong revision (`forgetMatching` erases
   * all versions instead). */
  forget(recordId: string): boolean {
    const target = this.store.get(recordId);
    if (!target) return false;
    for (const r of this.store.all()) {
      if (r.supersededBy !== recordId || !sameValue(r.metadata, target.metadata, "namespace")) continue;
      const metadata = { ...r.metadata };
      if (target.supersededBy === null) delete metadata.superseded_at;
      this.store.put({ ...r, supersededBy: target.supersededBy, metadata });
    }
    return this.store.delete(recordId);
  }

  /** Topic-level erasure: delete every memory matching `query` at relevance >= `minRelevance` that also
   * mentions it, and return the records as the audit trail. Relevance alone is not enough to delete on: with
   * a semantic model unrelated text in the same language can pass 0.5. `relatedToTopic` lists what is close
   * but does not mention the topic. `dryRun` returns the same list without deleting. */
  async forgetMatching(query: string, opts: TopicOptions & { dryRun?: boolean } = {}): Promise<MemoryRecord[]> {
    const near = await this.nearTopic(query, opts);
    const matched = new Map(near.filter((r) => mentions(query, r.content)).map((r) => [r.id, r]));
    // Recall resolves an outdated belief to its current version. Erasing only that version would leave the
    // older ones in the store and bring the previous one back as current, so an erased belief takes its
    // earlier versions with it.
    const older = new Map<string, MemoryRecord[]>();
    for (const r of this.store.all()) {
      if (r.supersededBy !== null) older.set(r.supersededBy, [...(older.get(r.supersededBy) ?? []), r]);
    }
    const pending = [...matched.keys()];
    while (pending.length) {
      for (const r of older.get(pending.pop()!) ?? []) {
        if (matched.has(r.id)) continue;
        matched.set(r.id, r);
        pending.push(r.id);
      }
    }
    if (!opts.dryRun) for (const id of matched.keys()) this.forget(id);
    return [...matched.values()];
  }

  /** What `forgetMatching` leaves alone: memories near `query` in meaning that do not mention it. A
   * paraphrase can be among them, so an erasure preview should show them for the user to judge. */
  async relatedToTopic(query: string, opts: TopicOptions = {}): Promise<MemoryRecord[]> {
    return (await this.nearTopic(query, opts)).filter((r) => !mentions(query, r.content));
  }

  private async nearTopic(query: string, opts: TopicOptions): Promise<MemoryRecord[]> {
    const hits = await this.recall(query, {
      limit: opts.limit ?? 20,
      kind: opts.kind,
      minRelevance: opts.minRelevance ?? 0.5,
      metadataFilter: opts.metadataFilter,
    });
    return hits.map((h) => h.record);
  }

  memoryValue(record: MemoryRecord, now: number = this.now()): number {
    const denom = this.wImportance + this.wRecency;
    if (denom <= 0) return 0;
    return (this.wImportance * ((record.importance - 1) / 4) + this.wRecency * recencyOf(record, now)) / denom;
  }

  tier(record: MemoryRecord, now: number = this.now()): "short" | "medium" | "long" {
    const ageDays = Math.max(0, (now - record.updatedAt) / 86_400);
    if (ageDays <= 1) return "short";
    if (ageDays <= 7) return "medium";
    return "long";
  }

  /** Bound memory growth by evicting the lowest-value records. Never evicted: durable kinds, importance >=
   * `protectImportance`, user-confirmed records, standing directives, open commitments, and members of a
   * supersession chain. */
  forgetDecayed(
    opts: { maxRecords?: number | null; minValue?: number | null; protectImportance?: number; namespace?: string | null } = {},
  ): string[] {
    const now = this.now();
    const all = this.store.all();
    const inChain = chainMembers(all);
    const protectImportance = opts.protectImportance ?? 4;
    const records = opts.namespace ? all.filter((r) => r.metadata.namespace === opts.namespace) : all;
    const ranked = records
      .filter(
        (r) =>
          !DURABLE_KINDS.includes(r.kind) &&
          r.importance < protectImportance &&
          r.provenance !== "user_confirmation" &&
          !r.metadata.standing &&
          !(r.kind === "commitment" && !r.metadata.closes) &&
          !inChain(r),
      )
      .map((r) => ({ id: r.id, value: this.memoryValue(r, now) }))
      .sort((a, b) => a.value - b.value);

    const minValue = opts.minValue ?? -Infinity;
    const excess = opts.maxRecords == null ? 0 : records.length - opts.maxRecords;
    // Lowest value first, so everything below the floor comes before anything dropped to meet the cap.
    return ranked
      .filter((r, i) => r.value < minValue || i < excess)
      .map((r) => r.id)
      .filter((id) => this.store.delete(id));
  }

  /** Age-based retention: delete records whose kind outlived its TTL (kind -> days). User-confirmed,
   * standing and supersession-chain records never expire silently. */
  forgetExpired(ttlByKind: Record<string, number>, opts: { now?: number; namespace?: string | null } = {}): string[] {
    const now = opts.now ?? this.now();
    const all = this.store.all();
    const inChain = chainMembers(all);
    return all
      .filter(
        (r) =>
          Object.hasOwn(ttlByKind, r.kind) &&
          (!opts.namespace || r.metadata.namespace === opts.namespace) &&
          now - r.createdAt > ttlByKind[r.kind] * 86_400 &&
          r.provenance !== "user_confirmation" &&
          !r.metadata.standing &&
          !inChain(r),
      )
      .sort((a, b) => a.createdAt - b.createdAt)
      .map((r) => r.id)
      .filter((id) => this.store.delete(id));
  }

  /** Collapse near-duplicate restatements, keeping the most valuable copy (a user-confirmed one first) and
   * dropping the rest. Only a true restatement in the same scope is redundant: near-identical wording can
   * carry a different port, project or approval. Supersession chains are left intact. Returns the ids. */
  consolidate(opts: { similarityThreshold?: number; namespace?: string | null } = {}): string[] {
    const threshold = opts.similarityThreshold ?? 0.95;
    const now = this.now();
    const all = this.store.all();
    const inChain = chainMembers(all);
    const confirmed = (r: MemoryRecord): number => (r.provenance === "user_confirmation" ? 1 : 0);
    const value = new Map(all.map((r) => [r.id, this.memoryValue(r, now)]));
    const representatives = all
      .filter((r) => r.embedding && !inChain(r) && (!opts.namespace || r.metadata.namespace === opts.namespace))
      .sort((a, b) => confirmed(b) - confirmed(a) || value.get(b.id)! - value.get(a.id)!);

    // Each record is filed under one key, so a pass over thousands of memories stays short.
    const filed = new Map<string, MemoryRecord[]>();
    for (const r of representatives) {
      const [key] = restatementKeys(r.content);
      const list = filed.get(key);
      if (list) list.push(r);
      else filed.set(key, [r]);
    }

    const dropped = new Set<string>();
    for (const rep of representatives) {
      if (dropped.has(rep.id)) continue;
      for (const other of restatementKeys(rep.content).flatMap((key) => filed.get(key) ?? [])) {
        if (
          other.id !== rep.id &&
          !dropped.has(other.id) &&
          sameScope(rep.metadata, other.metadata) &&
          (rep.kind === "commitment") === (other.kind === "commitment") &&
          (rep.metadata.standing || !other.metadata.standing) &&
          cosine(rep.embedding!, other.embedding!) >= threshold &&
          restates(other.content, rep.content)
        ) {
          dropped.add(other.id);
        }
      }
    }
    return [...dropped].filter((id) => this.store.delete(id));
  }
}

function rankOf(record: MemoryRecord): number {
  return PROVENANCE_RANK[record.provenance] ?? 0;
}

function checkProvenance(value: MemoryProvenance): MemoryProvenance {
  if (!MEMORY_PROVENANCE.includes(value)) {
    throw new Error(`invalid memory provenance '${value}' (expected one of: ${MEMORY_PROVENANCE.join(", ")})`);
  }
  return value;
}

/** Tests whether a record belongs to a supersession chain: it was replaced, or it replaced another. */
function chainMembers(records: MemoryRecord[]): (r: MemoryRecord) => boolean {
  const pointedTo = new Set(records.map((r) => r.supersededBy));
  return (r) => r.supersededBy !== null || pointedTo.has(r.id);
}

function recencyOf(record: MemoryRecord, now: number): number {
  return Math.exp(-Math.max(0, (now - record.updatedAt) / 86_400) / RECENCY_HALF_LIFE_DAYS);
}

function clampImportance(value: number): number {
  return Number.isFinite(value) ? Math.max(1, Math.min(5, Math.round(value))) : 1;
}

export function fmtDate(ts: number): string {
  const date = new Date(ts * 1000);
  return Number.isNaN(date.getTime()) ? "unknown date" : date.toISOString().split("T")[0]; // UTC, as in Python
}

function relativeAge(createdAt: number, now: number): string {
  const days = Math.floor((now - createdAt) / 86_400);
  if (!(days > 0)) return "today";
  if (days < 14) return `${days}d ago`;
  if (days < 60) return `${Math.floor(days / 7)}w ago`;
  if (days < 730) return `${Math.floor(days / 30)}mo ago`;
  return `${Math.floor(days / 365)}y ago`;
}

export function formatRecord(
  record: MemoryRecord,
  opts: { maxChars?: number; now?: number | null } = {},
): string {
  let date = fmtDate(record.createdAt);
  if (opts.now != null) date = `${date}, ${relativeAge(record.createdAt, opts.now)}`;
  return `- [${record.kind} | ${date}] ${cpSlice(oneLine(record.content), opts.maxChars ?? 600)}`;
}

export function approxTokens(text: string): number {
  return Math.max(1, Math.floor(pySplit(text).length * 1.3));
}
