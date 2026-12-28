/** Continuity control-plane, a port of `midas/continuity.py`: resume a session in one call, surface live
 * contradictions, and keep commitments across sessions. Deterministic, no LLM. Conflicts use the word-level
 * test only; the optional NLI model exists only in the Python package. */
import {
  ADDITIVE_CODE_KINDS,
  approxTokens,
  fmtDate,
  formatRecord,
  matchesFilter,
  sameValue,
  type Memory,
} from "./memory.js";
import { cpSlice, oneLine, pyStrip } from "./pytext.js";
import { memoryDiff, memoryState, STATE_KINDS, type Scope } from "./state.js";
import { InMemoryStore } from "./store.js";
import { disagreement, type Disagreement } from "./textmatch.js";
import type { MemoryKind, MemoryRecord } from "./types.js";

/** Two live records that appear to disagree. `signal` says how; `strength` ranks conflicts. */
export interface Conflict {
  a: MemoryRecord;
  b: MemoryRecord;
  similarity: number;
  signal: Disagreement;
  strength: number;
}

/** Live beliefs that contradict each other with neither superseding the other, as ranked candidates for a
 * person to resolve. Bounded work: the newest `pool` live records times `neighbors` nearest each. */
export function memoryConflicts(
  mem: Memory,
  opts: {
    scope?: Scope;
    kinds?: readonly MemoryKind[] | null;
    minSimilarity?: number;
    pool?: number;
    neighbors?: number;
    limit?: number;
  } = {},
): Conflict[] {
  const kinds = opts.kinds === undefined ? STATE_KINDS : opts.kinds;
  const minSimilarity = opts.minSimilarity ?? 0.35;
  const cohort = new InMemoryStore();
  mem.store
    .all()
    .filter(
      (r) =>
        r.supersededBy === null &&
        r.embedding !== null &&
        (!kinds || kinds.includes(r.kind)) &&
        matchesFilter(r, opts.scope) &&
        !ADDITIVE_CODE_KINDS.has(r.metadata.code_kind), // rules accumulate, they don't compete
    )
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, opts.pool ?? 500)
    .forEach((r) => cohort.put(r));

  const conflicts: Conflict[] = [];
  const seen = new Set<string>();
  for (const record of cohort.all()) {
    const near = cohort.search(record.embedding!, {
      limit: opts.neighbors ?? 10,
      // Two projects may disagree; namespaces are the caller's `scope` to narrow.
      predicate: (r) =>
        r.id !== record.id &&
        sameValue(r.metadata, record.metadata, "project") &&
        sameValue(r.metadata, record.metadata, "code_kind"),
    });
    for (const [similarity, other] of near) {
      if (similarity < minSimilarity) break; // sorted, best first
      const pair = record.id < other.id ? `${record.id}|${other.id}` : `${other.id}|${record.id}`;
      if (seen.has(pair)) continue;
      seen.add(pair);
      const signal = disagreement(record.content, other.content);
      if (signal) conflicts.push({ a: record, b: other, similarity, signal, strength: similarity });
    }
  }
  return conflicts.sort((a, b) => b.strength - a.strength).slice(0, opts.limit ?? 20);
}

// ---- open loops (commitments) -------------------------------------------------------------------

/** Record a commitment: work someone said WILL be done. Close it with `closeLoop` when it lands. */
export async function rememberCommitment(
  mem: Memory,
  content: string,
  opts: {
    project?: string | null;
    due?: string | null;
    actor?: string | null;
    source?: string | null;
    metadata?: Record<string, unknown>;
  } = {},
): Promise<MemoryRecord> {
  const metadata = { ...(opts.metadata ?? {}) };
  if (opts.project) metadata.project = opts.project;
  if (opts.due) metadata.due = opts.due;
  return mem.remember(content, {
    kind: "commitment",
    importance: 4,
    provenance: "planning",
    actor: opts.actor,
    source: opts.source,
    metadata,
  });
}

/** Unclosed commitments, oldest first: the longest-open promise is the most overdue. */
export function openLoops(mem: Memory, opts: { scope?: Scope; limit?: number } = {}): MemoryRecord[] {
  const records = mem.store
    .all()
    .filter(
      (r) =>
        r.supersededBy === null &&
        r.kind === "commitment" &&
        !r.metadata.closes && // a resolution record is the close, not a new loop
        matchesFilter(r, opts.scope),
    )
    .sort((a, b) => a.createdAt - b.createdAt);
  return opts.limit ? records.slice(0, opts.limit) : records;
}

/** Close a commitment: store the resolution and supersede the open loop with it, so the promise and how it
 * ended stay linked. */
export async function closeLoop(
  mem: Memory,
  loopId: string,
  resolution: string,
  opts: { actor?: string | null } = {},
): Promise<MemoryRecord> {
  const content = pyStrip(`Done: ${resolution}`);
  const embedding = await mem.embedder.embed(content);
  // Checked after the only await, so two calls cannot both close the same loop.
  const target = mem.store.get(loopId);
  if (!target || target.kind !== "commitment") throw new Error(`no open commitment with id '${loopId}'`);
  if (target.supersededBy !== null || target.metadata.closes) {
    throw new Error(`commitment '${loopId}' is already closed`);
  }
  const metadata: Record<string, unknown> = {};
  for (const key of ["project", "namespace"]) {
    if (key in target.metadata) metadata[key] = target.metadata[key];
  }
  const closing = mem.rememberEmbedded(content, embedding, {
    kind: "commitment",
    importance: 2,
    provenance: "action",
    actor: opts.actor,
    metadata: { ...metadata, closes: loopId },
  });
  mem.retire(target, closing);
  return closing;
}

// ---- resume: the one-call session-onboarding pack --------------------------------------------------

export interface ResumePack {
  generatedAt: number;
  since: number;
  pinned: MemoryRecord[];
  forbidden: MemoryRecord[];
  state: MemoryRecord[];
  added: MemoryRecord[];
  revised: Array<[MemoryRecord, MemoryRecord]>;
  openLoops: MemoryRecord[];
  conflicts: Conflict[];
  context: string;
  truncated: boolean;
}

/** Everything an agent needs to pick up where it left off: standing directives, forbidden rules, what
 * changed since `since` (default: 7 days ago), current state, open commitments and unresolved conflicts.
 * `context` is the same content as one block of at most `tokenBudget` tokens. */
export function resume(
  mem: Memory,
  opts: { scope?: Scope; project?: string | null; since?: number; tokenBudget?: number; now?: number } = {},
): ResumePack {
  const now = opts.now ?? Date.now() / 1000;
  const since = opts.since ?? now - 7 * 86_400;
  const scope = opts.project ? { ...(opts.scope ?? {}), project: opts.project } : (opts.scope ?? null);
  const budget = opts.tokenBudget ?? 900;

  const live = mem.store
    .all()
    .filter((r) => r.supersededBy === null && matchesFilter(r, scope))
    .sort((a, b) => b.updatedAt - a.updatedAt);
  const pinned = live.filter((r) => r.metadata.standing || r.kind === "mission");
  const forbidden = live.filter((r) => r.metadata.code_kind === "forbidden_action");
  const skip = new Set([...pinned, ...forbidden].map((r) => r.id));
  const state = memoryState(mem, { scope, limit: 0 }).filter((r) => !skip.has(r.id));
  const { added, revised } = memoryDiff(mem, since, { scope });
  const loops = openLoops(mem, { scope });
  const conflicts = memoryConflicts(mem, { scope, limit: 5 });

  const lines = [`RESUME (today is ${fmtDate(now)}; changes since ${fmtDate(since)})`];
  let used = approxTokens(lines[0]);
  let truncated = false;
  const emit = (header: string, rows: string[]): void => {
    if (!rows.length) return;
    if (used + approxTokens(header) + approxTokens(rows[0]) > budget) {
      truncated = true; // a header with nothing under it only misleads the reader
      return;
    }
    for (const line of [header, ...rows]) {
      const cost = approxTokens(line);
      if (used + cost > budget) {
        truncated = true;
        return;
      }
      lines.push(line);
      used += cost;
    }
  };
  const fmt = (r: MemoryRecord): string => formatRecord(r, { now });
  const brief = (r: MemoryRecord, max: number): string => cpSlice(oneLine(r.content), max);
  emit("PINNED:", pinned.map(fmt));
  emit("FORBIDDEN:", forbidden.map(fmt));
  emit("CHANGED (added):", added.map(fmt));
  emit("CHANGED (revised):", revised.map(([o, n]) => `${fmt(o)}\n    -> now: ${brief(n, 300)}`));
  emit("CURRENT STATE:", state.map(fmt));
  emit("OPEN LOOPS:", loops.map(fmt));
  emit(
    "CONFLICTS (unresolved — verify before relying on either):",
    conflicts.map((c) => `- [${c.signal}] "${brief(c.a, 200)}"  vs  "${brief(c.b, 200)}"`),
  );

  return {
    generatedAt: now, since, pinned, forbidden, state, added, revised,
    openLoops: loops, conflicts, context: lines.join("\n"), truncated,
  };
}
