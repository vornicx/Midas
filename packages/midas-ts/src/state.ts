/** Project-state views over raw recall, a port of `midas/state.py`. Both answer questions that resemble no
 * single stored turn ("what do we currently believe?", "what changed?"), so they read the store and its
 * supersession links instead of searching by similarity. */
import { matchesFilter, type Memory } from "./memory.js";
import type { MemoryKind, MemoryRecord } from "./types.js";

/** The kinds that make up a project's state; chat turns and scratch notes stay recall-only. */
export const STATE_KINDS: readonly MemoryKind[] = ["constraint", "fact", "preference", "mission"];

export type Scope = Record<string, unknown> | null;

/** The live durable state of a scope, newest first. `limit: 0` means no limit. */
export function memoryState(
  mem: Memory,
  opts: { scope?: Scope; kinds?: readonly MemoryKind[] | null; limit?: number } = {},
): MemoryRecord[] {
  const kinds = opts.kinds === undefined ? STATE_KINDS : opts.kinds;
  const records = mem.store
    .all()
    .filter((r) => r.supersededBy === null && (!kinds || kinds.includes(r.kind)) && matchesFilter(r, opts.scope))
    .sort((a, b) => b.updatedAt - a.updatedAt);
  const limit = opts.limit ?? 50;
  return limit ? records.slice(0, limit) : records;
}

export interface MemoryDiff {
  /** New current beliefs. */
  added: MemoryRecord[];
  /** `[old, new]` pairs where a later belief replaced an earlier one. */
  revised: Array<[MemoryRecord, MemoryRecord]>;
}

/** Beliefs added or revised since `since` (epoch seconds), newest first. A revision is dated by the creation
 * of its replacement. */
export function memoryDiff(mem: Memory, since: number, opts: { scope?: Scope } = {}): MemoryDiff {
  const all = mem.store.all();
  const byId = new Map(all.map((r) => [r.id, r]));
  const replacements = new Set(all.map((r) => r.supersededBy));
  const added: MemoryRecord[] = [];
  const revised: Array<[MemoryRecord, MemoryRecord]> = [];
  for (const r of all) {
    if (!matchesFilter(r, opts.scope)) continue;
    if (r.supersededBy !== null) {
      const next = byId.get(r.supersededBy);
      if (next && next.createdAt >= since && matchesFilter(next, opts.scope)) revised.push([r, next]);
    } else if (r.createdAt >= since && !replacements.has(r.id)) {
      added.push(r);
    }
  }
  added.sort((a, b) => b.createdAt - a.createdAt);
  revised.sort((a, b) => b[1].createdAt - a[1].createdAt);
  return { added, revised };
}
