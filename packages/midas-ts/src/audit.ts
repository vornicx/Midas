/** Audit artifacts, a port of `midas/audit.py`: why was a memory-justified use allowed or refused, who
 * produced the evidence, and which earlier beliefs did it replace. */
import type { GuardDecision, MemoryUse } from "./guard.js";
import type { GuardOptions, Memory } from "./memory.js";
import type { MemoryRecord } from "./types.js";

export function auditRecord(r: MemoryRecord) {
  return {
    id: r.id,
    content: r.content,
    kind: r.kind,
    importance: r.importance,
    provenance: r.provenance,
    actor: r.actor,
    source: r.source,
    created_at: r.createdAt,
    updated_at: r.updatedAt,
    superseded_by: r.supersededBy,
  };
}

/** Every version of the belief `recordId` belongs to, oldest first and the current one last. Empty when the
 * id is unknown. */
export function beliefHistory(mem: Memory, recordId: string): MemoryRecord[] {
  const target = mem.store.get(recordId);
  if (!target) return [];
  const namespace = target.metadata.namespace ?? null;
  const byId = new Map(
    mem.store
      .all()
      .filter((r) => (r.metadata.namespace ?? null) === namespace)
      .map((r) => [r.id, r]),
  );
  // supersededBy points at the NEWER record, and one update can replace several older ones.
  const replaced = new Map<string, MemoryRecord[]>();
  for (const r of byId.values()) {
    if (r.supersededBy !== null) replaced.set(r.supersededBy, [...(replaced.get(r.supersededBy) ?? []), r]);
  }

  let head = target;
  const seen = new Set([head.id]);
  for (;;) {
    const newer = head.supersededBy === null ? undefined : byId.get(head.supersededBy);
    if (!newer || seen.has(newer.id)) break;
    head = newer;
    seen.add(head.id);
  }

  const versions = new Map([[head.id, head]]);
  const pending = [head];
  while (pending.length) {
    for (const older of replaced.get(pending.pop()!.id) ?? []) {
      if (versions.has(older.id)) continue;
      versions.set(older.id, older);
      pending.push(older);
    }
  }
  versions.delete(head.id);
  return [...[...versions.values()].sort((a, b) => a.createdAt - b.createdAt), head];
}

/** The fraction of `records` with both a source and an actor; 1 when there are none. */
export function auditCompleteness(records: readonly MemoryRecord[]): number {
  if (!records.length) return 1;
  return records.filter((r) => r.source && r.actor).length / records.length;
}

export interface UseAudit extends Omit<GuardDecision, "evidence"> {
  query: string;
  audit_completeness: number;
  evidence: Array<ReturnType<typeof auditRecord> & { belief_history: Array<ReturnType<typeof auditRecord>> }>;
}

/** The guard decision for a proposed use, with the full provenance and belief history of each memory behind
 * it and the attributability score. */
export async function auditUse(
  mem: Memory,
  query: string,
  intendedUse: MemoryUse,
  opts: Omit<GuardOptions, "intendedUse"> = {},
): Promise<UseAudit> {
  const decision = await mem.guardReliance(query, { ...opts, intendedUse });
  const records = decision.evidence.map((e) => mem.store.get(e.id)).filter((r) => r !== null);
  return {
    query,
    intended_use: decision.intended_use,
    allowed: decision.allowed,
    reason: decision.reason,
    required_provenance: decision.required_provenance,
    audit_completeness: auditCompleteness(records),
    evidence: records.map((r) => ({ ...auditRecord(r), belief_history: beliefHistory(mem, r.id).map(auditRecord) })),
    blocked_ids: decision.blocked_ids,
  };
}
