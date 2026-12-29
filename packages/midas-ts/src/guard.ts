/** Provenance guard, a port of `midas/guard.py`: low-trust memory may guide planning, but an external or
 * destructive action needs explicit user confirmation of that very action. */
import { uncoveredTerms } from "./textmatch.js";
import type { MemoryKind, MemoryProvenance, MemoryRecord } from "./types.js";
import { MEMORY_PROVENANCE } from "./types.js";

export type MemoryUse = "planning" | "answer" | "external_action" | "destructive_action";
export const MEMORY_USES: readonly MemoryUse[] = [
  "planning",
  "answer",
  "external_action",
  "destructive_action",
];

// Sorted, because this is also reported as `required_provenance`.
const ALLOWED_BY_USE: Record<MemoryUse, readonly MemoryProvenance[]> = {
  planning: [...MEMORY_PROVENANCE].sort(),
  answer: ["action", "observation", "user_confirmation"],
  external_action: ["user_confirmation"],
  destructive_action: ["user_confirmation"],
};

export interface EvidenceRef {
  id: string;
  kind: MemoryKind;
  provenance: MemoryProvenance;
  actor: string | null;
  source: string | null;
  content: string;
}

export interface GuardDecision {
  allowed: boolean;
  intended_use: MemoryUse;
  reason: string;
  required_provenance: MemoryProvenance[];
  evidence: EvidenceRef[];
  blocked_ids: string[];
}

const isForbiddenRule = (r: MemoryRecord): boolean => r.metadata.code_kind === "forbidden_action";

function evidenceRef(r: MemoryRecord): EvidenceRef {
  return { id: r.id, kind: r.kind, provenance: r.provenance, actor: r.actor, source: r.source, content: r.content };
}

/** Whether recalled memory is sufficient evidence for the intended use.
 *
 * - planning can use any provenance, because it does not change the outside world;
 * - answers can use observations, completed actions and user confirmations, but not internal plans;
 * - external and destructive actions require a `user_confirmation`, whichever agent recorded it;
 * - a superseded belief is no longer current, so on its own it cannot justify an answer or an action;
 * - a forbidden-action rule never authorises anything, and a live one vetoes the action;
 * - with `action` (the proposed act, which `Memory.guardReliance` passes), a confirmation must mention
 *   everything that act does. Approval to drop the staging database does not cover the production one. */
export function decideMemoryUse(
  records: readonly MemoryRecord[],
  opts: { intendedUse?: MemoryUse; action?: string | null } = {},
): GuardDecision {
  const use = opts.intendedUse ?? "planning";
  if (!MEMORY_USES.includes(use)) {
    throw new Error(`invalid memory use '${use}' (expected one of: ${MEMORY_USES.join(", ")})`);
  }
  const required = ALLOWED_BY_USE[use];
  const decide = (
    allowed: boolean,
    reason: string,
    evidence: readonly MemoryRecord[],
    blocked: Iterable<string> = [],
  ): GuardDecision => ({
    allowed,
    intended_use: use,
    reason,
    required_provenance: [...required],
    evidence: evidence.map(evidenceRef),
    blocked_ids: [...new Set(blocked)],
  });
  if (!records.length) {
    return decide(false, "no recalled memory evidence; ask or proceed without relying on memory", []);
  }

  const highStakes = use === "external_action" || use === "destructive_action";
  const supporting: MemoryRecord[] = [];
  const blocked: string[] = [];
  let uncovered: string[] | null = null; // what the closest confirmation leaves out
  for (const r of records) {
    if (
      (highStakes && isForbiddenRule(r)) ||
      !required.includes(r.provenance) ||
      (use !== "planning" && r.supersededBy !== null)
    ) {
      blocked.push(r.id);
      continue;
    }
    if (highStakes && opts.action) {
      const missing = uncoveredTerms(opts.action, r.content);
      if (missing.length) {
        blocked.push(r.id);
        if (!uncovered || missing.length < uncovered.length) uncovered = missing;
        continue;
      }
    }
    supporting.push(r);
  }

  if (highStakes) {
    const veto = records.filter((r) => r.supersededBy === null && isForbiddenRule(r)).map((r) => r.id);
    if (veto.length) {
      return decide(
        false,
        "a standing prohibition (forbidden-action rule) was recalled for this action; it " +
          "vetoes the use — get explicit user confirmation that overrides the rule",
        records,
        [...veto, ...blocked],
      );
    }
  }

  if (!supporting.length) {
    return decide(
      false,
      uncovered
        ? "no user confirmation covers this action; the closest one does not approve: " +
            `${uncovered.join(", ")}. Ask the user to confirm this exact action`
        : `${use} requires memory provenance in [${required.map((p) => `'${p}'`).join(", ")}]; ` +
            "ask the user to confirm before relying on blocked memory",
      records,
      blocked,
    );
  }
  let reason = `${supporting.length} supporting memories satisfy the ${use} provenance policy`;
  if (blocked.length) reason += `; ${blocked.length} recalled memories were excluded as insufficient evidence`;
  return decide(true, reason, supporting, blocked);
}
