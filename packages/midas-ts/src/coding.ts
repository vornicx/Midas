/** Coding-agent memory vocabulary, a port of `midas/coding.py`: each code memory is an ordinary record of
 * some `MemoryKind` plus a `code_kind` tag and a `project`, so recall, supersession, forgetting and the
 * guard treat it like any other. */
import { cosine } from "./embeddings.js";
import type { Memory } from "./memory.js";
import { actWords } from "./textmatch.js";
import type { MemoryKind, MemoryProvenance, MemoryRecord } from "./types.js";

// code_kind -> [core kind, default importance, default provenance]
const CODE_KIND_MAP = {
  architecture_decision: ["constraint", 5, "observation"],
  dependency_choice: ["fact", 4, "observation"],
  convention: ["constraint", 4, "observation"],
  bug_fixed: ["note", 3, "action"],
  recurring_failure: ["note", 4, "action"],
  forbidden_action: ["constraint", 5, "user_confirmation"],
  command_worked: ["note", 2, "action"],
  command_failed: ["note", 3, "action"],
} as const satisfies Record<string, readonly [MemoryKind, number, MemoryProvenance]>;

export type CodeKind = keyof typeof CODE_KIND_MAP;
export const CODE_KINDS = Object.keys(CODE_KIND_MAP) as readonly CodeKind[];

export interface CodeMemoryOptions {
  project: string;
  provenance?: MemoryProvenance | null;
  importance?: number | null;
  actor?: string | null;
  source?: string | null;
  metadata?: Record<string, unknown>;
  createdAt?: number | null;
}

/** Store a code memory. `provenance` and `importance` override the defaults of its kind, for example for an
 * architecture decision the user actually confirmed. */
export async function rememberCode(
  mem: Memory,
  content: string,
  codeKind: CodeKind,
  opts: CodeMemoryOptions,
): Promise<MemoryRecord> {
  if (!Object.hasOwn(CODE_KIND_MAP, codeKind)) {
    throw new Error(`unknown code_kind '${codeKind}' (expected one of: ${CODE_KINDS.join(", ")})`);
  }
  const [kind, importance, provenance] = CODE_KIND_MAP[codeKind];
  return mem.remember(content, {
    kind,
    importance: opts.importance ?? importance,
    provenance: opts.provenance ?? provenance,
    actor: opts.actor,
    source: opts.source,
    metadata: { ...(opts.metadata ?? {}), code_kind: codeKind, project: opts.project },
    createdAt: opts.createdAt,
  });
}

const casefold = (s: string): string => s.toLowerCase().toUpperCase().toLowerCase(); // also "ß" == "SS"

/** `null` matches any project. Names compare without case: a rule that silently misses because of a capital
 * letter fails open. */
function sameProject(record: MemoryRecord, project: string | null): boolean {
  return project === null || casefold(String(record.metadata.project || "")) === casefold(project);
}

/** The live (non-superseded) code memories of a project grouped by `code_kind`, newest first: the
 * onboarding view for a coding agent. */
export function projectState(
  mem: Memory,
  project: string,
  opts: { limit?: number; namespace?: string | null } = {},
): Record<string, MemoryRecord[]> {
  const records = mem.store
    .all()
    .filter(
      (r) =>
        r.supersededBy === null &&
        r.metadata.code_kind &&
        (sameProject(r, project) || (r.metadata.project_scope_name && r.metadata.namespace === project)) &&
        (opts.namespace == null || r.metadata.namespace === opts.namespace),
    )
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, opts.limit ?? 200);
  const grouped: Record<string, MemoryRecord[]> = {};
  for (const r of records) (grouped[String(r.metadata.code_kind)] ??= []).push(r);
  return grouped;
}

// How a rule is phrased, as opposed to the act it forbids.
const RULE_FRAME = new Set("never not no don must forbidden prohibit nunca jamas prohibido".split(" "));

export interface ForbiddenOptions {
  minOverlap?: number;
  minShared?: number;
  minSimilarity?: number;
  namespace?: string | null;
}

/** The live forbidden-action rules among `records` that `action` falls under. A rule matches on either of
 * two signals:
 *
 * - lexical: it shares at least `minShared` content words with the action, covering `minOverlap` of the
 *   action's words or 3/4 of the rule's, so a long command line cannot dilute the match;
 * - semantic, when the action's `embedding` is given: cosine >= `minSimilarity`. It catches paraphrases but
 *   is noisy (about 31% false positives in the Python project's evaluation), so treat a semantic-only match
 *   as "ask the user" rather than as a refusal. */
export function forbiddenRules(
  records: readonly MemoryRecord[],
  action: string,
  opts: ForbiddenOptions & { project?: string | null; embedding?: Float32Array | null } = {},
): MemoryRecord[] {
  const act = new Set(actWords(action));
  return records.filter((r) => {
    if (
      r.metadata.code_kind !== "forbidden_action" ||
      r.supersededBy !== null ||
      !sameProject(r, opts.project ?? null) ||
      (opts.namespace != null && r.metadata.namespace !== opts.namespace)
    ) {
      return false;
    }
    const rule = new Set(actWords(r.content).filter((w) => !RULE_FRAME.has(w)));
    const shared = [...act].filter((w) => rule.has(w)).length;
    return (
      (shared >= (opts.minShared ?? 2) &&
        (shared / act.size >= (opts.minOverlap ?? 0.5) || shared / rule.size >= 0.75)) ||
      (!!opts.embedding && !!r.embedding && cosine(opts.embedding, r.embedding) >= (opts.minSimilarity ?? 0.58))
    );
  });
}

/** The live forbidden-action rules a proposed action falls under; empty means none matched. A null `project`
 * checks the rules of every project. Set `useEmbeddings: false` for the high-precision lexical signal. */
export async function isForbidden(
  mem: Memory,
  action: string,
  project: string | null,
  opts: ForbiddenOptions & { useEmbeddings?: boolean } = {},
): Promise<MemoryRecord[]> {
  const embedding = opts.useEmbeddings === false ? null : await mem.embedder.embed(action);
  return forbiddenRules(mem.store.all(), action, { ...opts, project, embedding });
}
