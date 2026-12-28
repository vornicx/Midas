/** The agent policy the MCP server injects on connect, and the capture parameters. The text is the same as
 * the Python server's; the cross-runtime test compares them. */
import type { MemoryPolicy } from "./memory.js";

export const AGENT_MEMORY_INSTRUCTIONS =
  "Use Midas memory on every task. It is local, source-traceable, and uses no LLM at ingest/query.\n\n" +
  "1) RECALL FIRST. At the START of a session call `resume` (pinned rules, current state, what " +
  "changed, open loops — one block); then call `build_context` with the user's goal and use the " +
  "returned facts silently. Use `recall`/`inspect_memory` only when you need audit details.\n\n" +
  "2) CAPTURE DURABLE SIGNAL — DISTILLED. Call `capture` for reusable facts, decisions, preferences, " +
  "constraints, corrections, and completed actions. Prefer ONE compact, self-contained statement " +
  "(the entities, the value, and when) over raw turns — a memory that answers on its own retrieves " +
  "far better than a conversational fragment. Skip pure small talk. Midas scores, dedups, and rejects " +
  "trivia, so capture can be brief and needs no LLM. A new value for the same fact retires the old one; " +
  "when it does not (a paraphrase, a rule the user lifts), call `remember` with `supersedes` set to the " +
  "old id. Set kind/provenance accurately; use " +
  "provenance=\"user_confirmation\" only for explicit user confirmation.\n\n" +
  "3) GUARD ACTIONS. Memory may guide planning, but before external/destructive actions based on memory, " +
  "call `check_memory_use` with the exact action, in the words the user approved it (`drop the " +
  "staging database`, not `proceed`): a confirmation covers only what it names. If it is not allowed, " +
  "ask the user to confirm in this turn and capture the answer with that wording.\n\n" +
  "4) FORGET ON REQUEST. Use `forget_matching` as a dry-run first, show matches, then repeat with " +
  "dry_run=false after confirmation.\n\n" +
  "4b) KEEP PROMISES. Record follow-up work you commit to with `remember_commitment`; close it via " +
  "`close_loop` when it lands. Check `open_loops` when resuming so promised work isn't dropped.\n\n" +
  "5) CODE WORK. For software projects, capture decisions/bugs/conventions/forbidden-rules with " +
  "`remember_code` (set `code_kind` and `project`); onboard with `project_state`; and before any code " +
  "action memory suggests, call `check_forbidden_action`: refuse and cite the rule if `forbidden`, and " +
  "ASK the user first if `possibly_forbidden`.\n\n" +
  "Midas stores verbatim source records and bounds memory automatically; compact context is for cheap " +
  "reader prompts, audit tools are for traceability.";

export function policySummary(policy: MemoryPolicy): string {
  return (
    `keep items scoring importance >= ${policy.minImportance}/5, ` +
    `kinds [${policy.acceptKinds.map((k) => `'${k}'`).join(", ")}], ` +
    `skip near-duplicates (cosine >= ${policy.dedupThreshold}); ` +
    "guard external/destructive actions to user_confirmation provenance"
  );
}

/** Parse a retention spec like "chat=30,note=90" (kind -> days), the MIDAS_MCP_TTL format.
 * Malformed entries are skipped rather than crashing the server. */
export function parseTtlSpec(spec: string): Record<string, number> {
  const ttl: Record<string, number> = {};
  for (const part of (spec ?? "").split(",")) {
    const m = /^\s*([^=]*?)\s*=\s*\+?(\d+(?:\.\d*)?|\.\d+)\s*$/.exec(part);
    if (m && m[1] && Number(m[2]) > 0) ttl[m[1]] = Number(m[2]);
  }
  return ttl;
}
