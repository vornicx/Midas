export * from "./types.js";
export {
  DEFAULT_LOCAL_MODEL,
  HashingEmbedder,
  LocalEmbedder,
  cosine,
  embedQuery,
  l2Normalize,
  resolveModel,
  tokenize,
  type Embedder,
} from "./embeddings.js";
export {
  contentImportance,
  isStandingInstruction,
  structuralImportance,
  type ImportanceScorer,
} from "./importance.js";
export { BM25 } from "./bm25.js";
export { InMemoryStore, SQLiteStore, type AuditEntry, type Predicate } from "./store.js";
export {
  Memory,
  DEFAULT_POLICY,
  DURABLE_KINDS,
  approxTokens,
  formatRecord,
  type CaptureResult,
  type ContextBlock,
  type ContextOptions,
  type GuardOptions,
  type MemoryOptions,
  type MemoryPolicy,
  type RecallOptions,
  type RememberOptions,
} from "./memory.js";
export { AGENT_MEMORY_INSTRUCTIONS, parseTtlSpec, policySummary } from "./policy.js";
export {
  closeLoop,
  memoryConflicts,
  openLoops,
  rememberCommitment,
  resume,
  type Conflict,
  type ResumePack,
} from "./continuity.js";
export { memoryDiff, memoryState, type MemoryDiff } from "./state.js";
export {
  CODE_KINDS,
  isForbidden,
  projectState,
  rememberCode,
  type CodeKind,
  type CodeMemoryOptions,
  type ForbiddenOptions,
} from "./coding.js";
export { auditCompleteness, auditUse, beliefHistory, type UseAudit } from "./audit.js";
export { decideMemoryUse, MEMORY_USES, type EvidenceRef, type GuardDecision, type MemoryUse } from "./guard.js";
export { projectScope, type ProjectScope } from "./project_scope.js";
export { disagreement, mentions, restates, revises, uncoveredTerms } from "./textmatch.js";
