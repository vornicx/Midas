/** Midas as an MCP server over stdio: the tools, arguments and annotations of the Python
 * `midas.mcp_server`, the same injected policy and the same SQLite file, which both can use at once. No LLM
 * at ingest or query. README.md lists what only the Python package has. */
import { randomUUID } from "node:crypto";
import { createRequire } from "node:module";
import { homedir } from "node:os";
import { basename, join } from "node:path";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";

import { auditUse } from "./audit.js";
import { CODE_KINDS, isForbidden, projectState, rememberCode, type CodeKind } from "./coding.js";
import {
  closeLoop,
  memoryConflicts,
  openLoops,
  rememberCommitment,
  resume,
  type Conflict,
} from "./continuity.js";
import { HashingEmbedder, LocalEmbedder, resolveModel, type Embedder } from "./embeddings.js";
import { MEMORY_USES } from "./guard.js";
import { structuralImportance } from "./importance.js";
import { DEFAULT_POLICY, Memory, type MemoryPolicy } from "./memory.js";
import { AGENT_MEMORY_INSTRUCTIONS, parseTtlSpec, policySummary } from "./policy.js";
import { gitOutput, projectScope } from "./project_scope.js";
import { memoryDiff, memoryState } from "./state.js";
import { InMemoryStore, SQLiteStore } from "./store.js";
import { MEMORY_KINDS, MEMORY_PROVENANCE, type MemoryKind, type MemoryRecord } from "./types.js";

const VERSION = (createRequire(import.meta.url)("../package.json") as { version: string }).version;
const log = (message: string): void => console.error(`[midas-mcp-ts] ${message}`);

export interface ServerConfig {
  /** SQLite path, or ":memory:" for a store that lasts as long as the process. */
  db: string;
  /** "local", "multilingual", "hashing" or a model id. */
  embedder: string;
  threads: number;
  client: string;
  actor: string;
  /** Replaces the session name "default", so memories of separate sessions are not taken for one thread. */
  sessionId: string;
  namespace: string;
  /** Set when the namespace came from `auto`: the session is confined to its project. */
  projectName: string | null;
  /** The directory and commit the server was started in, stamped on every write. */
  origin: Record<string, string>;
  policy: MemoryPolicy;
  maxRecords: number;
  supersede: boolean;
  supersedeConversational: boolean;
  pinned: number;
  ttl: Record<string, number>;
  autoMaintainMinutes: number;
}

/** Read a whole-number setting. Clients pass blank fields as "" and numbers as "2.0"; a value that is not a
 * number falls back to the default with a note, because a typo should not stop the server. */
function envInt(env: NodeJS.ProcessEnv, name: string, fallback: number): number {
  const raw = (env[name] ?? "").trim();
  if (!raw) return fallback;
  if (Number.isFinite(Number(raw))) return Math.trunc(Number(raw));
  log(`ignoring ${name}='${raw}': not a number (using ${fallback})`);
  return fallback;
}

/** The server's settings from `MIDAS_MCP_*` variables. A blank variable counts as unset. */
export function loadConfig(env: NodeJS.ProcessEnv = process.env, cwd: string = process.cwd()): ServerConfig {
  if (env.MIDAS_MCP_KEY) {
    // Opening the store unencrypted would put on disk in clear text what the user asked to protect.
    throw new Error(
      "MIDAS_MCP_KEY is set, but this server cannot encrypt the store. Use the Python server " +
        '(`pip install "midas-memory[mcp,encrypted]"`) or unset MIDAS_MCP_KEY to store in plain text',
    );
  }
  for (const [name, off] of [["MIDAS_MCP_NLI", "0"], ["MIDAS_MCP_ANN", "0"]]) {
    if (env[name] && env[name] !== off) log(`${name} is not supported by this server and has no effect`);
  }
  const client = env.MIDAS_MCP_CLIENT || "agent";
  const scope = env.MIDAS_MCP_NAMESPACE === "auto" ? projectScope(cwd) : null;
  const origin: Record<string, string> = {};
  if (basename(cwd)) origin.cwd = basename(cwd);
  const commit = gitOutput(cwd, "rev-parse", "--short", "HEAD");
  if (commit) {
    origin.git = commit;
    origin.branch = gitOutput(cwd, "rev-parse", "--abbrev-ref", "HEAD");
  }
  return {
    db: env.MIDAS_MCP_DB || join(homedir(), ".midas", "memory.sqlite3"),
    embedder: env.MIDAS_MCP_EMBEDDER || "local",
    threads: Math.max(1, envInt(env, "MIDAS_MCP_MODEL_THREADS", 2)),
    client,
    actor: env.MIDAS_MCP_ACTOR || client,
    sessionId: randomUUID().replaceAll("-", ""), // each client starts its own server process
    namespace: scope?.namespace ?? env.MIDAS_MCP_NAMESPACE ?? "",
    projectName: scope?.name ?? null,
    origin,
    policy: { ...DEFAULT_POLICY, minImportance: envInt(env, "MIDAS_MCP_MIN_IMPORTANCE", 2) },
    maxRecords: Math.max(0, envInt(env, "MIDAS_MCP_MAX_RECORDS", 0)),
    supersede: env.MIDAS_MCP_SUPERSEDE !== "0",
    supersedeConversational: env.MIDAS_MCP_SUPERSEDE_CONVO === "1",
    pinned: Math.max(0, envInt(env, "MIDAS_MCP_PINNED", 2)),
    ttl: parseTtlSpec(env.MIDAS_MCP_TTL ?? ""),
    autoMaintainMinutes: Math.max(0, envInt(env, "MIDAS_MCP_AUTO_MAINTAIN", 0)),
  };
}

export function openStore(config: ServerConfig): InMemoryStore {
  if (config.db === ":memory:") {
    log("memory: not saved (MIDAS_MCP_DB=:memory:)");
    return new InMemoryStore();
  }
  let store: SQLiteStore;
  try {
    store = new SQLiteStore(config.db);
  } catch (err) {
    const message = (err as Error).message;
    throw new Error(
      `cannot open the memory store ${config.db}: ${message}` +
        (/not a database/i.test(message) ? " (or it is encrypted, which only the Python server can read)" : ""),
      { cause: err },
    );
  }
  log(`memory: ${store.path}`);
  return store;
}

async function buildEmbedder(config: ServerConfig, store: InMemoryStore): Promise<Embedder> {
  const choice = config.embedder;
  if (choice.toLowerCase() === "hashing") return new HashingEmbedder();
  if (choice.toLowerCase() === "local") {
    // A store written without the local model holds only hashing vectors, which that model cannot search.
    const hashing = new HashingEmbedder();
    const widths = store.embeddingDimensions();
    if (widths.size === 1 && widths.has(hashing.dim)) {
      log(`retaining hashing for existing ${hashing.dim}-dimensional memory`);
      return hashing;
    }
  }
  try {
    const embedder = await LocalEmbedder.create(resolveModel(choice, store.embeddingDimensions()), { threads: config.threads });
    log(`semantic embeddings: ${embedder.model} (${embedder.dim}d, local ONNX)`);
    return embedder;
  } catch (err) {
    log(`local embedder unavailable (${(err as Error).message}); using hashing`);
    return new HashingEmbedder();
  }
}

/** Say so when stored vectors come from another model: semantic recall cannot see those records. */
function embeddingMismatch(mem: Memory): string | null {
  const others = [...mem.store.embeddingDimensions()].filter((d) => d !== mem.embedder.dim).sort((a, b) => a - b);
  if (!others.length) return null;
  return (
    `some memories were embedded with another model (${others.join(", ")} dimensions, current ` +
    `${mem.embedder.dim}) and are invisible to semantic recall; use the same MIDAS_MCP_EMBEDDER that wrote ` +
    "them, or run `midas reindex` from the Python package"
  );
}

export async function buildMemory(config: ServerConfig, store: InMemoryStore = openStore(config)): Promise<Memory> {
  const mem = new Memory({
    store,
    embedder: await buildEmbedder(config, store),
    importanceScorer: structuralImportance,
    policy: config.policy,
    supersede: config.supersede || config.supersedeConversational,
    supersedeConversational: config.supersedeConversational,
    detectStanding: config.pinned > 0,
  });
  const warning = embeddingMismatch(mem);
  if (warning) log(warning);
  return mem;
}

/** A bare date means "by the end of that day"; a time without an offset is UTC. */
function parseAsOf(value: string): number | null {
  value = value.trim();
  if (!value) return null;
  const m = /^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(Z|[+-]\d{2}:\d{2})?)?$/i.exec(value);
  const day = m ? new Date(`${m[1]}T00:00:00Z`) : null;
  const moment = m && Date.parse(`${m[1]}T${m[2] ?? "00:00"}${(m[3] ?? "Z").toUpperCase()}`) / 1000;
  if (!m || !moment || Number.isNaN(day!.getTime()) || day!.toISOString().slice(0, 10) !== m[1]) {
    throw new Error(`invalid as_of '${value}' (expected an ISO date such as 2026-06-30, or a date and time)`);
  }
  return m[2] ? moment : moment + 86_400 - 1e-6;
}

function serializeRecord(r: MemoryRecord) {
  return {
    id: r.id,
    kind: r.kind,
    importance: r.importance,
    provenance: r.provenance,
    actor: r.actor,
    source: r.source,
    metadata: r.metadata,
    created_at: r.createdAt,
    updated_at: r.updatedAt,
    superseded_by: r.supersededBy,
    content: r.content,
  };
}

const round3 = (x: number): number => Math.round(x * 1000) / 1000;
const text = (data: string) => ({ content: [{ type: "text" as const, text: data }] });
const json = (data: unknown) => text(JSON.stringify(data, null, 2));
const serializeConflict = (c: Conflict) => ({
  signal: c.signal,
  similarity: round3(c.similarity),
  a: serializeRecord(c.a),
  b: serializeRecord(c.b),
});

// Arguments and annotations shared by several tools.
const str = (fallback = "") => z.string().default(fallback);
const int = (fallback: number, min = 0) => z.number().int().min(min).default(fallback);
const provenanceArg = z.enum(MEMORY_PROVENANCE).default("observation");
const READ = { readOnlyHint: true, openWorldHint: false };
const WRITE = { readOnlyHint: false, destructiveHint: false };
const DELETE = { readOnlyHint: false, destructiveHint: true };

/** Build the server around an engine that may still be loading its embedding model: the MCP handshake must
 * not wait for a model download, so each tool call waits instead. */
export function createServer(memory: Memory | Promise<Memory>, config: ServerConfig): McpServer {
  const server = new McpServer(
    { name: "midas-memory", version: VERSION },
    { instructions: AGENT_MEMORY_INSTRUCTIONS },
  );
  const isolated = config.projectName === null ? null : config.namespace;

  const ns = (namespace: string): string => {
    if (isolated !== null && namespace && namespace !== isolated) {
      throw new Error("This session is scoped to its current project.");
    }
    return namespace || config.namespace;
  };
  const nsFilter = (namespace: string): { namespace: string } | null => {
    const n = ns(namespace);
    return n ? { namespace: n } : null;
  };
  const inSessionScope = (r: MemoryRecord): boolean => isolated === null || r.metadata.namespace === isolated;
  /** Who wrote it, in which conversation, project and commit. */
  const stamp = (namespace: string, session: string) => {
    const n = ns(namespace);
    if (session === "default") session = config.sessionId;
    return {
      source: `mcp:${config.client}:${session}`,
      metadata: {
        session,
        ...(n ? { namespace: n } : {}),
        ...(config.projectName !== null ? { project_scope_name: config.projectName } : {}),
        ...(Object.keys(config.origin).length ? { origin: config.origin } : {}),
      },
    };
  };
  const count = (mem: Memory): number => mem.store.all().filter(inSessionScope).length;
  const trimAfterWrite = (mem: Memory): void => {
    if (config.maxRecords && count(mem) > config.maxRecords) {
      mem.forgetDecayed({ maxRecords: config.maxRecords, namespace: isolated });
    }
  };

  server.registerTool(
    "remember",
    {
      title: "Remember",
      description: `Store a memory for later recall.

content: text to remember (a fact, decision, preference, or conversation turn).
kind: note | chat | fact | preference | constraint | mission | commitment.
importance: 1-5 (higher is weighted up in recall and protected from forgetting). 0 = auto-derive
    from content (no LLM): concrete facts score higher than chit-chat.
session: conversation/thread id used to group related memories.
provenance: planning | action | observation | user_confirmation. Use user_confirmation only when
    the user explicitly confirmed the content; external actions may rely only on that provenance.
actor: agent/process that produced the memory (default: MIDAS_MCP_ACTOR).
namespace: scope tag (e.g. a project or user id); defaults to MIDAS_MCP_NAMESPACE.
supersedes: id of the memory this one replaces. Clear updates ("X is now Y") are detected without
    it; use it when the new wording differs, or to lift a forbidden-action rule. Replacing a
    user-confirmed memory needs provenance="user_confirmation".`,
      inputSchema: {
        content: z.string(),
        kind: z.enum(MEMORY_KINDS).default("note"),
        importance: int(0).pipe(z.number().max(5)),
        session: str("default"),
        provenance: provenanceArg,
        actor: str(),
        namespace: str(),
        supersedes: str(),
      },
      annotations: { title: "Remember", ...WRITE },
    },
    async (args) => {
      const mem = await memory;
      const record = await mem.remember(args.content, {
        kind: args.kind,
        importance: args.importance || null,
        provenance: args.provenance,
        actor: args.actor || config.actor,
        supersedes: args.supersedes || null,
        ...stamp(args.namespace, args.session),
      });
      trimAfterWrite(mem);
      return text(`remembered (${record.id})`);
    },
  );

  server.registerTool(
    "capture",
    {
      title: "Capture turn",
      description: `Offer a turn to memory; Midas decides whether to keep it (no LLM).

Forward anything that might be durable: a fact, decision, preference, constraint, or correction.
Midas scores its importance and keeps it only if it clears the relevance policy and isn't a
duplicate, so you can capture freely without polluting memory. Returns whether it was stored and
why (so you learn the bar). This is the workhorse for hands-off, automatic remembering.
kind: note | chat | fact | preference | constraint | mission.
provenance: planning | action | observation | user_confirmation.`,
      inputSchema: {
        content: z.string(),
        kind: z.enum(MEMORY_KINDS).default("chat"),
        session: str("default"),
        provenance: provenanceArg,
        actor: str(),
        namespace: str(),
      },
      annotations: { title: "Capture turn", ...WRITE },
    },
    async (args) => {
      const mem = await memory;
      const result = await mem.capture(args.content, {
        kind: args.kind,
        provenance: args.provenance,
        actor: args.actor || config.actor,
        ...stamp(args.namespace, args.session),
      });
      if (result.stored) trimAfterWrite(mem);
      return json({
        stored: result.stored,
        reason: result.reason,
        importance: result.importance,
        id: result.record?.id ?? null,
        provenance: result.record?.provenance ?? null,
        actor: result.record?.actor ?? null,
      });
    },
  );

  server.registerTool(
    "remember_code",
    {
      title: "Remember code memory",
      description: `Capture a CODE memory tagged by category + project, for the coding-agent views. code_kind: one of
architecture_decision | dependency_choice | convention | bug_fixed | recurring_failure |
forbidden_action | command_worked | command_failed. Use forbidden_action for rules the agent must not
violate (they gate \`check_forbidden_action\`); afterwards \`project_state\` shows the live state by
category. No LLM. Set provenance="user_confirmation" only when the user explicitly confirmed it.`,
      inputSchema: {
        content: z.string(),
        code_kind: z.enum(CODE_KINDS as readonly [CodeKind, ...CodeKind[]]),
        project: z.string(),
        provenance: z.enum(["", ...MEMORY_PROVENANCE]).default(""),
        importance: int(0).pipe(z.number().max(5)),
        session: str("default"),
        namespace: str(),
      },
      annotations: { title: "Remember code memory", ...WRITE },
    },
    async (args) => {
      const mem = await memory;
      const record = await rememberCode(mem, args.content, args.code_kind, {
        project: args.project,
        provenance: args.provenance || null,
        importance: args.importance || null,
        actor: config.actor,
        ...stamp(args.namespace, args.session),
      });
      trimAfterWrite(mem);
      return json(serializeRecord(record));
    },
  );

  server.registerTool(
    "recall",
    {
      title: "Recall",
      description: `Retrieve relevant memories with deterministic, source-traceable evidence.

Returns exact stored text plus provenance/source/timestamps and, by default, score components
(relevance, importance_norm, recency). No LLM rewrites or rationales are generated.
Set hybrid=true to fuse BM25 lexical matching with semantic recall: useful when the query is
an exact identifier (an error code, a function name) rather than a paraphrase.
as_of: ISO date (YYYY-MM-DD, through the end of that day) for a HISTORICAL query, "what did
memory say on that date": later records are excluded and revised beliefs resolve to the version valid then.`,
      inputSchema: {
        query: z.string(),
        limit: int(5, 1),
        kind: z.enum(["", ...MEMORY_KINDS]).nullable().default(null),
        min_importance: int(0),
        min_relevance: z.number().default(0),
        hybrid: z.boolean().default(false),
        fusion: z.enum(["rrf", "max"]).default("rrf"),
        pool: int(0),
        explain: z.boolean().default(true),
        namespace: str(),
        as_of: str(),
      },
      annotations: { title: "Recall", ...READ },
    },
    async (args) => {
      const mem = await memory;
      const hits = await mem.recall(args.query, {
        limit: args.limit,
        kind: args.kind || null,
        minImportance: args.min_importance || null,
        minRelevance: args.min_relevance || null,
        hybrid: args.hybrid,
        fusion: args.fusion,
        pool: args.pool || null,
        metadataFilter: nsFilter(args.namespace),
        asOf: parseAsOf(args.as_of),
      });
      return json(
        hits.map((h) => {
          const components = {
            relevance: round3(h.relevance),
            importance_norm: round3(h.importanceNorm),
            recency: round3(h.recency),
          };
          const score = round3(h.score);
          if (!args.explain) return { ...serializeRecord(h.record), score };
          return {
            ...serializeRecord(h.record),
            score,
            explanation: {
              score,
              ...components,
              formula: "score = relevance + 0.3*importance_norm + 0.2*recency",
            },
            ...components,
          };
        }),
      );
    },
  );

  server.registerTool(
    "inspect_memory",
    {
      title: "Inspect memory",
      description: "Inspect one stored memory by id without search, mutation, or embedding exposure.",
      inputSchema: { memory_id: z.string() },
      annotations: { title: "Inspect memory", ...READ },
    },
    async (args) => {
      const record = (await memory).store.get(args.memory_id);
      if (!record || !inSessionScope(record)) return json({ found: false, id: args.memory_id });
      return json({ found: true, ...serializeRecord(record) });
    },
  );

  server.registerTool(
    "build_context",
    {
      title: "Build context",
      description: `Assemble a budgeted, prompt-ready context block for a query.

Highest-value memories first, with same-session neighbours pulled in, trimmed to token_budget.
Drop the returned string straight into an LLM prompt. It uses lean memory lines by default;
call \`recall\` or \`inspect_memory\` when you need full provenance/source evidence. Each line is dated
and the header anchors today's date so the reader can resolve relative time. Standing user
directives ("from now on…", "always…") are pinned in regardless of query relevance.`,
      inputSchema: {
        query: z.string(),
        token_budget: int(512),
        limit: int(6, 1),
        hybrid: z.boolean().default(false),
        namespace: str(),
      },
      annotations: { title: "Build context", ...READ },
    },
    async (args) => {
      const mem = await memory;
      const block = await mem.buildContext(args.query, {
        tokenBudget: args.token_budget,
        limit: args.limit,
        hybrid: args.hybrid,
        metadataFilter: nsFilter(args.namespace),
        window: 1,
        threadKey: "session",
        pinnedLimit: config.pinned,
      });
      return text(block.text);
    },
  );

  server.registerTool(
    "memory_state",
    {
      title: "Memory state",
      description: `The CURRENT durable state of a project/scope: the live (non-superseded) decisions, constraints,
facts, and preferences, newest first. Use this to ONBOARD into a project or before planning, when
a broad 'what's the current state?' has no single matching turn, so \`recall\` under-retrieves. Not a
similarity search and no LLM. kinds: optional comma list (constraint,fact,preference,mission) to
narrow; empty = all durable kinds.`,
      inputSchema: { namespace: str(), kinds: str(), limit: int(50) },
      annotations: { title: "Memory state", ...READ },
    },
    async (args) => {
      const kinds = args.kinds.split(",").map((k) => k.trim()).filter(Boolean);
      const records = memoryState(await memory, {
        scope: nsFilter(args.namespace),
        limit: args.limit,
        kinds: kinds.length ? (kinds as MemoryKind[]) : undefined,
      });
      return json({ count: records.length, state: records.map(serializeRecord) });
    },
  );

  // Clamped to the epoch, so an enormous `hours` means "everything".
  const hoursAgo = (hours: number): number => Math.max(0, Date.now() / 1000 - hours * 3600);

  server.registerTool(
    "memory_diff",
    {
      title: "Memory diff",
      description: `What CHANGED in memory in the last \`hours\`: beliefs newly added, and beliefs revised (old -> new).
The 'what's new since our last session' view for resuming long-horizon work without re-reading
everything. Deterministic, no LLM.`,
      inputSchema: { hours: z.number().min(0).default(24), namespace: str() },
      annotations: { title: "Memory diff", ...READ },
    },
    async (args) => {
      const diff = memoryDiff(await memory, hoursAgo(args.hours), { scope: nsFilter(args.namespace) });
      return json({
        since_hours: args.hours,
        added: diff.added.map(serializeRecord),
        revised: diff.revised.map(([o, n]) => ({ old: serializeRecord(o), new: serializeRecord(n) })),
      });
    },
  );

  server.registerTool(
    "resume",
    {
      title: "Resume session",
      description: `START OF SESSION: everything needed to pick up where the last session left off, in ONE call:
pinned standing directives, live forbidden rules, what changed in the last \`hours\` (default: a
week), the current durable state, open commitments, and unresolved memory conflicts. \`context\` is
prompt-ready and token-budgeted; use it silently, then work. Complements \`build_context\` (which
needs a query): resume is the query-less session start. Deterministic, no LLM.`,
      inputSchema: {
        project: str(),
        namespace: str(),
        hours: z.number().min(0).default(168),
        token_budget: int(900),
      },
      annotations: { title: "Resume session", ...READ },
    },
    async (args) => {
      const pack = resume(await memory, {
        scope: nsFilter(args.namespace),
        project: args.project || null,
        since: hoursAgo(args.hours),
        tokenBudget: args.token_budget,
      });
      return json({
        context: pack.context,
        truncated: pack.truncated,
        counts: {
          pinned: pack.pinned.length,
          forbidden: pack.forbidden.length,
          state: pack.state.length,
          added: pack.added.length,
          revised: pack.revised.length,
          open_loops: pack.openLoops.length,
          conflicts: pack.conflicts.length,
        },
        open_loops: pack.openLoops.map(serializeRecord),
        conflicts: pack.conflicts.map(serializeConflict),
      });
    },
  );

  server.registerTool(
    "memory_conflicts",
    {
      title: "Memory conflicts",
      description: `Live beliefs that CONTRADICT each other with neither superseding the other: the multi-agent
failure mode where two clients wrote opposite facts into the shared memory and both stayed live.
Returns ranked candidate pairs (same-slot heuristic: numbers disagree, another value for the same
thing, or one side negates). Midas never resolves these silently: verify with the user, then
\`forget\` the wrong one or capture the corrected value (which supersedes). No LLM.`,
      inputSchema: { namespace: str(), limit: int(10, 1) },
      annotations: { title: "Memory conflicts", ...READ },
    },
    async (args) => {
      const found = memoryConflicts(await memory, { scope: nsFilter(args.namespace), limit: args.limit });
      return json({
        count: found.length,
        conflicts: found.map((c) => ({ ...serializeConflict(c), strength: round3(c.strength) })),
      });
    },
  );

  server.registerTool(
    "open_loops",
    {
      title: "Open loops",
      description: `Unresolved commitments (work someone said WOULD be done and never closed), oldest (most
overdue) first. Continuity is not only facts: check this when resuming so promised work isn't
silently dropped. Record one with \`remember_commitment\`; close it with \`close_loop\`.`,
      inputSchema: { project: str(), namespace: str(), limit: int(20) },
      annotations: { title: "Open loops", ...READ },
    },
    async (args) => {
      const records = openLoops(await memory, {
        scope: { ...nsFilter(args.namespace), ...(args.project ? { project: args.project } : {}) },
        limit: args.limit,
      });
      return json({ count: records.length, open_loops: records.map(serializeRecord) });
    },
  );

  server.registerTool(
    "remember_commitment",
    {
      title: "Remember commitment",
      description: `Record a commitment (an OPEN LOOP): work you or the user said WILL be done: a promised fix,
a follow-up, a migration to finish. It stays visible in \`open_loops\`/\`resume\` until closed with
\`close_loop\`, so promises survive across sessions. due: optional free-text deadline.`,
      inputSchema: {
        content: z.string(),
        project: str(),
        due: str(),
        session: str("default"),
        namespace: str(),
      },
      annotations: { title: "Remember commitment", ...WRITE },
    },
    async (args) => {
      const record = await rememberCommitment(await memory, args.content, {
        project: args.project || null,
        due: args.due || null,
        actor: config.actor,
        ...stamp(args.namespace, args.session),
      });
      return text(`commitment recorded (${record.id}) — close it with close_loop when done`);
    },
  );

  server.registerTool(
    "close_loop",
    {
      title: "Close loop",
      description: `Close an open commitment: records the resolution and supersedes the open loop with it, so
\`open_loops\` stops returning it while the promise -> resolution history stays auditable. Get
\`loop_id\` from \`open_loops\` (the record id).`,
      inputSchema: { loop_id: z.string(), resolution: z.string() },
      annotations: { title: "Close loop", ...WRITE },
    },
    async (args) => {
      const mem = await memory;
      const target = mem.store.get(args.loop_id);
      if (target && !inSessionScope(target)) return text(`no open commitment with id '${args.loop_id}'`);
      try {
        const record = await closeLoop(mem, args.loop_id, args.resolution, { actor: config.actor });
        return text(`loop closed (${args.loop_id} -> ${record.id})`);
      } catch (err) {
        return text((err as Error).message);
      }
    },
  );

  server.registerTool(
    "project_state",
    {
      title: "Project state",
      description: `The current code-state of a project for a coding agent, grouped by code_kind
(architecture_decision, bug_fixed, convention, forbidden_action, dependency_choice, ...). Live
(non-superseded) memories only. Call this to ONBOARD into a project, or to see what is decided and
what is forbidden before acting. Deterministic, no LLM. Capture code memories with \`remember_code\`
(it tags \`code_kind\` + \`project\`).`,
      inputSchema: { project: z.string(), limit: int(200) },
      annotations: { title: "Project state", ...READ },
    },
    async (args) => {
      const grouped = projectState(await memory, args.project, { limit: args.limit, namespace: isolated });
      const entries = Object.entries(grouped);
      return json({
        project: args.project,
        counts: Object.fromEntries(entries.map(([k, records]) => [k, records.length])),
        state: Object.fromEntries(entries.map(([k, records]) => [k, records.map(serializeRecord)])),
      });
    },
  );

  server.registerTool(
    "check_forbidden_action",
    {
      title: "Check forbidden action",
      description: `Before a code action, check it against the project's live \`forbidden_action\` rules. Two tiers, by
confidence (deterministic, no LLM; superseded/retired rules ignored):
  - \`forbidden\` (HIGH confidence, lexical match) → do NOT do it; refuse and cite \`rules\`.
  - \`possibly_forbidden\` (ADVISORY, semantic/paraphrase match) → ASK the user before proceeding; the
    semantic signal is noisy, so it warns, not blocks.
\`rules_checked\` counts the live rules for this project: 0 means none are recorded, not that the
action is safe. Separate from the provenance/currency gate (\`check_memory_use\`).`,
      inputSchema: { action: z.string(), project: z.string() },
      annotations: { title: "Check forbidden action", ...READ },
    },
    async (args) => {
      const mem = await memory;
      const matched = await isForbidden(mem, args.action, args.project, { namespace: isolated });
      const lexical = await isForbidden(mem, args.action, args.project, { namespace: isolated, useEmbeddings: false });
      const certain = new Set(lexical.map((r) => r.id));
      const candidates = matched.filter((r) => !certain.has(r.id));
      const rules = projectState(mem, args.project, { namespace: isolated, limit: Infinity }).forbidden_action;
      return json({
        action: args.action,
        project: args.project,
        rules_checked: rules?.length ?? 0,
        forbidden: lexical.length > 0,
        rules: lexical.map(serializeRecord),
        possibly_forbidden: candidates.length > 0,
        candidate_rules: candidates.map(serializeRecord),
      });
    },
  );

  server.registerTool(
    "audit_use",
    {
      title: "Audit memory use",
      description: `The compliance audit artifact for a memory-justified use: the guard decision + the full provenance
and belief-revision history of every supporting memory + an attributability score (fraction of evidence
with both a source and an actor). Hand this to an auditor to prove WHY an action is or isn't justified.
Source-traceable, deterministic, no LLM.`,
      inputSchema: {
        query: z.string(),
        intended_use: z.enum(MEMORY_USES).default("external_action"),
        namespace: str(),
      },
      annotations: { title: "Audit memory use", ...READ },
    },
    async (args) =>
      json(await auditUse(await memory, args.query, args.intended_use, { metadataFilter: nsFilter(args.namespace) })),
  );

  server.registerTool(
    "memory_policy",
    {
      title: "Memory policy",
      description: "Return the exact MCP-injected memory policy text and guard parameters.",
      inputSchema: {},
      annotations: { title: "Memory policy", ...READ },
    },
    async () =>
      json({
        instructions: AGENT_MEMORY_INSTRUCTIONS,
        relevance_policy: policySummary(config.policy),
        provenance: MEMORY_PROVENANCE,
        guard_uses: MEMORY_USES,
      }),
  );

  server.registerTool(
    "check_memory_use",
    {
      title: "Check memory use",
      description: `Decide whether recalled memory may justify the intended use.

intended_use: planning | answer | external_action | destructive_action.
External/destructive actions require a user_confirmation that mentions the whole action, so phrase
\`query\` as the exact action ("drop the staging database"). If it is not allowed, ask the user first;
\`reason\` names what no confirmation covers.
acting_agent: accepted for compatibility; the rule is the same whichever agent acts.`,
      inputSchema: {
        query: z.string(),
        intended_use: z.enum(MEMORY_USES).default("planning"),
        limit: int(5, 1),
        acting_agent: str(),
        namespace: str(),
      },
      annotations: { title: "Check memory use", ...READ },
    },
    async (args) =>
      json(
        await (await memory).guardReliance(args.query, {
          intendedUse: args.intended_use,
          limit: args.limit,
          metadataFilter: nsFilter(args.namespace),
        }),
      ),
  );

  server.registerTool(
    "forget",
    {
      title: "Forget memory",
      description: `Delete a single memory by id (ids come from \`recall\`). Supersession chains through the
deleted record are relinked, so belief-revision history stays walkable.`,
      inputSchema: { memory_id: z.string() },
      annotations: { title: "Forget memory", ...DELETE },
    },
    async (args) => {
      const mem = await memory;
      const record = mem.store.get(args.memory_id);
      const done = record !== null && inSessionScope(record) && mem.forget(args.memory_id);
      return text(done ? "forgotten" : `no memory with id ${args.memory_id}`);
    },
  );

  server.registerTool(
    "forget_matching",
    {
      title: "Forget matching",
      description: `Topic-level erasure ("forget what you know about X") with a reviewable audit.

Matches memories at relevance >= min_relevance that mention the topic. \`related\` lists others close
in meaning that do not: they are never deleted here; show them, and use \`forget\` by id if they apply.
By default this is a DRY RUN: it returns what *would* be deleted so you (or the user) can review; call again with dry_run=false to delete.
Deletion bypasses durability protections (an explicit erasure request outranks retention)
and returns the full list of removed memories as the audit trail.`,
      inputSchema: {
        query: z.string(),
        min_relevance: z.number().default(0.5),
        limit: int(20, 1),
        dry_run: z.boolean().default(true),
        namespace: str(),
      },
      annotations: { title: "Forget matching", ...DELETE },
    },
    async (args) => {
      const mem = await memory;
      const scope = {
        minRelevance: args.min_relevance,
        limit: args.limit,
        metadataFilter: nsFilter(args.namespace),
      };
      const matched = await mem.forgetMatching(args.query, { ...scope, dryRun: args.dry_run });
      const related = await mem.relatedToTopic(args.query, scope);
      return json({
        dry_run: args.dry_run,
        matched: matched.length,
        records: matched.map(serializeRecord), // the erasure audit trail
        related: related.map((r) => ({ id: r.id, content: r.content })),
        note: args.dry_run ? "dry run — nothing deleted; repeat with dry_run=false to erase" : "deleted",
      });
    },
  );

  server.registerTool(
    "forget_all",
    {
      title: "Forget all",
      description: "Clear this session's project or namespace, or the whole store when it has neither.",
      inputSchema: {},
      annotations: { title: "Forget all", ...DELETE },
    },
    async () => {
      const { store } = await memory;
      let n: number;
      if (config.namespace) {
        n = store.clearNamespace(config.namespace);
      } else {
        n = store.all().length;
        store.clear();
      }
      return text(`cleared ${n} memories`);
    },
  );

  server.registerTool(
    "maintain",
    {
      title: "Maintain memory",
      description: `Run a no-LLM memory-maintenance pass and return the deletion audit.

Bounds storage and keeps recall clean without sending anything to an LLM, with a full audit of exactly
what was removed:
  - consolidate_threshold: if > 0, dedup near-duplicate restatements at this cosine (e.g. 0.95).
  - max_records: if > 0, forget the lowest-value tail until at most this many remain.
  - min_value: if > 0, forget every (non-durable, unprotected) memory scoring below this value.
  - ttl: age-based retention, "kind=days" comma list (e.g. "chat=30,note=90"); empty uses the
    server's MIDAS_MCP_TTL. User-confirmed/standing records and supersession chains never expire.
max_records and min_value never drop durable memories (facts/preferences/constraints, high importance)
or supersession chains. Returns counts and the ids removed (auditable).`,
      inputSchema: {
        consolidate_threshold: z.number().min(0).default(0),
        max_records: int(0),
        min_value: z.number().min(0).default(0),
        ttl: str(),
      },
      annotations: { title: "Maintain memory", ...DELETE },
    },
    async (args) => {
      const mem = await memory;
      const before = count(mem);
      const expired = mem.forgetExpired(args.ttl ? parseTtlSpec(args.ttl) : config.ttl, { namespace: isolated });
      const consolidated = args.consolidate_threshold
        ? mem.consolidate({ similarityThreshold: args.consolidate_threshold, namespace: isolated })
        : [];
      const forgotten =
        args.max_records || args.min_value
          ? mem.forgetDecayed({
              maxRecords: args.max_records || null,
              minValue: args.min_value || null,
              namespace: isolated,
            })
          : [];
      return json({
        before,
        remaining: count(mem),
        expired: expired.length,
        consolidated: consolidated.length,
        forgotten: forgotten.length,
        removed_ids: [...expired, ...consolidated, ...forgotten],
      });
    },
  );

  server.registerTool(
    "stats",
    {
      title: "Memory stats",
      description: `Memory stats: total count, breakdown by kind, namespace, and the temporal-tier distribution.

tiers: short (<= 1 day) / medium (<= 1 week) / long (older): the short/medium/multi-day horizons.
Pass namespace to scope the counts to one project/agent scope.`,
      inputSchema: { namespace: str() },
      annotations: { title: "Memory stats", ...READ },
    },
    async (args) => {
      const mem = await memory;
      const n = ns(args.namespace);
      const byKind: Record<string, number> = {};
      const byProvenance: Record<string, number> = Object.fromEntries(MEMORY_PROVENANCE.map((p) => [p, 0]));
      const byTier = { short: 0, medium: 0, long: 0 };
      const byNamespace: Record<string, number> = {};
      const bump = (counts: Record<string, number>, key: string): void => {
        counts[key] = (counts[key] ?? 0) + 1;
      };
      for (const r of mem.store.all().filter(inSessionScope)) {
        bump(byNamespace, String(r.metadata.namespace || "(none)"));
        if (n && r.metadata.namespace !== n) continue;
        bump(byKind, r.kind);
        bump(byProvenance, r.provenance);
        byTier[mem.tier(r)] += 1;
      }
      const warning = embeddingMismatch(mem);
      return json({
        total: Object.values(byKind).reduce((a, b) => a + b, 0),
        namespace: n || null,
        by_kind: byKind,
        by_provenance: byProvenance,
        by_tier: byTier,
        by_namespace: byNamespace,
        guard_uses: MEMORY_USES,
        ...(warning ? { warning } : {}),
      });
    },
  );

  const prompt = (body: string) => ({
    messages: [{ role: "user" as const, content: { type: "text" as const, text: body } }],
  });

  server.registerPrompt(
    "memory_session",
    {
      description:
        "Switches an agent into Midas auto-memory mode for a session. For clients that don't surface " +
        "server `instructions` automatically: pin it as a system prompt.",
      argsSchema: { goal: z.string().optional() },
    },
    ({ goal }) =>
      prompt(
        AGENT_MEMORY_INSTRUCTIONS +
          `\n\nStart now${goal?.trim() ? ` for this goal: "${goal.trim()}"` : ""}: call \`build_context\` with ` +
          "the goal to load relevant memory, then proceed — calling `capture` as durable facts, decisions, " +
          "preferences, constraints, or corrections come up.\n" +
          `Relevance policy in effect: ${policySummary(config.policy)}.`,
      ),
  );

  server.registerPrompt(
    "distill",
    {
      description:
        "Has the model you are already running turn the recent conversation into compact, self-contained memories.",
      argsSchema: { session: z.string().optional() },
    },
    ({ session }) =>
      prompt(
        "Distill the durable knowledge from this session into memory, using your own reasoning " +
          "(no extra tool/model needed):\n" +
          "1) Identify the facts, decisions, preferences, constraints, and corrections worth keeping.\n" +
          "2) For each, write ONE compact, self-contained sentence — name the entities, the value, and " +
          "when it holds — so it answers on its own without the surrounding chat.\n" +
          `3) Store each with \`capture\` (session="${session || "default"}", kind=fact|preference|constraint|note, ` +
          "provenance=user_confirmation only if the user explicitly confirmed it). Midas dedups and " +
          "scores; restating an existing memory just reinforces it, so err on the side of capturing.\n" +
          "4) Do NOT dump raw turns — distillation is the point.",
      ),
  );

  return server;
}

/** One upkeep pass: expire per-kind TTLs, collapse near-duplicate restatements, and re-bound the store. */
export function runMaintenance(mem: Memory, config: ServerConfig) {
  const expired = mem.forgetExpired(config.ttl);
  const consolidated = mem.consolidate({ similarityThreshold: 0.95 });
  const forgotten = config.maxRecords ? mem.forgetDecayed({ maxRecords: config.maxRecords }) : [];
  return { expired: expired.length, consolidated: consolidated.length, forgotten: forgotten.length };
}

function scheduleMaintenance(memory: Promise<Memory>, config: ServerConfig): void {
  if (!config.autoMaintainMinutes) return;
  const delay = Math.min(config.autoMaintainMinutes * 60_000, 2 ** 31 - 1); // the longest delay a timer takes
  setInterval(async () => {
    try {
      const result = runMaintenance(await memory, config);
      if (Object.values(result).some(Boolean)) log(`auto-maintain: ${JSON.stringify(result)}`);
    } catch (err) {
      log(`auto-maintain error: ${(err as Error).message}`); // upkeep must not stop the server
    }
  }, delay).unref();
  log(`auto-maintain every ${config.autoMaintainMinutes} min (no LLM)`);
}

export async function main(): Promise<void> {
  const config = loadConfig();
  const memory = buildMemory(config, openStore(config));
  memory.catch((err: Error) => {
    log(err.message);
    process.exit(1);
  });
  scheduleMaintenance(memory, config);
  await createServer(memory, config).connect(new StdioServerTransport());
}
