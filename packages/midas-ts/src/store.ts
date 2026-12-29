/** Stores: `InMemoryStore` (exact cosine scan) and `SQLiteStore` (node:sqlite persistence).
 *
 * SQLiteStore uses the SAME table schema, float32-blob encoding and hash-chained audit log as the Python
 * `midas/sqlite_store.py`, and the same `PRAGMA data_version` staleness probe, so a TypeScript MCP server
 * and a Python one can share a single memory file, live, in both directions. */
import { createHash } from "node:crypto";
import { mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";

import type { MemoryRecord } from "./types.js";
import { cosine } from "./embeddings.js";

export type Predicate = (record: MemoryRecord) => boolean;

export class InMemoryStore {
  protected records = new Map<string, MemoryRecord>();
  /** Monotonic change counter: lets Memory cache derived indexes (BM25) cheaply. */
  version = 0;

  put(record: MemoryRecord): void {
    this.records.set(record.id, record);
    this.version += 1;
  }

  get(recordId: string): MemoryRecord | null {
    return this.records.get(recordId) ?? null;
  }

  delete(recordId: string): boolean {
    const existed = this.records.delete(recordId);
    if (existed) this.version += 1;
    return existed;
  }

  /** Every record, in insertion order. */
  all(): MemoryRecord[] {
    return [...this.records.values()];
  }

  clear(): void {
    this.records.clear();
    this.version += 1;
  }

  /** Delete every record of one namespace; returns how many. */
  clearNamespace(namespace: string): number {
    const ids = this.all().filter((r) => r.metadata.namespace === namespace).map((r) => r.id);
    return ids.filter((id) => this.delete(id)).length;
  }

  /** The distinct vector widths stored. More than one means more than one embedding model wrote here. */
  embeddingDimensions(): Set<number> {
    const dims = new Set<number>();
    for (const r of this.all()) if (r.embedding) dims.add(r.embedding.length);
    return dims;
  }

  /** The records nearest to `embedding`, best first. Vectors of another width came from a different model,
   * so they are skipped rather than compared. */
  search(
    embedding: Float32Array,
    opts: { limit: number; predicate?: Predicate },
  ): Array<[number, MemoryRecord]> {
    if (opts.limit <= 0) return [];
    const scored: Array<[number, MemoryRecord]> = [];
    for (const r of this.records.values()) {
      if (r.embedding === null || r.embedding.length !== embedding.length) continue;
      if (opts.predicate && !opts.predicate(r)) continue;
      scored.push([cosine(embedding, r.embedding), r]);
    }
    scored.sort((a, b) => b[0] - a[0]);
    return scored.slice(0, opts.limit);
  }
}

interface Row {
  id: string;
  content: string;
  kind: string;
  importance: number;
  source: string | null;
  provenance: string;
  actor: string | null;
  metadata_json: string;
  created_at: number;
  updated_at: number;
  superseded_by: string | null;
  embedding: Uint8Array | null;
}

export const SCHEMA_VERSION = 1; // the Python store's SCHEMA_VERSION
const BUSY_TIMEOUT_MS = 5000; // how long to wait for another process's write, Python's default
const AUDIT_GENESIS = "0".repeat(64);
const COLUMNS =
  "id, content, kind, importance, source, provenance, actor, metadata_json, created_at, updated_at, superseded_by";

function auditHash(seq: number, at: number, op: string, recordId: string, contentSha: string, prevHash: string): string {
  // `at` is canonicalised to integer microseconds (floor), identical to the Python formula, so either
  // runtime verifies chains written by the other.
  return createHash("sha256")
    .update(`${seq}|${Math.floor(at * 1_000_000)}|${op}|${recordId}|${contentSha}|${prevHash}`, "utf8")
    .digest("hex");
}

function contentSha(record: MemoryRecord): string {
  return createHash("sha256")
    .update(`${record.id}\x00${record.content}\x00${record.supersededBy ?? ""}`, "utf8")
    .digest("hex");
}

export interface AuditEntry {
  seq: number;
  at: number;
  op: string;
  record_id: string;
  content_sha: string;
  prev_hash: string;
  hash: string;
}

/** `~` and `~/…` as the shell would expand them; MCP clients pass the path through unexpanded. */
export function expandUser(path: string): string {
  return path === "~" || /^~[\\/]/.test(path) ? join(homedir(), path.slice(1)) : path;
}

export class SQLiteStore extends InMemoryStore {
  readonly path: string;
  private db: DatabaseSync;
  private dataVersion = 0;
  private auditEnabled: boolean;

  constructor(path: string, opts: { audit?: boolean } = {}) {
    super();
    this.auditEnabled = opts.audit ?? true;
    this.path = path === ":memory:" ? path : expandUser(path);
    if (this.path !== ":memory:") mkdirSync(dirname(this.path), { recursive: true });
    this.db = new DatabaseSync(this.path);
    try {
      this.db.exec(`PRAGMA busy_timeout=${BUSY_TIMEOUT_MS}`);
      this.enableWal();
      this.transaction(() => this.migrate(), false);
      this.reload();
    } catch (err) {
      this.db.close();
      throw err;
    }
  }

  /** Switching a new file to WAL needs an exclusive lock that SQLite does not always wait for, so
   * several servers starting at once have to retry here. */
  private enableWal(): void {
    const deadline = Date.now() + BUSY_TIMEOUT_MS;
    for (;;) {
      try {
        const row = this.db.prepare("PRAGMA journal_mode").get() as { journal_mode: string };
        if (row.journal_mode !== "wal") this.db.exec("PRAGMA journal_mode=WAL");
        return;
      } catch (err) {
        if (!/locked|busy/i.test((err as Error).message) || Date.now() > deadline) throw err;
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25);
      }
    }
  }

  /** Create or upgrade the schema, and refuse a store written by a NEWER Midas so it is not misread. */
  private migrate(): void {
    const current = Number((this.db.prepare("PRAGMA user_version").get() as { user_version: number }).user_version);
    if (current > SCHEMA_VERSION) {
      throw new Error(
        `this memory store uses schema v${current}, newer than this version supports (v${SCHEMA_VERSION}); ` +
          "upgrade midas-memory-mcp first",
      );
    }
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        content TEXT NOT NULL,
        kind TEXT NOT NULL,
        importance INTEGER NOT NULL,
        source TEXT,
        provenance TEXT NOT NULL DEFAULT 'observation',
        actor TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        superseded_by TEXT,
        embedding BLOB
      )
    `);
    // Tamper-evident mutation log: the same additive table and hash chain as the Python store.
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS audit_log (
        seq INTEGER PRIMARY KEY,
        at REAL NOT NULL,
        op TEXT NOT NULL,
        record_id TEXT NOT NULL,
        content_sha TEXT NOT NULL,
        prev_hash TEXT NOT NULL,
        hash TEXT NOT NULL
      )
    `);
    const columns = new Set(
      (this.db.prepare("PRAGMA table_info(memories)").all() as unknown as Array<{ name: string }>).map((c) => c.name),
    );
    if (!columns.has("provenance")) {
      this.db.exec("ALTER TABLE memories ADD COLUMN provenance TEXT NOT NULL DEFAULT 'observation'");
    }
    if (!columns.has("actor")) this.db.exec("ALTER TABLE memories ADD COLUMN actor TEXT");
    if (current !== SCHEMA_VERSION) this.db.exec(`PRAGMA user_version = ${SCHEMA_VERSION}`);
  }

  /** Run a mutation and its audit entry as one unit. BEGIN IMMEDIATE takes the write lock before reading
   * the tail of the audit chain, so two processes cannot both append after the same entry. */
  private transaction<T>(work: () => T, refresh = true): T {
    this.db.exec("BEGIN IMMEDIATE");
    try {
      if (refresh) this.refreshIfStale(); // nobody else can write from here to COMMIT
      const result = work();
      this.db.exec("COMMIT");
      return result;
    } catch (err) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        /* SQLite already rolled back; report the original error */
      }
      throw err;
    }
  }

  private audit(op: string, recordId: string, sha: string): void {
    if (!this.auditEnabled) return;
    const row = this.db.prepare("SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1").get() as
      | { seq: number; hash: string }
      | undefined;
    const [prevSeq, prevHash] = row ? [Number(row.seq), String(row.hash)] : [0, AUDIT_GENESIS];
    const seq = prevSeq + 1;
    const at = Date.now() / 1000;
    this.db
      .prepare(
        "INSERT INTO audit_log (seq, at, op, record_id, content_sha, prev_hash, hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
      )
      .run(seq, at, op, recordId, sha, prevHash, auditHash(seq, at, op, recordId, sha, prevHash));
  }

  /** The mutation history (append-only): hashes only, never memory content. */
  auditLog(opts: { limit?: number } = {}): AuditEntry[] {
    const rows = this.db
      .prepare("SELECT seq, at, op, record_id, content_sha, prev_hash, hash FROM audit_log ORDER BY seq")
      .all() as unknown as AuditEntry[];
    const entries = rows.map((r) => ({ ...r, seq: Number(r.seq), at: Number(r.at) }));
    return opts.limit ? entries.slice(-opts.limit) : entries;
  }

  /** Walk the whole chain recomputing every hash; any edit, removal or reorder breaks it. */
  verifyAuditLog(): { ok: boolean; entries: number; first_invalid_seq: number | null } {
    const entries = this.auditLog();
    let prevHash = AUDIT_GENESIS;
    let expected = 1;
    for (const e of entries) {
      const good =
        e.seq === expected &&
        e.prev_hash === prevHash &&
        e.hash === auditHash(e.seq, e.at, e.op, e.record_id, e.content_sha, e.prev_hash);
      if (!good) return { ok: false, entries: entries.length, first_invalid_seq: e.seq };
      prevHash = e.hash;
      expected += 1;
    }
    return { ok: true, entries: entries.length, first_invalid_seq: null };
  }

  private currentDataVersion(): number {
    const row = this.db.prepare("PRAGMA data_version").get() as { data_version: number };
    return Number(row.data_version);
  }

  /** Reload the mirror when ANOTHER connection (e.g. the Python server) wrote the file. */
  private refreshIfStale(): void {
    if (this.currentDataVersion() !== this.dataVersion) this.reload();
  }

  private reload(): void {
    // The version is read first: a write landing between the two reads then causes one extra reload
    // instead of going unnoticed.
    this.dataVersion = this.currentDataVersion();
    const rows = this.db.prepare(`SELECT ${COLUMNS}, embedding FROM memories ORDER BY rowid`).all() as unknown as Row[];
    this.records = new Map(rows.map((row) => [row.id, rowToRecord(row)]));
    this.version += 1;
  }

  // Each mutation commits to disk first and only then updates the mirror, so a failed write leaves both as
  // they were.

  override put(record: MemoryRecord): void {
    const e = record.embedding;
    this.transaction(() => {
      this.db
        .prepare(
          `INSERT INTO memories (${COLUMNS}, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             content=excluded.content, kind=excluded.kind, importance=excluded.importance,
             source=excluded.source, provenance=excluded.provenance, actor=excluded.actor,
             metadata_json=excluded.metadata_json,
             created_at=excluded.created_at, updated_at=excluded.updated_at,
             superseded_by=excluded.superseded_by, embedding=excluded.embedding`,
        )
        .run(
          record.id,
          record.content,
          record.kind,
          record.importance,
          record.source,
          record.provenance,
          record.actor,
          JSON.stringify(record.metadata ?? {}),
          record.createdAt,
          record.updatedAt,
          record.supersededBy,
          e ? new Uint8Array(e.buffer, e.byteOffset, e.byteLength) : null,
        );
      this.audit("put", record.id, contentSha(record));
    });
    super.put(record);
  }

  override get(recordId: string): MemoryRecord | null {
    this.refreshIfStale();
    return super.get(recordId);
  }

  override all(): MemoryRecord[] {
    this.refreshIfStale();
    return super.all();
  }

  override search(
    embedding: Float32Array,
    opts: { limit: number; predicate?: Predicate },
  ): Array<[number, MemoryRecord]> {
    this.refreshIfStale();
    return super.search(embedding, opts);
  }

  override delete(recordId: string): boolean {
    const existed = this.transaction(() => this.deleteRow(recordId));
    if (existed) super.delete(recordId);
    return existed;
  }

  private deleteRow(recordId: string): boolean {
    const row = this.db.prepare(`SELECT ${COLUMNS}, NULL AS embedding FROM memories WHERE id = ?`).get(recordId) as unknown as
      | Row
      | undefined;
    if (!row) return false;
    this.db.prepare("DELETE FROM memories WHERE id = ?").run(recordId);
    this.audit("delete", recordId, contentSha(rowToRecord(row)));
    return true;
  }

  override clear(): void {
    this.transaction(() => {
      this.db.exec("DELETE FROM memories");
      this.audit("clear", "*", AUDIT_GENESIS);
    });
    super.clear();
  }

  override clearNamespace(namespace: string): number {
    const ids = this.transaction(() =>
      [...this.records.values()]
        .filter((r) => r.metadata.namespace === namespace && this.deleteRow(r.id))
        .map((r) => r.id),
    );
    for (const id of ids) super.delete(id);
    return ids.length;
  }

  close(): void {
    this.db.close();
  }
}

/** Python's json writes NaN and Infinity, which are not JSON. Read them as null: one odd number must not
 * keep the whole store from opening. */
function parseMetadata(text: string): Record<string, unknown> {
  if (!text) return {};
  const parse = (s: string): Record<string, unknown> => {
    const value: unknown = JSON.parse(s);
    return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
  };
  try {
    return parse(text);
  } catch {
    try {
      return parse(text.replace(/"(?:[^"\\]|\\.)*"|-?\b(?:NaN|Infinity)\b/g, (m) => (m[0] === '"' ? m : "null")));
    } catch {
      return {};
    }
  }
}

function rowToRecord(row: Row): MemoryRecord {
  let embedding: Float32Array | null = null;
  if (row.embedding && row.embedding.byteLength >= 4) {
    const bytes = new Uint8Array(row.embedding); // copy → aligned buffer
    embedding = new Float32Array(bytes.buffer, 0, Math.floor(bytes.byteLength / 4));
  }
  return {
    id: row.id,
    content: row.content,
    kind: row.kind as MemoryRecord["kind"],
    importance: row.importance,
    source: row.source,
    provenance: (row.provenance || "observation") as MemoryRecord["provenance"],
    actor: row.actor,
    metadata: parseMetadata(row.metadata_json),
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    supersededBy: row.superseded_by,
    embedding,
  };
}
