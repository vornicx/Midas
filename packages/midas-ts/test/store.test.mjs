import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

import { HashingEmbedder, Memory, SQLiteStore } from "../dist/index.js";
import { DIST, run, tempDir } from "./helpers.mjs";

function open(t, path) {
  const store = new SQLiteStore(path);
  t.after(() => store.close());
  return store;
}

function raw(t, path) {
  const db = new DatabaseSync(path);
  t.after(() => db.close());
  return db;
}

test("the parent directory is created and ~ is the home directory", (t) => {
  const home = tempDir(t);
  const saved = [process.env.HOME, process.env.USERPROFILE];
  process.env.HOME = process.env.USERPROFILE = home;
  t.after(() => {
    for (const [i, name] of ["HOME", "USERPROFILE"].entries()) {
      if (saved[i] === undefined) delete process.env[name];
      else process.env[name] = saved[i];
    }
  });
  open(t, "~/.midas/memory.sqlite3");
  assert.ok(existsSync(join(home, ".midas", "memory.sqlite3")));
});

test("a store from a newer Midas is refused; an old one is upgraded in place", (t) => {
  const dir = tempDir(t);
  const newer = raw(t, join(dir, "newer.db"));
  newer.exec("PRAGMA user_version = 99");
  assert.throws(() => new SQLiteStore(join(dir, "newer.db")), /schema v99, newer than this version supports/);

  const old = raw(t, join(dir, "old.db"));
  old.exec(`CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, kind TEXT NOT NULL,
    importance INTEGER NOT NULL, source TEXT, metadata_json TEXT NOT NULL DEFAULT '{}', created_at REAL NOT NULL,
    updated_at REAL NOT NULL, superseded_by TEXT, embedding BLOB)`);
  old.exec("INSERT INTO memories VALUES ('a', 'old fact', 'fact', 3, NULL, '{}', 1, 1, NULL, NULL)");
  const [record] = open(t, join(dir, "old.db")).all();
  assert.equal(record.content, "old fact");
  assert.equal(record.provenance, "observation");
  assert.equal(old.prepare("PRAGMA user_version").get().user_version, 1);
});

test("a file that is not a database gives a clear error", (t) => {
  const path = join(tempDir(t), "x.db");
  writeFileSync(path, "this is not a database, it only looks like one from outside".repeat(20));
  assert.throws(() => new SQLiteStore(path), /not a database/);
});

test("odd metadata does not keep the store from opening", async (t) => {
  const path = join(tempDir(t), "m.db");
  const store = open(t, path);
  const mem = new Memory({ store });
  await mem.remember("first");
  await mem.remember("second");
  const db = raw(t, path);
  db.exec(`UPDATE memories SET metadata_json = '{"score": NaN, "note": "NaN stays", "n": 1}' WHERE content = 'first'`);
  db.exec("UPDATE memories SET metadata_json = 'garbage' WHERE content = 'second'");
  const [first, second] = open(t, path).all();
  assert.deepEqual(first.metadata, { score: null, note: "NaN stays", n: 1 });
  assert.deepEqual(second.metadata, {});
});

test("a locked file fails cleanly: nothing is half-written on disk or in memory", async (t) => {
  const path = join(tempDir(t), "m.db");
  const store = open(t, path);
  const mem = new Memory({ store });
  await mem.remember("seed");
  const other = raw(t, path);
  other.exec("BEGIN IMMEDIATE");
  await assert.rejects(mem.remember("lost"), /locked/); // after waiting for the busy timeout
  assert.throws(() => store.clear(), /locked/);
  other.exec("ROLLBACK");
  assert.deepEqual(store.all().map((r) => r.content), ["seed"]);
  await mem.remember("later");
  assert.equal(store.all().length, 2);
  assert.deepEqual(store.verifyAuditLog(), { ok: true, entries: 2, first_invalid_seq: null });
});

test("a write that lands while the store is loading is not missed", async (t) => {
  const path = join(tempDir(t), "m.db");
  await new Memory({ store: open(t, path) }).remember("first");
  const writer = open(t, path);
  let raced = false;
  class Racing extends SQLiteStore {
    currentDataVersion() {
      if (!raced) {
        raced = true;
        writer.put({ ...writer.all()[0], id: "late", content: "late" });
      }
      return super.currentDataVersion();
    }
  }
  const store = new Racing(path);
  t.after(() => store.close());
  assert.deepEqual(store.all().map((r) => r.content), ["first", "late"]);
});

test("an audit entry of an unknown kind still verifies", async (t) => {
  // The Python CLI's `midas reindex` appends an entry for the whole store.
  const path = join(tempDir(t), "m.db");
  const store = open(t, path);
  await new Memory({ store }).remember("first");
  store.transaction(() => store.audit("reindex", "*", "0".repeat(64)));
  await new Memory({ store }).remember("second");
  assert.deepEqual(store.auditLog().map((e) => e.op), ["put", "reindex", "put"]);
  assert.equal(store.verifyAuditLog().ok, true);
});

test("clearNamespace leaves the other namespaces alone", async (t) => {
  const store = open(t, join(tempDir(t), "m.db"));
  const mem = new Memory({ store });
  for (const namespace of ["a", "a", "b"]) await mem.remember(`fact in ${namespace}`, { metadata: { namespace } });
  assert.equal(store.clearNamespace("a"), 2);
  assert.deepEqual(store.all().map((r) => r.metadata.namespace), ["b"]);
  assert.equal(store.verifyAuditLog().ok, true);
});

test("several processes can start on a new file and write at once", async (t) => {
  const path = join(tempDir(t), "new", "m.db");
  const script = `
    const { Memory, SQLiteStore } = await import(${JSON.stringify(DIST)});
    const mem = new Memory({ store: new SQLiteStore(process.argv[1]) });
    for (let i = 0; i < 40; i++) await mem.remember("writer " + process.argv[2] + " item " + i);
  `;
  await Promise.all(
    [1, 2, 3, 4].map((k) => run(process.execPath, ["--input-type=module", "-e", script, path, String(k)])),
  );
  const store = open(t, path);
  assert.equal(store.all().length, 160);
  assert.deepEqual(store.verifyAuditLog(), { ok: true, entries: 160, first_invalid_seq: null });
});

test("records written with another model's vectors survive and are left out of search", async (t) => {
  const path = join(tempDir(t), "m.db");
  await new Memory({ store: open(t, path), embedder: new HashingEmbedder(768) }).remember("The API listens on port 80");
  const mem = new Memory({ store: open(t, path) });
  assert.deepEqual(await mem.recall("API port"), []);
  assert.equal(mem.store.all()[0].embedding.length, 768);
});
