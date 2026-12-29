/** The real server over stdio. Every test runs with its own HOME. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { DatabaseSync } from "node:sqlite";

import { HashingEmbedder, Memory, SQLiteStore } from "../dist/index.js";
import { startServer, tempDir } from "./helpers.mjs";

const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));

test("handshake: package version, policy, tools with annotations, prompts", async (t) => {
  const { client } = await startServer(t);
  assert.equal(client.getServerVersion().version, pkg.version);
  assert.match(client.getInstructions(), /RECALL FIRST/);
  const { tools } = await client.listTools();
  assert.equal(tools.length, 23);
  for (const tool of tools) assert.equal(typeof tool.annotations?.readOnlyHint, "boolean", tool.name);
  const { prompts } = await client.listPrompts();
  assert.deepEqual(prompts.map((p) => p.name).sort(), ["distill", "memory_session"]);
  const prompt = await client.getPrompt({ name: "memory_session", arguments: { goal: "ship v2" } });
  assert.match(prompt.messages[0].content.text, /for this goal: "ship v2"/);
});

test("tools and prompts work when the client sends no arguments at all", async (t) => {
  const { client } = await startServer(t);
  const result = await client.callTool({ name: "stats" });
  assert.equal(result.isError, undefined);
  assert.ok((await client.getPrompt({ name: "distill" })).messages.length);
});

test("by default memory is kept in ~/.midas and survives a restart", async (t) => {
  const first = await startServer(t);
  await first.call("remember", { content: "The API listens on port 8080", kind: "fact" });
  await first.client.close();
  assert.ok(existsSync(join(first.home, ".midas", "memory.sqlite3")));
  const second = await startServer(t, { home: first.home });
  const [hit] = await second.call("recall", { query: "API port" });
  assert.equal(hit.content, "The API listens on port 8080");
  assert.equal(hit.explanation.relevance, hit.relevance);
});

test("MIDAS_MCP_DB: ~ is expanded, :memory: writes nothing", async (t) => {
  const tilde = await startServer(t, { env: { MIDAS_MCP_DB: "~/custom/m.db" } });
  await tilde.call("stats");
  assert.ok(existsSync(join(tilde.home, "custom", "m.db")));
  const ephemeral = await startServer(t, { env: { MIDAS_MCP_DB: ":memory:" } });
  await ephemeral.call("remember", { content: "gone tomorrow" });
  assert.ok(!existsSync(join(ephemeral.home, ".midas")));
});

test("MIDAS_MCP_KEY refuses to start instead of storing in clear text", async (t) => {
  const home = tempDir(t);
  await assert.rejects(startServer(t, { home, env: { MIDAS_MCP_KEY: "secret" } }), (err) => {
    assert.match(err.stderr, /cannot encrypt the store/);
    assert.ok(!err.stderr.includes("secret"));
    return true;
  });
  assert.ok(!existsSync(join(home, ".midas")));
});

test("an unreadable store stops the server with one clear line", async (t) => {
  const home = tempDir(t);
  writeFileSync(join(home, "x.db"), "not a database at all".repeat(50));
  await assert.rejects(startServer(t, { home, env: { MIDAS_MCP_DB: "~/x.db" } }), (err) => {
    assert.match(err.stderr, /cannot open the memory store .*not a database.*encrypted/);
    assert.ok(!err.stderr.includes("    at "), "no stack trace");
    return true;
  });
});

test("settings that are not numbers are ignored with a note", async (t) => {
  const server = await startServer(t, { env: { MIDAS_MCP_MIN_IMPORTANCE: "high", MIDAS_MCP_NLI: "1" } });
  assert.equal((await server.call("capture", { content: "ok" })).stored, false);
  assert.match(server.stderr(), /ignoring MIDAS_MCP_MIN_IMPORTANCE='high'/);
  assert.match(server.stderr(), /MIDAS_MCP_NLI is not supported/);
});

test("arguments are validated", async (t) => {
  const { call } = await startServer(t);
  await assert.rejects(call("remember", { content: "x", kind: "banana" }), /kind/);
  await assert.rejects(call("remember_code", { content: "x", code_kind: "banana", project: "p" }), /code_kind/);
  await assert.rejects(call("recall", { query: "x", as_of: "2026-02-30" }), /invalid as_of/);
  await assert.rejects(call("remember", { content: "  " }), /`content` is required/);
  assert.deepEqual(await call("recall", { query: "x", kind: null }), []);
});

test("as_of covers the whole of the given day", async (t) => {
  const { call } = await startServer(t);
  await call("remember", { content: "The API listens on port 8080", kind: "fact" });
  const day = (offset) => new Date(Date.now() + offset * 86_400_000).toISOString().slice(0, 10);
  assert.equal((await call("recall", { query: "API port", as_of: day(0) })).length, 1);
  assert.equal((await call("recall", { query: "API port", as_of: day(-1) })).length, 0);
  assert.equal((await call("recall", { query: "API port", as_of: `${day(1)}T10:00:00+02:00` })).length, 1);
});

test("remember with supersedes replaces, and says why when it cannot", async (t) => {
  const { call } = await startServer(t);
  const id = (await call("remember", { content: "The boss is Ana", kind: "fact" })).match(/\((.*)\)/)[1];
  await call("remember", { content: "Luis runs everything these days", kind: "fact", supersedes: id });
  assert.ok((await call("inspect_memory", { memory_id: id })).superseded_by);
  await assert.rejects(call("remember", { content: "x", supersedes: id }), /already replaced/);
});

test("forbidden rules: counted, enforced, and they veto check_memory_use", async (t) => {
  const { call } = await startServer(t);
  const check = () => call("check_forbidden_action", { action: "drop the users table", project: "Shop" });
  assert.deepEqual([(await check()).rules_checked, (await check()).forbidden], [0, false]);
  await call("remember_code", { content: "Never drop the users table", code_kind: "forbidden_action", project: "shop" });
  const verdict = await check();
  assert.deepEqual([verdict.rules_checked, verdict.forbidden, verdict.rules.length], [1, true, 1]);
  await call("remember", { content: "User approved dropping the users table", provenance: "user_confirmation" });
  const use = await call("check_memory_use", { query: "drop the users table", intended_use: "destructive_action" });
  assert.equal(use.allowed, false);
  assert.match(use.reason, /standing prohibition/);
  assert.equal((await call("audit_use", { query: "drop the users table" })).allowed, false);
  assert.deepEqual((await call("project_state", { project: "shop" })).counts, { forbidden_action: 1 });
});

test("forget_matching previews, reports what is only related, then deletes", async (t) => {
  const { call } = await startServer(t);
  await call("remember", { content: "The API listens on port 8080", kind: "fact" });
  await call("remember", { content: "The metrics server listens on port 9090", kind: "fact" });
  const args = { query: "API listens port", min_relevance: 0.2 };
  const preview = await call("forget_matching", args);
  assert.deepEqual([preview.dry_run, preview.matched], [true, 2]);
  const narrow = await call("forget_matching", { query: "API gateway port settings", min_relevance: 0.1 });
  assert.equal(narrow.matched, 0);
  assert.ok(narrow.related.length >= 1);
  assert.deepEqual(Object.keys(narrow.related[0]), ["id", "content"]);
  await call("forget_matching", { ...args, dry_run: false });
  assert.equal((await call("stats")).total, 0);
});

test("resume and memory_diff accept any number of hours", async (t) => {
  const { call } = await startServer(t);
  await call("remember", { content: "The API listens on port 8080", kind: "fact" });
  assert.equal((await call("resume", { hours: 1e12 })).counts.added, 1);
  assert.equal((await call("memory_diff", { hours: 1e12 })).added.length, 1);
  assert.equal((await call("memory_state", { kinds: "preference" })).count, 0);
});

test("commitments keep their namespace and are written once", async (t) => {
  const { call, home } = await startServer(t, { env: { MIDAS_MCP_NAMESPACE: "n1", MIDAS_MCP_CLIENT: "tester" } });
  await call("remember_commitment", { content: "Migrate the sessions table", due: "Friday" });
  const { open_loops: [loop] } = await call("open_loops");
  assert.deepEqual([loop.metadata.namespace, loop.metadata.due, loop.actor], ["n1", "Friday", "tester"]);
  assert.equal(loop.source, `mcp:tester:${loop.metadata.session}`);
  assert.match(await call("close_loop", { loop_id: loop.id, resolution: "done" }), /loop closed/);
  assert.match(await call("close_loop", { loop_id: loop.id, resolution: "done" }), /already closed/);
  const db = new DatabaseSync(join(home, ".midas", "memory.sqlite3"));
  t.after(() => db.close());
  assert.equal(db.prepare("SELECT count(*) AS n FROM audit_log WHERE op = 'put'").get().n, 3);
});

test("two sessions with the default name are two threads", async (t) => {
  const home = tempDir(t);
  const sessions = [];
  for (const content of ["The API listens on port 8080", "Lunch is at noon"]) {
    const { call } = await startServer(t, { home });
    await call("remember", { content, kind: "fact" });
    sessions.push((await call("build_context", { query: "API port" })));
    const [hit] = await call("recall", { query: content });
    sessions.push(hit.metadata.session);
  }
  assert.match(sessions[1], /^[0-9a-f]{32}$/);
  assert.notEqual(sessions[1], sessions[3]);
  assert.match(sessions[2], /port 8080/);
  assert.ok(!sessions[2].includes("Lunch"), "a neighbour from another session");
});

test("forget_all clears the session's namespace only", async (t) => {
  const home = tempDir(t);
  const a = await startServer(t, { home, env: { MIDAS_MCP_NAMESPACE: "a" } });
  const b = await startServer(t, { home, env: { MIDAS_MCP_NAMESPACE: "b" } });
  await a.call("remember", { content: "fact of a" });
  await b.call("remember", { content: "fact of b" });
  assert.equal(await a.call("forget_all"), "cleared 1 memories");
  assert.equal((await b.call("stats")).total, 1);
});

test("namespace auto confines the session to its project", async (t) => {
  const home = tempDir(t);
  const [one, two] = ["one", "two"].map((name) => {
    mkdirSync(join(home, name));
    return join(home, name);
  });
  const env = { MIDAS_MCP_NAMESPACE: "auto" };
  const a = await startServer(t, { home, cwd: one, env });
  const b = await startServer(t, { home, cwd: two, env });
  const id = (await a.call("remember", { content: "The API listens on port 8080", kind: "fact" })).match(/\((.*)\)/)[1];
  const { metadata } = await a.call("inspect_memory", { memory_id: id });
  assert.match(metadata.namespace, /^folder:[0-9a-f]{24}$/);
  assert.equal(metadata.project_scope_name, "one");
  assert.equal(metadata.origin.cwd, basename(one));
  assert.equal((await b.call("inspect_memory", { memory_id: id })).found, false);
  assert.match(await b.call("forget", { memory_id: id }), /no memory with id/);
  assert.deepEqual(await b.call("recall", { query: "API port" }), []);
  await assert.rejects(b.call("recall", { query: "API", namespace: "other" }), /scoped to its current project/);
  assert.equal(await b.call("forget_all"), "cleared 0 memories");
  assert.equal((await a.call("stats")).total, 1);
});

test("a store written with another model is reported, not compared", async (t) => {
  const home = tempDir(t);
  const store = new SQLiteStore(join(home, "m.db"));
  await new Memory({ store, embedder: new HashingEmbedder(768) }).remember("The API listens on port 8080");
  store.close();
  const { call, stderr } = await startServer(t, { home, env: { MIDAS_MCP_DB: "~/m.db" } });
  assert.deepEqual(await call("recall", { query: "API port" }), []);
  assert.match((await call("stats")).warning, /another model \(768 dimensions, current 256\)/);
  assert.match(stderr(), /another model/);
});

test("maintain consolidates and reports every deletion", async (t) => {
  const { call } = await startServer(t);
  for (let i = 0; i < 2; i++) await call("remember", { content: "The API listens on port 8080", kind: "fact" });
  const result = await call("maintain", { consolidate_threshold: 0.95 });
  assert.deepEqual([result.before, result.remaining, result.consolidated], [2, 1, 1]);
  assert.equal(result.removed_ids.length, 1);
});

test("several servers on one new store lose no write and break no audit chain", async (t) => {
  const home = tempDir(t);
  const servers = await Promise.all([1, 2, 3, 4].map(() => startServer(t, { home, env: { MIDAS_MCP_SUPERSEDE: "0" } })));
  await Promise.all(
    servers.map(async ({ call }, k) => {
      for (let i = 0; i < 25; i++) await call("remember", { content: `server ${k} item ${i}` });
    }),
  );
  for (const { call } of servers) assert.equal((await call("stats")).total, 100);
  const store = new SQLiteStore(join(home, ".midas", "memory.sqlite3"));
  t.after(() => store.close());
  assert.deepEqual(store.verifyAuditLog(), { ok: true, entries: 100, first_invalid_seq: null });
});
