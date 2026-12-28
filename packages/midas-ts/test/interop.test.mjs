/** Against the real Python package in this repository. Set MIDAS_TEST_PYTHON to an interpreter that has its
 * dependencies; without it these tests are skipped. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, symlinkSync } from "node:fs";
import { join } from "node:path";

import {
  AGENT_MEMORY_INSTRUCTIONS,
  HashingEmbedder,
  Memory,
  SQLiteStore,
  isStandingInstruction,
  projectScope,
  structuralImportance,
} from "../dist/index.js";
import { DIST, PYTHON, hasPythonModule, python, run, startServer, tempDir } from "./helpers.mjs";

const skip = PYTHON ? false : "set MIDAS_TEST_PYTHON to run the cross-runtime tests";
const fixture = (name) => readFileSync(new URL(name, import.meta.url), "utf8");

function open(t, path) {
  const store = new SQLiteStore(path);
  t.after(() => store.close());
  return store;
}

const PRELUDE = `
import json, sys
from midas import HashingEmbedder, Memory
from midas.sqlite_store import SQLiteStore
sys.stdin.reconfigure(encoding="utf-8")
def engine(path, **kw):
    return Memory(embedder=HashingEmbedder(), store=SQLiteStore(path), supersede=True, **kw)
`;

test("Python writes, TypeScript reads, revises and verifies", { skip }, async (t) => {
  const path = join(tempDir(t), "m.db");
  await python(t, `${PRELUDE}
mem = engine(sys.argv[1])
mem.remember("La base de datos principal es PostgreSQL 🐘", kind="fact", metadata={"namespace": "ñ", "x": [1, None]})
mem.remember("Temporary note", kind="note")
mem.forget(mem.store.all()[1].id)
mem.remember("The API listens on port 8080", kind="fact", provenance="user_confirmation", actor="ana", source="chat")
mem.store.set_embeddings([(r.id, r.content, r.embedding) for r in mem.store.all()])
`, { args: [path] });
  const store = open(t, path);
  assert.deepEqual(store.auditLog().map((e) => e.op), ["put", "put", "delete", "put", "reindex"]);
  assert.equal(store.verifyAuditLog().ok, true);
  const [first, second] = store.all();
  assert.equal(first.content, "La base de datos principal es PostgreSQL 🐘");
  assert.deepEqual(first.metadata, { namespace: "ñ", x: [1, null] });
  assert.deepEqual([second.provenance, second.actor, second.source], ["user_confirmation", "ana", "chat"]);
  const mem = new Memory({ store, supersede: true });
  assert.equal((await mem.recall("API port"))[0].record.id, second.id);
  await mem.remember("The API now listens on port 9000", { kind: "fact", provenance: "user_confirmation" });
  const out = JSON.parse(await python(t, `${PRELUDE}
mem = engine(sys.argv[1])
old = next(r for r in mem.store.all() if "8080" in r.content)
print(json.dumps([mem.recall("API port")[0].record.content, old.superseded_by is not None,
                  "superseded_at" in old.metadata, mem.store.verify_audit_log()]))
`, { args: [path] }));
  assert.deepEqual(out, ["The API now listens on port 9000", true, true, { ok: true, entries: 7, first_invalid_seq: null }]);
});

test("a store created by TypeScript opens in Python", { skip }, async (t) => {
  const path = join(tempDir(t), "m.db");
  const mem = new Memory({ store: open(t, path), supersede: true });
  await mem.remember("El almacén abre a las 7 🍊", { kind: "fact", metadata: { namespace: "ñ" } });
  const gone = await mem.remember("Temporary note");
  mem.forget(gone.id);
  const [content, namespace, relevance, audit] = JSON.parse(await python(t, `${PRELUDE}
mem = engine(sys.argv[1])
hit = mem.recall("cuándo abre el almacén")[0]
print(json.dumps([hit.record.content, hit.record.metadata["namespace"], hit.relevance, mem.store.verify_audit_log()]))
`, { args: [path] }));
  assert.deepEqual([content, namespace], ["El almacén abre a las 7 🍊", "ñ"]);
  assert.deepEqual(audit, { ok: true, entries: 3, first_invalid_seq: null });
  const [here] = await mem.recall("cuándo abre el almacén");
  assert.ok(Math.abs(here.relevance - relevance) < 1e-6);
});

test("both runtimes write one new file at the same time", { skip }, async (t) => {
  const path = join(tempDir(t), "m.db");
  const ts = `
    const { Memory, SQLiteStore } = await import(${JSON.stringify(DIST)});
    const mem = new Memory({ store: new SQLiteStore(process.argv[1]) });
    for (let i = 0; i < 60; i++) await mem.remember("ts " + process.argv[2] + " item " + i);`;
  const py = `${PRELUDE}
mem = Memory(embedder=HashingEmbedder(), store=SQLiteStore(sys.argv[1]))
for i in range(60): mem.remember(f"py {sys.argv[2]} item {i}")
`;
  await Promise.all([
    ...["1", "2"].map((k) => run(process.execPath, ["--input-type=module", "-e", ts, path, k])),
    ...["1", "2"].map((k) => python(t, py, { args: [path, k] })),
  ]);
  const store = open(t, path);
  assert.equal(store.all().length, 240);
  const expected = { ok: true, entries: 240, first_invalid_seq: null };
  assert.deepEqual(store.verifyAuditLog(), expected);
  const theirs = await python(t, `${PRELUDE}print(json.dumps(SQLiteStore(sys.argv[1]).verify_audit_log()))`, { args: [path] });
  assert.deepEqual(JSON.parse(theirs), expected);
});

test("namespace auto names the same project in both runtimes", { skip }, async (t) => {
  const root = tempDir(t);
  const repo = join(root, "répo");
  const nested = join(repo, "src", "deep");
  const plain = join(root, "plain folder");
  for (const dir of [nested, plain]) mkdirSync(dir, { recursive: true });
  const git = (...args) => execFileSync("git", ["-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", ...args], { stdio: "pipe" });
  git("init", "-q");
  git("commit", "-q", "--allow-empty", "-m", "x");
  const worktree = join(root, "wt");
  git("worktree", "add", "-q", worktree);
  const dirs = [repo, nested, worktree, plain, root];
  if (process.platform !== "win32") {
    symlinkSync(repo, join(root, "link"));
    dirs.push(join(root, "link"));
  }
  const theirs = JSON.parse(await python(t, `
import json, sys
from midas.project_scope import project_scope
print(json.dumps([[s.namespace, s.name] for s in map(project_scope, sys.argv[1:])]))
`, { args: dirs }));
  const ours = dirs.map((d) => projectScope(d)).map((s) => [s.namespace, s.name]);
  assert.deepEqual(ours, theirs);
  assert.equal(new Set(ours.map((s) => s[0])).size, 3); // the repo from four places, and two folders
});

test("fixtures still hold what Python computes", { skip }, async (t) => {
  const input = JSON.stringify([JSON.parse(fixture("textmatch_fixture.json")), JSON.parse(fixture("revision_pairs.json"))]);
  const out = await python(t, `${PRELUDE}
from midas.textmatch import disagreement, restates, revises, uncovered_terms, words
from eval import revision_eval as ev
texts, groups = json.load(sys.stdin)
for a, b, *want in texts:
    got = [revises(a, b), revises(b, a), restates(a, b), restates(b, a, exact=True), disagreement(a, b), uncovered_terms(a, b), words(b)]
    assert got == want, (a, b, got, want)
for name, cases in groups.items():
    assert [tuple(c[:2]) for c in cases] == list(getattr(ev, name)), name
    for a, b, want in cases:
        got = ev._authorised(a, b, embedder=HashingEmbedder()) if name.endswith("APPROVALS") else len(ev._live_after((a, b), embedder=HashingEmbedder()))
        assert got == want, (name, a, b, got, want)
print("ok")
`, { input });
  assert.equal(out.trim(), "ok");
});

test("scores, standing directives, vectors and policy text are the same", { skip }, async (t) => {
  const texts = [
    ...new Set(JSON.parse(fixture("textmatch_fixture.json")).flatMap((c) => c.slice(0, 2))),
    "From now on always reply in Spanish", "¿Puedes responder siempre en español?", "A partir de ahora usa métrico",
    "ASSISTANT: from now on", "jaja vale", "Ünïcode ÑANDÚ 12 ½ 日本語 テスト 🎉🎉 𠮷野家 ok", "My API key rotates every 90 days!",
    "\u2028weird\u0085space\ufeff", "don’t forget to call José", "I'm Ana, I live in Écija.",
  ];
  const theirs = JSON.parse(await python(t, `${PRELUDE}
from midas import AGENT_MEMORY_INSTRUCTIONS, ContentImportance, StructuralImportance
from midas.importance import is_standing_instruction
s, e = StructuralImportance(), HashingEmbedder()
print(json.dumps([AGENT_MEMORY_INSTRUCTIONS, [[s(x), is_standing_instruction(x), e.embed(x)] for x in json.load(sys.stdin)]]))
`, { input: JSON.stringify(texts) }));
  assert.equal(AGENT_MEMORY_INSTRUCTIONS, theirs[0]);
  const embedder = new HashingEmbedder();
  texts.forEach((x, i) => {
    const [score, standing, vector] = theirs[1][i];
    assert.deepEqual([structuralImportance(x), isStandingInstruction(x)], [score, standing], x);
    embedder.embed(x).forEach((v, k) => assert.ok(Math.abs(v - vector[k]) < 1e-6, x));
  });
});

test("the MCP servers offer the same tools, arguments, defaults and annotations", {
  skip: skip || (hasPythonModule("mcp") ? false : "the Python environment has no MCP SDK"),
}, async (t) => {
  const theirs = JSON.parse(await python(t, `
import asyncio, json
from midas import mcp_server as m
from midas.mcp_server import server
tools, prompts = asyncio.run(server.list_tools()), asyncio.run(server.list_prompts())
print(json.dumps([{t.name: [t.title, {k: v.get("default", "REQUIRED") for k, v in t.inputSchema["properties"].items()},
    t.annotations.model_dump(exclude_none=True)] for t in tools}, {p.name: [a.name for a in p.arguments] for p in prompts}]))
`, { env: { MIDAS_MCP_DB: ":memory:", MIDAS_MCP_EMBEDDER: "hashing" } }));
  const { client } = await startServer(t);
  const { tools } = await client.listTools();
  const ours = Object.fromEntries(
    tools.map((tool) => [
      tool.name,
      [
        tool.title,
        Object.fromEntries(
          Object.entries(tool.inputSchema.properties ?? {}).map(([k, v]) => [k, "default" in v ? v.default : "REQUIRED"]),
        ),
        tool.annotations,
      ],
    ]),
  );
  assert.deepEqual(ours, theirs[0]);
  const { prompts } = await client.listPrompts();
  assert.deepEqual(Object.fromEntries(prompts.map((p) => [p.name, p.arguments.map((a) => a.name)])), theirs[1]);
});

test("the Python server's default store is the TypeScript server's default store", { skip }, async (t) => {
  const { call, home } = await startServer(t);
  await call("remember", { content: "The API listens on port 8080", kind: "fact" });
  assert.ok(existsSync(join(home, ".midas", "memory.sqlite3")));
  const out = await python(t, `${PRELUDE}
import os
print(engine(os.path.expanduser("~/.midas/memory.sqlite3")).recall("API port")[0].record.content)
`, { env: { HOME: home, USERPROFILE: home } });
  assert.equal(out.trim(), "The API listens on port 8080");
});
