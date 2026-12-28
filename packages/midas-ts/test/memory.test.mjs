/** Behaviours that were wrong before 1.1.0. */
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  HashingEmbedder,
  InMemoryStore,
  Memory,
  auditUse,
  beliefHistory,
  closeLoop,
  isForbidden,
  memoryConflicts,
  memoryDiff,
  memoryState,
  projectState,
  rememberCode,
  rememberCommitment,
  resume,
  structuralImportance,
} from "../dist/index.js";

const engine = (opts = {}) => new Memory({ supersede: true, importanceScorer: structuralImportance, ...opts });
const live = (mem) => mem.store.all().filter((r) => r.supersededBy === null).map((r) => r.content);
const act = (mem, action, metadataFilter) =>
  mem.guardReliance(action, { intendedUse: "destructive_action", metadataFilter });

/** A stand-in for a semantic model: no noise floor, and everything resembles everything. */
class AlikeEmbedder {
  dim = 257;
  hashing = new HashingEmbedder();
  embed(text) {
    const v = [...this.hashing.embed(text), 1.2];
    const norm = Math.hypot(...v);
    return Float32Array.from(v, (x) => x / norm);
  }
}

// ---- guard ----------------------------------------------------------------------------------------

test("a forbidden-action rule never authorises, and vetoes an approval of the same act", async () => {
  const mem = engine();
  await rememberCode(mem, "Never drop the users table", "forbidden_action", { project: "shop" });
  assert.equal((await act(mem, "drop the users table")).allowed, false);
  await mem.remember("User approved dropping the users table", { provenance: "user_confirmation" });
  const decision = await act(mem, "drop the users table");
  assert.equal(decision.allowed, false);
  assert.match(decision.reason, /standing prohibition/);
});

test("a rule that is only close in meaning is named, but does not overrule an approval", async () => {
  const mem = engine({ embedder: new AlikeEmbedder() });
  await rememberCode(mem, "Never drop the users table", "forbidden_action", { project: "shop" });
  await mem.remember("User approved deleting the old staging bucket", { provenance: "user_confirmation" });
  const decision = await act(mem, "delete the old staging bucket");
  assert.equal(decision.allowed, true);
  assert.match(decision.reason, /check that no similar rule applies: "Never drop the users table"/);
  assert.equal((await act(mem, "drop the users table")).allowed, false);
});

test("a withdrawn approval no longer authorises", async () => {
  const mem = engine();
  const ok = await mem.remember("User approved dropping the staging database", { provenance: "user_confirmation" });
  assert.equal((await act(mem, "drop the staging database")).allowed, true);
  await mem.remember("The user withdrew that approval", { provenance: "user_confirmation", supersedes: ok.id });
  assert.equal((await act(mem, "drop the staging database")).allowed, false);
});

test("the guard says what no confirmation covers", async () => {
  const mem = engine();
  await mem.remember("User approved dropping the staging database", { provenance: "user_confirmation" });
  const decision = await act(mem, "drop the production database");
  assert.match(decision.reason, /does not approve: production/);
  assert.deepEqual(decision.required_provenance, ["user_confirmation"]);
  assert.equal(decision.blocked_ids.length, 1);
});

test("forbidden rules match a long command line, other projects' rules do not apply", async () => {
  const mem = engine();
  await rememberCode(mem, "Never force push to main", "forbidden_action", { project: "Shop" });
  const command = "git fetch origin && git rebase develop && git push --force --no-verify origin main";
  assert.equal((await isForbidden(mem, command, "shop", { useEmbeddings: false })).length, 1);
  assert.equal((await isForbidden(mem, command, "other")).length, 0);
  assert.equal((await isForbidden(mem, command, null)).length, 1);
});

// ---- revision -------------------------------------------------------------------------------------

test("an observation does not retire what the user confirmed; a new confirmation does", async () => {
  const mem = engine();
  await mem.remember("The deploy target is staging", { kind: "fact", provenance: "user_confirmation" });
  await mem.remember("The deploy target is now production", { kind: "fact" });
  assert.equal(live(mem).length, 2);

  const other = engine();
  await other.remember("The deploy target is staging", { kind: "fact", provenance: "user_confirmation" });
  await other.remember("The deploy target is now production", { kind: "fact", provenance: "user_confirmation" });
  assert.deepEqual(live(other), ["The deploy target is now production"]);
});

test("namespaces, projects and commitments never revise or absorb one another", async () => {
  const mem = engine();
  const fact = "The primary database is PostgreSQL";
  await mem.capture(fact, { kind: "fact", metadata: { namespace: "a" } });
  await mem.remember("The primary database is now MySQL", { kind: "fact", metadata: { namespace: "b" } });
  await mem.remember("The primary database is now Oracle", { kind: "fact", metadata: { namespace: "a", project: "x" } });
  assert.equal(live(mem).length, 3);
  const same = await mem.capture(fact, { kind: "fact", metadata: { namespace: "c" }, provenance: "user_confirmation" });
  assert.equal(same.stored, true);
  assert.equal(mem.store.all().filter((r) => r.provenance === "user_confirmation").length, 1);

  const loops = engine();
  await rememberCommitment(loops, "Fix the login bug on mobile");
  await rememberCommitment(loops, "Now fix the login bug on desktop");
  assert.equal(live(loops).length, 2);
});

test("values that differ are not duplicates, and the right record is upgraded", async () => {
  const mem = engine({ supersede: false });
  await mem.capture("The gateway forwards web traffic to port 80", { kind: "fact" });
  const other = await mem.capture("The gateway forwards web traffic to port 22", {
    kind: "fact",
    provenance: "user_confirmation",
  });
  assert.equal(other.stored, true);
  assert.equal(mem.store.all()[0].provenance, "observation");
  const again = await mem.capture("The gateway forwards web traffic to port 80", {
    kind: "fact",
    provenance: "user_confirmation",
  });
  assert.equal(again.stored, false);
  assert.match(again.reason, /provenance upgraded/);
  assert.equal(mem.store.all()[0].provenance, "user_confirmation");
});

test("a belief can return to an earlier value", async () => {
  const mem = engine();
  for (const port of [8080, 9000, 8080]) {
    const result = await mem.capture(`The API listens on port ${port}`, { kind: "fact" });
    assert.equal(result.stored, true, result.reason);
  }
  assert.deepEqual(live(mem), ["The API listens on port 8080"]);
  assert.equal(mem.store.all().length, 3);
});

test("supersedes: explicit replacement and its refusals", async () => {
  const mem = engine();
  const rule = await rememberCode(mem, "Never deploy on Fridays", "forbidden_action", { project: "p" });
  const scope = { metadata: { project: "p" } };
  await assert.rejects(mem.remember("Friday deploys are fine", { supersedes: rule.id, ...scope }), /confirmed by the user/);
  await assert.rejects(mem.remember("x", { supersedes: "nope" }), /no memory with id 'nope'/);
  await assert.rejects(
    mem.remember("x", { supersedes: rule.id, metadata: { namespace: "z" }, provenance: "user_confirmation" }),
    /another namespace/,
  );
  assert.equal(mem.store.all().length, 1, "a refused replacement stores nothing");
  const lifted = await mem.remember("Friday deploys are fine", {
    supersedes: rule.id, provenance: "user_confirmation", ...scope,
  });
  assert.equal(mem.store.get(rule.id).supersededBy, lifted.id);
  assert.equal((await isForbidden(mem, "deploy on Fridays", "p")).length, 0);
  await assert.rejects(mem.remember("y", { supersedes: rule.id }), /already replaced/);
});

test("superseded_at dates a revision, so as_of answers with the version of that day", async () => {
  let now = 1_700_000_000;
  const mem = engine({ now: () => now });
  const old = await mem.remember("The launch date is September 14", { kind: "fact" });
  now += 86_400 * 10;
  const next = await mem.remember("The launch date is October 2", { kind: "fact" });
  assert.equal(mem.store.get(old.id).metadata.superseded_at, now);
  const ask = async (asOf) => (await mem.recall("launch date", { asOf }))[0].record.id;
  assert.equal(await ask(now - 86_400), old.id);
  assert.equal(await ask(now), next.id);

  mem.forget(next.id); // undoes the revision
  assert.equal(mem.store.get(old.id).supersededBy, null);
  assert.ok(!("superseded_at" in mem.store.get(old.id).metadata));
});

test("one update retires every restatement, and the history lists them all", async () => {
  const mem = engine();
  await mem.remember("The API listens on port 8080", { kind: "fact" });
  await mem.remember("The API listens on port 8080.", { kind: "fact" });
  const head = await mem.remember("The API now listens on port 9000", { kind: "fact" });
  assert.deepEqual(live(mem), [head.content]);
  const history = beliefHistory(mem, mem.store.all()[0].id);
  assert.equal(history.length, 3);
  assert.equal(history[2].id, head.id);
});

// ---- forgetting -----------------------------------------------------------------------------------

test("forgetMatching erases earlier versions too, and previews them", async () => {
  const mem = engine();
  await mem.remember("The API listens on port 8080", { kind: "fact" });
  await mem.remember("The API now listens on port 9000", { kind: "fact" });
  const preview = await mem.forgetMatching("API port", { dryRun: true, minRelevance: 0.3 });
  assert.equal(preview.length, 2);
  assert.equal(mem.store.all().length, 2);
  await mem.forgetMatching("API port", { minRelevance: 0.3 });
  assert.deepEqual(mem.store.all(), []);
});

test("forgetMatching deletes only what mentions the topic", async () => {
  const mem = engine({ embedder: new AlikeEmbedder() });
  for (const text of [
    "The API listens on port 8080",
    "The metrics server listens on port 9090",
    "The team meets on Mondays",
  ]) {
    await mem.remember(text, { kind: "fact" });
  }
  const erased = await mem.forgetMatching("API port");
  assert.deepEqual(erased.map((r) => r.content), ["The API listens on port 8080"]);
  assert.equal((await mem.relatedToTopic("API port")).length, 2);
  assert.equal(live(mem).length, 2);
});

test("retention protects what the user confirmed, standing directives and open commitments", async () => {
  let now = 1_700_000_000;
  const mem = engine({ now: () => now, detectStanding: true });
  await mem.remember("small talk", { kind: "chat" });
  await mem.remember("From now on reply in Spanish", { kind: "chat" });
  await mem.remember("Yes, the note is right", { kind: "note", importance: 1, provenance: "user_confirmation" });
  await mem.remember("Promise to call back", { kind: "commitment", importance: 1 });
  now += 86_400 * 400;
  assert.equal(mem.forgetExpired({ chat: 30, note: 30 }).length, 1);
  assert.deepEqual(mem.forgetDecayed({ maxRecords: 1 }), []);
  assert.equal(mem.store.all().length, 3);
});

test("consolidate keeps the confirmed copy and leaves other ports and projects alone", async () => {
  const mem = engine({ supersede: false });
  await mem.remember("The API listens on port 8080", { kind: "fact", importance: 5 });
  await mem.remember("The API listens on port 8080", { kind: "fact", importance: 1, provenance: "user_confirmation" });
  await mem.remember("The API listens on port 8081", { kind: "fact" });
  await mem.remember("The API listens on port 8080", { kind: "fact", metadata: { project: "other" } });
  assert.equal(mem.consolidate({ similarityThreshold: 0.5 }).length, 1);
  const kept = mem.store.all();
  assert.equal(kept.length, 3);
  assert.ok(kept.some((r) => r.provenance === "user_confirmation"));
});

// ---- embeddings and concurrency -------------------------------------------------------------------

test("vectors of another width are skipped, not compared", async () => {
  const store = new InMemoryStore();
  await new Memory({ store, embedder: new HashingEmbedder(64) }).remember("The API listens on port 8080");
  const mem = engine({ store });
  assert.deepEqual(await mem.recall("API port"), []);
  assert.deepEqual([...store.embeddingDimensions()], [64]);
});

test("calls in flight together do not store duplicates or close a loop twice", async () => {
  const slow = { dim: 256, embed: async (t) => (await new Promise((r) => setTimeout(r, 5)), new HashingEmbedder().embed(t)) };
  const mem = engine({ embedder: slow });
  const fact = "The primary database is PostgreSQL 16";
  const results = await Promise.all([1, 2, 3, 4].map(() => mem.capture(fact, { kind: "fact" })));
  assert.equal(results.filter((r) => r.stored).length, 1);
  const loop = await rememberCommitment(mem, "Migrate the sessions table");
  const closes = await Promise.allSettled([closeLoop(mem, loop.id, "done"), closeLoop(mem, loop.id, "done")]);
  assert.deepEqual(closes.map((c) => c.status).sort(), ["fulfilled", "rejected"]);
});

test("a write that fails leaves the records as they were", async () => {
  const store = new InMemoryStore();
  const mem = engine({ store });
  const old = await mem.remember("The API listens on port 8080", { kind: "fact" });
  const put = store.put.bind(store);
  store.put = (r) => {
    if (r.id === old.id) throw new Error("disk full");
    put(r);
  };
  await assert.rejects(mem.remember("The API now listens on port 9000", { kind: "fact" }), /disk full/);
  assert.equal(store.get(old.id).supersededBy, null);
  assert.ok(!("superseded_at" in store.get(old.id).metadata));
});

// ---- views ----------------------------------------------------------------------------------------

test("closeLoop refuses a loop that is already closed", async () => {
  const mem = engine();
  const loop = await rememberCommitment(mem, "Migrate the sessions table", { metadata: { namespace: "n" } });
  const done = await closeLoop(mem, loop.id, "migrated");
  assert.equal(done.metadata.namespace, "n");
  await assert.rejects(closeLoop(mem, loop.id, "again"), /already closed/);
  await assert.rejects(closeLoop(mem, done.id, "again"), /already closed/);
});

test("conflicts are contradictions about one thing, not neighbours, rules or other projects", async () => {
  const mem = engine({ supersede: false });
  const fact = (text, project) => mem.remember(text, { kind: "fact", metadata: project ? { project } : {} });
  await fact("The API listens on port 8080");
  await fact("The metrics server listens on port 9090");
  await fact("The API listens on port 7000", "other");
  await rememberCode(mem, "Never drop the users table", "forbidden_action", { project: "p" });
  await rememberCode(mem, "Never drop the orders table", "forbidden_action", { project: "p" });
  assert.deepEqual(memoryConflicts(mem), []);
  await fact("The API listens on port 9000");
  assert.deepEqual(memoryConflicts(mem).map((c) => c.signal), ["numeric"]);
});

test("state, diff, project view and audit agree on what is current", async () => {
  let now = 1_700_000_000;
  const mem = engine({ now: () => now });
  const cite = { source: "s", actor: "a", project: "Shop" };
  await rememberCode(mem, "The database is PostgreSQL", "architecture_decision", cite);
  now += 100;
  await rememberCode(mem, "The database is now MySQL", "architecture_decision", cite);
  await rememberCode(mem, "Fixed the login bug", "bug_fixed", cite);
  assert.deepEqual(memoryState(mem).map((r) => r.content), ["The database is now MySQL"]);
  const diff = memoryDiff(mem, now);
  assert.deepEqual(diff.added.map((r) => r.content), ["Fixed the login bug"]);
  assert.deepEqual(diff.revised.map((p) => p.map((r) => r.content)), [["The database is PostgreSQL", "The database is now MySQL"]]);
  assert.deepEqual(Object.keys(projectState(mem, "shop")).sort(), ["architecture_decision", "bug_fixed"]);
  await assert.rejects(rememberCode(mem, "x", "nonsense", { project: "p" }), /unknown code_kind/);

  const audit = await auditUse(mem, "which database", "answer");
  assert.equal(audit.allowed, true);
  assert.equal(audit.audit_completeness, 1);
  assert.equal(audit.evidence[0].belief_history.length, 2);
});

test("resume never prints a header with nothing under it", async () => {
  const mem = engine();
  await mem.remember("word ".repeat(80), { kind: "fact" });
  const pack = resume(mem, { tokenBudget: 25 });
  assert.equal(pack.truncated, true);
  assert.ok(!pack.context.includes("CHANGED"));
});

test("long memories are cut between characters, never through an emoji", async () => {
  const mem = engine();
  await mem.remember("launch " + "🎉".repeat(700), { kind: "fact" });
  const { text } = await mem.buildContext("launch", { tokenBudget: 2000 });
  assert.ok(text.isWellFormed());
});

test("standing directives are pinned into every context", async () => {
  const mem = engine({ detectStanding: true });
  await mem.remember("A partir de ahora responde siempre en español", { kind: "preference" });
  await mem.remember("The API listens on port 8080", { kind: "fact" });
  const { text } = await mem.buildContext("API port", { pinnedLimit: 2 });
  assert.match(text, /responde siempre en español/);
  assert.ok(!(await mem.buildContext("API port")).text.includes("español"));
});

test("a store keeps the model it was written with, and questions carry the query mark", async () => {
  const { resolveModel, DEFAULT_LOCAL_MODEL } = await import("../dist/index.js");
  assert.equal(resolveModel("local"), DEFAULT_LOCAL_MODEL);
  assert.equal(resolveModel("multilingual"), DEFAULT_LOCAL_MODEL);
  assert.equal(resolveModel("local", new Set([768])), "Xenova/bge-base-en-v1.5");
  assert.equal(resolveModel("multilingual", new Set([384])), "Xenova/paraphrase-multilingual-MiniLM-L12-v2");
  assert.equal(resolveModel("local", new Set([768, 760])), DEFAULT_LOCAL_MODEL);

  const seen = [];
  const hashing = new HashingEmbedder();
  const embedder = {
    dim: hashing.dim,
    embed: (t) => (seen.push(t), hashing.embed(t)),
    embedMany: (ts) => ts.map((t) => hashing.embed(t)),
    embedQuery: (t) => (seen.push(`query: ${t}`), hashing.embed(t)),
  };
  const mem = new Memory({ embedder });
  await mem.remember("The office cat is called Miso");
  assert.equal((await mem.recall("office cat")).length, 1);
  assert.deepEqual(seen, ["The office cat is called Miso", "query: office cat"]);
});
