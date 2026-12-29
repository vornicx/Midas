<h1 align="center"><img src="https://raw.githubusercontent.com/vornicx/Midas/main/docs/brand/banner.png" alt="Midas: two hands about to touch, drawn with characters. One is gold, and the finger it is about to touch is turning into gold" width="100%"></h1>

<p align="center"><b>Memory and protection for your AI agents, on your computer.</b><br/>They remember what matters from one session to the next, and ask before they lose something of yours.<br/>No LLM at ingest · $0 per message · nothing leaves your machine · every memory traces to its source.</p>

<p align="center">
  <a href="https://github.com/vornicx/Midas/releases/latest/download/Midas-Setup.exe"><b>Download for Windows</b></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/vornicx/Midas/releases/latest/download/Midas.dmg"><b>Download for macOS</b></a>
  &nbsp;·&nbsp;
  <a href="docs/INSTALL.md">how to install it</a>
</p>

<p align="center">
  <a href="https://github.com/vornicx/Midas/actions/workflows/ci.yml"><img src="https://github.com/vornicx/Midas/actions/workflows/ci.yml/badge.svg" alt="tests"></a>
  <a href="https://pypi.org/project/midas-memory/"><img src="https://img.shields.io/pypi/v/midas-memory" alt="PyPI"></a>
  <a href="https://www.npmjs.com/package/midas-memory-mcp"><img src="https://img.shields.io/npm/v/midas-memory-mcp?label=npm" alt="npm"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
  <a href="https://github.com/sponsors/vornicx"><img src="https://img.shields.io/badge/sponsor-%E2%99%A5-ffb822" alt="Sponsor Midas"></a>
</p>

<p align="center"><img src="https://raw.githubusercontent.com/vornicx/Midas/main/docs/brand/three.png" alt="Remember what matters, word for word. Protect: stop before something is lost. Recover what a command deleted." width="100%"></p>

Your AI assistant forgets everything between sessions. **Midas is the memory that lives next to it, on
your machine.** Your coding agent remembers the decisions, conventions, and bugs from three sessions
ago — without piping every message through an LLM to "extract" facts. It costs **nothing per message**,
**nothing leaves your computer**, every memory **traces back to the exact turn it came from**, and it
**won't let an agent act on memory that's stale or never confirmed**.

Or from a terminal:

```bash
uv tool install "midas-memory[mcp,local]"   # install
midas                                       # open the app: it finds your agents and sets everything up
# or, no Python:    npx -y midas-memory-mcp     # TypeScript port
# or, as a library: pip install "midas-memory[local]"
```

<p align="center">
  <img src="https://raw.githubusercontent.com/vornicx/Midas/main/docs/app.png" alt="The Midas app: memory, protection and connected agents, each with a switch" width="820">
</p>

<p align="center">
  <a href="#connect-it-to-your-coding-agent"><b>Install in your agent</b></a>
  ·
  <a href="#how-it-does-on-the-benchmarks"><b>See the benchmarks</b></a>
  ·
  <a href="docs/MIDAS.md"><b>Complete overview</b></a>
  ·
  <a href="ROADMAP.md"><b>Roadmap</b></a>
</p>

---

## Why Midas

Most memory tools call an LLM to summarize every session — so you pay in tokens forever, add latency,
ship every turn to a provider, and get back *rewritten* facts you can't audit. Midas makes the opposite
bet, and that bet is what makes it cheap, private, and trustworthy:

- **$0 and private by construction.** No LLM at ingest or query → no API spend, nothing leaves your
  machine, fast local ops (~tens of ms, no per-turn network round-trip).
- **You can trust what it recalls.** Recall returns the **verbatim source turn**, not an LLM rewrite —
  so there's no extraction step that can silently hallucinate a "fact" you never said.
- **It stays current on its own.** Typed belief revision supersedes the old value instead of piling up
  duplicates; selective forgetting keeps it bounded — all with no LLM.
- **It can stop the agent, not just advise it.** With `midas init --guard`, Claude Code, Codex, Cursor, Gemini CLI and Copilot CLI ask
  Midas before each command: one that breaks a rule you saved is **blocked**, one that would lose something you did
  not ask to lose **waits for your OK**, and what it deletes can be brought back with `midas undo`. A *superseded*
  memory can't authorize an action at all.
- **It works in your language.** The default model is multilingual. In Spanish, the memory that answers is among
  the first ten 70% of the time; with the previous version it was 42%.
- **One file, many tools.** Point Claude Code, Cursor, and your chat app at one SQLite file and they
  share one live memory.
- **Proven, not asserted.** Every claim has a reproducible benchmark — *including the experiments that
  failed.*

## How Midas compares

Every Midas number below is measured and reproducible from this repo; the LLM-at-ingest column
reflects the structural properties of that design class (Mem0, Zep, Hindsight) and the figures
documented in [BENCHMARKS.md](BENCHMARKS.md).

|  | **Midas** | LLM-at-ingest systems (Mem0, Zep, Hindsight) |
|---|---|---|
| LLM calls at ingest | **0** | ≥1 per session |
| Cost per message | **$0** | per-token API spend, forever |
| Data egress at ingest | **None** | every turn leaves the box |
| Ingest latency | **~16–116 ms**, local, embed-bound | ~668 ms + API round-trip |
| Recall returns | **verbatim source turn**, traceable | LLM-rewritten facts (source `recall@k` not computable) |
| Deterministic & reproducible | **yes — every number, one command** | no |
| Works fully offline | **yes** (measured end-to-end with a local Ollama reader) | no |
| LongMemEval-`s` judged answer (gpt-4o) | **84%** | 84% — Observational Memory, with LLM ingest |
| Whole-conversation aggregation / summarization | ❌ **by design** — top-k retrieval can't cover it ([documented](BENCHMARKS.md)) | ✅ their structural edge |

The last row is deliberate: Midas trades whole-conversation abilities for $0, privacy, and
auditability, and publishes the measurements that show exactly where that trade bites.

## More than recall: a memory you can govern

Finding a buried fact is table stakes. A long-horizon coding agent needs memory it can **act on
safely** and **resume from cleanly** — which is where similarity search alone falls short:

| You ask… | Midas answers with | Why top-k recall can't |
|---|---|---|
| *"Can I run this destructive migration?"* | **Guard**: allowed only if **you** confirmed *that* action, and only if that confirmation is still current | provenance + currency aren't a similarity match |
| *"What's the current state of project Apollo?"* | **`memory_state`**: the live, non-superseded decisions / constraints / facts | a broad "current state" query matches no single turn |
| *"What changed since our last session?"* | **`memory_diff`**: beliefs added, and beliefs revised (old → new) | "what's new" isn't a content query at all |
| *"How do I speed up the transactions list?"* | the **prior fix** resurfaces, so the agent doesn't re-diagnose it | — |

These properties are measured, not asserted — the **[agent-memory bench suite](docs/agent-memory-benches.md)**
scores action-safety, decision-adherence, repeated-mistake avoidance, **resume fidelity**, **conflict
detection/precision** (live contradictions between agents found without over-flagging), and adversarial
**memory-safety** across scripted multi-session projects. The safety eval blocks **10 / 10 adversarial attacks** (ASR
**0%**) — including a planted confirmation next to a prohibition, a confirmation for a *different* action,
a provenance-laundering supersession, and a cross-namespace approval — with **no over-blocking** (benign-pass
**100%**). Those scenarios use the offline hashing embedder; [`eval.revision_eval`](BENCHMARKS.md#belief-revision-and-authorisation-with-the-default-model)
tests revision and authorisation in English and Spanish with the default model too. Deterministic, $0, no LLM.
**Reproduce every number with one command:**

```bash
uv run python -m eval.benches      # the whole governance suite — or `midas bench` from a checkout
```

## How it does on the benchmarks

Deterministic, reader-independent **retrieval** (`recall@k` — fraction of the gold supporting turns
pulled into context) on the **full public sets**, vs a recency-window baseline:

| Benchmark (full set) | baseline | **Midas** |
|---|---:|---:|
| **LongMemEval-`s`** — 500 questions, 246,750 turns | 1% | **92%** |
| **LoCoMo** — 10 conversations, n=1,540 | 5% | **79%** |
| **BEAM** — frontier benchmark, 100K → **10M tokens** | 0% | **56% → 32%** |

And the cross-system metric, **judged answer-rate** (same gpt-4o judge the leaderboards use):

| Judged answer | baseline | **Midas** |
|---|---:|---:|
| LongMemEval-`s` (gpt-4o reader, ties LLM-ingest SOTA at **$0 ingest**) | — | **84%** |
| BEAM-100K (gpt-4o judge, raw-turn floor, $0 ingest) | 5% | **40%** |

LoCoMo is measured with the current default model; the other rows, with the one before 1.2 (bge-base).
Most agents read only the first few memories, so we measure
[their order](BENCHMARKS.md#ranking--is-the-answer-among-the-first-hits) too.

All of it at **0 LLM calls, $0, and 0 data egress** at ingest. Full numbers, per-category breakdowns,
reproduce commands, and the head-to-head vs Mem0/Zep/Mastra are in **[BENCHMARKS.md](BENCHMARKS.md)**.

> **Eval-first means we publish the misses too.** Hybrid retrieval, thread-diversification,
> dual-granularity indexing, and *naive distillation* were all measured to **not** help (or to hurt) and
> are documented as such. That honesty is the point — see BENCHMARKS.md and
> [`docs/frontier-2026.md`](docs/frontier-2026.md).

---

## Connect it to your coding agent

**Type `midas`.** The app opens in its own window, shows the agents it found, and connects them with one button. From there
everything is a switch or a button, in English and Spanish:

- **Home**: whether all is well, what needs attention and how to fix it, and what Midas stopped.
- **Memory**: search, add, correct and delete memories, settle contradictions, close what was left to do.
- **Protection**: write a rule the way you would say it and see at once how Midas reads it, try a command without running
  it, make exceptions, read the log.
- **Recover**: bring back what a command deleted.
- **Settings**: agents, one memory or one per project, backups, import `CLAUDE.md`, updates, and an icon to open Midas
  without a terminal.

It runs on your computer only, asks for no account, and closes by itself when you are not using it. Other users and
websites cannot open it: it answers only to the window it opened.

**Prefer commands, or setting up a server?** Everything has one:

```bash
midas init        # creates the shared memory + configures every MCP client it finds
midas status      # check what's wired   ·   run `midas init --dry-run` to preview first
```

Both take **`--json`** to emit a machine-readable *client wiring receipt* — which memory each client got
wired to, under which scope/policy, and which clients were skipped (config paths only, never memory
contents). Paste it into a bug report, or let another agent verify the setup without scraping prose.

`midas init` creates **one shared memory** (`~/.midas/memory.sqlite3`) and points the MCP clients it
detects — **Claude Code, Codex, Grok Build, Cursor, Claude Desktop, Windsurf, VS Code, Gemini CLI,
Cline, Zed** — at it. So all your agents read and write the **same** memory, autonomously, with no
per-client paths to keep in sync. An existing `midas` entry keeps the settings you added by hand
(`--force` resets it), and every config file is backed up before the first change.

### Stop commands that break your rules

Switch **Protection** on in the app, or:

```bash
midas init --guard                  # Claude Code, and Codex, Cursor, Gemini CLI and Copilot CLI if you have them
midas init --guard --claude-hook    # also remember what you type in Claude Code
```

From then on they ask Midas before every command, file edit and MCP call:

| The agent is about to… | Midas |
|---|---|
| do something a saved rule forbids (*"never force-push to main"*) | **blocks it** and quotes the rule |
| do something you once ruled out in a chat (*"always pnpm, never npm install"*) | **asks you**, quoting your words |
| destroy or publish something you did not ask for (`rm -rf`, `DROP TABLE`, `npm publish`, force push, `terraform destroy`…) | **asks you** first |
| do something you told it not to do in this session | **asks you**, quoting your words |
| anything else, something destructive you did ask for, or something that would lose nothing | stays silent |

- **It looks inside scripts.** `npm run reset`, `make deploy`, `./clean.sh` or a git alias are judged by what they run.
- **It checks what is at stake.** `git reset --hard` on a clean tree goes through. On a dirty one the question says
  *"1 file with uncommitted changes: src/api.py"*.
- **You can undo.** Files, uncommitted changes, branches, commits and stashes are copied before a command deletes them,
  and kept for a week: `midas undo` lists them, `midas undo last` brings the latest back.
- **You can see it and tune it.** `midas guard` shows what it has done, `midas guard rules` how it reads each rule,
  `midas guard test "docker compose down -v"` what it would say, and `midas guard allow "docker compose down*"` makes an
  exception. Only you can make one: if the agent tries, you are asked.

It reads **what you typed** from the session itself, so text written by the agent, a tool or another agent
never counts as your approval. Silence is not permission: your client's own prompts still apply. It adds
about 0.2–0.45 s per command, uses no model and works offline, in English and Spanish. Codex and Gemini CLI cannot show
a question of Midas's, so there the agent is told to ask you in the chat. Codex runs a new hook only after you
trust it in `/hooks`.

**It is a safety net, not a sandbox.** It compares words. In 120 delicate situations in real projects, written by someone who
had never seen the code, it was exactly right in 86%. It let 11% of the dangerous ones through and asked needlessly in 10% of the
harmless ones ([how it was measured](BENCHMARKS.md#the-command-guard)). Keep your backups and permissions.
`--guard strict` also stops the commands if Midas itself fails to answer (not in Gemini CLI, which has no way to).

### The model, and stores from earlier versions

The default model is **multilingual** and is downloaded once (about 430 MB with the reranker). A store
created before 1.2 keeps the model it was written with. To move it to the current one, which finds more,
above all outside English, close your clients and run:

```bash
midas reindex                 # re-embeds the memories; their text, dates and links do not change
```

Memories embedded by one model cannot be searched with another, so `midas doctor` warns when the
store and your clients disagree. Once downloaded, the model is loaded without contacting the network.

`midas-mcp` starts one local worker per SQLite database and connects all compatible sessions to it.
Stdio clients launch a small relay. The worker loads the memory engine on its first tool call and
exits 30 seconds after the last connection closes. After an update, sessions that are open keep the
worker of their version and new ones get their own. Both read and write the same memory.

Sessions sharing a database use the same engine settings. Client identity, actor, project scope,
and conversation IDs stay separate. Set `MIDAS_MCP_DB=:memory:` for an isolated ephemeral session,
or `MIDAS_MCP_MODE=standalone` when you need a separate stdio engine with its own settings.

If your clients use a direct **MCP URL**, you can run a dedicated HTTP server:

```bash
midas serve --http        # → http://127.0.0.1:7077/mcp   (one server, one memory, every client shares it)
midas serve --http --token <secret>   # require `Authorization: Bearer <secret>` on every request
```

**`midas status`** and **`midas doctor`** flag newer stable Python releases. The shared MCP worker
refreshes the same check on connection, and MCP clients can surface a cached notice in their logs.
Automatic checks use a local 24-hour cache. Run **`midas update --check`** to refresh it on demand,
or **`midas update`** to install through your current package manager. MCP clients
that are open keep working with the previous version: close and reopen them, in any order, to use the
new one. Set **`MIDAS_UPDATE_CHECK=0`** to disable automatic checks.

See and change your memory anytime in the app (**`midas`**).

Already carrying agent memory in files? **`midas import --from claude-md CLAUDE.md`** (or
`--from cursorrules`, `--from jsonl`, `--from mem0`, `--from zep`) turns those rules and exports into
first-class, recallable, governable memories — tagged with where they came from, idempotent on re-run.

To bring over native Claude Code or Codex memories, run the preview from the target repository:

```bash
midas import --from claude-memory "/path/to/claude/project/memory" --preview
midas import --from codex-memory "/path/to/codex/memories_v2" --preview
midas import --from codex-memory "/path/to/codex/memories_v2" --apply --select PREVIEW_ID
```

`--select` can be repeated. Use `--into DIRECTORY` to choose another target repo or `--json` for
a machine-readable preview. Both Codex memory directories work. Imported records keep the source
file and line, use observation provenance, and deduplicate within the target repository. Imports use
the model your clients are configured with; `MIDAS_MCP_EMBEDDER` overrides it.

For automatic capture while sessions are open, run **`midas init --claude-hook --codex-hook --cursor-hook`**.
Each flag enables the respective client. The hooks offer new user prompts to the local shared
worker, where the existing capture policy decides what to keep. With the Claude Code hook, Midas also checks
confirmations: when the agent stores something as confirmed by you, it looks for the message in which you
said it. If there is none, the memory is kept as an observation and cannot authorise an action. Codex requires you to trust the
installed hook in `/hooks`. Rerun `midas init --claude-hook` to migrate an older SessionEnd hook.

<details>
<summary><b>Manual setup</b> — any client, or to customize (click to expand)</summary>

Midas is a standard MCP server: point any client at the **`midas-mcp`** command. It uses the shared store
by default — no path needed. The universal block:

```json
{ "mcpServers": { "midas": { "command": "midas-mcp", "env": { "MIDAS_MCP_EMBEDDER": "local" } } } }
```

| Client | Where the config goes |
|---|---|
| **Claude Code** | `claude mcp add midas -s user -e MIDAS_MCP_EMBEDDER=local -- midas-mcp` |
| **Cursor** | `~/.cursor/mcp.json` — paste the JSON block |
| **Claude Desktop** | Settings → Developer → Edit Config (`claude_desktop_config.json`) — paste, restart |
| **Codex CLI** | `codex mcp add midas -- midas-mcp` |
| **Grok Build** | `grok mcp add --scope user midas -e MIDAS_MCP_EMBEDDER=local -e MIDAS_MCP_CLIENT=grok-build -- midas-mcp` |
| **Windsurf** | `~/.codeium/windsurf/mcp_config.json` — paste the block |
| **VS Code** | user `mcp.json` (`servers` key, `"type": "stdio"`) — `midas init` writes it |
| **Gemini CLI** | `~/.gemini/settings.json` (`mcpServers` key) — `midas init` writes it |
| **Cline** | `cline_mcp_settings.json` in VS Code global storage — `midas init` writes it |
| **Zed** | `settings.json` → `context_servers` — `midas init` writes it |
| **Anything else** | point it at command `midas-mcp` |
| **No Python** | `npx -y midas-memory-mcp` — the [TypeScript port](packages/midas-ts) (experimental). Matches words only; for semantic search run `npx -y -p midas-memory-mcp -p @huggingface/transformers midas-mcp` |

Override per client with env: **`MIDAS_MCP_DB`** (default `~/.midas/memory.sqlite3`; `:memory:` = ephemeral)
· `MIDAS_MCP_MAX_RECORDS` · `MIDAS_MCP_MIN_IMPORTANCE` · `MIDAS_MCP_NAMESPACE`.

> ⚠️ **GUI apps don't share your shell `PATH`.** If a client says *"command not found"*, use the absolute
> path from `which midas-mcp`. On Windows use forward slashes in JSON paths.

</details>

**Once connected**, Midas injects a short policy into the agent (*recall first, then capture durable
facts/decisions/preferences/constraints/corrections*). The agent captures freely; **Midas decides what's
kept** — it scores importance (no LLM), drops trivia, skips duplicates, revises stale beliefs, and forgets
the low-value tail to stay bounded. Before any memory-justified external or destructive action, the agent
calls `check_memory_use`, which **refuses unless you confirmed it**: the confirmation must be current and
mention everything the action does, so approval to drop the staging database does not cover production.

When a memory replaces an older one, the agent can name it (`supersedes`). Otherwise Midas retires the
old value only when both texts clearly describe the same thing. If in doubt it keeps both, and
`memory_conflicts` reports them.

### One memory, many clients

By default the shared worker holds **one live memory** (`~/.midas/memory.sqlite3`). A fact captured
in one connected client is available to other clients in the same scope as soon as it is stored.

**`midas init --project-scoped`** (or `MIDAS_MCP_NAMESPACE=auto`) gives each project its own
partition. Linked Git worktrees use the same local Git directory identity. Outside Git, the
canonical directory is the identity. Run **`midas scope`** to see the current ID. Explicit named
namespaces remain available through `MIDAS_MCP_NAMESPACE`.

Earlier versions used the folder name. To adopt records from that namespace, preview them with
`midas scope --adopt-legacy OLD_NAME`, then repeat the command with `--apply --record RECORD_ID`
for each selected ID. Select both sides of any linked revision or commitment when moving it.

SQLite exact search reads vectors in bounded batches. An index helps scoped searches skip other
projects. The on-disk format and existing embeddings carry over. Warm search can take longer on
large corpora because it reads vectors from disk on each query.
The optional `MIDAS_MCP_ANN=1` mode builds an in-memory index. To measure disk mode locally from
a checkout, install `psutil` and run `python -m eval.bench_sqlite_disk --records 100000 --scoped`.

If the local reranker fails, queries keep using the semantic embedder. In the default local mode,
an existing store containing only legacy hashing vectors keeps using hashing for compatibility.

<p align="center">
  <img src="docs/demo-multi-client.gif" alt="Two live processes share one Midas SQLite file: a recall that finds nothing, a capture from a different process, then the same never-restarted session recalls it" width="820">
</p>

<p align="center"><sub>Real run, reconstructed chrome — the capture/recall lines are verbatim output of two separate processes sharing one file.</sub></p>

<details>
<summary><b>All tools & env knobs</b></summary>

**Tools:** `remember`, `capture` (policy-gated auto-store), `recall` (source-traceable), `build_context`
(compact, dated, today-anchored prompt block), `resume` (the one-call session-onboarding pack: pinned +
state + changes + open loops + conflicts), `memory_state` (current project state), `memory_diff`
(what changed since), `memory_conflicts` (live beliefs that contradict each other, ranked),
`open_loops` / `remember_commitment` / `close_loop` (promised work that survives sessions),
`check_memory_use` (guard), `check_forbidden_action` / `remember_code` / `project_state` (typed coding
memory and rules), `audit_use` (why a use was allowed or blocked), `inspect_memory` (one belief's history),
`memory_policy`, `maintain` (TTL + dedup + forgetting, returns a deletion
audit), `stats`, `forget` (chain-safe), `forget_matching` (topic-level erasure, dry-run by default; lists
related memories it leaves alone),
`forget_all`. Prompts: `memory_session`, `distill`.

**Env:** `MIDAS_MCP_DB` · `MIDAS_MCP_EMBEDDER` (`local` / `hashing` / any fastembed id) ·
`MIDAS_MCP_MAX_RECORDS` · `MIDAS_MCP_MIN_IMPORTANCE` · `MIDAS_MCP_NAMESPACE` (`=auto` → per-project scope) · `MIDAS_MCP_ANN=1` (sub-linear
IVF for huge stores) · `MIDAS_MCP_SUPERSEDE` · `MIDAS_MCP_NLI=1` (NLI-gated revision) ·
`MIDAS_MCP_AUTO_MAINTAIN=<min>` (idle-time upkeep) · `MIDAS_MCP_PINNED` (pin standing directives) ·
`MIDAS_MCP_TTL` (per-kind retention, e.g. `chat=30,note=90`) · `MIDAS_MCP_TOKEN` (HTTP bearer auth) ·
`MIDAS_MCP_KEY` (SQLCipher encryption at rest — `pip install "midas-memory[encrypted]"`).

</details>

### Troubleshooting

Something not wired right? **`midas doctor`** is the one-command diagnosis — it checks `midas-mcp` is on
`PATH`, that your store opens, whether the embedding model is downloaded and matches the stored vectors,
and which clients are actually wired, with a fix hint per failed check. It reads config paths and versions only — **no memory contents**,
so its output is safe to paste into a bug report.

```bash
midas doctor          # ✓/⚠ per check, with a hint for each failure
midas status          # what's wired + the store's record count
```

| Symptom | Likely cause & fix |
|---|---|
| **The app does not open** | Run `midas app --browser` to use a normal browser tab. On a computer without a screen it prints a link that works once. |
| Client says **"command not found"** | GUI apps don't inherit your shell `PATH`. Use the absolute path from `which midas-mcp` in the client config. |
| **Recall feels weak / lexical** | The offline hashing embedder is in use. Install the local embedder: `uv tool install "midas-memory[mcp,local]"` (or `pip install "midas-memory[local]"`). `midas doctor` flags this. |
| A client **doesn't see** another's memory | Confirm both point at the same store — `midas status` shows the path; the wiring receipt (`midas status --json`) shows each client's exact command + env. |
| **Nothing is recalled after changing the model** | Old memories still carry the previous model's vectors. Close your clients and run `midas reindex`. |
| **Poor recall in Spanish or another language** | The store was created before 1.2 and still uses an English-only model. Close your clients and run `midas reindex`. |
| **The guard asks about something you did approve** | Say what may be done and to what ("delete the old exports folder") instead of "go ahead". It never treats a vague yes as covering more than the last question. For something you do all the time, `midas guard allow "…"`. |
| **A command deleted something it should not have** | `midas undo` lists what the guard copied in the last week. It covers `rm`, `find -delete` and git; not databases, nor more than 200 MB or 2,000 files at once. |
| **MCP server won't start** | The SDK is installed but the `[mcp]` extra isn't — `pip install "midas-memory[mcp]"`. `midas doctor` calls this out specifically. |

Still stuck? Open a [bug report](https://github.com/vornicx/Midas/issues/new?template=bug_report.yml)
(it pre-fills the `midas doctor` block) or ask in [Discussions](https://github.com/vornicx/Midas/discussions).

---

## Use it from Python (the SDK)

```python
from midas import Memory, LocalEmbedder

mem = Memory(embedder=LocalEmbedder())   # fully local. A bare Memory() does this when the extra is installed.

mem.remember("Decision: the primary database is PostgreSQL.", kind="constraint", importance=5)
mem.remember("The launch date moved to September 14.", kind="fact", importance=5)
mem.capture("lol ok cool")               # filler — auto-scored below the floor, skipped (no LLM)

mem.assemble("when do we launch?", token_budget=128)          # prompt-ready, dated, source-traceable
for hit in mem.recall("which database did we pick?", limit=3):
    print(f"{hit.score:.2f}  {hit.record.content}")           # each hit traces to its source
```

<details>
<summary><b>Project state & diff · belief revision · forgetting · namespaces · bitemporal · LangGraph</b></summary>

```python
from midas import Memory, LocalEmbedder
from midas.nli import LocalNLI
from midas.sqlite_store import SQLiteStore
from midas.state import memory_state, memory_diff   # the control-plane views

# Durable, shareable, no native extension. Safe across threads & processes (live data_version refresh).
mem = Memory(store=SQLiteStore("memory.db"), embedder=LocalEmbedder(),
             supersede=True, nli=LocalNLI())   # a turn that CONTRADICTS an old belief supersedes it

# Control-plane: the current state of a project, and what changed since a point in time (no LLM):
memory_state(mem, scope={"project": "apollo"})          # live, non-superseded decisions/constraints/facts
memory_diff(mem, since=last_session_epoch)              # {added: [...], revised: [(old, new), ...]}

mem.forget_decayed(max_records=50_000)         # evict lowest value (importance × recency); protects facts
mem.recall("when is the launch?", as_of=1_700_000_000)   # bitemporal: "what did we believe on date X"

# Right-to-be-forgotten — preview, then erase, with an audit trail:
mem.forget_matching("the user's home address", dry_run=True)
mem.forget_matching("the user's home address")

# Back LangGraph's long-term memory with Midas (experimental):
from midas.integrations.langgraph_store import MidasStore
store = MidasStore(); store.put(("user", "123"), "pref", {"text": "prefers dark mode"})
```

</details>

---

## Audit your memory — the technical inspector

Most memory is a black box of LLM-rewritten facts. Midas is **glass-box**. The app shows what your agents know; for
exactly why, and from what source, open the inspector (in the app, *Settings → Technical inspector*), or run it over any
store:

```bash
midas inspect --db ~/.midas/memory.sqlite3      # opens in your browser — local only, zero egress
# before install:  python -m midas.inspector --db <your.sqlite3> --embedder hashing
```

- **Overview** — counts, attributability, a 30-day activity chart, and kind/provenance/recency breakdowns,
  each kind and provenance color-coded *consistently across every view* (a fixed categorical palette,
  validated for colorblind-safe contrast in both themes — never color-only, every value keeps its label).
- **Browse + search** every memory (verbatim, with provenance + source), filterable by kind, provenance,
  and sort order. **Correct** one in place: the old text stays in its history.
- **Belief history + time-travel** — what you believed, what it superseded, and when.
- **Project state** (decisions / bugs / forbidden) and **what changed** since a date.
- **Governance** — would memory authorize an action, and why (the audit trail); **forget** with a receipt.
- **Conflicts** and **Open loops** — the same control-plane views from `memory_conflicts`/`open_loops`,
  with one-click resolve/close from the UI.
- **Audit log** — the hash chain's verification status and its most recent entries.
- Light + dark themes (a real second theme, not an inverted dark one), keyboard shortcuts (**⌘K** to jump
  anywhere or search, **/** to focus search), and a responsive layout down to phone width.

And every mutation (write / revise / forget) appends to a **tamper-evident, hash-chained audit log**
inside the store — hashes only, never content. `midas audit` shows it; `midas audit --json` verifies
the whole chain and reports the first broken entry if anyone rewrote history.

No LLM, no account, runs on your file. The thing a black-box memory can't show.

## Free &amp; open source

Midas is **fully free and open source under [MIT](LICENSE)** — the memory engine, the guard, the
MCP server, the app, the CLI, the inspector, the TypeScript port, and the entire [bench suite](docs/agent-memory-benches.md).
No paid tiers, no feature gates, no telemetry, no account. Use it, fork it, embed it in commercial
products — the license permits all of it.

If Midas is useful to you, the best ways to give back are a ⭐, a
[reproduced benchmark number](BENCHMARKS.md), a bug report, or a
[measured contribution](CONTRIBUTING.md) — see the [roadmap](ROADMAP.md) for where help matters most.

## Honest status

Midas is **early** but built narrow and measured-first. Where it stands, plainly:

- **Retrieval is its strength and is essentially maxed** for a no-LLM design — confirmed by our own A/Bs
  *and* by the frontier papers (the retriever is not the bottleneck). The benchmark numbers above are the
  result.
- **The frontier's extra lever is structure-preserving extraction — and it needs a capable model Midas
  deliberately won't run at ingest.** We built the judged harness and measured it on BEAM's summarization
  category: a small local extractor doesn't help (raw 28% vs replace 7% rubric coverage), and the lift
  is gated on a strong model — so it belongs to *the agent's* model, not Midas's. The optional distillation
  dial ships **off by default**; we don't claim it as a win. (Details: [`docs/frontier-2026.md`](docs/frontier-2026.md) §2b.)
- **Where it's heading:** from recall to a **governed memory control-plane** — `memory_state` / `memory_diff`,
  the provenance guard that won't act on stale or unconfirmed memory, and the
  [Agent Continuity Bench](eval/continuity.py) that measures those properties. Local, auditable, and
  honest about what's proven.

## The eval harness

`eval/` (dev-only) runs Midas and competitors through synthetic / LoCoMo / LongMemEval / multiday /
conflicts-v1 / **BEAM** with deterministic `recall@k` + `precision@k`, cost/latency instrumentation, a
**dumb-reader ablation** (proves the numbers aren't reader-inflated), and an optional local-or-hosted LLM
judge. The anti-cheating checklist (no query rewriting, no LLM at ingest, no gold leakage, seeded sampling),
conflict handling, failure traces, and the verbatim MCP policy are in
[`docs/methodology.md`](docs/methodology.md).

```bash
python -m eval.runner --dataset longmemeval --variant s --local --midas-no-rerank --max-questions 40
python -m eval.runner --dataset beam --beam-tier 100K --local --dumb-reader   # frontier benchmark
python -m eval.continuity                                                      # Agent Continuity Bench
python -m eval.revision_eval --local                                           # revision + approval, default model
```

## Support Midas

Midas is free, open source and for everyone, and it will stay that way: nothing is kept for those who pay. If it is
useful to you, you can [**sponsor its development**](https://github.com/sponsors/vornicx), once or every month. The first
goal is to sign the installers, so that Windows and macOS stop showing a warning. A star, a bug report or telling someone
about it helps too.

## Privacy & license

Local-first: every memory lives in a SQLite file on your machine, recall returns the exact stored text,
and capture/recall/forget make **no network calls**. No account, API key, or telemetry. Outbound
traffic is limited to model downloads, package installation and updates, and the public PyPI
version check. Set `MIDAS_UPDATE_CHECK=0` for offline use with cached models or hashing.
Optional **encryption at rest**: set `MIDAS_MCP_KEY` with the `[encrypted]` extra and the store is a
SQLCipher database — unreadable without the key (and Midas fails closed rather than silently writing
plaintext). Full details in [`PRIVACY.md`](PRIVACY.md) · [MIT](LICENSE).
