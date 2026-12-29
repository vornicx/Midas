<p align="center"><img src="https://raw.githubusercontent.com/vornicx/Midas/main/docs/brand/banner.png" alt="Midas" width="100%"></p>

# midas-memory-mcp (TypeScript)

A TypeScript port of [Midas](https://github.com/vornicx/Midas): local-first, source-traceable memory for AI
agents over MCP, with **no LLM at ingest or query**. Nothing you store leaves your machine; the only network
use is the one-time model download if you turn on semantic embeddings.

> **Status: experimental.** The Python server (`pip install "midas-memory[mcp,local]"`) is the reference
> implementation. This port is for setups that have Node and no Python.
> [What it does not have](#not-in-this-port) is listed below.

## Install

Node **22.13 or newer** (it uses the built-in `node:sqlite`, which prints an "experimental" warning on stderr
in some versions).

```json
{
  "mcpServers": {
    "midas": { "command": "npx", "args": ["-y", "midas-memory-mcp"] }
  }
}
```

Memory is kept in `~/.midas/memory.sqlite3`, the file the Python server uses by default.

### Semantic embeddings (recommended)

Out of the box, recall matches **words** (an offline hashing embedder). To match **meaning**, install
`@huggingface/transformers` next to this package. It is optional because of its size. With `npx`, name both
packages:

```json
{
  "mcpServers": {
    "midas": {
      "command": "npx",
      "args": ["-y", "-p", "midas-memory-mcp", "-p", "@huggingface/transformers", "midas-mcp"]
    }
  }
}
```

or install both globally, `npm i -g midas-memory-mcp @huggingface/transformers`, and use the command
`midas-mcp`. Installing it only in your project's folder does not work: the server would not find it.

The model is snowflake-arctic-embed-m-v2.0, multilingual, the Python default, downloaded once on first use
(about 310 MB). Its vectors are identical to Python's, so both can search one store. A store created before 1.2
keeps the model it was written with (bge-base) until you run `midas reindex`.

**Use one model per store.** Vectors of different models cannot be compared, so memories written with another
one do not show up in semantic recall; the server says so on stderr and in `stats`. Two cases to know:

- A store that holds only hashing vectors stays on hashing. To move it to the semantic model, run
  `midas reindex` from the Python package.
- Version 1.0.0 used bge-small for `MIDAS_MCP_EMBEDDER=local`. For a store written that way, set
  `MIDAS_MCP_EMBEDDER=BAAI/bge-small-en-v1.5` or reindex it.

## Tools

The 23 tools of the Python server, with the same names, arguments, defaults and annotations:

| | |
|---|---|
| Start and plan | `resume`, `build_context`, `memory_state`, `memory_diff`, `project_state` |
| Write | `capture`, `remember` (with `supersedes`), `remember_code`, `remember_commitment`, `close_loop` |
| Read and audit | `recall` (hybrid, `as_of`), `inspect_memory`, `open_loops`, `memory_conflicts`, `audit_use`, `memory_policy`, `stats` |
| Before acting | `check_memory_use`, `check_forbidden_action` |
| Forget | `forget`, `forget_matching` (dry run first), `forget_all`, `maintain` |

It also has the `memory_session` and `distill` prompts, and injects the same agent policy on connect.

## Settings

All are environment variables. A blank one counts as unset.

| Variable | Default | |
|---|---|---|
| `MIDAS_MCP_DB` | `~/.midas/memory.sqlite3` | SQLite file; `:memory:` keeps nothing after exit |
| `MIDAS_MCP_EMBEDDER` | `local` | `local`, `multilingual`, `hashing`, or a model id. Falls back to `hashing`, with a note on stderr, when the model cannot be loaded |
| `MIDAS_MCP_MODEL_THREADS` | `2` | CPU threads for the model |
| `MIDAS_MCP_CLIENT` | `agent` | client id stamped on what it writes |
| `MIDAS_MCP_ACTOR` | the client | overrides the actor |
| `MIDAS_MCP_NAMESPACE` | none | scope for reads and writes. `auto` confines the session to the current Git repository or folder |
| `MIDAS_MCP_MIN_IMPORTANCE` | `2` | what `capture` keeps, 1 to 5 |
| `MIDAS_MCP_SUPERSEDE` | `1` | `0` turns off automatic revision of outdated facts |
| `MIDAS_MCP_SUPERSEDE_CONVO` | `0` | `1` lets chat turns with an explicit cue revise earlier ones |
| `MIDAS_MCP_PINNED` | `2` | standing directives added to every `build_context` |
| `MIDAS_MCP_MAX_RECORDS` | no limit | forget the least valuable memories above this count |
| `MIDAS_MCP_TTL` | none | retention in days per kind, `chat=30,note=90` |
| `MIDAS_MCP_AUTO_MAINTAIN` | off | minutes between upkeep passes |

`MIDAS_MCP_KEY` (encryption) is not supported. If it is set, the server **refuses to start** rather than
write your memory in clear text.

## Sharing a store with the Python server

Both servers can use one file at the same time. They have the same schema, the same hash-chained audit log
(either verifies entries the other wrote) and the same rules for revising, deduplicating, guarding and
forgetting. `MIDAS_MCP_NAMESPACE=auto` gives a repository the same namespace in both. The test suite checks
this against the real Python package, including simultaneous writers.

## As a library

```ts
import { Memory, SQLiteStore } from "midas-memory-mcp";

const mem = new Memory({ store: new SQLiteStore("~/notes.sqlite3"), supersede: true });
await mem.remember("The API listens on port 8080", { kind: "fact" });
await mem.remember("The API now listens on port 9000", { kind: "fact" });
const [hit] = await mem.recall("API port"); // the current value, port 9000
```

`Memory` works in RAM unless you give it a store, and uses the hashing embedder unless you pass
`embedder: await LocalEmbedder.create()`.

## Not in this port

- Encryption at rest (`MIDAS_MCP_KEY`).
- The local NLI model that can check revisions and conflicts (`MIDAS_MCP_NLI`), and the reranker that the
  Python server adds to semantic recall. Ranking can therefore differ between the two.
- The HTTP transport and its token; this server speaks stdio only.
- The shared background worker: each client starts its own process, with its own copy of the model.
- Approximate search for very large stores (`MIDAS_MCP_ANN`). The whole store is also held in RAM.
- The `midas` command line (import, inspector, reindex, client set-up), prompt-capture hooks, update
  notices and the evaluations.

## Development

```bash
npm test                                          # builds, then runs the suite
MIDAS_TEST_PYTHON=/path/to/python npm test        # adds the tests against the Python package
```

MIT, like the rest of the repository. See also [PRIVACY.md](https://github.com/vornicx/Midas/blob/main/PRIVACY.md).
