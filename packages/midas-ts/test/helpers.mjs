import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

export const REPO = resolve(fileURLToPath(new URL("../../..", import.meta.url)));
export const BIN = fileURLToPath(new URL("../dist/bin/midas-mcp.js", import.meta.url));
export const DIST = new URL("../dist/index.js", import.meta.url).href;

/** A directory that lasts as long as the test. */
export function tempDir(t) {
  const dir = mkdtempSync(join(tmpdir(), "midas-ts-"));
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 5 }));
  return dir;
}

/** Start the real server over stdio with a throwaway HOME, so no test can reach the user's own memory. */
export async function startServer(t, { env = {}, home = tempDir(t), cwd = home } = {}) {
  const transport = new StdioClientTransport({
    command: process.execPath,
    args: [BIN],
    cwd,
    env: { PATH: process.env.PATH ?? "", HOME: home, USERPROFILE: home, MIDAS_MCP_EMBEDDER: "hashing", ...env },
    stderr: "pipe",
  });
  let stderr = "";
  transport.stderr.on("data", (chunk) => (stderr += chunk));
  const client = new Client({ name: "test", version: "1" });
  t.after(() => client.close());
  try {
    await client.connect(transport);
  } catch (err) {
    await new Promise((done) => setTimeout(done, 200));
    err.stderr = stderr;
    throw err;
  }
  const raw = (name, args) => client.callTool({ name, arguments: args });
  /** The tool's reply: parsed when it is JSON, thrown when it is an error. */
  const call = async (name, args = {}) => {
    const result = await raw(name, args);
    const text = result.content[0].text;
    if (result.isError) throw new Error(text);
    try {
      return JSON.parse(text);
    } catch {
      return text;
    }
  };
  return { client, call, raw, home, stderr: () => stderr };
}

/** Run a program to completion; rejects with its stderr when it fails. */
export function run(command, args, options = {}) {
  return new Promise((done, fail) => {
    const child = spawn(command, args, options);
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d));
    child.stderr.on("data", (d) => (err += d));
    child.on("error", fail);
    child.on("close", (code) => (code === 0 ? done(out) : fail(new Error(`${command} exited ${code}: ${err}`))));
    child.stdin.end(options.input ?? "");
  });
}

/** The interpreter for the cross-runtime tests, or null when they should be skipped. */
export const PYTHON = process.env.MIDAS_TEST_PYTHON || null;

export function python(t, code, { args = [], input, env = {} } = {}) {
  const home = tempDir(t);
  return run(PYTHON, ["-c", code, ...args], {
    cwd: home,
    input,
    env: {
      PATH: process.env.PATH ?? "",
      HOME: home,
      USERPROFILE: home,
      PYTHONPATH: REPO,
      PYTHONDONTWRITEBYTECODE: "1",
      PYTHONIOENCODING: "utf-8",
      ...env,
    },
  });
}

export const hasPythonModule = (name) => spawnSync(PYTHON, ["-c", `import ${name}`]).status === 0;
