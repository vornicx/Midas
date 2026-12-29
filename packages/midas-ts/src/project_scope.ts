/** Local repository identity shared across linked Git worktrees, a port of `midas/project_scope.py`. The
 * namespace string is identical to Python's for the same directory, so both servers see one project. */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { realpathSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";

export interface ProjectScope {
  namespace: string;
  name: string;
}

export function gitOutput(directory: string, ...args: string[]): string {
  // Git overrides inherited from the launcher must not select the repository.
  const env = { ...process.env };
  for (const key of ["GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"]) delete env[key];
  const result = spawnSync("git", args, {
    cwd: directory,
    env,
    encoding: "utf8",
    timeout: 2000,
    stdio: ["ignore", "pipe", "ignore"],
    windowsHide: true,
  });
  return result.status === 0 ? result.stdout.replace(/[\r\n]+$/, "") : "";
}

/** `Path.resolve()`: absolute with symlinks followed, also when the last parts do not exist. */
function realpath(path: string): string {
  const absolute = resolve(path);
  try {
    return realpathSync.native(absolute);
  } catch {
    const parent = dirname(absolute);
    return parent === absolute ? absolute : join(realpath(parent), basename(absolute));
  }
}

export function projectScope(directory: string): ProjectScope {
  const cwd = realpath(directory);
  const common =
    gitOutput(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir") ||
    gitOutput(cwd, "rev-parse", "--git-common-dir");
  const identity = common ? realpath(resolve(cwd, common)) : cwd;
  // Normal clones keep .git in the main worktree. External Git dirs can use another name.
  const name = common && basename(identity) === ".git" ? basename(dirname(identity)) : basename(identity);
  // os.path.normcase: a no-op except on Windows.
  const key = process.platform === "win32" ? identity.replaceAll("/", "\\").toLowerCase() : identity;
  const digest = createHash("sha256").update(key, "utf8").digest("hex").slice(0, 24);
  return { namespace: `${common ? "repo" : "folder"}:${digest}`, name: name || identity };
}
