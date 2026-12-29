"""The `midas` command — one entry point for setup, serving, updating, and inspecting.

    midas init       create shared memory + wire MCP clients (Claude, Codex, Grok Build…)
    midas serve      run the MCP server (stdio; or --http for an MCP URL all clients can share)
    midas status     show the store, version, and which clients are configured
    midas reindex    re-embed stored memories after changing the embedding model
    midas update     upgrade Midas to the latest version
    midas inspect    open the local Memory Inspector

**One memory, shared.** By default every client points at `~/.midas/memory.sqlite3`, so Claude Code,
Codex, Grok Build, and Cursor all use the SAME memory — autonomously, with no per-client paths to
keep in sync. `midas init` does the wiring for you.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from midas import client_config

DEFAULT_DB = str(Path.home() / ".midas" / "memory.sqlite3")

# What `midas init` writes into each client: just launch `midas-mcp`. No DB path needed — the server
# defaults to the shared store, so every client lands on the same memory automatically.
_STDIO_BLOCK = {"command": "midas-mcp", "env": {"MIDAS_MCP_EMBEDDER": "local"}}


def _store_path(db: str | None) -> str:
    """Absolute, because the path is also written into client configs that run from other folders."""
    path = db or os.getenv("MIDAS_MCP_DB") or DEFAULT_DB
    return path if path == ":memory:" else os.path.abspath(Path(path).expanduser())


def _claude_dir() -> Path | None:
    """`CLAUDE_CONFIG_DIR` relocates every Claude Code file, `.claude.json` included."""
    custom = os.getenv("CLAUDE_CONFIG_DIR")
    return Path(custom).expanduser() if custom else None


def _claude_config_path() -> Path:
    return (_claude_dir() or Path.home()) / ".claude.json"


def _claude_settings_path() -> Path:
    return (_claude_dir() or Path.home() / ".claude") / "settings.json"


def _codex_config_path() -> Path:
    return Path(os.getenv("CODEX_HOME") or Path.home() / ".codex").expanduser() / "config.toml"


def _ensure_store(db: str) -> None:
    p = Path(db)
    p.parent.mkdir(parents=True, exist_ok=True)
    from midas.sqlite_store import SQLiteStore

    SQLiteStore(str(p)).close()  # creates a valid, empty SQLite store if missing


def _claude_desktop_path() -> Path | None:
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
    if sys.platform.startswith("win"):
        ad = os.getenv("APPDATA")
        return Path(ad) / "Claude" / "claude_desktop_config.json" if ad else None
    return Path.home() / ".config/Claude/claude_desktop_config.json"


def _vscode_user_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Code/User"
    if sys.platform.startswith("win"):
        ad = os.getenv("APPDATA")
        return (Path(ad) if ad else Path.home() / "AppData/Roaming") / "Code" / "User"
    return Path.home() / ".config/Code/User"


def _zed_settings_path() -> Path:
    if sys.platform.startswith("win"):
        ad = os.getenv("APPDATA")
        return (Path(ad) if ad else Path.home() / "AppData/Roaming") / "Zed" / "settings.json"
    return Path.home() / ".config/zed/settings.json"


# Every JSON-configured client Midas can wire: (display name, client id, config path, JSON key holding
# the server map, block shape). Shapes differ per client — see _client_block.
def _json_clients() -> list[tuple[str, str, Path, str, str]]:
    out = [("Cursor", "cursor", Path.home() / ".cursor/mcp.json", "mcpServers", "std"),
           ("Windsurf", "windsurf", Path.home() / ".codeium/windsurf/mcp_config.json",
            "mcpServers", "std"),
           ("VS Code", "vscode", _vscode_user_dir() / "mcp.json", "servers", "vscode"),
           ("Gemini CLI", "gemini-cli", Path.home() / ".gemini/settings.json", "mcpServers", "std"),
           ("Cline", "cline", _vscode_user_dir() / "globalStorage/saoudrizwan.claude-dev/settings"
            / "cline_mcp_settings.json", "mcpServers", "std"),
           ("Zed", "zed", _zed_settings_path(), "context_servers", "zed")]
    cd = _claude_desktop_path()
    if cd:
        out.append(("Claude Desktop", "claude-desktop", cd, "mcpServers", "std"))
    return out


def _client_block(shape: str, env: dict) -> dict:
    """The `midas` server entry in the schema each client expects."""
    if shape == "vscode":   # VS Code mcp.json declares the transport type explicitly
        return {"type": "stdio", "command": "midas-mcp", "env": env}
    if shape == "zed":      # Zed's context_servers entries are flat command + args
        return {"source": "custom", "command": "midas-mcp", "args": [], "env": env}
    return {"command": "midas-mcp", "env": env}


# ---- init -------------------------------------------------------------------------------------

def _merge_mcp_json(path: Path, block: dict, *, dry: bool, key: str = "mcpServers",
                    explicit: tuple[str, ...] = (), force: bool = False) -> str:
    """Add or refresh the `midas` entry in a client's server map. What the user changed by hand in an
    existing entry (absolute command, model, store) stays, except settings in `explicit`, which were
    asked for in this run. `force` replaces the entry with the defaults."""
    try:
        config = client_config.load(path)[0] if path.exists() else {}
        existing = client_config.servers(config, key, path).get("midas")
        entry = block if force else _merged_entry(existing, block, explicit)
        if entry is None:
            return f"⚠  {path} has a custom `midas` entry — left as is (`--force` replaces it)"
        if entry == existing:
            return f"already configured → {path}"
        if dry:
            return f"would {'update' if existing else 'add'} → {path}"
        client_config.set_server(path, key, entry)
    except (client_config.ConfigError, OSError) as exc:
        return f"⚠  {exc} — add this by hand under \"{key}\": " + json.dumps({"midas": block})
    return f"{'updated' if existing else 'added'} → {path}"


def _merged_entry(existing: object, block: dict, explicit: tuple[str, ...]) -> dict | None:
    """`block` with the user's own changes on top. None when the entry is not one we launch (a URL,
    another shape): changing that is only right when asked with `--force`."""
    if existing is None:
        return block
    if not isinstance(existing, dict) or not isinstance(existing.get("command"), str) \
            or not isinstance(existing.get("env") or {}, dict):
        return None
    env = {**block["env"], **(existing.get("env") or {}), **{k: block["env"][k] for k in explicit}}
    return {**block, **existing, "env": env}


def _same_launch(a: dict, b: dict) -> bool:
    return all((a.get(k) or empty) == (b.get(k) or empty)
               for k, empty in (("command", ""), ("args", []), ("env", {})))


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a client's CLI. One that cannot start counts as failed, so the other clients still get
    configured. Windows needs the resolved path: npm installs these as `.cmd` files."""
    if os.name == "nt":
        cmd = [shutil.which(cmd[0]) or cmd[0], *cmd[1:]]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(cmd, 1, "", str(exc))


def _cli_add(cmd: list[str], *, dry: bool, force: bool = False,
             remove: list[str] | None = None) -> tuple[str, bool] | None:
    """Configure a client via its own CLI (Claude/Codex/Grok). None if that CLI isn't installed;
    otherwise (message, ok). With force, remove the existing `midas` entry first: these CLIs refuse to
    add a name twice."""
    if not shutil.which(cmd[0]):
        return None
    if dry:
        return ("would re-add via " if force else "would run: ") + " ".join(cmd), True
    if force and remove:
        _run(remove)  # best-effort; ignore if not present
    result = _run(cmd)
    if result.returncode == 0:
        return f"{'re-' if force else ''}configured via `{cmd[0]} mcp add`", True
    tail = (result.stderr or result.stdout or "").strip().splitlines()
    hint = "" if force else " (already added — re-run `midas init --force`)"
    return f"⚠  `{cmd[0]}` failed: {tail[-1][:78] if tail else 'error'}{hint}", False


def _cli_remove(exe: str, remove: list[str]) -> str | None:
    """Remove the midas entry via a client's CLI (for uninstall). None if the CLI isn't installed."""
    if not shutil.which(exe):
        return None
    return "removed" if _run(remove).returncode == 0 else "not configured"


def _cli_clients() -> list[tuple[str, str, Path, str, str, list[str], list[str]]]:
    """Clients configured through their own CLI, cleaner than editing their files:
    (name, client id, config path, key, env flag, add command, remove command)."""
    return [
        ("Claude Code", "claude-code", _claude_config_path(), "mcpServers", "-e",
         ["claude", "mcp", "add", "midas", "-s", "user"],
         ["claude", "mcp", "remove", "midas", "-s", "user"]),
        ("Codex", "codex", _codex_config_path(), "mcp_servers", "--env",
         ["codex", "mcp", "add", "midas"], ["codex", "mcp", "remove", "midas"]),
        ("Grok Build", "grok-build", Path.home() / ".grok/config.toml", "mcp_servers", "-e",
         ["grok", "mcp", "add", "--scope", "user", "midas"],
         ["grok", "mcp", "remove", "--scope", "user", "midas"]),
    ]


def _wire_cli(spec: tuple, env: dict, *, explicit: tuple[str, ...] = (), dry: bool = False,
              force: bool = False) -> tuple[str, bool, Path | None]:
    """Wire one of `_cli_clients`: (message, whether it changed, backup of the previous config)."""
    _name, _id, path, key, flag, add, remove = spec
    existing = _server_entry(path, key)
    block = _client_block("std", env)
    entry = block if force else _merged_entry(existing, block, explicit)
    if entry is None:
        return "⚠  has a custom `midas` entry — left as is (`--force` replaces it)", False, None
    if entry == existing or (existing and _same_launch(entry, existing)):
        return "already configured", False, None
    env_flags = [part for k, v in entry["env"].items() for part in (flag, f"{k}={v}")]
    command = [*add, *env_flags, "--", entry["command"], *entry.get("args", [])]
    backup = client_config.back_up(path) if existing and not dry else None
    msg, ok = _cli_add(command, dry=dry, force=force or bool(existing), remove=remove)
    return msg, ok and not dry, backup


def _unwire_cli(spec: tuple) -> str | None:
    """Remove Midas from one of `_cli_clients`. None if there is nothing to say about it."""
    _name, _id, path, key, _flag, add, remove = spec
    outcome = _cli_remove(add[0], remove)
    if outcome != "removed" and _server_entry(path, key):
        return f"⚠  still configured in {path} — `{add[0]}` could not remove it, delete `midas` by hand"
    return outcome


def _unwire_json(path: Path, key: str) -> str | None:
    if not path.exists():
        return None
    try:
        if "midas" not in client_config.servers(client_config.load(path)[0], key, path):
            return None
        client_config.set_server(path, key, None)
        return "removed"
    except (client_config.ConfigError, OSError) as exc:
        return f"⚠  left as-is ({exc})"


def _receipt(db: str, *, scope_mode: str, namespace: str | None, clients: list[dict],
             embedder: str, warnings: list[str] | None = None) -> dict:
    """The machine-readable client-wiring receipt: a compact, pasteable proof of what is wired where —
    config paths, server command, scope, and policy — with NO memory contents (a stable audit boundary
    that agents/support can consume without scraping terminal prose)."""
    from datetime import datetime, timezone

    from midas import __version__
    from midas.policy import MemoryPolicy, env_int

    pol = MemoryPolicy(min_importance=env_int("MIDAS_MCP_MIN_IMPORTANCE", 2))
    return {
        "midas_version": __version__,
        "receipt_kind": "client_wiring",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "memory_db": db,
        "scope_mode": scope_mode,
        "namespace": namespace,
        "server_command": "midas-mcp",
        "embedder": embedder,
        "policy": {
            "recall_first": True,
            "capture_enabled": True,
            "min_importance": pol.min_importance,
            "dedup_threshold": pol.dedup_threshold,
            "external_or_destructive_actions_require_check_memory_use": True,
        },
        "clients": clients,
        "warnings": warnings or [],
    }


def cmd_init(args: argparse.Namespace) -> int:
    db = _store_path(args.db)
    as_json = getattr(args, "json", False)
    dry = args.dry_run
    if db == ":memory:":
        print("`midas init` needs a file: an in-memory store is private to each client and lost on exit.",
              file=sys.stderr)
        return 1
    if not dry:
        _ensure_store(db)
    if not as_json:
        _greet()
    scoped = getattr(args, "project_scoped", False)
    force = getattr(args, "force", False)
    embedder = getattr(args, "embedder", None)
    custom_db = db if args.db or os.getenv("MIDAS_MCP_DB") else None
    # Settings asked for in this run win over an existing entry; the rest of that entry is kept.
    explicit = tuple(name for name, asked in (
        ("MIDAS_MCP_EMBEDDER", embedder), ("MIDAS_MCP_NAMESPACE", scoped), ("MIDAS_MCP_DB", custom_db),
    ) if asked)

    def env_for(client_id: str) -> dict:
        e = {"MIDAS_MCP_EMBEDDER": embedder or "local", "MIDAS_MCP_CLIENT": client_id}
        if scoped:
            e["MIDAS_MCP_NAMESPACE"] = "auto"   # each project gets its own partition
        if custom_db:
            e["MIDAS_MCP_DB"] = custom_db
        return e

    results: list[tuple[str, str]] = []
    receipt_clients: list[dict] = []

    def record(name: str, path: Path, key: str, msg: str, *, detected: bool, changed: bool = False,
               wired: bool | None = None, backup: str | None = None) -> None:
        """`wired` is read back from the config, unless the client's own CLI reported success."""
        entry = _midas_server_entry(path, key)
        receipt_clients.append({
            "client": name, "config_path": str(path), "detected": detected,
            "wired": bool(entry) if wired is None else wired, "changed": changed,
            "backup_path": backup, "reason": None if changed or msg.startswith("already") else msg})

    for spec in _cli_clients():
        name, client_id, cfg_path, key, _flag, add, _remove = spec
        if not shutil.which(add[0]):
            record(name, cfg_path, key, f"`{add[0]}` CLI not found", detected=False)
            continue
        msg, changed, backup = _wire_cli(spec, env_for(client_id), explicit=explicit, dry=dry, force=force)
        results.append((name, msg))
        record(name, cfg_path, key, msg, detected=True, changed=changed, wired=True if changed else None,
               backup=str(backup) if backup else None)

    if getattr(args, "claude_hook", False):
        from midas.hooks import install_claude_hook

        msg = install_claude_hook(_claude_settings_path(), dry=dry, db=custom_db, scoped=scoped)
        results.append(("Claude Code hook", msg))

    if getattr(args, "guard", None):
        from midas.hooks import GUARDED, guard_clients_here, guard_path, install_guard

        guarded = ["claude-code", *guard_clients_here()]
        for client in guarded:
            try:
                msg = install_guard(guard_path(client), client, strict=args.guard == "strict", dry=dry, db=custom_db, scoped=scoped)
            except OSError as exc:
                msg = f"⚠  left as-is ({exc})"
            results.append((f"{GUARDED[client]} guard", msg))

    if getattr(args, "codex_hook", False):
        from midas.hooks import install_codex_hook

        results.append(("Codex hook", install_codex_hook(dry=dry, db=custom_db, scoped=scoped)))

    if getattr(args, "cursor_hook", False):
        from midas.hooks import install_cursor_hook

        results.append(("Cursor hook", install_cursor_hook(dry=dry, db=custom_db, scoped=scoped)))

    # Clients configured by a JSON file (only the ones already present, unless --all):
    for name, client_id, path, key, shape in _json_clients():
        if not (path.exists() or args.all):
            record(name, path, key, "config not found (skipped — use --all to configure anyway)",
                   detected=False)
            continue
        existed = path.exists()
        before = set(path.parent.glob(f"{path.name}.midas-bak*"))
        msg = _merge_mcp_json(path, _client_block(shape, env_for(client_id)), dry=dry, key=key,
                              explicit=explicit, force=force)
        results.append((name, msg))
        backup = next(iter(set(path.parent.glob(f"{path.name}.midas-bak*")) - before), None)
        record(name, path, key, msg, detected=existed, changed=msg.startswith(("added", "updated")),
               backup=str(backup) if backup else None)

    warnings = [f"{name}: {msg}" for name, msg in results if msg.startswith("⚠")]
    if as_json:  # machine-readable receipt only — pipeable, and the human UX stays clean without it
        receipt = _receipt(db, scope_mode="project-scoped" if scoped else "shared",
                           namespace="auto" if scoped else None, clients=receipt_clients,
                           embedder=embedder or "local", warnings=warnings)
        receipt["dry_run"] = dry
        print(json.dumps(receipt, indent=2))
        return 0

    print(f"✓ shared memory: {db}")
    print("  mode: per-project — memory auto-separates by project (git repo / cwd).\n" if scoped
          else "  all clients below point here → they share one memory, autonomously.\n")
    for name, msg in results:
        print(f"  • {name}: {msg}")
    if not results:
        print("  (no known MCP clients detected — see the manual line below)")
    print("\nAny other client → point it at command `midas-mcp` (no env required).")
    split = _split_settings(db)
    if split and not dry:
        print("\n⚠  " + "\n⚠  ".join(split))
    if getattr(args, "guard", None) and not getattr(args, "claude_hook", False):
        print("\nThe guard follows the rules you save. To have it remember what you type in Claude Code too "
              '("never use npm"), add --claude-hook.')
    if getattr(args, "guard", None) and "codex" in guarded:
        print("\nCodex does not run a new hook until you trust it: start it and review the hook when it asks (or use /hooks).")
    if not dry:
        print("Restart your clients to apply. Verify with `midas status`.")
    return 0


# ---- serve ------------------------------------------------------------------------------------

def cmd_serve(args: argparse.Namespace) -> int:
    if args.db:
        os.environ["MIDAS_MCP_DB"] = args.db if args.db == ":memory:" else _store_path(args.db)
    if getattr(args, "token", None):
        os.environ["MIDAS_MCP_TOKEN"] = args.token
    if args.http:
        from midas.mcp_server import run_server

        run_server("http", host=args.host, port=args.port)
    else:
        from midas_mcp import main as relay

        relay()
    return 0


# ---- status -----------------------------------------------------------------------------------

def _server_entry(path: Path, key: str) -> dict | None:
    """The raw `midas` entry of a client config (JSON server map / Codex TOML), or None."""
    try:
        if path.suffix == ".toml":
            import tomllib

            config = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        else:
            config = client_config.load(path)[0] if path.exists() else {}
        entry = client_config.servers(config, key, path).get("midas")
    except (OSError, ValueError):
        return None
    return entry if isinstance(entry, dict) else None


def _wired_env(db: str) -> list[tuple[str, dict]]:
    """(client, MIDAS_* env) of every wired client that uses the store `db`."""
    found = []
    for name, path, key in _client_paths():
        entry = _midas_server_entry(path, key)
        if entry and _store_path(entry["env"].get("MIDAS_MCP_DB") or DEFAULT_DB) == db:
            found.append((name, entry["env"]))
    return found


def _embedder_choice(db: str) -> str:
    """The embedder this store's clients use. A terminal rarely has their environment, and vectors from
    another model would be invisible to them."""
    if choice := os.getenv("MIDAS_MCP_EMBEDDER"):
        return choice
    used = {env.get("MIDAS_MCP_EMBEDDER") or "local" for _, env in _wired_env(db)}
    return used.pop() if len(used) == 1 else "local"


def _split_settings(db: str) -> list[str]:
    """Differences between wired clients that split one memory into parts they cannot share."""
    stores = {name: _store_path(entry["env"].get("MIDAS_MCP_DB") or DEFAULT_DB)
              for name, path, key in _client_paths() if (entry := _midas_server_entry(path, key))}
    models = {name: env.get("MIDAS_MCP_EMBEDDER") or "local" for name, env in _wired_env(db)}
    return [f"clients use different {what}: " + ", ".join(f"{k} → {v}" for k, v in found.items())
            for what, found in (("stores", stores), ("embedding models on one store", models))
            if len(set(found.values())) > 1]


def _stored_widths(db: str) -> set[int]:
    from midas.sqlite_store import SQLiteStore

    if not Path(db).exists():
        return set()
    with SQLiteStore(db) as store:
        return store.embedding_dimensions()


def _load_embedder(db: str, *, current: bool = False):
    """The clients' embedder, saying so first when that means a long download. A store keeps the model it
    was written with, unless `current` asks for today's."""
    from midas.embeddings import describe_embedder, mcp_embeddings

    choice, widths = _embedder_choice(db), set() if current else _stored_widths(db)
    try:
        if not describe_embedder(choice, widths)["ready"]:
            print(f"Downloading the embedding model for `{choice}` (once, a few hundred MB)…",
                  file=sys.stderr, flush=True)
    except ImportError:
        pass  # mcp_embeddings reports the fallback
    os.environ["MIDAS_MCP_EMBEDDER"] = choice
    return mcp_embeddings(with_reranker=False, widths=widths)[0]


def _check_dimensions(store, embedder) -> None:
    if (stored := store.embedding_dimensions()) and embedder.dim not in stored:
        raise ValueError(f"This store holds {'/'.join(map(str, sorted(stored)))}-dimension vectors and the "
                         f"current embedder makes {embedder.dim}. Set MIDAS_MCP_EMBEDDER to the embedder "
                         "its MCP clients use, or run `midas reindex` to convert the store.")


def _midas_server_entry(path: Path, key: str = "mcpServers") -> dict | None:
    """The `midas` server entry of a client config, so the receipt can state which command + MIDAS_*
    env — i.e. which memory and scope — that client actually got. Only MIDAS_* env keys are surfaced
    (the audit boundary excludes anything else a user added)."""
    entry = _server_entry(path, key)
    if entry is None:
        return None
    env = entry.get("env")
    env = {k: v for k, v in env.items() if str(k).startswith("MIDAS_")} if isinstance(env, dict) else {}
    return {"command": entry.get("command"), "env": env}


def _derive_scope(ns_values: set) -> tuple[str, str | None, list[str]]:
    """Map the namespaces found across wired clients onto the receipt's scope_mode."""
    if not ns_values or ns_values == {None}:
        return "shared", None, []
    if ns_values == {"auto"}:
        return "project-scoped", "auto", []
    if len(ns_values) == 1:
        return "manual-namespace", next(iter(ns_values)), []
    return "mixed", None, ["clients are wired with different namespaces: "
                           + ", ".join(sorted(str(v) for v in ns_values))]


def cmd_status(args: argparse.Namespace) -> int:
    from midas import __version__
    from midas_mcp.updates import check_updates, update_notice

    update = check_updates()
    db = _store_path(args.db)
    store_info: dict = {"exists": Path(db).exists()}
    if store_info["exists"]:
        from midas.sqlite_store import SQLiteStore

        store = SQLiteStore(db)
        try:
            records = live = 0
            for record in store.iter_records(embeddings=False):
                records += 1
                live += record.superseded_by is None
            store_info.update(records=records, live=live, size_kb=Path(db).stat().st_size // 1024)
        finally:
            store.close()

    clients: list[dict] = []
    ns_values: set = set()
    for name, p, key in _client_paths():
        entry = _midas_server_entry(p, key)
        wired = entry is not None
        env = entry["env"] if entry else {}
        if entry:
            ns_values.add(env.get("MIDAS_MCP_NAMESPACE"))
        clients.append({"client": name, "config_path": str(p), "detected": p.exists(),
                        "wired": wired, "server_command": entry["command"] if entry else None,
                        "client_id": env.get("MIDAS_MCP_CLIENT"),
                        "namespace": env.get("MIDAS_MCP_NAMESPACE"),
                        "reason": None if p.exists() else "config not found"})

    if getattr(args, "json", False):  # machine-readable receipt only (see issue #15)
        scope_mode, namespace, warnings = _derive_scope(ns_values)
        warnings += _split_settings(db)
        if not store_info["exists"]:
            warnings.append("memory store not created yet — run `midas init`")
        receipt = _receipt(db, scope_mode=scope_mode, namespace=namespace,
                           clients=clients, embedder=_embedder_choice(db), warnings=warnings)
        receipt["store"] = store_info
        receipt["update"] = update
        print(json.dumps(receipt, indent=2))
        return 0

    print(f"Midas {__version__}")
    if notice := update_notice(update):
        print(notice)
    print(f"memory: {db}")
    if store_info["exists"]:
        print(f"  {store_info['records']} records ({store_info['live']} live)"
              f" · {store_info['size_kb']} KB")
    else:
        print("  (not created yet — run `midas init`)")

    print("clients:")
    for c in clients:
        flag = "✓" if c["wired"] else "·"
        note = "" if c["detected"] else "  (not found)"
        print(f"  {flag} {c['client']}{note}")
    for note in _split_settings(db):
        print(f"⚠  {note}")
    return 0


# ---- update -----------------------------------------------------------------------------------

def _uv() -> list[str]:
    """The uv on PATH, or the one Midas's installers for Windows and macOS leave for updates."""
    if shutil.which("uv"):
        return ["uv"]
    ours = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local") / "Programs/Midas/uv.exe" \
        if os.name == "nt" else Path.home() / ".midas/bin/uv"
    return [str(ours), "--system-certs"] if ours.is_file() else ["uv"]  # some companies have their own certificates


def _update_command(*, pip: bool = False) -> list[str]:
    import importlib.util

    prefix = Path(sys.prefix)
    if not pip:
        if (prefix / "uv-receipt.toml").is_file():
            return [*_uv(), "tool", "upgrade", prefix.name]
        if (prefix / "pipx_metadata.json").is_file():
            return ["pipx", "upgrade", prefix.name]
        if importlib.util.find_spec("pip") is None and shutil.which("uv"):
            return ["uv", "pip", "install", "--python", sys.executable, "--upgrade", "midas-memory"]
    return [sys.executable, "-m", "pip", "install", "--upgrade", "midas-memory"]


def cmd_update(args: argparse.Namespace) -> int:
    from midas_mcp.updates import check_updates, update_notice

    if getattr(args, "check", False):
        update = check_updates(force=True)
        if notice := update_notice(update):
            print(notice)
        elif update["status"] == "current":
            print(f"Midas {update['installed']} is up to date. Latest on PyPI: {update['latest']}.")
        else:
            print("Could not check for updates on PyPI.", file=sys.stderr)
            return 1
        return 0

    cmd = _update_command(pip=args.pip)
    print("Updating Midas:  " + " ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    try:
        rc = subprocess.run(cmd).returncode
    except OSError as exc:
        print(f"Could not run the Midas installer: {exc}", file=sys.stderr)
        return 1
    if rc == 0:
        print("Agents that are open keep working with the previous version. Close and reopen them, one by "
              "one if you like, to use the new one.")
    return rc


# ---- inspect ----------------------------------------------------------------------------------

def cmd_inspect(args: argparse.Namespace) -> int:
    from midas import inspector

    db = _store_path(args.db)
    if not Path(db).exists():
        print(f"no store at {db} — run `midas init`", file=sys.stderr)
        return 1
    if args.embedder:
        os.environ["MIDAS_MCP_EMBEDDER"] = args.embedder
    return inspector.serve(db, host=args.host, port=args.port, embedder=_load_embedder(db),
                           open_browser=not args.no_browser)


def _greet() -> None:
    """The hands of Midas, for a person at a terminal that has room for them."""
    if sys.stdout is None or not sys.stdout.isatty() or os.getenv("TERM") == "dumb" or shutil.get_terminal_size().columns < 80:
        return
    picture = (Path(__file__).parent / "web/hands.txt").read_text(encoding="utf-8")
    # The console of Windows only understands colours inside Windows Terminal.
    colours = not os.getenv("NO_COLOR") and (os.name != "nt" or bool(os.getenv("WT_SESSION")))
    print("\n" + picture.replace("<", "\x1b[38;5;214m" if colours else "").replace(">", "\x1b[0m" if colours else ""))


def cmd_app(args: argparse.Namespace) -> int:
    from midas.app import open_app

    if args.icon:
        from midas import shortcut

        shortcut.install()
        print(f"The Midas icon is in {shortcut.place()}")
        return 0

    db = _store_path(args.db)
    if db == ":memory:":
        print("the app needs a store in a file", file=sys.stderr)
        return 1
    _greet()
    return open_app(db, browser=args.browser)


# ---- shared client detection ------------------------------------------------------------------

def _client_paths() -> list[tuple[str, Path, str]]:
    """Every client Midas knows how to check: (name, config path, JSON/TOML key of the server map)."""
    paths = [("Claude Code", _claude_config_path(), "mcpServers"),
             ("Codex", _codex_config_path(), "mcp_servers"),
             ("Grok Build", Path.home() / ".grok/config.toml", "mcp_servers")]
    paths += [(name, p, key) for name, _cid, p, key, _shape in _json_clients()]
    return paths


def _wired_clients() -> list[str]:
    return [name for name, p, key in _client_paths() if _midas_server_entry(p, key)]


# ---- doctor -----------------------------------------------------------------------------------

def cmd_doctor(args: argparse.Namespace) -> int:
    from midas import __version__
    from midas_mcp.updates import check_updates, update_notice

    update = check_updates()
    checks: list[dict] = []
    stored: set[int] = set()
    notes: list[str] = []  # worth knowing, nothing wrong

    def check(good: bool, label: str, hint: str = "") -> None:
        checks.append({"ok": good, "check": label, "hint": hint if (hint and not good) else None})

    check(shutil.which("midas-mcp") is not None, "midas-mcp on PATH",
          "reinstall, or use the absolute path from `which midas-mcp` in your client config")

    db = _store_path(args.db)
    if Path(db).exists():
        from midas.sqlite_store import SQLiteStore
        try:
            store = SQLiteStore(db)
            check(True, f"store: {db}  ({store.count()} records, schema v{store.schema_version()})")
            chain = store.verify_audit_log()
            check(chain["ok"], f"audit chain ({chain['entries']} entries)",
                  f"broken at seq {chain['first_invalid_seq']} — see `midas audit`")
            stored = store.embedding_dimensions()
            store.close()
        except Exception as exc:
            check(False, f"store: {db}", f"cannot open: {exc}")
    else:
        check(False, f"store: {db}", "not created — run `midas init`")

    choice = _embedder_choice(db)
    try:
        from midas.embeddings import describe_embedder, model_for

        embedder = describe_embedder(choice, stored)
        check(True, f"embedder `{choice}`: " + ("model downloaded" if embedder["ready"] else
              "model not downloaded yet (happens on first use, needs network)"))
        others = stored - {embedder["dim"]} if embedder["dim"] else set()
        check(not others, "stored vectors match the embedder",
              f"{'/'.join(map(str, sorted(others)))}-dimension vectors from another model are invisible to "
              "semantic recall — run `midas reindex`")
        if embedder["model"] != model_for(choice):
            notes.append(f"this store still uses {embedder['model']}. The current default finds more, above all "
                         "outside English: run `midas reindex`, then restart your clients")
    except ImportError:
        check(False, "local embedder (fastembed)",
              'install `uv tool install "midas-memory[mcp,local]"` — Midas falls back to hashing meanwhile')

    try:
        import mcp  # noqa: F401
        check(True, "MCP server available (the `mcp` extra)")
    except Exception:
        check(False, "MCP server (the `mcp` extra)",
              'SDK is installed but the MCP server is not — `pip install "midas-memory[mcp]"` to expose it')

    wired = _wired_clients()
    from midas.hooks import GUARDED, guard_installed, guard_path

    if guarded := [name for client, name in GUARDED.items() if guard_installed(guard_path(client), client)]:
        check(shutil.which("midas-mcp") is not None, f"command guard active in {', '.join(guarded)}",
              "the hook cannot find `midas-mcp`, so commands run unchecked")
    check(bool(wired), f"clients wired: {', '.join(wired) if wired else 'none'}", "run `midas init`")
    for note in _split_settings(db):
        check(False, "clients share one memory", note)
    ok = all(c["ok"] for c in checks)

    if getattr(args, "json", False):  # same audit boundary as the wiring receipt: no memory contents
        from datetime import datetime, timezone

        print(json.dumps({
            "midas_version": __version__,
            "receipt_kind": "doctor",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            "python": sys.version.split()[0],
            "memory_db": db,
            "ok": ok,
            "update": update,
            "checks": checks,
            "notes": notes,
            "clients_wired": wired,
        }, indent=2))
        return 0 if ok else 1

    print(f"Midas {__version__}  ·  Python {sys.version.split()[0]}\n")
    if notice := update_notice(update):
        print(notice)
    for c in checks:
        print(f"  {'✓' if c['ok'] else '⚠'}  {c['check']}" + (f"  — {c['hint']}" if c["hint"] else ""))
    for note in notes:
        print(f"  ·  {note}")
    print("\n" + ("Everything looks good." if ok else "Some checks need attention (see ⚠ above)."))
    return 0 if ok else 1


# ---- hook (legacy Claude Code SessionEnd capture) -------------------------------------------------

def cmd_hook(args: argparse.Namespace) -> int:
    """Entry point of the SessionEnd hook older versions installed (`midas init --claude-hook` now
    captures each prompt as it is sent, through `midas-mcp --capture-prompt`): read the hook payload from stdin, offer the
    session's user turns to memory (the capture policy decides what's kept). ALWAYS exits 0 — a
    memory hook must never break the user's session."""
    from midas.hooks import capture_session

    if args.action != "capture-session":
        print(f"unknown hook action '{args.action}'", file=sys.stderr)
        return 0
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        payload = {}
    result = capture_session(payload, db=args.db)
    print(json.dumps(result), file=sys.stderr)  # visible in hook logs, invisible to the agent
    return 0


# ---- audit ------------------------------------------------------------------------------------

def cmd_audit(args: argparse.Namespace) -> int:
    """Show / verify the tamper-evident mutation log: every put/delete/clear, hash-chained. Editing,
    removing, or reordering any past entry breaks every hash after it — `--verify` (the default check)
    walks the whole chain. Entries carry hashes only, never memory content."""
    from midas.sqlite_store import SQLiteStore

    db = _store_path(args.db)
    if not Path(db).exists():
        print(f"no store at {db} — run `midas init`", file=sys.stderr)
        return 1
    store = SQLiteStore(db)
    result = store.verify_audit_log()
    entries = store.audit_log(limit=int(args.limit) if args.limit else 10)

    if getattr(args, "json", False):
        from datetime import datetime, timezone

        from midas import __version__

        print(json.dumps({
            "midas_version": __version__,
            "receipt_kind": "audit_chain",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            "memory_db": db,
            "ok": result["ok"],
            "entries": result["entries"],
            "first_invalid_seq": result["first_invalid_seq"],
            "tail": entries,
        }, indent=2))
        return 0 if result["ok"] else 1

    state = "intact" if result["ok"] else f"BROKEN at seq {result['first_invalid_seq']}"
    print(f"audit chain: {state} · {result['entries']} entries · {db}")
    if entries:
        from datetime import datetime

        print(f"\nlast {len(entries)}:")
        for e in entries:
            when = datetime.fromtimestamp(e["at"]).strftime("%Y-%m-%d %H:%M:%S")
            print(f"  #{e['seq']:<6} {when}  {e['op']:<7} {e['record_id'][:8]:<9} "
                  f"sha:{e['content_sha'][:12]}…")
    if not result["ok"]:
        print("\n⚠  the log was modified after the fact — treat this store's history as untrusted.")
    return 0 if result["ok"] else 1


# ---- export / import --------------------------------------------------------------------------

def _rec_to_dict(r) -> dict:
    emb = r.embedding
    if emb is not None and not isinstance(emb, list):
        emb = [float(x) for x in emb]  # numpy -> JSON-able list
    return {"id": r.id, "content": r.content, "kind": r.kind, "importance": r.importance,
            "source": r.source, "provenance": r.provenance, "actor": r.actor,
            "metadata": r.metadata or {}, "created_at": r.created_at, "updated_at": r.updated_at,
            "superseded_by": r.superseded_by, "embedding": emb}


def cmd_export(args: argparse.Namespace) -> int:
    from midas.sqlite_store import SQLiteStore

    db = _store_path(args.db)
    if not Path(db).exists():
        print(f"no store at {db}", file=sys.stderr)
        return 1
    with SQLiteStore(db) as store:
        recs = store.all()
    text = json.dumps({"midas_export": 1, "count": len(recs),
                       "records": [_rec_to_dict(r) for r in recs]}, indent=2)
    if args.out and args.out != "-":
        client_config.write(Path(args.out).expanduser(), text + "\n")
        print(f"exported {len(recs)} records → {args.out}")
    else:
        sys.stdout.write(text + "\n")
    return 0


def _import_rules(args: argparse.Namespace, source: str) -> int:
    """Import rules-style files (CLAUDE.md / .cursorrules / generic JSONL) as first-class memories —
    the migration on-ramp from file-based agent memory. Idempotent: re-running skips records whose
    content is already present, and `--confirmed` vouches for the ones already there."""
    from midas import Memory
    from midas.importers import load_file
    from midas.project_scope import project_scope
    from midas.sqlite_store import SQLiteStore

    path = Path(args.file).expanduser()
    confirmed = getattr(args, "confirmed", False)
    try:
        dicts, notes = load_file(path, source, project=getattr(args, "project", None) or None,
                                 confirmed=confirmed)
        namespace = None
        if into := getattr(args, "into", None):
            if not Path(into).expanduser().is_dir():
                raise ValueError(f"Project directory does not exist: {into}")
            scope = project_scope(Path(into).expanduser())
            namespace = scope.namespace
            for d in dicts:
                d["metadata"].update(namespace=namespace, project_scope_name=scope.name)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    for note in notes:
        print(f"  {note}", file=sys.stderr)
    if not dicts:
        print(f"nothing importable found in {path}", file=sys.stderr)
        return 1

    def key(content: str) -> str:
        return " ".join(content.split()).lower()

    db = _store_path(args.db)
    with SQLiteStore(db) as store:
        existing = {key(r.content): r for r in store.iter_records(embeddings=False)
                    if r.metadata.get("namespace") == namespace and r.superseded_by is None}
        fresh = {}
        vouched = 0
        for d in dicts:
            known = existing.get(key(d["content"]))
            if known is None:
                fresh.setdefault(key(d["content"]), d)
            elif confirmed and known.provenance != "user_confirmation" and (record := store.get(known.id)):
                record.provenance = "user_confirmation"
                store.put(record)
                vouched += 1
        if fresh:
            embedder = _load_embedder(db)
            try:
                _check_dimensions(store, embedder)
            except ValueError as exc:
                print(exc, file=sys.stderr)
                return 1
            Memory(store=store, embedder=embedder).remember_many(
                sorted(fresh.values(), key=lambda d: d.get("created_at") or 0))
    skipped = len(dicts) - len(fresh) - vouched
    note = f"  ({skipped} already present, skipped)" if skipped else ""
    print(f"imported {len(fresh)} memories from {path} into {db}{note}")
    if vouched:
        print(f"  marked {vouched} already imported memories as user-confirmed")
    if source in ("claude-md", "cursorrules") and not confirmed:
        print("  provenance=observation — imported rules inform recall/planning but cannot authorize "
              "guarded actions (re-run with --confirmed to vouch for them).")
    if namespace is None and any(env.get("MIDAS_MCP_NAMESPACE") == "auto" for _, env in _wired_env(db)):
        print("  your clients keep one memory per project and will not see these: re-run with "
              "--into <project directory> for each project that needs them.")
    return 0


def _import_native(args: argparse.Namespace, source: str) -> int:
    from dataclasses import asdict
    import hashlib

    from midas.native_import import content_key, load_native
    from midas.project_scope import project_scope

    apply = getattr(args, "apply", False)
    requested = set(getattr(args, "select", None) or [])
    if apply and not requested:
        print("Select the memories to import with --select after reviewing the preview.", file=sys.stderr)
        return 1
    if getattr(args, "confirmed", False) or getattr(args, "overwrite", False):
        print("Native memories are imported as observations, with existing records preserved.",
              file=sys.stderr)
        return 1
    try:
        directory = Path(getattr(args, "into", None) or Path.cwd()).expanduser()
        if not directory.is_dir():
            raise ValueError(f"Project directory does not exist: {directory}")
        scope = project_scope(directory)
        items = load_native(Path(args.file).expanduser(), source)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not items:
        print("No importable native memories found.", file=sys.stderr)
        return 1
    unknown = requested - {item.selection for item in items}
    if unknown:
        print(f"Unknown or changed selection: {', '.join(sorted(unknown))}. Run the preview again.",
              file=sys.stderr)
        return 1
    selected = [item for item in items if not requested or item.selection in requested]
    if not apply:
        if getattr(args, "json", False):
            print(json.dumps({
                "namespace": scope.namespace, "project": scope.name, "items": [asdict(i) for i in selected],
            }, indent=2))
        else:
            print(f"Preview for {scope.name} ({scope.namespace})")
            for item in selected:
                where = f"{item.file}:{item.line}"
                if item.group or item.origin_scope:
                    where += f" ({' · '.join(x for x in (item.group, item.origin_scope) if x)})"
                print(f"{item.selection}  {item.kind}  {json.dumps(where, ensure_ascii=False)}")
                # Escape terminal control characters from generated files in the review surface.
                print("  " + json.dumps(item.content, ensure_ascii=False))
        return 0

    from midas.index import scan_records
    from midas.sqlite_store import SQLiteStore
    from midas.types import MemoryRecord

    db = _store_path(args.db)
    source_client = "claude-code" if source == "claude-memory" else "codex"
    added = skipped = 0
    store = SQLiteStore(db)
    try:
        existing = {content_key(r.content) for r in scan_records(store)
                    if r.metadata.get("namespace") == scope.namespace}
        candidates = []
        for item in selected:
            key = content_key(item.content)
            if key in existing:
                skipped += 1
            else:
                existing.add(key)
                candidates.append((item, key))
        if candidates:
            embedder = _load_embedder(db)
            _check_dimensions(store, embedder)
            for offset in range(0, len(candidates), 32):
                batch = candidates[offset:offset + 32]
                vectors = embedder.embed_many([item.content for item, _ in batch])
                for (item, key), vector in zip(batch, vectors, strict=True):
                    identity = f"{scope.namespace}\0{key}".encode("utf-8", "surrogatepass")
                    record = MemoryRecord(
                        id=hashlib.sha256(identity).hexdigest(),
                        content=item.content, kind=item.kind, importance=3,
                        provenance="observation", actor=source_client,
                        source=f"import:{source_client}:{item.file}:{item.line}",
                        metadata={
                            "namespace": scope.namespace, "project_scope_name": scope.name,
                            "imported_from": item.file, "imported_line": item.line,
                            "native_group": item.group, "native_section": item.section,
                            "native_scope": item.origin_scope,
                        },
                        created_at=item.modified, updated_at=item.modified, embedding=vector,
                    )
                    if store.put_if_absent(record):
                        added += 1
                    else:
                        skipped += 1
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        store.close()
    if getattr(args, "json", False):
        print(json.dumps({"namespace": scope.namespace, "imported": added, "skipped": skipped}))
    else:
        print(f"Imported {added} native memories into {scope.name} ({skipped} already present).")
    return 0


def _embed_again(store, embedder, stale: list[tuple[str, str]], progress) -> int:
    done = 0
    for offset in range(0, len(stale), 32):
        batch = stale[offset:offset + 32]
        vectors = embedder.embed_many([content for _, content in batch])
        done += store.set_embeddings([(i, content, vector)
                                      for (i, content), vector in zip(batch, vectors, strict=True)])
        progress(offset + len(batch), len(stale))
    return done


def cmd_reindex(args: argparse.Namespace) -> int:
    """Re-embed stored memories with the embedder the clients use. Vectors from different models cannot
    be compared, so after changing model the old records stop appearing in semantic recall."""
    from midas.sqlite_store import SQLiteStore

    db = _store_path(args.db)
    if not Path(db).exists():
        print(f"no store at {db}", file=sys.stderr)
        return 1
    if args.embedder:
        os.environ["MIDAS_MCP_EMBEDDER"] = args.embedder
    choice = _embedder_choice(db)
    with SQLiteStore(db) as store:
        records = [(r.id, r.content, 0 if r.embedding is None else len(r.embedding))
                   for r in store.iter_records()]
        embedder = _load_embedder(db, current=True)
        if choice.lower() != "hashing" and type(embedder).__name__ == "HashingEmbedder":
            print(f"The `{choice}` model could not be loaded, so nothing was changed. "
                  "Use `--embedder hashing` for word-based vectors.", file=sys.stderr)
            return 1
        stale = [(i, content) for i, content, dim in records if args.all or dim != embedder.dim]
        if args.dry_run or not stale:
            print(f"{len(stale)} of {len(records)} memories need new vectors for `{choice}` "
                  f"({embedder.dim} dimensions).")
            return 0

        def show(at: int, total: int) -> None:
            if sys.stderr.isatty():
                print(f"\r{at}/{total}", end="", file=sys.stderr, flush=True)

        done = _embed_again(store, embedder, stale, show)
    print(f"re-embedded {done} of {len(records)} memories with `{choice}` ({embedder.dim} dimensions).")
    if _wired_env(db):
        print("Restart your MCP clients: a running one still searches with the previous vectors.")
    if used := {env.get("MIDAS_MCP_EMBEDDER") or "local" for _, env in _wired_env(db)} - {choice}:
        print(f"⚠  your clients are configured with {', '.join(sorted(used))}: run "
              f"`midas init --embedder {choice}` and restart them.")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from midas.native_import import NATIVE_SOURCES

    source = getattr(args, "source", "midas")
    if source in NATIVE_SOURCES:
        return _import_native(args, source)
    if any(getattr(args, flag, None) for flag in ("preview", "apply", "select", "json")):
        print("Preview and selection flags apply to Claude Code and Codex native memory imports.",
              file=sys.stderr)
        return 1
    if source != "midas":
        return _import_rules(args, source)
    if any(getattr(args, flag, None) for flag in ("into", "project", "confirmed")):
        print("A Midas export already carries scope, project and provenance: --into, --project and "
              "--confirmed do not apply to it.", file=sys.stderr)
        return 1
    from midas.importers import load_export
    from midas.sqlite_store import SQLiteStore

    try:
        records = load_export(Path(args.file).expanduser())
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    db = _store_path(args.db)
    with SQLiteStore(db) as store:
        existing = set() if args.overwrite else {r.id for r in store.iter_records(embeddings=False)}
        fresh = [r for r in records if r.id not in existing]
        store.put_many(fresh)
        mixed = len(store.embedding_dimensions()) > 1
    skipped = len(records) - len(fresh)
    note = f"  ({skipped} already present, skipped — use --overwrite to replace)" if skipped else ""
    print(f"imported {len(fresh)} records into {db}{note}")
    if mixed:
        print("⚠  the store now mixes vectors from different embedding models — run `midas reindex`")
    return 0


# ---- uninstall --------------------------------------------------------------------------------

def cmd_uninstall(args: argparse.Namespace) -> int:
    from midas.hooks import (GUARDED, guard_path, uninstall_claude_hook, uninstall_codex_hook, uninstall_cursor_hook,
                             uninstall_guard)

    results: list[tuple[str, str]] = []
    for spec in _cli_clients():
        if outcome := _unwire_cli(spec):
            results.append((spec[0], outcome))
    for name, outcome in (("Claude Code hook", uninstall_claude_hook(_claude_settings_path())),
                          *((f"{name} guard", uninstall_guard(guard_path(client), client)) for client, name in GUARDED.items()),
                          ("Codex hook", uninstall_codex_hook()), ("Cursor hook", uninstall_cursor_hook())):
        if outcome != "not installed":
            results.append((name, outcome))
    for name, _cid, path, key, _shape in _json_clients():
        if outcome := _unwire_json(path, key):
            results.append((name, outcome))
    from midas import app, shortcut

    db = _store_path(args.db)
    if shortcut.installed():
        shortcut.remove()
        results.append(("Midas icon", "removed"))
    if db != ":memory:" and app.close(db):
        results.append(("Midas app", "closed"))
    for name, msg in results:
        print(f"  • {name}: {msg}")
    if not results:
        print("  nothing to remove from known clients.")

    if args.purge:
        from midas.undo import undo_dir

        files = [f for suffix in ("", "-wal", "-shm") if (f := Path(db + suffix)).exists()]
        kept = [f for name in ("guard.json", "guard.log") if (f := Path(db).parent / name).exists()]
        for f in files + kept:
            f.unlink()
        for entry in undo_dir(db).glob("*/manifest.json"):  # only what the guard put there
            shutil.rmtree(entry.parent)
        print(f"\npurged the memory store: {db}" if files else f"\nno memory store at {db}")
    else:
        print(f"\nyour memory is kept at {db}  (use `--purge` to delete it too).")
    return 0


# ---- projects ---------------------------------------------------------------------------------

def cmd_scope(args: argparse.Namespace) -> int:
    from midas.project_scope import project_scope

    directory = Path(args.directory or Path.cwd()).expanduser()
    if not directory.is_dir():
        print(f"Project directory does not exist: {directory}", file=sys.stderr)
        return 1
    scope = project_scope(directory)
    legacy = args.adopt_legacy
    ids = set(args.record or [])
    if (args.apply or ids) and not legacy:
        print("--record and --apply require --adopt-legacy.", file=sys.stderr)
        return 1
    report = {"name": scope.name, "namespace": scope.namespace, "legacy": scope.legacy_namespace}
    if legacy:
        from midas.index import scan_records
        from midas.sqlite_store import SQLiteStore

        db = _store_path(args.db)
        if not Path(db).is_file():
            print(f"No memory store at {db}.", file=sys.stderr)
            return 1
        if args.apply and not ids:
            print("Select legacy records with --record after reviewing the preview.", file=sys.stderr)
            return 1
        store = SQLiteStore(db)
        try:
            if args.apply:
                report["moved"] = store.adopt_namespace(legacy, scope.namespace, scope.name, ids)
            else:
                report["records"] = [
                    {"id": r.id, "content": r.content, "source": r.source,
                     "superseded_by": r.superseded_by, "closes": r.metadata.get("closes")}
                    for r in scan_records(store) if r.metadata.get("namespace") == legacy
                    and (not ids or r.id in ids)
                ]
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        finally:
            store.close()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{scope.name}  {scope.namespace}")
        if "moved" in report:
            print(f"Moved {report['moved']} legacy memories.")
        elif "records" in report:
            for record in report["records"]:
                print(record["id"], json.dumps(record["content"], ensure_ascii=False))
            print(f"{len(report['records'])} legacy memories in {json.dumps(legacy)}.")
    return 0


def _when(at: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(at).strftime("%Y-%m-%d %H:%M")


def cmd_guard(args: argparse.Namespace) -> int:
    from midas import guard_state
    from midas.enforce import check_call, effect_of, load_rules
    from midas.hooks import GUARDED, guard_installed, guard_path
    from midas.undo import entries, undo_dir

    db, what, words = _store_path(args.db), args.action, " ".join(args.words)
    here = os.getcwd()
    if what == "test":
        verdict = check_call({"tool_name": "Bash", "tool_input": {"command": words}, "cwd": here}, db=db, trial=True)
        print({"deny": "✗  would be blocked", "ask": "?  would ask you first"}.get(verdict.decision, "✓  would run without a word"))
        if verdict.reason:
            print(f"   {verdict.reason.removeprefix('Midas: ')}")
        return 0
    if what in ("allow", "ask"):
        try:
            guard_state.allow(db, words, here if args.here else "", ask=what == "ask")
        except ValueError as exc:
            print(f"midas guard: {exc}", file=sys.stderr)
            return 2
        if what == "ask":
            print(f'✓  You will be asked about "{words}"{" in this folder" if args.here else ""}.')
            return 0
        print(f'✓  "{words}" no longer needs your approval{" in this folder" if args.here else ""}. '
              "Your saved rules still apply.")
        return 0
    if what == "disallow":
        done = guard_state.disallow(db, words)
        print(f'✓  Forgotten: "{words}" is judged like any other command.' if done else f'no exception "{words}" — see `midas guard`')
        return 0 if done else 1
    if what == "log":
        past = guard_state.history(db)[-args.limit:]
        for entry in past:
            print(f"{_when(entry['at'])}  {'blocked' if entry['decision'] == 'deny' else 'asked  '}  {entry['reason']}")
        if not past:
            print("nothing yet: the guard has not objected to anything")
        return 0

    rules = load_rules(db, here)
    if what == "rules":
        for rule in rules:
            effect, about = effect_of(rule)
            # A rule it cannot turn into acts is still given to the agent as text, but nothing enforces it.
            mark, note = ("⚠", "cannot be checked against commands; it is only advice") if effect == "advice" else \
                ("✗", f"blocks only commands that mention: {about}") if about else \
                ("?", "asks, since you said it in passing") if not rule.firm else \
                ("?", "asks, since it has a condition") if effect == "asks" else ("✗", "blocks")
            print(f"{mark}  {rule.text}\n     {note} · memory {rule.id[:8]}")
        if not rules:
            print("no rules apply here. Tell your agent \"remember: never …\", or see the README.")
        return 0

    on = [name for client, name in GUARDED.items() if guard_installed(guard_path(client), client)]
    print(f"✓  on in {', '.join(on)}" if on else "○  off — turn it on with `midas init --guard`")
    print(f"   {len(rules)} rule{'' if len(rules) == 1 else 's'} in this folder (midas guard rules)")
    week = [e for e in guard_state.history(db) if e["at"] > time.time() - 7 * 86_400]
    denied = sum(e["decision"] == "deny" for e in week)
    print(f"   last 7 days: {denied} blocked, {len(week) - denied} asked (midas guard log)")
    print(f"   {len(entries(undo_dir(db)))} copies of deleted or discarded work (midas undo)")
    for e in guard_state.allowed(db):
        what = f'"{e["pattern"]}"' if e["pattern"] else f'{e.get("reason", "")} (take it back: midas guard disallow {guard_state.name_of(e)})'
        print(f"   allowed: {what}" + (f" in {e['folder']}" if e.get("folder") else ""))
    for e in guard_state.asked_first(db):
        print(f'   asks first: "{e["pattern"]}"' + (f" in {e['folder']}" if e.get("folder") else ""))
    return 0


def cmd_undo(args: argparse.Namespace) -> int:
    from midas.project_scope import git_output
    from midas.undo import entries, restore, undo_days, undo_dir

    root = undo_dir(_store_path(args.db))
    kept = entries(root)
    if not args.id:
        for e in kept:
            what = ([f"{len(e['files'])} file{'' if len(e['files']) == 1 else 's'}"] if e["files"] else []) + [
                f"{kind} {name}" if kind != "commit" else "commits" for kind, name, _ in e["refs"]]
            print(f"{e['id']}  {', '.join(what)}\n    {_when(e['at'])}  {' '.join(e['command'].split())[:100]}")
        print(f"\nmidas undo <id> brings one back; copies last {undo_days():g} days" if kept else
              "nothing to undo: the guard copies files here before a command deletes them")
        return 0
    match = [e for e in kept if e["id"].startswith(args.id) or args.id == "last" and e is kept[0]]
    if len(match) != 1:
        print(f"no single copy called {args.id} — `midas undo` lists them", file=sys.stderr)
        return 1
    done = restore(root, match[0]["id"], git_output)
    for name in done["restored"]:
        print(f"✓  {name}")
    for name in done["failed"]:
        print(f"⚠  not restored: {name}", file=sys.stderr)
    if not done["restored"] and not done["failed"]:
        print("everything in it is already there")
    return 1 if done["failed"] else 0


def cmd_projects(args: argparse.Namespace) -> int:
    from datetime import datetime
    from types import SimpleNamespace

    from midas.projects import list_projects
    from midas.sqlite_store import SQLiteStore

    db = _store_path(args.db)
    if not Path(db).exists():
        print(f"no store at {db} — run `midas init`", file=sys.stderr)
        return 1
    projs = list_projects(SimpleNamespace(store=SQLiteStore(db)))
    if not projs:
        print("no projects yet — memory gets grouped by project / namespace / cwd.")
        return 0
    print(f"{'PROJECT':<38}{'LIVE':>6}{'TOTAL':>7}{'ATTRIB':>8}  LAST ACTIVE")
    for p in projs:
        la = datetime.fromtimestamp(p["last_active"]).strftime("%Y-%m-%d") if p["last_active"] else "—"
        print(f"{p['name']:<38}{p['live']:>6}{p['total']:>7}{round(p['attributable'] * 100):>7}%  {la}"
              + (f" · {p['label']}" if p["label"] != p["name"] else ""))
    return 0


def cmd_project(args: argparse.Namespace) -> int:
    from types import SimpleNamespace

    from midas.projects import project_governance, project_overview
    from midas.sqlite_store import SQLiteStore

    db = _store_path(args.db)
    if not Path(db).exists():
        print(f"no store at {db} — run `midas init`", file=sys.stderr)
        return 1
    mem = SimpleNamespace(store=SQLiteStore(db))
    ov = project_overview(mem, args.name)
    if ov["total"] == 0:
        print(f"no memory for project '{args.name}'.")
        return 1
    gov = project_governance(mem, args.name)
    join = lambda d: ", ".join(f"{k} {v}" for k, v in d.items()) or "—"  # noqa: E731
    print(args.name)
    print(f"  {ov['live']} live / {ov['total']} total · {round(ov['attributable'] * 100)}% attributable "
          f"· {ov['superseded']} revised")
    print(f"  governance: {gov['confirmations']} user-confirmed · {len(gov['forbidden'])} forbidden rules")
    print(f"  by kind:       {join(ov['by_kind'])}")
    print(f"  by provenance: {join(gov['by_provenance'])}")
    print(f"  by actor:      {join(gov['by_actor'])}")
    return 0


# ---- bench ------------------------------------------------------------------------------------

def cmd_bench(args: argparse.Namespace) -> int:
    """Reproduce the governance benchmark suite — deterministic, $0, no datasets, no API key."""
    try:
        from eval import benches  # ships with the repo (dev tooling), not the installed wheel
    except Exception:
        print("The benchmark suite lives in the repo (it's kept out of the wheel). Clone and run it:\n"
              "  git clone https://github.com/vornicx/Midas && cd Midas\n"
              "  uv run python -m eval.benches", file=sys.stderr)
        return 1
    return 0 if benches.run(verbose=True)["green"] else 1


def main() -> None:
    from midas import __version__

    # Redirected output on Windows defaults to a legacy code page that has no ✓ or ⚠.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="midas", description="Local-first, governed memory for AI agents.")
    p.add_argument("--version", action="version", version=f"midas {__version__}")
    sub = p.add_subparsers(dest="cmd")

    pi = sub.add_parser("init", help="create the shared memory + wire up your MCP clients")
    pi.add_argument("--db", help=f"store path (default: {DEFAULT_DB})")
    pi.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    pi.add_argument("--all", action="store_true", help="also configure clients that aren't installed yet")
    pi.add_argument("--force", action="store_true", help="replace an existing midas entry with the defaults")
    pi.add_argument("--embedder", help="local (default, multilingual), hashing, or a fastembed "
                    "model name")
    pi.add_argument("--project-scoped", action="store_true",
                    help="memory auto-separates per project (git repo / cwd) instead of one shared pool")
    pi.add_argument("--json", action="store_true",
                    help="print a machine-readable client wiring receipt instead of text")
    pi.add_argument("--claude-hook", action="store_true",
                    help="capture Claude Code user prompts while the session is active")
    pi.add_argument("--guard", nargs="?", const="standard", choices=("standard", "strict"),
                    help="have your agents check your saved rules and approvals before they run a command "
                         "(`strict` also blocks when the check itself cannot run)")
    pi.add_argument("--codex-hook", action="store_true",
                    help="capture Codex user prompts while the session is active")
    pi.add_argument("--cursor-hook", action="store_true",
                    help="capture Cursor user prompts while the session is active")
    pi.set_defaults(func=cmd_init)

    ps = sub.add_parser("serve", help="run the MCP server (stdio, or --http for an MCP URL)")
    ps.add_argument("--http", action="store_true", help="serve over HTTP at an MCP URL all clients share")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=7077)
    ps.add_argument("--token", help="require this bearer token on every HTTP request "
                    "(same as MIDAS_MCP_TOKEN)")
    ps.add_argument("--db")
    ps.set_defaults(func=cmd_serve)

    pst = sub.add_parser("status", help="show the store, version, and configured clients")
    pst.add_argument("--db")
    pst.add_argument("--json", action="store_true",
                     help="print a machine-readable client wiring receipt instead of text")
    pst.set_defaults(func=cmd_status)

    pu = sub.add_parser("update", help="check for or install the latest Midas release")
    pu.add_argument("--pip", action="store_true", help="upgrade using pip in the current Python")
    update_mode = pu.add_mutually_exclusive_group()
    update_mode.add_argument("--check", action="store_true", help="look up the latest stable release")
    update_mode.add_argument("--dry-run", action="store_true", help="print the installer command")
    pu.set_defaults(func=cmd_update)

    pap = sub.add_parser("app", help="open the Midas app, where all of this is a switch or a button "
                         "(`midas` alone does the same)")
    pap.add_argument("--db")
    pap.add_argument("--browser", action="store_true", help="in a normal browser tab, not a window of its own")
    pap.add_argument("--icon", action="store_true", help="only put its icon among your programs")
    pap.set_defaults(func=cmd_app)

    pn = sub.add_parser("inspect", help="open the technical Memory Inspector")
    pn.add_argument("--db")
    pn.add_argument("--host", default="127.0.0.1")
    pn.add_argument("--port", type=int, default=7777)
    pn.add_argument("--embedder", help="default: the one your MCP clients use")
    pn.add_argument("--no-browser", action="store_true")
    pn.set_defaults(func=cmd_inspect)

    pd = sub.add_parser("doctor", help="diagnose your install, store, and client config")
    pd.add_argument("--db")
    pd.add_argument("--json", action="store_true",
                    help="print a machine-readable diagnosis instead of text")
    pd.set_defaults(func=cmd_doctor)

    ph = sub.add_parser("hook", help="entry point of the SessionEnd hook older versions installed")
    ph.add_argument("action", help="capture-session: read a SessionEnd payload from stdin and "
                    "offer the session's user turns to memory")
    ph.add_argument("--db")
    ph.set_defaults(func=cmd_hook)

    pa = sub.add_parser("audit", help="show/verify the tamper-evident mutation log (hash chain)")
    pa.add_argument("--db")
    pa.add_argument("--limit", type=int, default=10, help="how many recent entries to show")
    pa.add_argument("--json", action="store_true",
                    help="print a machine-readable audit receipt instead of text")
    pa.set_defaults(func=cmd_audit)

    pe = sub.add_parser("export", help="export all memory to JSON (backup / move machines)")
    pe.add_argument("--db")
    pe.add_argument("-o", "--out", help="output file (default: stdout)")
    pe.set_defaults(func=cmd_export)

    pr = sub.add_parser("reindex", help="re-embed stored memories after changing the embedding model")
    pr.add_argument("--db")
    pr.add_argument("--embedder", help="local, hashing, or a fastembed model name "
                    "(default: the one your MCP clients use)")
    pr.add_argument("--all", action="store_true", help="re-embed every memory, not just mismatched ones "
                    "(needed between two models of the same width)")
    pr.add_argument("--dry-run", action="store_true", help="count what would change, write nothing")
    pr.set_defaults(func=cmd_reindex)

    pm = sub.add_parser("import", help="import memory (midas export JSON, CLAUDE.md, .cursorrules…)")
    pm.add_argument("file", help="a file or a native memory directory")
    pm.add_argument("--from", dest="source", default="midas",
                    choices=("midas", "claude-md", "cursorrules", "jsonl", "mem0", "zep",
                             "claude-memory", "codex-memory"),
                    help="what the file is: a midas export (default), a rules markdown "
                         "(CLAUDE.md/AGENTS.md), a .cursorrules, generic JSONL records, or a "
                         "Mem0/Zep JSON export, or native Claude Code/Codex memory")
    pm.add_argument("--project", help="tag imported memories with this project name")
    pm.add_argument("--confirmed", action="store_true",
                    help="stamp imported memories as user-confirmed (they may then authorize "
                         "guarded actions — only if you vouch for the file)")
    pm.add_argument("--db")
    pm.add_argument("--overwrite", action="store_true", help="overwrite records with the same id")
    preview_mode = pm.add_mutually_exclusive_group()
    preview_mode.add_argument("--preview", action="store_true", help="preview native memories (default)")
    preview_mode.add_argument("--apply", action="store_true", help="import the selected native memories")
    pm.add_argument("--select", action="append", metavar="ID", help="a native memory preview ID (repeatable)")
    pm.add_argument("--into", metavar="DIRECTORY", help="project the memories belong to (native imports: default cwd; "
                    "other sources: shared unless given)")
    pm.add_argument("--json", action="store_true", help="output a native import receipt in JSON")
    pm.set_defaults(func=cmd_import)

    pscope = sub.add_parser("scope", help="show a repository scope or review legacy namespace records")
    pscope.add_argument("--directory", help="project directory (default: current directory)")
    pscope.add_argument("--adopt-legacy", metavar="NAMESPACE", help="review a previous namespace")
    pscope.add_argument("--record", action="append", metavar="ID", help="legacy record to adopt (repeatable)")
    pscope.add_argument("--apply", action="store_true", help="move only the reviewed, selected records")
    pscope.add_argument("--db")
    pscope.add_argument("--json", action="store_true")
    pscope.set_defaults(func=cmd_scope)

    pun = sub.add_parser("uninstall", help="remove midas from your MCP clients (memory kept unless --purge)")
    pun.add_argument("--db")
    pun.add_argument("--purge", action="store_true", help="also delete the memory store")
    pun.set_defaults(func=cmd_uninstall)

    pg = sub.add_parser("guard", help="see what the command guard does, try it, and make exceptions")
    pg.add_argument("--db")
    pg.set_defaults(func=cmd_guard, action="status", words=[])
    actions = pg.add_subparsers()
    for action, about in (("rules", "the rules that apply in this folder, and what the guard does with each"),
                          ("test", "what it would say to a command, without running it"), ("log", "what it has objected to"),
                          ("allow", "stop asking about a command; your saved rules still apply"), ("ask", "always ask about a command"),
                          ("disallow", "take either of them back")):
        pa = actions.add_parser(action, help=about)
        if action in ("test", "allow", "ask", "disallow"):
            pa.add_argument("words", nargs="+", metavar="command", help="in quotes; in an exception, * matches anything")
        if action in ("allow", "ask"):
            pa.add_argument("--here", action="store_true", help="only in this folder")
        if action == "log":
            pa.add_argument("--limit", type=int, default=20)
        pa.add_argument("--db", default=argparse.SUPPRESS)
        pa.set_defaults(action=action)

    pu2 = sub.add_parser("undo", help="bring back what a command deleted or discarded")
    pu2.add_argument("id", nargs="?", help='which copy, or "last"; none lists them')
    pu2.add_argument("--db")
    pu2.set_defaults(func=cmd_undo)

    ppr = sub.add_parser("projects", help="list the projects Midas has memory for")
    ppr.add_argument("--db")
    ppr.set_defaults(func=cmd_projects)

    ppd = sub.add_parser("project", help="show a project's state, governance, and attribution")
    ppd.add_argument("name")
    ppd.add_argument("--db")
    ppd.set_defaults(func=cmd_project)

    pb = sub.add_parser("bench", help="reproduce the governance benchmark suite ($0, deterministic)")
    pb.set_defaults(func=cmd_bench)

    args = p.parse_args()
    if not getattr(args, "func", None):
        if not sys.stdin.isatty() or not sys.stdout.isatty():  # a script or an agent asking what this is
            p.print_help()
            return
        args = p.parse_args(["app"])
    try:
        raise SystemExit(args.func(args))
    except (sqlite3.Error, RuntimeError, OSError) as exc:  # a broken store or path, not a bug report
        print(f"midas {args.cmd}: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
