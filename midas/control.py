"""Everything a person can set in Midas, as plain functions: the app calls these, never a shell.

Each one reads the real state of the machine (client configs, hooks, the store), so the app cannot show
a switch in a position it is not in. Words are left to the interface: problems and results are codes.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import cli, client_config, guard_state, hooks
from .enforce import Rule, check_call, effect_of, forbids, load_rules
from .index import scan_records
from .inspector import _view
from .project_scope import git_output
from .projects import list_projects, project_of
from .textmatch import fold
from .undo import entries, restore, undo_days, undo_dir

if TYPE_CHECKING:
    from .memory import Memory

PAGE = 40
WEEK = 7 * 86_400
_CAPTURED = {"claude-code": hooks.install_claude_hook, "codex": hooks.install_codex_hook, "cursor": hooks.install_cursor_hook}
_NOT_CAPTURED = {"claude-code": lambda: hooks.uninstall_claude_hook(_hook_path("claude-code")), "codex": hooks.uninstall_codex_hook,
                 "cursor": hooks.uninstall_cursor_hook}


class Refused(ValueError):
    """What was asked for could not be done. The message is for the person."""


# ---- agents --------------------------------------------------------------------------------------

def _custom(db: str) -> str | None:
    """The store, when it is not the one every client uses by default."""
    return None if db == cli._store_path(cli.DEFAULT_DB) else db


def _hook_path(client: str) -> Path:
    return hooks.guard_path(client if client in _CAPTURED else "claude-code")


def _specs() -> list[dict[str, Any]]:
    found = [{"id": s[1], "name": s[0], "path": s[2], "key": s[3], "cli": s, "here": bool(shutil.which(s[5][0]))}
             for s in cli._cli_clients()]
    for name, client, path, key, shape in cli._json_clients():
        home = path.parent.parent if client == "cline" else path.parent
        found.append({"id": client, "name": name, "path": path, "key": key, "shape": shape, "cli": None,
                      "here": home.is_dir()})
    return found


def agents() -> list[dict[str, Any]]:
    """Every agent Midas knows: whether it is on this machine, connected, guarded and listened to.
    `guard` and `capture` are None where the agent has no way to do it."""
    guardable = {"claude-code", *hooks.guard_clients_here()}
    found = []
    for spec in _specs():
        client = spec["id"]
        found.append({
            "id": client, "name": spec["name"], "installed": spec["here"], "config": str(spec["path"]),
            "connected": cli._server_entry(spec["path"], spec["key"]) is not None,
            "guard": hooks.guard_installed(hooks.guard_path(client), client) if client in guardable else None,
            "capture": hooks.prompt_hook_installed(_hook_path(client), client) if client in _CAPTURED else None})
    if "copilot" in guardable:  # it can be guarded, but Midas does not set up its memory
        found.append({"id": "copilot", "name": hooks.GUARDED["copilot"], "installed": True, "connected": None,
                      "config": str(hooks.guard_path("copilot")), "capture": None,
                      "guard": hooks.guard_installed(hooks.guard_path("copilot"), "copilot")})
    return found


def per_project() -> bool:
    entries_ = (cli._midas_server_entry(s["path"], s["key"]) for s in _specs())
    return any(e and e["env"].get("MIDAS_MCP_NAMESPACE") == "auto" for e in entries_)


def _done(outcome: str | None) -> None:
    if outcome and outcome.startswith("⚠"):
        raise Refused(outcome.lstrip("⚠ "))


def connect(db: str, client: str, on: bool) -> None:
    """Give an agent this memory, or take it away together with the hooks that depend on it."""
    spec = next((s for s in _specs() if s["id"] == client), None)
    if spec is None:
        raise Refused(f"unknown agent: {client}")
    before = agents()
    if on:
        cli._ensure_store(db)
        env = {"MIDAS_MCP_EMBEDDER": cli._embedder_choice(db), "MIDAS_MCP_CLIENT": client}
        if per_project():
            env["MIDAS_MCP_NAMESPACE"] = "auto"
        if _custom(db):
            env["MIDAS_MCP_DB"] = db
        if spec["cli"]:
            if not spec["here"]:
                raise Refused(f"{spec['name']} is not installed on this computer")
            _done(cli._wire_cli(spec["cli"], env, explicit=tuple(env))[0])
        else:
            spec["path"].parent.mkdir(parents=True, exist_ok=True)
            block = cli._client_block(spec["shape"], env)
            if sys.platform == "darwin":  # opened from the Dock, they do not get the terminal's PATH
                block["command"] = shutil.which(block["command"]) or block["command"]
            _done(cli._merge_mcp_json(spec["path"], block, dry=False, key=spec["key"],
                                      explicit=tuple(env)))
        if cli._server_entry(spec["path"], spec["key"]) is None:
            raise Refused(f"{spec['name']} did not save the change")
        if any(a["guard"] for a in before):
            _guard(db, client, guard_mode())
        if any(a["capture"] for a in before):
            _capture(db, client, True)
        return
    _guard(db, client, "off")
    _capture(db, client, False)
    _done(cli._unwire_cli(spec["cli"]) if spec["cli"] else cli._unwire_json(spec["path"], spec["key"]))


def set_per_project(db: str, on: bool) -> None:
    """One memory for everything, or one for each project."""
    for spec in _specs():
        entry = cli._server_entry(spec["path"], spec["key"])
        if not entry or not isinstance(entry.get("env") or {}, dict):
            continue
        env = {k: v for k, v in (entry.get("env") or {}).items() if k != "MIDAS_MCP_NAMESPACE"}
        if on:
            env["MIDAS_MCP_NAMESPACE"] = "auto"
        if env == entry.get("env"):
            continue
        if spec["cli"]:
            _name, _id, path, _key, flag, add, remove = spec["cli"]
            client_config.back_up(path)
            flags = [part for k, v in env.items() for part in (flag, f"{k}={v}")]
            outcome = cli._cli_add([*add, *flags, "--", str(entry.get("command")), *entry.get("args", [])],
                                   dry=False, force=True, remove=remove)
            _done(outcome[0] if outcome else f"⚠ {spec['name']} is not installed on this computer")
        else:
            client_config.set_server(spec["path"], spec["key"], {**entry, "env": env})
    mode = guard_mode()
    listening = any(a["capture"] for a in agents())
    if mode != "off":
        set_guard(db, mode)
    if listening:
        set_capture(db, True)


# ---- protection ----------------------------------------------------------------------------------

def guard_mode() -> str:
    on = [c for c in hooks.GUARDED if hooks.guard_installed(hooks.guard_path(c), c)]
    if not on:
        return "off"
    # Gemini CLI cannot block on failure, so it never counts against "strict".
    able = [c for c in on if c != "gemini-cli"]
    return "strict" if able and all(hooks.guard_strict(hooks.guard_path(c), c) for c in able) else "standard"


def _guard(db: str, client: str, mode: str) -> None:
    if client not in hooks.GUARDED:
        return
    path = hooks.guard_path(client)
    if mode == "off":
        _done(hooks.uninstall_guard(path, client))
        return
    _done(hooks.install_guard(path, client, strict=mode == "strict", db=_custom(db), scoped=per_project()))


def set_guard(db: str, mode: str) -> None:
    """`mode`: "off", "standard", or "strict" (nothing runs if Midas cannot answer)."""
    if mode not in ("off", "standard", "strict"):
        raise Refused(f"unknown protection mode: {mode}")
    known = {a["id"]: a for a in agents()}
    for client in hooks.GUARDED:
        agent = known.get(client)
        if mode == "off" or agent and agent["installed"] and agent["connected"] is not False:
            _guard(db, client, mode)


def _capture(db: str, client: str, on: bool) -> None:
    if client not in _CAPTURED:
        return
    if on:
        path = (_hook_path(client),) if client == "claude-code" else ()
        _done(_CAPTURED[client](*path, db=_custom(db), scoped=per_project()))
    else:
        _done(_NOT_CAPTURED[client]())


def set_capture(db: str, on: bool) -> None:
    """Whether what the person types to an agent is offered to memory."""
    for agent in agents():
        if agent["capture"] is not None and (not on or agent["connected"]):
            _capture(db, agent["id"], on)


def try_command(db: str, command: str, folder: str = "") -> dict[str, str]:
    where = os.path.expanduser(folder) or str(Path.home())
    if not os.path.isdir(where):
        raise Refused(f"no such folder: {where}")
    verdict = check_call({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": where}, db=db, trial=True)
    # A pattern covers one command, and a rule is changed in the list of rules.
    simple = not re.search(r"[;&|\n`*?\[]|\$\(", command.strip())
    return {"decision": verdict.decision, "reason": verdict.reason.removeprefix("Midas: "),
            "yours": simple and (not verdict.decision or bool(verdict.again))}


def protection(db: str) -> dict[str, Any]:
    log = guard_state.history(db)
    recent = [e for e in log if e["at"] > time.time() - WEEK]
    allowed = guard_state.allowed(db)
    settled = {act for e in allowed for act in e.get("acts") or ()}
    return {
        "mode": guard_mode(),
        "blocked": sum(e["decision"] == "deny" for e in recent),
        "asked": sum(e["decision"] != "deny" for e in recent),
        "log": [{**{k: e.get(k, "") for k in ("at", "decision", "reason", "folder")},
                 "again": "" if not e.get("again") else "settled" if settled >= set(e["again"]) else "open"} for e in reversed(log[-50:])],
        "exceptions": [{"name": guard_state.name_of(e), "pattern": e["pattern"], "folder": e.get("folder", ""), "reason": e.get("reason", ""),
                        "asks": asks} for asks, found in ((False, allowed), (True, guard_state.asked_first(db))) for e in found],
    }


# ---- rules ---------------------------------------------------------------------------------------

def _explain(text: str) -> dict[str, str]:
    effect, about = effect_of(Rule("", text)) if forbids(text) else ("advice", "")
    return {"effect": effect, "about": about}


def explain_rule(text: str) -> dict[str, str]:
    """How the guard would read a rule, before it is saved."""
    return _explain(text) if text.strip() else {"effect": "", "about": ""}


def rules(db: str, mem: "Memory") -> list[dict[str, Any]]:
    """The rules the person set down, newest first, and those taken from what they typed in passing."""
    enforced = load_rules(db, str(Path.home()), everywhere=True)
    known = {r.id for r in enforced}
    # The rest is only read by the agents: "always run the tests before pushing".
    advice = [Rule(r.id, r.content) for r in scan_records(mem.store) if r.superseded_by is None and r.id not in known
              and r.kind == "constraint" and r.provenance == "user_confirmation" and not r.metadata.get("code_kind")]
    found = []
    for rule in enforced + advice:
        record = mem.store.get(rule.id)
        if record is None:
            continue
        effect, about = effect_of(rule) if rule.id in known else ("advice", "")
        found.append({"id": rule.id, "text": rule.text, "effect": effect, "about": about, "firm": rule.firm,
                      "project": _project_label(record.metadata), "at": record.updated_at})
    return sorted(found, key=lambda r: -r["at"])


def _as_rule(text: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """What forbids nothing is kept as a plain constraint: as a forbidden action it would block what it asks for."""
    kept = {k: v for k, v in metadata.items() if k not in ("code_kind", "superseded_at")}
    return kept | ({"code_kind": "forbidden_action"} if forbids(text) else {})


def edit_rule(mem: "Memory", rule: str, text: str) -> dict[str, Any]:
    text, old = " ".join(text.split()), mem.store.get(rule)
    if not text:
        raise Refused("write the rule first")
    if old is None or old.superseded_by is not None:
        raise Refused("it is no longer there")
    record = mem.remember(text, kind="constraint", importance=5, provenance="user_confirmation", actor="user", source="app",
                          metadata=_as_rule(text, old.metadata), supersedes=rule)
    return {"id": record.id, "text": text, **_explain(text)}


def add_rule(db: str, mem: "Memory", text: str, project: str = "") -> dict[str, Any]:
    text = " ".join(text.split())
    if not text:
        raise Refused("write the rule first")
    metadata = _as_rule(text, {})
    if project:
        known = next((p for p in list_projects(mem) if p["name"] == project), None)
        if known is None:
            raise Refused(f"unknown project: {project}")
        metadata |= {"namespace": project, "project_scope_name": known["label"]}
    for r in rules(db, mem):
        if r["firm"] and fold(r["text"]) == fold(text) and (mem.store.get(r["id"]).metadata.get("namespace") or "") == project:
            return r
    record = mem.remember(text, kind="constraint", importance=5, provenance="user_confirmation", actor="user",
                          source="app", metadata=metadata)
    return {"id": record.id, "text": text, **_explain(text)}


# ---- memory --------------------------------------------------------------------------------------

def _project_label(metadata: dict[str, Any]) -> str:
    return str(metadata.get("project_scope_name") or metadata.get("project") or metadata.get("namespace") or "")


def _item(record: Any) -> dict[str, Any]:
    metadata = record.metadata or {}
    return {**_view(record), "project": _project_label(metadata), "rule": metadata.get("code_kind") == "forbidden_action"}


def memories(mem: "Memory", *, q: str = "", kind: str = "", project: str = "", offset: int = 0,
             ranked: bool = True) -> dict[str, Any]:
    """Current memories, newest first. With `q`, those that say it come first, then those about it when
    the model is loaded (`ranked`)."""
    def wanted(r: Any) -> bool:
        return r.superseded_by is None and (not kind or r.kind == kind) and (not project or project_of(r) == project)

    everything = list(scan_records(mem.store))
    replaced = {r.superseded_by for r in everything}  # these have a history to show

    def show(records: list[Any]) -> list[dict[str, Any]]:
        return [{**_item(r), "revised": r.id in replaced} for r in records]

    live = sorted(filter(wanted, everything), key=lambda r: -r.updated_at)
    if not q.strip():
        return {"items": show(live[offset: offset + PAGE]), "related": [], "total": len(live),
                "more": offset + PAGE < len(live)}
    words = fold(q).split()
    said = [r for r in live if all(w in fold(r.content) for w in words)][:PAGE]
    seen = {r.id for r in said}
    about = [h.record for h in mem.recall(q, limit=20) if wanted(h.record) and h.record.id not in seen] if ranked else []
    return {"items": show(said), "related": show(about[:12]), "total": len(said) + len(about[:12]), "more": False}


def add_memory(mem: "Memory", text: str, kind: str) -> dict[str, Any]:
    if not text.strip():
        raise Refused("write something first")
    return _item(mem.remember(text.strip(), kind=kind, importance=4, provenance="user_confirmation", actor="user", source="app"))


def keep_one(mem: "Memory", keep: str, drop: str) -> None:
    """Settle a contradiction. The one that loses stays in the history of the other."""
    right, wrong = mem.store.get(keep), mem.store.get(drop)
    if right is None or wrong is None or wrong.superseded_by is not None or keep == drop:
        raise Refused("one of the two is no longer there")
    wrong.superseded_by = right.id
    wrong.metadata = {**wrong.metadata, "superseded_at": time.time()}
    mem.store.put(wrong)


def import_file(db: str, name: str, text: str) -> int:
    """Bring in a Midas backup or a rules file such as CLAUDE.md. Returns how many memories are new."""
    from argparse import Namespace

    from .sqlite_store import SQLiteStore

    source = "midas" if name.endswith(".json") else "jsonl" if name.endswith(".jsonl") else \
        "cursorrules" if name.endswith(".cursorrules") else "claude-md"
    cli._ensure_store(db)

    def count() -> int:
        with SQLiteStore(db) as store:
            return store.count()

    before = count()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(name.replace("\\", "/")).name
        path.write_text(text, encoding="utf-8")
        args = Namespace(file=str(path), source=source, db=db, overwrite=False)
        if cli.cmd_import(args):
            raise Refused(f"nothing Midas can read in {path.name}")
    return count() - before


# ---- undo ----------------------------------------------------------------------------------------

def undo_list(db: str) -> dict[str, Any]:
    kept = [{"id": e["id"], "at": e["at"], "command": " ".join(e["command"].split())[:200], "folder": e["folder"],
             "files": [f["path"] for f in e["files"]][:20], "count": len(e["files"]),
             "refs": [[kind, name] for kind, name, _ in e["refs"]]} for e in entries(undo_dir(db))]
    return {"days": undo_days(), "items": kept}


def undo(db: str, name: str) -> dict[str, list[str]]:
    root = undo_dir(db)
    if name not in {e["id"] for e in entries(root)}:
        raise Refused("that copy is no longer kept")
    return restore(root, name, git_output)


# ---- the whole picture ---------------------------------------------------------------------------

def problems(db: str, found: list[dict[str, Any]], model: dict[str, Any]) -> list[dict[str, Any]]:
    """What needs the person's attention, most urgent first."""
    from midas_mcp.updates import check_updates

    out: list[dict[str, Any]] = []
    connected = [a for a in found if a["connected"]]
    if (connected or guard_mode() != "off") and not shutil.which("midas-mcp"):
        out.append({"code": "not_on_path"})
    if not connected:
        out.append({"code": "no_agents"})
    for note in cli._split_settings(db):
        out.append({"code": "split", "detail": note})
    if model.get("old"):
        out.append({"code": "old_model"})
    update = check_updates(cached_only=True)
    if update["status"] == "available":
        out.append({"code": "update", "detail": update["latest"]})
    return out


def model_info(db: str) -> dict[str, Any]:
    """The model this store uses: its name, whether it is on this computer, and if a better one exists."""
    from .embeddings import describe_embedder, model_for

    choice = cli._embedder_choice(db)
    try:
        info = describe_embedder(choice, cli._stored_widths(db))
        return {"choice": choice, "name": info["model"] or choice, "ready": info["ready"],
                "old": info["model"] is not None and info["model"] != model_for(choice)}
    except ImportError:
        return {"choice": choice, "name": "hashing", "ready": True, "old": False}


def overview(db: str, mem: "Memory", model: dict[str, Any]) -> dict[str, Any]:
    from . import __version__

    found = agents()
    live = new = 0
    since = time.time() - WEEK
    for r in scan_records(mem.store):
        if r.superseded_by is None:
            live += 1
            new += r.created_at > since
    guard = protection(db)
    return {
        "version": __version__, "db": db, "agents": found, "per_project": per_project(), "memories": live, "new": new,
        "guard": {k: guard[k] for k in ("mode", "blocked", "asked")}, "log": guard["log"][:5],
        "rules": len(rules(db, mem)), "undo": len(entries(undo_dir(db))),
        "capture": any(a["capture"] for a in found), "model": model, "problems": problems(db, found, model),
        "projects": [{"name": p["name"], "label": p["label"], "live": p["live"]} for p in list_projects(mem) if p["live"]],
    }


def backup(db: str) -> str:
    import json

    from .sqlite_store import SQLiteStore

    with SQLiteStore(db) as store:
        records = store.all()
    return json.dumps({"midas_export": 1, "count": len(records), "records": [cli._rec_to_dict(r) for r in records]}, indent=2)


def reindex(db: str, embedder: Any, progress: Callable[[int, int], None]) -> int:
    """Make this store's memories searchable with `embedder`, today's model."""
    from .sqlite_store import SQLiteStore

    with SQLiteStore(db) as store:
        stale = [(r.id, r.content) for r in store.iter_records()
                 if r.embedding is None or len(r.embedding) != embedder.dim]
        return cli._embed_again(store, embedder, stale, progress)
