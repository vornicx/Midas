"""The app: only its own window gets in, every switch does what it says on the real files, and it opens."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import pytest

from midas import app, cli, control, guard_state, hooks, inspector, shortcut
from midas.undo import keep, undo_dir

TOKEN = "k" * 40
WEB = Path(app.__file__).parent / "web"


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData/Roaming"))
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "MIDAS_MCP_DB", "COPILOT_HOME", "GEMINI_CLI_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "DEFAULT_DB", tmp_path / ".midas/memory.sqlite3")
    (tmp_path / ".cursor").mkdir()
    # Agents with their own command: this one writes what `claude mcp add` would.
    config = tmp_path / ".claude.json"

    def run(command, *args, **kwargs):
        servers = {}
        if command[1:3] == ["mcp", "add"]:
            env = dict(command[i + 1].split("=", 1) for i, part in enumerate(command) if part == "-e")
            servers = {"midas": {"command": command[command.index("--") + 1], "env": env}}
        config.write_text(json.dumps({"mcpServers": servers}))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(cli, "_run", run)
    monkeypatch.setattr(cli.shutil, "which", lambda name: name if name in ("claude", "midas-mcp") else None)
    return tmp_path


@pytest.fixture
def db(home) -> str:
    return cli._store_path(None)


@pytest.fixture
def server(db):
    cli._ensure_store(db)
    handler = app._handler(db, TOKEN)
    running = app._Server(("127.0.0.1", 0), handler)
    threading.Thread(target=running.serve_forever, args=(0.02,), daemon=True).start()

    def request(method: str, path: str, body=None, **headers):
        connection = HTTPConnection("127.0.0.1", running.server_address[1], timeout=10)
        connection.request(method, path, body=None if body is None else json.dumps(body), headers={
            "Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}})
        response = connection.getresponse()
        return response.status, response.read().decode(), response.headers

    request.handler = handler
    yield request
    running.shutdown()
    running.server_close()


@pytest.fixture
def ask(server):
    """The page, already inside."""
    def request(path: str, body=None):
        status, text, _ = server("GET" if body is None else "POST", f"/app/{path}", body, Authorization=f"Bearer {TOKEN}")
        return status, json.loads(text)
    return request


# ---- who gets in ---------------------------------------------------------------------------------

def test_nothing_is_shown_without_the_key(server) -> None:
    for path in ("/", "/app.js", "/inspector"):
        status, page, _ = server("GET", path)
        assert status == 401 and "midas" in page
    for path in ("/app/overview", "/app/ping", "/app/backup", "/api/stats", "/api/records"):
        assert server("GET", path)[0] == 401
    assert server("GET", "/app/ping", Authorization="Bearer nope", Cookie="midas_key=ñ")[0] == 401
    assert server("POST", "/app/guard", {"mode": "off"})[0] == 401
    assert server("POST", "/api/forget", {"id": "x"})[0] == 401


def test_a_ticket_opens_the_door_once(server) -> None:
    link = f"/?ticket={server.handler.ticket()}"
    status, _, headers = server("GET", link)
    cookie = headers["Set-Cookie"]
    assert status == 303 and headers["Location"] == "/" and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert server("GET", link)[0] == 401
    status, page, headers = server("GET", "/", Cookie=cookie.split(";")[0])
    assert status == 200 and "script-src 'self'" in headers["Content-Security-Policy"] and "/app.js" in page


def test_a_ticket_expires(server, monkeypatch) -> None:
    link = f"/?ticket={server.handler.ticket()}"
    later = time.time() + inspector.TICKET_SECONDS + 1
    monkeypatch.setattr(inspector.time, "time", lambda: later)
    assert server("GET", link)[0] == 401


def test_other_websites_cannot_use_it(server) -> None:
    inside = {"Authorization": f"Bearer {TOKEN}"}
    assert server("POST", "/app/guard", {"mode": "off"}, Origin="https://evil.example", **inside)[0] == 403
    assert server("GET", "/app/overview", Host="evil.example", **inside)[0] == 403


def test_only_its_own_files_are_served(server) -> None:
    for path in ("/../app.py", "/..%2fapp.py", "/.env", "/%2e%2e/app.py", "/nope.js"):
        assert server("GET", path, Authorization=f"Bearer {TOKEN}")[0] == 404


def test_bad_requests_are_said_not_crashed(ask) -> None:
    assert ask("guard", [1])[0] == 400
    assert ask("guard", {})[0] == 400
    assert ask("guard", {"mode": 3})[0] == 400
    assert ask("guard", {"mode": "loud"})[0] == 409
    assert ask("connect", {"agent": "nobody", "on": True})[0] == 409
    assert ask("memories?offset=x")[0] == 400


# ---- the switches --------------------------------------------------------------------------------

def agent(overview: dict, name: str) -> dict:
    return next(a for a in overview["agents"] if a["id"] == name)


def test_setting_it_up_and_taking_it_away(ask, home) -> None:
    before = ask("overview")[1]
    assert agent(before, "claude-code")["installed"] and not agent(before, "claude-code")["connected"]
    assert not agent(before, "codex")["installed"]
    assert {p["code"] for p in before["problems"]} == {"no_agents"}

    for name in ("claude-code", "cursor", "windsurf"):
        status, now = ask("connect", {"agent": name, "on": True})
        assert status == 200 and agent(now, name)["connected"]
    assert agent(now, "windsurf")["guard"] is None  # and the page says so
    now = ask("guard", {"mode": "standard"})[1]
    now = ask("capture", {"on": True})[1]
    assert now["guard"]["mode"] == "standard" and now["capture"] and not now["problems"]
    assert all(agent(now, name)["guard"] and agent(now, name)["capture"] for name in ("claude-code", "cursor"))
    settings = home / ".claude/settings.json"
    assert "midas-mcp --guard claude-code" in settings.read_text() and "midas-mcp --capture-prompt" in settings.read_text()

    assert ask("guard", {"mode": "strict"})[1]["guard"]["mode"] == "strict" and hooks.guard_strict(settings)
    assert ask("guard", {"mode": "standard"})[1]["guard"]["mode"] == "standard"

    now = ask("connect", {"agent": "claude-code", "on": False})[1]
    assert "midas" not in settings.read_text() and agent(now, "cursor")["guard"]
    now = ask("connect", {"agent": "cursor", "on": False})[1]
    assert now["guard"]["mode"] == "off" and not now["capture"] and "midas" not in (home / ".cursor/hooks.json").read_text()
    assert agent(now, "windsurf")["connected"]


def test_an_agent_connected_later_is_guarded_like_the_rest(ask, home) -> None:
    (home / ".gemini").mkdir()
    ask("connect", {"agent": "claude-code", "on": True})
    ask("guard", {"mode": "strict"})
    assert agent(ask("connect", {"agent": "gemini-cli", "on": True})[1], "gemini-cli")["guard"]
    assert ask("overview")[1]["guard"]["mode"] == "strict"


def test_other_settings_of_the_agents_are_left_alone(ask, home) -> None:
    config = home / ".cursor/mcp.json"
    config.write_text('{"mcpServers": {"other": {"command": "x"}}, "mine": 1}')
    ask("connect", {"agent": "cursor", "on": True})
    ask("connect", {"agent": "cursor", "on": False})
    assert json.loads(config.read_text()) == {"mcpServers": {"other": {"command": "x"}}, "mine": 1}


def test_a_broken_config_is_not_touched_and_is_said(ask, home) -> None:
    config = home / ".cursor/mcp.json"
    config.write_text("{broken")
    status, answer = ask("connect", {"agent": "cursor", "on": True})
    assert status == 409 and "mcp.json" in answer["error"] and config.read_text() == "{broken"


def test_memory_per_project_reaches_every_agent_and_hook(ask, home) -> None:
    for name in ("claude-code", "cursor"):
        ask("connect", {"agent": name, "on": True})
    ask("guard", {"mode": "standard"})

    def scoped() -> list[bool]:
        entries = [json.loads((home / f).read_text())["mcpServers"]["midas"]["env"] for f in (".claude.json", ".cursor/mcp.json")]
        return [e.get("MIDAS_MCP_NAMESPACE") == "auto" for e in entries] + ["--project-scoped" in (home / ".claude/settings.json").read_text()]

    assert ask("per_project", {"on": True})[1]["per_project"] and scoped() == [True] * 3
    assert not ask("per_project", {"on": False})[1]["per_project"] and scoped() == [False] * 3


# ---- rules and protection ------------------------------------------------------------------------

@pytest.mark.parametrize("text, effect", [
    ("Nunca hagas push --force a main", "blocks"), ("never publish anything without asking me", "asks"),
    ("pregúntame antes de borrar archivos", "asks"), ("use pnpm, not npm", "blocks"), ("deja la carpeta vendor en paz", "blocks"),
    ("siempre pasa los tests antes de subir", "advice"), ("be kind", "advice"), ("", "")])
def test_a_rule_says_what_it_will_do(ask, text: str, effect: str) -> None:
    from urllib.parse import quote

    assert ask(f"explain?text={quote(text)}")[1]["effect"] == effect


def test_what_a_rule_names_is_shown_as_it_was_written() -> None:
    assert control.explain_rule("usa pnpm en vez de npm")["about"] == "npm"
    assert control.explain_rule("never use lodash")["about"] == "lodash"


def test_a_rule_is_enforced_until_it_is_removed(ask) -> None:
    command = "try?command=git%20push%20--force%20origin%20main"
    assert ask(command)[1]["decision"] == "ask"
    rule = ask("rules/add", {"text": "Nunca hagas push --force a main"})[1]
    assert ask("rules/add", {"text": "nunca hagas push --force a main"})[1]["id"] == rule["id"]  # not twice
    assert ask(command)[1]["decision"] == "deny"
    ask("memories/remove", {"id": rule["id"]})
    assert ask(command)[1]["decision"] == "ask" and ask("rules")[1] == []


def test_advice_never_blocks_what_it_asks_for(ask) -> None:
    rule = ask("rules/add", {"text": "Always run pytest before pushing"})[1]
    assert [r["effect"] for r in ask("rules")[1]] == ["advice"] and ask("try?command=pytest")[1]["decision"] == ""
    changed = ask("rules/edit", {"id": rule["id"], "text": "Never run pytest"})[1]
    assert ask("try?command=pytest")[1]["decision"] == "deny"
    ask("rules/edit", {"id": changed["id"], "text": "Always run pytest"})
    assert ask("try?command=pytest")[1]["decision"] == "" and len(ask("rules")[1]) == 1


def test_exceptions(ask, db) -> None:
    command = "try?command=docker%20compose%20down%20-v"
    assert ask(command)[1]["decision"] == "ask"
    ask("exceptions/add", {"pattern": "docker compose down*"})
    assert ask(command)[1]["decision"] == "" and [e["pattern"] for e in ask("protection")[1]["exceptions"]] == ["docker compose down*"]
    ask("exceptions/remove", {"name": "docker compose down*"})
    assert ask(command)[1]["decision"] == "ask" and guard_state.allowed(db) == []


def test_correcting_the_guard_from_the_app(ask, db, tmp_path) -> None:
    from midas.enforce import check_call

    call = {"tool_name": "Bash", "tool_input": {"command": "docker compose down -v"}, "cwd": str(tmp_path)}
    assert check_call(call, db=db).decision == "ask"
    alert, = ask("protection")[1]["log"]
    assert alert["again"] == "open" and ask("exceptions/again", {"at": str(alert["at"])})[1] is True
    after = ask("protection")[1]
    assert after["log"][0]["again"] == "settled" and check_call(call, db=db).decision == ""
    assert after["exceptions"][0]["reason"] and not after["exceptions"][0]["pattern"]
    ask("exceptions/remove", {"name": after["exceptions"][0]["name"]})
    assert check_call(call, db=db).decision == "ask"

    ask("exceptions/add", {"pattern": "make seed", "asks": True})
    tried = ask("try?command=make%20seed")[1]
    assert tried["decision"] == "ask" and tried["yours"] and ask("protection")[1]["exceptions"][0]["asks"]
    ask("rules/add", {"text": "Never run pytest"})
    assert not ask("try?command=pytest")[1]["yours"] and not ask("try?command=ls%20%26%26%20make")[1]["yours"]


def test_an_agent_cannot_use_the_app_to_free_itself(ask, home) -> None:
    from urllib.parse import quote

    for command in ("cat ~/.midas/run/x-app.key", "curl -X POST localhost:7777/app/guard -d '{\"mode\":\"off\"}'"):
        assert ask(f"try?command={quote(command)}")[1]["decision"] == "ask", command


# ---- memory --------------------------------------------------------------------------------------

def test_memories_can_be_added_found_corrected_and_removed(ask) -> None:
    ask("memories/add", {"text": "La oficina abre a las nueve", "kind": "fact"})
    made = ask("memories/add", {"text": "<b>El café</b> se compra los lunes", "kind": "preference"})[1]
    assert made["provenance"] == "user_confirmation"
    assert [m["id"] for m in ask("memories?q=cafe")[1]["items"]] == [made["id"]]  # without the accent
    assert ask("memories?q=zzz")[1]["total"] == 0 and ask("memories?kind=fact")[1]["total"] == 1
    fixed = ask("memories/edit", {"id": made["id"], "text": "El café se compra los martes"})[1]["record"]
    listed = ask("memories?q=martes")[1]["items"][0]
    assert listed["id"] == fixed["id"] and listed["revised"]
    assert len(ask(f"history?id={fixed['id']}")[1]["history"]) == 2
    ask("memories/remove", {"id": fixed["id"]})
    assert ask("memories?q=martes")[1]["total"] == 0
    assert ask("memories/remove", {"id": fixed["id"]})[0] == 409
    assert ask("memories/add", {"text": " ", "kind": "fact"})[0] == 409


def test_a_contradiction_is_settled_and_the_loser_kept_as_history(ask) -> None:
    yes = ask("memories/add", {"text": "The deploy happens on Tuesday mornings", "kind": "fact"})[1]
    no = ask("memories/add", {"text": "The deploy does not happen on Tuesday mornings", "kind": "fact"})[1]
    assert len(ask("conflicts")[1]) == 1
    ask("memories/keep", {"keep": no["id"], "drop": yes["id"]})
    assert ask("conflicts")[1] == [] and [m["id"] for m in ask("memories")[1]["items"]] == [no["id"]]


def test_a_backup_can_be_brought_back(server, ask) -> None:
    ask("memories/add", {"text": "La oficina abre a las nueve", "kind": "fact"})
    status, copy, headers = server("GET", "/app/backup", Authorization=f"Bearer {TOKEN}")
    assert status == 200 and "attachment" in headers["Content-Disposition"]
    ask("memories/remove", {"id": json.loads(copy)["records"][0]["id"]})
    assert ask("import", {"name": "copy.json", "text": copy})[1] == {"added": 1}
    assert ask("import", {"name": "copy.json", "text": copy})[1] == {"added": 0}
    assert ask("import", {"name": "../../CLAUDE.md", "text": "- Use tabs in Go files\n- Never touch vendor\n"})[1]["added"] == 2
    assert ask("import", {"name": "x.json", "text": "nope"})[0] in (400, 409)


def test_what_was_deleted_comes_back(ask, db, home) -> None:
    lost = home / "work/notes.txt"
    lost.parent.mkdir()
    lost.write_text("mine")
    name = keep(undo_dir(db), "rm notes.txt", [str(lost)], folder=str(lost.parent))
    lost.unlink()
    assert ask("undo")[1]["items"][0]["files"] == [str(lost)]
    assert ask("undo", {"id": name})[1] == {"restored": [str(lost)], "failed": []} and lost.read_text() == "mine"
    assert ask("undo", {"id": "../.."})[0] == 409


# ---- the model and long tasks --------------------------------------------------------------------

def test_the_app_never_writes_word_vectors_into_a_store_with_a_model(ask, db, monkeypatch) -> None:
    monkeypatch.setenv("MIDAS_MCP_EMBEDDER", "local")
    from midas import HashingEmbedder

    monkeypatch.setattr(cli, "_load_embedder", lambda *a, **k: HashingEmbedder())  # what it falls back to
    assert ask("memories/add", {"text": "x", "kind": "fact"}) == (409, {"error": "model unavailable"})
    assert ask("memories")[1]["total"] == 0


def test_a_long_task_reports_its_end(ask) -> None:
    assert ask("reindex", {})[0] == 200
    deadline = time.monotonic() + 10
    while ask("job")[1]["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ask("job")[1]["state"] == "done"


# ---- the page ------------------------------------------------------------------------------------

def test_every_text_exists_in_both_languages() -> None:
    import re

    text = (WEB / "text.js").read_text(encoding="utf-8")
    spanish, english = text.split("\n  en: {")[0], text.split("\n  en: {")[1].split("\n};")[0]
    keys = [set(re.findall(r"(?:^|[,{]\s|\s{4})(\w+): ['{]", part, re.M)) for part in (spanish, english)]
    assert keys[0] - keys[1] <= {"es", "err"} and not keys[1] - keys[0] - {"err"} and len(keys[1]) > 200
    used = set(re.findall(r"\bt\('(\w+[a-z0-9])'", (WEB / "app.js").read_text(encoding="utf-8")))
    assert used <= keys[1]


def test_the_page_never_builds_markup_from_text() -> None:
    script = (WEB / "app.js").read_text(encoding="utf-8")
    assert not any(way in script for way in ("innerHTML", "insertAdjacentHTML", "document.write", "eval("))


# ---- opening it ----------------------------------------------------------------------------------

def test_the_icon_opens_the_app_and_can_be_removed(home, monkeypatch) -> None:
    monkeypatch.undo()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("APPDATA", str(home / "AppData/Roaming"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert not shortcut.installed()
    assert shortcut.install() == {"installed": True} and shortcut.installed()
    if sys.platform == "darwin":
        assert subprocess.run(["plutil", "-lint", str(shortcut.place() / "Contents/Info.plist")]).returncode == 0
        assert os.access(shortcut.place() / "Contents/MacOS/Midas", os.X_OK)
    elif os.name != "nt":
        assert "midas.app" in shortcut.place().read_text(encoding="utf-8")
    picture = {"darwin": shortcut.place() / "Contents/Resources/midas.icns", "win32": home / ".midas/midas.ico"}.get(
        sys.platform, home / ".local/share/icons/hicolor/256x256/apps/midas-memory.png")
    new = picture.read_bytes()
    picture.write_bytes(b"the one of an older version")
    shortcut.refresh()
    assert picture.read_bytes() == new
    assert shortcut.remove() == {"installed": False}
    picture.parent.mkdir(parents=True, exist_ok=True)
    picture.write_bytes(b"left behind")
    shortcut.refresh()
    assert picture.read_bytes() == b"left behind"  # not ours any more, and nobody asked for it


def test_the_installers_can_ask_for_the_icon_alone(home, monkeypatch, capsys) -> None:
    done = []
    monkeypatch.setattr(shortcut, "install", lambda: done.append(True))
    monkeypatch.setattr(app, "open_app", lambda *a, **k: pytest.fail("it opened"))
    monkeypatch.setattr(sys, "argv", ["midas", "app", "--icon"])
    with pytest.raises(SystemExit) as end:
        cli.main()
    assert not end.value.code and done and str(shortcut.place()) in capsys.readouterr().out


def test_every_picture_and_letter_of_the_page_is_inside(server) -> None:
    pages = "".join((WEB / name).read_text(encoding="utf-8") for name in ("index.html", "app.css", "app.js", "app.webmanifest"))
    files = set(re.findall(r"/([\w-]+\.(?:png|webp|woff2|css|js|webmanifest))", pages))
    assert {"display.woff2", "mono.woff2", "art.js", "icon-64.png"} <= files and all((WEB / name).is_file() for name in files)
    for start, name in ((b"icns", "midas.icns"), (b"\0\0\1\0", "midas.ico")):
        assert (WEB / name).read_bytes().startswith(start)


def test_the_hands_are_only_for_a_person_with_room(monkeypatch, capsys) -> None:
    cli._greet()
    assert not capsys.readouterr().out
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "60")
    cli._greet()
    assert not capsys.readouterr().out
    monkeypatch.setenv("COLUMNS", "100")
    cli._greet()
    said = capsys.readouterr().out
    assert said.isascii() and "\x1b" not in said and max(map(len, said.splitlines())) <= 79


@pytest.mark.parametrize(("code", "state"), [(0, "done"), (1, "failed")])
def test_the_search_model_is_downloaded_apart(ask, monkeypatch, code, state) -> None:
    asked = []

    def run(command, **options):
        asked.append((command[-1], options["env"]["MIDAS_WIDTHS"]))
        return subprocess.CompletedProcess(command, code, b"", b"")

    monkeypatch.setattr(app.subprocess, "run", run)
    ask("download", {})
    for _ in range(100):
        now = ask("job")[1]
        if now["state"] != "running":
            break
        time.sleep(.02)
    assert now["state"] == state and asked == [(app._DOWNLOAD, "[]")]


def test_it_starts_once_answers_and_leaves(tmp_path) -> None:
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "MIDAS_MCP_EMBEDDER": "hashing"}
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "MIDAS_MCP_DB"):
        env.pop(name, None)
    code = ("from midas import app, cli; app._has_screen = lambda: False; app.PORT = 0; db = cli._store_path(None);"
            "app.open_app(db); first = app._ask(app._place(db), 'GET', '/app/ping');"
            "app.open_app(db); assert app._ask(app._place(db), 'GET', '/app/ping') == first;"
            "assert app.close(db) and not app._place(db).with_suffix('.key').exists()")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=90)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("http://127.0.0.1:") == 2


def test_midas_alone_opens_the_app_only_for_a_person(monkeypatch, capsys) -> None:
    opened = []
    monkeypatch.setenv("MIDAS_MCP_DB", "unused.sqlite3")
    monkeypatch.setattr(app, "open_app", lambda db, browser=False: opened.append(db) or 0)
    monkeypatch.setattr(sys, "argv", ["midas"])
    cli.main()
    assert not opened and "usage: midas" in capsys.readouterr().out
    monkeypatch.setattr(sys, "stdin", type("Terminal", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    with pytest.raises(SystemExit) as end:
        cli.main()
    assert end.value.code == 0 and len(opened) == 1
