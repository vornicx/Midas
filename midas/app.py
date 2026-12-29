"""The Midas app: everything Midas does, in a window, without commands.

`midas` (or its icon) opens it. A small server on this computer, reachable only from it and only with a
key that lives in the user's private folder, shows the pages in `midas/web` and calls `midas.control`.
It starts when the app is opened and leaves by itself when nobody is looking at it.
"""
from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import cli, control, guard_state, inspector, shortcut

PORT = 7777
IDLE_SECONDS = 15 * 60
WEB = Path(__file__).parent / "web"
_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
          ".js": "text/javascript; charset=utf-8", ".png": "image/png", ".woff2": "font/woff2",
          ".webmanifest": "application/manifest+json"}
_POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; connect-src 'self'; "
           "manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


# ---- the embedding model, only when something needs it -------------------------------------------

class Model:
    """Loads in the background, because it takes seconds and most of the app does without it."""

    def __init__(self, db: str) -> None:
        self.db, self.state, self.error = db, "idle", ""
        self._embedder: Any = None
        self._lock = threading.Lock()

    def get(self) -> Any:
        with self._lock:
            if self._embedder is None:
                self.state = "loading"
                try:
                    found = cli._load_embedder(self.db)
                    if type(found).__name__ == "HashingEmbedder" and cli._embedder_choice(self.db).lower() != "hashing":
                        # Its vectors would be invisible to the agents.
                        raise control.Refused("model unavailable")
                    self._embedder, self.state = found, "ready"
                except Exception as exc:
                    self.state, self.error = "failed", str(exc)
                    raise control.Refused("model unavailable") from exc
            return self._embedder

    def warm(self) -> None:
        if self.state in ("idle", "failed"):
            self.state = "loading"
            threading.Thread(target=self._quietly, daemon=True).start()

    def _quietly(self) -> None:
        try:
            self.get()
        except control.Refused:
            pass  # `state` says so

    def forget(self) -> None:
        with self._lock:
            self._embedder, self.state = None, "idle"

    def __getattr__(self, name: str) -> Any:  # stands in for the embedder
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.get(), name)


# ---- long tasks ----------------------------------------------------------------------------------

class Jobs:
    """One at a time, with progress the page can ask for."""

    def __init__(self) -> None:
        self.now: dict[str, Any] = {"name": "", "state": "idle", "done": 0, "total": 0, "error": ""}
        self._lock = threading.Lock()

    def start(self, name: str, work: Callable[[Callable[[int, int], None]], None]) -> None:
        with self._lock:
            if self.now["state"] == "running":
                raise control.Refused("another task is still running")
            self.now = {"name": name, "state": "running", "done": 0, "total": 0, "error": ""}

        def progress(done: int, total: int) -> None:
            self.now = {**self.now, "done": done, "total": total}

        def run() -> None:
            try:
                work(progress)
                self.now = {**self.now, "state": "done"}
            except Exception as exc:
                self.now = {**self.now, "state": "failed", "error": str(exc)}

        threading.Thread(target=run, daemon=True).start()


# ---- the server ----------------------------------------------------------------------------------

_DOWNLOAD = ("import json, os; from midas.embeddings import HashingEmbedder, mcp_embeddings; "
             "raise SystemExit(isinstance(mcp_embeddings(widths=json.loads(os.environ['MIDAS_WIDTHS']))[0], HashingEmbedder))")


class _Server(inspector.Server):
    allow_reuse_address = os.name != "nt"  # on Windows it would let two programs share the port


def _handler(db: str, token: str) -> type:
    from .memory import Memory
    from .sqlite_store import SQLiteStore

    model, jobs = Model(db), Jobs()
    mem = Memory(store=SQLiteStore(db), embedder=model)
    changing = threading.Lock()  # one change to the agents' files at a time

    def model_state() -> dict[str, Any]:
        return {**control.model_info(db), "state": model.state}

    def reindex(progress: Callable[[int, int], None]) -> None:
        embedder = cli._load_embedder(db, current=True)
        if type(embedder).__name__ == "HashingEmbedder" and cli._embedder_choice(db).lower() != "hashing":
            raise control.Refused("model unavailable")
        control.reindex(db, embedder, progress)
        model.forget()

    def update(_progress: Callable[[int, int], None]) -> None:
        done = subprocess.run(cli._update_command(), capture_output=True, text=True, errors="replace", timeout=1800)
        if done.returncode:
            tail = (done.stderr or done.stdout or "").strip().splitlines()
            raise control.Refused(tail[-1] if tail else "the installer failed")

    def download(_progress: Callable[[int, int], None]) -> None:
        # Apart, so the memory the models take is given back.
        done = subprocess.run([sys.executable, "-P", "-c", _DOWNLOAD], capture_output=True, timeout=3600, env={
            **os.environ, "MIDAS_MCP_EMBEDDER": cli._embedder_choice(db),
            "MIDAS_WIDTHS": json.dumps(sorted(cli._stored_widths(db)))})
        if done.returncode:
            raise control.Refused("model unavailable")
        model.forget()

    def job(name: str, work: Callable[..., None]) -> dict[str, Any]:
        jobs.start(name, work)
        return jobs.now

    def said(action: Callable[[], Any]) -> dict[str, Any]:
        with changing:
            action()
        return control.overview(db, mem, model_state())

    def memories(q: dict[str, str]) -> dict[str, Any]:
        text = q.get("q", "")
        by_meaning = cli._embedder_choice(db).lower() != "hashing"  # word vectors only repeat the word search, worse
        if text and by_meaning and model.state != "ready" and control.model_info(db)["ready"]:
            model.warm()
        return {**control.memories(mem, q=text, kind=q.get("kind", ""), project=q.get("project", ""),
                                   offset=max(0, int(q.get("offset", 0))), ranked=by_meaning and model.state == "ready"),
                "model": model.state if by_meaning else "ready"}

    def warm(_body: dict[str, Any]) -> dict[str, Any]:
        model.warm()
        return model_state()

    def removed(record_id: str) -> dict[str, Any]:
        out = inspector.api_forget(mem, record_id)
        if not out["ok"]:
            raise control.Refused("it is no longer there")
        return out

    def corrected(b: dict[str, Any]) -> dict[str, Any]:
        out = inspector.api_correct(mem, b["id"], b["text"])
        if not out["ok"]:
            raise control.Refused(out["error"])
        return out


    reads: dict[str, Callable[[dict[str, str]], Any]] = {
        "overview": lambda q: control.overview(db, mem, model_state()),
        "protection": lambda q: control.protection(db),
        "rules": lambda q: control.rules(db, mem),
        "explain": lambda q: control.explain_rule(q.get("text", "")),
        "try": lambda q: control.try_command(db, q.get("command", ""), q.get("folder", "")),
        "memories": memories,
        "conflicts": lambda q: inspector.api_conflicts(mem),
        "pending": lambda q: inspector.api_loops(mem),
        "history": lambda q: inspector.api_record(mem, q.get("id", "")),
        "undo": lambda q: control.undo_list(db),
        "integrity": lambda q: {k: v for k, v in inspector.api_audit_chain(mem, limit=1).items() if k != "tail"},
        "job": lambda q: jobs.now,
        "icon": lambda q: {"installed": shortcut.installed()},
    }
    writes: dict[str, Callable[[dict[str, Any]], Any]] = {
        "connect": lambda b: said(lambda: control.connect(db, b["agent"], b["on"] is True)),
        "guard": lambda b: said(lambda: control.set_guard(db, b["mode"])),
        "capture": lambda b: said(lambda: control.set_capture(db, b["on"] is True)),
        "per_project": lambda b: said(lambda: control.set_per_project(db, b["on"] is True)),
        "rules/add": lambda b: control.add_rule(db, mem, b["text"], b.get("project", "")),
        "rules/edit": lambda b: control.edit_rule(mem, b["id"], b["text"]),
        "exceptions/add": lambda b: guard_state.allow(db, b["pattern"], b.get("folder", ""), ask=b.get("asks") is True),
        "exceptions/again": lambda b: guard_state.allow_again(db, float(b["at"])),
        "exceptions/remove": lambda b: guard_state.disallow(db, b["name"]),
        "memories/add": lambda b: control.add_memory(mem, b["text"], b["kind"]),
        "memories/edit": corrected,
        "memories/remove": lambda b: removed(b["id"]),
        "memories/keep": lambda b: control.keep_one(mem, b["keep"], b["drop"]),
        "pending/close": lambda b: inspector.api_close_loop(mem, b["id"], b.get("text", "")),
        "import": lambda b: {"added": control.import_file(db, b["name"], b["text"])},
        "undo": lambda b: control.undo(db, b["id"]),
        "model": warm,
        "reindex": lambda b: job("reindex", reindex),
        "download": lambda b: job("download", download),
        "update/check": lambda b: _check_updates(),
        "update": lambda b: job("update", update),
        "icon": lambda b: shortcut.install() if b["on"] is True else shortcut.remove(),
    }

    class App(inspector._make_handler(mem, db=db, token=token)):
        seen = time.monotonic()
        again = False  # start the installed version once this one has left

        def _get(self) -> None:
            App.seen = time.monotonic()
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/inspector":
                self.path = "/"
                return super()._get()
            if url.path == "/app/ping":
                from . import __version__

                return self._json({"app": "midas", "version": __version__})
            if url.path == "/app/backup":
                return self._file(control.backup(db).encode(), "application/json",
                                  f"midas-{time.strftime('%Y-%m-%d')}.json")
            if (read := reads.get(url.path.removeprefix("/app/"))) and url.path.startswith("/app/"):
                return self._try(lambda: read(q))
            if url.path.startswith("/api/"):
                return super()._get()
            name = url.path.strip("/") or "index.html"
            path = WEB / name
            if "/" in name or name.startswith(".") or path.suffix not in _TYPES or not path.is_file():
                return self._json({"error": "not found"}, 404)
            self._file(path.read_bytes(), _TYPES[path.suffix])

        def _post(self) -> None:
            App.seen = time.monotonic()
            path = urlparse(self.path).path
            if path == "/app/ticket":
                return self._json({"ticket": self.ticket()})
            if path in ("/app/quit", "/app/restart"):
                App.again = path == "/app/restart"
                self._json({"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            write = writes.get(path.removeprefix("/app/")) if path.startswith("/app/") else None
            if write is None:
                return super()._post()
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if not isinstance(body, dict) or not all(isinstance(v, (str, bool)) for v in body.values()):
                raise ValueError("expected an object of texts and switches")
            self._try(lambda: write(body))

        def _try(self, action: Callable[[], Any]) -> None:
            try:
                self._json(action())
            except (control.Refused, OSError, RuntimeError) as exc:
                self._json({"error": str(exc)}, 409)

        def _file(self, body: bytes, ctype: str, download: str = "") -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", _POLICY)
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    App.jobs = jobs
    return App


def _check_updates() -> dict[str, Any]:
    from midas_mcp.updates import check_updates

    return check_updates(force=True)


def _find_programs() -> None:
    """An app started from an icon gets a bare PATH on macOS and Linux, without the agents' commands. On
    Windows, one started by the installer gets the PATH from before it."""
    if os.name == "nt":
        import winreg

        parts = os.environ.get("PATH", "").split(os.pathsep)
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                parts += winreg.ExpandEnvironmentStrings(winreg.QueryValueEx(key, "Path")[0]).split(os.pathsep)
        except OSError:
            pass  # this user has no PATH of their own
        os.environ["PATH"] = os.pathsep.join(dict.fromkeys(p for p in parts if p))
        return
    home = Path.home()
    found = os.environ.get("PATH", "").split(os.pathsep)
    try:
        shell = os.environ.get("SHELL") or "/bin/sh"
        out = subprocess.run([shell, "-lic", 'printf "\\n%s" "$PATH"'], capture_output=True, text=True, timeout=5,
                             stdin=subprocess.DEVNULL, start_new_session=True).stdout
        found += out.strip().split("\n")[-1].split(os.pathsep)
    except (OSError, subprocess.SubprocessError):  # guess
        found += [str(home / ".local/bin"), "/opt/homebrew/bin", "/usr/local/bin", str(home / ".npm-global/bin")]
    os.environ["PATH"] = os.pathsep.join(dict.fromkeys(p for p in found if p.startswith("/")))


def run(db: str) -> int:
    """The server itself, until it is told to stop or nobody has looked at it for a while."""
    from midas_mcp import try_lock

    where = _place(db)
    with try_lock(where.with_suffix(".lock")) as mine:
        if not mine:
            return 0  # another one is starting or running
        _find_programs()
        cli._ensure_store(db)
        with contextlib.suppress(Exception):  # only a picture
            shortcut.refresh()
        token = _key(where)
        app = _handler(db, token)
        try:
            httpd = _Server(("127.0.0.1", PORT), app)
        except OSError:
            httpd = _Server(("127.0.0.1", 0), app)
        cli.client_config.write(where, json.dumps({"port": httpd.server_address[1], "pid": os.getpid()}))

        def leave_when_idle() -> None:
            while time.monotonic() - app.seen < IDLE_SECONDS or app.jobs.now["state"] == "running":
                time.sleep(5)
            httpd.shutdown()

        threading.Thread(target=leave_when_idle, daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            where.unlink(missing_ok=True)
            httpd.server_close()
    if app.again:
        _serve_apart(db, where)
    return 0


# ---- opening it ----------------------------------------------------------------------------------

def _place(db: str) -> Path:
    from midas_mcp import _endpoint, memory_db

    worker = _endpoint(memory_db(db))
    return worker.with_name(f"{worker.stem}-app.json")


def _key(where: Path) -> str:
    """Kept between runs, so a page left open or bookmarked works again."""
    path = where.with_suffix(".key")
    try:
        if len(found := path.read_text(encoding="utf-8").strip()) >= 32:
            return found
    except OSError:
        pass
    fresh = secrets.token_urlsafe(32)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as handle:
        handle.write(fresh)
    return fresh


def _ask(where: Path, method: str, path: str) -> dict[str, Any] | None:
    """Talk to the running app, or None if there is none."""
    try:
        port = json.loads(where.read_text(encoding="utf-8"))["port"]
        connection = HTTPConnection("127.0.0.1", int(port), timeout=3)
        try:
            connection.request(method, path, body="{}" if method == "POST" else None, headers={
                "Authorization": f"Bearer {_key(where)}", "Content-Type": "application/json"})
            response = connection.getresponse()
            answer = json.loads(response.read())
            return {**answer, "port": port} if response.status == 200 and isinstance(answer, dict) else None
        finally:
            connection.close()
    except (OSError, ValueError, KeyError, TypeError, HTTPException):
        return None


def _serve_apart(db: str, where: Path) -> subprocess.Popen:
    """A server that outlives the terminal or the icon that started it. Its last errors stay in a file."""
    detach: dict[str, Any] = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} \
        if os.name == "nt" else {"start_new_session": True}
    with where.with_suffix(".log").open("wb") as errors:
        return subprocess.Popen([sys.executable, "-P", "-m", "midas.app", "--serve", db], cwd=Path.home(),
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors, **detach)


def _start(db: str, where: Path) -> dict[str, Any]:
    from . import __version__

    running = _ask(where, "GET", "/app/ping")
    if running and running["version"] == __version__:
        return running
    if running:  # left over from before an update
        _ask(where, "POST", "/app/quit")
        deadline = time.monotonic() + 5
        while where.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
    server = _serve_apart(db, where)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and server.poll() in (None, 0):  # 0: another one was already starting
        if running := _ask(where, "GET", "/app/ping"):
            return running
        time.sleep(0.05)
    lines = where.with_suffix(".log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
    raise RuntimeError("the app could not start. " + (lines[-1] if lines else ""))


def close(db: str) -> bool:
    """Stop the app and forget its key. Whether there was anything to stop or forget."""
    where = _place(db)
    known = where.exists() or where.with_suffix(".key").exists()
    if known:
        _ask(where, "POST", "/app/quit")
        deadline = time.monotonic() + 5
        for path in (where.with_suffix(".key"), where.with_suffix(".log")):
            while path.exists():
                try:
                    path.unlink(missing_ok=True)
                except PermissionError:  # Windows, until the server has finished leaving
                    if time.monotonic() > deadline:
                        break
                    time.sleep(0.05)
    return known


def _window(url: str) -> list[str] | None:
    """How to open `url` in a window of its own, if a browser here can do that."""
    if sys.platform == "darwin":
        for name in ("Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium"):
            if any((root / f"{name}.app").is_dir() for root in (Path("/Applications"), Path.home() / "Applications")):
                return ["open", "-na", name, "--args", f"--app={url}"]
        return None
    if os.name == "nt":
        roots = [Path(r) for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA") if (r := os.getenv(v))]
        for tail in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe",
                     r"BraveSoftware\Brave-Browser\Application\brave.exe"):
            for root in roots:
                if (root / tail).is_file():
                    return [str(root / tail), f"--app={url}"]
        return None
    for name in ("google-chrome", "google-chrome-stable", "microsoft-edge", "brave-browser", "chromium", "chromium-browser"):
        if path := shutil.which(name):
            return [path, f"--app={url}"]
    return None


def _has_screen() -> bool:
    return os.name == "nt" or sys.platform == "darwin" or bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))


def open_app(db: str, *, browser: bool = False) -> int:
    """Start the app if it is not running, and show it."""
    where = _place(db)
    running = _start(db, where)
    ticket = _ask(where, "POST", "/app/ticket")
    if ticket is None:
        raise RuntimeError("the app stopped while it was opening")
    url = f"http://127.0.0.1:{running['port']}/?ticket={ticket['ticket']}"
    shown = False
    if _has_screen():
        command = None if browser else _window(url)
        try:
            if command:
                subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 **({} if os.name == "nt" else {"start_new_session": True}))
                shown = True
        except OSError:
            pass
        if not shown:
            import webbrowser

            shown = webbrowser.open(url)
    if sys.stdout is not None:  # none when it starts from an icon on Windows
        print("Midas is open." if shown else f"Open this link on this computer (it works once, for two minutes):\n  {url}")
    return 0


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--serve"]:
        raise SystemExit(run(args[1]))
    raise SystemExit(open_app(cli._store_path(None)))


if __name__ == "__main__":
    main()
