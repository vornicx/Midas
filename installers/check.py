"""Is Midas installed, as a person and their agents would find it? Uses nothing from Midas itself.

    python installers/check.py installed VERSION   |   python installers/check.py removed
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
BIN = HOME / ".local" / "bin"
EXE = ".exe" if os.name == "nt" else ""


def new_path() -> str:
    """The PATH a program opened now would get, not the one of this process."""
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return winreg.QueryValueEx(key, "Path")[0]
    env = {"HOME": str(HOME), "PATH": "/usr/bin:/bin"}
    terminal = [os.environ.get("SHELL", "/bin/zsh"), "-lic", "echo $PATH"]
    return subprocess.run(terminal, capture_output=True, text=True, env=env, check=False).stdout


def icon() -> Path:
    return HOME / "Applications/Midas.app" if sys.platform == "darwin" else \
        Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Midas.lnk"


def ask_agent() -> tuple[str, str]:
    """What a client does: start the server and save something, then ask for it in another session."""
    env = {**os.environ, "MIDAS_MCP_EMBEDDER": "hashing"}

    def session(name: str, arguments: dict) -> tuple[str, str]:
        with subprocess.Popen([str(BIN / f"midas-mcp{EXE}")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              env=env, encoding="utf-8") as agent:
            def say(message: dict) -> None:
                agent.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
                agent.stdin.flush()

            say({"id": 1, "method": "initialize", "params": {
                "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "check", "version": "1"}}})
            version = json.loads(agent.stdout.readline())["result"]["serverInfo"]["version"]
            say({"method": "notifications/initialized"})
            say({"id": 2, "method": "tools/call", "params": {"name": name, "arguments": arguments}})
            content = json.loads(agent.stdout.readline())["result"]["content"]
            agent.stdin.close()
            return version, " ".join(part["text"] for part in content)

    session("remember", {"content": "Deploys happen on Tuesday.", "kind": "fact"})
    return session("recall", {"query": "deploys"})


def app_answers() -> str:
    """Open it by its icon, like a person, and see whether it is there."""
    if os.name == "nt":
        os.startfile(icon())
    else:
        subprocess.run(["open", str(icon())], check=True)
    for _ in range(120):
        for place in (HOME / ".midas/run").glob("*-app.json"):
            try:
                return f"port {json.loads(place.read_text(encoding='utf-8'))['port']}"
            except (OSError, ValueError):
                pass  # it is still writing it
        time.sleep(0.5)
    return ""


def check(what: str, ok: bool) -> None:
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        raise SystemExit(1)


def main() -> None:
    if sys.argv[1] == "removed":
        check("the commands are gone", not any((BIN / f"{name}{EXE}").exists() for name in ("midas", "midas-mcp")))
        check("the icon is gone", not icon().exists())
        check("the memory is kept", (HOME / ".midas/memory.sqlite3").is_file())
        return
    version = sys.argv[2]
    midas = str(BIN / f"midas{EXE}")
    said = subprocess.run([midas, "--version"], capture_output=True, text=True, check=False).stdout.strip()
    check(f"midas --version: {said}", said == f"midas {version}")
    check("a new terminal finds it", str(BIN).lower() in new_path().lower())
    update = subprocess.run([midas, "update", "--dry-run"], capture_output=True, text=True, check=False).stdout.strip()
    check(update, "tool upgrade midas-memory" in update)
    check("its icon is there", icon().exists())
    server, found = ask_agent()
    check(f"an agent remembers across sessions, with {server}", server == version and "Tuesday" in found)
    where = app_answers()
    check(f"the app opens from its icon: {where}", bool(where))


if __name__ == "__main__":
    main()
