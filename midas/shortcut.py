"""An icon to open Midas like any other program: Start menu, Launchpad or the applications menu."""
from __future__ import annotations

import os
import plistlib
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

WEB = Path(__file__).parent / "web"
# Only what we wrote is ever removed.
_OURS = "midas.app"


def place() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Applications" / "Midas.app"
    if os.name == "nt":
        roaming = os.getenv("APPDATA") or str(Path.home() / "AppData/Roaming")
        return Path(roaming) / "Microsoft/Windows/Start Menu/Programs/Midas.lnk"
    return Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share") / "applications" / "midas-memory.desktop"


def _command() -> list[str]:
    python = Path(sys.executable)
    if os.name == "nt" and (quiet := python.with_name("pythonw.exe")).is_file():
        python = quiet  # no console window
    return [str(python), "-P", "-m", _OURS]


def _ours(app: Path) -> bool:
    """Whether a Mac application is the one we wrote, and not another with the same name."""
    script = app / "Contents/MacOS/Midas"
    return script.is_file() and _OURS.encode() in script.read_bytes()


def installed() -> bool:
    return place().exists()


def install() -> dict[str, object]:
    path = place()
    path.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        inside = path / "Contents"
        (inside / "MacOS").mkdir(parents=True, exist_ok=True)
        (inside / "Resources").mkdir(exist_ok=True)
        (inside / "Resources/midas.icns").write_bytes((WEB / "midas.icns").read_bytes())
        (inside / "Info.plist").write_bytes(plistlib.dumps({
            "CFBundleName": "Midas", "CFBundleIdentifier": "io.github.vornicx.midas", "CFBundleExecutable": "Midas",
            "CFBundleIconFile": "midas", "CFBundlePackageType": "APPL", "LSUIElement": True}))
        script = inside / "MacOS/Midas"
        script.write_text(f"#!/bin/sh\nexec {shlex.join(_command())}\n", encoding="utf-8")
        script.chmod(0o755)
    elif os.name == "nt":
        icon = Path.home() / ".midas" / "midas.ico"
        icon.parent.mkdir(parents=True, exist_ok=True)
        icon.write_bytes((WEB / "midas.ico").read_bytes())
        python, *args = _command()
        # The values travel in the environment, so no path can be read as code.
        script = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:MIDAS_LNK);$s.TargetPath=$env:MIDAS_EXE;"
                  "$s.Arguments=$env:MIDAS_ARGS;$s.IconLocation=$env:MIDAS_ICO;$s.Description='Midas';$s.Save()")
        done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True, text=True,
                              errors="replace", timeout=60, env={**os.environ, "MIDAS_LNK": str(path), "MIDAS_EXE": python,
                                                                 "MIDAS_ARGS": " ".join(args), "MIDAS_ICO": str(icon)})
        if done.returncode or not path.exists():
            raise RuntimeError("Windows did not let Midas create the icon")
    else:
        icon = path.parent.parent / "icons/hicolor/256x256/apps/midas-memory.png"
        icon.parent.mkdir(parents=True, exist_ok=True)
        icon.write_bytes((WEB / "icon-256.png").read_bytes())
        # In a desktop entry, quotes and backslashes inside quotes need a backslash, and % is doubled.
        command = " ".join('"' + "".join(f"\\{c}" if c in '"\\`$' else "%%" if c == "%" else c for c in part) + '"' for part in _command())
        path.write_text("[Desktop Entry]\nType=Application\nName=Midas\nComment=Memory and protection for your AI agents\n"
                        f"Exec={command}\nIcon=midas-memory\nTerminal=false\nCategories=Development;Utility;\n", encoding="utf-8")
    return {"installed": True}


def refresh() -> None:
    """After an update, the icon someone already has gets the new picture."""
    have, new = {"darwin": (place() / "Contents/Resources/midas.icns", "midas.icns"),
                 "win32": (Path.home() / ".midas/midas.ico", "midas.ico")}.get(
                     sys.platform, (place().parent.parent / "icons/hicolor/256x256/apps/midas-memory.png", "icon-256.png"))
    if sys.platform == "darwin" and not _ours(place()):
        return
    if installed() and have.is_file() and have.read_bytes() != (WEB / new).read_bytes():
        install()


def remove() -> dict[str, object]:
    path = place()
    if path.is_dir():
        if _ours(path):
            shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
    return {"installed": path.exists()}
