# The installers

`Midas-Setup.exe` and `Midas.dmg` do what `uv tool install "midas-memory[mcp,local]"` does, without a terminal or a
Python: they carry [uv](https://docs.astral.sh/uv/), which downloads Python and the latest Midas from PyPI. What they leave
is a normal uv installation, so `midas update` and the update button work as always. They also put the Midas icon among
the programs, and can remove everything again. The memory is always kept.

- `parts.py` downloads uv from PyPI, checks it against the SHA-256 written there, and takes the icons from `midas/web`.
- `windows/midas.iss` is an [Inno Setup](https://jrsoftware.org/isinfo.php) script. It installs for the current user only.
- `macos/` holds a small AppleScript app (`midas.applescript`) over a shell script that does the work (`install.sh`).
- `check.py` proves an installation from outside: the commands, an agent that remembers, the app and its icon.

`.github/workflows/installers.yml` builds both, and installs and removes them on real Windows and macOS machines. They
are not signed; see [Install](../docs/INSTALL.md).
