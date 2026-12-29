"""Editing other programs' config files: nothing the user wrote may be lost, whatever shape it has."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import pytest

from midas import cli, client_config
from midas.hooks import install_claude_hook, uninstall_claude_hook
from tests.test_cli import _sandbox_client_paths


@pytest.fixture
def home(tmp_path, monkeypatch):
    _sandbox_client_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "DEFAULT_DB", str(tmp_path / ".midas/memory.sqlite3"))
    monkeypatch.setattr(cli.shutil, "which", lambda exe: None)
    for name in ("MIDAS_MCP_DB", "MIDAS_MCP_EMBEDDER", "CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def _init(**options) -> int:
    return cli.cmd_init(argparse.Namespace(**{"db": None, "dry_run": False, "all": False, **options}))


def _cursor(home, config) -> object:
    path = home / ".cursor/mcp.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(config if isinstance(config, str) else json.dumps(config), encoding="utf-8")
    return path


def _entry(path) -> dict:
    return client_config.load(path)[0]["mcpServers"]["midas"]


CUSTOM = {"command": "/opt/bin/midas-mcp", "timeout": 9, "env": {
    "MIDAS_MCP_EMBEDDER": "multilingual", "MIDAS_MCP_MAX_RECORDS": "5000", "OTHER": "x"}}


def test_init_keeps_hand_made_settings_and_the_first_backup(home) -> None:
    path = _cursor(home, {"mcpServers": {"midas": CUSTOM}})
    original = path.read_text()
    _init()
    _init(project_scoped=True)
    entry = _entry(path)
    assert entry["command"] == "/opt/bin/midas-mcp" and entry["timeout"] == 9
    assert entry["env"] == {**CUSTOM["env"], "MIDAS_MCP_CLIENT": "cursor", "MIDAS_MCP_NAMESPACE": "auto"}
    assert (home / ".cursor/mcp.json.midas-bak").read_text() == original
    copies = len(list(path.parent.iterdir()))
    _init()
    assert len(list(path.parent.iterdir())) == copies  # nothing changed, nothing written
    _init(force=True)
    assert _entry(path)["command"] == "midas-mcp"


def test_init_leaves_an_entry_that_points_to_a_url(home, capsys) -> None:
    path = _cursor(home, {"mcpServers": {"midas": {"url": "http://127.0.0.1:7077/mcp"}}})
    _init(json=True)
    receipt = json.loads(capsys.readouterr().out)
    assert _entry(path) == {"url": "http://127.0.0.1:7077/mcp"} and "Cursor" in receipt["warnings"][0]


COMMENTED = '''// my editor
{
  "theme": "dark", // the good one
  "mcpServers": {
    "other": {"command": "x", "args": ["// not a comment", "a,}"]}, // keep
  },
}
'''


def test_comments_survive_init_and_uninstall(home) -> None:
    path = _cursor(home, COMMENTED)
    _init()
    assert _entry(path)["command"] == "midas-mcp"
    for kept in ("// my editor", "// the good one", '"// not a comment"', "// keep"):
        assert kept in path.read_text()
    cli.cmd_uninstall(argparse.Namespace(db=None, purge=False))
    left = client_config.load(path)[0]
    assert left["mcpServers"] == {"other": {"command": "x", "args": ["// not a comment", "a,}"]}}
    assert left["theme"] == "dark" and "// keep" in path.read_text()


@pytest.mark.parametrize("text", [
    "{}", "", "\ufeff{}", '{"mcpServers": null}', '{ /* empty */ }', '{"mcpServers": null, // later\n}'])
def test_every_readable_shape_is_wired(home, text: str) -> None:
    path = _cursor(home, text)
    _init()
    assert _entry(path)["command"] == "midas-mcp"


@pytest.mark.parametrize("text", ["[]", "null", '{"mcpServers": []}', "{broken", '{"mcpServers": ["midas"]}'])
def test_an_unexpected_file_is_left_alone_and_does_not_stop_the_rest(home, text: str, capsys) -> None:
    path = _cursor(home, text)
    gemini = home / ".gemini/settings.json"
    gemini.parent.mkdir()
    gemini.write_text("{}")
    assert _init() == 0
    assert path.read_text() == text and _entry(gemini)
    assert '"midas": {"command": "midas-mcp"' in capsys.readouterr().out  # the block to paste
    assert cli.cmd_status(argparse.Namespace(db=None)) == 0
    assert cli.cmd_uninstall(argparse.Namespace(db=None, purge=False)) == 0


def test_non_ascii_text_of_other_servers_is_kept(home) -> None:
    path = _cursor(home, '{"mcpServers": {"x": {"command": "C:/Users/Muñoz/í.exe"}}}')
    _init()
    assert "C:/Users/Muñoz/í.exe" in path.read_text(encoding="utf-8")


def test_wired_means_an_entry_not_the_word_midas(home) -> None:
    (home / ".claude.json").write_text(json.dumps({
        "projects": {"/home/u/midas": {}}, "mcpServers": {"midas-touch": {"command": "x"}}}))
    assert cli._wired_clients() == []


def test_a_relative_store_is_written_as_an_absolute_path(home, monkeypatch) -> None:
    monkeypatch.chdir(home)
    path = _cursor(home, "{}")
    _init(db="memories.db")
    assert _entry(path)["env"]["MIDAS_MCP_DB"] == str(home / "memories.db")
    assert _init(db=":memory:") == 1


def test_clis_reuse_the_existing_entry_and_survive_a_broken_one(home, monkeypatch, capsys) -> None:
    config = home / "claude"
    config.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))
    (config / ".claude.json").write_text(json.dumps({"mcpServers": {"midas": CUSTOM}}))
    cursor = _cursor(home, "{}")
    monkeypatch.setattr(cli.shutil, "which", lambda exe: f"/bin/{exe}" if exe in ("claude", "codex") else None)
    calls = []

    def run(cmd, **_):
        cmd = [Path(cmd[0]).name, *cmd[1:]]  # Windows runs the resolved path
        calls.append(cmd)
        if cmd[0] == "codex":
            raise OSError("cannot execute")
        return argparse.Namespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", run)
    _init(project_scoped=True, claude_hook=True, json=True)
    receipt = json.loads(capsys.readouterr().out)
    added = next(c for c in calls if c[:3] == ["claude", "mcp", "add"])
    assert added[-1] == "/opt/bin/midas-mcp" and "MIDAS_MCP_MAX_RECORDS=5000" in added
    assert calls.index(["claude", "mcp", "remove", "midas", "-s", "user"]) < calls.index(added)
    assert any("cannot execute" in w for w in receipt["warnings"]) and _entry(cursor)
    assert (config / "settings.json").exists() and not (home / ".claude").exists()


def test_status_names_clients_that_do_not_share_a_store(home, capsys) -> None:
    _cursor(home, {"mcpServers": {"midas": {"command": "midas-mcp", "env": {"MIDAS_MCP_DB": "/a.db"}}}})
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {"midas": {"command": "midas-mcp"}}}))
    cli.cmd_status(argparse.Namespace(db=None))
    assert "different stores" in capsys.readouterr().out


@pytest.mark.parametrize("hooks, installed", [
    ({"UserPromptSubmit": None}, True), ({}, True), ({"UserPromptSubmit": ["x"]}, False), (["x"], False)])
def test_hook_files_of_any_shape(tmp_path, hooks, installed: bool) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"hooks": hooks}))
    assert install_claude_hook(path).startswith("⚠") is not installed
    assert uninstall_claude_hook(path).startswith("⚠") is not installed
