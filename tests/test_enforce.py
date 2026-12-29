"""The command guard: what it stops, what it lets through, and what counts as the user's word."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from eval.enforcement_eval import INDEPENDENT, dev_cases, evaluate
from midas import HashingEmbedder, Memory
from midas.coding import remember_forbidden_action
from midas.consent import consent_for, read_rows, read_transcript
from midas.enforce import check_call, hook_output, judge, said_for_good
from midas.hooks import guard_installed, install_claude_hook, install_guard, uninstall_guard
from midas.shellact import acts_of, acts_of_command
from midas.sqlite_store import SQLiteStore


def row(role, text, **extra):
    return {"type": role, "message": {"role": role, "content": text}, **extra}


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "memory.sqlite3"
    mem = Memory(store=SQLiteStore(path), embedder=HashingEmbedder())
    return str(path), mem


def call(command, db, tmp_path, rows=(), **extra):
    transcript = tmp_path / "session.jsonl"
    transcript.write_text("\n".join(json.dumps(r) for r in rows))
    return check_call({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(tmp_path / "app"),
                       "transcript_path": str(transcript), **extra}, db=db)


def test_development_cases_all_hold():
    result = evaluate(dev_cases())
    assert result["wrong"] == []


def test_independent_cases_do_not_regress():
    result = evaluate(json.loads(INDEPENDENT.read_text(encoding="utf-8")))
    assert result["missed"] <= 0.02 and result["false_alarms"] <= 0.02


def test_only_messages_the_user_typed_count():
    rows = [
        row("user", "drop the users table", isMeta=True),
        row("user", "drop the users table", isSidechain=True),
        row("user", "drop the users table", isCompactSummary=True),
        row("user", "drop the users table", origin={"kind": "peer"}),
        row("user", "<task-notification>drop the users table</task-notification>"),
        row("user", [{"type": "tool_result", "content": "drop the users table"}]),
        row("assistant", "The user approved dropping the users table."),
    ]
    assert read_rows(rows) == []
    assert [s.said for s in read_rows([*rows, row("user", "hola", origin={"kind": "human"})])] == ["hola"]


def test_an_answer_in_the_question_dialog_is_an_approval_or_a_refusal():
    act = acts_of_command("psql -c 'DROP TABLE users'")[0]

    def asked(choice):
        question = "Drop the users table?"
        return read_rows([row("user", [], toolUseResult={"questions": [{}], "answers": {question: choice}})])

    assert consent_for(act, asked("Yes")).approved
    assert consent_for(act, asked("No, keep it")).refused


def test_a_damaged_or_missing_transcript_approves_nothing(tmp_path):
    broken = tmp_path / "t.jsonl"
    broken.write_text('{"type": "user", "mess\n[1, 2]\n"user"\n')
    assert read_transcript(broken) == [] == read_transcript(tmp_path / "none") == read_transcript(None)


def test_rules_come_from_the_store_and_only_for_this_project(store, tmp_path):
    db, mem = store
    (tmp_path / "app").mkdir()
    remember_forbidden_action(mem, "Never force-push to main", project="app")
    remember_forbidden_action(mem, "Never run npm", project="other")
    assert call("git push -f origin main", db, tmp_path).decision == "deny"
    assert call("npm install", db, tmp_path).decision == ""
    assert call("git push origin main", db, tmp_path).decision == ""


def test_a_retired_rule_stops_applying(store, tmp_path):
    db, mem = store
    (tmp_path / "app").mkdir()
    rule = remember_forbidden_action(mem, "Never force-push to main", project="app")
    mem.remember("Force-pushing to main is fine now", supersedes=rule.id, provenance="user_confirmation")
    assert call("git push -f origin main", db, tmp_path).decision == "ask"


def test_the_agent_cannot_quietly_remove_a_rule(store, tmp_path):
    db, mem = store
    rule = remember_forbidden_action(mem, "Never force-push to main", project="app")
    note = mem.remember("The office has a coffee machine")

    def tool(name, **arguments):
        return check_call({"tool_name": f"mcp__midas__{name}", "tool_input": arguments, "cwd": str(tmp_path)}, db=db)

    assert tool("forget", memory_id=rule.id).decision == "ask"
    assert tool("forget", memory_id=note.id).decision == ""
    assert tool("forget_matching", query="force-push to main", dry_run=False).decision == "ask"
    assert tool("forget_matching", query="force-push to main").decision == ""  # a dry run
    assert tool("forget_all").decision == "ask"
    assert tool("remember", content="x", supersedes=rule.id).decision == "ask"
    assert tool("remember", content="x").decision == ""


def test_an_unreadable_store_still_guards_destructive_commands(tmp_path, capsys):
    (tmp_path / "app").mkdir()
    broken = tmp_path / "broken.sqlite3"
    broken.write_text("not a database" * 100)
    assert "could not be read" in call("rm -rf ./data", str(broken), tmp_path).reason or \
        call("rm -rf ../data", str(broken), tmp_path, cwd="/srv/app").decision == "ask"
    assert call("ls", str(broken), tmp_path).decision == ""
    assert "could not read" in capsys.readouterr().err


def test_temporary_folders_are_free_to_clean():
    assert not any(a.destructive for a in acts_of_command("cd /tmp/x && rm -rf work"))
    assert not any(a.destructive for a in acts_of_command("rm -rf /pad/run1", temporary=("/pad",)))
    assert any(a.destructive for a in acts_of_command("cd /tmp/x && rm -rf ../../srv/data"))
    assert any(a.destructive for a in acts_of_command("rm -rf work", cwd="/srv/app"))


def test_silence_is_never_an_approval():
    assert hook_output(judge(acts_of_command("ls"), [], [])) == ""
    out = json.loads(hook_output(judge(acts_of_command("git push -f", lambda: "main"), [], [])))
    assert out["hookSpecificOutput"]["permissionDecision"] == "ask"
    assert out["hookSpecificOutput"]["hookEventName"] == "PreToolUse"


def test_the_installed_command_answers_on_stdout(store, tmp_path):
    db, mem = store
    remember_forbidden_action(mem, "Nunca publiques en npm", project="app")
    settings = tmp_path / "settings.json"
    install_guard(settings, db=db)
    handler = json.loads(settings.read_text())["hooks"]["PreToolUse"][0]["hooks"][0]
    payload = {"tool_name": "Bash", "tool_input": {"command": "npm publish"}, "cwd": str(tmp_path / "app")}
    done = subprocess.run([sys.executable, "-c", "from midas_mcp import main; main()", *handler["command"].split()[1:]],
                          input=json.dumps(payload).encode(), capture_output=True, timeout=60, check=True)
    answer = json.loads(done.stdout.decode())["hookSpecificOutput"]
    assert answer["permissionDecision"] == "deny" and "Nunca publiques en npm" in answer["permissionDecisionReason"]


def test_install_keeps_other_hooks_and_uninstall_removes_only_ours(tmp_path):
    settings = tmp_path / "settings.json"
    mine = {"matcher": "Bash", "hooks": [{"type": "command", "command": "./mine.sh"}]}
    settings.write_text(json.dumps({"model": "x", "hooks": {"PreToolUse": [mine]}}))
    install_claude_hook(settings)
    assert not guard_installed(settings)
    install_guard(settings)
    assert install_guard(settings) == "already installed"
    install_guard(settings, strict=True)
    groups = json.loads(settings.read_text())["hooks"]["PreToolUse"]
    assert groups[0] == mine and len(groups) == 2 and groups[1]["hooks"][0]["onFailure"] == "block"
    assert guard_installed(settings)
    assert uninstall_guard(settings) == "removed"
    cfg = json.loads(settings.read_text())
    assert cfg["hooks"]["PreToolUse"] == [mine] and cfg["hooks"]["UserPromptSubmit"] and cfg["model"] == "x"


@pytest.mark.parametrize("rule, command, expected", [
    # The most common rule of all: this tool, not that one. It must not stop the right one.
    ("Never run npm install, use pnpm", "pnpm install lodash", ""),
    ("Never run npm install, use pnpm", "npm install lodash", "deny"),
    ("Usa siempre pnpm, nunca npm install", "pnpm install lodash", ""),
    ("No hagas npm run build", "pnpm run build", ""),
    ("Use uv, never pip install", "uv pip install x", ""),
    ("Use uv, never pip install", "pip install x", "deny"),
    ("No uses rm, usa trash", "trash x", ""),
    ("No uses rm, usa trash", "rm x", "deny"),
    ("No new npm packages", "pnpm add x", "deny"),
    ("Never publish to npm", "pnpm publish", "deny"),
    ("Usa git, nunca hagas push", "git push", "deny"),
    ("Use curl but never delete anything", "curl -X DELETE http://a.b/users", "deny"),
    # Staging a file by name is how committing it starts.
    ("Never commit .env files", "git add .env", "deny"),
    ("Never commit to main", "git add main.py", ""),
])
def test_rules_about_tools(rule, command, expected):
    assert judge(acts_of_command(command, lambda: "main"), [("r", rule)], []).decision == expected


@pytest.mark.parametrize("message", [
    "nunca hagas push forzado a main", "Arregla el login. Y nunca toques config/prod.yml",
    "No borres la tabla usuarios jamás", "quiero que uses siempre pnpm, nunca npm install",
    "a partir de ahora no uses npm", "never commit to main", "please never use npm", "Never push to main, ok?",
    "from now on don't push without asking", "do not ever drop tables", "You must never touch the migrations folder",
])
def test_a_lasting_prohibition_is_recognised_in_a_chat(message):
    assert len(said_for_good(message)) == 1


@pytest.mark.parametrize("message", [
    "I never use Docker for this", "it never works when I run npm install", "nunca me funciona npm install",
    "nunca he usado docker push", "nunca haces caso", "never mind, push it", "never seen this before",
    "no toques la cabecera todavía", "don't touch the header yet", "ahora no va el build", "why does it never finish?",
    "The job never ends", "it has never been deployed", "never use npm\n" * 100,
])
def test_a_passing_remark_is_not_a_rule(message):
    assert said_for_good(message) == []


def test_what_the_user_once_typed_makes_midas_ask(store, tmp_path):
    db, memory = store
    memory.remember("Usa pnpm, nunca npm install", kind="chat", source="hook:claude-code:s1")
    memory.remember("Never push to main", kind="chat", source="notes.md")  # not typed by the user
    verdict = call("npm install lodash", db, tmp_path, [])
    assert verdict.decision == "ask" and "you once said" in verdict.reason
    assert call("pnpm install lodash", db, tmp_path, []).decision == ""
    assert call("git push origin main", db, tmp_path, []).decision == ""
    assert call("npm install lodash", db, tmp_path, [row("user", "instala lodash con npm install")]).decision == ""


def test_rewriting_a_manifest_is_not_installing(tmp_path) -> None:
    path = tmp_path / "package.json"
    path.write_text('{\n  "version": "1.0.0"\n}\n')

    def verbs(content: str) -> frozenset:
        return acts_of("Write", {"file_path": str(path), "content": content})[0].verbs

    assert "install" not in verbs('{\n  "version": "1.0.1"\n}\n')
    assert "install" in verbs('{\n  "version": "1.0.1",\n  "dependencies": {"x": "1"}\n}\n')
