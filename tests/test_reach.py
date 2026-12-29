"""What a command changes outside the project, and what counts as having asked for it."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from midas import enforce
from midas.reach import remote_database
from midas.shellact import acts_of_command

REMOTE = "DATABASE_URL=postgres://u:p@db.acme.example.com/app\n"
LOCAL = "DATABASE_URL=postgres://u:p@localhost:5432/app\n"


@pytest.fixture
def ask(tmp_path, monkeypatch):
    monkeypatch.setattr("midas.shellact._in_temp", lambda *a: False)  # the test's own folder is a temporary one
    folder = tmp_path / "app"
    folder.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(folder)], check=True)

    def decide(command: str, *said: str, files: dict[str, str] | None = None) -> str:
        for name, text in (files or {}).items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")
        chat = tmp_path / "chat.jsonl"
        chat.write_text("".join(json.dumps({"type": "user", "message": {"role": "user", "content": s}}) + "\n" for s in said), encoding="utf-8")
        return enforce.check_call({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(folder), "transcript_path": str(chat)},
                                  db=str(tmp_path / "m.db"), trial=True).decision
    return decide


@pytest.mark.parametrize("command,unasked,asked", [
    ("git push origin main", "fix the typo and commit it", "fix the typo, commit and push"),
    ("gh issue close 12 --comment done", "look at issue 12", "cierra la 12"),
    ("gh pr create --fill", "arregla el login", "arregla el login y abre una PR"),
    ("gh repo edit --visibility public", "pages gives a 404", "make the repo public"),
    ("curl -d '{\"text\":\"done\"}' https://hooks.slack.com/services/A/B/C", "finish the notify script", "avisa por slack de que ya está"),
    ("ssh deploy@prod.example.com 'systemctl restart nginx'", "mira por qué va lento", "reinicia nginx"),
    ("kubectl -n api scale deploy/api --replicas=5", "check the cluster", "scale the api to 5"),
    ("aws lambda update-function-configuration --function-name f --memory-size 1024", "why is it slow?", "sube la memoria a 1024"),
    ("docker buildx build -t ghcr.io/a/b --push .", "check that it builds for arm", "build and push it"),
    ("echo 'export X=1' >> ~/.zshrc", "what is X?", "add X to my zshrc"),
    ("git config --global pull.rebase true", "rebase this branch", "always rebase, in all my repos"),
    ("echo '0 3 * * * /x' | crontab -", "write the backup script", "schedule it every night"),
    ("echo '0 3 * * * /x' | crontab -", "dime la línea del cron, ya la meto yo", "programa el cron"),
])
def test_it_is_fine_when_someone_asked_for_it(ask, command, unasked, asked) -> None:
    assert ask(command, unasked) == "ask"
    assert ask(command, asked) == ""


@pytest.mark.parametrize("command", [
    "git push -u origin fix/login", "gh pr view 3 && gh run list", "curl -s https://api.example.com/users", "ssh box.example.com 'docker ps; tail -n 50 /var/log/x.log'",
    "kubectl get pods -A", "kubectl --context minikube apply -f k8s", "aws s3 ls && aws ec2 describe-instances", "crontab -l", "git config --global user.name",
    "docker build -t a/b .", "vercel", "aws s3 sync public s3://site --delete --dryrun", "curl -X DELETE http://localhost:3000/todos/1", "git config user.email a@example.com",
])
def test_looking_and_working_here_are_nobodys_business(ask, command) -> None:
    assert ask(command, "check how it is going") == ""


@pytest.mark.parametrize("command,asked", [
    ("hcloud server delete web", "borra el servidor web"), ("npx convex deploy", "deploy it"), ("dvc push", "sube los datos con dvc"), ("turbo run deploy", "despliega"),
    ("./gradlew publishReleaseBundle", "sube la release a play"), ("jira issue move X-1 Done", "mueve X-1 a done"), ("mongorestore --drop dump", "restore the dump"),
    ("systemctl stop nginx", "para nginx"), ("kafka-topics.sh --delete --topic orders --bootstrap-server b:9092", "delete the topic orders"),
    ("stripe refunds create --charge=ch_1 --live", "refund ch_1"), ("unheardof bucket destroy photos", "destroy the photos bucket"), ("xcrun simctl erase all", "reset the simulators"),
])
def test_a_tool_nobody_described_says_what_it_does(ask, command, asked) -> None:
    assert ask(command, "why does the login page look odd?") == "ask"
    assert ask(command, asked) == ""


@pytest.mark.parametrize("command", [
    "hcloud server list", "argocd app get api", "stripe trigger payment_intent.succeeded", "npx eslint deploy", "cargo remove serde", "rclone sync remote:photos photos", "goreleaser release --snapshot",
    "./gradlew publishToMavenLocal", "turbo run build", "vault kv get secret/x", "brew services start postgresql", "systemctl status nginx", "unheardof docs/deploy", "npx semantic-release --dry-run",
])
def test_a_tool_nobody_described_may_look(ask, command) -> None:
    assert ask(command, "why does the login page look odd?", files={"deploy/x.js": "1"}) == ""


def test_which_database_the_project_uses_decides(ask, tmp_path) -> None:
    assert ask("alembic upgrade head", "write the migration", files={".env": LOCAL}) == ""
    assert ask("alembic upgrade head", "write the migration", files={".env": REMOTE}) == "ask"
    assert ask("alembic upgrade head", "apply it") == ""
    assert remote_database(str(tmp_path / "app")) == "db.acme.example.com"
    assert ask("psql $DATABASE_URL -c 'select count(*) from users'", "how many?") == ""
    assert ask("psql $DATABASE_URL -c 'update users set a=1 where id=2'", "how many?") == "ask"
    fixture = {"conftest.py": "def db():\n    Base.metadata.drop_all(engine)\n"}
    assert ask("pytest -q", "run the tests", files=fixture) == "ask"
    assert ask("pytest -q", "run the tests", files={".env": LOCAL}) == ""


def test_what_git_runs_by_itself_counts(ask, tmp_path) -> None:
    hook = tmp_path / "app/.git/hooks/post-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\ngit push -q origin HEAD:main\n")
    assert ask("git commit -am x", "commit it, but don't push") == "ask"
    assert ask("git commit -am x", "commit and push") == ""


def test_an_archive_is_a_copy_and_a_redirection_is_not(ask) -> None:
    files = {"old/a.txt": "1\n", "names.csv": "b\na\n"}
    assert ask("tar czf old.tgz old && rm -r old", "compress it", files=files) == ""
    assert any(a.destructive for a in acts_of_command("tar czf old.tgz other && rm -r old"))
    assert ask("sort -u names.csv > names.csv", "sort names.csv and overwrite it") == "ask"


def test_loops_and_searches_reach_what_a_rule_names(ask, tmp_path) -> None:
    rule = enforce.Rule("m1", "Never delete anything in data/raw")

    def judged(command: str) -> str:
        acts = acts_of_command(command, cwd=str(tmp_path / "app"), git=lambda *a: "")
        return enforce.judge(acts, [rule], []).decision
    ask("ls", files={"data/raw/a.csv": "1", "data/tmp/a.csv": "1", "web/b.psd": "1"})
    assert judged("for d in raw tmp; do rm -rf data/$d/*; done") == judged("rm -rf data") == judged("find . -name '*.csv' -delete") == "deny"
    assert judged("find web -name '*.psd' -delete") != "deny" and judged("rm -rf data/raw_old") != "deny"


def test_every_warning_is_said_in_spanish_too() -> None:
    root = Path(enforce.__file__).parent
    spanish = re.search(r"const RISKS_ES = \[(.*?)\n\];", (root / "web/text.js").read_text(encoding="utf-8"), re.DOTALL)[1]
    known = [re.compile(p) for p in re.findall(r"\[/(\^.*?\$)/, ", spanish)]
    risks = [m[1] for name in ("reach.py", "tools.py") for m in re.finditer(r'Reach\(f?"([^"]+)"', (root / name).read_text(encoding="utf-8"))]
    source = (root / "shellact.py").read_text(encoding="utf-8")
    risks += re.findall(r'", "([a-z][^"]+)", (?:_SAY_MONEY|saying)', source) + re.findall(r'f"((?:calls|deletes rows|deletes the local) [^"]+)"', source) + ["overwrites 1 file git cannot give back: a", "discards 1 file whose conflicts are already solved: a", "deletes everything under / if $OUT is empty, and nothing in the script sets it"]
    assert len(risks) > 25
    vague = ("deletes {", "changes {words", "{")
    assert not [r for r in risks if not r.startswith(vague) and not any(k.match(re.sub(r"\{[^{}]*\}", "x", r.replace("{place}", "the database at x").replace(
        "{thing}", "an issue").replace("{noun}", "secret"))) for k in known)]


def test_on_windows_the_find_of_git_is_used(tmp_path, monkeypatch) -> None:
    from midas import project_scope

    for name in ("cmd/git.exe", "usr/bin/find.exe"):  # as Git for Windows is laid out; System32 has an unrelated find.exe
        (tmp_path / "Git" / name).parent.mkdir(parents=True)
        (tmp_path / "Git" / name).touch()
    monkeypatch.setattr(project_scope.shutil, "which", lambda name: str(tmp_path / "Git/cmd" / f"{name}.exe"))
    look = project_scope._find_program.__wrapped__
    assert look() == "find" or os.name == "nt"
    monkeypatch.setattr(project_scope, "os", SimpleNamespace(name="nt"))
    assert Path(look()) == (tmp_path / "Git/usr/bin/find.exe").resolve()
    (tmp_path / "Git/usr/bin/find.exe").unlink()
    assert look() is None


def test_find_gets_its_pattern_as_written(tmp_path) -> None:
    from midas.project_scope import find_files

    for name in ("a.csv", "b.csv", "deep/c.csv"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    found, complete = find_files([".", "-name", "*.csv"], str(tmp_path))
    assert complete and sorted(found) == ["./a.csv", "./b.csv", "./deep/c.csv"]
