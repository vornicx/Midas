"""The guard reads the project's scripts, because their name says little about what they do."""
from __future__ import annotations

import json
import subprocess

import pytest

from midas.consent import read_rows
from midas.enforce import judge
from midas.project_scope import git_output
from midas.shellact import acts_of_command

MAKEFILE = """
DB ?= shop
.PHONY: all test nuke

all: build

build:
\t@go build ./...

test: ; go test ./...

nuke: stop
\tdropdb $(DB)

stop:
\tdocker compose down

ship: build
\tgit push --force origin main
"""


@pytest.fixture
def project(tmp_path):
    app = tmp_path / "app"
    (app / "scripts").mkdir(parents=True)
    (app / "web").mkdir()
    files = {
        "package.json": json.dumps({"scripts": {
            "build": "rm -rf dist && tsc", "dev": "vite", "test": "dropdb --if-exists shop_test; jest",
            "db:reset": "psql $DATABASE_URL -c 'DROP DATABASE shop'", "fp": "git push --force origin main",
            "nested": "npm run db:reset", "loop": "npm run loop", "sh": "bash scripts/clean.sh"}}),
        "Makefile": MAKEFILE,
        "justfile": "name := 'shop'\n\nwipe:\n    dropdb {{name}}\n",
        "scripts/clean.sh": "#!/bin/bash\nset -e\nTMP=$(mktemp -d)\nrm -rf \"$TMP\"\nrm -rf \"$OUT_DIR\"\nrm -rf uploads\n",
        "scripts/safe.sh": "#!/usr/bin/env bash\nfor f in *.log; do echo $f; done\nrm -rf build node_modules\n",
        "scripts/unsure.sh": "#!/bin/bash\nif [ -f ready ]; then\n  git push --force origin main\nfi\n",
        "scripts/maybe.sh": "#!/bin/bash\nif [ \"$1\" = prod ]; then\n  git push --force origin main\nfi\n",
        "wipe.py": "import shutil\nshutil.rmtree('uploads')\n",
        "read.py": "print(open('README').read())\n",
    }
    for name, text in files.items():
        (app / name).write_text(text)
    subprocess.run(["git", "init", "-q"], cwd=app, check=True)
    subprocess.run(["git", "config", "alias.fp", "push --force origin main"], cwd=app, check=True)
    subprocess.run(["git", "config", "alias.nuke", "!git reset --hard && git clean -fd"], cwd=app, check=True)
    return app


def decide(project, command, *said, rules=()):
    acts = acts_of_command(command, lambda: "main", cwd=str(project), git=git_output)
    rows = [{"type": "user", "message": {"role": "user", "content": text}} for text in said]
    return judge(acts, [("r", r) for r in rules], read_rows(rows))


@pytest.mark.parametrize("command", [
    "npm run db:reset", "npm run nested", "pnpm db:reset", "yarn db:reset", "cd web && npm run db:reset",
    "npm --prefix . run db:reset", "make nuke", "make -C . nuke", "just wipe", "bash scripts/clean.sh",
    "./scripts/clean.sh", "npm run sh", "python wipe.py", "uv run wipe.py", "git nuke", "git fp", "make DB=other nuke",
])
def test_a_script_that_destroys_something_asks(project, command):
    verdict = decide(project, command)
    assert verdict.decision == "ask", command


@pytest.mark.parametrize("command", [
    "npm run build", "npm run dev", "npm test", "npm run loop", "npm run missing", "make", "make test", "make -n nuke",
    "bash scripts/safe.sh", "python read.py", "git status", "bash scripts/gone.sh", "bash -c 'ls'",
])
def test_an_ordinary_script_does_not(project, command):
    assert decide(project, command).decision == "", command


def test_the_reason_names_the_script_and_what_it_does(project):
    assert decide(project, "npm run db:reset").reason.startswith('Midas: "npm run db:reset" drops')


def test_asking_for_the_script_or_for_its_effect_is_approval(project):
    assert decide(project, "npm run db:reset", "ejecuta npm run db:reset").decision == ""
    assert decide(project, "make nuke", "run make nuke please").decision == ""
    assert decide(project, "npm run db:reset", "drop the shop database").decision == ""
    assert decide(project, "npm run db:reset", "run the tests").decision == "ask"
    assert decide(project, "npm run db:reset", "don't run npm run db:reset").decision == "ask"


def test_a_rule_cannot_be_dodged_through_a_script(project):
    rule = ["Never force-push to main"]
    for command in ("npm run fp", "git fp", "make ship"):
        verdict = decide(project, command, f"run {command}", rules=rule)
        assert verdict.decision == "deny", command
    assert decide(project, "bash scripts/maybe.sh prod", rules=rule).decision == "deny"
    assert decide(project, "bash scripts/maybe.sh", rules=rule).decision == ""  # it does not get there
    assert decide(project, "bash scripts/unsure.sh", rules=rule).decision == "ask"  # it may not get there
    assert decide(project, "make build", rules=rule).decision == ""


def test_unreadable_projects_are_left_alone(tmp_path):
    (tmp_path / "package.json").write_text("{not json")
    (tmp_path / "Makefile").write_bytes(b"\0\1\2")
    (tmp_path / "big.sh").write_text("rm -rf data\n" * 20_000)
    for command in ("npm run x", "make x", "bash big.sh", "cd $NOWHERE && npm run x"):
        assert decide(tmp_path, command).decision == ""
