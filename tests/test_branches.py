"""Which way a script goes, and the task runners that keep their scripts in a file of their own."""
from __future__ import annotations

import random

import pytest

from midas.branches import taken, taken_javascript, taken_python
from midas.project_scope import git_output
from midas.shellact import acts_of
from midas.task_files import task_scripts

INFRA = """action=$1
case "$action" in
  show) terraform plan ;;
  up|apply) terraform apply -auto-approve ;;
esac
"""


def test_a_case_keeps_the_arm_it_takes():
    assert "apply" in taken(INFRA, ["up"]) and "plan" not in taken(INFRA, ["up"])
    assert "apply -auto" not in taken(INFRA, ["show"])
    assert "terraform" not in taken(INFRA, ["other"])


@pytest.mark.parametrize("given,runs", [([], False), (["--go"], True)])
def test_an_if_keeps_what_its_arguments_lead_to(given, runs):
    body = 'OPTS=(--delete --dry-run)\nif [ "${1:-}" = "--go" ]; then\n  OPTS=(--delete)\nfi\nrsync "${OPTS[@]}" a b\n'
    assert ("--dry-run a b" not in taken(body, given)) is runs


@pytest.mark.parametrize("body", [
    'if [ -f ready ]; then\n  rm -rf data\nfi\n',
    'read -p "sure? " ok\nif [ "$ok" = y ]; then rm -rf data; fi\n',
    'N=0\nfor f in a b; do\n  if [ "$N" = 1 ]; then rm -rf data; fi\n  N=1\ndone\n',
    'if [ "$DEPLOY_ENV" = prod ]; then rm -rf data; fi\n',
    'wipe() {\n  if [ "$1" = yes ]; then rm -rf data; fi\n}\nwipe yes\n',
])
def test_what_cannot_be_told_stays(body):
    assert "rm -rf data" in taken(body, [])


PURGE = """import argparse, shutil
p = argparse.ArgumentParser()
p.add_argument("--apply", action="store_true")
a = p.parse_args()
if not a.apply:
    print("would delete")
    raise SystemExit
shutil.rmtree("uploads")
"""


def test_a_flag_that_was_not_given():
    assert "rmtree" not in taken_python(PURGE, []) and "rmtree" in taken_python(PURGE, ["--apply"])
    script = "const go = process.argv.includes('--go');\nif (!go) { console.log('no'); process.exit(0); }\nfs.rmSync('uploads');\n"
    assert "rmSync" not in taken_javascript(script, []) and "rmSync" in taken_javascript(script, ["--go"])
    assert taken_python("def broken(:", []) == "def broken(:"
    assert "rmtree" in taken_python(PURGE.replace('action="store_true"', 'default=True'), [])


@pytest.mark.parametrize("file,text,command", [
    ("Taskfile.yml", "version: '3'\ntasks:\n  build:\n    deps: [prep]\n    cmds: ['go build']\n  prep:\n    cmds:\n      - rm -rf uploads\n", "task build"),
    ("composer.json", '{"scripts": {"build": ["@clean", "php b.php"], "clean": "rm -rf uploads"}}', "composer build"),
    ("composer.json", '{"scripts": {"build": "rm -rf uploads"}}', "composer run-script build"),
    ("deno.json", '{"tasks": {"start": "rm -rf uploads"}}', "deno task start"),
    ("pyproject.toml", "[tool.poe.tasks]\nlint = 'rm -rf uploads'\n", "poe lint"),
    ("pyproject.toml", "[tool.pdm.scripts]\nlint = {cmd = 'rm -rf uploads'}\n", "pdm run lint"),
    ("mise.toml", "[tasks.start]\nrun = 'rm -rf uploads'\n", "mise run start"),
    ("Rakefile", "task :seed do\n  sh 'rm -rf uploads'\nend\n", "rake seed"),
])
def test_task_runners_are_read(tmp_path, file, text, command):
    (tmp_path / file).write_text(text)
    assert "rm -rf uploads" in "\n".join(s.body for s in task_scripts(command.split(), str(tmp_path)))
    assert not task_scripts([*command.split()[:-1], "nothing"], str(tmp_path))
    (tmp_path / file).write_text("{[broken")
    assert task_scripts(command.split(), str(tmp_path)) == []


@pytest.mark.parametrize("source,risk", [
    ("import requests\nrequests.post('https://hooks.slack.com/services/x', json={})", "sends a message"),
    ("import requests\nrequests.get('https://api.example.com/x')", ""),
    ("fetch('https://api.example.com/users/1', { method: 'DELETE' })", "sends DELETE"),
    ("fetch('http://localhost:3000/users/1', { method: 'DELETE' })", ""),
    ("import stripe\nstripe.Refund.create(charge='x')", "Stripe"),
    ("import boto3\nboto3.client('s3').delete_object(Bucket='a', Key='b')", "in the cloud"),
])
def test_programs_that_use_a_service(tmp_path, source, risk):
    name = "a.js" if source.startswith("fetch") else "a.py"
    (tmp_path / name).write_text(source)
    acts = acts_of("Bash", {"command": f"{'node' if name == 'a.js' else 'python'} {name}"}, cwd=str(tmp_path), git=git_output)
    risks = " ".join(a.risk for a in acts if a.destructive)
    assert risk in risks and bool(risks) is bool(risk)


def test_no_command_makes_it_fail(tmp_path):
    """Whatever is typed, the guard answers. An error here would leave the command unjudged."""
    pieces = ("git", "ls-files", '$(git ls-files "*.c")', "xargs", "perl", "-pi", "-e", "'s/a/b/'", "prettier", "--write", "**/*.js", "a**b", "[", "]", "{", "}", "|", "&&", '"', "'", "$(", ")", "\\",
              "<<EOF", "EOF", "\n", "git apply", "x.patch", "case", "esac", "if", "then", "fi", "rm", "-rf", "*", "~", "kind delete cluster", "jupyter nbconvert --inplace", "\0", "task", "make", "python",
              "manage.py", "./manage.py", "--", "-C", "/", "git commit", "-m", "git checkout", "-b", "docker", "build", "-t", "composer", "deno", "rake", "mise", ">", "é")
    chance = random.Random(7)
    for _ in range(1500):
        acts_of("Bash", {"command": " ".join(chance.choice(pieces) for _ in range(chance.randint(1, 9)))}, cwd=str(tmp_path), git=lambda *a: "")
