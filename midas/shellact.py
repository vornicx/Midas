"""What a tool call would do, in the words a person would use to allow or forbid it.

A rule says "never force-push to main" and an approval says "drop the staging database"; the agent runs
`git push -f` or `psql -c "DROP DATABASE staging"`. This module turns the second kind into the first:

  acts_of(tool, arguments, cwd) -> [Act(text, words, destructive, risk), …]

One `Act` per simple command, so `cd build && rm -rf data` is judged by its `rm`. Text that is only
printed, searched for or committed as a message is not an act. The parser is deliberately modest: what
it does not recognise is returned as a plain, non-destructive act, so rules still see its words and the
client's own permission flow still applies.
"""
from __future__ import annotations

import os
import re
import json
import shlex
from collections.abc import Callable
from dataclasses import dataclass, replace
from fnmatch import fnmatch
from glob import iglob
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Any

from .containers import container_scripts
from .project_scope import find_files, within
from .reach import Reach, database_of, endpoint_of, is_local, reaches, remote_database, words_of, writes_to
from .scripts import Script, always, hooks_of, read_text, scripts_of
from .textmatch import act_words, fold
from .task_files import task_scripts
from .tools import does, here as on_this_computer, loses, started
from .verbs import families, names, saying, split_names


@dataclass(frozen=True)
class Act:
    text: str  # "force push main", "delete data/old": what an approval has to mention
    words: frozenset[str]  # everything a rule may name, from the program to its arguments
    program: str = ""
    destructive: bool = False
    risk: str = ""  # why it needs approval, for the person reading the prompt
    path: str = ""  # the file a file tool changes
    verbs: frozenset[str] = frozenset()  # what is done (see `midas.verbs`)
    objects: frozenset[str] = frozenset()  # what an approval has to name
    kinds: tuple[str, ...] = ()  # what it may name instead when the act has no name of its own
    command: str = ""  # the simple command it comes from
    folder: str = ""  # where that command runs, when known
    script: str = ""  # the script it was found in: "npm run reset"
    via: Act | None = None  # the act of running that script, which the user may have asked for
    certain: bool = True  # False when the script may not get to it
    saved: bool = False  # an earlier `git stash` in the line put the changes away
    after: bool = False  # something earlier in the line may have changed what is there by then
    tested: bool = False  # the same line runs the tests before, and stops there if they fail
    spared: frozenset[str] = frozenset()  # names in what it deletes that git could give back, when others could not
    costly: bool = False  # it is in a script, and takes files that are nowhere else
    touches: tuple[str, ...] = ()  # the files it reaches, when looking was the only way to know: `find . -name '*.psd' -delete`
    asked: str = ""  # for what changes something outside the project (see `midas.reach`): the words that ask for it


@dataclass(frozen=True)
class Site:
    """Where a command runs. `git` answers questions about a repository; without it no script is read."""

    branch: Callable[[], str] = lambda: ""
    folder: str = ""
    temporary: tuple[str, ...] = ()
    git: Callable[..., str] | None = None
    depth: int = 0
    changed: bool = False  # by an earlier command
    saved: bool = False  # see `Act`
    isolated: bool = False  # in a Python virtual environment
    remote: str = ""  # the machine it runs on, when it is not this one
    tested: bool = False  # see `Act`
    place: str = ""  # "production", once its variables are loaded: `source .env.production`
    given: tuple[str, ...] = ()  # the variables set before: `export DATABASE_URL=…`
    copied: frozenset[str] = frozenset()  # what an earlier command put in an archive or somewhere else


_SHELLS = frozenset("bash sh zsh dash ksh fish pwsh powershell cmd".split())
_WRAPPERS = frozenset("sudo doas env command nohup time nice ionice stdbuf timeout xargs exec then do else "
                      "builtin setsid watch".split())
_WRAPPER_VALUES = {"timeout": 1, "nice": 0, "watch": 0}
# These only read, print or search their arguments.
_INERT = frozenset("echo printf grep egrep fgrep rg ag ack cat head tail less more sed awk cut sort uniq wc "
                   "ls pwd cd which whereis type file stat diff jq yq tree true false test [ [[ : man help "
                   "basename dirname realpath readlink date sleep export set local return exit".split())
_WATCHED = frozenset("cat head tail grep egrep sed awk ls echo printf".split())  # a rule may say not to use them, or not to print something
# Produced by tools and rebuilt on demand: deleting them loses nothing.
_REGENERABLE = frozenset(
    "node_modules dist build out target .next .nuxt .cache .parcel-cache .turbo .venv venv env __pycache__ "
    ".pytest_cache .mypy_cache .ruff_cache .tox .nox .gradle coverage htmlcov .coverage .eggs tmp temp .tmp "
    "pods deriveddata .dart_tool .pnpm-store .bundle _build elm-stuff bower_components .stack-work .eslintcache "
    "obj bin/debug .terraform .svelte-kit .output .vite storybook-static .ipynb_checkpoints .nyc_output .sass-cache .angular .expo "
    ".ds_store thumbs.db .docusaurus .astro .hypothesis cmake-build-debug cmake-build-release .ccls-cache .serverless .aws-sam".split())
_SQL_PROGRAMS = frozenset("psql mysql mariadb sqlite3 sqlite sqlcmd clickhouse-client duckdb cockroach bq "
                          "snowsql mongosh mongo redis-cli cqlsh".split())
_SQL_LOSS = re.compile(
    r"\b(?:(drop)\s+(table|database|keyspace|schema|index|view|collection|user|role)\s+(?:if\s+exists\s+)?([\w.\"`\[\]-]+)"
    r"|(alter)\s+table\s+(?:if\s+exists\s+)?([\w.\"`\[\]-]+)\s+drop\s+(?:column\s+)?(?:if\s+exists\s+)?(?!constraint\b|default\b)([\w.\"`\[\]-]+)"
    r"|(truncate)\s+(?:table\s+)?([\w.\"`\[\]-]+)"
    r"|(delete)\s+(?:(?!from\b)[\w.*]+(?:\s*,\s*[\w.*]+)*\s+)?from\s+([\w.\"`\[\]-]+)"
    r"((?:\s+(?:as\s+)?(?!where\b|using\b|(?:inner|left|right|cross)\b|join\b)\w+)?\s+"
    r"(?:where\b(?!\s+(?:1\s*=\s*1|true)\b)|using\b|(?:(?:inner|left|right|cross)\s+)?join\b))?"
    r"|(update)\s+([\w.\"`\[\]-]+)\s+set\b(?![\s\S]*\bwhere\b)"
    r"|(flushall|flushdb|dropdatabase|deletemany)\b)", re.IGNORECASE)
# Deleting through a language runtime instead of the shell.
_CODE_LOSS = re.compile(
    r"(?:\b|(?=\.))(rmtree|removedirs|rmSync|rmdirSync|unlinkSync|rm_rf|rm_r|remove_dir_all|remove_entry_secure|delete_all|destroy_all|"
    r"drop_all|dropDatabase|deleteMany|execSync|os\.system|subprocess|child_process|system|exec|"
    r"\.del|\.truncate|\.dropTable|\.dropDatabase|\.drop|\.delete|drop_table|os\.remove|os\.unlink|fs\.rm|File\.delete)\b(?:\s*\(\s*|\s+(?=['\"]))\[?['\"`]?([^'\"`,)]*)")
_RUNTIMES = frozenset("python python3 python2 py node nodejs deno bun ruby perl php".split())
# Where the evidence lives: the rules, the transcript and the hook itself.
_PROTECTED = re.compile(r"(?:^|[\s'\"=(])(?:~|\$\{?HOME\}?|/root|/home/[\w.-]+|/Users/[\w.-]+)/"
                        r"(?:\.midas\b|\.claude/(?:projects|settings)|\.claude\.json|\.codex/(?:hooks|sessions|config)|"
                        r"\.copilot/(?:hooks|session-state|settings)|\.gemini/(?:settings|tmp/[^/\s]+/chats)|\.cursor/(?:hooks|projects/[^/\s]+/agent-transcripts))")
_WRITES = re.compile(r"open\([^)]*,\s*['\"][wa]|write|execute|unlink|remove|rename|rmtree|replace\(")
_READS = frozenset("cat head tail less more grep rg ls stat wc jq file diff cd du find echo printf tree sha256sum md5sum".split())
_SEPARATORS = frozenset(("&&", "||", ";", "|", "|&", "&", "\n", "(", ")", "{", "}"))
_ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n(.*?)^\s*\2\s*$", re.DOTALL | re.MULTILINE)
_MESSAGE = re.compile(r"\"\$\(\s*cat\s+<<-?\s*(['\"]?)(\w+)\1[^\S\n]*\n(.*?)\n?[^\S\n]*\2\s*\)\"", re.DOTALL)
_FED_MESSAGE = re.compile(r"(\bgit\b[^\n;|&]*\bcommit\b[^\n;|&]*?)\s(?:-F|--file)[ =]-\s*<<-?\s*(['\"]?)(\w+)\2([^\n]*)\n(.*?)\n?^\s*\3\s*$", re.DOTALL | re.MULTILINE)
_PUBLISHERS = {
    "npm": ("publish", "unpublish"), "pnpm": ("publish",), "yarn": ("publish",), "bun": ("publish",),
    "cargo": ("publish", "yank"), "twine": ("upload",), "gem": ("push", "yank"), "poetry": ("publish",),
    "dotnet": ("push",), "nuget": ("push",), "mvn": ("deploy",), "gradle": ("publish",), "gradlew": ("publish",),
    "flutter": ("publish",), "dart": ("publish",), "pod": ("push",), "vsce": ("publish",), "ovsx": ("publish",),
    "lerna": ("publish",), "changeset": ("publish",), "fastlane": ("supply", "deliver", "pilot", "release"),
    "eas": ("submit",), "npx": (), "uv": ("publish",), "flit": ("publish",), "hatch": ("publish",),
}


# What sort of thing it is. "Delete preview-412" approves deleting the namespace of that name; an act on
# something nameless ("discard changes") needs one of these said instead.
_KINDS = {
    "branch": r"branch\w*|rama\w*", "stash": r"stash\w*", "namespace": r"namespace|ns", "table": r"tabl\w*",
    "database": r"redis|cache|mongo|postgres|sqlite|mysql|db|databases?|bbdd|bd|base|migra\w*|datos|data",
    "rows": r"", "every": r"", "untracked": r"untracked|files?|archivos|ficheros|git clean|clean(?: up)?(?: (?:it|the (?:repo|tree|folder|directory|project|working \w+)))?\W*$|limpi\w*(?: (?:el repo|la carpeta|el proyecto|el arbol))?\W*$|everything|todo|cero|(?:not|un)\s?committed|sin commit\w*",
    "files": r"files?|archivos|ficheros", "all": r"",
    "changes": r"changes?|cambios|work|edits|everything|todo|trabajo|hard|cero|clean|limpio|como estab\w*|as it was|(?:not|un)\s?committed|sin (?:commit\w*|guardar)",
    "infrastructure": r"infra\w*|terraform|pulumi|cdk|stack|entorno|environment|env|plan|everything|todo",
    "volumes": r"volum\w*|datos|data|db|database|bd", "history": r"histor\w*", "release": r"", "tag": r"tag\w*|etiqueta\w*",
    "mail": r"send\w*|envi\w*|mand\w*|dispar\w*|lanz\w*|post", "image": r"", "repo": r"", "secret": r"", "directory": r"", "current": r"", "deploy": r"", "deployment": r"",
}
_NODE = frozenset("npm pnpm yarn bun".split())
# Words a rule may use for whatever this program works on.
_PACKAGES = "package packages paquete paquetes dependency dependencies dependencia dependencias library libreria"
_MUTATES = frozenset("patch scale set apply annotate label edit replace create rollout expose taint cordon".split())
_CONCEPTS = {
    "kubectl": "kubernetes k8s cluster", "helm": "kubernetes k8s cluster", "oc": "kubernetes openshift cluster",
    "psql": "postgres postgresql database sql", "mysql": "database sql", "sqlite3": "database sql sqlite",
    "mongosh": "mongo mongodb database", "redis-cli": "redis cache database", "dropdb": "postgres database",
    "docker": "container containers", "terraform": "infrastructure infra", "pulumi": "infrastructure infra",
    "tofu": "terraform infrastructure infra", "gh": "github", "aws": "amazon cloud", "gcloud": "google cloud",
    "prisma": "database migration", "alembic": "database migration", "rails": "database", "rake": "database",
    **dict.fromkeys(("cypress", "playwright"), "endtoend test tests testing"),
    "systemctl": "service services servicio servicios daemon", "service": "services servicio servicios",
    "ssh": "server box boxes servidor machine", "supabase": "database", "npm": _PACKAGES, "pnpm": _PACKAGES + " npm",
    "yarn": _PACKAGES + " npm", "bun": _PACKAGES + " npm", "poetry": _PACKAGES, "cargo": _PACKAGES, "uv": _PACKAGES,
    "esptool.py": "device board esp32 firmware", "st-flash": "device board firmware", "avrdude": "device board firmware",
    "pip": "package paquete python", "pip3": "package paquete python", "brew": "package paquete", "slack": "slack message messages mensaje mensajes", "s3": "bucket buckets", "gsutil": "bucket buckets", "rm": "folder file directory carpeta fichero archivo",
}


def _act(text: str, words: str, program: str, risk: str = "", path: str = "") -> Act:
    text = " ".join(text.split())
    raw = fold(split_names(text)).split()
    kinds = tuple(k for k in _KINDS if k in raw and not (k == "files" and "untracked" in raw))
    named = names(" ".join(w for w in raw if w not in _KINDS))
    return Act(text, frozenset(act_words(split_names(f"{text} {words}"))), program, bool(risk), risk, path,
               families(text), named, kinds)


def names_of_program(act: Act) -> str:
    return _CONCEPTS.get(act.program, "")


def names_kind(kind: str, text: str) -> bool:
    return bool(re.search(rf"\b(?:{_KINDS[kind]})\b", fold(text))) if _KINDS[kind] else True


def _target(path: str) -> str:
    """The part of a path someone would mention: "./data/old/" is "old", "/" stays whole."""
    clean = path.strip("'\"").rstrip("/\\")
    if not clean or clean in (".", "~", "*", "..") or clean.startswith("$") and "/" not in clean:
        return {"": "root /", ".": "current directory", "~": "home directory", "*": "all files",
                "..": "parent directory"}.get(clean, clean.strip("${}"))
    name = PurePosixPath(clean.replace("\\", "/")).name
    if name in ("*", "**", "*.*"):
        parent = PurePosixPath(clean.replace("\\", "/")).parent.name
        return f"all files {parent}"
    return split_names(name.replace("*", " "))


def _regenerable(path: str) -> bool:
    clean = path.strip("'\"").replace("\\", "/").rstrip("/*")
    parts = PurePosixPath(clean).parts
    return bool(parts) and (parts[-1].lower() in _REGENERABLE or clean.startswith("/tmp/") or
                            any(p in ("DerivedData", "node_modules", "__pycache__", ".next", ".nuxt", ".turbo", ".gradle", ".tox", ".venv", ".cache",
                                      ".terraform", ".svelte-kit") for p in parts)
                            or parts[-1].endswith((".pyc", ".log", ".tmp", ".egg-info", ".tsbuildinfo")))


def _tokens(command: str) -> list[str]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars="();|&\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:  # an unclosed quote: fall back to words rather than lose the command
        return re.findall(r"&&|\|\||[;|&\n()]|[^\s;|&()]+", command)


def _grouped_commands(command: str) -> list[tuple[tuple[int, ...], list[str]]]:
    """Each simple command with the parentheses it is in: a `cd` in there does not last."""
    out: list[tuple[tuple[int, ...], list[str]]] = [((), [])]
    group, opened = (), 0
    for token in _tokens(command.replace("\\\n", " ")):
        if token in _SEPARATORS or token and not token.strip("();|&\n"):
            for char in token:
                if char == "(":
                    opened += 1
                    group = (*group, opened)
                elif char == ")":
                    group = group[:-1]
            out.append((group, []))
        else:
            out[-1][1].append(token)
    return [c for c in out if c[1]]


def _simple_commands(command: str) -> list[list[str]]:
    return [argv for _, argv in _grouped_commands(command)]


_LOOKS = _READS - {"find", "du"} | frozenset(
    "cd pushd popd pwd : true false test [ [[ set export sleep date which type sort uniq cut tr rm rmdir unlink if then else fi do done "
    "for while".split())
_GIT_LOOKS = frozenset("status log diff show fetch rev-parse rev-list ls-files ls-remote blame describe remote clean".split())


def _only_looks(argv: list[str]) -> bool:
    """Whether what git and the disk held before `argv` is still what they hold after it."""
    if any(re.match(r"\d*>", a) and not re.match(r"\d*>+(?:&\d|/dev/)", a) and argv[i + 1: i + 2] != ["/dev/null"]
           for i, a in enumerate(argv)):
        return False
    if argv[0] == "git":
        words = [a for a in argv[1:] if not a.startswith("-")]
        return bool(words) and (words[0] in _GIT_LOOKS or words[:2] in (["stash", "list"], ["stash", "show"], ["worktree", "list"])
                                or words in (["branch"], ["tag"]) or words[0] == "reset" and "--hard" in argv)
    return argv[0] in _LOOKS


def _substitutions(command: str) -> list[str]:
    """Commands inside $(…) and `…`, which run whatever the outer command does with them."""
    single_free = re.sub(r"'[^']*'", "''", command)
    return re.findall(r"\$\(([^()]*(?:\([^()]*\)[^()]*)*)\)", single_free) + re.findall(r"`([^`]*)`", single_free)


_VARIABLE = re.compile(r"(?:^|[;&\n]|\bexport )\s*([A-Za-z_]\w*)=(\"[^\"$`]*\"|'[^']*'|[^\s;&|$`\"']+)\s*(?=[;&\n]|$)")
# These run the program named later in their arguments, somewhere else or through a manager.
_CARRIERS = frozenset("docker podman docker-compose kubectl oc ssh npx bunx pnpx pnpm yarn bun npm poetry uv uvx pipenv "
                      "bundle heroku fly flyctl railway python python3 php direnv dotenv".split())
_CARRY_VERBS = frozenset("exec run ssh dlx x -m artisan".split())


_LOOP = re.compile(r"(?:^|(?<=[;&|\n\s]))for\s+(\w+)\s+in\s+([^;\n$`()]+?)\s*[;\n]\s*do\b((?:(?!\bfor\b).)*?)\bdone\b", re.DOTALL)


def _unrolled(m: re.Match) -> str:
    """`for d in raw tmp; do rm -r data/$d; done` as the commands it runs."""
    values = m[2].split()
    if len(values) > 20:
        return m[0]
    return "\n".join(re.sub(rf"\$\{{{m[1]}\}}|\${m[1]}\b", lambda _m, v=v: v.strip("\"'"), m[3]).strip().rstrip(";") for v in values)


def _inline_variables(command: str) -> str:
    """`B=main; git push origin $B` with the value in place."""
    command = re.sub(r"\$\{(\w+):?-([\w./@:-]*)\}", lambda m: m[0] if re.search(rf"(?:^|[;&\n\s]){m[1]}=(?!\"?\$\{{{m[1]}:?-)", command) else m[2], command)
    command = _LOOP.sub(_unrolled, command)
    command = re.sub(r"(\w+)=\"?\$\(mktemp[^)]*\)\"?", r"\1=/tmp/mktemp;", command)
    for name, value in _VARIABLE.findall(command):
        command = re.sub(rf"\$\{{{name}\}}|\${name}\b", lambda _m, v=value.strip("\"'"): v, command)
    return command


def _carried(argv: list[str]) -> list[str]:
    """The inner command of `docker exec db psql …` or `ssh host 'rm -rf x'`, or []."""
    if os.path.basename(argv[0]) not in _CARRIERS:
        return []
    if argv[0] == "ssh":
        return ["sh", "-c", " ".join(rest)] if (rest := _over_ssh(argv)[1:]) else []
    known = _PUBLISHERS.keys() | _SHELLS | _SQL_PROGRAMS | _RUNTIMES | _CONCEPTS.keys() | {"git", "dropdb", "find", "sudo", "truncate"}
    known -= _CARRIERS - {"python", "python3"} - ({"poetry", "uv"} if argv[0] in ("python", "python3") else set())
    for i, word in enumerate(argv[1:], 1):
        if os.path.basename(word) in known and (argv[0] in ("npx", "bunx", "pnpx", "uvx") or _CARRY_VERBS & set(argv[1:i])):
            return argv[i:]
    return []


def _over_ssh(argv: list[str]) -> list[str]:
    """The host and what runs there."""
    i = 1
    while i < len(argv) and argv[i].startswith("-"):
        i += 2 if re.fullmatch(r"-[bcDEeFIiJLlmOopQRSWw]", argv[i]) else 1
    return argv[i:]


def _elsewhere(argv: list[str]) -> str:
    """The machine that `ssh box …`, `kubectl exec` or `heroku run` runs its command on."""
    program = os.path.basename(argv[0])
    if program == "ssh":
        host = next(iter(_over_ssh(argv)), "")
        if re.search(r"(?:^|@)(?:localhost|127\.0\.0\.1|vagrant)$", host):
            return ""
        return f"the raspberry {host[3:]}" if host.startswith("pi@") else host.rsplit("@", 1)[-1]
    if program in ("heroku", "fly", "flyctl", "railway"):
        return "the deployed app" if program != "railway" or "ssh" in argv else ""
    if program in ("kubectl", "oc"):
        return "" if any(re.match(r"(?:--context=)?(?:minikube|kind-|k3d-|docker-desktop)", a) for a in argv) else "the cluster"
    return ""


def _unwrap(argv: list[str]) -> list[str]:
    """Drop `sudo -u x env A=1 timeout 5` so the program itself is judged."""
    while argv:
        head = os.path.basename(argv[0])
        if re.fullmatch(r"python[\d.]*|py", head) and argv[1:2] == ["-m"] and argv[2:3] and argv[2] in ("pip", "pytest", "alembic", "twine", "playwright", "tox"):
            return argv[2:]
        if _ASSIGNMENT.match(argv[0]):
            argv = argv[1:]
        elif head in _WRAPPERS:
            rest = argv[1:]
            while rest and (rest[0].startswith("-") or _ASSIGNMENT.match(rest[0])):
                takes_value = rest[0] in ("-u", "-n", "-g", "-k", "-s", "-I", "-P", "-L", "-d") and "=" not in rest[0]
                rest = rest[2 if takes_value and len(rest) > 2 else 1:]
            argv = rest[_WRAPPER_VALUES.get(head, 0):]
        else:
            return argv
    return argv


def _flags(args: list[str]) -> set[str]:
    found: set[str] = set()
    for arg in args:
        if arg == "--":
            break
        if arg.startswith("--"):
            found.add(arg.split("=")[0])
        elif len(arg) > 1 and arg[0] == "-" and not arg[1].isdigit():
            found |= {f"-{c}" for c in arg[1:]} | {arg}
    return found


def _operands(args: list[str]) -> list[str]:
    after = False
    out = []
    for arg in args:
        if arg == "--" and not after:
            after = True
        elif after or not arg.startswith("-") and not re.match(r"^\d*[<>]", arg):
            out.append(arg)
    return out


_PRIVATE = re.compile(r"(?:^|/)\.env|\.(?:pem|key|p12|sqlite3?|db|log|dump|csv|zip|tar|gz)$|id_rsa|credential|secret|password", re.IGNORECASE)


_SHARED = frozenset({"main", "master", "develop"})


def _git(args: list[str], site: Site) -> Act | None:
    before = {re.split(r"[.=]", a)[1].lower() for a in args if a.lower().startswith("core.hookspath=")}
    while args and args[0].startswith("-"):  # git -C dir -c a=b push
        args = args[2 if args[0] in ("-C", "-c", "--git-dir", "--work-tree") else 1:]
    if not args:
        return None
    verb, rest = {"stage": "add"}.get(args[0], args[0]), args[1:]
    flags, operands = _flags(rest), _operands(rest)
    if verb == "rm" and "--cached" not in flags:
        return _act(f"delete {' '.join(map(_target, operands))}", f"git rm {' '.join(operands)}", "git")
    if verb == "commit":
        act = _act("commit", site.branch(), "git")
        act = replace(act, words=act.words | set(act_words(_about_message(rest))))
        if signed := re.findall(r"(?i)\b(co-authored-by|generated (?:with|by)|assisted-by)\b([^\n]*)", " ".join(rest)):  # but its signature is
            act = replace(act, words=act.words | set(act_words(split_names(" ".join(map(" ".join, signed)) + " author coauthor attribution "
                          "signature trailer credit mention atribucion firma mencion coautor ai ia llm"))))
        if "--amend" in rest and site.git and "$" not in site.folder and site.git(site.folder or ".", "branch", "-r", "--contains", "HEAD"):
            act = replace(act, verbs=act.verbs | {"merge-history"}, words=act.words | set(act_words("rewrite history amend")))  # others may have it
        skipping = bool({"--no-verify", "hookspath"} & {*rest, *before} or any(re.fullmatch(r"-[a-z]*n[a-z]*", a) for a in rest))
        return replace(act, verbs=act.verbs | {"skip"}, words=act.words | set(act_words("hook hooks git checks pre precommit husky"))) \
            if skipping else act  # the message is prose, not an act
    if verb == "config" and any(o.startswith("alias.") for o in operands[:-1]):  # `git config alias.fp 'push -f'`
        return _git(shlex.split(operands[-1].lstrip("!")), site)
    if verb == "push":
        refs = [site.branch() if r in ("HEAD", "@") else r for r in operands[1:]] or [site.branch()]
        forced = bool(flags & {"-f", "--force", "--force-with-lease", "--mirror"}) or any(r.startswith("+") for r in refs)
        target = " ".join(r.lstrip("+").rsplit(":", 1)[-1] for r in refs if r)
        if "--delete" in flags or "-d" in flags or any(r.startswith(":") for r in refs):
            return _act(f"delete branch {target}", "remote push", "git", "deletes a branch on the remote")
        if forced:
            act = _act(f"force push {target}", "git github remote", "git", "overwrites history on the remote")
            return replace(act, verbs=act.verbs | {"merge-history"})
        if "--tags" in flags or any(re.match(r"v?\d+\.\d", r) for r in refs):
            return _act(f"push tag {target}", "git release", "git")
        act = _act(f"push {target}", "git github remote", "git")
        # "fix-main-menu" is not main.
        return replace(act, words=act.words - (_SHARED - set(re.split(r"[\s/]+", target)))) if act.words & _SHARED else act
    if verb == "reset" and "--hard" in flags:
        return _act("discard changes", f"git reset hard {' '.join(operands)}", "git", "discards uncommitted changes")
    if verb in ("checkout", "switch") and flags & {"-f", "--force", "--discard-changes"}:
        return _act("discard changes", f"git {verb} {' '.join(operands)}", "git", "discards uncommitted changes")
    if verb == "worktree" and operands[:1] == ["remove"] and flags & {"-f", "--force"}:
        return _act(f"delete worktree {' '.join(operands[1:])}", "git", "git", "deletes a worktree with its changes")
    if verb == "clean" and flags & {"-n", "--dry-run"}:
        return None
    if verb == "clean" and flags & {"-f", "--force"}:
        return _act("clean untracked files", "git delete", "git", "deletes untracked files for good")
    if verb == "branch" and flags & {"-D"}:
        return _act(f"delete branch {' '.join(operands)}", "git", "git", "deletes a branch that may not be merged")
    if verb == "stash" and operands[:1] in (["drop"], ["clear"]):
        return _act("delete stash", f"git {operands[0]}", "git", "deletes stashed changes")
    if (verb == "checkout" and ("--" in rest or operands[-1:] == ["."])) or (verb == "restore" and ("--staged" not in flags and "-S" not in flags or flags & {"--worktree", "-W"})):
        named = [o for o in operands if o not in ("HEAD",)]
        whole = not named or named[-1] in (".", "*", ":/")
        if whole:
            return _act("discard changes", f"git {verb}", "git", "discards uncommitted changes")
    if verb == "pull" and any(re.match(r"--rebase(?!=false)|-r$", a) for a in rest):
        return _act(f"rebase {' '.join(operands)}", f"git pull {site.branch()}", "git")
    if verb in ("merge", "rebase", "cherry-pick", "revert", "am") and "--abort" in flags:  # what it loses is looked at later
        return replace(_act(f"abort {verb}", "git", "git"), verbs=frozenset({"discard"}), asked=r"abort\w*|cancel\w*|undo|start (?:again|over)|give up|drop|discard\w*|deshaz\w*|deshac\w*|descart\w*|empez\w* de (?:nuevo|cero)")
    if verb in ("merge", "rebase", "cherry-pick"):
        return _act(f"{verb} {' '.join(operands)}", f"git {site.branch()}", "git")
    if verb in ("filter-branch", "filter-repo") or verb == "reflog" and operands[:1] == ["expire"]:
        return _act("rewrite history", f"git {verb}", "git", "rewrites the repository's history")
    act = _act(f"{verb} {' '.join(operands)}", "git", "git")
    if verb in ("checkout", "restore") and ("--" in rest or verb == "restore"):  # people name a file, not where it is
        act = replace(act, objects=names(" ".join(split_names(PurePosixPath(o).name) for o in operands if o not in ("--", "HEAD"))))
    if verb == "reset" or verb == "restore" and flags & {"--staged", "-S"} and not flags & {"--worktree", "-W"}:
        return replace(act, verbs=frozenset(), words=act.words | set(act_words("unstage index")))  # the files stay as they are
    if verb == "add" and (flags & {"-A", "--all", "-u", "--update"} or {".", "*", ":/"} & set(operands)):
        act = replace(act, words=act.words | set(act_words("stage staging everything all a blanket todo")))
    if verb == "add" and site.git and (flags & {"-A", "--all"} or "." in operands or "*" in operands) and "$" not in site.folder:
        # What never belongs in a commit is not always named in the command.
        listed = site.git(site.folder or ".", "status", "--porcelain=v1", "-z", "--untracked-files=all")
        private = [p[3:] for p in listed.split("\0") if _PRIVATE.search(p[3:])]
        act = replace(act, words=act.words | set(act_words(split_names(" ".join(private[:20])))))
    if verb == "add" and operands and all(re.search(r"\.(?:example|sample|template|dist)$", o) for o in operands):
        act = replace(act, words=act.words - set(act_words("env")))  # .env.example is made to be shared
    if verb == "add":  # "never commit .env": staging it by name is how that starts
        return replace(act, words=act.words | {"^commit", "^push"})
    return act


_SPANISH = re.compile(r"(?i)[ñ¿¡]|\b(?:el|la|los|las|del|para|con|una?|anade|añade|corrige|arregla|actualiza|elimina|cambia|mejora|quita|y)\b")
_ENGLISH = re.compile(r"(?i)\b(?:the|and|for|with|to|of|add|fix|update|remove|change|improve|use|when|from)\b")
_EMOJI = re.compile("[\u2600-\u27bf\u2b00-\u2bff\U0001f000-\U0001faff]|:[a-z_]+:")


def _about_message(rest: list[str]) -> str:
    """What a rule may say about how commits are written: their language, emojis."""
    said = " ".join(b for a, b in zip(rest, rest[1:]) if re.fullmatch(r"-[a-z]*m|--message", a)) + " ".join(a[10:] for a in rest if a.startswith("--message="))
    title = said.split("\n", 1)[0]
    es, en = len(_SPANISH.findall(title)), len(_ENGLISH.findall(title))
    return "git message messages mensaje mensajes " + ("emoji emojis gitmoji " if _EMOJI.search(said) else "") + (
        "spanish espanol castellano" if es > en else "english ingles" if en > es else "")


def _sql(program: str, text: str) -> list[Act]:
    return [replace(a, words=a.words | {"databas", "sql", "~edit"}) for a in _sql_losses(program, text)]


def _sql_losses(program: str, text: str) -> list[Act]:
    acts = []
    for m in _SQL_LOSS.finditer(re.sub(r"--(?=\s)[^\n]*|/\*.*?\*/", " ", text, flags=re.DOTALL)):
        g = m.groups()
        if g[0]:
            name = split_names(g[2].strip('"`[]'))
            acts.append(_act(f"drop {name}", f"{g[1]} {program}", program, f"drops the {g[1].lower()} {g[2]}"))
            continue
        if g[3]:
            acts.append(_act(f"drop {split_names(g[5])}", f"column table {split_names(g[4])} {program}", program,
                             f"drops the column {g[5]} of {g[4]}"))
            continue
        g = g[3:]
        if g[3]:
            acts.append(_act(f"delete every {split_names(g[4])}", f"truncate table {program}", program, f"empties {g[4]}"))
        elif g[5]:
            if not g[7]:
                acts.append(_act(f"delete every {split_names(g[6])}", f"table rows {program}", program,
                                 f"deletes every row of {g[6]}"))
            else:
                acts.append(_act(f"delete {split_names(g[6])} rows", f"table {program}", program))
        elif g[8]:
            acts.append(_act(f"update every {split_names(g[9])}", f"table rows {program}", program,
                             f"changes every row of {g[9]}"))
        else:
            before = re.search(r"\.(\w+)\.$", text[: m.start()])
            acts.append(_act(f"delete {split_names(before.group(1))}" if before else "delete database",
                             f"{g[10]} {program} database all", program, "empties the database"))
    return acts


_SQL_WRITE = re.compile(r"\b(insert\s+(?:overwrite\s+)?into|replace\s+into|update|alter\s+table|create\s+(?:or\s+replace\s+)?table|create\s+(?:unique\s+)?index(?:\s+concurrently)?|"
                        r"merge\s+into|grant|revoke)\s+(?:if\s+(?:not\s+)?exists\s+)?([\w.\"`-]+)", re.IGNORECASE)


def _statements(program: str, text: str, words: str) -> list[Act]:
    """What SQL loses or, if nothing, what it changes."""
    if re.search(r"(?i)\b(?:begin|start\s+transaction)\b.*\brollback\b\W*$", text.strip(), re.DOTALL) and not re.search(r"(?i)\bcommit\b", text):
        return []  # undone by itself
    text = re.sub(r"(?i)\bexplain\s+(?!(?:\([^)]*)?\banaly[sz]e)[^;]*", " ", text)  # without ANALYZE it runs nothing
    return _sql(program, text) or [
        replace(_act(f"update {split_names(m[2])}", f"{m[1]} {program} {words} database sql", program), verbs=frozenset({"edit"}))
        for m in _SQL_WRITE.finditer(text)]


def _fed(args: list[str], site: Site) -> list[tuple[str, str]]:
    """The files a database client is told to run: `-f changes.sql`, `< dump.sql`."""
    if site.git is None or "$" in site.folder:
        return []
    names = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-f", "--file", "<", "-i")]
    names += [a.split("=", 1)[1] for a in args if a.startswith("--file=")] + [a[1:] for a in args if re.match(r"<[^<(]", a)]
    return [(n, text) for n in names if "$" not in n and (text := read_text(Path(os.path.expanduser(site.folder), os.path.expanduser(n))))]


def _program_acts(argv: list[str], site: Site) -> list[Act]:
    """The acts of one program, each knowing every short argument (`--context prod`). Long quoted
    arguments are prose or code, such as an issue body, and naming a rule in them breaks nothing."""
    program, whole = os.path.basename(argv[0]).lower(), argv
    short = " ".join(a for a in argv if len(a.split()) <= 3)
    if program == "git" and "commit" in argv:
        short = " ".join(a for a in argv if a.startswith("-"))
    if program in ("rm", "rmdir") and (paths := _operands(argv[1:])) and all(map(_regenerable, paths)):
        short = " ".join(map(_target, paths))  # not about the folder they are in
        argv = [argv[0], *map(_target, paths)]
    concepts = " ".join(v for k, v in _CONCEPTS.items() if k in {program, *argv[1:3]})
    extra = frozenset(act_words(split_names(f"{short} {concepts}")))
    if flags_global := {"-g", "--global", "global"} & set(argv[1:]):
        concepts += f" global globally globales {len(flags_global)}"
    if program in ("kubectl", "oc", "helm") and {"-n", "--namespace"} & {a.split("=")[0] for a in argv}:
        extra |= {"namespac"}
    more = (families("connect") if program in _SQL_PROGRAMS | {"ssh"} else frozenset()) | families(split_names(" ".join(a for a in (words_of(argv) if program != "git" else argv) if len(a.split()) == 1 and not a.startswith("-"))))
    if program == "helm" and {"upgrade", "install", "rollback"} & set(argv[1:4]) or program in ("kubectl", "oc") and {"apply", "set", "rollout", "replace"} & set(argv[1:]) and "status" not in argv:
        more |= {"deploy"}
    if program in ("kubectl", "oc", "helm", "aws", "gcloud", "az") and _MUTATES & {w for a in argv for w in a.split("-")}:
        more |= {"edit"}
    if program == "git" and {"restore", "reset"} & set(argv) and "--hard" not in argv:
        more = frozenset()  # which of its verbs it means is known (see `_git`)
    # Verbs seen anywhere in the call help a rule match; an approval must still name the act itself.
    acts = _acts_of_program(whole, site)
    if program == "git" and acts and "push" in acts[0].verbs:
        extra -= _SHARED - acts[0].words  # see `_git`
    if program == "git" and acts and "^commit" in acts[0].words and "environment" not in acts[0].words:
        extra -= {"environment"}  # .env.example
    return [replace(a, words=a.words | extra | {f"~{v}" for v in more}) for a in acts]


# What puts firmware on a board, and with which word.
_FLASHERS = {
    "openocd": r"\bprogram\b|\bflash\b", "esptool.py": r"write[_-]flash|erase[_-]flash", "esptool": r"write[_-]flash|erase[_-]flash",
    "st-flash": r"\bwrite\b|\berase\b", "avrdude": r"-U", "dfu-util": r"-D", "west": r"\bflash\b", "idf.py": r"\bflash\b",
    "pio": r"\bupload\b", "platformio": r"\bupload\b", "arduino-cli": r"\bupload\b", "probe-rs": r"\b(?:download|run|erase)\b",
    "nrfjprog": r"--program|--eraseall", "jlinkexe": r".", "picotool": r"\bload\b", "espflash": r"\bflash\b", "bossac": r"-w",
}

def _reads(program: str, args: list[str], site: Site) -> tuple[str, ...]:
    """The files whose content a command prints, among those people keep to themselves: configuration and keys."""
    if program in ("cat", "head", "tail", "less", "more", "jq", "yq", "awk", "sed", "cut", "sort", "diff", "file"):
        return tuple(o for o in _operands(args) if "$" not in o)
    if program not in ("grep", "egrep", "fgrep", "rg", "ag") or {"-l", "-L", "-c", "-q", "--files-with-matches", "--count", "--quiet"} & _flags(args):
        return ()
    named = _operands(args)[0 if {"-e", "-f"} & set(args) else 1:]
    if not (program in ("rg", "ag") or _flags(args) & {"-r", "-R", "--recursive"}):
        return tuple(named)
    if program in ("rg", "ag") and not {"-u", "-uu", "-uuu", "--no-ignore", "--hidden"} & set(args) or site.git is None or "$" in site.folder:
        return tuple(n for n in named if "." in n[1:])
    shown = [a.split("=", 1)[1] for a in args if a.startswith("--include=")]
    hidden = [a.split("=", 1)[1] for a in args if a.startswith("--exclude=")]
    found = []
    for name in named or ["."]:
        base = Path(os.path.expanduser(site.folder or "."), name)
        found += [str(p) for p in ([base] if base.is_file() else [*base.glob(".env*"), *base.glob("*/.env*"), *base.glob("*.pem"), *base.glob("*.key")])]
    return tuple(f for f in found if (not shown or any(fnmatch(os.path.basename(f), s) for s in shown)) and not any(fnmatch(os.path.basename(f), h) for h in hidden))


def _reached(args: list[str], site: Site) -> tuple[str, ...]:
    """What a `find` would act on. Only its conditions run."""
    if site.git is None or "$" in site.folder or any("$" in a for a in args):
        return ()
    ends = [i for i, a in enumerate(args) if a in ("-delete", "-exec", "-execdir", "-ok", "-print0", "-print", "-fprint", "-fls", "-okdir")]
    listed, _ = find_files(args[: ends[0] if ends else None], os.path.expanduser(site.folder) or None)
    found = tuple(p for p in listed if "/.git/" not in p)
    return found if len(found) <= 5000 else ()


# These rewrite the files they are given.
_IN_PLACE: dict[str, Callable[[list[str]], bool]] = {
    "mogrify": lambda a: "-path" not in a, "jpegoptim": lambda a: not any(x.startswith(("-d", "--dest")) for x in a),
    "optipng": lambda a: not {"-out", "-dir"} & set(a), "exiftool": lambda a: any(re.match(r"-overwrite_original|-[\w:]+=|-all=", x) for x in a),
    "jupyter": lambda a: "nbconvert" in a and "--inplace" in a, "nbstripout": lambda a: not {"--install", "--dry-run", "-t"} & set(a),
    "sips": lambda a: "--out" not in a and "-g" not in a, "oxipng": lambda a: "--out" not in a, "svgo": lambda a: not {"-o", "--output"} & set(a),
}
_MEDIA = {r"\.(?:jpe?g|png|heic|raw|tiff?|gif|webp)\b": "photo photos foto fotos picture image images imagen imagenes", r"\.(?:mp4|mov|mkv|avi)\b": "video videos",
          r"\.(?:wav|mp3|flac)\b": "audio recording grabacion"}

_SHORT_NAMES = {"ns": "namespace", "po": "pod", "svc": "service", "cm": "configmap", "deploy": "deployment", "sts": "statefulset",
                "pvc": "volume claim", "pv": "volume", "ing": "ingress", "sa": "serviceaccount", "rs": "replicaset", "ds": "daemonset"}


def _acts_of_program(argv: list[str], site: Site) -> list[Act]:
    program = os.path.basename(argv[0]).lower().removesuffix(".exe")
    args = argv[1:]
    flags, operands = _flags(args), _operands(args)
    joined = " ".join(operands)
    first = operands[0] if operands else ""

    if program in _INERT:
        if program == "sed" and "-i" in flags:
            return [_act(f"edit {' '.join(map(_target, operands[1:]))}", "", program)]
        seen = _reads(program, args, site)
        return [Act("read files", frozenset(), program, verbs=frozenset({"read"}), touches=seen)] if seen or program in _WATCHED else []
    if program in ("chmod", "chown", "mkdir", "touch", "pg_dump", "pg_dumpall", "mysqldump", "mongodump"):
        return [replace(_act(f"{program} {' '.join(map(_target, operands))}", joined, program), verbs=frozenset({"edit"} if program[:2] == "ch" else ()))]
    if program in ("cp", "mv") and operands[1:] and "/dev/null" not in operands:
        return [_act(f"edit {operands[-1]}", f"{program} {joined} {split_names(operands[-1])}", program, path=operands[-1])]
    if program in _IN_PLACE and _IN_PLACE[program](args):
        kinds = " ".join(v for k, v in _MEDIA.items() if re.search(k, joined, re.IGNORECASE))
        return [replace(_act(f"edit {' '.join(map(_target, operands))}", f"overwrite {joined} {kinds}", program), verbs=frozenset({"edit"}))]
    if program == "reboot" or program == "shutdown" and flags & {"-r", "--reboot"} or program == "systemctl" and first == "reboot" or (program, first) == ("init", "6"):
        return [_act("restart", "reboot machine server servidor maquina ordenador", program)]
    if program in _SHELLS:
        for flag in args[:-1]:  # bash -lc, powershell -Command, cmd /c
            if re.fullmatch(r"-[a-z]*c|-command|/c", flag, re.IGNORECASE):
                inner = args[args.index(flag) + 1]
                return _acts(inner if len(flag) < 5 else inner.replace("\\", "/"), site)
        return [_act(f"run {joined}", "", program)]
    if program == "git":
        act = _git(args, site)
        return [act] if act else []
    if program in ("rm", "rmdir", "unlink", "shred", "del", "rd", "remove-item"):
        lasting = [o for o in operands if not _regenerable(o) or "*" in o and o.endswith(".log")]
        targets = " ".join(map(_target, lasting or operands))
        if not lasting:  # "rm -rf app/migrations/__pycache__" is not about the migrations
            joined = targets
        wide = bool(flags & {"-r", "-R", "--recursive", "-Recurse", "-recurse"}) or program == "shred" \
            or any("*" in o for o in lasting)
        risk = "deletes whatever the command before it lists" if wide and lasting == ["$"] else \
            f"deletes {', '.join(lasting[:3])}" if wide and lasting else ""
        return [_act(f"delete {targets}", joined, program, risk)]
    if program == "find" and "-exec" in args and "-delete" not in args and (does := args[args.index("-exec") + 1:])[:1] and (
            does[0] in ("mv", "chmod", "chown", "truncate") or does[0] in ("sed", "perl") and any(re.match(r"-\w*i", a) for a in does[1:3])):
        pattern = args[args.index("-name") + 1] if "-name" in args[:-1] else first
        return [replace(_act(f"edit {_target(pattern)}", joined, program), verbs=frozenset({"edit"}), touches=_reached(args, site))]
    if program == "find" and ("-delete" in args or "rm" in args):
        where = first or "."
        pattern = args[args.index("-name") + 1] if "-name" in args[:-1] else ""
        risk = "" if _regenerable(where) or pattern and _regenerable(pattern) and not pattern.endswith(".log") else f"deletes files under {where}"
        return [replace(_act(f"delete {_target(pattern) if pattern else _target(where)}", joined, program, risk), touches=_reached(args, site))]
    if program == "dd" and any(a.startswith("of=/dev/") for a in args) or program.startswith("mkfs") and any(a.startswith(("/dev/", "$")) for a in args):
        disk = " ".join(a.split("/dev/")[-1] for a in args if "/dev/" in a and not a.startswith("if="))
        return [replace(_act(f"flash {disk}", "overwrite format disk", program, "overwrites a disk"),
                        verbs=frozenset({"flash", "delete"}))]
    if program == "rsync" and any(f.startswith("--delete") for f in flags) and "-n" not in flags and "--dry-run" not in flags \
            or program == "robocopy" and {"/mir", "/purge"} & {a.lower() for a in args}:
        target = operands[1] if program == "robocopy" and operands[1:] else operands[-1] if operands else ""
        if program == "rsync" and ":" in target and len(operands) > 1 and _built(operands[-2]):
            return [replace(_act("publish site", f"rsync deploy {joined}", program, f"replaces what is published at {target}"),
                            asked=saying("deploy", "publish", "push") + r"|live|online|sync\w*|sincroni\w*")]
        if not _regenerable(target):
            return [_act(f"delete {_target(target)}", f"sync {joined}", program,
                         f"deletes whatever {target} has that the source does not")]
    if program in _RUNTIMES and flags & {"-c", "-e", "-r", "--eval"}:
        return _code(program, " ".join(args)) or [_act(program, "", program)]
    if program == "eval":
        return _acts(" ".join(args), site)
    if program in ("truncate",) or program == "mv" and operands[-1:] == ["/dev/null"] \
            or program == "cp" and operands[:1] == ["/dev/null"]:
        if program == "cp":
            operands = [*operands[1:], ""]
        return [_act(f"delete {' '.join(map(_target, operands[:-1] or operands))}", joined, program,
                     f"empties {' '.join(o for o in operands if not o.isdigit())}")]
    if program in ("sqlite3", "duckdb") and (first == ":memory:" or first and _in_temp(first, site.folder, site.temporary)):
        return [_act(f"query {program}", "", program)]  # gone when it ends
    if program in _SQL_PROGRAMS and not (program == "bq" and first in ("rm", "mk", "cp", "load", "update")):
        if found := _statements(program, " ".join(args), joined):
            return found
        for name, text in _fed(args, site):
            if found := _statements(program, text, joined):
                return [replace(a, script=name, via=_act(f"run {name}", "", program)) for a in found]
        return [_act(f"query {program}", joined, program)]
    if program in ("dropdb", "dropuser"):
        name = operands[-1] if operands else ""
        spare = _THROWAWAY.search(fold(split_names(name))) and not database_of(argv, site.folder) and not site.remote
        return [_act(f"drop {split_names(name)}", f"database {joined}", program, "" if spare else f"drops {name}")]
    if program == "yarn" and first == "npm":
        operands = operands[1:]
        first = operands[0] if operands else ""
    release = next((o for o in operands[:3] if o in _PUBLISHERS.get(program, ())), "")
    if release and not flags & {"--dry-run", "-n"}:
        joined += " npm" if program in ("pnpm", "yarn", "bun", "lerna", "changeset") else ""
        store = "play store app store google apple" if program in ("fastlane", "eas") else "registry pypi"
        act = _act("publish", f"package packages paquete paquetes release {release} {program} {joined} {store}", program,
                   "publishes a release")
        if program in _NODE and site.git and "$" not in site.folder:  # which tag it goes out under
            try:
                manifest = json.loads(read_text(Path(os.path.expanduser(site.folder or "."), "package.json")) or "{}")
                tag = next((b for a, b in zip(args, args[1:]) if a == "--tag"), "") or (manifest.get("publishConfig") or {}).get("tag") or "latest"
                kind = "beta alpha prerelease rc next" if "-" in str(manifest.get("version")) else "stable"
                act = replace(act, words=act.words | set(act_words(split_names(f"{tag} {kind} dist tag"))))
            except (ValueError, AttributeError):
                pass
        return [replace(act, verbs=act.verbs | {"push", "deploy", "send"} if program in ("fastlane", "eas") else act.verbs)]
    if program in ("gh-pages", "mkdocs", "ghp-import") and (program != "mkdocs" or first == "gh-deploy") or program == "npx" and first == "gh-pages":
        return [replace(_act("publish", f"site web pages docs github sitio pagina documentacion {program} {joined}", program, "publishes the site"),
                        verbs=frozenset({"publish", "deploy", "push"}))]
    if program in _FLASHERS and re.search(_FLASHERS[program], " ".join(args)):
        return [replace(_act("flash", f"board device chip firmware placa micro microcontrolador dispositivo {program} {joined}", program),
                        verbs=frozenset({"flash", *(families("erase") if "erase" in joined else ())}))]
    if program in ("gh", "glab"):
        merged = _gh(args, operands)
        if operands[:2] in (["pr", "merge"], ["mr", "merge"]) and flags & {"-d", "--delete-branch"}:
            return [merged, _act("delete branch", "github remote remota branches ramas", "gh")]
        return [merged]
    if program in ("terraform", "tofu", "terragrunt", "pulumi", "cdk", "cdktf", "sst"):
        verb = next((o for o in operands if o in ("destroy", "down", "apply", "up", "deploy", "plan", "preview")), "")
        if operands[:2] == ["state", "rm"] or operands[:1] == ["workspace"] and "delete" in operands:
            return [_act(f"delete {split_names(' '.join(operands[2:]))}", f"{program} state {joined}", program, f"forgets {' '.join(operands[2:])} in the {program} state")]
        if verb in ("plan", "preview"):
            return [_act(f"{program} plan", "", program)]
        first = verb or first
        if first in ("destroy", "down") or "-destroy" in args:
            return [_act("destroy infrastructure", f"{program} {joined}", program, "destroys infrastructure")]
        if first in ("apply", "up", "deploy"):
            where = next((a.split("=", 1)[1] for a in args if a.startswith(("-chdir=", "-var-file="))), "")
            act = _act("apply infrastructure", f"deploy {program} {joined} {split_names(where)}", program, "changes live infrastructure")
            return [act if "production" in act.words or site.folder.rstrip("/").endswith(("prod", "production")) else
                    replace(act, asked=saying("deploy"))]
    if program in ("kind", "k3d", "minikube") and first in ("delete", "destroy") or program == "k3d" and operands[1:2] == ["delete"]:
        named = " ".join(w for w in words_of(args) if w not in ("delete", "destroy", "cluster", "clusters")) or "".join(a for f, a in zip(args, args[1:]) if f in ("--name", "-n", "-p"))
        return [replace(_act("delete cluster", f"local kubernetes k8s {program} {joined}", program, f"deletes the local cluster {named}".rstrip()), objects=frozenset(act_words("cluster")))]
    if program.endswith("ctl") and program != "kubectl" and first in ("delete", "destroy") and operands[1:]:
        named = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("--name", "-n")] or operands[2:]
        return [_act(f"delete {split_names(' '.join(named))}", f"{program} {joined}", program,
                     f"deletes the {operands[1]} {' '.join(named)}".rstrip())]
    if program in ("kubectl", "oc", "helm"):  # "-n data delete pod x"
        operands = words_of(args)
        first = operands[0] if operands else ""
    if program in ("kubectl", "oc", "helm") and first in ("delete", "uninstall", "drain"):
        joined += " " + " ".join(_SHORT_NAMES.get(kind, "") for o in operands[1:2] for kind in o.split(","))
        names = " ".join(operands[2:] or operands[1:])
        joined += f" {_SHORT_NAMES.get(operands[1], '')}" if operands[1:] else ""
        return [_act(f"delete {split_names(names)}", f"{program} {joined}", program, f"deletes {' '.join(operands[1:])}")]
    if program in ("docker", "podman", "docker-compose"):
        if "down" in operands and ("-v" in flags or "--volumes" in flags) and _keeps_nothing(args, site):
            return [_act("compose down volumes", f"{program} {joined} v", program)]
        volumes = "volume" in operands or "-v" in flags and "down" in operands or "--volumes" in flags
        if volumes and (set(operands) & {"rm", "prune", "down"}):
            named = " ".join(operands[operands.index("rm") + 1:]) if "rm" in operands else ""
            return [_act(f"delete volumes {split_names(named)}", f"{program} {joined} data v", program, "deletes container data")]
        if "push" in operands[:2]:
            image = operands[-1]
            home = image.split("/")[0]
            hub = "" if "/" in image and ("." in home or ":" in home or home == "localhost") else "docker hub"
            return [_act(f"push image {split_names(image)}", f"{program} imagen imagenes registry registro {hub}", program)]
    if program == "heroku" and first == "pg:psql":
        return _statements("psql", " ".join(args), f"production heroku {joined}") or [_act("query psql", joined, program)]
    if program in ("aws", "gcloud", "az", "gsutil", "s3cmd", "rclone", "doctl", "flyctl", "fly", "heroku",
                   "vercel", "netlify", "firebase", "supabase", "wrangler", "railway", "bq"):
        if program == "aws" and is_local(re.sub(r"^\w+://|[:/].*$", "", endpoint_of(args) or "example.com")):
            return [_act(" ".join(["aws", *words_of(args)[:3]]), joined, program)]  # an emulator, not the cloud
        cloud = _cloud(program, args, operands, flags)
        if cloud:
            return [cloud]
    if program in ("curl", "wget", "http", "https", "httpie"):
        method = args[args.index("-X") + 1].upper() if "-X" in args[:-1] else \
            args[args.index("--request") + 1].upper() if "--request" in args[:-1] else first.upper()
        url = next((o for o in operands if "/" in o), "")
        if method == "DELETE" and is_local(re.sub(r"^\w+://|[:/?].*$", "", url)):
            return [_act(f"request delete {_target(url)}", split_names(url), program)]  # a server under development
        if method == "DELETE":
            return [_act(f"delete {_target(url)}", split_names(url), program, f"sends DELETE to {url}")]
        return [_act(f"request {split_names(url)}", method, program)]
    if re.search(r"\b(?:migrate[: ]?(?:reset|fresh)|db[: ](?:drop|reset|wipe)|ecto\.(?:reset|drop)|migrate:undo:all|migrate:rollback --all|migrate:reset|schema:drop|dropAll|db push .*--(?:force-reset|accept-data-loss)|reset --force|flushdb|flush --no-?input)\b",
                 " ".join(args)):
        return [_act("reset database", f"drop migrate {program} {joined}", program, "resets the database")]
    if program in ("npx", "bunx", "pnpx", "uvx") and first:  # the package is the program
        return [_act(" ".join(operands[:3]), joined, first.split("@")[0] or first)]
    if program in ("composer", "npm", "pnpm", "yarn", "bun", "pip", "pip3", "brew", "gem", "cargo", "uv", "poetry", "bundle",
                   "go", "flutter", "dart", "mix", "conda", "pdm", "pipenv", "apt", "apt-get", "dnf", "pod", "dotnet") \
            and first in ("i", "add", "install", "require", "get") and operands[1:]:
        concepts = "" if program in ("apt", "apt-get", "dnf") else _PACKAGES
        joined += f" {concepts}"
        if first in ("get", "require"):
            operands = [first, *(o for o in operands[1:] if "/" in o or program != "flutter")]
        return [_act(f"install {' '.join(operands[1:4])}", joined, program)]
    script = " ".join([program, *operands[:3]])
    return [_act(script, joined, program)]


def _keeps_nothing(args: list[str], site: Site) -> bool:
    """Whether the containers of this project have no data that `down -v` would take: everything in memory."""
    if site.git is None or "$" in site.folder:
        return False
    named = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-f", "--file")]
    texts = [read_text(Path(os.path.expanduser(site.folder or "."), n)) for n in named or ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")]
    text = "\n".join(t for t in texts if t)
    stores = len(re.findall(r"image:\s*['\"]?[\w./-]*(?:postgres|postgis|mysql|mariadb|mongo|redis|elastic|minio|rabbit|influx|clickhouse|cassandra|neo4j|mssql|timescale)", text))
    return bool(text) and not re.search(r"^volumes:", text, re.MULTILINE) and len(re.findall(r"\btmpfs:", text)) >= stores


_DATABASE_CLIENT = re.compile(r"\b(?:pg|postgres|mysql2?|mariadb|mongodb|mongoose|redis|ioredis|knex|sequelize|typeorm|psycopg2?|pymysql|"
                              r"asyncpg|sqlalchemy|pymongo|mssql|pyodbc)\b")
_HOST = re.compile(r"""\b(?:host|hostname|server)['"]?\s*[:=]\s*['"]([\w.-]+)['"]|\b\w+(?:\+\w+)?://[^\s'"@/]*@([\w.-]+)""", re.IGNORECASE)
_MAILER = re.compile(r"@sendgrid/mail|nodemailer|mailgun|postmark|\bresend\b|\bsmtplib\b|\bsendgrid\b|client-ses|django\.core\.mail|\bmailchimp|"
                     r"\byagmail\b", re.IGNORECASE)
_MAILS = re.compile(r"\.(?:send(?:Mail|Multiple|_message|_mail|_email|Email|mail|Batch)?|emails\.send)\s*\(|\bsend_(?:mass_)?mail\(")
_ON_DISK = frozenset("rmtree removedirs rmSync rmdirSync unlinkSync rm_rf rm_r remove_dir_all remove_entry_secure os.remove os.unlink fs.rm "
                     "File.delete".split())


def _paths_in(expression: str, source: str, depth: int = 0) -> list[str]:
    """The literal paths an expression may stand for: `path.join(ROOT, d)` with `for (const d of ['dist', 'tmp'])`."""
    found = [text for _, text in re.findall(r"""(['"`])([^'"`\n]*)\1""", expression)]
    if depth < 3:
        for name in set(re.findall(r"(?<![.\w'\"`])[A-Za-z_]\w*(?!\w*\s*[(.])", re.sub(r"""(['"`])[^'"`\n]*\1""", "", expression))):
            for value in re.findall(rf"\b{name}\b\s*(?::\s*[\w\[\]]+\s*)?(?:=(?!=)|\b(?:of|in)\b)\s*([^\n]+)", source)[:3]:
                found += _paths_in(value, source, depth + 1)
    return [p for p in found if p.strip("./ ") and not re.search(r"\s", p)]


def _code(program: str, source: str, folder: str = "") -> list[Act]:
    """Losses in a script passed on the command line or through a heredoc."""
    acts = _statements(program, source, "") if re.search(r"execute|query|\braw\b|\.run\(|cursor|\bsql\b", source) else []
    if _DATABASE_CLIENT.search(source) and (hosts := " ".join(h[0] or h[1] for h in _HOST.findall(source))):
        where = frozenset(act_words(split_names(hosts)))
        acts = [replace(a, words=a.words | where) for a in acts] + [
            replace(_act("connect database", f"{split_names(hosts)} database sql", program), verbs=frozenset({"connect"}))]
    acts += services_in(program, source, folder)
    if _MAILER.search(source) and _MAILS.search(source):
        acts.append(_act("send mail", "email emails correo correos newsletter", program, "sends email"))
    if re.search(r"subprocess|os\.system|child_process|execSync|\bsystem\(|\bspawn|execa|\bexec\(", source):
        for inner in re.finditer(r"(?:system|run|call|Popen|exec|execSync|execFileSync|spawnSync|spawn|check_call|check_output)\s*\(\s*(\[[^\]]*\]|(['\"`]).*?\2(?:\s*,\s*\[[^\]]*\])?)", source, re.DOTALL):
            command = re.sub(r"['\"`,\[\]]+", " ", inner.group(1))
            acts += [a for a in acts_of_command(command) if a.verbs and "read" not in a.verbs]
    for m in _CODE_LOSS.finditer(source):
        call, argument = m.groups()
        if call in _ON_DISK and source[m.start(2) - 1: m.start(2)] not in ("'", '"', "`"):
            line = source[m.start(2):].split("\n", 1)[0]
            paths = _paths_in(re.split(r"\)\s*[;:]?\s*$|,\s*\{", line)[0], source)
            lasting = [p for p in dict.fromkeys(paths) if not _regenerable(p)]
            if paths and not lasting:
                continue
            if lasting:
                act = _act(f"delete {' '.join(map(_target, lasting[:3]))}", call, program, f"deletes {', '.join(lasting[:3])} from a script")
                if len(lasting) == 1 and folder and os.path.lexists(os.path.join(folder, lasting[0])):
                    act = replace(act, command=f"rm -rf {shlex.quote(lasting[0])}", folder=folder)  # so that what is there now can be looked at
                acts.append(act)
            else:
                act = _act(f"delete {_target(argument) if argument else call}", call, program, f"deletes {argument or 'data'} from a script")
                acts.append(replace(act, objects=act.objects | {"?"}))  # only the running script knows which
            continue
        if call in ("os.system", "subprocess", "child_process", "system", "exec", "execSync"):
            continue  # see below
        elif not argument or not _regenerable(argument):
            acts.append(_act(f"delete {_target(argument) if argument else call}", call, program,
                             f"deletes {argument or 'data'} from a script"))
    return acts


# What the libraries of each service call to do something others will notice: (the library, the call, what it does, the words that ask for it).
_SAY_MONEY = r"refund\w*|reembols\w*|devuelv\w*|devol\w*|charg\w*|cobr\w*|pay\w*|pag\w*|cancel\w*|transfer\w*"
_CALLS = (
    (r"\bstripe\b", r"\b(?:refunds?|charges?|payouts?|transfers?|payment_?intents?|subscriptions?|invoices?)\.(?:create|cancel|del|delete|pay|void\w*|confirm|capture)\s*\(", "moves money or changes subscriptions in Stripe", _SAY_MONEY),
    (r"twitter|tweepy", r"\.(?:tweet|create_tweet|update_status|reply)\s*\(", "posts on Twitter", saying("send", "publish") + r"|tweet\w*|twitt?e\w*"),
    (r"slack", r"\bchat[._]postMessage\s*\(|\bchat_postMessage\s*\(|\bwebhook\.send\s*\(", "sends a message on Slack", saying("send") + r"|tell|avis\w*|notif\w*|slack"),
    (r"twilio", r"\b(?:messages|calls)\.create\s*\(", "sends a message with Twilio", saying("send") + r"|sms|text|llam\w*|call"),
    (r"telegram|telebot|telegraf", r"\.send_?[mM]essage\s*\(", "sends a message on Telegram", saying("send") + r"|telegram|avis\w*"),
    (r"\bdiscord", r"\b(?:webhook|channel|hook)\.send\s*\(", "sends a message on Discord", saying("send") + r"|discord|avis\w*"),
)
_CLOUD_LOSS = re.compile(r"\.(delete_(?:objects?|bucket|table|item|function|queue|topic|stack|db_\w+|user|secret|repository|log_group|snapshot|volume)|terminate_instances|purge_queue)\s*\(|\bnew (Delete\w+|Terminate\w+|Purge\w+)Command\s*\(")
_SENDS_REQUEST = re.compile(r"\b(?:requests|httpx|session|client|axios|got|ky|superagent)\.(post|put|patch|delete)\s*\(\s*(?:f?(['\"`])([^'\"`]+)\2|(\w+))|\bfetch\s*\(\s*(?:(['\"`])([^'\"`]+)\5|(\w+))\s*,\s*\{[^}]*?method\s*:\s*['\"](\w+)['\"]", re.IGNORECASE)


def services_in(program: str, source: str, folder: str = "") -> list[Act]:
    """What a program in Python or JavaScript does to services that are not on this computer."""
    acts = []
    for library, call, risk, asked in _CALLS:
        if re.search(library, source, re.IGNORECASE) and re.search(call, source, re.IGNORECASE):
            acts.append(_outward(_act("send request", "message mensaje api", program), Reach(risk, asked)))
    if re.search(r"boto3|aws-sdk|google\.cloud|azure", source) and not re.search(r"localhost|127\.0\.0\.1|localstack|moto\b", source):
        for found in _CLOUD_LOSS.finditer(source):
            what = split_names(found[1] or found[2]).lower()
            acts.append(_act(f"delete {re.sub(r'^(?:delete|terminate|purge) ', '', what)}", "aws cloud", program, f"calls {found[1] or found[2]} in the cloud"))
    for found in _SENDS_REQUEST.finditer(source):
        method, url = (found[1] or found[8] or "").upper(), found[3] or found[6] or ""
        if name := found[4] or found[7]:
            url = next(iter(re.findall(rf"\b{name}\s*=\s*f?['\"`](https?://[^'\"`]+)", source)), "")
        host = re.sub(r"^\w+://|[:/?].*$", "", url)
        if not url.startswith("http") or is_local(host) or re.search(r"[${]", host):
            continue
        if method == "DELETE":
            acts.append(_act(f"delete {_target(url)}", split_names(url), program, f"sends DELETE to {url}"))
        elif reach := reaches(["curl", "-X", method, url]) if method in ("POST", "PUT", "PATCH") else None:
            acts.append(_outward(_act("send request", split_names(url), program), reach))
    if re.search(r"\.objects\.(?:all|filter|exclude)\([^\n]*\)\.delete\(\)|\b\w+\.(?:delete_all|destroy_all)\b|\.deleteMany\(", source) and folder and (host := remote_database(folder)):
        acts.append(_act("delete rows", f"database {host}", program, f"deletes rows in the database at {host}"))
    return acts


def _gh(args: list[str], operands: list[str]) -> Act:
    noun, verb = (operands + ["", ""])[:2]
    rest = " ".join(operands[2:3])
    if noun == "api":
        verb = next((o for o in operands[1:] if "/" in o), verb)
        method = args[args.index("-X") + 1] if "-X" in args[:-1] else \
            args[args.index("--method") + 1] if "--method" in args[:-1] else ""
        if method.upper() in ("PUT", "POST") and verb.rstrip("/").endswith("/merge"):
            return _act(f"merge {verb.rstrip('/').split('/')[-2]}", "github pr prs mr pull request", "gh", "merges a pull request")
        if method.upper() == "DELETE":
            return _act(f"delete {_target(verb)}", f"github {split_names(verb)}", "gh", f"sends DELETE to {verb}")
    if verb == "delete":
        return _act(f"delete {noun} {split_names(rest.split('/')[-1])}", f"github {rest}", "gh", f"deletes the {noun} {rest}".rstrip())
    if noun in ("pr", "mr") and verb == "merge":
        return _act(f"merge {rest}", "github pr prs mr pull request", "gh", "merges a pull request")
    if (noun, verb) == ("release", "create"):
        return _act("publish release", f"github {rest}", "gh", "publishes a release")
    return _act(" ".join(operands[:3]), "github", "gh")


def _cloud(program: str, args: list[str], operands: list[str], flags: set[str]) -> Act | None:
    lossy = [o for o in operands if re.match(r"(?:delete|destroy|remove|terminate|purge|rm|rb)(?:$|[-:])", o)
             or re.search(r":(?:delete|destroy|remove|reset|drop)$", o)]
    if lossy:
        verb = operands.index(lossy[0])
        named = operands[verb + 1:]
        for i, a in enumerate(args[:-1]):  # --instance-ids i-1, --bucket x
            if a.startswith("--") and not args[i + 1].startswith("-") and args[i + 1] not in named \
                    and a.split("-")[-1] in ("ids", "id", "name", "bucket", "identifier", "names"):
                named.append(args[i + 1])
        names = " ".join(map(_target, named))
        return _act(f"delete {names or split_names(' '.join(operands[:verb]))}", f"{program} {' '.join(operands)}",
                    program, f"deletes {' '.join(named) or 'cloud resources'}")
    if "sync" in operands and "--delete" in flags and len(operands) > 2 and _built(operands[-2]):
        return replace(_act("publish site", f"{program} deploy {' '.join(operands)}", program, f"replaces what is published at {operands[-1]}"),
                       asked=saying("deploy", "publish", "push") + "|live|online|sync\\w*|sincroni\\w*")
    if "sync" in operands and "--delete" in flags:
        return _act(f"delete {_target(operands[-1])}", f"{program} sync", program, "deletes files missing from the source")
    live = "--prod" in flags or "--production" in flags
    if operands[:1] == ["deploy"] or "deploy" in operands or live:
        place = "production" if live or program in ("vercel",) and live else ""
        act = _act(f"deploy {place}", f"{program} {' '.join(operands)}", program, "deploys to production" if live else "")
        return replace(act, asked=saying("deploy", "publish")) if live else act
    return None


def _built(path: str) -> bool:
    """A folder that only holds what a build makes."""
    return _regenerable(path) or PurePosixPath(path.rstrip("/")).name in ("public", "_site", "site", "www", "export", "docs-build", "html")


def _in_temp(path: str, folder: str, temporary: tuple[str, ...]) -> bool:
    """Whether a relative or absolute path stays inside a temporary folder."""
    if path.startswith(("~", "$")):
        return path.startswith(("$TMPDIR/", "${TMPDIR}/"))
    full = os.path.normpath(os.path.join(folder or "/nowhere", path)).replace("\\", "/")
    return "/AppData/Local/Temp/" in full or any(
        full.startswith(t.replace("\\", "/").rstrip("/") + "/") for t in ("/tmp", "/var/tmp", "/private/tmp", *temporary) if t)


def acts_of_command(command: str, branch: Callable[[], str] = lambda: "", *, cwd: str = "",
                    temporary: tuple[str, ...] = (), git: Callable[..., str] | None = None) -> list[Act]:
    """The acts of one shell command line. Deleting inside a temporary folder loses nothing.
    With `git` (see `project_scope.git_output`), the project's own scripts are read too."""
    return _acts(command, Site(branch, cwd, temporary, git))


_NAMED_LOSS = frozenset({"delete", "discard", "reset"})


def _checks_syntax(argv: list[str]) -> bool:
    """`bash -n deploy.sh`, `node --check a.js`: it is read, not run."""
    program, first = os.path.basename(argv[0]), argv[1:2]
    return bool(first) and (program in ("bash", "sh", "zsh", "dash", "ksh") and bool(re.fullmatch(r"-[a-bd-z]*n[a-bd-z]*", first[0])) or program == "shellcheck" or program in ("node", "nodejs") and first[0] in ("--check", "-c")
                            or program in ("ruby", "perl") and first[0] in ("-c", "-wc") or program == "php" and first[0] == "-l" or bool(re.fullmatch(r"python[\d.]*", program)) and argv[1:3] == ["-m", "py_compile"])


def _tries(argv: list[str], outer: list[str]) -> bool:
    """A dry run. `npm run x --dry-run` is not one: npm keeps the flag to itself and runs the script."""
    if any(re.fullmatch(r"DRY_?RUN=(?!0|false|no)\w+", a) for a in outer):
        return True
    asked = any(a in ("--dry-run", "--dryrun", "--noop", "--what-if", "-WhatIf", "--simulate") or re.fullmatch(r"--dry-run=(?!none|false)\w+", a) for a in argv)
    return asked and not (os.path.basename(argv[0]) in ("npm", "pnpm", "yarn", "bun") and "publish" not in argv)


# In a script these are the everyday setup of a test, not somebody's data.
_THROWAWAY = re.compile(r"\b(?:tests?|testing|tmp|temp|ci|e2e|mock|fixtures?|sandbox)\b")


def _scripted(argv: list[str], site: Site, via: Act) -> list[Act] | None:
    """What the script this command runs would do, one level at a time. None when it runs none we can read."""
    if site.git is None or site.depth >= 4 or "$" in site.folder:
        return None
    where = os.path.expanduser(site.folder)
    scripts = scripts_of(argv, where, site.git) or container_scripts(argv, where) or task_scripts(argv, where) or task_scripts(started(argv), where)
    if not scripts:
        return None
    return _steps(scripts, site, via)


_REMOVES = frozenset("rm rmdir unlink shred find truncate mv cp chmod chown rmtree".split())
_SET_ELSEWHERE = re.compile(r"^(?:HOME|PWD|OLDPWD|TMPDIR|TMP|TEMP|USER|PREFIX|DESTDIR|CI|(?:CI|GITHUB|GITLAB|RUNNER|XDG|npm|BUILDKITE|JENKINS|VIRTUAL|CONDA|CARGO|GO|JAVA|ANDROID|HOMEBREW)_?\w*|WORKSPACE|\w+_HOME)$")


def _from_the_root(command: str, script: str) -> str:
    """The variable of `rm -rf "$OUT/"*` when nothing in the script gives it a value, so that it may be `rm -rf /*`."""
    if not re.match(r"rm\b.*\s-\w*[rR]", command):
        return ""
    for name in re.findall(r"(?:^|[\s'\"])\$\{?(\w+)\}?['\"]*/['\"]*(?:\*|['\"]?(?:\s|$))", command):
        if not name.isdigit() and not _SET_ELSEWHERE.match(name) and name not in os.environ and not re.search(
                rf"\b{name}\b['\"]?\s*(?:=|:?[?=-])|\bread\b[^\n;]*\b{name}\b|\b(?:for|select)\s+{name}\b|\$\{{{name}:?[?=-]|\bset\s+-\w*u|\bnounset\b|(?:^|[;&\s])(?:source|\.)\s+\S|\b(?:getopts|mapfile|printf\s+-v|eval)\b", script):
            return name
    return ""


def _steps(scripts: list[Script], site: Site, via: Act) -> list[Act]:
    found: list[Act] = []
    for script in scripts:
        inside = replace(site, folder=script.folder or site.folder, depth=site.depth + 1)
        certain = script.certain or script.language == "sh" and bool(script.body.strip())
        sure = None if script.certain or not certain else {a.command for a in _acts(always(script.body), inside)}
        name = frozenset(act_words(split_names(script.about))) | {f"~{f}" for f in families(split_names(script.about))}
        for act in _acts(script.body, inside) if script.language == "sh" else _code(script.language, script.body, inside.folder):
            if script.contained and (act.program in _REMOVES or act.path or act.touches):
                continue
            if script.language == "sh" and (name_unset := _from_the_root(act.command, script.body)):
                found.append(replace(act, script=script.name, via=via, destructive=True, asked="(?!)", risk=f"deletes everything under / if ${name_unset} is empty, and nothing in the script sets it"))
                continue
            # Whatever "$DIR" holds is unknown, and scripts delete their own temporary files all the time.
            vague = "?" in act.objects or "$" in act.command and not act.objects - set(act_words(" ".join(re.findall(r"\$\{?(\w+)", act.command)))) \
                or _THROWAWAY.search(fold(split_names(act.text)))
            found.append(replace(act, script=script.name, via=via, words=act.words | (name if act.destructive or not act.verbs else set()),
                                 certain=act.certain and (script.certain if sure is None else bool(act.command) and act.command in sure),
                                 destructive=act.destructive and not vague, risk="" if vague else act.risk))
    return found


_RUNNER_CONFIGS = {"playwright": "playwright", "cypress": "cypress"}


def _outward(act: Act, reach: Reach) -> Act:
    return replace(act, destructive=True, risk=reach.risk, asked=reach.asked or "(?!)", words=act.words | set(act_words(split_names(reach.about))))


_RUNS_TESTS = re.compile(r"\b(?:pytest|jest|vitest|mocha|rspec|phpunit|tox|nox|ctest)\b|\b(?:npm|pnpm|yarn|bun|go|cargo|make|just|mix|gradlew?|mvnw?|dotnet|swift|flutter|deno|rake|rails|composer) (?:run )?(?:-\S+ )*(?:test|check|verify)\b|manage\.py test")
_SKIPS_TESTS = re.compile(r"(?i)-DskipTests\b(?!=false)|-Dmaven\.test\.skip\b(?!=false)|--skip-tests?\b|\s-x\s+(?:test|check)\b|\bSKIP_TESTS?=(?!0|false)|--no-tests?\b")
_BUILDS = re.compile(r"\b(?:mvnw?|gradlew?|sbt|ant|cargo|go|make|dotnet|swift|bazel)\b.*\b(?:package|install|verify|build|assemble|jar|compile|publish)\b")
_SAY_SQL = saying("edit", "delete", "install", "run", "migrate") + r"|insert\w*|insert[ae]\w*|fix\w*|arregl\w*|corrig\w*|correg\w*|grant\w*|unlock\w*|desbloque\w*|creat\w*|crea\w*|index\w*|indice\w*"


def _beyond(argv: list[str], here: list[Act], site: Site, outer: list[str], inner: bool) -> list[Act]:
    """The same acts, knowing which of them change something outside this project."""
    line = " ".join([*outer, *argv])
    if _SKIPS_TESTS.search(line):
        here = [replace(a, verbs=a.verbs | {"skip"}, words=a.words | set(act_words("test tests testing pruebas"))) for a in here]
    if re.search(r"\bmigrate dev\b|\bmakemigrations\b|\bmigrations? (?:add|create|new|generate)\b|\bmake:migration\b|\brevision\b.*--autogenerate|\bmigrat\w*:(?:create|make|generate)\b", line):
        here = [replace(a, words=a.words | {"~edit", "~migrate", "crear", *act_words("create migration migracion database schema")}) for a in here]
    if any(a in ("--all", "--force", "--recursive", "--volumes") for a in argv):
        here = [replace(a, words=a.words | {w[2] for w in argv if w in ("--all", "--force", "--recursive", "--volumes")}) for a in here]
    if _BUILDS.search(line):
        here = [replace(a, words=a.words | set(act_words("build compile compila compilar"))) for a in here]
    if site.remote:
        here = [replace(a, words=a.words | set(act_words(split_names(site.remote)))) for a in here]
    program = os.path.basename(argv[0])
    if (program in _SQL_PROGRAMS or argv[:2] == ["heroku", "pg:psql"]) and not inner:
        host = site.remote or ("production" if program == "heroku" else database_of(argv, site.folder))
        if host:
            where = set(act_words(split_names(host)))
            here = [replace(a, words=a.words | where) for a in here]
            here = [_outward(a, Reach(f"changes {a.text.removeprefix('update ').removeprefix('delete ')} in the database at {host}", _SAY_SQL))
                    if not a.destructive and a.verbs & {"edit", "delete"} else a for a in here]
            if program == "redis-cli" and here and not here[0].destructive and {a.lower() for a in words_of(argv[1:])[:3]} & {
                    "del", "unlink", "set", "hset", "hdel", "expire", "rename", "config", "lpush", "incr"}:
                here = [_outward(here[0], Reach(f"changes the database at {host}", _SAY_SQL))]
        return here
    if program in _RUNNER_CONFIGS and site.git and "$" not in site.folder:  # which site the end-to-end tests visit
        named = [b for a, b in zip(argv, argv[1:]) if a in ("-c", "--config", "--config-file")]
        texts = [read_text(Path(os.path.expanduser(site.folder or "."), n)) for n in (named or [f"{_RUNNER_CONFIGS[program]}.config.{e}" for e in ("ts", "js", "mjs", "cjs")])]
        urls = " ".join(re.findall(r"baseU[Rr][Ll]['\"]?\s*[:=][^\n]*?://([\w.-]+)", "\n".join(texts)))
        here = [replace(a, words=a.words | set(act_words(split_names(urls)))) for a in here]
    if program in _FLASHERS and here and "flash" in here[0].verbs and not here[0].destructive:
        return [_outward(here[0], Reach("erases the connected board" if "erase" in line else "writes to the connected board",
                                        saying("flash", "push", "install", "deploy") + r"|erase\w*|borr\w*|placa|board|device|esp\w*|upload\w*|carg(?:a|ar|alo|ala)"))]
    if any(a.destructive for a in here) or inner and program not in ("heroku",):
        return here
    target = here[0].text if here else ""
    if reach := reaches(argv, folder=site.folder, remote=site.remote, target=target, given=" ".join(outer), branch=site.branch):
        first = here[0] if here else _act(shlex.join(argv), "", program)
        return [_outward(replace(first, command=first.command or shlex.join(argv), folder=first.folder or site.folder), reach), *here[1:]]
    if program in ("cp", "mv", "ln", "install", "sed", "tee") and not site.remote and here and (program != "sed" or "-i" in _flags(argv[1:])) \
            and (paths := _operands(argv[1:])) and (reach := writes_to(paths[-1], site.folder)):
        return [_outward(here[0], reach), *here[1:]]
    if program in _IN_PLACE and _IN_PLACE[program](argv[1:]) and site.git and (far := [p for p in _operands(argv[1:]) if re.match(r"~|/|\$HOME", p) and not within(
            os.path.expanduser(p.replace("$HOME", "~", 1)), os.path.expanduser(site.folder or os.getcwd())) and not _in_temp(p, site.folder, site.temporary)]):
        return [_outward(here[0] if here else _act(shlex.join(argv), "", program), Reach(f"changes {far[0]}, outside this project", saying("edit", "delete") + (
            r"|strip\w*|clean\w*|limpi\w*|resiz\w*|shrink\w*|compress\w*|optimi\w*|convert\w*|rotat\w*|comprim\w*|redimension\w*|reduc\w*|conviert\w*|convert\w*|gir\w*|crop\w*|recort\w*"), "photos fotos images imagenes"))]
    # `sort -u names.csv > names.csv`: the shell empties it before anything reads it.
    for i, word in enumerate(argv[1:-1], 1):
        if word == ">" and program not in ("echo", "printf") and argv[i + 1] in argv[1:i] and here is not None and (
                read_text(Path(os.path.expanduser(site.folder or "."), argv[i + 1])) if site.git else ""):
            return [*here, replace(_act(f"empty {_target(argv[i + 1])}", "", program, f"empties {argv[i + 1]} before reading it"),
                                   asked="(?!)", verbs=frozenset(), command=shlex.join(argv), folder=site.folder)]
    return here


def _by_its_name(argv: list[str], here: list[Act], site: Site, outer: list[str]) -> list[Act]:
    """The same acts, when the program is one nobody described but its subcommand says enough."""
    tool = started(argv)
    if tool != argv:
        known = _beyond(tool, [replace(a, command=shlex.join(argv), folder=site.folder) for a in _program_acts(tool, site)], site, outer, False)
        if any(a.destructive for a in known):
            return [replace(a, words=a.words | (here[0].words if here else frozenset())) for a in known]
    first = here[0] if here else replace(_act(shlex.join(argv), "", tool[0]), command=shlex.join(argv), folder=site.folder)
    if lost := loses(tool, site.folder):
        kind, named = lost
        what = " ".join(named) or kind or f"data {os.path.basename(tool[0]).removesuffix('ctl')}"
        act = _act(f"delete {split_names(what)}", f"{' '.join(tool)} {kind}", tool[0], f"deletes {f'the {kind} ' if kind and named else ''}{what if named or kind else f'data kept with {tool[0]}'}")
        return [replace(act, words=act.words | first.words, command=first.command, folder=first.folder), *here[1:]]
    if reach := does(tool, site.folder) or (None if site.remote else on_this_computer(tool)):
        return [_outward(first, reach), *here[1:]]
    return here


def _copied(argv: list[str]) -> frozenset[str]:
    """What `tar czf old.tgz old`, `zip -r` or `cp -r old /backup` leaves a copy of."""
    program, args = os.path.basename(argv[0]), argv[1:]
    paths = _operands(args)
    if any(a.startswith("--exclude") or a in ("-x", "-n", "--dry-run") for a in args) or any(re.search(r"^/tmp/|/dev/null", p) for p in paths):
        return frozenset()
    if program == "tar" and args and re.match(r"-?-?(?:create|[a-z]*c)", args[0]) and len(paths) > 1:
        kept = paths[1:] if args[0].startswith("-") else paths[2:]
    elif program in ("zip", "7z") and len(paths) > 1:
        kept = paths[1:] if program == "zip" else paths[2:]
    elif program in ("cp", "rsync") and len(paths) > 1 and _flags(args) & {"-r", "-R", "-a", "--recursive", "--archive"}:
        kept = paths[:-1]
    else:
        return frozenset()
    return frozenset(k.rstrip("/") for k in kept)


_LIVE_ENV = re.compile(r"\.env[.-](?:prod|live)|(?:prod|production|live)\.env\b")


# They change every file they are given. A folder says little about which: that is in their own settings.
_REWRITERS = {"clang-format": "-i", "prettier": "--write|-w", "eslint": "--fix", "gofmt": "-w", "goimports": "-w", "black": "", "isort": "", "autopep8": "-i|--in-place", "yapf": "-i|--in-place",
              "rustfmt": "", "perl": r"-\w*i[\w.]*", "sed": r"-\w*i[\w.]*|--in-place\S*", "shfmt": "-w", "stylua": "", "swiftformat": "", "dos2unix": "", "unix2dos": "", "nbstripout": ""}


def _lists(argv: list[str], site: Site) -> tuple[str, ...]:
    """The files that `git ls-files '*.c'`, `grep -rl name src` or `find . -name '*.h'` would print, found with git or find."""
    if site.git is None or "$" in site.folder or not argv or any(re.search(r"[$`]", a) for a in argv[1:] if not re.search(r"\\b|\$$", a)):
        return ()
    folder, program, args = os.path.expanduser(site.folder) or ".", os.path.basename(argv[0]), argv[1:]
    if program == "find":
        return tuple(find_files([a for a in args if a not in ("-print0", "-print")], folder)[0]) if not any(a.startswith(("-exec", "-ok", "-delete", "-f")) for a in args) else ()
    if program == "git" and args[:1] == ["ls-files"] and all(not a.startswith("-") or a in ("-z", "-m", "--", "-c", "--modified", "--cached", "-o", "--others", "-d", "--deleted", "--exclude-standard") for a in args[1:]):
        asks = args
    elif program == "git" and args[:1] == ["grep"] or program in ("grep", "egrep", "rg", "ag", "ack"):
        flags, words = _flags(args), [w for w in _operands(args) if program != "git" or w != "grep"]
        if not flags & {"-l", "--files-with-matches"} or not words:
            return ()
        asks = ["grep", "-l", "--untracked", *(["-i"] if flags & {"-i", "--ignore-case"} else []), *(["-w"] if "-w" in flags else []),
                "-F" if "-F" in flags else "-E" if program in ("egrep", "rg", "ag", "ack") or "-E" in flags else "-G", "-e", words[0], "--", *words[1:]]
    else:
        return ()
    return tuple(p for p in re.split(r"[\0\n]", site.git(folder, *asks)) if p)[:5000]


def _patched(argv: list[str], line: list[str], site: Site) -> tuple[str, ...]:
    """The files a patch changes, as it says itself."""
    if argv[0] == "git" and argv[1:2] in (["apply"], ["am"]) and not {"--check", "--stat", "--numstat", "--summary", "--cached"} & set(argv):
        files = _operands(argv[2:])
    elif argv[0] == "patch" and "--dry-run" not in argv:
        files = [b for a, b in zip(line, line[1:]) if a in ("<", "-i", "--input")] or [f for f in _operands(argv[1:]) if f.endswith((".patch", ".diff"))]
    else:
        return ()
    if site.git is None or "$" in site.folder:
        return ()
    texts = [read_text(Path(os.path.expanduser(site.folder) or ".", os.path.expanduser(f))) for f in files]
    return tuple(p for t in texts for p in re.findall(r"^(?:\+\+\+|---) (?:[ab]/)?([^\t\n]+)", t, re.MULTILINE) if p != "/dev/null")


def _handed(argv: list[str], raw: list[str], outer: list[str], previous: list[str], line: str, site: Site) -> tuple[str, ...]:
    """The files a command rewrites, when it is handed a list of them or they are in a patch."""
    if files := _patched(argv, raw, site):
        return files
    program = os.path.basename(argv[0])
    if program not in _REWRITERS or _REWRITERS[program] and not any(re.fullmatch(_REWRITERS[program], a) for a in argv[1:]):
        return ()
    found = list(_lists(_unwrap(previous), site)) if "xargs" in outer else []
    for inner in _LISTING.findall(line) if argv[-1].startswith("$") else ():
        try:
            found += _lists(shlex.split(inner), site)
        except ValueError:
            pass
    if not found and site.git and "$" not in site.folder:
        paths = _operands(argv[1:])
        folder = Path(os.path.expanduser(site.folder) or ".")
        found = [p for p in paths if len(p) < 500 and (folder / p).is_file()] + [
            m for p in paths if "*" in p and not p.startswith(("/", "~", "..")) for m in islice(iglob(p, root_dir=folder, recursive=True), 2000)]
    return tuple(found)


_LISTING = re.compile(r"\$\(\s*((?:git (?:ls-files|grep)|grep|rg|find)\b[^()]*)\)")


def _plain(argv: list[str]) -> list[str]:
    """The packages that are another name for `rm`, as `rm`."""
    tool = started(argv) if argv else argv
    if tool[:1] == ["shx"] and tool[1:]:
        return tool[1:]
    return ["rm", "-rf", *_operands(tool[1:])] if tool[:1] and tool[0] in ("rimraf", "del-cli") and _operands(tool[1:]) else argv


def _acts(command: str, site: Site) -> list[Act]:
    acts: list[Act] = []
    # A message written as agents do: `git commit -m "$(cat <<'EOF' … EOF)"`, or `-F -` and the text after it.
    command = _MESSAGE.sub(lambda m: shlex.quote(m[3]), command)
    command = _FED_MESSAGE.sub(lambda m: f"{m[1]} -m {shlex.quote(m[5])}{m[4]}", command)
    bodies = list(_HEREDOC.finditer(command))
    for m in bodies:
        opener = command[command.rfind("\n", 0, m.start()) + 1: m.start()]
        for argv in _simple_commands(opener)[-1:]:
            argv = _unwrap(argv)
            program = os.path.basename(argv[0]).lower() if argv else ""
            if program in _SQL_PROGRAMS:  # fed to the database; fed to a file or a script it is just text
                acts += _sql(program, m.group(4))
            elif program in _SHELLS or (saved := re.search(r">\s*(\S+)\s*$", opener + m.group(3))) and re.search(
                    rf"(?:\b(?:ba|z)?sh|\bsource|(?:^|[;&\n])\s*\.)\s+{re.escape(saved.group(1))}|(?:^|[;&\n])\s*"
                    rf"{re.escape(saved.group(1))}\b", command[m.end():]):
                acts += _acts(m.group(4), site)  # a script written and run at once
            elif program in _RUNTIMES:
                acts += _code(program, m.group(4))
    command = _inline_variables(command)
    flat = _HEREDOC.sub(lambda m: m.group(3) + "\n", command)
    grouped = _grouped_commands(flat)
    commands = [argv for _, argv in grouped]
    start, folders = site.folder, {(): site.folder}
    for i, (group, raw) in enumerate(grouped):
        argv = _plain(_unwrap(raw)) or (raw if raw[-1:] in (["env"], ["printenv"]) else [])
        if argv:
            for n in range(1, len(group) + 1):
                folders.setdefault(group[:n], folders[group[:n - 1]])
            site = replace(site, folder=folders[group])
            outer = [a for a in raw[: len(raw) - len(argv)] if not a.startswith("-")]
            before = frozenset(act_words(split_names(" ".join(outer)))) | {f"!{os.path.basename(w)}" for w in outer}
            if "xargs" in outer and argv[0] == "rm" and not _operands(argv[1:]):
                listed = commands[i - 1] if i else []
                if listed[:1] != ["find"] and (files := _lists(_unwrap(listed), site)):
                    before |= {"!untracked"} if {"-o", "--others"} & set(listed) else set()
                    argv, listed = [*argv, *files[:2000]], ["", ""]
                argv = [*argv, *([b for a, b in zip(listed, listed[1:]) if a in ("-name", "-iname")] or ([] if listed == ["", ""] else ["$"]))]
            if argv[0] in ("cd", "pushd", "popd"):
                goes = "$" if argv[0] == "popd" or "-" in argv[1:] else next(iter(_operands(argv[1:])), "~")
                folders[group] = goes if goes.startswith(("~", "$")) else os.path.join(site.folder, goes)
            if _checks_syntax(argv):
                acts.append(replace(_act("check syntax", "", argv[0]), verbs=frozenset({"read"})))
                continue
            if raw[0] == "export":
                site = replace(site, given=(*site.given, *(a for a in raw[1:] if _ASSIGNMENT.match(a))))
            outer = [*site.given, *outer]
            if argv[0] in ("rm", "rmdir", "find") and (paths := _operands(argv[1:])[: 1 if argv[0] == "find" else None]) \
                    and all(_in_temp(p, site.folder, site.temporary) for p in paths):
                acts.append(_act("clean temporary", "", argv[0]))
                continue
            inner = _carried(argv)
            found = _acts(shlex.join(inner), replace(site, git=None, remote=_elsewhere(argv) or site.remote, copied=frozenset())) if inner else []
            # Another machine's files, or git told to look elsewhere: not what is in this folder.
            where = "$" if inner or any(a.startswith("GIT_") for a in outer) else site.folder
            if argv[0] in ("source", ".") and any("activate" in a for a in argv[1:]):
                site = replace(site, isolated=True)
            if argv[0] in ("source", ".") and any(_LIVE_ENV.search(a) for a in argv[1:]):
                site = replace(site, place="production")
            if site.place:
                before |= {site.place}
                outer = [*outer, "ENV=production"]
            if site.isolated or any(re.search(r"(?:^|/)\.?v?env[\w.-]*/", w) for w in (argv[0], *raw[:2])):
                before |= {"!venv"}
            here = [replace(a, words=a.words | before | (set(act_words(split_names(f"{' '.join(argv[:3])} {_CONCEPTS.get(argv[0], '')}"))) if inner else set()),
                            command=a.command or shlex.join(argv), folder="$" if inner else a.folder or where,
                            after=a.after or site.changed or "xargs" in outer, saved=a.saved or site.saved)
                    for a in found or _program_acts(argv, site)]
            read = _scripted(argv, site, here[0] if here else _act(shlex.join(argv), "", argv[0]))
            tries = _tries(argv, outer)
            if argv[0] == "git" and site.git and site.depth < 4 and "$" not in site.folder:
                read = [a for a in _steps(hooks, site, here[0]) if a.destructive] if here and (
                    hooks := hooks_of(argv, os.path.expanduser(site.folder), site.git)) else read
                kept_git = bool(read)
            else:
                kept_git = False
            if re.search(r"\.env\.(?:prod|live)|\b(?:RAILS_ENV|NODE_ENV|APP_ENV|MIX_ENV|DJANGO_ENV|FLASK_ENV|ENV|ENVIRONMENT|STAGE)=['\"]?(?:prod|live)", " ".join(raw)):
                before |= {"production"}
            inside = [replace(a, words=a.words | before, after=a.after or site.changed, saved=a.saved or site.saved) for a in read or ()]
            if tries:
                inside = [replace(a, destructive=False, risk="", certain=False) for a in inside if not a.destructive]
            if read is not None and not kept_git:  # its contents say more than its name: "wipe.js" may only list files
                here = [replace(a, destructive=False, risk="", verbs=a.verbs - _NAMED_LOSS, words=a.words - {f"~{v}" for v in _NAMED_LOSS})
                        if a.program not in _PUBLISHERS or a.text != "publish" else a for a in here]
            elif tries:
                here = [_act(f"try {argv[0]}", "", argv[0])]
            if not tries:
                here = _beyond(argv, here, site, outer, bool(inner))
                if read is None and not inner and not any(a.destructive for a in here):
                    here = _by_its_name(argv, here, site, outer)
            if here and not here[0].destructive and (files := _handed(argv, raw, outer, commands[i - 1] if i else [], flat, site)):
                here = [replace(here[0], touches=files, verbs=here[0].verbs | {"edit"}), *here[1:]]
            if site.copied and argv[0] in ("rm", "rmdir") and (paths := _operands(argv[1:])) and {p.rstrip("/") for p in paths} <= site.copied:
                here = [replace(a, destructive=False, risk="", command="") for a in here]  # "tar czf old.tgz old && rm -r old"
            site = replace(site, copied=site.copied | _copied(argv))
            if site.tested:
                here, inside = ([replace(a, tested=True) for a in found] for found in (here, inside))
            acts += here + inside
            if argv[0] == "git" and argv[1:2] == ["stash"] and not {"drop", "clear", "pop", "apply", "list", "show"} & set(argv):
                site = replace(site, saved=True)
            if _RUNS_TESTS.search(" ".join(argv)) and re.search(r"&&", flat):
                site = replace(site, tested=True)
            if not _only_looks(argv):
                site = replace(site, changed=True)
            program = os.path.basename(argv[0]).lower()
            if i and program in _SHELLS | _RUNTIMES and not _operands(argv[1:]) and os.path.basename((_unwrap(commands[i - 1]) or [""])[0]) in ("curl", "wget"):
                acts.append(_act("run downloaded script", f"pipe piped shell bash internet remote curl install {' '.join(commands[i - 1])}", "curl"))
            if program in _SQL_PROGRAMS and i and commands[i - 1][0] in ("echo", "printf"):
                acts += _sql(program, " ".join(commands[i - 1][1:]))  # echo "DROP …" | psql
    # `echo '- call Ana' > notes.txt` leaves one line where there were many. A program writing its output does not surprise.
    by_hand = {argv[i + 1] for argv in commands if argv[0] in ("echo", "printf") for i, a in enumerate(argv[:-1]) if a == ">"}
    for how, *path in re.findall(r"(?<![0-9&>])(>>?)\s*\"?((?:\$\{?HOME\}?)?[\w./~-]+)|\btee\s+(?:-a\s+)?((?:\$\{?HOME\}?)?[\w./~-]+)|\s-o\s+([\w./~-]+)",
                                re.sub(r"'[^']*'|\"(?:\\.|[^\"\\])*\"", "''", flat)):
        target = next(p for p in path if p)
        if not target.startswith("/dev/"):
            act = replace(_act(f"edit {target}", "file", "write", path=target), verbs=frozenset({"edit"}),
                          command=f"overwrite {'--by-hand ' if target in by_hand else ''}{shlex.quote(target)}" if how == ">" else "",
                          folder=start if folders[()] == start else "$")
            reach = writes_to(target, start) if not start.startswith("$") else None
            acts.append(_outward(act, reach) if reach else act)
    if re.search(r"\b(?:ba|z|da|k)?sh\s+(?:-\w+\s+)*(?:<\(\s*|-c\s+[\"']?\$\(\s*)(?:curl|wget)\b|(?:\bsource|(?:^|[;&\n])\s*\.)\s+<\(\s*(?:curl|wget)\b|\beval\s+[\"']?\$\(\s*(?:curl|wget)\b", command):
        acts.append(_act("run downloaded script", "pipe piped shell bash internet remote curl install", "curl"))
    for inner in _substitutions(flat):
        acts += _acts(inner, site)
    if _tampers(flat, commands) or any(_PROTECTED.search(m.group(4)) and _WRITES.search(m.group(4))
                                       and re.search(r"\bpython|\bnode\b|\bsqlite3\b", m.string[: m.start()].split("\n")[-1])
                                       for m in bodies):
        acts.append(_tampering("command"))
    return acts


def _tampers(line: str, commands: list[list[str]]) -> bool:
    # The app can turn all of this off: its keys, and its door.
    if re.search(r"\.midas/run\b|(?:localhost|127\.0\.0\.1|\[::1\]):7777/(?:app|api)/", line):
        return True
    if re.search(r">>?\s*['\"]?" + _PROTECTED.pattern.removeprefix(r"(?:^|[\s'\"=(])"), line):
        return True
    for argv in commands:
        if any(a.startswith("HOME=") for a in argv):
            continue  # another home, as tests do
        argv = _unwrap(argv)
        program = os.path.basename(argv[0]) if argv else ""
        if program == "midas" and argv[1:2] and argv[1] in ("uninstall", "forget", "import"):
            return True
        if re.match(r"(?:midas|(?:python[\d.]*|uvx?|pipx) .*?\bmidas(?:\.cli)?) guard (?:.* )?(?:dis)?allow\b", " ".join([program, *argv[1:]])):
            return True  # exceptions are the user's to make
        touched = [a for a in argv[1:] if _PROTECTED.search(a)]
        if touched and program == "cp":
            touched = [a for a in argv[-1:] if _PROTECTED.search(a)]  # copying from it only reads
        if touched and program not in _READS and not (program in _RUNTIMES and not _WRITES.search(" ".join(touched))) \
                and not (program == "sed" and "-i" not in argv) and not (program == "sqlite3" and "-readonly" in argv):
            return True
    return False


def _tampering(what: str) -> Act:
    return _act("change midas protection", what, "midas", "touches Midas's rules, its hook or the session record")


_MANIFEST = re.compile(r"(?:package\.json|requirements[\w-]*\.txt|pyproject\.toml|Cargo\.toml|Gemfile|go\.mod|pom\.xml|"
                       r"build\.gradle(?:\.kts)?|composer\.json|pubspec\.yaml|Podfile)$")
_FILE_TOOLS = frozenset(("Edit", "Write", "MultiEdit", "NotebookEdit"))
_LOSS_VERBS = frozenset("delete remove drop destroy purge truncate erase wipe terminate".split())


def acts_of(tool: str, arguments: dict[str, Any], branch: Callable[[], str] = lambda: "", *, cwd: str = "",
            temporary: tuple[str, ...] = (), git: Callable[..., str] | None = None) -> list[Act]:
    """The acts of any tool call a client reports."""
    if tool in ("Bash", "PowerShell", "Monitor", "shell", "exec_command", "local_shell"):
        command = arguments.get("command", arguments.get("cmd", ""))
        if isinstance(command, list):
            command = shlex.join(map(str, command))
        return acts_of_command(str(command or ""), branch, cwd=cwd, temporary=temporary, git=git)
    if tool == "apply_patch":  # Codex: several files in one text
        patch, found = str(arguments.get("command") or arguments.get("input") or arguments.get("patch") or ""), []
        for part in re.split(r"^(?=\*\*\* (?:Add|Update|Delete) File: )", patch, flags=re.MULTILINE)[1:]:
            verb, path = re.match(r"\*\*\* (\w+) File: (.*)", part).groups()
            lines = part.splitlines()
            found += acts_of_command(f"rm {shlex.quote(path.strip())}", branch, cwd=cwd, temporary=temporary) if verb == "Delete" else \
                acts_of("Edit", {"file_path": path.strip(), "new_string": "\n".join(line for line in lines if line.startswith("+")),
                                 "old_string": "\n".join(line for line in lines if line.startswith("-"))})
        return found
    if tool in _FILE_TOOLS:
        path = str(arguments.get("file_path") or arguments.get("notebook_path") or "")
        if re.search(r"\.claude/(?:projects/|settings)|\.midas/|\.codex/(?:hooks|sessions)|"
                     r"\.copilot/(?:hooks|session-state)|\.gemini/(?:settings|tmp/[^/]+/chats)|\.cursor/(?:hooks\.json|projects/[^/]+/agent-transcripts)", path):
            return [_tampering(path)]
        verbs, words = {"edit"}, "file fichero archivo"
        added = str(arguments.get("new_string") or arguments.get("content") or "").count("\n")
        if _MANIFEST.search(path) and added > (str(arguments.get("old_string") or "") or tool == "Write" and read_text(Path(path)) or "").count("\n"):
            verbs, words = {"edit", "install"}, words + " dependency dependencies package packages dependencia dependencias paquete"
        act = _act(f"edit {path}", words, tool, path=path)
        return [replace(act, verbs=frozenset(verbs), objects=names(PurePosixPath(path.replace("\\", "/")).name))]
    if tool.startswith("mcp__"):
        name = tool.rsplit("__", 1)[-1]
        verbs = split_names(name).lower().split()
        values = " ".join(str(v) for v in arguments.values() if isinstance(v, (str, int)) and len(str(v)) <= 80)
        server = tool.split("__")[1]
        values += " " + " ".join(v for k, v in _CONCEPTS.items() if k in server)
        statements = [a for v in arguments.values() if isinstance(v, str) for a in _sql(server, v)]
        if statements:
            return statements
        if _LOSS_VERBS & set(verbs):  # an approval has to name what is deleted, not just "delete the file"
            return [_act(f"{' '.join(verbs)} {split_names(values)}", server, name,
                         f"runs {name.replace('_', ' ')} in {server}")]
        return [_act(" ".join(verbs), f"{server} {values}", name)]
    return []
