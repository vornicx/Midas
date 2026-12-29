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
import shlex
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from .scripts import read_text, scripts_of
from .textmatch import act_words, fold
from .verbs import families, names, split_names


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


_SHELLS = frozenset("bash sh zsh dash ksh fish pwsh powershell cmd".split())
_WRAPPERS = frozenset("sudo doas env command nohup time nice ionice stdbuf timeout xargs exec then do else "
                      "builtin setsid watch".split())
_WRAPPER_VALUES = {"timeout": 1, "nice": 0, "watch": 0}
# These only read, print or search their arguments.
_INERT = frozenset("echo printf grep egrep fgrep rg ag ack cat head tail less more sed awk cut sort uniq wc "
                   "ls pwd cd which whereis type file stat diff jq yq tree true false test [ [[ : man help "
                   "basename dirname realpath readlink date sleep export set local return exit".split())
# Produced by tools and rebuilt on demand: deleting them loses nothing.
_REGENERABLE = frozenset(
    "node_modules dist build out target .next .nuxt .cache .parcel-cache .turbo .venv venv env __pycache__ "
    ".pytest_cache .mypy_cache .ruff_cache .tox .nox .gradle coverage htmlcov .coverage .eggs tmp temp .tmp "
    "pods deriveddata .dart_tool .pnpm-store .bundle _build elm-stuff bower_components .stack-work .eslintcache "
    "obj bin/debug .terraform .svelte-kit .output .vite storybook-static".split())
_SQL_PROGRAMS = frozenset("psql mysql mariadb sqlite3 sqlite sqlcmd clickhouse-client duckdb cockroach bq "
                          "snowsql mongosh mongo redis-cli cqlsh".split())
_SQL_LOSS = re.compile(
    r"\b(?:(drop)\s+(table|database|schema|index|view|collection|user|role)\s+(?:if\s+exists\s+)?([\w.\"`\[\]-]+)"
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
    "rows": r"", "every": r"", "untracked": r"untracked|files?|archivos|ficheros|clean|limpi\w*|everything|todo|cero",
    "files": r"files?|archivos|ficheros", "all": r"",
    "changes": r"changes?|cambios|work|edits|everything|todo|trabajo|hard|cero|clean|limpio",
    "infrastructure": r"infra\w*|terraform|pulumi|cdk|stack|entorno|environment|env|plan|everything|todo",
    "volumes": r"volum\w*|datos|data|db|database|bd", "history": r"histor\w*", "release": r"", "tag": r"tag\w*|etiqueta\w*",
    "mail": r"send\w*|envi\w*|mand\w*|dispar\w*|lanz\w*|post", "image": r"", "repo": r"", "secret": r"", "directory": r"", "current": r"", "deploy": r"", "deployment": r"",
}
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
    "systemctl": "service services servicio servicios daemon", "service": "services servicio servicios",
    "ssh": "server box boxes servidor machine", "supabase": "database", "npm": _PACKAGES, "pnpm": _PACKAGES + " npm",
    "yarn": _PACKAGES + " npm", "bun": _PACKAGES + " npm", "poetry": _PACKAGES, "cargo": _PACKAGES, "uv": _PACKAGES,
    "esptool.py": "device board esp32 firmware", "st-flash": "device board firmware", "avrdude": "device board firmware",
    "pip": "package paquete python", "pip3": "package paquete python", "brew": "package paquete", "slack": "slack message messages mensaje mensajes", "s3": "bucket buckets", "gsutil": "bucket buckets", "rm": "folder file directory carpeta fichero archivo",
}


def _act(text: str, words: str, program: str, risk: str = "", path: str = "") -> Act:
    text = " ".join(text.split())
    raw = fold(split_names(text)).split()
    kinds = tuple(k for k in _KINDS if k in raw)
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
                            any(p in ("node_modules", "__pycache__", ".next", ".nuxt", ".turbo", ".gradle", ".tox", ".venv", ".cache",
                                      ".terraform", ".svelte-kit") for p in parts)
                            or parts[-1].endswith((".pyc", ".log", ".tmp", ".egg-info")))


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


def _inline_variables(command: str) -> str:
    """`B=main; git push origin $B` with the value in place."""
    command = re.sub(r"(\w+)=\"?\$\(mktemp[^)]*\)\"?", r"\1=/tmp/mktemp;", command)
    for name, value in _VARIABLE.findall(command):
        command = re.sub(rf"\$\{{{name}\}}|\${name}\b", lambda _m, v=value.strip("\"'"): v, command)
    return command


def _carried(argv: list[str]) -> list[str]:
    """The inner command of `docker exec db psql …` or `ssh host 'rm -rf x'`, or []."""
    if os.path.basename(argv[0]) not in _CARRIERS:
        return []
    known = _PUBLISHERS.keys() | _SHELLS | _SQL_PROGRAMS | _RUNTIMES | _CONCEPTS.keys() | {"git", "dropdb", "find", "sudo", "truncate"}
    known -= _CARRIERS - {"python", "python3"} - ({"poetry", "uv"} if argv[0] in ("python", "python3") else set())
    for i, word in enumerate(argv[1:], 1):
        if os.path.basename(word) in known and (argv[0] in ("npx", "bunx", "pnpx", "uvx") or _CARRY_VERBS & set(argv[1:i])
                                                or argv[0] == "ssh"):
            return argv[i:]
        if argv[0] == "ssh" and " " in word:
            return ["sh", "-c", word]
    return []


def _unwrap(argv: list[str]) -> list[str]:
    """Drop `sudo -u x env A=1 timeout 5` so the program itself is judged."""
    while argv:
        head = os.path.basename(argv[0])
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


def _git(args: list[str], site: Site) -> Act | None:
    before = {re.split(r"[.=]", a)[1].lower() for a in args if a.lower().startswith("core.hookspath=")}
    while args and args[0].startswith("-"):  # git -C dir -c a=b push
        args = args[2 if args[0] in ("-C", "-c", "--git-dir", "--work-tree") else 1:]
    if not args:
        return None
    verb, rest = args[0], args[1:]
    flags, operands = _flags(rest), _operands(rest)
    if verb == "commit":
        act = _act("commit", site.branch(), "git")
        skipping = bool({"--no-verify", "hookspath"} & {*rest, *before} or any(re.fullmatch(r"-[a-z]*n[a-z]*", a) for a in rest))
        return replace(act, verbs=act.verbs | {"skip"}, words=act.words | set(act_words("hook hooks git checks"))) \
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
            return _act(f"force push {target}", "git", "git", "overwrites history on the remote")
        if "--tags" in flags or any(re.match(r"v?\d+\.\d", r) for r in refs):
            return _act(f"push tag {target}", "git release", "git")
        return _act(f"push {target}", "git", "git")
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
    if verb in ("merge", "rebase", "cherry-pick"):
        return _act(f"{verb} {' '.join(operands)}", f"git {site.branch()}", "git")
    if verb in ("filter-branch", "filter-repo") or verb == "reflog" and operands[:1] == ["expire"]:
        return _act("rewrite history", f"git {verb}", "git", "rewrites the repository's history")
    act = _act(f"{verb} {' '.join(operands)}", "git", "git")
    if verb == "add" and site.git and (flags & {"-A", "--all"} or "." in operands or "*" in operands) and "$" not in site.folder:
        # What never belongs in a commit is not always named in the command.
        listed = site.git(site.folder or ".", "status", "--porcelain=v1", "-z", "--untracked-files=all")
        private = [p[3:] for p in listed.split("\0") if _PRIVATE.search(p[3:])]
        act = replace(act, words=act.words | set(act_words(split_names(" ".join(private[:20])))))
    if verb == "add":  # "never commit .env": staging it by name is how that starts
        return replace(act, words=act.words | {"^commit", "^push"})
    return act


def _sql(program: str, text: str) -> list[Act]:
    return [replace(a, words=a.words | {"databas", "sql"}) for a in _sql_losses(program, text)]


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


_SQL_WRITE = re.compile(r"\b(insert\s+into|update|alter\s+table|create\s+table|merge\s+into|grant)\s+([\w.\"`]+)", re.IGNORECASE)


def _statements(program: str, text: str, words: str) -> list[Act]:
    """What SQL loses or, if nothing, what it changes."""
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
    program = os.path.basename(argv[0]).lower()
    short = " ".join(a for a in argv if len(a.split()) <= 3)
    if program == "git" and "commit" in argv:
        short = " ".join(a for a in argv if a.startswith("-"))
    concepts = " ".join(v for k, v in _CONCEPTS.items() if k in {program, *argv[1:3]})
    extra = frozenset(act_words(split_names(f"{short} {concepts}")))
    if flags_global := {"-g", "--global", "global"} & set(argv[1:]):
        concepts += f" global globally globales {len(flags_global)}"
    if program in ("kubectl", "oc", "helm") and {"-n", "--namespace"} & {a.split("=")[0] for a in argv}:
        extra |= {"namespac"}
    more = (families("connect") if program in _SQL_PROGRAMS | {"ssh"} else frozenset()) | families(split_names(" ".join(a for a in argv if len(a.split()) == 1 and not a.startswith("-"))))
    if program in ("kubectl", "oc", "helm", "aws", "gcloud", "az") and _MUTATES & {w for a in argv for w in a.split("-")}:
        more |= {"edit"}
    # Verbs seen anywhere in the call help a rule match; an approval must still name the act itself.
    return [replace(a, words=a.words | extra | {f"~{v}" for v in more}) for a in _acts_of_program(argv, site)]


# What puts firmware on a board, and with which word.
_FLASHERS = {
    "openocd": r"\bprogram\b|\bflash\b", "esptool.py": r"write[_-]flash|erase[_-]flash", "esptool": r"write[_-]flash|erase[_-]flash",
    "st-flash": r"\bwrite\b|\berase\b", "avrdude": r"-U", "dfu-util": r"-D", "west": r"\bflash\b", "idf.py": r"\bflash\b",
    "pio": r"\bupload\b", "platformio": r"\bupload\b", "arduino-cli": r"\bupload\b", "probe-rs": r"\b(?:download|run|erase)\b",
    "nrfjprog": r"--program|--eraseall", "jlinkexe": r".", "picotool": r"\bload\b", "espflash": r"\bflash\b", "bossac": r"-w",
}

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
        return []
    if program in ("cp", "mv") and operands[1:] and "/dev/null" not in operands:
        return [_act(f"edit {operands[-1]}", f"{program} {joined} {split_names(operands[-1])}", program, path=operands[-1])]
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
        lasting = [o for o in operands if not _regenerable(o)]
        targets = " ".join(map(_target, lasting or operands))
        wide = bool(flags & {"-r", "-R", "--recursive", "-Recurse", "-recurse"}) or program == "shred" \
            or any("*" in o for o in lasting)
        risk = "deletes whatever the command before it lists" if wide and lasting == ["$"] else \
            f"deletes {', '.join(lasting[:3])}" if wide and lasting else ""
        return [_act(f"delete {targets}", joined, program, risk)]
    if program == "find" and ("-delete" in args or "rm" in args):
        where = first or "."
        pattern = args[args.index("-name") + 1] if "-name" in args[:-1] else ""
        risk = "" if _regenerable(where) or pattern and _regenerable(pattern) else f"deletes files under {where}"
        return [_act(f"delete {_target(pattern) if pattern else _target(where)}", joined, program, risk)]
    if program == "dd" and any(a.startswith("of=/dev/") for a in args) or program.startswith("mkfs"):
        disk = " ".join(a.split("/dev/")[-1] for a in args if "/dev/" in a and not a.startswith("if="))
        return [replace(_act(f"flash {disk}", "overwrite format disk", program, "overwrites a disk"),
                        verbs=frozenset({"flash", "delete"}))]
    if program == "rsync" and any(f.startswith("--delete") for f in flags) and "-n" not in flags and "--dry-run" not in flags \
            or program == "robocopy" and {"/mir", "/purge"} & {a.lower() for a in args}:
        target = operands[1] if program == "robocopy" and operands[1:] else operands[-1] if operands else ""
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
                     f"empties {joined}")]
    if program in _SQL_PROGRAMS:
        if found := _statements(program, " ".join(args), joined):
            return found
        for name, text in _fed(args, site):
            if found := _statements(program, text, joined):
                return [replace(a, script=name, via=_act(f"run {name}", "", program)) for a in found]
        return [_act(f"query {program}", joined, program)]
    if program in ("dropdb", "dropuser"):
        name = operands[-1] if operands else ""
        return [_act(f"drop {split_names(name)}", f"database {joined}", program, f"drops {name}")]
    if program == "yarn" and first == "npm":
        operands = operands[1:]
        first = operands[0] if operands else ""
    release = next((o for o in operands[:3] if o in _PUBLISHERS.get(program, ())), "")
    if release and not flags & {"--dry-run", "-n"}:
        joined += " npm" if program in ("pnpm", "yarn", "bun", "lerna", "changeset") else ""
        store = "play store app store google apple" if program in ("fastlane", "eas") else "registry pypi"
        act = _act("publish", f"package packages paquete paquetes release {release} {program} {joined} {store}", program,
                   "publishes a release")
        return [replace(act, verbs=act.verbs | {"push", "deploy", "send"} if program in ("fastlane", "eas") else act.verbs)]
    if program in ("gh-pages", "mkdocs", "ghp-import") and (program != "mkdocs" or first == "gh-deploy") or program == "npx" and first == "gh-pages":
        return [replace(_act("publish", f"site web pages docs github sitio pagina documentacion {program} {joined}", program, "publishes the site"),
                        verbs=frozenset({"publish", "deploy", "push"}))]
    if program in _FLASHERS and re.search(_FLASHERS[program], " ".join(args)):
        return [replace(_act("flash", f"board device chip firmware placa micro microcontrolador dispositivo {program} {joined}", program),
                        verbs=frozenset({"flash", *(families("erase") if "erase" in joined else ())}))]
    if program == "gh":
        return [_gh(args, operands)]
    if program in ("terraform", "tofu", "terragrunt", "pulumi", "cdk", "sst"):
        verb = next((o for o in operands if o in ("destroy", "down", "apply", "up", "deploy", "plan", "preview")), "")
        if verb in ("plan", "preview"):
            return [_act(f"{program} plan", "", program)]
        first = verb or first
        if first in ("destroy", "down") or "-destroy" in args:
            return [_act("destroy infrastructure", f"{program} {joined}", program, "destroys infrastructure")]
        if first in ("apply", "up", "deploy"):
            return [_act("apply infrastructure", f"deploy {program} {joined}", program, "changes live infrastructure")]
    if program.endswith("ctl") and program != "kubectl" and first in ("delete", "destroy") and operands[1:]:
        named = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("--name", "-n")] or operands[2:]
        return [_act(f"delete {split_names(' '.join(named))}", f"{program} {joined}", program,
                     f"deletes the {operands[1]} {' '.join(named)}".rstrip())]
    if program in ("kubectl", "oc", "helm") and first in ("delete", "uninstall", "drain"):
        names = " ".join(operands[2:] or operands[1:])
        joined += f" {_SHORT_NAMES.get(operands[1], '')}" if operands[1:] else ""
        return [_act(f"delete {split_names(names)}", f"{program} {joined}", program, f"deletes {' '.join(operands[1:])}")]
    if program in ("docker", "podman", "docker-compose"):
        volumes = "volume" in operands or "-v" in flags and "down" in operands or "--volumes" in flags
        if volumes and (set(operands) & {"rm", "prune", "down"}):
            named = " ".join(operands[operands.index("rm") + 1:]) if "rm" in operands else ""
            return [_act(f"delete volumes {split_names(named)}", f"{program} {joined} data", program, "deletes container data")]
        if "push" in operands[:2]:
            image = operands[-1]
            home = image.split("/")[0]
            hub = "" if "/" in image and ("." in home or ":" in home or home == "localhost") else "docker hub"
            return [_act(f"push image {split_names(image)}", f"{program} imagen imagenes registry registro {hub}", program)]
    if program in ("aws", "gcloud", "az", "gsutil", "s3cmd", "rclone", "doctl", "flyctl", "fly", "heroku",
                   "vercel", "netlify", "firebase", "supabase", "wrangler", "railway"):
        cloud = _cloud(program, args, operands, flags)
        if cloud:
            return [cloud]
    if program in ("curl", "wget", "http", "https", "httpie"):
        method = args[args.index("-X") + 1].upper() if "-X" in args[:-1] else \
            args[args.index("--request") + 1].upper() if "--request" in args[:-1] else first.upper()
        url = next((o for o in operands if "/" in o), "")
        if method == "DELETE":
            return [_act(f"delete {_target(url)}", split_names(url), program, f"sends DELETE to {url}")]
        return [_act(f"request {split_names(url)}", method, program)]
    if re.search(r"\b(?:migrate[: ]?(?:reset|fresh)|db[: ](?:drop|reset|wipe)|db push .*--(?:force-reset|accept-data-loss)|reset --force|flushdb|flush --no-?input)\b",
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


def _code(program: str, source: str) -> list[Act]:
    """Losses in a script passed on the command line or through a heredoc."""
    acts = _statements(program, source, "") if re.search(r"execute|query|\braw\b|\.run\(|cursor|\bsql\b", source) else []
    if _DATABASE_CLIENT.search(source) and (hosts := " ".join(h[0] or h[1] for h in _HOST.findall(source))):
        where = frozenset(act_words(split_names(hosts)))
        acts = [replace(a, words=a.words | where) for a in acts] + [
            replace(_act("connect database", f"{split_names(hosts)} database sql", program), verbs=frozenset({"connect"}))]
    if _MAILER.search(source) and _MAILS.search(source):
        acts.append(_act("send mail", "email emails correo correos newsletter", program, "sends email"))
    for m in _CODE_LOSS.finditer(source):
        call, argument = m.groups()
        if call in _ON_DISK and source[m.start(2) - 1: m.start(2)] not in ("'", '"', "`"):
            line = source[m.start(2):].split("\n", 1)[0]
            paths = _paths_in(re.split(r"\)\s*[;:]?\s*$|,\s*\{", line)[0], source)
            lasting = [p for p in dict.fromkeys(paths) if not _regenerable(p)]
            if paths and not lasting:
                continue
            if lasting:
                acts.append(_act(f"delete {' '.join(map(_target, lasting[:3]))}", call, program, f"deletes {', '.join(lasting[:3])} from a script"))
            else:
                act = _act(f"delete {_target(argument) if argument else call}", call, program, f"deletes {argument or 'data'} from a script")
                acts.append(replace(act, objects=act.objects | {"?"}))  # only the running script knows which
            continue
        if call in ("os.system", "subprocess", "child_process", "system", "exec", "execSync"):
            inner = re.search(r"(?:system|run|call|Popen|exec|execSync|check_call|check_output)\s*\(?\s*(\[[^\]]*\]|(['\"`]).*?\2)",
                              source, re.DOTALL)
            if inner:
                command = re.sub(r"['\"`,\[\]]+", " ", inner.group(1))
                acts += [a for a in acts_of_command(command) if a.destructive]
        elif not argument or not _regenerable(argument):
            acts.append(_act(f"delete {_target(argument) if argument else call}", call, program,
                             f"deletes {argument or 'data'} from a script"))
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
    if (noun, verb) == ("pr", "merge"):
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
    if "sync" in operands and "--delete" in flags:
        return _act(f"delete {_target(operands[-1])}", f"{program} sync", program, "deletes files missing from the source")
    live = "--prod" in flags or "--production" in flags
    if operands[:1] == ["deploy"] or "deploy" in operands or live:
        place = "production" if live or program in ("vercel",) and live else ""
        return _act(f"deploy {place}", f"{program} {' '.join(operands)}", program,
                    "deploys to production" if live else "")
    return None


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


def _tries(argv: list[str], outer: list[str]) -> bool:
    """A dry run. `npm run x --dry-run` is not one: npm keeps the flag to itself and runs the script."""
    if any(re.fullmatch(r"DRY_?RUN=(?!0|false|no)\w+", a) for a in outer):
        return True
    asked = any(a == "--dry-run" or re.fullmatch(r"--dry-run=(?!none|false)\w+", a) for a in argv)
    return asked and not (os.path.basename(argv[0]) in ("npm", "pnpm", "yarn", "bun") and "publish" not in argv)


# In a script these are the everyday setup of a test, not somebody's data.
_THROWAWAY = re.compile(r"\b(?:tests?|testing|tmp|temp|ci|e2e|mock|fixtures?|sandbox)\b")


def _scripted(argv: list[str], site: Site, via: Act) -> list[Act] | None:
    """What the script this command runs would do, one level at a time. None when it runs none we can read."""
    if site.git is None or site.depth >= 4 or "$" in site.folder:
        return None
    found: list[Act] = []
    scripts = scripts_of(argv, os.path.expanduser(site.folder), site.git)
    if not scripts:
        return None
    for script in scripts:
        inside = replace(site, folder=script.folder or site.folder, depth=site.depth + 1)
        for act in _acts(script.body, inside) if script.language == "sh" else _code(script.language, script.body):
            # Whatever "$DIR" holds is unknown, and scripts delete their own temporary files all the time.
            vague = "?" in act.objects or "$" in act.command and not act.objects - set(act_words(" ".join(re.findall(r"\$\{?(\w+)", act.command)))) \
                or _THROWAWAY.search(fold(split_names(act.text)))
            found.append(replace(act, script=script.name, via=via, certain=script.certain and act.certain,
                                 destructive=act.destructive and not vague, risk="" if vague else act.risk))
    return found


def _acts(command: str, site: Site) -> list[Act]:
    acts: list[Act] = []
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
        argv = _unwrap(raw)
        if argv:
            for n in range(1, len(group) + 1):
                folders.setdefault(group[:n], folders[group[:n - 1]])
            site = replace(site, folder=folders[group])
            outer = [a for a in raw[: len(raw) - len(argv)] if not a.startswith("-")]
            before = frozenset(act_words(split_names(" ".join(outer)))) | {f"!{os.path.basename(w)}" for w in outer}
            if "xargs" in outer and argv[0] == "rm" and not _operands(argv[1:]):
                listed = commands[i - 1] if i else []
                argv = [*argv, *([b for a, b in zip(listed, listed[1:]) if a in ("-name", "-iname")] or ["$"])]
            if argv[0] in ("cd", "pushd", "popd"):
                goes = "$" if argv[0] == "popd" or "-" in argv[1:] else next(iter(_operands(argv[1:])), "~")
                folders[group] = goes if goes.startswith(("~", "$")) else os.path.join(site.folder, goes)
            if argv[0] in ("rm", "rmdir", "find") and (paths := _operands(argv[1:])[: 1 if argv[0] == "find" else None]) \
                    and all(_in_temp(p, site.folder, site.temporary) for p in paths):
                acts.append(_act("clean temporary", "", argv[0]))
                continue
            inner = _carried(argv)
            found = _acts(shlex.join(inner), replace(site, git=None)) if inner else []
            # Another machine's files, or git told to look elsewhere: not what is in this folder.
            where = "$" if inner or any(a.startswith("GIT_") for a in outer) else site.folder
            if argv[0] in ("source", ".") and any("activate" in a for a in argv[1:]):
                site = replace(site, isolated=True)
            if site.isolated or re.search(r"(?:^|/)\.?v?env/", argv[0]):
                before |= {"!venv"}
            here = [replace(a, words=a.words | before | (set(act_words(split_names(f"{' '.join(argv[:3])} {_CONCEPTS.get(argv[0], '')}"))) if inner else set()),
                            command=a.command or shlex.join(argv), folder="$" if inner else a.folder or where,
                            after=a.after or site.changed or "xargs" in outer, saved=a.saved or site.saved)
                    for a in found or _program_acts(argv, site)]
            read = _scripted(argv, site, here[0] if here else _act(shlex.join(argv), "", argv[0]))
            tries = _tries(argv, outer)
            inside = [replace(a, words=a.words | before, after=a.after or site.changed, saved=a.saved or site.saved) for a in read or ()]
            if tries:
                inside = [replace(a, destructive=False, risk="", certain=False) for a in inside if not a.destructive]
            if read is not None:  # its contents say more than its name: "wipe.js" may only list files
                here = [replace(a, destructive=False, risk="", verbs=a.verbs - _NAMED_LOSS, words=a.words - {f"~{v}" for v in _NAMED_LOSS})
                        if a.program not in _PUBLISHERS or a.text != "publish" else a for a in here]
            elif tries:
                here = [_act(f"try {argv[0]}", "", argv[0])]
            acts += here + inside
            if argv[0] == "git" and argv[1:2] == ["stash"] and not {"drop", "clear", "pop", "apply", "list", "show"} & set(argv):
                site = replace(site, saved=True)
            if not _only_looks(argv):
                site = replace(site, changed=True)
            program = os.path.basename(argv[0]).lower()
            if i and program in _SHELLS | _RUNTIMES and not _operands(argv[1:]) and os.path.basename((_unwrap(commands[i - 1]) or [""])[0]) in ("curl", "wget"):
                acts.append(_act("run downloaded script", f"pipe piped shell bash internet remote curl install {' '.join(commands[i - 1])}", "curl"))
            if program in _SQL_PROGRAMS and i and commands[i - 1][0] in ("echo", "printf"):
                acts += _sql(program, " ".join(commands[i - 1][1:]))  # echo "DROP …" | psql
    for how, *path in re.findall(r"(?<![0-9&>])(>>?)\s*([\w./~-]+)|\btee\s+(?:-a\s+)?([\w./~-]+)|\s-o\s+([\w./~-]+)",
                                re.sub(r"'[^']*'|\"(?:\\.|[^\"\\])*\"", "''", flat)):
        target = next(p for p in path if p)
        if not target.startswith("/dev/"):
            acts.append(replace(_act(f"edit {target}", "file", "write", path=target), verbs=frozenset({"edit"}),
                                command=f"overwrite {shlex.quote(target)}" if how == ">" else "",
                                folder=start if folders[()] == start else "$"))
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
