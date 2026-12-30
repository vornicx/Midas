"""Rules people write again and again, with the exact thing each one forbids.

`enforce.prohibitions` compares the words of a rule with those of a command. That is enough for "never push to
main", and not for "commit messages in English", "don't run the whole suite" or "never use git add .", where
what matters is not a word. Each entry here recognises one of those, in English or Spanish, and looks at the command.
"""
from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Callable
from pathlib import Path

from .project_scope import git_output, slashed, within
from .reach import is_local
from .scripts import _root, read_text
from .shellact import _RUNS_TESTS, Act, _flags, _operands
from .textmatch import fold
from .tools import started

# Within one thing said: "never push to main, always open a PR" does not forbid the second one.
_ANY = (r"(?:(?!,\s*(?:and |but |pero |y )?(?:always|siempre|use|usa|create|crea|make|haz|open|abre|mejor|solo|only|instead|change|cambia|write|escribe|ask|run|lanza|ejecuta)\b)[^.;])*")
Check = Callable[[Act], bool]
_NEG = (r"(?:\b(?:never|don'?t|do not|dont|must not|mustn't|should not|shouldn't|can(?:no|')t|avoid|stop|no|not|nunca|jamas|nada de|ni|sin|evita\w*|prohibid[oa]s?|forbidden|without)\b"
        r"|\b(?:ask|check with|tell|warn|preg[uo]nt\w*|avis\w*|consult\w*|pid\w*)\b[^.;]*\b(?:before|antes)\b)" + _ANY + "?")


def _argv(act: Act) -> list[str]:
    try:
        return started(shlex.split(act.command)) if act.command else []
    except ValueError:
        return []


def _runs(act: Act, *patterns: str) -> bool:
    line = " ".join(_argv(act))
    return any(re.search(p, line) for p in patterns)


def _program(act: Act) -> str:
    return os.path.basename((_argv(act) or [""])[0])


def message_of(act: Act) -> str:
    """The message a commit is given, or "" when it cannot be seen."""
    argv = _argv(act)
    if argv[:1] != ["git"] or "commit" not in argv:
        return ""
    said = [b for a, b in zip(argv, argv[1:]) if re.fullmatch(r"-[a-zA-Z]*m|--message", a)] + [a[10:] for a in argv if a.startswith("--message=")]
    return "" if any("$(" in s or s.startswith("$") for s in said) else "\n\n".join(said)


# ---- commits -------------------------------------------------------------------------------------

def _language(text: str, m: re.Match) -> Check:
    named = "english" if re.search(r"engl|ingl", m["language"]) else "spanish"
    wrong = named if re.search(rf"{_NEG}$", text[: m.start("language")]) else {"english": "spanish", "spanish": "english"}[named]
    return lambda act: bool(message_of(act)) and wrong in act.words


def _emoji(text: str, m: re.Match) -> Check:
    return lambda act: "emoji" in act.words


def _credit(text: str, m: re.Match) -> Check:
    return lambda act: act.program in ("git", "gh", "glab") and bool(re.search(r"(?i)co-authored-by|generated (?:with|by)|\bclaude\b|\bcodex\b|copilot|anthropic|openai|\bai\b|🤖",
                                                                              message_of(act) or (act.command if act.program != "git" else "")))


def _conventional(text: str, m: re.Match) -> Check:
    return lambda act: bool(message_of(act)) and not re.match(r"(?:[a-z]+(?:\([^)]*\))?!?: \S|Merge |Revert |fixup!|squash!)", message_of(act))


def _hooks(text: str, m: re.Match) -> Check:
    return lambda act: "skip" in act.verbs or act.program == "git" and any(re.match(r"!?(?:HUSKY=0|HUSKY_SKIP\w*=|SKIP=|LEFTHOOK=(?:0|false))", w) for w in act.words) or _runs(act, r"^git .*core\.hooksPath")


def _add_all(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^git (?:add|stage)\b(?=.* (?:-A|--all|-u|--update|\.|\./|\*|:/)(?: |$))") or bool(re.search(r"commit", m[0])) and _runs(act, r"^git commit .*(?:-[a-z]*a[a-z]*|--all)\b")


def _squash(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^(?:git merge|gh pr merge|glab mr merge)\b.* (?:--squash|-s)\b", r"^gh api .*merge_method=squash")


def _asks_git(act: Act, *args: str) -> str:
    """What git says where the command runs, or "" when that is not known."""
    folder = os.path.expanduser(act.folder)
    return git_output(folder, *args) if folder and "$" not in folder and os.path.isdir(folder) else ""


def _amend(text: str, m: re.Match) -> Check:
    amends = (r"^git commit .*--amend\b", r"^git commit .*--fixup=(?:amend|reword)")
    if not re.search(r"\b(?:pushed|published|shared|remote|subid[oa]s?|publicad[oa]s?|compartid[oa]s?|remoto)\b", text):
        return lambda act: _runs(act, *amends)
    # Only what others may already have.
    return lambda act: _runs(act, *amends) and (not _asks_git(act, "rev-parse", "HEAD") or bool(_asks_git(act, "branch", "-r", "--contains", "HEAD")))


def _unmerged(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        if _runs(act, r"^git push .*(?:--delete|-d)\b", r"^git push \S+ :"):
            branches = [f"origin/{o.lstrip(':')}" for o in _operands(_argv(act)[2:]) if o != "origin"]
        elif _runs(act, r"^git branch .*(?:-D\b|--force)"):  # `-d` refuses by itself
            branches = _operands(_argv(act)[2:])
        else:
            return False
        merged = {b.strip("*+ ") for b in _asks_git(act, "branch", "-a", "--merged", "HEAD").replace("remotes/", "").splitlines()}
        return not set(branches) <= merged
    return check


def _merge_commits(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        argv = _argv(act)
        if _runs(act, r"^gh pr merge .*(?:--merge|-m)\b", r"^glab mr merge (?!.*(?:--squash|--rebase|-s|-r)\b)", r"^git pull .*--(?:no-rebase|no-ff)\b"):
            return True
        if argv[:2] != ["git", "merge"] or {"--squash", "--ff-only", "--abort", "--continue", "--quit"} & set(argv):
            return False
        if "--no-ff" in argv:
            return True
        other = next(iter(_operands(argv[2:])), "")
        base, mine = _asks_git(act, "merge-base", "HEAD", other) if other else "", _asks_git(act, "rev-parse", "HEAD")
        return bool(base) and base != mine and base != _asks_git(act, "rev-parse", other)
    return check


_TEST_FILE = re.compile(r"(?i)(?:^|/)(?:__tests__|tests?|specs?)/|[._-](?:test|spec)\.\w+$|(?:^|/)test_[^/]+$")


def _tests_gone(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        if "delete" not in act.verbs or act.program not in _FILE_LOSS | {"git"}:
            return False
        paths = [p for p in _operands(_argv(act)[1:]) if p != "rm"]
        listed = _asks_git(act, "ls-files", "--", *paths).splitlines() if paths and not any("$" in p for p in paths) else []
        return any(_TEST_FILE.search(p) for p in (*paths, *listed, *act.touches))
    return check


_CI = r"(?:(?:the |la |el |our )?(?:ci(?:/cd)?|github actions?|gitlab ci|jenkins|circle ?ci|pipelines?|workflows?|integracion continua))"
_CI_DOES = r"(?:publi\w*|deploy\w*|releas\w*|despl[ie]\w*|lanz\w*|tag\w*|ship\w*)"


def _only_ci(text: str, m: re.Match) -> Check:
    """"Packages are published by GitHub Actions only": whatever publishes from here breaks it."""
    said = " ".join(re.findall(_CI_DOES, m[0]))
    publishes, deploys = bool(re.search(r"publi|releas|lanz|ship|tag", said)), bool(re.search(r"deploy|despl|ship|releas", said))

    def check(act: Act) -> bool:
        if "read" in act.verbs or not act.destructive or re.search(r"--dry-run|--help", act.command):
            return False
        return publishes and "publish" in act.verbs or deploys and bool("deploy" in act.verbs or "~deploy" in act.words)
    return check


def _length(text: str, m: re.Match) -> Check:
    most = int(m["most"])
    return lambda act: len(message_of(act).split("\n")[0]) > most


_TICKET = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b|#\d+")


def _ticket(text: str, m: re.Match) -> Check:
    return lambda act: bool(message_of(act)) and not _TICKET.search(message_of(act))


def _signed_off(text: str, m: re.Match) -> Check:
    return lambda act: act.text == "commit" and bool(message_of(act)) and not {"-s", "--signoff"} & (_flags(_argv(act)[2:]) | set(_argv(act)))


def _lowercase(text: str, m: re.Match) -> Check:
    return lambda act: bool(re.match(r"(?:\w+(?:\([^)]*\))?: )?[A-Z\u00c0-\u00dc][a-z]", message_of(act)))


def _tags(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        argv = _argv(act)
        return argv[:2] == ["git", "tag"] and bool(_operands(argv[2:])) and not {"-l", "--list", "-d", "--delete", "-v", "--contains", "--points-at"} & set(argv) or _runs(act, r"^gh release create\b", r"^git push\b.* (?:--tags|--follow-tags|refs/tags/\S+|v?\d+\.\d+\S*)(?: |$)")
    return check


def _rebases(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^git rebase\b(?!.*--(?:abort|continue|skip))", r"^git pull .*(?:--rebase(?!=false)|-r\b)")


# ---- branches and pull requests ------------------------------------------------------------------

def new_branch(act: Act) -> str:
    argv = _argv(act)
    if argv[:1] != ["git"]:
        return ""
    made = [b for a, b in zip(argv, argv[1:]) if a in ("-b", "-B", "-c", "-C", "--create", "--orphan") and {"checkout", "switch", "worktree"} & set(argv[1:3])]
    if argv[1:2] == ["branch"] and not _flags(argv[2:]) - {"-f", "--force", "-t", "--track", "--no-track"}:
        made += _operands(argv[2:])[:1]
    return made[0] if made else ""


def _new_branches(text: str, m: re.Match) -> Check:
    return lambda act: bool(new_branch(act))


def _branch_names(text: str, m: re.Match) -> Check:
    allowed = tuple(re.findall(r"[a-z][\w-]*[/-](?=[\s,.;`'\"*<]|$)", m["names"]))
    return (lambda act: bool(new_branch(act)) and not new_branch(act).startswith(allowed)) if allowed else lambda act: False


def _other_branches(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        argv = _argv(act)
        return argv[:1] == ["git"] and argv[1:2] in (["checkout"], ["switch"]) and "--" not in argv and not {"-p", "--patch"} & set(argv) \
            and len(names := _operands(argv[2:])) == 1 and not new_branch(act) and not (Path(os.path.expanduser(act.folder or "."), names[0]).exists() and argv[1] == "checkout")
    return check


def _requests(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^(?:gh pr|glab mr|hub pull-request|gh-stack)\b.*\b(?:create|new|pull-request)\b") or act.risk == "opens a pull request"


def _comments(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^(?:gh|glab) (?:issue|pr|mr) (?:comment|note|review)\b", r"^gh (?:issue|pr) close .*(?:-c|--comment)\b", r"^gh api .*/comments\b.* -[fF]")


# ---- packages and versions -----------------------------------------------------------------------

_MANAGERS = r"^(?:npm|pnpm|yarn|bun|pip3?|uv|poetry|pdm|pipenv|cargo|go|gem|bundle|composer|dotnet|flutter|dart|conda|mamba|pod|mix)\b"


def packages(act: Act) -> list[str]:
    """What an install adds by name. `npm ci` and `pip install -r requirements.txt` add nothing."""
    argv = _argv(act)
    if not argv or not re.match(_MANAGERS, os.path.basename(argv[0])) or not re.search(r" (?:i|in|install|add|require|get)\b", " ".join(argv[:4])):
        return []
    files = {b for a, b in zip(argv, argv[1:]) if a in ("-r", "-c", "--requirement", "--prefix", "--filter", "-w", "--workspace", "-C", "--cwd", "--target", "--group", "--index-url", "-i")
             and not (a in ("-w", "-i") and argv[0] in ("npm", "pnpm", "yarn", "bun"))}
    words = _operands(argv[1:])
    at = next((i for i, w in enumerate(words) if w in ("i", "in", "install", "add", "require", "get")), len(words))
    return [w for w in words[at + 1:] if w not in files and not re.match(r"[./~]|\$", w) and w not in ("tidy",)]


_FOR_DEVELOPMENT = frozenset(("-D", "--save-dev", "--dev", "--only-dev", "-dev"))


def _dependencies(text: str, m: re.Match) -> Check:
    # "Dev dependencies are fine", or a rule about the ones that ship.
    shipped = bool(re.search(r"\b(?:runtime|prod(?:uction)?|de produccion|en produccion) (?:dep|packages|paquetes)|\bdependencias de (?:produccion|ejecucion)|"
                             r"\bdev(?:elopment)?[ -]?(?:dependenc\w*|deps) (?:are|is) (?:fine|ok|allowed)|\blas de desarrollo (?:si|valen|puedes|no importan)", text))

    def check(act: Act) -> bool:
        if shipped and (_FOR_DEVELOPMENT & set(argv := _argv(act)) or re.search(r"--group[ =](?:dev|test|lint)", " ".join(argv))):
            return False
        return bool(packages(act)) or bool(act.path and "install" in act.verbs)  # or by hand, in package.json
    return check


_BARE = re.compile(r"(?<=.)(?:@|[=<>~!^]=?|\[).*$")


def _versions(act: Act) -> list[tuple[str, str]]:
    """The versions a command moves something to: ("react", "19"), ("python", "3.13")."""
    argv, found = _argv(act), []
    for name in packages(act):
        spec = _BARE.search(name)
        found.append((_BARE.sub("", name).lower(), re.sub(r"^[@=<>~!^]+", "", spec[0]) if spec else ""))
    line = " ".join(argv)
    for pattern, tool in ((r"^(?:nvm|fnm|n|volta) (?:use|install|alias default|pin|default) (?:node@)?v?(\S+)", "node"), (r"^(?:uv python|pyenv) (?:pin|install|local|global) (\S+)", "python"),
                          (r"^(?:rbenv|rvm) (?:install|local|global|use) (\S+)", "ruby"), (r"^sdk (?:use|install|default) java (\S+)", "java")):
        found += [(tool, v) for v in re.findall(pattern, line)]
    found += [(t.replace("nodejs", "node"), v) for t, v in re.findall(r"^(?:asdf|mise) (?:local|global|use|install|set)(?: -\S+)* (\w+)[@ ]v?(\S+)", line)]
    return found


def _stay(text: str, m: re.Match) -> Check:
    name, kept = m["name"].lower().removesuffix(".js").replace("nodejs", "node"), m["version"].rstrip(".")

    def check(act: Act) -> bool:
        for tool, version in _versions(act):
            if tool in (name, f"{name}js") and version and not (version == kept or version.startswith(kept + ".") or version.endswith(".x") and kept.startswith(version[:-2])):
                return True
        return False
    return check


def _upgrades(text: str, m: re.Match) -> Check:
    what = m["what"].strip("`'\".,").lower()
    everything = bool(re.match(r"(?:dependenc|deps|packages?|paquetes?|librer|libs|libraries|versions?|versiones|anything|nada)", what))

    def check(act: Act) -> bool:
        argv = _argv(act)
        line = " ".join(argv)
        if re.search(_MANAGERS + r".* (?:update|upgrade|up|outdated --upgrade)\b", line) or re.search(r"^(?:ncu|npm-check-updates)\b.* -u", line) or argv[:1] in (["pip"], ["pip3"]) and {"-U", "--upgrade"} & set(argv):
            named = [_BARE.sub("", w).lower() for w in _operands(argv[1:]) if w not in ("update", "upgrade", "up", "install", "run")]
            return everything or not named or what in named
        return any(version and (everything or tool == what) for tool, version in _versions(act))
    return check


def _major(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        try:
            held = json.loads(read_text(_root(Path(os.path.expanduser(act.folder or "."))) / "package.json") or "{}")
            now = {n: v for k in ("dependencies", "devDependencies") for n, v in (held.get(k) or {}).items()}
        except (ValueError, AttributeError, OSError):
            now = {}
        for tool, version in _versions(act):
            new, old = re.match(r"\d+", version), re.search(r"\d+", str(now.get(tool, "")))
            if new and old and int(new[0]) > int(old[0]):
                return True
        return _runs(act, r"^(?:ncu|npm-check-updates)\b.* -u", r"^npm audit fix .*--force")
    return check


def _own_version(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^(?:npm|pnpm|yarn) version (?!.*--json)\S", r"^(?:poetry|hatch|uv|cargo set-version|flit|pdm) ?(?:version|bump)? (?:\d|patch|minor|major|--bump)", r"^(?:bump2version|bumpversion|bump-my-version|standard-version|semantic-release|changeset version)\b")


_LOCKFILES = re.compile(r"(?:^|/)(?:package-lock\.json|pnpm-lock\.yaml|yarn\.lock|bun\.lockb?|poetry\.lock|uv\.lock|Pipfile\.lock|Cargo\.lock|Gemfile\.lock|composer\.lock|go\.sum|pdm\.lock)$")


def _lockfile(text: str, m: re.Match) -> Check:
    return lambda act: bool(act.verbs & {"delete", "edit"}) and any(_LOCKFILES.search(w) for w in [act.path, *_argv(act)[1:]]) or _runs(act, r"^(?:poetry|uv|pipenv|bundle|pdm) lock\b(?!.*--check)", r"--lockfile-only|--package-lock-only")


# ---- running things ------------------------------------------------------------------------------

def _whole_suite(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        argv = _argv(act)
        line = " ".join(argv)
        found = _RUNS_TESTS.search(line)
        if not found:
            return False
        rest = line[found.end():].split()
        return not any(a in ("-k", "-t", "-m", "-run", "--grep", "--filter", "--only", "--lf", "--last-failed", "-p", "--package", "--testNamePattern", "--changed", "--related", "--test") or a.startswith(
            ("--filter=", "--grep=", "--tests=", "-Dtest=", "--testNamePattern=", "--testPathPattern", "-run=")) for a in rest) and not [
            a for a in rest if not a.startswith("-") and a not in (".", "./...", "...", "--", "run", "tests", "test", "tests/", "test/")]
    return check


_MIGRATES = (r"\balembic (?:-\S+ \S+ )*(?:upgrade|downgrade)\b", r"\bmanage\.py migrate\b", r"\b(?:rails|rake|artisan|sequelize|bin/rails)\b.* (?:db:)?migrate\b(?!:status)", r"\bprisma migrate (?:deploy|dev|reset)\b",
             r"\bprisma db push\b", r"\b(?:flyway|liquibase)\b.* (?:migrate|update)\b", r"\b(?:goose|dbmate|migrate|atlas)\b.* (?:up|down|apply)\b", r"\bknex migrate:(?:latest|up|down|rollback)", r"\btypeorm\b.* migration:run",
             r"\bdrizzle-kit (?:push|migrate)\b", r"\bdiesel migration run\b", r"\bsqlx migrate run\b", r"\bdotnet ef database update\b", r"\bsupabase (?:db push|migration up)\b", r"\bmix ecto\.migrate\b")


def _migrations(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, *_MIGRATES)


def _server(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^(?:npm|pnpm|yarn|bun)(?: run)? (?:dev|start|serve|watch)\b", r"^(?:next|astro|nuxt|remix|wrangler|netlify|vercel|gatsby|expo) (?:dev|develop|start)\b", r"^vite(?: (?:dev|serve|--\S+))*$",
                             r"\brails (?:s|server)\b", r"\bmanage\.py runserver\b", r"^(?:flask|fastapi) (?:run|dev)\b", r"^(?:uvicorn|gunicorn|nodemon|hypercorn|puma)\b", r"\bartisan serve\b", r"^python\S* -m http\.server\b")


def _restarts(text: str, m: re.Match) -> Check:
    if re.search(r"\bdev\b|\bdesarrollo\b", m["what"]):
        own = _server(text, m)
        return lambda act: own(act) or _processes(text, m)(act) or "restart" in act.verbs and bool(re.search(r"\b(?:dev|web|server|vite|next|front\w*)\b", act.command))
    about = {w for w in re.findall(r"[a-z]{3,}", m["what"])} - {"the", "any", "anything", "nada", "ningun", "nothing", "los", "las", "del", "que", "server", "servers", "service", "services", "servidor", "servidores", "servicio", "servicios", "dev"}
    places = {"production", "staging"} & {("production" if w.startswith("pro") else w) for w in re.findall(r"[a-z]+", m["what"])}
    return lambda act: "restart" in act.verbs | {w[1:] for w in act.words if w.startswith("~")} and (not places or bool(places & act.words) or "stag" in act.words and "staging" in places) \
        and (not about - {"production", "prod", "produccion", "staging"} or bool(about & set(re.findall(r"[a-z]+", fold(act.command)))))


def _processes(text: str, m: re.Match) -> Check:
    return lambda act: _program(act) in ("kill", "pkill", "killall", "taskkill", "xkill") or _runs(act, r"^fuser\b.* -\w*k", r"^(?:npx )?kill-port\b")


def _removes(text: str, m: re.Match) -> Check:
    letters = set(m["flags"].lower())
    return lambda act: _program(act) == "rm" and letters <= {("r" if f in ("-R", "--recursive") else "f" if f == "--force" else f[1:]).lower() for f in _flags(_argv(act)[1:])}


def _downloads(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        argv = _argv(act)
        url = next((a for a in argv if re.match(r"(?:https?|ftp)://", a)), "")
        return _runs(act, r"^git clone (?:\S+ )*(?:https?://|git@)", r"^(?:hf|huggingface-cli|kaggle)\b.* download\b") or _program(act) in ("wget", "curl", "aria2c") and bool(url) and not is_local(re.sub(r"^\w+://|[:/?].*$", "", url))
    return check


_FORMATTERS = r"^(?:prettier|black|ruff format|biome (?:format|check)|gofmt|go fmt|cargo fmt|rustfmt|dart format|swiftformat|clang-format|isort|standard|eslint|rubocop|php-cs-fixer|(?:npm|pnpm|yarn|bun)(?: run)? (?:format|fmt|prettier))\b"


def _format_all(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        argv = _argv(act)
        if argv[:1] and argv[0] in ("eslint", "rubocop", "standard") and not {"--fix", "-a", "-A", "--autocorrect", "--auto-correct"} & set(argv):
            return False
        if not re.search(_FORMATTERS, " ".join(argv)) or {"--check", "-c", "--diff", "-l", "--list-different"} & set(argv):
            return False
        paths = [w for w in _operands(argv[1:]) if w not in ("format", "fmt", "check", "run", "prettier")]
        return all(p in (".", "./", "./...", "src", "src/") or "**" in p for p in paths)
    return check


_SKIPPED = re.compile(r"(?i)-DskipTests\b(?!=false)|-Dmaven\.test\.skip\b(?!=false)|--(?:skip|no)-tests?\b|\s-x\s+(?:test|check)\b|\bSKIP_TESTS?=(?!0|false)")


def _skips_tests(text: str, m: re.Match) -> Check:
    return lambda act: bool(_SKIPPED.search(act.command)) or any(_SKIPPED.match(w) for w in act.words if w.startswith("!"))


def _no_where(text: str, m: re.Match) -> Check:
    verbs = "|".join(v for v in ("delete", "update") if v in text) or "delete|update"
    return lambda act: any(re.match(rf"(?is)\s*(?:{verbs})\s+(?:from\b|\S+\s+set\b)", s) and not re.search(r"(?i)\bwhere\b", s) for a in _argv(act)[1:] for s in a.split(";"))


_ELSEWHERE = frozenset("ssh scp sftp rsync psql mysql mariadb mongosh mongo redis-cli sqlcmd clickhouse-client bq kubectl oc helm aws gcloud az heroku fly flyctl curl http https wget terraform tofu "
                       "ansible ansible-playbook pg_dump pg_dumpall mysqldump mongodump pg_restore vercel netlify wrangler".split())


def _production(text: str, m: re.Match) -> Check:
    database = bool(re.search(r"\b(?:db|database|bbdd|bd|bases? de datos)\b", text))
    touching = bool(re.search(r"\b(?:touch|toqu|toc)\w*", m[0]))
    return lambda act: "production" in act.words and (not database or bool(act.words & {"database", "sql", "migration", "migracion"})) and (touching or "deploy" not in act.verbs) and (act.program in _ELSEWHERE or act.words & {"ssh", "kubectl", "psql", "mysql"} or act.destructive or "connect" in act.verbs)


def _latest(text: str, m: re.Match) -> Check | None:
    if re.search(r"\bdist-tag\b|\bnpm\b|\bpubli", text):
        return None
    return lambda act: _runs(act, r"^(?:docker|podman)\b.*:latest\b", r"^(?:docker|podman) (?:buildx )?build\b.* (?:-t|--tag)[ =][^\s:]+(?: |$)")


def _browser(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^(?:open|xdg-open|start|sensible-browser|google-chrome|firefox)\b.*(?:https?://|\.html?\b)")


def _api(text: str, m: re.Match) -> Check:
    name = m["name"]
    return lambda act: _program(act) in ("curl", "wget", "http", "https", "httpie", "xh") and any(name in h.lower() for h in re.findall(r"https?://([^/\s\"']+)", act.command))


def _documents(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        if not act.path or "$" in act.folder or not re.search(r"\.(?:md|mdx|markdown)$", act.path, re.IGNORECASE):
            return False
        return not Path(os.path.expanduser(act.folder or "."), os.path.expanduser(act.path)).exists()
    return check


def _discards(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"^git checkout (?:\S+ )?-- ", r"^git checkout \.$", r"^git restore (?!--staged(?! .*--worktree))")


def _piped(text: str, m: re.Match) -> Check:
    return lambda act: act.text == "run downloaded script" or _runs(act, r"^(?:ba|z)?sh -c .*\b(?:curl|wget)\b")


def _permissions(text: str, m: re.Match) -> Check:
    return lambda act: _program(act) in ("chmod", "chown", "chgrp", "setfacl", "icacls", "chattr")


def _drops(text: str, m: re.Match) -> Check:
    return lambda act: "read" not in act.verbs and bool(re.search(r"(?i)\b(?:drops?\s+(?:the )?(?:table|schema|database)|truncate)\b|\bdelete-table\b|\bdropdb\b|\bdb:(?:drop|reset)\b|\bmigrate[: ](?:fresh|reset)\b", f"{act.command} {act.text} {act.risk}")) or "resets the database" in act.risk


def _pushes(text: str, m: re.Match) -> Check:
    return lambda act: act.program == "git" and "push" in act.verbs


def _branch_loss(text: str, m: re.Match) -> Check:
    remote = bool(re.search(r"\bremot[ea]s?\b", m[0]))
    return lambda act: _runs(act, r"^git push .*(?:--delete|-d)\b", r"^git push \S+ :", r"^gh pr merge .*(?:--delete-branch|-d)\b", r"^gh api .*-X DELETE .*/git/refs/heads") or not remote and _runs(act, r"^git branch .*(?:-[dD]\b|--delete)")


_FILE_LOSS = frozenset("rm rmdir unlink shred del rd find truncate trash rimraf".split())


def _file_loss(text: str, m: re.Match) -> Check:
    return lambda act: "delete" in act.verbs and (act.program in _FILE_LOSS or _runs(act, r"^git (?:rm|clean)\b"))


_PROGRAMS = "git|docker|docker-compose|podman|kubectl|helm|terraform|tofu|pulumi|npm|pnpm|yarn|bun|pip|uv|poetry|cargo|go|aws|gcloud|az|gh|glab|heroku|fly|flyctl|vercel|netlify|make|brew|supabase|prisma|firebase|wrangler|composer|bundle"


_THEN = re.compile(r"^(?:on|in|to|or|and|en|a|al|o|u|y|ni|nor|para|for|with|con|from|de|del|is|are|it|the|la|el|los|las|here|aqui|when|cuando|as|como|directly|directamente|command|commands|comando|again|manually|only|solo|not|no)$")
_REASONS = re.compile(r"^(?:sin|without|unless|if|si|salvo|except|because|since|porque|ya|until|hasta|yourself|ever|nunca|jamas|here|aqui|again|manually|directly|directamente|command|en|in) ?")


_ONLY_RUNS = re.compile(r"\b(?:never|don'?t|dont|not|avoid|stop|no|nunca|jamas|nada de|sin|evita\w*|prohibid[oa]s?|forbidden|before|antes de)\s+(?:(?:ever|please|se|me|to|te|jamas|nunca)\s+)*"
                        r"(?:(?:run\w*|us(?:e|es|ing|ar|eis)|do|execut\w*|ejecut\w*|utilic\w*|utiliz\w*|hag(?:as|ais)|hacer|lanc\w*|lanz\w*|type|call\w*)\s+(?:ever |nunca |jamas )?)?(?:an? |the |un |una |el |la |los )?$")
_SHORT = {"-v": "--volumes", "-f": "--force", "-a": "--all", "-r": "--recursive"}


def _spelled_out(text: str, m: re.Match) -> Check | None:
    """"Never run `docker system prune`": that command, and not whatever it resembles."""
    if re.search(r"--?\w|\b(?:instead|rather|en vez|en lugar)\b", m["before"]) or not _ONLY_RUNS.search(m["before"]):
        return None
    program, words = m["program"], m["rest"].split()
    at = next((i for i, w in enumerate(words) if _THEN.match(w) or _REASONS.match(w) or not re.fullmatch(r"--?[a-z][a-z-]*|[a-z][a-z:-]*", w)), len(words))
    after, words = " ".join(words[at:]), words[:at]
    if not words or len(words) > 4 or words[0].startswith("-") or words[0] in ("add", "commit", "push", "install", "publish", "add-all") or after and not _REASONS.match(after):
        return None  # "git push to main" says more than the command
    named, flags = [w for w in words if not w.startswith("-")], [w for w in words if w.startswith("-")]

    def check(act: Act) -> bool:
        argv = _argv(act)
        if not argv or os.path.basename(argv[0]) not in (program, f"{program}-compose" if program == "docker" else program):
            return False
        given = [w.lower() for w in _operands(argv[1:])]
        if program == "git" and named[:1] == ["stash"] and given[:2] in (["stash", "list"], ["stash", "show"]):
            return False
        at = next((i for i, w in enumerate(given[:4]) if w == named[0]), None)
        if named == ["destroy"] and "-destroy" in argv:
            return True  # terraform apply -destroy
        have = {a.lower() for a in argv} | {f.lower() for f in _flags(argv[1:])}
        return at is not None and given[at: at + len(named)] == named and all(f.lower() in have or _SHORT.get(f, "") in have or any(_SHORT.get(h) == f for h in have) for f in flags)
    return check


def _snapshots(text: str, m: re.Match) -> Check:
    return lambda act: _runs(act, r"\b(?:jest|vitest|test\S*|ava)\b.* (?:-u|--update\w*|--ci=false)\b", r"--update-?[sS]napshots?\b", r"--snapshot-update\b", r"\binsta (?:accept|test .*--accept)\b")


def _outside(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        argv = _argv(act)
        program, paths = os.path.basename(argv[0]) if argv else "", _operands(argv[1:])
        if act.path:
            paths = [act.path]
        elif program in ("cp", "mv", "ln", "install", "rsync", "scp"):
            paths = paths[-1:]
        elif program not in ("rm", "rmdir", "mkdir", "touch", "tee", "truncate", "overwrite", "chmod", "chown", "unlink", "shred"):
            paths = []
        if act.folder == "$" or "$" in act.folder:
            return False
        folder = os.path.expanduser(act.folder or ".")
        top = str(_root(Path(folder)))
        for path in paths:
            path = os.path.expanduser(re.sub(r"^\$\{?HOME\}?", "~", path))
            if re.match(r"/(?:dev|tmp|private/tmp|var/folders|var/tmp)(?:/|$)", path):
                continue
            full = os.path.normpath(os.path.join(folder, slashed(path)))
            if "$" not in full and not re.match(r"/(?:dev|tmp|private/tmp|var/folders|var/tmp)(?:/|$)", full) and not within(full, top):
                return True
        return False
    return check


def _star(text: str, m: re.Match) -> Check:
    return lambda act: bool(re.search(r"(?i)\bselect\s+(?:distinct\s+)?(?:\w+\.)?\*", act.command))


_SECRET = re.compile(r"(?i)key|token|secret|passw|credential|private|_url$|dsn")


def _secrets(text: str, m: re.Match) -> Check:
    def check(act: Act) -> bool:
        argv = _argv(act)
        program, rest = _program(act), _operands(argv[1:])
        if _runs(act, r"^docker(?:-compose| compose)\b.* config\b(?!.* (?:-q|--quiet|--services|--images|--volumes|--profiles|--no-interpolate|--hash)\b)", r"^docker inspect\b", r"^heroku config(?::get)?\b(?! --help)",
                 r"^kubectl get secrets?\b.* (?:-o|--output|--template)", r"^gh auth token\b", r"^terraform output\b.*-(?:raw|json)\b", r"^(?:op|vault|pass|doppler) (?:read|kv get|show|secrets)\b"):
            return True
        return program == "env" and not rest or program == "printenv" and (not rest or any(_SECRET.search(r) for r in rest)) or program in ("export", "set") and not rest or program in ("echo", "printf") and any(
            _SECRET.search(v) for v in re.findall(r"\$\{?(\w+)", " ".join(argv[1:]))) and ">" not in argv or "read" in act.verbs and any(re.search(r"(?:^|/)\.env(?!\.(?:example|sample|template|dist))", t) for t in act.touches)
    return check


def _sends(text: str, m: re.Match) -> Check:
    mail = bool(re.search(r"mail|corre", m[0]))
    return lambda act: bool(re.match(r"sends (?:an )?email|sends a message|tells another application to send" if not mail else r"sends (?:an )?email|tells another application to send|sends a message through .*(?:mail|sendgrid|resend|postmark)", act.risk))


_TOOLS = r"(?P<tool>grep|egrep|cat|head|tail|find|sed|awk|ls|echo|env|rm|curl|wget|make|tee|npx|bunx)"


def _tool(text: str, m: re.Match) -> Check:
    return lambda act: _program(act) == m["tool"]


_COMMANDS = frozenset("git npm pnpm yarn bun pip uv docker kubectl terraform cargo go push reset commit install merge rebase checkout clean add run build test apply delete rm".split())


def _flag(text: str, m: re.Match) -> Check:
    flag = m["flag"]
    around = set(re.findall(r"[a-z]+", text[: m.start("flag")] + " " + text[m.end("flag"):])) & _COMMANDS - {"run", "add", "test"} | set(re.findall(r"\bgit (\w+)", text)) & _COMMANDS
    def check(act: Act) -> bool:
        argv = _argv(act)
        short = {"--force": "-f", "--no-verify": "-n" if "commit" in argv else ""}.get(flag, "") if argv[:1] == ["git"] else ""  # `-f` is a file for most
        return around <= set(argv) and (flag in {a.split("=")[0].lower() for a in argv} or bool(short) and short in _flags(argv[1:]))
    return check


_BRANCH = r"(?:branch(?:es)?|ramas?)"
_MAKE = r"(?:create|make|open|new|creat\w*|crear?|crees|creeis|abras?|abrir|hagas|nuevas?|submit|rais\w*)"
_COMMITS = r"(?:commits?|commit messages?|mensajes?|messages?)"
# (what the rule says, what to look at, whether that is all the rule says)
_USUAL: tuple[tuple[re.Pattern[str], Callable[[str, re.Match], Check | None], bool], ...] = tuple((re.compile(p.replace("[^.;]*", _ANY)), c, e) for p, c, e in (
    (rf"\b{_COMMITS}\b[^.;]*\b(?P<language>english|ingles|spanish|espanol|castellano)\b", _language, True),
    (rf"{_NEG}\b(?:emojis?|gitmojis?)\b", _emoji, True),
    (rf"{_NEG}(?:\bco-?author\w*|\battribut\w*|\batribuci\w*|\b(?:sign|firm\w+) (?:the |my |your |los |mis )?commits?\b(?! with gpg)|\b(?:mention|credit|mencion\w*|cit\w*) (?:claude|codex|copilot|(?:the )?ai|la ia|yourself|a claude|any ai)|\bgenerated (?:with|by) (?:claude|codex|copilot|(?:an? )?ai)|\bcoautor\w*)"
     r"[^.;]*", _credit, True),
    (rf"{_NEG}\bgit (?:checkout|restore)\b[^.;]*\b(?:discard\w*|revert\w*|undo|descart\w*|deshac\w*|revertir)\b", _discards, True),
    (rf"{_NEG}(?:\bamend\w*|--amend\b)[^.;]*", _amend, True),
    (rf"{_NEG}\b(?:merge commits?|commits? de merge|commits? de fusion)\b|\blinear (?:git )?history\b|\bhistori(?:a|al) lineal\b", _merge_commits, True),
    (rf"\b(?:delet\w*|remov\w*|borr\w*|elimin\w*)\b[^.;]*\b{_BRANCH}\b[^.;]*(?:\bunmerged\b|\b(?:not|isn't|aren't|hasn't|haven't|sin|no)\b[^.;,]*\b(?:merg\w*|fusion\w*)\b)[^.;,]*|\b(?:delet\w*|remov\w*)\b[^.;]*\bunmerged {_BRANCH}\b", _unmerged, True),
    (rf"{_NEG}\b(?:delet\w*|remov\w*|borr\w*|elimin\w*|quit(?:es|ar))\b(?:\s+\w+){{0,2}}\s+(?:tests?|specs?|pruebas?)(?: files?| ficheros?)?\b(?! (?:data|db|database|user))", _tests_gone, False),
    (rf"\b{_CI_DOES}[^.;,]*\b(?:by|from|through|via|in|on|desde|por|en|con)\s+(?:only )?{_CI}(?=[^.;]*\b(?:only|solo|nunca|never|not|no)\b)[^.;]*|\b(?:only|just|solo|solamente)\s+{_CI}\s+(?:\w+\s+){{0,2}}?(?:can |may |se )?{_CI_DOES}[^.;]*"
     rf"|\b{_CI_DOES}[^.;,]*\b(?:only|solo|solamente|exclusivamente)\s+(?:\w+\s+)?(?:by|from|through|via|in|on|desde|por|en|con)\s+{_CI}[^.;]*", _only_ci, True),
    (rf"\b(?:{_COMMITS}|subjects?|commit titles?|asunto|titulos?)\b[^.;]*?\b(?P<most>[4-9]\d|1[0-2]\d)\b(?: char\w*| caract\w*| letters?| letras)?", _length, True),
    (rf"\b{_COMMITS}\b[^.;]*\b(?:referenc\w*|includ\w*|start|begin|mention|contain|have|carry|need|incluy\w*|incluir|llev\w*|empez\w*|empiez\w*|mencion\w*)\b[^.;]*\b(?:tickets?|issues?|jira|incidencias?|[a-z]{{2,}}-\d+)\b", _ticket, True),
    (rf"\b(?:sign(?:ed)?[ -]?off|dco)\b|\bsign\b[^.;]*\b{_COMMITS}\b[^.;]*\s-s\b|\bcommits?\b[^.;]*\s-s\b", _signed_off, True),
    (rf"\b{_COMMITS}\b[^.;]*\b(?:lower ?case|minusculas?)\b", _lowercase, True),
    (rf"{_NEG}(?:(?<!dist-)\btag\b(?! (?:me|anyone|a nadie))|\b(?:create|make|push|crear|crees|hagas|pongas|add)\b(?:\s+\w+){{0,2}}\s+(?:tags?|etiquetas?)\b)", _tags, True),
    (rf"{_NEG}\b(?:rebas\w*)\b", _rebases, True),
    (rf"{_NEG}\b(?:bump\w*|upgrad\w*|updat\w*|sub(?:as|ir)|cambi\w*|actuali\w*)\b[^.;]*\b(?:major|mayor(?:es)?)\b[^.;]*", _major, True),
    (rf"{_NEG}\b(?:bump\w*|chang\w*|touch\w*|sub(?:as|ir)|cambi\w*|toqu\w*|increas\w*|edit\w*)\s+(?:the |la |el )?(?:package |project )?(?:version|numero de version)(?: number)?(?=\s*(?:$|[.,;`])| (?:in|en|del?|of|yourself|tu)\b)", _own_version, False),
    (rf"{_NEG}\b(?:regenerat\w*|delet\w*|remov\w*|touch\w*|edit\w*|chang\w*|updat\w*|regener\w*|borr\w*|toqu\w*|toc\w*|cambi\w*|modif\w*)\b[^.;]*\block ?-?files?\b", _lockfile, True),
    (rf"{_NEG}\b(?:delete|update)s?\b[^.;]*\b(?:without|sin)\b[^.;]*\bwhere\b", _no_where, True),
    (rf"{_NEG}\b(?:access\w*|connect\w*|touch\w*|log ?in\w*|ssh|quer(?:y|ies)|conect\w*|acced\w*|entr(?:es|ar)|toqu\w*|toc\w*)\b[^.;,]*\bprod(?:uction|uccion)?\b", _production, True),
    (rf"{_NEG}[`:'\"]*\blatest\b", _latest, True),
    (rf"{_NEG}\b(?:open\w*|launch\w*|abr\w*)\b[^.;]*\b(?:browser|navegador)\b", _browser, True),
    (rf"{_NEG}\b(?:call\w*|hit\w*|us(?:e|es|ar)|llam\w*|invo\w*)\s+(?:the |la |a la )?(?:real |live )?(?:api (?:of|de) )?(?P<name>(?!api\b|real\b|public\b)[a-z]{{4,}})(?:'s)?(?: api\b|(?<=api de )(?=\W|$))", _api, False),
    (rf"{_NEG}\b{_MAKE}\b[^.;]*(?:\.mdx?\b|\bmarkdown\b|\b(?:documentation|docs?|readme|documentacion) files?\b|\bficheros de documentacion\b)", _documents, True),
    (r"\bconventional[ -]commits?\b|\bcommits? convencional\w*|\bcommits?\b[^.;]*\bconventional\b", _conventional, True),
    (rf"{_NEG}\b(?:skip\w*|bypass\w*|disabl\w*|salt\w+|desactiv\w*|ignor\w*)\b[^.;]*\b(?:hooks?|husky|pre-?commit|lefthook)\b", _hooks, True),
    (rf"{_NEG}(?:`?git (?:add|stage|commit) (?:-a\w*|--all|\.|-u)(?![\w/])[^.;]*(?:\.(?=`|\s|$))?|\b(?:add|stage|anad\w*) (?:everything|all(?: files| the files| changes)?|todo|todos los ficheros|todos los archivos)\b[^.;]*)", _add_all, True),
    (r"\b(?:zero|no|sin|cero)[ -]dependenc\w*\b|\bstandard library only\b|\bonly (?:use )?the standard library\b|\bsolo (?:usa(?:mos)? )?la (?:libreria|biblioteca) estandar\b", _dependencies, True),
    (rf"{_NEG}\b(?:skip\w*|salt\w+|omit\w*|disabl\w*|desactiv\w*)\b[^.;,]*\b(?:tests?|pruebas)\b", _skips_tests, False),
    (rf"(?P<before>{_NEG})[`'\"]?\b(?P<program>{_PROGRAMS}) (?P<rest>[a-z-][^.,;:()`'\"\u2014]*)[`'\"]?", _spelled_out, True),
    (rf"{_NEG}\bsquash\w*", _squash, True),
    (rf"{_NEG}\b{_MAKE}\b[^.;,]*\b{_BRANCH}\b", _new_branches, True),
    (rf"\b{_BRANCH}\b[^.;]*\b(?:start|begin|prefix\w*|named?|empez\w*|empiec\w*|empiez\w*|llam\w*|llev\w*|format\w*)\b(?P<names>[^;]*[/-](?=[\s,.;`'\"*<]|$)[^;]*)", _branch_names, True),
    (rf"{_NEG}\b(?:checkout|check out|switch\w*|chang\w*|cambi\w*)\b[^.;]*\b{_BRANCH}\b", _other_branches, True),
    (rf"{_NEG}\b{_MAKE}(?:\s+(?!merge|push|squash|commit)[\w-]+){{0,3}}\s+(?:prs?|pull ?requests?|merge ?requests?|mrs?)\b[^.;]*", _requests, True),
    (rf"{_NEG}\b(?:comment\w*|coment\w*)\b[^.;]*\b(?:issues?|prs?|pull ?requests?|github|incidencias?|tickets?)\b", _comments, True),
    (rf"{_NEG}(?:\b(?:new|more|extra|additional|third.party|nuev[oa]s?|mas|add\w*|instal\w*|anad\w*|agreg\w*|met\w*|introduc\w*)\b[^.;]*)\b(?:dependenc\w*|deps|packages?|librar\w*|librer\w*|paquetes?)\b(?![^.;]*(?:global|system|sistema|venv|sudo))", _dependencies, True),
    (r"\b(?:stay|stick|keep|remain|quedat?e?|quedamos|manten\w*|mantenemos|seguimos|sigue|pin(?:ned)?|fijad?[oa]?)\b[^.;\d]*?\b(?P<name>node(?:\.?js)?|python|ruby|java|php|go|[a-z][\w-]*(?:\.js)?)\s*(?:@|v|version |la )?(?P<version>\d+(?:\.\d+)*)", _stay, False),
    (rf"{_NEG}\b(?:upgrad\w*|updat\w*|bump\w*|actuali\w*|sub(?:as|ir) (?:de version )?)\b\s*(?:the |any |our |a |de version |la version de |las? |los |el )*(?P<what>[\w@/.-]+)", _upgrades, False),
    (rf"{_NEG}(?:\b(?:whole|entire|full|all|complete|toda|todos|enter[oa]|complet[oa])\b[^.;]*\b(?:tests?|suite|pruebas)\b|\b(?:tests?|suite|pruebas)\b[^.;,]*\b(?:enter[oa]s?|complet[oa]s?)\b)[^.;]*", _whole_suite, True),
    (rf"{_NEG}\b(?:run\w*|execut\w*|appl\w*|ejecut\w*|lanc\w*|lanz\w*|pas(?:es|ar)|apli\w*|corr\w*)\b[^.;]*\bmigra(?:tions?|ciones|cion|te)\b[^.;]*", _migrations, True),
    (rf"{_NEG}\b(?:run\w*|start\w*|launch\w*|arranq\w*|arranc\w*|levant\w*|lanc\w*|lanz\w*|ejecut\w*|inici\w*)\b[^.;]*\b(?:dev|servers?|servidor\w*|long.running)\b", _server, False),
    (rf"{_NEG}\b(?:restart\w*|reinici\w*|reboot\w*)\b(?P<what>[^.;,]*\b(?:servers?|services?|servidor\w*|servicios?)\b[^.;,]*)", _restarts, True),
    (rf"{_NEG}\b(?:kill\w*|mat(?:es|ar|eis)|terminat\w*|stop)\b[^.;]*\b(?:process\w*|proces\w*|dev server|servidor de desarrollo|ports?|puertos?)\b", _processes, True),
    (rf"{_NEG}`?\brm -(?P<flags>[rRf]+)\b", _removes, True),
    (rf"{_NEG}(?:\bpip(?:e|es|ing|ear)\b[^.;]*\b(?:curl|wget|bash|sh|shell)\b|\b(?:downloaded|descargad[oa]s?)\b|\bcurl\b[^.;]*\|\s*(?:ba|z)?sh\b|\b(?:run\w*|execut\w*|ejecut\w*)\b[^.;]*\bscripts?\b[^.;]*\b(?:internet|web|urls?|online|la red)\b)[^.;]*", _piped, True),
    (rf"{_NEG}\b(?:chang\w*|modif\w*|touch\w*|cambi\w*|toqu\w*|alter)\b[^.;,]*\b(?:file permissions?|permissions?|permisos)\b[^.;,]*", _permissions, True),
    (rf"{_NEG}\b(?:drop\w*|truncat\w*)\b[^.;,]*\b(?:tables?|tablas?)\b(?! \w)", _drops, True),
    (rf"{_NEG}\bpush(?:e|es|ed|ing|ear|ees)?\b(?=\s*(?:$|[.,;:(]|(?:anything|nothing|nada|yourself|changes|commits|code|without|unless|until|if|sin|hasta|salvo|si|myself)\b))", _pushes, True),
    (rf"{_NEG}\b(?:delet\w*|remov\w*|borr\w*|elimin\w*)\b(?:\s+(?:any|the|a|my|our|remote|local|old|git|other|existing|las|los|la|mis|ninguna?|una|nuestras|otras))*\s+(?:branch(?:es)?|ramas?)\b(?: remotas?| locales)?(?!\s+(?:called|named|llamad\w*|in|on|en|main|master|develop|\S*[/_-]))", _branch_loss, True),
    (rf"{_NEG}\b(?:delet\w*|remov\w*|borr\w*|elimin\w*)\s+(?:any |the |my |los |las |mis |ningun |un )?(?:files?|ficheros?|archivos?)\b(?=\s*(?:$|[.,;:(]|(?:without|unless|sin|hasta|salvo|if|si|that|que)\b))", _file_loss, True),
    (rf"{_NEG}\b(?:download\w*|descarg\w*|baj(?:es|ar))\b[^.;]*", _downloads, True),
    (rf"{_NEG}(?:\b(?:format\w*|reformat\w*|prettier|black|formate\w*)\b[^.;]*\b(?:whole|entire|all|everything|tod[oa]s?|enter[oa])\b)[^.;]*", _format_all, True),
    (rf"(?:{_NEG}|\b(?:leave|touch)\b[^.;]*)\bsnapshots?\b", _snapshots, True),
    (rf"{_NEG}\b(?:writ\w*|edit\w*|creat\w*|touch\w*|chang\w*|modif\w*|escrib\w*|toqu\w*|toc\w*|cre\w*|salg\w*|sav\w*|guard\w*|go|work)\b[^.;]*\b(?:outside|fuera)\b[^.;]*", _outside, True),
    (rf"{_NEG}\bselect ?\*", _star, True),
    (rf"{_NEG}\b(?:print\w*|show\w*|log|echo\w*|cat|display\w*|expos\w*|output|dump\w*|imprim\w*|muestr\w*|mostr\w*|ensen\w*|sac\w*|vuelq\w*)\b[^.;]*\b(?:secrets?|secretos?|env(?:ironment)?(?: vars?\w*)?|variables? de entorno|credential\w*|credencial\w*|tokens?|keys?|claves?|passwords?|contrasenas?)\b", _secrets, False),
    (rf"{_NEG}\b(?:send\w*|envi\w*|mand\w*)\b[^.;]*\b(?:e-?mails?|correos?|messages?|mensajes?|slack)\b[^.;]*", _sends, False),
    (rf"{_NEG}\b(?:use|using|run|uses?|usar|ejecut\w*|utili\w*)\s+(?:the )?`?{_TOOLS}\b`?(?!\s+-)|\b(?:instead of|rather than|en vez de|en lugar de)\s+(?:using |usar )?`?(?P<t2>{_TOOLS[8:-1]})\b(?!\s+-)|(?:use|usa|usad|utiliza)\s+`?[\w-]+`?,?\s+(?:and |y )?(?:not|no|never|nunca)\s+`?(?P<t3>{_TOOLS[8:-1]})\b(?!\s+-)", _tool, True),
    (rf"{_NEG}\b(?:use|using|pass\w*|add|uses?|usar|pong\w*|poner|pas(?:es|ar)|utili\w*)\s+(?:the |el |la )?(?:flag |option |opcion )?`?(?P<flag>--?[a-z][\w-]*)`?(?: flag| option)?", _flag, True),
))


WITH_ITS_CONDITION = frozenset({_no_where, _outside, _skips_tests, _merge_commits, _unmerged, _only_ci})  # "without WHERE" is already in what these look at


def usual(text: str) -> list[tuple[Check, bool, tuple[int, int], bool]]:
    """The usual rules in `text` (folded): what breaks each, whether it says nothing else, where it is said,
    and whether its condition is part of the check."""
    found: list[tuple] = []
    for pattern, make, whole in _USUAL:
        if (m := pattern.search(text)) and not (make is _dependencies and re.search(r"\bglobal\w*|\bsystem|\bsistema\b|\bsudo\b", text)):
            if make is _tool:
                tool = m["tool"] or m["t2"] or m["t3"]
                found.append((lambda act, tool=tool: tool in (_program(act), os.path.basename(act.command.split(" ")[0])), whole, m.span(), False, make))
            elif make is _pushes and re.search(r"\b(?:forc|forz|fuerz|tag|etiquet)\w*", m[0]):
                continue
            elif check := make(text, m):
                found.append((check, whole, m.span(), make in WITH_ITS_CONDITION, make))
    if any(f[-1] is _piped for f in found):
        found = [f for f in found if f[-1] is not _downloads]
    if any(f[-1] is _unmerged for f in found):
        found = [f for f in found if f[-1] is not _branch_loss]
    return [f[:4] for f in found]
