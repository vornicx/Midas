"""What a script would run: `npm run reset`, `make deploy`, `./clean.sh`, `git fp`.

A command line often says nothing about what it does. The answer is in a file of the project, so the
guard reads it. Only reads: nothing here runs, not even `make -n`, which can execute code.
"""
from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .branches import taken, taken_javascript, taken_python

MAX_SCRIPT_BYTES = 128 * 1024
_SHELLS = frozenset("bash sh zsh dash ksh source .".split())
_RUNTIMES = {"python": ".py", "python3": ".py", "py": ".py", "node": ".js", "bun": ".ts", "deno": ".ts", "ruby": ".rb",
             "perl": ".pl", "php": ".php", "tsx": ".ts", "ts-node": ".ts"}
_NODE_RUNNERS = frozenset("npm pnpm yarn bun".split())
_NODE_SHORTHANDS = frozenset("start stop test restart".split())
# Of the package managers themselves, not names of scripts.
_NODE_COMMANDS = frozenset(
    "add audit bin cache ci config create dedupe dlx exec info init install i link list ls login logout npm outdated pack "
    "patch prune publish rebuild remove rm run set store uninstall unlink unpublish up update upgrade version view why x".split())
_CONTROL = re.compile(r"^\s*(?:if|case|while|until|select|function)\b|^\s*[\w-]+\s*\(\)|\|\||\bexit\b|\bread\b|\$[1-9@*]", re.MULTILINE)
_BLOCK = re.compile(r"^[ \t]*if\b(?:(?!^[ \t]*if\b).)*?^[ \t]*fi\b|^[ \t]*case\b.*?^[ \t]*esac\b", re.DOTALL | re.MULTILINE)


_HARMLESS = re.compile(r"\s*\|\|\s*(?:true|:)(?=\s*(?:$|[;&#]))", re.MULTILINE)  # `cp -n a b || true` decides nothing


def always(body: str) -> str:
    """The part of a shell script that runs whatever its conditions say, or "" when that cannot be told."""
    rest, blocks = _HARMLESS.sub("", body), []
    for _ in range(6):
        blocks += _BLOCK.findall(rest)
        if (shorter := _BLOCK.sub("", rest)) == rest:
            break
        rest = shorter
    return "" if any(re.search(r"\b(?:exit|return|exec)\b", b) for b in blocks) or _CONTROL.search(rest) else rest


@dataclass(frozen=True)
class Script:
    name: str  # as a person would call it: "npm run reset"
    body: str
    language: str = "sh"  # or the runtime that reads it
    folder: str = ""  # where its commands run
    certain: bool = True  # False when a condition or an argument decides what runs
    contained: bool = False  # it runs in a container: the files it deletes are not these
    about: str = ""  # the name of the step, which says what it is for: "deploy"


def read_text(path: Path) -> str:
    try:
        if not path.is_file() or path.stat().st_size > MAX_SCRIPT_BYTES:
            return ""
        data = path.read_bytes()
    except OSError:
        return ""
    return "" if b"\0" in data[:1024] else data.decode("utf-8", "replace").replace("\r\n", "\n")


def _upwards(folder: Path, *names: str) -> Path | None:
    for parent in (folder, *folder.parents):
        for name in names:
            if (parent / name).is_file():
                return parent / name
        if (parent / ".git").exists():
            break
    return None


def _option(args: list[str], *names: str) -> str:
    """The value of `-C dir`, `--prefix dir` or `--prefix=dir`."""
    for i, arg in enumerate(args):
        if arg in names and i + 1 < len(args):
            return args[i + 1]
        for name in names:
            if name.startswith("--") and arg.startswith(name + "="):
                return arg.split("=", 1)[1]
    return ""


def _words(args: list[str], valued: tuple[str, ...] = ()) -> list[str]:
    """Arguments that are not options, nor values of `valued` options."""
    out, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg == "--":
            break
        elif arg.startswith("-"):
            skip = arg in valued
        else:
            out.append(arg)
    return out


# What a package manager runs around its own commands, without being asked.
_LIFECYCLE = {"install": ("preinstall", "install", "postinstall", "prepare"), "version": ("preversion", "version", "postversion"),
              "publish": ("prepublishOnly", "prepack", "prepare", "publish", "postpublish"), "pack": ("prepack", "prepare", "postpack")}
_LIFECYCLE |= dict.fromkeys(("ci", "i", "clean-install"), _LIFECYCLE["install"])


def _node(program: str, args: list[str], folder: Path) -> list[Script]:
    words = _words(args, ("--prefix", "-C", "--dir", "--cwd", "-w", "--workspace", "--filter", "-F"))
    if not words and program == "yarn":
        words = ["install"]
    if not words:
        return []
    steps: tuple[str, ...] = ()
    if words[0] in _LIFECYCLE and (words[0] in ("version", "publish", "pack") or len(words) == 1) and "--ignore-scripts" not in args:
        name, steps = words[0], _LIFECYCLE[words[0]]
    elif words[0] in ("run", "run-script"):
        name = words[1] if len(words) > 1 else ""
    elif words[0] in _NODE_SHORTHANDS or program != "npm" and words[0] not in _NODE_COMMANDS:
        name = words[0]
    else:
        name = ""
    manifest = _upwards(folder / _option(args, "--prefix", "-C", "--dir", "--cwd"), "package.json")
    if not name or not manifest:
        return []
    try:
        scripts = json.loads(read_text(manifest) or "{}").get("scripts")
    except (ValueError, AttributeError):
        return []
    if not isinstance(scripts, dict):
        return []
    extra = " ".join(map(shlex.quote, args[args.index("--") + 1:])) if "--" in args else ""
    found = []
    for step in steps or (f"pre{name}", name, f"post{name}"):
        if isinstance(scripts.get(step), str):
            body = scripts[step] + (f" {extra}" if step == name and extra else "")
            found.append(Script(f"{program} {name}" if steps else f"{program} run {name}", body, folder=str(manifest.parent), about=step))
    return found


_RULE = re.compile(r"^([^\s:#=][^:#=]*?)\s*::?(?!=)\s*([^#\n]*)")
_VARIABLE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)\s*(?:\?|:|::)?=\s*(.*?)\s*$")


def _recipes(text: str) -> tuple[dict[str, tuple[list[str], str]], str]:
    """{target: (dependencies, recipe)} and the default target, from a Makefile or a justfile."""
    variables: dict[str, str] = {}
    targets: dict[str, tuple[list[str], list[str]]] = {}
    current: list[str] = []
    default = ""
    for line in text.replace("\\\n", " ").split("\n"):
        if line[:1] in ("\t", " ") and current and line.strip():
            for name in current:
                targets[name][1].append(line.strip().lstrip("@-+"))
        elif line.strip() and not line.lstrip().startswith("#"):
            current = []
            if (rule := _RULE.match(line)) and not line.lstrip().startswith("."):
                needs, _, inline = rule[2].partition(";")
                for name in rule[1].split()[:1] if rule[1].split()[1:2] and "=" in rule[1] else rule[1].split():
                    default = default or name
                    targets.setdefault(name, ([], []))[0].extend(needs.replace("|", " ").split())
                    if inline.strip():
                        targets[name][1].append(inline.strip())
                    current.append(name)
            elif variable := _VARIABLE.match(line):
                variables[variable[1]] = variable[2]

    def fill(line: str) -> str:
        for _ in range(4):
            line, changed = re.subn(r"\$[({](\w+)[)}]|\{\{\s*(\w+)\s*\}\}",
                                    lambda m: variables.get(m[1] or m[2], m[0]), line)
            if not changed:
                break
        return line.replace("$$", "$")

    return {name: (needs, "\n".join(map(fill, body))) for name, (needs, body) in targets.items()}, default


def _make(program: str, args: list[str], folder: Path) -> list[Script]:
    folder = folder / _option(args, "-C", "--directory", "--working-directory", "-d")
    named = _option(args, "-f", "--file", "--makefile", "--justfile")
    path = folder / named if named else _upwards(folder, "justfile", "Justfile", ".justfile") if program == "just" else next(
        (folder / n for n in ("GNUmakefile", "makefile", "Makefile") if (folder / n).is_file()), None)
    if "-n" in args or "--dry-run" in args or path is None:
        return []
    text = read_text(path)
    loads = re.findall(r"^\s*-?include\s+([\w./-]*\.env[\w.-]*)\s*$|^set dotenv-(?:filename|path)\s*:=\s*['\"]([\w./-]+)", text, re.MULTILINE)
    for name in re.findall(r"^\s*-?include\s+([\w./-]+)\s*$", text, re.MULTILINE)[:5]:
        text = f"{read_text(path.parent / name)}\n{text}"
    recipes, default = _recipes(text)
    wanted = [w for w in _words(args, ("-C", "-f", "-j", "--directory", "--file", "-d", "--justfile")) if "=" not in w and w in recipes]
    seen: list[str] = []

    def collect(target: str) -> None:
        if target in recipes and target not in seen:
            seen.append(target)
            for need in recipes[target][0]:
                collect(need)

    for target in wanted or [default]:
        collect(target)
    name = " ".join([program, *wanted])
    first = "".join(f". {a or b}\n" for a, b in loads)  # its variables are the recipe's
    return [Script(name, first + recipes[t][1], folder=str(path.parent), about=t) for t in seen if recipes[t][1]]


def _file(program: str, args: list[str], folder: Path) -> list[Script]:
    runtime = _RUNTIMES.get(program)
    if program in _SHELLS or runtime:
        if any(a in ("-c", "-e", "-m", "--eval") or program in _SHELLS and re.fullmatch(r"-[a-z]*c", a) for a in args):
            return []
        words = [w for w in _words(args) if w != "run"]
        name = words[0] if words else ""
    elif "/" in program or program.endswith((".sh", ".bash", ".py")):
        name, words = program, [program, *_words(args)]
    else:
        return []
    if not name:
        return []
    body = read_text(folder / os.path.expanduser(name))
    if os.path.basename(name) == "manage.py" and words[1:]:  # a command of the project's own
        own = next(iter(sorted((folder / name).parent.glob(f"*/management/commands/{re.sub(r'[^A-Za-z0-9_]', '', words[1])}.py"))), None)
        if own is None:
            return []
        body, args, name = read_text(own), args[args.index(words[1]) + 1:], str(own.relative_to(folder)) if own.is_relative_to(folder) else str(own)
    if not body:
        return []
    first = body.split("\n", 1)[0]
    language = next((r for r in ("python", "node", "ruby", "perl", "php", "deno", "bun")
                     if first.startswith("#!") and r in first), "")
    if not language:
        language = program if runtime else "python" if name.endswith(".py") else "sh"
    if language == "sh" and first.startswith("#!") and "sh" not in first:
        return []
    if first.startswith("#!"):
        body = body[len(first):]
    if language == "sh":
        given = args[args.index(name) + 1:] if name in args else args  # what the script gets as "$@" and "$1"
        body = taken(body, given)
        whole = " ".join(map(shlex.quote, given))
        body = re.sub(r"\"\$[@*]\"|\$[@*]|\"?\$\{[@*]\}\"?", lambda _m: whole, body)
        body = re.sub(r"\$([1-9])|\$\{([1-9])\}", lambda m: given[int(m[1] or m[2]) - 1] if int(m[1] or m[2]) <= len(given) else m[0], body)
        body = re.sub(r"\$\{([1-9]):?-([^}$`]*)\}", lambda m: given[int(m[1]) - 1] if int(m[1]) <= len(given) else m[2], body)
        body = _whereabouts(body, (folder / os.path.expanduser(name)).resolve().parent, folder)
    given = args[args.index(name) + 1:] if name in args else args
    if language in ("python", "python3", "py"):
        body = taken_python(body, given)
    elif language in ("node", "bun", "deno", "tsx", "ts-node"):
        body = taken_javascript(body, given)
    # "--dry-run" is the script's own promise, if it knows the word.
    if any(a in ("--dry-run", "--dryrun", "--dry") for a in args) and re.search(r"dry", body, re.IGNORECASE):
        body = ""
    return [Script(name.removeprefix("./"), body, language, str(folder), not _CONTROL.search(_HARMLESS.sub("", body)))]


def _whereabouts(body: str, home: Path, folder: Path) -> str:
    """`cd "$(dirname "$0")/.."`, the way most scripts start, with the folder it stands for."""
    itself = r"""["']?\$(?:0|\{0\}|BASH_SOURCE|\{BASH_SOURCE(?:\[0\])?(?::-\$0)?\})["']?"""
    quote = str(home).replace("\\", "/")
    body = re.sub(rf"\$\(\s*dirname\s+(?:--\s+)?{itself}\s*\)|\$\{{(?:0|BASH_SOURCE(?:\[0\])?)%/\*\}}", lambda m: quote, body)
    body = re.sub(r"""\$\(\s*cd\s+(?:--\s+)?["']?([^"'$()]+?)["']?\s*(?:&&|;)\s*pwd(?:\s+-P)?\s*\)""", r"\1", body)
    return re.sub(r"\$\(\s*git rev-parse --show-toplevel\s*\)", lambda m: str(_root(folder)).replace("\\", "/"), body)


def _root(folder: Path) -> Path:
    return next((p for p in (folder, *folder.parents) if (p / ".git").exists()), folder)


def _alias(args: list[str], folder: Path, git: Callable[..., str]) -> list[Script]:
    words = _words(args, ("-C", "-c", "--git-dir", "--work-tree"))
    if not words or not re.fullmatch(r"[\w-]+", words[0]):
        return []
    where = folder / _option(args[: args.index(words[0])], "-C")
    alias = git(str(where), "config", "--get", f"alias.{words[0]}")
    if not alias:
        return []
    rest = " ".join(map(shlex.quote, args[args.index(words[0]) + 1:]))
    body = f"{alias[1:]} {rest}" if alias.startswith("!") else f"git {alias} {rest}"
    return [Script(f"git {words[0]}", body, folder=str(where))]


# Git's own commands cannot be aliased, and asking costs a process.
_GIT_COMMANDS = frozenset(
    "add am apply archive bisect blame branch bundle cat-file checkout cherry-pick clean clone commit config describe diff "
    "fetch filter-branch for-each-ref format-patch fsck gc grep hash-object init log ls-files ls-remote ls-tree merge merge-base mv "
    "notes prune pull push range-diff rebase reflog remote replace reset restore rev-list rev-parse revert rm shortlog show "
    "show-ref stash status submodule switch symbolic-ref tag update-index update-ref version whatchanged worktree".split())


_RUNS_WITH = {("bundle", "exec"), ("poetry", "run"), ("pipenv", "run"), ("pdm", "run"), ("hatch", "run"), ("pnpm", "exec"), ("yarn", "exec")}
# What each fastlane action publishes, as the command that does the same.
_LANE_ACTIONS = {"upload_to_testflight": "pilot", "testflight": "pilot", "pilot": "pilot", "upload_to_app_store": "deliver", "appstore": "deliver",
                 "deliver": "deliver", "upload_to_play_store": "supply", "supply": "supply"}


def _lane(args: list[str], folder: Path) -> list[Script]:
    path = _upwards(folder, "fastlane/Fastfile", "Fastfile")
    lanes = dict(re.findall(r"^\s*(?:private_)?lane\s+:(\w+)\s+do\b(.*?)(?=^\s*(?:private_)?lane\s+:|\Z)", read_text(path) if path else "",
                            re.DOTALL | re.MULTILINE))
    name = next((w for w in _words(args) if w in lanes), "")
    seen: list[str] = []

    def steps(lane: str) -> list[str]:
        seen.append(lane)
        found = []
        for word in re.findall(r"^\s*(\w+)", lanes[lane], re.MULTILINE):
            found += [f"fastlane {_LANE_ACTIONS[word]}"] if word in _LANE_ACTIONS else steps(word) if word in lanes and word not in seen else []
        return found

    return [Script(f"fastlane {name}", "\n".join(steps(name)), folder=str(folder))] if name else []


_HOOKS = {"commit": ("pre-commit", "commit-msg", "post-commit"), "push": ("pre-push",), "merge": ("post-merge",), "pull": ("post-merge",),
          "checkout": ("post-checkout",), "switch": ("post-checkout",), "rebase": ("pre-rebase", "post-rewrite")}


def hooks_of(argv: list[str], folder: str, git: Callable[..., str]) -> list[Script]:
    """What git itself runs around a command: a post-commit hook that pushes."""
    words = _words(argv[1:], ("-C", "-c", "--git-dir", "--work-tree"))
    if os.path.basename(argv[0]) != "git" or not words or words[0] not in _HOOKS or not folder or not os.path.isdir(folder):
        return []
    root = _root(Path(folder))
    own = git(str(root), "config", "--get", "core.hooksPath")
    where = [root / os.path.expanduser(own)] if own else [root / ".git" / "hooks"]
    found = []
    for name in _HOOKS[words[0]]:
        if name in ("pre-commit", "commit-msg", "pre-push") and {"--no-verify", "-n"} & set(argv):
            continue
        for place in where:
            body = read_text(place / name)
            first = body.split("\n", 1)[0]
            if body and (not first.startswith("#!") or "sh" in first):
                found.append(Script(f"the {name} hook", body, folder=str(root)))
    return found


# These load an environment, then run what follows.
_LOADERS = frozenset("dotenv dotenvx env-cmd cross-env cross-env-shell doppler infisical chamber direnv".split())


def scripts_of(argv: list[str], folder: str, git: Callable[..., str]) -> list[Script]:
    """The scripts of this project that `argv` runs, or [] when it is not one of theirs."""
    if not argv or not folder or not os.path.isdir(folder):
        return []
    program, args, here = argv[0], argv[1:], Path(folder)
    base = os.path.basename(program)
    try:
        if base in _LOADERS or base in ("npx", "pnpx", "bunx") and args[:1] and args[0] in _LOADERS:
            rest = args[args.index("--") + 1:] if "--" in args else [
                w for w in _words(args, ("-e", "-f", "-v", "-c", "--file", "--env-file")) if "=" not in w and w not in ("run", *_LOADERS)]
            return scripts_of(rest, folder, git)
        if base in _NODE_RUNNERS and (found := _node(base, args, here)):
            return found
        if args[1:] and (base, args[0]) in _RUNS_WITH:
            return scripts_of(args[1:], folder, git)
        if base == "npx" and args[1:] and args[0] in ("tsx", "ts-node"):
            return _file(args[0], args[1:], here)
        if base == "fastlane":
            return _lane(args, here)
        if base in ("make", "gmake", "just"):
            return _make(base, args, here)
        if base == "git":
            words = _words(args, ("-C", "-c", "--git-dir", "--work-tree"))
            return _alias(args, here, git) if words and words[0] not in _GIT_COMMANDS else []
        if base == "uv" and args[:1] == ["run"]:
            words = _words(args[1:], ("--with", "--python", "-p", "--project"))
            return scripts_of([*(["python"] if words[:1] and words[0].endswith(".py") else []), *words], folder, git)
        return _file(program, args, here)
    except (OSError, ValueError):
        return []
