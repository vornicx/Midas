"""What a destructive command would really lose, here and now.

`git reset --hard` on a clean tree loses nothing, and on a dirty one it loses exactly the files git
lists. Looking first spares a question in the one case and gives it substance in the other. It also
says which files are worth a copy before they go (see `midas.undo`). Everything here only reads.
"""
from __future__ import annotations

import filecmp
import glob
import os
import re
import shlex
import tarfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from .project_scope import find_files
from .scripts import read_text
from .shellact import _IN_PLACE, Act, _flags, _operands, _regenerable

Git = Callable[..., "str | None"]  # see `project_scope.ask_git`
MAX_FILES = 2000
_REMOVERS = frozenset("rm rmdir unlink shred del rd remove-item".split())


@dataclass(frozen=True)
class Stakes:
    lost: bool | None = None  # False: nothing that cannot be had back. None: could not tell
    detail: str = ""  # "3 files git cannot give back: .env, notes.md and data.csv"
    files: tuple[str, ...] = ()  # what would be gone
    refs: tuple[tuple[str, str, str], ...] = ()  # (kind, name, commit) in the repository at `folder`
    folder: str = ""


class _Unsure(Exception):
    """Git could not say. That is not the same as nothing to lose."""


# What compilers, linters and test runs leave around. Only when git is told to ignore it.
_LEFTOVER = re.compile(r"\.(?:log|o|obj|a|so|dylib|dll|exe|class|jar|map|d|tsbuildinfo|pid|swp|aux|toc|out|lcov|prof(?:raw|data)?|gcda|gcno|cache|pdb|ilk|whl)$|"
                       r"(?:^|/)(?:compile_commands\.json|\.ds_store|thumbs\.db|tags|coverage\.\w+|junit[\w-]*\.xml|cmakecache\.txt|stats\.json)$|\.min\.\w+$", re.IGNORECASE)


_SCRATCH = re.compile(r"(?:^|[/_.-])(?:tmp|temp|scratch|cache|build|dist|out|output|generated)(?:[_.-][\w.-]*)?/", re.IGNORECASE)


_AMBIGUOUS = frozenset("build out target env dist".split())


def _made(path: str, ignored: bool, picky: bool = False) -> bool:
    """Whether a tool would make this file again. A log is one unless it is kept in sight of git. `picky`: this
    project tells git what is generated, so a "build" it does not mention holds something else."""
    parts = Path(path).parts
    if picky and not ignored and any(p.lower() in _AMBIGUOUS for p in parts) and not any(_regenerable(p) and p.lower() not in _AMBIGUOUS for p in parts):
        return False
    if ignored and parts and (parts[0].lower() in ("library", "logs", "obj", "intermediate", "deriveddatacache", ".godot", ".import", "log", "public_html", "public", "_site", "site", "www")):
        return True
    if path.lower().endswith(".log") and not ignored:
        return any(_regenerable(p) for p in Path(path).parts[:-1])
    return _regenerable(path) or ignored and bool(_LEFTOVER.search(path) or _SCRATCH.search(path))


def _said(answer: str | None) -> str:
    if answer is None:
        raise _Unsure
    return answer


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _sample(paths: list[str], root: str) -> str:
    def short(path: str) -> str:
        try:
            inside = os.path.relpath(path, root)
        except ValueError:  # another drive
            return path
        return path if inside.startswith("..") else inside.replace(os.sep, "/")

    shown = [short(p) for p in paths[:3]]
    return ", ".join(shown) + ("…" if len(paths) > 3 else "")


def _split(output: str) -> list[str]:
    return [p for p in output.split("\0") if p]


def _walk(path: Path) -> list[str]:
    """Files under `path` that a tool would not simply make again. Stops at MAX_FILES + 1."""
    if path.is_symlink() or path.is_file():
        return [str(path)]
    found: list[str] = []
    for folder, folders, files in os.walk(path):
        folders[:] = [d for d in folders if not _regenerable(d)]
        found += [os.path.join(folder, f) for f in files if not _regenerable(f)]
        if len(found) > MAX_FILES:
            break
    return found[: MAX_FILES + 1]


def _unpushed(folder: str, git: Git) -> int | None:
    """Commits (stashes too) that exist only in this clone, or None when it has no remote."""
    if not _said(git(folder, "remote")):
        return None
    stashes = len(_said(git(folder, "stash", "list")).splitlines())
    return int(_said(git(folder, "rev-list", "--count", "HEAD", "--branches", "--not", "--remotes"))) + stashes


def _targets(top: str) -> list[str]:
    """The files this project's Makefile says how to make."""
    text = next((t for n in ("Makefile", "makefile", "GNUmakefile") if (t := read_text(Path(top, n)))), "")
    return [t.rstrip("/") for line in re.findall(r"^([\w./ -]+?)\s*:(?![:=])", text, re.MULTILINE) for t in line.split() if "/" in t and not t.startswith((".", "/"))]


def _not_in_git(path: Path, git: Git) -> list[str]:
    """Files under `path` whose present content no commit has."""
    where = str(path if path.is_dir() and not path.is_symlink() else path.parent)
    top = git(where, "rev-parse", "--show-toplevel")
    if not top:
        return _walk(path)
    listed = _said(git(where, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching", "--no-renames",
                       "--", str(path)))
    found: list[str] = []
    rules = Path(top, ".gitignore")
    picky = rules.is_file() and any(_regenerable(line.strip().strip("/")) for line in rules.read_text("utf-8", "replace").splitlines() if line.strip())
    makes = _targets(top)
    for entry in _split(listed):
        if entry[:2].strip() == "D":
            continue  # already gone
        full = Path(top) / entry[3:]
        if not _made(entry[3:], entry[:2] == "!!", picky):
            inside = _walk(full) if full.is_dir() else [str(full)]
            # `make` builds again what it has a target for.
            found += [f for f in inside if not any(os.path.relpath(f, top).replace(os.sep, "/") == t for t in makes)] if entry[:2] == "!!" and makes else inside
        if len(found) > MAX_FILES:
            break
    return found


def _removal(paths: list[str], folder: str, git: Git) -> Stakes:
    here = Path(folder)
    if not paths:
        return Stakes()  # they come from somewhere else, such as a pipe
    found: list[str] = []
    clones: list[str] = []
    for name in paths:
        if "$" in name:
            return Stakes()
        outside = name.startswith(("~", "/")) and not os.path.expanduser(name).startswith(folder)
        matches = glob.glob(str(here / os.path.expanduser(name)), include_hidden=False) if re.search(r"[*?\[]", name) \
            else [str(here / os.path.expanduser(name))]
        if not matches and outside:
            return Stakes()
        for match in matches:
            path = Path(match)
            if _regenerable(match) and not match.endswith(".log") and not (
                    path.name.lower() in _AMBIGUOUS and not path.is_symlink() and git(folder, "rev-parse", "--show-toplevel")):
                continue
            if not os.path.lexists(path):
                return Stakes()  # maybe the same line creates it, maybe from something that matters
            if (path / ".git").exists():
                only_here = _unpushed(str(path), git)
                if only_here is None or only_here:
                    clones.append(f"{os.path.basename(match)}, a repository " + (
                        "with no remote" if only_here is None else f"with {_count(only_here, 'commit')} not pushed"))
            elif (git(folder, "rev-parse", "--show-toplevel") or "").startswith(str(path) + os.sep):
                clones.append(f"{os.path.basename(match)}, which holds this repository")
            found += _not_in_git(path, git)
    return _files(found, folder, clones)


def _files(found: list[str], folder: str, clones: list[str] | None = None, noun: str = "") -> Stakes:
    found = list(dict.fromkeys(found))
    if not found and not clones:
        return Stakes(False)
    many = f"more than {MAX_FILES:,} files" if len(found) > MAX_FILES else _count(len(found), "file")
    detail = [*(clones or []), *([f"{many} {noun or 'git cannot give back'}: {_sample(found, folder)}"] if found else [])]
    # A list cut short is no use for a copy.
    return Stakes(True, "; ".join(detail), tuple(found) if len(found) <= MAX_FILES else (), folder=folder)


def _overwriting(program: str, args: list[str], folder: str, git: Git) -> Stakes | None:
    """`cp .env.example .env`: what was in `.env`."""
    names = _operands([a for a in args if a != "--by-hand"])
    if _flags(args) & {"-n", "--no-clobber", "-i", "--interactive", "-b", "--backup", "-t"} or any(re.search(r"[$*?\[{]", n) for n in names) \
            or not names or program != "overwrite" and len(names) < 2:
        return None
    paths = [Path(folder, os.path.expanduser(n)) for n in names]
    *sources, target = paths
    targets = [(None, target)] if program == "overwrite" else [(s, target / s.name if target.is_dir() else target) for s in sources]
    found = [str(there) for source, there in targets if there.is_file() and not there.is_symlink() and there.stat().st_size
             and not _regenerable(str(there)) and not (source and source.is_file() and filecmp.cmp(source, there, shallow=False))]
    return _files([p for name in found for p in _not_in_git(Path(name), git)], folder)


def _in_place(program: str, args: list[str], folder: str, git: Git) -> Stakes | None:
    """Files that a tool rewrites where they are: photos shrunk, an archive unpacked on top of them."""
    names = [n for n in _operands(args) if n != "nbconvert"]
    if any("$" in n for n in names):
        return None
    if program in ("unzip", "tar"):
        if program == "unzip" and "-o" not in args or program == "tar" and not (args and re.match(r"-?-?(?:extract|[a-z]*x)", args[0])) \
                or {"-k", "--keep-old-files", "--skip-old-files", "-n", "-l"} & set(args):
            return None
        option = "-d" if program == "unzip" else "-C"
        base = Path(folder, args[args.index(option) + 1] if option in args[:-1] else ".")
        archive = next((n for n in names if re.search(r"\.(?:zip|jar|tar|tgz|tbz2?|txz|tar\.\w+)$", n)), "")
        path = Path(folder, os.path.expanduser(archive))
        if not archive or not path.is_file() or path.stat().st_size > 50_000_000:
            return None
        try:
            if program == "unzip":
                with zipfile.ZipFile(path) as opened:
                    inside = opened.namelist()
            else:
                with tarfile.open(path) as opened:
                    inside = opened.getnames()
        except (OSError, zipfile.BadZipFile, tarfile.TarError, EOFError):  # it may replace anything there with changes
            top = git(str(base), "rev-parse", "--show-toplevel")
            changed = _split(_said(git(str(base), "diff", "--name-only", "--no-renames", "-z", "HEAD"))) if top else []
            return _files([p for n in changed if os.path.lexists(p := os.path.join(top, n))], folder)
        targets = [base / n for n in inside[:MAX_FILES]]
    elif program in ("ffmpeg", "convert", "magick"):
        if program == "ffmpeg" and "-y" not in args or not names:
            return None
        targets = [Path(folder, names[-1])]
    elif program in _IN_PLACE and _IN_PLACE[program](args):
        targets = [Path(m) for n in names for m in glob.glob(str(Path(folder, os.path.expanduser(n))))]
        targets = [f for t in targets for f in (t.rglob("*") if t.is_dir() else [t])]
    else:
        return None
    if not targets and any(n.startswith(("~", "/")) for n in names):
        return None
    found = [str(t) for t in targets if t.is_file() and t.stat().st_size]
    if len(found) > 200:
        kept = set(_not_in_git(Path(folder), git))
        return _files([f for f in found if f in kept], folder)
    return _files([p for name in found for p in _not_in_git(Path(name), git)], folder)


def _find(args: list[str], folder: str, git: Git) -> Stakes:
    if "-exec" in args and "-delete" not in args:  # find … -exec rm -rf {} +
        at = args.index("-exec")
        action = args[at + 1:]
        if action[:1] != ["rm"] or "{}" not in action or action[-1] not in (";", "+") or "-exec" in action or any("$" in a for a in args):
            return Stakes()
        paths, complete = find_files(args[:at], folder)
        if not complete or len(paths) > 200:
            return Stakes()
        return _removal([glob.escape(p) if re.search(r"[*?\[]", p) else p for p in paths], folder, git) if paths else Stakes(False)
    if "-delete" not in args or any(a.startswith(("-exec", "-ok", "-fprint", "-fls")) for a in args) or any("$" in a for a in args):
        return Stakes()
    listed, complete = find_files([*(a for a in args if a not in ("-delete", "-print", "-ls")), "-type", "f"], folder)
    if not complete:
        return Stakes()
    paths = [os.path.normpath(os.path.join(folder, p)) for p in listed if not _regenerable(p) or p.endswith(".log")]
    if len(paths) > MAX_FILES or not git(folder, "rev-parse", "--show-toplevel"):
        paths = [p for p in paths if not _regenerable(p)]
        return _files(paths, folder)
    kept = set(_not_in_git(Path(folder), git))
    return _files([p for p in paths if p in kept or not p.startswith(folder + os.sep)], folder)


def _git_loss(args: list[str], folder: str, git: Git, after: bool) -> Stakes | None:
    while args and args[0].startswith("-"):
        if args[0] == "-C" and args[1:]:
            folder = os.path.join(folder, args[1])
        args = args[2 if args[0] in ("-C", "-c", "--git-dir", "--work-tree") else 1:]
    top = git(folder, "rev-parse", "--show-toplevel")
    if not args or not top:
        return None
    verb, rest = args[0], args[1:]
    flags, operands = _flags(rest), _operands(rest)

    def changed(*paths: str) -> list[str]:
        listed = _split(_said(git(folder, "diff", "--name-only", "--no-renames", "-z", "HEAD", "--", *paths)))
        return [p for p in (os.path.join(top, n) for n in listed) if os.path.lexists(p)]

    if verb == "reset" and "--hard" in flags:
        files = changed()
        target = operands[0] if operands else "HEAD"
        # A commit that another branch or a tag holds is not lost.
        own = _said(git(folder, "rev-parse", "--abbrev-ref", "HEAD"))
        gone = int(_said(git(folder, "rev-list", "--count", f"{target}..HEAD", "--not", "--remotes", "--tags", f"--exclude={own}", "--branches"))) \
            if target != "HEAD" else 0
        stakes = _files(files, folder, [f"{_count(gone, 'commit')} not pushed anywhere"] if gone else [], "with uncommitted changes")
        refs = (("commit", target, _said(git(folder, "rev-parse", "HEAD"))),) if gone else ()
        return Stakes(stakes.lost, stakes.detail, stakes.files, refs, top)
    if verb in ("checkout", "switch") and flags & {"-f", "--force", "--discard-changes"}:
        return _files(changed(), top, noun="with uncommitted changes")
    if verb == "checkout" and ("--" in rest or operands[-1:] == ["."]) or verb == "restore" and (
            not flags & {"--staged", "-S"} or flags & {"--worktree", "-W"}):
        paths = rest[rest.index("--") + 1:] if "--" in rest else operands[-1:] if verb == "checkout" else operands
        return _files(changed(*paths), top, noun="with uncommitted changes")
    if verb == "worktree" and operands[:1] == ["remove"] and operands[1:]:
        tree = Path(folder, operands[1])
        return _files(_not_in_git(tree, git), folder) if tree.is_dir() else Stakes()
    if verb == "clean" and flags & {"-f", "--force"} and not flags & {"-n", "--dry-run"}:
        found = [] if "-X" in flags else _split(_said(
            git(folder, "ls-files", "--others", "--exclude-standard", "-z", "--", *operands)))
        if flags & {"-x", "-X"}:
            # Ignored and inside "dist" or "coverage": made by a tool, whatever the file is called.
            found += [p for p in _split(_said(git(folder, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", *operands)))
                      if not any(_regenerable(part) for part in p.split("/")[:-1])]
        return _files([os.path.join(folder, p) for p in found if not _regenerable(p)], top, noun="git does not track")
    if verb in ("merge", "rebase", "cherry-pick", "revert", "am") and "--abort" in flags:  # conflicts somebody already solved
        pending = _split(_said(git(folder, "diff", "--name-only", "--diff-filter=U", "-z")))
        told = read_text(Path(folder, git(folder, "rev-parse", "--git-path", "MERGE_MSG") or "MERGE_MSG"))
        met = [n.strip() for n in re.findall(r"^#?\t(.+)$", told.split("Conflicts:", 1)[1], re.MULTILINE)] if "Conflicts:" in told else []
        solved = [os.path.join(top, p) for p in dict.fromkeys([*pending, *met]) if (p not in pending or not re.search(r"^<{7} ", read_text(Path(top, p)), re.MULTILINE)) and os.path.lexists(os.path.join(top, p))]
        return _files(solved, top, noun="whose conflicts are already solved")
    if verb == "branch" and "-D" in flags and not flags & {"-r", "--remotes"}:
        refs, commits = [], 0
        for name in operands:
            if commit := git(folder, "rev-parse", "--verify", "-q", f"refs/heads/{name}"):
                refs.append(("branch", name, commit))
                # After "git checkout main &&", HEAD will be another branch than now.
                commits += int(_said(git(folder, "rev-list", "--count", commit, "--not", "--remotes", *([] if after else ["HEAD"]))))
        if not refs:
            return None
        return Stakes(bool(commits), f"{_count(commits, 'commit')} not pushed or merged" if commits else "", (), tuple(refs), top)
    if verb == "stash" and operands[:1] in (["drop"], ["clear"]):
        stashes = [line.split(" ", 2) for line in _said(git(folder, "stash", "list", "--format=%gd %H %gs")).splitlines()]
        if operands[:1] == ["drop"]:
            wanted = f"stash@{{{operands[1]}}}" if operands[1:] and operands[1].isdigit() else (operands[1:] or ["stash@{0}"])[0]
            stashes = [s for s in stashes if s[0] == wanted]
        return Stakes(bool(stashes), "; ".join(s[2] for s in stashes[:3]),
                      (), tuple(("stash", s[2], s[1]) for s in stashes), top)
    if verb == "push" and (flags & {"-f", "--force", "--force-with-lease"} or any(o.startswith("+") for o in operands)):
        remote = operands[0] if operands else "origin"
        branch = (operands[1:] or [_said(git(folder, "rev-parse", "--abbrev-ref", "HEAD"))])[0].lstrip("+")
        local, _, there = branch.partition(":")
        gone = git(folder, "rev-list", "--count", f"{local}..{remote}/{there or local}")
        return Stakes(None, f"{_count(int(gone), 'commit')} of {remote}/{there or local} would go" if gone not in (None, "0") else "")
    return None


def stakes_of(act: Act, git: Git) -> Stakes | None:
    """What `act` would lose, or None when this module knows nothing about it."""
    found = _stakes_of(act, git)
    if act.saved and found and found.lost and not found.refs and re.search(r"\bgit\b.*\b(?:reset|checkout|restore|switch)\b", act.command):
        return Stakes(False)  # "git stash && git reset --hard"
    # "git stash && git stash drop": there is nothing to lose yet.
    by_then = act.after and found and found.lost is False and not re.search(r"\bbranch\b", act.command)
    return replace(found, lost=None) if found and by_then else found


def _stakes_of(act: Act, git: Git) -> Stakes | None:
    folder = os.path.expanduser(act.folder)
    if not act.command or "$" in folder or not os.path.isdir(folder):
        return None
    try:
        argv = shlex.split(act.command)
        program = os.path.basename(argv[0]).lower()
        if program in _REMOVERS:
            return _removal(_operands(argv[1:]), folder, git)
        if program == "truncate":
            sizes = [a for a in argv[1:] if not re.fullmatch(r"-s\S*|--size\S*|0|-c", a)]
            return _overwriting("overwrite", sizes, folder, git)
        if program in ("cp", "mv", "overwrite", "install"):
            return _overwriting(program, argv[1:], folder, git)
        if program in ("unzip", "tar", "ffmpeg", "convert", "magick") or program in _IN_PLACE:
            return _in_place(program, argv[1:], folder, git)
        if program == "find":
            return _find(argv[1:], folder, git)
        if program == "git":
            return _git_loss(argv[1:], folder, git, act.after)
    except (_Unsure, OSError, ValueError, IndexError):
        pass
    return None
