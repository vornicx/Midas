"""What a program nobody described here is about to do, from the name of its own subcommand.

`reach` and `shellact` know the common tools one by one. There are thousands more, and most say what they do
in the same words: `hcloud server delete web`, `argocd app sync api`, `dvc push`. A verb that reaches somewhere
else, or that destroys, is asked about whoever says it; the gentler ones only for services that are not here.
"""
from __future__ import annotations

import os
import re

from .reach import _CHANGE, _DEPLOY, _SAY_CLOUD, Reach, is_local, words_of
from .verbs import saying

# They start the tool named next.
_STARTERS = {("npx",): 1, ("bunx",): 1, ("pnpx",): 1, ("uvx",): 1, ("pipx", "run"): 2, ("pnpm", "dlx"): 2, ("yarn", "dlx"): 2, ("npm", "exec"): 2,
             ("pnpm", "exec"): 2, ("yarn", "exec"): 2, ("bun", "x"): 2, ("uv", "run"): 2, ("poetry", "run"): 2, ("bundle", "exec"): 2, ("pipenv", "run"): 2,
             ("pdm", "run"): 2, ("hatch", "run"): 2, ("rye", "run"): 2, ("mise", "exec"): 2, ("dotnet", "tool"): 3}
# Tools that work on the project itself, or that have their own rules elsewhere. "Remove" there is a dependency, and "release" a build.
_HERE = frozenset(
    "npm pnpm yarn bun pip pip3 uv poetry pdm pipenv cargo go gem bundle bundler composer pod flutter dart mix rebar3 stack cabal opam dotnet nuget swift "
    "gradle gradlew mvn mvnw sbt ant bazel buck make cmake ninja meson just xcodebuild tauri electron-builder brew port apt apt-get dnf yum apk pacman snap winget choco scoop "
    "git gh glab docker docker-compose podman kubectl oc helm terraform tofu terragrunt pulumi cdk cdktf sst python python3 node deno ruby perl php java "
    "eslint prettier black ruff isort mypy flake8 pylint tsc jest vitest mocha pytest tox nox rspec phpunit playwright cypress biome stylelint rubocop shellcheck "
    "webpack vite rollup esbuild parcel next nuxt astro svelte-kit gatsby ng vue code vim nvim nano emacs less open xdg-open start tmux screen man "
    "tree bat ls cat find fd grep rg sed awk tar zip unzip gzip cp mv rm mkdir touch chmod chown ln dd sort ssh scp rsync curl wget http https "
    "psql mysql mariadb sqlite3 sqlite duckdb mongosh mongo redis-cli cqlsh bq snowsql clickhouse-client prisma drizzle-kit supabase alembic "
    "nvm fnm volta asdf mise pyenv rbenv rustup sdk conda mamba virtualenv direnv ollama jupyter jj hg svn crontab systemctl service adb xcrun act pre-commit "
    "changeset lerna aws gcloud az gsutil heroku fly flyctl railway vercel netlify wrangler firebase doctl eas expo sls serverless sam ansible ansible-playbook "
    "bash sh zsh fish pwsh powershell echo printf test kill pkill killall mail mailx sendmail mutt nx turbo rake task mage invoke fab grunt gulp".split())
# Not on this computer: whatever is changed there, somebody else may see it.
_SERVICES = re.compile(
    r"^(?:convex|hcloud|linode-cli|scw|vultr(?:-cli)?|exo|oci|ibmcloud|civo|argocd|flux|shopify|stripe|twilio|linear|jira|acli|trello|notion|slack|tg|telegram(?:-send)?|discord|"
    r"vault|op|bw|doppler|infisical|nomad|consul|etcdctl|rabbitmq(?:ctl|admin)|kafka-[\w-]+(?:\.sh)?|kcat|influx|mlflow|wandb|neptune|kaggle|airflow|dagster|prefect|databricks|snow|"
    r"hf|huggingface-cli|replicate|modal|runpodctl|sentry-cli|datadog-ci|newrelic|pd|auth0|okta|clerk|hasura|contentful|sanity|algolia|atlas|mongocli|pscale|neonctl|neon|turso|"
    r"upstash|cloudflared|tailscale|clasp|cf|okteto|porter|render|koyeb|deta|platform|upsun|acorn|amplify|az|crowdin|lokalise2?|transifex|tx|buildkite-agent|circleci|tkn|rclone|restic|borg|b2|mc|s3cmd|s5cmd)$")
_OUT = "deploy|undeploy|publish|unpublish|deprecate|upload|submit|push|promote|release|refund|gh-deploy|ship"
_LOSE = "delete|destroy|purge|wipe|erase|terminate|obliterate|forget|del"
_WIDE_LOSE = _LOSE + "|remove|rm|drop|prune|reset|clear|empty|flush|unset"
_WIDE = (_OUT + "|sync|apply|add|set|put|create|new|update|edit|patch|write|import|restore|stop|restart|cancel|trigger|invoke|send|post|comment|move|transition|assign|close|merge|"
         "approve|rollback|enable|disable|rotate|revoke|scale|copy|copyto|moveto|mv|cp|bisync|link|invite|archive|import-dir")
_LOOK = re.compile(r"^(?:get|list|ls|show|describe|status|info|logs?|view|search|help|version|diff|plan|check|whoami|login|logout|auth|watch|tail|dev|serve|init|doctor|preview|validate|download|pull|export)$")
_LOSING_FLAG = re.compile(r"^--?(?:delete|purge|erase|wipe|destroy)(?:-[\w-]+)?$")
_WAYS = {"release": "publish", "upload": "publish", "submit": "publish", "promote": "deploy", "ship": "deploy", "gh-deploy": "deploy"}
_SAY_TASK = _DEPLOY + "|" + saying("send") + r"|submit\w*|upload\w*|sync\w*|sincroni\w*"
# Tasks a project gives a name to, when what they do cannot be read.
_TASKS = {("nx", "turbo", "rake", "task", "mage", "invoke", "fab", "grunt", "gulp", "just", "make", "npm", "pnpm", "yarn", "bun"):
          re.compile(r"^(?:[\w./@-]+:)*(?:deploy|publish|release)(?:[:-][\w-]+)*$"),
          ("gradle", "gradlew"): re.compile(r"^(?::?[\w-]+:)*(?:publish(?!\w*ToMavenLocal)\w*|upload\w+|deploy\w*|appDistribution\w*|promote\w+)$")}
_SPANISH = {"move": r"muev\w*|mov\w*|pas(?:a|ar|alo|ala)", "transition": r"muev\w*|pas(?:a|ar|alo|ala)", "assign": r"asign\w*", "write": r"escrib\w*|guard\w*",
            "put": r"guard\w*|sav(?:e|ing)|store", "comment": r"coment\w*", "approve": r"aprob\w*|aprueb\w*", "cancel": r"cancel\w*", "trigger": r"lanz\w*|dispar\w*|launch\w*|run",
            "stop": r"deten\w*|kill", "refund": r"devuelv\w*|devolv\w*|reembols\w*", "invite": r"invit\w*", "archive": r"archiv\w*", "copy": r"copi\w*"}
_REPLACES = r"restor\w*|restaur\w*|import\w*|dump\w*|load\w*|carg(?:a|ar|alo|ala|ue)|recuper\w*|recover\w*|copia|backup"


def started(argv: list[str]) -> list[str]:
    """`npx --yes wrangler@3 deploy` is wrangler."""
    for starter, size in _STARTERS.items():
        if tuple([os.path.basename(argv[0]), *argv[1:]][:len(starter)]) == starter:
            rest = argv[size:]
            while rest and rest[0].startswith("-"):
                rest = rest[2 if rest[0] in ("-p", "--package", "--with", "--from", "-c") else 1:]
            return [re.sub(r"(?<=.)@[\w.^~-]+$", "", rest[0]), *rest[1:]] if rest else argv
    return argv


def _verb(words: list[str], verbs: str, folder: str) -> str:
    """The subcommand that does something, among the first ones: `server delete web`, `api:messages:create`."""
    for word in words[:4]:
        if found := re.match(rf"(?:[\w.-]+:)*({verbs})(?:$|[-:])", word):
            return "" if os.path.exists(os.path.join(os.path.expanduser(folder or "."), word)) else found[1]
        if _LOOK.match(word):
            return ""
    return ""


def loses(argv: list[str], folder: str) -> tuple[str, list[str]] | None:
    """What a tool is told to delete for good: the sort of thing, and its names."""
    program = os.path.basename(argv[0]).lower()
    words, wide = words_of(argv[1:]), bool(_SERVICES.match(program))
    if program == "stripe" and "--live" not in argv:
        return None
    if program in ("conda", "mamba") and (words[:2] == ["env", "remove"] or words[:1] == ["remove"] and "--all" in argv):
        return "environment", [argv[i + 1] for i, a in enumerate(argv[:-1]) if a in ("-n", "--name")]
    if program in ("serverless", "sls") and words[:1] == ["remove"] or program == "dvc" and words[:1] == ["gc"] and {"-c", "--cloud"} & set(argv):
        return "deployed service" if program != "dvc" else "stored data", []
    if program in _HERE:
        return None
    if verb := _verb(words, _WIDE_LOSE if wide else _LOSE, folder):
        at = next(i for i, w in enumerate(words) if re.search(rf"(?:^|:){verb}(?:$|[-:])", w))
        return " ".join(words[:at]), [w for w in words[at + 1:] if re.search(r"[a-zA-Z]", w)] or [
            argv[i + 1] for i, a in enumerate(argv[:-1]) if re.match(r"--?(?:name|id|topic|bucket|project|app|n|p)$", a)]
    if flag := next((a for a in argv[1:] if _LOSING_FLAG.match(a)), ""):
        return "", [a for a in argv[1:] if not a.startswith("-") and a != flag and not re.search(r":\d+$", a)]
    return None


def does(argv: list[str], folder: str) -> Reach | None:
    """What a tool changes somewhere else."""
    program, args = os.path.basename(argv[0]).lower(), argv[1:]
    words = words_of(args)
    first = words[0] if words else ""
    if program == "npm" and (first == "deprecate" or first in ("owner", "access", "dist-tag") and words[1:2] and words[1] not in ("ls", "list", "get")):
        return Reach("changes a published package", _SAY_TASK + r"|deprecat\w*|obsolet\w*|owners?|access|acceso|tags?", "npm registry package publish")
    for programs, task in _TASKS.items():
        if program in programs:
            named = next((w for a in args for w in a.split(",") if not a.startswith("-") and task.match(w)), "")
            return Reach(f"runs {named}, which publishes or deploys", _SAY_TASK, f"deploy publish release {program}") if named else None
    if program == "goreleaser" and {"--snapshot", "--skip=publish"} & set(args):
        return None
    if program in ("semantic-release", "release-it", "np", "goreleaser") and first in ("release", ""):
        return Reach("publishes a release", _SAY_TASK + r"|version\w*", "publish release package version")
    if program in ("mongorestore", "pg_restore", "neo4j-admin") and {"--drop", "--clean", "-c", "--overwrite-destination=true", "--overwrite-destination"} & set(args):
        return Reach("replaces what the database has", _REPLACES, "database restore data")
    if program == "skaffold" and first in ("run", "deploy", "delete", "apply"):
        return Reach("changes the cluster (skaffold)", _DEPLOY + r"|skaffold|cluster|k8s|kubernetes", "deploy kubernetes cluster")
    if program in ("lftp", "ncftpput", "ftp") and (program == "ncftpput" or re.search(r"\bmirror\b.*(?:-R|--reverse)|\bm?put\b|\bm?rm\b", " ".join(args))):
        return Reach("uploads to the server", _SAY_TASK + r"|cop(?:y|ia\w*)|ftp|servers?|servidor\w*", "server upload deploy ftp")
    if program == "svn" and first in ("commit", "ci") or program == "hg" and first == "push" or program == "jj" and words[:2] == ["git", "push"]:
        return Reach("sends your commits to the server", saying("push", "commit", "publish", "deploy") + r"|sync\w*|remote|remoto", "push commit remote")
    if program == "rclone" and (first not in ("sync", "copy", "move", "copyto", "moveto", "bisync") or not re.match(r"[\w-]+:", words[-1])):
        return None
    if program in _HERE or program == "stripe" and "--live" not in args:
        return None
    if verb := _verb(words, _WIDE if _SERVICES.match(program) else _OUT, folder):
        if any(a.startswith(("http://", "https://")) and is_local(re.sub(r"^\w+://|[:/?].*$", "", a)) for a in args):
            return None
        at = next(i for i, w in enumerate(words) if re.search(rf"(?:^|:){verb}(?:$|[-:])", w))
        about = "|".join(rf"{re.escape(n[:-1] if n.endswith('s') else n)}\w*" for w in words[:at] for n in w.lower().split(":") if len(n) > 3)
        return Reach(f"changes something with {program} ({' '.join(words[:at + 1])})", (_SAY_TASK if verb in _OUT.split("|") else _SAY_CLOUD + "|" + _SAY_TASK)
                     + rf"|{re.escape(verb.rstrip('e'))}\w*|{re.escape(program)}|tickets?|issues?|tareas?|{_SPANISH.get(verb, about or verb)}{'|' + about if about else ''}", f"{verb} {_WAYS.get(verb, '')} {program}")
    return None


def _changes_here(program: str, args: list[str], words: list[str]) -> Reach | None:
    first = words[0] if words else ""
    if program in ("shutdown", "poweroff", "halt", "reboot") and "-c" not in args:
        return Reach("turns off or restarts this computer", saying("restart") + r"|shut ?down|power ?off|turn off|apag\w*", "computer machine")
    if program == "systemctl" and "--user" not in args and first in ("stop", "disable", "mask", "restart") or program == "service" and words[1:2] and words[1] in ("stop", "restart") \
            or program == "brew" and first == "services" and words[1:2] and words[1] in ("stop", "kill"):
        name = words[0] if program == "service" else words[-1]
        return Reach(f"stops or restarts {name} on this computer", _CHANGE + rf"|stop\w*|par(?:a|ar|alo|ala)|apag\w*|disabl\w*|desactiv\w*|{re.escape(name)}", "service servicio stop")
    if program == "diskutil" and re.match(r"(?:erase|partition|secureErase|zeroDisk|reformat)", first):
        return Reach("erases a disk", saying("flash", "delete") + r"|format\w*|formate\w*", "disk disco format erase")
    if program in ("chown", "chmod") and any(re.match(r"/(?!tmp/|dev/null)|~|\$HOME", w) for w in args) and any(re.match(r"-\w*R|--recursive", a) for a in args):
        return Reach(f"changes who can use {words[-1]}, outside this project", saying("edit") + r"|permis\w*|permissions?|owner\w*|chown|chmod|due[nñ]o", "permissions permisos")
    if program == "adb" and not any(re.match(r"-e$|emulator-", a) for a in args) and re.search(r"\buninstall\b|\bpm (?:clear|uninstall)\b|\brm -", " ".join(args)):
        return Reach("deletes an app or its data from the connected device", saying("delete", "reset") + r"|(?:un|re)-?install\w*|(?:des|re)instal\w*|(?:clean|fresh) install\w*|(?:instala\w*|install\w*) (?:it |la |lo )?(?:from scratch|fresh|de cero|limpi\w*)", "device app data android")
    if program == "xcrun" and words[:2] == ["simctl", "erase"] or program == "xcrun" and words[:2] == ["simctl", "delete"] and "unavailable" not in words:
        return Reach("erases simulators and their apps", saying("delete", "reset") + r"|simula\w*", "simulator simulador")
    if program == "osascript" and (what := re.search(r"\b(send|delete|empty (?:the )?trash|restart|shut down|make new (?:event|note|reminder))\b", " ".join(args), re.I)):
        return Reach(f"tells another application to {what[1].lower()}", saying("send", "delete", "restart") + r"|email\w*|correo|mensaje|message|papelera|trash|evento?s?|calendar\w*|not[ea]s?|remind\w*|recordatorio\w*", "application mail message")
    if program == "ssh-keygen" and (at := next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "-f"), "")) and re.match(r"~|\$HOME|/(?:root|home|Users)/", at) and "/.ssh/" in at and not {"-l", "-y", "-F"} & set(args):
        return Reach(f"writes {at}, outside this project", r"ssh|keys?|claves?|llaves?", "ssh key clave")
    return None


def here(argv: list[str]) -> Reach | None:
    """What it changes in this computer, outside any project."""
    return _changes_here(os.path.basename(argv[0]).lower(), argv[1:], words_of(argv[1:]))
