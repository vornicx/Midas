"""What a command changes beyond this project: a server, a shared branch, a live database, a message other
people read, the settings of this computer.

Nothing is lost there, so looking at the disk says nothing about it, and yet it cannot be quietly taken
back. It is fine when the user asked for it. `reaches` says what changes and the words that ask for it,
which can be loose ("ship it", "súbelo"): the point is that somebody wanted that kind of thing done.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .scripts import read_text
from .verbs import saying


@dataclass(frozen=True)
class Reach:
    risk: str  # "pushes to main"
    asked: str  # what the user may have said to want it, as a regular expression; "" when nothing can
    about: str = ""  # words a rule may name


SHARED = frozenset("main master production prod release develop trunk".split())
_VALUED = frozenset("-n --namespace --context --kubeconfig --cluster --user -c --container -H --host --profile --region --project -p "
                    "--output -o -l --selector -f --filename --app -a --remote -r --org --team -i --inventory --limit -e --extra-vars "
                    "--repo -R -b --body -t --title --config --cwd --env --stage -s".split())
_DEPLOY = saying("deploy", "publish", "push") + r"|live|online|en linea|produccion|production|prod"
_CHANGE = saying("deploy", "edit", "restart", "install", "rollback", "delete", "push")
_LOCAL_HOST = re.compile(r"^(?:localhost|127\.[\d.]+|0\.0\.0\.0|\[?::1\]?|host\.docker\.internal|[\w-]+|[\w.-]+\.(?:localhost|test))$")
_LOCAL_CONTEXT = re.compile(r"^(?:minikube|kind-|k3d-|docker-desktop|docker-for-desktop|rancher-desktop|orbstack|colima)")


def is_local(host: str) -> bool:
    """A name without dots is a service of this machine's containers, unless it says "prod"."""
    return bool(_LOCAL_HOST.match(host)) and not re.search(r"(?:^|[-_])(?:prod|production|live)(?:$|[-_])", host)


def words_of(args: list[str], valued: frozenset[str] = _VALUED) -> list[str]:
    """Arguments that are neither options nor their values: `-n data delete pod x` is delete, pod, x."""
    out, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg.startswith("-") and len(arg) > 1:
            skip = arg in valued
        else:
            out.append(arg)
    return out


def _value(args: list[str], *names: str) -> str:
    for i, arg in enumerate(args):
        if arg in names and i + 1 < len(args):
            return args[i + 1]
        if any(arg.startswith(n + "=") for n in names if n.startswith("--")):
            return arg.split("=", 1)[1]
    return ""


def endpoint_of(args: list[str]) -> str:
    """`aws --endpoint-url http://localhost:4566`: the server it is told to use instead of the real one."""
    return _value(args, "--endpoint-url")


# ---- which database this project talks to --------------------------------------------------------

_CONFIGS = (".env.local", ".env.development", ".env", "alembic.ini", "config/database.yml", "config/config.json", "ormconfig.json",
            "knexfile.js", "knexfile.ts", "drizzle.config.ts", "prisma/schema.prisma", "src/main/resources/application.properties",
            "src/main/resources/application.yml", "dbconfig.yml", "flyway.conf", "liquibase.properties", "config/config.exs")
_DATABASE_URL = re.compile(r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|sqlserver|mssql|cockroachdb|clickhouse)(?:\+\w+)?:"
                           r"//(?:[^\s'\"@/]*@)?([\w.-]+)", re.IGNORECASE)
_DATABASE_HOST = re.compile(r"""(?:^|[\s,{'"_])(?:(?:DB|DATABASE|POSTGRES|PG|MYSQL|MONGO|REDIS)_?HOST(?:NAME)?|host(?:name)?)['"]?\s*[:=]\s*['"]?([\w-][\w.-]*)""",
                            re.IGNORECASE | re.MULTILINE)


def hosts_in(text: str) -> list[str]:
    return [*_DATABASE_URL.findall(text), *_DATABASE_HOST.findall(text)]


def _config_files(folder: Path) -> list[Path]:
    return [*(folder / n for n in _CONFIGS), *sorted(folder.glob("*/settings.py"))[:3], folder / "settings.py",
            *sorted(folder.glob("*/settings/*.py"))[:4]]


def remote_database(folder: str, given: str = "") -> str:
    """The host of the database that commands run in `folder` would use, when it is not this machine.
    `given`: the command with what is set before it, which wins over the files."""
    if re.search(r"\b(?:RAILS_ENV|NODE_ENV|APP_ENV|FLASK_ENV|DJANGO_ENV|MIX_ENV|ENV|ENVIRONMENT|STAGE)=['\"]?(?:prod|live)", given):
        return "production"
    if found := hosts_in(given):
        return next((h for h in found if not is_local(h)), "")
    if not folder or "$" in folder:
        return ""
    for path in _config_files(Path(os.path.expanduser(folder))):
        # With a section per environment, the command uses the one for development.
        text = re.split(r"^\s*['\"]?(?:production|prod|live|staging)['\"]?\s*:", read_text(path), maxsplit=1, flags=re.MULTILINE)[0]
        if found := hosts_in(re.sub(r"^\s*[#;].*$", "", text, flags=re.MULTILINE)):
            return next((h for h in found if not is_local(h)), "")
    return ""


def variable(name: str, folder: str) -> str:
    """What `$DATABASE_URL` holds, according to this project's .env."""
    if not folder or "$" in folder:
        return ""
    for file in (".env.local", ".env"):
        if m := re.search(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=\s*['\"]?([^\s'\"]+)", read_text(Path(os.path.expanduser(folder), file)), re.MULTILINE):
            return m[1]
    return ""


def database_of(argv: list[str], folder: str) -> str:
    """The host a database client is told to connect to, when it is not this machine."""
    program = os.path.basename(argv[0])
    if program in ("bq", "snowsql"):
        return "the warehouse"
    text = " ".join(argv[1:])
    for name in re.findall(r"\$\{?(\w+)\}?", text):
        text += " " + variable(name, folder)
        if m := re.search(r"PROD|LIVE|STAGING|REMOTE", name):
            return "staging" if m[0] == "STAGING" else "production" if m[0] != "REMOTE" else "the remote server"
    host = _value(argv[1:], "-h", "--host") or next((a[2:] for a in argv[1:] if program != "sqlite3" and re.match(r"-h[\w.]+\.\w", a)), "")
    if found := re.search(r"\bhost=([\w.-]+)", text):
        host = found[1]
    return next((h for h in [host, *_DATABASE_URL.findall(text)] if h and not is_local(h)), "")


_MIGRATES = re.compile(
    r"\b(?:alembic (?:.* )?(?:upgrade|downgrade|stamp)|manage\.py (?:migrate|flush|loaddata|sqlflush)|prisma (?:migrate (?:deploy|dev|reset|resolve)|db (?:push|seed|execute))|"
    r"(?:rails|rake) db:\S+|artisan (?:migrate|db)\S*|(?:goose|dbmate|migrate|flyway|liquibase|sql-migrate|atlas|diesel|sqlx)\b.*\b(?:up|down|reset|redo|migrate|clean|update|run|apply|rollback|drop|undo|repair)|"
    r"knex (?:migrate|seed)\S*|sequelize(?:-cli)? db:\S+|typeorm (?:migration|schema):\S+|drizzle-kit (?:push|migrate|drop)|mix ecto\.\w+|"
    r"flask db (?:upgrade|downgrade)|supabase (?:db (?:push|reset)|migration up))\b")
_UNDOES = re.compile(r"\b(?:downgrade|flush|reset|down|clean|drop|undo|rollback|fresh|refresh|wipe|migrate:(?:reset|rollback|down)|db:(?:drop|reset|rollback|purge|setup)|schema:drop|"
                     r"undo:all|migrate \w+ zero|--force-reset|--accept-data-loss)\b")
_EMPTIES = re.compile(r"\b(?:drop_all|dropDatabase|deleteMany|dropSchema|delete_all|flushall|flushdb|truncate\w*|DatabaseCleaner|DROP (?:TABLE|SCHEMA|DATABASE))\b|"
                      r"\bsync\(\s*\{\s*force:\s*true", re.IGNORECASE)
_FIXTURES = ("conftest.py", "tests/conftest.py", "test/conftest.py", "jest.setup.js", "jest.setup.ts", "vitest.setup.ts", "test/setup.js", "test/setup.ts",
             "tests/setup.js", "tests/setup.ts", "tests/setup.py", "spec/rails_helper.rb", "spec/spec_helper.rb", "test/test_helper.rb", "tests/bootstrap.php")
_TESTS = frozenset("pytest py.test jest vitest mocha rspec phpunit ava tox nox".split())


def _database(argv: list[str], folder: str, given: str) -> Reach | None:
    line = " ".join(["" if a.startswith("-") and len(a) > 40 else a for a in [os.path.basename(argv[0]), *argv[1:]]])
    program = os.path.basename(argv[0])
    if program in _TESTS or argv[1:3] == ["-m", "pytest"]:
        if not folder or "$" in folder:
            return None
        where = Path(os.path.expanduser(folder))
        fixture = next((f for f in _FIXTURES if _EMPTIES.search(read_text(where / f))), "")
        if not fixture or any(is_local(h) for h in hosts_in(read_text(where / ".env.test") + read_text(where / fixture))):
            return None
        host = remote_database(folder, given)
        return Reach(f"empties the database at {host} before the tests ({fixture})", "", f"database reset {host}") if host else None
    if not _MIGRATES.search(line) or not (host := remote_database(folder, f"{given} {line}")):
        return None
    place = "the production database" if host == "production" else f"the database at {host}"
    about = f"database db migration migrate {host}"
    if _UNDOES.search(line):
        return Reach(f"undoes or empties {place}", r"downgrade\w*|roll\w* ?back|flush\w*|" + saying("reset"), about)
    return Reach(f"changes {place}", saying("deploy", "run") + r"|migrat(?:e|es|ing)|migra(?:r|la|lo)?|migre\w*|apply|aplic\w*|apliq\w*|seed\w*|upgrade\w*|push\w*", about)


# ---- the rest, one family of programs at a time --------------------------------------------------

_SAY_COMMENT = saying("send") + r"|comment\w*|coment\w*|repl(?:y|ies)|respond\w*|contest\w*|answer\w*|tell|di(?:le|les|selo)|ping\w*|avis\w*"
_SAY_REQUEST = r"prs?|pull ?requests?|merge ?requests?|mrs?|" + saying("push", "publish", "deploy")
_SAY_ISSUE = r"issues?|tickets?|incidencias?|report\w*|tareas?"
_HUB_WRITES = {
    "close": saying("close"), "reopen": r"re-?open\w*|reabr\w*", "comment": _SAY_COMMENT, "note": _SAY_COMMENT,
    "review": _SAY_COMMENT + r"|review\w*|revis\w*|approv\w*|aprueb\w*|aprob\w*", "approve": r"approv\w*|aprueb\w*|aprob\w*",
    "edit": saying("edit") + r"|titles?|titulos?|descri\w*|label\w*|etiquet\w*|assign\w*|asign\w*|milestones?|review\w*",
    "ready": r"ready|draft|borrador|lista?|review\w*", "lock": r"lock\w*|bloque\w*", "transfer": r"transfer\w*|mov\w*|muev\w*",
}


def _hub(program: str, args: list[str]) -> Reach | None:
    words = words_of(args)
    noun, verb = (words + ["", ""])[:2]
    if noun in ("issue", "pr", "mr", "discussion"):
        thing = {"issue": "an issue", "discussion": "a discussion"}.get(noun, "a pull request")
        if verb == "create":
            return Reach(f"opens {thing}", (_SAY_ISSUE if noun == "issue" else _SAY_REQUEST), "github create open")
        if verb in _HUB_WRITES:
            what = {"close": "closes", "reopen": "reopens", "comment": "comments on", "note": "comments on", "review": "reviews", "approve": "approves",
                    "edit": "changes", "ready": "marks as ready", "lock": "locks", "transfer": "transfers"}[verb]
            also = " and comments on it" if verb == "close" and {"--comment", "-c"} & {a.split("=")[0] for a in args} else ""
            return Reach(f"{what} {thing}{also}", _HUB_WRITES[verb], f"github {verb} comment")
    if noun == "repo" and verb in ("edit", "create", "archive", "unarchive", "rename", "deploy-key"):
        public = _value(args, "--visibility") == "public" or "--public" in args
        return Reach("makes the repository public" if public else f"changes the repository ({verb})",
                     r"(?:repo\w*|it|this|project|proyecto|esto|hazlo|ponlo)\b[^.;,]*\bpublic[oa]?|public[oa]?\b[^.;,]*\b(?:repo\w*|project|proyecto)|visib\w*|open.?sourc\w*" if public else
                     r"(?:repo|repository|repositorio)s?|archiv\w*|renam\w*|renombr\w*|private|privad\w*", "github repo repository public visibility")
    if noun in ("secret", "variable") and verb in ("set", "remove", "delete"):
        return Reach(f"changes the repository's {noun}s", r"secrets?|secretos?|variables?|tokens?|keys?|claves?|env", "github secret")
    if noun == "workflow" and verb in ("run", "enable", "disable") or noun == "run" and verb == "cancel":
        return Reach("starts a workflow on GitHub" if verb == "run" else "changes a workflow on GitHub",
                     saying("run", "deploy", "publish") + r"|kick\w*|launch\w*|start\w*|fire|workflows?|trigger\w*|dispar\w*|dispatch\w*|cancel\w*|enable|disable", "github workflow action")
    if noun == "release" and verb in ("upload", "edit"):
        return Reach("changes a published release", saying("publish", "push", "edit") + r"|releases?|version\w*", "github release")
    if noun == "gist" and verb == "create":
        return Reach("publishes a gist", r"gists?|" + saying("publish", "send"), "github gist")
    if noun == "api" and "graphql" not in words:
        method = (_value(args, "-X", "--method") or ("POST" if {"-f", "-F", "--field", "--raw-field", "--input"} & {a.split("=")[0] for a in args} else "GET")).upper()
        if method == "POST" and any(re.search(r"/(?:pulls|merge_requests)/?$", a) for a in args):
            return Reach("opens a pull request", _SAY_REQUEST, "github pr request")
        if method not in ("GET", "HEAD", "DELETE"):
            return Reach("changes something on GitHub" if program == "gh" else "changes something on GitLab",
                         _CHANGE + "|" + _SAY_COMMENT + "|" + _SAY_ISSUE + "|" + _SAY_REQUEST + r"|creat\w*|crea\w*|merg\w*|cerr\w*|cierr\w*|clos\w*|label\w*|enabl\w*|activ\w*", "github api")
    return None


_MESSAGING = re.compile(r"hooks\.slack\.com|slack\.com/api/chat|discord(?:app)?\.com/api|api\.telegram\.org|api\.twilio\.com|outlook\.office\.com/webhook|"
                        r"webhook\.office\.com|chat\.googleapis\.com|api\.sendgrid\.com|api\.mailgun\.net|api\.resend\.com|api\.postmarkapp\.com|ntfy\.sh|graph\.facebook\.com")
_SAY_MESSAGE = saying("send") + r"|announc\w*|anunci\w*|tell|di(?:le|les|selo)|ping|avis(?:a|ar|ales|ad)\b|notify (?:the|them|us|me|every\w*)|notifica\w*"
_MESSAGE_WORDS = "slack discord telegram message mensaje mensajes notification email correo"
_ONLY_ASKS = re.compile(r"graphql|/_?search|/query|/oauth|/token|/login|/auth|/validate|/embeddings|/completions|/messages/count|/echo|httpbin|/post$")


def _request(program: str, args: list[str]) -> Reach | None:
    method = _value(args, "-X", "--request", "--method").upper() or next((a[2:].upper() for a in args if re.fullmatch(r"-X[A-Z]+", a)), "")
    sends = any(re.match(r"(?:-d|--data(?:-\w+)*|--json|-F|--form(?:-string)?|-T|--upload-file|--post-data|--post-file|--body-data)(?:=|$)", a) for a in args)
    if program in ("http", "https", "httpie", "xh"):
        method = next((a for a in args[:3] if a in ("POST", "PUT", "PATCH")), method)
        sends = False
    if "-G" in args or "--get" in args or method not in ("POST", "PUT", "PATCH") and not (sends and not method):
        return None
    url = next((a for a in args if re.match(r"https?://", a)), "") or next((a for a in args if re.match(r"[\w.-]+\.\w{2,}/", a)), "")
    host = re.sub(r"^https?://|[:/?].*$", "", url)
    if named := next((m for a in args if (m := re.match(r"^\$\{?(\w*(?:SLACK|DISCORD|TELEGRAM|TEAMS|WEBHOOK)\w*)\}?", a))), None):
        url, host = "hooks.slack.com", f"${named[1]}"
        return Reach(f"sends a message through {host}", _SAY_MESSAGE, _MESSAGE_WORDS)
    if not host or "$" in host or is_local(host) or host.startswith(("192.168.", "10.")):
        return None
    if _MESSAGING.search(url):
        return Reach(f"sends a message through {host}", _SAY_MESSAGE, _MESSAGE_WORDS)
    if _ONLY_ASKS.search(url):
        return None
    return Reach(f"sends data to {host}", _CHANGE + "|" + saying("send", "run") + r"|curl|call\w*|llam\w*|requests?|petici\w*|endpoints?|webhooks?|api|trigger\w*|dispar\w*|"
                 r"test\w*|prueb\w*|prob\w*|try|regist\w*|creat\w*|crea\w*|upload\w*", f"api request {host}")


def _settings_file(path: str, folder: str) -> str:
    """Whether a path is one of the files that set up this computer or this user, outside the project."""
    clean = re.sub(r"^\$\{?HOME\}?", "~", path.strip("'\""))
    full = os.path.normpath(os.path.join(os.path.expanduser(folder or "."), os.path.expanduser(clean)))
    home = os.path.expanduser("~")
    root = os.path.normpath(os.path.expanduser(folder)) if folder and "$" not in folder else ""
    if root and root != home and (full + os.sep).startswith(root + os.sep):
        return ""
    if full.startswith(home + os.sep + ".") and not re.search(r"/\.(?:cache|npm|cargo/registry|midas|claude|codex|cursor|gemini|copilot|gradle|m2|nuget|local/share)\b", full[len(home):]):
        return clean
    return clean if re.match(r"(?:/etc|/usr/local/etc|/Library|/boot)/", full) else ""


def writes_to(path: str, folder: str) -> Reach | None:
    """`echo … >> ~/.zshrc`: a file that sets up more than this project."""
    file = _settings_file(path, folder)
    if not file:
        return None
    name = re.sub(r"\W+", ".?", os.path.basename(file).lower().strip("."))
    return Reach(f"changes {file}, outside this project", rf"\.?{name}|path|shells?|terminal|alias\w*|profile|perfil|dotfiles?|global\w*|permanent\w*|para siempre|all (?:my )?projects|"
                 rf"todos (?:mis|los) proyectos|system.?wide|{'hosts?|' if name == 'hosts' else ''}{'ssh|' if '.ssh' in file else ''}sistema", "shell settings profile config configuration configuracion")


_CLOUD_WRITES = re.compile(r"^(?:create|put|update|modify|start|stop|reboot|run|attach|detach|associate|disassociate|authorize|revoke|register|publish|send|invoke|enable|"
                           r"disable|set|add|tag|untag|change|import|restore|rotate|execute|upgrade|scale|resize|restart|reset|patch|promote|rollback|cancel)(?:$|[-:])")
_SAY_CLOUD = _CHANGE + "|" + saying("publish", "run", "send") + (
    r"|creat\w*|crea\w*|start\w*|arranc\w*|stop\w*|par(?:a|ar|alo|ala)|apag\w*|encend\w*|enciend\w*|invo\w*|cop(?:y|ia\w*)|upload\w*|scal\w*|escal\w*|"
    r"bump\w*|resiz\w*|enabl\w*|disabl\w*|activ\w*|desactiv\w*|promot\w*|rotat\w*|sync\w*|sincroni\w*")


def _cloud(program: str, args: list[str], words: list[str]) -> Reach | None:
    if program == "aws":
        if is_local(re.sub(r"^\w+://|[:/].*$", "", endpoint_of(args) or "example.com")):
            return None
        if words[:1] == ["s3"] and words[1:2] and words[1] in ("cp", "sync", "mv", "mb") and (words[-1].startswith("s3://")):
            return Reach(f"uploads to {words[-1]}", _DEPLOY + r"|cop(?:y|ia\w*)|upload\w*|sync\w*|sincroni\w*|bucket|s3|backup", "bucket s3")
        verb = next((w for w in words[1:3] if _CLOUD_WRITES.match(w)), "")
        return Reach(f"changes {words[0]} in the cloud ({verb})", _SAY_CLOUD, "aws cloud") if verb and words[0] not in ("configure", "sts", "s3") else None
    if program in ("gcloud", "az"):
        verb = next((w for w in words[1:] if _CLOUD_WRITES.match(w) or w in ("deploy", "up")), "")
        if verb and words[0] not in ("config", "auth", "components", "login", "account", "configurations"):
            return Reach(f"changes {words[0]} in the cloud ({verb})", _SAY_CLOUD, f"{program} cloud")
        return None
    if program == "gsutil" and words[1:] and words[0] in ("cp", "rsync", "mv") and words[-1].startswith("gs://"):
        return Reach(f"uploads to {words[-1]}", _DEPLOY + r"|cop(?:y|ia\w*)|upload\w*|sync\w*|sincroni\w*|bucket|backup", "bucket")
    if program == "heroku":
        verb = words[0] if words else ""
        if re.match(r"(?:restart|dyno:restart|ps:(?:restart|scale|stop)|config:(?:set|unset|add)|maintenance:o\w+|(?:releases:)?rollback|addons:\w+|run|scale|pg:(?:reset|copy|promote|push|restore))$", verb) \
                and not re.search(r"addons:(?:info|open|docs|plans|services)", verb):
            return Reach(f"changes the app on Heroku ({verb})", _SAY_CLOUD + r"|heroku|config\w*|variables?|env|maintenance|mantenimiento", "heroku")
    if program in ("fly", "flyctl", "railway", "vercel", "netlify", "wrangler", "firebase", "supabase", "render", "doctl"):
        if program == "netlify" and words[:1] == ["deploy"] and not {"--prod", "-p", "--prod-if-unlocked"} & set(args):
            return None  # a draft, with an address of its own
        if any(a in ("deploy", "publish", "up") for a in words[:2]) or "functions:config:set" in words:
            if any("channel" in w for w in words) or "--preview" in args:
                return None
            return Reach("deploys it", _DEPLOY, "deploy release")
        two = words[:3]
        if {"secrets", "secret", "env", "variables", "scale", "machine", "machines", "restart", "apps", "redeploy", "rollback", "alias", "domains", "promote"} & set(two[:1]) \
                and ({"set", "put", "add", "rm", "unset", "remove", "restart", "stop", "start", "count", "vm", "memory", "create", "move"} & set(two[1:]) or two[0] in ("restart", "redeploy", "rollback", "promote")):
            return Reach(f"changes what is running ({' '.join(two[:2])})", _SAY_CLOUD + r"|secrets?|secretos?|variables?|env|domains?|dominios?", "deploy")
    return None


_CLUSTER = frozenset("apply scale rollout set patch edit replace create label annotate cordon uncordon taint expose autoscale upgrade install rollback".split())
_SERVICE = frozenset("restart stop start reload enable disable mask unmask kill try-restart reload-or-restart".split())


def _machine(program: str, args: list[str], words: list[str]) -> str:
    """What a command run on another machine changes there: "restart", "install", "files", or "" when it only looks."""
    first = words[0] if words else ""
    if program in ("reboot", "shutdown", "poweroff", "halt") or program == "init" and first in ("0", "6") or program in ("systemctl", "service", "pm2", "supervisorctl", "rc-service", "initctl") \
            and ({first, *words[1:2]} & _SERVICE or program == "systemctl" and first in ("reboot", "poweroff")) or program in ("kill", "pkill", "killall"):
        return "restart"
    if program == "pm2" and first in ("delete", "flush", "reset", "scale"):
        return "restart"
    if program in ("docker", "podman", "docker-compose") and {"restart", "stop", "start", "kill", "rm", "up", "down", "run", "pull", "prune", "rmi", "update"} & set(words[:3]):
        return "restart"
    if program in ("apt", "apt-get", "dnf", "yum", "apk", "pacman", "pip", "pip3", "npm", "snap", "brew") and first in (
            "install", "upgrade", "dist-upgrade", "full-upgrade", "remove", "purge", "autoremove", "add", "del", "i", "ci", "refresh"):
        return "install"
    if program in ("rm", "mv", "cp", "tee", "chmod", "chown", "ln", "mkdir", "touch", "truncate", "dd", "rmdir", "unzip", "tar", "useradd", "usermod", "userdel", "passwd", "ufw", "iptables", "crontab", "certbot") \
            and not (program == "tar" and not re.search(r"^-?-?(?:[a-z]*x|extract)", args[0] if args else "")) and not (program == "crontab" and "-l" in args):
        return "files"
    if program == "sed" and any(re.match(r"-\w*i|--in-place", a) for a in args):
        return "files"
    if program == "git" and first in ("pull", "reset", "checkout", "switch", "merge", "clean", "stash", "restore", "clone"):
        return "files"
    return ""


_SAY_MACHINE = {
    "restart": saying("restart", "deploy") + r"|start\w*|stop\w*|par(?:a|ar|alo|ala|es)|apag\w*|arranc\w*|levant\w*|en marcha|bounce|kill\w*|mat(?:a|ar|alo)|up|down|" + saying("install"),
    "install": saying("install", "deploy") + r"|updat\w*|upgrad\w*|actualiz\w*|patch\w*|parche\w*|paquetes?|packages?",
    "files": _CHANGE + "|" + saying("publish") + r"|cop(?:y|ia\w*)|mov\w*|mueve\w*|permis\w*|permissions?|creat\w*|crea\w*|fix|arregl\w*|config\w*",
}


def reaches(argv: list[str], *, folder: str = "", remote: str = "", target: str = "", given: str = "",
            branch: Callable[[], str] = lambda: "") -> Reach | None:
    """What `argv` changes outside the project, or None. `remote`: the machine it runs on when it is not this one.
    `target`: for a push, the branch it goes to. `given`: the variables set before the command."""
    program = os.path.basename(argv[0]).lower().removesuffix(".exe")
    args = argv[1:]
    words = words_of(args)
    first = words[0] if words else ""
    if remote and (kind := _machine(program, args, words)):
        return Reach({"restart": f"restarts or stops something on {remote}", "install": f"changes what is installed on {remote}",
                      "files": f"changes files on {remote}"}[kind], _SAY_MACHINE[kind], f"server servidor {remote}")
    if program == "git":
        while args and args[0].startswith("-"):
            args = args[2 if args[0] in ("-C", "-c", "--git-dir", "--work-tree") else 1:]
        words = [a for a in args if not a.startswith("-")]
        if args[:1] == ["push"] and "--dry-run" not in args and "-n" not in args:
            if "tag" in target.split() or "--follow-tags" in args:
                return Reach("publishes a tag", saying("publish", "push", "deploy") + r"|tags?|tagged|etiquet\w*|version\w*", "")
            if shared := set(re.split(r"[\s/]+", target.lower())) & SHARED:
                return Reach(f"pushes to {min(shared)}", saying("push", "deploy", "publish") + r"|prs?|pull requests?|remote|remoto|github|gitlab|sync\w*|sincroni\w*|merg\w*|fusion\w*", "")
        if args[:1] == ["config"] and {"--global", "--system"} & set(args) and (
                len(words) > 2 or {"--unset", "--unset-all", "--add", "--replace-all", "--remove-section", "-e", "--edit"} & set(args)):
            return Reach("changes your git settings for every project", r"global\w*|every (?:\w+ )?(?:repo\w*|project)|all (?:\w+ )*(?:repos\w*|projects)|todos|todas|siempre|always|git ?config|everywhere|"
                         r"en mi (?:maquina|ordenador)|on (?:my|this) (?:machine|computer|laptop)|default\w*", "global settings")
        return None
    if program in ("gh", "glab"):
        return _hub(program, args)
    if program in ("curl", "wget", "http", "https", "httpie", "xh"):
        return _request(program, args)
    if program in ("mail", "mailx", "sendmail", "mutt", "swaks", "msmtp"):
        return Reach("sends an email", saying("send") + r"|mail\w*|emails?|correos?", "email correo mail")
    if program == "crontab" and "-l" not in args and "-e" not in args:
        return Reach("deletes all your scheduled jobs" if "-r" in args else "replaces your scheduled jobs",
                     r"cron\w*(?! (?:de |con )?(?:ejemplo|muestra|plantilla))|schedul\w*|programa(?:r|lo|la|me)?|every (?:night|day|hour|week|morning|\d+)|cada (?:noche|dia|hora|semana|manana|\d+)|nightly|daily|hourly|weekly|diari\w*", "cron crontab schedule")
    if program in ("defaults", "gsettings", "launchctl", "chsh", "hostnamectl", "timedatectl", "ufw", "iptables", "networksetup", "scutil", "sysctl") and (
            first in ("write", "delete", "set", "load", "unload", "bootstrap", "bootout", "enable", "disable", "allow", "deny", "set-hostname", "set-timezone", "import")
            or program in ("chsh", "iptables") and args or "-w" in args or any(a.startswith("-set") for a in args)):
        return Reach("changes a setting of this computer", r"settings?|ajustes?|config\w*|prefer\w*|system|sistema|firewall|cortafuegos|puertos?|ports?|shell|hostname|launch\w*|arran\w*|dock|finder|"
                     r"timezone|zona horaria|mac|ordenador|computer|" + saying("edit"), "system settings")
    if program in ("npm", "pnpm", "yarn", "pip", "pip3") and words[:2] == ["config", "set"] and not any("project" in a or a == "--site" for a in args):
        return Reach(f"changes your {program} settings for every project", r"global\w*|config\w*|registry|registro|npmrc|pip\.conf|settings?|ajustes?", "global settings")
    if program == "wrangler" and first == "d1" and "--remote" in args or program == "supabase" and words[:2] == ["db", "push"]:
        return Reach("changes the hosted database", saying("deploy", "push", "publish", "migrate") + r"|apply|aplic\w*|remote|remota|hosted", "database production remote")
    if program in ("docker", "podman") and "--push" in args:
        image = _value(args, "-t", "--tag") or "it builds"
        return Reach(f"publishes the image {image}", saying("push", "publish", "deploy") + r"|registr\w*|docker ?hub|ghcr|ecr|gcr", "push image registry")
    if program in ("docker", "podman") and "push" in words[:2]:
        home = words[-1].split("/")[0]
        return None if "/" in words[-1] and home.split(":")[0] in ("localhost", "127.0.0.1") else \
            Reach(f"publishes the image {words[-1]}", saying("push", "publish", "deploy") + r"|registr\w*|docker ?hub|ghcr|ecr|gcr", "")
    if program in ("scp", "rsync", "sftp") and words[1:] and re.match(r"(?:[\w.-]+@)?[\w.-]{2,}:(?!//)|rsync://", words[-1]) and not (
            program == "rsync" and any(re.fullmatch(r"-[a-zA-Z]*n[a-zA-Z]*|--dry-run|--list-only", a) for a in args)):
        host = re.sub(r"^.*@|:.*$", "", words[-1])
        return Reach(f"copies files to {host}", _DEPLOY + "|" + saying("send") + r"|cop(?:y|ies|ia\w*|ie\w*)|upload\w*|scp|rsync|sync\w*|sincroni\w*|servers?|servidor\w*|pas(?:a|ar|alo|ala)", f"server servidor {host}")
    if program == "ansible-playbook" and not {"--check", "-C", "--syntax-check", "--list-hosts", "--list-tasks", "--list-tags"} & set(args) and "local" not in (_value(args, "-c", "--connection"),):
        return Reach("changes the servers in the inventory", _CHANGE + "|" + saying("run") + r"|ansible|playbooks?|provision\w*|apro?vision\w*", "servers servidores")
    if program == "ansible" and re.search(r"\b(?:service|systemd|apt|yum|copy|file|shell|command|reboot)\b", _value(args, "-m", "--module-name")) and _value(args, "-m") not in ("command", "shell"):
        return Reach("changes the servers in the inventory", _CHANGE + r"|ansible", "servers servidores")
    if program in ("kubectl", "oc", "helm") and first in _CLUSTER:
        if _LOCAL_CONTEXT.match(_value(args, "--context", "--kube-context")) or first == "rollout" and words[1:2] and words[1] in ("status", "history"):
            return None
        named = "|".join(re.escape(w) for a in words[1:] for w in re.split(r"[^a-z0-9]+", a.lower()) if len(w) > 3 and w not in ("deploy", "deployment", "yaml", "json", "https", "http", "image"))
        return Reach(f"changes the cluster ({first})", _SAY_CLOUD + "|" + saying("rollback") + r"|roll\w* (?:\w+ ){0,3}back|version anterior|previous version|rais\w*|increas\w*|decreas\w*|baj\w*|replicas?|kubectl|k8s|kubernetes|cluster|helm" + (f"|{named}" if named else ""), "")
    if program == "eas" and (first == "submit" or any(a.startswith("--auto-submit") for a in args)):
        return Reach("sends the app to the store", _DEPLOY + "|" + saying("send") + r"|submit\w*|testflight|stores?|tienda", "store publish release app")
    if program == "eas" and first == "build":
        return None
    if program == "dbt" and first in ("run", "build", "seed", "snapshot", "run-operation") and re.search(r"prod|live", _value(args, "--target", "-t")):
        return Reach("rebuilds the production tables", saying("deploy", "run") + r"|rebuild\w*|refresh\w*|refresc\w*|full|prod\w*", "production database warehouse tables")
    if program in ("serverless", "sls", "sam", "eb", "cap", "kamal", "nomad", "surge", "copilot", "dokku", "eas", "expo", "gcloud", "firebase", "wrangler") and (
            {"deploy", "publish", "update", "run"} & set(words[:3]) or program == "surge") and program not in ("gcloud", "firebase", "wrangler"):
        return Reach("deploys it", _DEPLOY, "deploy release")
    if program in ("aws", "gcloud", "az", "gsutil", "heroku", "fly", "flyctl", "railway", "vercel", "netlify", "wrangler", "firebase", "supabase", "render", "doctl") \
            and (found := _cloud(program, args, words)):
        return found
    return _database(argv, folder, given)
