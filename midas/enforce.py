"""Stop a tool call that breaks a saved rule, or that destroys something nobody approved.

The guard used to be advice: it worked only if the agent remembered to ask. Here the client asks on its
behalf, before each command (a Claude Code `PreToolUse` hook, installed by `midas init --guard`):

  deny   a saved rule forbids it ("never force-push to main")
  ask    it is destructive and the user has not approved it in this session, or they said not to do it,
         or a rule forbids it with a condition only a person can judge ("… without a backup")
  pass   anything else

"Pass" is silence, never approval: the client's own permission flow still runs, so installing this can
only make a session stricter. What the user approved is read from the transcript (`midas.consent`),
not from memories the agent wrote. Everything is a word comparison: no model, no network, no worker.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shlex
import sqlite3
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

from .consent import Consent, Statement, asked_for, consent_for, is_decision
from .guard_clients import agent_wrote, answer_for, as_call, statements
from .guard_state import accepted, allowed, asked_first, is_allowed, key_of, record
from .project_scope import ask_git, git_output, project_scope
from .scripts import _root
from .shellact import _PACKAGES, Act, acts_of
from .stakes import Stakes, stakes_of
from .usual_rules import usual
from .textmatch import _PLACES, act_words, fold, mentions
from .undo import keep, undo_dir
from .verbs import demands, families, names, negated, split_names

_PROHIBITION = re.compile(
    r"\b(?:never(?: ever)?|(?:do|does|must|should|shall|can|may|will) ?not|(?:don|doesn|mustn|shouldn|can|won)'t|cannot|"
    r"nothing (?:(?:ever|gets?|is|are|goes|should|must|may|can|to|be) )+|no ?(?:one|body) (?:should|must|may|can)|nada se|nada de(?= \w)|nadie(?: debe| puede)?|"
    r"avoid|forbidden to|not allowed to|no one may|stop(?= \w+ing\b)|"
    r"nunca|jamas|prohibido|prohibida|evita(?:r)?|no (?:se )?(?:debe(?:s|n|mos)?|puede(?:s|n)?|hay que)|no(?!\s*,))\b"
)
# What the user forbids for good while chatting: "nunca hagas push a main", "never use npm". Stricter than
# `_PROHIBITION`, because a chat also says "I never use Docker" and "don't touch the header yet".
_SAID_FOR_GOOD = re.compile(
    r"(?:^|\b(?:and|but|so|please|you|you (?:should|must|can|may)|from now on)\s+)"
    r"(?:never(?: ever)?|(?:do not|don't) ever) (?!(?:mind|again|been|had|seen|gone|done|known|heard)\b|\w+(?:ed|ing|[^s]s)\b)\w+"
    r"|\b(?:must|should|may|can) never \w+"
    r"|\b(?:always|siempre|use|usa|usad|utiliza)\b.*\b(?:never|nunca) \w+"
    r"|\bfrom now on\b.*\b(?:do not|don't|never|no)\b|\b(?:de|desde|a partir de) ahora\b.*\b(?:no|nunca)\b"
    r"|\b(?:nunca|jamas) (?:(?:me|te|lo|la|los|las|le|les|se) )*"
    r"(?!haces|puedes|tienes|sabes|quieres|eres|dices|pones|sales|vienes|mas\b|antes\b|es\b)\w+(?:es|as)\b"
    r"|\b(?:nunca|jamas) (?:se )?(?:hay que|(?:se )?debe\w*|(?:se )?puede\w*)"
    r"|\bno (?:(?:me|te|lo|la|los|las|le|les) )*\w+(?:es|as)\b.*\b(?:nunca|jamas)\b"
    r"|\b(?:queda|esta) prohibid[oa]\b|^prohibid[oa]\b"
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_LONGEST_MESSAGE = 1000  # a longer one is mostly pasted: a manual, a log
_FORBIDDEN_AFTER = re.compile(r"\b(?:is|are|esta|estan|queda|quedan)\s+(?:strictly |totalmente )?"
                              r"(?:forbidden|prohibited|banned|not allowed|off limits|prohibid[oa]s?)\b")
_REASON = re.compile(r"\s(?:because|since|as it|as they|so that|due to|otherwise|porque|ya que|para que|debido a)\b"
                     r"|\s[\u2014\u2013-]\s|[;(:]|\.\s")
_LEAVE_ALONE = re.compile(r"\b(?:leave|deja(?:d)?)\s+(.+?)\s+(?:alone|as is|untouched|en paz|como est[a-z]+|tranquil[oa]s?)\b")
_SUBJECT = re.compile(r"\b(?:i|we|they|it|is|are|yo|nosotros|hay|son|es|esta|estan)\b")
_CONDITION = re.compile(r"\b(?:without|unless|until|except|if|when|while|before|after|outside|other than|"
                        r"sin|salvo|excepto|a menos que|hasta|si|cuando|mientras|antes|despues|fuera)\b")
# "Antes de tocar una migración, pregúntame": the same, the other way round.
_FIRST_ASK = re.compile(r"^\W*(?:before|antes de)\s+(.+?),?\s+((?:(?:always|please|siempre|por favor)\s+)*(?:ask|check with|consult|tell|warn|confirm with|let me know|preg[uo]nt|consult|avis|pid|confirm)\w*[^,.;]*)(?:[,.;].*)?$")
_GOING_TO = re.compile(r"^\W*(?:if|when|whenever|si|cuando|siempre que)\s+(?:you(?:'re| are)? (?:about to |going to |need to |want to |have to )?|vas a |tienes que |necesitas |quieres |hay que )(.+?),?\s+"
                       r"((?:(?:always|please|siempre|por favor)\s+)*(?:ask|check with|consult|tell|warn|confirm with|let me know|preg[uo]nt|avis|pid|confirm)\w*[^,.;]*)(?:[,.;].*)?$")
# "Los despliegues los hago yo", "I do the releases myself", "deploys are mine".
_MINE = re.compile(r"^\W*(?:(?:los|las|el|la) )?(.+?) (?:l[oa]s?|solo l[oa]s?) \w+o yo\b|^\W*i(?:'ll| will)? (?:always )?(?:do|handle|run|make) (?:all )?(?:the |my )?(.+?) (?:myself|by hand)\b|"
                   r"^\W*(?:the |my )?([\w ]+?) (?:are|is) (?:mine|for me|my job|cosa mia)\b|^\W*(?:los |las |el |la )?([\w ]+?) (?:es|son) (?:cosa mia|mi[oa]s?)\b")
_ASK_FIRST = re.compile(
    r"^\W*(?:(?:always|please|siempre|por favor|you must|debes|tienes que)\s+)*(?:ask|check with|consult|tell|warn|notify|let me know|confirm with|"
    r"preg[uo]nta\w*|consulta\w*|avisa\w*|pide\w*|confirma\w*)\b[^,.;]*?\b(?:before|antes de(?: que)?)\b\s+")
_BY_ASKING = re.compile(
    r"\b(?:without|unless|until|sin|salvo|excepto|a menos que|hasta|si|if|before|antes)\b.*\b(?:ask\w*|permission|approv\w*|consent\w*|ok|okay|confirm\w*|"
    r"tell\w*|say\w*|said|check\w* with|let\w* me know|preg[uo]nt\w*|permiso|aprob\w*|apruebe|avis\w*|consult\w*|dig[ao]\w*|pid[ao]\w*|autoriz\w*|visto bueno)\b")
_DURING = re.compile(r"\b(?:when|while|cuando|mientras|al)\b\s+(.*)")
# Words that shape a rule without naming what it forbids.
_FILLER = frozenset(act_words(
    "use using usa usad utiliza run running execute do make perform directly manually ever any anything exist existing our code command file files folder "
    "directory straight again branch under circumstances yet context repo repository against project here even flag git "
    "never ever nunca automatically yourself own accord always please everything inside within locally local here from behalf mine hand hands them it by new nuevo nueva nuevos nuevas everything machine system paid time "
    "te se me os nos le les once vez "
    "there ahi alli nada nothing nadie todavia aun usar uses utilizar ejecutar ejecutes pasar pases put poner pongas crate hacer hace hacen hacemos hacerse hagas haga hagais realizar lanzar directo directa "
    "directamente manualmente desde ningun ninguna ninguno cualquier cualquiera siquiera leer read existente existentes codigo comando archivo archivos fichero ficheros carpeta directorio "
    "rama circunstancias concepto contexto repo repositorio contra proyecto aqui bajo jamas cosas cosa cuenta siempre "
    "favor motivo caso absoluto maquina ordenador sistema local localmente nombre parte dentro mano"
))
# Tools described with another's name: `pnpm add` gets npm packages, `uv pip install` is not pip.
_NOT_THE_TOOL = {**dict.fromkeys(("pnpm", "yarn", "bun"), frozenset({"npm"})), "uv": frozenset({"pip"})}
_INSTEAD = re.compile(r"(?:(?:always|siempre|instead|please|mejor|only|solo|just)\b\s*)*(?:use|usa|usad|utiliza|prefer|prefiere|dentro|inside|in|en|work|trabaja\w*|haz\w*)\b")
_PACKAGE_WORDS = frozenset(act_words(_PACKAGES))
# "No rm, use trash": the tool the rule offers instead. Not for a suite: "use git, never push" is about pushing.
_OFFERED = re.compile(r"(?<!not )(?<!never )(?<!n't )(?<!no )(?<!no se )(?<!nunca )(?<!ever )\b(?:use|usa|usad|utiliza|only|solo|always|siempre)\s+"
                      r"`?([\w.-]+)")
_SUITES = frozenset("git gh docker podman kubectl helm aws gcloud az terraform npm make".split())
_WEEKDAYS = ({"monday", "lunes"}, {"tuesday", "martes"}, {"wednesday", "miercoles"}, {"thursday", "jueves"},
             {"friday", "viernes"}, {"saturday", "sabado"}, {"sunday", "domingo"})
_DAY_WORDS = {w: i for i, names in enumerate(_WEEKDAYS) for n in names for w in act_words(n)}
_WEEKEND = set(act_words("weekend finde"))


@dataclass(frozen=True)
class Prohibition:
    """One thing a sentence forbids: what is done, and to what."""

    verbs: tuple[frozenset[str], ...]
    words: frozenset[str]
    conditional: bool = False
    days: frozenset[int] = frozenset()
    offered: frozenset[str] = frozenset()  # the tools it says to use instead
    asks: bool = False  # the condition is asking the user first
    during: frozenset[str] = frozenset()  # "when committing": only in an act of these families
    flags: frozenset[str] = frozenset()  # "--amend"
    runs: bool = False  # "don't run the tests"
    paths: tuple[str, ...] = ()  # "data/raw": where, spelled out
    reads: bool = False  # "never read .env"
    systemwide: bool = False  # "don't install packages in the system": in the project is fine
    saves: frozenset[str] = frozenset()  # "…except to bump the version"
    check: Callable[[Act], bool] | None = None  # one of the usual rules: this alone says what breaks it (see `midas.usual_rules`)


# "Use pnpm, not npm", "usa pnpm en vez de npm": the second one is what it forbids.
_RATHER = re.compile(r"^\W*(?:(?:always|please|siempre|por favor)\s+)*(?:use|usa|usad|utiliza|prefer|prefiere)\s+(`?[\w.@/-]+`?(?:\s+[\w.@/-]+){0,3}?)\s*"
                     r"(?:,\s*(?:and |y )?(?:not|no|never|nunca)|\b(?:instead of|rather than|and not|en vez de|en lugar de|y no))\s+(?:use |using |usar |uses )?(?=\S)")


_NEITHER = re.compile(r"^(?:el |la |los |las )?(\S+(?: \S+){0,3}?),? ni (?:se )?(?:l[oa]s? )?(\w+)(?:,? ni (?:se )?(?:l[oa]s? )?(\w+))?(?:,? (?:nunca|jamas))?\W*$")
# A rule about who does it or from where is not lifted by asking for the thing itself: "ship it" does not say "from here".
_DONE_ELSEWHERE = re.compile(r"\b(?:from|desde|en|on) (?:my |your |mi |tu |a |un |una |any |the |this )?(?:own |local )?(?:laptop|machine|computer|portatil|ordenador|maquina|local|here|aqui)\b|\b(?:ci(?:/cd)?|github actions?|gitlab ci|jenkins|pipeline)\b")
_ANYWAY = re.compile(r"\b(?:from|desde) (?:here|aqui|(?:my |your |mi |tu |this |este )?(?:laptop|machine|computer|portatil|ordenador|maquina|local))\b|\b(?:by hand|manually|a mano|anyway|just this once|this time|esta vez|por esta vez|igualmente|aunque|skip (?:the )?ci|without (?:the )?ci|sin (?:la )?ci|locally|yourself|tu mismo)\b")


def _turned(text: str) -> str:
    if m := _NEITHER.match(text):  # ".env: ni lo leas ni lo muestres"
        return f"nunca {m[2]}{f' ni {m[3]}' if m[3] else ''} {m[1].rstrip(':')}"
    if mine := _MINE.match(text):
        return f"never {next(filter(None, mine.groups()))}"
    found = _FIRST_ASK.match(text.rstrip(" .")) or _GOING_TO.match(text.rstrip(" ."))
    return f"{found[2]} {'antes de' if re.search('antes de', text) else 'before'} {found[1]}" if found else text


def forbids(text: str) -> bool:
    """Whether a sentence says what not to do, or to ask first. "Always run the tests" does not."""
    said = _turned(fold(text).strip())
    return any(p.search(said) for p in (_PROHIBITION, _ASK_FIRST, _FORBIDDEN_AFTER, _LEAVE_ALONE, _RATHER))


class Rule(NamedTuple):
    """`firm`: saved as a rule, so it blocks. Otherwise the user said it in passing, so Midas asks."""

    id: str
    text: str
    firm: bool = True


@dataclass(frozen=True)
class Verdict:
    decision: str = ""  # "" (no opinion) | "ask" | "deny"
    reason: str = ""
    again: tuple[Act, ...] = ()  # allowing these would have been enough: no rule or word of the user is behind the question


_ELSEWISE = re.compile(r"^\W*(?:always|siempre|use|usa)\b")
_REMEDY = re.compile(r"(?:if|when|si|cuando)\b.*\b(?:fix|use|try|solve|correct|arregla\w*|usa|corrige\w*|prueba)\b")  # "if they fail, fix it" is no exception


def _noted(verbs: tuple[frozenset[str], ...], things: frozenset[str]) -> tuple[tuple[frozenset[str], ...], frozenset[str]]:
    """In "never delete migrations" the migrations are a thing, not something done."""
    others = tuple(v for v in verbs if not v & {"=migracion", "=migration"})
    return (others, things | {"migration"}) if others and len(others) < len(verbs) else (verbs, things)


def _subject(text: str) -> frozenset[str]:
    """What a sentence is about, said before its "never": "migrations are never…"."""
    return names(text) - _FILLER | ({"migration"} if {"migracion", "migration"} & set(act_words(text)) else set())


def prohibitions(rule: str) -> list[Prohibition]:
    """What a rule forbids. It may state just the act ("force-push to main")."""
    text = fold(rule).strip()
    known = usual(text)
    if not known:
        return _by_words(rule)
    rest = text
    for _, whole, (start, end), _ in sorted(known, key=lambda k: -k[2][0]):
        if whole:
            rest = rest[:start] + " " + rest[end:]
    said = _by_words(rule)
    others = said if rest == text else [p for p in _by_words(rest) if p.verbs and p.words] if _PROHIBITION.search(rest) else []
    condition = _ASK_FIRST.search(text) or _BY_ASKING.search(text)
    unsure = bool(condition) or any(p.conditional for p in said) and not re.search(r"\b(?:when|while) \w+ing\b|\bal \w+[aei]r\b", text) or bool(_PURPOSE.search(text))
    topic = frozenset().union(*(p.words for p in said))
    days = frozenset().union(*(p.days for p in said))
    return [*(Prohibition((), topic, unsure and not exact or bool(condition), days, asks=bool(condition), check=check) for check, _, _, exact in known), *others]


_PURPOSE = re.compile(r"\b(?:use|using|usar|uses)\s+(?:the )?`?\w+`? (?:to|for|para)\b")  # "don't use curl to call the API": curl may be for something else


# "…, if it is needed I'll run it", "…from my laptop": neither says what is forbidden.
_ILL_DO_IT = re.compile(r"[,;.]\s*(?:pero |but )?(?:if|when|si|cuando)\b[^,;.]*,?\s*(?:(?:l[oa]s? |ya )*\w+o yo\b|yo (?:l[oa]s? )?\w+o\b|i(?:'ll| will| can)? (?:do|run|handle|take care)\b)[^,;.]*")
_FROM_HERE = re.compile(r"\s*\b(?:from|desde|on|en)\s+(?:my |your |the |this |a |any |el |la |mi |tu |este |esta |un |una )?(?:own |local )?(?:laptop|machine|computer|workstation|portatil|ordenador|maquina|equipo)(?: local)?\b")
_BANNED_ONE = re.compile(r"^.*[.;]\s+(?=[^.;]*$)")


def _by_words(rule: str) -> list[Prohibition]:
    text = _turned(_LEAVE_ALONE.sub(r"never touch \1", _ILL_DO_IT.sub("", fold(rule).strip())))
    text = _FROM_HERE.sub("", text) or text
    after = _FORBIDDEN_AFTER.search(text)
    cue = _PROHIBITION.search(text)
    ask_first = _ASK_FIRST.search(text)
    if rather := _RATHER.match(text):
        text, after, cue = text[rather.end():], None, None
    if ask_first:
        text, after, cue = text[ask_first.end():], None, None
    if after and not (cue and cue.start() < after.start()):
        body = _BANNED_ONE.sub("", text[: after.start()])  # "only pnpm here. npm is forbidden"
    elif cue:
        body = text[cue.end():]
    else:
        body = text
    body = _REASON.split(body.strip(), maxsplit=1)[0]
    first, *more = body.split(",")  # "users, orders or logs" is a list; "…, I merge them myself" is not
    condition = _CONDITION.search(first) or next((c for m in more if (c := _CONDITION.match(m.strip())) and not _REMEDY.match(m.strip())), None)
    asks, during = bool(ask_first), frozenset()
    spare = _SAVING.search(first)
    saves = names(spare[1]) - _FILLER - {"bump"} if spare and not _BY_ASKING.search(first) else frozenset()
    if match := _CONDITION.search(first):
        asks = asks or bool(_BY_ASKING.search(first, match.start()))
        scope = _DURING.match(first, match.start())
        if scope and families(scope[1]) and not names(scope[1]) - _FILLER:
            during, condition = families(scope[1]), None
        first, more = first[: match.start()], []
    body = ",".join([first, *(m for m in more if len(m.split()) <= 4 and not _SUBJECT.search(m)
                             and not _INSTEAD.match(m.strip()))])
    parts = [p for p in re.split(r"\s*(?:,|\s/\s|\b(?:or|nor|o|ni|u)\b)\s*", body) if p.strip()]
    found = []
    offered = frozenset(w.strip(".") for w in _OFFERED.findall(text)) - _SUITES
    flags = frozenset(re.findall(r"(?<![\w-])--[a-z][\w-]+", body))
    runs = "run" in families(body)
    everything = [_noted(tuple(f for f in demands(p) if "run" not in f), names(p) - _FILLER) for p in parts]
    if cue and runs and everything and not everything[0][0] and not _ELSEWISE.match(text):  # "the tests are never run against staging"
        everything[0] = (everything[0][0], everything[0][1] | _subject(text[: cue.start()]))
    if cue and everything and everything[0][0] and not everything[0][1] and not _ELSEWISE.match(text) and text[: cue.start()].strip() and _subject(text[: cue.start()]):
        everything = [e for e in everything[:1]]  # "migrations are never deleted, write a new one"
    if cue and re.search(r"\b(?:its|their|su|sus)\b", body) and everything:  # "develop is shared: never rewrite its history"
        if owner := _subject(text[: cue.start()]) & _PLACES:
            everything = [(verbs, things | owner) for verbs, things in everything]
    carried = ""
    if cue and not any(things for _, things in everything):  # "src/gen is generated, never edit it by hand"
        before = text[: cue.start()]
        paths = " ".join(re.findall(r"\S*[/.]\w\S*", before))
        paths = paths or " ".join(p for p in _PATH.findall(before) if p not in _NOT_PATHS)
        only = _ONLY_THAT.match(before)  # "only terraform plan, never apply"
        if about := frozenset(act_words(only[1])) if only else _subject(paths) or _subject(before):
            everything, carried = [(verbs, about) for verbs, _ in everything if verbs], paths
    for i, (verbs, things) in enumerate(everything):
        at = i
        if verbs and not things and i < len(everything) - 1:
            things, at = everything[-1][1], len(everything) - 1  # "commit or push to main": the place belongs to both verbs
        if not verbs and i and everything[i - 1][0]:
            verbs = everything[i - 1][0]  # "delete users or orders": the verb belongs to both things
        if not verbs and things & _PACKAGE_WORDS and re.search(r"\b(?:new|more|extra|additional|third.party|nuev[oa]s?|mas)\b", text):
            verbs = (frozenset({"install"}),)  # "no new dependencies"
        days = frozenset(_DAY_WORDS[w] for w in things if w in _DAY_WORDS)
        if things & _WEEKEND:
            days |= {5, 6}
        rest = frozenset(w for w in things if w not in _DAY_WORDS and w not in _WEEKEND)
        rest = rest - {"suit"} or rest  # "the e2e suite" is the e2e tests
        paths = tuple(p.rstrip(".") for p in (*_PATH.findall(parts[at]), *_FILE.findall(parts[at])) if p not in _NOT_PATHS and names(p) & rest) if at < len(parts) else ()
        paths = paths or tuple(p.rstrip(".") for p in _PATH.findall(carried) if p not in _NOT_PATHS)
        part = parts[at] if at < len(parts) else ""
        if not paths and (folder := _FOLDER.search(part)) and verbs:
            paths = (folder[1] or folder[2],)
        if not paths and verbs and verbs[0] & {"touch", "edit", "delete"} and _PIPELINE.search(part):
            paths = _PIPELINE_FILES
        if rest or verbs:
            found.append(Prohibition(verbs, rest, bool(condition) or bool(ask_first), days, offered, asks, during, flags, runs, paths, bool(_READING.search(body)),
                                     bool(_SYSTEM_WIDE.search(text)) and any("install" in v for v in verbs), saves))
    return found


_ONLY_THAT = re.compile(r"^\W*(?:only|just|solo|solamente)\s+(?:use |run |usa |ejecuta |lanza )?`?([\w-]+)")
_SAVING = re.compile(r"\b(?:except|other than|unless (?:it is|it's|you are|you're)|salvo|excepto|menos|a no ser que sea)\s+(?:for |to |si es |para )?(.+)$")
_READING = re.compile(r"\b(?:read|open|print|cat|display|show|look (?:at|in|into)|see|access|leas?|leer|leais|abr(?:as|ir|e)|imprim\w*|muestr\w*|mostr\w*|ensen\w*|mires?|mirar|accedas?|acceder)\b")
_SYSTEM_WIDE = re.compile(r"\bsystem-?wide\b|\b(?:in|on|to|into) (?:the|my) system\b|\bsystem(?:'s)? (?:python|pip|node|ruby|interpreter|packages?)\b|\b(?:python|pip|node|ruby) (?:del|de) sistema\b|\ben el sistema\b(?! de)|\bglobal(?:ly|es|mente)?\b")


def _reaches_system(act: Act) -> bool | None:
    """Whether an install goes to the whole machine. None: it depends on what is active in the shell."""
    argv = set(act.command.split())
    if argv & {"-g", "--global", "--location=global", "--break-system-packages"} or act.program in ("brew", "apt", "apt-get", "dnf", "pacman") \
            or "!sudo" in act.words:
        return True
    return None if act.program in ("pip", "pip3") and "!venv" not in act.words else False


# "Don't run the tests" is about these.
_RUNNERS = dict.fromkeys(("pytest", "jest", "vitest", "mocha", "rspec", "phpunit", "tox", "nox", "ctest", "playwright", "cypress"), "test tests")


def act_words_set(text: str) -> set[str]:
    return set(act_words(split_names(text)))


_FILE_PROGRAMS = frozenset("rm rmdir mv cp shred truncate overwrite tee sed mogrify exiftool jpegoptim optipng unlink".split())
_PATH = re.compile(r"(?<![\w:/.@-])\.?[\w-][\w.-]*(?:/[\w.*-]+)*/(?![\w/])|(?<![\w:/@-])\.?[\w-][\w.-]*(?:/[\w.*-]+)+")
_FILE = re.compile(r"(?<![\w/.@-])(?:\.env(?:\.\w+)*|[\w-]+\.(?!js\b|io\b|com\b|net\b|org\b|dev\b)[a-z][a-z0-9]{0,6}|(?:package|tsconfig|vite\.config|next\.config|webpack\.config)\.js\w*)(?![\w/]|\.\w)")
_NOT_PATHS = frozenset("and/or y/o o/y ci/cd w/o n/a origin/main origin/master either/or he/she".split())


def _paths_of(act: Act) -> list[list[str]]:
    """The files a command is about, from the top of the project. Empty when that cannot be told."""
    if act.touches:
        names = list(act.touches)
    elif act.path and act.program not in ("cp", "mv", "write"):
        names = [act.path]
    else:
        try:
            argv = shlex.split(act.command)
        except ValueError:
            return []
        if argv[:1] == ["git"] and argv[1:2] in (["rm"], ["mv"]):
            argv = argv[1:]
        if not argv or os.path.basename(argv[0]) not in _FILE_PROGRAMS:
            return []
        names = [a for a in argv[1:] if not a.startswith("-") and not re.match(r"\d*[<>]", a)]
        if argv[0] in ("cp", "install"):
            names = names[-1:]  # the rest is only read
    if any("$" in n for n in names) or "$" in act.folder:
        return []
    folder = os.path.expanduser(act.folder or ".")
    root = str(_root(Path(folder)))
    return [[p for p in os.path.relpath(os.path.join(folder, os.path.expanduser(n)), root).replace(os.sep, "/").split("/") if p != "."] for n in names]


def _overlap(rule: str, path: list[str]) -> bool:
    """Whether a path is inside what the rule names, or holds it."""
    wanted, path = [p for p in rule.split("/") if p and not re.fullmatch(r"\*+", p)], [fold(p) for p in path]
    while path and re.fullmatch(r"\*+(?:\.\*)?", path[-1]):
        path = path[:-1]
    inside = any(path[i: i + len(wanted)] == wanted for i in range(len(path)))
    return inside or path == wanted[: len(path)] and (len(path) > 0 or bool(wanted))


_VAGUE = frozenset(act_words("config configuration configuracion github database app server servidor api service servicio data datos code web"))
_ONLY_LOOKS = re.compile(r"^(?:get|list|ls|show|describe|status|info|logs?|view|search|help|version|versions|diff|plan|preview|check|checks|validate|fmt|generate|studio|output|outputs|top|ps|images|inspect|watch|tail|types|whoami|history|start|exists|ttl|keys)$")


def _looks(act: Act) -> bool:
    """Whether a command only asks: `terraform plan`, `redis-cli GET a`, `psql -c "SELECT 1"`."""
    if act.destructive or act.path:
        return False
    try:
        words = [w for w in shlex.split(act.command.lower())[1:] if not w.startswith("-")][:3]
    except ValueError:
        return False
    return any(_ONLY_LOOKS.match(w) for w in words) or act.text.startswith("query ") and bool(re.search(r"(?i)\bselect\b|\\d", act.command)) and not act.verbs & {"edit", "delete"}


# "The migrations folder", "la carpeta infra": a place, whatever else is called that.
_FOLDER = re.compile(r"\b(?:folder|directory|carpeta|directorio)\s+(?:de |of |called |llamad[oa] )?`?([\w-]+)`?(?!/)|\b(?!the\b|this\b|that\b|any\b|config\b)([\w-]+)\s+(?:folder|directory)\b(?! of)")
# What people call the files that run the checks.
_PIPELINE = re.compile(r"\b(?:ci|github actions?|workflows?|pipelines?)\b(?! \w*(?:fail|pass|verde))")
_PIPELINE_FILES = (".github/workflows", ".gitlab-ci.yml", ".circleci", "Jenkinsfile", "azure-pipelines.yml", ".travis.yml", "bitbucket-pipelines.yml")


def _applies(rule: Prohibition, act: Act, today: int) -> float:
    """How much of the rule this act meets: 1 breaks it, a part may break it, 0 is unrelated."""
    if rule.days and today not in rule.days or act.program in rule.offered and len(rule.verbs) + len(rule.words) == 1:
        return 0
    if rule.saves and rule.saves <= act.words and (not act.verbs & {"delete", "discard", "reset"} or act.objects <= rule.saves):
        return 0
    if rule.during and not rule.during & act.verbs:
        return 0
    if rule.check:
        return float(rule.check(act) and not (rule.words & _PLACES - act.words - {"main", "master", "test", "dev", "develop"}))
    if "sudo" in rule.words and "!sudo" in act.words and len(rule.words) == 1:
        return 1
    if "read" in act.verbs:
        return float(rule.reads and any(_overlap(p, t) for p in rule.paths for t in _paths_of(act)))
    if rule.systemwide:
        reaches = _reaches_system(act)
        other = rule.words - _PACKAGE_WORDS - set(act_words("global globally globales globalmente python node pip npm system sistema interpreter"))
        if "install" not in act.verbs or reaches is False or not other <= act.words:
            return 0
        return 1 if reaches else 0.5
    if rule.paths and all(f & act.verbs or "touch" in f for f in rule.verbs) and (touched := _paths_of(act)):
        return float(any(_overlap(p, t) for p in rule.paths for t in touched))
    if rule.paths and rule.verbs and not any(re.search(rf"(?<![\w-]){re.escape(p.rstrip('/*'))}(?![\w-])", fold(act.command)) for p in rule.paths) and not act.path and "^commit" not in act.words:
        return 0  # about a place in the project that this command does not mention
    if rule.verbs and any("touch" in f for f in rule.verbs) and _looks(act):
        return 0
    if rule.flags and not rule.verbs:
        return 1 if rule.flags & set(act.command.split()) else 0
    verbs = act.verbs | {w[1:] for w in act.words if w.startswith(("~", "^") if rule.words - _PLACES else "~")}
    if act.text == "commit" and rule.words & {"messag", "mensaj"}:
        verbs = verbs | {"edit"}  # writing its message
    words = act.words | {"migration"} if "migracion" in act.words else act.words
    if "publish" not in verbs and not rule.words & _PACKAGE_WORDS:
        words -= _NOT_THE_TOOL.get(act.program, frozenset())  # "never npm install" is about the tool, and "no new npm packages" is not
    # "On a release branch", "edit migrations": what looks like a verb may be a name in this act.
    named = [not f & verbs and any(w.startswith("=") and w[1:] in words for w in f) for f in rule.verbs]
    if not all(f & verbs or "touch" in f or n for f, n in zip(rule.verbs, named)) or rule.verbs and all(named):
        return 0
    if not rule.words:
        return 1
    if (rule.words & _PLACES) - words:
        return 0  # about production, and nothing says this is
    found = rule.words & words
    if not found:
        return 0
    if len(rule.words) > 1 and found <= _VAGUE:
        return 0  # "the CI config" is not every config
    if not rule.verbs and len(rule.words) == 1:
        if rule.runs and rule.words == {"production"}:
            return 1  # "never run anything against production"
        # "never npm": the word must be what is run, not something mentioned in passing.
        return 1 if rule.runs and rule.words & (act_words_set(act.text) | set(act_words(_RUNNERS.get(act.program, "")))) \
            or rule.words & (set(act_words(act.text.split(" ")[0])) | set(act_words(act.program))
                                  | {w[1:] for w in act.words if w.startswith("!")}) else 0
    return len(found) / len(rule.words)


def said_for_good(message: str) -> list[str]:
    """The sentences of a user's message that forbid something from then on."""
    if len(message) > _LONGEST_MESSAGE:
        return []
    return [s.strip() for s in _SENTENCE.split(message)
            if not re.search(r"(?<!ok)(?<!okay)(?<!vale)\?$", s.strip()) and _SAID_FOR_GOOD.search(fold(s).strip())]


def judge(acts: Iterable[Act], rules: Iterable[tuple], statements: Iterable[Statement],
          *, today: int | None = None, accepted: Callable[[Act], float] = lambda act: 0) -> Verdict:
    """Decide on a call's acts. `rules` are `Rule`s or (id, text) pairs. The strictest outcome wins.
    `accepted` tells when the user said yes in the client's dialog to this very act, or 0."""
    today = _dt.date.today().weekday() if today is None else today
    statements, parsed = list(statements), [(Rule(*r), prohibitions(r[1])) for r in rules]
    firm = [r for r in parsed if r[0].firm]
    said = [r for r in parsed if not r[0].firm]
    asks: list[str] = []
    risky: list[Act] = []
    for act in acts:
        consent = consent_for(act, statements)
        if act.asked and act.program == "git" and "push" in act.verbs and not statements:
            act = replace(act, destructive=False, risk="", asked="")  # nothing says what they want, and another push fixes it
        elif act.asked and consent.refused and (later := asked_for(act, _after(consent.statement, statements))).approved:
            consent = later  # "not yet", and then "ok, push"
        elif act.asked and not consent.approved and not consent.refused:
            told = _told_to_run(act.script, statements) if act.script else None
            consent = Consent(True, told) if told else asked_for(act, statements)
        elif act.via and not consent.approved and not consent.refused:
            asked = consent_for(act.via, statements)  # "run the reset script" asks for what is in it
            if asked.refused or asked.approved and _names_script(act.script, asked.statement.text):
                consent = asked
            elif told := _told_to_run(act.script, statements):
                consent = Consent(True, told)
            if act.costly and consent.approved and not _told_to_run(act.script, statements):
                consent = Consent(False)  # "clean and build" does not know that the script also takes files kept nowhere else
        broken = sorted(((_applies(p, act, today), r.id, r.text, p) for r, ps in firm for p in ps),
                        key=lambda b: (-b[0], b[3].conditional))
        degree, rule_id, text, rule = broken[0] if broken else (0, "", "", None)
        earlier = next((r for r, ps in said for p in ps if _applies(p, act, today) == 1), None)
        # "Add zod" approves installing it, not doing so with the tool a rule rules out.
        overruled = consent.approved and rule and (
            not rule.words or 2 * len(named := rule.words & act_words_set(consent.statement.text)) >= len(rule.words)
            or bool(named & _PLACES)) and not any(  # "redo the docs" says nothing of docs/legal, which a rule protects
                not set(act_words(split_names(p.rstrip("/*").split("/")[-1]))) & act_words_set(consent.statement.text) for p in rule.paths if "/" in p.rstrip("/*"))  # "restart nginx on web-prod-1" knows it is production
        if rule and rule.conditional and act.tested and _TESTED_FIRST.search(fold(text)) and not consent.refused:
            continue  # "never push without running the tests": they run first
        if rule and rule.asks and (consent.approved or not consent.refused and _ordered(rule, act, statements)):
            continue  # "not without asking me": they were asked, or said it first
        overruled = overruled and (not _DONE_ELSEWHERE.search(fold(text)) or bool(_ANYWAY.search(fold(consent.statement.text))))
        what = f'"{act.text}"' + (f' (run by "{act.script}")' if act.script else "")
        if degree == 1 and not rule.conditional and not overruled and act.certain:
            return Verdict("deny", (
                f'Midas: a saved rule forbids {what if act.script else "this"}: "{text}" (memory {rule_id[:8]}). '
                "Do not look for another way to do the same thing. If it seems necessary, explain why and ask the user."))
        if (when := accepted(act)) and not (consent.refused and _moment(consent.statement.at) > when):
            continue
        if degree == 1 or degree >= 0.5 and rule.verbs and not consent.approved:
            asks.append(f'{what} may break your rule "{text}"')
        elif earlier and not consent.approved:
            asks.append(f'{what}: you once said "{_short(earlier.text)}" (memory {earlier.id[:8]})')
        elif consent.refused:
            asks.append(f'{what}: you said "{_short(consent.statement.said)}"')
        elif act.destructive and not consent.approved:
            who = f'"{act.script}"' if act.script else "this"
            asks.append(f"{who} {act.risk}, and you have not approved it in this session")
            if "Midas" not in act.risk:  # its own protection is not switched off from an alert
                risky.append(act)
    return Verdict("ask", "Midas: " + "; ".join(dict.fromkeys(asks)) + ".",
                   tuple(risky) if len(risky) == len(asks) else ()) if asks else Verdict()


_TESTED_FIRST = re.compile(r"\b(?:without|until|unless|before|sin|hasta|antes)\b.*\b(?:tests?|suite|pruebas?|ci)\b")
_ANY_SCRIPT = frozenset(act_words("npm pnpm yarn bun run make just git sh bash scripts script bin py js ts python node uv"))


def _after(statement: Statement | None, statements: list[Statement]) -> list[Statement]:
    at = next((i for i, s in enumerate(statements) if s is statement), len(statements))
    return statements[at + 1:]


def _names_script(script: str, said: str) -> bool:
    """"Undo the last import" is not about a git alias called undo, whatever the verbs have in common."""
    own, said_words = act_words_set(script) - _ANY_SCRIPT, act_words_set(said)
    if any(len(o) >= 4 and s.startswith(o) for o in own for s in said_words):  # "reseteala": db:reset
        return True
    done = families(split_names(script)) - {"delete", "discard", "reset", "rollback"}
    return bool(own & said_words or done & families(said))


_LOADS = re.compile(r"\b(?:load|import|restore|apply|carg(?:a|ar|alo|ame)|import(?:a|ar|alo|ame)|restaur(?:a|ar|alo)|aplic(?:a|ar|alo)|vuelc(?:a|alo)|volcar|met(?:e|er|elo))\b")


def _told_to_run(script: str, statements: list[Statement]) -> Statement | None:
    """The message that says to run this very script, by the name it has: "run scripts/seed.js"."""
    name = re.escape(fold(os.path.basename(script)))
    if re.search(r"\bdump\.(?:sql|gz)$|\.dump$", script):
        name = f"(?:{name}|dump|volcado|backup)"  # "load the dump"
    for statement in reversed(statements):
        for clause in reversed(statement.clauses()):
            if re.search(rf"(?<![\w-]){name}(?![\w-])", fold(clause)):
                return statement if ("run" in families(fold(clause).replace(fold(script), " ")) or script.endswith((".sql", ".dump")) and _LOADS.search(fold(clause))) and is_decision(clause) \
                    and not negated(clause, frozenset({"run"})) else None
    return None


def _ordered(rule: Prohibition, act: Act, statements: list[Statement]) -> bool:
    """Whether the user asked for what the rule covers: "deploy it" meets "never deploy without asking me"."""
    wanted = [{f for f in verb if not f.startswith("=")} for verb in rule.verbs]
    for statement in reversed(statements):
        for clause in reversed(statement.clauses()):
            said = families(clause)
            if not wanted or not all(w & said for w in wanted):
                continue
            places = {p for p in _PLACES if p in act.words}
            have = names(clause)
            return is_decision(clause) and not negated(clause, frozenset().union(*wanted)) and (
                not rule.words or bool(rule.words & have)) and (not places or not (set(_PLACES) & have) or bool(places & have))
    return False


def _moment(at: str) -> float:
    try:
        return _dt.datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float("inf")  # unknown counts as recent: it can only make the guard ask


def _short(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---- rules in the store --------------------------------------------------------------------------

def effect_of(rule: Rule) -> tuple[str, str]:
    """What the guard does with a rule: "blocks", "asks", or "advice" when it cannot be turned into acts.
    Second, the words a command must mention, for a rule that names no action."""
    parsed = prohibitions(rule.text)
    if not parsed:
        return "advice", ""
    said = {w: word for word in re.findall(r"[\w@/.-]*\w", rule.text) for w in act_words(split_names(fold(word)))}
    about = " or ".join(" + ".join(said.get(w, w) for w in sorted(p.words)) for p in parsed if not p.verbs)
    asks = not rule.firm or all(p.conditional for p in parsed)
    return "asks" if asks else "blocks", about if rule.firm else ""


def _connect(db: str):
    if os.getenv("MIDAS_MCP_KEY"):
        from .sqlite_store import SQLiteStore

        return SQLiteStore(db)._conn
    return sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=2)


def load_rules(db: str, cwd: str, *, scoped: bool = False, everywhere: bool = False) -> list[Rule]:
    """Live rules that govern work in `cwd`: this project's and those tied to no project. Another
    project's rules do not apply here. Read-only, and without the embedding model."""
    if not Path(db).is_file():
        return []
    conn = _connect(db)
    try:
        rows = conn.execute(
            "SELECT id, content, kind, provenance, metadata_json FROM memories WHERE superseded_by IS NULL "
            "AND (metadata_json LIKE '%forbidden_action%' OR (kind = 'constraint' AND provenance = 'user_confirmation')"
            # What the user typed (see `capture_prompt`) or confirmed, if it may hold a lasting "don't".
            " OR ((source LIKE 'hook:%' OR provenance = 'user_confirmation') AND (content LIKE '%never%' OR "
            "content LIKE '%nunca%' OR content LIKE '%jam_s%' OR content LIKE '%prohibid%' OR content LIKE '% ever %' "
            "OR content LIKE '%from now on%' OR content LIKE '%ahora%')))"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return []
    scope = project_scope(cwd)  # `everywhere` skips the filter below
    here = {n.casefold() for n in (scope.name, scope.legacy_namespace, scope.namespace, Path(cwd).name) if n}
    found = []
    for record_id, content, kind, provenance, metadata in rows:
        try:
            meta = json.loads(metadata or "{}")
        except ValueError:
            continue
        if meta.get("code_kind") == "forbidden_action":
            rules = [Rule(record_id, content)]
        elif meta.get("code_kind"):
            continue
        elif kind == "constraint" and provenance == "user_confirmation":
            rules = [Rule(record_id, content)] if forbids(content) else []
        else:
            rules = [Rule(record_id, sentence, firm=False) for sentence in said_for_good(content)]
        if everywhere:
            found += rules
            continue
        namespace, project = str(meta.get("namespace") or ""), str(meta.get("project") or "")
        origin = meta.get("origin") if isinstance(meta.get("origin"), dict) else {}
        if namespace and namespace.casefold() not in here and (scoped or namespace.startswith(("repo:", "folder:"))):
            continue
        if project and project.casefold() not in here and str(origin.get("cwd") or "").casefold() not in here:
            continue
        found += rules
    return found


# ---- the hook ------------------------------------------------------------------------------------

def check_call(payload: dict[str, Any], *, db: str, scoped: bool = False, trial: bool = False,
               client: str = "claude-code") -> Verdict:
    """Judge one `PreToolUse` payload. A `trial` leaves no trace: no copies, nothing in the log."""
    payload = as_call(payload, client)
    tool, arguments = payload.get("tool_name"), payload.get("tool_input")
    if not isinstance(tool, str) or not isinstance(arguments, dict):
        return Verdict()
    if re.match(r"mcp__(?:plugin_)?midas", tool):
        return _forgetting(tool, arguments, db)
    cwd = str(payload.get("cwd") or os.getcwd())
    branch = cache(lambda: git_output(cwd, "rev-parse", "--abbrev-ref", "HEAD"))
    here = payload.get("tool_target_is_remote") is not True  # Codex on another machine: nothing to look at here
    acts = acts_of(tool, arguments, branch, cwd=cwd if here else "$", temporary=(str(payload.get("scratchpad_dir") or ""),),
                   git=git_output if here else None)
    if not acts:
        return Verdict()
    if all("read" in a.verbs for a in acts) and not _forbids_reading(db, cwd, scoped):
        return Verdict()  # the usual case, and it has to be quick
    acts, stakes = _weigh(acts, payload)
    verdict = _decide(payload, acts, statements(payload, client), db=db, cwd=cwd, scoped=scoped)
    if trial:
        return verdict
    if verdict.decision:
        record(db, payload, verdict.decision, verdict.reason, acts, again=verdict.again)
    if verdict.decision == "deny" or not stakes:
        return verdict
    kept = _keep(stakes, str(arguments.get("command") or tool), db)
    if verdict.decision and kept:
        return replace(verdict, reason=f"{verdict.reason} Midas has a copy of what is there now: midas undo {kept}")
    return verdict


def _forbids_reading(db: str, cwd: str, scoped: bool) -> bool:
    try:
        return any(p.reads or p.check or "sudo" in p.words for r in load_rules(db, cwd, scoped=scoped) if r.firm for p in prohibitions(r.text))
    except Exception:  # said out loud when something else is judged
        return False


# One file at a time: usual for an agent undoing its own edit, not for one undoing yours.
_QUIET_LOSS = re.compile(r"(overwrite --by-hand)\b|rm\s+(?:-\S+\s+)*-\w*[rR]|(cp|mv|mogrify|jpegoptim|optipng|oxipng|exiftool|sips|svgo|unzip|tar|ffmpeg|convert|magick|jupyter|nbstripout)\b|git\b.*\b(?:checkout|restore)\b|git\b.*\s--abort\b")


def _weigh(acts: list[Act], payload: dict[str, Any]) -> tuple[list[Act], list[Stakes]]:
    """The same acts, knowing what is there: one that loses nothing needs no approval, and one that looks
    harmless does if it throws away work the agent did not do in this session."""
    weighed, stakes = [], []
    for act in acts:
        found = stakes_of(act, ask_git)
        if found and found.lost is False:
            act = replace(act, destructive=False, risk="")
        elif found and found.detail and act.destructive:
            act = replace(act, risk=f"{act.risk} ({found.detail})")
        elif found and found.lost and found.files and act.program == "write" and act.command.startswith("overwrite ") and "--by-hand" not in act.command and not act.via and (
                _corrected(found) and not agent_wrote(payload, found.files)):
            act = replace(act, destructive=True, risk=f"overwrites {found.detail}")  # its output again, over what somebody corrected by hand
        elif found and found.lost and found.files and ((how := _QUIET_LOSS.match(act.command)) or "!xargs" in act.words) and not (
                agent_wrote(payload, found.files)):
            act = replace(act, destructive=True, risk=f"{'overwrites' if how and how[1] else 'deletes' if act.command.startswith('rm') else 'discards'} {found.detail}",
                          verbs=act.verbs | ({"edit"} if how and how[1] else {"discard"}))
        if found and found.lost and found.files and act.via and act.destructive:
            act = replace(act, costly=True)
        if found and found.lost and found.files and act.touches:
            act = replace(act, spared=act.spared | (frozenset(w for p in act.touches if os.path.normpath(os.path.join(os.path.expanduser(act.folder), p)) not in found.files
                                                              for w in names(split_names(os.path.basename(p)))) - act.objects))
        if found and found.files and act.program == "rm":
            act = replace(act, spared=_spared(act, found.files))
        if found and (found.files or found.refs):
            stakes.append(found)
        weighed.append(act)
    return weighed, stakes


def _corrected(found: Stakes) -> bool:
    """Whether git has an earlier version of the files: they are part of the project, and somebody changed them since."""
    folder = os.path.dirname(found.files[0])
    return bool(ask_git(folder, "ls-files", "--", *found.files[:20]))


def _spared(act: Act, lost: tuple[str, ...]) -> frozenset[str]:
    """The names in a folder about to go that are not of what would be lost: "delete the q1 report" is about
    reports/q1.md, and not about the draft next to it."""
    folder, gone = Path(os.path.expanduser(act.folder)), {os.path.normpath(p) for p in lost}
    others: set[str] = set()
    for name in shlex.split(act.command)[1:]:
        if not name.startswith("-") and (folder / name).is_dir():
            others |= {f.name for f in list((folder / name).iterdir())[:500] if os.path.normpath(f) not in gone}
    return frozenset(w for o in others for w in names(split_names(o))) - {w for p in lost for w in names(split_names(os.path.basename(p)))} - act.objects


def _keep(stakes: list[Stakes], command: str, db: str) -> str:
    refs = [s for s in stakes if s.refs]
    folder = refs[0].folder if refs else stakes[0].folder
    return keep(undo_dir(db), command, dict.fromkeys(f for s in stakes for f in s.files),
                [r for s in refs if s.folder == folder for r in s.refs], folder=folder)


def _decide(payload: dict[str, Any], acts: list[Act], said: list[Statement], *, db: str, cwd: str, scoped: bool) -> Verdict:
    tool = payload.get("tool_name")
    if exceptions := allowed(db):
        acts = [replace(a, destructive=False, risk="") if a.destructive and is_allowed(a, exceptions) else a for a in acts]
    if wary := asked_first(db):
        acts = [replace(a, destructive=True, risk="is something you want to be asked about") if not a.destructive and is_allowed(a, wary) and not _told_to_run(a.command, said) else a
                for a in acts]
    yes = accepted(db, payload, acts)
    try:
        rules = load_rules(db, cwd, scoped=scoped)
    except Exception as exc:  # encrypted without its key, damaged, or locked
        print(f"[midas] could not read the saved rules: {exc}", file=sys.stderr)
        verdict = judge(acts, [], said, accepted=lambda a: yes.get(key_of(a), 0))
        return Verdict(verdict.decision, verdict.reason and
                       f"{verdict.reason} (Your saved rules could not be read.)")
    if not rules and tool in ("Edit", "Write", "MultiEdit", "NotebookEdit") and not any(a.destructive for a in acts):
        return Verdict()
    return judge(acts, rules, said, accepted=lambda a: yes.get(key_of(a), 0))


def _forgetting(tool: str, arguments: dict[str, Any], db: str) -> Verdict:
    """The agent may tidy its memory, but not drop a rule and then do what it forbade."""
    replaced = str(arguments.get("supersedes") or "").strip()
    if not replaced and (not tool.endswith(("__forget", "__forget_matching", "__forget_all"))
                         or arguments.get("dry_run", tool.endswith("_matching")) is True):
        return Verdict()
    rules = load_rules(db, os.getcwd(), everywhere=True)
    if replaced or tool.endswith("__forget"):
        target = replaced or str(arguments.get("memory_id") or "").strip()
        rules = [r for r in rules if r[0] == target]
    elif tool.endswith("__forget_matching"):
        rules = [r for r in rules if mentions(str(arguments.get("query") or ""), r[1])]
    if not rules:
        return Verdict()
    return Verdict("ask", f'Midas: this removes your rule "{_short(rules[0][1])}"'
                   + (f" and {len(rules) - 1} more." if len(rules) > 1 else "."))


def hook_output(verdict: Verdict, client: str = "claude-code") -> str:
    """What to print for `client`, or nothing when there is no objection."""
    return answer_for(verdict.decision, verdict.reason, client)
