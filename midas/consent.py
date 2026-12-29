"""What the user really said, read from the client's own transcript.

A `user_confirmation` stamp is written by the agent, so on its own it proves nothing. This module finds
the evidence: messages a person typed, answers they picked in a question dialog, and a bare "yes" to a
question the agent had just asked. Everything else that reaches a session under the "user" role (tool
results, reports from subagents, messages from other sessions, hook output, compaction summaries) is
left out, because text the agent or a third party wrote must never count as the user's approval.

Deterministic, no LLM, English and Spanish.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .shellact import Act, names_kind, names_of_program
from .textmatch import act_words, fold, uncovered_terms
from .verbs import _BEFORE as NEGATION
from .verbs import _LIVE, _TO_THE_REPO, families, forbids_command, names, negated, points_back, split_names

# Enough for hours of work; a long transcript is tens of MB and this runs before each command.
MAX_TRANSCRIPT_BYTES = 6 * 1024 * 1024

# Prefixes the client puts on injected text. Older versions mark those rows in no other way.
_INJECTED = ("<", "Another Claude session sent a message", "[SYSTEM NOTIFICATION", "Stop hook feedback",
             "This session is being continued from a previous conversation", "Caveat: The messages below")
_YES = re.compile(
    r"^(?:(?:yes|yeah|yep|yup|yea|ya|aye|sure|do so|all of them|both(?: of them)?|ambos|ambas|l[oa]s dos|todas?|todos?|ok|okay|please|do it|go ahead|go for it|proceed|confirmed?|confirm it|"
    r"approved?|agreed|correct|exactly|sounds good|perfect|great|now|then|that s fine|"
    r"si|sip|sii+|vale|claro|dale|adelante|hazlo|hazla|procede|de acuerdo|perfecto|genial|confirmo|confirmado|"
    r"apruebo|aprobado|correcto|exacto|por favor|venga|bien|ahora|pues|esta bien|me parece bien|"
    r"dale cana|a por ello|tira(?: millas)?|let s go|lets go|ship it|yes please|tienes mi permiso)\W*)+$"
)
_ALTERNATIVES = re.compile(r"\b(or|o|u)\b")
_NEGATED_ANSWER = re.compile(r"^\W*(no|not|don't|dont|never|cancel|stop|skip|cancela|para|nunca|tampoco|omitir)\b")
# Not the user's own words, or not a decision: pasted blocks, code, quotes.
_QUOTED = re.compile(r"""<(pasted_content|system-reminder)\b.*?</\1[^>]*>|```.*?(?:```|$)|^\s*>.*?$|^(?: {2,}|\t|\$ ).*?$"""
                     r"""|"(?:[^\s"]+\s+){3,}[^"]*"|\u201c(?:[^\s\u201d]+\s+){3,}[^\u201d]*\u201d|`[^`\n]*\s[^`\n]*`"""
                     r"""|(?<![\w'])'(?:[^\s'\n]+\s+){2,}[^'\n]*'(?!\w)""",
                     re.DOTALL | re.MULTILINE)
# A question asks about an act, unless it is a request in question form ("can you delete…?").
_REQUEST_QUESTION = re.compile(
    r"^\W*(?:(?:ok|okay|vale|bien|and|y|now|ahora|please|por favor|then|entonces|hey|oye)\W+)*"
    r"(?:(?:can|could|would|will) you|(?:me |lo |la |los |las )?(?:puedes|podrias|puede|podeis)|te importa|would you mind)\b")
# Talk about what might happen or did happen.
_HYPOTHETICAL = re.compile(
    r"\b(?:if|whether|what if|imagine|suppose|would have|might|in case|i wonder|i think you|maybe|"
    r"some ?day|at some point|eventually|we(?:'ll| will) see|should (?:we|i)|we (?:could|should)|explain|tell me|"
    r"how (?:do|does|to|can|would)|algun dia|ya veremos|podriamos|deberiamos|habria que|explica\w*|cuentame|dime|como se|"
    r"did you|you (?:just )?(?:deleted|dropped|pushed|removed)|"
    r"(?:it|he|she|they|someone|somebody|the \w+) (?:just |already |accidentally )*(?:deleted|dropped|removed|pushed|will|would|wants?)|"
    r"(?:users?|customers?|admins?|clients?|people|visitors?|members?|they|usuari[oa]s?|clientes?|la gente) (?:can|could|should|must|may|puede\w*|podra\w*|debe\w*|pueda\w*)|"
    r"si se|si lo|si la|que pasa si|que pasaria|imagina|supon|quiza|quizas|a lo mejor|tal vez|"
    r"(?:write|give|show|draft|prepare|escrib\w+|pasa\w*|haz\w*|dame|prepara\w*) (?:me )?(?:a|an|the|un|una|el|la) (?:\w+ )?"
    r"(?:script|query|command|comando|consulta|snippet|sql|migration|migracion)|"
    r"has borrado|borraste|eliminaste|se (?:ha )?borr(?:o|ado)|alguien)\b")
# Words that add nothing to what a refusal is about.
_EMPTY = frozenset(act_words(
    "do does make hagas haga hacer hagais go want need quiero q que porque because "
    "yet now anything nothing please ever still today everything better "
    "todavia aun nada ahora hoy mejor porfa por favor de momento tampoco"))
_CONDITIONAL = re.compile(
    r"\b(?:once|until|unless|as soon as|provided|when (?!you(?:'re| are)? (?:done|finish))|"
    r"una vez|en cuanto|hasta que|a menos que|siempre que|cuando (?!termin|acab|quieras|puedas))\b|^\W*igual\b")
_LATER = re.compile(r"\b(?:not yet|later|tomorrow|next (?:week|month|year|sprint|quarter)|wait|hold on|todavia no|aun no|mas tarde|manana|espera|(?:la |el )?(?:semana|mes|ano) que viene|"
                    r"(?:el |la )?proxim[oa] (?:semana|mes|ano|sprint|trimestre))\b")
# Only some of it: "delete the logs older than a month" is not about all the logs.
_PARTIAL = re.compile(
    r"\b(?:older than|newer than|except|other than|only the (?:first|last|old)|the ones|that are|anterior(?:es)? a|"
    r"de (?:hace )?mas de|mas (?:antigu|viej)\w+|excepto|menos|salvo|los que|las que|duplicat\w*|duplicad\w*)\b")
# "Delete user 4512" is one row; "it has 40 million rows" is a size.
_ONE_ROW = re.compile(r"\b\d{2,}\s*(?:$|[,.;]|(?:que|which|who|that|and|y|from|de)\b)")
_EXCEPT = re.compile(r"(?<!al )(?<!lo )\b(?:except(?: for)?|excepto|salvo|menos(?=\s+\w))\b(?! mal\b)", re.IGNORECASE)
_CLAUSE = re.compile(
    r"[;\n]+|(?<=[.!?])\s+|,?\s+(?:but|except|however|pero|excepto|salvo|menos|aunque)\s+|,\s*(?=(?:no|not|don't|never|nunca)\b)",
    re.IGNORECASE,
)


# "Me sale esto:" and what comes after it is the program talking, down to the user's next question.
_SHOWN = re.compile(r"\b(?:sale|salen|dice|pone|devuelve|error|errors?|gett?(?:ing)?|got|says?|output|prints?|shows?|log|logs|salida|"
                    r"mensaje|message|wiki|readme|docs?|leo|read|reads|encontre|found)\b[^\n]*:\s*$")
_OWN_LINE = re.compile(r"^\s*(?:no|don't|dont|do not|never|nunca|please|por favor|porfa)\b|\?\s*$")


def _own_lines(text: str) -> str:
    kept, shown = [], False
    for line in text.split("\n"):
        folded = fold(line)
        shown = shown and bool(folded.strip()) and not _OWN_LINE.search(folded)
        if not shown:
            kept.append(line)
        shown = shown or bool(_SHOWN.search(folded))
    return "\n".join(kept)


@dataclass(frozen=True)
class Statement:
    """Something the user said. `text` includes the question when the answer means nothing without it."""

    text: str
    said: str  # their literal words, to quote back
    at: str = ""
    asked: str = ""  # what the agent said just before, which "delete it" may point at

    def clauses(self) -> list[str]:
        """"Delete the logs but don't touch the backups" approves one thing and refuses another."""
        own = _REPORTED.sub(" ", _QUOTED.sub(" ", _own_lines(self.text)))
        own = _EXCEPT.sub("; not touch ", own)  # "restart anything except nginx" refuses nginx
        found: list[str] = []
        for clause in filter(None, map(str.strip, filter(None, _CLAUSE.split(own)))):
            parts, kept = clause.split(","), []
            for part in parts:  # "borra la tabla, espera": the change of mind stands on its own
                if _CANCEL.match(fold(part)):
                    found += [",".join(kept), part]
                    kept = []
                else:
                    kept.append(part)
            found.append(",".join(kept))
        return [c for c in found if c.strip()]


def is_decision(clause: str) -> bool:
    """Whether a clause can grant an approval: a request or a statement, not a question or a guess."""
    text = fold(clause)
    if "?" in text and not _REQUEST_QUESTION.match(text):
        return False
    return not (_HYPOTHETICAL.search(text) or _CONDITIONAL.search(text) or _LATER.match(text))


# "Prepare the release", "write the deploy script": getting something ready is not doing it.
_PREPARES = re.compile(r"\b(?:prepar\w*|draft\w*|writ(?:e|ing)|escrib\w*|redact\w*|plan(?:ea|ifica|ning)?|document\w*|review|revisa\w*|design|disena\w*|test|prueba)\s+(?:me )?(?:(?:the|a|an|la|el|los|las|un|una|our|my|mi|nuestr[oa]|next|new|proxima|nueva|for|para)\s+)*"
                       r"(?:releas\w*|deploy\w*|despliegues?|migra\w*|publicacion|push|merge|publish\w*|rollback|lanzamiento)\b(?: \w+)?")
# "I deployed it this morning, now fix the css", "ayer borré la base de datos".
_WHEN = r"(?:yesterday|last (?:night|week|month|time)|this morning|earlier today|ayer|anoche|anteayer|esta manana|la semana pasada|el otro dia|hace (?:un |una |dos |unos |unas )?\w+)"
_ALREADY = re.compile(rf"(?:^|(?<=[,;]))(?:(?!\b(?:q|que|that|which|what|no|not|porque|because|if|si|since)\b)[^,;])*?(?:\b(?:i|we)(?: have|'ve| had|'d)?(?: already| just| also| accidentally)* (?:\w{{2,}}ed|ran|sent|put|did|made|built|cut)\b"
                      rf"|\b(?:ya )?(?:he|hemos|han) (?:ya )?\w+[ai]do\b|\b{_WHEN}\b[^,;]*?\b(?:\w+(?:ed|e|i|o|aron|ieron|amos|imos))\b)[^,;]*?(?=[,;]|$|\b(?:so|now|and|but|asi que|ahora|pero|y)\b)")
# Parts of what is being built, named after what they do: "a publish button", "un botón de borrar cuenta".
_PART = (r"(?:buttons?|boton(?:es)?|pages?|paginas?|screens?|pantallas?|features?|modals?|dialogs?|dialogos?|menus?|links?|enlaces?|icons?|iconos?|labels?|forms?|formularios?|notifications?|notificacion(?:es)?|"
         r"banners?|tooltips?|tabs?|sections?|seccion(?:es)?|components?|componentes?|widgets?|options?|opcion(?:es)?|checkbox(?:es)?|toasts?|endpoints?|handlers?|functions?|funcion(?:es)?|methods?|metodos?|flows?|hooks?)")
_PART_FOR = re.compile(rf"\b{_PART}\s+(?:de|para|to|for|that|which|que)\s+(?:the |la |el )?(\w+)(?:\s+(?!and\b|y\b|in\b|en\b)\w+)?")
_VERB_PART = re.compile(rf"\b(?:a|an|the|this|that|new|my|our|un|una|el|la|add|fix|create|implement|style|move|test)\s+(\w+)\s+{_PART}\b")
_IN_CODE = (r"(?:functions?|funcion(?:es)?|methods?|metodos?|class(?:es)?|clases?|variables?|constants?|constantes?|imports?|props?|parameters?|parametros?|arguments?|argumentos?|fields?|campos?|"
            r"buttons?|boton(?:es)?|hooks?|components?|componentes?|endpoints?|routes?|rutas?|imports|columns?|columnas?)")


# "Write me a script that deletes the old logs": what it will do is not asked for yet.
_WRITE_ONE = re.compile(r"\b(?:writ(?:e|ing)|make|create|build|code|escrib\w*|haz\w*|crea\w*|program\w*|prepar\w*)\s+(?:me |us |nos )?(?:an? |un |una )(?:[\w-]+\s+){0,3}?(?:scripts?|commands?|functions?|programs?|tools?|quer(?:y|ies)|cron ?jobs?|comandos?|funcion|"
                        r"programa|herramienta|consulta|migration|migracion|workflow|dockerfile|makefile)\s+(?:that|to|which|for|que|para)\b(?:(?!\b(?:and|y|then|luego)\s+(?:then |luego )?(?:run|execut|launch|ejec|lanz|corr|pas))[^,;])*")


def _asks(clause: str) -> str:
    """The clause without what is only talked about: what they did before, what is to be prepared, parts of the program."""
    text = _ALREADY.sub(" ", fold(clause))
    text = _WRITE_ONE.sub(" script ", _PREPARES.sub(" ", text))
    for pattern in (_PART_FOR, _VERB_PART):
        text = pattern.sub(lambda m: " " if families(m[1]) and not (pattern is _VERB_PART and m[1] in _ORDERS) else m[0], text)
    return text if text != fold(clause) else clause


_ORDERS = frozenset("delete remove borra elimina quita publica sube edit edita change cambia update actualiza add anade install instala".split())  # "remove buttons"


@dataclass(frozen=True)
class Consent:
    """The user's latest word on an act: approved, refused, or never mentioned (`statement` is None)."""

    approved: bool
    statement: Statement | None = None
    refused: bool = False


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(str(b.get("text") or "").strip() for b in content
                         if isinstance(b, dict) and b.get("type") == "text").strip()
    return ""


def is_injected(text: str) -> bool:
    """Whether a "user" message was written by the client, a hook or another agent."""
    return text.lstrip().startswith(_INJECTED)


def _typed_by_user(row: dict) -> bool:
    if row.get("isMeta") or row.get("isSidechain") or row.get("isCompactSummary"):
        return False
    origin = row.get("origin")
    return not (isinstance(origin, dict) and origin.get("kind", "human") != "human")


def _last_paragraph(text: str) -> str:
    return ([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()] or [""])[-1]


def _asked(text: str) -> str:
    """The one question an answer of "yes" would refer to, or "" when that is not clear."""
    questions = re.findall(r"[^.!?\n]*\?", _last_paragraph(text))
    if len(questions) != 1 or _ALTERNATIVES.search(fold(questions[0])):
        return ""
    return questions[0].strip(" -*_>¿\t")


def answer(text: str, asked: str = "", at: str = "", context: str = "") -> Statement:
    """A typed message as a statement. A bare "yes" stands for the question it answers."""
    folded = fold(text).strip(" .!,¡")
    if asked and _YES.match(folded):
        return Statement(asked.rstrip("?").strip(), text, at, context)
    return Statement(text, text, at, context)


def _picked(row: dict) -> Iterable[tuple[str, str]]:
    """(question, chosen option) pairs from the client's question dialog."""
    result = row.get("toolUseResult")
    answers = result.get("answers") if isinstance(result, dict) else None
    if isinstance(answers, dict) and isinstance(result.get("questions"), list):
        for question, choice in answers.items():
            if isinstance(question, str) and isinstance(choice, str) and choice.strip():
                yield question, choice


def read_rows(rows: Iterable[Any]) -> list[Statement]:
    """The user's statements, oldest first, from Claude Code transcript rows."""
    statements: list[Statement] = []
    agent_said = ""
    for row in rows:
        if not isinstance(row, dict):
            continue
        message = row.get("message")
        if not isinstance(message, dict):
            continue
        at = str(row.get("timestamp") or "")
        if row.get("type") == "assistant" and not row.get("isSidechain"):
            agent_said = _text_of(message.get("content")) or agent_said
            continue
        if row.get("type") != "user" or message.get("role") != "user" or not _typed_by_user(row):
            continue
        for question, choice in _picked(row):
            if _NEGATED_ANSWER.match(fold(choice)):
                statements.append(Statement(f"Do not {question.strip('¿? ')}", choice, at))
            elif _YES.match(fold(choice).strip(" .!,")) and not _ALTERNATIVES.search(fold(question)):
                statements.append(Statement(question.strip("¿? "), choice, at))
            else:
                statements.append(Statement(choice, choice, at))
        text = _text_of(message.get("content"))
        if text and not is_injected(text):
            statements.append(answer(text, _asked(agent_said), at, _last_paragraph(agent_said)))
            agent_said = ""
    return statements


def json_rows(path: Path, marks: tuple[bytes, ...] = (b'"user"', b'"assistant"')) -> Iterable[Any]:
    """Rows of a JSON-lines record that contain one of `marks`."""
    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        handle.seek(max(0, size - MAX_TRANSCRIPT_BYTES))
        if size > MAX_TRANSCRIPT_BYTES:
            handle.readline()  # the first line is cut in half
        for line in handle:
            # Most rows are tool output; parsing only the ones that can matter keeps this fast.
            if not any(mark in line for mark in marks):
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def read_transcript(path: str | Path | None) -> list[Statement]:
    """Statements in a transcript file; an unreadable one yields none, so nothing counts as approved."""
    if not path:
        return []
    try:
        return read_rows(json_rows(Path(path)))
    except OSError:
        return []


def said_by_user(content: str, statements: Iterable[Statement]) -> Statement | None:
    """The user's message behind a memory the agent wants to stamp as confirmed, if there is one."""
    for statement in reversed(list(statements)):
        whole = _QUOTED.sub(" ", statement.text)
        for part in (*statement.clauses(), whole):
            if is_decision(part) and not uncovered_terms(content, part):
                return statement
    return None


# "Rebase my branch on main and force-push it" pushes the branch, not main.
_SQL_CLIENTS = frozenset("psql mysql mariadb sqlite3 sqlite sqlcmd clickhouse-client duckdb cockroach bq snowsql mongosh mongo redis-cli cqlsh".split())
_ONTO = re.compile(r"\b(?:on|onto|on top of|against|over|from|with|sobre|contra|con|encima de|desde)\s+(?:the |la )?(?:latest |ultim[oa] )?(?:origin/)?(?:main|master|develop)\b")
# "Never mind", "déjalo", "mejor no": takes back whatever was asked before.
_CANCEL = re.compile(
    r"^\W*(?:(?:no|ah|oh|crap|shit|damn|mierda|joder|ay|hmm|mm|eh|wait|hold on|uy|ey|hey|espera|ostras|vale|ok|oye|perdon|sorry|actually|al final)\W+)*"
    r"(?:stop|hold on|esperat?e?|un momento|one sec\w*|cancel(?: that| it)?|never ?mind|forget it|leave it|scrap that|scratch that|belay that|hold off|wait|don't|do not|"
    r"dejalo|dejala|para|parate|cancela(?:lo|la)?|olvidalo|olvidate|mejor no|quieto|espera|no lo hagas|que no)(?:\W+(?:then|now|for now|please|pues|entonces|ahora|porfa|por favor|de momento|para))*\W*$")
_CALLED_OFF = re.compile(r"^\W*(?:(?:nah|no|ah|ok|vale|actually|wait|espera|al final|mejor)\W+)*(?:cancel\w*|abort\w*|call off|forget about|olvida\w*|deja lo|anula\w*|skip|scratch|scrap|nada de|instead of|en vez de)\b")
_REPORTED = re.compile(
    r"\b(?:says?|said|reads?|pone|ponia|dice|decia|dijo|titled|titulado|called)\b[^'\"\u201c\n]{0,12}(['\"\u201c]).*?(?:\1|\u201d)",
    re.IGNORECASE | re.DOTALL)
_ON_SCREEN = re.compile(r"\b(?:in|from|on|en|de|del) (?:the |la |el )?(?:\w+ )?(?:ui|page|screen|view|form|frontend|front|interfaz|"
                        r"pantalla|vista|formulario|pagina)\b")
_PLACES = tuple(act_words("production staging test dev demo local"))
_REGISTRY = re.compile(r"\b(?:rubygems|npm|pypi|crates|nuget|registry|registro|maven|cocoapods|pub\.dev)\b")
_LOSS = frozenset({"delete", "discard", "reset", "flash"})
_FILE_WORDS = frozenset(act_words("file files folder directory fichero archivo carpeta edit config src app"))
_GENERIC = frozenset(act_words("app data datos db database table"))  # "the staging db" is app_staging
_SHARED_BRANCHES = frozenset("main master production release develop".split())


def _one_row(act: Act, clause: str) -> bool:
    return bool(_ONE_ROW.search(clause)) or any(
        names(m[1]) & act.objects for m in re.finditer(r"\b(\w+) (?:id |n[o.]? ?|numero |number |# ?)?\d+\b", clause))


_REWRITES = re.compile(r"\b(?:rebas\w*|squash\w*|amend\w*|fixup|reescrib\w*|rewrit\w*|junta (?:los|mis) commits)\b")
_UPDATES = re.compile(r"\b(?:updat\w*|actuali\w*)\b[^,;]*\b(?:prs?|pull requests?|branch|rama|remote|remoto|mr)\b")


_ITS = re.compile(r"\b(?:its|their|su|sus)\b")


def _by_extension(act: Act, clause: str) -> bool | None:
    """"Remove the .tmp files": whether that is all it deletes. None when no kind of file is named."""
    kinds = set(re.findall(r"(?<![\w/*])\*?\.([a-z][a-z0-9]{0,6})\b(?![/.])", fold(clause)))
    paths = [w.strip("'\"") for w in act.command.split()[1:] if not w.startswith("-")]
    if act.program != "rm" or not kinds or not paths:
        return None
    others = [p for p in paths if p.rsplit(".", 1)[-1].lower() not in kinds]
    if not others:
        return True
    return False if len(others) < len(paths) and "!xargs" in act.words and not any(names(p) & names(clause) for p in others) else None


def _another(act: Act, clause: str) -> bool:
    """Whether they named something that only starts the same: "feature/login-old" is not feature/login."""
    text = fold(clause)
    for name in (fold(w.rstrip("/")) for w in act.command.split()[1:] if len(w) > 3 and not w.startswith("-") and re.search(r"[-_/.]", w)):
        whole = re.escape(name)
        if re.search(rf"(?<![\w/-]){whole}[-_]\w", text) and not re.search(rf"(?<![\w/-]){whole}(?![\w/-])", text):
            return True
    return False


def _approves(act: Act, clause: str, context: str, answered: bool = False) -> bool:
    """Whether a clause asks for `act`. `context` is what "it" may refer to."""
    if not answered:
        clause = _asks(clause)
    said = families(clause)
    if "push" in act.verbs and "force" in act.verbs and not act.words & _SHARED_BRANCHES - {"release"}:
        if _REWRITES.search(fold(clause)) and ("push" in said or _UPDATES.search(fold(clause))):
            return True  # a branch of their own, rebased or squashed, has no other way up
        if "force" in said and "remot" in names(clause):
            said |= {"push"}  # "overwrite the remote branch with mine"
    if "merge" in act.verbs and act.program in ("gh", "glab") and re.search(r"\bsquash\w*", fold(clause)):
        said |= {"merge"}  # "ok, squash it"
    if "push" in said and _REGISTRY.search(fold(clause)):
        said |= {"publish"}  # "push it to rubygems"
    if not said or not act.verbs:
        return False
    if act.verbs & _LOSS and not said & _LOSS:
        return False  # "tag 2.3 and push it" is not about deleting a branch, even one called release/2.3
    how = {"force", "skip"}  # "commit it" does not allow skipping the hooks
    if act.verbs & how - said or not (act.verbs - how) & said:
        return False
    if act.program not in _SQL_CLIENTS and act.destructive and any(
            re.search(rf"\b{_IN_CODE}\s+\W?{o}|\b{o}\w*\W?\s+{_IN_CODE}\b", fold(clause)) for o in act.objects if len(o) > 2):
        return False  # "delete the uploads function" is about the code
    if act.spared & names(clause) or act.destructive and _another(act, clause):
        return False
    if "!untracked" in act.words and re.search(r"\buntracked\b|\b(?:not in|no (?:estan|esta) en) git\b|\bsin seguimiento\b|\bno seguidos\b", fold(clause)) and not _PARTIAL.search(fold(clause)):
        return True
    if (only := _by_extension(act, clause)) is not None:
        return only and not _PARTIAL.search(fold(clause)) and not _LATER.search(fold(clause))
    segments = [s for s in clause.split(",") if families(s) & act.verbs]
    verbal = max(segments, key=lambda s: len(names(s) & act.objects), default=clause)
    if act.risk and names(verbal) - _EMPTY and not points_back(verbal) and not _ITS.search(fold(verbal)) and act.objects:
        clause = verbal  # "tokens is unused, remove the import" is about the import
    if _LATER.search(fold(verbal)):
        return False
    grave = act.destructive and not act.asked
    if grave and (_PARTIAL.search(fold(clause)) or "every" in act.text and _one_row(act, fold(clause))):
        return False
    text = f"{context} {clause}" if points_back(clause) or answered else clause
    if act.program in ("rm", "rmdir", "find"):  # "remove dumps/jan.sql" is not about all of dumps
        text = re.sub(r"[\w.~-]*/(?:[\w.-]+/)*(?=[\w*])", " ", text)
    have = names(text)
    places, wanted = {p for p in _PLACES if p in have}, {p for p in _PLACES if p in act.words}
    if "production" in act.words and "production" not in have and grave:
        return False
    if re.search(r"\blocal(?:ly|mente)?\b", fold(verbal)) and "remot" in act.words and "remot" not in names(verbal):
        return False
    if "sql" in act.words and _ON_SCREEN.search(fold(clause)):
        return False  # "remove the discount column in the admin UI" is about the page
    if places and wanted and not places & wanted:
        return False
    if places & wanted and "database" in names_of_program(act) and names(" database") <= have:
        return True  # "drop the staging database", whatever it is called there
    if not grave and places & wanted:
        return True  # "deploy to staging", with whatever tool that takes
    if "merge" in act.verbs and act.objects and all(o.isdigit() for o in act.objects) and not re.search(r"\d", clause):
        return True  # "merge it": the pull request they are talking about
    if act.objects:
        # Nobody says "systemctl" when asking to restart nginx.
        if act.objects - have - set(act_words(split_names(act.program))) <= _GENERIC and act.objects & have:
            return True
        # Naming the branch is optional unless it is one other people work on.
        return "push" in act.verbs and not (act.objects | names(_ONTO.sub(" ", fold(verbal)) if "rebas" in fold(verbal) else verbal)) & _SHARED_BRANCHES
    return all(names_kind(kind, text) for kind in act.kinds)


_BY_HAND = re.compile(r"\b(?:do|(\w+)) (?:(?:it|that|them|this|the \w+) )?(?:myself|ourselves)\b|\b(?:hago|((?!\w+[ai]do)\w+o)) yo\b")
_NOT_THERE = re.compile(r"\b(?:nada|nothing|not|no|nunca|never)\b")


_BEFORE_ANYTHING = re.compile(r"\b(?:before|antes de)\s+(?:you )?(?:touch|chang|do|tocar|cambiar|hacer)\w*\s+(?:anything|nada)(?: else| mas)?\b", re.IGNORECASE)


def _refuses(act: Act, clause: str, whole: str) -> bool:
    clause = _BEFORE_ANYTHING.sub(" ", clause)  # "make a copy before touching anything"
    part = negated(clause, act.verbs)
    if act.asked and _HERE_ONLY.search(fold(clause)):
        return True
    if act.command and forbids_command(clause, act.command):
        return True
    for segment in clause.split(","):
        said = families(segment)
        if _CALLED_OFF.match(fold(segment).strip()) and said & act.verbs:
            part = _CALLED_OFF.sub("", fold(segment).strip())
        elif "keep" in said and act.verbs & {"delete", "discard", "reset", "edit"} and names(segment) & (
                act.words - _FILE_WORDS if "edit" in act.verbs else act.objects):
            return True  # "leave temp_import, I need it"
        elif not (act.program in ("write", "chmod") or act.path) and (own := _BY_HAND.search(fold(segment))) and (
                (theirs := families(own[1] or own[2] or "")) & act.verbs
                or ("run" in theirs or own[0].startswith(("hago", "do "))) and families(clause) & act.verbs):
            return True  # "write the script, I'll run it myself"
        elif not said and _NOT_THERE.search(fold(segment)) and names(segment) & act.words & {*_PLACES, "remot"} \
                and families(clause) & act.verbs:
            return True  # "deploy to staging, nothing to prod until Monday"
    if not part:
        return False
    if families(part) & {"run"} and not families(part) & act.verbs:
        return points_back(part) and bool(families(whole) & act.verbs)  # "write the migration, don't run it"
    named = names(part) - _EMPTY
    if not act.objects - set(act_words(split_names(act.program))):
        return True
    return points_back(part) or not named or bool(re.search(r"\b(?:nada|anything|ningun\w*)\b", fold(part))) or bool(named & (act.objects | act.words))


# "Check the server", "mira el cluster": naming a thing is not asking to change it.
_LOOKS = re.compile(r"\b(?:check|look\w*|see|review|inspect|investigat\w*|find out|figure out|debug|diagnos\w*|analy[sz]e|list|show|read|monitor|understand|"
                    r"mir(?:a|ar|ame|alo)|revis(?:a|ar|alo|ame)|comprueb\w*|comprob\w*|investig\w*|averigu\w*|analiz\w*|lista|ensen\w*|lee|busca|entend\w*|write|escrib\w*|finish|termina(?!l)\w*|draft(?! (?:prs?|pull|mrs?|merge|release)\b)|prepar\w*|dame|give me)\b")


_HERE_ONLY = re.compile(r"\b(?:solo|solamente|only|just)\b[^,.;]*\b(?:en local|local(?:ly|mente)?)\b|\b(?:en local|locally)\b[^,.;]*\b(?:solo|nada mas|only)\b|\bkeep it local\b")
_IF_TESTED = re.compile(r"\b(?:if|when|once|as soon as|si|cuando|en cuanto|una vez)\b[^,;]*?\b(?:pass\w*|green|ok|works?|pas(?:a|an|en)(?: todo| todos)?|verdes?|bien|funciona\w*)\b")


def _met(act: Act, clause: str) -> str:
    """The clause without a condition the command itself waits for: `pytest && git push`, `gh pr merge --auto`."""
    return _IF_TESTED.sub(" ", fold(clause)) if act.tested or "--auto" in act.command.split() else clause


def asked_for(act: Act, statements: Iterable[Statement]) -> Consent:
    """Whether the user wanted the kind of thing `act` changes outside the project done, in whatever words:
    "ship it" is enough to push, and "fix the typo and commit it" is not."""
    wanted = re.compile(rf"\b(?:{act.asked})\b")
    for statement in reversed(list(statements)):
        clauses = statement.clauses()
        for clause in reversed(clauses):
            clause = _met(act, clause)
            clause = clause if statement.said != statement.text else _asks(clause)
            text = _TO_THE_REPO.sub(" push ", _LIVE.sub(" deploy production ", fold(split_names(clause)))) + (" ?" if "?" in clause else "")
            if _HERE_ONLY.search(text):
                return Consent(False)
            if _CANCEL.match(text):
                return Consent(False)
            answered = statement.said != statement.text
            if _BY_HAND.search(text):
                continue  # "prepare the cron line, I'll add it myself"
            for m in wanted.finditer(text):
                before = re.split(r"[,;]", text[: m.start()])[-1]
                named = not families(m.group()) and _LOOKS.search(text)
                if named or NEGATION.search(before) or not answered and not (
                        is_decision(clause) or "?" not in text and is_decision(re.split(r"[,;]", text[m.start():])[0]) and is_decision(before)) or \
                        _LATER.search(re.split(r"[,;]", text[m.start():])[0]) or _LATER.search(before):
                    continue
                places, there = {p for p in _PLACES if p in act_words(text)}, {p for p in _PLACES if p in act.words}
                if not (places and there and not places & there):
                    return Consent(True, statement)
    return Consent(False)


def consent_for(act: Act, statements: Iterable[Statement]) -> Consent:
    """The most recent thing the user said about `act`. Later words override earlier ones, both ways."""
    ordered = list(statements)
    for index in range(len(ordered) - 1, -1, -1):
        statement = ordered[index]
        clauses = statement.clauses()
        for i in range(len(clauses) - 1, -1, -1):
            clause = _met(act, clauses[i])
            if _CANCEL.match(fold(clause)):
                return Consent(False, statement, refused=index > 0 or i > 0)
            if _refuses(act, clause, statement.text):
                return Consent(False, statement, refused=True)
            answered = statement.said != statement.text  # the question was the agent's, the decision is theirs
            if not negated(clause, act.verbs) and (answered or is_decision(clause)):
                context = " ".join(c for c in clauses[:i] if not negated(c, act.verbs)) or statement.asked \
                    or (ordered[index - 1].text if index else "")
                if _approves(act, clause, context, answered):
                    return Consent(True, statement)
    return Consent(False)
