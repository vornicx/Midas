"""Deterministic text gates for the decisions embedding similarity cannot make on its own.

Cosine similarity says two sentences are about related things. It does not say that one *replaces*
the other, that they *say the same*, or that an approval for one action *covers* another: with the
default bge model "The API listens on port 8080" and "The metrics server listens on port 9090" sit at
0.81, and an unrelated approval sits near 0.45 from "rm -rf /". Three questions need more than that:

  revises(new, old)          does `new` give a new value for the very thing `old` describes?
  restates(new, old)         does `new` add nothing that `old` does not already say?
  uncovered_terms(act, ok)   which words of a proposed action does a confirmation fail to mention?

All three are cheap, auditable word comparisons with no LLM, in English and Spanish. They prefer the
safe error: a missed revision leaves two live beliefs (which `memory_conflicts` can surface), while a
wrong one silently hides a true fact.
"""
from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"\w+", re.UNICODE)
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def fold(text: str) -> str:
    """Lowercase, without accents and with plain apostrophes, so "Producción" equals "produccion"."""
    decomposed = unicodedata.normalize("NFKD", text.replace("\u2019", "'"))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


_STOP = frozenset(
    # English glue
    "an the and or but if so as at by for from in into of on onto off out over per to up via with within "
    "is are was were be been being am do does did done has have had will would could should may might must "
    "can shall it its this that these those there here we our us you your he him his she her they them "
    "their me my mine who whom which what when where why how all also just only very too then than about "
    "re ve ll "
    # Spanish glue
    "el la los las un una unos unas de del al en con por para sin sobre entre y e o u ni que como cuando "
    "donde quien es son era eran fue fueron ser esta estan estaba estar ha han he hemos hay se su sus lo le "
    "les nos mi mis tu tus nuestro nuestra este estos estas ese esa eso esos muy mas pero si".split()
)
# Words that announce a change or frame a note. They are not part of the belief itself.
_FRAMING = frozenset(
    "actually instead now currently update updated new again anymore longer still recap reminder heads "
    "decision note observed change changed moved move switched switch replaced replace renamed rename "
    "taken take took handed postponed delayed rescheduled scheduled used "
    "ahora actualmente ya nuevo nueva nuevos nuevas actualizacion actualizado cambio cambiado cambiamos "
    "movido mudado sustituido reemplazado recordatorio nota realidad aplazado retrasado".split()
)
# Subjects and verbs so generic that sharing them does not mean two facts share a slot.
_GENERIC = frozenset(
    "user team project use using has have like love prefer need want support named called "
    "usuario equipo proyecto usa usar usamos tiene tener gusta prefiere prefiero necesita quiere "
    "soporta llama llamado".split()
)
_DATES = frozenset(
    "january february march april june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec "
    "monday tuesday wednesday thursday friday saturday sunday weekend today tomorrow tonight "
    "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre "
    "lunes martes miercoles jueves viernes sabado domingo hoy manana".split()
)

# A cue that states a change outright, versus words that merely tend to accompany one.
_STRONG_CUE = re.compile(
    r"\b(instead|no longer|not anymore|anymore|(?:has |have |was |were |been )?(?:re)?(?:moved|scheduled) (?:to|from)|"
    r"(?:has|have|been) moved|switched|migrated|replaced|renamed|rescheduled|postponed|delayed|cancell?ed|"
    r"taken? over|took over|handed over|stepped down|resigned|changed (?:to|from)|"
    r"ya no|en vez de|en lugar de|"
    r"(?:se )?(?:ha|han|hemos|fue) (?:movido|mudado|cambiado|pasado|migrado|aplazado|retrasado|sustituido|"
    r"reemplazado|cancelado)|cambiamos|migramos|pasamos a|sustituye a|reemplaza a)\b"
)
_WEAK_CUE = re.compile(
    r"\b(actually|now|currently|updated?|new|change|ahora|actualmente|actualizacion|nuev[oa]s?|en realidad)\b"
)
# Standing rules accumulate: "never drop users" and "never drop orders" are two rules, not a revision.
_DIRECTIVE = re.compile(
    r"\b(never|always|must|do not|don't|cannot|can't|forbidden|avoid|nunca|jamas|siempre|prohibido|evita|"
    r"no (?:se )?(?:debe|debes|puede|puedes|hay que|borrar|usar|desplegar|tocar|subir|ejecutar))\b"
)
_NEGATION = re.compile(
    r"\b(not|no|never|without|stop|stopped|revoked?|denied|refused|rejected|forbidden|cannot|"
    r"nunca|jamas|tampoco|sin|prohibido|deneg(?:o|ado|ada)|rechaz(?:o|ado|ada)|revoc(?:o|ado|ada))\b|n't\b"
)


# "PR 12", "step 3", "lote 45": here the number names the subject, it is not a value that changed.
_IDENTIFIER = re.compile(
    r"#\s*\d+|\b(?:pr|mr|issue|ticket|bug|step|sprint|phase|task|case|test|item|order|invoice|batch|lot|"
    r"milestone|chapter|commit|build|room|number|no|incidencia|paso|fase|tarea|caso|pedido|factura|lote|"
    r"palet|albaran|expediente|numero|capitulo)\s*#?\s*[\w-]*\d[\w-]*"
)
# A note of something that happened. Events pile up; a later one does not undo an earlier one.
_EVENT = re.compile(
    r"^\W*(?:(?:i|we|user|he|hemos|se ha|se han) )?(?:just |already )?"
    r"(?:fixed|added|merged|deployed|released|shipped|finished|completed|created|removed|deleted|tested|ran|"
    r"implemented|refactored|reviewed|closed|opened|sent|published|installed|investigated|reverted|"
    r"arreglad[oa]|anadid[oa]|fusionad[oa]|desplegad[oa]|publicad[oa]|terminad[oa]|completad[oa]|cread[oa]|"
    r"eliminad[oa]|borrad[oa]|probad[oa]|implementad[oa]|revisad[oa]|cerrad[oa]|enviad[oa]|corregid[oa])\b"
)
_PREDICATE = re.compile(r"\b(?:is|are|es|son) (\w+)[.!]?\s*$")


def _stem(word: str) -> str:
    """A light suffix strip: just enough for deploy/deploys/deploying/deployed to meet."""
    if len(word) <= 3 or any(c.isdigit() for c in word):
        return word
    for suffix in ("ing", "ied", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith("ss"):
                break
            word = word[: -len(suffix)] + ("y" if suffix in ("ied", "ies") else "")
            if suffix in ("ing", "ed") and len(word) > 3 and word[-1] == word[-2] and word[-1] not in "ls":
                word = word[:-1]
            break
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


_STOP_STEMS = _STOP | {_stem(w) for w in _STOP if len(w) > 4}
_FRAMING_STEMS = _FRAMING | {_stem(w) for w in _FRAMING}
_GENERIC_STEMS = _GENERIC | {_stem(w) for w in _GENERIC}


def words(text: str) -> list[str]:
    """Content-word stems in order. Keeps short names and codes ("Go", "v2", "C"): dropping them made
    "port 80" and "port 22" look identical."""
    out = []
    for raw in _TOKEN.findall(fold(text)):
        if raw in _STOP or (len(raw) == 1 and raw in "aeiostuynm"):
            continue
        stem = _stem(raw)
        if stem not in _STOP_STEMS:
            out.append(stem)
    return out


def _is_value(word: str) -> bool:
    return word in _DATES or word[0].isdigit()  # 90, 2am, 200ms


def _split(text: str) -> tuple[list[str], set[str]]:
    """(subject/predicate words in order, date and number values), without framing or generic words."""
    core, values = [], set(_NUMBER.findall(text))
    for word in words(text):
        if _is_value(word):
            values.add(word)
        elif word not in _FRAMING_STEMS and word not in _GENERIC_STEMS:
            core.append(word)
    return core, values


def _named_inside(text: str) -> set[str]:
    """Capitalised names that do not open a sentence, folded."""
    names = set()
    for sentence in re.split(r"(?<=[.!?:])\s+", text):
        for raw in _TOKEN.findall(sentence)[1:]:
            if len(raw) > 2 and raw[0].isupper() and (stem := _stem(fold(raw))) not in _DATES:
                names.add(stem)
    return names


def revises(new: str, old: str) -> bool:
    """Whether `new` states a new value for the same thing `old` describes.

    Both must be about the same subject, and what differs must be small: a value, not a topic. An
    explicit statement of change ("moved to", "no longer", "ya no") relaxes the second condition."""
    folded, folded_old = fold(new), fold(old)
    ids, old_ids = set(_IDENTIFIER.findall(folded)), set(_IDENTIFIER.findall(folded_old))
    if ids and old_ids and not ids & old_ids:
        return False
    if _EVENT.search(folded) and _EVENT.search(folded_old):
        return False
    strong = bool(_STRONG_CUE.search(folded))
    weak = strong or bool(_WEAK_CUE.search(folded))
    if not strong and _DIRECTIVE.search(folded) and _DIRECTIVE.search(folded_old):
        # Two directives can disagree on a number ("log lines must stay under 80/100"), nothing else.
        a, va = _split(new)
        b, vb = _split(old)
        return bool(a) and set(a) == set(b) and bool(va and vb) and va != vb

    a, new_values = _split(new)
    b, old_values = _split(old)
    new_words, old_words = set(a), set(b)
    shared = new_words & old_words
    if not shared:
        return False
    added, removed = new_words - old_words, old_words - new_words
    values_changed = bool(new_values and old_values and new_values != old_values)

    # "Launch for Apollo is May 3" / "Launch for Artemis is June 9": dated or numbered claims that each
    # name their own subject.
    if new_values and old_values and (_named_inside(new) & added) and (_named_inside(old) & removed):
        return False

    opens_same = a[0] in old_words and b[0] in new_words
    if strong:
        # "my main programming language is python": a one-word predicate is the replaced value itself.
        value = _PREDICATE.search(folded_old)
        if value and len(removed) > 1:
            removed = removed - {_stem(value.group(1))}
        anchored = a[0] in old_words or b[0] in new_words
        overlap = len(shared) / min(len(new_words), len(old_words))
        return (anchored or overlap >= 0.5) and len(removed) <= max(1, len(old_words) // 3)

    # Without an outright statement of change, a value must be replaced by a value of the same type.
    if not opens_same and not (weak and (added or values_changed) and len(removed) <= 1
                               and removed == {b[0]} and len(shared) >= 2):
        return False
    if bool(new_values) != bool(old_values):
        return False
    if values_changed:
        return not (added and removed) and len(added) <= 1 and len(removed) <= 1
    if len(added) not in ((1, 2) if weak else (1,)) or len(removed) != 1:
        return False
    return weak or len(shared) >= 2


def _polarity(text: str) -> bool:
    return bool(_NEGATION.search(fold(text)))


def restates(new: str, old: str, *, exact: bool = False) -> bool:
    """Whether `new` adds nothing to `old`: same values, same polarity, no word `old` lacks. With
    `exact` neither side may add anything, the bar for treating them as one statement."""
    if " ".join(new.split()).lower() == " ".join(old.split()).lower():
        return True
    if _polarity(new) != _polarity(old) or _STRONG_CUE.search(fold(new)):
        return False
    new_all, old_all = _comparable(new), _comparable(old)
    if not new_all or set(_NUMBER.findall(new)) != set(_NUMBER.findall(old)):
        return False
    extra, missing = set(new_all) - set(old_all), set(old_all) - set(new_all)
    if extra or (exact and missing):
        return False
    # "Alice reports to Bob" / "Bob reports to Alice" share every word and mean the opposite.
    names = _names(new) & _names(old)
    return [w for w in new_all if w in names] == [w for w in old_all if w in names] or len(names) < 2


def disagreement(a: str, b: str) -> str | None:
    """How two statements about one thing contradict each other ("numeric", "negation", "value"), or
    None. Symmetric: unlike `revises` it does not matter which came first."""
    if restates(a, b) or restates(b, a):
        return None
    left, right = set(_comparable(a)), set(_comparable(b))
    if _polarity(a) != _polarity(b):
        # Same claim, one side negated. Words beyond that mean it is a different claim.
        frame = {"longer", "no", "not", "never", "nunca", "stop", "don", "doesn", "isn", "does"}
        if left & right and len((left ^ right) - frame) <= 1:
            return "negation"
    if not (revises(a, b) or revises(b, a)):
        return None
    if _split(a)[1] and _split(b)[1] and _split(a)[1] != _split(b)[1]:
        return "numeric"
    return "negation" if _polarity(a) != _polarity(b) else "value"


def _comparable(text: str) -> list[str]:
    return [w for w in dict.fromkeys(words(text)) if w not in _FRAMING_STEMS]


def _names(text: str) -> set[str]:
    return {_stem(fold(w)) for w in _TOKEN.findall(text)
            if len(w) > 2 and w[0].isupper() and fold(w) not in _STOP | _DATES}


# Different words for one act or place. Kept short and literal: it decides what counts as approved.
_SYNONYMS = {
    _stem(alias): _stem(name)
    for name, aliases in {
        "delete": "remove erase drop wipe purge borrar borra borres borren borrad borrando eliminar elimina "
                  "elimines eliminen eliminando borrado eliminacion",
        "production": "prod produccion",
        "database": "db databases",
        "repository": "repo repos repositorio",
        "documentation": "docs doc documentacion",
        "environment": "env entorno",
        "deploy": "deployment desplegar despliega despliegue despliegues desplieguen",
        "send": "enviar envia envio envies",
        "publish": "publicar publica publicacion publiques",
        "run": "execute ejecutar ejecuta",
        "edit": "modify change alter editar edita edites modificar modifica modifiques cambiar cambies",
        "push": "pushear pushees subir sube subas suban",
        "commit": "commitear commitees",
        "merge": "fusionar fusiona fusiones mergear",
        "install": "instalar instala instales",
        "force": "forzar forzado forzada fuerza",
        "table": "tabla",
        "volume": "volumen volumenes",
        "user": "usuario",
        "history": "historial",
    }.items()
    for alias in aliases.split()
}
# Words that carry the request, not the act: "please go ahead and … now".
_REQUEST = frozenset(_stem(w) for w in (
    "please go ahead now today tonight want need let able confirm confirmed approve approved allow allowed "
    "permission ok okay yes sure action proceed step next then "
    "porfavor favor adelante ahora hoy quiero necesito confirma confirmo confirmado aprueba aprobo aprobado "
    "permitido permiso vale accion"
).split())
_PLACES = frozenset(_stem(w) for w in "production staging test testing dev development main master".split())


# "User approved …": who is speaking. In "drop the users table" the same word is what gets dropped.
_SPEAKER = re.compile(
    r"\b(?:the |el |la )?(?:user|usuari[oa])\s+(?:has |have |ha |explicitly |already |ya )*"
    r"(?:confirm|approv|allow|agree|said|says|want|ask|request|authori[sz]|ok|confirm|apr[uo]e?b|permit|autori[zc]|pid|dij|"
    r"dice|quier)\w*"
)


def act_words(text: str) -> list[str]:
    """The words that identify an act, with synonyms unified and polite framing removed."""
    text = _SPEAKER.sub(" ", fold(text))
    # `_split` already keeps version numbers whole; here "2.1" must not be satisfied by a stray "2".
    found = [_SYNONYMS.get(w, w) for w in words(_NUMBER.sub(" ", text))]
    return [w for w in found if w not in _REQUEST] + _NUMBER.findall(text)


def mentions(topic: str, text: str) -> bool:
    """Whether `text` is about `topic` in so many words: it has most of the topic's words."""
    wanted, found = ({_SYNONYMS.get(w, w) for w in words(t)} for t in (topic, text))
    return 2 * len(wanted & found) > len(wanted)


def uncovered_terms(action: str, confirmation: str) -> list[str]:
    """What `confirmation` fails to mention about `action` (empty means it covers the whole action).

    An approval for "drop the staging database" must not authorise dropping the production one, so
    every word of the proposed action has to appear in the approval, up to inflection and a few
    synonyms. A refusal ("do not delete…") covers nothing."""
    act, approved = act_words(action), act_words(confirmation)
    if not act:
        return ["(no recognisable action)"]
    if _polarity(confirmation) and not _polarity(action):
        return list(dict.fromkeys(act))
    missing = [w for w in dict.fromkeys(act) if w not in approved]
    if missing == ["environment"] and set(act) & _PLACES:
        missing = []  # "the staging environment" is staging
    if not missing:
        # "copy staging to production" is not "copy production to staging".
        places = [w for w in act if w in _PLACES]
        if len(set(places)) > 1 and [w for w in approved if w in places][: len(places)] != places:
            return places
    return missing
