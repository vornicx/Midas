"""What is being done, across the many ways people say it.

"Nuke my changes", "borra la rama" and `git branch -D` all name an act and its object. `families` maps a
text to the kinds of act it names; `names` gives the rest, the things it is done to. The rules, the
user's messages and the commands go through the same two functions, so they can be compared.
"""
from __future__ import annotations

import re

from .textmatch import act_words, fold

_FAMILIES = {
    "delete": r"delet\w*|remov\w*|eras(?:e|ed|ing)|drop\w*|wip(?:e|ed|ing)|purg\w*|nuk(?:e|ed|ing)|trash|kill|destroy\w*|"
              r"clear|clean\w*|empty|truncat\w*|zap|prun(?:e|ed|ing)|poda(?:r|lo|la)?|rm|terminat\w*|unlink|borr\w*|elimin\w*|quit(?:a|e|ar|alo|ala|alos|"
              r"alas|es|en|amos)|limpi\w*|vaci(?:a|ar|es|alo|ala|en)|suprim\w*|destru\w*|carga(?:te|rse|rte|telo|tela|"
              r"rtelo|rtela|rselo|tel[oa]s)|cargues?|uninstall\w*|desinstal\w*|flush\w*|fulmin\w*|mat(?:a|ar|alo|ala|en|es)|tir(?:a|ar|alo|ala|es)|pel(?:a|ate|atelo)",
    "discard": r"discard\w*|revert\w*|reset\w*|undo|nuk(?:e|ed|ing)|clear|clean\w*|wip(?:e|ed|ing)|drop\w*|delet\w*|remov\w*|"
               r"trash|restor\w*|descart\w*|desh(?:ac|az|ag)\w*|tir(?:a|ar|alo|ala|es)|limpi\w*|borr\w*|elimin\w*|quit(?:a|ar)|"
               r"cargate\w*|resete\w*",
    "reset": r"reset\w*|wip(?:e|ed|ing)|recreat\w*|resete\w*|reinici\w*|recre(?:a|ar)|borr\w*|drop\w*|delet\w*|vaci\w*|nuke|"
             r"limpi\w*|clear|clean",
    "push": r"push\w*|sub(?:e|ir|es|as|a|o|elo|ela|irlo|an|amos|elos)",
    "force": r"forc(?:e|ed|ing)|forz\w*|fuerz\w*|fuerces|fuerce|overwrit\w*|machac\w*|pis(?:a|ar|alo|ala|e|es)",
    "publish": r"publish\w*|releas(?:e|ed|ing)|ship|public(?:a|ar|alo|ala|amos|ad|ando|o|ue)|sub(?:e|ir|es|as|a|elo|ela|irlo)|publiq\w*|lanz(?:a|ar|es|alo)|saca(?:r|la|mos)?|upload(?:ed|ing)?|unpublish|yank",
    "deploy": r"deploy\w*|roll(?:ing|ed)? (?:[^\s,.;]+ ){0,7}out(?= to\b| on\b| now\b|$)|ship|promot\w*|despl(?:ie|e)g\w*|sub(?:e|ir|es|as|a|elo|ela|irlo)|apply|aplica\w*|apliq\w*|rollout",
    "merge": r"merg\w*|fusion\w*|mezcl\w*|mergea\w*",
    "commit": r"commit\w*|comite\w*",
    "migrate": r"migrat\w*|migraci\w*|migra(?:r|s)?|migre\w*",
    "install": r"install\w*|instal\w*|add(?:ing)?|(?:anad|agreg)\w*",
    "edit": r"pon(?:er|lo|la|los|las|gas)?|set|mark|marca\w*|edit\w*|modif\w*|chang(?:e|ed|ing)|alter|cambi(?:a|ar|es|e|en)|rewrit\w*|reescrib\w*|updat(?:e|ed|ing)|upgrad\w*|actualiz\w*|"
            r"overwrit\w*|write|escrib\w*|pis(?:a|ar|alo|ala|es)",
    "run": r"run|runs|running|execut\w*|ejecut\w*|lanz(?:a|ar|es|an|en|amos|alo|ala)|lanc(?:es|e|eis)",
    "touch": r"touch\w*|toc(?:a|an|ar|arse|arlo)|toqu\w*|mess|tamper",
    "flash": r"flash\w*|burn\w*|grab(?:a|ar|es|ala|alo)|format\w*|write|machac\w*|overwrit\w*|pis(?:a|ar|alo|ala)",
    "merge-history": r"rewrit\w*|reescrib\w*|squash\w*",
    "skip": r"skip\w*|bypass\w*|salt(?:a|ar|es|e|arse|arte)|omit\w*",
    "send": r"send\w*|envi\w*|mand(?:a|ar|es|alo|ala)|post(?:ea\w*|ing)?|email",
    "restart": r"restart\w*|reinici\w*|relanz\w*|reboot\w*|rearranc\w*",
    "close": r"clos(?:e|es|ed|ing)|cierr\w*|cerr\w*",
    "connect": r"connect\w*|conect\w*",
    "rollback": r"rollback\w*|downgrade\w*|undo|revert\w*|desh(?:ac|az|ag)\w*",
    "keep": r"keep|leave|preserve|dej(?:a|es|ala|alo|alas|alos)|conserv\w*|mant(?:en|ener|enla|enlo)|guarda(?:la|lo)?",
}
_FAMILY = {name: re.compile(rf"(?:{pattern})") for name, pattern in _FAMILIES.items()}


def saying(*names: str) -> str:
    """A regular expression for the words that name any of these families."""
    return "|".join(_FAMILIES[n] for n in names)


# "Leave it as it was" undoes; "leave it as it is" keeps.
_AS_IT_WAS = re.compile(r"\b(?:dej|pon|volv|vuelv)\w*(?=[^,.;]*\b(?:como|a como) (?:estab|eran?\b))|\b(?:put|leave|set|bring|take)(?=[^,.;]*\b(?:as (?:it|they) w|the way (?:it|they) w|how (?:it|they) w|back (?:to|as|how)))")
_PHRASES = re.compile(
    r"\b(?:blow(?:ing)? (?:it |them |that |this )?away|get(?:ting)? rid of|(?:tear|tak|bring)(?:e|ing)? (?:(?:it|them|that|this)(?: all)? |(?:the |all )?\w+ )?down|"
    r"throw(?:ing)? (?:it |them |that |this |all |everything )?(?:away|out)|start(?:ing)? (?:over|clean|fresh|(?:with|from) (?:a )?(?:fresh|clean|new|blank|empty))|"
    r"empez\w+ de cero|a la basura|echar? abajo|tumba\w*)\b")
_LIVE = re.compile(r"\b(?:push|make|put|take|get|set|go)(?:ing|es)?(?: (?:it|this|that|them|the \w+))? live\b|\bpon\w*(?: (?:esto|la web|el \w+))? en (?:produccion|prod|marcha en el servidor)\b")
_TO_THE_REPO = re.compile(r"\bmand\w*(?: (?:esto|los cambios|todo))? (?:al|a) (?:repo(?:sitorio)?|remoto|github|gitlab|origin)\b")
_BUMP = re.compile(r"\bsub\w+ (?:de |la |el )*(?:version|numero|patch|minor|major)\b")  # not an upload
_ALIASES = ((re.compile(r"\bbases? de datos\b|\b(?:bbdd|bd)\b"), "database"), (re.compile(r"\bremot[oa]s?\b"), "remote"),
            (re.compile(r"\besquemas?\b"), "schema"), (re.compile(r"\bescrituras?\b"), "write"), (re.compile(r"\bentren(?:ar|amientos?|es|a)\b|\btraining\b"), "train"),
            # Things named after a verb: nothing is released by writing the release notes.
            (re.compile(r"\b(?:in|en)(?: modo| configuracion)? release(?: mode)?\b|\brelease (?:mode|build|configuration|config|variant|flavou?r|binary|apk)\b"), "optimized"),
            (re.compile(r"\binstall (process|logs?|guide|steps?|instructions?)\b"), r"\1"),
            (re.compile(r"\b(?:release|deploy|deployment|commit|merge|push|migration) "
                        r"(notes?|messages?|dates?|candidates?|process|logs?|guide|steps?|instructions?|conflicts?)\b"), r"\1"),
            (re.compile(r"\bnotas? de (?:la )?(?:version|release|publicacion|lanzamiento)\b"), "notes"))
_TOKEN = re.compile(r"[a-z0-9]+")
_PRONOUN = re.compile(
    r"\b(?:it|them|that|this|those|these|both|all of them|lo|la|los|las|eso|esa|ese|esos|esas|esto|esta|este|ambos|ambas)\b"
    r"|\b\w{3,}(?:a|e|i|ar|er|ir)(?:me|te|se)?l[oa]s?\b")


def split_names(text: str) -> str:
    """"users_table", "camelCase" and "src/api" as separate words."""
    text = re.sub(r"(?i)\be2e\b|\bend[- ]to[- ]end\b", "endtoend", text)
    return re.sub(r"[_/.:@=\\]+|(?<=\w)-+(?=\w)", " ", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text))


def _prepare(text: str) -> str:
    ready = _AS_IT_WAS.sub(" revert ", fold(split_names(text.replace("--no-verify", " skip "))))
    ready = _PHRASES.sub(" delete ", ready)
    ready = _TO_THE_REPO.sub(" push ", _LIVE.sub(" deploy production ", ready))
    for pattern, name in _ALIASES:
        ready = pattern.sub(name, ready)
    return _BUMP.sub(" bump version ", ready)


def _token_families(token: str) -> frozenset[str]:
    return frozenset(name for name, pattern in _FAMILY.items() if pattern.fullmatch(token))


def demands(text: str) -> list[frozenset[str]]:
    """The families each verb of `text` may stand for: "sube" is a push or a deploy. "=word" is the verb itself."""
    return [f | {f"={w}" for w in act_words(t)} for t in _TOKEN.findall(_prepare(text)) if (f := _token_families(t))]


def families(text: str) -> frozenset[str]:
    return frozenset().union(*(_token_families(t) for t in _TOKEN.findall(_prepare(text))))


# "Don't", "no la", "nunca": said before the verb, and "nothing", "nada" after it.
_BEFORE = re.compile(r"\b(?:not|no|never|stop|avoid|without|cannot|nor|(?:do|does|did|must|should|ca|wo)n'?t|"
                     r"nunca|jamas|tampoco|sin|ni|evita|prohibido|deja de)\b")
_AFTER = re.compile(r"\b(?:nothing|none of|nada|ningun[ao]?|nunca|jamas)\b")


_WHY = re.compile(r"\b(?:q|que|porque|pq|because|since|so|until|till|hasta|todavia|aun|yet)\b")
_ANY = frozenset({"touch", "run"})


def negated(text: str, verbs: frozenset[str]) -> str:
    """The part of `text` that negates the verb, or "". "Don't drop it" does; "drop it, no one uses it"
    does not."""
    for segment in re.split(r"[,;]|: ", text):
        ready = _prepare(segment)
        for m in _TOKEN.finditer(ready):
            if _token_families(m.group()) & (verbs | _ANY):
                if _BEFORE.search(ready[: m.start()]) or _AFTER.match(ready[m.end():].lstrip()):
                    return ready[: m.end()] + _WHY.split(ready[m.end():])[0]
    return ""


def forbids_command(text: str, command: str) -> bool:
    """"Don't run docker compose down": the command itself, spelled out after a negation."""
    said = " ".join(w for w in command.split() if not w.startswith("-")).split()[:3]
    for n in range(len(said), 1, -1):
        at = fold(text).find(fold(" ".join(said[:n])))
        if at >= 0:
            return n == len(said) and bool(_BEFORE.search(re.sub(r"\b(?:run|execute|launch|use|ejecut\w*|lanc\w*|corr\w*|us\w*)\s*$", "", fold(text)[:at])))
    return False


def names(text: str) -> frozenset[str]:
    """The words of `text` that are not verbs: what the act is done to."""
    kept = " ".join(w for w in re.findall(r"[\w.]+", _BEFORE.sub(" ", _prepare(text))) if not _token_families(w))
    return frozenset(act_words(kept))


def points_back(text: str) -> bool:
    """Whether "delete it" or "bórrala" needs an earlier sentence to say what."""
    return bool(_PRONOUN.search(fold(text)))
