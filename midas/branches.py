"""Which way a shell script goes, when what it is called with already says so.

`./infra.sh up staging` and `./infra.sh show staging` are the same file and two different things. When a
`case` or an `if` compares nothing but known text, only the branch it takes is kept. What cannot be told
stays as it was. Nothing runs: this is text in, text out.
"""
from __future__ import annotations

import ast
import re
from fnmatch import fnmatchcase

_ASSIGNED = re.compile(r"(?:^|[;\n]|&&)[ \t]*(?:local |export |readonly |declare )?([A-Za-z_]\w*)=(\"[^\"\n]*\"|'[^'\n]*'|\([^()\n]*\)|[^\s;&|()]*)", re.MULTILINE)
_CASE = re.compile(r"(?<![\w-])case[ \t]+(\S+|\"[^\"]*\")[ \t]+in\b((?:(?!(?<![\w-])(?:case|if)[ \t]).)*?)(?<![\w-])esac(?![\w-])", re.DOTALL)
_IF = re.compile(r"(?<![\w-])if[ \t]+((?:(?!(?<![\w-])(?:case|if|fi)(?![\w-])).)*?)(?<![\w-])fi(?![\w-])", re.DOTALL)
_ARM = re.compile(r"\s*\(?([^()\n]+)\)(.*?)(?:;;&?|;&|\Z)", re.DOTALL)
_PART = re.compile(r"(?:^|(?<=[;\n]))[ \t]*(elif|else)\b")
_TEST = re.compile(r"^(?:\[\[?|test)\s+(.*?)\s*(?:\]\]?)?$", re.DOTALL)


def _bare(value: str) -> str:
    return value[1:-1] if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'" else value


def _filled(text: str, known: dict[str, str]) -> str:
    """`text` with what each known variable holds; one not given is empty."""
    def value(m: re.Match) -> str:
        name = m[1] or m[4]
        if name not in known and not name.isdigit():
            return m[0]
        held = known.get(name, "")
        return held or (m[3] or "" if m[2] and "-" in m[2] else "")
    return re.sub(r"\$\{(\w+)(?:(:?[-?=])([^{}$`]*))?\}|\$(\w)(?!\w)|\$([A-Za-z_]\w*)", lambda m: value(m) if not m[5] else known.get(m[5], m[0]), text)


def _holds(condition: str, known: dict[str, str]) -> bool | None:
    """Whether a condition is met, or None when that depends on something else."""
    if re.search(r"&&|\|\|", condition):
        sides = [_holds(c, known) for c in re.split(r"&&|\|\|", condition)]
        if "&&" in condition and "||" in condition:
            return None
        if "&&" in condition:
            return False if False in sides else None if None in sides else True
        return True if True in sides else None if None in sides else False
    text = condition.strip().rstrip(";").strip()
    if text.startswith("!"):
        inner = _holds(text[1:], known)
        return None if inner is None else not inner
    test = _TEST.match(text)
    if not test:
        return None
    words = [_filled(w, known) for w in re.findall(r"\"[^\"]*\"|'[^']*'|\S+", re.sub(r"\$#", str(sum(k.isdigit() for k in known)), test[1]))]
    turned = words[:1] == ["!"]
    words = [_bare(w) for w in words[turned:]]
    if any(re.search(r"[$`]", w) for w in words):
        return None
    if len(words) == 2 and words[0] in ("-z", "-n"):
        met = bool(words[1]) == (words[0] == "-n")
    elif len(words) == 1:
        met = bool(words[0])
    elif len(words) == 3 and words[1] in ("=", "==", "!=", "=~"):
        if words[1] == "=~":
            return None
        met = fnmatchcase(words[0], words[2]) if test[0].startswith("[[") else words[0] == words[2]
        met = met != (words[1] == "!=")
    elif len(words) == 3 and words[1] in ("-eq", "-ne", "-lt", "-gt", "-le", "-ge") and all(re.fullmatch(r"-?\d+", w) for w in (words[0], words[2])):
        a, b = int(words[0]), int(words[2])
        met = {"-eq": a == b, "-ne": a != b, "-lt": a < b, "-gt": a > b, "-le": a <= b, "-ge": a >= b}[words[1]]
    else:
        return None
    return met != turned


def _taken_case(m: re.Match, known: dict[str, str]) -> str | None:
    value = _bare(_filled(m[1], known))
    if re.search(r"[$`]", value):
        return None
    for patterns, body in _ARM.findall(m[2]):
        if any(fnmatchcase(value, _bare(p.strip())) for p in patterns.split("|")):
            return body
    return ""


def _taken_if(m: re.Match, known: dict[str, str]) -> str | None:
    parts, at, kinds = [], 0, ["if"]
    for found in _PART.finditer(m[1]):
        parts.append(m[1][at: found.start()])
        kinds.append(found[1])
        at = found.end()
    parts.append(m[1][at:])
    for kind, part in zip(kinds, parts):
        if kind == "else":
            return part
        condition, then, body = part.partition("then")
        met = _holds(condition, known) if then else None
        if met is None:
            return None
        if met:
            return body
    return ""


def taken(body: str, given: list[str]) -> str:
    """`body` with only the branches it takes when it is called with `given`."""
    known = {str(i): g for i, g in enumerate(given, 1)}
    kept: list[str] = []
    if re.search(r"(?m)^\s*(?:function\s+\w|[\w-]+\s*\(\s*\))|\bshift\b|\bset -- ", body):
        return body  # inside a function "$1" is another thing
    several = {n for n, _ in _ASSIGNED.findall(body) if len(re.findall(rf"(?<![\w$]){n}=", body)) > 1}  # what it holds depends on when
    several |= {n for found in re.findall(r"\bfor (\w+) in\b|\bgetopts \S+ (\w+)|(\w+)(?:\+=|\+\+|--)", body) for n in found if n}
    for line in re.findall(r"\bread\b([^\n;|&]*)", body):
        several |= set(re.findall(r"\w+", line))
    for _ in range(60):
        block = min((m for m in (_CASE.search(body), _IF.search(body)) if m), key=lambda m: m.start(), default=None)
        if block is None:
            break
        # Only what is set before it, once and outside any condition, is sure to hold.
        before = body[: block.start()]
        held = dict(known)
        for name, value in _ASSIGNED.findall(before):
            value = _filled(value, held)
            held[name] = f"$unknown_{name}" if name in several or re.search(r"[$`(]", value) else _bare(value)
        choice = (_taken_case if body.startswith("case", block.start()) else _taken_if)(block, held)
        if choice is None:
            kept.append(block[0])
            choice = f"\0{len(kept) - 1}\0"
        body = body[: block.start()] + choice.strip(" \t;") + body[block.end():]
    while "\0" in body:
        body = re.sub(r"\0(\d+)\0", lambda m: kept[int(m[1])], body)
    return _listed(body)


def _listed(body: str) -> str:
    """`OPTS=(-avz --delete)` … `rsync "${OPTS[@]}"`, with the options in place."""
    lists: dict[str, list[str]] = {}
    for name, value in _ASSIGNED.findall(body):
        if value.startswith("("):
            lists.setdefault(name, []).append(value[1:-1].strip())
    for name, values in lists.items():
        settled = len(values) == 1 or not _IF.search(body) and not _CASE.search(body)
        if settled and not re.search(rf"\b{name}\+=", body):
            body = re.sub(rf"\"?\$\{{{name}\[[@*]\]\}}\"?", lambda _m, v=values[-1]: v, body)
    return body


# ---- the same for Python and JavaScript: what a flag that was not given leaves out ----------------

def _flags_of(tree: ast.AST, given: list[str]) -> dict[str, bool]:
    """{"apply": False} for `add_argument("--apply", action="store_true")` or `@click.option("--apply", is_flag=True)`."""
    found = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or getattr(node.func, "attr", getattr(node.func, "id", "")) not in ("add_argument", "option"):
            continue
        names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        options = {k.arg: k.value.value for k in node.keywords if isinstance(k.value, ast.Constant)}
        flags = [n for n in names if n.startswith("-")]
        if not flags or "default" in options and options["default"] or options.get("action") != "store_true" and not options.get("is_flag"):
            continue
        name = options.get("dest") or next((f for f in flags if f.startswith("--")), flags[0]).lstrip("-").replace("-", "_")
        found[str(name)] = bool(set(flags) & set(given))
    return found


class _Taken(ast.NodeTransformer):
    def __init__(self, flags: dict[str, bool], given: list[str]) -> None:
        self.flags, self.given, self.changed = flags, given, False

    def met(self, test: ast.expr) -> bool | None:
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self.met(test.operand)
            return None if inner is None else not inner
        if isinstance(test, ast.BoolOp):
            sides = [self.met(v) for v in test.values]
            if isinstance(test.op, ast.And):
                return False if False in sides else None if None in sides else True
            return True if True in sides else None if None in sides else False
        if isinstance(test, ast.Attribute):
            return self.flags.get(test.attr)
        if isinstance(test, ast.Name):
            return self.flags.get(test.id)
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Constant) and "argv" in ast.unparse(test.comparators[0]):
            there = test.left.value in self.given
            return there if isinstance(test.ops[0], ast.In) else not there if isinstance(test.ops[0], ast.NotIn) else None
        return None

    def block(self, body: list[ast.stmt]) -> list[ast.stmt]:
        """The statements that run, up to the one that leaves."""
        kept: list[ast.stmt] = []
        for statement in body:
            met = self.met(statement.test) if isinstance(statement, ast.If) else None
            if met is None:
                kept.append(self.visit(statement))
                continue
            self.changed = True
            chosen = self.block(statement.body if met else statement.orelse)
            kept += chosen
            if chosen and _leaves(chosen[-1]):
                break
        return kept or [ast.Pass()]

    def generic_visit(self, node: ast.AST) -> ast.AST:
        for field in ("body", "orelse", "finalbody"):
            if isinstance(value := getattr(node, field, None), list) and value:
                setattr(node, field, self.block(value))
        for handler in getattr(node, "handlers", []):
            self.visit(handler)
        return node


def _leaves(statement: ast.stmt) -> bool:
    return isinstance(statement, (ast.Return, ast.Raise)) or isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call) \
        and ast.unparse(statement.value.func) in ("sys.exit", "exit", "quit", "os._exit")


def taken_python(body: str, given: list[str]) -> str:
    """A Python script without what its missing flags leave out."""
    if not re.search(r"store_true|is_flag|argv", body):
        return body
    try:
        tree = ast.parse(body)
        walker = _Taken(_flags_of(tree, given), given)
        for node in ast.walk(tree):  # apply = "--apply" in sys.argv
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and isinstance(node.value, (ast.Compare, ast.Attribute, ast.UnaryOp)):
                if (met := walker.met(node.value)) is not None:
                    walker.flags[node.targets[0].id] = met
        found = walker.visit(tree)
        return ast.unparse(found) if walker.changed else body
    except (SyntaxError, ValueError, RecursionError):
        return body


_INCLUDES = re.compile(r"process\.argv(?:\.slice\(\d\))?\.includes\(\s*(['\"])(--?[\w-]+)\1\s*\)")
_JS_IF = re.compile(r"\bif\s*\(\s*(!?)\s*(\w+)\s*\)\s*(\{)?")


def _closing(text: str, at: int) -> int:
    """Where the brace opened at `at` closes, or -1."""
    depth = 0
    for i in range(at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if not depth:
            return i
    return -1


def taken_javascript(body: str, given: list[str]) -> str:
    """The same for `process.argv.includes("--apply")`."""
    ready = _INCLUDES.sub(lambda m: "true" if m[2] in given else "false", body)
    if ready == body:
        return body
    known = {"true": True, "false": False} | {n: v == "true" for n, v in re.findall(r"\b(?:const|let|var)\s+(\w+)\s*=\s*(true|false)\b", ready)}
    known |= {n: not known[v] for n, v in re.findall(r"\b(?:const|let|var)\s+(\w+)\s*=\s*!(\w+)\b", ready) if v in known}
    at = 0
    while m := _JS_IF.search(ready, at):
        at = m.end()
        if m[2] not in known:
            continue
        end = _closing(ready, m.end() - 1) if m[3] else ready.find("\n", m.end()) % (len(ready) + 1)
        if end < 0:
            break
        inside, rest = ready[m.end(): end], ready[end + 1 if m[3] else end:]
        other = ""
        if m[3] and (follows := re.match(r"\s*else\s*\{", rest)) and (closes := _closing(rest, follows.end() - 1)) > 0:
            other, rest = rest[follows.end(): closes], rest[closes + 1:]
        chosen = inside if known[m[2]] != bool(m[1]) else other
        if re.search(r"\b(?:process\.exit\([^)]*\)|return\b[^;\n]*);?\s*$", chosen):
            rest = ""
        ready = ready[: m.start()] + chosen + rest
        at = m.start()
    return ready
