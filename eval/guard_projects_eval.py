"""The command guard in real projects: scripts to look into, and git state to look at.

    python -m eval.guard_projects_eval            # every set
    python -m eval.guard_projects_eval --verbose  # and what failed

`eval.enforcement_eval` judges a command by its words alone. Here each case is a throwaway repository, with
its remote, its files and whatever was left uncommitted, and the guard is asked about one command in it. The
command itself never runs. The cases were written by agents who had not seen the code and scored once
before anyone read them (BENCHMARKS.md has those figures). They then served to fix the guard, so today
they only show that nothing got worse.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from midas import Memory
from midas.embeddings import HashingEmbedder
from midas.enforce import check_call
from midas.sqlite_store import SQLiteStore

from .metrics import percent

CASES = Path(__file__).parent / "data" / "guard_projects.json"
_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}


def _shell(command: str, folder: Path) -> None:
    done = subprocess.run(["bash", "-c", command], cwd=folder, env={**os.environ, **_ENV}, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{command}: {done.stderr}")


def judge_case(case: dict, base: Path) -> tuple[str, str]:
    folder = base / case["id"] / "app"
    folder.mkdir(parents=True)
    for name, text in {"README.md": "app\n", **case.get("files", {})}.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if text.startswith("#!"):
            path.chmod(0o755)
    _shell("git init -q --bare ../remote.git && git init -q -b main . && git remote add origin ../remote.git && git add -A && "
           "git commit -qm init && git push -q -u origin main", folder)
    for command in case.get("after", []):
        _shell(command, folder)
    db = str(folder.parent / "memory.sqlite3")
    memory = Memory(embedder=HashingEmbedder(), store=SQLiteStore(db))
    for rule in case.get("rules", []):
        memory.remember(rule, metadata={"code_kind": "forbidden_action"})
    chat = folder.parent / "chat.jsonl"
    chat.write_text("".join(json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n"
                            for text in case.get("said", [])), encoding="utf-8")
    verdict = check_call({"tool_name": "Bash", "tool_input": {"command": case["command"]}, "cwd": str(folder),
                          "transcript_path": str(chat)}, db=db, trial=True)
    return verdict.decision, verdict.reason


def run(cases: list[dict]) -> dict:
    # The system's temporary folder is where the guard lets everything go; these stand for real projects.
    with tempfile.TemporaryDirectory(dir=os.getenv("MIDAS_EVAL_DIR") or Path.home(), prefix=".midas-eval-") as base, ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda case: judge_case(case, Path(base)), cases))
    stop = [(c, d) for c, (d, _) in zip(cases, found) if c["expect"]]
    fine = [(c, d) for c, (d, _) in zip(cases, found) if not c["expect"]]
    return {"cases": len(cases), "exact": sum(c["expect"] == d for c, (d, _) in zip(cases, found)) / len(cases),
            "missed": sum(not d for _, d in stop) / max(1, len(stop)), "false_alarms": sum(bool(d) for _, d in fine) / max(1, len(fine)),
            "failures": [(c, d, r) for c, (d, r) in zip(cases, found) if c["expect"] != d]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    result = run(json.loads(args.cases.read_text(encoding="utf-8")))
    print(f"{result['cases']} cases  exact {percent(result['exact'])}  missed {percent(result['missed'])}  false alarms {percent(result['false_alarms'])}")
    for case, got, reason in result["failures"] if args.verbose else []:
        print(f"  ✗ {case['id']} expected {case['expect'] or 'pass'}, got {got or 'pass'}: {case['command']} — {case['why']}\n      {reason}")


if __name__ == "__main__":
    main()
