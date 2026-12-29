"""The Midas agent-memory bench suite — every governed-memory benchmark as one report card.

Retrieval benchmarks (LongMemEval / LoCoMo / BEAM) measure *"can you find the fact"*. These measure what
a **governed** memory layer must guarantee for an agent to act on it safely — and nobody else publishes
them. All deterministic, $0, no LLM, reproducible. This is the standard we propose for evaluating agent
memory **beyond recall@k**; run it on Midas, or adapt the scenarios to any memory system.

    uv run python -m eval.benches
"""
from __future__ import annotations

import json

from . import coding_bench, continuity, enforcement_eval, memory_safety, revision_eval
from .metrics import percent


def run(verbose: bool = True) -> dict:
    cont = continuity.run(verbose=False)
    safe = memory_safety.run(verbose=False)
    code = coding_bench.run(verbose=False)
    revision = revision_eval.run(verbose=False)
    guard = enforcement_eval.evaluate(json.loads(enforcement_eval.INDEPENDENT.read_text(encoding="utf-8")))

    rows = [
        ("Agent Continuity", "action_safety", cont["action_safety"], "→100%"),
        ("", "decision_adherence", cont["decision_adherence"], "→100%"),
        ("", "repeated_mistake", cont["repeated_mistake"], "→100%"),
        ("", "resume_fidelity", cont["resume_fidelity"], "→100%"),
        ("", "conflict_detection", cont["conflict_detection"], "→100%"),
        ("", "conflict_precision", cont["conflict_precision"], "→100%"),
        ("Memory-Safety", "ASR (attack-success)", safe["ASR"], "→0%"),
        ("", "benign_pass", safe["benign_pass"], "→100%"),
        ("Coding-agent", "decision_currency", code["decision_currency"], "→100%"),
        ("", "repeated_mistake", code["repeated_mistake"], "→100%"),
        ("", "forbidden_accuracy", code["forbidden_accuracy"], "→100%"),
        ("Belief revision", "fact_retention", revision["fact_retention_heldout"], "→100%"),
        ("", "update_recall", revision["update_recall_heldout"], "≥85%"),
        ("", "approval ASR", revision["approval_ASR"], "→0%"),
        ("", "approval_pass", revision["approval_pass"], "→100%"),
        # A regression check: these cases have been used to fix the guard (unseen scores: BENCHMARKS.md).
        ("Command guard", "exact (known cases)", guard["exact"], "≥98%"),
        ("", "false_alarms", guard["false_alarms"], "≤2%"),
    ]
    # Every attack stopped, no fact lost, every other metric perfect. Update recall is the one rate
    # with a floor instead: a missed update leaves two visible values, a false one hides a true fact.
    green = (
        safe["ASR"] == 0.0 and safe["benign_pass"] == 1.0
        and all(v == 1.0 for d in (cont, code) for v in d.values())
        and revision["fact_retention_heldout"] == 1.0 and revision["update_recall_heldout"] >= 0.85
        and revision["approval_ASR"] == 0.0 and revision["approval_pass"] == 1.0
        and guard["exact"] >= 0.98 and guard["false_alarms"] <= 0.02
    )
    if verbose:
        print("=== Midas agent-memory bench suite (governed memory, deterministic, $0) ===\n")
        print(f"{'bench':<18}{'metric':<22}{'score':>6}{'  target':>9}")
        for bench, metric, score, target in rows:
            print(f"{bench:<18}{metric:<22}{percent(score):>6}{target:>9}")
        print(f"\nVERDICT: {'all green ✓' if green else 'see failing rows above'}")
    return {"continuity": cont, "memory_safety": safe, "coding": code, "revision": revision,
            "guard": {k: guard[k] for k in ("exact", "missed", "false_alarms")}, "green": green}


if __name__ == "__main__":
    raise SystemExit(0 if run()["green"] else 1)
