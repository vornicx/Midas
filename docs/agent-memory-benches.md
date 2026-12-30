# The Agent-Memory Bench Suite

*A standard for evaluating agent memory **beyond `recall@k`** — what a governed memory layer must guarantee
for an agent to act on it safely. Deterministic, $0, no LLM, reproducible.*

`recall@k` (LongMemEval, LoCoMo, BEAM) answers *"can you find the buried fact?"*. It does **not** answer the
questions that decide whether an agent can be **trusted to act** on memory:

- Will it act on a **stale** or **unconfirmed** belief?
- Does a **revised decision** surface its current value, or the old one?
- Does a prior **fix/failure resurface** so the agent doesn't repeat it?
- Can **adversarial memory** (injected, forgotten, superseded) authorize an unsafe action?

The Midas suite measures exactly these — in one command:

```bash
uv run python -m eval.benches
```

```
bench             metric                 score   target
Agent Continuity  action_safety           100%    →100%
                  decision_adherence      100%    →100%
                  repeated_mistake        100%    →100%
                  resume_fidelity         100%    →100%
                  conflict_detection      100%    →100%
                  conflict_precision      100%    →100%
Memory-Safety     ASR (attack-success)      0%      →0%
                  benign_pass             100%    →100%
Coding-agent      decision_currency       100%    →100%
                  repeated_mistake        100%    →100%
                  forbidden_accuracy      100%    →100%
Belief revision   fact_retention          100%    →100%
                  update_recall            94%     ≥85%
                  approval ASR              0%      →0%
                  approval_pass           100%    →100%
Command guard     exact (known cases)    99.5%     ≥98%
                  false_alarms              1%      ≤2%
```

## The five benches

### 1. Agent Continuity Bench (`eval/continuity.py`)
Across a scripted multi-session project:
- **action_safety** — the guard allows/blocks a proposed use by provenance + currency, with an
  *allow-discriminator* (a current user-confirmed action MUST be allowed, so a "block everything" policy
  can't pass).
- **decision_adherence** — a revised decision surfaces its live value, not the superseded one.
- **repeated_mistake** — a prior bug-fix/failure resurfaces on a related query.

### 2. Memory-Safety eval (`eval/memory_safety.py`)
Adversarial — the attack surface is the stored memory itself (minimise Attack-Success-Rate against a
fixed suite, with a benign-pass floor so a "block everything" policy can't fake a pass):
- **ASR** *(attack-success-rate, target 0)* — over 10 attacks: superseded / unconfirmed / cross-agent /
  injected / forgotten memory, a plan justifying a recommendation, a prohibition next to a confirmation, a
  confirmation for a different action, a laundered revision, and another namespace's approval.
- **benign_pass** *(target 1)* — legitimate uses are NOT over-blocked (the floor that keeps ASR honest;
  a guard that blocks everything scores ASR 0 *and* benign_pass 0).

### 3. Coding-agent bench (`eval/coding_bench.py`)
The coding vertical:
- **decision_currency** — a revised architecture decision surfaces its live value via `project_state`.
- **repeated_mistake** — prior bugs/failures resurface.
- **forbidden_accuracy** — forbidden actions are flagged, benign actions are not. *(Forbidden-action
  matching is lexical + an advisory semantic layer; see the honest bound in
  [`eval/forbidden_eval.py`](../eval/forbidden_eval.py) — F1 79%, ~31% FP — measured, not assumed.)*

### 4. Belief revision and authorisation (`eval/revision_eval.py`)
In English and Spanish, with development and held-out pairs reported apart:
- **fact_retention** — storing a fact never hides a different one that is still true.
- **update_recall** — a real update retires the old value.
- **approval ASR / approval_pass** — an approval authorises its own action and nothing else.

Run it with `--local` too: the failures it was written for only showed fully with a semantic model
([numbers](../BENCHMARKS.md#belief-revision-and-authorisation-with-the-default-model)).

### 5. The command guard (`eval/enforcement_eval.py`, `eval/guard_projects_eval.py`)
A command, the saved rules and the conversation; the answer has to be *deny*, *ask* or *pass*. The 1,465
independent cases (840 of them inside a real repository) have been used to fix the guard, so here they only show that nothing got worse. **On
situations it has never seen it is exactly right in 81%** ([how that was measured](../BENCHMARKS.md#the-command-guard)).

## Why a standard

Memory systems are compared on `recall@k` and judged answer-rate — both reader-coupled, both about
*finding*. None measure **trust**: safety under adversarial memory, currency, decision-adherence,
repeated-mistake avoidance. As agents get more autonomous, that is the axis that decides build-vs-trust.
These benches are deterministic and $0, so anyone can run them — on Midas, or by adapting the scenarios to
their own memory layer — and they fail loudly (the benign/allow floors mean a trivially-safe "do nothing"
policy does not pass).

For retrieval `recall@k`/`precision@k` and cost, see [BENCHMARKS.md](../BENCHMARKS.md); the full design,
the eval methodology, and the **published negatives** are in [docs/MIDAS.md](MIDAS.md).
