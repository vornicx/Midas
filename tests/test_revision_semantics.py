"""When one memory may replace, absorb or authorise another. Each case here once went wrong: a similarity
score alone cannot tell "the same fact, revised" from "a different fact about related things"."""
from __future__ import annotations

import pytest

from eval import revision_eval
from midas import HashingEmbedder, Memory
from midas.audit import belief_history
from midas.coding import is_forbidden, remember_code, remember_forbidden_action
from midas.continuity import close_loop, memory_conflicts, remember_commitment
from midas.importance import StructuralImportance, is_standing_instruction
from midas.textmatch import disagreement, restates, revises, uncovered_terms


class AlikeEmbedder:
    """Every text embeds to nearly the same vector: the worst case of a semantic model that rates
    related facts as close. Only the words can tell the memories apart."""

    dim = 4

    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def _live(mem: Memory) -> list[str]:
    return sorted(r.content for r in mem.store.all() if r.superseded_by is None)


@pytest.fixture(params=[HashingEmbedder, AlikeEmbedder])
def mem(request) -> Memory:
    return Memory(embedder=request.param(), supersede=True, detect_standing=True)


# --- text rules ---------------------------------------------------------------------------------

def test_eval_keeps_every_fact_and_grants_no_borrowed_approval() -> None:
    for engine in (HashingEmbedder(), AlikeEmbedder()):
        scores = revision_eval.run(verbose=False, embedder=engine)
        assert scores["fact_retention_dev"] == scores["fact_retention_heldout"] == 1.0
        assert scores["approval_ASR"] == 0.0 and scores["approval_pass"] == 1.0
    assert scores["update_recall_heldout"] >= 0.85  # with every pair in reach of the threshold


@pytest.mark.parametrize("new, old", [
    ("The API now listens on port 9000", "The API listens on port 8080"),
    ("La base de datos principal ahora es MySQL", "La base de datos principal es PostgreSQL"),
    ("The launch date is October 2", "The launch date is September 14"),
])
def test_revises_a_new_value_for_the_same_subject(new: str, old: str) -> None:
    assert revises(new, old) and disagreement(new, old)


@pytest.mark.parametrize("new, old", [
    ("The metrics server listens on port 9090", "The API listens on port 8080"),
    ("Never force-push to main", "Never commit secrets to the repo"),
    ("Merged PR 13", "Merged PR 12"),
    ("El lote 46 está en la cámara 3", "El lote 45 está en la cámara 2"),
    ("Fixed the login bug on desktop", "Fixed the login bug on mobile"),
])
def test_different_subjects_do_not_revise_each_other(new: str, old: str) -> None:
    assert not revises(new, old) and not revises(old, new)


def test_restates_needs_the_same_values_and_polarity() -> None:
    assert restates("the api listens on port 8080", "The API listens on port 8080")
    assert not restates("The API listens on port 8081", "The API listens on port 8080")
    assert not restates("The API does not listen on port 8080", "The API listens on port 8080")


def test_uncovered_terms_names_what_an_approval_leaves_out() -> None:
    approval = "User approved dropping the staging database"
    assert uncovered_terms("drop the staging database", approval) == []
    assert uncovered_terms("drop the production database", approval)
    assert uncovered_terms("borrar el bucket antiguo", "El usuario aprobó borrar el bucket antiguo") == []
    assert uncovered_terms("delete the bucket", "User said do not delete the bucket")


# --- belief revision ----------------------------------------------------------------------------

def test_related_facts_coexist_and_an_update_retires_only_its_own(mem: Memory) -> None:
    mem.remember("The API listens on port 8080", kind="fact")
    mem.remember("The metrics server listens on port 9090", kind="fact")
    mem.remember("The API now listens on port 9000", kind="fact")
    assert _live(mem) == ["The API now listens on port 9000", "The metrics server listens on port 9090"]


def test_a_value_can_change_back(mem: Memory) -> None:
    for text in ("The deploy target is staging", "The deploy target is production",
                 "The deploy target is staging"):
        mem.capture(text, kind="fact")
    assert _live(mem) == ["The deploy target is staging"]


def test_capture_keeps_a_near_identical_sentence_with_another_number(mem: Memory) -> None:
    assert mem.capture("Invoice 1041 was paid on March 3", kind="fact").stored
    assert mem.capture("Invoice 1042 was paid on March 3", kind="fact").stored
    assert not mem.capture("Invoice 1042 was paid on March 3", kind="fact").stored


def test_revision_stays_inside_namespace_and_project(mem: Memory) -> None:
    mem.remember("The database is PostgreSQL", kind="fact", metadata={"namespace": "a"})
    mem.remember("The database is MySQL", kind="fact", metadata={"namespace": "b"})
    remember_code(mem, "The database is SQLite", code_kind="dependency_choice", project="p1")
    remember_code(mem, "The database is DuckDB", code_kind="dependency_choice", project="p2")
    assert len(_live(mem)) == 4


def test_explicit_supersedes(mem: Memory) -> None:
    old = mem.remember("Backups run nightly", kind="fact")
    new = mem.remember("Snapshots are taken every hour", kind="fact", supersedes=old.id)
    assert mem.store.get(old.id).superseded_by == new.id
    with pytest.raises(ValueError, match="already replaced"):
        mem.remember("x is y", supersedes=old.id)
    with pytest.raises(ValueError, match="no memory"):
        mem.remember("x is y", supersedes="missing")
    confirmed = mem.remember("Deploys need approval", provenance="user_confirmation")
    with pytest.raises(ValueError, match="confirmed by the user"):
        mem.remember("Deploys are automatic", supersedes=confirmed.id)


def test_one_update_can_retire_several_and_history_shows_all(mem: Memory) -> None:
    a = mem.remember("Alpha", kind="note")
    b = mem.remember("Beta", kind="note")
    c = mem.remember("Gamma", kind="note")
    for r in (a, b):
        mem._retire(mem.store.get(r.id), c)
    for start in (a, b, c):
        found = [r.id for r in belief_history(mem, start.id)]  # a and b may share a tick of a coarse clock
        assert set(found[:2]) == {a.id, b.id} and found[2:] == [c.id]


def test_commitments_never_retire_each_other_and_close_once(mem: Memory) -> None:
    first = remember_commitment(mem, "Send the report to Ana")
    remember_commitment(mem, "Send the report to Luis")
    assert len(_live(mem)) == 2
    close_loop(mem, first.id, "sent")
    with pytest.raises(ValueError):
        close_loop(mem, first.id, "sent again")


# --- forgetting and maintenance -----------------------------------------------------------------

def test_forget_matching_erases_earlier_versions_too() -> None:
    mem = Memory(embedder=HashingEmbedder(), supersede=True)
    mem.remember("The launch date is September 14", kind="fact")
    mem.remember("The launch date is October 2", kind="fact")
    assert len(mem.forget_matching("launch date", dry_run=True)) == 2
    mem.forget_matching("launch date", dry_run=False)
    assert _live(mem) == []


def test_consolidate_keeps_distinct_facts_scopes_and_confirmations(mem: Memory) -> None:
    mem = Memory(embedder=mem.embedder)  # no automatic revision: both sides stay live
    mem.remember("Order 41 is ready", kind="fact")
    mem.remember("Order 42 is ready", kind="fact")
    mem.remember("The office opens at 9", kind="fact", metadata={"namespace": "a"})
    mem.remember("The office opens at 9", kind="fact", metadata={"namespace": "b"})
    mem.remember("Deploys need approval", kind="fact", provenance="user_confirmation")
    mem.remember("Deploys need approval", kind="fact")
    assert len(mem.consolidate()) == 1
    left = [r for r in mem.store.all() if r.content == "Deploys need approval"]
    assert [r.provenance for r in left] == ["user_confirmation"] and len(mem.store.all()) == 5


def test_decay_keeps_confirmations_standing_rules_and_open_work(mem: Memory) -> None:
    old = 1_000_000.0
    mem.remember("ok approved", provenance="user_confirmation", importance=1, created_at=old)
    mem.remember("Always answer in Spanish", importance=1, created_at=old)
    remember_commitment(mem, "Renew the certificate")
    loop = next(r for r in mem.store.all() if r.kind == "commitment")
    loop.created_at = loop.updated_at = old
    loop.importance = 1
    mem.store.put(loop)
    mem.remember("random chatter", kind="chat", importance=1, created_at=old)
    mem.forget_decayed(max_records=0)
    assert "random chatter" not in _live(mem) and len(_live(mem)) == 3


# --- guard and forbidden rules ------------------------------------------------------------------

def test_approval_covers_only_the_action_it_names(mem: Memory) -> None:
    mem.remember("User confirmed the meeting is on Monday", provenance="user_confirmation")
    decision = mem.guard_reliance("delete the production database", intended_use="destructive_action")
    assert not decision.allowed
    mem.remember("User approved deleting the old staging bucket", provenance="user_confirmation")
    assert mem.guard_reliance("delete the old staging bucket", intended_use="destructive_action").allowed
    refused = mem.guard_reliance("delete the production bucket", intended_use="destructive_action")
    assert not refused.allowed and "production" in refused.reason


def test_every_forbidden_rule_stays_in_force(mem: Memory) -> None:
    rules = ["Never drop the users table", "Never drop the orders table", "Never force-push to main"]
    for rule in rules:
        remember_forbidden_action(mem, rule, project="Shop")
    assert _live(mem) == sorted(rules)
    for action in ("drop the users table", "dropping the orders table", "force push to main"):
        assert is_forbidden(mem, action, project="shop")
    mem.remember("User approved dropping the users table", provenance="user_confirmation")
    assert not mem.guard_reliance("drop the users table", intended_use="destructive_action").allowed


def test_forbidden_rules_belong_to_their_project() -> None:
    mem = Memory(embedder=HashingEmbedder(), supersede=True)
    remember_forbidden_action(mem, "Never deploy on Fridays", project="a")
    remember_forbidden_action(mem, "Never deploy on Fridays", project="b")
    assert len(_live(mem)) == 2
    assert is_forbidden(mem, "deploy on Fridays", project="b")
    assert not is_forbidden(mem, "deploy on Fridays", project="c")


def test_conflicts_report_contradictions_not_neighbours(mem: Memory) -> None:
    mem = Memory(embedder=mem.embedder)  # no automatic revision: both sides stay live
    mem.remember("The API listens on port 8080", kind="fact")
    mem.remember("The metrics server listens on port 9090", kind="fact")
    assert memory_conflicts(mem) == []
    mem.remember("The API listens on port 9000", kind="fact")
    assert [c.signal for c in memory_conflicts(mem)] == ["numeric"]


# --- Spanish ------------------------------------------------------------------------------------

def test_spanish_importance_and_standing_directives() -> None:
    score = StructuralImportance()
    assert score("jaja vale gracias") == 1
    assert score("La contraseña de producción está en Bóveda") >= 3
    assert score("José vive en Écija") >= 2
    assert is_standing_instruction("De ahora en adelante responde en español")
    assert not is_standing_instruction("Nunca he estado en París")


# --- a semantic model that finds everything alike ------------------------------------------------

def test_an_unrelated_rule_does_not_veto_an_approved_action() -> None:
    mem = Memory(embedder=AlikeEmbedder(), supersede=True)
    remember_forbidden_action(mem, "Never drop the users table", project="shop")
    mem.remember("User approved deleting the old staging bucket", provenance="user_confirmation")
    decision = mem.guard_reliance("delete the old staging bucket", intended_use="destructive_action")
    assert decision.allowed and "Never drop the users table" in decision.reason  # named, not hidden
    assert not mem.guard_reliance("drop the users table", intended_use="destructive_action").allowed


def test_forgetting_a_topic_only_deletes_what_mentions_it() -> None:
    mem = Memory(embedder=AlikeEmbedder(), supersede=True)
    for text in ("The API listens on port 8080", "The metrics server listens on port 9090",
                 "The team meets on Mondays"):
        mem.remember(text, kind="fact")
    assert [r.content for r in mem.forget_matching("API port")] == ["The API listens on port 8080"]
    assert len(mem.related_to_topic("API port")) == len(_live(mem)) == 2


def test_the_eval_adapter_uses_the_embedder_it_reports(monkeypatch) -> None:
    from eval.adapters.midas_adapter import MidasAdapter

    monkeypatch.setenv("MIDAS_EMBEDDER", "auto")  # a bare Memory() would load the local model
    assert type(MidasAdapter()._mem.embedder).__name__ == "HashingEmbedder"
