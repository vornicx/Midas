"""Which model a store uses, and how hits are ordered. No model is downloaded: fastembed is faked."""
import argparse
import json

import pytest

from midas import HashingEmbedder, Memory, embeddings
from midas.embeddings import _DEFAULT_MODEL, DiskCachedEmbedder, embed_query, model_for
from midas.sqlite_store import SQLiteStore

BGE = "BAAI/bge-base-en-v1.5"
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@pytest.mark.parametrize("choice, widths, model", [
    ("local", (), _DEFAULT_MODEL),
    ("multilingual", (), _DEFAULT_MODEL),
    ("local", {768}, BGE),  # written before 1.2: keeps working until `midas reindex`
    ("multilingual", {384}, MINILM),
    ("local", {768, 760}, _DEFAULT_MODEL),  # a reindex that was cut short
    ("local", {256}, _DEFAULT_MODEL),
    ("BAAI/bge-small-en-v1.5", {768}, "BAAI/bge-small-en-v1.5"),
    ("hashing", {768}, "hashing"),
])
def test_a_store_keeps_the_model_it_was_written_with(choice, widths, model):
    assert model_for(choice, widths) == model


def test_the_default_width_is_its_own():
    # Same-width vectors of two models look alike to every check, and compare as noise.
    former = {width for width, _ in embeddings._FORMER_MODELS.values()}
    assert embeddings._MODELS[_DEFAULT_MODEL].dim not in former | {HashingEmbedder().dim}


class Recorder(HashingEmbedder):
    query_prefix = "query: "

    def __init__(self):
        super().__init__()
        self.seen = []

    def embed(self, text):
        self.seen.append(text)
        return super().embed(text)

    def embed_query(self, text):
        return self.embed(self.query_prefix + text)


def test_only_questions_carry_the_query_mark(tmp_path):
    embedder = Recorder()
    memory = Memory(embedder=embedder)
    memory.remember("The office cat is called Miso")
    assert memory.recall("office cat")
    assert embedder.seen == ["The office cat is called Miso", "query: office cat"]
    cached = DiskCachedEmbedder(Recorder(), path=tmp_path / "cache.sqlite3")
    assert embed_query(cached, "office cat") == embedder.embed_query("office cat") != cached.embed("office cat")


class Judge:
    """A cross-encoder that likes the answer most and everything on topic a lot."""

    def __init__(self, scores):
        self.scores = scores

    def rerank(self, query, documents):
        return [next(s for word, s in self.scores.items() if word in d) for d in documents]


def test_importance_does_not_outrank_the_answer():
    memory = Memory(embedder=HashingEmbedder(), reranker=Judge({"Miso": 9.0, "deploy": 4.0}))
    memory.remember("The office cat is called Miso", importance=1)
    memory.remember("Never deploy while the office cat is on the keyboard", importance=5)
    hits = memory.recall("what is the office cat called")
    assert "Miso" in hits[0].record.content and hits[0].score > hits[1].score


def test_importance_settles_a_near_tie():
    memory = Memory(embedder=HashingEmbedder(), reranker=Judge({"cat": 5.0}))
    memory.remember("The office cat sleeps on Monday", importance=1)
    memory.remember("The office cat sleeps on Friday", importance=5)
    assert "Friday" in memory.recall("office cat sleeps")[0].record.content


def test_a_downloaded_model_is_loaded_without_the_network(tmp_path):
    calls = []

    class Kind:
        def __init__(self, **options):
            calls.append(options.get("local_files_only", False))
            if len(calls) == 2:
                raise RuntimeError("damaged")

        @staticmethod
        def list_supported_models():
            return [{"model": "acme/m", "sources": {"hf": "acme/m"}, "dim": 4}]

    embeddings._load_model(Kind, "acme/m", tmp_path, 1)
    snapshot = tmp_path / "models--acme--m" / "snapshots" / "x"
    snapshot.mkdir(parents=True)
    (snapshot / "model.onnx").write_bytes(b"")
    embeddings._load_model(Kind, "acme/m", tmp_path, 1)  # damaged copy: fetched again
    assert calls == [False, True, False]


def test_doctor_points_at_the_better_model(tmp_path, monkeypatch, capsys):
    pytest.importorskip("fastembed")
    from midas import cli

    db = str(tmp_path / "m.sqlite3")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MIDAS_MCP_EMBEDDER", "local")
    with SQLiteStore(db) as store:
        Memory(store=store, embedder=HashingEmbedder(dim=768)).remember("old fact")
    cli.cmd_doctor(argparse.Namespace(db=db, json=True))
    report = json.loads(capsys.readouterr().out)
    assert any("midas reindex" in note for note in report["notes"])
    assert all(c["ok"] for c in report["checks"] if "vectors match" in c["check"])
