"""Does the memory that answers come first? Hit@1, recall@5, recall@10 and MRR on LoCoMo.

`eval.runner` measures what fits in the context. An agent mostly reads the first few hits, so this one
measures their order, through `Memory.recall` as it ships: embedder, reranker and importance (every
memory here has the same age). Deterministic, no LLM. Conversations 0-4 were used to choose the weights and 5-9 were not, so the two
halves are reported apart.

    # data/locomo10.json from github.com/snap-research/locomo
    python -m eval.ranking_eval                       # as shipped, 240 questions
    python -m eval.ranking_eval --no-rerank --all
    python -m eval.ranking_eval --model BAAI/bge-base-en-v1.5
    python -m eval.ranking_eval --translations es.json   # {"text": "translation"}
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from midas import LocalEmbedder, LocalReranker, Memory, StructuralImportance
from midas.embeddings import _DEFAULT_MODEL, _RERANKER, DiskCachedEmbedder

from .datasets import locomo

METRICS = ("hit@1", "recall@5", "recall@10", "mrr")


def score(ranked: list[str], gold: set[str]) -> tuple[float, ...]:
    first = next((i for i, r in enumerate(ranked, 1) if r in gold), 0)
    return (float(first == 1), len(gold & set(ranked[:5])) / len(gold),
            len(gold & set(ranked[:10])) / len(gold), 1 / first if first else 0.0)


def questions(dataset, sample: int, seed: int = 0) -> dict[int, list]:
    """Questions per conversation: the same number from each half, drawn with a fixed seed."""
    chosen: dict[int, list] = {}
    for half in (range(5), range(5, 10)):
        pool = [(c, q) for c in half if c < len(dataset.samples) for q in dataset.samples[c].questions
                if q.gold_event_ids]
        if sample:
            pool = random.Random(seed).sample(pool, min(sample // 2, len(pool)))
        for c, q in pool:
            chosen.setdefault(c, []).append(q)
    return chosen


def run(embedder, reranker=None, *, sample: int = 240, translate: dict[str, str] | None = None,
        path: str | None = None, **weights: float) -> dict[str, dict[str, float]]:
    translate = translate or {}
    dataset = locomo(path)
    results: dict[str, list[tuple[float, ...]]] = {"dev": [], "held-out": []}
    for c, asked in sorted(questions(dataset, sample).items()):
        memory = Memory(embedder=embedder, reranker=reranker, importance_scorer=StructuralImportance(), **weights)
        events = dataset.samples[c].events
        records = memory.remember_many([{"content": translate.get(e.content, e.content)} for e in events])
        event_of = {r.id: e.id for r, e in zip(records, events, strict=True)}
        for q in asked:
            hits = memory.recall(translate.get(q.text, q.text), limit=10)
            results["dev" if c < 5 else "held-out"].append(
                score([event_of[h.record.id] for h in hits], set(q.gold_event_ids)))
    results["all"] = results["dev"] + results["held-out"]
    return {part: {"n": len(rows), **{m: sum(r[i] for r in rows) / len(rows) for i, m in enumerate(METRICS)}}
            for part, rows in results.items() if rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=_DEFAULT_MODEL)
    parser.add_argument("--reranker", default=_RERANKER)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--sample", type=int, default=240)
    parser.add_argument("--all", action="store_true", help="every question")
    parser.add_argument("--data", help="path to locomo10.json")
    parser.add_argument("--translations", help="JSON object from original to translated text")
    parser.add_argument("--w-importance", type=float)
    parser.add_argument("--w-recency", type=float)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    weights = {k: v for k, v in (("w_importance", args.w_importance), ("w_recency", args.w_recency)) if v is not None}
    result = run(
        DiskCachedEmbedder(LocalEmbedder(args.model, threads=args.threads)),
        None if args.no_rerank else LocalReranker(args.reranker, threads=args.threads),
        sample=0 if args.all else args.sample, path=args.data,
        translate=json.loads(Path(args.translations).read_text(encoding="utf-8")) if args.translations else None,
        **weights)
    print(f"{args.model}  reranker={'none' if args.no_rerank else args.reranker}  {weights or ''}")
    print(f"{'':10}{'n':>6}" + "".join(f"{m:>11}" for m in METRICS))
    for part, row in result.items():
        print(f"{part:10}{row['n']:>6}" + "".join(f"{row[m]:>11.1%}" for m in METRICS))


if __name__ == "__main__":
    main()
