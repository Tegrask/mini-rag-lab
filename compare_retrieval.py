"""Vergleicht nur die SUCHE (ohne Antwort-LLM, fast kostenlos).

Varianten: numpy 4096, pgvector 2000, pgvector 1024, pgvector 1024 + LLM-Reranking.
Zeigt Trefferquote und durchschnittliche Zeit pro Suche.

Start: docker compose up -d   und dann   uv run python compare_retrieval.py
"""

import json
import time
from pathlib import Path

import rag
import retrieval
from embeddings import EmbeddingSearch
from vectordb import VectorDBSearch

TOP_K = 2


def main():
    docs = retrieval.load_documents()
    numpy_s = EmbeddingSearch(rag.client, docs)
    db2000 = VectorDBSearch(rag.client, docs, dims=2000)
    db1024 = VectorDBSearch(rag.client, docs, dims=1024)
    searchers = {
        "numpy 4096": lambda q: numpy_s.search(q, top_k=TOP_K),
        "pgvector 2000": lambda q: db2000.search(q, top_k=TOP_K),
        "pgvector 1024": lambda q: db1024.search(q, top_k=TOP_K),
        "1024 + rerank 5": rag.make_search("vektordb", docs, TOP_K, rerank_candidates=5),
    }
    tests = [t for t in json.loads(Path("test_questions.json").read_text(encoding="utf-8"))
             if t["erwartete_dokumente"]]  # nur Fragen, bei denen es etwas zu finden gibt

    korrekt = {name: 0 for name in searchers}
    zeit = {name: 0.0 for name in searchers}
    for t in tests:
        line = [f"{t['id']}"]
        for name, search in searchers.items():
            start = time.perf_counter()
            hits, _ = search(t["frage"])
            zeit[name] += time.perf_counter() - start
            ok = all(d in [h.doc.id for h in hits] for d in t["erwartete_dokumente"])
            korrekt[name] += ok
            top = " ".join(f"{h.doc.id[:2]}={h.score:.2g}" for h in hits)
            line.append(f"{name}: {top} {'OK' if ok else 'FALSCH'}")
        print(" | ".join(line))

    print("-" * 110)
    for name in searchers:
        print(f"{name:16} Suche korrekt (top_k={TOP_K}): {korrekt[name]}/{len(tests)}   "
              f"Ø Zeit pro Suche: {zeit[name] / len(tests) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
