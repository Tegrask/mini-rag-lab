"""Vergleicht nur die SUCHE (ohne LLM, fast kostenlos): numpy mit 4096 Dimensionen
gegen pgvector mit 2000 und 1024 Dimensionen. Zeigt, ob kürzere Vektoren Qualität kosten.

Start: docker compose up -d   und dann   uv run python vergleich_suche.py
"""

import json
from pathlib import Path

import rag
import retrieval
from embeddings import EmbeddingSearch
from vectordb import VectorDBSearch

TOP_K = 2


def main():
    docs = retrieval.load_documents()
    searchers = {"numpy 4096": EmbeddingSearch(rag.client, docs),
                 "pgvector 2000": VectorDBSearch(rag.client, docs, dims=2000),
                 "pgvector 1024": VectorDBSearch(rag.client, docs, dims=1024)}
    tests = [t for t in json.loads(Path("testfragen.json").read_text(encoding="utf-8"))
             if t["erwartete_dokumente"]]  # nur Fragen, bei denen es etwas zu finden gibt

    korrekt = {name: 0 for name in searchers}
    for t in tests:
        line = [f"{t['id']}"]
        for name, s in searchers.items():
            hits, ranking = s.search(t["frage"], top_k=TOP_K)
            ok = all(d in [h.doc.id for h in hits] for d in t["erwartete_dokumente"])
            korrekt[name] += ok
            top3 = " ".join(f"{h.doc.id[:2]}={h.score:.2f}" for h in ranking[:3])
            line.append(f"{name}: {top3} {'OK' if ok else 'FALSCH':6}")
        print(" | ".join(line))

    print("-" * 100)
    for name, k in korrekt.items():
        print(f"{name:14} Suche korrekt (top_k={TOP_K}): {k}/{len(tests)}")


if __name__ == "__main__":
    main()
