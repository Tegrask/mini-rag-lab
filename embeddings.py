"""Embedding-Suche: vergleicht die BEDEUTUNG von Frage und Dokument, nicht die Wörter.

Ablauf:
1. Jedes Dokument wird einmal in einen Vektor umgewandelt (Embedding) und
   in embeddings_cache.json gespeichert, damit wir nicht jedes Mal bezahlen.
2. Die Frage wird ebenfalls in einen Vektor umgewandelt.
3. Kosinus-Ähnlichkeit zwischen Frage-Vektor und jedem Dokument-Vektor:
   1.0 = gleiche Richtung (sehr ähnlich), 0 = nichts gemeinsam.
   In der Praxis liegen Werte bei diesem Modell meist zwischen ca. 0.2 und 0.8.

Die Mathematik ist absichtlich von Hand geschrieben (numpy, ohne Vektor-DB),
damit du siehst, dass dahinter nur ein Skalarprodukt steckt.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from openai import OpenAI

from retrieval import Document, Hit

EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
CACHE_FILE = Path(__file__).parent / "embeddings_cache.json"


def _cache_key(text: str) -> str:
    # Ändert sich der Text oder das Modell, ändert sich der Schlüssel -> neu berechnen.
    return hashlib.sha256(f"{EMBED_MODEL}\n{text}".encode()).hexdigest()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


class EmbeddingSearch:
    def __init__(self, client: OpenAI, docs: list[Document]):
        self.client = client
        self.docs = docs
        self.doc_vectors = self._embed_documents(docs)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=EMBED_MODEL, input=texts)
        return [d.embedding for d in resp.data]

    def _embed_documents(self, docs: list[Document]) -> list[np.ndarray]:
        cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
        missing = [d for d in docs if _cache_key(d.text) not in cache]
        if missing:
            print(f"Berechne Embeddings für {len(missing)} Dokument(e) ...")
            for doc, vec in zip(missing, self._embed([d.text for d in missing])):
                cache[_cache_key(doc.text)] = vec
            CACHE_FILE.write_text(json.dumps(cache))
        return [np.array(cache[_cache_key(d.text)]) for d in docs]

    def search(self, question: str, top_k: int = 1) -> tuple[list[Hit], list[Hit]]:
        """Gibt (top_k Treffer, alle Dokumente sortiert) zurück."""
        q_vec = np.array(self._embed([question])[0])
        ranked = sorted(
            (Hit(doc=d, score=cosine(q_vec, v)) for d, v in zip(self.docs, self.doc_vectors)),
            key=lambda h: h.score,
            reverse=True,
        )
        return ranked[:top_k], ranked
