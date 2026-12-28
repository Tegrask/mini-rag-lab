"""Absichtlich naive Suche: zählt, wie oft die Wörter der Frage im Dokument vorkommen.

Sie versteht keine Bedeutung. "krank" passt nicht zu "Arbeitsunfähigkeit",
"Urlaubstage" passt nicht zu "freie Tage". Genau diese Schwächen sollst du
später im Trace finden und dann mit Embeddings beheben.
"""

import re
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"

# Wörter, die in fast jedem Text vorkommen und nichts über das Thema aussagen.
STOPWORDS = {
    "ich", "du", "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen",
    "und", "oder", "aber", "mit", "von", "vom", "zu", "zum", "zur", "an", "am",
    "in", "im", "auf", "aus", "bei", "für", "pro", "ist", "sind", "bin", "habe",
    "hat", "muss", "musst", "darf", "wie", "was", "wann", "bis", "viel", "viele",
    "oft", "nur", "mein", "meinem", "meine", "wenn", "nicht", "es", "sie", "wird",
}


@dataclass
class Document:
    id: str
    text: str


@dataclass
class Hit:
    doc: Document
    score: int


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def load_documents() -> list[Document]:
    return [Document(id=p.stem, text=p.read_text(encoding="utf-8"))
            for p in sorted(DOCS_DIR.glob("*.md"))]


def search(question: str, docs: list[Document], top_k: int = 1) -> list[Hit]:
    """Gibt die top_k Dokumente mit den meisten Wort-Treffern zurück.

    Liefert IMMER top_k Ergebnisse, auch mit Score 0. So verhalten sich viele
    naive Systeme in der Praxis, und genau das macht sie gefährlich.
    """
    q_words = set(tokenize(question))
    hits = []
    for doc in docs:
        doc_words = tokenize(doc.text)
        score = sum(1 for w in doc_words if w in q_words)
        hits.append(Hit(doc=doc, score=score))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]
