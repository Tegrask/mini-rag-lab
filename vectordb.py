"""Vektorsuche mit PostgreSQL + pgvector statt numpy im Arbeitsspeicher.

Was sich gegenüber embeddings.py ändert:
- Die Dokument-Vektoren liegen dauerhaft in einer Datenbank-Tabelle, nicht in einer JSON-Datei.
- Die Datenbank sucht die ähnlichsten Vektoren selbst (Operator <=>), mit einem
  HNSW-Index. Python muss nicht mehr alle Vektoren laden und vergleichen.
- Text, Vektor und Metadaten stehen in EINER Zeile. Später (Projekt 2) können wir
  mit normalem SQL filtern, z. B. "nur Dokumente, die dieser Nutzer sehen darf".

Warum nicht 4096 Dimensionen wie in embeddings.py:
pgvector kann einen HNSW-Index nur für Vektoren bis 2000 Dimensionen bauen.
Qwen3-Embedding ist so trainiert (Matryoshka), dass die ersten N Zahlen schon
die wichtigste Bedeutung tragen. Nebius liefert über `dimensions=N` direkt
einen kürzeren Vektor.

Gemessen (vergleich_suche.py, 12 Fragen, top_k=2):
numpy 4096 = 11/12, pgvector 2000 = 10/12, pgvector 1024 = 10/12.
Der Unterschied ist eine einzige Frage (q06), bei der die drei besten Dokumente
schon mit 4096 Dimensionen fast gleichauf liegen (0.54 / 0.54 / 0.53). Das ist
eher ein Münzwurf als ein echter Qualitätsverlust. 1024 und 2000 sind gleich gut,
also nehmen wir 1024: ein Viertel des Speichers von 4096, schnellere Suche.
q06 lösen wir besser durch Reranking als durch längere Vektoren.
"""

import hashlib

import numpy as np
import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector

from retrieval import Document, Hit

EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
DEFAULT_DIMENSIONS = 1024  # gleich gut wie 2000 (Maximum für HNSW), halber Speicher. Siehe oben.
DSN = "postgresql://rag:rag_dev_only@127.0.0.1:5433/rag"


def schema(table: str, dims: int) -> str:
    return f"""
CREATE TABLE IF NOT EXISTS {table} (
    id           text PRIMARY KEY,          -- z. B. '04_it_sicherheit'
    inhalt       text NOT NULL,             -- der Originaltext, den das LLM liest
    inhalt_hash  text NOT NULL,             -- erkennt geänderte Dokumente
    embedding    vector({dims}) NOT NULL,
    aktualisiert timestamptz NOT NULL DEFAULT now()
);

-- HNSW-Index für Kosinus-Abstand. Ohne Index vergleicht Postgres mit JEDER Zeile.
CREATE INDEX IF NOT EXISTS {table}_embedding_hnsw
    ON {table} USING hnsw (embedding vector_cosine_ops);
"""


class VectorDBSearch:
    def __init__(self, client: OpenAI, docs: list[Document], dims: int = DEFAULT_DIMENSIONS):
        self.client = client
        self.dims = dims
        # Eine Tabelle pro Vektorlänge, damit wir Varianten nebeneinander vergleichen können.
        self.table = f"dokumente_{dims}"
        self.conn = psycopg.connect(DSN, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(schema(self.table, dims))
        self.index_documents(docs)

    def _hash(self, text: str) -> str:
        return hashlib.sha256(f"{EMBED_MODEL}:{self.dims}\n{text}".encode()).hexdigest()

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        resp = self.client.embeddings.create(model=EMBED_MODEL, input=texts,
                                             dimensions=self.dims)
        return [np.array(d.embedding, dtype=np.float32) for d in resp.data]

    def index_documents(self, docs: list[Document]) -> None:
        """Bringt die Tabelle auf den Stand der Dateien in docs/.

        Nur neue oder geänderte Dokumente werden neu eingebettet (kostet Geld),
        gelöschte Dateien werden auch aus der Tabelle entfernt.
        """
        t = self.table
        stored = dict(self.conn.execute(f"SELECT id, inhalt_hash FROM {t}").fetchall())
        changed = [d for d in docs if stored.get(d.id) != self._hash(d.text)]
        if changed:
            print(f"Indexiere {len(changed)} Dokument(e) in pgvector ({t}) ...")
            for doc, vec in zip(changed, self._embed([d.text for d in changed])):
                self.conn.execute(
                    f"""INSERT INTO {t} (id, inhalt, inhalt_hash, embedding)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE
                        SET inhalt = EXCLUDED.inhalt, inhalt_hash = EXCLUDED.inhalt_hash,
                            embedding = EXCLUDED.embedding, aktualisiert = now()""",
                    (doc.id, doc.text, self._hash(doc.text), vec),
                )
        removed = set(stored) - {d.id for d in docs}
        if removed:
            self.conn.execute(f"DELETE FROM {t} WHERE id = ANY(%s)", (list(removed),))

    def search(self, question: str, top_k: int = 1) -> tuple[list[Hit], list[Hit]]:
        """Gibt (top_k Treffer, Rangliste der besten 5) zurück.

        <=> ist der Kosinus-ABSTAND (0 = gleich, 2 = entgegengesetzt).
        Ähnlichkeit = 1 - Abstand, damit die Scores mit embeddings.py vergleichbar sind.
        Die Rangliste holen wir nur fürs Debugging im Trace. In Produktion fragt man
        nur LIMIT top_k ab.
        """
        q_vec = self._embed([question])[0]
        rows = self.conn.execute(
            f"""SELECT id, inhalt, 1 - (embedding <=> %s) AS aehnlichkeit
                FROM {self.table}
                ORDER BY embedding <=> %s
                LIMIT %s""",
            (q_vec, q_vec, max(top_k, 5)),
        ).fetchall()
        ranking = [Hit(doc=Document(id=r[0], text=r[1]), score=float(r[2])) for r in rows]
        return ranking[:top_k], ranking
