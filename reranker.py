"""Reranking: ein LLM liest Frage + jeden Kandidaten ZUSAMMEN und vergibt neue Scores.

Ablauf:  Vektorsuche holt N Kandidaten (schnell, grob)
         -> Reranker bewertet jeden Kandidaten 0-10 (langsam, genau)
         -> die top_k besten gehen ans LLM

Warum ein LLM als Reranker: Nebius bietet keine spezialisierten Reranker-Modelle
(Cross-Encoder wie bge-reranker) an. Lokal bräuchten wir PyTorch (~2 GB).
Ein kleines, schnelles LLM ist eine gängige Alternative, kostet aber pro Anfrage
einen zusätzlichen LLM-Aufruf (Latenz + Geld). Das messen wir in Phoenix.
"""

import json

from openai import OpenAI
from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    RerankerAttributes,
    SpanAttributes,
)
from opentelemetry import trace

from retrieval import Hit

# Klein und schnell: Der Reranker läuft bei JEDER Frage.
RERANK_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"

PROMPT = """Du bewertest, wie gut Dokumente eine Frage beantworten.

Frage: {frage}

{dokumente}

Vergib für JEDES Dokument eine Punktzahl von 0 bis 10:
10 = enthält die Antwort direkt, 5 = teilweise relevant, 0 = hat nichts mit der Frage zu tun.
Achte auf die BEDEUTUNG, nicht auf gleiche Wörter. Andere Begriffe für dieselbe Sache zählen
(z. B. Quittung = Beleg, krank = arbeitsunfähig).

Antworte NUR mit JSON in genau diesem Format: {{"scores": {{"<dokument_id>": <punkte>, ...}}}}"""

tracer = trace.get_tracer("mini-rag")
KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND


def _set_docs(span, prefix: str, hits: list[Hit]) -> None:
    for i, h in enumerate(hits):
        p = f"{prefix}.{i}"
        span.set_attribute(f"{p}.{DocumentAttributes.DOCUMENT_ID}", h.doc.id)
        span.set_attribute(f"{p}.{DocumentAttributes.DOCUMENT_CONTENT}", h.doc.text)
        span.set_attribute(f"{p}.{DocumentAttributes.DOCUMENT_SCORE}", float(h.score))


class LLMReranker:
    def __init__(self, client: OpenAI, model: str = RERANK_MODEL):
        self.client = client
        self.model = model

    def rerank(self, question: str, candidates: list[Hit], top_k: int) -> list[Hit]:
        with tracer.start_as_current_span("reranking") as span:
            span.set_attribute(KIND, OpenInferenceSpanKindValues.RERANKER.value)
            span.set_attribute(RerankerAttributes.RERANKER_QUERY, question)
            span.set_attribute(RerankerAttributes.RERANKER_MODEL_NAME, self.model)
            span.set_attribute(RerankerAttributes.RERANKER_TOP_K, top_k)
            _set_docs(span, RerankerAttributes.RERANKER_INPUT_DOCUMENTS, candidates)

            docs_text = "\n\n".join(
                f'<dokument id="{h.doc.id}">\n{h.doc.text}\n</dokument>' for h in candidates)
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                max_tokens=300,
                response_format={"type": "json_object"},
                messages=[{"role": "user",
                           "content": PROMPT.format(frage=question, dokumente=docs_text)}],
            )
            try:
                scores = json.loads(resp.choices[0].message.content)["scores"]
            except (json.JSONDecodeError, KeyError, TypeError):
                # Fallback: Reihenfolge der Vektorsuche behalten, statt abzustürzen.
                span.set_attribute(SpanAttributes.METADATA, json.dumps({"fallback": True}))
                return candidates[:top_k]

            # Neuer Score = Reranker-Punkte (0-10). Bei Gleichstand entscheidet die Vektorsuche.
            # sorted() ist stabil: bei gleichen Punkten bleibt die Reihenfolge der Vektorsuche.
            reranked = sorted(
                (Hit(doc=h.doc, score=float(scores.get(h.doc.id, 0))) for h in candidates),
                key=lambda h: h.score,
                reverse=True,
            )
            _set_docs(span, RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS, reranked[:top_k])
            return reranked[:top_k]
