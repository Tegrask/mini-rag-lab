"""Mini-RAG mit Tracing: jede Testfrage wird ein Trace mit diesen Schritten.

    rag_pipeline (CHAIN)
    ├── suche          (RETRIEVER)  -> welches Dokument wurde gefunden, mit welchem Score?
    │   └── (Embedding)              -> nur bei --suche embedding: Frage -> Vektor
    ├── prompt_bauen   (CHAIN)      -> was genau bekommt das LLM zu sehen?
    └── ChatCompletion (LLM)        -> automatisch durch die OpenAI-Instrumentierung

Start: Terminal 1 `uv run phoenix serve`
       Terminal 2 `uv run python rag.py --suche wort`
                  `uv run python rag.py --suche embedding`
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from phoenix.otel import register

tracer_provider = register(project_name="mini-rag", auto_instrument=True)
tracer = tracer_provider.get_tracer("mini-rag")

from openai import OpenAI

import retrieval
from embeddings import EmbeddingSearch

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
TOP_K = 1  # bewusst nur 1 Dokument: Fehler in der Suche werden so sofort sichtbar

client = OpenAI(
    base_url="https://api.tokenfactory.nebius.com/v1/",
    api_key=os.environ["NEBIUS_API_KEY"],
)

SYSTEM_PROMPT = (
    "Du bist der interne HR-Assistent der Firma Fjordbyte. "
    "Beantworte die Frage NUR anhand des Kontexts. "
    "Wenn der Kontext die Antwort nicht enthält, antworte genau: "
    "'Dazu habe ich keine Information.' Antworte kurz, auf Deutsch."
)

KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND


def answer(question: str, search_fn, method: str, expected_doc: str) -> dict:
    with tracer.start_as_current_span("rag_pipeline") as root:
        root.set_attribute(KIND, OpenInferenceSpanKindValues.CHAIN.value)
        root.set_attribute(SpanAttributes.INPUT_VALUE, question)

        # 1) Suche: nur die top_k Treffer gehen ans LLM.
        with tracer.start_as_current_span("suche") as span:
            span.set_attribute(KIND, OpenInferenceSpanKindValues.RETRIEVER.value)
            span.set_attribute(SpanAttributes.INPUT_VALUE, question)
            hits, ranking = search_fn(question)
            for i, hit in enumerate(hits):
                prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{i}"
                span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_ID}", hit.doc.id)
                span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_CONTENT}", hit.doc.text)
                span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_SCORE}", float(hit.score))
            # Die komplette Rangliste: zeigt, wie knapp die Entscheidung war.
            span.set_attribute(SpanAttributes.METADATA, json.dumps({
                "suchmethode": method,
                "rangliste": {h.doc.id: round(float(h.score), 3) for h in ranking},
            }, ensure_ascii=False))

        # 2) Prompt zusammenbauen
        with tracer.start_as_current_span("prompt_bauen") as span:
            span.set_attribute(KIND, OpenInferenceSpanKindValues.CHAIN.value)
            context = "\n\n---\n\n".join(h.doc.text for h in hits)
            user_msg = f"Kontext:\n{context}\n\nFrage: {question}"
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, user_msg)

        # 3) LLM-Aufruf (der Span entsteht automatisch)
        resp = client.chat.completions.create(
            model=MODEL,
            max_tokens=400,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        text = resp.choices[0].message.content or ""

        retrieved = [h.doc.id for h in hits]
        hit_ok = expected_doc in retrieved
        root.set_attribute(SpanAttributes.OUTPUT_VALUE, text)
        root.set_attribute(SpanAttributes.METADATA, json.dumps({
            "suchmethode": method,
            "erwartetes_dokument": expected_doc,
            "gefundenes_dokument": retrieved,
            "suche_korrekt": hit_ok,
        }, ensure_ascii=False))

        return {"antwort": text, "gefunden": retrieved, "suche_korrekt": hit_ok,
                "score": hits[0].score, "ranking": ranking}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suche", choices=["wort", "embedding"], default="embedding")
    args = parser.parse_args()

    docs = retrieval.load_documents()
    if args.suche == "wort":
        search_fn = lambda q: retrieval.search(q, docs, top_k=TOP_K)
    else:
        searcher = EmbeddingSearch(client, docs)
        search_fn = lambda q: searcher.search(q, top_k=TOP_K)

    tests = json.loads(Path("testfragen.json").read_text(encoding="utf-8"))

    results = []
    for t in tests:
        r = answer(t["frage"], search_fn, args.suche, t["erwartetes_dokument"])
        lower = r["antwort"].lower()
        r["antwort_korrekt"] = any(k.lower() in lower for k in t["muss_enthalten"])
        results.append((t, r))

        top3 = ", ".join(f"{h.doc.id[:2]}={h.score:.3g}" for h in r["ranking"][:3])
        print(f"\n### {t['frage']}")
        print(f"Gefunden:  {r['gefunden']}   erwartet: {t['erwartetes_dokument']}")
        print(f"Top 3:     {top3}")
        print(f"Antwort:   {r['antwort'].strip()}")
        print(f"Soll:      {t['erwartete_antwort']}")

    n = len(results)
    suche = sum(r["suche_korrekt"] for _, r in results)
    antw = sum(r["antwort_korrekt"] for _, r in results)
    print("\n" + "=" * 60)
    print(f"Suchmethode:     {args.suche}")
    print(f"Suche korrekt:   {suche}/{n} ({suche / n:.0%})")
    print(f"Antwort korrekt: {antw}/{n} ({antw / n:.0%})   (einfacher Stichwort-Check)")
    print("=" * 60)
    print("Jetzt http://localhost:6006 -> Projekt 'mini-rag' öffnen.")


if __name__ == "__main__":
    main()
