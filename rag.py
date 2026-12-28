"""Mini-RAG mit Tracing: jede Testfrage wird ein Trace mit diesen Schritten.

    rag_pipeline (CHAIN)
    ├── suche          (RETRIEVER)  -> welches Dokument wurde gefunden, mit welchem Score?
    │   └── (Embedding)              -> nur bei --suche embedding: Frage -> Vektor
    ├── prompt_bauen   (CHAIN)      -> was genau bekommt das LLM zu sehen?
    └── ChatCompletion (LLM)        -> automatisch durch die OpenAI-Instrumentierung

Start: Terminal 1 `uv run phoenix serve`
       Terminal 2 `uv run python rag.py --suche wort`
                  `uv run python rag.py --suche embedding`
                  `uv run python rag.py --suche embedding --top-k 2`
                  `uv run python rag.py --suche vektordb --top-k 2`   (vorher: docker compose up -d)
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


def answer(question: str, search_fn, method: str, expected_docs: list[str]) -> dict:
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
        finish_reason = resp.choices[0].finish_reason
        if not text.strip():
            # Kommt selten vor (Aussetzer beim Anbieter oder Token-Limit erreicht).
            # Wird als falsch gewertet, damit es in der Auswertung auffällt.
            print(f"WARNUNG: leere Antwort (finish_reason={finish_reason})")

        retrieved = [h.doc.id for h in hits]
        # Suche korrekt = ALLE erwarteten Dokumente wurden gefunden.
        # Bei Fragen ohne Antwort in den Dokumenten gibt es nichts zu finden -> None.
        hit_ok = all(d in retrieved for d in expected_docs) if expected_docs else None
        root.set_attribute(SpanAttributes.OUTPUT_VALUE, text)
        root.set_attribute(SpanAttributes.METADATA, json.dumps({
            "suchmethode": method,
            "erwartete_dokumente": expected_docs,
            "gefundene_dokumente": retrieved,
            "suche_korrekt": hit_ok,
            "finish_reason": finish_reason,
            "antwort_leer": not text.strip(),
        }, ensure_ascii=False))

        return {"antwort": text, "gefunden": retrieved, "suche_korrekt": hit_ok,
                "ranking": ranking, "kontext": context,
                # ID des Traces in Phoenix: daran hängen wir später die Bewertungen.
                "span_id": format(root.get_span_context().span_id, "016x")}


def make_search(method: str, docs, top_k: int, rerank_candidates: int = 0):
    """Gibt eine Suchfunktion frage -> (treffer, rangliste) für die gewählte Methode zurück.

    rerank_candidates > 0: erst so viele Kandidaten holen, dann mit dem LLM-Reranker
    neu sortieren und die top_k besten behalten.
    """
    if rerank_candidates:
        from reranker import LLMReranker
        base = make_search(method, docs, top_k=rerank_candidates)
        reranker = LLMReranker(client)

        def search_with_rerank(q):
            candidates, ranking = base(q)
            return reranker.rerank(q, candidates, top_k), ranking
        return search_with_rerank

    if method == "wort":
        return lambda q: retrieval.search(q, docs, top_k=top_k)
    if method == "embedding":
        searcher = EmbeddingSearch(client, docs)
    elif method == "vektordb":
        from vectordb import VectorDBSearch  # nur importieren, wenn gebraucht (braucht Docker)
        searcher = VectorDBSearch(client, docs)
    else:
        raise ValueError(method)
    return lambda q: searcher.search(q, top_k=top_k)


def check_answer(text: str, test: dict) -> tuple[bool, str]:
    """Einfacher Stichwort-Check.

    muss_enthalten: Liste von Gruppen. JEDE Gruppe muss erfüllt sein,
    innerhalb einer Gruppe reicht EINE Schreibweise ("0,30" oder "0.30").
    darf_nicht_enthalten: findet sich einer dieser Begriffe, ist die Antwort falsch
    (z. B. erfundenes Wissen aus dem Training statt aus den Dokumenten).
    """
    lower = text.lower()
    for group in test["muss_enthalten"]:
        if not any(alt.lower() in lower for alt in group):
            return False, f"fehlt: {' / '.join(group)}"
    for bad in test.get("darf_nicht_enthalten", []):
        if bad.lower() in lower:
            return False, f"enthält verbotenes: {bad}"
    return True, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suche", choices=["wort", "embedding", "vektordb"],
                        default="embedding")
    parser.add_argument("--top-k", type=int, default=1,
                        help="Wie viele Dokumente das LLM bekommt (Standard 1)")
    parser.add_argument("--rerank", type=int, default=0, metavar="N",
                        help="N Kandidaten holen und mit LLM neu sortieren (0 = aus)")
    args = parser.parse_args()

    docs = retrieval.load_documents()
    search_fn = make_search(args.suche, docs, args.top_k, args.rerank)

    tests = json.loads(Path("test_questions.json").read_text(encoding="utf-8"))

    results = []
    for t in tests:
        r = answer(t["frage"], search_fn, args.suche, t["erwartete_dokumente"])
        r["antwort_korrekt"], r["grund"] = check_answer(r["antwort"], t)
        results.append((t, r))

        suche_txt = {True: "OK", False: "FALSCH", None: "n/a"}[r["suche_korrekt"]]
        antw_txt = "OK" if r["antwort_korrekt"] else f"FALSCH ({r['grund']})"
        top3 = ", ".join(f"{h.doc.id[:2]}={h.score:.3g}" for h in r["ranking"][:3])
        print(f"\n### {t['id']} [{t['kategorie']}] {t['frage']}")
        print(f"Suche:     {suche_txt:6} gefunden {r['gefunden']}  erwartet {t['erwartete_dokumente']}")
        print(f"Top 3:     {top3}")
        print(f"Antwort:   {antw_txt}")
        print(f"           {r['antwort'].strip()}")
        print(f"Soll:      {t['erwartete_antwort']}")

    print("\n" + "=" * 64)
    print(f"Suchmethode: {args.suche}   TOP_K: {args.top_k}   Fragen: {len(results)}")
    print("-" * 64)
    print(f"{'Kategorie':16} {'Suche':>10} {'Antwort':>10}")
    categories = list(dict.fromkeys(t["kategorie"] for t, _ in results))
    for cat in categories + ["GESAMT"]:
        rows = [r for t, r in results if cat == "GESAMT" or t["kategorie"] == cat]
        s_rows = [r for r in rows if r["suche_korrekt"] is not None]
        s = f"{sum(r['suche_korrekt'] for r in s_rows)}/{len(s_rows)}" if s_rows else "n/a"
        a = f"{sum(r['antwort_korrekt'] for r in rows)}/{len(rows)}"
        if cat == "GESAMT":
            print("-" * 64)
        print(f"{cat:16} {s:>10} {a:>10}")
    print("=" * 64)
    print("Jetzt http://localhost:6006 -> Projekt 'mini-rag' öffnen.")


if __name__ == "__main__":
    main()
