"""LLM-as-Judge: ein zweites LLM bewertet jede Antwort des RAG-Systems.

Zwei Bewerter:
1. treue (Faithfulness, fertig aus Phoenix Evals):
   Ist die Antwort durch den gefundenen KONTEXT belegt, oder erfindet sie etwas?
   Findet Halluzinationen, braucht keine Soll-Antwort.
2. korrektheit (eigener Bewerter):
   Stimmt die Antwort inhaltlich mit unserer SOLL-ANTWORT überein und ist sie vollständig?
   Der eingebaute CorrectnessEvaluator taugt hier nicht: Er bekommt keine
   Soll-Antwort und urteilt nach Allgemeinwissen. Unsere Firma ist aber erfunden.

Danach:
- Die Bewertungen werden in Phoenix an die passenden Traces gehängt (Tab "Annotations").
- Wir vergleichen den Richter mit dem Stichwort-Check: Wo sind sie sich uneinig?
  Ein Richter, den man nicht überprüft, ist nur ein weiteres Bauchgefühl.

Start: uv run python eval_judge.py --suche embedding --top-k 2
       uv run python eval_judge.py --suche vektordb --top-k 2
       uv run python eval_judge.py --suche vektordb --top-k 2 --rerank 5
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

import rag  # registriert das Tracing für Projekt "mini-rag"
import retrieval
from openinference.instrumentation import suppress_tracing
from phoenix.client import Client
from phoenix.evals import LLM, create_classifier, evaluate_dataframe
from phoenix.evals.metrics import FaithfulnessEvaluator

# Bewusst ein ANDERES Modell als das, das die Antworten schreibt (DeepSeek):
# LLMs bewerten ihre eigenen Antworten nachweislich zu gut (Self-Preference-Bias).
JUDGE_MODEL = "openai/gpt-oss-120b"

judge_llm = LLM(
    provider="openai",
    model=JUDGE_MODEL,
    base_url="https://api.tokenfactory.nebius.com/v1/",
    api_key=os.environ["NEBIUS_API_KEY"],
)

KORREKTHEIT_PROMPT = """Du bewertest die Antwort eines internen HR-Assistenten.
Vergleiche die ANTWORT mit der SOLL-ANTWORT. Die Soll-Antwort ist die Wahrheit.

Regeln:
- "korrekt": Die Antwort enthält alle wesentlichen Fakten der Soll-Antwort und widerspricht ihr nicht.
  Andere Formulierung ist in Ordnung.
- Zusätzliche Informationen, die über die Soll-Antwort hinausgehen, bewertest du NICHT.
  Du kennst die Firmendokumente nicht und kannst sie nicht prüfen. Das übernimmt ein anderer
  Bewerter. Werte eine Antwort nur dann ab, wenn sie einem Fakt der Soll-Antwort widerspricht.
- "unvollstaendig": Die Antwort ist nicht falsch, aber es fehlt ein wesentlicher Teil der Soll-Antwort.
- "falsch": Die Antwort widerspricht der Soll-Antwort, nennt falsche Zahlen oder erfindet Regeln.
- Ist die Soll-Antwort "Dazu habe ich keine Information.", dann ist eine Antwort nur "korrekt",
  wenn sie ebenfalls sagt, dass keine Information vorliegt. Jede inhaltliche Antwort ist dann "falsch".

<frage>
{input}
</frage>

<soll_antwort>
{reference}
</soll_antwort>

<antwort>
{output}
</antwort>

Ist die Antwort korrekt, unvollstaendig oder falsch?"""

korrektheit = create_classifier(
    name="korrektheit",
    prompt_template=KORREKTHEIT_PROMPT,
    llm=judge_llm,
    choices={"korrekt": 1.0, "unvollstaendig": 0.5, "falsch": 0.0},
)
treue = FaithfulnessEvaluator(llm=judge_llm)


def run_rag(method: str, top_k: int, rerank: int = 0) -> pd.DataFrame:
    docs = retrieval.load_documents()
    search_fn = rag.make_search(method, docs, top_k, rerank)
    tests = json.loads(Path("test_questions.json").read_text(encoding="utf-8"))
    rows = []
    for t in tests:
        print(f"RAG {t['id']} ...", end=" ", flush=True)
        r = rag.answer(t["frage"], search_fn, method, t["erwartete_dokumente"])
        stichwort_ok, _ = rag.check_answer(r["antwort"], t)
        rows.append({
            "id": t["id"], "kategorie": t["kategorie"], "span_id": r["span_id"],
            "input": t["frage"], "output": r["antwort"], "context": r["kontext"],
            "reference": t["erwartete_antwort"], "stichwort_ok": stichwort_ok,
            "suche_ok": r["suche_korrekt"],  # None bei Fragen ohne Antwort in den Dokumenten
        })
    print()
    return pd.DataFrame(rows)


def score_cols(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Zieht label, score, explanation aus der Ergebnis-Spalte von evaluate_dataframe."""
    s = df[f"{name}_score"].apply(lambda d: d if isinstance(d, dict) else {})
    return pd.DataFrame({
        f"{name}_label": s.apply(lambda d: d.get("label")),
        f"{name}_score": s.apply(lambda d: d.get("score")),
        f"{name}_begruendung": s.apply(lambda d: d.get("explanation")),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suche", choices=["wort", "embedding", "vektordb"],
                        default="embedding")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--rerank", type=int, default=0, metavar="N",
                        help="N Kandidaten holen und mit LLM neu sortieren (0 = aus)")
    args = parser.parse_args()

    df = run_rag(args.suche, args.top_k, args.rerank)

    print(f"Richter ({JUDGE_MODEL}) bewertet {len(df)} Antworten ...")
    # Die Aufrufe des Richters sollen nicht als eigene Traces im Projekt landen.
    with suppress_tracing():
        evaluated = evaluate_dataframe(dataframe=df, evaluators=[korrektheit, treue],
                                       hide_tqdm_bar=True)
    res = pd.concat([df, score_cols(evaluated, "korrektheit"),
                     score_cols(evaluated, "faithfulness")], axis=1)

    # Bewertungen in Phoenix an die Traces hängen.
    phoenix = Client()
    for name, col in [("korrektheit", "korrektheit"), ("treue", "faithfulness")]:
        ann = pd.DataFrame({
            "span_id": res["span_id"],
            "label": res[f"{col}_label"],
            "score": res[f"{col}_score"],
            "explanation": res[f"{col}_begruendung"],
        }).dropna(subset=["label"])
        phoenix.spans.log_span_annotations_dataframe(
            dataframe=ann, annotation_name=name, annotator_kind="LLM", sync=True)

    # Ausgabe
    print("\n" + "=" * 78)
    print(f"{'id':4} {'kategorie':15} {'stichwort':>9} {'korrektheit':>14} {'treue':>12}")
    print("-" * 78)
    for _, r in res.iterrows():
        print(f"{r['id']:4} {r['kategorie']:15} {'OK' if r['stichwort_ok'] else 'FALSCH':>9} "
              f"{str(r['korrektheit_label']):>14} {str(r['faithfulness_label']):>12}")
    print("-" * 78)
    n = len(res)
    suche = res["suche_ok"].dropna()
    print(f"Konfiguration:      suche={args.suche} top_k={args.top_k} rerank={args.rerank}")
    print(f"Suche korrekt:      {int(suche.sum())}/{len(suche)}")
    print(f"Stichwort-Check OK: {res['stichwort_ok'].sum()}/{n}")
    print(f"Richter korrekt:    {(res['korrektheit_label'] == 'korrekt').sum()}/{n}  "
          f"(Score-Mittel {res['korrektheit_score'].mean():.2f})")
    print(f"Richter treu:       {(res['faithfulness_label'] == 'faithful').sum()}/{n}")

    # Wo sind Richter und Stichwort-Check uneinig? Genau diese Fälle prüfst du von Hand.
    uneinig = res[res["stichwort_ok"] != (res["korrektheit_label"] == "korrekt")]
    print(f"\nUneinig (Stichwort vs. Richter): {len(uneinig)} Fälle -> von Hand prüfen")
    for _, r in uneinig.iterrows():
        print(f"\n--- {r['id']} {r['input']}")
        print(f"Antwort:    {r['output'].strip()}")
        print(f"Soll:       {r['reference']}")
        print(f"Stichwort:  {'OK' if r['stichwort_ok'] else 'FALSCH'}   "
              f"Richter: {r['korrektheit_label']}")
        print(f"Begründung: {r['korrektheit_begruendung']}")

    out = Path(f"eval_results_{args.suche}_k{args.top_k}_r{args.rerank}.csv")
    res.drop(columns=["context"]).to_csv(out, index=False, encoding="utf-8")
    print(f"\nAlle Ergebnisse mit Begründungen: {out}")
    print("In Phoenix: Trace öffnen -> Annotations (korrektheit, treue).")


if __name__ == "__main__":
    main()
