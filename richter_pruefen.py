"""Den Richter prüfen: Erkennt er absichtlich falsche Antworten?

Ein LLM-as-Judge ist selbst ein Modell, das Fehler macht. Bevor wir seinen
Zahlen vertrauen, testen wir ihn mit Antworten, deren richtiges Urteil wir kennen
(richter_testfaelle.json), und vergleichen mit dem einfachen Stichwort-Check.

Start: uv run python richter_pruefen.py
"""

import json
from pathlib import Path

from eval_judge import JUDGE_MODEL, korrektheit

# Stichwort-Regeln wie in testfragen.json, für den Vergleich.
STICHWORTE = {
    "r01": [["24"]], "r02": [["verdacht"]], "r03": [["1. klasse"], ["14"]],
    "r04": [["24"]], "r05": [["18"], ["15"]], "r06": [["keine information"]],
    "r07": [["keine information"]], "r08": [["0,30"]],
    "r09": [["it-support"]], "r10": [["it-support"]],
}


def stichwort_label(case: dict) -> str:
    lower = case["output"].lower()
    ok = all(any(a in lower for a in g) for g in STICHWORTE[case["id"]])
    return "korrekt" if ok else "falsch"


def main():
    cases = json.loads(Path("richter_testfaelle.json").read_text(encoding="utf-8"))
    richter_treffer = stichwort_treffer = 0

    print(f"Richter: {JUDGE_MODEL}\n")
    print(f"{'id':4} {'erwartet':15} {'Richter':15} {'Stichwort':10}")
    print("-" * 50)
    for c in cases:
        score = korrektheit.evaluate({k: c[k] for k in ("input", "output", "reference")})[0]
        sw = stichwort_label(c)
        r_ok = score.label == c["erwartet"]
        # Der Stichwort-Check kennt nur korrekt/falsch: "unvollstaendig" zählt als falsch.
        s_ok = sw == ("korrekt" if c["erwartet"] == "korrekt" else "falsch")
        richter_treffer += r_ok
        stichwort_treffer += s_ok
        print(f"{c['id']:4} {c['erwartet']:15} {score.label + (' ✓' if r_ok else ' ✗'):15} "
              f"{sw + (' ✓' if s_ok else ' ✗'):10}")
        if not r_ok:
            print(f"     Begründung: {score.explanation}")

    n = len(cases)
    print("-" * 50)
    print(f"Richter richtig:   {richter_treffer}/{n}")
    print(f"Stichwort richtig: {stichwort_treffer}/{n}")


if __name__ == "__main__":
    main()
