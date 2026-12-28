# Ergebnisse Mini-RAG

Testdatensatz: 15 Fragen (`testfragen.json`), 6 fiktive Firmendokumente.
LLM: `deepseek-ai/DeepSeek-V4.1-Flash-1017`, Embeddings: `Qwen/Qwen3-Embedding-8B` (beides über Nebius).
"Suche korrekt" zählt nur die 12 Fragen, deren Antwort in den Dokumenten steht.

## Lauf 1 – 2026-12-28

| Kategorie | Wort, k=1 | Embedding, k=1 | Embedding, k=2 |
|---|---|---|---|
| einfach (5) | 3/5 | 5/5 | 5/5 |
| falle (2) | 0/2 | 1/2 | 2/2 |
| zwei_dokumente (2) | 0/2 | 0/2 | 2/2 |
| schlussfolgern (2) | 2/2 | 2/2 | 2/2 |
| umschreibung (1) | 0/1 | 0/1 | 0/1 |
| **Suche gesamt** | **5/12** | **8/12** | **11/12** |
| **Antwort gesamt** | **8/15** | **11/15** | **13/15** |

### Beobachtungen

1. **Embeddings schlagen Wortsuche klar** (Suche 5/12 → 8/12): Synonyme wie krank ↔ Arbeitsunfähigkeit werden erkannt.
2. **k=2 löst die Zwei-Dokument-Fragen und die Fallen** (8/12 → 11/12). Bei q10 (Laptop auf Mallorca gestohlen) stand das richtige Dokument auf Platz 2 (0.406 gegen 0.474).
3. **q15 scheitert immer** ("Quittungen vom Hotel" → Dokument sagt "Belege"). Alle Scores liegen niedrig (0.28–0.31), das richtige Dokument ist nur auf Platz 3.
4. **Keine-Antwort-Fragen: 3/3 in allen Läufen.** Das verdanken wir dem System-Prompt, nicht der Suche, die liefert immer irgendein Dokument.
5. **Ein Mindest-Score allein reicht nicht:** Fragen ohne Antwort erreichen bis zu 0.473 (q13), richtige Treffer liegen teils darunter (q04: 0.469, q15: 0.283). Eine einzige Schwelle kann beides nicht sauber trennen.
6. **Nicht-Determinismus:** Trotz `temperature=0` war eine Antwort (q02, k=2) einmal leer. 3 Wiederholungen waren normal. Seitdem werden `finish_reason` und `antwort_leer` im Trace gespeichert.

### Offene Ideen
- q15: Frage vor der Suche umformulieren lassen (Query Rewriting) oder Hybrid-Suche aus Wort- und Embedding-Suche.
- Jede Konfiguration mehrfach laufen lassen, um Zufallsschwankungen von echten Verbesserungen zu trennen.
- Stichwort-Check durch LLM-as-Judge ergänzen (Phoenix Evals).
