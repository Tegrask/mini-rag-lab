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

## Lauf 2 – LLM-as-Judge (Embedding, k=2)

Richter: `openai/gpt-oss-120b` (bewusst eine andere Modellfamilie als der Antwort-Generator, wegen Self-Preference-Bias).

| Bewertung | Ergebnis |
|---|---|
| Stichwort-Check | 14/15 |
| Richter "korrektheit" (gegen Soll-Antwort) | 14/15 |
| Richter "treue" (Faithfulness, gegen Kontext) | 15/15 |

Richter und Stichwort-Check waren sich bei allen 15 Fragen einig. Das sagt wenig über den Richter aus, weil fast alle Antworten gut waren.

### Den Richter prüfen (`richter_pruefen.py`)

8 absichtlich konstruierte Antworten mit bekanntem richtigem Urteil (`richter_testfaelle.json`):

| | richtig erkannt |
|---|---|
| Richter | **8/8** |
| Stichwort-Check | 3/8 |

Der Stichwort-Check lässt sich leicht täuschen: "Nicht 24, sondern 30 Tage" enthält "24" und gilt als korrekt. Eine richtige Antwort ohne die Ziffer ("Vierundzwanzig") gilt als falsch. Er erkennt keine erfundenen Zusatzregeln ("alle 90 Tage") und keine korrekt umformulierte Verweigerung.

Einschränkung: 8 Testfälle sind wenig, und ich habe sie selbst geschrieben. Für Projekt 2 brauchen wir mehr und vielfältigere Fälle, idealerweise mit menschlichen Bewertungen.

## Lauf 3 – Vektordatenbank (PostgreSQL + pgvector)

### Nur die Suche (`vergleich_suche.py`, 12 Fragen, k=2)

| Variante | Suche korrekt |
|---|---|
| numpy, 4096 Dimensionen, alle Vektoren im Speicher | 11/12 |
| pgvector, 2000 Dimensionen, HNSW-Index | 10/12 |
| pgvector, 1024 Dimensionen, HNSW-Index | 10/12 |

Warum nicht 4096 in pgvector: Ein HNSW-Index geht mit dem Typ `vector` nur bis 2000 Dimensionen. Qwen3-Embedding ist Matryoshka-trainiert, Nebius liefert über `dimensions=` kürzere Vektoren.
Der Unterschied ist eine einzige Frage (q06). Dort liegen die drei besten Dokumente schon bei 4096 fast gleichauf (0.54 / 0.54 / 0.53), es ist eher ein Münzwurf als ein echter Qualitätsverlust.
**Entscheidung: 1024.** Gleich gut wie 2000, ein Viertel des Speichers von 4096. q06 lösen wir besser durch Reranking.

Bei 6 Zeilen nutzt Postgres den HNSW-Index gar nicht (`EXPLAIN` zeigt Seq Scan), weil alles durchzugehen schneller ist. Mit `SET enable_seqscan = off` sieht man, dass der Index funktioniert. Er lohnt sich erst ab vielen tausend Zeilen.

### Zwei Fehler, die erst durch den Richter auffielen

1. **Fehler im Richter (q10):** Der Bewerter `korrektheit` sieht nur die Soll-Antwort, nicht das Dokument. Er hielt eine korrekte Zusatzinfo aus einem zweiten Dokument für erfunden und wertete die Antwort als falsch.
   Lösung: klare Aufgabenteilung. `korrektheit` prüft nur noch die Fakten der Soll-Antwort, Zusatzinfos prüft `treue` gegen das Dokument. Neue Richter-Testfälle r09 und r10, jetzt 10/10 (Stichwort-Check 4/10).
2. **Fehler in MEINER Soll-Antwort (q02):** "Zwei Wochen von Mallorca arbeiten?" Meine Soll-Antwort war "Ja, bis 20 Tage EU". Übersehen habe ich, dass mobiles Arbeiten nur an bis zu 3 Tagen pro Woche erlaubt ist. Der Faithfulness-Richter hat das gegen das Dokument gefunden. Stichwort-Check und `korrektheit` konnten es nicht finden, weil sie der Soll-Antwort vertrauen. q02 ist jetzt eine Schlussfolgern-Frage. Das RAG-System übersieht die Regel ebenfalls.

**Lehre:** Auch der Testdatensatz kann falsch sein. Bewerter, die nur gegen die Soll-Antwort prüfen, übernehmen deren Fehler.

### Ergebnis mit pgvector 1024, k=2, korrigiertem Richter und korrigierter Soll-Antwort

| Bewertung | Ergebnis |
|---|---|
| Stichwort-Check | 12/15 |
| Richter `korrektheit` | 12/15 (falsch: q02, q06, q15) |
| Richter `treue` | 15/15 |

Achtung Nicht-Determinismus: In einem Lauf vorher hat `treue` eine fast gleiche q02-Antwort als "unfaithful" eingestuft, hier als "faithful". Einzelne Läufe sind also nicht verlässlich, eigentlich müsste man jede Konfiguration mehrmals laufen lassen.

### Offene Ideen
- q15: Frage vor der Suche umformulieren lassen (Query Rewriting) oder Hybrid-Suche aus Wort- und Embedding-Suche.
- Jede Konfiguration mehrfach laufen lassen, um Zufallsschwankungen von echten Verbesserungen zu trennen.
- Stichwort-Check durch LLM-as-Judge ergänzen (Phoenix Evals).
