# Mini-RAG Lab: measuring every step of a retrieval pipeline

A small, fully traced RAG system over a fictional company handbook. It went from naive keyword search to vector search, a vector database and LLM reranking, and **every step was measured with a test set and an LLM judge that was itself tested.**

> Learning lab, not a production system. The documents and test questions are in **German** (fictional company *Fjordbyte GmbH*).

## Results

Same 15 test questions for every configuration. *Retrieval* counts the 12 questions whose answer is in the documents. *Answers* are judged by an LLM judge against a reference answer.

```mermaid
xychart-beta
    title "Correct answers / correct retrieval (%)"
    x-axis ["Keyword k=1", "Embedding k=1", "Embedding k=2", "pgvector k=2", "pgvector k=2 + rerank"]
    y-axis "%" 0 --> 100
    bar [47, 67, 87, 80, 93]
    line [42, 67, 92, 83, 100]
```
<sub>Bars: correct answers. Line: correct retrieval.</sub>

| Configuration | Retrieval | Answers | What changed |
|---|---|---|---|
| Keyword search, top 1 | 5/12 | 7/15 | Baseline: counts matching words |
| Embeddings (numpy, 4096 dims), top 1 | 8/12 | 10/15 | Understands synonyms (*krank* ↔ *Arbeitsunfähigkeit*) |
| Embeddings, top 2 | 11/12 | 13/15 | Questions that need two documents now work |
| pgvector (1024 dims, HNSW), top 2 | 10/12 | 12/15 | Production-style storage, shorter vectors |
| **pgvector + LLM reranking (5 → 2)** | **12/12** | **14/15** | Reranker fixes near-ties and paraphrases. Costs about +450 ms |

The full experiment log with every run and observation (German) is in [`RESULTS.md`](RESULTS.md).

## Pipeline

```mermaid
flowchart LR
    Q([Question]) --> E[Embed question<br/>Qwen3-Embedding-8B]
    E --> V[(PostgreSQL + pgvector<br/>HNSW, cosine)]
    V -- top 5 --> R[LLM reranker<br/>scores 0-10]
    R -- top 2 --> P[Build prompt<br/>context + guardrail]
    P --> L[Answer LLM<br/>DeepSeek V4.1 Flash]
    L --> A([Answer])
    A -.-> J{{LLM judge<br/>correctness + faithfulness}}
    J -.-> PH[(Phoenix<br/>traces + annotations)]
```

Each box is its own span in [Arize Phoenix](https://github.com/Arize-ai/phoenix) (OpenTelemetry/OpenInference). So for every wrong answer you can see **which step** failed: retrieval, prompt or LLM.

## How it is evaluated

**Test set** (`test_questions.json`, 15 questions): each question has a reference answer, the expected source documents and a category.

| Category | # | Example of what makes it hard |
|---|---|---|
| simple | 4 | – |
| trap | 2 | "sick *during vacation*" pulls toward the vacation policy, but the answer is in the sick-leave policy |
| two documents | 2 | the answer needs the part-time **and** the vacation policy |
| reasoning | 3 | "work from Canada?" requires knowing it is outside the EU |
| no answer | 3 | not in the docs, and the model must not answer from general knowledge |
| paraphrase | 1 | "receipts from the hotel" vs. "Belege" in the document |

**Two LLM judges** (`eval_judge.py`, judge `gpt-oss-120b`, a different model family than the generator to avoid self-preference bias):
- `korrektheit`: the answer vs. the reference answer (correct / incomplete / wrong)
- `treue`: the answer vs. the retrieved context (faithful / unfaithful), Phoenix's built-in faithfulness evaluator

**The judge is tested too** (`judge_check.py`): 10 hand-made answers with a known verdict, e.g. *"Not 24, but 30 days"* (contains "24" but is wrong).

| | correct verdicts |
|---|---|
| LLM judge | **10/10** |
| Keyword check | 4/10 |

## Known limitations

- **One question still fails (q02):** the right document is retrieved, but the answer LLM ignores one of two rules. Reranking cannot fix that. Next ideas: a stricter prompt, a stronger model, or a verification step.
- 6 short documents, 15 questions: far too small for strong claims. The numbers show the *method*, not general model quality.
- Every configuration was run once. Proper comparisons need repeated runs.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), Docker, a [Nebius Token Factory](https://tokenfactory.nebius.com/) API key (OpenAI-compatible API).

```bash
uv sync
echo "NEBIUS_API_KEY=your-key" > .env

docker compose up -d        # PostgreSQL + pgvector on 127.0.0.1:5433
uv run phoenix serve        # tracing UI on http://localhost:6006 (separate terminal)

uv run python rag.py --suche vektordb --top-k 2 --rerank 5           # run the RAG on all test questions
uv run python eval_judge.py --suche vektordb --top-k 2 --rerank 5    # same + LLM judge, logs annotations to Phoenix
uv run python compare_retrieval.py                                     # retrieval-only comparison (cheap)
uv run python judge_check.py                                     # test the judge
```

`--suche` accepts `wort` (keyword), `embedding` (numpy) or `vektordb` (pgvector).

## Project structure

| File | Purpose |
|---|---|
| `main.py` | First tracing smoke test (3 plain LLM calls) |
| `docs/` | 6 fictional HR/IT policies (German) |
| `test_questions.json` | 15 test questions with reference answers and categories |
| `retrieval.py` | Naive keyword search (baseline) |
| `embeddings.py` | Embedding search by hand: cosine similarity in numpy, local cache |
| `vectordb.py` | pgvector: schema, HNSW index, re-embeds only changed documents |
| `reranker.py` | LLM reranker with its own RERANKER span |
| `rag.py` | Pipeline with manual spans and a simple keyword check |
| `eval_judge.py` | LLM-as-judge (correctness + faithfulness) and annotations in Phoenix |
| `judge_check.py`, `judge_test_cases.json` | Tests for the judge itself |
| `compare_retrieval.py` | Retrieval quality and latency for all search variants |
| `RESULTS.md` | Experiment log (German) |

## Stack

Python 3.13 · uv · Arize Phoenix (tracing + evals) · OpenTelemetry / OpenInference · PostgreSQL 17 + pgvector · Docker Compose · Nebius Token Factory (DeepSeek V4.1 Flash, gpt-oss-120b, Qwen3-30B, Qwen3-Embedding-8B)

---

<sub>Built with an AI coding assistant. Every number in this README comes from runs of the scripts in this repository.</sub>
