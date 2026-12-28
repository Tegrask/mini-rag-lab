"""Erster Phoenix-Test: LLM-Aufrufe über Nebius, die als Traces in Phoenix erscheinen.

Voraussetzung: In einem zweiten Terminal läuft `uv run phoenix serve`
und in .env steht NEBIUS_API_KEY=...
"""

import os

from dotenv import load_dotenv

load_dotenv()  # liest NEBIUS_API_KEY aus .env

from phoenix.otel import register

# Schaltet Tracing ein und schickt alles an http://localhost:6006.
# auto_instrument findet die OpenAI-Instrumentierung automatisch.
register(project_name="phoenix-hello", auto_instrument=True)

from openai import OpenAI

# Nebius ist OpenAI-kompatibel: gleiches SDK, nur andere base_url.
client = OpenAI(
    base_url="https://api.tokenfactory.nebius.com/v1/",
    api_key=os.environ["NEBIUS_API_KEY"],
)

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

fragen = [
    "Erkläre RAG in 2 Sätzen.",
    "Was ist ein Embedding? Ein Satz.",
    "Nenne 3 Risiken von LLMs in Firmen. Stichpunkte.",
]

for frage in fragen:
    antwort = client.chat.completions.create(
        model=MODEL,
        max_tokens=300,
        messages=[{"role": "user", "content": frage}],
    )
    print(f"\n### {frage}\n{antwort.choices[0].message.content}")

print("\nFertig. Jetzt http://localhost:6006 öffnen -> Projekt 'phoenix-hello'.")
