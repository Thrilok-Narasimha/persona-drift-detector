"""Gradio demo: score how much a reply contradicts a persona.

Run the notebook first (it saves models/distilbert-pdd and results.json), then:
    python app.py
"""
import json
from pathlib import Path

import gradio as gr
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path("models/distilbert-pdd")
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()

THRESHOLD = 0.5
results = Path("results.json")
if results.exists():
    THRESHOLD = json.loads(results.read_text()).get("bert", {}).get("threshold", 0.5)


@torch.no_grad()
def contradiction_prob(persona_line, reply):
    enc = tokenizer(persona_line, reply, truncation=True, max_length=96, return_tensors="pt").to(device)
    return torch.softmax(model(**enc).logits, -1)[0, 1].item()


def score(persona_text, reply):
    lines = [l.strip() for l in persona_text.splitlines() if l.strip()]
    if not lines or not reply.strip():
        return "Enter persona lines (one per line) and a reply.", pd.DataFrame()
    rows = [(l, round(contradiction_prob(l, reply), 3)) for l in lines]
    table = pd.DataFrame(rows, columns=["persona line", "contradiction prob"]).sort_values(
        "contradiction prob", ascending=False)
    worst = table["contradiction prob"].max()
    verdict = ("DRIFT: reply likely contradicts the persona" if worst >= THRESHOLD
               else "OK: no contradiction detected")
    return f"{verdict} (max score {worst:.3f}, threshold {THRESHOLD:.2f})", table


demo = gr.Interface(
    fn=score,
    inputs=[gr.Textbox(lines=5, label="Persona (one statement per line)",
                       value="I am a vegetarian.\nI teach math in Mysuru."),
            gr.Textbox(lines=3, label="Reply to check",
                       value="I had a great steak dinner last night.")],
    outputs=[gr.Textbox(label="Verdict"), gr.Dataframe(label="Per-line scores")],
    title="Persona Drift Detector",
)

if __name__ == "__main__":
    demo.launch()
