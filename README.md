# Persona Drift Detector

A classifier that checks whether a chatbot reply **contradicts its persona**. Given a persona statement ("I am a vegetarian") and a dialogue line ("I had a steak last night"), it outputs a contradiction probability. Built to catch AI characters breaking their own persona.

## What it covers
- **SQL + Pandas:** SQLite load, join, aggregates, window function, cleaning, train/test leakage check
- **Feature engineering:** word overlap, length gap, negation mismatch, TF-IDF n-grams
- **scikit-learn:** class-weighted logistic regression baseline, 5-fold cross-validation
- **PyTorch:** fine-tuned DistilBERT with class-weighted loss and best-epoch checkpointing
- **Evaluation:** macro-F1, contradiction-class F1, ROC-AUC, validation-tuned threshold, confusion matrices, error analysis by slice
- **Demo:** Gradio app, plus an optional live drift curve against a local Ollama model

## Run it
```bash
pip install -r requirements.txt
jupyter notebook persona_drift_detector.ipynb     # run all cells (GPU recommended, e.g. Colab)
python app.py                                     # after the notebook has saved models/ and results.json
```
On CPU, lower `TRAIN_LIMIT` in the config cell (for example 8000).

## Data
Dialogue NLI (DNLI) from Hugging Face. Labels are collapsed to binary: `contradiction` vs `consistent` (entailment or neutral). The loader tries the dataset ids in `DATASET_IDS`; if one fails, search Hugging Face for `dialogue_nli` and edit that list. Check the column order in step 1: the notebook assumes the first text column is the persona statement.

## Results
Fill these in from `results.json` after your own run. Do not publish numbers you did not get.

| Model | Macro-F1 | Contradiction F1 | ROC-AUC |
|---|---|---|---|
| TF-IDF + features + logistic regression | | | |
| DistilBERT (fine-tuned) | | | |

## Findings
Write 4-6 sentences from the error analysis: what the model misses, what causes false alarms, where BERT beats the baseline.

## Limitations
- DNLI is English, short, and partly templated, so it covers a narrow style of contradiction.
- The model scores single pairs. It does not model long multi-turn drift, so the Ollama curve is a demo, not a validated measure.
- A high score means "likely contradicts this persona line", not proof of an error.
