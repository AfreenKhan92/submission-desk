# Submission Desk

Assignment-submission desk with structural blind marking, deterministic rule checks, and bounded local-LLM assistance (`llama3.2:3b` via Ollama).

## Quickstart

```powershell
python -m pip install -e .
ollama pull llama3.2:3b
python scripts/run_all.py
```

`run_all.py` builds `data/runtime/cs201`, runs deterministic intake/matching/rules, message triage, help desk, blind banded draft assessment, and similarity checks, and writes `docs/evaluation.md`.

## Run the UI

```powershell
python scripts/gradio_app.py
```

Open http://127.0.0.1:7860. Ollama is only needed for triage, help answers, and
draft marking. **Build and run pipeline** resets all human decisions.

## Professor Review & Failure Demo

Review draft marks (`approve` / `edit-mark` / `reject`) before anything can move to `approved`:

```powershell
python scripts/approve.py
```

Run the scripted failure-wrapper demonstration (no Ollama required):

```powershell
python scripts/demo_failures.py
```

## Design Rules

- Deterministic checks (dates, rolls, headings, penalties, similarity) stay in plain code.
- Blind marking is structural: `assessor.py`, `assessment_store.py`, `blind_view.py`, and `assess_cs201.py` never import `identity_store`, `Student`, or `review_queue`.
- Disputed channels, unverified senders, low-confidence outputs, and unverified quotes pause for human review.
- Nothing moves to `feedback_sent` without professor approval (`states.State.APPROVED`).
