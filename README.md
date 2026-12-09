# Submission Desk

Assignment-submission desk with structural blind marking, deterministic rule checks, and bounded local-LLM assistance (`llama3.2:3b` via Ollama).

## Run it

```powershell
pip install -r requirements.txt
ollama pull llama3.2:3b
python scripts/run_all.py
python scripts/gradio_app.py
```

- `python -m pip install -e .` also installs the package in editable mode if needed.
- `python scripts/run_all.py` builds `data/runtime/cs201` from the course pack, runs deterministic intake/matching/rules, message triage, help desk, blind banded draft assessment, and similarity checks, and writes `docs/evaluation.md`.
- `python scripts/gradio_app.py` opens the review UI at `http://127.0.0.1:7860`. Ollama is only needed for triage, help answers, and draft marking. **Build and run pipeline** resets all human decisions.
- The CS201 course pack is in `data/cs201`; `data/sample` is only regression test data.

## Hard parts

**A small model:** The pipeline runs on `llama3.2:3b` via Ollama (`temperature=0`, `seed=42`). It never decides what code can decide. Every model call goes through one wrapper: schema check, one repair retry, verbatim quote check, confidence threshold, and then a human queue. Even so, it still over-marks in runs, which is why plain code checks Q2/Q3 and the professor approves every mark.

**Blind marking:** Identity and answers live in two separate SQLite files with no shared tables. The assessor opens only the blind file, whose records have no name or roll fields. A scrubber removes identifiers and flags possible names, and automated tests fail if assessor code imports identity code.

**Rules in code, language in the model:** Lateness, extension authority, word limits, versions, matching, and mark arithmetic are all plain code. The model only reads messy language. A student request never grants an extension; only a human confirmation does.

**Grounding:** Help answers come from numbered course-note lines; every cited line must exist and have been retrieved, invented line numbers are rejected, and unsupported questions go to the TA queue. Assessment quotes must appear verbatim in the student's answer, or the item is held for review.

## Limitations

- Model assessment ran on four students (Aarav, Meghna, Sneha, Priya).
- The reference marks are hand-written by me.
- The similarity threshold (`0.17`) was set using this data.
- The code sandbox restricts imports, builtins, and execution time, but is not escape-proof.
- Handwritten work (the JPG) is left for a human to read.

## Files

- [Evaluation report](docs/evaluation.md) — full CS201 run results across deterministic intake/matching/rules, triage, help desk, blind assessment, similarity check, and failures caught.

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
