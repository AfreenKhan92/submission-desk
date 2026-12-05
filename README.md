# Submission Desk

Submission Desk is a foundation for processing student assignment submissions while keeping identity data separate from assessment data.

## Design rules

- Unknown facts stay unknown: extracted facts use `Field[T]`, and any known value must include evidence.
- Blind marking is structural: identity and assessment data use separate SQLite files and access modules. Assessment records contain no student identity.
- Deterministic decisions (such as timeliness, word counts, normalization, and version ordering) belong in plain code, not model-generated judgments.
- A professor approves every mark and message; feedback can only be sent after approval.
- Replayed intake uses stable submission IDs; failures can be parked in `stuck` and resumed only by a human to their prior state.
- Match, help-question, and stuck follow-ups can be recorded in the TA review queue.

## Run tests

```powershell
python -m pip install -e .
python -m pytest
```

For local settings, copy `.env.example` to `.env`. The `.env` file is local-only,
is ignored by Git, and must never be committed.

## Synthetic sample data

The deterministic course fixtures are in `data/sample/`. Regenerate them with:

```powershell
python scripts/make_sample_data.py
```

Run the plain-code intake, matching, and rule-check demo with:

```powershell
python scripts/grade_intake.py
```

The run writes its human-readable step trace to `trace.log`.
The grader prints expected and actual values for every compared field.
`expected.json` distinguishes the true student from the result expected after
matching; an unresolved submission keeps its post-matcher student ID unknown.
The trace log and TA review queue contain identity-linked information and must
never be readable by the Assessor.

Run the isolated blind-export and identity-leak checks with:

```powershell
python scripts/grade_blind.py
```

Run bounded draft assessment with the local Ollama model using:

```powershell
python scripts/run_pipeline.py --assess-limit 3
```

Omit `--assess-limit` to assess every exported, unflagged submission. The
Assessor creates drafts only; it reports confirmed rubric weight and lists
criteria still open for professor review instead of calculating a final mark.
An accepted phrase confirms its criterion with the exact matching answer text,
unless a nearby negation sends the answer to the model. A phrase miss also calls
the model. Model `not_met` becomes `no_evidence` for professor review; `met`
requires a verified quote and agreement between both passes. Disagreement or
invalid output is `unclear`. The only zero is the deterministic not-answered
rule check. Professor approval remains a separate workflow step.

Run the offline sample criterion comparison after an assessment with:

```powershell
python scripts/grade_assessor.py
```

Only this grader consumes `expected_criteria` from `data/sample/expected.json`;
those labels are not available to the assessment pipeline.

## Limits

Deterministic scrubbing cannot guarantee anonymity. Writing style, gendered
language, handwriting/OCR patterns, and unusual names or personal references
may still identify a student; flagged answers require TA review before
assessment.

## Local structured LLM client

The thin Ollama client uses `SD_MODEL` when set, otherwise `llama3.2:3b`.
It sends only the supplied prompt and optional system string with the requested
Pydantic JSON schema; it does not load identity data. Run the optional local
integration test with `python -m pytest -m integration` when Ollama is running
and the configured model is available.
