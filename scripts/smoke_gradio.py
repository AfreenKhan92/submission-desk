"""Smoke-test the Gradio UI's public event endpoints."""

from __future__ import annotations

import re
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gradio_client import Client
from scripts import gradio_app
from submission_desk import assessment_store, identity_store
from submission_desk.assess_cs201 import BandAssessmentOutput, get_band_drafts


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _first_output(result: object) -> object:
    return result[0] if isinstance(result, (tuple, list)) else result


def _fake_band_assessment(prompt, schema, system=None):
    match = re.search(r"Student answer \(Q\d+\):\n(.*)$", prompt, re.DOTALL)
    if match is None:
        raise AssertionError("assessment prompt did not contain the answer section")
    quote = next(
        (line.strip() for line in match.group(1).splitlines() if line.strip()),
        "",
    )
    return schema(
        band="Good",
        evidence_quote=quote,
        reason="Smoke test used a quote from the supplied answer.",
        confidence=0.9,
    )


def main() -> int:
    app = gradio_app.build_app()
    try:
        port = _free_port()
        app.launch(
            server_name="127.0.0.1",
            server_port=port,
            prevent_thread_lock=True,
            quiet=True,
        )
        client = Client(f"http://127.0.0.1:{port}", verbose=False)

        run_result = client.predict(api_name="/_run")
        run_message = str(_first_output(run_result))
        assert "Pipeline ran on 13 submissions" in run_message, run_message

        similarity_output = str(client.predict(api_name="/run_similarity"))
        assert "A3_sayan.pdf" in similarity_output, similarity_output

        help_result = client.predict(
            "Is question 3 compulsory?",
            api_name="/ask_help",
        )
        print(f"Help endpoint returned: {help_result!r}")

        failure_output = str(client.predict(api_name="/run_failure_demo"))
        assert "Failure Wrapper Trace" in failure_output, failure_output

        match_choice = next(
            choice
            for choice in gradio_app.match_choices()
            if "Assgn3_22CSE09.pdf" in choice
        )
        student_choice = next(
            choice
            for choice in gradio_app._roster_choices()
            if choice.startswith("CSE/22/009 |")
        )
        match_result = gradio_app.confirm_match(
            match_choice,
            student_choice,
            "smoke-test",
        )
        match_message = str(_first_output(match_result))
        assert "blind answers exported" in match_message, match_message

        matched_item = next(
            item
            for item in gradio_app.DESK.results or []
            if item.submission.files
            and item.submission.files[0].original_filename
            == "Assgn3_22CSE09.pdf"
        )
        token = identity_store.blind_export_token(
            matched_item.submission.submission_id, gradio_app.ID_DB
        )
        assert token is not None
        assert len(
            assessment_store.answers_for_token(token, gradio_app.ASS_DB)
        ) == 4

        real_assessment = gradio_app.run_cs201_draft_assessment

        def smoke_assessment(runtime_dir, db_dir, **kwargs):
            return real_assessment(
                runtime_dir,
                db_dir,
                target_student_ids=("CSE/22/009",),
                ask_fn=_fake_band_assessment,
                **kwargs,
            )

        gradio_app.run_cs201_draft_assessment = smoke_assessment
        try:
            draft_result = client.predict(False, api_name="/generate_drafts")
        finally:
            gradio_app.run_cs201_draft_assessment = real_assessment
        draft_message = str(_first_output(draft_result))
        assert "Drafts created" in draft_message, draft_message
        assert len(get_band_drafts(token, gradio_app.ASS_DB)) == 4
        print("Gradio smoke test passed.")
        return 0
    except Exception as error:
        print(f"Gradio smoke test failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
