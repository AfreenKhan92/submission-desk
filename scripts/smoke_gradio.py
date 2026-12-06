"""Smoke-test the Gradio UI's public event endpoints."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gradio_client import Client
from scripts import gradio_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _first_output(result: object) -> object:
    return result[0] if isinstance(result, (tuple, list)) else result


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
        print("Gradio smoke test passed.")
        return 0
    except Exception as error:
        print(f"Gradio smoke test failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
