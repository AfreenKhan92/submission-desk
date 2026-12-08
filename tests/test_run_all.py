from scripts.run_all import build_failures_section


def test_empty_run_report_does_not_claim_unobserved_events() -> None:
    report_lines = build_failures_section(
        queue_rows=[],
        triage_results=[],
        help_outcomes=[],
        draft_summaries=[],
        sim_flags=[],
        pipeline_results=[],
    )

    report = "\n".join(report_lines)
    assert report == "- No failure events recorded in this run."
    assert "Triage `M5`" not in report
    assert "Aarav `Q1`" not in report
    assert "Sneha `Q4`" not in report
