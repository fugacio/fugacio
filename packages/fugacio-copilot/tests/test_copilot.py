from fugacio.copilot import summarize_bubble_point


def test_summary_mentions_pressure_and_composition() -> None:
    summary = summarize_bubble_point(("benzene", "toluene"), (0.4, 0.6), 360.0)
    assert "bubble-point pressure" in summary
    assert "benzene 0.6" in summary
