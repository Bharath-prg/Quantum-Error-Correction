"""Automated Streamlit dashboard tests using streamlit.testing.v1.AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def test_dashboard_initial_render_and_live_simulation() -> None:
    """Verify dashboard renders cleanly and executes live Aer+Stim simulation."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Verify sidebar controls exist
    assert len(at.sidebar.selectbox) >= 3
    assert len(at.sidebar.slider) >= 1
    assert len(at.sidebar.button) >= 1

    # Reduce shots to 256 for fast test execution and click Run Simulation
    at.sidebar.number_input[0].set_value(256)
    at.sidebar.button[0].click()
    at.run(timeout=60)
    assert not at.exception

    # Verify metrics and session history updated after running simulation
    assert len(at.metric) >= 8
    history = at.session_state["experiment_history"]
    assert len(history) == 1
    assert history[0]["shots"] == 256
    assert 0.0 <= history[0]["logical_error_rate"] <= 1.0
    assert 0.0 <= history[0]["logical_fidelity"] <= 1.0
