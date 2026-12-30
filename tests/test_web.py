import time

import pytest

pytest.importorskip("flask", reason="web mode needs Flask")

from driver_monitor.alerts import AlertDispatcher  # noqa: E402
from driver_monitor.simulate import scenario_frames  # noqa: E402
from driver_monitor.state import DecisionEngine  # noqa: E402
from driver_monitor.web import MonitorController, create_app  # noqa: E402


@pytest.fixture()
def client():
    controller = MonitorController(
        frames_factory=lambda: scenario_frames(fps=120.0),
        dispatcher=AlertDispatcher([]),
        engine_factory=DecisionEngine,
    )
    app = create_app(controller)
    app.config.update(TESTING=True)
    return app.test_client()


def test_page_renders_start_and_stop(client):
    html = client.get("/").get_data(as_text=True)
    assert "Driver Monitor" in html
    assert "/start" in html and "/stop" in html


def test_status_is_json_before_any_run(client):
    data = client.get("/status").get_json()
    assert data["running"] is False
    assert data["last_run"] is None


def test_start_then_stop_leaves_a_run_summary(client):
    assert client.post("/start").get_json()["started"] is True
    deadline = time.time() + 10
    while time.time() < deadline:
        status = client.get("/status").get_json()
        if not status["running"]:
            break
        time.sleep(0.05)
    assert status["last_run"] is not None
    assert status["last_run"]["frames"] > 0
    client.post("/stop")
