import csv
import json

import pytest

from driver_monitor.alerts import AlertDispatcher, CSVEventLog, WebhookNotifier
from driver_monitor.config import Thresholds
from driver_monitor.pipeline import Monitor
from driver_monitor.simulate import make_face, scenario_frames
from driver_monitor.state import DecisionEngine, Frame


def test_full_scenario_fires_every_rule():
    monitor = Monitor(DecisionEngine(), AlertDispatcher([]))
    summary = monitor.run(scenario_frames(fps=30.0))

    kinds = [e.kind for e in summary.alerts]
    assert set(kinds) == {"drowsy", "yawn", "phone", "distracted", "no_face"}
    assert summary.frames == 2400
    assert summary.duration == pytest.approx(79.9667, abs=0.01)


def test_drowsiness_alert_lands_one_window_after_eyes_close():
    monitor = Monitor(DecisionEngine(), AlertDispatcher([]))
    summary = monitor.run(scenario_frames(fps=30.0))
    drowsy_at = summary.first_alert_by_kind()["drowsy"]
    # Eyes close at t=5, window is 10 s, so the alert belongs at t=15 (+1 frame).
    assert 15.0 <= drowsy_at < 15.1


def test_dispatch_latency_is_measured():
    monitor = Monitor(DecisionEngine(), AlertDispatcher([]))
    summary = monitor.run(scenario_frames(fps=30.0))
    assert len(summary.dispatch_latencies_ms) == len(summary.alerts)
    assert max(summary.dispatch_latencies_ms) < 100.0


def test_cooldown_suppresses_repeats():
    dispatcher = AlertDispatcher([], cooldowns={"drowsy": 20.0})
    engine = DecisionEngine()
    monitor = Monitor(engine, dispatcher)
    # 40 seconds of closed eyes at 1 fps would produce four engine alerts.
    frames = [Frame(ts=float(t), landmarks=make_face(ear=0.05)) for t in range(40)]
    summary = monitor.run(frames)
    assert len(summary.alerts) > 1
    assert dispatcher.suppressed >= 1


def test_csv_log_records_every_dispatched_alert(tmp_path):
    path = tmp_path / "events.csv"
    dispatcher = AlertDispatcher([CSVEventLog(path)])
    monitor = Monitor(DecisionEngine(), dispatcher)
    summary = monitor.run(scenario_frames(fps=30.0))

    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # The engine may re-arm and fire again inside a cooldown; the dispatcher
    # is what decides how many alerts actually reach the log.
    assert len(rows) == len(summary.alerts) - dispatcher.suppressed
    assert {r["kind"] for r in rows} == {"drowsy", "yawn", "phone", "distracted", "no_face"}
    assert json.loads(rows[0]["metrics"]) is not None


def test_webhook_receives_json():
    received = []

    def fake_post(url, body, timeout):
        received.append(json.loads(body.decode("utf-8")))
        return 200

    notifier = WebhookNotifier("https://example.invalid/hook", poster=fake_post)
    dispatcher = AlertDispatcher([notifier])
    monitor = Monitor(DecisionEngine(), dispatcher)
    summary = monitor.run(scenario_frames(fps=30.0))

    assert len(received) == len(summary.alerts) - dispatcher.suppressed
    assert {"kind", "message", "ts", "metrics"} <= set(received[0])


def test_a_dead_webhook_does_not_stop_monitoring():
    def broken_post(url, body, timeout):
        raise OSError("connection refused")

    notifier = WebhookNotifier("https://example.invalid/hook", poster=broken_post)
    monitor = Monitor(DecisionEngine(), AlertDispatcher([notifier]))
    summary = monitor.run(scenario_frames(fps=30.0))

    assert summary.frames == 2400
    assert notifier.errors


def test_summary_serialises():
    monitor = Monitor(DecisionEngine(), AlertDispatcher([]))
    data = monitor.run(scenario_frames(fps=30.0)).as_dict()
    assert data["frames"] == 2400
    assert data["alerts"][0]["kind"]
    assert set(data["dispatch_latency_ms"]) == {"count", "mean", "max"}


def test_camera_mode_explains_its_missing_dependencies():
    import pytest as _pytest

    from driver_monitor.detector import CameraFrames, MissingDependency

    frames = CameraFrames(camera_index=0)
    try:
        next(iter(frames))
    except MissingDependency as exc:
        assert "requirements-camera.txt" in str(exc)
    except RuntimeError as exc:  # cv2 present but no camera attached
        assert "camera" in str(exc).lower()
    else:  # pragma: no cover - only when a real camera exists
        _pytest.skip("a camera is attached")
