from driver_monitor.config import Thresholds
from driver_monitor.state import DecisionEngine, FrameSignals

FPS = 30.0
DT = 1.0 / FPS


def signals(ts, ear=None, mar=None, yaw=None, face=True, phone=False):
    return FrameSignals(ts=ts, face_present=face, ear=ear, mar=mar,
                        yaw_degrees=yaw, phone_detected=phone)


def feed(engine, start, stop, **kwargs):
    """Feed frames from start to stop seconds, return all alerts."""
    events, ts = [], start
    while ts < stop - 1e-9:
        events.extend(engine.update(signals(ts, **kwargs)))
        ts = round(ts + DT, 6)
    return events


def test_eyes_closed_briefly_do_not_alert():
    engine = DecisionEngine()
    assert feed(engine, 0.0, 0.3, ear=0.10) == []


def test_drowsy_needs_the_full_window():
    engine = DecisionEngine()
    assert feed(engine, 0.0, 9.5, ear=0.10) == []
    events = feed(engine, 9.5, 10.5, ear=0.10)
    assert len(events) == 1
    assert events[0].kind == "drowsy"
    assert 10.0 <= events[0].ts < 10.1
    assert events[0].metrics["closed_seconds"] >= 10.0


def test_drowsy_timer_resets_when_eyes_reopen():
    engine = DecisionEngine()
    feed(engine, 0.0, 6.0, ear=0.10)      # six seconds shut
    feed(engine, 6.0, 6.5, ear=0.30)      # blink open, timer resets
    assert feed(engine, 6.5, 15.0, ear=0.10) == []  # 8.5 s, not enough


def test_one_yawn_is_not_enough_and_a_long_yawn_counts_once():
    engine = DecisionEngine()
    assert feed(engine, 0.0, 12.0, ear=0.30, mar=0.80) == []


def test_two_yawns_trigger_the_alert():
    engine = DecisionEngine()
    feed(engine, 0.0, 2.0, ear=0.30, mar=0.80)    # yawn 1
    feed(engine, 2.0, 4.0, ear=0.30, mar=0.10)    # mouth shut
    events = feed(engine, 4.0, 6.0, ear=0.30, mar=0.80)  # yawn 2
    assert [e.kind for e in events] == ["yawn"]
    assert events[0].metrics["yawns"] == 2


def test_yawns_outside_the_window_are_forgotten():
    engine = DecisionEngine(Thresholds(yawn_window_seconds=10.0))
    feed(engine, 0.0, 2.0, ear=0.30, mar=0.80)     # yawn 1
    feed(engine, 2.0, 30.0, ear=0.30, mar=0.10)    # 28 s of normal driving
    assert feed(engine, 30.0, 32.0, ear=0.30, mar=0.80) == []


def test_phone_needs_two_seconds():
    engine = DecisionEngine()
    assert feed(engine, 0.0, 1.9, ear=0.30, mar=0.10, phone=True) == []
    events = feed(engine, 1.9, 2.5, ear=0.30, mar=0.10, phone=True)
    assert [e.kind for e in events] == ["phone"]


def test_looking_away_needs_three_seconds():
    engine = DecisionEngine()
    assert feed(engine, 0.0, 2.9, ear=0.30, mar=0.10, yaw=45.0) == []
    events = feed(engine, 2.9, 3.5, ear=0.30, mar=0.10, yaw=45.0)
    assert [e.kind for e in events] == ["distracted"]


def test_no_face_after_thirty_seconds_then_rearms():
    engine = DecisionEngine()
    assert feed(engine, 0.0, 29.9, face=False) == []
    events = feed(engine, 29.9, 30.5, face=False)
    assert [e.kind for e in events] == ["no_face"]
    assert feed(engine, 30.5, 45.0, face=False) == []


def test_face_returning_clears_the_absence_timer():
    engine = DecisionEngine()
    feed(engine, 0.0, 20.0, face=False)
    feed(engine, 20.0, 20.5, ear=0.30, mar=0.10)
    assert feed(engine, 20.5, 40.0, face=False) == []


def test_reset_clears_state():
    engine = DecisionEngine()
    feed(engine, 0.0, 9.0, ear=0.10)
    engine.reset()
    assert feed(engine, 9.0, 18.0, ear=0.10) == []
