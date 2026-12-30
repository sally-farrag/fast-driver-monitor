"""Frame signals and the decision engine.

The engine is pure: feed it timestamped signals, get back alerts. It holds
all the timing state (how long the eyes have been shut, how many yawns fell
inside the window) and never touches a camera, a clock or the network. That
is what makes the behaviour testable and what makes the simulator possible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from . import geometry
from .config import Thresholds


@dataclass(frozen=True)
class Frame:
    """One processed video frame."""

    ts: float
    landmarks: Mapping[int, Sequence[float]] | None
    phone_detected: bool = False


@dataclass(frozen=True)
class FrameSignals:
    """What the engine needs to know about a single frame."""

    ts: float
    face_present: bool
    ear: float | None = None
    mar: float | None = None
    yaw_degrees: float | None = None
    phone_detected: bool = False


def extract_signals(frame: Frame) -> FrameSignals:
    """Turn landmarks into the three numbers the rules care about."""
    if not frame.landmarks:
        return FrameSignals(ts=frame.ts, face_present=False,
                            phone_detected=frame.phone_detected)
    lm = frame.landmarks
    return FrameSignals(
        ts=frame.ts,
        face_present=True,
        ear=geometry.eye_aspect_ratio(lm),
        mar=geometry.mouth_aspect_ratio(lm),
        yaw_degrees=geometry.head_yaw_degrees(lm),
        phone_detected=frame.phone_detected,
    )


@dataclass(frozen=True)
class AlertEvent:
    kind: str
    ts: float
    message: str
    metrics: dict[str, Any] = field(default_factory=dict)


class DecisionEngine:
    """Turns a stream of frame signals into alerts."""

    def __init__(self, thresholds: Thresholds | None = None) -> None:
        self.thresholds = thresholds or Thresholds()
        self._eyes_closed_since: float | None = None
        self._no_face_since: float | None = None
        self._phone_since: float | None = None
        self._distracted_since: float | None = None
        self._in_yawn = False
        self._yawns: list[float] = []

    def reset(self) -> None:
        self._eyes_closed_since = None
        self._no_face_since = None
        self._phone_since = None
        self._distracted_since = None
        self._in_yawn = False
        self._yawns.clear()

    def update(self, s: FrameSignals) -> list[AlertEvent]:
        t = self.thresholds
        events: list[AlertEvent] = []

        if not s.face_present:
            self._eyes_closed_since = None
            self._distracted_since = None
            self._in_yawn = False
            if self._no_face_since is None:
                self._no_face_since = s.ts
            absent = s.ts - self._no_face_since
            if absent >= t.no_face_seconds:
                events.append(AlertEvent(
                    "no_face", s.ts,
                    "No driver face detected for "
                    f"{absent:.0f} s - check the driver.",
                    {"absent_seconds": round(absent, 2)},
                ))
                # Re-arm from now so a long absence keeps reporting at the
                # same interval instead of firing on every frame.
                self._no_face_since = s.ts
            return events

        self._no_face_since = None

        # --- drowsiness: eyes closed continuously for drowsy_seconds ---
        if s.ear is not None and s.ear < t.ear_closed:
            if self._eyes_closed_since is None:
                self._eyes_closed_since = s.ts
            closed_for = s.ts - self._eyes_closed_since
            if closed_for >= t.drowsy_seconds:
                events.append(AlertEvent(
                    "drowsy", s.ts,
                    f"Eyes closed for {closed_for:.1f} s - drowsiness detected.",
                    {"ear": round(s.ear, 3), "closed_seconds": round(closed_for, 2)},
                ))
                self._eyes_closed_since = s.ts
        else:
            self._eyes_closed_since = None

        # --- yawning: rising edges only, counted inside a rolling window ---
        if s.mar is not None and s.mar > t.mar_yawn:
            if not self._in_yawn:
                self._in_yawn = True
                self._yawns.append(s.ts)
        else:
            self._in_yawn = False

        cutoff = s.ts - t.yawn_window_seconds
        self._yawns = [y for y in self._yawns if y >= cutoff]
        if len(self._yawns) >= t.yawn_count:
            events.append(AlertEvent(
                "yawn", s.ts,
                f"{len(self._yawns)} yawns in {t.yawn_window_seconds:.0f} s - fatigue signs.",
                {"yawns": len(self._yawns), "mar": round(s.mar or 0.0, 3)},
            ))
            self._yawns.clear()

        # --- phone use ---
        if s.phone_detected:
            if self._phone_since is None:
                self._phone_since = s.ts
            seen = s.ts - self._phone_since
            if seen >= t.phone_seconds:
                events.append(AlertEvent(
                    "phone", s.ts,
                    f"Phone visible for {seen:.1f} s - distracted driving.",
                    {"seconds": round(seen, 2)},
                ))
                self._phone_since = s.ts
        else:
            self._phone_since = None

        # --- looking away ---
        if s.yaw_degrees is not None and abs(s.yaw_degrees) >= t.yaw_degrees:
            if self._distracted_since is None:
                self._distracted_since = s.ts
            away = s.ts - self._distracted_since
            if away >= t.distracted_seconds:
                events.append(AlertEvent(
                    "distracted", s.ts,
                    f"Head turned {away:.1f} s - eyes off the road.",
                    {"yaw_degrees": round(s.yaw_degrees, 1), "seconds": round(away, 2)},
                ))
                self._distracted_since = s.ts
        else:
            self._distracted_since = None

        return events
