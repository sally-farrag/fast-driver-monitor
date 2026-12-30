"""Thresholds and tunables.

The default values are the ones the original graduation project used, as
documented in its final presentation: EAR < 0.18 held for 10 s, MAR > 0.6
with two yawns, a 30 s no-face timeout, and YOLO phone detection.
They are defaults, not measured constants of this code.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Thresholds:
    # Eye aspect ratio below this counts as "eyes closed".
    ear_closed: float = 0.18
    # Mouth aspect ratio above this counts as "mouth open / yawning".
    mar_yawn: float = 0.60
    # How long the eyes must stay closed before a drowsiness alert fires.
    drowsy_seconds: float = 10.0
    # Yawns needed inside the window before a yawning alert fires.
    yawn_count: int = 2
    yawn_window_seconds: float = 60.0
    # How long the face may be missing before an alert fires.
    no_face_seconds: float = 30.0
    # How long a phone must be visible before an alert fires.
    phone_seconds: float = 2.0
    # Head yaw beyond this is treated as looking away.
    yaw_degrees: float = 30.0
    # How long the driver may look away before a distraction alert fires.
    distracted_seconds: float = 3.0
    # Minimum gap between two alerts of the same kind, so a held condition
    # does not spam the driver or the webhook.
    cooldowns: dict = field(
        default_factory=lambda: {
            "drowsy": 20.0,
            "yawn": 30.0,
            "phone": 15.0,
            "no_face": 30.0,
            "distracted": 20.0,
        }
    )
