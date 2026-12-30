"""Facial geometry: eye aspect ratio, mouth aspect ratio, head yaw.

Every function takes a mapping of MediaPipe FaceMesh landmark index ->
(x, y, z) in normalised image coordinates, which is what
``mediapipe.solutions.face_mesh`` returns. Nothing here imports MediaPipe or
OpenCV, so the maths can be unit tested with synthetic landmarks.

Only x and y are used: MediaPipe's z is a relative depth estimate and is too
noisy at the scale of an eye to help these ratios.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

Point = Sequence[float]
Landmarks = Mapping[int, Point]

# MediaPipe FaceMesh indices (468-point mesh).
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH_VERTICAL = ((13, 14), (82, 87), (312, 317))
MOUTH_HORIZONTAL = (78, 308)
NOSE_TIP = 1
LEFT_FACE_EDGE = 234
RIGHT_FACE_EDGE = 454


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _eye_aspect_ratio(landmarks: Landmarks, indices: Sequence[int]) -> float:
    """EAR for one eye: (|p2-p6| + |p3-p5|) / (2 * |p1-p4|).

    p1 and p4 are the eye corners; the other four are lid points. The ratio
    is scale invariant, which is why it works at any distance from the camera.
    """
    p1, p2, p3, p4, p5, p6 = (landmarks[i] for i in indices)
    horizontal = _dist(p1, p4)
    if horizontal == 0.0:
        return 0.0
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * horizontal)


def eye_aspect_ratio(landmarks: Landmarks) -> float:
    """Mean EAR of both eyes. Wide open eyes sit around 0.25-0.35."""
    return 0.5 * (
        _eye_aspect_ratio(landmarks, LEFT_EYE)
        + _eye_aspect_ratio(landmarks, RIGHT_EYE)
    )


def mouth_aspect_ratio(landmarks: Landmarks) -> float:
    """MAR: mouth opening relative to mouth width.

    Three vertical distances over twice the mouth width. A closed mouth sits
    near 0.1; a real yawn is well above 0.6.
    """
    left, right = (landmarks[i] for i in MOUTH_HORIZONTAL)
    width = _dist(left, right)
    if width == 0.0:
        return 0.0
    vertical = sum(_dist(landmarks[a], landmarks[b]) for a, b in MOUTH_VERTICAL)
    return vertical / (2.0 * width)


def head_yaw_degrees(landmarks: Landmarks) -> float:
    """Rough head yaw from nose displacement between the two face edges.

    This is an uncalibrated proxy, not a solved pose: it assumes a roughly
    frontal camera and a face that fills a similar part of the frame. It is
    good enough to tell "looking at the road" from "looking at the passenger",
    which is all the distraction rule needs. Positive means the nose sits
    closer to the right edge of the image.

    For a calibrated angle use ``cv2.solvePnP`` with a face model instead.
    """
    nose = landmarks[NOSE_TIP]
    left = _dist(nose, landmarks[LEFT_FACE_EDGE])
    right = _dist(nose, landmarks[RIGHT_FACE_EDGE])
    total = left + right
    if total == 0.0:
        return 0.0
    return (left - right) / total * 90.0
