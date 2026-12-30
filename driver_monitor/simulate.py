"""Synthetic faces and scripted drives.

Two jobs: give the tests a way to produce landmarks with a known eye and
mouth geometry, and give anyone evaluating this repository a way to watch the
whole pipeline run - geometry, rules, alerting, CSV log - with no camera, no
MediaPipe and no video file.

The generator builds only the landmark indices the geometry module reads, but
it builds them from the same maths (corner-to-corner width, lid separation),
so an EAR or MAR printed here is computed exactly as it would be from a real
face.
"""

from __future__ import annotations

from typing import Iterator

from .state import Frame

# Face box in normalised coordinates. A real FaceMesh returns 468 points
# spread over the frame; these anchors are enough for the three measures.
FACE_CENTER_X = 0.50
EYE_Y = 0.45
EYE_HALF_WIDTH = 0.030
EYE_OFFSET_X = 0.080
MOUTH_Y = 0.62
MOUTH_HALF_WIDTH = 0.050
FACE_EDGE_Y = 0.50
FACE_EDGE_HALF_SPAN = 0.200


def _eye(cx: float, cy: float, ear: float) -> dict[int, tuple[float, float]]:
    """Six lid/corner points for one eye, arranged so EAR comes out as asked.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|); with a corner-to-corner width
    of w and a lid separation of v on both sides this is exactly v / w.
    """
    w = EYE_HALF_WIDTH * 2.0
    v = ear * w
    return {
        0: (cx - EYE_HALF_WIDTH, cy),          # p1 left corner
        1: (cx - EYE_HALF_WIDTH / 3.0, cy - v / 2.0),  # p2 upper
        2: (cx + EYE_HALF_WIDTH / 3.0, cy - v / 2.0),  # p3 upper
        3: (cx + EYE_HALF_WIDTH, cy),          # p4 right corner
        4: (cx + EYE_HALF_WIDTH / 3.0, cy + v / 2.0),  # p5 lower
        5: (cx - EYE_HALF_WIDTH / 3.0, cy + v / 2.0),  # p6 lower
    }


def _mouth(cx: float, cy: float, mar: float) -> dict[int, tuple[float, float]]:
    """Corners and three vertical pairs arranged so MAR comes out as asked.

    MAR = sum(three vertical gaps) / (2 * mouth width), so each gap is
    mar * 2 * width / 3.
    """
    w = MOUTH_HALF_WIDTH * 2.0
    gap = mar * 2.0 * w / 3.0
    pts = {
        78: (cx - MOUTH_HALF_WIDTH, cy),
        308: (cx + MOUTH_HALF_WIDTH, cy),
    }
    for pair, dx in zip(((13, 14), (82, 87), (312, 317)), (-0.02, 0.0, 0.02)):
        pts[pair[0]] = (cx + dx, cy - gap / 2.0)
        pts[pair[1]] = (cx + dx, cy + gap / 2.0)
    return pts


def _nose_for_yaw(yaw_degrees: float) -> tuple[float, float]:
    """Place the nose so head_yaw_degrees() returns the asked angle.

    The yaw proxy grows monotonically as the nose moves toward the right edge,
    so a short bisection is enough. Anything beyond about +-70 degrees is not
    reachable with a face this size, which is fine: the rule only cares about
    "looking away".
    """
    lo, hi = -FACE_EDGE_HALF_SPAN, FACE_EDGE_HALF_SPAN
    for _ in range(60):
        mid = (lo + hi) / 2.0
        nose_x = FACE_CENTER_X + mid
        left = ((nose_x - (FACE_CENTER_X - FACE_EDGE_HALF_SPAN)) ** 2 + 0.05 ** 2) ** 0.5
        right = ((FACE_CENTER_X + FACE_EDGE_HALF_SPAN - nose_x) ** 2 + 0.05 ** 2) ** 0.5
        yaw = (left - right) / (left + right) * 90.0
        if yaw < yaw_degrees:
            lo = mid
        else:
            hi = mid
    return FACE_CENTER_X + (lo + hi) / 2.0, 0.55


def make_face(ear: float = 0.30, mar: float = 0.12,
              yaw_degrees: float = 0.0) -> dict[int, tuple[float, float, float]]:
    """A synthetic FaceMesh-compatible landmark map."""
    left = _eye(FACE_CENTER_X - EYE_OFFSET_X, EYE_Y, ear)
    right = _eye(FACE_CENTER_X + EYE_OFFSET_X, EYE_Y, ear)
    mouth = _mouth(FACE_CENTER_X, MOUTH_Y, mar)
    nose_x, nose_y = _nose_for_yaw(yaw_degrees)

    landmarks: dict[int, tuple[float, float, float]] = {}
    from .geometry import LEFT_EYE, RIGHT_EYE, MOUTH_VERTICAL, MOUTH_HORIZONTAL

    for index, local in zip(LEFT_EYE, range(6)):
        x, y = left[local]
        landmarks[index] = (x, y, 0.0)
    for index, local in zip(RIGHT_EYE, range(6)):
        x, y = right[local]
        landmarks[index] = (x, y, 0.0)
    for pair in MOUTH_VERTICAL:
        for index in pair:
            x, y = mouth[index]
            landmarks[index] = (x, y, 0.0)
    for index in MOUTH_HORIZONTAL:
        x, y = mouth[index]
        landmarks[index] = (x, y, 0.0)
    landmarks[1] = (nose_x, nose_y, 0.0)
    landmarks[234] = (FACE_CENTER_X - FACE_EDGE_HALF_SPAN, FACE_EDGE_Y, 0.0)
    landmarks[454] = (FACE_CENTER_X + FACE_EDGE_HALF_SPAN, FACE_EDGE_Y, 0.0)
    return landmarks


def scenario_frames(fps: float = 30.0) -> Iterator[Frame]:
    """A scripted 80 second drive that exercises every rule once.

    Timeline (seconds):
        0-5    alert and looking at the road
        5-16   eyes closed -> drowsiness alert
        16-20  awake again
        20-24  two yawns -> yawning alert
        24-27  normal
        27-32  phone in hand -> phone alert
        32-36  normal
        36-40  head turned to the passenger -> distraction alert
        40-44  normal
        44-78  no face in frame -> no-face alert
        78-80  back to normal
    """
    frame = 0
    while frame / fps < 80.0:
        t = frame / fps
        phone = 27.0 <= t < 32.0
        if 44.0 <= t < 78.0:
            landmarks = None
        elif 5.0 <= t < 16.0:
            landmarks = make_face(ear=0.05, mar=0.10)
        elif 20.0 <= t < 21.5 or 22.5 <= t < 24.0:
            landmarks = make_face(ear=0.28, mar=0.75)
        elif 36.0 <= t < 40.0:
            landmarks = make_face(ear=0.30, mar=0.12, yaw_degrees=45.0)
        else:
            landmarks = make_face(ear=0.30, mar=0.12)
        yield Frame(ts=round(t, 4), landmarks=landmarks, phone_detected=phone)
        frame += 1
