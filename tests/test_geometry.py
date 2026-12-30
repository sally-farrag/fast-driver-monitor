import pytest

from driver_monitor import geometry
from driver_monitor.simulate import make_face


def test_open_eyes_read_as_open():
    ear = geometry.eye_aspect_ratio(make_face(ear=0.30))
    assert ear == pytest.approx(0.30, abs=0.01)


def test_closed_eyes_fall_below_the_threshold():
    ear = geometry.eye_aspect_ratio(make_face(ear=0.05))
    assert ear < 0.18


def test_closed_mouth_reads_low():
    assert geometry.mouth_aspect_ratio(make_face(mar=0.12)) == pytest.approx(0.12, abs=0.01)


def test_yawning_mouth_reads_high():
    assert geometry.mouth_aspect_ratio(make_face(mar=0.75)) == pytest.approx(0.75, abs=0.01)


def test_straight_ahead_face_has_no_yaw():
    assert abs(geometry.head_yaw_degrees(make_face(yaw_degrees=0.0))) < 1.0


@pytest.mark.parametrize("angle", [-45.0, -25.0, 25.0, 45.0])
def test_yaw_sign_and_magnitude(angle):
    yaw = geometry.head_yaw_degrees(make_face(yaw_degrees=angle))
    assert yaw == pytest.approx(angle, abs=2.0)


def test_ear_is_scale_invariant():
    face = make_face(ear=0.25)
    scaled = {i: (x * 0.5, y * 0.5, z) for i, (x, y, z) in face.items()}
    assert geometry.eye_aspect_ratio(scaled) == pytest.approx(
        geometry.eye_aspect_ratio(face), abs=1e-9)


def test_degenerate_landmarks_do_not_divide_by_zero():
    flat = {i: (0.5, 0.5, 0.0) for i in range(468)}
    assert geometry.eye_aspect_ratio(flat) == 0.0
    assert geometry.mouth_aspect_ratio(flat) == 0.0
    assert geometry.head_yaw_degrees(flat) == 0.0
