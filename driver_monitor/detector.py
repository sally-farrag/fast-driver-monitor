"""Camera adapters: MediaPipe FaceMesh and YOLO phone detection.

These are the only modules that need OpenCV, MediaPipe or Ultralytics, and
they are imported lazily so the rest of the package runs with numpy alone.
"""

from __future__ import annotations

import time
from typing import Iterator

from .state import Frame


class MissingDependency(RuntimeError):
    pass


class CameraFrames:
    """Yield Frame objects from a webcam.

    face_landmarks: MediaPipe FaceMesh, 468 points.
    phone_detection: optional YOLO model; COCO class 67 is "cell phone".
    """

    def __init__(self, camera_index: int = 0, detect_phones: bool = False,
                 phone_model: str = "yolov8n.pt", phone_confidence: float = 0.35,
                 max_fps: float | None = 30.0) -> None:
        self.camera_index = camera_index
        self.detect_phones = detect_phones
        self.phone_model = phone_model
        self.phone_confidence = phone_confidence
        self.max_fps = max_fps

    def __iter__(self) -> Iterator[Frame]:
        try:
            import cv2  # noqa: F401
        except ImportError as exc:
            raise MissingDependency(
                "Camera mode needs OpenCV and MediaPipe. Install them with:\n"
                "  pip install -r requirements-camera.txt\n"
                "Or run the camera-free demo:  python main.py --simulate"
            ) from exc
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise MissingDependency(
                "Camera mode needs MediaPipe: pip install -r requirements-camera.txt"
            ) from exc

        import cv2

        capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera {self.camera_index}")

        yolo = None
        if self.detect_phones:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise MissingDependency(
                    "Phone detection needs Ultralytics: pip install ultralytics"
                ) from exc
            yolo = YOLO(self.phone_model)

        face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5,
        )
        started = time.monotonic()
        last_frame_at = 0.0
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                now = time.monotonic()
                if self.max_fps and (now - last_frame_at) < 1.0 / self.max_fps:
                    continue
                last_frame_at = now

                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)
                landmarks = None
                if result.multi_face_landmarks:
                    mesh = result.multi_face_landmarks[0]
                    landmarks = {
                        i: (p.x, p.y, p.z) for i, p in enumerate(mesh.landmark)
                    }

                phone = False
                if yolo is not None:
                    for box in yolo.predict(image, verbose=False, conf=self.phone_confidence)[0].boxes:
                        if int(box.cls[0]) == 67:
                            phone = True
                            break

                yield Frame(ts=time.monotonic() - started,
                            landmarks=landmarks, phone_detected=phone)
        finally:
            face_mesh.close()
            capture.release()
