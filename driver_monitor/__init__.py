"""FAST Driver Monitor - a from-scratch reimplementation of a driver
monitoring pipeline (drowsiness, yawning, distraction, phone use).

The package is deliberately split so that every decision can be tested
without a camera: geometry, decision logic, alerting and the pipeline are
plain Python, and the camera/MediaPipe/YOLO layers are optional adapters.
"""

__version__ = "1.0.0"
