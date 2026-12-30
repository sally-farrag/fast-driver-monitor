# FAST Driver Monitor

Real-time driver monitoring with a webcam: drowsiness from eye closure,
fatigue from yawning, distraction from head turn, phone use from object
detection, and an audible or webhook alert when any of them fires.

This repository is a **clean reimplementation** of the system described in my
2026 graduation project at Pharos University in Alexandria. It is written from
the project's final presentation and published as a readable, testable version
of the same design. It is **not** the original team's submitted code, and the
results reported in that presentation are not results of this code.

## What actually runs

| Mode | Command | Verified |
| --- | --- | --- |
| Camera-free simulation of a scripted 80 s drive | `python main.py --simulate` | Yes, run in this repo |
| Test suite (geometry, rules, alerting, web) | `pytest -q` | Yes, 34 tests pass |
| Phone start/stop web interface | `python main.py --simulate --web` | Yes, covered by tests |
| Live webcam + MediaPipe FaceMesh | `python main.py --camera 0` | No camera in the build environment |
| YOLOv8 phone detection | `python main.py --camera 0 --detect-phones` | Not executed here |

The first three need only Python and numpy (plus Flask for the web page). The
last two need OpenCV, MediaPipe and Ultralytics, and a camera to point at a
face; they are wired to the documented APIs but have not been run in this
repository's development environment.

## Quick start

```bash
pip install -r requirements.txt

# watch the whole pipeline run with synthetic landmarks - no camera
python main.py --simulate

# same, but log to CSV and write a JSON summary
python main.py --simulate --csv events.csv --json summary.json

# real camera (needs the camera extras)
pip install -r requirements-camera.txt
python main.py --camera 0

# phone-controlled start/stop page on port 8000
pip install -r requirements-web.txt
python main.py --simulate --web
```

## How it works

```
frames ──► landmarks ──► signals ──► rules ──► alerts ──► handlers
           MediaPipe     EAR/MAR/   timing    console
           FaceMesh      yaw        state     CSV log
           (+ YOLO                 machine   webhook
            phone)
```

* `driver_monitor/geometry.py` - eye aspect ratio, mouth aspect ratio and a
  head-yaw proxy from FaceMesh landmarks. Pure maths, no camera.
* `driver_monitor/state.py` - the decision engine. It owns all the timing:
  how long the eyes have been shut, how many yawns fell inside the window,
  how long the face has been missing. Pure and deterministic, so it is tested
  frame by frame.
* `driver_monitor/alerts.py` - console, CSV log and HTTP webhook handlers,
  behind a dispatcher that enforces a per-alert cooldown so a held condition
  does not spam the driver.
* `driver_monitor/pipeline.py` - the loop that ties frames to the engine and
  the engine to the handlers.
* `driver_monitor/detector.py` - the only place that touches OpenCV, MediaPipe
  or Ultralytics. Imported lazily.
* `driver_monitor/simulate.py` - synthetic faces and a scripted drive, so the
  whole thing can be demonstrated and tested without a camera.
* `driver_monitor/web.py` - the start/stop page, run in a background thread.

## Thresholds

Defaults come from the original project's design and are configurable in
`driver_monitor/config.py`:

| Rule | Default |
| --- | --- |
| Eyes closed (drowsy) | EAR < 0.18 held 10 s |
| Yawning | MAR > 0.6, two yawns within 60 s |
| Phone use | visible 2 s (YOLO class `cell phone`) |
| Looking away | head yaw >= 30 degrees held 3 s |
| No face in frame | 30 s |
| Cooldown between alerts of the same kind | 15-30 s |

## What was measured here

Measured on this code, in this repository, on the built-in simulation
(Python 3.10, 30 fps, 2400 frames = 80 s of video):

| Measurement | Result |
| --- | --- |
| Test suite | 34 tests pass |
| Drowsiness alert timing | fires at t = 15.00 s when the eyes close at t = 5.00 s, i.e. the configured 10 s window plus the first frame past it |
| Alerts fired in the scripted drive | 6 (drowsy, yawn, phone x2, distracted, no face) |
| Time from decision to handlers | mean 0.033 ms, max 0.079 ms |

The dispatch figure is the cost of calling the handlers, nothing more. It is
not camera latency, not inference time and not notification delivery time.

## What this code does not claim

* **No accuracy figures.** Sensitivity, specificity and false-positive rate
  for this code have not been measured on any dataset, so none are quoted. The
  simulation exercises the rules; it is not a validation set.
* **No notification latency figure.** The original project reported an
  average notification latency for its WhatsApp alerts. This repository sends
  an HTTP webhook and does not measure delivery.
* **The yaw estimate is a proxy.** It is derived from where the nose sits
  between the face edges, not from a solved head pose. It separates "facing
  the road" from "facing the passenger" and is not a calibrated angle.
* **Thresholds are not tuned.** 0.18 and 0.6 are the values the original
  project used. They depend on camera placement, glasses and lighting.
* **Webcam mode is untested here.** See the table above.

## The original project

FAST Driver Monitor was a five-person graduation project (CSAI, Pharos
University in Alexandria, 2026), supervised by Dr. Hesham Elkad. The system
combined MediaPipe FaceMesh landmarks with YOLOv8 object detection, sent
WhatsApp alerts with a captured image through Twilio, uploaded evidence to
Cloudinary, logged events to CSV and produced PDF trip reports.

The project's reported results for drowsiness detection: **94% sensitivity,
92% specificity, and an average alert latency of 640 ms**. Those three figures
describe the original system's drowsiness detection. They are the project's
own measurements; nothing in this repository reproduces or validates them, and
they are not results of the code here.

## Layout

```
driver_monitor/   package (geometry, state, alerts, pipeline, detector, web, simulate)
tests/            pytest suite
main.py           command line entry point
```

## Licence

MIT, see `LICENSE`.
