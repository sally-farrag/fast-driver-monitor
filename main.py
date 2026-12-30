#!/usr/bin/env python3
"""Command line entry point.

    python main.py --simulate                 # no camera needed
    python main.py --camera 0                 # real webcam, MediaPipe
    python main.py --camera 0 --detect-phones # adds YOLOv8 phone detection
    python main.py --simulate --web           # phone start/stop UI on :8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from driver_monitor.alerts import (
    AlertDispatcher,
    ConsoleHandler,
    CSVEventLog,
    WebhookNotifier,
)
from driver_monitor.config import Thresholds
from driver_monitor.pipeline import Monitor
from driver_monitor.simulate import scenario_frames
from driver_monitor.state import DecisionEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real-time driver monitoring (drowsiness, yawning, "
                    "phone use, distraction).",
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument("--simulate", action="store_true",
                        help="run the built-in camera-free scenario")
    source.add_argument("--camera", type=int, metavar="N",
                        help="webcam index, usually 0")
    p.add_argument("--detect-phones", action="store_true",
                   help="run YOLOv8 phone detection (camera mode only)")
    p.add_argument("--fps", type=float, default=30.0,
                   help="simulation frame rate (default 30)")
    p.add_argument("--csv", metavar="PATH", help="append alerts to this CSV")
    p.add_argument("--json", dest="json_out", metavar="PATH",
                   help="write a JSON run summary to this file")
    p.add_argument("--webhook", metavar="URL",
                   help="POST each alert as JSON to this URL")
    p.add_argument("--web", action="store_true",
                   help="serve the start/stop web interface")
    p.add_argument("--port", type=int, default=8000, help="web port (default 8000)")
    p.add_argument("--quiet", action="store_true", help="no console alerts")
    return p


def frames_factory(args):
    if args.simulate:
        return lambda: scenario_frames(fps=args.fps)
    from driver_monitor.detector import CameraFrames
    return lambda: CameraFrames(camera_index=args.camera,
                                detect_phones=args.detect_phones)


def build_dispatcher(args) -> AlertDispatcher:
    handlers = [] if args.quiet else [ConsoleHandler()]
    if args.csv:
        handlers.append(CSVEventLog(args.csv))
    if args.webhook:
        handlers.append(WebhookNotifier(args.webhook))
    return AlertDispatcher(handlers, Thresholds().cooldowns)


def print_summary(summary, simulate: bool) -> None:
    print()
    print(f"frames processed : {summary.frames}")
    print(f"video time       : {summary.duration:.2f} s")
    if simulate:
        print("source           : built-in simulation (synthetic landmarks)")
    print(f"alerts fired     : {len(summary.alerts)}")
    if summary.alerts:
        print()
        for event in summary.alerts:
            print(f"  t={event.ts:7.2f}s  {event.kind:<10} {event.message}")
    lat = summary.dispatch_latencies_ms
    if lat:
        print()
        print(f"alert dispatch   : mean {sum(lat)/len(lat):.3f} ms, "
              f"max {max(lat):.3f} ms over {len(lat)} alerts")
        print("                   (time from decision to handlers, not "
              "camera or network latency)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.simulate and args.camera is None:
        print("Choose a source: --simulate (no camera) or --camera 0",
              file=sys.stderr)
        return 2

    dispatcher = build_dispatcher(args)

    if args.web:
        from driver_monitor.web import MonitorController, create_app
        controller = MonitorController(frames_factory(args), dispatcher,
                                       engine_factory=DecisionEngine)
        app = create_app(controller)
        print(f"Driver Monitor UI on http://0.0.0.0:{args.port} "
              f"(open it from your phone on the same network)")
        app.run(host="0.0.0.0", port=args.port)  # noqa: S104 - phone access
        return 0

    if args.simulate:
        print("Simulation: synthetic landmarks, no camera involved.")
    monitor = Monitor(DecisionEngine(Thresholds()), dispatcher)
    summary = monitor.run(frames_factory(args)())
    print_summary(summary, simulate=args.simulate)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(summary.as_dict(), indent=2), encoding="utf-8")
        print(f"summary written  : {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
