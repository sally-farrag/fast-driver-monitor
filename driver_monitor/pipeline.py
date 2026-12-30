"""The monitoring loop: frames in, alerts out."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Iterable

from .alerts import AlertDispatcher
from .state import AlertEvent, DecisionEngine, Frame, extract_signals


@dataclass
class RunSummary:
    frames: int = 0
    start_ts: float | None = None
    end_ts: float | None = None
    alerts: list[AlertEvent] = field(default_factory=list)
    dispatch_latencies_ms: list[float] = field(default_factory=list)
    stop_reason: str = "source exhausted"

    @property
    def duration(self) -> float:
        if self.start_ts is None or self.end_ts is None:
            return 0.0
        return self.end_ts - self.start_ts

    def first_alert_by_kind(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for event in self.alerts:
            out.setdefault(event.kind, event.ts)
        return out

    def as_dict(self) -> dict:
        lat = self.dispatch_latencies_ms
        return {
            "frames": self.frames,
            "duration_seconds": round(self.duration, 2),
            "alerts": [
                {"kind": e.kind, "ts": round(e.ts, 3), "message": e.message,
                 "metrics": e.metrics}
                for e in self.alerts
            ],
            "first_alert_by_kind": {
                k: round(v, 3) for k, v in self.first_alert_by_kind().items()
            },
            "dispatch_latency_ms": {
                "count": len(lat),
                "mean": round(sum(lat) / len(lat), 3) if lat else None,
                "max": round(max(lat), 3) if lat else None,
            },
            "stop_reason": self.stop_reason,
        }


class Monitor:
    """Consumes frames, keeps the engine fed, dispatches whatever fires."""

    def __init__(self, engine: DecisionEngine, dispatcher: AlertDispatcher) -> None:
        self.engine = engine
        self.dispatcher = dispatcher

    def run(self, frames: Iterable[Frame],
            stop_event: threading.Event | None = None) -> RunSummary:
        summary = RunSummary()
        for frame in frames:
            if stop_event is not None and stop_event.is_set():
                summary.stop_reason = "stopped"
                break
            if summary.start_ts is None:
                summary.start_ts = frame.ts
            summary.end_ts = frame.ts
            summary.frames += 1
            for event in self.engine.update(extract_signals(frame)):
                t0 = time.perf_counter()
                self.dispatcher.dispatch(event)
                summary.dispatch_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                summary.alerts.append(event)
        return summary
