"""Alert delivery.

The engine decides *that* something happened; handlers decide where it goes.
Three are included: the console, a CSV event log (the original project logged
events to CSV too) and an HTTP webhook, which is how a WhatsApp/Twilio
message gets sent without pulling an SDK into the core package.

Every handler is best-effort: a dead webhook must never stop monitoring.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Protocol

from .config import Thresholds
from .state import AlertEvent


class AlertHandler(Protocol):
    def handle(self, event: AlertEvent) -> None: ...


class ConsoleHandler:
    """Print alerts to stdout with a wall-clock timestamp."""

    def __init__(self, stream: Callable[[str], None] = print) -> None:
        self._write = stream

    def handle(self, event: AlertEvent) -> None:
        stamp = time.strftime("%H:%M:%S")
        self._write(f"[{stamp}] {event.kind.upper():10} {event.message}")


class CSVEventLog:
    """Append every alert to a CSV file, one row per event."""

    FIELDS = ("event_ts", "kind", "message", "metrics")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=self.FIELDS).writeheader()

    def handle(self, event: AlertEvent) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=self.FIELDS).writerow({
                "event_ts": f"{event.ts:.3f}",
                "kind": event.kind,
                "message": event.message,
                "metrics": json.dumps(event.metrics, sort_keys=True),
            })


class WebhookNotifier:
    """POST each alert as JSON to a webhook URL.

    Works with anything that accepts a JSON body: a Twilio WhatsApp relay, an
    n8n/Make hook, a small Flask endpoint. Failures are reported once per
    alert on stderr and swallowed - monitoring continues.
    """

    def __init__(self, url: str, timeout: float = 5.0,
                 poster: Callable[[str, bytes, float], int] | None = None) -> None:
        self.url = url
        self.timeout = timeout
        self._post = poster or _http_post
        self.errors: list[str] = []

    def handle(self, event: AlertEvent) -> None:
        body = json.dumps({
            "kind": event.kind,
            "message": event.message,
            "ts": round(event.ts, 3),
            "metrics": event.metrics,
        }).encode("utf-8")
        try:
            self._post(self.url, body, self.timeout)
        except Exception as exc:  # noqa: BLE001 - never break the monitor loop
            self.errors.append(f"{event.kind}: {exc}")


def _http_post(url: str, body: bytes, timeout: float) -> int:
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.status


class AlertDispatcher:
    """Fans an alert out to every handler, with a per-kind cooldown.

    Cooldowns are tracked against the alert's own timestamp rather than the
    wall clock, so behaviour is identical in real time and in a simulation
    that runs as fast as the CPU allows.
    """

    def __init__(self, handlers: Iterable[AlertHandler] = (),
                 cooldowns: dict[str, float] | None = None) -> None:
        self.handlers = list(handlers)
        self.cooldowns = cooldowns if cooldowns is not None else Thresholds().cooldowns
        self._last_sent: dict[str, float] = {}
        self.suppressed = 0

    def dispatch(self, event: AlertEvent) -> bool:
        last = self._last_sent.get(event.kind)
        cooldown = self.cooldowns.get(event.kind, 0.0)
        if last is not None and event.ts - last < cooldown:
            self.suppressed += 1
            return False
        self._last_sent[event.kind] = event.ts
        for handler in self.handlers:
            handler.handle(event)
        return True
