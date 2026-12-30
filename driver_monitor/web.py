"""A small start/stop web interface.

The original project was controlled from a phone while the laptop ran the
monitoring, so this keeps that shape: a page with a Start and a Stop button
and a status endpoint that returns JSON.

Flask is imported lazily, so the core package still runs without it.
"""

from __future__ import annotations

import threading
from typing import Callable, Iterable

from .alerts import AlertDispatcher
from .pipeline import Monitor, RunSummary
from .state import DecisionEngine, Frame

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Driver Monitor</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #0d1117;
         color: #e6edf3; display: grid; place-items: center; min-height: 100vh; }
  main { width: min(92vw, 30rem); }
  h1 { font-size: 1.4rem; margin: 0 0 .3rem; }
  p  { color: #8b949e; margin: 0 0 1.4rem; font-size: .9rem; }
  button { font-size: 1rem; padding: .9rem 1.2rem; border-radius: .6rem;
           border: 1px solid #30363d; background: #21262d; color: #e6edf3;
           width: 48%; cursor: pointer; }
  button.primary { background: #1f6feb; border-color: #1f6feb; }
  #row { display: flex; gap: 4%; }
  pre { background: #161b22; border: 1px solid #30363d; border-radius: .6rem;
        padding: .9rem; font-size: .78rem; overflow-x: auto; margin-top: 1.2rem; }
</style>
</head>
<body>
<main>
  <h1>Driver Monitor</h1>
  <p>Monitoring runs on the machine with the camera. Start it when the trip begins.</p>
  <div id="row">
    <button class="primary" onclick="post('/start')">Start</button>
    <button onclick="post('/stop')">Stop</button>
  </div>
  <pre id="out">loading...</pre>
</main>
<script>
async function post(path) {
  await fetch(path, {method: 'POST'});
  refresh();
}
async function refresh() {
  const r = await fetch('/status');
  document.getElementById('out').textContent =
    JSON.stringify(await r.json(), null, 2);
}
setInterval(refresh, 2000);
refresh();
</script>
</body>
</html>
"""


class MonitorController:
    """Runs the monitor in a background thread so the web app stays responsive."""

    def __init__(self, frames_factory: Callable[[], Iterable[Frame]],
                 dispatcher: AlertDispatcher,
                 engine_factory: Callable[[], DecisionEngine] = DecisionEngine) -> None:
        self._frames_factory = frames_factory
        self._dispatcher = dispatcher
        self._engine_factory = engine_factory
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._summary: RunSummary | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if self.running:
            return False
        self._stop = threading.Event()
        stop = self._stop
        monitor = Monitor(self._engine_factory(), self._dispatcher)
        frames = self._frames_factory()

        def target() -> None:
            summary = monitor.run(frames, stop_event=stop)
            with self._lock:
                self._summary = summary

        self._thread = threading.Thread(target=target, daemon=True,
                                        name="driver-monitor")
        self._thread.start()
        return True

    def stop(self) -> bool:
        if not self.running:
            return False
        self._stop.set()
        self._thread.join(timeout=5.0)
        return True

    def status(self) -> dict:
        with self._lock:
            summary = self._summary.as_dict() if self._summary else None
        return {"running": self.running, "last_run": summary}


def create_app(controller: MonitorController):
    try:
        from flask import Flask, Response, jsonify
    except ImportError as exc:
        raise RuntimeError(
            "Web mode needs Flask: pip install -r requirements-web.txt"
        ) from exc

    app = Flask(__name__)

    @app.get("/")
    def index() -> "Response":
        return Response(PAGE, mimetype="text/html")

    @app.post("/start")
    def start():
        return jsonify({"started": controller.start(), "running": controller.running})

    @app.post("/stop")
    def stop():
        return jsonify({"stopped": controller.stop(), "running": controller.running})

    @app.get("/status")
    def status():
        return jsonify(controller.status())

    return app
