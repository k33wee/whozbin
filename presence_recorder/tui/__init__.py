"""Textual dashboard for whozbin (see :mod:`presence_recorder.tui.app`)."""

from __future__ import annotations

from pathlib import Path

from presence_recorder.app import ActivityRecorderApp
from presence_recorder.tui.app import WhozbinDashboard


def run_dashboard(engine: ActivityRecorderApp, settings_path: Path | None = None) -> None:
    """Run the recorder engine in a thread and the dashboard on the main thread.

    Blocks until the user quits; the engine is stopped and joined before returning so
    pending recordings and Telegram uploads are flushed.
    """
    dashboard = WhozbinDashboard(engine, settings_path)
    try:
        dashboard.run()
    finally:
        engine.request_stop()
        dashboard._thread.join(timeout=30)
