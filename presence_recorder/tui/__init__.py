"""Textual dashboard for whozbin (see :mod:`presence_recorder.tui.app`)."""

from __future__ import annotations

from pathlib import Path

from presence_recorder.app import ActivityRecorderApp
from presence_recorder.hub import RecorderHub
from presence_recorder.tui.app import WhozbinDashboard


def run_dashboard(engine: ActivityRecorderApp | RecorderHub, settings_path: Path | None = None) -> None:
    """Run the cameras in their threads and the dashboard on the main thread.

    Blocks until the user quits; every camera is then stopped and joined, and pending
    recordings and Telegram uploads are flushed.
    """
    dashboard = WhozbinDashboard(engine, settings_path)
    try:
        dashboard.run()
    finally:
        dashboard.engine.close()
