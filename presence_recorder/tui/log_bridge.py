"""Logging bridge that feeds root-logger records into the Textual dashboard."""

from __future__ import annotations

import logging
import queue

import rich.text

MAX_QUEUED_RECORDS = 5000

LEVEL_STYLES = {
    logging.DEBUG: "dim",
    logging.INFO: "cyan",
    logging.WARNING: "yellow",
    logging.ERROR: "bold red",
    logging.CRITICAL: "bold white on red",
}


class QueueLogHandler(logging.Handler):
    """Thread-safe handler that queues formatted records for another thread to render."""

    def __init__(self, level: int = logging.INFO) -> None:
        super().__init__(level=level)
        self.records: queue.Queue[rich.text.Text] = queue.Queue()
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = rich.text.Text(self.format(record), style=LEVEL_STYLES.get(record.levelno))
        except Exception:  # noqa: BLE001 - never let logging break the app
            self.handleError(record)
        else:
            if self.records.qsize() >= MAX_QUEUED_RECORDS:
                try:
                    self.records.get_nowait()  # drop the oldest entry
                except queue.Empty:
                    pass
            self.records.put(text)

    def drain(self, limit: int = 200) -> list[rich.text.Text]:
        drained = []
        while len(drained) < limit:
            try:
                drained.append(self.records.get_nowait())
            except queue.Empty:
                break
        return drained

    def install(self) -> None:
        root = logging.getLogger()
        if root.level > self.level:
            root.setLevel(self.level)
        root.addHandler(self)

    def uninstall(self) -> None:
        logging.getLogger().removeHandler(self)
        self.close()
