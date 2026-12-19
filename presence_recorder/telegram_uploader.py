from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import requests

from presence_recorder.config import TelegramConfig


class TelegramUploader:
    """Uploads completed videos to Telegram on a background thread."""

    def __init__(self, config: TelegramConfig) -> None:
        self.config = config
        self.uploads_enabled = True  # runtime switch used by the dashboard
        self._queue: queue.Queue[Optional[Path]] = queue.Queue()
        self._thread = threading.Thread(
            target=self._worker, name="telegram-uploader", daemon=True
        )
        self._lock = threading.Lock()
        self.uploaded: list[Path] = []
        self.failed: list[Path] = []

        if self.config.enabled:
            self._thread.start()
        else:
            logging.warning(
                "Telegram upload is disabled because TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not configured."
            )

    @property
    def enabled(self) -> bool:
        """Uploads happen only when Telegram is configured and not switched off."""
        return self.config.enabled and self.uploads_enabled

    @property
    def pending(self) -> int:
        """Number of files waiting in the upload queue."""
        return self._queue.qsize()

    def enqueue(self, file_path: Path) -> None:
        if not self.config.enabled:
            logging.info(
                "Skipping Telegram upload for %s because Telegram is not configured.",
                file_path,
            )
            return
        if not self.uploads_enabled:
            logging.info("Telegram uploads are paused; keeping %s locally only.", file_path)
            return

        self._queue.put(file_path)
        logging.info("Queued %s for Telegram upload.", file_path)

    def close(self) -> None:
        if not self.config.enabled:
            return

        logging.info("Waiting for queued Telegram uploads to finish.")
        self._queue.join()
        self._queue.put(None)
        self._thread.join()

    def _worker(self) -> None:
        session = requests.Session()
        try:
            while True:
                file_path = self._queue.get()
                try:
                    if file_path is None:
                        return

                    if self._upload_with_retries(session, file_path):
                        with self._lock:
                            self.uploaded.append(file_path)
                    else:
                        with self._lock:
                            self.failed.append(file_path)
                finally:
                    self._queue.task_done()
        finally:
            session.close()

    def _upload_with_retries(self, session: requests.Session, file_path: Path) -> bool:
        last_error: Optional[Exception] = None

        for attempt in range(1, self.config.max_retries + 1):
            try:
                self._upload_once(session, file_path)
                logging.info("Successfully uploaded %s to Telegram.", file_path)
                return True
            except Exception as exc:
                last_error = exc
                logging.warning(
                    "Telegram upload attempt %s/%s failed for %s: %s",
                    attempt,
                    self.config.max_retries,
                    file_path,
                    exc,
                )
                if attempt < self.config.max_retries:
                    time.sleep(2**attempt)

        logging.error(
            "Failed to upload %s to Telegram after %s attempts. File is kept locally. Last error: %s",
            file_path,
            self.config.max_retries,
            last_error,
        )
        return False

    def _upload_once(self, session: requests.Session, file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(f"Video file does not exist: {file_path}")

        url = f"https://api.telegram.org/bot{self.config.bot_token}/sendVideo"
        caption = f"Activity recording: {file_path.name}"
        if file_path.parent.name != "recordings":
            # Clips of a named camera live in recordings/<camera>/.
            caption = f"[{file_path.parent.name}] {caption}"

        with file_path.open("rb") as video_file:
            response = session.post(
                url,
                data={
                    "chat_id": self.config.chat_id,
                    "caption": caption,
                    "supports_streaming": "true",
                },
                files={
                    "video": (file_path.name, video_file, "video/mp4"),
                },
                timeout=self.config.upload_timeout,
            )

        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram API error: {payload}")
