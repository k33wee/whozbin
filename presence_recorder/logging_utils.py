from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional

import requests

from presence_recorder.config import TelegramConfig


class TelegramLogHandler(logging.Handler):
    """Logging handler that sends WARNING and above logs to Telegram."""

    def __init__(self, config: TelegramConfig) -> None:
        super().__init__(level=logging.WARNING)
        self.config = config
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._thread = threading.Thread(
            target=self._worker, name="telegram-log-handler", daemon=True
        )

        if self.config.enabled:
            self._thread.start()
        else:
            logging.warning(
                "Telegram log handler is disabled because TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not configured."
            )

    def emit(self, record: logging.LogRecord) -> None:
        if not self.config.enabled:
            return

        try:
            msg = self.format(record)
            self._queue.put(msg)
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        if not self.config.enabled:
            return

        logging.info("Waiting for queued Telegram log messages to finish.")
        self._queue.join()
        self._queue.put(None)
        self._thread.join()
        super().close()

    def _worker(self) -> None:
        session = requests.Session()
        try:
            while True:
                message = self._queue.get()
                try:
                    if message is None:
                        return
                    self._send_with_retries(session, message)
                finally:
                    self._queue.task_done()
        finally:
            session.close()

    def _send_with_retries(self, session: requests.Session, message: str) -> None:
        last_error: Optional[Exception] = None

        for attempt in range(1, self.config.max_retries + 1):
            try:
                self._send_once(session, message)
                return
            except Exception as exc:
                last_error = exc
                logging.warning(
                    "Telegram log send attempt %s/%s failed: %s",
                    attempt,
                    self.config.max_retries,
                    exc,
                )
                if attempt < self.config.max_retries:
                    time.sleep(2**attempt)

        logging.error(
            "Failed to send log to Telegram after %s attempts. Last error: %s",
            self.config.max_retries,
            last_error,
        )

    def _send_once(self, session: requests.Session, message: str) -> None:
        url = f"https://api.telegram.org/bot{self.config.bot_token}/sendMessage"

        # Truncate message if too long (Telegram limit is 4096 characters)
        if len(message) > 4000:
            message = message[:4000] + "... [truncated]"

        response = session.post(
            url,
            data={
                "chat_id": self.config.chat_id,
                "text": f"<b>Whozbin Alert</b>\n<pre>{message}</pre>",
                "parse_mode": "HTML",
            },
            timeout=self.config.upload_timeout,
        )

        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram API error: {payload}")


def configure_logging(telegram_config: Optional[TelegramConfig] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if telegram_config and telegram_config.enabled:
        handler = TelegramLogHandler(telegram_config)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logging.getLogger().addHandler(handler)
        logging.info("Telegram log handler enabled for WARNING and above messages.")
