"""Telegram command bot: ask the recorder for a clip from the same chat.

Runs a long-polling ``getUpdates`` loop on its own thread and talks to the recorder
only through :meth:`ActivityRecorderApp.call`, so it never touches the loop thread's
state directly.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Optional

import requests

from presence_recorder.config import MAX_CLIP_SECONDS, TelegramConfig

API_TIMEOUT = (10, 25)  # connect, read: read must exceed the long-poll timeout
POLL_TIMEOUT = 6  # seconds; also the worst-case delay for "clip finished" notices
DEFAULT_CLIP_SECONDS = 15

HELP = (
    "whozbin commands:\n"
    "/clip [camera] [seconds] - record now, no motion needed; without a camera, from "
    f"every camera (default {DEFAULT_CLIP_SECONDS}s, max {MAX_CLIP_SECONDS}s)\n"
    "/status - what every camera is doing\n"
    "/stop - stop the current recordings\n"
    "/help - this message"
)


def parse_clip_seconds(text: str) -> int | str:
    """Return the requested duration, or an error string for a bad request."""
    parts = text.split()
    if len(parts) <= 1:
        return DEFAULT_CLIP_SECONDS
    try:
        seconds = float(parts[1])
    except ValueError:
        return "Usage: /clip [seconds], e.g. /clip 20 (1 to 60 seconds)."
    if seconds < 1:
        return "At least 1 second, please."
    return int(min(MAX_CLIP_SECONDS, seconds))


def _is_number(word: str) -> bool:
    try:
        float(word)
    except ValueError:
        return False
    return True


def parse_clip_request(text: str) -> tuple[str | None, int | str]:
    """Split ``/clip [camera] [seconds]`` into the camera name (or ``None``) and seconds.

    A trailing number is the duration (``/clip salotto 20``, ``/clip 20``); anything else
    names a camera and the default duration is used (``/clip salotto``). A bad duration
    comes back as an error string in place of the seconds.
    """
    words = text.split()[1:]
    if not words:
        return None, DEFAULT_CLIP_SECONDS
    if _is_number(words[-1]):
        seconds = parse_clip_seconds(f"/clip {words[-1]}")
        return " ".join(words[:-1]) or None, seconds
    return " ".join(words), DEFAULT_CLIP_SECONDS


class TelegramBot:
    def __init__(self, config: TelegramConfig, engine) -> None:
        self.config = config
        self.engine = engine
        self.enabled = config.enabled and config.bot_enabled
        self._session = requests.Session()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="telegram-bot", daemon=True)
        self._offset: Optional[int] = None

    @property
    def base_url(self) -> str:
        return f"https://api.telegram.org/bot{self.config.bot_token}"

    def start(self) -> None:
        if not self.enabled:
            return
        self._thread.start()
        users = ", ".join(str(u) for u in self.config.allowed_users) or "nobody"
        logging.info("Telegram command bot enabled; allowed users: %s.", users)

    def stop(self) -> None:
        if not self.enabled or not self._thread.is_alive():
            return
        self._stop.set()
        self._thread.join(timeout=POLL_TIMEOUT + API_TIMEOUT[0] + 5)
        self._session.close()

    # ------------------------------------------------------------------
    # Poll loop
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        last_error = ""
        while not self._stop.is_set():
            try:
                updates = self._get_updates()
                for update in updates:
                    self._handle_update(update)
                self._flush_notifications()
                last_error = ""
            except Exception as exc:  # noqa: BLE001 - the bot must survive API hiccups
                message = str(exc)
                if message != last_error:  # WARNING+ logs are mirrored to Telegram
                    logging.warning("Telegram bot poll failed: %s", message)
                    last_error = message
                self._stop.wait(2.0)

    def _get_updates(self) -> list[dict]:
        response = self._session.get(
            f"{self.base_url}/getUpdates",
            params={"timeout": POLL_TIMEOUT, "offset": self._offset, "allowed_updates": "message"},
            timeout=API_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram API error: {payload}")
        return list(payload.get("result", []))

    def _handle_update(self, update: dict) -> None:
        self._offset = update["update_id"] + 1
        message = update.get("message") or {}
        text = (message.get("text") or "").strip()
        user_id = (message.get("from") or {}).get("id")
        chat_id = (message.get("chat") or {}).get("id")
        if not text or user_id is None or chat_id is None:
            return
        reply = self.handle_message(text, user_id)
        self._send(reply, chat_id)

    def _flush_notifications(self) -> None:
        while True:
            try:
                text, chat_id = self.engine.notifications.get_nowait()
            except queue.Empty:
                return
            try:
                self._send(text, chat_id or self.config.chat_id)
            except Exception as exc:  # noqa: BLE001
                logging.warning("Could not deliver Telegram notice: %s", exc)

    def _send(self, text: str, chat_id) -> None:
        response = self._session.post(
            f"{self.base_url}/sendMessage",
            data={"chat_id": chat_id, "text": text},
            timeout=API_TIMEOUT,
        )
        response.raise_for_status()

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def handle_message(self, text: str, user_id: int) -> str:
        """Answer one message. Pure apart from the calls into the recorder."""
        command, _, _ = text.partition(" ")
        command = command.split("@", 1)[0].lower()  # /clip@botname -> /clip

        if command in ("/start", "/help"):
            allowed = "yes" if self.is_allowed(user_id) else "no"
            return f"{HELP}\n\nYour Telegram ID: {user_id} (allowed: {allowed})."

        if not self.is_allowed(user_id):
            logging.warning("Telegram user %s is not allowed to command the bot.", user_id)
            return (
                f"Not authorized. Add {user_id} to TELEGRAM_ALLOWED_USERS in the Mac's "
                ".env to record on demand."
            )

        if command == "/clip":
            camera, seconds = parse_clip_request(text)
            if isinstance(seconds, str):
                return seconds
            ask = (
                (lambda e: e.record_clip(seconds, reply_to=user_id))
                if camera is None
                else (lambda e: e.record_clip(seconds, reply_to=user_id, camera=camera))
            )
            result = self.engine.call(ask)
            return result or "The recorder did not answer, try again."

        if command == "/status":
            return self.engine.call(lambda e: e.status_text()) or "The recorder did not answer."

        if command == "/stop":
            self.engine.call(lambda e: (e.cancel_clip(), e.stop_recording()))
            return "Stopping the current recording."

        return "Unknown command. /help lists what I can do."

    def is_allowed(self, user_id: int) -> bool:
        return user_id in self.config.allowed_users
