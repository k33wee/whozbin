"""Tests for the Telegram command bot and on-demand clips."""

import dataclasses
import queue
import time
from unittest.mock import MagicMock

import numpy as np

from presence_recorder.app import ActivityRecorderApp, NullFrontend
from presence_recorder.config import build_config, parse_user_ids
from presence_recorder.settings import Settings
from presence_recorder.telegram_bot import TelegramBot, parse_clip_seconds


def make_bot(allowed=(42,), engine=None):
    config = dataclasses.replace(
        build_config(Settings()).telegram, bot_token="123:ABC", chat_id="-100x",
        allowed_users=tuple(allowed),
    )
    engine = engine or MagicMock()
    engine.call.side_effect = lambda command, timeout=5.0: command(engine)  # as the real one
    return TelegramBot(config, engine)


class TestParsing:
    def test_default_and_limits(self):
        assert parse_clip_seconds("/clip") == 15
        assert parse_clip_seconds("/clip 20") == 20
        assert parse_clip_seconds("/clip 600") == 60
        assert parse_clip_seconds("/clip 0") .startswith("At least")
        assert parse_clip_seconds("/clip soon").startswith("Usage")

    def test_user_ids(self):
        assert parse_user_ids("1, 2,abc, 3") == (1, 2, 3)
        assert parse_user_ids("") == ()


class TestHandleMessage:
    def test_help_is_public_and_shows_id(self):
        bot = make_bot(allowed=())
        reply = bot.handle_message("/start", 999)
        assert "Telegram ID: 999" in reply
        assert "allowed: no" in reply

    def test_unknown_user_is_refused(self):
        bot = make_bot()
        assert "Not authorized" in bot.handle_message("/clip", 7)

    def test_clip_passes_seconds_to_engine(self):
        engine = MagicMock()
        engine.record_clip.return_value = "Recording after 20s."
        bot = make_bot(engine=engine)
        assert bot.handle_message("/clip@whozbin_bot 20", 42) == "Recording after 20s."
        engine.record_clip.assert_called_once_with(20, reply_to=42)

    def test_bad_duration_never_reaches_engine(self):
        engine = MagicMock()
        bot = make_bot(engine=engine)
        assert bot.handle_message("/clip 0", 42).startswith("At least")
        assert bot.handle_message("/clip salotto -5", 42).startswith("At least")
        engine.call.assert_not_called()

    def test_camera_name_is_passed_to_the_engine(self):
        engine = MagicMock()
        engine.record_clip.return_value = "salotto: Recording after 20s."
        bot = make_bot(engine=engine)
        assert bot.handle_message("/clip salotto 20", 42) == "salotto: Recording after 20s."
        engine.record_clip.assert_called_once_with(20, reply_to=42, camera="salotto")

    def test_engine_timeout_is_reported(self):
        engine = MagicMock()
        engine.status_text.return_value = "whozbin is idle."
        bot = make_bot(engine=engine)
        assert bot.handle_message("/status", 42) == "whozbin is idle."
        engine.call.side_effect = None
        engine.call.return_value = None
        assert "did not answer" in bot.handle_message("/status", 42)

    def test_stop_and_unknown(self):
        engine = MagicMock()
        bot = make_bot(engine=engine)
        assert "Stopping" in bot.handle_message("/stop", 42)
        engine.stop_recording.assert_called_once()
        assert "/help" in bot.handle_message("/potato", 42)

    def test_update_offset_and_reply(self):
        engine = MagicMock()
        bot = make_bot(engine=engine)
        bot._send = MagicMock()
        bot._handle_update(
            {
                "update_id": 10,
                "message": {"text": "/clip 5", "from": {"id": 42}, "chat": {"id": 77}},
            }
        )
        assert bot._offset == 11
        assert bot._send.call_args.args[1] == 77

    def test_finished_notice_goes_to_the_clip_chat(self):
        engine = MagicMock()
        from queue import Empty
        engine.notifications.get_nowait.side_effect = [("Clip finished.", 77), Empty()]
        bot = make_bot(engine=engine)
        bot._send = MagicMock()
        bot._flush_notifications()
        assert bot._send.call_args.args == ("Clip finished.", 77)


class TestOnDemandClips:
    def make_engine(self, tmp_path, **recording):
        config = build_config(Settings())
        config = dataclasses.replace(
            config, recording=dataclasses.replace(config.recording, output_dir=tmp_path, **recording)
        )
        engine = ActivityRecorderApp(config, NullFrontend())
        camera = engine.camera = MagicMock()
        camera.is_open, camera.source, camera.config = True, 0, config.camera
        camera.describe.return_value, camera.get_fps.return_value = "Fake [0]", 20.0
        camera.read.return_value = np.zeros((60, 80, 3), dtype=np.uint8)
        engine.detector = MagicMock()
        engine.detector.detect.return_value = []  # no motion at all
        return engine

    def test_clip_records_without_motion_and_stops_on_time(self, tmp_path):
        engine = self.make_engine(tmp_path)
        frame = engine.camera.read.return_value
        engine._process_frame(frame)  # first frame, nothing recorded
        assert engine.recorder.is_recording is False

        assert "Recording after 2s" in engine.record_clip(2)
        assert engine.clip_active is True
        engine._process_frame(frame)
        assert engine.recorder.is_recording is True  # inactivity must not stop it

        engine._clip_until = time.monotonic() - 0.01  # deadline passes
        engine._process_frame(frame)
        assert engine.recorder.is_recording is False
        assert engine.clip_active is False
        assert list(tmp_path.glob("*.mp4"))
        text, chat_id = engine.notifications.get_nowait()
        assert text.startswith("Clip finished: 1 segment(s)")
        assert "kept on the Mac" in text  # Telegram not configured in tests

    def test_duration_is_clamped(self, tmp_path):
        engine = self.make_engine(tmp_path)
        engine._process_frame(engine.camera.read.return_value)
        assert "after 60s" in engine.record_clip(600)
        assert "after 1s" in engine.record_clip(0.5)
        assert "Usage" in engine.record_clip("soon")

    def test_refused_when_paused_or_camera_down(self, tmp_path):
        engine = self.make_engine(tmp_path)
        engine.set_paused(True)
        assert "paused" in engine.record_clip(5)
        engine.set_paused(False)
        engine._camera_error = "no iPad"
        assert "No camera signal" in engine.record_clip(5)

    def test_clip_extends_an_ongoing_recording(self, tmp_path):
        engine = self.make_engine(tmp_path, manual_mode=True)
        frame = engine.camera.read.return_value
        engine._process_frame(frame)
        engine.start_recording()
        assert "Already recording" in engine.record_clip(5)
        engine.cancel_clip()
        engine.stop_recording()
        assert engine.clip_active is False

    def test_status_text(self, tmp_path):
        engine = self.make_engine(tmp_path)
        engine._process_frame(engine.camera.read.return_value)
        text = engine.status_text()
        assert "idle" in text
        assert "Detector: motion" in text
        engine.record_clip(5)
        assert "recording" in engine.status_text()
        assert "5s" in engine.status_text().splitlines()[-1]


def test_poll_loop_handles_updates_and_flushes_notifies(tmp_path):
    engine = MagicMock()
    engine.notifications.get_nowait.side_effect = [("Clip finished.", 42), queue.Empty()]
    config = dataclasses.replace(
        build_config(Settings()).telegram, bot_token="123:ABC", chat_id="-100x", allowed_users=(42,)
    )
    bot = TelegramBot(config, engine)
    engine.call.side_effect = lambda command, timeout=5.0: command(engine)
    update = {"update_id": 1, "message": {"text": "/clip 3", "from": {"id": 42}, "chat": {"id": 42}}}
    polls = iter([[update], []])

    def get_updates():
        batch = next(polls, None)
        if batch is None:
            bot._stop.set()
        return batch or []

    bot._get_updates = get_updates
    sent = []
    bot._send = lambda text, chat_id: sent.append((text, chat_id))
    bot._loop()
    engine.record_clip.assert_called_once_with(3, reply_to=42)
    assert sent[-1] == ("Clip finished.", 42)
