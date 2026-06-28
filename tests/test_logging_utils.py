"""Tests for presence_recorder.logging_utils."""

import logging
import queue
import threading
from unittest.mock import MagicMock, patch

import pytest

from presence_recorder.config import TelegramConfig
from presence_recorder.logging_utils import TelegramLogHandler, configure_logging


@pytest.fixture
def telegram_config():
    return TelegramConfig(
        bot_token="12345:ABC-DEF",
        chat_id="-1001234567890",
        upload_timeout=(10, 300),
        max_retries=3,
    )


@pytest.fixture
def disabled_telegram_config():
    return TelegramConfig(
        bot_token="",
        chat_id="",
        upload_timeout=(10, 300),
        max_retries=3,
    )


class TestTelegramLogHandlerCreation:
    def test_created_with_warning_level(self, telegram_config):
        handler = TelegramLogHandler(telegram_config)
        assert handler.level == logging.WARNING
        handler.close()

    def test_disabled_when_config_disabled(self, disabled_telegram_config):
        handler = TelegramLogHandler(disabled_telegram_config)
        # Should not crash, handler should be disabled
        assert handler.level == logging.WARNING
        handler.close()

    def test_handler_thread_is_daemon(self, telegram_config):
        handler = TelegramLogHandler(telegram_config)
        assert handler._thread.daemon is True
        assert handler._thread.is_alive() is True
        handler.close()
        assert handler._thread.is_alive() is False

    def test_close_stops_thread(self, telegram_config):
        handler = TelegramLogHandler(telegram_config)
        assert handler._thread.is_alive() is True
        handler.close()
        assert handler._thread.is_alive() is False

    def test_close_on_disabled_handler(self, disabled_telegram_config):
        handler = TelegramLogHandler(disabled_telegram_config)
        # Should not raise
        handler.close()


class TestTelegramLogHandlerEmit:
    def test_emit_adds_to_queue(self, telegram_config):
        handler = TelegramLogHandler(telegram_config)
        try:
            # Create a log record
            record = logging.LogRecord(
                name="test_logger",
                level=logging.WARNING,
                pathname=__file__,
                lineno=42,
                msg="Test warning message",
                args=(),
                exc_info=None,
            )

            handler.emit(record)

            # Message should be in the queue
            assert not handler._queue.empty()
            queued_msg = handler._queue.get_nowait()
            assert "Test warning message" in queued_msg
            handler._queue.task_done()
        finally:
            handler.close()

    def test_emit_ignored_when_disabled(self, disabled_telegram_config):
        handler = TelegramLogHandler(disabled_telegram_config)
        try:
            record = logging.LogRecord(
                name="test_logger",
                level=logging.WARNING,
                pathname=__file__,
                lineno=42,
                msg="Should be ignored",
                args=(),
                exc_info=None,
            )

            handler.emit(record)
            assert handler._queue.empty()
        finally:
            handler.close()


class TestTelegramLogHandlerSend:
    def test_send_once_success(self, telegram_config):
        """Test that _send_once sends properly formatted message."""
        handler = TelegramLogHandler(telegram_config)
        try:
            mock_response = MagicMock()
            mock_response.raise_for_status.return_value = None
            mock_response.json.return_value = {"ok": True}

            session = MagicMock()
            session.post.return_value = mock_response

            handler._send_once(session, "Test log message")

            # Verify the request was made correctly
            session.post.assert_called_once()
            call_args = session.post.call_args
            assert "sendMessage" in call_args[0][0]
            assert call_args[1]["data"]["chat_id"] == "-1001234567890"
            assert "Whozbin Alert" in call_args[1]["data"]["text"]
            assert "Test log message" in call_args[1]["data"]["text"]
        finally:
            handler.close()

    def test_send_once_truncates_long_message(self, telegram_config):
        handler = TelegramLogHandler(telegram_config)
        try:
            mock_response = MagicMock()
            mock_response.raise_for_status.return_value = None
            mock_response.json.return_value = {"ok": True}

            session = MagicMock()
            session.post.return_value = mock_response

            long_msg = "x" * 5000
            handler._send_once(session, long_msg)

            call_args = session.post.call_args
            sent_text = call_args[1]["data"]["text"]
            # Should be truncated to 4000 + suffix
            assert len(sent_text) <= 4100
            assert "... [truncated]" in sent_text
        finally:
            handler.close()

    def test_send_with_retries_success(self, telegram_config):
        """Test that _send_with_retries succeeds on first attempt."""
        handler = TelegramLogHandler(telegram_config)
        try:
            mock_response = MagicMock()
            mock_response.raise_for_status.return_value = None
            mock_response.json.return_value = {"ok": True}

            session = MagicMock()
            session.post.return_value = mock_response

            # Should not raise
            handler._send_with_retries(session, "Test message")
            assert session.post.call_count == 1
        finally:
            handler.close()

    def test_send_with_retries_eventually_succeeds(self, telegram_config):
        """Test retry logic: fails twice, succeeds on third attempt."""
        handler = TelegramLogHandler(telegram_config)
        try:
            responses = [
                RuntimeError("Network error 1"),
                RuntimeError("Network error 2"),
                None,  # Success
            ]

            session = MagicMock()

            def post_side_effect(*args, **kwargs):
                error = responses.pop(0)
                if error:
                    raise error
                mock_resp = MagicMock()
                mock_resp.raise_for_status.return_value = None
                mock_resp.json.return_value = {"ok": True}
                return mock_resp

            session.post.side_effect = post_side_effect

            # Should not raise
            handler._send_with_retries(session, "Test message")
            assert session.post.call_count == 3
        finally:
            handler.close()


class TestConfigureLogging:
    def test_configure_logging_adds_handler(self, telegram_config):
        """Test that configure_logging adds the TelegramLogHandler to root logger."""
        root_logger = logging.getLogger()
        handlers_before = len(root_logger.handlers)

        configure_logging(telegram_config)

        handlers_after = len(root_logger.handlers)
        assert handlers_after == handlers_before + 1

        # Find and clean up our handler
        for h in root_logger.handlers:
            if isinstance(h, TelegramLogHandler):
                h.close()
                root_logger.removeHandler(h)

    def test_configure_logging_no_handler_when_disabled(self, disabled_telegram_config):
        root_logger = logging.getLogger()
        handlers_before = len(root_logger.handlers)

        configure_logging(disabled_telegram_config)

        handlers_after = len(root_logger.handlers)
        # Should not add a handler when disabled
        assert handlers_after == handlers_before

    def test_configure_logging_without_config(self):
        root_logger = logging.getLogger()
        handlers_before = len(root_logger.handlers)

        configure_logging(None)

        handlers_after = len(root_logger.handlers)
        # Should not add a handler when no config provided
        assert handlers_after == handlers_before
