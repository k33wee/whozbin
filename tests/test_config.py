"""Tests for presence_recorder.config."""

from pathlib import Path

from presence_recorder.config import (
    TelegramConfig,
    RecordingConfig,
    CameraConfig,
    DetectorConfig,
    DisplayConfig,
    AppConfig,
    build_config,
)


class TestTelegramConfig:
    def test_enabled_with_valid_token(self):
        config = TelegramConfig(
            bot_token="12345:ABC-DEF",
            chat_id="-1001234567890",
            upload_timeout=(10, 300),
            max_retries=3,
        )
        assert config.enabled is True

    def test_enabled_with_empty_token(self):
        config = TelegramConfig(
            bot_token="",
            chat_id="-1001234567890",
            upload_timeout=(10, 300),
            max_retries=3,
        )
        assert config.enabled is False

    def test_enabled_with_empty_chat_id(self):
        config = TelegramConfig(
            bot_token="12345:ABC-DEF",
            chat_id="",
            upload_timeout=(10, 300),
            max_retries=3,
        )
        assert config.enabled is False

    def test_enabled_with_placeholder_token(self):
        config = TelegramConfig(
            bot_token="YOUR_TELEGRAM_BOT_TOKEN",
            chat_id="-1001234567890",
            upload_timeout=(10, 300),
            max_retries=3,
        )
        assert config.enabled is False

    def test_enabled_with_placeholder_chat_id(self):
        config = TelegramConfig(
            bot_token="12345:ABC-DEF",
            chat_id="YOUR_TELEGRAM_CHAT_ID",
            upload_timeout=(10, 300),
            max_retries=3,
        )
        assert config.enabled is False


class TestRecordingConfig:
    def test_has_manual_mode_field(self):
        config = RecordingConfig(
            output_dir=Path("recordings"),
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=True,
            segment_duration_seconds=15.0,
        )
        assert config.manual_mode is True
        assert isinstance(config.manual_mode, bool)

    def test_has_segment_duration_field(self):
        config = RecordingConfig(
            output_dir=Path("recordings"),
            trigger_seconds=2.0,
            stop_seconds=5.0,
            default_fps=20.0,
            manual_mode=False,
            segment_duration_seconds=15.0,
        )
        assert config.segment_duration_seconds == 15.0
        assert isinstance(config.segment_duration_seconds, float)


class TestBuildConfig:
    def test_build_config_returns_app_config(self):
        config = build_config()
        assert isinstance(config, AppConfig)
        assert isinstance(config.telegram, TelegramConfig)
        assert isinstance(config.camera, CameraConfig)
        assert isinstance(config.recording, RecordingConfig)
        assert isinstance(config.detector, DetectorConfig)
        assert isinstance(config.display, DisplayConfig)

    def test_build_config_default_values(self):
        config = build_config()
        assert isinstance(config.recording.manual_mode, bool)
        assert config.recording.segment_duration_seconds == 15.0

    def test_config_is_frozen(self):
        config = build_config()
        import pytest

        with pytest.raises(AttributeError):
            config.recording = None  # type: ignore
