"""Tests for presence_recorder.settings and its integration with build_config."""

import json

import pytest

from presence_recorder.config import build_config, config_to_settings
from presence_recorder.settings import (
    Settings,
    load_settings,
    save_settings,
    setting_to_source,
    source_to_setting,
)


def test_defaults_when_file_missing(tmp_path):
    assert load_settings(tmp_path / "nope.json") == Settings()


@pytest.mark.parametrize("content", ["not json", "[1, 2]", ""])
def test_bad_file_falls_back_to_defaults(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_text(content)
    assert load_settings(path) == Settings()


def test_load_coerces_and_ignores_unknown(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "camera_source": "iPad",
                "trigger_seconds": "3",
                "manual_mode": "yes",
                "stop_seconds": "bogus",
                "future_key": 1,
            }
        )
    )
    settings = load_settings(path)
    assert settings.camera_source == "iPad"
    assert settings.trigger_seconds == 3.0
    assert settings.manual_mode is True
    assert settings.stop_seconds == Settings().stop_seconds  # invalid -> default


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "nested" / "settings.json"
    settings = Settings(camera_source="iPad", detector_backend="hog", segment_seconds=30)
    saved_to = save_settings(settings, path)
    assert saved_to == path
    assert load_settings(path) == settings


def test_build_config_applies_settings():
    config = build_config(Settings(camera_source="iPad", camera_width=960, camera_height=540))
    assert config.camera.source == "iPad"
    assert config.camera.fallback == config.camera.index
    assert (config.camera.width, config.camera.height) == (960, 540)


def test_build_config_default_camera_has_no_fallback():
    config = build_config(Settings())
    assert config.camera.source is None
    assert config.camera.fallback is None


def test_build_config_rejects_no_fallback_for_named_camera():
    config = build_config(Settings(camera_source="iPad", camera_fallback=False))
    assert config.camera.source == "iPad"
    assert config.camera.fallback is None


def test_config_to_settings_round_trip():
    config = build_config(Settings(camera_source="iPad", manual_mode=True))
    settings = config_to_settings(config)
    assert settings.camera_source == "iPad"
    assert settings.manual_mode is True
    assert settings.camera_fallback is True


def test_source_conversions():
    assert source_to_setting(None) == ""
    assert setting_to_source("") is None
    assert setting_to_source("2") == 2
    assert setting_to_source("rtsp://x/y") == "rtsp://x/y"
