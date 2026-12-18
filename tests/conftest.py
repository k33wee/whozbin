"""Safety net for the whole suite.

`.env` contains the real Telegram credentials: tests must never post to the real chat,
so the credentials are blanked and every HTTP call is blocked unless a test fakes it.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

os.environ["TELEGRAM_BOT_TOKEN"] = ""
os.environ["TELEGRAM_CHAT_ID"] = ""


@pytest.fixture(autouse=True)
def no_network(request):
    if request.node.get_closest_marker("allows_network"):
        yield
        return
    with patch(
        "requests.sessions.Session.send",
        side_effect=RuntimeError("Network access is blocked in tests."),
    ):
        yield
