"""Thin entrypoint for the modular human presence recorder application.

Install the default runtime with:
    uv sync

Install the optional Hugging Face detector backend with:
    uv sync --extra huggingface

Run the application with:
    uv run whozbin

Configuration placeholders and detector selection live in `presence_recorder/config.py`.
For a MacBook M3 Pro, the default OpenCV HOG backend remains the best zero-download,
realtime-friendly option, while the Hugging Face backend provides a cleaner upgrade path
for better accuracy when you are willing to install Torch/Transformers and download a model.
"""

from __future__ import annotations

from presence_recorder.app import HumanPresenceRecorderApp
from presence_recorder.config import build_config
from presence_recorder.logging_utils import configure_logging


def main() -> None:
    configure_logging()
    app = HumanPresenceRecorderApp(build_config())
    app.run()


if __name__ == "__main__":
    main()
