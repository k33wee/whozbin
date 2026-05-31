# whozbin

Human presence recorder with webcam-based person detection, automatic recording, and asynchronous Telegram video upload.

## Setup with uv

Default runtime:

    uv sync

Optional Hugging Face detector backend:

    uv sync --extra huggingface

## Run

    uv run whozbin

## Configuration

Edit `presence_recorder/config.py` to set:

- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`
- `DETECTOR_BACKEND` (`"hog"` or `"huggingface"`)

## Detector recommendation for a MacBook M3 Pro

- Use `hog` for the default realtime-friendly local workflow.
- Use `huggingface` only when you want to trade more setup and heavier inference for potentially better accuracy.
