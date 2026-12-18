# whozbin

Camera activity recorder with motion detection, automatic recording, Telegram video upload
and a terminal dashboard. It records from any camera the Mac can see, including an iPad.

## Structure

```
main.py                     entry point and CLI flags
presence_recorder/
  app.py                    recorder loop: camera -> detector -> recording -> upload (no UI)
  camera.py, devices.py     camera sources: index, device name (Continuity Camera), stream URL
  tui/                      terminal dashboard: status, preview, settings, log
  detectors/                motion, hog, huggingface backends
  recorder.py               recording and 15 s segment rotation
  telegram_uploader.py      background upload of finished clips
  settings.py               settings file (~/.config/whozbin/settings.json)
  config.py                 defaults, overridden by the settings file and CLI flags
recordings/                 the clips (not committed)
```

## Setup

- `uv` and Python 3.13.
- `ffmpeg` on the Mac, to list cameras by name (`brew install ffmpeg`).
- `.env` with `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (see `.env.example`).

```sh
uv sync
uv run whozbin
```

## Run

```sh
uv run whozbin                      # dashboard
uv run whozbin --camera iPad        # pick the camera
uv run whozbin --list-cameras       # cameras and their index
uv run whozbin --window             # old OpenCV window, no dashboard
```

One-session overrides: `--detector motion|hog|huggingface`, `--resolution 1280x720`,
`--manual`, `--trigger 2 --stop 5 --segment 15`, `--no-upload`, `--no-preview`.

## Keys

| `r` record | `a` auto/manual | `p` pause | `d` detector | `c` camera |
| --- | --- | --- | --- | --- |
| `v` preview | `t` Telegram uploads | `s` save settings | `1` `2` `3` tabs | `q` quit |

Everything else is in the Settings tab: timers, camera, resolution, stream URL, fallback,
Telegram. `s` writes the settings file; delete it to go back to the defaults.

## iPad as camera

- **Same room: Continuity Camera.** Same Apple ID on both devices, Wi-Fi and Bluetooth on,
  iPad unlocked. The iPad shows up in `--list-cameras` by name, e.g. `iPad`. It drops out
  when the iPad locks, so set Auto-Lock to Never. With *Fallback* on, whozbin records from
  the MacBook camera meanwhile and switches back by itself.
- **Another room: DroidCam** (free, iOS and Android). Start its *WiFi Server* mode on the
  iPad, plug it into power, keep it in the foreground, then give whozbin the URL shown on
  the screen (`uv run whozbin --camera "http://<ip>:4747/video"`, or Settings → Stream URL).
  Reserve the iPad's IP on the router so the URL doesn't change.

## Telegram bot

The same bot answers commands in the chat (message it directly, not the channel):

| `/clip 20` | record 20 s now, no motion needed (default 15, max 60) |
| --- | --- |
| `/status` | what the recorder is doing |
| `/stop` | stop the current recording |

Recordings are sent as 15 s segments as they finish. Only the Telegram user IDs listed in
`TELEGRAM_ALLOWED_USERS` (`.env`) can command it: send `/start` to the bot to see your ID.

## Detectors

`motion` is the default and the most reliable for a static camera: it records on any
movement. `hog` and `huggingface` (`uv sync --extra huggingface`) only trigger on a person.

## Development

```sh
uv run pytest
```
