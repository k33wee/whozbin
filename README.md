# whozbin

Camera activity recorder with motion detection, automatic recording, Telegram video upload
and a terminal dashboard. It records from any camera the Mac can see, including an iPad,
up to 4 cameras at the same time: a Mac camera, an iPad (Continuity Camera) and any old
phone or tablet running DroidCam.

## Structure

```
main.py                     entry point and CLI flags
presence_recorder/
  app.py                    recorder loop: camera -> detector -> recording -> upload (no UI)
  camera.py, devices.py     camera sources: index, device name (Continuity Camera), stream URL
  hub.py                    several cameras at once, one engine each; facade for bot and TUI
  tui/                      terminal dashboard: status, preview, settings, log
  detectors/                motion, hog, huggingface backends
  recorder.py               recording and 15 s segment rotation
  telegram_uploader.py      background upload of finished clips
  settings.py               settings file (~/.config/whozbin/settings.json)
  config.py                 defaults, overridden by the settings file and CLI flags
recordings/<camera>/        the clips of each named camera (not committed)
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
uv run whozbin --camera iPad        # the first camera, for this session only
uv run whozbin --list-cameras       # cameras and their index
uv run whozbin --window             # old OpenCV window, no dashboard
```

One-session overrides: `--detector motion|hog|huggingface`, `--resolution 1280x720`,
`--manual`, `--trigger 2 --stop 5 --segment 15`, `--no-upload`, `--no-preview`.

## Several cameras

Every configured camera records at the same time, each in its own thread, and keeps its
clips in `recordings/<name>/`. Up to 4 cameras.

- **Add one:** Settings → Camera → *Add camera*: a name and a device, index or stream URL.
  The same section renames (`Name`, Enter), removes and chooses the camera shown.
- **Dashboard:** one line per camera (`▶` is the one shown); `c` shows the next camera and
  `r` records only that one. Mode, pause, detector and timers apply to every camera.
- **Settings file:** a `cameras` list; `camera_source` is still written for older versions.
  With more than one camera every camera needs a name.

  ```json
  {"cameras": [
    {"name": "salotto", "source": "iPad", "fallback": true},
    {"name": "cucina", "source": "http://192.168.1.186:4747/video", "fallback": true}
  ]}
  ```

## Keys

| `r` record | `a` auto/manual | `p` pause | `d` detector | `c` camera |
| --- | --- | --- | --- | --- |
| `v` preview | `t` Telegram uploads | `s` save settings | `1` `2` `3` tabs | `q` quit |

`c` shows the next camera when there are several; with a single camera it switches device.

Everything else is in the Settings tab: timers, camera, resolution, stream URL, fallback,
Telegram. `s` writes the settings file; delete it to go back to the defaults.

## iPad as camera

- **Same room: Continuity Camera.** Same Apple ID on both devices, Wi-Fi and Bluetooth on,
  iPad unlocked. The iPad shows up in `--list-cameras` by name, e.g. `iPad`. It drops out
  when the iPad locks, so set Auto-Lock to Never. With *Fallback* on, whozbin records from
  the MacBook camera meanwhile and switches back by itself.
- **Another room: DroidCam** (free, iOS and Android). Start its *WiFi Server* mode on the
  phone, plug it into power, keep it in the foreground, then give whozbin the URL shown on
  the screen (Settings → Camera → *Add camera*, or `--camera "http://<ip>:4747/video"`).
  Reserve the phone's IP on the router so the URL doesn't change. DroidCam serves **one
  client at a time**: close the DroidCam client on the Mac and any browser tab on that
  address, or the stream answers "DroidCam is Busy" and whozbin keeps retrying.

## Telegram bot

The same bot answers commands in the chat (message it directly, not the channel):

| `/clip 20` | record 20 s now, no motion needed, from every camera (default 15, max 60) |
| --- | --- |
| `/clip salotto 20` | the same from one camera, by name |
| `/status` | what every camera is doing |
| `/stop` | stop the current recordings |

Recordings are sent as 15 s segments as they finish, with the camera name in the caption. Only the Telegram user IDs listed in
`TELEGRAM_ALLOWED_USERS` (`.env`) can command it: send `/start` to the bot to see your ID.

## Detectors

`motion` is the default and the most reliable for a static camera: it records on any
movement. `hog` and `huggingface` (`uv sync --extra huggingface`) only trigger on a person.

## Development

```sh
uv run pytest
```
