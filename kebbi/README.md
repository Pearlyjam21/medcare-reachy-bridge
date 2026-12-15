# 小慈 on Kebbi

Lets a Kebbi Air (NUWA AIR-H203, Android 9) do what 小慈 does with MedCare: medicine reminders, watching a dose, chat.

- **The app on Kebbi** (`android/`, `medcare-kebbi.apk`) is thin: camera, microphone, speaker, her face, her movements,
  the touch sensors and the dashboard. It runs
  only while it is on the screen. Leaving it switches off the camera, the microphone and the link. It never starts by
  itself, and it has no command for the wheels.
- **The program on the laptop** (`host/`) runs 小慈's own robot app (`host/robot_app.py` finds it) with Kebbi as
  its body, through `default_bridge(attach=...)`. Every medicine rule stays there: never copy one into this folder.
  The MedCare server does the analysis, as for 小慈.

## Use

1. Start MedCare on the laptop (Docker), as always.
2. Double-click `start-kebbi.cmd` and leave its window open. `start-kebbi.cmd --still` keeps every motor still.
3. Press 小慈 MedCare on Kebbi. It connects over the USB cable, or over Tailscale without the cable. Tailscale must be
   on at both ends, in the same account.

**After a laptop restart** the task `MedCare Kebbi startup` runs `start-at-signin.ps1` at sign-in: it starts her program and
the MedCare server, and leaves what already runs alone. Off: `start-at-signin.ps1 -Uninstall`; on again: `-Install`.

| Kebbi says | Meaning |
| --- | --- |
| 我在這裡陪您 | Connected, waiting for a reminder |
| 找不到電腦… | `start-kebbi.cmd` is not running, or Tailscale is off |
| 連不到 MedCare 伺服器 | The laptop program runs, but the MedCare server does not |
| 還沒有跟 MedCare 配對 | No robot key, or another robot took this account |

**Another account:** on Kebbi press 今日用藥, log in with that account, then 通知設定 → Reachy 機器人 →
「將 Kebbi 連接到這個帳號」. The page gets the robot key and hands it to the laptop program, which starts again with it
(`use_account`); nothing is typed on the laptop. Without Kebbi: pair a robot on the robot card and paste the key on
http://127.0.0.1:8043. An account has one robot: connecting Kebbi disconnects 小慈 from it. To give it back to 小慈,
pair 小慈 again on that account's robot card.

**Kebbi hears nothing:** the robot microphone switch (機器人麥克風) on the robot card applies to Kebbi too.

## On another server

Kebbi knows one address: port 8765 is her program (`host/`), port 8080 the dashboard. So both run on the same machine:
MedCare in Docker, her program beside it (not in a container: it lets in only Tailscale and this machine's own
addresses, and Docker hides the real one).

1. Tailscale on the server, in Kebbi's Tailscale account. Open 8765 and 8080 to Tailscale only, never to the internet.
2. Start MedCare there (`docker compose up -d --build`). Leave `DEVICE_BIND=127.0.0.1` and `WEB_PORT=8080`.
3. Her program, in this folder (Python 3.13):
   `python3 -m venv venv && venv/bin/pip install -r requirements.txt && sh start-kebbi.sh`
   (Windows: `python -m venv venv`, `venv\Scripts\pip install -r requirements.txt`, `start-kebbi.cmd`).
   The robot app is found by itself in the folder above; elsewhere, set `MEDCARE_ROBOT_APP` to its folder.
4. Copy `home/.medcare_kebbi/link.key` from the laptop to the same place on the server, privately, never through git:
   Kebbi lets in only the program that has her key.
5. Stop `start-kebbi.cmd` on the laptop, put Kebbi on its USB cable and run
   `.\install-kebbi.ps1 -Server <the server's Tailscale address>`. Then take the cable off: over USB she finds the
   laptop first.
6. On Kebbi: 今日用藥, log in, 通知設定 → Reachy 機器人 → 「將 Kebbi 連接到這個帳號」. A new server has a new database,
   so the old robot key does not work there.

## Her face and her emotions

- `design/faces.py` is her face, traced from the user's picture (`design/face/source.png`) into parts that flow into each
  other. `design/moves.py` is her 21 movements, in real motor angles. Each writes the JSON that the APK and the preview
  page both read: run them, then `design/build_page.py` for the page and `build.ps1` for the app. `moves.py` refuses an
  angle or a speed beyond what the team measured on a Kebbi. `Face.java` and `design/face.js` draw the same steps:
  change both.
- `host/moments.py` decides when she shows what. While a dose is watched her hands stay low, out of the camera's picture,
  and the celebration waits for the app's own applause or the server's record.
- A touch is answered by the app at once: head, cheeks, chest, hands. The hand somebody holds never moves. While a dose
  is given only her face answers. A pat on the head while she rests also wakes her to talk
  (`POST /api/device/wake?touch=true`), under the same switches as her name.
- Try one with a person next to Kebbi: `curl -X POST http://127.0.0.1:8043/api/emotion/yay`. The real way of each motor
  is then in `adb logcat -s MedCareKebbi` ("trace"). `.../api/still/true` holds every motor.

## Change

- `build.ps1` builds the APK with the Android SDK's own tools (no Gradle). `install-kebbi.ps1` puts it on the Kebbi on
  the USB cable, with the key and this laptop's Tailscale address. Run both after a change in `android/`.
- `home/signing.keystore` signs the app. Without it Android refuses an update: uninstall first.
- `home/` holds the robot key, the link key and the voice models. It is not in git.
- Tests: `venv\Scripts\python.exe -m pytest host -q`.
- With Kebbi on the cable: `adb reverse tcp:8765 tcp:8766`, then `venv\Scripts\python.exe -m host.probe` (camera,
  microphone, speaker) or `-m host.neck_check` (which way the neck turns), with `USERPROFILE` set to `home`.

## Measured on Kebbi, 12 Dec 2026

- Camera 640x480 at 15 fps; longest gap 0.10 s over USB, 0.18 s over Tailscale. The server records a dose from 12 fps on.
- Kebbi's browser is Chrome 88, and gives a page the camera only at a trusted address: `Door.java` shows the laptop's
  pages at 127.0.0.1 on Kebbi, and a page borrows the one camera from her.
- Microphone 16 kHz. Kebbi's own sound is gone from it (Android's echo canceller).
- Neck: asked ±20°, the motors read ±20.1°. Positive is Kebbi's left, and down.
- Arms (13 Dec): a motor needs about 0.15 s to get going, so quick shakes shrink: 60° asked in 0.36 s swings about 46°.
  Judge a shake by the trace, never by the position at its keys. Lift reached 149° of 150°.
- Her face takes about 10 ms a frame.
- NUWA's own person tracking goes on under any app and steers the head 20 times a second, so `ctlMotor` does nothing
  until `stopRobotAction()` (`Body.java`).
- Kebbi runs other teams' apps too. 阿信凱比 (`tw.axin.kebbi`) starts when Kebbi boots and moves the same motors:
  `adb shell am force-stop tw.axin.kebbi` stops it until it is opened again or Kebbi restarts.
