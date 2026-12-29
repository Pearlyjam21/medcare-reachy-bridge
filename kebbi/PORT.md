# 小慈 on the Kebbi 3: the port

This folder is 小慈's Kebbi Air version (`D:/medcare-kebbi`, app 0.5.0) made ready for a NUWA Kebbi 3 (NB3, model
AIR-H300, Android 15). Every hardware value now lives in one file per robot, `device/<name>.json`, and with its own
file the Kebbi Air gets exactly the values it had before (the checks are at the end). What is not known about the Kebbi 3 yet is `null` there, and a
motor without its values gets no command at all: until somebody measures them beside the robot, the Kebbi 3 shows
her face, sees, hears and speaks, and moves nothing.

## Do we have the old face files and everything?

Yes. Everything that makes 小慈 on Kebbi was copied and checked byte for byte; `PROVENANCE.md` lists each file with
its SHA-256 and a one-line command that checks them again.

| What | Where |
| --- | --- |
| Her face, traced from the user's picture | `design/face/source.png` (the picture, 1,068,254 bytes), `design/face/originals.json` (its 7 crops), `design/faces.py` → `design/faces.json` (14 faces) |
| The preview page | `design/face.js`, `design/page.src.html`, `design/build_page.py` → `design/index.html` |
| Her 21 emotions and movements | `design/moves.py` → `design/emotions.json` (the ones the user approved on 13 Dec 2026) |
| The app on Kebbi | `android/` (sources), `build.ps1`, `install-kebbi.ps1`; the Air's 0.5.0 APK as it is installed today: `reference/medcare-kebbi-air-0.5.0.apk` (not in git) |
| The laptop program | `host/`, `start-kebbi.cmd`, `start-kebbi.sh`, `start-at-signin.ps1`, `requirements.txt` |
| Voice models, 小慈's lines, medicine-name clips, the signing key | `home/` (not in git): `.medcare_reachy/models/stt` (148 MB: keyword spotter, VAD, Whisper base), `.medcare_reachy/lines/zh-TW` (37 lines), `.medcare_kebbi/clips` (3 medicine names), `signing.keystore` |
| NUWA's SDK 2.1.0.08 | `nuwa-sdk/` (was read from `C:/medcareai/kebbi-research`; now the build uses this copy) |
| The team's Kebbi Air measurements | `device/team/arm_calibration.json`, `device/team/KEBBI_HEAD_ARM_CONTROL.md` |

Left out on purpose: the link key and the robot keys (`link.key`, `settings.json`, `settings.json.bak-*`), the logs
(they hold Tailscale addresses), the venv and the caches. The port gets a new link key when `install-kebbi.ps1` runs,
and `home/.medcare_kebbi/settings.json` was written fresh with the Air's switches and no robot key. Not on `D:` before
either: the 230 MB SenseVoice model that `medcare-reachy-all` looks for (the default robot app does not need it).

`source.png`, `originals.json` and `index.html` hold the user's own picture: they stay on this laptop.

## One owner for the hardware

| File | What it is |
| --- | --- |
| `device/kebbi-air.json` | Every Kebbi Air value, each with where it was measured (`notes`). |
| `device/kebbi-3.json` | The Kebbi 3: known values with their source, unknown ones `null` with how to measure them. |
| `device/kebbi-3.measured.json` | Written by `tools/probe-kebbi3.ps1` (step 4). Not there yet. |

Who reads it:

- The APK: `build.ps1 -Device kebbi-air` or `-Device kebbi-3` puts that file into the APK as `assets/device.json`;
  `android/src/tw/medcare/kebbi/Profile.java` reads it. Body.java (neck and arm limits, motor numbers, top speed, lights,
  touch numbers), Mover.java (arm motors, top speed, start lag), Eye.java (picture size, rate, camera id, focus),
  Ear.java (recording source) and FaceView.java (lip-sync delay) take their values from it. The app also tells the
  laptop which profile it carries.
- The laptop program: `host/device.py` reads `device/$MEDCARE_KEBBI_DEVICE.json` (without the variable: `kebbi-air`).
  `host/robot.py` takes the neck's range and speed and the camera's view from it; `host/neck_check.py` too. If the
  app on the robot carries another profile, the program writes an error in its log when the robot connects.
- `design/moves.py` checks the 21 emotions against the same profile (`MEDCARE_KEBBI_DEVICE`) and refuses a robot
  whose limits are still `null`. Every robot plays the same `emotions.json`.

What `null` does: no command to a motor without its number, range or the top speed (Body.java); the laptop keeps the
neck still without the neck's range and speed, and follows no face without `camera.hfov_deg` (host/robot.py). The
values the app needs just to start (picture size and rate, recording source, lip-sync delay) are the Air's as a first
try in `kebbi-3.json`, marked "first try … measure".

## The steps, in order

Labels: **done here** · **needs the Kebbi 3 on the cable** · **needs the user beside Kebbi 3 watching** (anything that
can move a motor). Even with no motor values, NUWA's own software may turn the head by itself (it did on the Air until
the app called `stopRobotAction()`): that is NUWA, not this app.

0. **Needs the user, no robot: put this folder in its place.** Windows let this session create folders on `D:` only
   inside existing ones, so the port was made in `D:\medcare-e2v\medcare-kebbi3`. In an administrator PowerShell:
   `New-Item -ItemType Directory D:\medcare-kebbi3; icacls D:\medcare-kebbi3 /grant '*S-1-5-11:(OI)(CI)M'`, then, as
   the user: `robocopy D:\medcare-e2v\medcare-kebbi3 D:\medcare-kebbi3 /E /MOVE` and make the venv again there
   (`python -m venv venv`, `venv\Scripts\python.exe -m pip install -r requirements.lock`: the exact 48 packages the Air's
   program runs with; `requirements.txt` alone installs newer ones). The scripts use their own
   folder, so nothing else changes.
1. **Done here.** The copy, without secrets, logs or caches; `PROVENANCE.md`; a git repository (local only).
2. **Done here.** The two profiles, and the code reading them; the Air's behaviour proven unchanged (below).
3. **Done here.** The APK built for both robots, a venv with the Air's exact package versions, the host tests passing.
4. **Needs the Kebbi 3 on the cable.** On the robot: Kebbi Settings → tap "About Device" 10 times → Developer Options →
   turn on "Use developer options" and "Debug" (an ADB password may have been set: get it from whoever manages the
   robot). Find which USB-C port (head or rear) gives `adb devices -l` a line, and accept the USB debugging question.
   Then `.\tools\probe-kebbi3.ps1`. It only reads (every command it sends is in its `$READS` list) and writes
   `device\kebbi-3.measured.json`: model and Android version, screen size and density, every camera (facing, sensor
   orientation, output sizes, frame rates, focus modes, a field of view worked out from the optics), audio inputs,
   NUWA's packages and versions, apps that start at boot, the app in front, WebView, keyboards, the camera and
   microphone privacy switches, battery, memory, whether port 8080 is free. Copy what it answers into `kebbi-3.json`
   (`model`, `facts.*`, `camera.id` if the front camera is not found by the rule, `camera.autofocus`).
5. **Needs the Kebbi 3 on the cable** (the probe's answers). Before installing, read the switch points below against
   them: 640x480 YUV offered? the sensor turned (orientation)? density 160? port 8080 free?
   `min_supported_target_sdk` at most 28?
6. **Needs the Kebbi 3 on the cable.** `.\build.ps1 -Device kebbi-3`, then `.\install-kebbi.ps1`. It refuses a robot
   whose `ro.product.model` is not the profile's `AIR-H300`. Check in `adb logcat -s MedCareKebbi`: "NUWA service
   ready" and "kebbi-3: no command to the neck and arms, not measured yet". Check that `adb shell run-as
   tw.medcare.kebbi id` works, and that the camera and microphone switches in quick settings are on.
7. **Needs the Kebbi 3 on the cable.** No motor can move (no motor values yet). Stop `start-kebbi.cmd`, then
   `adb reverse tcp:8765 tcp:8766`; with `USERPROFILE` set to `home` and `MEDCARE_KEBBI_DEVICE=kebbi-3`:
   `venv\Scripts\python.exe -m host.probe`. The camera must give 15 fps (at least 12), the microphone 16000 samples a
   second, and the 440 Hz tone must hardly reach the microphone (on the Air the echo canceller removed it). If her voice
   comes back in, set `microphone.source` to `VOICE_RECOGNITION`, then `MIC`, then `UNPROCESSED`, rebuild and try
   again. Say "Hello Kebbi" with the app open: NUWA must not answer. Touch head, cheeks, chest and hands: logcat says
   "touched N" with NUWA's numbers 1-6. `curl -X POST http://127.0.0.1:8043/api/emotion/yay` (start-kebbi.cmd running):
   the lights flash and go back to NUWA's colours afterwards. Watch her mouth against her voice and retune
   `speaker.lips_late_frames`. Battery: note the % over 30 minutes on its own charger.
8. **Needs the Kebbi 3 on the cable.** 今日用藥: the dashboard page must fill the screen below the bar (take a
   screenshot); log in (a Chinese keyboard is needed); 通知設定 → Reachy 機器人 → 「將 Kebbi 連接到這個帳號」. Tailscale on
   the robot, in the same account, is the user's step; adb without the cable uses port 8888 on the Kebbi 3, not 5555.
9. **First part done, 28 Dec 2026, with the user watching** (app 0.10.0): `ctlMotor` 2 and 1 turn her neck, at first ±15° /
   ±6°. Left: a wider range and the camera's view. **Needs the user beside Kebbi 3 watching.** The neck. Put a small first range into `kebbi-3.json`: `neck.yaw_motor`
   2 and `neck.pitch_motor` 1 (NUWA's numbers on the Air), `neck.yaw` 5, `neck.pitch` 3, `speed.motor` 60,
   `speed.neck` 15. Build, install, then `venv\Scripts\python.exe -m host.neck_check` with a person in front: it turns
   the head left, right, down and up by that much and prints how the picture moved. Left must move the picture right,
   down must move it up. Stop at once if the wrong part moves, a motor whines, or nothing moves (then `ctlMotor` does
   not work on the Kebbi 3: see the SDK question). With the app open and nothing sent, let a person walk past: if the
   head follows them, NUWA's tracking is not stopped by `stopRobotAction()`. Then widen the range a little at a time,
   The Kebbi 3's neck range is not known: ±40° / ±20° are NUWA's limits for the Kebbi Air, and the Air's own program kept
   ±25° / ±10°. Start at ±10° / ±5° and widen a little at a time, well clear of any stop. With at least 20° of yaw,
   `neck_check` prints the camera's horizontal view: put it into `camera.hfov_deg` (face following starts then).
10. **Done, 28 Dec 2026, with the user watching** (app 0.11.0): `ctlMotor` moves all eight arm joints, with the Air's numbers
    and the inward ones (left 7, right 3). The user put her hands together by hand and those angles became 合十 (`hug`, and
    `bye` with the same hands); the palms meet at 71° inward, with the arms up at 86°. An arm far inward and low could hit
    her body, so `design/moves.py` refuses one. The dance ran at half and at full speed, nothing touched. NUWA's own motions
    (`arms.nuwa_motions`) came first and turn the hands in only 48°: off now. `arms.watch_lift` needs no measuring any more: since
    app 0.12.0 the arms stay down during the pill check (`arms_down` in `host/moments.py`).
11. **Needs the user beside Kebbi 3 watching.** The 21 emotions. `MEDCARE_KEBBI_DEVICE=kebbi-3` and
    `venv\Scripts\python.exe design\moves.py` checks all 21 against the measured limits (with `speed.neck_in_emotions`:
    the Air's 60 is a first try) and names any that do not fit.
    Then the user watches all 21, one at a time, as on 13 Dec 2026 on the Air; retune `speed.slow_start_seconds` and
    `speed.motor` from the traces.
12. **Needs the Kebbi 3 on the cable** the first time. Every day: `start-kebbi3.cmd` from this folder (it sets
    the Kebbi 3's profile for its own window only; `setx` would give every program the Kebbi 3's profile). One laptop program at a time: the Air's (`D:\medcare-kebbi`) and this one both
    use ports 8765 and 8043. `start-at-signin.ps1 -Install` here would move the sign-in task "MedCare Kebbi startup"
    from the Air's folder to this one: only when switching over.

## Switch points: where the Kebbi 3 may need something else

Nothing below was guessed into the code. Each is a place to change once the measurement says so.

| What | Where | When to change it |
| --- | --- | --- |
| Motors through `ctlMotor` | `Body.java:15` (class note), `neck()`, `motor()` | NUWA's Kebbi 3 guide lists only `motionPlay` presets. If `ctlMotor` does nothing on it (step 9), the body's emotions have to become NUWA presets there, or NUWA says how to drive the joints. |
| NUWA's wake word | `Body.java:63` (`controlAlwaysWakeup(false)`) | If "Hello Kebbi" still answers (step 7), try the manifest meta-data `disableAlwaysWakeup` from NUWA's Air document. It also stops NUWA turning her on her wheels toward a voice. |
| NUWA's person tracking | `Body.java:65` (`stopRobotAction()`) | If the head still follows people (step 9). |
| One NUWA connection per screen visit | `MainActivity.java:89` (`new Body` on every resume), `Body.java:137` (`release()`) | NUWA says, for all its robots, that a second `NuwaRobotAPI` in the same process gets no face service. If touch or lights stop after leaving and reopening the app, create it once per process. |
| 640x480 not offered | `Eye.java:26-29`, `:119`, `:190` | If the probe says no: choose the smallest 4:3 YUV size above it in `start()` and scale in `frame()`. |
| A turned picture | `Eye.java:190` (`frame()`) | If `SENSOR_ORIENTATION` makes the picture sideways: turn it before the JPEG. |
| Recording source | `device/kebbi-3.json` `microphone.source`; `Ear.java:59` | Step 7. |
| Screen density | `MainActivity.java:59-60` (button 170x64, margin 20), `Dashboard.java:60`, `:67` (back button 220, bar 60) | All in pixels. If `wm density` is not 160, write them in dp, and scale the WebView (`Dashboard.java:122`) so the MedCare page is still 1024 CSS px wide: its tablet layout needs 1024x540. |
| targetSdk 28 | `android/AndroidManifest.xml:6-7` | Keep 28. At 30 or more Android needs a `<queries>` entry for `com.nuwarobotics.service`; at 34 or more NUWA's SDK 2.1.0.08 throws `SecurityException`; at 35 the screen goes edge to edge. NUWA recommends 33. |
| adb without the cable | `README.md:73` | Port 8888 on the Kebbi 3 (5555 is refused). |
| Sound direction, fill light, infrared | nowhere yet | New on the Kebbi 3; nothing needs them for the first port. |

## The NUWA SDK question: where is the Kebbi 3 SDK?

The Kebbi 3 uses the same SDK file. NUWA Japan's FAQ says "Kebbi 3 uses the same NuwaSDK as the previous model.
However, some APIs are not supported on Kebbi 3", and NUWA ships NuwaSDK 2.1.0.08 for NB3 on GitHub
(`github.com/nuwarobotics/NuwaSDKSkillExample`, `skill/nuwa-robot-sdk/sdk/android`, Apache-2.0; also listed in
`NuwaSDKExample` as the newest for "Kebbi 3 (2026 Kebbi)"). Its SHA-256 (`0afb85c4…e8b9`) is the one in `nuwa-sdk/`.
So nothing new has to be fetched.

What to ask NUWA (the NuwaSDKExample issues page, or NUWA Japan / sales), before step 9:

1. Which APIs of 2.1.0.08 the Kebbi 3 does not support. In particular `ctlMotor`, `getMotorPresentPositionInDegree`,
   `stopRobotAction`, `controlAlwaysWakeup`, `disableSystemLED` / `enableLed` / `setLedColor`, `requestSensor(SENSOR_TOUCH)`.
2. The Kebbi 3's motor numbers, ranges and directions, if ctlMotor works.
3. (Answered in NUWA's SKILL.md: 2.1.0.08 is the SDK for the Kebbi 3; no other series is needed.)
4. How an app gets the 4-microphone array's cleaned-up (beamformed, echo-cancelled) sound, and the sound direction.

If the robot comes through NUWA Japan, its SDK terms (Ver. 2.0, 26 Aug 2026) allow use in Japan only; taking an app out
of Japan needs their written approval.

## What changes on the server

Nothing. The MedCare server does not know what body a robot has: the Kebbi 3 talks to the laptop program, which talks to
MedCare as a robot with a robot key, exactly as the Kebbi Air does. To pair it: on the Kebbi 3, 今日用藥 → log in →
通知設定 → Reachy 機器人 → 「將 Kebbi 連接到這個帳號」. One account has one robot: connecting the Kebbi 3 disconnects the
Kebbi Air or 小慈 (Reachy) from that account. The dashboard's tablet layout for 1024x540 is on the MedAiCarePlus
branch `board-stitch`, not on `live`, for the Kebbi 3 as for the Air.

## What was checked here, 21 Dec 2026

- The copy: 134 files identical to `D:/medcare-kebbi` by SHA-256; `PROVENANCE.md`'s own check passes for its 107 listed files.
- Before any change, `build.ps1` on the copy gave a `classes.dex` identical to the one in the installed 0.5.0 APK
  (SHA-256 `c83ee93a…0745`), so the copy is what the Air runs.
- Her face and emotions: `faces.py`, `moves.py` (Air profile) and `build_page.py` regenerate `faces.json` (4,875 bytes),
  `emotions.json` (9,708) and `index.html` (147,675) byte for byte. `moves.py` with the Kebbi 3 profile refuses: 8
  values not measured.
- The laptop program: the 34 host tests pass unchanged with the Air profile, plus 2 new ones (both profiles have the
  same values, each unknown has a note; a robot without a neck range moves nothing and follows no face): 36 passed. A
  scripted session (wake, scans, turns, gaze, still on and off, captions, emotions, touch, sound, sleep) sends the same
  63 messages, byte for byte, from the original host and from this one with the Air profile. With the Kebbi 3
  profile it sends no neck command and keeps `still` on.
- The APK, 0.6.0 (versionCode 6, targetSdk 28): built for `kebbi-air` and for `kebbi-3` (266,897 bytes each)
  with one and the same `classes.dex`; only `assets/device.json` differs. Signed with the same certificate as 0.5.0
  (SHA-256 `af011b24…`), so the Air accepts it as an update. Compared with 0.5.0's `classes.dex` member by member
  (dexdump, without line numbers and pool indexes): NUWA's SDK classes identical; in the app 35 changed, 68 added, 34
  removed, all from reading the profile, plus the version string and the hello's `device`.
- The probe was run against a pretend adb (canned answers, no robot): it sent 23 commands, all reads, wrote no serial
  number, and left `kebbi-3.json` alone.
- Not tried on any robot (no adb, no install, no motor, by rule): the APK reads `device.json` for the first time on a
  robot in step 6. On a Kebbi Air, install the `-Device kebbi-air` build only with the user watching, as any motor
  change.
