# 小慈 on Kebbi

> **This folder is the port to the Kebbi 3** (NUWA NB3, AIR-H300, Android 15), copied from `D:/medcare-kebbi` on
> 21 Dec 2026. Start with [PORT.md](PORT.md). Each robot's values are in `device/<name>.json`: `build.ps1 -Device`
> picks one for the APK, `MEDCARE_KEBBI_DEVICE` for the laptop program (without it: `kebbi-air`). The rest of this
> README describes the Kebbi Air, as before.

> **On GitHub** (`kebbi/` in the robot app's repository) `medcare-kebbi.apk` is the built app for the Kebbi 3, so
> `install-kebbi.ps1` works without a build. Left out there: `home/` (keys, voice models), `device/team/`, the pictures her
> face was traced from, and `nuwa-sdk/`. To build, take NuwaSDK 2.1.0.08 from `github.com/nuwarobotics/NuwaSDKSkillExample`
> (`skill/nuwa-robot-sdk/sdk/android`) and unpack it into `nuwa-sdk/aar/`.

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

**Login and pages without a finger** (app 0.8.0, 28 Dec 2026): as the app starts it looks whether somebody is still logged
in; if not, the login page comes up and knows the patient by their face. In a chat 小慈 shows a page when she is asked
(「打開用藥紀錄」, 「往下」, 「關掉」), and Today's page with her answer about today's medicine. Such a page closes by itself
after a minute without a touch, and for a medicine visit. The rules are the server's (`docs/notes/voice-pages.md` there);
it needs the server and robot app 0.18.49 of the same day.

**Subtitles** (app 0.9.0, 28 Dec 2026): under her face stand the words she heard (「您：…」, blue) and what she says
(white, the last two lines). They go after six seconds of quiet, and then the usual line is back. Nothing of it is kept. It needs the
server and robot app 0.18.50 of the same day, and the package `zhconv` in `venv`
(`venv\Scripts\python.exe -m pip install -r requirements.lock`).

**Her arms on the Kebbi 3** (app 0.11.0, 28 Dec 2026): every emotion moves them. For a hug and a goodbye she puts her palms
together (合十) and bows her head. Asked in a chat to dance, she dances for 15 seconds, once: "stop", or a hand kept on her head,
ends it. `start-kebbi3.cmd --still` keeps everything still. At the first motor error nothing moves until the app starts again.
While the camera checks for a pill her arms stay down (app 0.12.0), so her hand can never pass for the patient's; only her
face reacts until the last dose is seen.

**Another account:** on Kebbi press 今日用藥, log in with that account, then 通知設定 → Reachy 機器人 →
「將 Kebbi 連接到這個帳號」. The page gets the robot key and hands it to the laptop program, which starts again with it
(`use_account`); nothing is typed on the laptop. Without Kebbi: pair a robot on the robot card and paste the key on
http://127.0.0.1:8043. An account has one robot: connecting Kebbi disconnects 小慈 from it. To give it back to 小慈,
pair 小慈 again on that account's robot card.

**A page that listens** (making an account, connecting her; app 0.13.0) borrows her microphone until it is gone: meanwhile she does not hear
her name, and she greets nobody while any page is open. With the robot microphone switched off, no page gets it either.

**Kebbi hears nothing:** the robot microphone switch (機器人麥克風) on the robot card applies to Kebbi too. After a network drop
she connects again by herself: both sides give up after 6 seconds without a word (app 0.12.0; the app and `host/` must both
have it, an older `host/` answers no ping and a new app would connect again and again).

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

## A server behind https links (15 Dec 2026)

Her program stays on this laptop and only MedCare is elsewhere. Two addresses:

- Robot link: `app_url` in `home/.medcare_kebbi/settings.json` (or http://127.0.0.1:8043), now
  `https://medcare.example.com`. It answers 401 without a robot key.
- Dashboard: `.\install-kebbi.ps1 -Dashboard https://medcare.example.com`. It is kept on later installs;
  `-Dashboard laptop` gives the laptop's pages back.

Then connect the account on Kebbi, as above: every server has its own accounts and keys. Without the cable:
`adb connect <Kebbi's Tailscale address>:5555` first, `adb disconnect` after.
Back to the laptop's server: copy `settings.json.bak-laptop-20261215` over `settings.json`, then start her program again.

## On the shared server (since 21 Dec 2026)

Her program runs there and not on this laptop, which is often off. Never start both: they share one robot key.

- `~/medcare-kebbi3` (Kebbi 3) and `~/medcare-kebbi2` (Kebbi Air), each its own compose project: `server/compose.yml`,
  `server/compose-kebbi2.yml`. `~/medcare-kebbi-003` (`server/compose-kebbi-003.yml`, 29 Dec 2026) is the team's second Kebbi 3:
  its own link key, account and Tailscale node, the image of the first; greeting and motors on. Beside the compose file: `Dockerfile`, `requirements.lock`, `host/`, `device/`,
  `design/emotions.json`, `robot/medcare_reachy` (the robot app) and `home/` (keys, voice models; never in git).
- Tailscale runs in a container of its own network, and her program shares that network: Kebbi keeps her own address
  (`link.allowed`), and nothing else on that computer can be reached. Sign in once per robot (the comment in compose.yml).
- `app_url` is `http://app:8001`: MedCare's device door inside Docker, without the Cloudflare tunnel.
- Kebbi finds it through `files/link.host` in the app (`install-kebbi.ps1 -Server <address>` writes it).
- A new version: copy the changed folders there, `docker compose build xiaoci`, then `docker compose up -d xiaoci` in
  both folders, never during a visit or a chat. MedCare's nightly update does not touch it.

## Her face and her emotions

- `design/faces.py` is her face, traced from the user's picture (`design/face/source.png`) into parts that flow into each
  other. `design/moves.py` is her 21 movements, in real motor angles. Each writes the JSON that the APK and the preview
  page both read: run them, then `design/build_page.py` for the page and `build.ps1` for the app. `moves.py` refuses an
  angle or a speed beyond what the team measured on a Kebbi. `Face.java` and `design/face.js` draw the same steps:
  change both.
- `host/moments.py` decides when she shows what. While a dose is watched her hands stay low, out of the camera's picture,
  and the celebration waits for the app's own applause or the server's record.
- A touch is answered by the app at once: head, cheeks, chest, hands. The hand somebody holds never moves. While a dose
  is given only her face answers. A touch anywhere (head, cheeks, chest, hands) while she rests also wakes her to talk
  (`POST /api/device/wake?touch=true`), under the same switches as her name.
- Her eyes on the screen look at a face, also while every motor is still (app 0.7.0): in a
  chat the visitor she greets or asks for a name, else the patient. While medicine is given: the patient, nobody else. The robot app says who (`SlotSession.eyes_face`, 0.18.53),
  `KebbiRobot.look_at` turns the camera's picture into the screen's direction, `FaceView` moves the eyes there gently,
  and back to the middle when nobody is there. Her head follows nobody until `camera.hfov_deg` is measured. An older app or robot app: they stay in the middle.
- Try one with a person next to Kebbi: `curl -X POST http://127.0.0.1:8043/api/emotion/yay`. The real way of each motor
  is then in `adb logcat -s MedCareKebbi` ("trace"). `.../api/still/true` holds every motor.

## She says hello by herself (the greeter, 27 Dec 2026)

While she rests her camera stays on, and she greets the people in the team's face service (Jetson2) by name, listens a
few seconds, and an answer starts a chat. A stranger is asked for their name and, after a yes, saved there as `guest`.
For the school, the lab and demos. The rules and the numbers are in `host/greeter.py`; what a visitor's chat may do is the
MedCare server's (`docs/notes/greeter.md` there). It moves no motor.

- On or off, and who of the face service is this account's patient: http://127.0.0.1:8043/greeter. It starts switched off.
- She greets somebody she knows from about 2 m and asks a stranger's name from about 1.5 m. Everybody she knows there gets a
  hello before an answer starts a chat. After a visit or a chat only the one who had it (the account's patient, else whoever
  is nearest) gets no hello.
- Whoever goes out of her view for 5 seconds and comes in again is called by name again, every time. During a chat she goes
  on looking (about 1.4 pictures a second to the face service): the MedCare server hears whom she knows there, says the hello
  between two turns, and no longer uses the name of somebody who left. A head turned away for longer than that is greeted again
  too. No pictures during a medicine visit, a call or a page on her screen.
- No hello? The log says why: `[GREETER] person 2: no hello, too far away (0.07, from 0.085)`.
- She logs nobody in: Kebbi stays on the one account she is connected to, whoever stands there. That account's patient gets
  their own chat (memory, medicine) after a hello only when nobody else is in the picture; in a group it is a visitor's chat.
  The patient who comes into one is greeted there, and gets their own once nobody else was seen for 10 seconds (the server's
  `patient_joins.py`).
- Settings: `home/.medcare_kebbi/greeter.json` (address, key). The key can also delete everybody in the face service: never
  put it anywhere else.
- Asked who is there in any chat, she names the people the face service knows in that one picture, and the patient when the
  server's own check matched them.
- It needs a MedCare server with the greeting routes, `/here` among them (install the server first), robot app 0.18.48 (an older one cannot say who is there), the switch for calling her name on, and the microphone and chat consents.
- The face service keeps a small picture of every face it is shown in its own log, a stranger's too. It is shown one only
  while somebody stands within about 2.5 m of her, also during a chat, and one picture whenever somebody asks her who is there.

## Change

- `build.ps1 -Device kebbi-air` (or `kebbi-3`) builds the APK for that robot with the Android SDK's own tools (no Gradle). `install-kebbi.ps1` puts it on the Kebbi on
  the USB cable, with the key and this laptop's Tailscale address. Run both after a change in `android/`.
- `home/signing.keystore` signs the app. Without it Android refuses an update: uninstall first.
- `home/` holds the robot key, the link key and the voice models. It is not in git.
- Tests: `venv\Scripts\python.exe -m pytest host -q` (`MEDCARE_ROBOT_APP` names another robot app than the one in use).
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
