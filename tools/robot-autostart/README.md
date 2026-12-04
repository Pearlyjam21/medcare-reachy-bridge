# Robot autostart for the medcare_reachy app

**What.** A systemd timer on the robot that starts the `medcare_reachy` app through the Reachy Mini daemon's app
manager whenever it is not running: 25 s after boot, then every 2 minutes.

**Why.** Daemon 1.8.3 had no startup-app setting (`GET /api/apps/startup-app` was 404; verified on 14 Oct 2026). The
robot's daemon is now reachy_mini 1.11.0 (checked on 19 Oct 2026), which has one (`daemon/startup_app_config.py`, kept
in `~/.config/reachy_mini/daemon_config.json`, which does not exist on our robot), but the timer is still needed:

- the robot's `launcher.sh` runs the daemon with `--no-wake-up-on-start`, so the robot boots asleep, and the daemon
  starts its startup app only at the first wake-up or an antenna touch (`daemon/app/startup_app.py`), never at boot by
  itself;
- a restart of `reachy-mini-daemon` still ends the app with it, and nothing starts an app that crashed or was stopped.

An app is started by `POST http://127.0.0.1:8000/api/apps/start-app/medcare_reachy`; its state comes from
`GET /api/apps/current-app-status` (`{"info":{"name":...},"state":"running"|...}`). Both work the same in 1.11.0
(start-app answered 200 in the robot's journal on 19 Oct 2026), and the script's wait for the daemon takes any HTTP
answer (`curl -s` without `-f`). On 19 Oct 2026 the timer was not installed on the robot (no medcare units in
`/etc/systemd/system`); see Install.

Files:

- `medcare-reachy-app.sh`: waits for the daemon (up to 120 s), exits quietly when the app runs, otherwise starts it
  and waits up to 60 s for `"state":"running"`. Logs with `logger -t medcare-autostart`. Never stops or restarts the
  daemon.
- `medcare-reachy-app.service` (oneshot, as `pollen`, after `reachy-mini-daemon.service`) runs the script.
- `medcare-reachy-app.timer`: `OnBootSec=25s`, `OnUnitActiveSec=2min`.
- `install.sh`: copies the script to `/home/pollen/.medcare_reachy/bin/` and the units to `/etc/systemd/system/`,
  then `systemctl daemon-reload` and `systemctl enable --now medcare-reachy-app.timer`. Idempotent.

## Install

From the laptop, copy the directory to the robot and run the installer there (it asks for sudo itself):

```sh
scp -r tools/robot-autostart pollen@reachy-mini.local:~/robot-autostart
ssh pollen@reachy-mini.local sh ~/robot-autostart/install.sh
```

The installer ends with `systemctl list-timers medcare-reachy-app.timer`, which shows the next run.

## Check

```sh
systemctl list-timers medcare-reachy-app.timer      # next and last run
journalctl -t medcare-autostart -n 20                # what the script did (nothing is logged while the app runs)
systemctl status medcare-reachy-app.service          # the last run's exit code
curl -s localhost:8000/api/apps/current-app-status   # the daemon's view of the app
```

A start by hand still works: `curl -s -X POST localhost:8000/api/apps/start-app/medcare_reachy`. To stop the app
for a while, stop the timer first (`sudo systemctl stop medcare-reachy-app.timer`), or it comes back within 2 minutes.

## Uninstall

```sh
ssh pollen@reachy-mini.local sh ~/robot-autostart/install.sh --uninstall
```

This disables the timer and removes the three installed files; a running app is not touched.
