package tw.medcare.kebbi;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import com.nuwarobotics.service.IClientId;
import com.nuwarobotics.service.agent.NuwaRobotAPI;
import com.nuwarobotics.service.agent.RobotEventCallback;

/**
 * Kebbi's neck, arms, lights and touch sensors through the NUWA service. The wheels are never used. Every angle is
 * kept inside the robot's profile (device/<id>.json), whoever asks: this is the last guard before the motor. A motor
 * the profile does not know yet gets no command at all.
 * KEBBI 3: her neck turns by ctlMotor; her arms move only by NUWA's own motions (motion()), as in the crosstalk team's
 * app on this same robot. Her arm joints are not measured (PORT.md), so motor() sends them nothing.
 */
final class Body implements Mover.Limbs {

    /** Where somebody touches her, on the main thread: the app's numbers (the Kebbi Air's NUWA ones, also host/robot.py's
     *  TOUCHED); part() turns the robot's own into these with the profile. */
    interface Touch {
        int HEAD = 1, CHEST = 2, RIGHT_HAND = 3, LEFT_HAND = 4, LEFT_CHEEK = 5, RIGHT_CHEEK = 6;
        void tapped(int where);
        void held(int where);
        void released(int where);
    }

    private static final long LONGEST_MOTION_MS = 10_000;   // when NUWA never says that a motion is over
    private static final long OWN_SWING_MS = 1_500;         // her swinging hand still touches something after a motion

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Touch touch;
    private final Profile body;
    private NuwaRobotAPI robot;
    private boolean ready, lit;
    private float yaw, pitch;   // the laptop's last turn
    private boolean broken;      // a motor reported an error
    private String motion;      // NUWA's motion that has her arms and her neck now, or null
    private long motionEnded = -OWN_SWING_MS;
    private final Runnable motionLate = () -> motionOver(null);

    Body(Context context, Touch touch, Profile body) {
        this.touch = touch;
        this.body = body;
        try {
            robot = new NuwaRobotAPI(context, new IClientId(context.getPackageName()));
            robot.registerRobotEventListener(new RobotEventCallback() {
                @Override public void onWikiServiceStart() { main.post(() -> serviceIs(true)); }
                @Override public void onWikiServiceStop() { main.post(() -> serviceIs(false)); }
                @Override public void onWikiServiceCrash() { main.post(() -> serviceIs(false)); }
                @Override public void onTap(int where) { main.post(() -> { if (!ownSwing(part(where))) touch.tapped(part(where)); }); }
                @Override public void onLongPress(int where) { main.post(() -> { if (!ownSwing(part(where))) touch.held(part(where)); }); }
                @Override public void onTouchEvent(int where, int down) { if (down == 0) main.post(() -> touch.released(part(where))); }
                @Override public void onCompleteOfMotionPlay(String name) { main.post(() -> motionOver(name)); }
                @Override public void onStopOfMotionPlay(String name) { main.post(() -> motionOver(name)); }
                @Override public void onErrorOfMotionPlay(int code) { main.post(() -> motionOver(null)); }
                @Override public void onMotorErrorEvent(int id, int code) { main.post(() -> motorError(id, code)); }
            });
        } catch (Throwable e) {   // no NUWA service (another Android device): the face, the eyes and the ears still work
            Log.w(MainActivity.TAG, "no NUWA service: " + e);
        }
    }

    private void serviceIs(boolean up) {
        ready = up;
        Log.i(MainActivity.TAG, "NUWA service " + (up ? "ready" : "gone"));
        if (!up) return;
        if (!body.neckKnown || !body.armsKnown)
            Log.w(MainActivity.TAG, body.id + ": no command to the " + (body.neckKnown ? "arms" : body.armsKnown ? "neck" : "neck and arms")
                    + ", not measured yet (device/" + body.id + ".json)");
        // NUWA's own wake word holds the microphone while it is on (the team measured it on a Kebbi)
        call("wake word off", () -> robot.controlAlwaysWakeup(false));
        // NUWA's own person tracking goes on under any app and steers the head 20 times a second (12 Dec 2026)
        call("tracking off", () -> robot.stopRobotAction());
        call("touch on", () -> robot.requestSensor(NuwaRobotAPI.SENSOR_TOUCH));
    }

    /** The laptop's turn of the head: left is positive, down is positive, as the motors count. */
    void turn(double yaw, double pitch, double speed, boolean now) {
        this.yaw = (float) yaw;
        this.pitch = (float) pitch;
        if (now) neck(this.yaw, this.pitch, (float) speed);
    }

    @Override public void neck(float yaw, float pitch, float speed) {
        if (!body.neckKnown || motion != null) return;   // a motion turns the neck too
        send(body.neckYawMotor, limit(yaw, -body.neckYaw, body.neckYaw), speed);
        send(body.neckPitchMotor, limit(pitch, -body.neckPitch, body.neckPitch), speed);
    }

    @Override public void neckBack() { neck(yaw, pitch, body.neckSpeed); }

    @Override public void motor(int id, float degrees, float speed) {
        if (!body.armsKnown) return;
        float[] range = body.range.get(id);
        if (range != null) send(id, limit(degrees, range[0], range[1]), speed);
        else Log.w(MainActivity.TAG, "no such motor here: " + id);
    }

    /** One of NUWA's own motions. A running one is never cut short for the next: a stop leaves her arms up in the air (the
     *  crosstalk team saw it on this Kebbi 3), so what comes meanwhile shows on her face only. */
    @Override public void motion(String name) {
        if (!body.nuwaMotions || !ready || broken || motion != null) return;
        motion = name;
        main.postDelayed(motionLate, LONGEST_MOTION_MS);
        call("motion " + name, () -> robot.motionPlay(name, false));   // false: without NUWA's own picture
    }

    private void motionOver(String name) {
        if (motion == null || name != null && !name.equals(motion)) return;
        ended();
        neckBack();
    }

    @Override public boolean motionStop() {
        if (motion == null) return false;
        ended();
        call("motion stop", () -> robot.motionStop(false));
        return true;
    }

    private void ended() {
        motion = null;
        motionEnded = SystemClock.uptimeMillis();
        main.removeCallbacks(motionLate);
    }

    /** Her own arm in a motion, not somebody's hand on hers. */
    private boolean ownSwing(int where) {
        return (where == Touch.LEFT_HAND || where == Touch.RIGHT_HAND)
                && (motion != null || SystemClock.uptimeMillis() - motionEnded < OWN_SWING_MS);
    }

    @Override public float at(int id) {
        try {
            return ready && robot != null ? robot.getMotorPresentPositionInDegree(id) : Float.NaN;
        } catch (RuntimeException e) {
            return Float.NaN;
        }
    }

    /** At the first motor error nothing moves any more, until a person has looked at her and started the app again. */
    private void motorError(int id, int code) {
        Log.e(MainActivity.TAG, "motor error: motor " + id + ", code " + code + ": no more movement until the app starts again");
        broken = true;
        motionStop();
    }

    private void send(int id, float degrees, float speed) {
        if (broken) return;
        call("motor " + id, () -> robot.ctlMotor(id, 0, degrees, limit(speed, 1, body.fastest)));
    }

    @Override public void light(int rgb) {
        call("lights", () -> {
            if (!lit) {
                robot.disableSystemLED();
                for (int id : body.lights) robot.enableLed(id, 1);
                lit = true;
            }
            for (int id : body.lights) robot.setLedColor(id, 255, rgb >> 16 & 255, rgb >> 8 & 255, rgb & 255);
        });
    }

    @Override public void lightsOff() {
        if (lit) call("lights back", () -> {
            if (body.lightsOneByOne) for (int id : body.lights) robot.enableLed(id, 0);   // NUWA's way on the Kebbi 3
            robot.enableSystemLED();
        });
        lit = false;
    }

    @Override public void trace(String id, long ms) {
        int[] motors = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};   // the neck, the right arm, the left arm: NUWA's numbers
        NuwaRobotAPI asked = robot;
        if (!ready || asked == null || !body.armsKnown && !body.nuwaMotions) return;
        new Thread(() -> {
            StringBuilder[] lines = new StringBuilder[motors.length];
            for (int i = 0; i < lines.length; i++) lines[i] = new StringBuilder("trace ").append(id).append(' ').append(motors[i]).append(':');
            long start = android.os.SystemClock.uptimeMillis(), now;
            while ((now = android.os.SystemClock.uptimeMillis()) - start < ms) {
                for (int i = 0; i < motors.length; i++)
                    lines[i].append(' ').append(now - start).append(',').append(Math.round(asked.getMotorPresentPositionInDegree(motors[i])));
                android.os.SystemClock.sleep(Math.max(25, ms / 300));   // logcat cuts a line at 4,000 letters
            }
            for (StringBuilder line : lines) Log.i(MainActivity.TAG, line.toString());
        }, "trace").start();
    }

    /** The app leaves the screen: NUWA gets its wake word and its lights back. */
    void release() {
        lightsOff();
        call("touch off", () -> robot.stopSensor(NuwaRobotAPI.SENSOR_TOUCH));
        call("wake word on", () -> robot.controlAlwaysWakeup(true));
        ready = false;
        if (robot != null) {
            try { robot.release(); } catch (RuntimeException e) { Log.w(MainActivity.TAG, "NUWA release: " + e); }
            robot = null;
        }
    }

    /** Body.Touch's number for the robot's own sensor number (the profile's "touch"); one it does not know passes as is. */
    private int part(int where) {
        Integer known = body.touch.get(where);
        return known == null ? where : known;
    }

    private void call(String what, Runnable action) {
        if (!ready || robot == null) return;
        try {
            action.run();
        } catch (RuntimeException e) {
            Log.w(MainActivity.TAG, what + ": " + e);
        }
    }

    private static float limit(float value, float low, float high) { return Math.max(low, Math.min(high, value)); }
}
