package tw.medcare.kebbi;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import com.nuwarobotics.service.IClientId;
import com.nuwarobotics.service.agent.NuwaRobotAPI;
import com.nuwarobotics.service.agent.RobotEventCallback;

/**
 * Kebbi's neck, arms, lights and touch sensors through the NUWA service. The wheels are never used. Every angle is
 * kept inside what the team measured on a Kebbi, whoever asks: this is the last guard before the motor.
 */
final class Body implements Mover.Limbs {
    private static final float YAW = 25, PITCH = 10;                       // degrees either way
    private static final float LIFT = -150, ELBOW = -70, OUT = 55;         // each from 0
    private static final float FASTEST = 180;                              // degrees a second
    private static final int LIGHTS = 4;                                   // head, chest, right hand, left hand

    /** Where somebody touches her (NUWA's numbers), on the main thread. */
    interface Touch {
        int HEAD = 1, CHEST = 2, RIGHT_HAND = 3, LEFT_HAND = 4, LEFT_CHEEK = 5, RIGHT_CHEEK = 6;
        void tapped(int where);
        void held(int where);
        void released(int where);
    }

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Touch touch;
    private NuwaRobotAPI robot;
    private boolean ready, lit;
    private float yaw, pitch;   // the laptop's last turn

    Body(Context context, Touch touch) {
        this.touch = touch;
        try {
            robot = new NuwaRobotAPI(context, new IClientId(context.getPackageName()));
            robot.registerRobotEventListener(new RobotEventCallback() {
                @Override public void onWikiServiceStart() { main.post(() -> serviceIs(true)); }
                @Override public void onWikiServiceStop() { main.post(() -> serviceIs(false)); }
                @Override public void onWikiServiceCrash() { main.post(() -> serviceIs(false)); }
                @Override public void onTap(int where) { main.post(() -> touch.tapped(where)); }
                @Override public void onLongPress(int where) { main.post(() -> touch.held(where)); }
                @Override public void onTouchEvent(int where, int down) { if (down == 0) main.post(() -> touch.released(where)); }
            });
        } catch (Throwable e) {   // no NUWA service (another Android device): the face, the eyes and the ears still work
            Log.w(MainActivity.TAG, "no NUWA service: " + e);
        }
    }

    private void serviceIs(boolean up) {
        ready = up;
        Log.i(MainActivity.TAG, "NUWA service " + (up ? "ready" : "gone"));
        if (!up) return;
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
        send(NuwaRobotAPI.MOTOR_NECK_Z, limit(yaw, -YAW, YAW), speed);
        send(NuwaRobotAPI.MOTOR_NECK_Y, limit(pitch, -PITCH, PITCH), speed);
    }

    @Override public void neckBack() { neck(yaw, pitch, 30); }

    @Override public void motor(int id, float degrees, float speed) {
        switch (id) {
            case NuwaRobotAPI.MOTOR_LEFT_SHOULDER_Y:
            case NuwaRobotAPI.MOTOR_RIGHT_SHOULDER_Y: send(id, limit(degrees, LIFT, 0), speed); break;
            case NuwaRobotAPI.MOTOR_LEFT_ELBOW_Y:
            case NuwaRobotAPI.MOTOR_RIGHT_ELBOW_Y: send(id, limit(degrees, ELBOW, 0), speed); break;
            case NuwaRobotAPI.MOTOR_LEFT_SHOULDER_X:
            case NuwaRobotAPI.MOTOR_RIGHT_SHOULDER_X: send(id, limit(degrees, 0, OUT), speed); break;
            default: Log.w(MainActivity.TAG, "no such motor here: " + id);   // the inward one could hit her body
        }
    }

    private void send(int id, float degrees, float speed) {
        call("motor " + id, () -> robot.ctlMotor(id, 0, degrees, limit(speed, 1, FASTEST)));
    }

    @Override public void light(int rgb) {
        call("lights", () -> {
            if (!lit) {
                robot.disableSystemLED();
                for (int id = 1; id <= LIGHTS; id++) robot.enableLed(id, 1);
                lit = true;
            }
            for (int id = 1; id <= LIGHTS; id++) robot.setLedColor(id, 255, rgb >> 16 & 255, rgb >> 8 & 255, rgb & 255);
        });
    }

    @Override public void lightsOff() {
        if (lit) call("lights back", () -> robot.enableSystemLED());
        lit = false;
    }

    @Override public void trace(String id, int[] motors, long ms) {
        NuwaRobotAPI asked = robot;
        if (!ready || asked == null) return;
        new Thread(() -> {
            StringBuilder[] lines = new StringBuilder[motors.length];
            for (int i = 0; i < lines.length; i++) lines[i] = new StringBuilder("trace ").append(id).append(' ').append(motors[i]).append(':');
            long start = android.os.SystemClock.uptimeMillis(), now;
            while ((now = android.os.SystemClock.uptimeMillis()) - start < ms) {
                for (int i = 0; i < motors.length; i++)
                    lines[i].append(' ').append(now - start).append(',').append(Math.round(asked.getMotorPresentPositionInDegree(motors[i])));
                android.os.SystemClock.sleep(25);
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
