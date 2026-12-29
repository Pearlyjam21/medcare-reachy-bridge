package tw.medcare.kebbi;

import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * The robot's body: device/<id>.json, which build.ps1 -Device puts into the APK as assets/device.json. It owns every
 * hardware value; the laptop's program and design/moves.py read the same file. null there is "not measured yet": a
 * motor without its number, its range or the top speed gets no command at all (PORT.md).
 */
final class Profile {
    final String id;
    final boolean neckKnown, armsKnown;
    final boolean nuwaMotions;                   // her arms move by NUWA's own motions (the emotions' "motion")
    final int neckYawMotor, neckPitchMotor;
    final float neckYaw, neckPitch;              // degrees either way
    final int[] arms = new int[8];               // left lift, elbow, out, in, then right: the motors' numbers; in 0: none
    final boolean closes;                        // the arms can swing inward, so her hands can meet
    final Map<Integer, float[]> range = new HashMap<>();   // a motor's number: its lowest and highest angle
    final float fastest;                         // degrees a second; infinite while not measured (keys keep their time)
    final float neckSpeed, slowStart;            // a turn that names no speed; seconds a motor needs to get going
    final int[] lights;                          // NUWA's LED numbers
    final boolean lightsOneByOne;                // each LED off before the system gets them back
    final Map<Integer, Integer> touch = new HashMap<>();    // the robot's sensor number: Body.Touch's
    final String cameraId, autofocus, microphone;
    final int width, height, fps, lipsLate;

    Profile(JSONObject p) throws JSONException {
        id = p.getString("id");
        JSONObject neck = p.getJSONObject("neck"), arm = p.getJSONObject("arms"), speed = p.getJSONObject("speed");
        JSONObject camera = p.getJSONObject("camera");
        neckYawMotor = neck.optInt("yaw_motor");
        neckPitchMotor = neck.optInt("pitch_motor");
        neckYaw = number(neck, "yaw");
        neckPitch = number(neck, "pitch");
        fastest = number(speed, "motor");
        neckSpeed = number(speed, "neck");
        float lag = number(speed, "slow_start_seconds");
        slowStart = Float.isNaN(lag) ? 0 : lag;
        neckKnown = neckYawMotor > 0 && neckPitchMotor > 0 && known(neckYaw, neckPitch, fastest, neckSpeed);
        String[] joints = {"lift", "elbow", "out"};
        boolean all = !Float.isNaN(fastest);
        for (int side = 0; side < 2; side++) {
            JSONObject motors = arm.getJSONObject(side == 0 ? "left" : "right");
            for (int j = 0; j < 3; j++) {
                if (!joint(arm, motors, joints[j], side * 4 + j)) all = false;
            }
        }
        armsKnown = all;
        closes = joint(arm, arm.getJSONObject("left"), "in", 3) & joint(arm, arm.getJSONObject("right"), "in", 7);
        nuwaMotions = arm.getBoolean("nuwa_motions");
        JSONObject led = p.getJSONObject("lights");
        JSONArray ids = led.optJSONArray("ids");
        lights = new int[ids == null ? 0 : ids.length()];
        for (int i = 0; i < lights.length; i++) lights[i] = ids.getInt(i);
        lightsOneByOne = led.optBoolean("off_one_by_one");
        JSONObject sensors = p.optJSONObject("touch");
        if (sensors != null) {
            for (Iterator<String> names = sensors.keys(); names.hasNext(); ) {
                String name = names.next();
                if (!sensors.isNull(name)) touch.put(sensors.getInt(name), part(name));
            }
        }
        cameraId = text(camera, "id");
        autofocus = text(camera, "autofocus");
        width = camera.getInt("width");
        height = camera.getInt("height");
        fps = camera.getInt("fps");
        microphone = p.getJSONObject("microphone").getString("source");
        lipsLate = p.getJSONObject("speaker").getInt("lips_late_frames");
        if (width < 1 || height < 1 || fps < 1 || lipsLate < 1)
            throw new JSONException("device.json: camera width, height, fps and speaker.lips_late_frames must be 1 or more");
    }

    /** Fastest for Mover: the top speed, or no limit while no arm joint moves: the neck's must not slow her face down. */
    float fastestOrAny() { return armsKnown ? fastest : Float.POSITIVE_INFINITY; }

    /** One joint's motor number and range; false while one of them is not measured. */
    private boolean joint(JSONObject arm, JSONObject motors, String name, int at) throws JSONException {
        int motor = motors.optInt(name);
        JSONArray lowHigh = arm.optJSONArray(name);
        if (motor <= 0 || lowHigh == null) return false;
        arms[at] = motor;
        range.put(motor, new float[] {(float) lowHigh.getDouble(0), (float) lowHigh.getDouble(1)});
        return true;
    }

    private static int part(String name) throws JSONException {
        switch (name) {
            case "head": return Body.Touch.HEAD;
            case "chest": return Body.Touch.CHEST;
            case "right_hand": return Body.Touch.RIGHT_HAND;
            case "left_hand": return Body.Touch.LEFT_HAND;
            case "left_cheek": return Body.Touch.LEFT_CHEEK;
            case "right_cheek": return Body.Touch.RIGHT_CHEEK;
            default: throw new JSONException("touch: no part called " + name);
        }
    }

    private static float number(JSONObject o, String name) { return (float) o.optDouble(name, Double.NaN); }

    private static String text(JSONObject o, String name) { return o.isNull(name) ? null : o.optString(name); }

    private static boolean known(float... values) {
        for (float v : values) if (Float.isNaN(v)) return false;
        return true;
    }
}
