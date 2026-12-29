package tw.medcare.kebbi;

import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import java.util.HashMap;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * Plays 小慈's emotions (emotions.json, from design/moves.py, which checks every angle and speed against the limits the
 * team measured). One can run under the others for as long as it is wanted (`base`: talking, watching); one plays once
 * over it (`play`). A motor gets one command a key, with the speed that brings it there in time. Main thread only.
 */
final class Mover {
    /** What moves and shines; Body in the app. */
    interface Limbs {
        void motor(int id, float degrees, float speed);
        void neck(float yaw, float pitch, float speed);
        void neckBack();
        /** Where a motor is now, in degrees; NaN when it does not say. */
        float at(int id);
        /** One of NUWA's own motions, for a robot whose arms move only so (the profile); nothing on another. */
        void motion(String name);
        /** It stops where it is, arms up or not; whether one ran. */
        boolean motionStop();
        void light(int rgb);
        void lightsOff();
        /** Logs the way the motors really go for `ms`: only while an emotion is being tried. */
        void trace(String id, long ms);
    }

    /** An emotion as it plays now. */
    static final class Emotion {
        String id, face, motion;   // motion: NUWA's own for this emotion, or null
        float[][] keys;   // seconds, left lift elbow out in, right lift elbow out in, neck yaw pitch
        boolean loop, lights, confetti;
    }

    private static final float SLOWEST = 4, HOME_SECONDS = .6f;
    private static final int[] LAMPS = {0xffd34d, 0xff5a8a, 0x4db8ff, 0x8be04d};

    private final Handler main = new Handler(Looper.getMainLooper());
    private final Map<String, Emotion> all = new HashMap<>();
    private final Limbs limbs;
    private final int[] motors;      // left lift, elbow, out, in, then right (the profile's; 0: no such joint)
    private final boolean closes;    // her hands can meet: an emotion's keys_in instead of its keys
    private final float fastest;     // degrees a second
    private final float slowStart;   // seconds a motor needs to get going (measured): drive it a little faster
    private final float[] from = new float[10], to = new float[10];   // the eight arm joints and the neck
    private long legStart, legEnd;
    private Emotion base, once;
    private boolean onceNeck, mirrored, still, trying, armsDown;
    private int held;   // the arm somebody holds: 1 left, 2 right, 0 none
    private Runnable done = () -> { };

    Mover(JSONArray data, Limbs limbs, Profile body) throws JSONException {
        this.limbs = limbs;
        motors = body.arms;
        closes = body.closes;
        fastest = body.fastestOrAny();
        slowStart = body.slowStart;
        for (int i = 0; i < data.length(); i++) learn(data.getJSONObject(i));
    }

    /** An emotion as emotions.json has it; another with this id is replaced (one being tuned, sent by the laptop). */
    void learn(JSONObject m) throws JSONException {
        Emotion e = new Emotion();
        e.id = m.getString("id");
        e.face = m.getString("face");
        e.motion = m.has("motion") ? m.getString("motion") : null;
        e.loop = m.optBoolean("loop");
        e.lights = m.optBoolean("lights");
        e.confetti = m.optBoolean("confetti");
        JSONArray keys = m.getJSONArray(closes && m.has("keys_in") ? "keys_in" : "keys");
        e.keys = new float[keys.length()][11];
        for (int k = 0; k < e.keys.length; k++) {
            JSONArray key = keys.getJSONArray(k);
            e.keys[k][0] = (float) key.getDouble(0);
            for (int part = 1; part < 4; part++)   // an arm that names no inward angle has 0 there
                for (int j = 0; j < key.getJSONArray(part).length(); j++) e.keys[k][part * 4 - 3 + j] = (float) key.getJSONArray(part).getDouble(j);
        }
        all.put(e.id, e);
    }

    void trying(boolean trying) { this.trying = trying; }

    /** No motor moves; faces and lights still show. */
    void still(boolean still) {
        if (this.still && !still)   // stopped halfway or moved by hand meanwhile: go on from where the arms really are
            for (int j = 0; j < 8; j++) {
                float at = motors[j] > 0 ? limbs.at(motors[j]) : Float.NaN;
                if (!Float.isNaN(at)) from[j] = to[j] = at;
            }
        this.still = still;
        if (still) limbs.motionStop();
    }

    /** The arms go to rest now and stay there; faces, lights and the neck go on (host/moments.py says when). */
    void armsDown(boolean down) {
        if (down == armsDown) return;
        armsDown = down;
        if (!down) return;
        finish();
        under();
    }

    /** The emotion to show the face of, or null. */
    Emotion now() { return once != null ? once : base; }

    boolean playing() { return once != null; }

    boolean playing(String id) { return once != null && once.id.equals(id); }

    /** Whether the neck belongs to an emotion now, so the laptop's own turns wait. */
    boolean hasNeck() { return once != null && onceNeck && !still; }

    /** What goes on underneath, until null. It never moves the neck: the laptop follows the patient's face with it. */
    void base(String id) {
        Emotion next = id == null ? null : all.get(id);
        if (next == base) return;
        base = next;
        if (once == null) under();
    }

    /**
     * One emotion over everything else; `ended` runs when it is over or replaced.
     * @param held the arm somebody holds (1 left, 2 right): it gets no command, and a one-armed emotion uses the other
     */
    void play(String id, boolean neck, int held, Runnable ended) {
        Emotion next = all.get(id);
        if (next == null) { ended.run(); return; }
        finish();
        once = next;
        onceNeck = neck;
        this.held = held;
        mirrored = held == 2;
        done = ended;
        if (next.lights) flash(0);
        if (trying && !still) limbs.trace(id, Math.round(next.keys[next.keys.length - 1][0] * 1000) + 300);
        if (next.motion != null && !still && !armsDown && held == 0) limbs.motion(next.motion);
        leg(1, 1);
    }

    /** The one playing ends now (a long pat let go, a stop). */
    void stop() {
        if (once == null) return;
        finish();
        under();
    }

    /** Everything to rest, for the end of the app or of the link. */
    void rest() {
        base = null;
        finish();
        under();
    }

    private void finish() {
        main.removeCallbacksAndMessages(null);
        if (once == null) return;
        if (once.lights) limbs.lightsOff();
        boolean neck = onceNeck;
        once = null;
        held = 0;
        mirrored = false;
        if (neck && !still) limbs.neckBack();
        Runnable ended = done;
        done = () -> { };
        ended.run();
    }

    private void under() {
        main.removeCallbacksAndMessages(null);
        if (base != null) leg(0, HOME_SECONDS);
        else go(new float[10], HOME_SECONDS, false);
    }

    /** Toward key `k` of what plays now, in its own time, or `least` seconds when it starts from elsewhere. */
    private void leg(int k, float least) {
        Emotion e = now();
        float[] key = e.keys[k];
        float seconds = k == 0 ? least : key[0] - e.keys[k - 1][0];
        float[] pose = new float[10];
        int left = mirrored ? 5 : 1, right = mirrored ? 1 : 5;
        for (int j = 0; j < 4 && !armsDown; j++) {
            pose[j] = key[left + j];
            pose[4 + j] = key[right + j];
        }
        pose[8] = mirrored ? -key[9] : key[9];
        pose[9] = key[10];
        long wait = go(pose, seconds, e == once && onceNeck);
        main.postDelayed(() -> {
            if (k + 1 < e.keys.length) leg(k + 1, 1);
            else if (e == once && !e.loop) { finish(); under(); }
            else leg(Math.min(1, e.keys.length - 1), 1);
        }, wait);
    }

    /** One command a motor; the milliseconds it takes. From far away it takes longer, never faster. */
    private long go(float[] pose, float seconds, boolean neck) {
        long now = SystemClock.uptimeMillis();
        float gone = legEnd <= legStart ? 1 : Math.min(1, (now - legStart) / (float) (legEnd - legStart));
        for (int j = 0; j < 10; j++) from[j] += (to[j] - from[j]) * gone;
        float far = 0;
        for (int j = 0; j < 8; j++) if (motors[j] > 0 && !isHeld(j)) far = Math.max(far, Math.abs(pose[j] - from[j]));
        float time = Math.max(seconds, far / fastest);
        for (int j = 0; j < 8; j++) {
            if (motors[j] == 0 || isHeld(j)) { to[j] = from[j]; continue; }
            float way = Math.abs(pose[j] - from[j]);
            to[j] = pose[j];
            if (way > .5f && !still) limbs.motor(motors[j], pose[j], Math.min(fastest, Math.max(SLOWEST, way / Math.max(time - slowStart, time * .6f))));
        }
        if (neck && !still) {
            float way = Math.max(Math.abs(pose[8] - from[8]), Math.abs(pose[9] - from[9]));
            if (way > .5f) limbs.neck(pose[8], pose[9], Math.max(SLOWEST, way / time));
            to[8] = pose[8];
            to[9] = pose[9];
        } else to[8] = from[8] = to[9] = from[9] = 0;
        legStart = now;
        legEnd = now + Math.round(time * 1000);
        return legEnd - legStart;
    }

    private boolean isHeld(int joint) { return held == 1 && joint < 4 || held == 2 && joint >= 4; }

    private void flash(int n) {
        if (once == null || !once.lights) return;
        limbs.light(LAMPS[n % LAMPS.length]);
        main.postDelayed(() -> flash(n + 1), 160);
    }
}
