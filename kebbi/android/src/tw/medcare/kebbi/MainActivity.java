package tw.medcare.kebbi;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * The whole app. While it is on the screen Kebbi is 小慈's body: the laptop gets the camera and the microphone, and
 * sends what to say and show. Off the screen everything stops: no picture, no sound, no link.
 */
public final class MainActivity extends Activity implements Link.Events, Body.Touch {
    static final String TAG = "MedCareKebbi", VERSION = "0.13.0";
    private static final long TOUCH_GAP_MS = 700, LONGEST_PAT_MS = 20_000,
            WORDS_MS = 6000;   // the subtitles stay this long after the last of them, and after her last sound
    private static final String[] NEEDED = {Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO};

    private Profile profile;   // the robot's body: assets/device.json (build.ps1 -Device)
    private FaceView face;
    private Dashboard dashboard;
    private Button dashboardButton;
    private volatile Link link;   // the dashboard's pages ask for it on a thread of their own
    private Eye eye;
    private Ear ear;
    private Voice voice;
    private Body body;
    private Mover mover;
    private JSONArray emotions;
    private final Runnable wordsOver = this::wordsOver;
    private boolean started;    // since the app came to the front: whether somebody is logged in was looked up
    private boolean hearing, micLent;   // the laptop wants her microphone's sound; a page of the dashboard has it instead
    private boolean medicine;   // a dose is being given: a touch shows on her face and moves nothing
    private long touchedAt, wordsAt;
    private String caption = "", words = "";   // the status line, and the newest subtitle ("": none shown)

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        try {
            profile = new Profile(new JSONObject(asset("device.json")));
            face = new FaceView(this, new JSONObject(asset("faces.json")), profile);
            emotions = new JSONArray(asset("emotions.json"));
        } catch (JSONException | IOException broken) {
            throw new IllegalStateException(broken);   // the APK was built wrong: build.ps1 puts all three in
        }
        dashboard = new Dashboard(this, free -> { if (eye == null || link == null) free.run(); else eye.lend(free); },
                this::lendMicrophone, () -> link);
        dashboardButton = Dashboard.button(this, "今日用藥", () -> dashboard.open(setting("link.host"), setting("link.web")));
        FrameLayout screen = new FrameLayout(this);
        screen.addView(face);
        FrameLayout.LayoutParams corner = new FrameLayout.LayoutParams(170, 64, Gravity.TOP | Gravity.END);
        corner.setMargins(0, 20, 20, 0);
        screen.addView(dashboardButton, corner);
        screen.addView(dashboard);
        setContentView(screen);
    }

    @Override protected void onResume() {
        super.onResume();
        face.setSystemUiVisibility(View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_FULLSCREEN
                | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
        for (String permission : NEEDED) {
            if (checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(NEEDED, 1);   // its dialog pauses this screen; the answer resumes it
                return;
            }
        }
        dashboardButton.setVisibility(setting("link.host").isEmpty() ? View.GONE : View.VISIBLE);
        byte[] key = key();
        if (key == null) {
            face.linked(true);
            face.look(false, "", "", "請先用電腦上的 install-kebbi 設定");
            return;
        }
        voice = new Voice();
        link = new Link(key, setting("link.host"), profile.id, this);
        Link mine = link;
        eye = new Eye(this, mine::sendFrame, profile);
        ear = new Ear(mine::sendSound, profile);
        body = new Body(getApplicationContext(), this, profile);
        try {
            mover = new Mover(emotions, body, profile);
        } catch (JSONException broken) {
            throw new IllegalStateException(broken);
        }
        face.use(voice, mover);
        started = false;
        link.start();
    }

    @Override protected void onPause() {
        super.onPause();
        dashboard.shut();
        hearing = false;
        if (link == null) return;
        link.close();
        eye.release();
        ear.shut();
        face.use(null, null);
        mover.rest();
        voice.release();
        body.release();
        link = null;
        face.linked(false);
    }

    /** A file install-kebbi.ps1 wrote into this app's private folder, or "" without it. */
    private String setting(String name) {
        try {
            return new String(Files.readAllBytes(new File(getFilesDir(), name).toPath()), StandardCharsets.US_ASCII).trim();
        } catch (IOException e) {
            Log.w(TAG, "no " + name);
            return "";
        }
    }

    private byte[] key() {
        String hex = setting("link.key");
        if (!hex.matches("[0-9a-f]{64}")) return null;
        byte[] key = new byte[32];
        for (int i = 0; i < 32; i++) key[i] = (byte) Integer.parseInt(hex.substring(2 * i, 2 * i + 2), 16);
        return key;
    }

    // ── the laptop (the link's own threads) ──
    @Override public void onUp(String host) {
        Log.i(TAG, "linked to " + host);
        runOnUiThread(() -> {
            if (link == null) return;   // left the screen meanwhile
            face.linked(true);
            eye.open();
            if (!started && !setting("link.host").isEmpty()) dashboard.start(setting("link.host"), setting("link.web"));
            started = true;
        });
    }

    @Override public void onDown() {
        Log.i(TAG, "link lost");
        runOnUiThread(() -> {
            if (link == null) return;
            face.linked(false);
            eye.shut();
            hearing = false;
            listen();
            voice.clear();
            mover.rest();
        });
    }

    @Override public void onSound(byte[] pcm) { voice.say(pcm); }

    @Override public void onMessage(JSONObject message) {
        if ("clear".equals(message.optString("type"))) {
            voice.clear();   // here, not on the main thread: sound that comes next must not be cleared with it
            return;
        }
        runOnUiThread(() -> { if (link != null) obey(message); });
    }

    private void obey(JSONObject m) {
        switch (m.optString("type")) {
            case "look":
                face.look("awake".equals(m.optString("eyes")), word(m, "mode"), word(m, "mood"), word(m, "caption"));
                caption = word(m, "caption");
                if (words.isEmpty()) dashboard.say(caption);
                medicine = m.optBoolean("medicine");   // her face and nothing else while a dose is given
                dashboard.visit(m.optBoolean("visit"));
                mover.still(m.optBoolean("still"));
                mover.armsDown(m.optBoolean("arms_down"));
                if (medicine) dashboard.shut();
                dashboardButton.setVisibility(medicine || setting("link.host").isEmpty() ? View.GONE : View.VISIBLE);
                break;
            case "words":
                subtitles(m.optString("hers"), m.optString("yours"));
                break;
            case "page":
                if (!medicine) dashboard.go(setting("link.host"), setting("link.web"), m.optString("go"), m.optInt("account"));
                break;
            case "mic":
                hearing = m.optBoolean("on") && link.isUp();
                if (!hearing && micLent) dashboard.shut();   // a page that has it cannot be made to give it back
                listen();
                break;
            case "eyes":
                JSONArray at = m.optJSONArray("at");   // null: nobody to look at
                face.eyes(at == null ? null : new float[] {(float) at.optDouble(0, 0), (float) at.optDouble(1, 0)});
                break;
            case "neck":
                body.turn(m.optDouble("yaw", 0), m.optDouble("pitch", 0), m.optDouble("speed", 20), !mover.hasNeck());
                break;
            case "play":
                Link mine = link;
                String id = m.optString("id");
                mover.trying(m.optBoolean("trying"));
                try {
                    if (m.has("as")) mover.learn(m.getJSONObject("as"));   // one being tuned
                } catch (JSONException bad) {
                    Log.w(TAG, "not an emotion: " + bad);
                }
                mover.play(id, m.optBoolean("neck"), 0, () -> mine.sendJson("play_end", "id", id));
                break;
            case "base":
                mover.base(m.isNull("id") ? null : m.optString("id"));
                break;
            case "stop":
                mover.stop();
                break;
            case "camera_restart":
                eye.restart();
                break;
            case "flash":
                face.flash(m.optString("face"), Math.round(m.optDouble("seconds", 1) * 1000));
                break;
            default:
                Log.w(TAG, "unknown message " + m.optString("type"));
        }
    }

    /** Not while her microphone is switched off: then nothing here listens. */
    private boolean lendMicrophone(boolean lend) {
        micLent = lend && hearing;
        listen();
        return micLent;
    }

    private void listen() {
        if (link == null) return;
        if (hearing && !micLent) ear.open(); else ear.shut();
    }

    /** What she says and what she heard, until WORDS_MS of quiet; then the status line is back. */
    private void subtitles(String hers, String yours) {
        words = hers.isEmpty() ? yours : hers;
        wordsAt = android.os.SystemClock.uptimeMillis();
        face.words(hers, yours);
        dashboard.say(words.isEmpty() ? caption : words);
        face.removeCallbacks(wordsOver);
        if (!words.isEmpty()) face.postDelayed(wordsOver, WORDS_MS);
    }

    private void wordsOver() {
        long left = Math.max(wordsAt, voice == null ? 0 : voice.soundAt) + WORDS_MS - android.os.SystemClock.uptimeMillis();
        if (left > 0) face.postDelayed(wordsOver, left);
        else subtitles("", "");
    }

    // ── somebody touches her ──
    @Override public void tapped(int where) {
        tell(where, "tap");
        long now = android.os.SystemClock.uptimeMillis();
        if (link == null || now - touchedAt < TOUCH_GAP_MS) return;
        touchedAt = now;
        if (medicine) face.flash(where == HEAD || where == CHEST ? "smiling" : "shy", 1500);
        else if (where == HEAD) react("pat", 0);
        else if (where == CHEST) react("tummy", 0);
        else if (where == LEFT_HAND) react("hand", 1);
        else if (where == RIGHT_HAND) react("hand", 2);
        else react("cheek", 0);
    }

    /** A hand that stays on her head: she sways until it goes. */
    @Override public void held(int where) {
        if (where == HEAD && body.motionStop()) return;   // the way to stop her arms for somebody beside her
        if (where == HEAD && mover.playing("dance")) { mover.stop(); return; }
        tell(where, "hold");
        if (link == null || medicine || where != HEAD) return;
        react("melt", 0);
        face.postDelayed(() -> { if (mover.playing("melt")) mover.stop(); }, LONGEST_PAT_MS);
    }

    @Override public void released(int where) {
        if (link != null && where == HEAD && mover.playing("melt")) mover.stop();
    }

    /** At once, without asking the laptop; never over a movement of the visit or the chat. */
    private void react(String id, int held) {
        if (mover.playing() && !mover.playing("pat") && !mover.playing("melt")) return;
        mover.play(id, true, held, () -> { });
    }

    private void tell(int where, String kind) {
        Log.i(TAG, "touched " + where + " " + kind);
        if (link != null) link.sendJson("touch", "where", where, "kind", kind);
    }

    private String asset(String name) throws IOException {
        try (java.io.InputStream in = getAssets().open(name)) {
            java.io.ByteArrayOutputStream all = new java.io.ByteArrayOutputStream();
            byte[] block = new byte[8192];
            for (int got; (got = in.read(block)) >= 0; ) all.write(block, 0, got);
            return new String(all.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    private static String word(JSONObject m, String name) { return m.isNull(name) ? "" : m.optString(name); }
}
