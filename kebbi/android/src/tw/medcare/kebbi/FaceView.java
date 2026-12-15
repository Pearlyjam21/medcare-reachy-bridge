package tw.medcare.kebbi;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.os.SystemClock;
import android.view.View;
import org.json.JSONException;
import org.json.JSONObject;

/** The screen: 小慈's face, confetti when a dose is eaten, and one line that says what she is doing, for older eyes. */
final class FaceView extends View {
    private static final int[] PAPER = {0xfffbd85b, 0xfffb938b, 0xff8cd4fc, 0xffa99fdb, 0xffbef8ce};
    private static final int LIPS_LATE = 5;   // frames: the sound waits about 0.2 s inside Android before it is heard

    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG), paper = new Paint();
    private final Face face;
    private final float[] heard = new float[LIPS_LATE];
    private Voice voice;
    private Mover mover;
    private boolean awake, linked;
    private String mode = "", mood = "", caption = "", flash = "";
    private long flashUntil, last;
    private int frame;

    FaceView(Context context, JSONObject faces) throws JSONException {
        super(context);
        face = new Face(faces);
        text.setColor(Color.WHITE);
        text.setTextAlign(Paint.Align.CENTER);
        text.setShadowLayer(6, 0, 2, Color.BLACK);
    }

    void use(Voice voice, Mover mover) {
        this.voice = voice;
        this.mover = mover;
        invalidate();
    }

    void linked(boolean linked) { this.linked = linked; invalidate(); }

    void look(boolean awake, String mode, String mood, String caption) {
        this.awake = awake;
        this.mode = mode;
        this.mood = mood;
        this.caption = caption;
        invalidate();
    }

    /** Only a look for a moment, no movement. */
    void flash(String name, long ms) {
        if (!face.has(name)) return;
        flash = name;
        flashUntil = SystemClock.uptimeMillis() + ms;
        invalidate();
    }

    private String wanted(long now, Mover.Emotion emotion) {
        if (!linked) return "dreamy";
        if (now < flashUntil) return flash;
        if (emotion != null) return emotion.face;
        if (!awake) return "dreamy";
        return "concern".equals(mood) ? "sad" : "joy".equals(mood) ? "smiling" : "neutral";
    }

    @Override protected void onDraw(Canvas canvas) {
        long now = SystemClock.uptimeMillis();
        float t = now % 10_000_000 / 1000f, seconds = Math.min(.12f, (now - last) / 1000f);
        last = now;
        int w = getWidth(), h = getHeight();
        Mover.Emotion emotion = mover == null ? null : mover.now();
        float level = voice == null ? 0 : voice.level, said = heard[frame % LIPS_LATE];
        heard[frame++ % LIPS_LATE] = level;

        face.look(wanted(now, emotion));
        boolean thinking = "think".equals(mode);
        face.gaze(thinking ? .35f : .25f * (float) (Math.sin(t * .5) * Math.sin(t * .23)), thinking ? -.6f : 0);
        face.step(seconds, t, said > .02f ? said : -1);
        face.draw(canvas, w, h, t);
        if (emotion != null && emotion.confetti) confetti(canvas, w, h, t);

        String words = linked ? caption : "找不到電腦，請確認電腦上的 MedCare 已開啟";
        text.setTextSize(h * .075f);
        text.setTextSize(Math.min(h * .075f, text.getTextSize() * w * .94f / Math.max(1, text.measureText(words))));
        canvas.drawText(words, w / 2f, h * .955f, text);
        postInvalidateDelayed(linked && (awake || emotion != null || now < flashUntil) ? 25 : 120);
    }

    private void confetti(Canvas canvas, int w, int h, float t) {
        for (int i = 0; i < 46; i++) {
            canvas.save();
            canvas.translate(i * 211 % w + 26 * (float) Math.sin(t * 4 + i), (t * (300 + i % 4 * 90) + i * 97) % (h + 70) - 35);
            canvas.rotate((float) Math.toDegrees(t * 4 + i));
            paper.setColor(PAPER[i % PAPER.length]);
            canvas.drawRect(-9, -14, 9, 14, paper);
            canvas.restore();
        }
    }
}
