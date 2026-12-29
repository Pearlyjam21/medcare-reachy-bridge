package tw.medcare.kebbi;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.os.SystemClock;
import android.text.Layout;
import android.text.StaticLayout;
import android.text.TextPaint;
import android.view.View;
import org.json.JSONException;
import org.json.JSONObject;

/** The screen: 小慈's face, confetti when a dose is eaten, and under it, for older eyes, one line that says what she is
 *  doing, or the subtitles: the words she heard and the last two lines of what she says. */
final class FaceView extends View {
    private static final float ROOM = .25f;   // the part of the screen the subtitles take: her face moves up for them
    private static final int HEARD = 0xff8cd4fc;   // the words she heard, in another colour than hers
    private static final int[] PAPER = {0xfffbd85b, 0xfffb938b, 0xff8cd4fc, 0xffa99fdb, 0xffbef8ce};

    private final TextPaint text = new TextPaint(Paint.ANTI_ALIAS_FLAG);
    private final Paint paper = new Paint();
    private final Face face;
    private final float[] heard;   // the profile's lips_late_frames: the sound waits about 0.2 s inside Android before it is heard
    private Voice voice;
    private Mover mover;
    private boolean awake, linked;
    private String mode = "", mood = "", caption = "", flash = "", hers = "", yours = "";
    private long flashUntil, last, hersFrom;
    private float room;           // 0 to 1: how far the subtitles' room is open
    private float[] eyes;         // where the laptop sees the face she looks at (right and down, -1 to 1); null: nobody
    private float gazeX, gazeY;   // where her eyes are now, on their way there
    private int frame;

    FaceView(Context context, JSONObject faces, Profile body) throws JSONException {
        super(context);
        face = new Face(faces);
        heard = new float[body.lipsLate];
        text.setColor(Color.WHITE);
        text.setTextAlign(Paint.Align.CENTER);
        text.setShadowLayer(6, 0, 2, Color.BLACK);
    }

    void use(Voice voice, Mover mover) {
        this.voice = voice;
        this.mover = mover;
        invalidate();
    }

    void linked(boolean linked) {
        this.linked = linked;
        eyes = null;   // the laptop says it again once it is back
        invalidate();
    }

    void eyes(float[] at) { eyes = at; invalidate(); }

    void look(boolean awake, String mode, String mood, String caption) {
        this.awake = awake;
        this.mode = mode;
        this.mood = mood;
        this.caption = caption;
        invalidate();
    }

    /** The subtitles; both empty: none. */
    void words(String hers, String yours) {
        if (this.hers.isEmpty() || !hers.startsWith(this.hers)) hersFrom = SystemClock.uptimeMillis();   // another line of hers
        this.hers = hers;
        this.yours = yours;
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
        float level = voice == null ? 0 : voice.level, said = heard[frame % heard.length];
        heard[frame++ % heard.length] = level;

        face.look(wanted(now, emotion));
        float toX = .25f * (float) (Math.sin(t * .5) * Math.sin(t * .23)), toY = 0;   // nobody: about the middle
        if ("think".equals(mode)) { toX = .35f; toY = -.6f; }
        else if (eyes != null) { toX = eyes[0]; toY = eyes[1]; }
        gazeX += (toX - gazeX) * Face.ease(seconds, 6);
        gazeY += (toY - gazeY) * Face.ease(seconds, 6);
        face.gaze(gazeX, gazeY);
        face.step(seconds, t, said > .02f ? said : -1);
        boolean subtitles = linked && !(hers.isEmpty() && yours.isEmpty());
        room += ((subtitles ? 1 : 0) - room) * Face.ease(seconds, 6);
        face.draw(canvas, w, Math.round(h * (1 - ROOM * room)), t);
        if (emotion != null && emotion.confetti) confetti(canvas, w, h, t);

        if (subtitles) subtitles(canvas, w, h, now);
        else line(canvas, linked ? caption : "找不到電腦，請確認電腦上的 MedCare 已開啟", w, h * .075f, h * .955f);
        postInvalidateDelayed(linked && (awake || subtitles || emotion != null || now < flashUntil) ? 25 : 120);
    }

    /** One line in the middle, smaller when it is too long for the screen. */
    private void line(Canvas canvas, String words, int w, float size, float y) {
        text.setTextSize(size);
        text.setTextSize(Math.min(size, size * w * .94f / Math.max(1, text.measureText(words))));
        canvas.drawText(words, w / 2f, y, text);
    }

    private void subtitles(Canvas canvas, int w, int h, long now) {
        if (!yours.isEmpty()) {
            text.setColor(HEARD);
            text.setTextSize(h * .055f);
            // the end of a long sentence is what she heard last
            line(canvas, "您：" + android.text.TextUtils.ellipsize(yours, text, w * .8f, android.text.TextUtils.TruncateAt.START),
                    w, h * .055f, h * .785f);
            text.setColor(Color.WHITE);
        }
        if (hers.isEmpty()) return;
        // The text of a long answer comes before its sound: the first two lines at once, the rest as fast as she speaks.
        // shortcut: her usual pace, not the sound itself; when the lines run ahead of her voice, count the sound played
        int pace = hers.charAt(0) < 128 ? 15 : 5, first = hers.charAt(0) < 128 ? 80 : 40;
        String said = hers.substring(0, (int) Math.min(hers.length(), first + (now - hersFrom) * pace / 1000));
        text.setTextSize(h * .075f);
        StaticLayout lines = StaticLayout.Builder.obtain(said, 0, said.length(), text, (int) (w * .94f))
                .setAlignment(Layout.Alignment.ALIGN_NORMAL).setIncludePad(false).build();
        int from = Math.max(0, lines.getLineCount() - 2);
        for (int i = from; i < lines.getLineCount(); i++)
            canvas.drawText(said.substring(lines.getLineStart(i), lines.getLineEnd(i)).trim(), w / 2f, h * (.885f + .085f * (i - from)), text);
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
