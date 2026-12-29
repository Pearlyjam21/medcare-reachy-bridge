package tw.medcare.kebbi;

import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RadialGradient;
import android.graphics.Shader;
import java.util.HashMap;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * 小慈's face, from faces.json (design/faces.py, traced from the user's picture). design/face.js draws the same numbers
 * in the preview page: a change in one drawing belongs in the other. Shapes of one kind flow into each other, which is
 * how she blinks, talks and changes her mood.
 */
final class Face {
    private static final int LASH = 0xff030c12, TEAL = 0xff0a6984;

    private static final class Eye {
        float[] lid, gap;
        float iris, laugh;
    }

    private final float width, height, eyeX, eyeY, mouthY;
    private final Map<String, Eye> eyes = new HashMap<>();
    private final Map<String, float[]> brows = new HashMap<>(), mouths = new HashMap<>();
    private final Map<String, Float> pens = new HashMap<>();
    private final Map<String, Integer> colors = new HashMap<>();
    private final float[] lash, shine, crease;
    private final JSONObject faces;

    private final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG), pen = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path path = new Path();
    private float alpha = 1;

    // what is shown now, always on its way to `want`
    private JSONObject want;
    private String name = "";
    private final Eye[] eye = {new Eye(), new Eye()};
    private final float[][] brow = new float[2][];
    private float[] mouth;
    private float line, blush, mark, gazeX, gazeY;
    private String sign = "";

    Face(JSONObject data) throws JSONException {
        width = (float) data.getDouble("w");
        height = (float) data.getDouble("h");
        eyeX = (float) data.getDouble("eyeX");
        eyeY = (float) data.getDouble("eyeY");
        mouthY = (float) data.getDouble("mouthY");
        for (String key : keys(data.getJSONObject("eyes"))) {
            JSONObject from = data.getJSONObject("eyes").getJSONObject(key);
            Eye e = new Eye();
            e.lid = numbers(from.getJSONArray("lid"));
            e.gap = numbers(from.getJSONArray("gap"));
            e.iris = (float) from.getDouble("iris");
            eyes.put(key, e);
        }
        for (String key : keys(data.getJSONObject("brows"))) brows.put(key, numbers(data.getJSONObject("brows").getJSONArray(key)));
        for (String key : keys(data.getJSONObject("mouths"))) {
            JSONObject from = data.getJSONObject("mouths").getJSONObject(key);
            mouths.put(key, numbers(from.getJSONArray("d")));
            pens.put(key, (float) from.getDouble("line"));
        }
        for (String key : keys(data.getJSONObject("colors"))) colors.put(key, Color.parseColor(data.getJSONObject("colors").getString(key)));
        lash = numbers(data.getJSONObject("laugh").getJSONArray("lash"));
        shine = numbers(data.getJSONObject("laugh").getJSONArray("shine"));
        crease = numbers(data.getJSONObject("laugh").getJSONArray("crease"));
        faces = data.getJSONObject("faces");
        pen.setStyle(Paint.Style.STROKE);
        pen.setStrokeCap(Paint.Cap.ROUND);
        pen.setStrokeJoin(Paint.Join.ROUND);
        look("dreamy");
        step(9, 1, -1);
    }

    boolean has(String face) { return faces.has(face); }

    void look(String face) {
        if (face.equals(name) || !faces.has(face)) return;
        name = face;
        want = faces.optJSONObject(face);
    }

    /** Where the irises are: right and down on the screen, -1 to 1. */
    void gaze(float x, float y) { gazeX = x; gazeY = y; }

    /** `seconds` since the last step, `t` the running clock, `talk` how loud she speaks (0 to 1), below 0 when silent. */
    void step(float seconds, float t, float talk) {
        float k = ease(seconds, 17), quick = ease(seconds, 45);
        boolean blink = t % 4.3f < .15f || (t % 9.7f > 9.1f && t % 9.7f < 9.24f);
        for (int s = 0; s < 2; s++) {
            String kind = want.optJSONArray("eyes").optString(s);
            boolean laughing = kind.equals("laugh");
            Eye to = eyes.get(laughing || blink ? "shut" : kind), e = eye[s];
            e.lid = mix(e.lid, to.lid, blink ? quick : k);
            e.gap = mix(e.gap, to.gap, blink ? quick : k);
            e.iris += (to.iris - e.iris) * k;
            e.laugh += ((laughing ? 1 : 0) - e.laugh) * ease(seconds, 22);
            brow[s] = mix(brow[s], brows.get(want.optJSONArray("brows").optString(s)), k);
        }
        String lips = want.optString("mouth");
        if (talk >= 0) mouth = mix(mouth, mix(mouths.get("smile"), mouths.get("open"), talk * .8f), ease(seconds, 40));
        else mouth = mix(mouth, mouths.get(lips), k);
        line += (pens.get(lips) - line) * k;
        blush += ((float) want.optDouble("blush") - blush) * k;
        String next = want.isNull("mark") ? "" : want.optString("mark");
        if (!sign.equals(next)) {
            mark -= seconds * 7;
            if (mark <= 0) { mark = 0; sign = next; }
        } else if (!sign.isEmpty()) mark = Math.min(1, mark + seconds * 6);
    }

    void draw(Canvas g, int w, int h, float t) {
        float scale = Math.min(w / width, h / height), middle = width / 2;
        g.drawColor(Color.BLACK);
        g.save();
        g.translate((w - width * scale) / 2, (h - height * scale) / 2);
        g.scale(scale, scale);
        for (int s = 0; s < 2; s++) {
            int m = s == 0 ? 1 : -1;
            cheek(g, middle - m * 362);
            g.save();
            g.translate(middle - m * eyeX, eyeY + 1.5f * (float) Math.sin(t * 1.7));
            g.scale(m, 1);
            eye(g, eye[s], m);
            shape(g, brow[s], down(-300, -100, new int[] {color("browLight"), color("brow"), color("brow")}, 0, .35f, 1));
            trace(brow[s], 14);
            stroke(g, 4, null, color("browLight"));
            g.restore();
        }
        lips(g);
        if (name.equals("disgusted")) {
            path.reset();
            path.addArc(662, 342, 738, 418, -43, 86);
            path.addArc(812, 342, 888, 418, 137, 86);
            stroke(g, 9, null, color("brow"));
        }
        if (mark > 0 && !sign.isEmpty()) sign(g, t);
        g.restore();
    }

    private void cheek(Canvas g, float x) {
        float y = 640, r = 125, a = Math.min(.7f, .42f * blush);
        fill.setShader(new RadialGradient(x, y, r, new int[] {red(a), red(a * .62f), red(a * .14f), red(0)},
                new float[] {0, .35f, .7f, 1}, Shader.TileMode.CLAMP));
        g.drawRect(x - r, y - r, x + r, y + r, fill);
        path.reset();
        for (int d : new int[] {-42, 12}) {
            path.moveTo(x + d, y + 3);
            path.lineTo(x + d + 31, y - 31);
        }
        stroke(g, 11, null, color("blushLine"));
    }

    private static int red(float a) { return Color.argb(Math.round(255 * a), 210, 74, 68); }

    private void eye(Canvas g, Eye e, int m) {
        if (e.laugh < .98f) {
            alpha = 1 - e.laugh;
            float[] gap = e.gap, lid = e.lid;
            g.save();
            trace(gap, gap.length);
            path.close();
            g.clipPath(path);
            fill.setShader(down(-95, 40, new int[] {0xff9aa0ac, 0xffeef0f4, 0xffffffff}, 0, .45f, 1));
            rect(g, -260, -160, 140, 130);
            float r = e.iris;
            g.translate(gazeX * 38 * m, gazeY * 22);
            circle(g, 0, 0, r, down(-r, r, new int[] {0xff02080d, 0xff04202c, 0xff0a5d76, TEAL, 0xff4a80ad, 0xff9b93d4,
                    0xffa99fdb, 0xffb5a9e4}, 0, .2f, .4f, .53f, .62f, .7f, .85f, 1));
            path.reset();
            path.addCircle(0, 0, r, Path.Direction.CW);
            stroke(g, 4, null, 0x8c063242);
            circle(g, 2, -3, r * .45f, down(-r * .45f, r * .45f, new int[] {0xff00060a, 0xff001019, 0xff0a6f86}, 0, .55f, 1));
            g.save();
            g.scale(m, 1);
            g.rotate(-11.5f, 0, Math.max(-r * .5f, gap[7] + 30));
            fill.setShader(null);
            fill.setColor(Color.WHITE);
            fill.setAlpha(Math.round(255 * alpha));
            float y = Math.max(-r * .5f, gap[7] + 30);
            g.drawOval(-r * .27f, y - r * .23f, r * .27f, y + r * .23f, fill);
            g.restore();
            g.restore();

            trace(lid, lid.length);   // the lashes: along the lid, back along the top of the opening
            path.lineTo(gap[12], gap[13]);
            path.cubicTo(gap[10], gap[11], gap[8], gap[9], gap[6], gap[7]);
            path.cubicTo(gap[4], gap[5], gap[2], gap[3], gap[0], gap[1]);
            path.close();
            float top = Math.min(lid[7], lid[1]);
            fill(g, down(top, top + 78, new int[] {0xff3d7d94, 0xff1b4252, LASH, 0xff010508}, 0, .3f, .62f, 1));
            int n = gap.length;
            float bx = .3f * gap[n - 8] + .7f * gap[n - 4] - 14, by = .3f * gap[n - 7] + .7f * gap[n - 3] + 8;
            path.reset();
            path.moveTo(lid[0], lid[1]);
            path.quadTo(lid[0] + 42, (lid[1] + by) / 2 + 14, bx, by);
            path.quadTo(gap[0] + 6, (gap[1] + by) / 2 + 6, gap[0], gap[1]);
            path.close();
            fill(g, across(lid[0], gap[0] + 10, new int[] {0xff7fb2da, 0xff2a5d73, LASH}, 0, .45f, 1));
            trace(lid, lid.length);
            stroke(g, 7, across(lid[0], lid[12], new int[] {0xff6fa6d6, 0xffffffff, 0xff8fbbe0, 0xff3f7f9a}, 0, .5f, .8f, 1), 0);
            alpha = 1;
        }
        if (e.laugh > .02f) {
            alpha = e.laugh;
            g.save();
            g.translate(0, (1 - e.laugh) * 40);
            shape(g, crease, down(-50, 40, new int[] {0xff5b9db5, 0xff1b4554}, 0, 1));
            shape(g, lash, down(-29, 80, new int[] {0xff2f6b80, 0xff2b6579, 0xff0b212b, 0xff123643, 0xff4b8ca6}, 0, .4f, .62f, .8f, 1));
            shape(g, shine, across(-165, 105, new int[] {0xffa9b9dd, 0xffe2e3f5, 0xffffffff, 0xffd9d7f0, 0xff6f9fb6}, 0, .25f, .5f, .78f, 1));
            path.reset();
            path.moveTo(-124, 50);
            path.cubicTo(-80, 28, -50, 22, -24, 22);
            path.cubicTo(10, 22, 40, 30, 60, 38);
            stroke(g, 4, null, 0xff7fa9c9);
            g.restore();
            alpha = 1;
        }
    }

    private void lips(Canvas g) {
        float top = Float.MAX_VALUE, low = -Float.MAX_VALUE;
        for (int i = 1; i < mouth.length; i += 2) {
            top = Math.min(top, mouth[i]);
            low = Math.max(low, mouth[i]);
        }
        boolean open = low - top > 52;
        int tone = color(open ? "mouth" : "line");
        g.save();
        g.translate(width / 2 + 4, mouthY);
        trace(mouth, mouth.length);
        path.close();
        stroke(g, line, null, tone);
        fill.setShader(null);
        fill.setColor(tone);
        g.drawPath(path, fill);
        if (open) {
            g.clipPath(path);
            fill.setColor(color("tongue"));
            float y = low + line * .3f, ry = (low - top) * .52f;
            g.drawOval(-78, y - ry, 78, y + ry, fill);
        }
        g.restore();
    }

    private void sign(Canvas g, float t) {
        float pop = mark + .12f * (float) Math.sin(mark * Math.PI) + (mark >= 1 ? .05f * (float) Math.sin(t * 6) : 0);
        int tone = color(sign);
        alpha = Math.min(1, mark);
        g.save();
        path.reset();
        switch (sign) {
            case "rays":
                at(g, 1200, 140, pop);
                wedge(-28, -65, 10, -47, -45, 26, -58, 20);
                wedge(65, -15, 90, 20, -3, 65, -15, 55);
                wedge(102, 76, 103, 121, 18, 111, 16, 102);
                solid(g, tone);
                stroke(g, 12, null, tone);
                break;
            case "sweat":
                at(g, 1180, 180 + (t * 60 % 26) * .5f, pop);
                drop(-2, -36, 29, 2.22f);
                drop(50, 37, 26, 2.76f);
                solid(g, tone);
                break;
            case "anger":
                at(g, 1172, 184, pop);
                g.rotate(6.9f);
                path.moveTo(16, -76);
                path.lineTo(19, -42);
                path.quadTo(23, -23, 42, -20);
                path.lineTo(76, -17);
                for (int i = 0; i < 4; i++) {
                    g.rotate(90);
                    stroke(g, 21, null, tone);
                }
                break;
            case "stink":
                at(g, 1245, 128, pop);
                for (int x : new int[] {-42, 46}) {
                    float u = 5 * (float) Math.sin(t * 4 + x), y = x * .2f;
                    path.moveTo(x + 12, -60 + y);
                    path.cubicTo(x - 34 + u, -40 + y, x - 28, -14 + y, x - 2, -2 + y);
                    path.cubicTo(x + 28, 10 + y, x + 30 - u, 40 + y, x - 10, 60 + y);
                }
                stroke(g, 21, null, tone);
                break;
            case "heart":
                at(g, 1200, 160, pop);
                path.moveTo(0, 52);
                path.cubicTo(-92, -8, -50, -72, 0, -28);
                path.cubicTo(50, -72, 92, -8, 0, 52);
                solid(g, tone);
                break;
            default:
        }
        g.restore();
        alpha = 1;
    }

    private static void at(Canvas g, float x, float y, float size) {
        g.translate(x, y);
        g.scale(size, size);
    }

    private void wedge(float... p) {
        path.moveTo(p[0], p[1]);
        for (int i = 2; i < p.length; i += 2) path.lineTo(p[i], p[i + 1]);
        path.close();
    }

    private void drop(float x, float y, float r, float a) {
        path.addArc(x - r, y - r, x + r, y + r, (float) Math.toDegrees(a + .95), (float) Math.toDegrees(2 * Math.PI - 1.9));
        path.lineTo(x + (float) Math.cos(a) * r * 2.7f, y + (float) Math.sin(a) * r * 2.7f);
        path.close();
    }

    // ── small tools ──
    private int color(String key) { return colors.get(key); }

    private void trace(float[] d, int length) {
        path.reset();
        path.moveTo(d[0], d[1]);
        for (int i = 2; i + 5 < length; i += 6) path.cubicTo(d[i], d[i + 1], d[i + 2], d[i + 3], d[i + 4], d[i + 5]);
    }

    private void shape(Canvas g, float[] d, Shader shader) {
        trace(d, d.length);
        path.close();
        fill(g, shader);
    }

    private void fill(Canvas g, Shader shader) {
        fill.setColor(Color.BLACK);
        fill.setShader(shader);
        fill.setAlpha(Math.round(255 * alpha));
        g.drawPath(path, fill);
    }

    private void solid(Canvas g, int tone) {
        fill.setShader(null);
        fill.setColor(tone);
        fill.setAlpha(Math.round(Color.alpha(tone) * alpha));
        g.drawPath(path, fill);
    }

    private void stroke(Canvas g, float size, Shader shader, int tone) {
        pen.setStrokeWidth(size);
        pen.setColor(shader == null ? tone : Color.BLACK);
        pen.setShader(shader);
        pen.setAlpha(Math.round((shader == null ? Color.alpha(tone) : 255) * alpha));
        g.drawPath(path, pen);
    }

    private void circle(Canvas g, float x, float y, float r, Shader shader) {
        fill.setColor(Color.BLACK);
        fill.setShader(shader);
        fill.setAlpha(Math.round(255 * alpha));
        g.drawCircle(x, y, r, fill);
    }

    private void rect(Canvas g, float l, float t, float r, float b) {
        fill.setAlpha(Math.round(255 * alpha));
        g.drawRect(l, t, r, b, fill);
    }

    private static Shader down(float from, float to, int[] tones, float... stops) {
        return new LinearGradient(0, from, 0, to, tones, stops, Shader.TileMode.CLAMP);
    }

    private static Shader across(float from, float to, int[] tones, float... stops) {
        return new LinearGradient(from, 0, to, 0, tones, stops, Shader.TileMode.CLAMP);
    }

    static float ease(float seconds, float speed) { return 1 - (float) Math.exp(-seconds * speed); }

    private static float[] mix(float[] a, float[] b, float k) {
        if (a == null) return b.clone();
        float[] out = new float[b.length];
        for (int i = 0; i < b.length; i++) out[i] = a[i] + (b[i] - a[i]) * k;
        return out;
    }

    private static float[] numbers(JSONArray from) throws JSONException {
        float[] out = new float[from.length()];
        for (int i = 0; i < out.length; i++) out[i] = (float) from.getDouble(i);
        return out;
    }

    private static Iterable<String> keys(JSONObject from) { return from::keys; }
}
