package tw.medcare.kebbi;

import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.graphics.YuvImage;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Range;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.util.Collections;
import java.util.function.Consumer;

/** Kebbi's front camera as JPEGs of the profile's size (640x480), at most its fps a second (the server records a dose
 *  only from 12 on). There is one camera: a dashboard page may borrow it (lend), and it comes back when the page lets go.
 *  KEBBI 3: whether its 13 MP camera offers 640x480 YUV and how its sensor is turned (SENSOR_ORIENTATION) are measured
 *  first (tools/probe-kebbi3.ps1). If 640x480 is refused, start() must pick a larger 4:3 size and frame() scale it
 *  down; if the picture is turned, frame() must turn it. Neither is done here until it is known to be needed. */
final class Eye {
    private static final int QUALITY = 80;
    private static final long REOPEN_MS = 2000, LEND_MS = 10_000;

    private final CameraManager cameras;
    private final int WIDTH, HEIGHT, FPS;   // the profile's
    private final String id, autofocus;     // null: the front camera, else the first; the camera's own focus
    private final Consumer<byte[]> frames;
    private final HandlerThread thread = new HandlerThread("eye");
    private final Handler handler;
    private CameraDevice device;
    private ImageReader reader;
    private boolean wanted;
    private Runnable freed;         // lend(): what waits for the camera to be closed
    private boolean lent, taken;    // lent to a page, and the page has opened it
    private long nextAt;

    Eye(Context context, Consumer<byte[]> frames, Profile body) {
        cameras = context.getSystemService(CameraManager.class);
        WIDTH = body.width;
        HEIGHT = body.height;
        FPS = body.fps;
        id = body.cameraId;
        autofocus = body.autofocus;
        this.frames = frames;
        thread.start();
        handler = new Handler(thread.getLooper());
        cameras.registerAvailabilityCallback(back, handler);
    }

    private final CameraManager.AvailabilityCallback back = new CameraManager.AvailabilityCallback() {
        @Override public void onCameraUnavailable(String id) { if (lent) taken = true; }
        @Override public void onCameraAvailable(String id) { if (lent && taken) back(); }
    };

    /** Close the camera for somebody else in this app, then run `free` on the main thread. */
    void lend(Runnable free) {
        handler.post(() -> {
            lent = true;
            taken = false;
            freed = () -> new Handler(android.os.Looper.getMainLooper()).post(free);
            Log.i(MainActivity.TAG, "camera lent to the dashboard");
            if (device == null) lendNow(); else stop();   // else onClosed goes on
            handler.removeCallbacks(forgotten);
            handler.postDelayed(forgotten, LEND_MS);
        });
    }

    private void lendNow() {
        Runnable waiting = freed;
        freed = null;
        if (waiting != null) waiting.run();
    }

    private final Runnable forgotten = () -> { if (lent && !taken) back(); };   // asked for and never opened

    private void back() {
        lent = taken = false;
        Log.i(MainActivity.TAG, "camera back from the dashboard");
        if (wanted) start();
    }

    void open() { handler.post(() -> { wanted = true; start(); }); }

    void shut() { handler.post(() -> { wanted = false; stop(); }); }

    void restart() { handler.post(() -> { if (wanted) { stop(); start(); } }); }

    void release() {
        cameras.unregisterAvailabilityCallback(back);
        shut();
        thread.quitSafely();
    }

    private void later() {
        handler.postDelayed(() -> { if (wanted && device == null) start(); }, REOPEN_MS);
    }

    private void start() {
        if (lent || device != null || reader != null) return;
        try {
            String id = this.id;
            if (id == null) {
                id = cameras.getCameraIdList()[0];
                for (String each : cameras.getCameraIdList()) {
                    Integer facing = cameras.getCameraCharacteristics(each).get(CameraCharacteristics.LENS_FACING);
                    if (facing != null && facing == CameraCharacteristics.LENS_FACING_FRONT) { id = each; break; }
                }
            }
            Range<Integer> rate = rate(cameras.getCameraCharacteristics(id));
            reader = ImageReader.newInstance(WIDTH, HEIGHT, ImageFormat.YUV_420_888, 3);
            reader.setOnImageAvailableListener(this::frame, handler);
            cameras.openCamera(id, new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice opened) {
                    if (!wanted || reader == null) { opened.close(); return; }
                    device = opened;
                    stream(opened, rate);
                }
                @Override public void onDisconnected(CameraDevice lost) { lost(lost, "another app took the camera"); }
                @Override public void onError(CameraDevice lost, int code) { lost(lost, "camera error " + code); }
                @Override public void onClosed(CameraDevice closed) { lendNow(); }
            }, handler);
        } catch (CameraAccessException | SecurityException | ArrayIndexOutOfBoundsException e) {
            Log.w(MainActivity.TAG, "camera: " + e);
            stop();
            later();
        }
    }

    private void lost(CameraDevice which, String why) {
        Log.w(MainActivity.TAG, why);
        which.close();
        stop();
        if (wanted) later();
    }

    /** The steadiest rate range that still reaches FPS, so a dim room cannot pull the camera below it if it can help. */
    private Range<Integer> rate(CameraCharacteristics c) {
        Range<Integer> best = null;
        Range<Integer>[] all = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
        if (all != null) for (Range<Integer> r : all) {
            if (r.getUpper() < FPS) continue;
            if (best == null || Math.abs(r.getLower() - FPS) < Math.abs(best.getLower() - FPS)
                    || (r.getLower().equals(best.getLower()) && r.getUpper() < best.getUpper())) best = r;
        }
        Log.i(MainActivity.TAG, "camera rate " + best);
        return best;
    }

    private void stream(CameraDevice camera, Range<Integer> rate) {
        try {
            CaptureRequest.Builder request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            request.addTarget(reader.getSurface());
            if (rate != null) request.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, rate);
            if ("continuous-video".equals(autofocus))
                request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
            camera.createCaptureSession(Collections.singletonList(reader.getSurface()),
                    new CameraCaptureSession.StateCallback() {
                @Override public void onConfigured(CameraCaptureSession session) {
                    try {
                        session.setRepeatingRequest(request.build(), null, handler);
                    } catch (CameraAccessException | IllegalStateException e) {
                        Log.w(MainActivity.TAG, "camera stream: " + e);
                    }
                }
                @Override public void onConfigureFailed(CameraCaptureSession session) {
                    lost(camera, "the camera refused " + WIDTH + "x" + HEIGHT);
                }
            }, handler);
        } catch (CameraAccessException | IllegalStateException e) {
            lost(camera, "camera session: " + e);
        }
    }

    private void stop() {
        if (device != null) device.close();
        if (reader != null) reader.close();
        device = null;
        reader = null;
    }

    private void frame(ImageReader from) {
        try (Image image = from.acquireLatestImage()) {
            if (image == null) return;
            long now = android.os.SystemClock.elapsedRealtime();
            if (now < nextAt) return;
            // On a schedule, not "FPS after the last one": a 30 fps camera then gives every second frame exactly.
            nextAt = Math.max(nextAt + 1000 / FPS, now - 1000 / FPS / 2);
            ByteArrayOutputStream jpeg = new ByteArrayOutputStream(60_000);
            new YuvImage(nv21(image), ImageFormat.NV21, WIDTH, HEIGHT, null)
                    .compressToJpeg(new Rect(0, 0, WIDTH, HEIGHT), QUALITY, jpeg);
            frames.accept(jpeg.toByteArray());
        } catch (IllegalStateException closing) {
            // the reader was closed while this frame was on its way
        }
    }

    private byte[] nv21(Image image) {
        byte[] out = new byte[WIDTH * HEIGHT * 3 / 2];
        Image.Plane[] planes = image.getPlanes();
        ByteBuffer y = planes[0].getBuffer();
        for (int row = 0; row < HEIGHT; row++) {
            y.position(row * planes[0].getRowStride());
            y.get(out, row * WIDTH, WIDTH);
        }
        ByteBuffer u = planes[1].getBuffer(), v = planes[2].getBuffer();
        int row = planes[1].getRowStride(), step = planes[1].getPixelStride(), at = WIDTH * HEIGHT;
        byte[] us = new byte[Math.min(row, (WIDTH / 2 - 1) * step + 1)], vs = new byte[us.length];
        for (int line = 0; line < HEIGHT / 2; line++) {
            u.position(line * row);
            u.get(us);
            v.position(line * planes[2].getRowStride());
            v.get(vs);
            for (int i = 0; i < WIDTH / 2; i++) {
                out[at++] = vs[i * step];
                out[at++] = us[i * step];
            }
        }
        return out;
    }
}
