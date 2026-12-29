package tw.medcare.kebbi;

import android.util.Log;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.SecureRandom;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import javax.crypto.Cipher;
import javax.crypto.Mac;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.SecretKeySpec;
import org.json.JSONObject;

/**
 * The encrypted link to the laptop. host/link.py is the other end and describes the messages. It dials until it is
 * closed: over the USB cable first (adb reverse), then the laptop's Tailscale address, which stays the same on any Wi-Fi.
 */
final class Link {
    static final int PORT = 8765;
    private static final String USB = "127.0.0.1";
    private static final int CONNECT_MS = 2000, HELLO_MS = 5000, PING_MS = 2000, RETRY_MS = 1000;
    private static final int SILENCE_MS = 6000;   // the laptop answers every ping: this long without a word, the link is dead
    private static final int MAX_MESSAGE = 2_000_000;

    /** All calls come on the link's own threads. */
    interface Events {
        void onUp(String host);
        void onDown();
        void onSound(byte[] pcm);
        void onMessage(JSONObject message);
    }

    private static final class Message {
        final char kind;
        final byte[] body;
        Message(char kind, byte[] body) { this.kind = kind; this.body = body; }
    }

    private final byte[] key;
    private final Events events;
    private final ArrayBlockingQueue<Message> out = new ArrayBlockingQueue<>(100);   // sound and JSON, 2 s of it
    private final AtomicReference<byte[]> frame = new AtomicReference<>();           // only the newest picture waits
    private volatile boolean closed, up;
    private volatile Socket socket;
    private final String tailscale;   // empty until install-kebbi.ps1 knows it
    private final String device;      // the profile the APK was built with: the laptop checks it is its own

    Link(byte[] key, String tailscale, String device, Events events) {
        this.key = key;
        this.tailscale = tailscale;
        this.device = device;
        this.events = events;
    }

    void start() {
        new Thread(this::dial, "link-dial").start();
    }

    void close() {
        closed = true;
        quietly(socket);
    }

    boolean isUp() { return up; }

    void sendSound(byte[] pcm) {
        if (!up || out.offer(new Message('M', pcm))) return;
        for (Message old : out) {   // the laptop is behind: the oldest sound goes, never a message
            if (old.kind == 'M' && out.remove(old)) break;
        }
        out.offer(new Message('M', pcm));
    }

    void sendFrame(byte[] jpeg) { if (up) frame.set(jpeg); }

    /** A message of `type` with pairs of a name and its value; false when it cannot go out. */
    boolean sendJson(String type, Object... pairs) {
        if (!up) return false;
        try {
            JSONObject message = new JSONObject().put("type", type);
            for (int i = 0; i < pairs.length; i += 2) message.put((String) pairs[i], pairs[i + 1]);
            return out.offer(new Message('J', message.toString().getBytes(StandardCharsets.UTF_8)));
        } catch (org.json.JSONException impossible) {
            throw new IllegalStateException(impossible);
        }
    }

    private void dial() {
        while (!closed) {
            for (String host : new String[] {USB, tailscale}) {
                if (closed) return;
                if (host.isEmpty()) continue;
                try (Socket s = new Socket()) {
                    socket = s;
                    s.connect(new InetSocketAddress(host, PORT), CONNECT_MS);
                    run(s, host);
                } catch (IOException | GeneralSecurityException | RuntimeException e) {
                    Log.i(MainActivity.TAG, "link to " + host + ": " + e);
                } finally {
                    if (up) {
                        up = false;
                        events.onDown();
                    }
                }
            }
            pause(RETRY_MS);
        }
    }

    private void run(Socket s, String host) throws IOException, GeneralSecurityException {
        s.setTcpNoDelay(true);
        s.setSoTimeout(HELLO_MS);
        DataInputStream in = new DataInputStream(s.getInputStream());
        byte[] mine = new byte[16], theirs = new byte[16];
        new SecureRandom().nextBytes(mine);
        s.getOutputStream().write(mine);
        in.readFully(theirs);
        SecretKeySpec toHost = direction("k2h", mine, theirs), toKebbi = direction("h2k", mine, theirs);
        out.clear();
        frame.set(null);
        Sealer sealer = new Sealer(s.getOutputStream(), toHost);
        sealer.send('J', ("{\"type\":\"hello\",\"version\":\"" + MainActivity.VERSION + "\",\"device\":" + JSONObject.quote(device)
                + "}").getBytes(StandardCharsets.UTF_8));
        Thread writer = new Thread(() -> write(s, sealer), "link-write");
        Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
        boolean greeted = false;
        try {
            for (long count = 0; !closed; count++) {
                int length = in.readInt();
                if (length < 17 || length > MAX_MESSAGE) throw new IOException("a message of " + length + " bytes");
                byte[] sealed = new byte[length];
                in.readFully(sealed);
                cipher.init(Cipher.DECRYPT_MODE, toKebbi, nonce(count));
                byte[] plain = cipher.doFinal(sealed);   // throws unless the laptop holds the key
                if (!greeted) {   // the laptop proved itself: only now the camera and the microphone go out
                    greeted = true;
                    s.setSoTimeout(SILENCE_MS);
                    up = true;
                    writer.start();
                    events.onUp(host);
                }
                byte[] body = java.util.Arrays.copyOfRange(plain, 1, plain.length);
                if (plain[0] == 'A') events.onSound(body);
                else if (plain[0] == 'J') {
                    JSONObject message = new JSONObject(new String(body, StandardCharsets.UTF_8));
                    if (!"pong".equals(message.optString("type"))) events.onMessage(message);
                }
            }
        } catch (org.json.JSONException e) {
            throw new IOException(e);
        } finally {
            writer.interrupt();
        }
    }

    /** One picture at most between two sounds, so a slow network costs pictures and never words. */
    private void write(Socket s, Sealer sealer) {
        long pinged = 0;
        try {
            while (!closed && !s.isClosed()) {
                Message message = out.poll(10, TimeUnit.MILLISECONDS);
                if (message != null) sealer.send(message.kind, message.body);
                byte[] jpeg = frame.getAndSet(null);
                if (jpeg != null) sealer.send('V', jpeg);
                long now = android.os.SystemClock.elapsedRealtime();
                if (now - pinged > PING_MS) {
                    pinged = now;
                    sealer.send('J', "{\"type\":\"ping\"}".getBytes(StandardCharsets.UTF_8));
                }
            }
        } catch (InterruptedException ended) {
            // the reader ended first
        } catch (IOException | GeneralSecurityException e) {
            Log.i(MainActivity.TAG, "link write: " + e);
            quietly(s);
        }
    }

    private static final class Sealer {
        private final OutputStream stream;
        private final SecretKeySpec key;
        private final Cipher cipher;
        private long count;

        Sealer(OutputStream stream, SecretKeySpec key) throws GeneralSecurityException {
            this.stream = stream;
            this.key = key;
            cipher = Cipher.getInstance("AES/GCM/NoPadding");
        }

        void send(char kind, byte[] body) throws IOException, GeneralSecurityException {
            cipher.init(Cipher.ENCRYPT_MODE, key, nonce(count++));
            byte[] packet = new byte[4 + 1 + body.length + 16];
            ByteBuffer.wrap(packet).putInt(packet.length - 4);
            int at = 4 + cipher.update(new byte[] {(byte) kind}, 0, 1, packet, 4);
            cipher.doFinal(body, 0, body.length, packet, at);
            stream.write(packet);
        }
    }

    private SecretKeySpec direction(String way, byte[] mine, byte[] theirs) throws GeneralSecurityException {
        Mac mac = Mac.getInstance("HmacSHA256");
        mac.init(new SecretKeySpec(key, "HmacSHA256"));
        mac.update(way.getBytes(StandardCharsets.US_ASCII));
        mac.update(mine);
        mac.update(theirs);
        return new SecretKeySpec(mac.doFinal(), "AES");
    }

    private static GCMParameterSpec nonce(long count) {
        return new GCMParameterSpec(128, ByteBuffer.allocate(12).putInt(0).putLong(count).array());
    }

    private static void quietly(Socket s) {
        try { if (s != null) s.close(); } catch (IOException ignored) { }
    }

    private static void pause(long ms) {
        try { Thread.sleep(ms); } catch (InterruptedException ignored) { }
    }
}
