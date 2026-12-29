package tw.medcare.kebbi;

import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioTrack;
import java.util.concurrent.LinkedBlockingQueue;

/** The speaker: PCM16 mono 16 kHz blocks one after another, in the order they came. */
final class Voice {
    private static final int BUFFER = Ear.RATE / 5 * 2;   // 0.2 s inside Android; the rest waits here, so clear() is quick
    private static final byte[] END = new byte[0];

    private final LinkedBlockingQueue<byte[]> blocks = new LinkedBlockingQueue<>();
    private final AudioTrack track = new AudioTrack.Builder()
            .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(new AudioFormat.Builder().setSampleRate(Ear.RATE)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setBufferSizeInBytes(Math.max(BUFFER, AudioTrack.getMinBufferSize(Ear.RATE,
                    AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)))
            .setTransferMode(AudioTrack.MODE_STREAM).build();
    private volatile int clears;
    /** How loud the sound just handed to the speaker is, 0 to 1: the mouth follows it. */
    volatile float level;
    /** When it last made a sound (SystemClock.uptimeMillis). */
    volatile long soundAt;

    Voice() {
        track.play();
        new Thread(this::play, "voice").start();
    }

    void say(byte[] pcm) { blocks.add(pcm); }

    void clear() {
        clears++;
        blocks.clear();
        track.pause();
        track.flush();
        track.play();
        level = 0;
    }

    void release() { blocks.add(END); }

    private void play() {
        try {
            while (true) {
                byte[] block = blocks.poll(100, java.util.concurrent.TimeUnit.MILLISECONDS);
                if (block == END) break;
                if (block == null) { level = 0; continue; }
                int before = clears, step = Ear.RATE / 50 * 2;
                for (int at = 0; at < block.length && clears == before; at += step) {
                    int size = Math.min(step, block.length - at);
                    level = loudness(block, at, size);
                    if (level > .02f) soundAt = android.os.SystemClock.uptimeMillis();
                    int rest = size;
                    while (rest > 0 && clears == before) {   // a short write: the track was paused by clear()
                        int wrote = track.write(block, at + size - rest, rest);
                        if (wrote < 0) return;
                        rest -= wrote;
                    }
                }
            }
        } catch (InterruptedException ignored) {
            // released with the process
        } finally {
            track.release();
        }
    }

    private static float loudness(byte[] pcm, int from, int size) {
        long sum = 0;
        for (int i = from; i + 1 < from + size; i += 2) {
            int sample = (short) ((pcm[i] & 0xff) | pcm[i + 1] << 8);
            sum += (long) sample * sample;
        }
        return (float) Math.min(1, Math.sqrt(sum / Math.max(1.0, size / 2.0)) / 6000);
    }
}
