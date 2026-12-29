package tw.medcare.kebbi;

import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.media.audiofx.AcousticEchoCanceler;
import android.util.Log;
import java.util.function.Consumer;

/** The microphone as 20 ms blocks of PCM16 mono 16 kHz, with Android's echo canceller, so 小慈 does not hear herself.
 *  Which recording source gives that is the profile's (microphone.source). KEBBI 3: which source carries its 4-microphone
 *  array's cleaned-up sound is measured first (PORT.md); VOICE_RECOGNITION, MIC and UNPROCESSED are the ones to try. */
final class Ear {
    static final int RATE = 16000;
    private static final int BLOCK = RATE / 50 * 2;

    private final Consumer<byte[]> sound;
    private final int source;
    private volatile Thread running;

    Ear(Consumer<byte[]> sound, Profile body) {
        this.sound = sound;
        source = source(body.microphone);
    }

    private static int source(String name) {
        switch (name) {
            case "VOICE_COMMUNICATION": return MediaRecorder.AudioSource.VOICE_COMMUNICATION;
            case "VOICE_RECOGNITION": return MediaRecorder.AudioSource.VOICE_RECOGNITION;
            case "MIC": return MediaRecorder.AudioSource.MIC;
            case "UNPROCESSED": return MediaRecorder.AudioSource.UNPROCESSED;
            default: throw new IllegalArgumentException("device.json: no microphone source called " + name);
        }
    }

    synchronized void open() {
        if (running != null) return;
        Thread thread = new Thread(this::record, "ear");
        running = thread;
        thread.start();
    }

    synchronized void shut() {
        Thread thread = running;
        running = null;
        if (thread == null) return;
        try { thread.join(1000); } catch (InterruptedException ignored) { }
    }

    private void record() {
        Thread me = Thread.currentThread();
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_AUDIO);
        while (running == me) {
            AudioRecord mic = null;
            AcousticEchoCanceler echo = null;
            try {
                int size = Math.max(BLOCK * 10, AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT));
                mic = new AudioRecord(source, RATE,
                        AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, size);
                if (AcousticEchoCanceler.isAvailable()) {
                    echo = AcousticEchoCanceler.create(mic.getAudioSessionId());
                    if (echo != null) echo.setEnabled(true);
                }
                mic.startRecording();
                Log.i(MainActivity.TAG, "microphone on, echo canceller " + (echo != null && echo.getEnabled()));
                byte[] block = new byte[BLOCK];
                while (running == me) {
                    int got = mic.read(block, 0, BLOCK);
                    if (got <= 0) throw new IllegalStateException("read " + got);
                    sound.accept(java.util.Arrays.copyOf(block, got));
                }
            } catch (RuntimeException e) {
                Log.w(MainActivity.TAG, "microphone: " + e);
                android.os.SystemClock.sleep(1000);
            } finally {
                if (echo != null) echo.release();
                if (mic != null) mic.release();
            }
        }
    }
}
