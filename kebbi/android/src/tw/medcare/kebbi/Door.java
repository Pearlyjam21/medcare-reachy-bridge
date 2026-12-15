package tw.medcare.kebbi;

import android.util.Log;
import java.io.Closeable;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;

/**
 * The laptop's MedCare pages at http://127.0.0.1:8080 on Kebbi itself, passed on over Tailscale. A browser gives the
 * camera only to a trusted address: https, or the device's own. The port is fixed, so the login is kept.
 */
final class Door implements Closeable {
    static final String HOST = "127.0.0.1";
    static final int PORT = 8080;
    private static final int CONNECT_MS = 5000;

    private final ServerSocket server = new ServerSocket();
    private final String laptop;

    Door(String laptop) throws IOException {
        this.laptop = laptop;
        server.setReuseAddress(true);
        server.bind(new InetSocketAddress(InetAddress.getByName(HOST), PORT));
        new Thread(this::accept, "door").start();
    }

    @Override public void close() {
        quietly(server);
    }

    private void accept() {
        while (!server.isClosed()) {
            try {
                Socket page = server.accept();
                new Thread(() -> serve(page), "door-pipe").start();
            } catch (IOException e) {
                if (!server.isClosed()) Log.w(MainActivity.TAG, "door: " + e);
            }
        }
    }

    private void serve(Socket page) {
        try (Socket in = page; Socket out = new Socket()) {
            out.connect(new InetSocketAddress(laptop, PORT), CONNECT_MS);
            Thread back = new Thread(() -> pipe(out, in), "door-pipe");
            back.start();
            pipe(in, out);
            back.join();
        } catch (IOException | InterruptedException e) {
            Log.i(MainActivity.TAG, "door to " + laptop + ": " + e);
        }
    }

    /** Copies until one side ends, then ends the other's input, so both pipes finish. */
    private static void pipe(Socket from, Socket to) {
        byte[] block = new byte[16384];
        try {
            InputStream in = from.getInputStream();
            OutputStream out = to.getOutputStream();
            for (int got; (got = in.read(block)) >= 0; ) out.write(block, 0, got);
            to.shutdownOutput();
        } catch (IOException ended) {
            quietly(from);
            quietly(to);
        }
    }

    private static void quietly(Closeable open) {
        try { open.close(); } catch (IOException ignored) { }
    }
}
