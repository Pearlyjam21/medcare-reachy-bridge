package tw.medcare.kebbi;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Rect;
import android.net.Uri;
import android.util.Log;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;
import java.util.function.Predicate;
import java.util.function.Supplier;

/**
 * The MedCare dashboard over 小慈's face. It lives inside the app's own screen, so she keeps seeing, hearing and speaking
 * behind it. Only MedCare's own pages open here: the laptop's, or those of the https address in link.web. A page that asks for the camera (face login, scanning) borrows
 * it from her, and one that can be answered aloud (making an account) her microphone: she hears nothing until that page is
 * gone. Settings can connect Kebbi to the account that is logged in (Account).
 *
 * A page also opens without a finger: asked for by voice (go), or as the app starts, unseen, to find out whether somebody is
 * still logged in (start). Such a page closes by itself once nobody has touched it for a minute.
 */
final class Dashboard extends LinearLayout {
    private static final int BAR = Color.rgb(18, 50, 74);
    private static final long UNTOUCHED_MS = 60_000;
    private static final String LAPTOP = "http://" + Door.HOST + ":" + Door.PORT + "/";

    private final TextView caption;
    private final LinearLayout page;
    private final Consumer<Runnable> borrowCamera;
    private final Predicate<Boolean> lendMicrophone;
    private final Supplier<Link> link;
    private WebView web;
    private Door door;
    private String home = LAPTOP;    // where MedCare's pages are, ending in /
    private volatile boolean ours;   // the page that shows is MedCare's
    private volatile boolean visit;  // a medicine visit is on: no other account now
    private boolean byItself;        // nobody pressed a button for this page
    private final Runnable untouched = this::untouched;

    /**
     * @param borrowCamera frees the camera, then runs what it is given
     * @param lendMicrophone true: frees the microphone, and says whether the page may have it; false: she has it again
     * @param link the link to the laptop now, or null
     */
    Dashboard(Context context, Consumer<Runnable> borrowCamera, Predicate<Boolean> lendMicrophone, Supplier<Link> link) {
        super(context);
        this.borrowCamera = borrowCamera;
        this.lendMicrophone = lendMicrophone;
        this.link = link;
        setOrientation(VERTICAL);
        setBackgroundColor(Color.WHITE);
        setVisibility(GONE);
        LinearLayout bar = new LinearLayout(context);
        bar.setBackgroundColor(BAR);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.addView(button(context, "‹ 回到小慈", this::shut), new LayoutParams(220, LayoutParams.MATCH_PARENT));
        caption = new TextView(context);
        caption.setTextColor(Color.WHITE);
        caption.setTextSize(22);
        caption.setSingleLine();
        caption.setEllipsize(android.text.TextUtils.TruncateAt.START);   // of a long subtitle the newest words
        caption.setPadding(24, 0, 24, 0);
        bar.addView(caption);
        addView(bar, new LayoutParams(LayoutParams.MATCH_PARENT, 60));
        page = new LinearLayout(context);
        addView(page, new LayoutParams(LayoutParams.MATCH_PARENT, 0, 1));
        // A full-screen window is not resized for the keyboard: keep the page above it, or it hides what is typed.
        getViewTreeObserver().addOnGlobalLayoutListener(() -> {
            Rect free = new Rect();
            getWindowVisibleDisplayFrame(free);
            int covered = Math.max(0, getRootView().getHeight() - free.bottom);
            if (getPaddingBottom() != covered) setPadding(0, 0, 0, covered);
        });
    }

    static Button button(Context context, String text, Runnable action) {
        Button button = new Button(context);
        button.setText(text);
        button.setTextSize(22);
        button.setTextColor(Color.WHITE);
        button.setBackgroundColor(Color.argb(40, 255, 255, 255));
        button.setOnClickListener(v -> action.run());
        return button;
    }

    /** window.Kebbi of the pages (frontend_source/src/lib/reachy-api.ts). Called on a thread of the browser's own. */
    private final class Account {
        /** Whether Kebbi can change to another account now: "ready", "medicine" (a visit is on) or "offline". */
        @JavascriptInterface public String state() {
            Link now = link.get();
            return now == null || !now.isUp() ? "offline" : visit ? "medicine" : "ready";
        }

        /** The robot key the page got for its account: the laptop uses it from now on. Never written down here. */
        @JavascriptInterface public boolean connect(String key) {
            Link now = link.get();
            return ours && now != null && now.sendJson("robot_key", "key", key);
        }

        /** The login needs somebody to look at: the page that was opened unseen comes up. */
        @JavascriptInterface public void show() { if (ours) post(() -> { if (web != null) up(); }); }

        /** Nothing more to do here: her face again. */
        @JavascriptInterface public void close() { if (ours) post(Dashboard.this::shut); }
    }

    void say(String words) { caption.setText(words); }

    /** The first page, for a finger on the button. */
    void open(String laptop, String site) {
        if (!load(laptop, site, "dashboard")) return;
        byItself = false;
        up();
    }

    /** As the app starts: /face closes itself when the login is still good, else its login page asks to be shown. */
    void start(String laptop, String site) {
        if (web != null || !load(laptop, site, "face")) return;
        byItself = true;
        setVisibility(INVISIBLE);   // not GONE: the page gets its size
        closeLater();
    }

    /** By voice: a page of `account`, or "down", "up" and "close" of the open one. */
    void go(String laptop, String site, String go, int account) {
        if (go.equals("close")) shut();
        else if (go.equals("down") || go.equals("up")) {
            if (web == null) return;
            if (go.equals("down")) web.pageDown(false); else web.pageUp(false);
            closeLater();
        } else if (go.matches("/[a-z]+") && load(laptop, site, go.substring(1) + "?account=" + account)) {
            byItself = true;
            up();
        }
    }

    /** A medicine visit begins or ends: a page nobody pressed for makes room, and gives the camera back. */
    void visit(boolean on) {
        visit = on;
        if (on && byItself) shut();
    }

    private void up() {
        setVisibility(VISIBLE);
        closeLater();
        Link now = link.get();
        if (now != null) now.sendJson("page", "open", true);
    }

    /** The minute starts again; not for a page somebody pressed for. */
    private void closeLater() {
        removeCallbacks(untouched);
        if (byItself) postDelayed(untouched, UNTOUCHED_MS);
    }

    private void untouched() {
        if (getPaddingBottom() > 0) closeLater();   // the keyboard is up: somebody is typing
        else shut();
    }

    @Override public boolean dispatchTouchEvent(MotionEvent touch) {
        closeLater();
        return super.dispatchTouchEvent(touch);
    }

    @SuppressLint("SetJavaScriptEnabled")
    private boolean load(String laptop, String site, String path) {
        if (web == null) {
            boolean online = site.startsWith("https://");   // only https: else Kebbi's browser gives no camera
            home = online ? site.replaceAll("/+$", "") + "/" : LAPTOP;
            if (!online) {
                try {
                    door = new Door(laptop);
                } catch (IOException e) {
                    Log.w(MainActivity.TAG, "no dashboard: " + e);
                    return false;
                }
            }
            String host = Uri.parse(home).getHost();
            web = new WebView(getContext());
            WebSettings settings = web.getSettings();
            settings.setJavaScriptEnabled(true);
            settings.setDomStorageEnabled(true);   // the login stays for its 8 hours
            settings.setAllowFileAccess(false);
            settings.setAllowContentAccess(false);
            settings.setMediaPlaybackRequiresUserGesture(false);   // the camera's picture starts by itself
            web.setWebChromeClient(new WebChromeClient() {   // also shows the pages' own questions (OK / Cancel)
                @Override public void onPermissionRequest(PermissionRequest request) {
                    List<String> asked = Arrays.asList(request.getResources());
                    String[] camera = {PermissionRequest.RESOURCE_VIDEO_CAPTURE}, microphone = {PermissionRequest.RESOURCE_AUDIO_CAPTURE};
                    if (!host.equals(request.getOrigin().getHost())) request.deny();
                    else if (asked.contains(camera[0])) borrowCamera.accept(() -> request.grant(camera));
                    else if (asked.contains(microphone[0]) && lendMicrophone.test(true)) request.grant(microphone);
                    else request.deny();
                }
            });
            web.addJavascriptInterface(new Account(), "Kebbi");   // for MedCare's pages only (`ours`); they have no frames
            web.setWebViewClient(new WebViewClient() {
                @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                    return !request.getUrl().toString().startsWith(home);   // true: does not open
                }
                @Override public void onPageStarted(WebView view, String url, Bitmap icon) {
                    ours = url.startsWith(home);
                    lendMicrophone.test(false);   // the page before had it; this one asks for itself
                }
            });
            page.addView(web, new LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT));
        }
        web.loadUrl(home + path);
        return true;
    }

    /** Back to the face. The page goes too: Kebbi has little memory, and the next opening shows today's state. */
    void shut() {
        setVisibility(GONE);
        removeCallbacks(untouched);
        if (web == null) return;
        Link now = link.get();
        if (now != null) now.sendJson("page", "open", false);
        page.removeView(web);
        web.destroy();
        web = null;
        lendMicrophone.test(false);
        if (door != null) door.close();
        door = null;
    }
}
