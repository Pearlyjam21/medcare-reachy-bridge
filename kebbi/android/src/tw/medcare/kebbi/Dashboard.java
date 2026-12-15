package tw.medcare.kebbi;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Rect;
import android.util.Log;
import android.view.Gravity;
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
import java.util.function.Consumer;
import java.util.function.Supplier;

/**
 * The MedCare dashboard over 小慈's face. It lives inside the app's own screen, so she keeps seeing, hearing and speaking
 * behind it. Only the laptop's MedCare pages open here. A page that asks for the camera (face login, scanning) borrows
 * it from her; the microphone stays hers. Settings can connect Kebbi to the account that is logged in (Account).
 */
final class Dashboard extends LinearLayout {
    private static final int BAR = Color.rgb(18, 50, 74);
    private static final String LAPTOP = "http://" + Door.HOST + ":" + Door.PORT + "/";

    private final TextView caption;
    private final LinearLayout page;
    private final Consumer<Runnable> borrowCamera;
    private final Supplier<Link> link;
    private WebView web;
    private Door door;
    private volatile boolean ours;   // the page that shows is the laptop's
    volatile boolean visit;          // a medicine visit is on: no other account now

    /**
     * @param borrowCamera frees the camera, then runs what it is given
     * @param link the link to the laptop now, or null
     */
    Dashboard(Context context, Consumer<Runnable> borrowCamera, Supplier<Link> link) {
        super(context);
        this.borrowCamera = borrowCamera;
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
    }

    void say(String words) { caption.setText(words); }

    boolean isOpen() { return getVisibility() == VISIBLE; }

    @SuppressLint("SetJavaScriptEnabled")
    void open(String laptop) {
        if (web == null) {
            try {
                door = new Door(laptop);
            } catch (IOException e) {
                Log.w(MainActivity.TAG, "no dashboard: " + e);
                return;
            }
            web = new WebView(getContext());
            WebSettings settings = web.getSettings();
            settings.setJavaScriptEnabled(true);
            settings.setDomStorageEnabled(true);   // the login stays for its 8 hours
            settings.setAllowFileAccess(false);
            settings.setAllowContentAccess(false);
            settings.setMediaPlaybackRequiresUserGesture(false);   // the camera's picture starts by itself
            web.setWebChromeClient(new WebChromeClient() {   // also shows the pages' own questions (OK / Cancel)
                @Override public void onPermissionRequest(PermissionRequest request) {
                    boolean camera = Door.HOST.equals(request.getOrigin().getHost())
                            && Arrays.asList(request.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE);
                    if (!camera) request.deny();
                    else borrowCamera.accept(() -> request.grant(new String[] {PermissionRequest.RESOURCE_VIDEO_CAPTURE}));
                }
            });
            web.addJavascriptInterface(new Account(), "Kebbi");   // for the laptop's pages only (`ours`); they have no frames
            web.setWebViewClient(new WebViewClient() {
                @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                    return !request.getUrl().toString().startsWith(LAPTOP);   // true: does not open
                }
                @Override public void onPageStarted(WebView view, String url, Bitmap icon) {
                    ours = url.startsWith(LAPTOP);
                }
            });
            page.addView(web, new LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT));
            web.loadUrl(LAPTOP + "dashboard");
        }
        setVisibility(VISIBLE);
    }

    /** Back to the face. The page goes too: Kebbi has little memory, and the next opening shows today's state. */
    void shut() {
        setVisibility(GONE);
        if (web == null) return;
        page.removeView(web);
        web.destroy();
        web = null;
        door.close();
    }
}
