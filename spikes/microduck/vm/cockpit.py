"""One window on this Mac: the simulated duck on the left, the web UI on the right, logged in (away.sh).

    python cockpit.py --state 7915 --scene SCENE.xml --web http://127.0.0.1:8088 --login FILE

The picture is drawn here from the state window.py sends. Drag turns the view, scrolling zooms, and it
follows the duck. FILE holds the web UI's password; it is typed into the login form once, so the web UI
keeps its rules (no framing by other pages, no login without a password). Closing the window stops nothing.
"""
import argparse
import json
import pathlib
import threading
import time
import urllib.parse

import AppKit
import mujoco
import objc
import Quartz
import WebKit
from PyObjCTools import AppHelper

import window

RETRY_S = 1.0
FPS = 25
HEADER_WIDTH = 1250          # the web UI's header needs this much, or its stop button is cut off
MAX_PIXELS = 1200            # of the picture's longer side: enough for a duck, and a third less work than a Retina screen's
FILL = """(() => { const f = document.querySelector('form[action="/login"]'); if (!f) return;
f.elements.user.value = 'admin'; f.elements.password.value = %s; f.submit(); })()"""


class Scene:
    """Draws the duck in a thread of its own; view and size come from the window."""

    def __init__(self, port, path, shown):
        self.port, self.shown = port, shown
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.model.vis.global_.offwidth = self.model.vis.global_.offheight = MAX_PIXELS
        self.data = mujoco.MjData(self.model)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 140.0, -18.0, 0.7
        self.size = (640, 640)
        self.newest, self.arrived = None, threading.Event()
        for work in (self.receive, self.draw):
            threading.Thread(target=work, daemon=True).start()

    def turn(self, dx, dy):
        self.camera.azimuth -= 0.4 * dx
        self.camera.elevation = max(-89.0, min(10.0, self.camera.elevation - 0.4 * dy))

    def zoom(self, by):
        self.camera.distance = max(0.2, min(5.0, self.camera.distance * (1 - 0.02 * by)))

    def receive(self):
        while True:
            try:
                for qpos in window.states(self.port):
                    self.newest = qpos
                    self.arrived.set()
            except OSError:
                pass
            time.sleep(RETRY_S)          # not started yet, or the network is gone

    def draw(self):
        """Always the newest state: drawing may be slower than they arrive, and must not fall behind."""
        renderer = None
        while True:
            self.arrived.wait()
            self.arrived.clear()
            started, qpos = time.monotonic(), self.newest
            if len(qpos) != self.model.nq:
                print("cockpit: the simulator there has another duck, run setup again", flush=True)
                return
            if renderer is None or (renderer.width, renderer.height) != self.size:
                if renderer:
                    renderer.close()
                renderer = mujoco.Renderer(self.model, self.size[1], self.size[0])
            self.data.qpos[:] = qpos
            mujoco.mj_kinematics(self.model, self.data)          # where everything is; the physics are elsewhere
            mujoco.mj_camlight(self.model, self.data)
            self.camera.lookat[:] = qpos[0], qpos[1], 0.09
            renderer.update_scene(self.data, self.camera)
            for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                renderer.scene.flags[flag] = 0      # the duck has 650,000 triangles, each of these draws them again
            with objc.autorelease_pool():           # this thread has none of its own: every picture would stay in memory
                self.shown(cg_image(renderer.render()))
            time.sleep(max(0.0, 1 / FPS - (time.monotonic() - started)))


def cg_image(pixels):
    height, width, _ = pixels.shape
    provider = Quartz.CGDataProviderCreateWithCFData(pixels.tobytes())
    return Quartz.CGImageCreate(width, height, 8, 24, 3 * width, Quartz.CGColorSpaceCreateDeviceRGB(),
                                Quartz.kCGImageAlphaNone, provider, None, False, Quartz.kCGRenderingIntentDefault)


class DuckView(AppKit.NSView):
    scene = None

    def show_(self, image):
        self.layer().setContents_(image)

    def setFrameSize_(self, size):
        objc.super(DuckView, self).setFrameSize_(size)
        if self.scene and size.width > 50 and size.height > 50:
            scale = min(self.window().backingScaleFactor() if self.window() else 1, MAX_PIXELS / max(size.width, size.height))
            self.scene.size = (int(size.width * scale), int(size.height * scale))

    def mouseDragged_(self, event):
        self.scene.turn(event.deltaX(), event.deltaY())

    def scrollWheel_(self, event):
        self.scene.zoom(event.scrollingDeltaY() * (0.2 if event.hasPreciseScrollingDeltas() else 2))


def ask(text, buttons):
    alert = AppKit.NSAlert.alloc().init()
    alert.setMessageText_(text)
    for button in buttons:
        alert.addButtonWithTitle_(button)
    return alert.runModal() == AppKit.NSAlertFirstButtonReturn


class Browser(AppKit.NSObject):
    """The web UI's page: waits until it is there, logs in, and shows its questions."""

    def start(self):
        self.tried = None
        self.fetch()

    def fetch(self):
        if self.login.exists():
            self.view.loadRequest_(AppKit.NSURLRequest.requestWithURL_(AppKit.NSURL.URLWithString_(self.web)))
        else:
            AppHelper.callLater(RETRY_S, self.fetch)

    def webView_didFinishNavigation_(self, view, navigation):
        if urllib.parse.urlsplit(str(view.URL())).path != "/login":
            return
        password = self.login.read_text().strip() if self.login.exists() else ""
        if password and password != self.tried:        # once: a wrong one must not lock the login
            self.tried = password
            view.evaluateJavaScript_completionHandler_(FILL % json.dumps(password), None)

    def webView_didFailProvisionalNavigation_withError_(self, view, navigation, error):
        if error.code() != AppKit.NSURLErrorCancelled:
            self.tried = None
            AppHelper.callLater(RETRY_S, self.fetch)

    def webView_decidePolicyForNavigationAction_decisionHandler_(self, view, action, decide):
        url = action.request().URL()
        here = str(url).startswith(self.web) or url.scheme() in ("about", "blob", "data")
        if not here:
            AppKit.NSWorkspace.sharedWorkspace().openURL_(url)
        decide(WebKit.WKNavigationActionPolicyAllow if here else WebKit.WKNavigationActionPolicyCancel)

    def webView_runJavaScriptAlertPanelWithMessage_initiatedByFrame_completionHandler_(self, view, text, frame, done):
        ask(text, ["OK"])
        done()

    def webView_runJavaScriptConfirmPanelWithMessage_initiatedByFrame_completionHandler_(self, view, text, frame, done):
        done(ask(text, ["OK", "Cancel"]))


class Delegate(AppKit.NSObject):
    page = None

    def splitViewDidResizeSubviews_(self, notification):
        self.page.setPageZoom_(max(0.5, min(1.0, self.page.frame().size.width / HEADER_WIDTH)))

    def applicationShouldTerminateAfterLastWindowClosed_(self, app):
        return True


def menu(app):
    """Without a menu there is no Cmd-Q, Cmd-C, Cmd-V or Cmd-R."""
    bar = AppKit.NSMenu.alloc().init()
    for title, items in (("Microduck", [("Quit", "terminate:", "q")]),
                         ("Edit", [("Cut", "cut:", "x"), ("Copy", "copy:", "c"), ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")]),
                         ("View", [("Reload", "reload:", "r"), ("Full Screen", "toggleFullScreen:", "f")])):
        entry, sub = AppKit.NSMenuItem.alloc().init(), AppKit.NSMenu.alloc().initWithTitle_(title)
        for item in items:
            sub.addItemWithTitle_action_keyEquivalent_(*item)
        entry.setSubmenu_(sub)
        bar.addItem_(entry)
    app.setMainMenu_(bar)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", type=int, required=True)
    parser.add_argument("--scene", type=pathlib.Path, required=True)
    parser.add_argument("--web", required=True)
    parser.add_argument("--login", type=pathlib.Path, required=True)
    args = parser.parse_args()

    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
    delegate = Delegate.alloc().init()
    app.setDelegate_(delegate)
    menu(app)
    screen = AppKit.NSScreen.mainScreen().visibleFrame()
    win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        AppKit.NSInsetRect(screen, 20, 20), AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable |
        AppKit.NSWindowStyleMaskMiniaturizable | AppKit.NSWindowStyleMaskResizable, AppKit.NSBackingStoreBuffered, False)
    win.setTitle_("Microduck")
    win.setReleasedWhenClosed_(False)
    split = AppKit.NSSplitView.alloc().initWithFrame_(win.contentView().bounds())
    split.setVertical_(True)
    split.setDividerStyle_(AppKit.NSSplitViewDividerStyleThin)
    win.setContentView_(split)

    duck = DuckView.alloc().initWithFrame_(((0, 0), (640, 640)))
    duck.setWantsLayer_(True)
    duck.layer().setContentsGravity_(Quartz.kCAGravityResizeAspectFill)
    duck.layer().setMasksToBounds_(True)
    duck.scene = Scene(args.state, args.scene, lambda image: AppHelper.callAfter(duck.show_, image))

    config = WebKit.WKWebViewConfiguration.alloc().init()
    config.setWebsiteDataStore_(WebKit.WKWebsiteDataStore.nonPersistentDataStore())      # the login ends with the window
    page = WebKit.WKWebView.alloc().initWithFrame_configuration_(((0, 0), (800, 640)), config)
    browser = Browser.alloc().init()
    browser.view, browser.web, browser.login = page, args.web.rstrip("/"), args.login
    page.setNavigationDelegate_(browser)
    page.setUIDelegate_(browser)
    delegate.page = page
    split.setDelegate_(delegate)
    split.addSubview_(duck)
    split.addSubview_(page)
    split.adjustSubviews()
    split.setPosition_ofDividerAtIndex_(win.contentView().bounds().size.width * 0.36, 0)

    browser.start()
    win.makeKeyAndOrderFront_(None)
    app.activateIgnoringOtherApps_(True)
    AppHelper.runEventLoop(installInterrupt=True)


if __name__ == "__main__":
    main()
