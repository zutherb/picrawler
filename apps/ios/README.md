# PiCrawler for iPhone and iPad

Native SwiftUI app with the pages of the web UI (`services/web`), in the same
look. It only uses the web service's HTTP API, never MQTT. Two columns on iPad
and in landscape, stacked on iPhone in portrait. STOP is in the header of every
page (Escape on a hardware keyboard).

| Page | What it does |
|---|---|
| Live | camera with boxes, pose and gestures, face blurring, recording, agent (text, speech language), status, map, depth grid, recent log, display mirror |
| Remote | joystick (haptics), game controller or WASD/arrows, speed, actions, live map, depth, look-around scan, explored room as map or 3D model (`.obj` export) |
| Log | sightings and events with filters, live, CSV |
| Videos | recordings with recorded boxes, pose and map; save, share, delete |
| Speech | release or choose the microphone, listen to and label archived utterances, export |
| System | current values, charts of the last hour, hardware check, compass |
| Admin | services (start, stop, restart, journal, follow), reboot and shut down, vision mode, Bluetooth, gamepad test |
| MQTT | topics and messages, read-only |

Users with the `viewer` role see Live and Log, as in the browser.

Not taken over: the light theme (the app is dark only) and the table of the
last samples on the System page (tap a chart to read values instead).

Videos are loaded to the device before they play: the system player can use
neither the app's session nor a pinned certificate. The copy is deleted when
the player closes.

## Finding the robot

1. **Bonjour**: the Pi announces `_picrawler._tcp` via avahi (set up by
   Ansible). The app lists every robot on the network; with exactly one
   robot and a saved login it connects on its own.
2. **Hotspot**: away from home the Pi opens `PiCrawler-<id>`. If the
   phone is already on it, the app uses `10.42.0.1` directly. Otherwise
   "Join PiCrawler-1" asks iOS to join (password saved in the keychain).
3. Manual address as a last resort.

## Security

- Same login as the browser. The login is stored in the keychain if you choose
  "Remember"; the app logs in again by itself after the robot restarted.
- With the robot's local CA installed and fully trusted on the device
  (services/README.md, "Certificates"), the app accepts the robot's
  certificate like any trusted one, also after renewals.
- Otherwise (self-signed certificate, or the CA not installed) the app pins
  the SHA-256 fingerprint on the first connection and refuses a different
  one later ("Forget this robot" resets it). Without the CA every renewal
  of the robot's certificate needs this reset.

## Building

Needs Xcode 15 or newer and [XcodeGen](https://github.com/yonaskolb/XcodeGen):

```bash
brew install xcodegen
cd apps/ios
xcodegen            # creates PiCrawler.xcodeproj from project.yml
open PiCrawler.xcodeproj
```

Set your team under Signing & Capabilities. The two capabilities in
`PiCrawler/Support/PiCrawler.entitlements` ("Hotspot Configuration",
"Access Wi-Fi Information") need a paid developer account; without them,
remove the entitlements file and join the hotspot in the iOS settings
instead. Everything else works the same.

## Testing

`Tests/` are unit tests, `UITests/` use the app against the web service's fake
mode and are skipped without one. Start it with a certificate (the app only
speaks HTTPS) and the users `admin` (role admin) and `guest` (role viewer) with
the same password; the Videos test needs one recording, made with Record:

```bash
python -m services.web --config web.toml --fake        # [http] listen = "127.0.0.1:8443", cert, key
TEST_RUNNER_PICRAWLER_HOST=127.0.0.1:8443 TEST_RUNNER_PICRAWLER_PASSWORD=... \
  xcodebuild test -project PiCrawler.xcodeproj -scheme PiCrawler \
  -destination 'platform=iOS Simulator,name=iPhone 18 Pro'
```

`TEST_RUNNER_PICRAWLER_SHOTS=<folder>` also writes screenshots there. The test
`testDriveAndStop` needs an explored room (`map/room`), which the fake mode does
not send by itself. Debug builds take `PICRAWLER_HOST`, `PICRAWLER_AUTOLOGIN`
("user:password") and `PICRAWLER_PAGE` from the environment.

## Status

Built and tested in the simulator (iOS 17.0 and 27.2, iPhone and iPad) against
the fake mode. Not yet run on a real device or against the real robot, so
joining the hotspot, a real game controller and background behaviour are
untested.
