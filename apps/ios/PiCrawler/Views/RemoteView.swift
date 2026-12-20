import GameController
import SwiftUI

/// The remote control, like the web UI's Remote page: camera, joystick, speed, actions and STOP,
/// then live map, depth, surroundings and the explored room.
struct RemoteView: View {
    @EnvironmentObject var model: AppModel
    @Environment(LiveData.self) private var live
    @State private var speed = 70.0
    @State private var pad = PadInput()

    private let actions = ["stand", "sit", "wave", "dance", "push up", "nod", "shake head", "excited",
                           "look left", "look right", "look up"]

    var body: some View {
        PageColumns {
            cameraPanel
            controlsPanel
        } side: {
            WorldMapPanel()
            DepthPanel(explain: true)
            MapPanel()
            RoomPanel()
        }
        .task {
            await pad.run(drive: { x, y in model.drive(x: x, y: y, speed: Int(speed)) },
                          action: { model.action($0, speed: Int(speed)) })
        }
    }

    private var cameraPanel: some View {
        Panel {
            PanelHeader("Camera") { Tag(live.motion) }
            VideoView(poses: false)
            FlowChips(items: chips)
        }
    }

    private var chips: [Chip] {
        let online = live.status["body"].online
        var list = [Chip(text: online ? "body online" : "body offline", level: online ? .ok : .bad)]
        if let cm = live.distanceCM {
            list.append(Chip(text: "\(Fmt.number(cm)) cm ahead", level: cm < 15 ? .bad : cm < 25 ? .warn : .ok))
        }
        if let b = live.battery {
            let level = b["level"].string
            list.append(Chip(text: "battery \(b["percent"].int ?? 0) %", level: level == "critical" ? .bad : level == "low" ? .warn : .ok))
        }
        if live.status["motion"]["status"].string == "error" {
            list.append(Chip(text: live.status["motion"]["error"].string ?? "error", level: .bad))
        }
        return list
    }

    private var controlsPanel: some View {
        Panel {
            PanelHeader("Drive") {
                Text(pad.source ?? "drag, WASD / arrows, or a gamepad")
                    .font(.system(size: 11)).foregroundStyle(Theme.muted).lineLimit(1)
            }
            JoystickView { x, y in model.drive(x: x, y: y, speed: Int(speed)) }
                .frame(maxWidth: 280)
                .frame(maxWidth: .infinity)
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text("SPEED").font(.system(size: 12, design: .monospaced)).foregroundStyle(Theme.muted)
                    Text("\(Int(speed))").font(.system(size: 12, weight: .bold, design: .monospaced)).foregroundStyle(Theme.text)
                }
                Slider(value: $speed, in: 20...100, step: 5).accessibilityLabel("Speed")
            }
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 4), spacing: 8) {
                ForEach(actions, id: \.self) { name in
                    Button(name.prefix(1).uppercased() + name.dropFirst()) { model.action(name, speed: Int(speed)) }
                        .buttonStyle(OutlineButtonStyle())
                        .lineLimit(2)
                        .minimumScaleFactor(0.8)
                }
            }
            Button("STOP") { model.stop() }.buttonStyle(StopButtonStyle())
            Note("Moves only while you hold a control. Let go, close the app or lose the connection and the crawler stops after the current step. The obstacle stop and the battery protection always apply.")
        }
    }
}

/// A game controller paired with the iPhone/iPad, or a hardware keyboard (WASD, arrows).
/// Reports like the joystick: every 150 ms while held, one centered report on release.
@MainActor
@Observable
final class PadInput {
    private(set) var source: String?
    private static let deadzone = 0.2

    func run(drive: (Double, Double) -> Void, action: (String) -> Void) async {
        var pressed = Set<String>(), centered = true, ticks = 0
        while !Task.isCancelled {
            let pad = GCController.current?.extendedGamepad
            // standard mapping, as in the browser
            let buttons = pad.map { [("stand", $0.buttonA), ("sit", $0.buttonB), ("dance", $0.buttonX), ("wave", $0.buttonY)] } ?? []
            let now = Set(buttons.filter(\.1.isPressed).map(\.0))
            now.subtracting(pressed).forEach(action)
            pressed = now

            var (x, y) = keys()
            var name = x != 0 || y != 0 ? "keyboard" : nil
            if name == nil, let pad {
                x = Double(pad.leftThumbstick.xAxis.value)
                y = -Double(pad.leftThumbstick.yAxis.value)        // up is negative, as on screen
                name = "gamepad: \(GCController.current?.vendorName ?? "connected")"
            }
            if source != name { source = name }
            let moving = (x * x + y * y).squareRoot() > Self.deadzone
            if moving, centered || ticks % 3 == 0 {
                centered = false
                drive(x, y)
            } else if !moving, !centered {
                centered = true
                drive(0, 0)
            }
            ticks += 1
            try? await Task.sleep(for: .milliseconds(50))
        }
        if !centered { drive(0, 0) }                              // page left while driving
    }

    private func keys() -> (Double, Double) {
        guard let keyboard = GCKeyboard.coalesced?.keyboardInput else { return (0, 0) }
        func held(_ codes: GCKeyCode...) -> Double { codes.contains { keyboard.button(forKeyCode: $0)?.isPressed == true } ? 1 : 0 }
        return (held(.rightArrow, .keyD) - held(.leftArrow, .keyA), held(.downArrow, .keyS) - held(.upArrow, .keyW))
    }
}
